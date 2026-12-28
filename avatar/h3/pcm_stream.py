"""Bounded PCM upload clock for the continuous avatar runtime.

The driver requests only the current audio window. Transport credit is a
separate upper bound, allowing a client to append speech without filling the
entire unused credit with silence.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
from threading import RLock

import av
import numpy as np
import torch
import torch.nn.functional as F

from .dataset import AUDIO_SAMPLE_RATE, FPS, align_frames_up
from .model import PackedSequenceBuilder

AUDIO_TOKENS_PER_SECOND = 40
HOP = AUDIO_SAMPLE_RATE // AUDIO_TOKENS_PER_SECOND


@dataclass(frozen=True)
class PCMFormat:
    sample_rate: int = 24000
    channels: int = 1
    encoding: str = "s16le"

    def __post_init__(self):
        if (type(self.sample_rate) is not int or type(self.channels) is not int
                or self.sample_rate not in (24000, 32000) or self.channels not in (1, 2)):
            raise ValueError("Use 24 or 32 kHz mono/stereo PCM")
        if self.encoding not in ("s16le", "f32le"):
            raise ValueError("Use s16le or f32le PCM")

    @property
    def frame_bytes(self):
        return self.channels * (2 if self.encoding == "s16le" else 4)

    def decode(self, data):
        if not data or len(data) % self.frame_bytes:
            raise ValueError("PCM append must contain complete nonempty samples")
        dtype = "<i2" if self.encoding == "s16le" else "<f4"
        value = torch.from_numpy(np.frombuffer(data, dtype=dtype).reshape(-1, self.channels).T.copy()).float()
        if self.encoding == "s16le":
            return value / 32768
        if not torch.isfinite(value).all():
            raise ValueError("PCM must be finite")
        return value


class _Samples:
    def __init__(self, channels):
        self.start = self.end = 0
        self.value = torch.empty(channels, 0, dtype=torch.float32)

    def append(self, value):
        self.value = torch.cat((self.value, value), dim=-1)
        self.end += value.shape[-1]

    def window(self, start, stop):
        if start < self.start:
            raise RuntimeError("PCM window precedes retained audio")
        return self.value[:, start-self.start:max(start, min(stop, self.end))-self.start].clone()

    def discard(self, before):
        if before <= self.start:
            return
        before = min(before, self.end)
        self.value = self.value[:, before-self.start:].clone()
        self.start = before

    def truncate(self, end):
        if end < self.start or end > self.end:
            raise RuntimeError("PCM truncate outside retained window")
        self.value = self.value[:, :end-self.start].clone()
        self.end = end


def _audio_end(video_end):
    pattern = PackedSequenceBuilder.FRAME_PER_TOKEN
    groups, tail = divmod(video_end, len(pattern))
    frames = groups * sum(pattern) + sum(pattern[:tail])
    return (frames * AUDIO_TOKENS_PER_SECOND + FPS - 1) // FPS


@dataclass(frozen=True)
class SpliceSpec:
    rewind_seq: int
    cut_frame: int
    rollback_chunk: int
    skip_vsr: int
    skip_h3: int
    interp_frames: int
    model_origin_sample: int
    speech_sample: int
    reason: str = "speech"


@dataclass(frozen=True)
class AudioWindow:
    index: int
    start: int
    stop: int
    encode_stop: int
    waveform: torch.Tensor
    pcm: torch.Tensor
    final: bool
    output_frames: int | None
    rewind_seq: int = 0
    pcm_start_sample: int = 0

    def encode(self, encoder):
        return encoder.encode_lookahead(self.waveform, self.start, self.stop, self.encode_stop, final=self.final)


class RollingPCM:
    """Append-only PCM with continuous resampling and exact, demand-driven windows."""

    def __init__(self, format=PCMFormat(), *, lookahead_tokens=None, lookahead_chunks=0,
                 context_steps=13, chunk_size=5, buffer_seconds=2.0,
                 supports_rewind=False, rewind_chunk_offset=0,
                 supports_splice=False, splice_interp_frames=5, splice_lead_s=1.15):
        if (type(lookahead_chunks) is not int or lookahead_chunks < 0
                or lookahead_tokens is not None and
                (type(lookahead_tokens) is not int or lookahead_tokens < 0 or lookahead_chunks)):
            raise ValueError("Use either chunk or token lookahead")
        if type(context_steps) is not int or context_steps < 0 or type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("Invalid audio convolution context or chunk size")
        if not math.isfinite(buffer_seconds) or buffer_seconds <= 0:
            raise ValueError("Audio buffer must be positive and finite")
        self.format = format
        self.lookahead_tokens, self.lookahead_chunks = lookahead_tokens, lookahead_chunks
        self.context_steps, self.chunk_size = context_steps, chunk_size
        self.future_seconds = (lookahead_tokens / AUDIO_TOKENS_PER_SECOND if lookahead_tokens is not None
                               else lookahead_chunks * chunk_size * 17 / 5 / FPS)
        self.capacity = math.ceil((buffer_seconds + self.future_seconds) * format.sample_rate)
        minimum = math.ceil((_audio_end(chunk_size) + context_steps) * format.sample_rate / AUDIO_TOKENS_PER_SECOND)
        if format.sample_rate != AUDIO_SAMPLE_RATE:
            minimum += format.sample_rate // 200
        if self.capacity < minimum + math.ceil(self.future_seconds * format.sample_rate):
            raise ValueError("Audio buffer must hold one chunk, lookahead and convolution context")
        self.original, self.model = _Samples(format.channels), _Samples(2)
        self.resampler = av.AudioResampler(format="fltp", layout="stereo", rate=AUDIO_SAMPLE_RATE)
        self.lock = RLock()
        self.index = self.encoded = self.processed = self.required = 0
        self.eof = False
        self.supports_rewind = bool(supports_rewind)
        self.rewind_chunk_offset = int(rewind_chunk_offset)
        self.supports_splice = bool(supports_splice and supports_rewind)
        self.splice_interp_frames = max(0, int(splice_interp_frames))
        self.splice_lead_s = float(splice_lead_s)
        self._epoch = 0
        self._epoch_base = 0
        self._silence_tail_start = None
        self._committed_frames = 0
        self._committed_chunk = 0
        self._min_rollback_chunk = 0
        self._rewind_seq = 0
        self._pending_rollback_chunk = None
        self._pending_splice = None
        self._chunk_layouts = {}
        self._output_frame_delta = 0
        self._playback_cursor = None
        self._splice_ring_chunks = 6

    @property
    def rewind_seq(self):
        return self._rewind_seq

    @property
    def allowed_until_sample(self):
        return self.processed + self.capacity

    def _lookahead_end(self, index):
        if self.lookahead_tokens is not None:
            return _audio_end((index + 1) * self.chunk_size) + self.lookahead_tokens
        return _audio_end((index + self.lookahead_chunks + 1) * self.chunk_size)

    def _chunk_rewind_sample(self, chunk):
        if chunk <= 0:
            return 0
        return self._lookahead_end(chunk - 1) * self.format.sample_rate // AUDIO_TOKENS_PER_SECOND

    def _retain_floors(self, chunk):
        if chunk <= 0:
            return 0, 0
        start = _audio_end(chunk * self.chunk_size)
        stop = self._lookahead_end(chunk - 1)
        orig_floor = max(0, start * self.format.sample_rate // AUDIO_TOKENS_PER_SECOND)
        model_floor = max(0, stop - self.context_steps) * HOP
        return orig_floor, model_floor

    def set_playback_cursor(self, cursor):
        with self.lock:
            self._playback_cursor = cursor

    def set_output_frame_delta(self, delta):
        with self.lock:
            self._output_frame_delta = int(delta)

    def record_chunk_layout(self, chunk_index, emitted_h3, emitted_vsr):
        with self.lock:
            self._chunk_layouts[int(chunk_index)] = (int(emitted_h3), int(emitted_vsr))
            floor = max(0, int(chunk_index) - self._splice_ring_chunks - 2)
            for k in [k for k in self._chunk_layouts if k < floor]:
                del self._chunk_layouts[k]

    def accept_batch(self, rewind_seq, chunk_index, new_committed_frames, *, force=False):
        with self.lock:
            if rewind_seq != self._rewind_seq:
                return False
            if force or new_committed_frames > self._committed_frames:
                self._committed_frames = new_committed_frames
                self._committed_chunk = chunk_index
                self._min_rollback_chunk = chunk_index + self.rewind_chunk_offset
            return True

    def consume_rollback(self):
        with self.lock:
            chunk = self._pending_rollback_chunk
            self._pending_rollback_chunk = None
            return chunk

    def consume_splice(self, rewind_seq):
        with self.lock:
            spec = self._pending_splice
            if spec is not None and spec.rewind_seq == rewind_seq:
                self._pending_splice = None
                return spec
            return None

    def _reset_resampler_at(self, rewind_sample):
        rate = self.format.sample_rate
        self.original.truncate(rewind_sample)
        period = rate // math.gcd(rate, AUDIO_SAMPLE_RATE)
        prime = rewind_sample if rewind_sample < 240 else 240 + (rewind_sample % period)
        self.resampler = av.AudioResampler(format="fltp", layout="stereo", rate=AUDIO_SAMPLE_RATE)
        prime_out = 0
        if prime:
            zeros = np.zeros((self.format.channels, prime), dtype=np.float32)
            frame = av.AudioFrame.from_ndarray(
                zeros, format="fltp", layout="mono" if self.format.channels == 1 else "stereo"
            )
            frame.pts = 0
            frame.sample_rate = rate
            frame.time_base = Fraction(1, rate)
            for out in self.resampler.resample(frame):
                prime_out += out.samples
        target_model_end = max(self.model.start, (rewind_sample - prime) * AUDIO_SAMPLE_RATE // rate + prime_out)
        self.model.truncate(target_model_end)

    def _rewind_state_to_chunk_locked(self, r):
        rate = self.format.sample_rate
        self.index = r
        if r == 0:
            self.encoded = 0
            self.processed = 0
        else:
            self.encoded = self._lookahead_end(r - 1)
            prev_stop = _audio_end(r * self.chunk_size)
            self.processed = prev_stop * rate // AUDIO_TOKENS_PER_SECOND
        self._pending_rollback_chunk = r
        self._rewind_seq += 1

    def _try_speech_splice_locked(self, silence_guard):
        if not self.supports_splice or self._playback_cursor is None or self._committed_frames <= 0:
            return None
        t_play = float(self._playback_cursor())
        target_pose = math.ceil((t_play + self.splice_lead_s) * FPS)
        if math.ceil((t_play + 0.55) * FPS) >= self._committed_frames - 4:
            return None
        rate = self.format.sample_rate
        best = None
        for r in range(1, self.index + 1):
            layout = self._chunk_layouts.get(r - self.rewind_chunk_offset)
            if layout is None:
                continue
            emitted_h3, emitted_vsr = layout
            out_vsr = emitted_vsr + self._output_frame_delta
            if out_vsr > target_pose and best is not None:
                continue
            rewind_sample = self._chunk_rewind_sample(r)
            if rewind_sample < silence_guard or rewind_sample < self.original.start or rewind_sample >= self.original.end:
                continue
            chunk_start_sample = _audio_end(r * self.chunk_size) * rate // AUDIO_TOKENS_PER_SECOND
            min_origin_frame = max(
                emitted_h3,
                emitted_vsr,
                math.ceil(chunk_start_sample * FPS / rate),
                math.ceil(silence_guard * FPS / rate),
            )
            speech_frame = max(
                math.ceil(rewind_sample * FPS / rate),
                min_origin_frame + self.splice_interp_frames,
            )
            model_origin_frame = speech_frame - self.splice_interp_frames
            skip_vsr = model_origin_frame - emitted_vsr
            skip_h3 = model_origin_frame - emitted_h3
            if skip_vsr < 0 or skip_h3 < 0:
                continue
            best = (r, rewind_sample, model_origin_frame, speech_frame, skip_vsr, skip_h3)
        if best is None:
            return None
        r, rewind_sample, model_origin_frame, speech_frame, skip_vsr, skip_h3 = best
        self._reset_resampler_at(rewind_sample)
        speech_sample = round(speech_frame * rate / FPS)
        pad_samples = max(0, speech_sample - rewind_sample)
        if pad_samples:
            zeros = np.zeros((self.format.channels, pad_samples), dtype=np.float32)
            frame = av.AudioFrame.from_ndarray(
                zeros, format="fltp", layout="mono" if self.format.channels == 1 else "stereo"
            )
            frame.pts = rewind_sample
            frame.sample_rate = rate
            frame.time_base = Fraction(1, rate)
            self._collect(self.resampler.resample(frame))
            self.original.append(torch.from_numpy(zeros))
        self._rewind_state_to_chunk_locked(r)
        self.required = max(self.processed, speech_sample)
        spec = SpliceSpec(
            rewind_seq=self._rewind_seq,
            cut_frame=target_pose,
            rollback_chunk=r,
            skip_vsr=skip_vsr,
            skip_h3=skip_h3,
            interp_frames=self.splice_interp_frames,
            model_origin_sample=round(model_origin_frame * rate / FPS),
            speech_sample=speech_sample,
            reason="speech",
        )
        self._pending_splice = spec
        return speech_sample, spec

    def request_prompt_splice(self):
        with self.lock:
            if not self.supports_splice or self.eof or self._playback_cursor is None or self._committed_frames <= 0:
                return False
            t_play = float(self._playback_cursor())
            if math.ceil((t_play + 0.55) * FPS) >= self._committed_frames - 4:
                return False
            rate = self.format.sample_rate
            idle_silence = self._silence_tail_start is not None
            silence_guard = (
                (0 if self._silence_tail_start == 0 else self._silence_tail_start + 64)
                if idle_silence
                else self.original.end
            )
            target_pose = math.ceil((t_play + self.splice_lead_s) * FPS)
            target_locked = math.ceil((t_play + max(self.splice_lead_s, 1.70)) * FPS)
            chosen = None
            for r in range(1, self.index + 1):
                layout = self._chunk_layouts.get(r - self.rewind_chunk_offset)
                if layout is None:
                    continue
                emitted_h3, emitted_vsr = layout
                chunk_start_sample = _audio_end(r * self.chunk_size) * rate // AUDIO_TOKENS_PER_SECOND
                rewind_sample = self._chunk_rewind_sample(r)
                if rewind_sample < self.original.start or rewind_sample >= self.original.end:
                    continue
                if idle_silence:
                    out_vsr = emitted_vsr + self._output_frame_delta
                    if out_vsr > target_pose and chosen is not None:
                        continue
                    model_origin_frame = max(
                        emitted_h3,
                        emitted_vsr,
                        math.ceil(chunk_start_sample * FPS / rate),
                        math.ceil(silence_guard * FPS / rate),
                    )
                    model_origin_sample = round(model_origin_frame * rate / FPS)
                    if model_origin_sample >= self.original.end:
                        continue
                    skip_vsr = model_origin_frame - emitted_vsr
                    skip_h3 = model_origin_frame - emitted_h3
                    if skip_vsr < 0 or skip_h3 < 0:
                        continue
                    chosen = (r, target_pose, model_origin_frame, skip_vsr, skip_h3, "prompt_idle")
                else:
                    model_origin_frame = max(
                        emitted_h3,
                        emitted_vsr,
                        math.ceil(chunk_start_sample * FPS / rate),
                        math.floor(rewind_sample * FPS / rate),
                    )
                    out_origin = model_origin_frame + self._output_frame_delta
                    skip_vsr = model_origin_frame - emitted_vsr
                    skip_h3 = model_origin_frame - emitted_h3
                    if skip_vsr < 0 or skip_h3 < 0:
                        continue
                    if target_locked <= out_origin < self._committed_frames - 4:
                        chosen = (r, out_origin, model_origin_frame, skip_vsr, skip_h3, "prompt")
                        break
            if chosen is None:
                return False
            r, cut_frame, model_origin_frame, skip_vsr, skip_h3, reason = chosen
            self._rewind_state_to_chunk_locked(r)
            model_origin_sample = round(model_origin_frame * rate / FPS)
            self._pending_splice = SpliceSpec(
                rewind_seq=self._rewind_seq,
                cut_frame=cut_frame,
                rollback_chunk=r,
                skip_vsr=skip_vsr,
                skip_h3=skip_h3,
                interp_frames=self.splice_interp_frames,
                model_origin_sample=model_origin_sample,
                speech_sample=model_origin_sample,
                reason=reason,
            )
            return True

    def _rewind_silence_locked(self, rewind_epoch):
        self._pending_splice = None
        if self._silence_tail_start is None:
            rewind_sample = self.original.end
        else:
            silence_guard = 0 if self._silence_tail_start == 0 else self._silence_tail_start + 64
            spliced = self._try_speech_splice_locked(silence_guard)
            if spliced is not None:
                rewind_sample, _ = spliced
            else:
                r = self._min_rollback_chunk
                rewind_sample = self._chunk_rewind_sample(r)
                while rewind_sample < silence_guard and rewind_sample < self.original.end:
                    r += 1
                    rewind_sample = self._chunk_rewind_sample(r)
                if rewind_sample >= self.original.end:
                    rewind_sample = self.original.end
                else:
                    self._reset_resampler_at(rewind_sample)
                    if r < self.index:
                        self._rewind_state_to_chunk_locked(r)
                    self.required = max(self.processed, rewind_sample)
        self._epoch = rewind_epoch
        self._epoch_base = rewind_sample

    def request_window(self):
        with self.lock:
            if not self.eof:
                needed = self._lookahead_end(self.index) + self.context_steps
                rate = self.format.sample_rate
                required = (needed * rate + AUDIO_TOKENS_PER_SECOND - 1) // AUDIO_TOKENS_PER_SECOND
                if rate != AUDIO_SAMPLE_RATE:
                    required += rate // 200
                self.required = min(required, self.allowed_until_sample)
            else:
                self.required = self.original.end
            return self.credit()

    def credit(self):
        with self.lock:
            payload = {"allowed_until_sample": self.allowed_until_sample,
                       "required_until_sample": self.required,
                       "audio_lookahead_s": self.future_seconds,
                       "audio_lookahead_tokens": self.lookahead_tokens,
                       "audio_lookahead_chunks": self.lookahead_chunks,
                       "audio_context_s": self.context_steps / AUDIO_TOKENS_PER_SECOND}
            if self.supports_rewind:
                payload["epoch"] = self._epoch
                payload["epoch_base"] = self._epoch_base
            return payload

    def _collect(self, frames):
        for frame in frames:
            self.model.append(torch.from_numpy(frame.to_ndarray().copy()))

    def append(self, start, data, *, silence=False, rewind_epoch=0):
        with self.lock:
            if self.eof:
                raise ValueError("PCM append must follow the accepted sample clock")
            if self.supports_rewind:
                if rewind_epoch == self._epoch + 1:
                    if start != 0:
                        raise ValueError("New rewind epoch must start at sample 0")
                    self._rewind_silence_locked(rewind_epoch)
                elif rewind_epoch != self._epoch:
                    raise ValueError("Unexpected rewind_epoch for PCM packet")
                abs_start = self._epoch_base + start
            else:
                abs_start = start
            if abs_start != self.original.end:
                raise ValueError("PCM append must follow the accepted sample clock")
            value = self.format.decode(data)
            if abs_start + value.shape[-1] > self.allowed_until_sample:
                raise ValueError("PCM upload credit exceeded")
            frame = av.AudioFrame.from_ndarray(value.numpy(), format="fltp",
                                                layout="mono" if self.format.channels == 1 else "stereo")
            frame.pts = abs_start
            frame.sample_rate = self.format.sample_rate
            frame.time_base = Fraction(1, self.format.sample_rate)
            self._collect(self.resampler.resample(frame))
            self.original.append(value)
            if self.supports_rewind:
                if silence:
                    if self._silence_tail_start is None:
                        self._silence_tail_start = abs_start
                else:
                    self._silence_tail_start = None

    def end(self, sample_count, *, rewind_epoch=None):
        with self.lock:
            if self.supports_rewind and rewind_epoch is not None:
                if rewind_epoch != self._epoch:
                    raise ValueError("PCM end rewind_epoch does not match active epoch")
                expected = self._epoch_base + sample_count
            else:
                expected = sample_count
            if expected != self.original.end:
                raise ValueError("PCM end must match the accepted sample count")
            if not self.eof:
                self._collect(self.resampler.resample(None))
                self.eof = True

    def prepare(self):
        """Return one ready window, or None until more PCM arrives or the stream ends."""
        with self.lock:
            if self.supports_rewind and self._pending_rollback_chunk is not None:
                return None
            start = _audio_end(self.index * self.chunk_size)
            stop = _audio_end((self.index + 1) * self.chunk_size)
            encode_stop = self._lookahead_end(self.index)
            output_frames = None
            if self.eof:
                output_frames = math.ceil(self.original.end * FPS / self.format.sample_rate)
                if not output_frames:
                    return None
                frames = align_frames_up(output_frames)
                total_video = (frames - 5) // 17 * 5 + 2
                if self.index * self.chunk_size >= total_video:
                    return None
                total_audio = math.ceil(round(frames * AUDIO_SAMPLE_RATE / FPS) / HOP)
                if (self.index + 1) * self.chunk_size >= total_video:
                    stop = encode_stop = total_audio
                else:
                    encode_stop = min(encode_stop, total_audio)
            right = (encode_stop + self.context_steps) * HOP
            if self.model.end < right and not self.eof:
                return None
            left = max(0, self.encoded - self.context_steps) * HOP
            waveform = self.model.window(left, right)
            waveform = F.pad(waveform, (0, max(0, right-left-waveform.shape[-1])))
            rate = self.format.sample_rate
            native_start = start * rate // AUDIO_TOKENS_PER_SECOND
            native_stop = min(stop * rate // AUDIO_TOKENS_PER_SECOND, self.original.end)
            pcm = self.original.window(native_start, max(native_start, native_stop))
            result = AudioWindow(
                self.index, start, stop, encode_stop, waveform, pcm, self.eof, output_frames,
                rewind_seq=self._rewind_seq, pcm_start_sample=native_start,
            )
            self.index += 1
            self.encoded, self.processed = encode_stop, native_stop
            if self.supports_rewind:
                keep_chunk = (
                    min(self._min_rollback_chunk, max(0, self.index - self._splice_ring_chunks))
                    if self.supports_splice
                    else self._min_rollback_chunk
                )
                orig_floor, model_floor = self._retain_floors(keep_chunk)
                self.original.discard(min(native_stop, orig_floor))
                self.model.discard(min(max(0, encode_stop - self.context_steps) * HOP, model_floor))
                if not self.eof:
                    next_needed = self._lookahead_end(self.index) + self.context_steps
                    next_req = (next_needed * rate + AUDIO_TOKENS_PER_SECOND - 1) // AUDIO_TOKENS_PER_SECOND
                    if rate != AUDIO_SAMPLE_RATE:
                        next_req += rate // 200
                    self.required = min(max(self.required, next_req), self.allowed_until_sample)
            else:
                self.original.discard(native_stop)
                self.model.discard(max(0, encode_stop - self.context_steps) * HOP)
            return result
