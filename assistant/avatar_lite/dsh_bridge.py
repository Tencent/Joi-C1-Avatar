"""Bridge for the DSH overlay: H3 video stream plus TTS for replies produced by the DSH session.

Unlike :class:`avatar_lite.dialog.Dialog`, this bridge owns no LLM router and no
task queue.  The DSH Client submits the user's speech/transcript to the current
DSH session itself and sends the resulting assistant reply back here to be
spoken through H3.
"""

import array
import asyncio
from collections import deque
from contextlib import suppress
import logging
import math
import random
import re
import time

from .voice import AudioPipe, FRAME_BYTES
from .h3_prompt import DEFAULT_IDLE_MOTIONS, compose


log = logging.getLogger(__name__)
SAMPLE_RATE = 24000
BLOCK = 17000
FIRST_CLAUSE = re.compile(r'^([^，,；;：:。！？!?\n]{4,}[，,；;：:])(.+)$')

# 向后兼容别名：默认待机微动作池统一定义在 h3_prompt.DEFAULT_IDLE_MOTIONS
IDLE_MOTIONS = DEFAULT_IDLE_MOTIONS

# 桌面操控（操作电脑）触发时的固定四段式连续动作：先放下双手 → 双手拿起平板 → 抬起右手点击操作 → 收起平板移出画面
GUI_USE_MOTION_STEPS = (
    ('先把双手完全放下到身前桌下，离开脸颊，姿态放松', 1.6),
    ('双手从桌下拿起一个平板电脑举到胸前，低头看向屏幕', 2.0),
    ('左手托稳平板电脑，明显抬高右手到平板上方，伸出食指多次向下点击和滑动平板屏幕', 2.8),
    ('把平板电脑完全放到桌子下方移出画面，空出双手，重新抬头看向镜头', 2.0),
)
GUI_USE_MOTION = GUI_USE_MOTION_STEPS[0][0]
GUI_USE_MOTION_DURATION_S = sum(dur for _, dur in GUI_USE_MOTION_STEPS)


def block_of(sample):
    return (sample + BLOCK // 2 - 1) // BLOCK


async def text_chunks(text, size=120):
    """Split a reply into TTS-sized sentences; break a long opening sentence at its first clause."""
    first = True
    for part in re.findall(r'[^。！？!?\n]+[。！？!?]?|\n+', text):
        part = part.strip()
        if first and len(part) > 12:
            if match := FIRST_CLAUSE.match(part):
                head, tail = match.group(1).strip(), match.group(2).strip()
                if head:
                    yield head
                    first = False
                part = tail
        while len(part) > size:
            yield part[:size]
            first = False
            part = part[size:]
        if part:
            yield part
            first = False


def compact_spoken(text, limit=120):
    """Fallback spoken summary when the model summarizer is unavailable."""
    text = ' '.join(text.split())
    if len(text) <= limit:
        return text
    result = ''
    for sentence in re.split(r'(?<=[。！？!?])', text):
        if len(result) + len(sentence) > limit:
            break
        result += sentence
    result = result.strip() or text[:limit].strip()
    return result + ('…' if len(result) < len(text) and not result.endswith(('。', '！', '？', '!', '?')) else '')


class _LeadingSilenceTrimmer:
    """Trim dead leading silence from the first TTS utterance while keeping a short onset pad."""

    def __init__(self, sample_rate=SAMPLE_RATE, *, threshold_rms=200.0, pad_ms=25, window_ms=10, max_trim_ms=450):
        self.win_bytes = max(2, int(sample_rate * window_ms / 1000) * 2)
        self.pad_bytes = max(0, int(sample_rate * pad_ms / 1000) * 2)
        self.max_trim_bytes = max(self.win_bytes, int(sample_rate * max_trim_ms / 1000) * 2)
        self.threshold_rms = float(threshold_rms)
        self._buf = bytearray()
        self._pad = bytearray()
        self.trimmed_bytes = 0
        self.done = False

    def _window_rms(self, chunk):
        samples = array.array('h')
        samples.frombytes(chunk)
        if not samples:
            return 0.0
        return math.sqrt(sum(s * s for s in samples) / len(samples))

    def feed(self, data: bytes) -> bytes:
        if not data:
            return b''
        if self.done:
            return data
        self._buf.extend(data)
        while len(self._buf) >= self.win_bytes:
            win = bytes(self._buf[:self.win_bytes])
            rms = self._window_rms(win)
            if rms >= self.threshold_rms or self.trimmed_bytes >= self.max_trim_bytes:
                self.done = True
                out = bytes(self._pad) + bytes(self._buf)
                self._pad.clear()
                self._buf.clear()
                return out
            del self._buf[:self.win_bytes]
            self.trimmed_bytes += len(win)
            self._pad.extend(win)
            if len(self._pad) > self.pad_bytes:
                overflow = len(self._pad) - self.pad_bytes
                del self._pad[:overflow]
        return b''

    def flush(self) -> bytes:
        if self.done:
            return b''
        self.done = True
        out = bytes(self._pad) + bytes(self._buf)
        self._pad.clear()
        self._buf.clear()
        return out


class SpeechStream:
    """Streaming text queue pushed by FrontDesk directly into DshAvatar TTS."""

    def __init__(self, speech_id, first_chunk='', motion=''):
        self.speech_id = speech_id
        self.motion = ' '.join((motion or '').split())[:80]
        self._on_motion = None
        self._queue = asyncio.Queue()
        self._parts = []
        self.closed = False
        self.aborted = False
        self.full_text = ''
        if first_chunk:
            self.push(first_chunk)

    def set_motion(self, motion):
        cleaned = ' '.join((motion or '').split())[:80]
        if not cleaned or cleaned == self.motion:
            return False
        self.motion = cleaned
        if callable(self._on_motion):
            self._on_motion(cleaned)
        return True

    def push(self, chunk):
        if self.closed or self.aborted:
            return False
        text = ' '.join((chunk or '').split())
        if not text:
            return False
        self._parts.append(text)
        self._queue.put_nowait(text)
        return True

    def finish(self, full_text='', motion=''):
        if motion:
            self.set_motion(motion)
        if self.closed:
            return
        self.closed = True
        self.full_text = ' '.join((full_text or '').split()) or ' '.join(self._parts)
        self._queue.put_nowait(None)

    def abort(self):
        self.aborted = True
        if not self.closed:
            self.closed = True
            self._queue.put_nowait(None)

    async def get_chunk(self):
        try:
            item = await asyncio.wait_for(self._queue.get(), 25.0)
        except asyncio.TimeoutError:
            return None
        if item is None or self.aborted:
            return None
        return item

    def drain_ready(self):
        """Drain any chunks already queued without waiting; returns (chunks, ended)."""
        items = []
        ended = self.aborted
        while True:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item is None:
                ended = True
                break
            items.append(item)
        return items, ended

    async def chunks(self):
        while True:
            item = await self.get_chunk()
            if item is None:
                return
            yield item

    @property
    def preview_text(self):
        return self.full_text or ' '.join(self._parts)


class DshAvatar:
    """One H3 stream with a serial speaker queue."""

    def __init__(self, send, ds, h3, base_prompt, endpoint=None, persona='', *, audio_lead_s=0.8,
                 stall_release_s=0.5, idle_motion_interval_s=18.0, idle_motion_duration_s=3.5,
                 speech_motion_duration_s=3.5, motion_cooldown_s=12.0, idle_motions=None,
                 local_asr=None, asr_mode_fn=None, on_vad_end=None, on_user_text=None):
        self.send, self.ds, self.h3, self.base_prompt = send, ds, h3, base_prompt
        self.persona = (persona or '').strip()
        self.local_asr = local_asr
        self.asr_mode_fn = asr_mode_fn
        self.on_vad_end = on_vad_end
        self.on_user_text = on_user_text
        self.audio_lead_s = max(0.2, float(audio_lead_s))
        self.stall_release_s = max(0.05, float(stall_release_s))
        self.idle_motion_interval_s = max(0.0, float(idle_motion_interval_s))
        self.idle_motion_duration_s = max(1.0, float(idle_motion_duration_s))
        self.speech_motion_duration_s = max(1.0, float(speech_motion_duration_s))
        self.motion_cooldown_s = max(0.0, float(motion_cooldown_s))
        if idle_motions is None:
            self.idle_motions = tuple(DEFAULT_IDLE_MOTIONS)
        else:
            self.idle_motions = tuple(
                cleaned for item in idle_motions
                if (cleaned := ' '.join(str(item or '').split())[:80])
            )
        self._idle_motion = ''
        self._idle_motion_until_s = 0.0
        self._motion_queue = deque()
        self._pending_motion = ''
        self._pending_motion_duration_s = self.speech_motion_duration_s
        self._speech_motion = ''
        self._speech_motion_until_s = 0.0
        self._speech_motion_from_sample = None
        self._speech_motion_dur_s = 0.0
        self._speech_motion_anchored = False
        self._next_idle_motion_s = self.idle_motion_interval_s
        self._last_idle_motion = ''
        self._last_motion_at_s = -1e9
        self.played = 0.0
        self.pipe = None
        self.jobs = asyncio.Queue()
        self.current = None
        self.tts_task = None
        self.cancel_current = False
        self._interrupted_job = None
        self._closing = False
        self.endpoint = endpoint
        self.pending_pcm = bytearray()
        self.mic_suspended = False
        self.asr_tasks = set()
        self.last_block = 0
        self.motion = ''
        self._speech_ready = asyncio.Event()
        self._speak_t0 = 0.0
        self._speak_id = ''
        self._speak_first_logged = False
        self.last_speech_end_sample = 0
        self._mic_ignore_until = 0.0
        self._mic_logged = False
        self._active_stream = None
        self.interrupt_seq = 0

    @property
    def is_speaking(self):
        if self.current is not None or not self.jobs.empty():
            return True
        if self.last_speech_end_sample > 0 and self.played < self.last_speech_end_sample / SAMPLE_RATE - 0.15:
            return True
        return False

    def flow(self, consumed, buffered, paused):
        if not all(type(value) in (int, float) and math.isfinite(value) for value in (consumed, buffered)):
            return
        self.played = max(self.played, min(float(consumed), self.h3.received_until_s))
        self.h3.update_consumption(self.played, buffered, bool(paused))

    def trigger_motion(self, motion, *, duration_s=None):
        """Schedule an explicit one-shot motion (even without speech), auto-resetting after duration_s."""
        cleaned = ' '.join((motion or '').split())[:160]
        if not cleaned:
            return
        dur = max(1.0, float(duration_s if duration_s is not None else self.speech_motion_duration_s))
        self._motion_queue.clear()
        self._pending_motion = cleaned
        self._pending_motion_duration_s = dur
        self._speech_ready.set()
        log.info('dsh.motion.trigger duration_s=%.2f motion=%r', dur, cleaned)

    def trigger_motion_sequence(self, steps):
        """Schedule a multi-phase explicit motion sequence (each phase sent as its own prompt_update)."""
        normalized = []
        for item in steps or ():
            if not isinstance(item, (tuple, list)) or len(item) < 2:
                continue
            cleaned = ' '.join((item[0] or '').split())[:160]
            if cleaned:
                normalized.append((cleaned, max(1.0, float(item[1]))))
        if not normalized:
            return
        self._motion_queue.clear()
        first_motion, first_dur = normalized[0]
        for rest in normalized[1:]:
            self._motion_queue.append(rest)
        self._pending_motion = first_motion
        self._pending_motion_duration_s = first_dur
        self._speech_ready.set()
        log.info('dsh.motion.sequence phases=%d total_s=%.2f first=%r',
                 len(normalized), sum(d for _, d in normalized), first_motion)

    def speak(self, speech_id, text, motion='', summarize=False):
        if hasattr(self.ds, 'warm_tts'):
            self.ds.warm_tts()
        self.jobs.put_nowait((speech_id, text, motion, summarize))

    def start_speech_stream(self, speech_id, first_chunk='', motion=''):
        if hasattr(self.ds, 'warm_tts'):
            self.ds.warm_tts()
        stream = SpeechStream(speech_id, first_chunk=first_chunk, motion=motion)
        self.jobs.put_nowait((speech_id, stream, stream.motion, False))
        return stream

    def _reset_mic_state(self):
        if self.endpoint is not None:
            self.endpoint.reset()
        self.pending_pcm.clear()
        self.mic_suspended = False
        self._mic_logged = False

    async def reset_mic(self):
        for task in list(self.asr_tasks):
            task.cancel()
        self.asr_tasks.clear()
        self._reset_mic_state()

    async def mic(self, data):
        if self.endpoint is None or self.mic_suspended or not data:
            return
        if time.monotonic() < self._mic_ignore_until:
            return
        if len(data) > 8192 or len(data) % 2:
            return
        if not self._mic_logged:
            self._mic_logged = True
            try:
                samples = array.array('h')
                samples.frombytes(data)
                rms = math.sqrt(sum(s * s for s in samples) / max(1, len(samples))) / 32768.0
            except Exception:
                rms = 0.0
            log.info('dsh.mic.first_frame bytes=%d rms=%.4f played_s=%.2f', len(data), rms, self.played)
        self.pending_pcm.extend(data)
        while len(self.pending_pcm) >= FRAME_BYTES:
            frame = bytes(self.pending_pcm[:FRAME_BYTES])
            del self.pending_pcm[:FRAME_BYTES]
            event, pcm = self.endpoint.push(frame)
            if event == 'start':
                log.info('dsh.vad.start played_s=%.2f received_s=%.2f', self.played, self.h3.received_until_s)
                await self.send('input.speech_started')
            elif event == 'end':
                log.info('dsh.vad.end audio_ms=%d', len(pcm) // 32)
                if hasattr(self.ds, 'warm_tts'):
                    self.ds.warm_tts()
                if callable(self.on_vad_end):
                    try:
                        self.on_vad_end()
                    except Exception:
                        pass
                self.mic_suspended = True
                self.pending_pcm.clear()
                await self.send('input.processing')
                task = asyncio.create_task(self._recognize(pcm))
                self.asr_tasks.add(task)
                task.add_done_callback(self.asr_tasks.discard)
                break

    async def _recognize(self, pcm):
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        asr_source = 'remote'
        try:
            mode = (self.asr_mode_fn() if callable(self.asr_mode_fn) else 'auto') or 'auto'
            if mode in ('auto', 'local') and self.local_asr is not None and self.local_asr.ready:
                try:
                    text = (await self.local_asr.transcribe(pcm)).strip()
                    asr_source = 'local'
                except Exception as exc:
                    if mode == 'local':
                        raise
                    log.warning('dsh.asr.local_fallback err=%r', exc)
                    text = (await self.ds.asr(pcm)).strip()
            else:
                text = (await self.ds.asr(pcm)).strip()
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception('DSH Avatar 语音识别失败')
            try:
                await self.send('input.error', message='语音识别失败，请再试一次。')
            except Exception:
                pass
            self._reset_mic_state()
            return
        log.info('dsh.asr.done via=%s ms=%d chars=%d text=%s', asr_source, int((loop.time() - t0) * 1000), len(text), text)
        if not text:
            try:
                await self.send('input.empty')
            except Exception:
                pass
            self._reset_mic_state()
            return
        if hasattr(self.ds, 'warm_tts'):
            self.ds.warm_tts()
        if callable(self.on_user_text):
            try:
                handled = await self.on_user_text(text)
            except Exception:
                log.warning('dsh.asr.on_user_text_failed', exc_info=True)
                handled = False
            if handled:
                self._reset_mic_state()
                return
        await self.send('user.text', text=text)

    async def interrupt(self, *, reset_mic=True):
        """Stop the current and queued speech immediately; already-sent H3 audio is muted client-side until end_s."""
        pipe = self.pipe
        end_sample = max(
            (pipe.end_sample or 0) if pipe is not None else 0,
            self.last_speech_end_sample,
        )
        end_s = end_sample / SAMPLE_RATE if end_sample > 0 and end_sample / SAMPLE_RATE > self.played + 0.05 else None
        log.info('dsh.interrupt reset_mic=%s end_s=%s played_s=%.2f',
                 reset_mic, f'{end_s:.2f}' if end_s is not None else 'none', self.played)
        self.interrupt_seq += 1
        self._motion_queue.clear()
        self._pending_motion = ''
        self._speech_motion = ''
        self._speech_motion_until_s = 0.0
        self._speech_motion_from_sample = None
        self._speech_motion_dur_s = 0.0
        self._speech_motion_anchored = False
        if self._active_stream is not None:
            self._active_stream.abort()
        if pipe is not None:
            pipe.pending.clear()
            while not pipe.data.empty():
                with suppress(asyncio.QueueEmpty):
                    pipe.data.get_nowait()
            pipe.finish()
            self.pipe = None
        current = self.current
        if not self._closing and current is not None and not current.done():
            self.cancel_current = True
            self._interrupted_job = current
            current.cancel()
        else:
            self.cancel_current = False
            self._interrupted_job = None
        while True:
            try:
                queued = self.jobs.get_nowait()
                if len(queued) >= 2 and isinstance(queued[1], SpeechStream):
                    queued[1].abort()
            except asyncio.QueueEmpty:
                break
        if reset_mic:
            for task in list(self.asr_tasks):
                task.cancel()
            self.asr_tasks.clear()
            self._reset_mic_state()
            self._mic_ignore_until = time.monotonic() + 0.55
        await self.send('speech.interrupted', end_s=end_s)

    def _silence_cap_s(self, extra_lead_s=0.0):
        # 优先使用服务端在 input.ready / input.credit 中返回的 required_until_sample，
        # 按需补静音、不预塞多余静音，最大化降低开口首字延迟。
        req = getattr(self.h3, 'required_until_sample', None)
        if type(req) in (int, float) and req >= 0:
            return req / SAMPLE_RATE
        # 旧实例不返回 required_until_sample 时，回落到启发式水位：
        # 既不把 input.credit 塞满，也不低于 committed_s + 0.5s 避免饿停 H3 出片。
        window_s = float(getattr(self.h3, 'window_s', 1.2))
        committed_s = self.h3.input_committed_until_sample / SAMPLE_RATE
        base = max(
            self.played + window_s + self.audio_lead_s,
            self.h3.received_until_s + self.audio_lead_s,
            committed_s + 0.5 if committed_s > 0 else 0.0,
        )
        return base + extra_lead_s

    async def feed(self):
        """Keep the H3 timeline moving with bounded silence and low-latency spoken PCM."""
        await self.h3.wait_input_ready(180)
        await self.send('audio.ready')
        loop = asyncio.get_running_loop()
        clock = loop.time()
        size = self.h3.packet_samples * 2
        silence = bytes(size)
        idle = True
        extra_lead_s = 0.0
        last_received = self.h3.received_until_s
        decay_mark = last_received
        throttle_since = None
        while not self.h3.done.is_set():
            now = loop.time()
            if self.h3.received_until_s > last_received + 1e-4:
                last_received = self.h3.received_until_s
                throttle_since = None
                # H3 预热完成并稳定出片后，逐步把 extra_lead_s 衰减回 0，避免永久残留额外延迟
                if extra_lead_s > 0.0 and last_received - decay_mark >= 1.5:
                    extra_lead_s = max(0.0, round(extra_lead_s - 0.2, 2))
                    decay_mark = last_received
                elif extra_lead_s == 0.0:
                    decay_mark = last_received
            pipe = self.pipe
            has_speech = bool(pipe and pipe.has_data)
            if not has_speech:
                idle = True
                flushing_speech = bool(
                    pipe and pipe.end_sample is not None
                    and self.h3.received_until_s < pipe.end_sample / SAMPLE_RATE
                )
                cap_s = self._silence_cap_s(extra_lead_s)
                sent_s = self.h3.samples_sent / SAMPLE_RATE
                if not flushing_speech and sent_s >= cap_s:
                    # 服务端精确给出 required_until_sample 时直接听服务端调度，不再用 stall_release 盲目拉高静音前瞻
                    if getattr(self.h3, 'required_until_sample', None) is not None:
                        self._speech_ready.clear()
                        with suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(self._speech_ready.wait(), 0.025)
                        clock = max(clock, loop.time())
                        continue
                    if throttle_since is None:
                        throttle_since = now
                    # 首帧/冷启动期间（received_until_s < 1.0）放宽等待，避免热身期间把 extra_lead_s 连续推高
                    wait_limit = self.stall_release_s * 3 if self.h3.received_until_s < 1.0 else self.stall_release_s
                    if now - throttle_since >= wait_limit:
                        extra_lead_s = min(extra_lead_s + 0.4, 2.0)
                        decay_mark = self.h3.received_until_s
                        throttle_since = None
                        log.info('dsh.feed.silence_stall_release sent_s=%.2f received_s=%.2f played_s=%.2f cap_s=%.2f extra_lead_s=%.2f',
                                 sent_s, self.h3.received_until_s, self.played, cap_s, extra_lead_s)
                    else:
                        self._speech_ready.clear()
                        with suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(self._speech_ready.wait(), 0.025)
                        clock = max(clock, loop.time())
                        continue
                else:
                    throttle_since = None
                delay = clock - loop.time()
                if delay > 0:
                    pipe_has_early_motion = bool(
                        pipe and pipe.motion and not getattr(pipe, '_motion_sent', False)
                    )
                    if not pipe_has_early_motion and not self._pending_motion:
                        self._speech_ready.clear()
                        # Re-check immediately after clear() to avoid missing a concurrent on_ready/motion wake-up
                        pipe = self.pipe
                        has_speech = bool(pipe and pipe.has_data)
                        pipe_has_early_motion = bool(
                            pipe and pipe.motion and not getattr(pipe, '_motion_sent', False)
                        )
                        if not has_speech and not pipe_has_early_motion and not self._pending_motion:
                            with suppress(asyncio.TimeoutError):
                                await asyncio.wait_for(self._speech_ready.wait(), delay)
                            pipe = self.pipe
                            has_speech = bool(pipe and pipe.has_data)
                            pipe_has_early_motion = bool(
                                pipe and pipe.motion and not getattr(pipe, '_motion_sent', False)
                            )
                            if not has_speech and not pipe_has_early_motion and not self._pending_motion and loop.time() < clock:
                                continue
            else:
                throttle_since = None
                if not idle:
                    delay = clock - loop.time()
                    if delay > 0:
                        await asyncio.sleep(delay)
            # The panel may sit open on its still first frame before the user
            # engages. H3 stops granting input credit while the client is not
            # consuming media, so wait indefinitely here instead of treating a
            # quiet, unengaged panel as a broken H3 connection.
            await self.h3.wait_credit(self.h3.packet_samples)
            pipe = self.pipe
            if pipe and pipe.has_data and not pipe.eof and pipe.buffered_bytes() < size:
                pipe.ready.clear()
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(pipe.ready.wait(), 0.008)
            start = self.h3.samples_sent
            start_s = start / SAMPLE_RATE
            if self._speech_motion and not self._speech_motion_anchored and self._speech_motion_from_sample is not None:
                applied_list = getattr(self.h3, 'applied', None)
                if applied_list:
                    for ev in reversed(applied_list):
                        if ev.get('from_sample') == self._speech_motion_from_sample:
                            eff = ev.get('effective_at_s')
                            if isinstance(eff, (int, float)):
                                anchored_until = float(eff) + self._speech_motion_dur_s
                                if anchored_until > self._speech_motion_until_s:
                                    self._speech_motion_until_s = anchored_until
                                    if pipe is not None and getattr(pipe, '_motion_from_sample', None) == self._speech_motion_from_sample:
                                        pipe._motion_until_s = anchored_until
                            self._speech_motion_anchored = True
                            break
            has_applied_channel = isinstance(getattr(self.h3, 'applied', None), list)
            waiting_apply = (
                bool(self._speech_motion)
                and has_applied_channel
                and not self._speech_motion_anchored
                and start_s < self._speech_motion_until_s + 3.0
            )
            speech_motion_active = bool(self._speech_motion) and (start_s < self._speech_motion_until_s or waiting_apply)
            if self._speech_motion and not speech_motion_active and self._motion_queue and not self._pending_motion:
                next_motion, next_dur = self._motion_queue.popleft()
                self._pending_motion = next_motion
                self._pending_motion_duration_s = next_dur
            pcm = pipe.packet(size) if pipe else b''
            has_speech_motion = bool(
                pipe and pipe.motion and (not getattr(pipe, '_motion_sent', False) or pcm or pipe.end_sample is not None)
            )
            in_cooldown = (start_s - self._last_motion_at_s) < self.motion_cooldown_s
            is_explicit_motion = False
            explicit_duration_s = self.speech_motion_duration_s
            if self._pending_motion:
                # 独立显式动作（例如操作电脑触发的三段式平板操作），不依赖语音播报，
                # 优先级高于待机微动作，每段等服务端生效并按指定时长走完后再无缝切换下一段或复位。
                desired = self._pending_motion
                is_explicit_motion = True
                explicit_duration_s = self._pending_motion_duration_s
                if desired == self.motion:
                    self._speech_motion = desired
                    self._speech_motion_until_s = max(self._speech_motion_until_s, start_s + explicit_duration_s)
                    self._pending_motion = ''
                self._idle_motion = ''
                self._idle_motion_until_s = 0.0
                self._next_idle_motion_s = max(self._next_idle_motion_s, start_s + self.idle_motion_interval_s)
            elif has_speech_motion:
                # 前台模型显式输出的动作（如“挥手打招呼，随后自然放下手”）不受冷却期限制；
                # 发出后严格按 speech_motion_duration_s（默认 3.5s）到期，到期立刻切回默认保持句，
                # 防止长台词或 _wait_played 阶段把 0~3.5s 动作循环触发多次。
                motion_sent = bool(getattr(pipe, '_motion_sent', False))
                motion_until = float(getattr(pipe, '_motion_until_s', 0.0) or 0.0)
                if not motion_sent and pipe.motion == self.motion and self._speech_motion_until_s > 0.0:
                    pipe._motion_sent = True
                    pipe._motion_until_s = self._speech_motion_until_s
                    motion_sent = True
                    motion_until = self._speech_motion_until_s
                if not motion_sent or start_s < motion_until or (waiting_apply and pipe.motion == self._speech_motion):
                    desired = pipe.motion
                    is_explicit_motion = True
                    if not motion_sent:
                        self._motion_queue.clear()
                else:
                    desired = ''
                self._idle_motion = ''
                self._idle_motion_until_s = 0.0
                self._next_idle_motion_s = max(self._next_idle_motion_s, start_s + self.idle_motion_interval_s)
            elif speech_motion_active:
                # 短语音播完或独立动作进行中，继续保持到到期再切下一段或默认句，避免截断收尾动作
                desired = self._speech_motion
                is_explicit_motion = True
            else:
                if self._speech_motion:
                    self._speech_motion = ''
                    self._speech_motion_until_s = 0.0
                if self._idle_motion:
                    if start_s < self._idle_motion_until_s:
                        desired = self._idle_motion
                    else:
                        self._idle_motion = ''
                        self._idle_motion_until_s = 0.0
                        self._next_idle_motion_s = start_s + self.idle_motion_interval_s
                        desired = ''
                elif (self.idle_motion_interval_s > 0
                      and self.idle_motions
                      and not in_cooldown
                      and not (pipe and (pcm or pipe.has_data))
                      and start_s >= self._next_idle_motion_s):
                    candidates = [m for m in self.idle_motions if m != self._last_idle_motion] or list(self.idle_motions)
                    picked = random.choice(candidates)
                    self._last_idle_motion = picked
                    self._idle_motion = picked
                    self._idle_motion_until_s = start_s + self.idle_motion_duration_s
                    desired = picked
                else:
                    desired = ''
            updates = ()
            pos = max(start, self.h3.input_committed_until_sample, self.last_block * BLOCK + BLOCK // 2 + 1)
            if desired != self.motion and pos < start + size // 2:
                dur = explicit_duration_s if is_explicit_motion else self.idle_motion_duration_s
                updates = [(pos, compose(self.base_prompt, desired, duration_s=dur))]
            if pipe is not None and pcm:
                pipe.in_flight = True
            payload = pcm.ljust(size, b'\x00') if pcm else silence
            await self.h3.append_audio(payload, updates)
            if updates:
                prev_motion = self.motion
                self.last_block, self.motion = block_of(pos), desired
                if desired:
                    self._last_motion_at_s = pos / SAMPLE_RATE
                if is_explicit_motion and desired:
                    until_s = (pos / SAMPLE_RATE) + explicit_duration_s
                    self._speech_motion = desired
                    self._speech_motion_until_s = until_s
                    self._speech_motion_from_sample = pos
                    self._speech_motion_dur_s = explicit_duration_s
                    self._speech_motion_anchored = False
                    if self._pending_motion == desired:
                        self._pending_motion = ''
                    if pipe is not None and desired == pipe.motion:
                        pipe._motion_sent = True
                        pipe._motion_until_s = until_s
                        pipe._motion_from_sample = pos
                elif not desired:
                    self._speech_motion = ''
                    self._speech_motion_until_s = 0.0
                    self._speech_motion_from_sample = None
                    self._speech_motion_dur_s = 0.0
                    self._speech_motion_anchored = False
                log.info('dsh.h3.prompt_update id=%s from_s=%.3f start_s=%.3f played_s=%.2f received_s=%.2f has_pcm=%s prev_motion=%r motion=%r',
                         self._speak_id or '-', pos / SAMPLE_RATE, start / SAMPLE_RATE,
                         self.played, self.h3.received_until_s, bool(pcm), prev_motion, desired)
            if pipe is not None and pcm:
                if not self._speak_first_logged and self._speak_t0:
                    self._speak_first_logged = True
                    start_s = start / SAMPLE_RATE
                    log.info('dsh.feed.first_speech id=%s ms=%d start_s=%.2f played_s=%.2f received_s=%.2f lead_s=%.2f',
                             self._speak_id, int((loop.time() - self._speak_t0) * 1000),
                             start_s, self.played, self.h3.received_until_s, start_s - self.played)
                pipe.end_sample = start + len(pcm) // 2
                self.last_speech_end_sample = max(self.last_speech_end_sample, pipe.end_sample)
                pipe.in_flight = False
            step_s = len(payload) / 2 / SAMPLE_RATE
            now = loop.time()
            woke_from_idle = bool(pcm) and idle
            idle = not bool(pcm)
            clock = (now + step_s) if (woke_from_idle and now < clock) else max(clock + step_s, now)
        await self.h3.wait_done()

    async def _wait_played(self, pipe):
        loop = asyncio.get_running_loop()
        last_played = self.played
        last_progress = loop.time()
        while not self.h3.done.is_set():
            end = pipe.end_sample
            fed_all = end is not None and not pipe.in_flight and not pipe.pending and pipe.data.empty()
            # 队列里已有下一条待播报语音（例如 ack 后紧跟桌面操控/任务结果）时，
            # 当前语音只要全部送进 H3 就立刻衔接下一条，省掉 ~4 秒空窗延迟，让播报和执行更同步。
            if fed_all and not self.jobs.empty():
                return
            if fed_all and self.played >= end / SAMPLE_RATE - 0.015:
                return
            if self.played > last_played + 1e-3:
                last_played = self.played
                last_progress = loop.time()
            elif (fed_all and pipe.eof and loop.time() - last_progress >= 12.0):
                log.warning('dsh.wait_played.stalled played_s=%.2f end_s=%.2f received_s=%.2f sent_s=%.2f',
                            self.played, end / SAMPLE_RATE, self.h3.received_until_s, self.h3.samples_sent / SAMPLE_RATE)
                return
            await asyncio.sleep(0.05)

    async def _speak(self, speech_id, text, motion='', summarize=False):
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        self._speak_t0 = t0
        self._speak_id = speech_id
        self._speak_first_logged = False
        pipe = AudioPipe(on_ready=self._speech_ready.set)
        self.pipe = pipe
        trimmer = _LeadingSilenceTrimmer(SAMPLE_RATE)
        produced = False
        pcm_bytes = 0
        raw_first_logged = False

        async def _emit_pcm(chunk):
            nonlocal produced, pcm_bytes
            if not chunk:
                return
            if not produced:
                log.info('dsh.tts.first_pcm id=%s ms=%d bytes=%d trimmed_ms=%d',
                         speech_id, int((loop.time() - t0) * 1000), len(chunk),
                         int(trimmer.trimmed_bytes / 2 / SAMPLE_RATE * 1000))
            produced = True
            pcm_bytes += len(chunk)
            await pipe.put(chunk)

        async def on_pcm(data):
            nonlocal raw_first_logged
            if not raw_first_logged:
                raw_first_logged = True
            out = trimmer.feed(data)
            if out:
                await _emit_pcm(out)

        if isinstance(text, SpeechStream):
            stream = text
            self._active_stream = stream
            chosen_motion = ' '.join((stream.motion or motion or '').split())[:80]
            pipe.motion = chosen_motion
            if chosen_motion:
                self._speech_ready.set()

            def _apply_late_motion(late_motion):
                pipe.motion = late_motion
                pipe._motion_sent = False
                pipe._motion_until_s = 0.0
                self._speech_ready.set()
                log.info('dsh.speak.motion_updated id=%s motion=%r', speech_id, late_motion)

            stream._on_motion = _apply_late_motion
            log.info('dsh.speak.start id=%s stream=True played_s=%.2f received_s=%.2f sent_s=%.2f motion=%r preview=%s',
                     speech_id, self.played, self.h3.received_until_s,
                     self.h3.samples_sent / SAMPLE_RATE, chosen_motion, stream.preview_text)
            await self.send('speech.started', id=speech_id, text=stream.preview_text, motion=chosen_motion,
                            start_s=round(self.h3.samples_sent / SAMPLE_RATE, 3))

            async def _single_chunk(chunk_text):
                yield chunk_text

            async def _run_pipelined_tts():
                first = await stream.get_chunk()
                if not first:
                    return
                ready_extra, ended = stream.drain_ready()
                head_text = ' '.join([first, *ready_extra]).strip()
                if ended:
                    # LLM 一次性吐完全文：走单条 TTS 连接，零拆句开销
                    await self.ds.tts(text_chunks(head_text), on_pcm)
                    return
                # DeepSeek TTS 需收到 finish_text 才开始吐首包 PCM：
                # 首句立刻独立发 finish_text 抢出首包音频，同时并行预热第二条连接并收集剩余句子。
                head_done = asyncio.Event()
                tail_buf = []
                tail_task = None
                head_task = asyncio.create_task(self.ds.tts(_single_chunk(head_text), on_pcm))
                # 让出一次事件循环使 head_task 先取走当前热连接，再立即预热下一条连接给尾段复用
                await asyncio.sleep(0)
                if hasattr(self.ds, 'warm_tts'):
                    self.ds.warm_tts()

                async def _on_tail_pcm(data):
                    if head_done.is_set():
                        await on_pcm(data)
                    else:
                        tail_buf.append(data)

                try:
                    tail_parts = []
                    while True:
                        nxt = await stream.get_chunk()
                        if nxt is None:
                            break
                        tail_parts.append(nxt)
                    tail_text = ' '.join(tail_parts).strip()
                    if tail_text and not stream.aborted:
                        tail_task = asyncio.create_task(self.ds.tts(text_chunks(tail_text), _on_tail_pcm))
                    await head_task
                    while tail_buf:
                        await on_pcm(tail_buf.pop(0))
                    head_done.set()
                    if tail_task is not None:
                        await tail_task
                finally:
                    for sub in (head_task, tail_task):
                        if sub is not None and not sub.done():
                            sub.cancel()
                    pending_subs = [s for s in (head_task, tail_task) if s is not None]
                    if pending_subs:
                        await asyncio.gather(*pending_subs, return_exceptions=True)

            tts = asyncio.create_task(_run_pipelined_tts())
            self.tts_task = tts
            try:
                await asyncio.wait_for(tts, 120)
                tail_flush = trimmer.flush()
                if tail_flush:
                    await _emit_pcm(tail_flush)
                pipe.finish()
                log.info('dsh.tts.done id=%s stream=True ms=%d pcm_bytes=%d', speech_id, int((loop.time() - t0) * 1000), pcm_bytes)
                if produced:
                    await asyncio.wait_for(self._wait_played(pipe), 180)
                final_text = stream.preview_text
                log.info('dsh.speak.done id=%s stream=True ms=%d end_s=%.2f played_s=%.2f chars=%d',
                         speech_id, int((loop.time() - t0) * 1000),
                         (pipe.end_sample or 0) / SAMPLE_RATE, self.played, len(final_text))
                await self.send('speech.done', id=speech_id, text=final_text)
            finally:
                stream._on_motion = None
                stream.abort()
                if self._active_stream is stream:
                    self._active_stream = None
                pipe.finish()
                if not tts.done():
                    tts.cancel()
                    await asyncio.gather(tts, return_exceptions=True)
                self.tts_task = None
                if self.pipe is pipe:
                    self.pipe = None
            return

        if summarize:
            spoken, generated_motion = await self._summary_reply(text)
            chosen_motion = generated_motion or motion
        else:
            spoken, chosen_motion = ' '.join((text or '').split()), motion
        spoken = spoken.strip()
        if not spoken:
            spoken = '收到。'
        chosen_motion = ' '.join((chosen_motion or '').split())[:80]
        pipe.motion = chosen_motion
        log.info('dsh.speak.start id=%s chars=%d summarize=%s played_s=%.2f received_s=%.2f sent_s=%.2f motion=%r text=%s',
                 speech_id, len(spoken), summarize, self.played, self.h3.received_until_s,
                 self.h3.samples_sent / SAMPLE_RATE, chosen_motion, spoken)
        await self.send('speech.started', id=speech_id, text=spoken, motion=chosen_motion,
                        start_s=round(self.h3.samples_sent / SAMPLE_RATE, 3))
        tts = asyncio.create_task(self.ds.tts(text_chunks(spoken), on_pcm))
        self.tts_task = tts
        try:
            await asyncio.wait_for(tts, 120)
            tail_flush = trimmer.flush()
            if tail_flush:
                await _emit_pcm(tail_flush)
            pipe.finish()
            log.info('dsh.tts.done id=%s ms=%d pcm_bytes=%d', speech_id, int((loop.time() - t0) * 1000), pcm_bytes)
            if produced:
                await asyncio.wait_for(self._wait_played(pipe), 180)
            log.info('dsh.speak.done id=%s ms=%d end_s=%.2f played_s=%.2f',
                     speech_id, int((loop.time() - t0) * 1000),
                     (pipe.end_sample or 0) / SAMPLE_RATE, self.played)
            await self.send('speech.done', id=speech_id, text=spoken)
        finally:
            pipe.finish()
            if not tts.done():
                tts.cancel()
                await asyncio.gather(tts, return_exceptions=True)
            self.tts_task = None
            if self.pipe is pipe:
                self.pipe = None

    async def _summary_reply(self, text):
        """Generate the spoken summary and motion for a DSH final reply."""
        if hasattr(self.ds, 'summary_motion'):
            try:
                summary, motion = await asyncio.wait_for(self.ds.summary_motion(text, self.persona), 25)
                summary = ' '.join((summary or '').split())
                motion = ' '.join((motion or '').split())[:80]
                if summary:
                    return summary[:600], motion
            except Exception:
                log.warning('DSH Avatar 摘要/动作失败，改用兜底文本', exc_info=True)
        return await self._spoken_text(text), ''

    async def _spoken_text(self, text):
        cleaned = ' '.join(text.split())
        if not cleaned:
            return ''
        if len(cleaned) <= 80 and '\n' not in text:
            return cleaned
        summary = ''
        try:
            if hasattr(self.ds, 'summary'):
                summary = await asyncio.wait_for(self.ds.summary(text), 15)
            summary = ' '.join((summary or '').split())
        except Exception:
            log.warning('DSH Avatar 摘要失败，改用截断文本', exc_info=True)
        if summary:
            return summary[:240]
        return compact_spoken(cleaned)

    async def worker(self):
        while not self._closing:
            speech_id, text, motion, summarize = await self.jobs.get()
            if self._closing:
                return
            self.cancel_current = False
            self._interrupted_job = None
            job = asyncio.create_task(self._speak(speech_id, text, motion, summarize))
            self.current = job
            try:
                await job
            except asyncio.CancelledError:
                task = asyncio.current_task()
                worker_cancelled = self._closing or (task is not None and getattr(task, 'cancelling', lambda: 0)() > 0)
                interrupted = self._interrupted_job is job or self.cancel_current
                self._interrupted_job = None
                self.cancel_current = False
                if not worker_cancelled and interrupted:
                    continue
                if not job.done():
                    job.cancel()
                    await asyncio.gather(job, return_exceptions=True)
                raise
            except Exception:
                log.exception('DSH Avatar 语音播报失败')
                try:
                    await self.send('speech.error', id=speech_id, message='语音播报失败，请查看服务日志。')
                except Exception:
                    pass
            finally:
                if self.current is job:
                    self.current = None
                if self._interrupted_job is job:
                    self._interrupted_job = None

    async def run(self, receive, *, on_release=None):
        workers = [asyncio.create_task(self.feed()), asyncio.create_task(self.worker()), asyncio.create_task(receive())]
        try:
            done, _ = await asyncio.wait(workers, return_when=asyncio.FIRST_COMPLETED)
            for job in done:
                job.result()
        finally:
            self._closing = True
            self.cancel_current = False
            self._interrupted_job = None
            if on_release is not None:
                on_release()
            for job in workers:
                job.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            current = self.current
            if current is not None and not current.done():
                current.cancel()
                await asyncio.gather(current, return_exceptions=True)
            tasks = list(self.asr_tasks)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if hasattr(self.h3, 'shutdown'):
                await self.h3.shutdown()
            else:
                with suppress(Exception):
                    await asyncio.wait_for(self.h3.stop(), 1)
                await self.h3.close()
