"""Pure-CPU audio-only session compatible with the H3Session interface.

Used when no H3 / JOI Avatar GPU WebSocket service is configured or when the
user switches to audio-only mode.  TTS PCM (24 kHz mono s16le) is streamed
directly over the DSH bridge WebSocket to the client's Web Audio player with
near-zero buffering latency while keeping VAD, local ASR, Mem0, FrontDesk, and
desktop computer use working identically.
"""

import array
import asyncio
import logging
import math
import time


log = logging.getLogger(__name__)


def _pcm_rms(pcm: bytes) -> float:
    if len(pcm) < 2:
        return 0.0
    samples = array.array('h')
    samples.frombytes(pcm[:len(pcm) - (len(pcm) % 2)])
    if not samples:
        return 0.0
    # Downsample stride for fast RMS estimation on 24 kHz packets
    stride = 4 if len(samples) >= 64 else 1
    acc = 0.0
    count = 0
    for idx in range(0, len(samples), stride):
        v = samples[idx] / 32768.0
        acc += v * v
        count += 1
    return round(min(1.0, math.sqrt(acc / max(1, count)) * 2.2), 4)


class AudioOnlySession:
    """Drop-in replacement for H3Session that emits raw 24 kHz PCM audio chunks."""

    is_audio_only = True

    def __init__(self, *, on_media=None, audio_rate=24000, clock=time.monotonic):
        self.url = 'audio-only://local'
        self.audio_rate = int(audio_rate)
        self.frame_bytes = 2
        self.packet_samples = self.audio_rate // 10
        self.on_media = on_media
        self.clock = clock
        self.window_s = 0.1
        self.max_window_s = 0.1
        self.session_id = 'audio-only'
        self.mime_type = f'audio/pcm; rate={self.audio_rate}; channels=1; format=s16le'
        self.init_segment = None
        self.config = {}

        # Setting required_until_sample=0 tells DshAvatar.feed() not to pad
        # idle silence packets and to wake immediately on incoming TTS audio.
        self.required_until_sample = 0
        self.input_committed_until_sample = 0
        self.audio_lookahead = {}
        self._samples = 0
        self._sequence = 0
        self.received_until_s = 0.0
        self._consumed_s = 0.0
        self._buffered_s = 0.0
        self._paused = False

        self.started = asyncio.Event()
        self.done = asyncio.Event()
        self.closed = False
        self.error = None
        self.applied = []

    @property
    def samples_sent(self):
        return self._samples

    async def connect(self):
        self.init_segment = b'pcm'
        # Non-zero received_until_s opens the server-side mic gate immediately.
        self.received_until_s = 0.05
        self.started.set()
        log.info('audio_only.connect rate=%d', self.audio_rate)
        if self.on_media is not None:
            await self.on_media({
                'type': 'audio.init',
                'sample_rate': self.audio_rate,
                'channels': 1,
                'format': 's16le',
            }, b'')

    def update_consumption(self, consumed_s, buffered_s, paused=False):
        if isinstance(consumed_s, (int, float)) and math.isfinite(consumed_s):
            self._consumed_s = max(self._consumed_s, float(consumed_s))
        if isinstance(buffered_s, (int, float)) and math.isfinite(buffered_s):
            self._buffered_s = max(0.0, float(buffered_s))
        self._paused = bool(paused)

    async def wait_input_ready(self, timeout=None):
        if self.done.is_set():
            return
        if timeout is None:
            await self.started.wait()
        else:
            await asyncio.wait_for(self.started.wait(), timeout)

    async def wait_credit(self, samples):
        return

    async def append_audio(self, pcm, prompt_updates=()):
        if self.done.is_set() or not pcm:
            return
        if len(pcm) % self.frame_bytes:
            pcm = pcm[:len(pcm) - (len(pcm) % self.frame_bytes)]
        if not pcm:
            return
        start_sample = self._samples
        count = len(pcm) // self.frame_bytes
        self._samples += count
        start_s = start_sample / self.audio_rate
        end_s = self._samples / self.audio_rate
        self.input_committed_until_sample = self._samples
        self.received_until_s = max(self.received_until_s, end_s)
        rms = _pcm_rms(pcm)
        seq = self._sequence
        self._sequence += 1
        if self.on_media is not None:
            await self.on_media({
                'type': 'audio.chunk',
                'seq': seq,
                'start_s': start_s,
                'end_s': end_s,
                'sample_rate': self.audio_rate,
                'rms': rms,
            }, pcm)

    async def wait_done(self, timeout=None):
        if timeout is None:
            await self.done.wait()
        else:
            await asyncio.wait_for(self.done.wait(), timeout)
        if self.error is not None:
            raise self.error

    async def shutdown(self, timeout=5.0):
        await self.close()

    async def close(self):
        if not self.closed:
            log.info('audio_only.close samples_sent=%d', self._samples)
        self.closed = True
        self.on_media = None
        self.done.set()
