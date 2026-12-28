import asyncio
import io
import math
import wave

import numpy as np


RATE = 16_000
FRAME = 512
FRAME_BYTES = FRAME * 2


def wav_bytes(pcm):
    out = io.BytesIO()
    with wave.open(out, 'wb') as wav:
        wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        wav.writeframes(pcm)
    return out.getvalue()


class Silero:
    """Share the Silero ONNX runtime, never the recurrent input state."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.legacy = any(item.name == 'h' for item in runtime.get_inputs())
        self.reset()

    @staticmethod
    def load(path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        runtime = ort.InferenceSession(path, sess_options=opts, providers=['CPUExecutionProvider'])
        if {item.name for item in runtime.get_inputs()} not in ({'input', 'state', 'sr'}, {'input', 'h', 'c', 'sr'}):
            raise ValueError('需要 Silero VAD ONNX（input/state/sr 或旧版 input/h/c/sr）')
        return runtime

    def reset(self):
        if self.legacy:
            self.h = np.zeros((2, 1, 64), dtype=np.float32)
            self.c = self.h.copy()
        else:
            self.state = np.zeros((2, 1, 128), dtype=np.float32)
            self.context = np.zeros((1, 64), dtype=np.float32)

    def __call__(self, pcm):
        audio = np.frombuffer(pcm, '<i2').astype(np.float32).reshape(1, FRAME) / 32768
        rate = np.array(RATE, dtype=np.int64)
        if self.legacy:
            result, self.h, self.c = self.runtime.run(None, {'input': audio, 'h': self.h, 'c': self.c, 'sr': rate})
        else:
            audio = np.concatenate((self.context, audio), axis=1)
            result, self.state = self.runtime.run(None, {'input': audio, 'state': self.state, 'sr': rate})
            self.context = audio[:, -64:]
        return float(result.item())


class Endpoint:
    def __init__(self, vad, silence_ms=704, max_seconds=40):
        from collections import deque
        self.vad = vad
        self.pre = deque(maxlen=8)
        self.segment = []
        self.voiced = self.quiet = 0
        self.end_frames = math.ceil(silence_ms / 32)
        self.max_frames = int(max_seconds * RATE / FRAME)

    @property
    def speaking(self):
        return bool(self.segment)

    def reset(self):
        self.pre.clear()
        self.segment.clear()
        self.voiced = self.quiet = 0
        self.vad.reset()

    def push(self, frame, *, interrupt=False):
        p = self.vad(frame)
        if not self.speaking:
            self.pre.append(frame)
            self.voiced = self.voiced + 1 if p >= (0.65 if interrupt else 0.5) else 0
            if self.voiced < (5 if interrupt else 3):
                return None, None
            self.segment = list(self.pre)
            self.pre.clear()
            return 'start', None
        self.segment.append(frame)
        self.quiet = self.quiet + 1 if p < 0.35 else 0
        if self.quiet >= self.end_frames or len(self.segment) >= self.max_frames:
            return 'end', self.finish()
        return None, None

    def finish(self):
        end = len(self.segment) - max(0, self.quiet - 5)
        audio = b''.join(self.segment[:end])
        self.reset()
        return audio


class AudioPipe:
    """One bounded queue per utterance; the H3 clock remains session-wide."""

    def __init__(self, on_ready=None):
        self.data = asyncio.Queue(maxsize=10)
        self.pending = bytearray()
        self.in_flight = False
        self.eof = False
        self.ready = asyncio.Event()
        self._on_ready = on_ready
        self.end_sample = None
        self.motion = ''

    @property
    def has_data(self):
        return bool(self.pending) or not self.data.empty()

    def _notify(self):
        self.ready.set()
        if self._on_ready is not None:
            self._on_ready()

    async def put(self, data):
        for offset in range(0, len(data), 4800):
            await self.data.put(data[offset:offset + 4800])
            self._notify()

    def finish(self):
        self.eof = True
        self._notify()

    def buffered_bytes(self):
        while not self.data.empty():
            self.pending.extend(self.data.get_nowait())
        return len(self.pending)

    def packet(self, size):
        while len(self.pending) < size and not self.data.empty():
            self.pending.extend(self.data.get_nowait())
        length = min(size, len(self.pending)) & ~1
        pcm = bytes(self.pending[:length])
        del self.pending[:length]
        if not self.has_data and not self.eof:
            self.ready.clear()
        return pcm
