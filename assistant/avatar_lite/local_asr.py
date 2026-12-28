"""Built-in low-latency local ASR powered by sherpa-onnx SenseVoice-Small int8 (~30ms CPU).

Inspired by MiniSkydive's on-device ASR pipeline:
- Auto-downloads `model.int8.onnx` and `tokens.txt` on first use (hf-mirror -> huggingface).
- Warms up asynchronously in a background thread so server startup and voice chat are never blocked.
- Falls back seamlessly to remote DeepSeek ASR whenever local ASR is disabled, loading, or unavailable.
"""

import asyncio
import logging
import os
from pathlib import Path
import re
import threading
import time
import urllib.request

import numpy as np


log = logging.getLogger(__name__)
_PUNCT_RE = re.compile(r'[\s\W_]+', re.UNICODE)
_KANA_HANGUL_RE = re.compile(r'[\u3040-\u30ff\uac00-\ud7af]')
_CJK_HAN_RE = re.compile(r'[\u4e00-\u9fff]')
_NON_SPEECH_EVENTS = {'<|BGM|>', '<|Applause|>', '<|Laughter|>', '<|Crying|>', '<|Sneeze|>', '<|Cough|>'}
_NOISE_HALLUCINATION_LANGS = {'<|ja|>', '<|ko|>'}
_SHORT_FILLERS = {'嗯', '啊', '哦', '呃', '诶', '哎', '噢', '唔', '哼'}
SENSEVOICE_FILES = ('tokens.txt', 'model.int8.onnx')
SENSEVOICE_MIRRORS = (
    'https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main',
    'https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main',
)
SAMPLE_RATE = 16000


def default_model_dir() -> Path:
    env_dir = os.getenv('LOCAL_ASR_MODEL_DIR', '').strip() or os.getenv('SKYDIVE_LOCAL_ASR_DIR', '').strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return Path(__file__).resolve().parent.parent / 'models' / 'sensevoice'


def ensure_sensevoice_files(model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        fname for fname in SENSEVOICE_FILES
        if not (model_dir / fname).is_file() or (model_dir / fname).stat().st_size == 0
    ]
    if not missing:
        return model_dir
    for fname in missing:
        dst = model_dir / fname
        tmp = model_dir / f'.{fname}.part'
        last_err = None
        for base in SENSEVOICE_MIRRORS:
            url = f'{base}/{fname}'
            try:
                log.info('local_asr.download file=%s url=%s', fname, url)
                req = urllib.request.Request(url, headers={'User-Agent': 'joi-avatar-skydive/1.0'})
                with urllib.request.urlopen(req, timeout=30) as resp, tmp.open('wb') as out:
                    while chunk := resp.read(256 * 1024):
                        out.write(chunk)
                if tmp.stat().st_size == 0:
                    raise RuntimeError('下载的文件为空')
                tmp.replace(dst)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                tmp.unlink(missing_ok=True)
                log.warning('local_asr.download_retry file=%s err=%r', fname, exc)
        if last_err is not None:
            raise RuntimeError(f'下载 SenseVoice 模型文件 {fname} 失败: {last_err}') from last_err
    return model_dir


class LocalSenseVoiceASR:
    """Thread-safe async wrapper around sherpa-onnx SenseVoice-Small int8."""

    def __init__(self, *, model_dir=None, language='', auto_download=True,
                 enabled=True, recognizer_factory=None):
        self.model_dir = Path(model_dir).expanduser().resolve() if model_dir else default_model_dir()
        self.language = (language or '').strip()
        self.auto_download = bool(auto_download)
        self._enabled = bool(enabled)
        self._factory = recognizer_factory
        self._lock = threading.Lock()
        self._recognizer = None
        self._init_task = None
        self.status = 'idle' if self._enabled else 'disabled'
        self.error = ''

    @property
    def ready(self) -> bool:
        return self._enabled and self._recognizer is not None and self.status == 'ready'

    def start(self):
        if not self._enabled:
            self.status = 'disabled'
            return
        if self._recognizer is not None:
            self.status = 'ready'
            return
        if self._init_task is None or self._init_task.done():
            self._init_task = asyncio.create_task(self.ensure_ready())

    def _build_sync(self):
        if self._factory is not None:
            return self._factory()
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError('未安装 sherpa-onnx，无法启用本地 SenseVoice ASR') from exc
        if self.auto_download:
            ensure_sensevoice_files(self.model_dir)
        model_path = self.model_dir / 'model.int8.onnx'
        tokens_path = self.model_dir / 'tokens.txt'
        if not model_path.is_file() or not tokens_path.is_file():
            raise FileNotFoundError(f'未找到 SenseVoice 模型文件: {self.model_dir}')
        threads = max(2, min(4, os.cpu_count() or 4))
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_path),
            tokens=str(tokens_path),
            num_threads=threads,
            language=self.language,
            use_itn=True,
            debug=False,
        )

    async def ensure_ready(self) -> bool:
        if not self._enabled:
            self.status = 'disabled'
            return False
        if self._recognizer is not None:
            self.status = 'ready'
            return True
        self.status = 'loading'
        self.error = ''
        t0 = time.monotonic()
        try:
            def _load():
                with self._lock:
                    if self._recognizer is None:
                        self._recognizer = self._build_sync()
                    return self._recognizer

            await asyncio.to_thread(_load)
            self.status = 'ready'
            log.info('local_asr.ready model=sensevoice-int8 ms=%d dir=%s',
                     int((time.monotonic() - t0) * 1000), self.model_dir)
            return True
        except Exception as exc:
            self.status = 'error'
            self.error = str(exc)
            log.warning('local_asr.init_failed err=%r', exc)
            return False

    def _transcribe_sync(self, pcm: bytes, rate: int) -> str:
        if len(pcm) < 320 or self._recognizer is None:
            return ''
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        duration_s = len(samples) / float(rate or SAMPLE_RATE)
        rms = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0
        # 过滤纯静音/极弱底噪，防止 SenseVoice 在无声片段上幻觉输出“嗯。”“さ。”等
        if rms < 0.004:
            return ''
        with self._lock:
            rec = self._recognizer
            if rec is None:
                return ''
            stream = rec.create_stream()
            stream.accept_waveform(rate, samples)
            rec.decode_stream(stream)
            res = stream.result
            text = str(getattr(res, 'text', '') or '').strip()
            lang = str(getattr(res, 'lang', '') or '').strip()
            event = str(getattr(res, 'event', '') or '').strip()
        if not text:
            return ''
        if lang == '<|nospeech|>' or event in _NON_SPEECH_EVENTS:
            log.info('local_asr.filtered reason=non_speech lang=%s event=%s ms=%d text=%r',
                     lang, event, int(duration_s * 1000), text)
            return ''
        # auto 语种模式下，短于 2.2s 的日/韩文或混韩/日假名乱码（如“さ。”“ち。”“how씩.”）几乎全为杂音幻觉
        if not self.language and duration_s < 2.2:
            if lang in _NOISE_HALLUCINATION_LANGS or (_KANA_HANGUL_RE.search(text) and not _CJK_HAN_RE.search(text)):
                log.info('local_asr.filtered reason=short_hallucination lang=%s ms=%d rms=%.4f text=%r',
                         lang, int(duration_s * 1000), rms, text)
                return ''
        core = _PUNCT_RE.sub('', text)
        if not core:
            return ''
        if duration_s < 0.65 and core in _SHORT_FILLERS and rms < 0.015:
            log.info('local_asr.filtered reason=weak_filler ms=%d rms=%.4f text=%r',
                     int(duration_s * 1000), rms, text)
            return ''
        return text

    async def transcribe(self, pcm: bytes, rate: int = SAMPLE_RATE) -> str:
        if not self.ready:
            raise RuntimeError(self.error or '本地 SenseVoice ASR 未就绪')
        t0 = time.monotonic()
        text = await asyncio.to_thread(self._transcribe_sync, pcm, rate)
        log.info('local_asr.done ms=%d chars=%d', int((time.monotonic() - t0) * 1000), len(text))
        return text

    def info(self) -> dict:
        return {
            'backend': 'sensevoice-int8',
            'status': self.status,
            'ready': self.ready,
            'model_dir': str(self.model_dir),
            'error': self.error,
        }

    async def close(self):
        if self._init_task and not self._init_task.done():
            self._init_task.cancel()
            await asyncio.gather(self._init_task, return_exceptions=True)
        with self._lock:
            self._recognizer = None
