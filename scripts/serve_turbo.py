# Modified for Joi Avatar, with external model paths and a single-GPU runtime.
"""Local Joi Avatar service for MP4 generation and continuous streaming.

Two steps: /v1/prepare encodes an uploaded image, prompt and audio into a cache
sample, /v1/generate runs the finite inference on a sample. Both need the GPU, so
the service is single-flight and answers 503 while one of them is in flight.

352p (h3only352) GPU policy:
  - RTX 4090 (SM89): original configuration is completely unchanged.
  - RTX 50-series ONLY (Blackwell SM120 / RTX 50xx, e.g. RTX 5080 16 GB):
    live/WS h3only352 workers automatically activate the zero-loss P0 low-VRAM
    runtime profile (see scripts/h3_runtime_opt.py; override via
    JOI_H3_352_50SERIES_P0=0|1) to prevent 16 GB WDDM paging stalls.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import argparse
import base64
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import signal
import socket
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scripts"))
from serve_vis import RangeHTTPRequestHandler  # noqa: E402
from turbo_assets import inventory  # noqa: E402

PUBLIC = Path(__file__).resolve().parent / "studio"
WORKER = ROOT / "scripts" / "infer_turbo.py"
CASES = ("01", "04", "09", "12")
CYCLES = (1, 2, 3)
from h3_runtime_opt import detect_gpu_info
from config_registry import EXAMPLES_DIR, api_presets_payload, get_preset, preset_to_env
from profiles import (
    DEFAULT_PROFILE,
    PROFILES,
    REALTIME_ALIASES,
    is_square_only_mode,
    resolve_profile,
    schedule,
)
from bundle_paths import CACHE_DIR, H3_MODEL_DIR, MODELS_DIR, setup_sys_path

setup_sys_path()
from avatar.conditioning_cache import asset_version, default_cache, file_digest

SESSION_ROUTE = re.compile(r"/api/session/([A-Za-z0-9_-]{1,64})/(init|[0-9]{1,9}|status)")
ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
SAMPLE_RE = re.compile(r"sample-\d{8}\.pt")
OUTPUT_ROUTE = re.compile(r"/outputs/([A-Za-z0-9_-]{1,64})/([A-Za-z0-9_.+-]+\.(?:mp4|json|log))")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MAX_BODY = 96 * 1024 * 1024
SERVICE_ID = "joi-avatar-turbo"
LICENSE_CANDIDATES = {
    "code": ("LICENSE_Code.txt", "LICENSE", "licenses/Apache-2.0.txt"),
    "model": ("LICENSE-Model.txt", "licenses/MiniMax-H3.txt"),
}


def resolve_license_path(kind: str, root: Path = ROOT) -> Path:
    """Resolve the active code or model license file with graceful fallback."""
    candidates = LICENSE_CANDIDATES.get(kind)
    if not candidates:
        raise ValueError(f"Unknown license kind: {kind}")
    for rel in candidates:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No {kind} license file found under {root}")


def stop_tree(proc):
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            creationflags=NO_WINDOW,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


class LiveSession:
    """One streaming worker: fMP4 fragments are collected as they are published."""

    def __init__(self, sid, directory, live_dir, proc):
        self.id = sid
        self.dir = directory
        self.live_dir = live_dir
        self.proc = proc
        self.lock = threading.Lock()
        self.init = None
        self.fragments = deque(maxlen=96)
        self.keyframes = deque(maxlen=96)
        self.total = 0
        self.audio_append_lock = threading.Lock()
        self.prompt_append_lock = threading.Lock()
        self.cancel = threading.Event()
        self.codec = None
        self.chunks = 0
        self.fps = None
        self.phase = "starting"
        self.running = True
        self.tail = ""
        self.appends = deque(maxlen=50)
        self.thread = threading.Thread(target=self.pump, daemon=True)
        self.thread.start()

    def pump(self):
        try:
            for line in self.proc.stdout:
                if not line.startswith("H3_EVENT "):
                    with self.lock:
                        self.tail = (self.tail + line)[-4000:]
                    continue
                try:
                    event = json.loads(line[len("H3_EVENT ") :])
                except ValueError:
                    continue
                kind = event.get("kind")
                with self.lock:
                    if kind == "media":
                        data = base64.b64decode(event["data"], validate=True)
                        if event.get("part") == "init":
                            self.init = data
                            offset = data.index(b"avcC") + 5
                            self.codec = (
                                'video/mp4; codecs="avc1.' + data[offset : offset + 3].hex() + ', mp4a.40.2"'
                            )
                        else:
                            self.fragments.append(data)
                            self.keyframes.append(bool(event.get("keyframe", True)))
                            self.total += 1
                    elif kind == "chunk":
                        self.chunks += 1
                        self.fps = event.get("fps")
                    elif kind == "phase":
                        self.phase = event.get("phase", self.phase)
        finally:
            self.cancel.set()
            if self.proc.poll() is None:
                stop_tree(self.proc)
            with self.lock:
                self.running = False
                self.phase = "stopped"

    def alive(self):
        return self.running and self.proc.poll() is None

    def mark_stopped(self):
        with self.lock:
            self.running = False
            if self.phase != "stopped":
                self.phase = "stopped"

    def record_edit(self, event):
        with self.lock:
            self.appends.append(event)

    def _join_fragment_locked(self, lookback: int = 5) -> int:
        first = self.total - len(self.fragments)
        if not self.fragments:
            return first
        target = min(self.total - 1, max(first, self.total - lookback))
        # Prefer the latest IDR-aligned fragment at or before target so MSE never starts on a P-frame.
        for seq in range(target, first - 1, -1):
            if self.keyframes[seq - first]:
                return seq
        for seq in range(target + 1, self.total):
            if self.keyframes[seq - first]:
                return seq
        return target

    def snapshot(self):
        with self.lock:
            running = self.running and self.proc.poll() is None
            first = self.total - len(self.fragments)
            return {
                "id": self.id,
                "running": running,
                "phase": self.phase if running else "stopped",
                "chunks": self.chunks,
                "fragments": self.total,
                "first_fragment": first,
                "join_fragment": self._join_fragment_locked(),
                "fps": self.fps,
                "codec": self.codec,
                "ready": self.init is not None,
                "appends": list(self.appends),
                "tail": self.tail[-600:],
            }


class Service:
    def __init__(self, out, case, cycles, profile, encode_device, prepare_root):
        self.out = out.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.prepare_root = prepare_root.resolve()
        self.prepare_root.mkdir(parents=True, exist_ok=True)
        self.case = case
        self.cycles = cycles
        self.profile = profile
        self.encode_device = encode_device
        self.state_lock = threading.Lock()
        self.busy = False
        self.current = None
        self.sessions = {}
        self.child = None
        self.closing = False
        self.encoder_lock = threading.Lock()
        self.audio_lock = threading.Lock()
        self.prompt_pool = self.audio_pool = None
        self.prompt_config = self.prompt_encoder = self.audio_encoder = None
        self.ws_runtime = None
        self.ws_url = None
        try:
            _, self.gpu_name, _ = detect_gpu_info(0)
        except Exception:
            self.gpu_name = None

    def _square_crop_size_for(self, profile: str | None = None) -> int | None:
        target = profile if (isinstance(profile, str) and profile in PROFILES) else self.profile
        if is_square_only_mode(target, gpu_name=self.gpu_name):
            return int(schedule(target, gpu_name=self.gpu_name)["size"])
        return None

    def get_ws_runtime(self):
        if self.ws_runtime is None:
            from realtime_ws import RealtimeRuntime

            self.ws_runtime = RealtimeRuntime(profile=self.profile)
        return self.ws_runtime

    def unload_ws_runtime(self):
        if self.ws_runtime is not None:
            self.ws_runtime.unload()

    def worker(self, cmd, log, env=None):
        self.unload_ws_runtime()
        with log.open("w", encoding="utf-8") as stream:
            with self.state_lock:
                if self.closing:
                    raise RuntimeError("Service stopping")
                self.child = proc = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    creationflags=NO_WINDOW,
                    start_new_session=os.name != "nt",
                    env=dict(env or os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1"),
                )
            try:
                return proc.wait()
            finally:
                with self.state_lock:
                    self.child = None

    def close(self):
        with self.state_lock:
            self.closing = True
            child = self.child
        stop_tree(child)
        for session in list(self.sessions.values()):
            self.stop_session(session.id)
        if self.prompt_pool is not None:
            self.prompt_pool.shutdown(wait=True, cancel_futures=True)
        if self.audio_pool is not None:
            self.audio_pool.shutdown(wait=True, cancel_futures=True)
        self.prompt_encoder = None
        self.unload_ws_runtime()
        with self.audio_lock:
            if self.audio_encoder is not None:
                self.audio_encoder.release()
                self.audio_encoder = None

    def _qwen_cpu_plan(self):
        if self.prompt_config is not None:
            return self.prompt_config.to_dict()
        from avatar.h3.prompt_cpu import resolve_qwen_cpu_plan

        return resolve_qwen_cpu_plan()

    def _configure_prompt_worker(self):
        from avatar.h3.prompt_cpu import PromptCPUConfig

        self.prompt_config = PromptCPUConfig.from_environment()
        self.prompt_config.initialize()

    def _prompt_worker(self):
        with self.encoder_lock:
            if self.closing:
                raise RuntimeError("Service stopping")
            if self.prompt_pool is None:
                self.prompt_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="joi-prompt",
                                                      initializer=self._configure_prompt_worker)
            return self.prompt_pool

    def _get_prompt_encoder(self):
        from elite44l.qwen_cpu import QwenStreamEncoder

        if self.prompt_encoder is None:
            self.prompt_encoder = QwenStreamEncoder(
                device="cpu", feature_cache=default_cache(), cpu_config=self.prompt_config
            )
        return self.prompt_encoder

    def _preload_prompt(self):
        self._get_prompt_encoder().preload()

    def _encode_prompt_update(self, session, prompt):
        from elite44l.prepare_input import reference_frames

        encoder = self._get_prompt_encoder()
        frames = reference_frames(
            session.image_path,
            square_crop_size=getattr(session, "square_crop_size", None),
        )
        started = time.perf_counter()
        embeds, tags = encoder.encode(prompt, frames, cancel=session.cancel)
        return embeds, tags, encoder.last_source, round((time.perf_counter() - started) * 1000, 2)

    def prewarm_prompts(
        self,
        image_path: Path,
        prompts: list[str] | None,
        *,
        skip_prompt: str = "",
        square_crop_size: int | None = None,
    ) -> int:
        """Asynchronously pre-encode common prompts into FeatureCache (RAM + disk) (P1-1)."""
        if not prompts:
            return 0
        seen = {(skip_prompt or "").strip()}
        queue: list[str] = []
        for raw in prompts:
            if not isinstance(raw, str):
                continue
            text = raw.strip()
            if text and text not in seen and len(text) <= 2000:
                seen.add(text)
                queue.append(text)
        if not queue:
            return 0

        def _warm_batch():
            from elite44l.prepare_input import reference_frames

            encoder = self._get_prompt_encoder()
            frames = reference_frames(image_path, square_crop_size=square_crop_size)
            for text in queue:
                if self.closing:
                    break
                try:
                    encoder.encode(text, frames)
                except Exception:
                    pass

        self._prompt_worker().submit(_warm_batch)
        return len(queue)

    def _get_audio_encoder(self):
        from avatar.conditioning_cache import default_cache
        from avatar.h3.audio_conditioning import AudioConditioner
        if self.audio_encoder is None:
            self.audio_encoder = AudioConditioner(H3_MODEL_DIR / "audio_vae", "cpu", default_cache())
        return self.audio_encoder

    def _preload_audio(self):
        with self.audio_lock:
            self._get_audio_encoder().load()

    def _encode_audio_update(self, session, audio, audio_name, audio_start):
        from elite44l.prepare_input import build_audio_patch

        with self.audio_lock:
            return build_audio_patch(audio, audio_name, session.live_dir, audio_start,
                                     encoder=self._get_audio_encoder(), cancel=session.cancel)

    def status(self):
        with self.state_lock:
            if self.current and self.current.get("session_id") in self.sessions:
                if not self.sessions[self.current["session_id"]].alive():
                    self.current = None
                    self.busy = False
            current = dict(self.current) if self.current else None
            busy = self.busy
        if current:
            current["elapsed_s"] = round(time.monotonic() - current["started"], 1)
            del current["started"]
            if current["kind"] in {"prepare-assets", "generate"}:
                log = self.out / current["request_id"] / "run.log"
                if log.is_file():
                    with log.open("rb") as f:
                        f.seek(max(0, log.stat().st_size - 6000))
                        for line in reversed(f.read().decode("utf8", "replace").splitlines()):
                            if line.startswith("H3_EVENT "):
                                try:
                                    e = json.loads(line[9:])
                                except ValueError:
                                    continue
                                current["event"] = e.get("kind")
                                current.update(
                                    {
                                        k: e[k]
                                        for k in ("phase", "warmup_done", "generated_frames", "fps")
                                        if k in e
                                    }
                                )
                                break
                            if current["kind"] == "prepare-assets" and line.startswith(
                                ("Downloading", "Verified", "layer_")
                            ):
                                current["stage"] = line[:95]
                                break
        return {
            "service": SERVICE_ID,
            "status": "ok",
            "pid": os.getpid(),
            "ready": not busy,
            "in_flight": int(busy),
            "current": current,
            "defaults": {
                "case": self.case,
                "cycles": self.cycles,
                "profile": self.profile,
                "square_only": is_square_only_mode(self.profile, gpu_name=self.gpu_name),
            },
            "output_dir": str(self.out),
            "realtime_ws_path": "/v1/realtime/video",
            "websocket_url": self.ws_url,
            "qwen_cpu": self._qwen_cpu_plan(),
        }

    def begin(self, kind, detail, request_id):
        with self.state_lock:
            if self.current and self.current.get("session_id") in self.sessions:
                if not self.sessions[self.current["session_id"]].alive():
                    self.busy = False
            if self.busy or self.closing:
                return False
            self.busy = True
            self.current = {"request_id": request_id, "kind": kind, **detail, "started": time.monotonic()}
        return True

    def end(self):
        with self.state_lock:
            self.busy = False
            self.current = None

    def prepare(
        self, image, image_name, audio, audio_name, prompt, duration=None, audio_start=0.0, segments=None,
        prompts=None, profile=None,
    ):
        if (
            not math.isfinite(audio_start)
            or not 0 <= audio_start <= 600
            or duration is not None
            and not 0 < duration <= 600
            or not image
            or not isinstance(prompt, str)
            or len(prompt) > 2000
        ):
            raise ValueError("请检查参考图、提示词和时长")
        if segments and (
            len(segments) > 40 or any(not 0 <= s["start"] <= 600 or len(s["prompt"]) > 2000 for s in segments)
        ):
            raise ValueError("分段提示词或时间超限")
        square_crop_size = self._square_crop_size_for(profile)
        source = os.getenv("JOI_QWEN_SOURCE", "gguf")
        text_assets = (H3_MODEL_DIR / "text_encoder", H3_MODEL_DIR / "processor") if source == "original" else (
            MODELS_DIR / "qwen_text_encoder",
        )
        build = asset_version(H3_MODEL_DIR / "vae", H3_MODEL_DIR / "audio_vae", *text_assets,
                              ROOT / "avatar/h3", ROOT / "avatar/conditioning_cache.py",
                              ROOT / "scripts/elite44l/prepare_input.py", ROOT / "scripts/elite44l/qwen_cpu.py")
        qwen_plan = self._qwen_cpu_plan()
        policy = [source, qwen_plan["fused"], qwen_plan["dtype"], qwen_plan.get("quant", "bf16"), qwen_plan.get("int4_group_size", 128)]
        key_parts = ["turbo-hqref-v2", build, policy, len(image), prompt, duration, audio_start, segments, self.encode_device]
        if square_crop_size is not None:
            key_parts.append(f"square_crop={square_crop_size}")
        key = hashlib.sha256(
            image
            + (audio or b"")
            + json.dumps(key_parts, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:24]
        work = self.prepare_root / key
        work.mkdir(parents=True, exist_ok=True)
        name = f"sample-{int(key[:10], 16) % 100_000_000:08d}.pt"
        target = work / name
        started = time.monotonic()
        summary = target.with_suffix(".json")
        cached = False
        if target.is_file() and summary.is_file():
            try:
                cached = json.loads(summary.read_text(encoding="utf8")).get("sample_sha256") == file_digest(target)
            except (OSError, ValueError):
                pass
        if not cached:
            image_path = work / "upload.png"
            image_path.write_bytes(image)
            audio_path = None
            if audio:
                audio_path = work / "voice.wav"
                audio_path.write_bytes(audio)
            job = work / "job.json"
            job_payload = dict(
                image=image_path.name,
                audio=audio_path.name if audio_path else None,
                sample=name,
                prompt=prompt,
                duration=duration,
                audio_start=audio_start,
                segments=segments,
                device=self.encode_device,
            )
            if square_crop_size is not None:
                job_payload["square_crop_size"] = square_crop_size
            job.write_text(
                json.dumps(job_payload, ensure_ascii=False),
                encoding="utf-8",
            )
            log = work / "prepare.log"
            cmd = [
                sys.executable,
                "-B",
                "-u",
                str(ROOT / "scripts/elite44l/prepare_input.py"),
                "--web-job",
                str(job),
            ]
            # Keep one-shot prepare_input subprocess non-resident unless explicitly forced to 1,
            # while matching the parent server's fused/dtype policy so disk caches hit identically
            # without allocating a second ~48 GiB resident copy in RAM.
            prep_env = dict(os.environ)
            if qwen_plan["resident_mode"] != "on":
                prep_env["JOI_QWEN_RESIDENT"] = "0"
                prep_env["JOI_QWEN_NUMA_TP"] = "1"
                prep_env.setdefault("JOI_QWEN_FUSED", "1" if qwen_plan["fused"] else "0")
                prep_env.setdefault("JOI_QWEN_CPU_DTYPE", qwen_plan["dtype"])
                prep_env.setdefault("JOI_QWEN_CPU_QUANT", qwen_plan.get("quant", "bf16"))
                prep_env.setdefault("JOI_QWEN_CPU_KERNEL", qwen_plan.get("cpu_kernel", "aten"))
                prep_env.setdefault("JOI_QWEN_INT4_GROUP_SIZE", str(qwen_plan.get("int4_group_size", 128)))
                prep_env.setdefault("JOI_QWEN_THREADS", str(qwen_plan["threads"]))
            if self.worker(cmd, log, env=prep_env):
                raise ValueError(log.read_text(encoding="utf8", errors="replace").strip()[-700:])
        image_disk = work / "upload.png"
        if not image_disk.is_file():
            image_disk.write_bytes(image)
        prewarm_queued = self.prewarm_prompts(
            image_disk, prompts, skip_prompt=prompt, square_crop_size=square_crop_size
        )
        elapsed_ms = round((time.monotonic() - started) * 1000)
        payload = {
            "status": "ready",
            "sample": name,
            "cache_dir": str(work),
            "cached": cached,
            "prewarm_queued": prewarm_queued,
            "elapsed_ms": elapsed_ms,
        }
        payload.update(json.loads(summary.read_text(encoding="utf8")))
        return 200, payload

    def _session_cmd(self, sample, live_dir, report, profile):
        return [
            sys.executable,
            "-B",
            "-u",
            str(ROOT / "scripts/run_realtime_loop.py"),
            "--sample",
            sample,
            "--profile",
            profile,
            "--cycles",
            "0",
            "--live-dir",
            str(live_dir),
            "--report",
            str(report),
        ]

    def start_session(
        self, image, image_name, audio, audio_name, prompt, duration, audio_start, segments, profile
    ):
        status, payload = self.prepare(
            image,
            image_name,
            audio,
            audio_name,
            prompt,
            duration=duration,
            audio_start=audio_start,
            segments=segments,
            profile=profile,
        )
        if status != 200:
            return status, payload
        sid = "sess-" + uuid.uuid4().hex[:12]
        sdir = self.out / sid
        live_dir = sdir / "live"
        live_dir.mkdir(parents=True, exist_ok=True)
        env = dict(
            os.environ, H3_CACHE_DIR=str(payload["cache_dir"]), PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"
        )
        self.unload_ws_runtime()
        with self.state_lock:
            if self.closing:
                raise RuntimeError("Service stopping")
            proc = subprocess.Popen(
                self._session_cmd(payload["sample"], live_dir, sdir / "report.json", profile),
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=NO_WINDOW,
                start_new_session=os.name != "nt",
            )
            session = LiveSession(sid, sdir, live_dir, proc)
            session.image_path = Path(payload["cache_dir"]) / "upload.png"
            session.square_crop_size = self._square_crop_size_for(profile)
            session.seconds = payload["seconds"]
            self.sessions.clear()
            self.sessions[sid] = session
            self.current["session_id"] = sid
        if self._qwen_cpu_plan()["resident"]:
            self._prompt_worker().submit(self._preload_prompt)
        if os.getenv("JOI_AUDIO_PRELOAD", "1") == "1":
            with self.encoder_lock:
                if self.audio_pool is None:
                    self.audio_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="joi-audio")
                    self.audio_pool.submit(self._preload_audio)
        return 200, {
            "status": "streaming",
            "session": sid,
            "sample": payload["sample"],
            "cache_dir": payload["cache_dir"],
            "profile": profile,
            "prepare_ms": payload["elapsed_ms"],
            "cached": payload["cached"],
            "conditioning_cache": payload.get("conditioning_cache", {}),
        }

    def append_session(self, sid, prompt=None, audio=None, audio_name="audio.wav", audio_start=0.0):
        session = self.sessions.get(sid)
        if session is None or not session.alive():
            return 404, {"error": {"type": "no_session", "message": "unknown or stopped session"}}

        if audio is not None and audio_start >= session.seconds:
            return 422, {"error": {"message": "Audio offset is beyond the loop duration"}}
        locks = []
        for selected in ((session.audio_append_lock if audio is not None else None),
                         (session.prompt_append_lock if prompt else None)):
            if selected is None:
                continue
            if not selected.acquire(blocking=False):
                for held in locks:
                    held.release()
                return 503, {"error": {"type": "append_busy", "message": "Previous edit of this type is still encoding"}}
            locks.append(selected)

        def work():
            try:
                import torch

                if audio is not None:
                    started = time.perf_counter()
                    patch = self._encode_audio_update(session, audio, audio_name, audio_start)
                    session.record_edit({"kind": "audio", "ok": True, "start": patch["start"],
                                         "cache": patch["cache"], "encode_ms": round((time.perf_counter()-started)*1000, 2)})
                if prompt and not session.cancel.is_set():
                    embeds, tags, source, elapsed = self._prompt_worker().submit(
                        self._encode_prompt_update, session, prompt).result()
                    if session.cancel.is_set():
                        return
                    target = session.live_dir / f"seg_{time.time_ns()}.pt"
                    temp = target.with_suffix(".tmp")
                    torch.save({"start": 0, "prompt_embeds": embeds, "text_tags": tags}, temp)
                    temp.replace(target)
                    session.record_edit({"kind": "prompt", "ok": True, "tokens": int(embeds.shape[0]),
                                         "cache": source, "encode_ms": elapsed})
            except Exception as exc:  # noqa: BLE001
                session.record_edit({"kind": "append", "ok": False, "error": f"{type(exc).__name__}: {exc}"})

            finally:
                for held in locks:
                    held.release()

        threading.Thread(target=work, daemon=False).start()
        return 200, {"status": "queued", "session": sid}

    def stop_session(self, sid):
        session = self.sessions.get(sid)
        if session is None:
            return 404, {"error": {"type": "no_session", "message": "unknown session"}}
        session.cancel.set()
        stop_tree(session.proc)
        session.thread.join(timeout=3)
        try:
            session.proc.stdout.close()
        except Exception:
            pass
        session.mark_stopped()
        with self.state_lock:
            if self.current and self.current.get("session_id") == sid:
                self.current = None
                self.busy = False
        return 200, {"status": "stopped", "session": sid}

    def run(self, case, cycles, request_id, profile, sample, cache_dir):
        dest = self.out / request_id
        dest.mkdir(parents=True, exist_ok=True)
        log = dest / "run.log"
        cmd = [
            sys.executable,
            "-B",
            "-u",
            str(WORKER),
            "--case",
            case,
            "--cycles",
            str(cycles),
            "--out",
            str(dest),
            "--profile",
            profile,
        ]
        if sample:
            cmd += ["--sample", sample]
        env = dict(os.environ)
        if cache_dir:
            env["H3_CACHE_DIR"] = str(cache_dir)
        started = time.monotonic()
        rc = self.worker(cmd, log, env)
        elapsed_ms = round((time.monotonic() - started) * 1000)
        prefix = f"/outputs/{request_id}/"
        common = {
            "request_id": request_id,
            "session_id": request_id,
            "case": case,
            "profile": profile,
            "cycles": cycles,
            "elapsed_ms": elapsed_ms,
            "log": prefix + log.name,
        }
        if rc != 0:
            tail = "".join(log.read_text(encoding="utf-8", errors="replace").splitlines(True)[-20:])
            return 500, {
                "error": {
                    "type": "generation_error",
                    "request_id": request_id,
                    "message": f"infer_turbo.py exited with status {rc}",
                    "retryable": False,
                },
                "tail": tail[-1400:],
                **common,
            }
        reports = sorted(dest.glob("avatar_*.json"))
        if not reports:
            return 500, {
                "error": {
                    "type": "generation_error",
                    "request_id": request_id,
                    "message": "Missing avatar_*.json report",
                    "retryable": False,
                },
                **common,
            }
        report = reports[0]
        try:
            result = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return 500, {
                "error": {
                    "type": "generation_error",
                    "request_id": request_id,
                    "message": str(exc),
                    "retryable": False,
                },
                **common,
            }
        videos = [prefix + row["video"] for row in result.get("saved_videos", [])]
        return 200, {
            "status": "done",
            "path": videos[0] if videos else prefix + (report.stem + ".mp4"),
            "report": prefix + report.name,
            "videos": videos,
            "fps": result.get("fps"),
            "per_loop_fps": result.get("per_loop_fps"),
            "gpu_peak_mib": result.get("gpu_peak_mib"),
            "peak_mib": result.get("peak_mib"),
            "gpu_mean_util": result.get("gpu_mean_util"),
            "warmup_seconds": result.get("warmup_seconds"),
            **common,
        }


class Handler(RangeHTTPRequestHandler):
    service: Service

    def reply(self, status, data, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        if status == 503:
            self.send_header("Retry-After", "1")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def json_reply(self, status, payload):
        self.reply(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def local_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"localhost:{port}", f"127.0.0.1:{port}"}

    def translate_path(self, path):
        route = urlsplit(path).path
        if match := OUTPUT_ROUTE.fullmatch(route):
            target = (self.service.out / match.group(1) / match.group(2)).resolve()
            if target.is_relative_to(self.service.out):
                return str(target)
        return str(PUBLIC / ".missing")

    def do_GET(self):
        route = urlsplit(self.path).path
        if not self.local_host():
            self.send_error(403)
            return
        if route == "/":
            self.reply(200, (PUBLIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif route == "/live":
            self.reply(200, (PUBLIC / "live.html").read_bytes(), "text/html; charset=utf-8")
        elif route in ("/license", "/license/code"):
            try:
                path = resolve_license_path("code" if route == "/license/code" else "model")
            except FileNotFoundError:
                self.send_error(404)
                return
            self.reply(200, path.read_bytes(), "text/plain; charset=utf-8")
        elif route == "/api/assets":
            self.json_reply(200, inventory())
        elif route in ("/studio.css", "/studio.js"):
            mime = "text/css" if route.endswith(".css") else "text/javascript"
            self.reply(200, (PUBLIC / route[1:]).read_bytes(), mime + "; charset=utf-8")
        elif route in {f"/reference/{case}" for case in CASES}:
            poster = CACHE_DIR / f"reference-s{route[-2:]}.png"
            if poster.is_file():
                self.reply(200, poster.read_bytes(), "image/png")
            else:
                self.reply(204, b"", "image/png")
        elif route == "/healthz":
            self.json_reply(200, self.service.status())
        elif route == "/readyz":
            ready = self.service.status()["ready"]
            self.json_reply(200 if ready else 503, {"ready": ready})
        elif route == "/api/status":
            self.json_reply(200, self.service.status())
        elif OUTPUT_ROUTE.fullmatch(route):
            super().do_GET()
        elif match := SESSION_ROUTE.fullmatch(route):
            session = self.service.sessions.get(match.group(1))
            if session is None:
                self.send_error(404)
                return
            part = match.group(2)
            if part == "status":
                self.json_reply(200, session.snapshot())
            elif part == "init":
                if session.init is None:
                    self.reply(204, b"", "application/octet-stream")
                else:
                    self.reply(200, session.init, "video/mp4")
            else:
                seq = int(part)
                with session.lock:
                    first = session.total - len(session.fragments)
                    join = session._join_fragment_locked()
                    data = session.fragments[seq - first] if first <= seq < session.total else None
                if seq < first:
                    self.json_reply(410, {"first_fragment": first, "join_fragment": join})
                    return
                if data is None:
                    self.reply(204, b"", "application/octet-stream")
                else:
                    self.reply(200, data, "video/mp4")
        else:
            self.send_error(404)

    def do_HEAD(self):
        route = urlsplit(self.path).path
        if not self.local_host():
            self.send_error(403)
        elif route in {"/", "/healthz", "/readyz", "/api/status"}:
            self.do_GET()
        elif OUTPUT_ROUTE.fullmatch(route):
            super().do_HEAD()
        else:
            self.send_error(404)

    def read_json(self, limit):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= limit:
            raise ValueError
        body = json.loads(self.rfile.read(length))
        if not isinstance(body, dict):
            raise ValueError
        return body

    def request_id(self):
        supplied = self.headers.get("X-Request-ID")
        if supplied and ID_RE.fullmatch(supplied) and not (self.service.out / supplied).exists():
            return supplied
        return uuid.uuid4().hex

    def do_POST(self):
        if not self.local_host():
            self.send_error(403)
            return
        if self.path not in {
            "/v1/generate",
            "/v1/prepare",
            "/v1/assets",
            "/v1/session/start",
            "/v1/session/append",
            "/v1/session/stop",
        }:
            self.send_error(404)
            return
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers['Host']}":
            self.send_error(403)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return
        request_id = self.request_id()
        try:
            body = self.read_json(
                MAX_BODY if self.path in {"/v1/prepare", "/v1/session/start", "/v1/session/append"} else 4096
            )
        except (TypeError, ValueError):
            self.json_reply(
                422,
                {
                    "error": {
                        "type": "invalid_request",
                        "request_id": request_id,
                        "message": "malformed JSON body",
                        "retryable": False,
                    }
                },
            )
            return
        if self.path == "/v1/assets":
            self.handle_assets(body, request_id)
        elif self.path == "/v1/prepare":
            self.handle_prepare(body, request_id)
        elif self.path == "/v1/session/start":
            self.handle_session_start(body, request_id)
        elif self.path == "/v1/session/append":
            self.handle_session_append(body, request_id)
        elif self.path == "/v1/session/stop":
            self.handle_session_stop(body, request_id)
        else:
            self.handle_generate(body, request_id)

    def handle_assets(self, body, request_id):
        if body.get("scope") not in ("demo", "upload") or body.get("action") not in ("prepare", "verify"):
            self.json_reply(422, {"error": {"message": "Invalid asset request"}})
            return
        profile = body.get("profile")
        if profile is not None and (not isinstance(profile, str) or profile not in PROFILES):
            self.json_reply(422, {"error": {"message": "Invalid profile"}})
            return
        if not self.service.begin("prepare-assets", {}, request_id):
            self.json_reply(503, {"error": {"message": "任务进行中"}})
            return
        try:
            log = self.service.out / request_id / "run.log"
            log.parent.mkdir(exist_ok=True, parents=True)
            cmd = [
                sys.executable,
                "-B",
                "-u",
                str(ROOT / "scripts/turbo_assets.py"),
                body["action"],
                "--scope",
                body["scope"],
            ]
            if profile:
                cmd.extend(["--profile", profile])
            if body["scope"] == "demo" and body.get("case") in CASES:
                cmd.extend(["--case", body["case"]])
            rc = self.service.worker(cmd, log)
            if rc:
                tail = log.read_text(encoding="utf8", errors="replace").strip().splitlines()
                self.json_reply(500, {"error": {"message": tail[-1][:360] if tail else "权重准备失败"}})
            else:
                self.json_reply(200, inventory())
        finally:
            self.service.end()

    def handle_prepare(self, body, request_id):
        try:
            image = base64.b64decode(body["image"], validate=True)
            if not image:
                raise ValueError
            audio = base64.b64decode(body["audio"], validate=True) if body.get("audio") else None
            prompt = body.get("prompt") or ""
            if not isinstance(prompt, str):
                raise ValueError
            duration = body.get("duration")
            if duration is not None:
                duration = float(duration)
                if not 0 < duration <= 600:
                    raise ValueError
            audio_start = float(body.get("audio_start", 0.0) or 0.0)
            if not 0 <= audio_start <= 600:
                raise ValueError
            segments = body.get("segments")
            if segments is not None:
                if not isinstance(segments, list) or not segments:
                    raise ValueError
                segments = [
                    {"start": float(s.get("start", 0.0)), "prompt": str(s.get("prompt", ""))}
                    for s in segments
                ]
            if audio is None and duration is None:
                duration = 5.0
            if not prompt.strip() and not segments and audio is None and duration is None:
                raise ValueError
        except (AttributeError, KeyError, TypeError, ValueError):
            self.json_reply(
                422,
                {
                    "error": {
                        "type": "invalid_request",
                        "request_id": request_id,
                        "message": "image is required; prompt, audio, duration and segments are optional",
                        "retryable": False,
                    }
                },
            )
            return
        if not self.service.begin("prepare", {"prompt": (prompt or "")[:60]}, request_id):
            self.json_reply(
                503,
                {
                    "error": {
                        "type": "session_busy",
                        "request_id": request_id,
                        "message": "The GPU is in use",
                        "retryable": True,
                    }
                },
            )
            return
        try:
            status, payload = self.service.prepare(
                image,
                body.get("image_name", "image.png"),
                audio,
                body.get("audio_name", "audio.wav"),
                prompt,
                duration=duration,
                audio_start=audio_start,
                segments=segments,
                prompts=body.get("prompts") if isinstance(body.get("prompts"), list) else None,
                profile=body.get("profile") if body.get("profile") in PROFILES else None,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller
            status, payload = (
                500,
                {
                    "error": {
                        "type": "prepare_error",
                        "request_id": request_id,
                        "message": f"{type(exc).__name__}: {exc}",
                        "retryable": False,
                    }
                },
            )
        finally:
            self.service.end()
        self.json_reply(status, {**payload, "request_id": request_id})

    def handle_session_start(self, body, request_id):
        try:
            image = base64.b64decode(body["image"], validate=True)
            if not image:
                raise ValueError
            audio = base64.b64decode(body["audio"], validate=True) if body.get("audio") else None
            prompt = body.get("prompt") or ""
            duration = body.get("duration")
            duration = float(duration) if duration is not None else None
            audio_start = float(body.get("audio_start", 0.0) or 0.0)
            segments = body.get("segments")
            if segments is not None:
                segments = [
                    {"start": float(x.get("start", 0.0)), "prompt": str(x.get("prompt", ""))}
                    for x in segments
                ]
            profile = body.get("profile", self.service.profile)
            if not isinstance(profile, str) or profile not in PROFILES:
                raise ValueError
            if audio is None and duration is None:
                duration = 5.0
        except (KeyError, TypeError, ValueError, AttributeError):
            self.json_reply(
                422,
                {
                    "error": {
                        "type": "invalid_request",
                        "request_id": request_id,
                        "message": "image is required; prompt, audio, duration, segments are optional",
                        "retryable": False,
                    }
                },
            )
            return
        for stale in list(self.service.sessions.values()):
            if stale.running and stale.proc.poll() is not None:
                stale.mark_stopped()
        if any(session.alive() for session in self.service.sessions.values()):
            self.json_reply(
                503,
                {
                    "error": {
                        "type": "session_busy",
                        "request_id": request_id,
                        "message": "A streaming session is already running",
                        "retryable": True,
                    }
                },
            )
            return
        if not self.service.begin("session", {"profile": profile}, request_id):
            self.json_reply(
                503,
                {
                    "error": {
                        "type": "session_busy",
                        "request_id": request_id,
                        "message": "The GPU is in use",
                        "retryable": True,
                    }
                },
            )
            return
        try:
            status, payload = self.service.start_session(
                image,
                body.get("image_name", "image.png"),
                audio,
                body.get("audio_name", "audio.wav"),
                prompt,
                duration,
                audio_start,
                segments,
                profile,
            )
        except Exception as exc:  # noqa: BLE001
            status, payload = (
                500,
                {
                    "error": {
                        "type": "session_error",
                        "request_id": request_id,
                        "message": f"{type(exc).__name__}: {exc}",
                        "retryable": False,
                    }
                },
            )
        if status != 200:
            self.service.end()
        self.json_reply(status, {**payload, "request_id": request_id})

    def handle_session_append(self, body, request_id):
        sid = body.get("session")
        if not isinstance(sid, str):
            self.json_reply(
                422,
                {
                    "error": {
                        "type": "invalid_request",
                        "request_id": request_id,
                        "message": "session is required",
                        "retryable": False,
                    }
                },
            )
            return
        prompt = body.get("prompt") or None
        try:
            audio = base64.b64decode(body["audio"], validate=True) if body.get("audio") else None
            start = float(body.get("audio_start") or 0)
            if (not prompt and not audio) or not 0 <= start <= 600:
                raise ValueError
            if prompt and (not isinstance(prompt, str) or len(prompt) > 2000):
                raise ValueError
        except (ValueError, TypeError):
            self.json_reply(
                422,
                {
                    "error": {
                        "type": "invalid_request",
                        "request_id": request_id,
                        "message": "prompt or audio is required",
                        "retryable": False,
                    }
                },
            )
            return
        status, payload = self.service.append_session(
            sid, prompt=prompt, audio=audio, audio_name=body.get("audio_name", "audio.wav"), audio_start=start
        )
        self.json_reply(status, {**payload, "request_id": request_id})

    def handle_session_stop(self, body, request_id):
        sid = body.get("session")
        status, payload = self.service.stop_session(sid if isinstance(sid, str) else "")
        self.json_reply(status, {**payload, "request_id": request_id})

    def handle_generate(self, body, request_id):
        case = body.get("case", self.service.case)
        cycles = body.get("cycles", self.service.cycles)
        profile = body.get("profile", self.service.profile)
        sample = body.get("sample")
        cache_dir = body.get("cache_dir")
        if isinstance(case, str):
            case = case.removeprefix("guide")
        if cache_dir is not None:
            try:
                work = Path(str(cache_dir)).resolve()
                trusted = (
                    work.parent == self.service.prepare_root
                    and re.fullmatch("[a-f0-9]{24}", work.name)
                    and isinstance(sample, str)
                    and SAMPLE_RE.fullmatch(sample)
                    and (work / sample).resolve().parent == work
                    and (work / sample).is_file()
                )
            except (ValueError, OSError):
                trusted = False
            if not trusted:
                self.json_reply(422, {"error": {"message": "请重新准备上传素材"}})
                return
            cache_dir = str(work)
        if (
            case not in CASES
            or type(cycles) is not int
            or cycles not in CYCLES
            or not isinstance(profile, str)
            or profile not in PROFILES
            or (sample is not None and not SAMPLE_RE.fullmatch(str(sample)))
            or (cache_dir is not None and not Path(str(cache_dir)).is_dir())
        ):
            self.json_reply(
                422,
                {
                    "error": {
                        "type": "invalid_request",
                        "request_id": request_id,
                        "message": "case 01/04/09/12, cycles 1-3, profile "
                        + "/".join(PROFILES)
                        + " and an existing cache_dir",
                        "retryable": False,
                    }
                },
            )
            return
        if not self.service.begin(
            "generate", {"case": case, "cycles": cycles, "profile": profile}, request_id
        ):
            self.json_reply(
                503,
                {
                    "error": {
                        "type": "session_busy",
                        "request_id": request_id,
                        "message": "The GPU is in use",
                        "retryable": True,
                    }
                },
            )
            return
        try:
            status, payload = self.service.run(case, cycles, request_id, profile, sample, cache_dir)
        except OSError as exc:
            status, payload = (
                500,
                {
                    "error": {
                        "type": "generation_error",
                        "request_id": request_id,
                        "message": str(exc),
                        "retryable": False,
                    }
                },
            )
        finally:
            self.service.end()
        self.json_reply(status, payload)

    def log_message(self, fmt, *args):
        if not urlsplit(self.path).path.startswith(("/healthz", "/readyz", "/api/status")):
            super().log_message(fmt, *args)


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _detect_lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return None


def _display_urls(host: str, port: int) -> dict[str, Any]:
    local_http = f"http://127.0.0.1:{port}/"
    local_live = f"http://127.0.0.1:{port}/live"
    local_ws = f"ws://127.0.0.1:{port}/v1/realtime/video"
    info: dict[str, Any] = {
        "http": local_http,
        "live": local_live,
        "ws": local_ws,
        "lan_http": None,
        "lan_ws": None,
    }
    if host not in ("127.0.0.1", "localhost"):
        remote_host = _detect_lan_ip() if host in ("0.0.0.0", "::") else host
        if remote_host:
            info["lan_http"] = f"http://{remote_host}:{port}/"
            info["lan_ws"] = f"ws://{remote_host}:{port}/v1/realtime/video"
    return info


def create_asgi_app(
    service: Service,
    *,
    bind_host: str = "127.0.0.1",
    port: int = 8834,
    ws_session_runner=None,
):
    """Build a FastAPI app serving both the HTTP Studio API and WS /v1/realtime/video on one port."""
    from fastapi import FastAPI, Request, WebSocket
    from fastapi.responses import FileResponse, JSONResponse, Response
    from fast_upload import UploadStore, install as install_fast_upload
    from realtime_ws import handle_realtime_ws

    app = FastAPI(title="Joi Avatar Turbo", docs_url=None, redoc_url=None)
    local_only = bind_host in ("127.0.0.1", "localhost")
    urls = _display_urls(bind_host, port)
    service.ws_url = urls["lan_ws"] or urls["ws"]
    uploads = UploadStore(service.out / "_uploads")

    def _host_allowed(request: Request) -> bool:
        if not local_only:
            return True
        host_hdr = request.headers.get("host", "")
        srv_port = request.url.port or port
        return host_hdr in {
            f"localhost:{srv_port}",
            f"127.0.0.1:{srv_port}",
            f"localhost:{port}",
            f"127.0.0.1:{port}",
            "localhost",
            "127.0.0.1",
            "testserver",
        }

    def _origin_allowed(request: Request) -> bool:
        if not local_only:
            return True
        origin = request.headers.get("origin")
        if not origin:
            return True
        host_hdr = request.headers.get("host", "")
        return origin in {f"http://{host_hdr}", f"https://{host_hdr}"}

    def _json(status: int, payload: dict):
        headers = {"Cache-Control": "no-store"}
        if status == 503:
            headers["Retry-After"] = "1"
        return JSONResponse(content=payload, status_code=status, headers=headers)

    def _request_id(request: Request) -> str:
        supplied = request.headers.get("x-request-id")
        if supplied and ID_RE.fullmatch(supplied) and not (service.out / supplied).exists():
            return supplied
        return uuid.uuid4().hex

    async def _read_json(request: Request, limit: int) -> dict:
        raw = await request.body()
        if not 0 < len(raw) <= limit:
            raise ValueError("body size out of range")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _run_sync(fn, *a, **kw):
        import asyncio

        return asyncio.to_thread(fn, *a, **kw)

    @app.api_route("/", methods=["GET", "HEAD"])
    async def index(request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        return Response((PUBLIC / "index.html").read_bytes(), media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})

    @app.get("/live")
    async def live_page(request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        return Response((PUBLIC / "live.html").read_bytes(), media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})

    @app.get("/studio.css")
    async def studio_css(request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        return Response((PUBLIC / "studio.css").read_bytes(), media_type="text/css; charset=utf-8", headers={"Cache-Control": "no-store"})

    @app.get("/studio.js")
    async def studio_js(request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        return Response((PUBLIC / "studio.js").read_bytes(), media_type="text/javascript; charset=utf-8", headers={"Cache-Control": "no-store"})

    @app.get("/fast_upload.js")
    async def fast_upload_js(request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        return Response((PUBLIC / "fast_upload.js").read_bytes(), media_type="text/javascript; charset=utf-8", headers={"Cache-Control": "no-store"})

    install_fast_upload(app, uploads, host_allowed=_host_allowed, origin_allowed=_origin_allowed)

    def _resolve_media(body: dict, field: str, upload_field: str, name_field: str, default_name: str, *, required: bool):
        uid = body.get(upload_field)
        if uid:
            data, name = uploads.read(uid)
            return data, body.get(name_field) or name or default_name
        raw = body.get(field)
        if raw:
            data = base64.b64decode(raw, validate=True)
            if not data:
                raise ValueError
            return data, body.get(name_field, default_name)
        if required:
            raise ValueError
        return None, body.get(name_field, default_name)

    @app.get("/license")
    async def license_model(request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        try:
            path = resolve_license_path("model")
        except FileNotFoundError:
            return Response(status_code=404)
        return Response(path.read_bytes(), media_type="text/plain; charset=utf-8", headers={"Cache-Control": "no-store"})

    @app.get("/license/code")
    async def license_code(request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        try:
            path = resolve_license_path("code")
        except FileNotFoundError:
            return Response(status_code=404)
        return Response(path.read_bytes(), media_type="text/plain; charset=utf-8", headers={"Cache-Control": "no-store"})

    @app.get("/api/assets")
    async def api_assets(request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        return _json(200, inventory())

    @app.get("/api/presets")
    async def api_presets(request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        try:
            cap, gpu_name, total_mem = detect_gpu_info(0)
        except Exception:
            cap, gpu_name, total_mem = None, None, None
        return _json(
            200,
            api_presets_payload(gpu_name=gpu_name, capability=cap, total_memory_bytes=total_mem),
        )

    @app.get("/examples/file/{relpath:path}")
    async def example_file(relpath: str, request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        base = EXAMPLES_DIR.resolve()
        target = (base / relpath).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            return Response(status_code=404)
        return FileResponse(str(target), headers={"Cache-Control": "no-store"})

    @app.get("/reference/{case}")
    async def reference_case(case: str, request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        if case not in CASES:
            return Response(status_code=404)
        poster = CACHE_DIR / f"reference-s{case}.png"
        if poster.is_file():
            return Response(poster.read_bytes(), media_type="image/png", headers={"Cache-Control": "no-store"})
        return Response(status_code=204)

    @app.api_route("/healthz", methods=["GET", "HEAD"])
    async def healthz(request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        return _json(200, service.status())

    @app.api_route("/readyz", methods=["GET", "HEAD"])
    async def readyz(request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        ready = service.status()["ready"]
        return _json(200 if ready else 503, {"ready": ready})

    @app.api_route("/api/status", methods=["GET", "HEAD"])
    async def api_status(request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        return _json(200, service.status())

    @app.api_route("/outputs/{req_id}/{filename}", methods=["GET", "HEAD"])
    async def get_output(req_id: str, filename: str, request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        route = f"/outputs/{req_id}/{filename}"
        if not OUTPUT_ROUTE.fullmatch(route):
            return Response(status_code=404)
        target = (service.out / req_id / filename).resolve()
        if not target.is_relative_to(service.out) or not target.is_file():
            return Response(status_code=404)
        return FileResponse(str(target))

    @app.get("/api/session/{sid}/{part}")
    async def get_session_part(sid: str, part: str, request: Request):
        if not _host_allowed(request):
            return Response(status_code=403)
        if not SESSION_ROUTE.fullmatch(f"/api/session/{sid}/{part}"):
            return Response(status_code=404)
        session = service.sessions.get(sid)
        if session is None:
            return Response(status_code=404)
        if part == "status":
            return _json(200, session.snapshot())
        if part == "init":
            if session.init is None:
                return Response(status_code=204, headers={"Cache-Control": "no-store"})
            return Response(session.init, media_type="video/mp4", headers={"Cache-Control": "no-store"})
        seq = int(part)
        with session.lock:
            first = session.total - len(session.fragments)
            join = session._join_fragment_locked()
            data = session.fragments[seq - first] if first <= seq < session.total else None
        if seq < first:
            return _json(410, {"first_fragment": first, "join_fragment": join})
        if data is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        return Response(data, media_type="video/mp4", headers={"Cache-Control": "no-store"})

    def _validate_post(request: Request):
        if not _host_allowed(request) or not _origin_allowed(request):
            return Response(status_code=403)
        ct = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        if ct != "application/json":
            return Response(status_code=415)
        return None

    @app.post("/v1/assets")
    async def post_assets(request: Request):
        err = _validate_post(request)
        if err is not None:
            return err
        request_id = _request_id(request)
        try:
            body = await _read_json(request, 4096)
        except (TypeError, ValueError):
            return _json(422, {"error": {"type": "invalid_request", "request_id": request_id, "message": "malformed JSON body", "retryable": False}})
        if body.get("scope") not in ("demo", "upload") or body.get("action") not in ("prepare", "verify"):
            return _json(422, {"error": {"message": "Invalid asset request"}})
        profile = body.get("profile")
        if profile is not None and (not isinstance(profile, str) or profile not in PROFILES):
            return _json(422, {"error": {"message": "Invalid profile"}})
        if not service.begin("prepare-assets", {}, request_id):
            return _json(503, {"error": {"message": "任务进行中"}})
        try:
            log_file = service.out / request_id / "run.log"
            log_file.parent.mkdir(exist_ok=True, parents=True)
            cmd = [sys.executable, "-B", "-u", str(ROOT / "scripts/turbo_assets.py"), body["action"], "--scope", body["scope"]]
            if profile:
                cmd.extend(["--profile", profile])
            if body["scope"] == "demo" and body.get("case") in CASES:
                cmd.extend(["--case", body["case"]])
            rc = await _run_sync(service.worker, cmd, log_file)
            if rc:
                tail = log_file.read_text(encoding="utf8", errors="replace").strip().splitlines()
                return _json(500, {"error": {"message": tail[-1][:360] if tail else "权重准备失败"}})
            return _json(200, inventory())
        finally:
            service.end()

    @app.post("/v1/prepare")
    async def post_prepare(request: Request):
        err = _validate_post(request)
        if err is not None:
            return err
        request_id = _request_id(request)
        try:
            body = await _read_json(request, MAX_BODY)
            image, image_name = _resolve_media(body, "image", "image_upload_id", "image_name", "image.png", required=True)
            audio, audio_name = _resolve_media(body, "audio", "audio_upload_id", "audio_name", "audio.wav", required=False)
            prompt = body.get("prompt") or ""
            if not isinstance(prompt, str):
                raise ValueError
            duration = float(body["duration"]) if body.get("duration") is not None else None
            if duration is not None and not 0 < duration <= 600:
                raise ValueError
            audio_start = float(body.get("audio_start", 0.0) or 0.0)
            if not 0 <= audio_start <= 600:
                raise ValueError
            segments = body.get("segments")
            if segments is not None:
                if not isinstance(segments, list) or not segments:
                    raise ValueError
                segments = [{"start": float(s.get("start", 0.0)), "prompt": str(s.get("prompt", ""))} for s in segments]
            if audio is None and duration is None:
                duration = 5.0
        except (AttributeError, KeyError, TypeError, ValueError):
            return _json(422, {"error": {"type": "invalid_request", "request_id": request_id, "message": "image is required; prompt, audio, duration and segments are optional", "retryable": False}})
        if not service.begin("prepare", {"prompt": (prompt or "")[:60]}, request_id):
            return _json(503, {"error": {"type": "session_busy", "request_id": request_id, "message": "The GPU is in use", "retryable": True}})
        try:
            status, payload = await _run_sync(
                service.prepare, image, image_name, audio, audio_name,
                prompt, duration=duration, audio_start=audio_start, segments=segments,
                prompts=body.get("prompts") if isinstance(body.get("prompts"), list) else None,
                profile=body.get("profile") if body.get("profile") in PROFILES else None,
            )
        except Exception as exc:
            status, payload = 500, {"error": {"type": "prepare_error", "request_id": request_id, "message": f"{type(exc).__name__}: {exc}", "retryable": False}}
        finally:
            service.end()
        return _json(status, {**payload, "request_id": request_id})

    @app.post("/v1/session/start")
    async def post_session_start(request: Request):
        err = _validate_post(request)
        if err is not None:
            return err
        request_id = _request_id(request)
        try:
            body = await _read_json(request, MAX_BODY)
            image, image_name = _resolve_media(body, "image", "image_upload_id", "image_name", "image.png", required=True)
            audio, audio_name = _resolve_media(body, "audio", "audio_upload_id", "audio_name", "audio.wav", required=False)
            prompt = body.get("prompt") or ""
            duration = float(body["duration"]) if body.get("duration") is not None else None
            audio_start = float(body.get("audio_start", 0.0) or 0.0)
            segments = body.get("segments")
            if segments is not None:
                segments = [{"start": float(x.get("start", 0.0)), "prompt": str(x.get("prompt", ""))} for x in segments]
            profile = body.get("profile", service.profile)
            if not isinstance(profile, str) or profile not in PROFILES:
                raise ValueError
            if audio is None and duration is None:
                duration = 5.0
        except (KeyError, TypeError, ValueError, AttributeError):
            return _json(422, {"error": {"type": "invalid_request", "request_id": request_id, "message": "image is required; prompt, audio, duration, segments are optional", "retryable": False}})
        for stale in list(service.sessions.values()):
            if stale.running and stale.proc.poll() is not None:
                stale.mark_stopped()
        if any(s.alive() for s in service.sessions.values()):
            return _json(503, {"error": {"type": "session_busy", "request_id": request_id, "message": "A streaming session is already running", "retryable": True}})
        if not service.begin("session", {"profile": profile}, request_id):
            return _json(503, {"error": {"type": "session_busy", "request_id": request_id, "message": "The GPU is in use", "retryable": True}})
        try:
            status, payload = await _run_sync(
                service.start_session, image, image_name, audio, audio_name,
                prompt, duration, audio_start, segments, profile,
            )
        except Exception as exc:
            status, payload = 500, {"error": {"type": "session_error", "request_id": request_id, "message": f"{type(exc).__name__}: {exc}", "retryable": False}}
        if status != 200:
            service.end()
        return _json(status, {**payload, "request_id": request_id})

    @app.post("/v1/session/append")
    async def post_session_append(request: Request):
        err = _validate_post(request)
        if err is not None:
            return err
        request_id = _request_id(request)
        try:
            body = await _read_json(request, MAX_BODY)
            sid = body.get("session")
            if not isinstance(sid, str):
                raise ValueError("session is required")
            prompt = body.get("prompt") or None
            audio, audio_name = _resolve_media(body, "audio", "audio_upload_id", "audio_name", "audio.wav", required=False)
            start = float(body.get("audio_start") or 0)
            if (not prompt and not audio) or not 0 <= start <= 600:
                raise ValueError
            if prompt and (not isinstance(prompt, str) or len(prompt) > 2000):
                raise ValueError
        except (ValueError, TypeError):
            return _json(422, {"error": {"type": "invalid_request", "request_id": request_id, "message": "session and prompt or audio are required", "retryable": False}})
        status, payload = service.append_session(
            sid, prompt=prompt, audio=audio, audio_name=audio_name, audio_start=start
        )
        return _json(status, {**payload, "request_id": request_id})

    @app.post("/v1/session/stop")
    async def post_session_stop(request: Request):
        err = _validate_post(request)
        if err is not None:
            return err
        request_id = _request_id(request)
        try:
            body = await _read_json(request, 4096)
        except (ValueError, TypeError):
            return _json(422, {"error": {"type": "invalid_request", "request_id": request_id, "message": "malformed JSON body", "retryable": False}})
        sid = body.get("session")
        status, payload = service.stop_session(sid if isinstance(sid, str) else "")
        return _json(status, {**payload, "request_id": request_id})

    @app.post("/v1/generate")
    async def post_generate(request: Request):
        err = _validate_post(request)
        if err is not None:
            return err
        request_id = _request_id(request)
        try:
            body = await _read_json(request, 4096)
        except (ValueError, TypeError):
            return _json(422, {"error": {"type": "invalid_request", "request_id": request_id, "message": "malformed JSON body", "retryable": False}})
        case = body.get("case", service.case)
        cycles = body.get("cycles", service.cycles)
        profile = body.get("profile", service.profile)
        sample = body.get("sample")
        cache_dir = body.get("cache_dir")
        if isinstance(case, str):
            case = case.removeprefix("guide")
        if cache_dir is not None:
            try:
                work = Path(str(cache_dir)).resolve()
                trusted = (
                    work.parent == service.prepare_root
                    and re.fullmatch("[a-f0-9]{24}", work.name)
                    and isinstance(sample, str)
                    and SAMPLE_RE.fullmatch(sample)
                    and (work / sample).resolve().parent == work
                    and (work / sample).is_file()
                )
            except (ValueError, OSError):
                trusted = False
            if not trusted:
                return _json(422, {"error": {"message": "请重新准备上传素材"}})
            cache_dir = str(work)
        if (
            case not in CASES
            or type(cycles) is not int
            or cycles not in CYCLES
            or not isinstance(profile, str)
            or profile not in PROFILES
            or (sample is not None and not SAMPLE_RE.fullmatch(str(sample)))
            or (cache_dir is not None and not Path(str(cache_dir)).is_dir())
        ):
            return _json(422, {"error": {"type": "invalid_request", "request_id": request_id, "message": "case 01/04/09/12, cycles 1-3, profile " + "/".join(PROFILES) + " and an existing cache_dir", "retryable": False}})
        if not service.begin("generate", {"case": case, "cycles": cycles, "profile": profile}, request_id):
            return _json(503, {"error": {"type": "session_busy", "request_id": request_id, "message": "The GPU is in use", "retryable": True}})
        try:
            status, payload = await _run_sync(service.run, case, cycles, request_id, profile, sample, cache_dir)
        except OSError as exc:
            status, payload = 500, {"error": {"type": "generation_error", "request_id": request_id, "message": str(exc), "retryable": False}}
        finally:
            service.end()
        return _json(status, payload)

    @app.websocket("/v1/realtime/video")
    async def realtime_video_ws(websocket: WebSocket):
        runtime = service.get_ws_runtime() if ws_session_runner is None else None
        await handle_realtime_ws(websocket, service, runtime=runtime, session_runner=ws_session_runner)

    return app


def _print_startup_banner(
    host: str, port: int, *, already_running: bool = False, pid: int | None = None
) -> None:
    urls = _display_urls(host, port)
    prefix = "Already running" if already_running else "Joi Avatar Turbo ready"
    print(f"{prefix}:", flush=True)
    actual_pid = pid if pid is not None else (None if already_running else os.getpid())
    if actual_pid is not None:
        print(f"  PID:           {actual_pid}", flush=True)
    print(f"  Local URL:     {urls['http']}", flush=True)
    print(f"  Live Studio:   {urls['live']}", flush=True)
    print(f"  WebSocket URL: {urls['ws']}", flush=True)
    if urls["lan_ws"]:
        print(f"  LAN HTTP URL:  {urls['lan_http']}", flush=True)
        print(f"  LAN WS URL:    {urls['lan_ws']}", flush=True)
    print(f"  DSH Plugin H3_WS_URL: {urls['lan_ws'] or urls['ws']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1; use 0.0.0.0 for LAN/remote DSH)")
    parser.add_argument("--open", action="store_true", dest="open_page")
    parser.add_argument("--no-open", action="store_false", dest="open_page")
    parser.set_defaults(open_page=False)
    parser.add_argument("--port", type=int, default=8834)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/turbo")
    parser.add_argument("--prepare-root", type=Path, default=ROOT / "outputs/prepare")
    parser.add_argument("--case", type=lambda s: s.removeprefix("guide"), choices=CASES, default="04")
    parser.add_argument("--cycles", type=int, choices=CYCLES, default=1)
    mode_sel = parser.add_mutually_exclusive_group()
    mode_sel.add_argument("--profile", choices=PROFILES, default=None)
    mode_sel.add_argument(
        "--realtime",
        choices=tuple(REALTIME_ALIASES),
        default=None,
        help="shortcut matching launch.sh: 720 (recavsr720, default on RTX 4090 square / RTX 5090 / 5090 D), 540/528 (sr528, 16:9/9:16 on 4090), 448 (h3only448, native 448x448 no SR), 352 (h3only352)",
    )
    mode_sel.add_argument(
        "--preset",
        default=None,
        help="JSON preset ID or alias from configs/presets/ (run `python run.py presets` to list)",
    )
    mode_sel.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a preset JSON file (e.g. configs/presets/rtx4090_720p_square.json)",
    )
    parser.add_argument("--encode-device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    try:
        _, detected_gpu_name, _ = detect_gpu_info(0)
    except Exception:
        detected_gpu_name = None
    if args.preset or args.config:
        try:
            active_preset = get_preset(args.config if args.config else args.preset)
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
        for key, value in preset_to_env(active_preset).items():
            os.environ[key] = value
        args.profile = active_preset["pipeline"]["profile"]
    else:
        args.profile = resolve_profile(args.profile, realtime=args.realtime, gpu_name=detected_gpu_name)
    if args.profile == "recavsr720" and os.name != "nt":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if "," in os.getenv("CUDA_VISIBLE_DEVICES", ""):
        parser.error("Select one GPU with CUDA_VISIBLE_DEVICES")
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    if not 0 < args.port < 65536:
        parser.error("invalid port")
    import http.client

    urls = _display_urls(args.host, args.port)
    # Check if the port is already occupied by an existing Joi Avatar service
    probe_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name != "nt":
            probe_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        else:
            probe_sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        probe_sock.bind((args.host, args.port))
    except OSError as exc:
        probe_sock.close()
        probe = http.client.HTTPConnection("127.0.0.1", args.port, timeout=3)
        existing_pid = None
        try:
            probe.request("GET", "/healthz")
            reply = probe.getresponse()
            info = json.loads(reply.read(16384)) if reply.status == 200 else {}
            if reply.status != 200 or info.get("service") != SERVICE_ID:
                parser.error("Port already in use. Choose another --port")
            existing_pid = info.get("pid")
        except (ValueError, OSError, AttributeError, http.client.HTTPException):
            parser.error(f"Cannot open local port: {exc}. Choose another --port")
        finally:
            probe.close()
        _print_startup_banner(args.host, args.port, already_running=True, pid=existing_pid)
        if args.open_page:
            webbrowser.open(urls["http"])
        return
    probe_sock.close()

    service = Service(
        args.out, args.case, args.cycles, args.profile, args.encode_device, args.prepare_root
    )
    try:
        import uvicorn
        app = create_asgi_app(service, bind_host=args.host, port=args.port)
    except ImportError as exc:
        parser.error(
            f"HTTP + WebSocket service requires fastapi, uvicorn and websockets ({exc}). "
            "Install them with: pip install -r requirements/turbo.txt"
        )

    _print_startup_banner(args.host, args.port)
    if args.open_page:
        webbrowser.open(urls["http"])
    try:
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level="warning",
            ws_max_size=32 * 1024 * 1024,
            ws_ping_interval=None,
            ws_ping_timeout=None,
        )
    except KeyboardInterrupt:
        pass
    finally:
        service.close()


if __name__ == "__main__":
    main()
