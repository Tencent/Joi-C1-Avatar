# Modified for Joi Avatar, with external model paths and a single-GPU runtime.
"""Set up an isolated Joi Avatar environment and validate one finite job through localhost."""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import platform
import shutil
import socket
import struct
import subprocess
import sys
import threading
from pathlib import Path

ENTRY = Path(__file__).resolve()
# Published wheel digests. Do not infer ABI or trust a filename alone.
WHEELS = {
    "Windows": (
        "kingbri1",
        "2.8.2",
        "cu128torch2.8.0cxx11abiFALSE",
        "win_amd64",
        "cc4c7ea59da66d61e8a14bc7cb0396f24c76a33b18e280ea6eea2274d09396d7",
    ),
    "Linux": (
        "Dao-AILab",
        "2.8.3.post2",
        "cu12torch2.8cxx11abiTRUE",
        "linux_x86_64",
        "92aabf18ecfcf5d620ac7fe97fafe88f83e714b7a790e4bf219dff4a404cfb38",
    ),
}
INDEX = "https://download.pytorch.org/whl/cu128"
VENV_MARK = ".joi-avatar-turbo"
LEGACY_VENV_MARKS = (".joi-avatar-4090",)
REQUIRED = (
    "scripts/turbo_assets.py",
    "scripts/turbo_assets.json",
    "requirements/4090.txt",
    "requirements/turbo.txt",
    "scripts/serve_turbo.py",
    "scripts/realtime_ws.py",
    "scripts/h3_runtime_opt.py",
    "scripts/infer_turbo.py",
    "scripts/studio/index.html",
    "scripts/elite44l/prepare_input.py",
    "scripts/elite44l/qwen_cpu.py",
    "tools/serve_vis.py",
    "scripts/elite44l/packed.py",
    "avatar/h3/model.py",
    "avatar/h3/dis_splice.py",
    "avatar/h3/quicksrnet.py",
    "avatar/h3/recavsr720.py",
    "avatar/h3/recavsr/LICENSE",
    "LICENSE",
    "licenses/MiniMax-H3.txt",
    "scripts/profiles.py",
)


def wheel_info(system):
    org, version, suffix, platform_tag, sha = WHEELS[system]
    filename = f"flash_attn-{version}+{suffix}-cp311-cp311-{platform_tag}.whl"
    url = f"https://github.com/{org}/flash-attention/releases/download/v{version}/{filename}"
    return filename, url, sha


def wheel(system, cache, python):
    name, url, sha = wheel_info(system)
    path = cache / name
    cache.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        subprocess.run(
            [
                python,
                "-m",
                "pip",
                "download",
                "--disable-pip-version-check",
                "--no-deps",
                "--timeout",
                "120",
                "--retries",
                "2",
                "--no-index",
                "--dest",
                cache,
                url + "#sha256=" + sha,
            ],
            check=True,
        )
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"SHA-256 mismatch: {path}. No installation attempted for this wheel.")
    return path


def environment_python(root):
    return root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def is_windowsapps_stub(executable) -> bool:
    parts = [p for p in str(executable).replace("\\", "/").lower().split("/") if p]
    return "windowsapps" in parts


def python_diagnostics() -> dict:
    exe = Path(sys.executable)
    base = Path(getattr(sys, "_base_executable", sys.executable))
    real = exe.resolve() if exe.exists() else exe
    return dict(
        python=sys.version.split()[0],
        python_implementation=sys.implementation.name,
        python_arch=platform.architecture()[0],
        python_executable=str(exe),
        python_realpath=str(real),
        python_base_executable=str(base),
        windowsapps_stub=is_windowsapps_stub(exe) or is_windowsapps_stub(base),
    )


def _parse_compute_cap(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    parts = raw.strip().split(".")
    if len(parts) == 2 and all(p.isdigit() for p in parts):
        return (int(parts[0]), int(parts[1]))
    return None


def detect_gpu_spec() -> dict:
    """Probe the selected GPU (name, compute capability, total/used/free VRAM) via nvidia-smi or torch."""
    name: str | None = None
    cap: tuple[int, int] | None = None
    total_bytes: int | None = None
    used_bytes: int | None = None
    free_bytes: int | None = None
    source: str | None = None
    visible = (os.getenv("CUDA_VISIBLE_DEVICES") or "0").split(",")[0].strip() or "0"
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            proc = subprocess.run(
                [
                    nvsmi,
                    "-i",
                    visible,
                    "--query-gpu=name,memory.total,compute_cap,memory.used,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                if lines:
                    parts = [p.strip() for p in lines[0].split(",")]
                    if len(parts) >= 2:
                        name = parts[0] or None
                        if parts[1].replace(".", "", 1).isdigit():
                            total_bytes = int(float(parts[1]) * 2**20)
                        if len(parts) >= 3:
                            cap = _parse_compute_cap(parts[2])
                        if len(parts) >= 4 and parts[3].replace(".", "", 1).isdigit():
                            used_bytes = int(float(parts[3]) * 2**20)
                        if len(parts) >= 5 and parts[4].replace(".", "", 1).isdigit():
                            free_bytes = int(float(parts[4]) * 2**20)
                        source = "nvidia-smi"
        except Exception:
            pass
    if name is None or cap is None or total_bytes is None or free_bytes is None:
        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                name = name or str(props.name)
                cap = cap or (int(props.major), int(props.minor))
                total_bytes = total_bytes or int(props.total_memory)
                if free_bytes is None:
                    free_b, total_b = torch.cuda.mem_get_info(0)
                    free_bytes = int(free_b)
                    used_bytes = max(0, int(total_b) - int(free_b))
                source = source or "torch"
        except Exception:
            pass
    return {
        "name": name,
        "compute_capability": f"{cap[0]}.{cap[1]}" if cap is not None else None,
        "capability_tuple": cap,
        "vram_gib": round(total_bytes / float(2**30), 2) if total_bytes is not None else None,
        "vram_used_gib": round(used_bytes / float(2**30), 2) if used_bytes is not None else None,
        "vram_free_gib": round(free_bytes / float(2**30), 2) if free_bytes is not None else None,
        "total_memory_bytes": total_bytes,
        "probe_source": source,
    }


def probe_realtime_ws(host: str, port: int, ws_path: str, timeout: float = 5.0) -> dict:
    """Verify HTTP 101 WebSocket upgrade and structured invalid_request error without touching GPU."""
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    expected_accept = base64.b64encode(
        hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
    ).decode("ascii")
    path = ws_path if ws_path.startswith("/") else "/" + ws_path
    request = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    ).encode("ascii")

    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(request)
        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise RuntimeError(f"WebSocket handshake closed early on {path}")
            buf.extend(chunk)
        header_end = buf.index(b"\r\n\r\n")
        header_lines = buf[:header_end].decode("latin1").split("\r\n")
        del buf[: header_end + 4]
        status_line = header_lines[0] if header_lines else ""
        if " 101 " not in status_line:
            raise RuntimeError(f"WebSocket upgrade on {path} failed: {status_line}")
        headers = {}
        for line in header_lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        if headers.get("sec-websocket-accept") != expected_accept:
            raise RuntimeError(f"Invalid Sec-WebSocket-Accept on {path}")

        def send_frame(opcode: int, payload: bytes) -> None:
            mask = os.urandom(4)
            n = len(payload)
            hdr = bytearray([0x80 | opcode])
            if n < 126:
                hdr.append(0x80 | n)
            elif n < 65536:
                hdr.append(0x80 | 126)
                hdr.extend(struct.pack("!H", n))
            else:
                hdr.append(0x80 | 127)
                hdr.extend(struct.pack("!Q", n))
            hdr.extend(mask)
            masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            sock.sendall(bytes(hdr) + masked)

        def read_exact(count: int) -> bytes:
            while len(buf) < count:
                chunk = sock.recv(4096)
                if not chunk:
                    raise RuntimeError(f"WebSocket closed before sending validation error on {path}")
                buf.extend(chunk)
            out = bytes(buf[:count])
            del buf[:count]
            return out

        send_frame(0x1, b'{"type":"session.start"}')
        reply = None
        for _ in range(4):
            b0, b1 = read_exact(2)
            opcode = b0 & 0x0F
            masked = bool(b1 & 0x80)
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", read_exact(8))[0]
            mask_key = read_exact(4) if masked else b""
            payload = read_exact(length)
            if masked:
                payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
            if opcode == 0x9:  # ping -> pong
                send_frame(0xA, payload)
                continue
            if opcode == 0x1:
                reply = json.loads(payload.decode("utf-8"))
                break
            if opcode == 0x8:
                break
        try:
            send_frame(0x8, struct.pack("!H", 1000))
        except OSError:
            pass
    if not isinstance(reply, dict) or reply.get("type") != "error" or reply.get("code") != "invalid_request":
        raise RuntimeError(f"Unexpected WebSocket validation reply on {path}: {reply!r}")
    return reply


def install(root, system):
    env = root / ".venv"
    python = environment_python(root)
    if env.is_symlink() or env.resolve() != env:
        raise ValueError("Refusing to modify a redirected .venv")
    if env.exists() and not any((env / mark).is_file() for mark in (VENV_MARK, *LEGACY_VENV_MARKS)):
        raise ValueError(
            "Existing .venv belongs to another setup. Test it with --current or use a fresh project directory."
        )
    if not python.exists():
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
        (env / VENV_MARK).write_text("Joi C1-Avatar Turbo, CPython 3.11\n", encoding="utf8")
    subprocess.run(
        [python, "-c", "import sys; assert sys.version_info[:2]==(3,11) and sys.prefix!=sys.base_prefix"],
        check=True,
    )

    def pip(*args):
        subprocess.run(
            [
                python,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--retries",
                "3",
                "--timeout",
                "120",
                *args,
            ],
            check=True,
        )

    pip("pip>=24.2", "setuptools<81", "wheel", "packaging", "ninja", "psutil")
    pip("torch==2.8.0+cu128", "torchvision==0.23.0+cu128", "--index-url", INDEX)
    pip("triton-windows==3.4.0.post21" if system == "Windows" else "triton==3.4.0")
    pip("--only-binary=:all:", "--no-deps", "comfy-kitchen==0.2.43")
    if system == "Windows":
        # comfy-kitchen==0.2.43 NVFP4 links CUDA 13 cublasLt64_13.dll while torch==2.8.0+cu128
        # bundles CUDA 12 cublasLt64_12.dll. Install nvidia-cublas 13.x and register its bin dir
        # via a non-underscore .pth file (Python's site module skips _*.pth files).
        pip("--only-binary=:all:", "--no-deps", "nvidia-cublas==13.11.0.59")
        site_packages = env / "Lib" / "site-packages"
        pth_path = site_packages / "joi_cublaslt_path.pth"
        pth_path.write_text(
            "import os, pathlib, sys; p = pathlib.Path(sys.prefix) / 'Lib' / 'site-packages' / 'nvidia' / 'cu13' / 'bin' / 'x86_64'; "
            "p.is_dir() and (os.environ.__setitem__('PATH', str(p) + os.pathsep + os.environ.get('PATH', '')), "
            "hasattr(os, 'add_dll_directory') and os.add_dll_directory(str(p)))\n",
            encoding="utf-8",
        )
    pip("-r", str(root / "requirements/turbo.txt"))
    # Check the linked PyTorch ABI, Triton native runtime, and comfy-kitchen W4A8 extension
    # before FA wheel or large weight downloads.
    code = (
        "import torch, triton; from comfy_kitchen.backends import cuda as ck; "
        "assert torch.__version__.startswith('2.8.0+cu128') and torch.cuda.is_available(); "
        "assert ck._EXT_AVAILABLE and hasattr(ck, 'w4a8_packed_linear'), 'comfy-kitchen W4A8 extension unavailable'; "
        "print(torch.cuda.get_device_name(0), torch.__version__, 'triton=' + triton.__version__, "
        "'ck_cublaslt=' + str(bool(getattr(ck, '_CUBLASLT_AVAILABLE', False))), "
        "'ck_int8=' + str(hasattr(ck, 'int8_linear')))"
    )
    if system == "Linux":
        code += "; assert torch.compiled_with_cxx11_abi(), 'Expected CXX11 ABI TRUE'"
    probe = subprocess.run([python, "-c", code], capture_output=True, text=True)
    if probe.stdout:
        print(probe.stdout, end="", flush=True)
    if probe.returncode != 0:
        detail = (probe.stderr or "").strip()
        if system == "Windows" and ("libtriton" in detail or "DLL load failed" in detail):
            raise RuntimeError(
                "Triton DLL failed to load during install. Update the Microsoft Visual C++ Redistributable "
                "or recreate .venv with a newer official 64-bit CPython 3.11 interpreter whose base runtime "
                f"is up to date.\n{detail}"
            )
        if "803" in detail or "unsupported display driver" in detail.lower():
            raise RuntimeError(
                "CUDA Error 803 detected. Update the NVIDIA driver or strip /usr/local/cuda-*/compat from "
                f"LD_LIBRARY_PATH in container environments.\n{detail}"
            )
        raise RuntimeError(
            "CUDA/Triton/comfy-kitchen runtime check failed after install. See SKILL.md Failure recovery.\n"
            f"{detail}"
        )
    try:
        pip("--no-deps", str(wheel(system, root / ".cache/joi-avatar-setup", python)))
    except Exception as exc:
        raise RuntimeError(
            f"FlashAttention wheel install failed ({exc}). Check network/glibc/ABI in SKILL.md Failure recovery "
            "(or use --current with a locally built flash-attn wheel / JOI_ATTENTION_BACKEND=sdpa fallback)."
        ) from exc
    subprocess.run([python, "-m", "pip", "check"], check=True)
    return python


PROFILE_CHOICES = ("sr528", "h3only352", "h3only448", "recavsr720")
DEFAULT_PROFILE = "sr528"


def needs(assets, args):
    from h3_runtime_opt import select_h3_352_route
    from profiles import (
        default_profile_for_gpu,
        is_rtx_4090,
        is_rtx_5090_d,
        is_square_only_mode,
        resolve_profile,
        resolve_recavsr720_mode,
        resolve_video_codec,
        schedule,
    )
    assets.setup_sys_path()
    from avatar.h3.prompt_cpu import resolve_qwen_cpu_plan

    gpu_spec = detect_gpu_spec()
    if args.profile is None:
        args.profile = resolve_profile(None, gpu_name=gpu_spec["name"])
    scopes = ("demo", "upload") if args.scope == "all" else (args.scope,)
    status = assets.inventory()
    skip_quicksr = args.profile != "sr528"
    groups = set(g for scope in scopes for g in assets.groups(scope, args.profile))
    if "layers" in groups and status["missing"]["layers"]:
        groups.add("gguf")
    missing = {
        group: [
            n
            for n in status["missing"][group]
            if not (skip_quicksr and n == assets.QUICKSR_NAME)
            and assets.selected(n, args.case, args.upstream_only)
        ]
        for group in sorted(groups)
    }
    joi_files = [name for files in missing.values() for name in files if assets.joi_asset(name)]
    size = sum(status["sizes"][group].get(n, 0) for group, items in missing.items() for n in items)
    if not status["has_local_shard"] and assets.VISION in missing.get("qwen", []):
        size += 3270697008
    route = select_h3_352_route(
        args.profile,
        capability=gpu_spec["capability_tuple"],
        gpu_name=gpu_spec["name"],
        total_memory_bytes=gpu_spec["total_memory_bytes"],
        is_windows=platform.system() == "Windows",
    )
    gpu_is_4090 = is_rtx_4090(gpu_spec["name"])
    supports_recavsr720 = bool(
        (route["is_rtx_50_series"] and (gpu_spec["total_memory_bytes"] or 0) >= int(28 * 2**30))
        or gpu_is_4090
    )
    square_only = is_square_only_mode(args.profile, gpu_name=gpu_spec["name"])
    gpu_summary = {
        "name": gpu_spec["name"],
        "compute_capability": gpu_spec["compute_capability"],
        "vram_gib": gpu_spec["vram_gib"],
        "vram_used_gib": gpu_spec["vram_used_gib"],
        "vram_free_gib": gpu_spec["vram_free_gib"],
        "is_rtx_50_series": route["is_rtx_50_series"],
        "is_rtx_5090_d": is_rtx_5090_d(gpu_spec["name"]),
        "is_rtx_4090": gpu_is_4090,
        "vram_le_16g": route["vram_le_16g"],
        "supports_recavsr720": supports_recavsr720,
        "probe_source": gpu_spec["probe_source"],
    }
    inference_route = {
        "route": route["route"],
        "profile": args.profile,
        "default_profile": default_profile_for_gpu(gpu_name=gpu_spec["name"]),
        "recommended_profile": args.profile,
        "supports_recavsr720": supports_recavsr720,
        "square_only": square_only,
        "h3_quantization": route["h3_quantization"],
        "h3_nvfp4": route["h3_nvfp4"],
        "h3_50series_p0": route["h3_50series_p0"],
        "cuda_pool_gib": route["cuda_pool_gib"],
        "weight_file": route["weight_file"],
        "recavsr720_mode": (resolve_recavsr720_mode(gpu_name=gpu_spec["name"]) if args.profile == "recavsr720" else None),
        "recavsr720_schedule": (schedule("recavsr720", gpu_name=gpu_spec["name"]) if args.profile == "recavsr720" else None),
        "recavsr720_quant": (os.getenv("JOI_RECAVSR_QUANT", "int8_convrot") if args.profile == "recavsr720" else None),
        "recavsr720_color_fix": (os.getenv("JOI_RECAVSR_COLOR_FIX", "wavelet_ema") if args.profile == "recavsr720" else None),
        "video_codec": resolve_video_codec(args.profile, gpu_name=gpu_spec["name"]),
    }
    qwen_cpu = resolve_qwen_cpu_plan()
    print(
        json.dumps(
            dict(
                **python_diagnostics(),
                platform=platform.system(),
                gpu=gpu_summary,
                inference_route=inference_route,
                qwen_cpu=qwen_cpu,
                model_root=str(assets.MODEL_ROOT),
                recavsr_dir=str(assets.resolve_recavsr_dir(assets.MODEL_ROOT)),
                profile=args.profile,
                scopes=scopes,
                case=args.case,
                missing={g: len(v) for g, v in missing.items()},
                quicksrnet_converted=bool(status.get("quicksrnet_converted")),
                quicksrnet_source_cached=bool(status.get("has_quicksrnet_source")),
                recavsr720_ready=bool(status.get("recavsr720_ready")),
                taeh3_legacy_detected=bool(status.get("taeh3_legacy_detected")),
                upstream_only=args.upstream_only,
                missing_joi_files=joi_files,
                gguf_source=assets.GGUF_REPO if missing.get("gguf") else None,
                hf_endpoint=os.getenv("HF_ENDPOINT") or "https://huggingface.co",
                hf_mirror_fallback=assets.hf_mirror_endpoint(),
                estimated_asset_gib=round(size / 2**30, 2),
                free_gib=status["free_gib"],
                modules=status["modules"],
                fa2=wheel_info(platform.system())[0],
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    return scopes, missing, size


def prepare_assets(assets, args, scopes, missing):
    for files in missing.values():
        for name in files:
            if assets.joi_asset(name):
                assets.model_source(name)
    for scope in scopes:
        cmd = [
            sys.executable,
            "-B",
            "-u",
            "scripts/turbo_assets.py",
            "prepare",
            "--scope",
            scope,
            "--profile",
            args.profile,
        ]
        if args.upstream_only:
            cmd.append("--upstream-only")
        if scope == "demo":
            cmd.extend(["--case", args.case])
        subprocess.run(cmd, check=True)


def smoke(root, args):
    import av
    from profiles import SKIP_S0, output_dimensions, schedule
    from serve_turbo import Service, Handler, LocalServer

    out = root / "outputs/turbo"
    svc = Service(out, args.case, 1, args.profile, "cuda", root / "outputs/prepare")
    Handler.service = svc
    with LocalServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def call(route, body=None):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=1800)
            try:
                raw = json.dumps(body).encode() if body is not None else None
                conn.request(
                    "GET" if raw is None else "POST", route, raw, {"Content-Type": "application/json"}
                )
                response = conn.getresponse()
                data = response.read()
                if response.status != 200:
                    raise RuntimeError(f"{route} {response.status}: {data.decode('utf8', 'replace')[-1300:]}")
                return json.loads(data) if route != "/" else data
            finally:
                conn.close()

        try:
            if not call("/healthz")["ready"] or b"studio.js" not in call("/"):
                raise RuntimeError("HTTP service or webpage is not ready")
            job = dict(case=args.case, profile=args.profile, cycles=1)
            if args.image:

                def encode(p):
                    return base64.b64encode(p.read_bytes()).decode("ascii") if p else None

                if sum(f.stat().st_size for f in [args.image, args.audio] if f) > 70 * 2**20:
                    raise ValueError("Image and audio exceed 70 MiB")
                prep = call(
                    "/v1/prepare",
                    dict(
                        image=encode(args.image),
                        audio=encode(args.audio),
                        duration=None if args.audio else 3,
                        prompt=args.prompt,
                        profile=args.profile,
                    ),
                )
                job.update(sample=prep["sample"], cache_dir=prep["cache_dir"])
            result = call("/v1/generate", job)
            if not call("/readyz")["ready"]:
                raise RuntimeError("Service did not become idle after generation")
        finally:
            svc.close()
            server.shutdown()
            thread.join()
    directory = out / result["request_id"]
    mp4 = directory / Path(result["path"]).name
    report = directory / Path(result["report"]).name
    metrics = json.loads(report.read_text("utf8"))
    cfg = schedule(args.profile, gpu_name=metrics.get("gpu_name"))
    expected_s0 = SKIP_S0 if cfg["reuse"] else []
    s0, s1, s2 = metrics["skip_layers_by_step"]
    if (
        metrics["published"]
        or metrics["physical_layers"] != 44
        or len(metrics["saved_videos"]) != 1
        or s0 != expected_s0
        or len(s1) != cfg["reuse"]
        or s2
        or metrics["clean_interval"] != cfg["clean"]
        or metrics["history"] != cfg["history"]
        or metrics["sink"] != cfg["sink"]
    ):
        raise ValueError(f"Unexpected schedule: {report}")
    if metrics["profile"] != args.profile or metrics["fps"] <= 0:
        raise ValueError(f"Unexpected inference profile or throughput: {report}")
    if cfg.get("sr") == "quicksr_1.5x" and metrics.get("sr") != "QuickSRNet_Small_1.5x":
        raise ValueError(f"Expected QuickSRNet_Small_1.5x super-resolution in report: {report}")
    if cfg.get("sr") == "recavsr_720p" and not str(metrics.get("sr", "")).startswith("ReCaVSR-5B"):
        raise ValueError(f"Expected ReCaVSR-5B 720p super-resolution in report: {report}")
    expected_hw, _ = output_dimensions(
        args.profile,
        metrics["aspect"],
        (metrics["native_height"], metrics["native_width"]),
    )
    with av.open(str(mp4)) as container:
        video = container.streams.video[0]
        if video.average_rate != 24 or video.codec_context.name != "h264" or not container.streams.audio:
            raise ValueError(f"Expected H.264 24 FPS and audio: {mp4}")
        if container.streams.audio[0].codec_context.name != "aac":
            raise ValueError(f"Missing AAC audio: {mp4}")
        if (video.width, video.height) != (metrics["width"], metrics["height"]):
            raise ValueError(f"Resolution differs from report: {mp4}")
        if (video.height, video.width) != expected_hw:
            raise ValueError(
                f"Expected {expected_hw[1]}x{expected_hw[0]} for profile {args.profile}, "
                f"got {video.width}x{video.height}: {mp4}"
            )
        frames = sum(1 for _ in container.decode(video=0))
        if (
            frames < 1
            or frames != metrics["saved_videos"][0]["video_frames"]
            or (video.frames and frames != video.frames)
        ):
            raise ValueError(f"Video failed full decode: {mp4}")
        with av.open(str(mp4)) as audio:
            if not sum(frame.samples for frame in audio.decode(audio=0)):
                raise ValueError(f"No decodable audio: {mp4}")
        print(
            json.dumps(
                dict(
                    gpu=metrics["gpu_name"],
                    profile=metrics["profile"],
                    sr=metrics.get("sr"),
                    recavsr720_mode=metrics.get("recavsr720_mode"),
                    recavsr=metrics.get("recavsr"),
                    video_codec=metrics.get("video_codec"),
                    quantization=metrics.get("quantization"),
                    mp4=str(mp4),
                    report=str(report),
                    frames=frames,
                    width=video.width,
                    height=video.height,
                    fps=metrics["fps"],
                    peak_allocated_mib=metrics["peak_mib"],
                    board_peak_mib=metrics["gpu_peak_mib"],
                    warmup_s=metrics["warmup_seconds"],
                ),
                ensure_ascii=False,
                indent=2,
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("plan", "install", "prepare", "verify", "bench-cpu", "smoke", "setup", "serve", "health")
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--current", action="store_true", help="Use current interpreter without installing packages"
    )
    parser.add_argument(
        "--upstream-only",
        action="store_true",
        help="Plan or prepare third-party files without Joi weights, examples or a GPU check",
    )
    parser.add_argument("--scope", choices=("demo", "all", "upload"), default="upload")
    parser.add_argument("--case", choices=("01", "04", "09", "12"), default="04")
    parser.add_argument("--profile", choices=PROFILE_CHOICES, default=None)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for serve (use 0.0.0.0 for remote DSH access)")
    parser.add_argument("--port", type=int, default=8834)
    parser.add_argument(
        "--hf-endpoint",
        help="Optional Hugging Face endpoint override (for example https://hf-mirror.com)",
    )
    parser.add_argument(
        "--probe-ws",
        action="store_true",
        help="Require an HTTP 101 WebSocket upgrade probe during health",
    )
    args = parser.parse_args()
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint.strip().rstrip("/")
    if not 1 <= args.port <= 65535:
        parser.error("Invalid local port")
    if args.upstream_only and args.action not in ("plan", "prepare"):
        parser.error("--upstream-only requires plan or prepare")
    if args.audio and not args.image or args.image and args.scope == "demo":
        parser.error("For custom input, supply --scope upload or all, --image and optional --audio")
    if args.action in ("smoke", "setup") and args.scope == "upload" and not args.image:
        parser.error("Use prepare for weights only, or supply --image for an upload test")
    if args.current and args.action == "install":
        parser.error("--current does not change the selected environment")
    if args.gpu is not None:
        if args.gpu < 0:
            parser.error("Select a single non-negative GPU index")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if "," in os.getenv("CUDA_VISIBLE_DEVICES", ""):
        parser.error("Select one GPU using --gpu")
    root = args.root.resolve()
    for name in REQUIRED:
        if not (root / name).is_file():
            parser.error(f"Need the Joi C1-Avatar Turbo source tree. Missing {root / name}")
    if args.image:
        args.image = args.image.resolve(strict=True)
    if args.audio:
        args.audio = args.audio.resolve(strict=True)
    os.chdir(root)
    sys.path.insert(0, str(root / "scripts"))
    import turbo_assets

    system = platform.system()
    if system not in WHEELS or platform.machine().lower() not in ("x86_64", "amd64"):
        parser.error("Expected Windows x64 or Linux x86_64")
    scopes, missing, size = needs(turbo_assets, args)
    if args.action == "plan":
        return
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("TRITON_CACHE_DIR", str(root / ".cache" / ".triton"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(root / ".cache" / ".inductor"))
    if is_windowsapps_stub(sys.executable) or is_windowsapps_stub(getattr(sys, "_base_executable", sys.executable)):
        parser.error(
            "Detected a Windows Store WindowsApps Python stub. Invoke a real 64-bit CPython 3.11 executable path."
        )
    if platform.architecture()[0] != "64bit":
        parser.error("Expected a 64-bit Python interpreter")
    if sys.implementation.name != "cpython" or (
        sys.version_info[:2] != (3, 11) and not (args.current and sys.version_info[:2] == (3, 12))
    ):
        parser.error("Use CPython 3.11 to install or a compatible 3.11/3.12 environment with --current")
    if args.action in ("setup", "prepare") and size > turbo_assets.inventory()["free_gib"] * 2**30:
        parser.error("Insufficient model disk space for the selected models")
    if not args.current:
        python = environment_python(root)
        if args.action in ("install", "setup"):
            if system == "Linux":
                libc, version = platform.libc_ver()
                if libc != "glibc" or tuple(map(int, version.split(".")[:2])) < (2, 32):
                    parser.error(
                        "Pinned Linux FA2 wheel requires glibc >= 2.32. Use a compatible environment or --current with a locally built FA2."
                    )
            python = install(root, system)
        if not python.is_file():
            parser.error("Run install first or use --current with an existing environment")
        if args.action == "install":
            return
        # Use absolute input paths when switching from a skill installed outside the project.
        cmd = [
            python,
            "-B",
            "-u",
            str(ENTRY),
            args.action,
            "--current",
            "--scope",
            args.scope,
            "--case",
            args.case,
            "--profile",
            args.profile,
        ]
        cmd.extend(["--host", args.host, "--port", str(args.port)])
        if args.hf_endpoint:
            cmd.extend(["--hf-endpoint", args.hf_endpoint])
        if args.probe_ws:
            cmd.append("--probe-ws")
        if args.upstream_only:
            cmd.append("--upstream-only")
        if args.image:
            cmd.extend(["--image", str(args.image), "--prompt", args.prompt])
        if args.audio:
            cmd.extend(["--audio", str(args.audio)])
        subprocess.run(cmd, check=True)
        return
    if args.action == "health":
        from serve_turbo import SERVICE_ID

        status = {}
        for route in ("/healthz", "/readyz", "/", "/live"):
            conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=5)
            try:
                conn.request("GET", route)
                response = conn.getresponse()
                data = response.read()
                if response.status != 200:
                    raise RuntimeError(f"{route} returned {response.status}")
                if route == "/healthz":
                    status = json.loads(data)
                    if status.get("service") != SERVICE_ID:
                        raise RuntimeError("Unexpected service on this port")
                if route == "/readyz" and not json.loads(data).get("ready"):
                    raise RuntimeError("Service is busy")
                if route == "/" and b"studio.js" not in data:
                    raise RuntimeError("Studio page is incomplete")
                if route == "/live" and b"<video" not in data:
                    raise RuntimeError("Live page is incomplete")
            finally:
                conn.close()
        ws_path = status.get("realtime_ws_path") or "/v1/realtime/video"
        ws_url = status.get("websocket_url") or f"ws://127.0.0.1:{args.port}{ws_path}"
        ws_probe = None
        if status.get("websocket_url") or args.probe_ws:
            ws_probe = probe_realtime_ws("127.0.0.1", args.port, ws_path)
        print(f"Ready http://127.0.0.1:{args.port}/")
        print(f"Live  http://127.0.0.1:{args.port}/live")
        print(f"WS    {ws_url}")
        if ws_probe is not None:
            print(f"WS101 OK ({ws_probe['code']})")
        if status.get("pid") is not None:
            print(f"PID   {status['pid']}")
        return
    if args.action == "serve":
        cmd = [
            sys.executable,
            "-Bu",
            "run.py",
            "serve",
            "--no-open",
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--profile",
            args.profile,
            "--case",
            args.case,
        ]
        os.execv(sys.executable, cmd)
    if args.action == "bench-cpu":
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from avatar.h3.prompt_cpu import benchmark_qwen_cpu_backends

        report = benchmark_qwen_cpu_backends()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report.get("ok"):
            raise SystemExit(1)
        return
    if args.action == "verify":
        for scope in scopes:
            cmd = [
                sys.executable,
                "-B",
                "run.py",
                "assets",
                "verify",
                "--scope",
                scope,
                "--profile",
                args.profile,
            ]
            if scope == "demo":
                cmd.extend(["--case", args.case])
            subprocess.run(cmd, check=True)
    if args.action in ("setup", "prepare"):
        prepare_assets(turbo_assets, args, scopes, missing)
    if args.action in ("setup", "smoke"):
        smoke(root, args)


if __name__ == "__main__":
    main()
