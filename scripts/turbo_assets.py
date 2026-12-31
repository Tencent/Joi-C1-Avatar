# Modified for Joi Avatar, with external model paths and a single-GPU runtime.
"""Prepare Turbo and pinned external assets for the CLI and local studio. No CUDA on import."""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
from pathlib import Path

from profiles import (
    CHECKPOINT_NAME,
    DEFAULT_PROFILE,
    MANIFEST,
    PROFILES,
    QUICKSR_NAME,
    RECAVSR_DIR_NAME,
    SHA_QUICKSR,
    SHA_TAEH3,
    TAEH3_NAME,
    resolve_profile,
    resolve_recavsr_dir,
)
from bundle_paths import MODELS_DIR, H3_MODEL_DIR, CACHE_DIR, GGUF_PATH, MODEL_ROOT, setup_sys_path

ASSETS = MANIFEST
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
JOI_REPO = "tencent/Joi-C1-Avatar"
JOI_REV = "main"
JOI_CORE_ASSETS = (CHECKPOINT_NAME, TAEH3_NAME)
RECAVSR_GROUP = "recavsr720"
RECAVSR_ASSETS = tuple(ASSETS.get(RECAVSR_GROUP, ()))
LEGACY_TAEH3_SHA = "4fd022bfcab08772fe0536b17ea1a3bbb5625be11e397868d1c5d891863d4c13"
H3_REPO = "MiniMaxAI/MiniMax-H3"
GGUF_REPO = "unsloth/Qwen3-VL-32B-Instruct-GGUF"
GGUF_REV = "b9262a359f54dead8e2609f6146e2fc3398fd0d9"
H3_REV = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
SHARD = "text_encoder/model-00014-of-00014.safetensors"
SHARD_SHA = "e45b6c9998c77ee5a6577f9f47bc76416c1d4d387169e50c4c9d3134ea51b13b"
VISION = "models/qwen_text_encoder/model.visual.safetensors"
QUICKSR_URL = (
    "https://github.com/quic/aimet-model-zoo/releases/download/"
    "phase_2_january_artifacts/quicksrnet_small_1.5x_checkpoint_float32.pth.tar"
)
QUICKSR_SRC_NAME = "quicksrnet_small_1.5x_checkpoint_float32.pth.tar"
QUICKSR_SRC_SHA = "d82f213361f4adc4e85d47728f0a59a3be3014f8013cc6219b0f20507b75487a"
SCOPES = ("demo", "upload")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_legacy_taeh3(path):
    """Detect original upstream madebyollin/taehv weights (same byte size as Joi's H3-fine-tuned TAEH3)."""
    size = ASSETS["core"][TAEH3_NAME][0]
    return path.is_file() and path.stat().st_size == size and file_sha256(path) == LEGACY_TAEH3_SHA


def verify_file(path, expected):
    actual = file_sha256(path)
    if actual != expected:
        if expected == SHA_TAEH3 and actual == LEGACY_TAEH3_SHA:
            raise ValueError(
                f"Legacy upstream {path.name} detected (known cyan/blue teeth color cast on H3). "
                "Run `python run.py assets prepare` to upgrade to Joi's H3-fine-tuned weights/taeh3.safetensors."
            )
        raise ValueError(f"SHA-256 mismatch for {path}. Check the model revision or LFS download.")


def verify(path, expected):
    # Both serializations contain the same 351 BF16 tensors. A previous extractor
    # put __metadata__ at the end of the JSON header, safetensors writes it first.
    if expected == ASSETS["qwen"][VISION][1]:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() in (
                expected,
                "00eaac2776400ccd747dd15bb535ad790553dc43331c4e002402bd17bc7f3df8",
            ):
                return
        raise ValueError(f"Unrecognized Qwen vision tower {path}")
    verify_file(path, expected)


def local(name):
    if name.startswith("models/Qwen3"):
        return GGUF_PATH
    if name.startswith("models/MiniMax-H3/"):
        return H3_MODEL_DIR / name.removeprefix("models/MiniMax-H3/")
    if name.startswith("models/"):
        return MODELS_DIR / name[7:]
    if name.startswith("cache/validation/"):
        return CACHE_DIR / Path(name).name
    if name.startswith(RECAVSR_DIR_NAME + "/"):
        return resolve_recavsr_dir(MODEL_ROOT) / name.removeprefix(RECAVSR_DIR_NAME + "/")
    return MODEL_ROOT / name


def groups(scope, profile=None):
    out = ["core"] + (["vae", "qwen", "layers"] if scope == "upload" else ["samples"])
    if profile == "recavsr720" and RECAVSR_GROUP in ASSETS:
        out.append(RECAVSR_GROUP)
    return out


def dependencies():
    base = [
        "torch",
        "torchvision",
        "triton",
        "comfy_kitchen",
        "safetensors",
        "av",
        "PIL",
        "yaml",
        "numpy",
        "accelerate",
        "tokenizers",
    ]
    core_missing = [m for m in base if importlib.util.find_spec(m) is None]
    if importlib.util.find_spec("flash_attn") is None and importlib.util.find_spec("flash_attn_interface") is None:
        core_missing.append("flash_attn")
    return {
        "core": core_missing,
        **{
            k: [m for m in mods if importlib.util.find_spec(m) is None]
            for k, mods in (
                ("ws", ["fastapi", "uvicorn", "websockets"]),
                ("convert", ["gguf"]),
                ("download", ["huggingface_hub", "requests"]),
                ("recavsr720", ["diffusers", "einops"]),
            )
        },
    }


def inventory():
    missing = {}
    taeh3_legacy = is_legacy_taeh3(local(TAEH3_NAME))
    for key, files in ASSETS.items():
        missing[key] = [
            n
            for n, (size, _) in files.items()
            if not local(n).is_file()
            or local(n).stat().st_size != size
            or (n == TAEH3_NAME and taeh3_legacy)
        ]
    modules = dependencies()
    if sys.version_info[:2] < (3, 11):
        modules["core"].append("Python >= 3.11")
    return dict(
        missing=missing,
        has_local_shard=(H3_MODEL_DIR / SHARD).is_file(),
        quicksrnet_converted=QUICKSR_NAME not in missing["core"],
        has_quicksrnet_source=(MODEL_ROOT / ".cache" / "turbo_assets" / QUICKSR_SRC_NAME).is_file(),
        recavsr720_ready=not missing.get(RECAVSR_GROUP, []),
        taeh3_legacy_detected=taeh3_legacy,
        modules=modules,
        python=sys.version.split()[0],
        sizes={k: {n: s for n, (s, _) in group.items()} for k, group in ASSETS.items()},
        free_gib=round(
            shutil.disk_usage(next(p for p in (MODEL_ROOT, *MODEL_ROOT.parents) if p.exists())).free / 2**30,
            1,
        ),
    )


def joi_asset(name):
    """Turbo provides the packed 44-layer H3 backbone, H3-fine-tuned TAEH3, optional ReCaVSR 720p weights, and optional samples."""
    return name in JOI_CORE_ASSETS or name in ASSETS.get(RECAVSR_GROUP, ()) or name in ASSETS["samples"]


def selected(name, case=None, upstream_only=False):
    if upstream_only and joi_asset(name):
        return False
    return name not in ASSETS["samples"] or not case or name.endswith(case + ".pt")


def verify_group(key, case=None, upstream_only=False, *, skip_quicksr=False):
    count = 0
    for name, (_, sha) in ASSETS[key].items():
        if skip_quicksr and name == QUICKSR_NAME:
            continue
        if not selected(name, case, upstream_only):
            continue
        verify(local(name), sha)
        count += 1
    print("Verified", key, count, flush=True)


def model_source(name=CHECKPOINT_NAME):
    repo = os.getenv("JOI_HF_REPO")
    rev = os.getenv("JOI_HF_REVISION", "")
    if not repo and not rev:
        if name in JOI_CORE_ASSETS or name in ASSETS.get(RECAVSR_GROUP, ()):
            return JOI_REPO, JOI_REV
        raise RuntimeError(
            f"{JOI_REPO} provides Turbo weights without cached examples. Use --scope upload with your own "
            f"portrait or provide {name} under JOI_MODEL_ROOT for the cached demo."
        )
    if not repo or not re.fullmatch("[0-9a-fA-F]{40}", rev):
        raise RuntimeError(
            "Place the required files under JOI_MODEL_ROOT or set JOI_HF_REPO "
            "and JOI_HF_REVISION (40-character commit of a compatible weights repository)."
        )
    return repo, rev


def hf_mirror_endpoint():
    raw = os.getenv("JOI_HF_MIRROR")
    if raw is None:
        return HF_MIRROR_ENDPOINT
    cleaned = raw.strip()
    if cleaned.lower() in ("", "0", "false", "none", "off"):
        return None
    return cleaned.rstrip("/")


def hf_endpoints():
    explicit = os.getenv("HF_ENDPOINT", "").strip().rstrip("/")
    offline = os.getenv("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    mirror = None if offline else hf_mirror_endpoint()
    if explicit:
        endpoints = [explicit]
        if mirror and mirror != explicit and explicit in ("https://huggingface.co", "http://huggingface.co"):
            endpoints.append(mirror)
        return endpoints
    endpoints = [None]
    if mirror:
        endpoints.append(mirror)
    return endpoints


def download(repo, rev, name):
    from huggingface_hub import hf_hub_download

    endpoints = hf_endpoints()
    local_dir = MODEL_ROOT / ".cache" / "turbo_assets" / rev
    for idx, endpoint in enumerate(endpoints):
        label = endpoint or "https://huggingface.co"
        print("Downloading", repo, name, f"({label})", flush=True)
        # Download into a staging directory on the model drive, so that moving a
        # verified multi-GB file into place doesn't need a second copy on C:.
        try:
            kwargs = {"revision": rev, "local_dir": local_dir}
            if endpoint:
                kwargs["endpoint"] = endpoint
            return Path(hf_hub_download(repo, name, **kwargs))
        except Exception as error:
            if getattr(getattr(error, "response", None), "status_code", None) in (401, 403, 404):
                raise RuntimeError(
                    f"无法读取 {repo}/{name}，请确认访问权限、版本及 hf auth login 状态"
                ) from error
            if idx + 1 < len(endpoints):
                next_label = endpoints[idx + 1] or "https://huggingface.co"
                print(
                    f"Hugging Face download via {label} failed ({error}); retrying via {next_label}",
                    flush=True,
                )
                continue
            raise


def quicksrnet_source():
    """Return Qualcomm's official BSD-3 QuickSRNet_Small 1.5x .pth.tar (reusing local cache if valid)."""
    dest = MODEL_ROOT / ".cache" / "turbo_assets" / QUICKSR_SRC_NAME
    if dest.is_file():
        try:
            verify_file(dest, QUICKSR_SRC_SHA)
            return dest
        except ValueError:
            pass
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading", QUICKSR_URL, flush=True)
    response = requests.get(QUICKSR_URL, timeout=90)
    response.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".downloading")
    tmp.write_bytes(response.content)
    verify_file(tmp, QUICKSR_SRC_SHA)
    tmp.replace(dest)
    return dest


def prepare_quicksrnet(source, dest):
    """Verify Qualcomm's official .pth.tar and convert its 8 model tensors into verified safetensors."""
    setup_sys_path()
    from avatar.h3.quicksrnet import convert_quicksrnet_checkpoint

    verify_file(source, QUICKSR_SRC_SHA)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".converting")
    convert_quicksrnet_checkpoint(source, tmp)
    verify(tmp, SHA_QUICKSR)
    tmp.replace(dest)
    print(f"Converted {QUICKSR_NAME} from {source.name} (SHA-256 verified)", flush=True)


def install(name, source, sha, *, keep_source=False, replace_existing=False):
    dest = local(name)
    if (
        not replace_existing
        and dest.exists()
        and not (
            dest.stat().st_size <= 1024 and dest.read_bytes().startswith(b"version https://git-lfs.github.com/")
        )
    ):
        verify(dest, sha)
        return
    tmp = dest.with_suffix(dest.suffix + ".installing")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not keep_source and source.stat().st_dev == dest.parent.stat().st_dev:
        verify(source, sha)
        source.replace(dest)
        return
    shutil.copyfile(source, tmp)
    verify(tmp, sha)
    tmp.replace(dest)


def extract_vision(shard, dest):
    from safetensors import safe_open
    from safetensors.torch import save_file

    verify(shard, SHARD_SHA)
    with safe_open(shard, framework="pt", device="cpu") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys() if k.startswith("model.visual.")}
    if len(tensors) != 351:
        raise ValueError("Expected all 351 tensors of the H3 vision tower in shard 14")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial")
    save_file(tensors, tmp, metadata={"format": "pt"})
    verify(tmp, ASSETS["qwen"][VISION][1])
    tmp.replace(dest)


def fetch(name, sha):
    if joi_asset(name):
        replace = name == TAEH3_NAME and is_legacy_taeh3(local(name))
        if replace:
            print(
                f"Upgrading legacy upstream {name} to Joi H3-fine-tuned TAEH3...",
                flush=True,
            )
        install(name, download(*model_source(name), name), sha, replace_existing=replace)
    elif name == QUICKSR_NAME:
        prepare_quicksrnet(quicksrnet_source(), local(name))
    elif name in ASSETS["gguf"]:
        # The similarly named GGUF from the Qwen organization has a different hash.
        install(name, download(GGUF_REPO, GGUF_REV, Path(name).name), sha)
    elif name in ASSETS["vae"]:
        install(name, download(H3_REPO, H3_REV, name.removeprefix("models/MiniMax-H3/")), sha)
    elif name in ASSETS["qwen"]:
        # Accept the original H3 file layout offline, preserving the user's source files.
        rel = SHARD if name == VISION else "text_encoder/" + Path(name).name
        original = H3_MODEL_DIR / rel
        source = original if original.is_file() else download(H3_REPO, H3_REV, rel)
        if name == VISION:
            extract_vision(source, local(name))
        else:
            install(name, source, sha, keep_source=source == original)
    else:
        raise ValueError(f"No download source for {name}")


def prepare(scope, case=None, *, upstream_only=False, profile=DEFAULT_PROFILE):
    needed = groups(scope, profile)
    skip_quicksr = profile != "sr528"
    state = inventory()
    # No conversion or access to the original GGUF is needed with a complete layer cache.
    if "layers" in needed and state["missing"]["layers"]:
        needed.append("gguf")
        if state["modules"]["convert"]:
            raise RuntimeError("Install gguf==0.19.0 before converting the Qwen language model")
    for key in needed:
        if key == "layers":
            continue
        for n, (_, sha) in ASSETS[key].items():
            if skip_quicksr and n == QUICKSR_NAME:
                continue
            if not selected(n, case, upstream_only):
                continue
            if n not in state["missing"][key]:
                continue
            if local(n).exists() and local(n).stat().st_size > 1024:
                if not (n == TAEH3_NAME and is_legacy_taeh3(local(n))):
                    raise ValueError(f"Unexpected file size, please check {n}")
            fetch(n, sha)
        verify_group(key, case, upstream_only, skip_quicksr=skip_quicksr)
    if "layers" in needed:
        if state["missing"]["layers"]:
            from elite44l.qwen_cpu import convert

            convert()
        verify_group("layers")


def check_runtime(scope, profile=DEFAULT_PROFILE):
    # Runs only on explicit verification, in the setup process, never the HTTP server.
    setup_sys_path()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("当前 Python 无法使用 CUDA，请检查显卡驱动与 PyTorch CUDA 版本")
    from avatar.h3.attention import (
        attention_varlen,
        default_backend_preference,
        get_backend,
        kvcache_backend_name,
        set_backend,
        use_kv_varlen,
        varlen_backend_name,
    )
    set_backend(default_backend_preference())
    from elite44l.packed import ck_cuda, nvfp4_runtime_available
    from h3_runtime_opt import select_h3_352_route
    import live_fp8_kv
    import run_realtime_loop  # noqa: F401

    if not ck_cuda._EXT_AVAILABLE or not hasattr(ck_cuda, "w4a8_packed_linear"):
        raise RuntimeError("缺少 comfy-kitchen W4A8 CUDA 内核")
    props = torch.cuda.get_device_properties(0)
    cap = (int(props.major), int(props.minor))
    kv_varlen = use_kv_varlen(capability=cap)
    if kv_varlen:
        # Probe Triton append_bf16 + FlashAttention varlen on a padded KV buffer (cap > actual_kv).
        buf = torch.zeros((2, 1, 32, 4, 128), device="cuda", dtype=torch.bfloat16)
        qkv = torch.randn((16, 3, 4, 128), device="cuda", dtype=torch.bfloat16)
        meta = torch.tensor([8, 0, 0], device="cuda", dtype=torch.int32)
        live_fp8_kv.append_bf16(qkv[:, 1].contiguous(), qkv[:, 2], buf, meta)
        cu_q = torch.tensor([0, 16], device="cuda", dtype=torch.int32)
        cu_k = torch.tensor([0, 24], device="cuda", dtype=torch.int32)
        out = attention_varlen(qkv[:, 0].contiguous(), buf[0, 0], buf[1, 0], cu_q, cu_k, 16, 32, causal=False)
        if not torch.isfinite(out).all().item():
            raise RuntimeError(
                "attention_varlen + Triton append_bf16 校验输出非法；可设置 JOI_H3_KV_VARLEN=0 回退到 kvcache 路径"
            )
    route = select_h3_352_route(
        profile,
        capability=cap,
        gpu_name=str(props.name),
        total_memory_bytes=int(props.total_memory),
    )
    if route["h3_nvfp4"]:
        ok, reason = nvfp4_runtime_available(torch.device("cuda:0"))
        if not ok:
            raise RuntimeError(f"RTX 50 系 {profile} NVFP4 路线缺少可用内核：{reason}")
    if profile == "sr528":
        quicksr_path = local(QUICKSR_NAME)
        if not quicksr_path.is_file():
            raise RuntimeError(
                f"缺少已转换的 QuickSRNet 权重 {quicksr_path}；请先运行 `python run.py assets prepare --scope {scope}` 自动下载并转换"
            )
        verify(quicksr_path, SHA_QUICKSR)
        from avatar.h3.quicksrnet import QuickSRNetUpscaler

        quicksr = QuickSRNetUpscaler(quicksr_path, device="cuda")
        quicksr.probe()
        del quicksr
        sr_status = "quicksr=ok(1.5x)"
    elif profile == "recavsr720":
        import diffusers
        import einops  # noqa: F401
        from avatar.h3.recavsr.color_fix import _wavelet, apply_causal_wavelet_ema
        try:
            from avatar.h3.recavsr.weights import load_model as _recavsr_load_model  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                f"ReCaVSR 720p 需要 diffusers>=0.37,<0.38（当前 diffusers=={getattr(diffusers, '__version__', '?')}）：{exc}"
            ) from exc
        from avatar.h3.recavsr720 import CompilableINT8ConvRotLinear

        if not hasattr(ck_cuda, "int8_linear") or not hasattr(ck_cuda, "quantize_int8_convrot_weight"):
            raise RuntimeError("缺少 comfy-kitchen W8A8 INT8-ConvRot CUDA 内核 (int8_linear)")
        with torch.inference_mode():
            probe_lin = CompilableINT8ConvRotLinear(
                torch.nn.Linear(256, 64, device="cuda", dtype=torch.bfloat16)
            )
            probe_y = probe_lin(torch.randn(16, 256, device="cuda", dtype=torch.bfloat16))
            if not torch.isfinite(probe_y).all().item():
                raise RuntimeError("ReCaVSR W8A8 INT8-ConvRot GPU 校验输出非法")
            c = torch.rand(4, 3, 32, 32, device="cuda", dtype=torch.float32)
            r = torch.rand(4, 3, 32, 32, device="cuda", dtype=torch.float32)
            w_out, _ = apply_causal_wavelet_ema(c, _wavelet(c, r).clamp_(0.0, 1.0), None, alpha=0.25)
            if not torch.isfinite(w_out).all().item():
                raise RuntimeError("ReCaVSR Wavelet-EMA GPU 校验输出非法")
            del probe_lin, probe_y, c, r, w_out
        sr_status = "recavsr720=ok(int8_convrot+wavelet_ema)"
    else:
        sr_status = "sr=none"
    if scope == "upload":
        from elite44l.prepare_input import build_sample  # noqa: F401
        from elite44l.qwen_cpu import QwenStreamEncoder  # noqa: F401
    print(
        "Runtime",
        props.name,
        f"{props.total_memory / 2**30:.1f}GiB",
        f"SM{cap[0]}{cap[1]}",
        torch.__version__,
        f"attn={get_backend()} kv={kvcache_backend_name()} varlen={varlen_backend_name()} kv_varlen={kv_varlen}",
        f"route={route['route']} h3_quant={route['h3_quantization']} {sr_status}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("status", "prepare", "verify"))
    parser.add_argument("--scope", choices=SCOPES, default="demo")
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        default=None,
        help=(
            "Turbo profile (RTX 4090 defaults to recavsr720 square 720p via ReCaVSR-5B; "
            "sr528: 352p + QuickSRNet 1.5x -> 528p for non-4090 or 4090 rectangular 16:9/9:16; "
            "h3only448: native 448x448 square without SR for 4090 & 50-series 16 GB; "
            "h3only352: native 352p; recavsr720: 720p via ReCaVSR-5B)"
        ),
    )
    parser.add_argument(
        "--upstream-only",
        action="store_true",
        help="Prepare or verify third-party assets only, without Joi files or CUDA checks",
    )
    parser.add_argument("--case", choices=("01", "04", "09", "12"), help="Limit demo setup to one sample")
    args = parser.parse_args()
    if args.mode == "status":
        if args.upstream_only:
            parser.error("--upstream-only requires prepare or verify")
        print(json.dumps(inventory(), indent=2, ensure_ascii=False))
        return
    if args.profile is None:
        detected_gpu_name = None
        if not args.upstream_only:
            try:
                from h3_runtime_opt import detect_gpu_info

                _, detected_gpu_name, _ = detect_gpu_info(0)
            except Exception:
                detected_gpu_name = None
        args.profile = resolve_profile(None, gpu_name=detected_gpu_name)
    skip_quicksr = args.profile != "sr528"
    if args.mode == "prepare":
        prepare(args.scope, args.case, upstream_only=args.upstream_only, profile=args.profile)
    else:
        for key in groups(args.scope, args.profile):
            verify_group(key, args.case, args.upstream_only, skip_quicksr=skip_quicksr)
        if args.scope == "upload" and GGUF_PATH.exists():
            verify_group("gguf")
    state = inventory()
    for key in groups(args.scope, args.profile):
        missing = [
            n
            for n in state["missing"][key]
            if not (skip_quicksr and n == QUICKSR_NAME) and selected(n, args.case, args.upstream_only)
        ]
        if missing:
            raise FileNotFoundError(missing[0])
    if args.upstream_only:
        print("Verified upstream files only. Joi checkpoint, samples and GPU runtime were not checked.")
        return
    missing_mods = list(state["modules"]["core"])
    if args.profile == "recavsr720":
        missing_mods.extend(state["modules"].get("recavsr720", []))
    if missing_mods:
        raise RuntimeError("Missing packages: " + ", ".join(missing_mods))
    check_runtime(args.scope, profile=args.profile)
    print("OK", args.scope, args.profile, flush=True)


if __name__ == "__main__":
    main()
