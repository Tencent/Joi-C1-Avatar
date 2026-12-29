"""Run a Joi C1-Avatar Turbo clip. Model and sample files live under JOI_MODEL_ROOT.

352p (h3only352) GPU policy:
  - RTX 4090 (SM89): original configuration is completely unchanged.
  - RTX 50-series ONLY (SM120 / RTX 50xx, e.g. RTX 5080 16 GB): automatically
    enables the zero-loss 352p P0 low-VRAM runtime config (see scripts/h3_runtime_opt.py,
    override via JOI_H3_352_50SERIES_P0=0|1).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from turbo_assets import verify_group, check_runtime
from bundle_paths import ROOT, MODEL_ROOT, CACHE_DIR
from h3_runtime_opt import detect_gpu_info
from profiles import (
    DEFAULT_PROFILE,
    PROFILES,
    REALTIME_ALIASES,
    SKIP_S0,
    resolve_profile,
    resolve_recavsr720_mode,
    resolve_video_codec,
    schedule,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--case",
        default="04",
        type=lambda s: s.removeprefix("guide"),
        choices=("01", "04", "09", "12"),
        help="cached sample, also accepts guide04 etc.",
    )
    mode_sel = p.add_mutually_exclusive_group()
    mode_sel.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        default=None,
        help=f"inference profile (default {DEFAULT_PROFILE}: 540p via 352p + QuickSRNet 1.5x; h3only352: 352p native; recavsr720: RTX 5090 / 5090 D 720p via ReCaVSR-5B)",
    )
    mode_sel.add_argument(
        "--realtime",
        choices=tuple(REALTIME_ALIASES),
        default=None,
        help="shortcut matching launch.sh: 540/528 (sr528, default), 352 (h3only352), 720 (recavsr720 for RTX 5090 / 5090 D)",
    )
    p.add_argument(
        "--cycles", type=int, choices=(1, 2, 3), default=1, help="measured clips after one whole warmup clip"
    )
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--image", "--portrait", type=Path, help="Encode a custom reference image")
    p.add_argument("--audio", type=Path, help="Driving speech for --image. Omit for a silent clip.")
    p.add_argument("--prompt", default="", help="Optional motion prompt for --image")
    inputs.add_argument("--sample", help="Use this sample-XXXXXXXX.pt instead of the one derived from --case")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/turbo")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify weights and imports without generating")
    mode.add_argument(
        "--dry-run", action="store_true", help="print the exact arguments without loading weights"
    )
    args = p.parse_args()
    if "," in os.environ.get("CUDA_VISIBLE_DEVICES", ""):
        p.error("Select one GPU")
    if not args.image and (args.audio or args.prompt):
        p.error("--audio and --prompt require --image")
    args.profile = resolve_profile(args.profile, realtime=args.realtime)
    _, detected_gpu_name, _ = detect_gpu_info(0) if args.dry_run else (None, None, None)
    cfg = schedule(args.profile, gpu_name=detected_gpu_name)
    sample = args.sample or f"sample-{int(args.case):08d}.pt"
    if not re.fullmatch(r"sample-\d{8}\.pt", sample):
        p.error("--sample must look like sample-00000004.pt")
    tag = args.case
    if args.image:
        sample = "sample-00000000.pt"
        tag = "custom"
    stem = args.out.resolve() / f"avatar_{tag}_{args.profile}"
    report = stem.with_suffix(".json")
    video = stem.with_suffix(".mp4")
    cmd = [
        sys.executable,
        "-B",
        "-u",
        str(ROOT / "scripts/run_realtime_loop.py"),
        "--sample",
        sample,
        "--profile",
        args.profile,
        "--cycles",
        str(args.cycles),
        "--report",
        str(report),
        "--save-video",
        str(video),
    ]
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    command=cmd,
                    model_root=str(MODEL_ROOT),
                    sample=None if args.image else str(CACHE_DIR / sample),
                    image=str(args.image.resolve()) if args.image else None,
                    audio=str(args.audio.resolve()) if args.audio else None,
                    profile=args.profile,
                    recavsr720_mode=(
                        resolve_recavsr720_mode(gpu_name=detected_gpu_name) if args.profile == "recavsr720" else None
                    ),
                    video_codec=resolve_video_codec(args.profile, gpu_name=detected_gpu_name),
                    schedule=cfg,
                ),
                ensure_ascii=False,
            )
        )
        return
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for var, sub in (("TRITON_CACHE_DIR", ".triton"), ("TORCHINDUCTOR_CACHE_DIR", ".inductor")):
        os.environ.setdefault(var, str(ROOT / ".cache" / sub))
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    paths = [args.image] if args.image else [CACHE_DIR / sample]
    if args.audio:
        paths.append(args.audio)
    for path in paths:
        if not path.is_file():
            p.error(f"Missing {path}. See the model setup in README.md.")
    if args.check:
        verify_group("core", skip_quicksr=(args.profile != "sr528"))
        if args.profile == "recavsr720":
            verify_group("recavsr720")
        if args.image:
            for key in ("vae", "qwen", "layers"):
                verify_group(key)
        elif not args.sample:
            verify_group("samples", args.case)
        check_runtime("upload" if args.image else "demo", profile=args.profile)
        return
    stem.parent.mkdir(parents=True, exist_ok=True)
    if args.image:
        # The encoder must release its GPU allocations before the 44L worker starts.
        with tempfile.TemporaryDirectory(prefix="joi-input-", dir=stem.parent) as tmp:
            job = Path(tmp) / "job.json"
            job.write_text(
                json.dumps(
                    dict(
                        sample=sample,
                        image=str(args.image.resolve()),
                        audio=str(args.audio.resolve()) if args.audio else None,
                        prompt=args.prompt,
                    )
                ),
                encoding="utf-8",
            )
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(ROOT / "scripts/elite44l/prepare_input.py"),
                    "--web-job",
                    str(job),
                ],
                cwd=ROOT,
                check=True,
            )
            subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, H3_CACHE_DIR=tmp), check=True)
    else:
        subprocess.run(cmd, cwd=ROOT, check=True)
    result = json.loads(report.read_text(encoding="utf8"))
    cfg = schedule(args.profile, gpu_name=result.get("gpu_name"))
    first, second, third = result["skip_layers_by_step"]
    expected_first = SKIP_S0 if cfg["reuse"] else []
    if (
        first != expected_first
        or len(second) != cfg["reuse"]
        or third
        or result["published"]
        or result["history"] != cfg["history"]
        or result["sink"] != cfg["sink"]
        or result["clean_interval"] != cfg["clean"]
        or result["physical_layers"] != 44
        or len(result["saved_videos"]) != args.cycles
    ):
        raise RuntimeError(f"Unexpected schedule or output. Inspect {report}")
    print("Step 0 skip", first, "step 1 residual reuse", second, "step 2 full")
    print(
        "FPS",
        result.get("per_loop_fps", result["fps"]),
        "process peak allocated MiB",
        result["peak_mib"],
        "board peak MiB",
        result["gpu_peak_mib"],
    )
    for clip in result["saved_videos"]:
        print("MP4", stem.parent / clip["video"])
    print("JSON", report)


if __name__ == "__main__":
    main()
