#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
# Joi C1-Avatar Turbo on a single GPU.
# Pass --serve for the local studio + WebSocket service.
# Default profiles by GPU (see docs/weights.md for the full per-GPU matrix):
#   - RTX 4090 / 4090 D (24 GB, SM89): defaults to recavsr720 square-only 720x720 (5090D schedule +
#     W4A8 H3 + P0 low-VRAM + ReCaVSR-5B INT8-ConvRot + Wavelet-EMA; non-square portraits are
#     short-edge resized to 352 and center-cropped to 352x352 -> 720x720). Use --realtime 540
#     (--profile sr528) if landscape/portrait (16:9 / 9:16) output is required.
#   - RTX 50-series <= 16 GB (e.g. RTX 5080): defaults to sr528 (540p) with on-the-fly NVFP4 + P0 low-VRAM.
#   - RTX 5090 / 5090 D (32 GB, SM120): use --realtime 720 (--profile recavsr720) for full-aspect 720p
#     (Full-44L on 5090; auto 5090d schedule + h264_nvenc on 5090 D).
#
# Real-time profiles:
#   --realtime 720   recavsr720: H3 352p + TAEH3 + ReCaVSR-5B (W8A8 INT8-ConvRot + Wavelet-EMA) -> 720x720 (4090 default) / 1280x720 (5090/5090 D)
#   --realtime 540   sr528: H3 352p + Qualcomm QuickSRNet_Small 1.5x -> 960x528 / 528x960 / 528x528 (recommended on 4090 for 16:9/9:16)
#   --realtime 528   alias for sr528
#   --realtime 448   h3only448: H3 native 448x448 square, no SR (lightweight option for RTX 4090 & RTX 50-series 16 GB)
#   --realtime 352   h3only352: H3 352p native 640x352, no SR (h2/s1, clean 3, reuse 32)
# Use --cycles 3 for a benchmark.
export CUDA_VISIBLE_DEVICES="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
# Auto-enable 352p P0 low-VRAM on RTX 50-series and NVFP4 on-the-fly weight conversion
# strictly on RTX 50-series <= 16 GB GPUs (4090 and >16 GB GPUs keep W4A8 unchanged).
export JOI_H3_352_50SERIES_P0="${JOI_H3_352_50SERIES_P0:-auto}"
export JOI_H3_352_50SERIES_NVFP4="${JOI_H3_352_50SERIES_NVFP4:-auto}"
if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    echo "Select one device with GPU=0 (or another single GPU index)." >&2
    exit 2
fi
if [[ -z "${PYTHON:-}" && -x .venv/bin/python ]]; then PYTHON="$PWD/.venv/bin/python"; fi
export PYTHONUTF8=1
# Streamed inference requires a separate explicit action on /live.
if [[ "${1:-}" == --serve ]]; then
    shift
    exec "${PYTHON:-python}" -B -u scripts/serve_turbo.py --open "$@"
fi
if [[ "${1:-}" == --realtime ]]; then
    if [[ $# -lt 2 ]]; then
        echo "Usage: $0 --realtime {720|540|528|448|352} [infer_turbo args]" >&2
        exit 2
    fi
    case "$2" in
        540|528) profile=sr528 ;;
        448) profile=h3only448 ;;
        352) profile=h3only352 ;;
        720) profile=recavsr720 ;;
        *) echo "Unknown --realtime mode '$2' (use 720, 540, 528, 448, or 352)" >&2; exit 2 ;;
    esac
    shift 2
    exec "${PYTHON:-python}" -B -u scripts/infer_turbo.py --profile "$profile" "$@"
fi
exec "${PYTHON:-python}" -B -u scripts/infer_turbo.py "$@"
