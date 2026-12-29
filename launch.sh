#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
# Joi C1-Avatar Turbo on a single GPU (RTX 4090 default; RTX 50-series 352p auto P0 low-VRAM).
# Pass --serve for the local studio + WebSocket service.
# Default profile: sr528 (540p class: H3 352p + QuickSRNet 1.5x -> 960x528 / 528x960 / 720x720, 29 FPS on 4090).
#
# GPU policy for 352p-backbone profiles (sr528 / h3only352):
#   - RTX 4090 (SM89, 24 GB): standard W4A8 configuration.
#   - RTX 50-series ONLY (Blackwell SM120 / RTX 50xx, e.g. RTX 5080 16 GB): automatically enables
#     the 352p P0 low-VRAM runtime profile (offload nonstream text modules, live headroom=128,
#     single-buffer lazy inputs, steady-length-only CUDA graphs, unpinned prefix KV, adaptive CUDA
#     pool cap, WS Audio/Video VAE on CPU) to avoid 16 GB WDDM paging stalls.
#     Override with JOI_H3_352_50SERIES_P0=0 (force off) or JOI_H3_352_50SERIES_P0=1 (force on).
#
# Real-time profiles:
#   --realtime 540   sr528 (default): H3 352p + Qualcomm QuickSRNet_Small 1.5x -> 960x528 (540p class, 29 FPS on 4090)
#   --realtime 528   alias for sr528
#   --realtime 352   h3only352: H3 352p native 640x352, no SR (h2/s1, clean 3, reuse 32)
#   --realtime 720   recavsr720 (RTX 5090 / 5090 D 32 GB): H3 352p NVFP4 + TAEH3 + ReCaVSR-5B (W8A8 INT8-ConvRot + Wavelet-EMA) -> 1280x720
#                    (Full-44L ~25-27 FPS on full RTX 5090; auto 5090d schedule + h264_nvenc ~27.1 FPS steady on RTX 5090 D)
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
        echo "Usage: $0 --realtime {540|528|352|720} [infer_turbo args]" >&2
        exit 2
    fi
    case "$2" in
        540|528) profile=sr528 ;;
        352) profile=h3only352 ;;
        720) profile=recavsr720 ;;
        *) echo "Unknown --realtime mode '$2' (use 540, 528, 352, or 720)" >&2; exit 2 ;;
    esac
    shift 2
    exec "${PYTHON:-python}" -B -u scripts/infer_turbo.py --profile "$profile" "$@"
fi
exec "${PYTHON:-python}" -B -u scripts/infer_turbo.py "$@"
