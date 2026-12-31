# Modified for Joi Avatar, with external model paths and a single-GPU runtime.
"""Build a cache/validation-style sample from an uploaded image, optional prompt and audio.

The H3 runtime consumes pre-encoded conditions. The image is required; prompt and
audio are optional (silence and an empty prompt are used when absent). Prompt
segments can start at arbitrary times, and the initial audio may have a silence offset.

    python scripts/elite44l/prepare_input.py --image ref.png [--audio voice.wav] [--prompt "..."] \
        [--duration 5] [--audio-start 2.5] [--segment 4.0:"second prompt"] --out-dir outputs/prepare/demo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from bundle_paths import H3_MODEL_DIR, setup_sys_path  # noqa: E402

setup_sys_path()

import torch  # noqa: E402
from PIL import Image  # noqa: E402


from avatar.h3.dataset import (
    AUDIO_SAMPLE_RATE,
    DataError,
    FPS,
    align_frames_up,
    apply_resolution,
    decode_audio,  # noqa: E402
    fit_audio_duration,
    frames_to_tensor,
    load_image,
    reference_resolution,
    square_center_crop_resolution,
)
from avatar.h3.model import patchify_video  # noqa: E402
from avatar.conditioning_cache import default_cache, file_digest  # noqa: E402
from avatar.h3.audio_conditioning import AudioConditioner  # noqa: E402
from avatar.h3.conditioning import VideoConditioner  # noqa: E402

MAX_AUDIO_FRAMES = 24 * 600
DEFAULT_DURATION = 5.0


def sample_name(*parts: str) -> str:
    digest = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()
    return f"sample-{int(digest[:8], 16) % 100_000_000:08d}.pt"


def build_sample(
    image_path: Path,
    audio_path: Path | None = None,
    prompt: str = "",
    *,
    duration: float | None = None,
    audio_start: float = 0.0,
    segments: list[dict] | None = None,
    device: str = "cuda",
    encoder=None,
    feature_cache=None,
    verbose: bool = True,
    square_crop_size: int | None = None,
) -> dict:
    from elite44l.qwen_cpu import QwenStreamEncoder

    started = time.perf_counter()
    tiling = {"tile_size": 256, "tile_overlap": 64}
    dev = torch.device(device)
    store = feature_cache if feature_cache is not None else default_cache()

    try:
        with Image.open(image_path) as original:
            if (
                original.width <= 0
                or original.height <= 0
                or original.width * original.height > 32_000_000
                or max(original.size) > 3 * min(original.size)
            ):
                raise ValueError("请选择 3200 万像素以内、长短边比例不超过 3:1 的图片")
        image = load_image(image_path)
    except (DataError, ValueError):
        raise
    except Exception as exc:
        raise ValueError(f"无法读取参考图 {image_path}: {exc}") from exc

    if square_crop_size is not None:
        choice = square_center_crop_resolution(image.height, image.width, int(square_crop_size))
    else:
        choice = reference_resolution(image.height, image.width, 768)
    frames = apply_resolution([image], choice, resample=Image.Resampling.LANCZOS)
    height, width = frames[0].height, frames[0].width
    if verbose:
        if square_crop_size is not None:
            print(
                f"参考图 {image.size} -> 短边缩放至 {square_crop_size} 并居中裁剪方图 {width}x{height}",
                flush=True,
            )
        else:
            print(f"参考图 {image.size} -> {width}x{height}", flush=True)

    video_features = VideoConditioner(H3_MODEL_DIR / "vae", dev, store)
    latent = video_features.encode(frames_to_tensor(frames), tiling)
    block = {
        "kind": "image",
        "ref_audio_t": 0,
        "latent_t": latent.shape[2],
        "latent_h": latent.shape[3],
        "latent_w": latent.shape[4],
    }
    visual_anchor = patchify_video(latent)

    if audio_path is not None:
        waveform = decode_audio(audio_path, max_frames=MAX_AUDIO_FRAMES, required=True)
    else:
        waveform = torch.zeros(2, round((duration or DEFAULT_DURATION) * AUDIO_SAMPLE_RATE))
    if audio_start > 0:
        pad = round(audio_start * AUDIO_SAMPLE_RATE)
        waveform = torch.cat((torch.zeros(waveform.shape[0], pad, dtype=waveform.dtype), waveform), dim=-1)
    if waveform.shape[-1] > MAX_AUDIO_FRAMES * AUDIO_SAMPLE_RATE // FPS:
        raise ValueError("音频含起始偏移不能超过 600 秒")
    frame_count = align_frames_up(max(22, round(waveform.shape[-1] / AUDIO_SAMPLE_RATE * FPS)))
    waveform = fit_audio_duration(waveform, frame_count)
    audio_features = AudioConditioner(H3_MODEL_DIR / "audio_vae", dev, store)
    audio_latents = audio_features.encode(waveform)
    audio_features.release()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if verbose:
        print(
            f"音频 {frame_count} 帧 ({frame_count / FPS:.2f}s) latent {tuple(audio_latents.shape)}",
            flush=True,
        )

    if verbose:
        print("Qwen3-VL · 正在编码参考图和提示词", flush=True)
    if encoder is None:
        from avatar.h3.prompt_cpu import PromptCPUConfig

        prompt_config = PromptCPUConfig.from_environment()
        prompt_config.initialize()
        # Keep Qwen3-VL prompt conditioning on CPU (matching the live prompt worker);
        # CUDA BF16 can produce non-finite hidden states on RTX 4090 while VAEs remain on `device`.
        encoder = QwenStreamEncoder(device="cpu", feature_cache=store, cpu_config=prompt_config)
    plan = segments if segments else [{"start": 0.0, "prompt": prompt or ""}]
    plan = sorted(
        ({"start": float(item.get("start", 0.0)), "prompt": item.get("prompt", "") or ""} for item in plan),
        key=lambda item: item["start"],
    )
    plan[0]["start"] = 0.0
    built, prompt_sources = [], []
    for item in plan:
        embeds, tags = encoder.encode(item["prompt"], frames)
        prompt_sources.append(getattr(encoder, "last_source", "new"))
        built.append({"start": item["start"], "prompt_embeds": embeds, "text_tags": tags})
        if verbose:
            print(
                f"段 start={item['start']:.2f}s prompt={item['prompt'][:40]!r} -> {tuple(embeds.shape)}",
                flush=True,
            )

    from avatar.h3.pipeline import MiniMaxH3Pipeline, segment_boundaries

    video_shape, audio_shape = MiniMaxH3Pipeline.latent_shapes(frame_count, height, width)
    if len(built) > 1:
        segment_boundaries(built, video_shape[2], audio_shape[2], 5)
    sample = {
        "video_latent_shape": list(video_shape),
        "audio_latent_shape": list(audio_shape),
        "audio_latents": audio_latents,
        "input_audio": waveform,
        "visual_anchor": visual_anchor,
        "ref_blocks": [block],
        "segments": built,
        "conditioning_cache": {"image": video_features.last_source, "audio": audio_features.last_source,
                               "prompts": prompt_sources},
    }
    if verbose:
        print(f"样本构建完成 {time.perf_counter() - started:.1f}s", flush=True)
    return sample


def web_job(path):
    """One isolated process per cache miss. Exit before loading the H3 DiT."""
    options = json.loads(path.read_text("utf-8"))
    out = path.parent / options.pop("sample")
    image = path.parent / options.pop("image")
    audio = options.pop("audio")
    data = build_sample(image, path.parent / audio if audio else None, **options)
    waveform = data["input_audio"]
    summary = dict(
        frames=round(waveform.shape[-1] / AUDIO_SAMPLE_RATE * FPS),
        seconds=round(waveform.shape[-1] / AUDIO_SAMPLE_RATE, 3),
        segments=len(data["segments"]),
        prompt_tokens=[len(s["text_tags"]) for s in data["segments"]],
        conditioning_cache=data["conditioning_cache"],
    )
    temp = out.with_suffix(".partial")
    torch.save(data, temp)
    summary["sample_sha256"] = file_digest(temp)
    temp.replace(out)
    metadata = out.with_suffix(".json.partial")
    metadata.write_text(json.dumps(summary), encoding="utf-8")
    metadata.replace(out.with_suffix(".json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--duration", type=float, help="无音频时的时长（秒），默认 5")
    parser.add_argument("--audio-start", type=float, default=0.0, help="音频起始偏移（秒）")
    parser.add_argument(
        "--segment",
        action="append",
        default=[],
        metavar="START:TEXT",
        help="额外的 prompt 段，可重复：4.0:第二段提示词",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/prepare")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--square-crop-size",
        type=int,
        default=None,
        help="若指定（如 352），则将参考图短边缩放至该尺寸后居中裁剪为方图",
    )
    args = parser.parse_args()
    segments = [{"start": 0.0, "prompt": args.prompt}]
    for spec in args.segment:
        start, _, text = spec.partition(":")
        segments.append({"start": float(start), "prompt": text})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    key = json.dumps(
        [
            str(args.image.resolve()),
            str(args.audio.resolve()) if args.audio else None,
            args.prompt,
            args.duration,
            args.audio_start,
            segments,
            args.square_crop_size,
        ],
        ensure_ascii=False,
    )
    name = sample_name(key)
    sample = build_sample(
        args.image,
        args.audio,
        args.prompt,
        duration=args.duration,
        audio_start=args.audio_start,
        segments=segments,
        device=args.device,
        square_crop_size=args.square_crop_size,
    )
    torch.save(sample, args.out_dir / name)
    print("写入", args.out_dir / name)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--web-job":
        web_job(Path(sys.argv[2]))
    else:
        main()


def reference_frames(image_path: Path, *, square_crop_size: int | None = None):
    """Return the reference image resized the way build_sample and the prompt encoder expect."""
    image = load_image(image_path)
    if square_crop_size is not None:
        choice = square_center_crop_resolution(image.height, image.width, int(square_crop_size))
    else:
        choice = reference_resolution(image.height, image.width, 768)
    return apply_resolution([image], choice, resample=Image.Resampling.LANCZOS)


def build_audio_patch(
    audio: bytes, audio_name: str, live_dir: Path, audio_start: float = 0.0, device: str = "cpu",
    *, encoder=None, cancel=None,
) -> dict:
    """Encode a late audio upload and drop it into the live directory for the running worker."""
    from avatar.h3.vae import AUDIO_HOP_LENGTH

    live_dir = Path(live_dir)
    live_dir.mkdir(parents=True, exist_ok=True)
    temp = live_dir / f"append_{time.time_ns()}.wav"
    temp.write_bytes(audio)
    try:
        waveform = decode_audio(temp, max_frames=MAX_AUDIO_FRAMES, required=True)
    finally:
        temp.unlink(missing_ok=True)
    owned = encoder is None
    encoder = encoder or AudioConditioner(H3_MODEL_DIR / "audio_vae", device, default_cache())
    try:
        latents = encoder.encode(waveform)
        source = encoder.last_source
    finally:
        if owned:
            encoder.release()
    if cancel is not None and cancel.is_set():
        raise InterruptedError("Session stopped")
    start = round(audio_start * AUDIO_SAMPLE_RATE / AUDIO_HOP_LENGTH)
    path = live_dir / f"audio_{time.time_ns()}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "start": start,
            "sample_start": round(audio_start * AUDIO_SAMPLE_RATE),
            "waveform": waveform,
            "latents": latents,
        },
        tmp,
    )
    tmp.replace(path)
    return {"start": start, "latents": int(latents.shape[-1]), "cache": source}
