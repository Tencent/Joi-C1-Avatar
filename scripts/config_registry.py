"""JSON-backed configuration & example registry for Joi C1-Avatar Turbo.

Single source of truth for:
  - ``configs/presets/*.json``: runnable preset recipes (pipeline schedule, runtime
    flags, weight groups, expected metrics, and bound test example IDs).
  - ``configs/gpu_recommendations.json``: per-GPU default & ordered alternative
    recommendations (RTX 4090, RTX 50-series 16 GB, RTX 5090 D, RTX 5090).
  - ``examples/manifest.json``: lightweight test examples (portrait image, 5 s audio,
    and bilingual prompts) shared by CLI (``--example``), Web Studio (``/api/presets``),
    and generated Markdown documentation (``tools/sync_config_docs.py``).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

from bundle_paths import ROOT
from h3_runtime_opt import (
    detect_gpu_info,
    is_rtx_50_series,
    is_vram_le_16g,
)
from profiles import PROFILES

CONFIGS_DIR = ROOT / "configs"
PRESETS_DIR = CONFIGS_DIR / "presets"
GPU_RECOMMENDATIONS_PATH = CONFIGS_DIR / "gpu_recommendations.json"
EXAMPLES_DIR = ROOT / "examples"
EXAMPLES_MANIFEST_PATH = EXAMPLES_DIR / "manifest.json"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_preset(preset: Mapping[str, Any], *, source: str = "<preset>") -> dict[str, Any]:
    """Validate a preset dictionary and return a normalized copy."""
    required = ("id", "title", "summary", "pipeline", "runtime", "weight_groups", "expected", "examples")
    missing = [key for key in required if key not in preset]
    if missing:
        raise ValueError(f"{source}: missing required keys {missing}")
    pipeline = preset["pipeline"]
    profile = pipeline.get("profile")
    if profile not in PROFILES:
        raise ValueError(f"{source}: unsupported pipeline.profile {profile!r}; expected one of {tuple(PROFILES)}")
    if not isinstance(preset["examples"], list) or not preset["examples"]:
        raise ValueError(f"{source}: examples must be a non-empty list of example IDs")
    return dict(preset)


def load_preset_file(path: str | Path) -> dict[str, Any]:
    """Load and validate a preset JSON file from any path."""
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Preset config file not found: {target}")
    data = _read_json(target)
    data = validate_preset(data, source=str(target))
    try:
        rel = target.relative_to(ROOT).as_posix()
    except ValueError:
        rel = str(target)
    data["_file"] = rel
    return data


def list_presets() -> dict[str, dict[str, Any]]:
    """Load all bundled presets from ``configs/presets/*.json`` keyed by preset ID."""
    presets: dict[str, dict[str, Any]] = {}
    if not PRESETS_DIR.is_dir():
        return presets
    for path in sorted(PRESETS_DIR.glob("*.json")):
        data = load_preset_file(path)
        pid = str(data["id"])
        if pid in presets:
            raise ValueError(f"Duplicate preset id {pid!r} in {path}")
        presets[pid] = data
    return presets


def load_gpu_recommendations() -> dict[str, Any]:
    """Load ``configs/gpu_recommendations.json``."""
    return _read_json(GPU_RECOMMENDATIONS_PATH)


def load_examples_manifest() -> dict[str, dict[str, Any]]:
    """Load ``examples/manifest.json`` and return the ``examples`` mapping."""
    data = _read_json(EXAMPLES_MANIFEST_PATH)
    examples = data.get("examples")
    if not isinstance(examples, dict) or not examples:
        raise ValueError(f"Invalid examples manifest: {EXAMPLES_MANIFEST_PATH}")
    return examples


def get_preset(name_or_path: str | Path) -> dict[str, Any]:
    """Resolve a preset by canonical ID, alias, or path to a JSON file."""
    raw = str(name_or_path).strip()
    candidate = Path(raw).expanduser()
    if candidate.suffix.lower() == ".json" or candidate.is_file():
        return load_preset_file(candidate)
    presets = list_presets()
    if raw in presets:
        return presets[raw]
    lower = raw.lower()
    for preset in presets.values():
        if preset["id"].lower() == lower:
            return preset
        for alias in preset.get("aliases") or ():
            if str(alias).lower() == lower:
                return preset
    available = ", ".join(sorted(presets))
    raise ValueError(f"Unknown preset {name_or_path!r}. Available presets: {available}")


def _gpu_rule_matches(
    match: Mapping[str, Any],
    *,
    gpu_name: str | None = None,
    capability: tuple[int, int] | None = None,
    total_memory_bytes: int | None = None,
) -> bool:
    if not match:
        return False
    regex = match.get("name_regex")
    if regex:
        if not gpu_name or not re.search(str(regex), str(gpu_name), re.IGNORECASE):
            return False
    if match.get("rtx_50_series"):
        if not is_rtx_50_series(capability, gpu_name):
            return False
    vram_max = match.get("vram_gb_max")
    if vram_max is not None:
        if total_memory_bytes is not None:
            if not (0 < int(total_memory_bytes) <= int(float(vram_max) * (2**30))):
                return False
        elif float(vram_max) <= 16.5:
            if not is_vram_le_16g(total_memory_bytes):
                # Allow name-only simulation for well-known 16 GB 50-series cards
                if not (gpu_name and re.search(r"\bRTX\s*50(?:80|70\s*Ti)\b", str(gpu_name), re.IGNORECASE)):
                    return False
    return True


def recommend_for_gpu(
    *,
    gpu_name: str | None = None,
    capability: tuple[int, int] | None = None,
    total_memory_bytes: int | None = None,
) -> dict[str, Any]:
    """Return the matched GPU tier, default preset, and ordered alternatives."""
    presets = list_presets()
    rec = load_gpu_recommendations()
    matched_tier = None
    for tier in rec.get("gpu_tiers", ()):
        if _gpu_rule_matches(
            tier.get("match", {}),
            gpu_name=gpu_name,
            capability=capability,
            total_memory_bytes=total_memory_bytes,
        ):
            matched_tier = tier
            break

    if matched_tier is not None:
        default_id = matched_tier["default"]
        alternatives = [
            {
                "preset": presets[item["preset"]],
                "when": item.get("when", {}),
            }
            for item in matched_tier.get("alternatives", ())
            if item["preset"] in presets
        ]
    else:
        default_id = rec.get("fallback_default", "rtx4090_540p_rect")
        alternatives = [
            {
                "preset": presets[pid],
                "when": {"zh": preset["summary"]["zh"], "en": preset["summary"]["en"]},
            }
            for pid, preset in presets.items()
            if pid != default_id
        ]

    return {
        "gpu": {
            "name": gpu_name,
            "capability": list(capability) if capability is not None else None,
            "vram_gib": round(total_memory_bytes / float(2**30), 2) if total_memory_bytes else None,
        },
        "tier": matched_tier,
        "default": presets[default_id],
        "alternatives": alternatives,
    }


def preset_to_env(preset: Mapping[str, Any], *, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return ``JOI_*`` environment variable overrides derived from a preset JSON.

    Explicitly set ``JOI_*`` variables in ``base_env`` are preserved (not overwritten).
    """
    existing = os.environ if base_env is None else base_env
    pipeline = preset["pipeline"]
    runtime = preset["runtime"]
    overrides: dict[str, str] = {}

    def put(var: str, value: str | None) -> None:
        if value is None:
            return
        if not existing.get(var, "").strip():
            overrides[var] = value

    if pipeline.get("profile") == "recavsr720" and pipeline.get("recavsr720_mode"):
        put("JOI_RECAVSR720_MODE", str(pipeline["recavsr720_mode"]))

    sq = pipeline.get("square_only")
    if isinstance(sq, bool):
        put("JOI_SQUARE_ONLY", "1" if sq else "0")

    p0 = runtime.get("p0_low_vram")
    if isinstance(p0, bool):
        put("JOI_H3_352_50SERIES_P0", "1" if p0 else "0")
    elif isinstance(p0, str) and p0:
        put("JOI_H3_352_50SERIES_P0", p0)

    quant = str(runtime.get("h3_quant") or "auto").strip().lower()
    if quant == "nvfp4":
        put("JOI_H3_352_50SERIES_NVFP4", "1")
    elif quant == "w4a8":
        put("JOI_H3_352_50SERIES_NVFP4", "0")
    else:
        put("JOI_H3_352_50SERIES_NVFP4", "auto")

    codec = runtime.get("video_codec")
    if codec:
        put("JOI_VIDEO_CODEC", str(codec))

    if runtime.get("recavsr_quant"):
        put("JOI_RECAVSR_QUANT", str(runtime["recavsr_quant"]))
    if runtime.get("recavsr_color_fix"):
        put("JOI_RECAVSR_COLOR_FIX", str(runtime["recavsr_color_fix"]))

    return overrides


def resolve_example(example_id: str, *, preset: Mapping[str, Any] | None = None, lang: str = "zh") -> dict[str, Any]:
    """Resolve an example ID (or ``auto`` for the preset's first example) to concrete paths and prompt."""
    examples = load_examples_manifest()
    if example_id == "auto":
        if preset and preset.get("examples"):
            chosen_id = str(preset["examples"][0])
        else:
            chosen_id = next(iter(examples))
    else:
        chosen_id = example_id
    if chosen_id not in examples:
        available = ", ".join(sorted(examples))
        raise ValueError(f"Unknown example {example_id!r}. Available examples: {available}")
    item = examples[chosen_id]
    image_path = (EXAMPLES_DIR / item["image"]).resolve()
    audio_rel = item.get("audio")
    audio_path = (EXAMPLES_DIR / audio_rel).resolve() if audio_rel else None
    if not image_path.is_file():
        raise FileNotFoundError(f"Missing example image: {image_path}")
    if audio_path is not None and not audio_path.is_file():
        raise FileNotFoundError(f"Missing example audio: {audio_path}")
    prompt_map = item.get("prompt") or {}
    prompt = prompt_map.get(lang) or prompt_map.get("zh") or prompt_map.get("en") or ""
    return {
        "id": chosen_id,
        "title": item.get("title", {}),
        "aspect": item.get("aspect", "1:1"),
        "image": image_path,
        "audio": audio_path,
        "image_rel": item["image"],
        "audio_rel": audio_rel,
        "duration_s": item.get("duration_s", 5.0),
        "prompt": prompt,
        "prompt_map": prompt_map,
        "tags": list(item.get("tags", ())),
    }


def api_presets_payload(
    *,
    gpu_name: str | None = None,
    capability: tuple[int, int] | None = None,
    total_memory_bytes: int | None = None,
) -> dict[str, Any]:
    """Build JSON-serializable payload for Studio ``GET /api/presets``."""
    rec = recommend_for_gpu(
        gpu_name=gpu_name,
        capability=capability,
        total_memory_bytes=total_memory_bytes,
    )
    presets = list_presets()
    examples_raw = load_examples_manifest()
    examples_out: dict[str, dict[str, Any]] = {}
    for eid, item in examples_raw.items():
        examples_out[eid] = {
            "id": eid,
            "title": item.get("title", {}),
            "aspect": item.get("aspect", "1:1"),
            "image_url": f"/examples/file/{item['image']}",
            "audio_url": f"/examples/file/{item['audio']}" if item.get("audio") else None,
            "image_name": Path(item["image"]).name,
            "audio_name": Path(item["audio"]).name if item.get("audio") else None,
            "duration_s": item.get("duration_s", 5.0),
            "prompt": item.get("prompt", {}),
            "tags": list(item.get("tags", ())),
        }

    # Map each canonical profile -> recommended example IDs for the active GPU
    profile_examples: dict[str, list[str]] = {}
    ordered_presets = [rec["default"]] + [alt["preset"] for alt in rec["alternatives"]] + list(presets.values())
    for preset in ordered_presets:
        prof = preset["pipeline"]["profile"]
        if prof not in profile_examples:
            profile_examples[prof] = list(preset.get("examples", ()))

    return {
        "gpu": rec["gpu"],
        "tier": rec["tier"],
        "default_preset": rec["default"]["id"],
        "alternatives": [
            {"preset_id": alt["preset"]["id"], "when": alt["when"]} for alt in rec["alternatives"]
        ],
        "presets": list(presets.values()),
        "examples": examples_out,
        "profile_examples": profile_examples,
    }


def _print_human(rec: dict[str, Any], *, show_all: bool = False) -> None:
    gpu = rec["gpu"]
    tier = rec["tier"]
    gpu_desc = gpu["name"] or "No CUDA GPU detected"
    if gpu.get("vram_gib"):
        gpu_desc += f" ({gpu['vram_gib']} GiB)"
    print(f"GPU: {gpu_desc}")
    if tier:
        print(f"Matched tier: {tier['label']['en']} / {tier['label']['zh']}")
    else:
        print("Matched tier: fallback (generic GPU)")
    print()

    default_p = rec["default"]
    print(f"* [DEFAULT] {default_p['id']} ({default_p['_file']})")
    print(f"    {default_p['title']['zh']} | {default_p['title']['en']}")
    print(
        f"    profile={default_p['pipeline']['profile']} | res={default_p['expected']['resolution']} "
        f"| fps={default_p['expected']['fps']} | vram={default_p['expected']['vram']}"
    )
    print(f"    examples: {', '.join(default_p['examples'])}")
    print(f"    quick test: python run.py infer --preset {default_p['id']} --example {default_p['examples'][0]}")

    if rec["alternatives"]:
        print("\nRecommended alternatives on this GPU:")
        for alt in rec["alternatives"]:
            p = alt["preset"]
            when_zh = alt["when"].get("zh", "")
            print(f"- {p['id']} ({p['_file']})")
            print(f"    when: {when_zh}")
            print(
                f"    profile={p['pipeline']['profile']} | res={p['expected']['resolution']} "
                f"| examples: {', '.join(p['examples'])}"
            )
            print(f"    quick test: python run.py infer --preset {p['id']} --example {p['examples'][0]}")

    if show_all:
        print("\nAll bundled presets:")
        for pid, p in list_presets().items():
            print(
                f"  - {pid:22s} profile={p['pipeline']['profile']:10s} "
                f"res={p['expected']['resolution']:28s} examples={','.join(p['examples'])}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python run.py presets",
        description="Inspect recommended Joi C1-Avatar Turbo JSON presets and bundled test examples.",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help="Simulate a GPU name (e.g. 'RTX 4090', 'RTX 5080', 'RTX 5090 D', 'RTX 5090')",
    )
    parser.add_argument("--vram-gb", type=float, default=None, help="Simulated VRAM in GiB (used with --gpu)")
    parser.add_argument("--all", action="store_true", help="Also list every bundled preset JSON")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON")
    args = parser.parse_args()

    if args.gpu:
        gpu_name = args.gpu
        cap = (12, 0) if re.search(r"RTX\s*50\d{2}", args.gpu, re.IGNORECASE) else (8, 9)
        total_mem = int(args.vram_gb * (2**30)) if args.vram_gb else None
    else:
        cap, gpu_name, total_mem = detect_gpu_info(0)

    if args.as_json:
        payload = api_presets_payload(gpu_name=gpu_name, capability=cap, total_memory_bytes=total_mem)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    rec = recommend_for_gpu(gpu_name=gpu_name, capability=cap, total_memory_bytes=total_mem)
    _print_human(rec, show_all=args.all)


if __name__ == "__main__":
    main()
