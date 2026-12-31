"""Unit tests for JSON presets, per-GPU recommendations, bundled examples, and doc sync."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))

from config_registry import (
    api_presets_payload,
    get_preset,
    list_presets,
    load_examples_manifest,
    load_gpu_recommendations,
    preset_to_env,
    recommend_for_gpu,
    resolve_example,
)
from profiles import PROFILES
import sync_config_docs


class ConfigRegistryTests(unittest.TestCase):
    def test_all_presets_and_examples_are_valid(self):
        presets = list_presets()
        examples = load_examples_manifest()
        self.assertGreaterEqual(len(presets), 6)
        for pid in (
            "rtx4090_720p_square",
            "rtx4090_540p_rect",
            "rtx50_16g_540p",
            "native_448p_square",
            "rtx5090d_720p",
            "rtx5090_720p_full",
        ):
            self.assertIn(pid, presets)

        for pid, preset in presets.items():
            self.assertIn(preset["pipeline"]["profile"], PROFILES)
            self.assertTrue(preset["examples"], f"Preset {pid} has no examples")
            for eid in preset["examples"]:
                self.assertIn(eid, examples, f"Preset {pid} references missing example {eid}")
                resolved = resolve_example(eid, preset=preset, lang="zh")
                self.assertTrue(resolved["image"].is_file(), f"Missing image for {eid}")
                if resolved["audio"] is not None:
                    self.assertTrue(resolved["audio"].is_file(), f"Missing audio for {eid}")
                self.assertTrue(resolved["prompt"].strip(), f"Empty prompt for {eid}")

        rec = load_gpu_recommendations()
        for tier in rec["gpu_tiers"]:
            self.assertIn(tier["default"], presets)
            for alt in tier.get("alternatives", ()):
                self.assertIn(alt["preset"], presets)

    def test_gpu_tier_recommendations(self):
        gib = 2**30
        r4090 = recommend_for_gpu(gpu_name="NVIDIA GeForce RTX 4090", capability=(8, 9), total_memory_bytes=24 * gib)
        self.assertEqual(r4090["tier"]["id"], "rtx_4090")
        self.assertEqual(r4090["default"]["id"], "rtx4090_720p_square")
        self.assertEqual([a["preset"]["id"] for a in r4090["alternatives"]], ["rtx4090_540p_rect", "native_448p_square"])

        r4090d = recommend_for_gpu(gpu_name="NVIDIA GeForce RTX 4090 D", capability=(8, 9), total_memory_bytes=24 * gib)
        self.assertEqual(r4090d["tier"]["id"], "rtx_4090")
        self.assertEqual(r4090d["default"]["id"], "rtx4090_720p_square")

        r5080 = recommend_for_gpu(gpu_name="NVIDIA GeForce RTX 5080", capability=(12, 0), total_memory_bytes=16 * gib)
        self.assertEqual(r5080["tier"]["id"], "rtx_50_16g")
        self.assertEqual(r5080["default"]["id"], "rtx50_16g_540p")
        self.assertIn("native_448p_square", [a["preset"]["id"] for a in r5080["alternatives"]])

        r5090d = recommend_for_gpu(gpu_name="NVIDIA GeForce RTX 5090 D", capability=(12, 0), total_memory_bytes=32 * gib)
        self.assertEqual(r5090d["tier"]["id"], "rtx_5090_d")
        self.assertEqual(r5090d["default"]["id"], "rtx5090d_720p")
        r5090d_alts = [a["preset"]["id"] for a in r5090d["alternatives"]]
        self.assertNotIn("rtx5090_720p_full", r5090d_alts)
        self.assertNotIn("rtx4090_540p_rect", r5090d_alts)

        r5090 = recommend_for_gpu(gpu_name="NVIDIA GeForce RTX 5090", capability=(12, 0), total_memory_bytes=32 * gib)
        self.assertEqual(r5090["tier"]["id"], "rtx_5090")
        self.assertEqual(r5090["default"]["id"], "rtx5090_720p_full")
        r5090_alts = [a["preset"]["id"] for a in r5090["alternatives"]]
        self.assertIn("rtx5090d_720p", r5090_alts)
        self.assertNotIn("rtx4090_540p_rect", r5090_alts)

        # Every tier recommendation must be real-time only.
        rec = load_gpu_recommendations()
        for tier in rec["gpu_tiers"]:
            for alt in tier.get("alternatives", ()):
                when_text = f"{alt['when']['zh']} {alt['when']['en']}".lower()
                self.assertNotIn("非实时", when_text)
                self.assertNotIn("non-real-time", when_text)

    def test_preset_alias_file_and_env_overrides(self):
        p_alias = get_preset("4090-720p")
        p_file = get_preset(ROOT / "configs/presets/rtx4090_720p_square.json")
        self.assertEqual(p_alias["id"], "rtx4090_720p_square")
        self.assertEqual(p_file["id"], "rtx4090_720p_square")

        env = preset_to_env(p_alias, base_env={})
        self.assertEqual(env["JOI_RECAVSR720_MODE"], "5090d")
        self.assertEqual(env["JOI_SQUARE_ONLY"], "1")
        self.assertEqual(env["JOI_H3_352_50SERIES_P0"], "1")
        self.assertEqual(env["JOI_H3_352_50SERIES_NVFP4"], "0")
        self.assertEqual(env["JOI_VIDEO_CODEC"], "nvenc")

        # Explicit user env vars must win over preset defaults
        env_custom = preset_to_env(p_alias, base_env={"JOI_VIDEO_CODEC": "x264", "JOI_SQUARE_ONLY": "0"})
        self.assertNotIn("JOI_VIDEO_CODEC", env_custom)
        self.assertNotIn("JOI_SQUARE_ONLY", env_custom)

    def test_cli_presets_and_infer_dry_run(self):
        out = subprocess.check_output(
            [sys.executable, "-B", str(ROOT / "run.py"), "presets", "--gpu", "RTX 4090", "--json"],
            cwd=ROOT,
            text=True,
        )
        payload = json.loads(out)
        self.assertEqual(payload["default_preset"], "rtx4090_720p_square")
        self.assertIn("hanfu_star_eyes", payload["examples"])

        dry = subprocess.check_output(
            [
                sys.executable,
                "-B",
                str(ROOT / "run.py"),
                "infer",
                "--preset",
                "rtx4090_720p_square",
                "--example",
                "auto",
                "--dry-run",
            ],
            cwd=ROOT,
            text=True,
            env={k: v for k, v in os.environ.items() if not k.startswith("JOI_")},
        )
        dry_json = json.loads(dry)
        self.assertEqual(dry_json["preset"], "rtx4090_720p_square")
        self.assertEqual(dry_json["profile"], "recavsr720")
        self.assertEqual(dry_json["recavsr720_mode"], "5090d")
        self.assertTrue(dry_json["square_only"])
        self.assertEqual(dry_json["example"], "hanfu_star_eyes")
        self.assertTrue(Path(dry_json["image"]).is_file())
        self.assertTrue(Path(dry_json["audio"]).is_file())
        self.assertTrue(dry_json["prompt"])

        # Direct --config path works too
        dry2 = subprocess.check_output(
            [
                sys.executable,
                "-B",
                str(ROOT / "run.py"),
                "infer",
                "--config",
                str(ROOT / "configs/presets/rtx5090_720p_full.json"),
                "--example",
                "stage_singing_16x9",
                "--prompt-lang",
                "en",
                "--dry-run",
            ],
            cwd=ROOT,
            text=True,
            env={k: v for k, v in os.environ.items() if not k.startswith("JOI_")},
        )
        dry2_json = json.loads(dry2)
        self.assertEqual(dry2_json["preset"], "rtx5090_720p_full")
        self.assertEqual(dry2_json["recavsr720_mode"], "full")
        self.assertFalse(dry2_json["square_only"])
        self.assertEqual(dry2_json["example"], "stage_singing_16x9")
        self.assertIn("microphone", dry2_json["prompt"])

    def test_api_presets_payload_and_docs_in_sync(self):
        payload = api_presets_payload(gpu_name="NVIDIA GeForce RTX 5090 D", capability=(12, 0), total_memory_bytes=32 * 2**30)
        self.assertEqual(payload["default_preset"], "rtx5090d_720p")
        self.assertIn("recavsr720", payload["profile_examples"])
        self.assertEqual(sync_config_docs.sync(check=True), [], "Run `python tools/sync_config_docs.py` to update docs")


if __name__ == "__main__":
    unittest.main()
