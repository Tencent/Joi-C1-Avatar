"""Offline contract tests for public downloads and the minimal Joi release."""

import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import turbo_assets as assets
from profiles import CHECKPOINT_NAME, TAEH3_NAME
from tools import stage_weights


class PublicSources(unittest.TestCase):
    def test_joi_allowlist(self):
        names = {name for group in assets.ASSETS.values() for name in group if assets.joi_asset(name)}
        turbo = {CHECKPOINT_NAME, TAEH3_NAME}
        recavsr = set(assets.ASSETS["recavsr720"])
        self.assertEqual(len(recavsr), 6)
        self.assertEqual(names, {*turbo, *recavsr, *assets.ASSETS["samples"]})
        self.assertEqual(set(stage_weights.release_files([])), turbo)
        self.assertEqual(set(stage_weights.release_files([], include_recavsr720=True)), {*turbo, *recavsr})
        self.assertEqual(
            set(stage_weights.release_files(["04"])), {*turbo, "cache/validation/sample-00000004.pt"}
        )
        self.assertEqual(assets.groups("upload", "sr528"), ["core", "vae", "qwen", "layers"])
        self.assertEqual(assets.groups("upload", "recavsr720"), ["core", "vae", "qwen", "layers", "recavsr720"])
        self.assertNotIn("swift", assets.ASSETS)

    def test_default_joi_source_supplies_turbo(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(assets, "download", return_value=Path("downloaded")) as download,
            patch.object(assets, "install"),
            patch.object(assets, "is_legacy_taeh3", return_value=False),
        ):
            self.assertTrue(
                assets.JOI_REV == "main" or bool(__import__("re").fullmatch(r"[0-9a-f]{40}", assets.JOI_REV))
            )
            assets.fetch(CHECKPOINT_NAME, assets.ASSETS["core"][CHECKPOINT_NAME][1])
            download.assert_called_once_with("tencent/Joi-C1-Avatar", assets.JOI_REV, CHECKPOINT_NAME)
            assets.fetch(TAEH3_NAME, assets.ASSETS["core"][TAEH3_NAME][1])
            download.assert_called_with("tencent/Joi-C1-Avatar", assets.JOI_REV, TAEH3_NAME)
            recavsr_cfg = "weights/recavsr_720p/model_config.json"
            assets.fetch(recavsr_cfg, assets.ASSETS["recavsr720"][recavsr_cfg][1])
            download.assert_called_with("tencent/Joi-C1-Avatar", assets.JOI_REV, recavsr_cfg)
            self.assertEqual(assets.model_source(CHECKPOINT_NAME), (assets.JOI_REPO, assets.JOI_REV))
            self.assertEqual(assets.model_source(TAEH3_NAME), (assets.JOI_REPO, assets.JOI_REV))
            self.assertEqual(assets.model_source(recavsr_cfg), (assets.JOI_REPO, assets.JOI_REV))
            self.assertFalse(assets.selected(CHECKPOINT_NAME, upstream_only=True))
            self.assertFalse(assets.selected(TAEH3_NAME, upstream_only=True))
            self.assertFalse(assets.selected(recavsr_cfg, upstream_only=True))
            sample = next(iter(assets.ASSETS["samples"]))
            with self.assertRaisesRegex(RuntimeError, "--scope upload"):
                assets.fetch(sample, assets.ASSETS["samples"][sample][1])
            self.assertEqual(download.call_count, 3)
            os.environ["JOI_HF_REPO"] = "org/other"
            with self.assertRaises(RuntimeError):
                assets.model_source()
            os.environ["JOI_HF_REVISION"] = "a" * 40
            self.assertEqual(assets.model_source(sample), ("org/other", "a" * 40))

    def test_turbo_uses_packed_h3_checkpoint_and_finetuned_taeh3(self):
        self.assertEqual(CHECKPOINT_NAME, "weights/turbo/avatar.pt")
        self.assertEqual(
            assets.ASSETS["core"][CHECKPOINT_NAME][1],
            "2d9daef98002540a7ea51df72ded537d71f210c076adcf9ccd66bb34efb2ca89",
        )
        self.assertEqual(TAEH3_NAME, "weights/taeh3.safetensors")
        self.assertEqual(
            assets.ASSETS["core"][TAEH3_NAME][1],
            "69a18eaa7bc31d8e5178ddae3e068cf4be7d80d52d7400dba65104c3d1435ac4",
        )

    def test_source_routing(self):
        with (
            patch.object(assets, "model_source", side_effect=AssertionError("unexpected Joi download")),
            patch.object(assets, "download", return_value=Path("downloaded")) as download,
            patch.object(assets, "install") as install,
        ):
            (name,) = assets.ASSETS["gguf"]
            _, sha = assets.ASSETS["gguf"][name]
            assets.fetch(name, sha)
            download.assert_called_once_with(
                "unsloth/Qwen3-VL-32B-Instruct-GGUF",
                "b9262a359f54dead8e2609f6146e2fc3398fd0d9",
                "Qwen3-VL-32B-Instruct-Q4_K_M.gguf",
            )
            install.assert_called_once_with(name, Path("downloaded"), sha)
            for name, (_, sha) in assets.ASSETS["vae"].items():
                assets.fetch(name, sha)
                download.assert_called_with(
                    "MiniMaxAI/MiniMax-H3", assets.H3_REV, name.removeprefix("models/MiniMax-H3/")
                )

    def test_original_h3_layout_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            src = base / "MiniMax-H3/text_encoder/tokenizer.json"
            src.parent.mkdir(parents=True)
            src.write_bytes(b"test")
            shard = base / "MiniMax-H3" / assets.SHARD
            shard.touch()
            with (
                patch.object(assets, "H3_MODEL_DIR", base / "MiniMax-H3"),
                patch.object(assets, "MODELS_DIR", base),
                patch.object(assets, "download", side_effect=AssertionError),
                patch.object(assets, "extract_vision") as extract,
            ):
                assets.fetch("models/qwen_text_encoder/tokenizer.json", hashlib.sha256(b"test").hexdigest())
                assets.fetch(assets.VISION, assets.ASSETS["qwen"][assets.VISION][1])
                extract.assert_called_once_with(shard, base / "qwen_text_encoder/model.visual.safetensors")
                self.assertEqual((base / "qwen_text_encoder/tokenizer.json").read_bytes(), src.read_bytes())
                self.assertTrue(shard.is_file())

    def test_upstream_only_without_joi_or_cuda(self):
        state = {
            "missing": {key: list(group) for key, group in assets.ASSETS.items()},
            "modules": {"convert": []},
        }
        state["missing"]["layers"] = []
        with (
            tempfile.TemporaryDirectory() as empty,
            patch.object(assets, "local", side_effect=lambda name: Path(empty) / name),
            patch.object(assets, "inventory", return_value=state),
            patch.object(assets, "fetch") as fetch,
            patch.object(assets, "verify_group"),
        ):
            assets.prepare("demo", case="04", upstream_only=True)
            self.assertEqual(
                [c.args[0] for c in fetch.call_args_list],
                [assets.QUICKSR_NAME],
            )
            fetch.reset_mock()
            assets.prepare("upload", upstream_only=True)
            names = {c.args[0] for c in fetch.call_args_list}
            self.assertEqual(
                names,
                {assets.QUICKSR_NAME, *assets.ASSETS["vae"], *assets.ASSETS["qwen"]},
            )

    def test_legacy_taeh3_detection_and_auto_upgrade(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            old_bytes = b"legacy-upstream-taeh3" * 100
            new_bytes = b"joi-h3-finetuned-taeh3" * 100
            old_sha = hashlib.sha256(old_bytes).hexdigest()
            new_sha = hashlib.sha256(new_bytes).hexdigest()
            dest = base / TAEH3_NAME
            dest.parent.mkdir(parents=True)
            dest.write_bytes(old_bytes)
            dl = base / "downloaded_taeh3.safetensors"
            dl.write_bytes(new_bytes)

            patched_assets = dict(
                assets.ASSETS,
                core={TAEH3_NAME: [len(old_bytes), new_sha]},
                samples={},
            )
            with (
                patch.object(assets, "MODEL_ROOT", base),
                patch.object(assets, "ASSETS", patched_assets),
                patch.object(assets, "SHA_TAEH3", new_sha),
                patch.object(assets, "LEGACY_TAEH3_SHA", old_sha),
                patch.object(assets, "download", return_value=dl) as mock_dl,
            ):
                self.assertTrue(assets.is_legacy_taeh3(dest))
                inv = assets.inventory()
                self.assertTrue(inv["taeh3_legacy_detected"])
                self.assertIn(TAEH3_NAME, inv["missing"]["core"])
                with self.assertRaisesRegex(ValueError, "Legacy upstream"):
                    assets.verify_file(dest, new_sha)
                # prepare() must detect legacy >1024B file, skip size error, download & atomically replace it.
                assets.prepare("demo")
                mock_dl.assert_called_once_with(assets.JOI_REPO, assets.JOI_REV, TAEH3_NAME)
                self.assertEqual(dest.read_bytes(), new_bytes)
                self.assertFalse(assets.is_legacy_taeh3(dest))
                assets.verify_file(dest, new_sha)

    def test_skill_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            env = dict(os.environ, JOI_MODEL_ROOT=temp, CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="1")
            env.pop("H3_CACHE_DIR", None)
            env.pop("JOI_QWEN_RESIDENT", None)
            cmd = [
                sys.executable,
                "-B",
                str(ROOT / "skills/setup-joi-avatar-turbo/scripts/bootstrap.py"),
                "plan",
                "--scope",
                "upload",
                "--root",
                str(ROOT),
            ]
            normal = json.loads(subprocess.check_output(cmd, env=env, cwd=temp))
            external = json.loads(subprocess.check_output(cmd + ["--upstream-only"], env=env, cwd=temp))
            self.assertEqual(normal["profile"], "sr528")
            self.assertFalse(normal["quicksrnet_converted"])
            self.assertFalse(normal["quicksrnet_source_cached"])
            self.assertFalse(normal["taeh3_legacy_detected"])
            self.assertEqual(set(normal["missing_joi_files"]), {CHECKPOINT_NAME, TAEH3_NAME})
            self.assertEqual(external["missing_joi_files"], [])
            self.assertEqual(external["gguf_source"], "unsloth/Qwen3-VL-32B-Instruct-GGUF")
            self.assertEqual(normal["python_executable"], sys.executable)
            self.assertEqual(normal["python_arch"], "64bit")
            self.assertFalse(normal["windowsapps_stub"])
            self.assertEqual(normal["hf_mirror_fallback"], "https://hf-mirror.com")
            self.assertIn("gpu", normal)
            self.assertIn("vram_used_gib", normal["gpu"])
            self.assertIn("vram_free_gib", normal["gpu"])
            self.assertIn("inference_route", normal)
            self.assertIn("qwen_cpu", normal)
            self.assertIn("resident", normal["qwen_cpu"])
            self.assertIn("fused", normal["qwen_cpu"])
            self.assertIn("total_ram_gib", normal["qwen_cpu"])
            self.assertEqual(normal["qwen_cpu"]["resident_mode"], "auto")
            self.assertEqual(normal["inference_route"]["weight_file"], CHECKPOINT_NAME)
            self.assertIn(
                normal["inference_route"]["route"],
                ("standard_w4a8", "rtx50_gt16g_352p_w4a8", "rtx50_le16g_352p_nvfp4"),
            )
            dsh_plan = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-B",
                        str(ROOT / "skills/setup-joi-avatar-dsh/scripts/bootstrap.py"),
                        "plan",
                        "--root",
                        str(ROOT),
                    ],
                    env=env,
                    cwd=temp,
                )
            )
            self.assertEqual(dsh_plan["python_executable"], sys.executable)
            self.assertFalse(dsh_plan["windowsapps_stub"])
            self.assertEqual(dsh_plan["hf_mirror_fallback"], "https://hf-mirror.com")
            plan_5090 = json.loads(subprocess.check_output(cmd + ["--profile", "recavsr720"], env=env, cwd=temp))
            self.assertEqual(plan_5090["profile"], "recavsr720")
            self.assertFalse(plan_5090["recavsr720_ready"])
            self.assertEqual(plan_5090["missing"]["core"], 2)  # QuickSRNet skipped for recavsr720
            self.assertEqual(plan_5090["missing"]["recavsr720"], 6)
            self.assertEqual(
                set(plan_5090["missing_joi_files"]),
                {CHECKPOINT_NAME, TAEH3_NAME, *assets.ASSETS["recavsr720"]},
            )
            self.assertEqual(plan_5090["inference_route"]["recavsr720_quant"], "int8_convrot")
            self.assertEqual(plan_5090["inference_route"]["recavsr720_color_fix"], "wavelet_ema")
            self.assertIn("recavsr720", plan_5090["modules"])
            self.assertFalse(list(Path(temp).iterdir()))

    def test_hf_mirror_fallback_and_windowsapps_detection(self):
        import importlib.util
        import types

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(assets.hf_endpoints(), [None, "https://hf-mirror.com"])
        with patch.dict(os.environ, {"HF_ENDPOINT": "https://hf-mirror.com"}, clear=True):
            self.assertEqual(assets.hf_endpoints(), ["https://hf-mirror.com"])
        with patch.dict(os.environ, {"JOI_HF_MIRROR": "0"}, clear=True):
            self.assertEqual(assets.hf_endpoints(), [None])
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}, clear=True):
            self.assertEqual(assets.hf_endpoints(), [None])

        calls = []

        def fake_hf_hub_download(repo, name, **kwargs):
            calls.append((repo, name, kwargs.get("endpoint")))
            if len(calls) == 1:
                raise ConnectionError("network timeout")
            return "/tmp/downloaded.pt"

        fake_hub = types.SimpleNamespace(hf_hub_download=fake_hf_hub_download)
        with patch.dict(os.environ, {}, clear=True), patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
            result = assets.download("tencent/Joi-C1-Avatar", assets.JOI_REV, "weights/turbo/avatar.pt")
        self.assertEqual(result, Path("/tmp/downloaded.pt"))
        self.assertEqual(
            calls,
            [
                ("tencent/Joi-C1-Avatar", "weights/turbo/avatar.pt", None),
                ("tencent/Joi-C1-Avatar", "weights/turbo/avatar.pt", "https://hf-mirror.com"),
            ],
        )

        # Auth/403 errors should fail immediately without hitting the fallback mirror.
        auth_calls = []

        class AuthError(Exception):
            response = types.SimpleNamespace(status_code=403)

        def fake_auth_fail(repo, name, **kwargs):
            auth_calls.append(kwargs.get("endpoint"))
            raise AuthError("forbidden")

        fake_hub_auth = types.SimpleNamespace(hf_hub_download=fake_auth_fail)
        with patch.dict(os.environ, {}, clear=True), patch.dict(sys.modules, {"huggingface_hub": fake_hub_auth}):
            with self.assertRaises(RuntimeError):
                assets.download("tencent/Joi-C1-Avatar", assets.JOI_REV, "weights/turbo/avatar.pt")
        self.assertEqual(auth_calls, [None])

        # Verify WindowsApps Store stub detection helper in both bootstrap scripts.
        for rel in (
            "skills/setup-joi-avatar-turbo/scripts/bootstrap.py",
            "skills/setup-joi-avatar-dsh/scripts/bootstrap.py",
        ):
            spec = importlib.util.spec_from_file_location("boot_check", ROOT / rel)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertTrue(mod.is_windowsapps_stub(r"C:\Users\demo\AppData\Local\Microsoft\WindowsApps\python3.exe"))
            self.assertFalse(mod.is_windowsapps_stub(r"C:\Python311\python.exe"))

    def test_bundle_paths_uses_sibling_model_root(self):
        env = dict(os.environ)
        env.pop("JOI_MODEL_ROOT", None)
        out = subprocess.check_output(
            [
                sys.executable,
                "-B",
                "-c",
                f"import sys; sys.path.insert(0, {str(ROOT / 'scripts')!r}); "
                "import bundle_paths; print(bundle_paths.MODEL_ROOT)",
            ],
            env=env,
            encoding="utf-8",
        ).splitlines()
        model_root = Path(out[0])
        self.assertEqual(model_root, (ROOT.parent / "joi-avatar-models").resolve())

    def test_stage_excludes_unrelated_files_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "models"
            checkpoint = root / CHECKPOINT_NAME
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"joi")
            (root / "extra.gguf").write_bytes(b"qwen")
            files = {CHECKPOINT_NAME: [3, hashlib.sha256(b"joi").hexdigest()]}
            with patch.object(stage_weights, "release_files", return_value=files):
                dest = base / "release"
                stage_weights.stage(root, dest, [])
                self.assertEqual(
                    {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()},
                    {
                        "LICENSE",
                        "LICENSE-Model.txt",
                        "LICENSE_Code.txt",
                        "NOTICE",
                        "README.md",
                        "manifest.json",
                        ".gitattributes",
                        "joi-avatar.webp",
                        "wechat_group_qr.jpg",
                        CHECKPOINT_NAME,
                    },
                )
                card = (dest / "README.md").read_text(encoding="utf8")
                expected_model_license = stage_weights.resolve_model_license()
                self.assertEqual(expected_model_license, ROOT / "LICENSE-Model.txt")
                self.assertEqual(
                    (dest / "LICENSE").read_bytes(), expected_model_license.read_bytes()
                )
                self.assertEqual(
                    (dest / "LICENSE-Model.txt").read_bytes(), (ROOT / "LICENSE-Model.txt").read_bytes()
                )
                self.assertEqual(
                    (dest / "LICENSE_Code.txt").read_bytes(), (ROOT / "LICENSE_Code.txt").read_bytes()
                )
                self.assertNotEqual((dest / "LICENSE").read_bytes(), (ROOT / "LICENSE").read_bytes())
                self.assertEqual(
                    (dest / "NOTICE").read_bytes(), (ROOT / "licenses/MiniMax-H3-NOTICE.txt").read_bytes()
                )
                self.assertIn("license_name: minimax-h3-community", card)
                self.assertIn(CHECKPOINT_NAME, card)
                self.assertIn('src="./joi-avatar.webp"', card)
                self.assertEqual(
                    (dest / "joi-avatar.webp").read_bytes(),
                    (ROOT / "docs/gallery/joi-avatar.webp").read_bytes(),
                )
                self.assertIn("https://joi.qq.com/", card)
                self.assertIn("https://github.com/Tencent/Joi-C1-Avatar", card)
                self.assertNotIn("<!-- MODEL_FILES -->", card)
                # Verify fallback when LICENSE-Model.txt is absent.
                fallback_root = base / "fallback_repo"
                (fallback_root / "licenses").mkdir(parents=True)
                (fallback_root / "licenses/MiniMax-H3.txt").write_text("fallback-h3", encoding="utf8")
                self.assertEqual(
                    stage_weights.resolve_model_license(fallback_root),
                    fallback_root / "licenses/MiniMax-H3.txt",
                )
                with self.assertRaises(FileExistsError):
                    stage_weights.stage(root, dest, [])
                checkpoint.write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    stage_weights.stage(root, base / "bad", [])
                self.assertFalse((base / "bad").exists())

            # Verify optional recavsr720 staging also bundles Apache-2.0 LICENSE inside weights/recavsr_720p/
            rc_name = "weights/recavsr_720p/model_config.json"
            rc_file = root / rc_name
            rc_file.parent.mkdir(parents=True, exist_ok=True)
            rc_file.write_bytes(b"{}")
            checkpoint.write_bytes(b"joi")
            rc_files = {
                CHECKPOINT_NAME: [3, hashlib.sha256(b"joi").hexdigest()],
                rc_name: [2, hashlib.sha256(b"{}").hexdigest()],
            }
            with patch.object(stage_weights, "release_files", return_value=rc_files):
                dest_rc = base / "release_rc"
                stage_weights.stage(root, dest_rc, [], include_recavsr720=True)
                self.assertTrue((dest_rc / "weights/recavsr_720p/LICENSE").is_file())
                self.assertIn("Apache License", (dest_rc / "weights/recavsr_720p/LICENSE").read_text(encoding="utf8"))

    def test_quicksrnet_safe_conversion_and_skill_detection(self):
        import pickle
        import zipfile
        import torch

        sys.path.insert(0, str(ROOT))
        from avatar.h3.quicksrnet import (
            QuickSRNetSmall15x,
            QuickSRNetUpscaler,
            convert_quicksrnet_checkpoint,
            extract_quicksrnet_state_dict,
        )

        # QuickSRNet is a third-party BSD-3 upstream asset and must NOT be staged into Joi's HF release.
        self.assertFalse(assets.joi_asset(assets.QUICKSR_NAME))
        self.assertNotIn(assets.QUICKSR_NAME, stage_weights.release_files(["04"]))

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            # Build a realistic .pth.tar matching Qualcomm's layout (state_dict + pickled Adam optimizer).
            torch.manual_seed(123)
            model = QuickSRNetSmall15x()
            opt = torch.optim.Adam(model.parameters(), lr=1e-4)
            dummy = torch.randn(1, 3, 8, 8)
            model(dummy).sum().backward()
            opt.step()
            src = base / "quicksrnet_small_1.5x.pth.tar"
            torch.save({"epoch": 100, "state_dict": model.state_dict(), "optimizer": opt}, src)

            out1 = base / "out1.safetensors"
            out2 = base / "out2.safetensors"
            convert_quicksrnet_checkpoint(src, out1)
            convert_quicksrnet_checkpoint(src, out2)
            # Conversion must be deterministic and pure-tensor (strips Adam optimizer state).
            self.assertEqual(out1.read_bytes(), out2.read_bytes())
            self.assertEqual(out1.stat().st_size, assets.ASSETS["core"][assets.QUICKSR_NAME][0])

            # Converted safetensors loads cleanly on CPU and produces exact 1.5x shape.
            upscaler = QuickSRNetUpscaler(out1, device="cpu", dtype=torch.float32, microbatch=2)
            x = torch.rand(3, 3, 16, 20)
            y = upscaler(x)
            self.assertEqual(tuple(y.shape), (3, 3, 24, 30))
            self.assertTrue(torch.isfinite(y).all().item())
            self.assertGreaterEqual(float(y.min().item()), 0.0)
            self.assertLessEqual(float(y.max().item()), 1.0)
            with torch.inference_mode():
                ref = model.eval()(x).clamp(0.0, 1.0)
            self.assertLess((y - ref).abs().max().item(), 1e-6)

            # Restricted unpickler MUST reject disallowed globals (zero arbitrary code execution).
            evil = base / "evil.pth.tar"
            class _Evil:
                def __reduce__(self):
                    return (os.system, ("echo pwned",))

            with zipfile.ZipFile(evil, "w") as zf:
                zf.writestr("archive/data.pkl", pickle.dumps(_Evil()))
            with self.assertRaises(pickle.UnpicklingError):
                extract_quicksrnet_state_dict(evil)

            # prepare_quicksrnet must reject an upstream file whose SHA-256 does not match the pinned Qualcomm hash.
            dest = base / "weights" / "quicksrnet_small_1.5x.safetensors"
            with self.assertRaises(ValueError):
                assets.prepare_quicksrnet(src, dest)
            self.assertFalse(dest.exists())

            # Skill `plan` reports quicksrnet_converted=True once converted file exists at expected size.
            model_root = base / "models"
            converted = model_root / assets.QUICKSR_NAME
            converted.parent.mkdir(parents=True)
            converted.write_bytes(out1.read_bytes())
            env = dict(os.environ, JOI_MODEL_ROOT=str(model_root), CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="1")
            env.pop("H3_CACHE_DIR", None)
            plan = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-B",
                        str(ROOT / "skills/setup-joi-avatar-turbo/scripts/bootstrap.py"),
                        "plan",
                        "--scope",
                        "demo",
                        "--profile",
                        "sr528",
                        "--root",
                        str(ROOT),
                    ],
                    env=env,
                    cwd=temp,
                )
            )
            self.assertTrue(plan["quicksrnet_converted"])
            self.assertEqual(plan["profile"], "sr528")


if __name__ == "__main__":
    unittest.main()
