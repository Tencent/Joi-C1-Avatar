"""CPU-only checks for the public launchers and local HTTP contract."""

import base64
import http.client
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import turbo_assets
from profiles import (
    DEFAULT_PROFILE,
    PROFILES,
    RECAVSR_DIR_NAME,
    SHA44,
    SKIP_S0,
    output_dimensions,
    resolve_profile,
    resolve_recavsr_dir,
    resolve_video_codec,
    schedule,
    target_latent_hw,
)
from serve_turbo import Handler, LiveSession, LocalServer, Service, resolve_license_path


class Launcher(unittest.TestCase):
    def test_entry(self):
        with tempfile.TemporaryDirectory(prefix="model files ") as folder:
            external = Path(folder).resolve()
            (external / "torch.py").write_text("raise AssertionError('external module')")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", JOI_MODEL_ROOT=str(external), PYTHONUTF8="1")
            env.pop("H3_CACHE_DIR", None)

            def run(script, *options):
                output = subprocess.check_output(
                    [sys.executable, "-B", str(ROOT / script), *options],
                    env=env,
                    cwd=external,
                    encoding="utf8",
                )
                return json.loads(output)

            result = run("run.py", "infer", "--dry-run")
            self.assertEqual(result["profile"], DEFAULT_PROFILE)
            self.assertEqual(result["profile"], "sr528")
            self.assertEqual(result["schedule"], schedule("sr528"))
            self.assertEqual(Path(result["sample"]), external / "cache/validation/sample-00000004.pt")
            rt352 = run("run.py", "infer", "--realtime", "352", "--dry-run")
            self.assertEqual(rt352["profile"], "h3only352")
            self.assertEqual(rt352["schedule"], schedule("h3only352"))
            rt448 = run("run.py", "infer", "--realtime", "448", "--dry-run")
            self.assertEqual(rt448["profile"], "h3only448")
            self.assertTrue(rt448["square_only"])
            self.assertEqual(rt448["schedule"], schedule("h3only448"))
            rt528 = run("run.py", "infer", "--realtime", "528", "--dry-run")
            self.assertEqual(rt528["profile"], "sr528")
            self.assertEqual(rt528["schedule"], schedule("sr528"))
            rt540 = run("run.py", "infer", "--realtime", "540", "--dry-run")
            self.assertEqual(rt540["profile"], "sr528")
            self.assertEqual(rt540["schedule"], schedule("sr528"))
            rt720 = run("run.py", "infer", "--realtime", "720", "--dry-run")
            self.assertEqual(rt720["profile"], "recavsr720")
            self.assertEqual(rt720["schedule"], schedule("recavsr720"))
            raw = run("run.py", "infer", "--image", "face.png", "--audio", "speech.wav", "--dry-run")
            self.assertEqual(Path(raw["image"]), external / "face.png")
            self.assertIsNone(raw["sample"])
            self.assertEqual(raw["schedule"], result["schedule"])
            other = external / "other"
            self.assertEqual(
                run("run.py", "infer", "--dry-run", "--model-root", str(other))["model_root"], str(other)
            )
            state = run("run.py", "assets", "status")
            self.assertEqual(len(state["missing"]["core"]), 3)
            self.assertFalse(state["quicksrnet_converted"])
            plan = run("skills/setup-joi-avatar-turbo/scripts/bootstrap.py", "plan", "--root", str(ROOT))
            self.assertEqual(plan["profile"], "sr528")
            self.assertFalse(plan["quicksrnet_converted"])
            self.assertEqual(plan["scopes"], ["upload"])
            self.assertNotIn("samples", plan["missing"])
            self.assertEqual(plan["model_root"], str(external))
            self.assertFalse(other.exists())

    def test_schedule_matches_calibration(self):
        probe = json.loads((ROOT / "scripts/elite44l/step0_sensitivity.json").read_text("utf8"))
        self.assertEqual(SHA44, probe["checkpoint_sha256"])
        self.assertEqual(probe["physical_layers"], 44)
        self.assertEqual(SKIP_S0, [4, 6, 8, 11, 12, 18])
        self.assertTrue(all(str(i) in probe["single"] for i in SKIP_S0))
        # Turbo defaults to sr528 (540p via 352p + QuickSRNet 1.5x) with optional h3only352 and RTX 5090 recavsr720
        self.assertEqual(DEFAULT_PROFILE, "sr528")
        self.assertEqual(tuple(PROFILES), ("sr528", "h3only352", "h3only448", "recavsr720"))
        self.assertEqual(
            schedule("h3only352"),
            dict(size=352, reuse=32, clean=3, history=2, sink=1, skip_s0=SKIP_S0),
        )
        self.assertEqual(
            schedule("h3only448"),
            dict(size=448, reuse=32, clean=3, history=2, sink=1, skip_s0=SKIP_S0),
        )
        self.assertEqual(
            schedule("sr528"),
            dict(size=352, reuse=32, clean=3, history=2, sink=1, sr="quicksr_1.5x", skip_s0=SKIP_S0),
        )
        self.assertEqual(
            schedule("recavsr720"),
            dict(size=352, reuse=0, clean=1, history=4, sink=2, sr="recavsr_720p", skip_s0=[]),
        )
        self.assertEqual(
            schedule("recavsr720", gpu_name="NVIDIA GeForce RTX 5090"),
            dict(size=352, reuse=0, clean=1, history=4, sink=2, sr="recavsr_720p", skip_s0=[]),
        )
        self.assertEqual(
            schedule("recavsr720", gpu_name="NVIDIA GeForce RTX 5090 D"),
            dict(size=352, reuse=32, clean=2, history=2, sink=1, sr="recavsr_720p", skip_s0=SKIP_S0),
        )
        self.assertEqual(
            schedule("recavsr720", gpu_name="NVIDIA GeForce RTX 5090", env={"JOI_RECAVSR720_MODE": "balanced"}),
            dict(size=352, reuse=24, clean=2, history=4, sink=2, sr="recavsr_720p", skip_s0=SKIP_S0),
        )
        self.assertEqual(
            schedule("recavsr720", gpu_name="NVIDIA GeForce RTX 5090 D", env={"JOI_RECAVSR720_MODE": "full"}),
            dict(size=352, reuse=0, clean=1, history=4, sink=2, sr="recavsr_720p", skip_s0=[]),
        )
        # Video codec auto-routing: RTX 5090 D and RTX 4090 on recavsr720 prefer nvenc (with runtime libx264 fallback)
        self.assertEqual(resolve_video_codec("recavsr720", gpu_name="NVIDIA GeForce RTX 5090 D", env={}), "nvenc")
        self.assertEqual(resolve_video_codec("recavsr720", gpu_name="NVIDIA GeForce RTX 4090", env={}), "nvenc")
        self.assertEqual(resolve_video_codec("recavsr720", gpu_name="NVIDIA GeForce RTX 5090", env={}), "x264")
        self.assertEqual(resolve_video_codec("sr528", gpu_name="NVIDIA GeForce RTX 5090 D", env={}), "x264")
        self.assertEqual(resolve_video_codec("sr528", gpu_name="NVIDIA GeForce RTX 4090", env={}), "x264")
        self.assertEqual(
            resolve_video_codec("recavsr720", gpu_name="NVIDIA GeForce RTX 5090 D", env={"JOI_VIDEO_CODEC": "x264"}),
            "x264",
        )
        self.assertEqual(
            resolve_video_codec("recavsr720", gpu_name="NVIDIA GeForce RTX 5090", env={"JOI_VIDEO_CODEC": "nvenc"}),
            "nvenc",
        )
        with self.assertRaises(ValueError):
            resolve_video_codec("recavsr720", gpu_name="NVIDIA GeForce RTX 5090 D", env={"JOI_VIDEO_CODEC": "av1"})
        self.assertEqual(schedule("sr528", live=True), schedule("sr528"))
        self.assertEqual(schedule("h3only352", live=True), schedule("h3only352"))
        self.assertEqual(schedule("recavsr720", live=True), schedule("recavsr720"))
        self.assertEqual(resolve_profile(realtime="352"), "h3only352")
        self.assertEqual(resolve_profile(realtime="448"), "h3only448")
        self.assertEqual(resolve_profile(realtime="528"), "sr528")
        self.assertEqual(resolve_profile(realtime="540"), "sr528")
        self.assertEqual(resolve_profile(realtime="720"), "recavsr720")
        for removed in ("sr640", "sr640a", "sr720a", "fast", "full"):
            with self.assertRaises(ValueError):
                resolve_profile(removed)
        with self.assertRaises(ValueError):
            resolve_profile(realtime="640")
        self.assertEqual(target_latent_hw(352, 352, 640), (22, 40))
        self.assertEqual(target_latent_hw(352, 640, 352), (40, 22))
        self.assertEqual(target_latent_hw(352, 768, 768), (22, 22))
        self.assertEqual(target_latent_hw(448, 768, 1344), (28, 28))
        self.assertEqual(output_dimensions("h3only352", "landscape", (352, 640)), ((352, 640), None))
        self.assertEqual(output_dimensions("h3only352", "portrait", (640, 352)), ((640, 352), None))
        self.assertEqual(output_dimensions("h3only352", "square", (352, 352)), ((352, 352), None))
        self.assertEqual(output_dimensions("h3only448", "square", (448, 448)), ((448, 448), None))
        self.assertEqual(output_dimensions("sr528", "landscape", (352, 640)), ((528, 960), None))
        self.assertEqual(output_dimensions("sr528", "portrait", (640, 352)), ((960, 528), None))
        self.assertEqual(output_dimensions("sr528", "square", (352, 352)), ((528, 528), None))
        self.assertEqual(output_dimensions("recavsr720", "landscape", (352, 640)), ((720, 1280), None))
        self.assertEqual(output_dimensions("recavsr720", "portrait", (640, 352)), ((1280, 720), None))
        self.assertEqual(output_dimensions("recavsr720", "square", (352, 352)), ((720, 720), None))
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("JOI_RECAVSR_DIR", None)
            self.assertEqual(resolve_recavsr_dir(Path("/tmp/joi-models")), (Path("/tmp/joi-models") / RECAVSR_DIR_NAME).resolve())
            os.environ["JOI_RECAVSR_DIR"] = "/tmp/custom-recavsr"
            self.assertEqual(resolve_recavsr_dir(Path("/tmp/joi-models")), Path("/tmp/custom-recavsr").resolve())

    def test_custom_source_requires_pinned_revision(self):
        with patch.dict(os.environ, {"JOI_HF_REPO": "org/weights", "JOI_HF_REVISION": "main"}):
            with self.assertRaises(RuntimeError):
                turbo_assets.model_source()
            os.environ["JOI_HF_REVISION"] = "a" * 40
            self.assertEqual(turbo_assets.model_source(), ("org/weights", "a" * 40))
        for group, files in turbo_assets.ASSETS.items():
            for name, (size, sha) in files.items():
                self.assertIn(Path(name).suffix, (".pt", ".json", ".safetensors", ".gguf"))
                self.assertNotIn("..", Path(name).parts)
                self.assertGreater(size, 0)
                self.assertRegex(sha, r"^[0-9a-f]{64}$")

    def test_reject_sample_path(self):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "run.py"),
                "infer",
                "--dry-run",
                "--sample",
                "../sample-00000004.pt",
            ],
            capture_output=True,
        )
        self.assertEqual(result.returncode, 2)


class HTTP(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        p = Path(temp.name)
        self.service = Service(p / "out", "04", 1, DEFAULT_PROFILE, "cuda", p / "prepared")
        handler = type(
            "QuietHandler", (Handler,), {"service": self.service, "log_message": lambda *args: None}
        )
        self.http = LocalServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)
        self.addCleanup(self.service.close)

    def call(self, path, body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.http.server_port, timeout=6)
        try:
            conn.request(
                "GET" if body is None else "POST",
                path,
                json.dumps(body) if body is not None else None,
                {"Content-Type": "application/json", **headers},
            )
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def test_local_pages_and_license(self):
        for route in ["/", "/live", "/studio.css", "/studio.js", "/api/assets"]:
            self.assertEqual(self.call(route)[0], 200)
        self.assertEqual(resolve_license_path("model"), ROOT / "LICENSE-Model.txt")
        self.assertEqual(resolve_license_path("code"), ROOT / "LICENSE_Code.txt")
        self.assertEqual(self.call("/license")[1], (ROOT / "LICENSE-Model.txt").read_bytes())
        self.assertEqual(self.call("/license/code")[1], (ROOT / "LICENSE_Code.txt").read_bytes())
        self.assertIn(b"Apache License", self.call("/license/code")[1])
        self.assertIn(b"MiniMax H3 COMMUNITY LICENSE AGREEMENT", self.call("/license")[1])
        with tempfile.TemporaryDirectory() as tmp:
            alt = Path(tmp)
            (alt / "LICENSE").write_text("fallback-code", encoding="utf-8")
            (alt / "licenses").mkdir()
            (alt / "licenses/MiniMax-H3.txt").write_text("fallback-model", encoding="utf-8")
            self.assertEqual(resolve_license_path("code", alt), alt / "LICENSE")
            self.assertEqual(resolve_license_path("model", alt), alt / "licenses/MiniMax-H3.txt")
        self.assertEqual(json.loads(self.call("/healthz")[1])["defaults"]["profile"], "sr528")
        self.assertEqual(json.loads(self.call("/healthz")[1])["pid"], os.getpid())
        self.assertEqual(self.call("/healthz", Host="untrusted.test")[0], 403)
        self.assertEqual(self.call("/v1/generate", {}, Origin="https://untrusted.test")[0], 403)

    def test_skill_health_distinguishes_idle_and_busy(self):
        cmd = [
            sys.executable,
            "-B",
            str(ROOT / "skills/setup-joi-avatar-turbo/scripts/bootstrap.py"),
            "health",
            "--current",
            "--root",
            str(ROOT),
            "--port",
            str(self.http.server_port),
        ]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
        ready = subprocess.run(cmd, capture_output=True, text=True, env=env)
        self.assertEqual(ready.returncode, 0, ready.stderr)
        self.assertIn("Ready http://127.0.0.1:", ready.stdout)
        self.assertIn("WS    ws://127.0.0.1:", ready.stdout)
        self.assertTrue(self.service.begin("generate", {}, "test"))
        try:
            busy = subprocess.run(cmd, capture_output=True, text=True, env=env)
            self.assertNotEqual(busy.returncode, 0)
            self.assertIn("/readyz returned 503", busy.stderr)
        finally:
            self.service.end()

    def test_reject_invalid_and_busy(self):
        for path, body in [
            ("generate", {"profile": []}),
            ("generate", {"cycles": True}),
            ("generate", {"cache_dir": str(ROOT), "sample": "sample-00000004.pt"}),
            ("prepare", {"image": "INVALID"}),
            ("session/start", {}),
            ("session/append", {"session": "missing", "audio": "!"}),
            ("assets", {"action": "verify", "scope": "upload", "profile": "invalid"}),
        ]:
            self.assertEqual(self.call("/v1/" + path, body)[0], 422)
        self.assertTrue(self.service.begin("generate", {}, "test"))
        self.assertEqual(self.call("/v1/generate", {"case": "04"})[0], 503)
        self.assertEqual(self.call("/readyz")[0], 503)
        self.service.end()
        self.assertEqual(self.call("/readyz")[0], 200)

    def test_fragment_window_and_ranges(self):
        class Finished:
            stdout = io.StringIO(
                "".join(
                    "H3_EVENT "
                    + json.dumps(
                        dict(kind="media", part="fragment", data=base64.b64encode(bytes([n])).decode())
                    )
                    + "\n"
                    for n in range(99)
                )
            )

            @staticmethod
            def poll():
                return 0

        session = LiveSession("unit", self.service.out, self.service.out, Finished())
        session.thread.join()
        self.service.sessions["unit"] = session
        code_410, body_410 = self.call("/api/session/unit/0")
        self.assertEqual(code_410, 410)
        gone = json.loads(body_410)
        self.assertEqual(gone["first_fragment"], 3)
        self.assertEqual(gone["join_fragment"], session.snapshot()["join_fragment"])
        self.assertEqual(self.call("/api/session/unit/3"), (200, b"\x03"))
        self.assertEqual(self.call("/api/session/unit/99")[0], 204)
        self.assertEqual(session.snapshot()["first_fragment"], 3)
        out = self.service.out / "unit"
        out.mkdir()
        (out / "file.mp4").write_bytes(b"0123456789")
        self.assertEqual(self.call("/outputs/unit/file.mp4", Range="bytes=2-5"), (206, b"2345"))

    def test_session_worker_uses_shared_profile(self):
        cmd = self.service._session_cmd("sample-00000004.pt", "directory with spaces", "report.json", "h3only352")
        self.assertEqual(cmd[cmd.index("--profile") + 1], "h3only352")
        self.assertEqual(cmd[cmd.index("--cycles") + 1], "0")
        self.assertIn("directory with spaces", cmd)
        self.assertNotIn("--skip-s0", cmd)


class WebSocketAndASGI(unittest.TestCase):
    def test_asgi_http_and_realtime_websocket_with_dsh_client(self):
        try:
            import asyncio
            import socket
            import time
            import numpy as np
            import uvicorn
        except ImportError as exc:
            self.skipTest(f"ASGI/WS runtime dependencies unavailable: {exc}")

        from serve_turbo import create_asgi_app
        from realtime_ws import RealtimeMuxer, shift_fmp4_tfdt

        sys.path.insert(0, str(ROOT / "assistant"))
        from avatar_lite.h3_session import H3Session

        def fake_runner(sess, service, runtime):
            muxer = RealtimeMuxer(64, 64, audio_rate=sess.pcm_format.sample_rate, audio_channels=sess.pcm_format.channels)
            sess.emit_event(
                {
                    "type": "video.start",
                    "session_id": sess.session_id,
                    "config": {
                        "width": 64,
                        "height": 64,
                        "fps": 24,
                        "mime_type": muxer.mime_type,
                        "flow_control": {
                            "version": 1,
                            "initial_window_s": sess.flow.initial_window_s,
                            "max_window_s": sess.flow.max_window_s,
                            "prefetch_s": sess.flow.prefetch_s,
                        },
                    },
                }
            )
            sess.emit_event({"type": "input.ready", "session_id": sess.session_id, **sess.pcm.request_window()})
            sess.emit_media(
                {"type": "video.init", "session_id": sess.session_id, "track": "vsr", "mime_type": muxer.mime_type, "splice_id": 0},
                muxer.init_segment,
                None,
                0,
            )
            # Wait for at least 1 audio packet or stop
            deadline = time.monotonic() + 5.0
            while not sess.stop_event.is_set() and sess.pcm.original.end < 2400 and time.monotonic() < deadline:
                sess.pcm_wake.wait(0.02)
                sess.pcm_wake.clear()
            # Emit 2 valid fMP4 fragments (16 frames each)
            for idx in range(2):
                if sess.stop_event.is_set():
                    break
                rgb = np.full((16, 64, 64, 3), 80 + idx * 40, dtype=np.uint8)
                frags = muxer.encode_batch(rgb)
                for frag in frags:
                    sess.emit_media(
                        {
                            "type": "video.fragment",
                            "session_id": sess.session_id,
                            "track": "vsr",
                            "splice_id": frag.splice_id,
                            "video_span": {"offset": frag.start_frame, "duration": frag.num_frames, "time_base": [1, 24]},
                            "audio_span": {"offset": frag.start_sample, "duration": frag.num_samples, "time_base": [1, frag.sample_rate]},
                        },
                        frag.data,
                        frag.end_s,
                        frag.splice_id,
                    )
                sess.emit_event(
                    {"type": "video.chunk_metadata", "session_id": sess.session_id, "chunk_index": idx, "input_committed_until_sample": sess.pcm.original.end}
                )
            # Wait briefly for client to receive fragments & send stop/audio.end
            end_deadline = time.monotonic() + 5.0
            while not sess.stop_event.is_set() and not sess.pcm.eof and time.monotonic() < end_deadline:
                sess.pcm_wake.wait(0.05)
                sess.pcm_wake.clear()
            muxer._close_current(drop=True)

        # Pick an ephemeral free port
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            service = Service(p / "out", "04", 1, DEFAULT_PROFILE, "cuda", p / "prepared")
            app = create_asgi_app(service, bind_host="127.0.0.1", port=port, ws_session_runner=fake_runner)
            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
            server = uvicorn.Server(config)
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            try:
                for _ in range(100):
                    if server.started:
                        break
                    time.sleep(0.05)
                self.assertTrue(server.started)

                # 1. Verify HTTP endpoints & advertised WebSocket URL on the SAME port
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request("GET", "/healthz")
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read())
                    self.assertEqual(health["realtime_ws_path"], "/v1/realtime/video")
                    self.assertEqual(health["websocket_url"], f"ws://127.0.0.1:{port}/v1/realtime/video")
                    self.assertEqual(health["pid"], os.getpid())
                    conn.request("GET", "/")
                    r_idx = conn.getresponse()
                    self.assertEqual(r_idx.status, 200)
                    r_idx.read()
                    conn.request("GET", "/live")
                    r_live = conn.getresponse()
                    self.assertEqual(r_live.status, 200)
                    r_live.read()
                finally:
                    conn.close()

                # 1b. Verify bootstrap pure-stdlib WebSocket HTTP 101 route probe (without touching GPU)
                import importlib.util

                boot_spec = importlib.util.spec_from_file_location(
                    "bootstrap_turbo", ROOT / "skills/setup-joi-avatar-turbo/scripts/bootstrap.py"
                )
                boot_mod = importlib.util.module_from_spec(boot_spec)
                boot_spec.loader.exec_module(boot_mod)
                probe_reply = boot_mod.probe_realtime_ws("127.0.0.1", port, "/v1/realtime/video")
                self.assertEqual(probe_reply.get("type"), "error")
                self.assertEqual(probe_reply.get("code"), "invalid_request")

                # 2. Verify real DSH H3Session WebSocket client works end-to-end!
                async def run_ws_client():
                    media_events = []

                    async def on_media(ev, data):
                        media_events.append((ev["type"], len(data), ev.get("end_s")))

                    img_bytes = b"\x89PNG\r\n\x1a\n" + bytes(32)
                    client = H3Session(
                        f"ws://127.0.0.1:{port}/v1/realtime/video",
                        {},
                        img_bytes,
                        "A person speaking naturally.",
                        audio_rate=24000,
                        window_s=2.0,
                        on_media=on_media,
                    )
                    await client.connect()
                    await client.wait_input_ready(timeout=5.0)
                    self.assertIsNotNone(client.required_until_sample)
                    await client.append_audio(bytes(2400 * 2))  # 100 ms PCM
                    for _ in range(50):
                        if sum(1 for k, _, _ in media_events if k == "video.fragment") >= 2:
                            break
                        await asyncio.sleep(0.05)
                    client.update_consumption(0.5, client.received_until_s)
                    await client.shutdown(timeout=5.0)
                    return media_events, client

                events, client = asyncio.run(run_ws_client())
                self.assertIsNotNone(client.init_segment)
                frags = [e for e in events if e[0] == "video.fragment"]
                self.assertGreaterEqual(len(frags), 2)
                self.assertGreater(client.received_until_s, 1.0)
                # Verify tfdt shifter runs cleanly on real fMP4 fragments
                mux = RealtimeMuxer(64, 64, audio_rate=24000, audio_channels=1)
                f0 = mux.encode_batch(np.zeros((16, 64, 64, 3), dtype=np.uint8))[0]
                shifted = shift_fmp4_tfdt(f0.data, 24000, 24000)
                self.assertEqual(len(shifted), len(f0.data))
                self.assertNotEqual(shifted, f0.data)
                mux._close_current(drop=True)
            finally:
                server.should_exit = True
                thread.join(timeout=5)
                service.close()

    def test_realtime_ws_24ch_prefix_and_noise_shapes(self):
        """Regression test: H3 video VAE emits 24 latent channels (patch width 96), never legacy 16 (64)."""
        import re
        from types import SimpleNamespace
        from unittest.mock import patch

        # 1. Source guard: no legacy 16-channel video latent hardcoding anywhere in realtime_ws.py
        ws_src = (ROOT / "scripts/realtime_ws.py").read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"[\(\[]\s*1\s*,\s*16\s*,", ws_src),
            "Found legacy 16-channel video latent shape in scripts/realtime_ws.py",
        )

        try:
            import torch
            import prefix as prefix_mod
            from avatar.h3.model import patchify_video, unpatchify_video
            from avatar.h3.utils import prepare_anchors
            from realtime_ws import StreamingTimeline, _encode_prefix_kv
        except ImportError as exc:
            self.skipTest(f"Torch/WS runtime dependencies unavailable: {exc}")

        # 2. Real 24-channel visual anchor (patch width 96) + StreamingTimeline + _encode_prefix_kv
        v_latent = torch.randn(1, 24, 1, 8, 8)
        visual_anchor = patchify_video(v_latent)
        self.assertEqual(tuple(visual_anchor.shape), (16, 96))

        ref_block = {"kind": "image", "ref_audio_t": 0, "latent_t": 1, "latent_h": 8, "latent_w": 8}
        dummy_dit = SimpleNamespace(proj_in=torch.nn.Linear(96, 8, bias=False))
        timeline = StreamingTimeline(dummy_dit, 6, 8, 8, [ref_block], device="cpu")
        self.assertEqual(timeline.video_channels, 24)

        init_tags = torch.ones(6, dtype=torch.long)
        prefix_pack = timeline.build_prefix_pack(init_tags, 0)
        anchors = prepare_anchors({"visual_anchor": visual_anchor}, 0.999, 1.0, generator=torch.Generator().manual_seed(0))

        seen = {}

        def fake_forward_quant_dit(
            dit, video_rows, audio_rows, pos_ids, u_t, inv_t, tags, prompt, v_pos, a_pos, t_pos, **kwargs
        ):
            seen["video_rows_shape"] = tuple(video_rows.shape)
            seen["audio_rows_shape"] = tuple(audio_rows.shape)
            kv_cache = kwargs["kv_cache"]
            layer = prefix_mod.FP8LayerKVCache(None, use_fp8=True)
            k = torch.randn(len(tags), 2, 4)
            v = torch.randn(len(tags), 2, 4)
            layer.append(k, v)
            kv_cache.layers[0] = layer
            return None

        with patch.object(prefix_mod, "forward_quant_dit", side_effect=fake_forward_quant_dit):
            # Test both inferred video_channels (from 96-wide visual_anchor) and explicit video_channels=24
            layers_inferred = _encode_prefix_kv(
                dummy_dit, prefix_pack, torch.randn(6, 8), anchors, 0.999, 1.0
            )
            self.assertEqual(seen["video_rows_shape"], (16, 96))
            self.assertEqual(seen["audio_rows_shape"], (0, 32))
            self.assertEqual(len(layers_inferred), 1)
            self.assertEqual(layers_inferred[0][0].shape[0], 2)

            layers_explicit = _encode_prefix_kv(
                dummy_dit, prefix_pack, torch.randn(6, 8), anchors, 0.999, 1.0, video_channels=24
            )
            self.assertEqual(seen["video_rows_shape"], (16, 96))
            self.assertEqual(len(layers_explicit), 1)

        # 3. Verify 24-channel chunk noise patchify/unpatchify roundtrip matches DiT proj_in (96)
        noise = torch.randn(1, 24, 5, 40, 22)
        rows = patchify_video(noise)
        self.assertEqual(tuple(rows.shape), (5 * 20 * 11, 96))
        restored = unpatchify_video(rows, 5, 40, 22)
        self.assertTrue(torch.equal(restored, noise))

    def test_prepare_input_forces_cpu_qwen_encoder(self):
        """Regression test: upload prompt preparation keeps Qwen on CPU even when device='cuda'."""
        src = (ROOT / "scripts/elite44l/prepare_input.py").read_text(encoding="utf-8")
        self.assertIn('QwenStreamEncoder(device="cpu"', src)
        self.assertNotIn("QwenStreamEncoder(device=device", src)
        boot_src = (ROOT / "skills/setup-joi-avatar-turbo/scripts/bootstrap.py").read_text(encoding="utf-8")
        self.assertIn("import torch, triton", boot_src)
        serve_src = (ROOT / "scripts/serve_turbo.py").read_text(encoding="utf-8")
        self.assertIn("feature_cache=default_cache()", serve_src)

    def test_prompt_scheduler_nonblocking_latest_wins_and_cache(self):
        """Regression test: slow CPU prompt encoding never blocks GPU chunks and uses latest-wins + cache."""
        ws_src = (ROOT / "scripts/realtime_ws.py").read_text(encoding="utf-8")
        apply_body = ws_src.split("def _apply_pending_prompts", 1)[1].split("def _has_pending_rollback", 1)[0]
        self.assertNotIn("fut.result()", apply_body)
        try:
            from concurrent.futures import ThreadPoolExecutor
            import time
            from realtime_ws import _PromptScheduler
        except ImportError as exc:
            self.skipTest(f"Torch/WS runtime dependencies unavailable: {exc}")

        started_prompts = []
        active_now = 0
        max_concurrent = 0
        state_lock = threading.Lock()
        gates = {name: threading.Event() for name in ("B", "C", "D", "E")}
        cancelled_seen = set()
        live_ready_events = []

        pool = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(pool.shutdown, True)

        def encode_fn(prompt_text: str, cancel: threading.Event):
            def _work():
                nonlocal active_now, max_concurrent
                with state_lock:
                    started_prompts.append(prompt_text)
                    active_now += 1
                    max_concurrent = max(max_concurrent, active_now)
                try:
                    deadline = time.monotonic() + 3.0
                    while not gates[prompt_text].is_set() and time.monotonic() < deadline:
                        if cancel.is_set():
                            cancelled_seen.add(prompt_text)
                            raise InterruptedError("cancelled")
                        time.sleep(0.005)
                    if cancel.is_set():
                        cancelled_seen.add(prompt_text)
                        raise InterruptedError("cancelled")
                    return (f"emb:{prompt_text}", f"tags:{prompt_text}")
                finally:
                    with state_lock:
                        active_now -= 1

            return pool.submit(_work)

        sched = _PromptScheduler("A", on_ready=lambda item: live_ready_events.append(item["prompt"]))
        sched.activate("A", "emb:A", "tags:A", encode_fn)

        # 1. Submit B, then rapidly supersede with C and D -> B cancels, C is never encoded, only D completes.
        self.assertIsNone(sched.submit("ev-B", "B", live=True))
        # Non-blocking poll returns immediately while B is still encoding.
        self.assertIsNone(sched.poll_ready(0, 17000))
        self.assertIsNone(sched.submit("ev-C", "C", live=True))
        self.assertIsNone(sched.submit("ev-D", "D", live=True))
        self.assertIsNone(sched.poll_ready(17000, 34000))

        # Let D finish (B aborts on cancel without opening gates["B"]).
        gates["D"].set()
        deadline = time.monotonic() + 3.0
        ready = None
        while ready is None and time.monotonic() < deadline:
            ready = sched.poll_ready(34000, 51000)
            if ready is None:
                time.sleep(0.01)
        self.assertIsNotNone(ready)
        self.assertEqual(ready["prompt"], "D")
        self.assertEqual(ready["event_id"], "ev-D")
        self.assertEqual(ready["embeds"], "emb:D")
        self.assertEqual(max_concurrent, 1)
        self.assertNotIn("C", started_prompts)
        self.assertIn("B", cancelled_seen)
        self.assertEqual(live_ready_events, ["D"])

        # Mark D active on GPU; submitting D again short-circuits without CPU work.
        sched.set_current_prompt("D")
        noop = sched.submit("ev-D2", "D", live=False, from_sample=51000)
        self.assertIsNotNone(noop)
        self.assertEqual(noop["event_id"], "ev-D2")

        # 2. Switching back to initial prompt A hits session cache in 0 ms (zero new CPU encode).
        calls_before = len(started_prompts)
        self.assertIsNone(sched.submit("ev-A", "A", live=False, from_sample=68000))
        # Scheduled in the future -> waits until chunk covers from_sample=68000.
        self.assertIsNone(sched.poll_ready(51000, 68000))
        hit = sched.poll_ready(68000, 85000)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["prompt"], "A")
        self.assertEqual(hit["embeds"], "emb:A")
        self.assertEqual(len(started_prompts), calls_before)
        sched.set_current_prompt("A")

        # 3. Scheduled prompt E cancelled when returning to active prompt A before E finishes.
        self.assertIsNone(sched.submit("ev-E", "E", live=False, from_sample=85000))
        noop_back = sched.submit("ev-A2", "A", live=False, from_sample=102000)
        self.assertIsNotNone(noop_back)
        self.assertIsNone(sched.poll_ready(102000, 119000))

        # 4. Expired scheduled prompt is dropped cleanly.
        self.assertIsNone(sched.submit("ev-exp", "D", live=False, from_sample=1000, expires_at_sample=50000))
        self.assertIsNone(sched.poll_ready(119000, 136000))
        sched.close()

    def test_stream_muxer_keyint_decoupling_and_idr_join(self):
        """Regression test: offline keyint=68/crf=18, live crf=20 with keyint=34 on frag_custom, IDR-start split, and IDR-aligned join."""
        from unittest.mock import patch
        try:
            import av
            import numpy as np
            import torch
            from realtime_ws import RealtimeMuxer
            from run_realtime_loop import StreamMuxer
        except ImportError as exc:
            self.skipTest(f"Muxer runtime dependencies unavailable: {exc}")

        # 1. Offline save uses crf=18, keyint=68, preset=ultrafast, verified on the real encoded bitstream.
        out_buf = io.BytesIO()
        off = StreamMuxer(64, 64, publish=False, output=out_buf)
        try:
            self.assertEqual(off.keyint, 68)
            self.assertEqual(off.video_options["crf"], "18")
            self.assertEqual(off.video_options["preset"], "ultrafast")
            self.assertIn("keyint=68:min-keyint=68", off.video_options["x264-params"])
            wf = torch.zeros(2, 32000 * 5, dtype=torch.float32)
            for chunk_i in range(5):
                off.encode(np.full((17, 64, 64, 3), 30 + chunk_i * 30, dtype=np.uint8), wf, chunk_i * 17)
        finally:
            off.close()
        out_buf.seek(0)
        with av.open(out_buf, "r") as reader:
            kfs = [idx for idx, pkt in enumerate(reader.demux(video=0)) if pkt.is_keyframe]
        self.assertEqual(kfs, [0, 68])

        # 2. Live fallback (frag_keyframe, e.g. Windows / PyAV < 17) keeps keyint=17 and crf=20.
        with patch("run_realtime_loop.emit"):
            win_live = StreamMuxer(64, 64, publish=True, flush_fragments=False)
            try:
                self.assertEqual(win_live.keyint, 17)
                self.assertEqual(win_live.video_options["crf"], "20")
            finally:
                win_live.close()

        # 3. Live with frag_custom (PyAV 17 Linux) uses crf=20, keyint=34 and emits alternating IDR keyframe flags.
        events = []
        with patch("run_realtime_loop.emit", side_effect=lambda kind, **kw: events.append((kind, kw))):
            live = StreamMuxer(64, 64, publish=True, flush_fragments=True)
            try:
                self.assertEqual(live.video_options["crf"], "20")
                if live._flush_fns:
                    self.assertEqual(live.keyint, 34)
                    wf = torch.zeros(2, 32000 * 3, dtype=torch.float32)
                    for chunk_i in range(3):
                        rgb = np.full((17, 64, 64, 3), 40 + chunk_i * 50, dtype=np.uint8)
                        live.encode(rgb, wf, chunk_i * 17)
                    frag_events = [kw for kind, kw in events if kind == "media" and kw.get("part") == "fragment"]
                    self.assertGreaterEqual(len(frag_events), 3)
                    self.assertEqual([e["keyframe"] for e in frag_events[:3]], [True, False, True])
                    self.assertEqual([e["frames"] for e in frag_events[:3]], [17, 17, 17])
                else:
                    self.assertEqual(live.keyint, 17)
            finally:
                live.close()

        # 3b. Mid-batch IDR (e.g. 124-frame loop wrap or ReCaVSR 29/16/16 cadence) splits before the IDR
        # so every fragment flagged keyframe=True starts at video sample 0 with an IDR and decodes standalone.
        for cadence, loop_len in (([17] * 7 + [5] + [17, 17], 124), ([29, 16, 16, 16], 124)):
            ev2 = []
            with patch("run_realtime_loop.emit", side_effect=lambda kind, **kw: ev2.append((kind, kw))):
                live2 = StreamMuxer(64, 64, publish=True, flush_fragments=True)
                try:
                    if not live2._flush_fns:
                        break
                    wf = torch.zeros(2, 32000 * 10, dtype=torch.float32)
                    pos = 0
                    for n in cadence:
                        live2.encode(np.full((n, 64, 64, 3), (pos * 7) % 256, dtype=np.uint8), wf, pos % loop_len)
                        pos += n
                finally:
                    live2.close()
            init_b = base64.b64decode([kw["data"] for k, kw in ev2 if k == "media" and kw["part"] == "init"][0])
            frags2 = [kw for k, kw in ev2 if k == "media" and kw["part"] == "fragment"]
            self.assertEqual(sum(kw["frames"] for kw in frags2), sum(cadence))
            kf_count = 0
            for kw in frags2:
                raw = base64.b64decode(kw["data"])
                with av.open(io.BytesIO(init_b + raw), "r") as reader:
                    pkts = [p for p in reader.demux(video=0) if p.dts is not None]
                self.assertEqual(len(pkts), kw["frames"])
                if kw["keyframe"]:
                    kf_count += 1
                    self.assertGreater(len(pkts), 0)
                    self.assertTrue(pkts[0].is_keyframe, "Fragment flagged keyframe=True must start with an IDR")
                    with av.open(io.BytesIO(init_b + raw), "r") as reader:
                        decoded = list(reader.decode(video=0))
                    self.assertEqual(len(decoded), kw["frames"])
                else:
                    self.assertFalse(any(p.is_keyframe for p in pkts))
            self.assertGreaterEqual(kf_count, 3)

        # 3c. RealtimeMuxer decouples keyint to 34 when frag_custom is available, else keeps 16.
        ws_mux = RealtimeMuxer(64, 64, audio_rate=24000, audio_channels=1)
        try:
            self.assertEqual(ws_mux.keyint, 34 if ws_mux._flush_fns else 16)
        finally:
            ws_mux._close_current(drop=True)

        # 4. LiveSession.snapshot()["join_fragment"] snaps mid-stream join to an IDR fragment.
        class AlternatingStream:
            stdout = io.StringIO(
                "".join(
                    "H3_EVENT "
                    + json.dumps(
                        dict(
                            kind="media",
                            part="fragment",
                            keyframe=(n % 2 == 0),
                            data=base64.b64encode(bytes([n])).decode(),
                        )
                    )
                    + "\n"
                    for n in range(10)
                )
            )

            @staticmethod
            def poll():
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            sess = LiveSession("idr", p, p, AlternatingStream())
            sess.thread.join()
            snap = sess.snapshot()
            # total=10, target=total-5=5 (non-keyframe) -> snaps back to seq=4 (IDR keyframe).
            self.assertEqual(snap["fragments"], 10)
            self.assertEqual(snap["join_fragment"], 4)


if __name__ == "__main__":
    unittest.main()
