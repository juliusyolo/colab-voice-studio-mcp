"""Unit and fake-colab integration tests for Colab Voice Studio MCP."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from colab_voice_studio.config import VoiceStudioConfig, parse_gpu_ladder  # noqa: E402
from colab_voice_studio.mcp_server import TOOL_DEFINITIONS, VoiceMCPServer  # noqa: E402
from colab_voice_studio.models import VOICE_MODELS, list_models_payload, normalize_voice_model  # noqa: E402


FAKE_COLAB_SCRIPT = r"""#!/usr/bin/env python3
import json, os, shutil, subprocess, sys
from pathlib import Path

STATE = Path(os.environ["FAKE_COLAB_STATE"])
STATE.mkdir(parents=True, exist_ok=True)
SESS_FILE = STATE / "sessions.json"
REMOTE = STATE / "remote"
REMOTE.mkdir(parents=True, exist_ok=True)

def load_s():
    return json.loads(SESS_FILE.read_text()) if SESS_FILE.is_file() else {}

def save_s(d):
    SESS_FILE.write_text(json.dumps(d))

def map_r(p):
    if str(p).startswith(str(REMOTE)):
        return Path(p)
    return REMOTE / p.lstrip("/")

args = sys.argv[1:]
while args and args[0] in ("--auth", "--config"):
    args = args[2:]

cmd = args[0] if args else ""
rest = args[1:]

if cmd == "version":
    print("google-colab-cli 0.8.0-fake")
    sys.exit(0)
if cmd == "usage":
    print("Compute Units Balance: 99.50")
    sys.exit(0)
if cmd == "sessions":
    print(json.dumps(load_s()))
    sys.exit(0)
if cmd == "status":
    name = rest[rest.index("-s") + 1]
    s = load_s()
    if name in s:
        print(f"Session {name} running ({s[name]})")
        sys.exit(0)
    print(f"Session not found: {name}", file=sys.stderr)
    sys.exit(1)
if cmd == "new":
    name = rest[rest.index("-s") + 1]
    gpu = rest[rest.index("--gpu") + 1] if "--gpu" in rest else "CPU"
    if gpu == "L4" and os.environ.get("FAKE_503_L4") == "1":
        print("HTTP 503 Service Unavailable: no backend capacity for L4", file=sys.stderr)
        sys.exit(1)
    s = load_s()
    s[name] = gpu
    save_s(s)
    print(f"Created {name} ({gpu})")
    sys.exit(0)
if cmd == "upload":
    src, dst = rest[-2], rest[-1]
    target = map_r(dst)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)
    print(f"Uploaded {src} -> {dst}")
    sys.exit(0)
if cmd == "download":
    src, dst = rest[-2], rest[-1]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(map_r(src), dst)
    print(f"Downloaded {src} -> {dst}")
    sys.exit(0)
if cmd == "exec":
    env = dict(os.environ)
    i = 0
    while i < len(rest):
        if rest[i] == "--env" and i + 1 < len(rest):
            k, v = rest[i + 1].split("=", 1)
            if k in ("COLAB_VOICE_REMOTE_ROOT", "COLAB_VOICE_JOB_PATH"):
                v = str(map_r(v))
            env[k] = v
            i += 2
        else:
            i += 1
    code = sys.stdin.read()
    # Rewrite remote paths inside uploaded job JSON
    jp = env.get("COLAB_VOICE_JOB_PATH")
    if jp and os.path.isfile(jp):
        job = json.loads(Path(jp).read_text())
        for k in ("audio_path", "ref_audio_path", "output_path", "result_path"):
            if job.get(k) and str(job[k]).startswith("/content/"):
                job[k] = str(map_r(str(job[k])))
        Path(jp).write_text(json.dumps(job))
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    # Remap returned output_path back to /content/... for download
    sys.exit(proc.returncode)
if cmd == "restart-kernel":
    print("Restarted kernel")
    sys.exit(0)
if cmd == "stop":
    if "--all" in rest:
        save_s({})
    else:
        name = rest[rest.index("-s") + 1]
        s = load_s()
        s.pop(name, None)
        save_s(s)
    print("Stopped")
    sys.exit(0)
print(f"Unknown cmd: {cmd}", file=sys.stderr)
sys.exit(2)
"""


def _make_dummy_wav(path: Path) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    return path


class VoiceStudioUnitTests(unittest.TestCase):
    def test_models_and_aliases(self) -> None:
        self.assertGreaterEqual(len(VOICE_MODELS), 18)
        self.assertEqual(normalize_voice_model("whisper", expected_task="asr"), "whisper-large-v3-turbo")
        self.assertEqual(normalize_voice_model("kokoro", expected_task="tts"), "kokoro-82m")
        self.assertEqual(normalize_voice_model("qwen-omni", expected_task="s2s"), "qwen2.5-omni-3b")
        self.assertEqual(normalize_voice_model("custom", expected_task="asr"), "custom-asr")
        self.assertEqual(normalize_voice_model("custom", expected_task="tts"), "custom-tts")
        self.assertEqual(normalize_voice_model("custom", expected_task="s2s"), "custom-s2s")
        with self.assertRaises(ValueError):
            normalize_voice_model("kokoro-82m", expected_task="asr")

    def test_task_filter(self) -> None:
        asr = list_models_payload("asr")
        tts = list_models_payload("tts")
        s2s = list_models_payload("s2s")
        self.assertTrue(all(m["task"] in {"asr", "all"} for m in asr))
        self.assertTrue(all(m["task"] in {"tts", "all"} for m in tts))
        self.assertTrue(all(m["task"] in {"s2s", "all"} for m in s2s))

    def test_gpu_ladder(self) -> None:
        self.assertEqual(parse_gpu_ladder("L4:hm,T4"), (("L4", True), ("T4", False)))

    def test_manifest_matches_mcp_tools(self) -> None:
        manifest = json.loads((ROOT / "manifest.avemo.json").read_text(encoding="utf-8"))
        m_names = [a["name"] for a in manifest["actions"]]
        t_names = [t["name"] for t in TOOL_DEFINITIONS]
        self.assertEqual(m_names, t_names)
        self.assertEqual(len(t_names), 12)


class VoiceStudioIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.fake_bin = self.base / "colab"
        self.fake_bin.write_text(FAKE_COLAB_SCRIPT, encoding="utf-8")
        self.fake_bin.chmod(self.fake_bin.stat().st_mode | stat.S_IXUSR)
        self.state = self.base / "fake_state"
        os.environ["FAKE_COLAB_STATE"] = str(self.state)
        os.environ["FAKE_503_L4"] = "1"
        self.cfg = VoiceStudioConfig(
            colab_bin=str(self.fake_bin),
            session_name="voice-test",
            gpu="AUTO",
            output_dir=self.base / "outputs",
            state_dir=self.base / "state",
        ).validate()
        self.server = VoiceMCPServer(self.cfg)

    def tearDown(self) -> None:
        os.environ.pop("FAKE_COLAB_STATE", None)
        os.environ.pop("FAKE_503_L4", None)
        self.tmp.cleanup()

    def _call(self, name: str, arguments: dict) -> dict:
        resp = self.server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
        )
        assert resp is not None
        return json.loads(resp["result"]["content"][0]["text"])

    def test_full_asr_tts_s2s_demo_roundtrip_and_503_fallback(self) -> None:
        # 1. List models & doctor
        models = self._call("voice_list_models", {"task": "all"})
        self.assertTrue(models["ok"])
        doc = self._call("voice_doctor", {})
        self.assertTrue(doc["ok"])

        # 2. Start session (tests L4 503 fallback -> A100)
        st = self._call("voice_start_session", {"gpu": "AUTO", "wait_seconds": 30})
        self.assertTrue(st["ok"], st)
        self.assertEqual(st["gpu"], "A100")

        # 3. TTS demo -> produces real WAV
        tts = self._call("voice_synthesize", {"text": "Hello Colab Voice Studio", "model": "demo", "wait_seconds": 30})
        self.assertTrue(tts["ok"], tts)
        self.assertTrue(Path(tts["output_path"]).is_file())
        self.assertGreater(tts["file_size_bytes"], 1000)

        # 4. ASR demo -> transcribes WAV to SRT
        asr = self._call(
            "voice_transcribe",
            {"audio_path": tts["output_path"], "model": "demo", "output_format": "srt", "wait_seconds": 30},
        )
        self.assertTrue(asr["ok"], asr)
        self.assertIn("DEMO ASR", asr["text"])
        self.assertTrue(Path(asr["output_path"]).is_file())
        self.assertIn("-->", Path(asr["output_path"]).read_text(encoding="utf-8"))

        # 5. S2S demo -> replies with text + WAV
        s2s = self._call(
            "voice_converse",
            {"audio_path": tts["output_path"], "model": "demo", "wait_seconds": 30},
        )
        self.assertTrue(s2s["ok"], s2s)
        self.assertIn("DEMO S2S", s2s["response_text"])
        self.assertTrue(Path(s2s["output_path"]).is_file())

        # 6. Job listing, restart, stop
        jobs = self._call("voice_job_status", {})
        self.assertTrue(jobs["ok"])
        self.assertGreaterEqual(len(jobs["jobs"]), 4)
        self.assertTrue(self._call("voice_restart_kernel", {})["ok"])
        self.assertTrue(self._call("voice_stop_session", {"stop_all": True})["ok"])


if __name__ == "__main__":
    unittest.main()
