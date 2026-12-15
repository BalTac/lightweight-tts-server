"""XTTS resident adapter (fake HTTP worker) and one-shot adapter (fake runner)."""
from __future__ import annotations

import re
import socket
import sys
import wave
from pathlib import Path

import pytest

from lwtts.device import Backend
from lwtts.engines import xtts_text
from lwtts.engines.one_shot import OneShotAdapter
from lwtts.engines.xtts import XttsAdapter

FAKE_WORKER = r'''
import io, json, os, sys, wave
from http.server import BaseHTTPRequestHandler, HTTPServer


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/health":
            self._send(200, b'{"status":"ok"}')
        else:
            self._send(404, b'{}')

    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        data = json.loads(self.rfile.read(n) or b"{}")
        if self.path != "/speech":
            self._send(404, b'{}')
            return
        with open(os.environ["FAKE_WORKER_CAPTURE"], "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
            w.writeframes(b"\x01\x00" * 50)
        self._send(200, buf.getvalue())

    def _send(self, code, body):
        self.send_response(code)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


port = int(sys.argv[sys.argv.index("--port") + 1])
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _wav(path: Path, frames: int = 100) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(b"\x00\x01" * frames)
    return path


class _TestXtts(XttsAdapter):
    """Use the test interpreter instead of a real engine venv."""

    def _venv_python(self) -> Path:
        return Path(sys.executable)


class _TestOneShot(OneShotAdapter):
    def _venv_python(self) -> Path:
        return Path(sys.executable)


# ── xtts_text ───────────────────────────────────────────────────────

def test_xtts_clean_rules():
    out = xtts_text.clean("Ciao. «bello» GPU. 12,5% — fine", lang="it")
    assert "«" not in out and "»" not in out
    assert ";" in out and "." not in out          # full stop -> semicolon
    assert "gi pi iu" in out                      # EXPAND
    assert "dodici virgola cinque per cento" in out   # numbers normalised before XTTS
    # the textual fallback for decimals XTTS would read as a pause
    assert xtts_text.clean("capitolo 12,5", lang="it") == "capitolo dodici virgola cinque"
    t = re.sub(r"(\d),(\d)", r"\1 e \2", "12,5")
    assert t == "12 e 5"
    assert xtts_text.clean("a.  b", lang="it") == "a; b"


def test_xtts_expand_map_file(tmp_path):
    f = tmp_path / "pron.json"
    f.write_text('{"Zeta": "zeta lunga"}', encoding="utf-8")
    table = xtts_text.load_expand(f)
    assert table["Zeta"] == "zeta lunga" and table["GPU"] == "gi pi iu"
    assert "zeta lunga" in xtts_text.clean("Zeta GPU", expand=table)


# ── XTTS resident adapter ───────────────────────────────────────────

def test_xtts_adapter_starts_worker_synthesizes_and_stops(tmp_path, monkeypatch):
    worker = tmp_path / "fake_worker.py"
    worker.write_text(FAKE_WORKER, encoding="utf-8")
    capture = tmp_path / "capture.json"
    monkeypatch.setenv("FAKE_WORKER_CAPTURE", str(capture))

    ref = _wav(tmp_path / "ref.wav")
    voices = tmp_path / "voices"
    adapter = _TestXtts("xtts", {
        "port": _free_port(), "worker_script": str(worker), "voices_dir": str(voices),
        "start_timeout_s": 15,
    }, None)

    assert adapter.available() is True
    adapter.load(Backend.CPU)
    assert adapter.loaded and adapter.backend == Backend.CPU

    out = adapter.synthesize("Ciao. GPU", voice=str(ref), language="it")
    assert out.sample_rate == 24000 and len(out.pcm) == 100
    sent = __import__("json").loads(capture.read_text(encoding="utf-8"))
    assert sent["text"] == "Ciao; gi pi iu"
    assert sent["lang"] == "it" and sent["ref"] == str(ref)

    # a voice by name -> voices/<name>/ref.wav
    (voices / "gigi").mkdir(parents=True)
    _wav(voices / "gigi" / "ref.wav")
    adapter.synthesize("prova", voice="gigi")
    sent = __import__("json").loads(capture.read_text(encoding="utf-8"))
    assert sent["ref"].endswith("gigi\\ref.wav") or sent["ref"].endswith("gigi/ref.wav")
    assert [v.name for v in adapter.list_voices()] == ["gigi"]

    with pytest.raises(ValueError):
        adapter.synthesize("x", voice="missing")

    adapter.unload()
    assert not adapter.loaded
    assert adapter._proc is None


def test_xtts_adapter_missing_venv_fails(tmp_path):
    adapter = XttsAdapter("xtts", {"venv": str(tmp_path / "nope"), "worker_script": str(_wav(tmp_path / "w.py"))}, None)
    assert adapter.available() is False
    with pytest.raises(RuntimeError, match="venv python not found"):
        adapter.load(Backend.CPU)


# ── one-shot adapter ────────────────────────────────────────────────

FAKE_RUNNER = r'''
import json, os, sys, wave
engine, text, out, lang, voice = sys.argv[1:6]
s = json.loads(os.environ.get("LWTT_ENGINE_SETTINGS") or "{}")
if s.get("model") != "mod":
    raise SystemExit("bad settings")
if os.environ.get("LWTT_BACKEND") != "cuda":
    raise SystemExit("bad backend")
if engine == "boom":
    raise SystemExit("engine exploded")
with wave.open(out, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
    w.writeframes(b"\x02\x00" * max(1, len(text)))
'''


def test_oneshot_adapter_runs_runner_with_env(tmp_path):
    runner = tmp_path / "fake_runner.py"
    runner.write_text(FAKE_RUNNER, encoding="utf-8")
    adapter = _TestOneShot("supertonic", {
        "runner": str(runner), "model": "mod", "languages": ["it", "en"],
        "backends": ["cuda", "cpu"], "chunk_max": 120,
    }, None)
    assert adapter.capabilities.languages == frozenset({"it", "en"})
    assert adapter.capabilities.max_chunk == 120
    assert adapter.kind.value == "one_shot"
    assert adapter.idle_timeout_s == 0

    adapter.load(Backend.CUDA)
    out = adapter.synthesize("ciao mondo", voice="v", language="it")
    assert out.sample_rate == 24000 and len(out.pcm) == len("ciao mondo") * 2
    adapter.unload()
    assert not adapter.loaded


def test_oneshot_adapter_reports_runner_failure(tmp_path):
    runner = tmp_path / "fake_runner.py"
    runner.write_text(FAKE_RUNNER, encoding="utf-8")
    adapter = _TestOneShot("boom", {"runner": str(runner), "model": "mod"}, None)
    adapter.load(Backend.CUDA)
    with pytest.raises(RuntimeError, match="engine exploded"):
        adapter.synthesize("x")
