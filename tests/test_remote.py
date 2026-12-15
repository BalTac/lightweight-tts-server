"""Remote adapter: HTTP proxy to an OpenAI-compatible TTS on another host."""
from __future__ import annotations

import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer

from lwtts.device import Backend
from lwtts.engines.remote import RemoteAdapter


class _Handler(BaseHTTPRequestHandler):
    requests: list = []

    def log_message(self, *a):
        pass

    def _send(self, code, body):
        self.send_response(code)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send(200, b'{"status":"ok"}')
        elif self.path.startswith("/v1/audio/voices"):
            self._send(200, json.dumps({"voices": [{"name": "v1", "kind": "clonata"}]}).encode())
        else:
            self._send(404, b"{}")

    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        type(self).requests.append((self.path, dict(self.headers), body))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
            w.writeframes(b"\x03\x00" * 48)
        self._send(200, buf.getvalue())


def _serve():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def test_remote_adapter_proxies_and_sets_auth(monkeypatch):
    srv, port = _serve()
    _Handler.requests = []
    monkeypatch.setenv("TEST_TTS_KEY", "sekret")
    adapter = RemoteAdapter("remote-example", {
        "base_url": f"http://127.0.0.1:{port}", "model": "omnivoice",
        "voice": "default-voice", "auth_env": "TEST_TTS_KEY", "languages": ["it", "en"],
    }, None)
    try:
        assert adapter.available() is True
        adapter.load(Backend.CPU)
        assert adapter.loaded is True and adapter.backend is None    # no local device

        out = adapter.synthesize("ciao", voice="v1", language="it")
        assert out.sample_rate == 24000 and len(out.pcm) == 96

        path, headers, body = _Handler.requests[-1]
        assert path == "/v1/audio/speech"
        assert body["model"] == "omnivoice" and body["input"] == "ciao"
        assert body["voice"] == "v1" and body["response_format"] == "wav"
        assert {k.lower(): v for k, v in headers.items()}.get("authorization") == "Bearer sekret"

        adapter.synthesize("x")                      # default voice from config
        assert _Handler.requests[-1][2]["voice"] == "default-voice"

        assert [v.name for v in adapter.list_voices()] == ["v1"]
        assert adapter.capabilities.languages == frozenset({"it", "en"})
    finally:
        srv.shutdown()


def test_remote_unreachable():
    adapter = RemoteAdapter("remote-dead", {"base_url": "http://127.0.0.1:9", "probe_timeout_s": 0.3}, None)
    assert adapter.available() is False
    try:
        adapter.load(Backend.CPU)
        raise AssertionError("load should fail")
    except RuntimeError as e:
        assert "not reachable" in str(e)
    assert adapter.loaded is False


def test_remote_without_base_url():
    a = RemoteAdapter("r", {}, None)
    assert a.available() is False
    try:
        a.load(Backend.CPU)
    except RuntimeError as e:
        assert "base_url" in str(e)
