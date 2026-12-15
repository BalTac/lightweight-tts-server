"""HTTP surface: every route against fake adapters, no real model needed."""
from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lwtts import device
from lwtts.config import load_config
from lwtts.device import Backend
from lwtts.engines.base import BaseAdapter, Capabilities, Kind, SynthResult, Voice
from lwtts.registry import Registry
from lwtts.server import create_app


class FakeAdapter(BaseAdapter):
    kind = Kind.IN_PROCESS
    capabilities = Capabilities(voices=True, sample_rate=24000, max_chunk=300,
                                backends=frozenset({Backend.CUDA, Backend.CPU}))
    idle_timeout_s = 0

    def load(self, backend: Backend) -> None:
        if str(backend) == self.settings.get("fail_on"):
            raise RuntimeError("boom")
        super().load(backend)

    def synthesize(self, text, voice=None, **params) -> SynthResult:
        time.sleep(float(self.settings.get("sleep", 0)))
        # one sample per character, 24 kHz mono -> 0.5 s of audio for 12 chars
        return SynthResult(pcm=b"\x00\x01" * max(1, len(text)), sample_rate=24000)

    def list_voices(self) -> list[Voice]:
        return [Voice(name="f1", kind="clonata", display="Fake One")]


def _make_app(tmp_path: Path, *, auth_token=None, extra: str = "", engines: dict | None = None):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(f"language: it\n{extra}", encoding="utf-8")
    cfg = load_config(cfg_file, env={})
    cfg.server.auth_token = auth_token
    reg = Registry(cfg, discover=False)
    for name, settings in (engines or {"fake": {}}).items():
        reg.register(FakeAdapter(name, dict(settings), cfg))
    # deterministic detection on any machine running the tests
    reg.__dict__["_detected"] = None
    return create_app(cfg, registry=reg), reg


@pytest.fixture
def app_and_reg(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CPU])
    return _make_app(tmp_path)


def test_health_lists_engines_and_device(app_and_reg):
    app, _ = app_and_reg
    c = TestClient(app)
    r = c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["engines"]["fake"]["loaded"] is False
    assert body["engines"]["fake"]["capabilities"]["voices"] is True
    assert "cpu" in body["detected"]
    assert body["stt"]["enabled"] is False
    assert body["queue"]["max_active"] == 2


def test_models_list(app_and_reg):
    app, _ = app_and_reg
    r = TestClient(app).get("/v1/models")
    assert r.status_code == 200
    data = r.json()["data"]
    assert data[0]["id"] == "fake"
    assert data[0]["object"] == "model"


def test_speech_returns_wav_with_metrics(app_and_reg, tmp_path):
    app, _ = app_and_reg
    c = TestClient(app)
    r = c.post("/v1/audio/speech", json={"model": "fake", "input": "Ciao a tutti! " * 20})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/wav")
    assert float(r.headers["x-audio-seconds"]) > 0
    assert "x-rtf" in r.headers
    assert r.content[:4] == b"RIFF"

    r = c.post("/v1/audio/speech", json={"model": "nope", "input": "ciao"})
    assert r.status_code == 400
    assert "unknown engine" in r.json()["detail"]

    r = c.post("/v1/audio/speech", json={"model": "fake", "input": "   "})
    assert r.status_code == 400


def test_speech_uses_the_profile_and_engine_override(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CUDA, Backend.CPU])
    app, reg = _make_app(tmp_path, engines={"fake": {"fail_on": "cuda"}})
    c = TestClient(app)
    r = c.post("/v1/audio/speech", json={"model": "fake", "input": "ciao"})
    assert r.status_code == 200
    assert reg.get("fake").backend == Backend.CPU
    assert c.get("/health").json()["engines"]["fake"]["backend"] == "cpu"


def test_chunk_plan_and_voices_and_profiles(app_and_reg, tmp_path):
    app, _ = app_and_reg
    c = TestClient(app)
    r = c.post("/v1/audio/chunk", json={"input": "Una frase. Un'altra frase. " * 20, "model": "fake",
                                        "max_chunk": 120})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == len(body["chunks"]) >= 2
    assert all(ch["chars"] <= 120 for ch in body["chunks"])

    r = c.get("/v1/audio/voices", params={"model": "fake"})
    assert r.status_code == 200
    assert r.json()["voices"][0]["name"] == "f1"

    assert c.get("/v1/audio/voices", params={"model": "nope"}).status_code == 400

    (tmp_path / "profiles.json").write_text('{"default":"hi","profiles":{"hi":{"voice":"f1"}}}')
    r = c.get("/v1/audio/profiles")
    assert r.status_code == 200
    assert r.json()["default"] == "hi"


def test_prewarm_and_unload(app_and_reg):
    app, reg = app_and_reg
    c = TestClient(app)
    r = c.post("/v1/audio/prewarm", json={"engine": "fake"})
    assert r.status_code == 200
    assert r.json()["loaded"] is True
    assert reg.get("fake").loaded
    assert c.get("/health").json()["engines"]["fake"]["loaded"] is True

    r = c.post("/v1/models/unload")
    assert r.status_code == 200
    assert r.json()["engines"] == ["fake"]
    assert reg.get("fake").loaded is False


def test_queue_job_lifecycle_and_idempotency(app_and_reg):
    app, reg = app_and_reg
    c = TestClient(app)
    text = "Questa e' una prova della coda. " * 30
    r = c.post("/v1/audio/speech/queue", json={"model": "fake", "input": text, "max_chunk": 120})
    assert r.status_code == 200
    job = r.json()
    assert job["status"] in ("queued", "running", "done")
    assert job["chunks_total"] >= 2

    # same request -> same job (idempotency)
    again = c.post("/v1/audio/speech/queue", json={"model": "fake", "input": text, "max_chunk": 120}).json()
    assert again["id"] == job["id"]

    for _ in range(100):
        st = c.get(f"/v1/audio/queue/{job['id']}").json()
        if st["status"] == "done":
            break
        time.sleep(0.02)
    assert st["status"] == "done"
    assert st["chunks_done"] == st["chunks_total"]
    assert st["audio_seconds"] > 0

    audio = c.get(f"/v1/audio/queue/{job['id']}/audio")
    assert audio.status_code == 200
    assert audio.content[:4] == b"RIFF"

    assert c.get("/v1/audio/queue/doesnotexist").status_code == 404
    assert c.get("/v1/audio/queue/doesnotexist/audio").status_code == 404


def test_queue_cancel_and_ttl(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CPU])
    app, reg = _make_app(tmp_path, engines={"fake": {"sleep": 0.05}})
    c = TestClient(app)
    text = "Frase di prova. " * 60
    r = c.post("/v1/audio/speech/queue", json={"model": "fake", "input": text, "max_chunk": 80})
    job = r.json()
    d = c.delete(f"/v1/audio/queue/{job['id']}")
    assert d.status_code == 200
    assert d.json()["id"] == job["id"]
    for _ in range(100):
        if c.get(f"/v1/audio/queue/{job['id']}").json()["status"] == "cancelled":
            break
        time.sleep(0.02)
    assert c.get(f"/v1/audio/queue/{job['id']}").json()["status"] == "cancelled"

    # TTL: a finished job is dropped by cleanup()
    reg2_job = c.post("/v1/audio/speech/queue", json={"model": "fake", "input": "ciao"}).json()
    for _ in range(100):
        if c.get(f"/v1/audio/queue/{reg2_job['id']}").json()["status"] == "done":
            break
        time.sleep(0.02)
    assert app.state.queue.cleanup(now=time.time() + 10_000) >= 1
    assert c.get(f"/v1/audio/queue/{reg2_job['id']}").status_code == 404


def test_say_alias(app_and_reg):
    app, _ = app_and_reg
    c = TestClient(app)
    r = c.post("/v1/audio/say", json={"model": "fake", "input": "ciao"})
    assert r.status_code == 200
    assert r.json()["say"] is True


def test_transcriptions_needs_stt_enabled(app_and_reg):
    app, _ = app_and_reg
    c = TestClient(app)
    r = c.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"RIFF1234", "audio/wav")})
    assert r.status_code == 503
    assert "STT disabled" in r.json()["detail"]


def test_auth_token_protects_everything_but_health(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CPU])
    app, _ = _make_app(tmp_path, auth_token="s3cr3t")
    c = TestClient(app)
    assert c.get("/health").status_code == 200
    assert c.get("/v1/models").status_code == 401
    assert c.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.get("/v1/models", headers={"Authorization": "Bearer s3cr3t"}).status_code == 200


def test_ffmpeg_real_resolves_chocolatey_shim(tmp_path, monkeypatch):
    import sys
    import lwtts.server as server_mod

    shim = tmp_path / "ffmpeg.EXE"
    shim.write_bytes(b"shim")
    choco_bin = tmp_path / "choco"
    choco_bin.mkdir()
    real = choco_bin / "ffmpeg.EXE"
    real.write_bytes(b"x" * 6_000_000)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(server_mod, "_CHOCO_FFMPEG_BIN", choco_bin)
    assert server_mod._ffmpeg_real(str(shim)) == str(real)


def test_speech_and_queue_forward_language_speed_and_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CPU])
    calls = []

    class CaptureAdapter(FakeAdapter):
        def synthesize(self, text, voice=None, **params):
            calls.append((text, voice, params))
            return super().synthesize(text, voice=voice, **params)

    (tmp_path / "profiles.json").write_text(
        '{"default":"p1","profiles":{"p1":{"voice":"pv","temperature":0.7}}}',
        encoding="utf-8",
    )
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("language: it\n", encoding="utf-8")
    cfg = load_config(cfg_file, env={})
    reg = Registry(cfg, discover=False)
    reg.register(CaptureAdapter("fake", {}, cfg))
    app = create_app(cfg, registry=reg)
    c = TestClient(app)

    r = c.post("/v1/audio/speech", json={"model": "fake", "input": "Hello world", "language": "en", "speed": 1.25})
    assert r.status_code == 200
    assert calls[-1][1] == "pv"
    assert calls[-1][2]["language"] == "en"
    assert calls[-1][2]["speed"] == 1.25
    assert calls[-1][2]["temperature"] == 0.7

    calls.clear()
    qr = c.post("/v1/audio/speech/queue", json={"model": "fake", "input": "Hello queue", "language": "en", "speed": 1.1})
    assert qr.status_code == 200
    jid = qr.json()["id"]
    for _ in range(100):
        st = c.get(f"/v1/audio/queue/{jid}").json()
        if st["status"] == "done":
            break
        time.sleep(0.02)
    assert st["status"] == "done"
    assert st["progress"] == 1.0
    assert "elapsed_sec" in st
    assert calls[-1][1] == "pv"
    assert calls[-1][2]["language"] == "en"
    assert calls[-1][2]["speed"] == 1.1


def test_chunk_endpoint_uses_engine_profile_when_max_chunk_omitted(app_and_reg):
    app, _ = app_and_reg
    c = TestClient(app)
    r = c.post("/v1/audio/chunk", json={"input": "Frase di prova. " * 40, "model": "xtts"})
    assert r.status_code == 200
    body = r.json()
    assert body["max_chunk"] == 200
    assert all(ch["chars"] <= 200 for ch in body["chunks"])


def test_queue_empty_input_and_cancel_race_and_retry(tmp_path, monkeypatch):
    import threading
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CPU])

    attempts = {"n": 0}
    class FlakyAdapter(FakeAdapter):
        def synthesize(self, text, voice=None, **params):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("transient glitch")
            return super().synthesize(text, voice=voice, **params)

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("language: it\nqueue:\n  max_active: 1\n", encoding="utf-8")
    cfg = load_config(cfg_file, env={})
    reg = Registry(cfg, discover=False)
    reg.register(FlakyAdapter("fake", {}, cfg))
    app = create_app(cfg, registry=reg)
    c = TestClient(app)

    # Punctuation-only input -> 0 chunks -> 400
    assert c.post("/v1/audio/speech/queue", json={"model": "fake", "input": "   "}).status_code == 400

    # Transient chunk error retried once -> succeeds
    r = c.post("/v1/audio/speech/queue", json={"model": "fake", "input": "Ciao mondo."})
    assert r.status_code == 200
    jid = r.json()["id"]
    for _ in range(100):
        st = c.get(f"/v1/audio/queue/{jid}").json()
        if st["status"] == "done":
            break
        time.sleep(0.02)
    assert st["status"] == "done" and attempts["n"] == 2

    # Cancel while queued before _run executes -> stays cancelled
    q = app.state.queue
    gate = threading.Event()
    class SlowOnce(FakeAdapter):
        def synthesize(self, text, voice=None, **params):
            gate.wait(timeout=5)
            return super().synthesize(text, voice=voice, **params)
    reg.register(SlowOnce("slow", {}, cfg))
    j1 = q.submit("primo", "slow")
    j2 = q.submit("secondo", "slow")
    q.cancel(j2.id)
    gate.set()
    for _ in range(100):
        if q.status(j1.id)["status"] == "done":
            break
        time.sleep(0.02)
    assert q.status(j2.id)["status"] == "cancelled"


def test_stt_idle_unload_threadsafe_and_verbose_json_and_413(tmp_path, monkeypatch):
    import sys
    import types
    import threading
    from lwtts.stt import Stt

    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CUDA, Backend.CPU])
    monkeypatch.setattr(device, "vram_free_mb", lambda: 500)

    loaded_calls = []
    used_langs = []

    class _Seg:
        def __init__(self, t):
            self.start, self.end, self.text = 0.0, 1.0, t

    class _Info:
        def __init__(self, lang):
            self.language, self.duration = lang, 1.0

    class FakeWhisper:
        def __init__(self, model_path, device="cpu", compute_type="int8"):
            loaded_calls.append((device, compute_type))

        def transcribe(self, path, language=None, **kw):
            used_langs.append(language)
            return [_Seg("ciao")], _Info(language)

    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = FakeWhisper
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "language: en\ngpu:\n  min_free_vram_mb: 2000\n"
        "stt:\n  enabled: true\n  language: fr\n  max_upload_mb: 1\n  idle_timeout_s: 10\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file, env={})
    stt = Stt(cfg)
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF1234")

    # Concurrent calls only load once, skip CUDA due to low VRAM -> CPU, and use stt.language ("fr")
    errs = []
    def _work():
        try:
            stt.transcribe(wav)
        except Exception as exc:  # noqa: BLE001
            errs.append(exc)

    threads = [threading.Thread(target=_work) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert not errs
    assert loaded_calls == [("cpu", "int8")]
    assert used_langs == ["fr", "fr", "fr"]

    # Idle unload works
    assert stt.unload_idle(now=stt._last_used + 15) is True
    assert stt.status()["loaded"] is False

    # API verbose_json + 413 streaming guard + vram_free_mb on unload
    reg = Registry(cfg, discover=False)
    reg.register(FakeAdapter("fake", {}, cfg))
    app = create_app(cfg, registry=reg)
    c = TestClient(app)

    r = c.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"RIFF1234", "audio/wav")},
        data={"response_format": "verbose_json"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["task"] == "transcribe" and body["text"] == "ciao" and body["duration"] == 1.0

    # > 1 MB rejected with 413
    r_big = c.post(
        "/v1/audio/transcriptions",
        files={"file": ("big.wav", b"x" * (1024 * 1024 + 10), "audio/wav")},
    )
    assert r_big.status_code == 413

    ul = c.post("/v1/models/unload")
    assert ul.status_code == 200
    assert "vram_free_mb" in ul.json()
