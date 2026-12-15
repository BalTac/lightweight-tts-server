"""ASR self-check: WER/similarity math, the regenerate loop, and the HTTP integration."""
from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lwtts.asr_check import CheckResult, run_checked, similarity, wer
from lwtts.config import ConfigError, load_config
from lwtts.device import Backend
from lwtts.engines.base import BaseAdapter, Capabilities, Kind, SynthResult
from lwtts.registry import Registry
from lwtts.server import create_app


def test_wer_and_similarity():
    assert wer("ciao a tutti", "ciao a tutti") == 0.0
    assert wer("uno due tre quattro", "uno due") == 0.5
    assert wer("abc", "") == 1.0
    assert wer("", "") == 0.0
    assert similarity("ciao a tutti", "ciao a tutti") == 1.0
    assert 0.0 <= similarity("uno due tre", "uno tre") < 1.0
    # punctuation and case do not matter
    assert wer("Ciao, a tutti!", "ciao a tutti") == 0.0


def test_run_checked_regenerates_until_threshold():
    calls = []

    def synth():
        calls.append(1)
        return b"\x00" * 10, 24000

    hyps = iter(["parole completamente sbagliate", "ciao a tutti"])
    res_pcm, res_sr, res = run_checked(synth, lambda pcm, sr: next(hyps),
                                       "ciao a tutti", threshold=0.2, max_attempts=3)
    assert res.attempts == 2
    assert len(calls) == 2
    assert res.wer == 0.0 and res.similarity == 1.0
    assert isinstance(res, CheckResult) and res.transcripts[0] != res.transcripts[1]


def test_run_checked_stops_at_first_good_attempt():
    calls = []

    def synth():
        calls.append(1)
        return b"", 24000

    _, _, res = run_checked(synth, lambda pcm, sr: "ciao a tutti", "ciao a tutti",
                            threshold=0.2, max_attempts=3)
    assert res.attempts == 1 and len(calls) == 1


def test_run_checked_keeps_the_best_attempt_when_none_passes():
    pcms = iter([b"first", b"second", b"third"])
    hyps = iter(["uno", "uno due tre", "x y z w"])   # WER 0.75, 0.25, 1.0 vs "uno due tre quattro"
    pcm, _, res = run_checked(lambda: (next(pcms), 24000), lambda p, s: next(hyps),
                              "uno due tre quattro", threshold=0.0, max_attempts=3)
    assert res.attempts == 3
    assert pcm == b"second"                       # the lowest WER (0.25) wins
    assert res.wer == 0.25


def test_asr_check_needs_stt(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("asr_check:\n  enabled: true\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="stt.enabled"):
        load_config(cfg, env={})


class _FakeAdapter(BaseAdapter):
    kind = Kind.IN_PROCESS
    capabilities = Capabilities(voices=False, sample_rate=24000, backends=frozenset({Backend.CPU}))

    def synthesize(self, text, voice=None, **params):
        return SynthResult(pcm=b"\x00\x01" * 20, sample_rate=24000)


class _FakeStt:
    """Returns a bad transcript first, then a good one (the check must retry)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.calls = 0

    enabled = True

    def model_id(self):
        return "fake-whisper"

    def status(self):
        return {"enabled": True, "loaded": True, "model": "fake-whisper", "backend": "cpu"}

    def unload(self):
        return False

    def transcribe(self, path, language=None, prompt=None):
        self.calls += 1
        if self.calls == 1:
            return {"text": "parole sbagliate del tutto"}
        return {"text": "ciao a tutti"}


def test_speech_with_asr_check_headers_and_retry(tmp_path, monkeypatch):
    import lwtts.server as server_mod

    monkeypatch.setattr(server_mod, "Stt", _FakeStt)
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("stt:\n  enabled: true\nasr_check:\n  enabled: true\n  threshold: 0.2\n  max_attempts: 3\n",
                        encoding="utf-8")
    cfg = load_config(cfg_file, env={})
    reg = Registry(cfg, discover=False)
    reg.register(_FakeAdapter("fake", {}, cfg))
    app = create_app(cfg, registry=reg)
    c = TestClient(app)

    r = c.post("/v1/audio/speech", json={"model": "fake", "input": "Ciao a tutti"})
    assert r.status_code == 200
    assert r.headers["x-asr-attempts"] == "2"
    assert float(r.headers["x-asr-wer"]) == 0.0
    assert app.state.stt.calls == 2
