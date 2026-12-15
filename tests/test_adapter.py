"""Adapter contract and registry: lazy load, backend fallback, idle unload, reporting."""
from __future__ import annotations

from pathlib import Path

import pytest

from lwtts import device
from lwtts.config import ConfigError, load_config
from lwtts.device import Backend
from lwtts.engines.base import BaseAdapter, Capabilities, Kind, SynthResult, Voice
from lwtts.registry import NoBackend, Registry, UnknownEngine, adapter_class


class FakeAdapter(BaseAdapter):
    kind = Kind.IN_PROCESS
    capabilities = Capabilities(
        voices=True,
        sample_rate=24000,
        max_chunk=100,
        backends=frozenset({Backend.CUDA, Backend.CPU}),
    )
    idle_timeout_s = 10

    def __init__(self, name, settings, cfg=None):
        super().__init__(name, settings, cfg)
        self.load_calls: list[Backend] = []
        self.unload_calls = 0
        self.synth_calls: list[tuple] = []

    def load(self, backend: Backend) -> None:
        self.load_calls.append(backend)
        fail = self.settings.get("fail_on")
        if fail == "all" or str(backend) == fail:
            raise RuntimeError(f"cannot load on {backend}")
        super().load(backend)

    def unload(self) -> None:
        self.unload_calls += 1
        super().unload()

    def synthesize(self, text: str, voice: str | None = None, **params) -> SynthResult:
        self.synth_calls.append((text, voice, params))
        return SynthResult(pcm=b"\x00\x01" * max(1, len(text)), sample_rate=24000)

    def list_voices(self) -> list[Voice]:
        return [Voice(name="fake", kind="clonata", display="Fake")]


def _cfg(tmp_path: Path, engines_yaml: str):
    path = tmp_path / "config.yaml"
    path.write_text("engines:\n" + engines_yaml, encoding="utf-8")
    return load_config(path, env={})


def _registry(cfg) -> Registry:
    reg = Registry(cfg, discover=False)
    for name in cfg.enabled_engines():
        reg.register(FakeAdapter(name, dict(cfg.engines[name]), cfg))
    return reg


def test_minimal_adapter_contract():
    a = FakeAdapter("fake", {})
    assert a.loaded is False and a.backend is None
    assert a.available() is True
    a.load(Backend.CPU)
    assert a.loaded is True and a.backend == Backend.CPU
    out = a.synthesize("ciao", voice="v1", speed=1.1)
    assert isinstance(out, SynthResult)
    assert out.pcm[:2] == b"\x00\x01" and out.sample_rate == 24000
    a.unload()
    assert a.loaded is False and a.backend is None
    st = a.status()
    assert st["name"] == "fake" and st["kind"] == "in_process"
    assert st["capabilities"]["backends"] == ["cpu", "cuda"]


def test_registry_lazy_load_and_reporting(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CPU])
    cfg = _cfg(tmp_path, "  fake:\n    kind: in_process\n    voice: v1\n")
    reg = _registry(cfg)
    assert reg.names() == ["fake"]

    # not loaded until first use
    assert reg.describe()["engines"]["fake"]["loaded"] is False

    out = reg.synthesize("fake", "ciao", voice="v1")
    assert out.sample_rate == 24000
    adapter = reg.get("fake")
    assert adapter.loaded is True
    assert adapter.synth_calls == [("ciao", "v1", {})]

    desc = reg.describe()
    assert desc["device"] == "auto"
    assert desc["detected"] == ["cpu"]
    assert desc["engines"]["fake"]["loaded"] is True
    assert desc["engines"]["fake"]["backend"] == "cpu"

    models = reg.models()
    assert models[0]["id"] == "fake"
    assert models[0]["capabilities"]["max_chunk"] == 100
    assert reg.voices("fake") == [{"name": "fake", "kind": "clonata", "display": "Fake"}]


def test_load_failure_falls_back_to_the_next_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "detect",
                        lambda refresh=False: [Backend.CUDA, Backend.CPU])
    cfg = _cfg(tmp_path, "  fake:\n    kind: in_process\n    fail_on: cuda\n")
    reg = _registry(cfg)

    reg.synthesize("fake", "x")
    adapter = reg.get("fake")
    assert adapter.load_calls == [Backend.CUDA, Backend.CPU]
    assert adapter.backend == Backend.CPU
    assert reg.describe()["engines"]["fake"]["backend"] == "cpu"


def test_no_backend_when_the_whole_chain_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CUDA, Backend.CPU])
    cfg = _cfg(tmp_path, "  fake:\n    kind: in_process\n    fail_on: all\n")
    reg = _registry(cfg)
    with pytest.raises(NoBackend) as err:
        reg.synthesize("fake", "x")
    assert "cuda" in str(err.value) and "cpu" in str(err.value)
    assert reg.get("fake").loaded is False


def test_explicit_device_override_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CUDA, Backend.CPU])
    cfg = _cfg(tmp_path, "  fake:\n    kind: in_process\n    device: cpu\n")
    reg = _registry(cfg)
    assert reg.chain("fake") == [Backend.CPU]


def test_idle_unload(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CPU])
    cfg = _cfg(tmp_path, "  fake:\n    kind: in_process\n")
    reg = _registry(cfg)
    reg.synthesize("fake", "x")
    adapter = reg.get("fake")
    assert adapter.loaded

    assert reg.unload_idle(now=0) == []           # _last_used is monotonic now
    assert reg.unload_idle(now=reg._last_used["fake"] + 11) == ["fake"]
    assert adapter.loaded is False
    assert reg.unload("fake") is False            # already unloaded
    assert reg.unload_all() == []


def test_unknown_engine():
    cfg = load_config("/nonexistent/lwtts.yaml", env={})
    reg = Registry(cfg, discover=False)
    with pytest.raises(UnknownEngine):
        reg.synthesize("nope", "x")


def test_adapter_class_kind_mismatch_is_a_config_error(tmp_path):
    cfg = _cfg(
        tmp_path,
        "  fake:\n    kind: one_shot\n    adapter: lwtts.adapters._template:MyEngineAdapter\n",
    )
    with pytest.raises(ConfigError, match="kind"):
        Registry(cfg)


def test_no_adapter_found_is_a_config_error(tmp_path):
    cfg = _cfg(tmp_path, "  mystery:\n    kind: in_process\n")
    with pytest.raises(ConfigError, match="no adapter"):
        Registry(cfg)


def test_gpu_exclusive_evicts_other_gpu_engine_and_calls_hook(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CUDA, Backend.CPU])
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "gpu:\n  exclusive: true\nengines:\n  a:\n    kind: in_process\n  b:\n    kind: in_process\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path, env={})
    reg = _registry(cfg)
    hook_calls = []
    reg.set_gpu_alloc_hook(lambda: hook_calls.append(True))

    reg.synthesize("a", "ciao")
    assert reg.get("a").loaded and reg.get("a").backend == Backend.CUDA

    reg.synthesize("b", "ciao")
    assert reg.get("b").loaded and reg.get("b").backend == Backend.CUDA
    assert reg.get("a").loaded is False
    assert len(hook_calls) >= 2


def test_min_free_vram_forces_cpu_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CUDA, Backend.CPU])
    monkeypatch.setattr(device, "vram_free_mb", lambda: 1500)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "gpu:\n  min_free_vram_mb: 2500\nengines:\n  fake:\n    kind: in_process\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path, env={})
    reg = _registry(cfg)
    reg.synthesize("fake", "ciao")
    assert reg.get("fake").backend == Backend.CPU


def test_busy_url_waits_and_evicts_before_gpu_load(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CUDA, Backend.CPU])
    waited = []

    def _fake_wait(url, timeout_s=0.0, *, on_busy=None, poll_s=2.0):
        waited.append((url, timeout_s))
        if on_busy:
            on_busy()
        return True

    monkeypatch.setattr(device, "wait_for_external_gpu", _fake_wait)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "gpu:\n  busy_url: http://127.0.0.1:8188/queue\n  busy_wait_s: 5\n"
        "engines:\n  fake:\n    kind: in_process\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path, env={})
    reg = _registry(cfg)
    hook_calls = []
    reg.set_gpu_alloc_hook(lambda: hook_calls.append(True))
    reg.synthesize("fake", "ciao")
    assert waited == [("http://127.0.0.1:8188/queue", 5)]
    assert hook_calls == [True]


def test_inflight_synthesis_protects_against_idle_unload(tmp_path, monkeypatch):
    import threading

    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CPU])
    cfg = _cfg(tmp_path, "  fake:\n    kind: in_process\n")
    reg = Registry(cfg, discover=False)
    entered = threading.Event()
    release = threading.Event()

    class SlowAdapter(FakeAdapter):
        idle_timeout_s = 1

        def synthesize(self, text, voice=None, **params):
            entered.set()
            release.wait(timeout=5)
            return super().synthesize(text, voice=voice, **params)

    reg.register(SlowAdapter("fake", {}, cfg))
    reg.ensure_loaded("fake")
    reg._last_used["fake"] = 0.0

    t = threading.Thread(target=lambda: reg.synthesize("fake", "ciao"))
    t.start()
    assert entered.wait(timeout=5)
    # Must NOT unload while synthesize is in-flight
    assert reg.unload_idle(now=1000.0) == []
    release.set()
    t.join(timeout=5)
    assert reg.unload_idle(now=reg._last_used["fake"] + 5) == ["fake"]
	