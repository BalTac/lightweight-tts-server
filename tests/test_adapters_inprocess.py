"""In-process adapters (kokoro, phonon) with faked libraries: contract, providers, fallback."""
from __future__ import annotations

import os
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

from lwtts import device
from lwtts.config import load_config
from lwtts.device import Backend
from lwtts.engines.kokoro import KokoroAdapter
from lwtts.engines.phonon import PhononAdapter
from lwtts.registry import Registry


# ── fakes ───────────────────────────────────────────────────────────

class _Sess:
    def __init__(self, providers):
        self._providers = providers

    def get_providers(self):
        return self._providers


def _fake_kokoro(monkeypatch, *, report=None):
    """Fake kokoro_onnx. `report(provider)` -> providers list actually in use."""
    mod = types.ModuleType("kokoro_onnx")

    class Kokoro:
        def __init__(self, model_path, voices_path):
            prov = os.environ.get("ONNX_PROVIDER", "CPUExecutionProvider")
            self.sess = _Sess(report(prov) if report else [prov])

        def get_voices(self):
            return ["if_sara", "im_nicola"]

        def create(self, text, voice="if_sara", speed=1.0, lang="it"):
            assert voice in self.get_voices()
            return (np.zeros(max(1, len(text)), dtype=np.float32) + 0.5), 24000

    mod.Kokoro = Kokoro
    monkeypatch.setitem(sys.modules, "kokoro_onnx", mod)
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))


def _kokoro_files(tmp_path: Path) -> Path:
    d = tmp_path / "kokoro"
    d.mkdir()
    (d / "kokoro-v1.0.onnx").write_bytes(b"onnx")
    with zipfile.ZipFile(d / "voices-v1.0.bin", "w") as z:
        z.writestr("if_sara.npy", b"x")
        z.writestr("im_nicola.npy", b"x")
    return d


def _fake_ptts(monkeypatch):
    mod = types.ModuleType("ptts")

    class TTS:
        def __init__(self, model, lang="it", quant="f32"):
            self.model, self.lang, self.quant = model, lang, quant
            self.voices = ["gaia", "Giulia"]
            self.sample_rate = 24000
            self.last_voice = None

        def add_voice(self, name, path):
            self.voices.append(name)

        def synth(self, text, voice=None):
            self.last_voice = voice
            return np.zeros(max(1, len(text)), dtype=np.float32) + 0.25

    mod.TTS = TTS
    mod.catalog_voices = lambda: [
        {"name": "Giulia", "language": "it"}, {"name": "Luca", "language": "it"},
    ]
    monkeypatch.setitem(sys.modules, "ptts", mod)


def _cfg(tmp_path: Path, engines_yaml: str, device_value: str = "auto"):
    path = tmp_path / "config.yaml"
    path.write_text(f"device: {device_value}\n" + engines_yaml, encoding="utf-8")
    return load_config(path, env={})


# ── kokoro ──────────────────────────────────────────────────────────

def test_kokoro_available_needs_files_and_library(tmp_path, monkeypatch):
    _fake_kokoro(monkeypatch)
    adapter = KokoroAdapter("kokoro", {"model_dir": str(tmp_path / "kokoro")}, None)
    assert adapter.available() is False            # no files yet
    _kokoro_files(tmp_path)
    assert adapter.available() is True
    assert [v.name for v in adapter.list_voices()] == ["if_sara", "im_nicola"]


def test_kokoro_load_and_synthesize(tmp_path, monkeypatch):
    _fake_kokoro(monkeypatch)
    d = _kokoro_files(tmp_path)
    adapter = KokoroAdapter("kokoro", {"model_dir": str(d)}, None)
    adapter.load(Backend.CPU)
    assert adapter.loaded and adapter.backend == Backend.CPU
    assert adapter.providers == ["CPUExecutionProvider"]
    out = adapter.synthesize("ciao mondo")
    assert out.sample_rate == 24000 and len(out.pcm) == len("ciao mondo") * 2
    # an unknown voice falls back to the configured default
    adapter.settings["voice"] = "im_nicola"
    out = adapter.synthesize("x", voice="nope")
    assert len(out.pcm) == 2
    adapter.unload()
    assert not adapter.loaded and adapter.providers == []


def test_kokoro_refused_provider_raises_so_registry_falls_back(tmp_path, monkeypatch):
    # fake ORT accepts only CPU: asking for cuda must fail the load
    _fake_kokoro(monkeypatch, report=lambda prov: ["CPUExecutionProvider"])
    d = _kokoro_files(tmp_path)
    adapter = KokoroAdapter("kokoro", {"model_dir": str(d)}, None)
    with pytest.raises(RuntimeError, match="refused"):
        adapter.load(Backend.CUDA)
    assert not adapter.loaded


def test_registry_cuda_to_cpu_fallback_with_kokoro(tmp_path, monkeypatch):
    _fake_kokoro(monkeypatch, report=lambda prov: ["CPUExecutionProvider"])
    monkeypatch.setattr(device, "detect", lambda refresh=False: [Backend.CUDA, Backend.CPU])
    d = _kokoro_files(tmp_path)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f"device: cuda\nengines:\n  kokoro:\n    kind: in_process\n    model_dir: {d}\n",
                        encoding="utf-8")
    cfg = load_config(cfg_path, env={})
    reg = Registry(cfg)
    out = reg.synthesize("kokoro", "prova")
    assert out.sample_rate == 24000
    assert reg.get("kokoro").backend == Backend.CPU
    assert reg.describe()["engines"]["kokoro"]["backend"] == "cpu"


# ── phonon ──────────────────────────────────────────────────────────

def test_phonon_load_cloned_voices_and_synth(tmp_path, monkeypatch):
    _fake_ptts(monkeypatch)
    vdir = tmp_path / "voices-phonon"
    vdir.mkdir()
    (vdir / "voce-clone.safetensors").write_bytes(b"x")
    adapter = PhononAdapter(
        "phonon",
        {"model": "hf://gradium/phonon-40m-it", "quant": "f32", "lang": "it",
         "default_voice": "gaia", "voices_dir": str(vdir)},
        None,
    )
    assert adapter.available() is True
    adapter.load(Backend.CPU)
    assert "voce-clone" in adapter._tts.voices
    assert adapter.backend == Backend.CPU

    out = adapter.synthesize("ciao")
    assert adapter._tts.last_voice == "gaia"      # default voice
    assert out.sample_rate == 24000 and len(out.pcm) == 4 * 2

    # a voice given as a profile path resolves to the folder name
    adapter.synthesize("ciao", voice="/somewhere/voices/voce-clone/ref.wav")
    assert adapter._tts.last_voice == "voce-clone"

    names = [(v.name, v.kind) for v in adapter.list_voices()]
    assert ("voce-clone", "clonata") in names
    assert ("Giulia", "catalogo") in names
    adapter.unload()
    assert not adapter.loaded


def test_phonon_declares_cpu_only(tmp_path):
    a = PhononAdapter("phonon", {}, None)
    assert a.capabilities.backends == frozenset({Backend.CPU})
    assert a.idle_timeout_s == 0


def test_kokoro_preload_windows_cuda_dlls(tmp_path, monkeypatch):
    from lwtts.engines import kokoro as kokoro_mod

    sp = tmp_path / "site-packages"
    ort_dir = sp / "onnxruntime"
    cudnn_bin = sp / "nvidia" / "cudnn" / "bin"
    cublas_bin = sp / "nvidia" / "cublas" / "bin"
    ort_dir.mkdir(parents=True)
    cudnn_bin.mkdir(parents=True)
    cublas_bin.mkdir(parents=True)
    (ort_dir / "__init__.py").write_text("", encoding="utf-8")

    preloaded = []
    added_dirs = []
    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.__file__ = str(ort_dir / "__init__.py")
    fake_ort.preload_dlls = lambda: preloaded.append(True)

    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(os, "add_dll_directory", lambda d: added_dirs.append(d), raising=False)

    found = kokoro_mod._preload_windows_cuda_dlls()
    assert str(cudnn_bin) in found and str(cublas_bin) in found
    assert str(cudnn_bin) in added_dirs
    assert str(cudnn_bin) in os.environ["PATH"]
    assert preloaded == [True]
