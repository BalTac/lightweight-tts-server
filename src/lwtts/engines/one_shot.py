"""One-shot engines — kind: one_shot (supertonic, chatterbox, turbo, qwen3).

One subprocess per request in the engine's own venv: the model is loaded,
synthesised and the process exits, so the VRAM is free immediately. The cost
is the load time on every call.

The bundled runner (`one_shot_runner.py`) is executed by the venv's python and
receives settings as JSON in LWTT_ENGINE_SETTINGS, the backend in LWTT_BACKEND.

Config block (engines.<name>):
    kind: one_shot
    venv: ./engines/chatterbox       # Scripts/python.exe (win) or bin/python
    chunk_max: 300
    languages: [it, en]              # optional capability override
    timeout_s: 600
    runner: <default: bundled one_shot_runner.py>
    # engine-specific settings go in the same block: model, ref, exe, mmproj, ngl, voice ...
"""
from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

from ..device import Backend
from ..engines.base import BaseAdapter, Capabilities, Kind, SynthResult, Voice

log = logging.getLogger("lwtts.one_shot")


def _backends_from(settings: dict[str, Any]) -> frozenset[Backend]:
    raw = settings.get("backends") or ["cuda", "cpu"]
    return frozenset(Backend(b) for b in raw)


class OneShotAdapter(BaseAdapter):
    kind = Kind.ONE_SHOT
    idle_timeout_s = 0            # nothing stays loaded

    def __init__(self, name: str, settings: dict[str, Any], cfg: Any = None,
                 capabilities: Capabilities | None = None) -> None:
        super().__init__(name, settings, cfg)
        self.capabilities = capabilities or Capabilities(
            languages=frozenset(settings.get("languages", ["it"])),
            voices=bool(settings.get("voices", True)),
            sample_rate=int(settings.get("sample_rate", 24000)),
            max_chunk=int(settings.get("chunk_max", 300)),
            backends=_backends_from(settings),
        )

    def _resolve(self, value: str | os.PathLike[str]) -> Path:
        p = Path(value)
        return self.cfg.resolve(p) if self.cfg is not None else p

    def _venv_python(self) -> Path:
        venv = self._resolve(self.settings.get("venv", f"./engines/{self.name}"))
        return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    def _runner(self) -> Path:
        if self.settings.get("runner"):
            return self._resolve(self.settings["runner"])
        return Path(__file__).with_name("one_shot_runner.py")

    def available(self) -> bool:
        return self._venv_python().is_file() and self._runner().is_file()

    def load(self, backend: Backend) -> None:
        py = self._venv_python()
        if not py.is_file():
            raise RuntimeError(f"venv python not found: {py}")
        super().load(backend)

    def synthesize(self, text: str, voice: str | None = None, **params: Any) -> SynthResult:
        py = self._venv_python()
        if not py.is_file():
            raise RuntimeError(f"venv python not found: {py}")
        lang = str(params.get("language") or (self.cfg.language if self.cfg is not None else "it"))
        env = dict(os.environ)
        env["LWTT_BACKEND"] = str(self.backend or Backend.CPU)
        env["LWTT_ENGINE_SETTINGS"] = json.dumps(self.settings, ensure_ascii=False)
        with tempfile.TemporaryDirectory(prefix="lwtts-oneshot-") as td:
            out = Path(td) / "out.wav"
            cmd = [str(py), str(self._runner()), self.name, text, str(out), lang, voice or ""]
            timeout = float(self.settings.get("timeout_s", 600))
            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=env, timeout=timeout,
            )
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise RuntimeError(f"{self.name} rc={proc.returncode}: {tail}")
            if not out.is_file():
                raise RuntimeError(f"{self.name}: runner produced no wav: {(proc.stderr or '')[-300:]}")
            data = out.read_bytes()
            log.info("%s one-shot in %.1fs", self.name, time.perf_counter() - t0)
        with wave.open(io.BytesIO(data)) as w:
            return SynthResult(pcm=w.readframes(w.getnframes()), sample_rate=int(w.getframerate()))

    def list_voices(self) -> list[Voice]:
        voices = self.settings.get("voices_available")
        if isinstance(voices, list):
            return [Voice(name=str(v), kind="catalogo") for v in voices]
        return []
