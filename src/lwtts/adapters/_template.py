"""Template engine adapter — copy this file to `src/lwtts/engines/<name>.py`.

You need three things:

  1. Fill the class below (`MyEngineAdapter`): capabilities, load, synthesize.
     Everything else has a usable default.
  2. Declare the engine in the config under `engines:` — the name is the
     `model` callers pass to /v1/audio/speech:

         engines:
           my-engine:
             kind: in_process
             adapter: lwtts.engines.my_engine:MyEngineAdapter
             model_dir: ./models/my-engine

     If the class is listed in BUILTIN_ADAPTERS (src/lwtts/engines/__init__.py)
     the `adapter:` line can be omitted: the engine block name finds it.
  3. Requirements: if it needs a package no core extra installs, ship it in
     the docs (or in your own package with an entry point in `lwtts.engines`).

The four kinds:

    in_process   imported in the server process (simple; shares GPU memory)
    one_shot     a subprocess per request in its own venv (isolates packages)
    resident     an HTTP worker subprocess kept alive (heavy, lazy load)
    remote       an HTTP service on another machine (see engines/remote.py)
"""
from __future__ import annotations

from typing import Any

from ..device import Backend
from ..engines.base import BaseAdapter, Capabilities, Kind, SynthResult, Voice


class MyEngineAdapter(BaseAdapter):
    kind = Kind.IN_PROCESS

    # Be honest here: the registry uses `backends` to build the fallback chain
    # and /v1/models shows this to callers.
    capabilities = Capabilities(
        languages=frozenset({"it"}),
        voices=True,
        sample_rate=24000,
        max_chunk=300,
        backends=frozenset({Backend.CUDA, Backend.CPU}),
    )
    idle_timeout_s = 300          # seconds idle before unload; 0 = never

    def available(self) -> bool:
        """Cheap probe: is the engine installed? Never load a model here."""
        try:
            import my_engine_package  # noqa: F401
        except ImportError:
            return False
        return True

    def load(self, backend: Backend) -> None:
        """Load on the backend the registry chose; raise if it cannot."""
        import my_engine_package

        model_dir = self.settings["model_dir"]
        if self.cfg is not None:
            model_dir = str(self.cfg.resolve(model_dir))
        self._model = my_engine_package.load(model_dir, device=str(backend))
        super().load(backend)     # sets self.backend and self.loaded

    def unload(self) -> None:
        self._model = None
        super().unload()

    def synthesize(self, text: str, voice: str | None = None, **params: Any) -> SynthResult:
        """text -> 16-bit little-endian mono PCM at a known sample rate."""
        wav = self._model.synthesize(text, voice=voice or self.settings.get("voice"))
        return SynthResult(pcm=wav, sample_rate=int(self.capabilities.sample_rate))

    def list_voices(self) -> list[Voice]:
        return [Voice(name="default", kind="catalogo")]
