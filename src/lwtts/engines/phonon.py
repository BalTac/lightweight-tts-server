"""Phonon (Gradium, `ptts` Rust runtime) — in-process, CPU-only, no VRAM.

The `40m-it` checkpoint is gated on Hugging Face: the token comes from the env
var named by `token_env` (default HF_TOKEN) or from `token_file`. Cloned voices
are `.safetensors` files in `voices_dir` (default ./voices-phonon); the model's
own catalogue voices come with the package.

The Rust engine is not thread-safe: `synthesize()` is serialised by a lock.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from ..device import Backend
from ..engines.base import BaseAdapter, Capabilities, Kind, SynthResult, Voice

log = logging.getLogger("lwtts.phonon")


class PhononAdapter(BaseAdapter):
    kind = Kind.IN_PROCESS
    capabilities = Capabilities(
        languages=frozenset({"it"}),
        voices=True,
        sample_rate=24000,
        max_chunk=300,
        backends=frozenset({Backend.CPU}),
    )
    idle_timeout_s = 0          # ~200 MB of RAM, no VRAM: keeping it loaded costs nothing

    def __init__(self, name: str, settings: dict[str, Any], cfg: Any = None) -> None:
        super().__init__(name, settings, cfg)
        self._tts: Any = None
        self._synth_lock = threading.Lock()
        self._cloned: list[str] = []

    def _voices_dir(self) -> Path:
        if self.settings.get("voices_dir"):
            raw = str(self.settings["voices_dir"])
            return self.cfg.resolve(raw) if self.cfg is not None else Path(raw)
        if self.cfg is not None:
            return self.cfg.resolve(self.cfg.voices.phonon_dir)
        return Path("./voices-phonon")

    def available(self) -> bool:
        try:
            import ptts  # noqa: F401
        except ImportError:
            return False
        return True

    def _ensure_token(self) -> None:
        name = str(self.settings.get("token_env", "HF_TOKEN"))
        if os.environ.get(name):
            return
        token_file = self.settings.get("token_file")
        if not token_file:
            return
        path = self.cfg.resolve(token_file) if self.cfg is not None else Path(token_file)
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith(f"{name}="):
                    os.environ[name] = line.split("=", 1)[1].strip().strip('"').strip("'")
                    return
            log.warning("phonon: %s not found in %s", name, path)
        except OSError as e:
            log.warning("phonon: token file unreadable (%s)", e)

    def load(self, backend: Backend) -> None:
        import ptts

        self._ensure_token()
        model = str(self.settings.get("model", "hf://gradium/phonon-40m-it"))
        lang = str(self.settings.get("lang", "it"))
        quant = str(self.settings.get("quant", "f32"))
        tts = ptts.TTS(model, lang=lang, quant=quant)
        d = self._voices_dir()
        cloned: list[str] = []
        if d.is_dir():
            for f in sorted(d.glob("*.safetensors")):
                try:
                    tts.add_voice(f.stem, str(f))
                    cloned.append(f.stem)
                except Exception as e:  # noqa: BLE001 - one broken voice must not stop the others
                    log.warning("phonon: voice %s skipped (%s)", f.stem, e)
        self._tts = tts
        self._cloned = cloned
        super().load(backend)
        log.info("phonon loaded: model=%s quant=%s cloned=%s", model, quant, cloned)

    def unload(self) -> None:
        self._tts = None
        self._cloned = []
        super().unload()

    def _resolve_voice(self, voice: str | None) -> str | None:
        names = set(getattr(self._tts, "voices", []) or [])
        default = str(self.settings.get("default_voice", "gaia"))
        if voice:
            if voice in names:
                return voice
            p = Path(str(voice))
            # profiles often name a voice as <dir>/ref.wav (the XTTS convention)
            if p.suffix.lower() in (".wav", ".safetensors", ".mp3", ".ogg") and p.parent.name in names:
                return p.parent.name
        if default in names:
            return default
        return next(iter(names)) if names else None

    def synthesize(self, text: str, voice: str | None = None, **params: Any) -> SynthResult:
        if self._tts is None:
            raise RuntimeError("phonon not loaded")
        import numpy as np

        v = self._resolve_voice(voice)
        with self._synth_lock:                      # the Rust engine is serialised
            audio = np.asarray(self._tts.synth(text, voice=v), dtype=np.float32)
        audio = np.clip(audio, -1.0, 1.0)
        sr = int(getattr(self._tts, "sample_rate", 24000))
        return SynthResult(pcm=(audio * 32767).astype("<i2").tobytes(), sample_rate=sr)

    def list_voices(self) -> list[Voice]:
        catalog: list[str] = []
        try:
            import ptts

            catalog = sorted({
                str(v.get("name"))
                for v in ptts.catalog_voices()
                if str(v.get("language", "")).lower().startswith(str(self.settings.get("lang", "it")))
            })
        except Exception as e:  # noqa: BLE001 - listing voices must never fail the endpoint
            log.warning("phonon: catalogue unreadable (%s)", e)
        d = self._voices_dir()
        cloned = sorted(p.stem for p in d.glob("*.safetensors")) if d.is_dir() else []
        return [Voice(name=n, kind="clonata", display=n.replace("-", " ").title()) for n in cloned] + [
            Voice(name=n, kind="catalogo", display=n) for n in catalog
        ]
