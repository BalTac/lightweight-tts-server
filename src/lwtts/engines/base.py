"""The engine adapter contract.

An engine turns text into audio. The registry knows nothing about specific
engines: it only calls the methods below. Four kinds exist, and all of them
return the same thing (`SynthResult`):

    in_process   library imported in this process        (kokoro, phonon)
    one_shot     subprocess per request, own venv         (chatterbox, ...)
    resident     HTTP worker subprocess started on demand (xtts)
    remote       HTTP service on another machine          (cloud / LAN)

To add an engine: copy `adapters/_template.py`, implement `synthesize()` (and
whatever of `available/load/unload/list_voices` your engine needs), and register
it — see docs/adding-an-engine.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from ..device import Backend

if TYPE_CHECKING:
    from ..config import Config


class Kind(StrEnum):
    IN_PROCESS = "in_process"
    ONE_SHOT = "one_shot"
    RESIDENT = "resident"
    REMOTE = "remote"


@dataclass(frozen=True)
class Capabilities:
    """What an engine can do — reported by /health and /v1/models."""

    languages: frozenset[str] = frozenset({"it"})
    voices: bool = False                       # supports choosing a voice
    sample_rate: int = 24000
    max_chunk: int = 300                       # hard ceiling, characters per call
    formats: tuple[str, ...] = ("wav",)
    backends: frozenset[Backend] = frozenset({Backend.CPU})
    streaming: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "languages": sorted(self.languages),
            "voices": self.voices,
            "sample_rate": self.sample_rate,
            "max_chunk": self.max_chunk,
            "formats": list(self.formats),
            "backends": [str(b) for b in sorted(self.backends)],
            "streaming": self.streaming,
        }


@dataclass
class Voice:
    name: str
    kind: str = "catalogo"                     # "catalogo" | "clonata" | ...
    display: str | None = None


@dataclass
class SynthResult:
    pcm: bytes                                 # 16-bit little-endian mono PCM
    sample_rate: int


class BaseAdapter:
    """Default implementation of the contract; subclass it and override what differs."""

    kind: Kind = Kind.IN_PROCESS
    capabilities: Capabilities = Capabilities()
    idle_timeout_s: float = 300                # 0 = never unload on idle

    def __init__(
        self,
        name: str,
        settings: dict[str, Any],
        cfg: "Config | None" = None,
    ) -> None:
        self.name = name
        self.settings = settings
        self.cfg = cfg
        self.loaded = False
        self.backend: Backend | None = None

    # ── availability / lifecycle ────────────────────────────────────

    def available(self) -> bool:
        """Cheap probe: is the engine installed/runnable? Never loads a model."""
        return True

    def load(self, backend: Backend) -> None:
        """Bring the model into memory on `backend`; raise if it cannot."""
        self.backend = Backend(backend)
        self.loaded = True

    def unload(self) -> None:
        """Drop the model; the opposite of load(). Must be safe to call twice."""
        self.loaded = False
        self.backend = None

    # ── synthesis ───────────────────────────────────────────────────

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        **params: Any,
    ) -> SynthResult:
        """Turn text into 16-bit LE mono PCM. Raise on failure."""
        raise NotImplementedError

    def list_voices(self) -> list[Voice]:
        return []

    # ── reporting ───────────────────────────────────────────────────

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": str(self.kind),
            "loaded": self.loaded,
            "backend": str(self.backend) if self.backend else None,
            "available": self.available(),
            "capabilities": self.capabilities.as_dict(),
        }
