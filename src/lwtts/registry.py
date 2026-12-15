"""Engine registry: discovery, capability reporting, dispatch, lifecycle.

The registry owns every adapter switched on in the config. It resolves the
backend chain (cuda -> ... -> cpu), lazy-loads an engine on first use, walks
the chain when a load fails, unloads idle engines and answers the questions
`/health` and `/v1/models` ask.
"""
from __future__ import annotations

import gc
import importlib
import logging
import threading
import time
from importlib.metadata import entry_points
from typing import Any, Callable

from . import device
from .config import Config, ConfigError
from .device import Backend
from .engines import BUILTIN_ADAPTERS
from .engines.base import BaseAdapter, Kind, SynthResult

log = logging.getLogger("lwtts.registry")


class UnknownEngine(KeyError):
    """No adapter registered under this name."""


class NoBackend(RuntimeError):
    """The engine could not load on any backend of its chain."""


def _import_ref(ref: str) -> type[BaseAdapter]:
    """Resolve "module:Class" or an entry point name in group `lwtts.engines`."""
    if ":" in ref:
        module, _, attr = ref.partition(":")
        return getattr(importlib.import_module(module), attr)
    for ep in entry_points(group="lwtts.engines"):
        if ep.name == ref:
            return ep.load()
    raise ConfigError(
        f"adapter {ref!r} not found: use 'module:Class' or an entry point in group 'lwtts.engines'"
    )


def adapter_class(name: str, settings: dict[str, Any]) -> type[BaseAdapter]:
    """Pick the adapter class for an engine block."""
    cls: type[BaseAdapter] | None = None
    ref = settings.get("adapter")
    if ref:
        cls = _import_ref(str(ref))
    elif name in BUILTIN_ADAPTERS:
        cls = _import_ref(BUILTIN_ADAPTERS[name])
    else:
        kind = str(settings.get("kind", Kind.IN_PROCESS))
        if kind in (Kind.REMOTE, Kind.ONE_SHOT):
            cls = _import_ref(BUILTIN_ADAPTERS[kind])
    if cls is None:
        raise ConfigError(
            f"no adapter for engine {name!r}: add 'adapter: module:Class' or name a built-in"
        )
    declared = settings.get("kind")
    if declared and Kind(str(declared)) != cls.kind:
        raise ConfigError(
            f"engines.{name}.kind is {declared!r} but adapter {cls.__name__} is {cls.kind}"
        )
    return cls


class Registry:
    def __init__(self, cfg: Config, *, discover: bool = True) -> None:
        self.cfg = cfg
        self._adapters: dict[str, BaseAdapter] = {}
        self._last_used: dict[str, float] = {}
        self._engine_locks: dict[str, threading.RLock] = {}
        self._in_flight: dict[str, int] = {}
        self._on_gpu_alloc: Callable[[], None] | None = None
        self._lock = threading.RLock()
        if discover:
            self.discover()

    def set_gpu_alloc_hook(self, cb: Callable[[], None] | None) -> None:
        self._on_gpu_alloc = cb

    def _engine_lock(self, name: str) -> threading.RLock:
        with self._lock:
            lock = self._engine_locks.get(name)
            if lock is None:
                lock = threading.RLock()
                self._engine_locks[name] = lock
            return lock

    # ── discovery ────────────────────────────────────────────────────

    def discover(self) -> None:
        """Instantiate one adapter per enabled engine block."""
        for name in self.cfg.enabled_engines():
            settings = dict(self.cfg.engines[name])
            cls = adapter_class(name, settings)
            self.register(cls(name, settings, self.cfg))

    def register(self, adapter: BaseAdapter) -> None:
        self._adapters[adapter.name] = adapter

    def names(self) -> list[str]:
        return list(self._adapters)

    def get(self, name: str) -> BaseAdapter:
        try:
            return self._adapters[name]
        except KeyError:
            enabled = ", ".join(self.names()) or "none"
            raise UnknownEngine(f"unknown engine {name!r}; enabled engines: {enabled}") from None

    def capabilities(self, name: str) -> dict[str, Any]:
        return self.get(name).capabilities.as_dict()

    # ── backends and lifecycle ───────────────────────────────────────

    def chain(self, name: str) -> list[Backend]:
        """Ordered backends to try for this engine: asked-for first, CPU last."""
        adapter = self.get(name)
        requested = str(adapter.settings.get("device") or self.cfg.device)
        return device.candidates(requested, adapter.capabilities.backends)

    def unload_gpu(self, *, exclude: str | None = None) -> list[str]:
        """Unload loaded GPU engines (CUDA/ROCm), skipping active or excluded ones."""
        dropped: list[str] = []
        for name, adapter in list(self._adapters.items()):
            if name == exclude or not adapter.loaded:
                continue
            if adapter.backend not in (Backend.CUDA, Backend.ROCM):
                continue
            with self._lock:
                if self._in_flight.get(name, 0) > 0:
                    continue
            if self.unload(name):
                dropped.append(name)
        return dropped

    def ensure_loaded(self, name: str) -> BaseAdapter:
        """Lazy load; on a load failure walk the rest of the backend chain."""
        adapter = self.get(name)
        if adapter.loaded:
            self._last_used[name] = time.monotonic()
            return adapter
        with self._lock:
            if adapter.loaded:
                self._last_used[name] = time.monotonic()
                return adapter
            try:
                chain = self.chain(name)
            except device.UnsupportedBackend as e:
                raise NoBackend(f"{name}: {e}") from None
            errors: list[str] = []
            for backend in chain:
                if backend in (Backend.CUDA, Backend.ROCM):
                    if self.cfg.gpu.busy_url:
                        device.wait_for_external_gpu(
                            self.cfg.gpu.busy_url,
                            self.cfg.gpu.busy_wait_s,
                            on_busy=lambda: (
                                self.unload_gpu(exclude=name),
                                self._on_gpu_alloc() if self._on_gpu_alloc is not None else None,
                            ),
                        )
                    if self.cfg.gpu.exclusive:
                        self.unload_gpu(exclude=name)
                        if self._on_gpu_alloc is not None:
                            self._on_gpu_alloc()
                    min_vram = int(self.cfg.gpu.min_free_vram_mb)
                    if min_vram > 0:
                        free = device.vram_free_mb()
                        if free is not None and free < min_vram:
                            msg = f"insufficient free VRAM ({free} < {min_vram} MiB)"
                            errors.append(f"{backend}: {msg}")
                            log.warning("engine %s skipped %s (%s); trying next backend",
                                        name, backend, msg)
                            continue
                try:
                    adapter.load(backend)
                except Exception as e:  # noqa: BLE001 - any failure can fall back
                    errors.append(f"{backend}: {type(e).__name__}: {e}")
                    log.warning("engine %s failed on %s (%s); trying next backend",
                                name, backend, e)
                    try:
                        adapter.unload()
                    except Exception:  # noqa: BLE001 - best effort
                        pass
                    continue
                log.info("engine %s loaded on %s", name, backend)
                self._last_used[name] = time.monotonic()
                return adapter
            raise NoBackend(f"{name} could not load on any backend — " + " | ".join(errors))

    def synthesize(self, name: str, text: str, voice: str | None = None,
                   **params: Any) -> SynthResult:
        self.get(name)
        with self._engine_lock(name):
            with self._lock:
                self._in_flight[name] = self._in_flight.get(name, 0) + 1
            try:
                adapter = self.ensure_loaded(name)
                return adapter.synthesize(text, voice=voice, **params)
            finally:
                with self._lock:
                    cur = self._in_flight.get(name, 1) - 1
                    if cur <= 0:
                        self._in_flight.pop(name, None)
                    else:
                        self._in_flight[name] = cur
                self._last_used[name] = time.monotonic()

    def unload(self, name: str) -> bool:
        adapter = self._adapters.get(name)
        if adapter is None:
            return False
        with self._engine_lock(name):
            with self._lock:
                if not adapter.loaded:
                    return False
                was_gpu = adapter.backend in (Backend.CUDA, Backend.ROCM)
                adapter.unload()
                self._last_used.pop(name, None)
                if was_gpu:
                    gc.collect()
                log.info("engine %s unloaded", name)
                return True

    def unload_all(self) -> list[str]:
        return [n for n in list(self._adapters) if self.unload(n)]

    def unload_idle(self, now: float | None = None) -> list[str]:
        """Unload engines that have been idle longer than their idle_timeout_s."""
        now = time.monotonic() if now is None else now
        dropped: list[str] = []
        for name, adapter in list(self._adapters.items()):
            timeout = adapter.idle_timeout_s
            if not adapter.loaded or not timeout or timeout <= 0:
                continue
            with self._lock:
                if self._in_flight.get(name, 0) > 0:
                    continue
                last = self._last_used.get(name, 0.0)
            if now - last >= timeout:
                if self.unload(name):
                    dropped.append(name)
        return dropped

    def voices(self, name: str) -> list[dict[str, Any]]:
        return [
            {"name": v.name, "kind": v.kind, "display": v.display or v.name}
            for v in self.get(name).list_voices()
        ]

    # ── reporting for /health and /v1/models ────────────────────────

    def describe(self) -> dict[str, Any]:
        return {
            "device": self.cfg.device,
            "detected": [str(b) for b in device.detect()],
            "engines": {name: a.status() for name, a in self._adapters.items()},
        }

    def models(self) -> list[dict[str, Any]]:
        return [
            {
                "id": name,
                "object": "model",
                "owned_by": "lightweight-tts-server",
                "kind": str(a.kind),
                "capabilities": a.capabilities.as_dict(),
                "loaded": a.loaded,
                "backend": str(a.backend) if a.backend else None,
            }
            for name, a in self._adapters.items()
        ]
