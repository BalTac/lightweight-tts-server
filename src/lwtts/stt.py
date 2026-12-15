"""Optional speech-to-text (faster-whisper). Off unless `stt.enabled` is true.

Used by /v1/audio/transcriptions and by the optional ASR self-check
(asr_check.enabled, also off by default). Loading is lazy and follows the same
device fallback as the engines (cuda -> cpu).
"""
from __future__ import annotations

import gc
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

from . import device
from .config import Config

log = logging.getLogger("lwtts.stt")


class SttUnavailable(RuntimeError):
    """STT is disabled, not installed, or could not load."""


class Stt:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._model: Any = None
        self.backend: device.Backend | None = None
        self._lock = threading.RLock()
        self._in_flight = 0
        self._last_used: float = 0.0
        self._on_gpu_alloc: Callable[[], None] | None = None

    def set_gpu_alloc_hook(self, cb: Callable[[], None] | None) -> None:
        self._on_gpu_alloc = cb

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.stt.enabled)

    def model_id(self) -> str:
        return self.cfg.stt.model_id

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "model": self.model_id(),
            "loaded": self._model is not None,
            "backend": str(self.backend) if self.backend else None,
            "language": self.cfg.stt.language,
            "idle_timeout_s": self.cfg.stt.idle_timeout_s,
        }

    def _compute_for(self, backend: device.Backend) -> str:
        compute = str(self.cfg.stt.compute or "auto").lower()
        if compute != "auto":
            return compute
        return "int8_float16" if backend is device.Backend.CUDA else "int8"

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not self.enabled:
                raise SttUnavailable("STT disabled in config (stt.enabled: false)")
            try:
                from faster_whisper import WhisperModel  # noqa: PLC0415
            except ImportError as e:
                raise SttUnavailable("faster-whisper is not installed: pip install '.[stt]'") from e
            model_ref = self.cfg.stt.model_dir or self.cfg.stt.model_id
            model_path = str(self.cfg.resolve(model_ref)) if self.cfg.stt.model_dir else model_ref
            try:
                chain = device.candidates(
                    self.cfg.stt.device or "auto",
                    [device.Backend.CUDA, device.Backend.CPU],
                )
            except device.UnsupportedBackend as e:
                raise SttUnavailable(str(e)) from None
            errors: list[str] = []
            for backend in chain:
                if backend is device.Backend.CUDA:
                    if self.cfg.gpu.busy_url:
                        device.wait_for_external_gpu(
                            self.cfg.gpu.busy_url,
                            self.cfg.gpu.busy_wait_s,
                            on_busy=self._on_gpu_alloc,
                        )
                    if self.cfg.gpu.exclusive and self._on_gpu_alloc is not None:
                        self._on_gpu_alloc()
                    min_vram = int(self.cfg.gpu.min_free_vram_mb)
                    if min_vram > 0:
                        free = device.vram_free_mb()
                        if free is not None and free < min_vram:
                            msg = f"insufficient free VRAM ({free} < {min_vram} MiB)"
                            log.warning("stt skipped %s (%s); trying next backend", backend, msg)
                            errors.append(f"{backend}: {msg}")
                            continue
                compute = self._compute_for(backend)
                try:
                    self._model = WhisperModel(model_path, device=str(backend), compute_type=compute)
                    self.backend = backend
                    self._last_used = time.monotonic()
                    log.info("stt loaded on %s (%s)", backend, compute)
                    return
                except Exception as e:  # noqa: BLE001 - try the next backend
                    errors.append(f"{backend}: {type(e).__name__}: {e}")
                    log.warning("stt failed on %s (%s); trying next backend", backend, e)
            raise SttUnavailable("STT could not load — " + " | ".join(errors))

    def transcribe(self, path: str | Path, language: str | None = None,
                   prompt: str | None = None) -> dict[str, Any]:
        lang = (language or self.cfg.stt.language or self.cfg.language or "it").split("-")[0].lower()
        with self._lock:
            self._in_flight += 1
            try:
                self._load()
                segments, info = self._model.transcribe(
                    str(path), language=lang, beam_size=5, vad_filter=True,
                    initial_prompt=prompt or None,
                )
                segs = [{"start": s.start, "end": s.end, "text": s.text} for s in segments]
                return {
                    "text": "".join(s["text"] for s in segs).strip(),
                    "language": getattr(info, "language", lang),
                    "duration": getattr(info, "duration", None),
                    "segments": segs,
                }
            finally:
                self._in_flight -= 1
                self._last_used = time.monotonic()

    def unload_idle(self, now: float | None = None) -> bool:
        """Unload STT model when idle longer than stt.idle_timeout_s."""
        timeout = float(self.cfg.stt.idle_timeout_s)
        if self._model is None or timeout <= 0:
            return False
        cur = time.monotonic() if now is None else now
        with self._lock:
            if self._model is None or self._in_flight > 0:
                return False
            if cur - self._last_used >= timeout:
                return self.unload()
        return False

    def unload(self) -> bool:
        with self._lock:
            if self._model is None:
                return False
            self._model = None
            self.backend = None
            gc.collect()
            return True
