"""Kokoro-82M via kokoro-onnx — in-process, fast, CPU or GPU (ONNX Runtime).

Files: kokoro-v1.0.onnx and voices-v1.0.bin inside `model_dir` (default
./models/kokoro). The ONNX Runtime provider is chosen from the backend the
registry picks: CUDA -> CUDAExecutionProvider, ROCM -> ROCMExecutionProvider,
CPU -> CPUExecutionProvider. If the requested provider is not accepted, load()
raises and the registry falls back to the next backend.
"""
from __future__ import annotations

import gc
import logging
import os
import sys
import threading
import zipfile
from pathlib import Path
from typing import Any

from ..device import Backend
from ..engines.base import BaseAdapter, Capabilities, Kind, SynthResult, Voice

log = logging.getLogger("lwtts.kokoro")

_PROVIDER = {
    Backend.CUDA: "CUDAExecutionProvider",
    Backend.ROCM: "ROCMExecutionProvider",
    Backend.CPU: "CPUExecutionProvider",
}


def _preload_windows_cuda_dlls() -> list[str]:
    """Ensure NVIDIA CUDA wheel DLLs inside site-packages are visible on Windows."""
    if sys.platform != "win32":
        return []
    added: list[str] = []
    try:
        import onnxruntime as ort  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return []
    ort_file = getattr(ort, "__file__", None)
    if ort_file:
        sp = Path(ort_file).resolve().parent.parent
        dirs = [str(sp / "nvidia" / sub / "bin") for sub in ("cublas", "cudnn", "cuda_nvrtc")]
        existing = [d for d in dirs if Path(d).is_dir()]
        if existing:
            cur_path = os.environ.get("PATH", "")
            parts = cur_path.split(os.pathsep) if cur_path else []
            new_parts = [d for d in existing if d not in parts]
            if new_parts:
                os.environ["PATH"] = os.pathsep.join([*new_parts, *parts])
            add_dll = getattr(os, "add_dll_directory", None)
            for d in existing:
                if callable(add_dll):
                    try:
                        add_dll(d)
                    except OSError:
                        pass
                added.append(d)
    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        try:
            preload()
        except Exception:  # noqa: BLE001
            pass
    return added


class KokoroAdapter(BaseAdapter):
    kind = Kind.IN_PROCESS
    capabilities = Capabilities(
        languages=frozenset({"it", "en"}),
        voices=True,
        sample_rate=24000,
        max_chunk=300,
        backends=frozenset({Backend.CUDA, Backend.ROCM, Backend.CPU}),
    )
    idle_timeout_s = 300

    def __init__(self, name: str, settings: dict[str, Any], cfg: Any = None) -> None:
        super().__init__(name, settings, cfg)
        self._kokoro: Any = None
        self.providers: list[str] = []
        self._synth_lock = threading.Lock()

    def _dir(self) -> Path:
        raw = self.settings.get("model_dir", "./models/kokoro")
        return self.cfg.resolve(raw) if self.cfg is not None else Path(raw)

    def available(self) -> bool:
        try:
            import kokoro_onnx  # noqa: F401
        except ImportError:
            return False
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return False
        d = self._dir()
        return (d / "kokoro-v1.0.onnx").is_file() and (d / "voices-v1.0.bin").is_file()

    def load(self, backend: Backend) -> None:
        backend_enum = Backend(backend)
        provider = _PROVIDER[backend_enum]     # KeyError: backend has no ORT provider
        if backend_enum is Backend.CUDA:
            _preload_windows_cuda_dlls()
        from kokoro_onnx import Kokoro

        d = self._dir()
        prev = os.environ.get("ONNX_PROVIDER")
        os.environ["ONNX_PROVIDER"] = provider
        try:
            k = Kokoro(str(d / "kokoro-v1.0.onnx"), str(d / "voices-v1.0.bin"))
        finally:
            if prev is None:
                os.environ.pop("ONNX_PROVIDER", None)
            else:
                os.environ["ONNX_PROVIDER"] = prev
        used = [str(p) for p in k.sess.get_providers()]
        if provider not in used:
            raise RuntimeError(f"onnxruntime refused {provider} (providers: {used})")
        self._kokoro = k
        self.providers = used
        super().load(backend)
        log.info("kokoro loaded on %s (providers=%s)", backend, used)

    def unload(self) -> None:
        self._kokoro = None
        self.providers = []
        super().unload()
        gc.collect()

    def synthesize(self, text: str, voice: str | None = None, **params: Any) -> SynthResult:
        if self._kokoro is None:
            raise RuntimeError("kokoro not loaded")
        import numpy as np

        names = self._kokoro.get_voices()
        default = self.settings.get("voice", "if_sara")
        v = voice if voice and voice in names else (default if default in names else (names[0] if names else default))
        lang = str(params.get("language") or (self.cfg.language if self.cfg is not None else "it"))
        speed = float(params.get("speed", self.settings.get("speed", 1.0)))
        with self._synth_lock:
            samples, sr = self._kokoro.create(text, voice=v, speed=speed, lang=lang)
        audio = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
        return SynthResult(pcm=(audio * 32767).astype("<i2").tobytes(), sample_rate=int(sr))

    def list_voices(self) -> list[Voice]:
        """Read the voice names from the .bin zip without loading the ONNX graph."""
        try:
            with zipfile.ZipFile(self._dir() / "voices-v1.0.bin") as z:
                names = sorted(n[:-4] for n in z.namelist() if n.endswith(".npy"))
        except (OSError, zipfile.BadZipFile):
            return []
        return [
            Voice(name=n, kind="catalogo", display=(n[3:] if len(n) > 3 else n).replace("_", " ").title())
            for n in names
        ]
