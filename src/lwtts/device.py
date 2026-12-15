"""Hardware backends: detection and ordered fallback.

One name for a backend everywhere (config, adapters, /health):

    CUDA > ROCM > VULKAN > CPU

`detect()` looks at what is actually there — ONNX Runtime providers and the
platform's own tools/files — without importing heavy libraries. `candidates()`
turns the config value into an ordered list an engine can walk: the first
entry is the one asked for (or the best pick for `auto`), the rest is the
fallback chain, CPU last.
"""
from __future__ import annotations

import ctypes.util
import os
import shutil
import subprocess
import sys
from enum import StrEnum
from pathlib import Path
from typing import Iterable, Sequence


class Backend(StrEnum):
    CUDA = "cuda"
    ROCM = "rocm"
    VULKAN = "vulkan"
    CPU = "cpu"


ORDER: tuple[Backend, ...] = (Backend.CUDA, Backend.ROCM, Backend.VULKAN, Backend.CPU)


class UnsupportedBackend(RuntimeError):
    """No usable backend for the requested device / engine combination."""


_detected: list[Backend] | None = None


def _cmd_ok(*cmd: str) -> bool:
    exe = shutil.which(cmd[0])
    if not exe:
        return False
    try:
        return subprocess.run([exe, *cmd[1:]], capture_output=True, timeout=5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _ort_providers() -> list[str]:
    try:
        import onnxruntime as ort  # noqa: PLC0415
        return list(ort.get_available_providers())
    except Exception:
        return []


def _cuda_available(providers: Sequence[str]) -> bool:
    if "CUDAExecutionProvider" in providers:
        return True
    if Path("/dev/nvidia0").exists():
        return True
    return _cmd_ok("nvidia-smi", "-L")


def _rocm_available(providers: Sequence[str]) -> bool:
    if "ROCMExecutionProvider" in providers or "MIGraphXExecutionProvider" in providers:
        return True
    if Path("/dev/kfd").exists():
        return True
    return _cmd_ok("rocm-smi")


def _vulkan_available() -> bool:
    if os.environ.get("VK_ICD_FILENAMES") or os.environ.get("VK_DRIVER_FILES"):
        return True
    if _cmd_ok("vulkaninfo", "--summary"):
        return True
    if sys.platform == "win32":
        root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        return (root / "System32" / "vulkan-1.dll").exists()
    return ctypes.util.find_library("vulkan") is not None


def detect(refresh: bool = False) -> list[Backend]:
    """Available backends in preference order; CPU is always present, last."""
    global _detected
    if _detected is not None and not refresh:
        return list(_detected)
    providers = _ort_providers()
    found: list[Backend] = []
    if _cuda_available(providers):
        found.append(Backend.CUDA)
    if _rocm_available(providers):
        found.append(Backend.ROCM)
    if _vulkan_available():
        found.append(Backend.VULKAN)
    found.append(Backend.CPU)
    _detected = found
    return list(found)


def candidates(
    requested: str,
    supported: Iterable[Backend] | None = None,
    available: Sequence[Backend] | None = None,
) -> list[Backend]:
    """Backends to try, in order, for one engine.

    requested  config value: auto | cuda | rocm | vulkan | cpu
    supported  what the engine can run on (default: every backend)
    available  what the machine has (default: detect())
    """
    sup = tuple(Backend(b) for b in supported) if supported is not None else ORDER
    avail = list(detect() if available is None else available)
    req = (requested or "auto").strip().lower()

    if req == "auto":
        chain = [b for b in ORDER if b in avail and b in sup]
        if not chain:
            raise UnsupportedBackend(
                "engine supports " + ", ".join(sup) + "; machine has " + ", ".join(avail)
            )
        return chain

    try:
        first = Backend(req)
    except ValueError as e:
        raise UnsupportedBackend(
            f"unknown backend {requested!r} (expected one of {', '.join(ORDER)}, auto)"
        ) from e
    if first not in sup:
        raise UnsupportedBackend(
            f"engine does not support {first}; supported: {', '.join(sup)}"
        )
    # Fallback walks down the preference order only: asking for cpu means cpu,
    # asking for cuda means cuda and then whatever is left below it.
    rest = [
        b for b in ORDER[ORDER.index(first) + 1:]
        if b in avail and b in sup
    ]
    return [first, *rest]


def resolve(
    requested: str,
    supported: Iterable[Backend] | None = None,
    available: Sequence[Backend] | None = None,
) -> Backend:
    """First backend to try for an engine (the registry walks candidates())."""
    return candidates(requested, supported, available)[0]
