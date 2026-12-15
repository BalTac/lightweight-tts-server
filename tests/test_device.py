"""Device layer: detection order and fallback candidates."""
from __future__ import annotations

import pytest

from lwtts import device
from lwtts.device import Backend, UnsupportedBackend, candidates, resolve

ALL = [Backend.CUDA, Backend.ROCM, Backend.VULKAN, Backend.CPU]


def test_auto_picks_the_best_available_in_order():
    assert candidates("auto", ALL, available=[Backend.CPU, Backend.CUDA]) == [
        Backend.CUDA, Backend.CPU,
    ]


def test_auto_without_gpu_is_cpu_only():
    assert candidates("auto", ALL, available=[Backend.CPU]) == [Backend.CPU]


def test_explicit_backend_first_then_fallbacks():
    assert candidates("cuda", ALL, available=[Backend.CPU, Backend.VULKAN, Backend.CUDA]) == [
        Backend.CUDA, Backend.VULKAN, Backend.CPU,
    ]
    # asked for cuda on a cpu-only machine: try, fail, fall back to cpu
    assert candidates("cuda", ALL, available=[Backend.CPU]) == [Backend.CUDA, Backend.CPU]


def test_engine_capabilities_limit_the_chain():
    sup = {Backend.CUDA, Backend.CPU}
    assert candidates("auto", sup, available=[Backend.VULKAN, Backend.CUDA, Backend.CPU]) == [
        Backend.CUDA, Backend.CPU,
    ]
    with pytest.raises(UnsupportedBackend):
        candidates("rocm", sup, available=[Backend.ROCM, Backend.CPU])
    with pytest.raises(UnsupportedBackend):
        candidates("auto", {Backend.CUDA}, available=[Backend.CPU])


def test_unknown_backend_is_rejected():
    with pytest.raises(UnsupportedBackend):
        candidates("quantum", ALL, available=[Backend.CPU])


def test_resolve_and_detect_always_end_with_cpu():
    assert resolve("auto", ALL, available=[Backend.CPU]) == Backend.CPU
    assert device.detect(refresh=True)[-1] == Backend.CPU
