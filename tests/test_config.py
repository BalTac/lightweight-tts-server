"""Config: the example file is valid, defaults are sane, env overrides win."""
from __future__ import annotations

from pathlib import Path

import pytest

from lwtts.config import ConfigError, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_without_file(tmp_path):
    cfg = load_config(tmp_path / "missing.yaml", env={})
    assert cfg.server.host == "127.0.0.1"
    assert cfg.server.port == 8123
    assert cfg.device == "auto"
    assert cfg.asr_check.enabled is False
    assert cfg.engines == {}
    assert cfg.base_dir == Path.cwd()


def test_example_config_loads():
    cfg = load_config(ROOT / "config.example.yaml", env={})
    assert cfg.server.port == 8123
    assert cfg.asr_check.enabled is False
    assert "kokoro" in cfg.engines
    assert cfg.engines["kokoro"]["kind"] == "in_process"
    assert cfg.enabled_engines() == []          # all the example blocks are off
    assert cfg.base_dir == ROOT


def test_relative_paths_resolve_against_config(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("voices:\n  dir: ./v\n", encoding="utf-8")
    cfg = load_config(cfg_path, env={})
    assert cfg.resolve(cfg.voices.dir) == tmp_path / "v"
    assert cfg.resolve(tmp_path / "abs") == tmp_path / "abs"


def test_env_overrides(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("engines:\n  xtts:\n    kind: resident\n", encoding="utf-8")
    cfg = load_config(cfg_path, env={
        "LWTT_HOST": "0.0.0.0",
        "LWTT_PORT": "9000",
        "LWTT_DEVICE": "cpu",
        "LWTT_ENGINE_XTTS_DEVICE": "cuda",
    })
    assert cfg.server.host == "0.0.0.0"
    assert cfg.server.port == 9000
    assert cfg.device == "cpu"
    assert cfg.engines["xtts"]["device"] == "cuda"


@pytest.mark.parametrize("text", [
    "device: tpu\n",
    "device: cuda\nserver:\n  port: 70000\n",
    "asr_check:\n  threshold: 2\n",
    "queue:\n  max_active: 0\n",
    "engines:\n  kokoro:\n    device: quantum\n",
    "unknown_section: 1\n",
    "server:\n  port: 1\n  port: 2\n  host: ''\n",
    "stt:\n  idle_timeout_s: -1\n",
    "gpu:\n  min_free_vram_mb: -1\n",
    "gpu:\n  busy_wait_s: -1\n",
    "queue:\n  ttl_s: -1\n",
])
def test_invalid_config_is_rejected(tmp_path, text):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(cfg_path, env={})
