"""Configuration: one YAML file (config.yaml) plus environment overrides.

Everything that changes between machines lives here: server address, device
preference, engines, voices, queue and the optional ASR self-check. Absolute
paths are never assumed; relative paths resolve against the config file folder.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

import yaml

DEVICES = ("auto", "cuda", "rocm", "vulkan", "cpu")
STT_DEVICES = ("auto", "cuda", "cpu")
DEFAULT_CONFIG = "config.yaml"

TOP_LEVEL = (
    "server", "device", "language", "stt", "gpu", "voices", "profiles",
    "queue", "prewarm", "asr_check", "engines",
)


class ConfigError(ValueError):
    """The configuration file is invalid."""


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8123
    auth_token: str | None = None


@dataclass
class SttConfig:
    enabled: bool = False
    model_dir: str | None = None
    model_id: str = "whisper-large-v3-turbo"
    device: str = "auto"
    compute: str = "auto"
    language: str = "it"
    max_upload_mb: int = 25
    idle_timeout_s: int = 300


@dataclass
class GpuConfig:
    exclusive: bool = False
    min_free_vram_mb: int = 0
    busy_url: str | None = None
    busy_wait_s: int = 0


@dataclass
class VoicesConfig:
    dir: str = "./voices"
    phonon_dir: str = "./voices-phonon"


@dataclass
class ProfilesConfig:
    path: str = "./profiles.json"


@dataclass
class QueueConfig:
    ttl_s: int = 1800
    max_active: int = 2
    chunk_max: int = 750


@dataclass
class PrewarmConfig:
    engine: str | None = None


@dataclass
class AsrCheckConfig:
    enabled: bool = False
    threshold: float = 0.20
    max_attempts: int = 3
    language: str = "it"


@dataclass
class Config:
    server: ServerConfig = field(default_factory=ServerConfig)
    device: str = "auto"
    language: str = "it"
    stt: SttConfig = field(default_factory=SttConfig)
    gpu: GpuConfig = field(default_factory=GpuConfig)
    voices: VoicesConfig = field(default_factory=VoicesConfig)
    profiles: ProfilesConfig = field(default_factory=ProfilesConfig)
    queue: QueueConfig = field(default_factory=QueueConfig)
    prewarm: PrewarmConfig = field(default_factory=PrewarmConfig)
    asr_check: AsrCheckConfig = field(default_factory=AsrCheckConfig)
    engines: dict[str, dict[str, Any]] = field(default_factory=dict)
    base_dir: Path = field(default_factory=Path.cwd, repr=False)

    def resolve(self, value: str | os.PathLike[str]) -> Path:
        """A config path, resolved against the config file's folder."""
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self.base_dir / p)

    def enabled_engines(self) -> list[str]:
        """Engine names switched on (a block without `enabled` counts as on)."""
        return [name for name, e in self.engines.items() if e.get("enabled", True)]


def _section(raw: Mapping[str, Any], key: str, cls: type) -> Any:
    data = raw.get(key)
    if data is None:
        return cls()
    if not isinstance(data, Mapping):
        raise ConfigError(f"'{key}' must be a mapping")
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"unknown key(s) in '{key}': {', '.join(sorted(unknown))}")
    obj = cls()
    for k, v in data.items():
        setattr(obj, k, v)
    return obj


def _validate(cfg: Config) -> None:
    if not isinstance(cfg.language, str) or not cfg.language:
        raise ConfigError("language must be a non-empty string")
    if cfg.device not in DEVICES:
        raise ConfigError(f"device must be one of {', '.join(DEVICES)}; got {cfg.device!r}")
    s = cfg.server
    if not isinstance(s.host, str) or not s.host:
        raise ConfigError("server.host must be a non-empty string")
    if not isinstance(s.port, int) or isinstance(s.port, bool) or not 0 < s.port < 65536:
        raise ConfigError(f"server.port must be 1..65535; got {s.port!r}")
    if cfg.stt.device not in STT_DEVICES:
        raise ConfigError(f"stt.device must be one of {', '.join(STT_DEVICES)}; got {cfg.stt.device!r}")
    if not 0.0 <= float(cfg.asr_check.threshold) <= 1.0:
        raise ConfigError("asr_check.threshold must be between 0 and 1")
    if int(cfg.asr_check.max_attempts) < 1:
        raise ConfigError("asr_check.max_attempts must be >= 1")
    if cfg.asr_check.enabled and not cfg.stt.enabled:
        raise ConfigError("asr_check.enabled needs stt.enabled: true (the check transcribes the audio)")
    if int(cfg.stt.idle_timeout_s) < 0:
        raise ConfigError("stt.idle_timeout_s must be >= 0")
    if int(cfg.gpu.min_free_vram_mb) < 0:
        raise ConfigError("gpu.min_free_vram_mb must be >= 0")
    if int(cfg.gpu.busy_wait_s) < 0:
        raise ConfigError("gpu.busy_wait_s must be >= 0")
    if int(cfg.queue.ttl_s) < 0:
        raise ConfigError("queue.ttl_s must be >= 0")
    if int(cfg.queue.max_active) < 1:
        raise ConfigError("queue.max_active must be >= 1")
    if int(cfg.queue.chunk_max) < 1:
        raise ConfigError("queue.chunk_max must be >= 1")
    for name, eng in cfg.engines.items():
        if not isinstance(eng, dict):
            raise ConfigError(f"engines.{name} must be a mapping")
        dev = eng.get("device")
        if dev is not None and dev not in DEVICES:
            raise ConfigError(f"engines.{name}.device must be one of {', '.join(DEVICES)}; got {dev!r}")


def _apply_env(cfg: Config, env: Mapping[str, str]) -> None:
    if env.get("LWTT_HOST"):
        cfg.server.host = env["LWTT_HOST"]
    if env.get("LWTT_PORT"):
        try:
            cfg.server.port = int(env["LWTT_PORT"])
        except ValueError as e:
            raise ConfigError(f"LWTT_PORT must be an integer; got {env['LWTT_PORT']!r}") from e
    if env.get("LWTT_AUTH_TOKEN"):
        cfg.server.auth_token = env["LWTT_AUTH_TOKEN"]
    if env.get("LWTT_DEVICE"):
        cfg.device = env["LWTT_DEVICE"].strip().lower()
    for name in cfg.engines:
        key = "LWTT_ENGINE_" + re.sub(r"\W", "_", name).upper() + "_DEVICE"
        if env.get(key):
            cfg.engines[name]["device"] = env[key].strip().lower()


def load_config(
    path: str | os.PathLike[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Config:
    """Load the config file (missing file = defaults) and apply env overrides."""
    env = os.environ if env is None else env
    cfg_path = Path(path or env.get("LWTT_CONFIG") or DEFAULT_CONFIG)
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if loaded is not None and not isinstance(loaded, dict):
            raise ConfigError(f"{cfg_path}: top level must be a mapping")
        raw = loaded or {}

    unknown = set(raw) - set(TOP_LEVEL)
    if unknown:
        raise ConfigError(f"{cfg_path}: unknown top-level key(s): {', '.join(sorted(unknown))}")

    cfg = Config(base_dir=cfg_path.resolve().parent if cfg_path.exists() else Path.cwd())
    cfg.server = _section(raw, "server", ServerConfig)
    if "device" in raw:
        cfg.device = str(raw["device"]).strip().lower()
    if "language" in raw:
        cfg.language = str(raw["language"]).strip().lower()
    cfg.stt = _section(raw, "stt", SttConfig)
    cfg.gpu = _section(raw, "gpu", GpuConfig)
    cfg.voices = _section(raw, "voices", VoicesConfig)
    cfg.profiles = _section(raw, "profiles", ProfilesConfig)
    cfg.queue = _section(raw, "queue", QueueConfig)
    cfg.prewarm = _section(raw, "prewarm", PrewarmConfig)
    cfg.asr_check = _section(raw, "asr_check", AsrCheckConfig)

    engines = raw.get("engines") or {}
    if not isinstance(engines, Mapping):
        raise ConfigError("'engines' must be a mapping of engine name to settings")
    for name, eng in engines.items():
        if not isinstance(eng, Mapping):
            raise ConfigError(f"engines.{name} must be a mapping")
        cfg.engines[str(name)] = dict(eng)

    _apply_env(cfg, env)
    _validate(cfg)
    return cfg
