"""Remote / cloud engine — kind: remote.

An engine that lives on another machine (LAN, tailnet) or behind a hosted API,
speaking the OpenAI-compatible /v1/audio/speech protocol. The server proxies to
it like any other engine: same routes, same queue, same /v1/models reporting.
See examples/remote-worker/ for a distributed-inference setup.

Config block (engines.<name>):
    kind: remote
    base_url: http://192.168.1.50:8008
    model: omnivoice                # remote model name (default: the engine name)
    voice: riccardo-ricobello       # default voice (optional)
    auth_env: VOICE_API_KEY         # env var holding the bearer token (optional)
    languages: [it, en]             # capability override (optional)
    voices_available: [v1, v2]      # optional static voice list
    probe_timeout_s: 2
    timeout_s: 600

`available()` probes /health then /v1/models with a short timeout; nothing is
loaded locally and no local backend is involved.
"""
from __future__ import annotations

import io
import json
import logging
import os
import urllib.error
import urllib.request
import wave
from typing import Any

from ..device import Backend
from ..engines.base import BaseAdapter, Capabilities, Kind, SynthResult, Voice

log = logging.getLogger("lwtts.remote")


class RemoteAdapter(BaseAdapter):
    kind = Kind.REMOTE
    idle_timeout_s = 0

    def __init__(self, name: str, settings: dict[str, Any], cfg: Any = None) -> None:
        super().__init__(name, settings, cfg)
        self.capabilities = Capabilities(
            languages=frozenset(settings.get("languages", ["it"])),
            voices=bool(settings.get("voices", True)),
            sample_rate=int(settings.get("sample_rate", 24000)),
            max_chunk=int(settings.get("chunk_max", 300)),
            # no local device is involved; CPU is just the neutral value
            backends=frozenset({Backend.CPU}),
        )
        self.base_url = str(settings.get("base_url") or "").rstrip("/")
        self.model = str(settings.get("model") or name)

    def _headers(self) -> dict[str, str]:
        headers = {"content-type": "application/json"}
        env_name = self.settings.get("auth_env")
        token = (os.environ.get(str(env_name)) if env_name else None) or self.settings.get("auth_token")
        if token:
            headers["authorization"] = f"Bearer {token}"
        return headers

    def available(self) -> bool:
        if not self.base_url:
            return False
        timeout = float(self.settings.get("probe_timeout_s", 2))
        for path in ("/health", "/v1/models"):
            try:
                req = urllib.request.Request(f"{self.base_url}{path}", headers=self._headers())
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    if r.status == 200:
                        return True
            except Exception:  # noqa: BLE001 - not reachable on this probe
                continue
        return False

    def load(self, backend: Backend) -> None:
        if not self.base_url:
            raise RuntimeError("remote engine without base_url")
        if not self.available():
            raise RuntimeError(f"remote engine {self.base_url} not reachable")
        self.loaded = True
        self.backend = None        # no local device: reported as null

    def unload(self) -> None:
        self.loaded = False
        self.backend = None

    def synthesize(self, text: str, voice: str | None = None, **params: Any) -> SynthResult:
        lang = str(params.get("language") or (self.cfg.language if self.cfg is not None else "it"))
        body: dict[str, Any] = {
            "model": self.model,
            "input": text,
            "response_format": "wav",
            "language": lang,
        }
        chosen_voice = voice or self.settings.get("voice")
        if chosen_voice:
            body["voice"] = chosen_voice
        extra = params.get("params") if isinstance(params.get("params"), dict) else params
        for key in ("temperature", "speed", "top_k", "top_p", "repetition_penalty"):
            if isinstance(extra, dict) and extra.get(key) is not None:
                body[key] = extra[key]
        req = urllib.request.Request(
            f"{self.base_url}/v1/audio/speech",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
        )
        try:
            with urllib.request.urlopen(req, timeout=float(self.settings.get("timeout_s", 600))) as r:
                data = r.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"remote {self.name} HTTP {e.code}: {detail}") from None
        with wave.open(io.BytesIO(data)) as w:
            return SynthResult(pcm=w.readframes(w.getnframes()), sample_rate=int(w.getframerate()))

    def list_voices(self) -> list[Voice]:
        stat = self.settings.get("voices_available")
        if isinstance(stat, list):
            return [Voice(name=str(v), kind="remote") for v in stat]
        try:
            req = urllib.request.Request(
                f"{self.base_url}/v1/audio/voices?model={self.model}", headers=self._headers()
            )
            with urllib.request.urlopen(req, timeout=float(self.settings.get("probe_timeout_s", 2))) as r:
                data = json.loads(r.read().decode("utf-8"))
            voices = data.get("voices") or []
            return [
                Voice(name=str(v.get("name")), kind=str(v.get("kind", "remote")), display=v.get("display"))
                for v in voices if isinstance(v, dict) and v.get("name")
            ]
        except Exception:  # noqa: BLE001 - voice listing is best effort
            return []

