"""XTTS-v2 (coqui-tts) as a resident HTTP worker — kind: resident.

`load()` starts `xtts_worker.py` inside the engine's own venv (coqui-tts and
torch live there, not in the core environment), waits for /health, then every
synthesis is a POST to the worker. `unload()` stops the process; the worker
also unloads the model by itself after `idle_unload_s` seconds without requests.

Config block (engines.<name>):
    kind: resident
    venv: ./engines/xtts            # Scripts/python.exe (win) or bin/python
    port: 8124
    chunk_max: 300
    pron_map: ./pron-map.json       # optional JSON {word: pronunciation}
    model: tts_models/multilingual/multi-dataset/xtts_v2
    idle_unload_s: 300
    start_timeout_s: 60
    worker_script: <default: bundled xtts_worker.py>
"""
from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

from ..device import Backend
from ..engines.base import BaseAdapter, Capabilities, Kind, SynthResult, Voice
from . import xtts_text

log = logging.getLogger("lwtts.xtts")

XTTS_LANGUAGES = frozenset({
    "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar",
    "zh", "hu", "ko", "ja", "hi",
})


class XttsAdapter(BaseAdapter):
    kind = Kind.RESIDENT
    capabilities = Capabilities(
        languages=XTTS_LANGUAGES,
        voices=True,
        sample_rate=24000,
        max_chunk=300,
        backends=frozenset({Backend.CUDA, Backend.CPU}),
    )
    idle_timeout_s = 0            # the worker unloads itself (idle_unload_s)

    def __init__(self, name: str, settings: dict[str, Any], cfg: Any = None) -> None:
        super().__init__(name, settings, cfg)
        self._proc: subprocess.Popen | None = None
        self._port = int(settings.get("port", 8124))
        self._base = f"http://127.0.0.1:{self._port}"
        self._expand: dict[str, str] | None = None

    # ── paths ────────────────────────────────────────────────────────

    def _resolve(self, value: str | os.PathLike[str]) -> Path:
        p = Path(value)
        return self.cfg.resolve(p) if self.cfg is not None else p

    def _venv_python(self) -> Path:
        venv = self._resolve(self.settings.get("venv", "./engines/xtts"))
        return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    def _worker_script(self) -> Path:
        if self.settings.get("worker_script"):
            return self._resolve(self.settings["worker_script"])
        return Path(__file__).with_name("xtts_worker.py")

    def _voices_dir(self) -> Path:
        if self.settings.get("voices_dir"):
            return self._resolve(self.settings["voices_dir"])
        return self._resolve(self.cfg.voices.dir if self.cfg is not None else "./voices")

    def _expand_table(self) -> dict[str, str]:
        if self._expand is None:
            pron = self.settings.get("pron_map", "./pron-map.json")
            path = self._resolve(pron) if pron else None
            self._expand = xtts_text.load_expand(path)
        return self._expand

    # ── lifecycle ────────────────────────────────────────────────────

    def available(self) -> bool:
        return self._venv_python().is_file() and self._worker_script().is_file()

    def load(self, backend: Backend) -> None:
        py = self._venv_python()
        if not py.is_file():
            raise RuntimeError(f"venv python not found: {py}")
        env = dict(os.environ)
        env["LWTT_BACKEND"] = str(backend)
        env["LWTT_IDLE_UNLOAD"] = str(self.settings.get("idle_unload_s", 300))
        env["LWTT_XTTS_MODEL"] = str(
            self.settings.get("model", "tts_models/multilingual/multi-dataset/xtts_v2")
        )
        cmd = [str(py), str(self._worker_script()), "--port", str(self._port)]
        log.info("%s: starting worker %s on :%s (%s)", self.name, py.name, self._port, backend)
        self._proc = subprocess.Popen(cmd, env=env)
        timeout = float(self.settings.get("start_timeout_s", 60))
        self._wait_ready(timeout)
        super().load(backend)

    def _wait_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"worker exited with code {self._proc.returncode}")
            try:
                with urllib.request.urlopen(f"{self._base}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception as e:  # noqa: BLE001 - not up yet
                last_err = e
            time.sleep(0.3)
        raise RuntimeError(f"worker not ready after {timeout}s on {self._base}: {last_err}")

    def unload(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        super().unload()

    # ── synthesis ────────────────────────────────────────────────────

    def _resolve_voice(self, voice: str | None) -> Path | None:
        if voice:
            p = Path(str(voice))
            if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".ogg", ".flac"):
                return p
            vdir = self._voices_dir()
            for cand in (vdir / str(voice) / "ref.wav", vdir / f"{voice}.wav"):
                if cand.is_file():
                    return cand
        ref = self.settings.get("ref")
        return self._resolve(ref) if ref else None

    def _worker_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _post_speech(self, body: dict[str, Any]) -> SynthResult:
        req = urllib.request.Request(
            f"{self._base}/speech", data=json.dumps(body).encode("utf-8"),
            headers={"content-type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=float(self.settings.get("timeout_s", 600))) as r:
                wav = r.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"xtts worker HTTP {e.code}: {detail}") from None
        with wave.open(io.BytesIO(wav)) as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2:
                raise RuntimeError(
                    f"xtts worker returned unsupported WAV format ({w.getnchannels()}ch, {w.getsampwidth() * 8}-bit)"
                )
            sr = w.getframerate()
            pcm = w.readframes(w.getnframes())
        return SynthResult(pcm=pcm, sample_rate=int(sr))

    def _synth_with_restart(self, body: dict[str, Any]) -> SynthResult:
        try:
            return self._post_speech(body)
        except urllib.error.URLError as e:
            prev = self.backend or Backend.CPU
            log.warning("%s: worker unreachable (%s); restarting on %s", self.name, e, prev)
            self.unload()
            self.load(prev)
            return self._post_speech(body)

    def synthesize(self, text: str, voice: str | None = None, **params: Any) -> SynthResult:
        if not self._worker_alive():
            if self.loaded:
                prev = self.backend or Backend.CPU
                log.warning("%s: worker exited unexpectedly; restarting on %s", self.name, prev)
                self.unload()
                self.load(prev)
            else:
                raise RuntimeError("xtts worker is not running")
        lang = str(params.get("language") or (self.cfg.language if self.cfg is not None else "it"))
        ref = self._resolve_voice(voice)
        if ref is None:
            raise ValueError(f"voice {voice!r} not found: give a reference wav or a name in {self._voices_dir()}")
        cleaned = xtts_text.clean(text, lang=lang, expand=self._expand_table())
        body: dict[str, Any] = {
            "text": cleaned,
            "lang": lang, "ref": str(ref),
        }
        for key in ("temperature", "speed", "repetition_penalty", "top_k", "top_p"):
            if key in params and params[key] is not None:
                body[key] = params[key]

        guard = bool(self.settings.get("duration_guard", True))
        min_chars = int(self.settings.get("guard_min_chars", 20))
        if not guard or len(cleaned) < min_chars:
            return self._synth_with_restart(body)

        chars_per_sec = float(self.settings.get("guard_chars_per_sec", 13.0))
        max_ratio = float(self.settings.get("guard_max_ratio", 1.45))
        attempts = max(1, int(self.settings.get("guard_attempts", 3)))
        expected = len(cleaned) / max(1.0, chars_per_sec)
        limit = max_ratio * expected
        best: tuple[float, SynthResult] | None = None
        for attempt in range(attempts):
            res = self._synth_with_restart(body)
            audio_s = (len(res.pcm) / 2 / res.sample_rate) if res.sample_rate > 0 else 0.0
            if best is None or audio_s < best[0]:
                best = (audio_s, res)
            if audio_s <= limit:
                if attempt > 0:
                    log.info("%s: repetition guard recovered on attempt %d (%.1fs <= %.1fs)",
                             self.name, attempt + 1, audio_s, limit)
                return res
            log.warning("%s: suspicious duration %.1fs > %.1fs (attempt %d/%d)",
                        self.name, audio_s, limit, attempt + 1, attempts)
        assert best is not None
        return best[1]

    def list_voices(self) -> list[Voice]:
        d = self._voices_dir()
        if not d.is_dir():
            return []
        names = sorted(p.name for p in d.iterdir() if p.is_dir() and (p / "ref.wav").is_file())
        return [Voice(name=n, kind="clonata", display=n.replace("-", " ").title()) for n in names]
