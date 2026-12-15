"""HTTP surface — thin: no engine logic lives here.

Routes mirror the OpenAI audio API where it exists (/v1/audio/speech,
/v1/audio/transcriptions, /v1/models) and add the server's own conveniences
(/v1/audio/chunk, /v1/audio/queue*, /v1/audio/prewarm, /v1/audio/voices,
/v1/audio/profiles, /v1/audio/say). See docs/api.md.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from . import __version__, chunker, device
from .chunker import profile_from_settings
from .config import Config
from .queue import JobNotReady, JobQueue, QueueFull, UnknownJob, stitch, wav_bytes
from .registry import NoBackend, Registry, UnknownEngine
from .stt import Stt, SttUnavailable

log = logging.getLogger("lwtts.server")

MAX_CHUNK_MIN, MAX_CHUNK_MAX = 80, 8000


# ── helpers ─────────────────────────────────────────────────────────

_profiles_cache: dict[Path, tuple[float, dict[str, Any]]] = {}


def _profiles(cfg: Config) -> dict[str, Any]:
    path = cfg.resolve(cfg.profiles.path)
    try:
        mtime = path.stat().st_mtime
        cached = _profiles_cache.get(path)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        data = json.loads(path.read_text(encoding="utf-8"))
        parsed = data if isinstance(data, dict) else {}
        _profiles_cache[path] = (mtime, parsed)
        return parsed
    except (OSError, ValueError):
        _profiles_cache.pop(path, None)
        return {}


_CHOCO_FFMPEG_BIN = Path(r"C:\ProgramData\chocolatey\lib\ffmpeg\tools\ffmpeg\bin")


def _ffmpeg_real(path: str) -> str:
    """Resolve Chocolatey's ffmpeg shim to the real binary so timeouts kill the encoder."""
    if sys.platform != "win32":
        return path
    p = Path(path)
    try:
        if p.exists() and p.stat().st_size < 5_000_000:
            alt = _CHOCO_FFMPEG_BIN / p.name
            if alt.exists() and alt.stat().st_size > 5_000_000:
                return str(alt)
    except OSError:
        pass
    return path


def _resolve_profile(cfg: Config, name: str | None) -> tuple[str | None, dict[str, Any]]:
    data = _profiles(cfg)
    profiles = data.get("profiles") or {}
    chosen = name or data.get("default")
    prof = profiles.get(chosen) if chosen else None
    return (chosen if chosen else None), (dict(prof) if isinstance(prof, dict) else {})


def encode_audio(pcm: bytes, sample_rate: int, fmt: str) -> tuple[bytes, str]:
    """PCM (16-bit LE mono) -> bytes + media type. mp3/ogg need ffmpeg."""
    fmt = (fmt or "wav").lower()
    if fmt == "wav":
        return wav_bytes(pcm, sample_rate), "audio/wav"
    if fmt not in ("mp3", "opus", "ogg", "oga"):
        raise HTTPException(400, f"unsupported response_format {fmt!r} (wav, mp3, opus)")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise HTTPException(400, f"response_format {fmt!r} needs ffmpeg on PATH")
    ffmpeg = _ffmpeg_real(ffmpeg)
    opus = fmt in ("opus", "ogg", "oga")
    with tempfile.TemporaryDirectory(prefix="lwtts-") as td:
        src = Path(td) / "in.wav"
        src.write_bytes(wav_bytes(pcm, sample_rate))
        dst = Path(td) / ("out.ogg" if opus else "out.mp3")
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(src)]
        if opus:
            cmd += ["-codec:a", "libopus", "-b:a", "64k", "-vbr", "on", "-application", "audio"]
        else:
            cmd += ["-codec:a", "libmp3lame", "-b:a", "96k"]
        cmd += [str(dst)]
        try:
            subprocess.run(cmd, check=True, timeout=120)
        except (subprocess.SubprocessError, OSError) as e:
            raise HTTPException(500, f"ffmpeg failed: {e}") from e
        return dst.read_bytes(), ("audio/ogg" if opus else "audio/mpeg")


def _engine_or_400(registry: Registry, name: str | None) -> str:
    names = registry.names()
    if name:
        raw = str(name)
        if raw in names:
            return raw
        low = raw.lower()
        for candidate in names:
            if candidate.lower() == low:
                return candidate
        raise HTTPException(400, f"unknown engine {low!r}; enabled: {', '.join(names) or 'none'}")
    if not names:
        raise HTTPException(400, "no engine is enabled in the config")
    return names[0]


def _synthesize(registry: Registry, cfg: Config, engine: str, text: str, *,
                voice: str | None, language: str, params: dict[str, Any] | None = None,
                max_chunk: int | None = None) -> tuple[bytes, int]:
    """Normalise, chunk by the engine profile, synthesise each chunk, stitch."""
    adapter = registry.get(engine)
    profile = profile_from_settings(engine, adapter.settings)
    plan = chunker.plan(text, max_chunk=max_chunk, engine=engine, language=language, profile=profile)
    chunks = [c["text"] for c in plan["chunks"]]
    if not chunks:
        raise HTTPException(400, "empty input")
    blocks: list[bytes] = []
    sample_rate = 24000
    extra = dict(params or {})
    for chunk in chunks:
        result = registry.synthesize(engine, chunk, voice=voice, language=language, **extra)
        sample_rate = result.sample_rate
        blocks.append(result.pcm)
    return stitch(blocks, sample_rate), sample_rate


def create_app(cfg: Config, registry: Registry | None = None,
               queue: JobQueue | None = None,
               deliver: Callable[[Any], None] | None = None) -> FastAPI:
    """Build the FastAPI app for a config. `deliver` is the optional on_done hook."""
    reg = registry if registry is not None else Registry(cfg)
    jobs = queue if queue is not None else JobQueue(cfg, reg, on_done=deliver)
    stt = Stt(cfg)
    if hasattr(reg, "set_gpu_alloc_hook") and hasattr(stt, "unload"):
        reg.set_gpu_alloc_hook(stt.unload)
    if hasattr(stt, "set_gpu_alloc_hook") and hasattr(reg, "unload_gpu"):
        stt.set_gpu_alloc_hook(reg.unload_gpu)

    app = FastAPI(title="lightweight-tts-server", version=__version__)
    app.state.cfg = cfg
    app.state.registry = reg
    app.state.queue = jobs
    app.state.stt = stt

    def auth(request: Request) -> None:
        token = cfg.server.auth_token
        if not token or request.url.path == "/health":
            return
        if not hmac.compare_digest(request.headers.get("authorization", ""), f"Bearer {token}"):
            raise HTTPException(401, "missing or invalid bearer token")

    # ── health / models ─────────────────────────────────────────────

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, **reg.describe(),
                "stt": stt.status(), "queue": jobs.stats()}

    @app.get("/v1/models", dependencies=[Depends(auth)])
    def models() -> dict[str, Any]:
        data = reg.models()
        if stt.enabled:
            data.append({"id": stt.model_id(), "object": "model",
                         "owned_by": "lightweight-tts-server", "kind": "stt",
                         "capabilities": {"languages": [cfg.language]}, "loaded": stt.status()["loaded"]})
        return {"object": "list", "data": data}

    @app.post("/v1/models/unload", dependencies=[Depends(auth)])
    def unload_all() -> dict[str, Any]:
        return {"status": "unloaded", "engines": reg.unload_all(), "stt": stt.unload(),
                "vram_free_mb": device.vram_free_mb()}

    # ── voices / profiles ───────────────────────────────────────────

    @app.get("/v1/audio/voices", dependencies=[Depends(auth)])
    def voices(model: str | None = None) -> dict[str, Any]:
        engine = _engine_or_400(reg, model)
        return {"engine": engine, "voices": reg.voices(engine)}

    @app.get("/v1/audio/profiles", dependencies=[Depends(auth)])
    def profiles() -> dict[str, Any]:
        data = _profiles(cfg)
        return {"default": data.get("default"), "profiles": data.get("profiles") or {}}

    # ── chunk plan (no synthesis) ───────────────────────────────────

    @app.post("/v1/audio/chunk", dependencies=[Depends(auth)])
    def chunk_plan(body: dict[str, Any] | None = None) -> JSONResponse:
        payload = body or {}
        text = str(payload.get("input") or payload.get("text") or "").strip()
        if not text:
            raise HTTPException(400, "empty input")
        engine = payload.get("engine") or payload.get("model")
        settings: dict[str, Any] = {}
        if engine:
            adapter = reg._adapters.get(str(engine).lower())
            if adapter is not None:
                settings = adapter.settings
        raw_max = payload.get("max_chunk")
        if raw_max is None:
            max_chunk = None
        else:
            try:
                max_chunk = int(raw_max)
            except (TypeError, ValueError):
                max_chunk = 750
            max_chunk = max(MAX_CHUNK_MIN, min(max_chunk, MAX_CHUNK_MAX))
        target = payload.get("target_chars")
        try:
            target = int(target) if target is not None else None
        except (TypeError, ValueError):
            target = None
        lang = str(payload.get("language") or cfg.language).split("-")[0].lower()
        result = chunker.plan(text, max_chunk=max_chunk, engine=engine, target_chars=target,
                              language=lang, profile=profile_from_settings(engine, settings))
        if payload.get("include_text", True) is False:
            for item in result["chunks"]:
                item.pop("text", None)
        return JSONResponse(result)

    # ── prewarm ─────────────────────────────────────────────────────

    @app.post("/v1/audio/prewarm", dependencies=[Depends(auth)])
    async def prewarm(body: dict[str, Any] | None = None) -> JSONResponse:
        payload = body or {}
        engine = _engine_or_400(reg, payload.get("engine") or payload.get("model") or cfg.prewarm.engine)
        t0 = time.perf_counter()
        try:
            adapter = await asyncio.to_thread(reg.ensure_loaded, engine)
        except UnknownEngine as e:
            raise HTTPException(400, str(e)) from None
        except NoBackend as e:
            raise HTTPException(503, str(e)) from None
        return JSONResponse({"engine": engine, "action": "loaded" if adapter.loaded else "none",
                             "loaded": adapter.loaded, "backend": str(adapter.backend) if adapter.backend else None,
                             "elapsed": round(time.perf_counter() - t0, 2)})

    # ── speech (OpenAI-compatible) ──────────────────────────────────

    @app.post("/v1/audio/speech", dependencies=[Depends(auth)])
    def speech(body: dict[str, Any]) -> Response:
        text = str(body.get("input") or body.get("text") or "").strip()
        if not text:
            raise HTTPException(400, "empty input")
        engine = _engine_or_400(reg, body.get("model") or body.get("engine"))
        lang = str(body.get("language") or cfg.language).split("-")[0].lower()
        prof_name, prof = _resolve_profile(cfg, body.get("profile"))
        voice = body.get("voice")
        if voice in (None, "", "default"):
            voice = prof.get("voice")
        params = body.get("params") if isinstance(body.get("params"), dict) else {}
        params = {**{k: v for k, v in prof.items() if k != "voice"}, **params}
        if body.get("speed") is not None and "speed" not in params:
            params["speed"] = body["speed"]
        fmt = str(body.get("response_format") or "wav").lower()

        t0 = time.perf_counter()
        check = None
        try:
            if cfg.asr_check.enabled and stt.enabled:
                from .asr_check import run_checked

                ref_text = chunker.sanitize_for_tts(text, language=lang)

                def _attempt() -> tuple[bytes, int]:
                    return _synthesize(reg, cfg, engine, text, voice=voice, language=lang, params=params)

                def _transcribe(pcm_b: bytes, sr_b: int) -> str:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
                        tmp = Path(fh.name)
                    try:
                        tmp.write_bytes(wav_bytes(pcm_b, sr_b))
                        return stt.transcribe(tmp, lang)["text"]
                    finally:
                        tmp.unlink(missing_ok=True)

                pcm, sr, check = run_checked(
                    _attempt, _transcribe, ref_text,
                    threshold=float(cfg.asr_check.threshold),
                    max_attempts=int(cfg.asr_check.max_attempts),
                )
            else:
                pcm, sr = _synthesize(reg, cfg, engine, text, voice=voice, language=lang, params=params)
        except UnknownEngine as e:
            raise HTTPException(400, str(e)) from None
        except NoBackend as e:
            raise HTTPException(503, str(e)) from None
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            log.warning("speech failed engine=%s: %s", engine, e)
            raise HTTPException(500, f"synthesis failed: {e}") from None
        audio_s = len(pcm) / 2 / sr
        data, media = encode_audio(pcm, sr, fmt)
        elapsed = time.perf_counter() - t0
        rtf = elapsed / audio_s if audio_s else 0.0
        headers = {"x-audio-seconds": f"{audio_s:.2f}", "x-rtf": f"{rtf:.2f}", "x-engine": engine}
        if check is not None:
            headers["x-asr-wer"] = f"{check.wer:.3f}"
            headers["x-asr-attempts"] = str(check.attempts)
            log.info("speech asr-check attempts=%d wer=%.3f threshold=%.2f",
                     check.attempts, check.wer, check.threshold)
        log.info("speech engine=%s profile=%s voice=%s chars=%d audio=%.2fs rtf=%.2f",
                 engine, prof_name, voice, len(text), audio_s, rtf)
        return Response(content=data, media_type=media, headers=headers)

    # ── queue ───────────────────────────────────────────────────────

    @app.post("/v1/audio/speech/queue", dependencies=[Depends(auth)])
    def speech_queue(body: dict[str, Any] | None = None) -> JSONResponse:
        payload = body or {}
        text = str(payload.get("input") or payload.get("text") or "").strip()
        if not text:
            raise HTTPException(400, "empty input")
        engine = _engine_or_400(reg, payload.get("model") or payload.get("engine"))
        lang = str(payload.get("language") or cfg.language).split("-")[0].lower()
        _prof_name, prof = _resolve_profile(cfg, payload.get("profile"))
        voice = payload.get("voice")
        if voice in (None, "", "default"):
            voice = prof.get("voice")
        params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
        params = {**{k: v for k, v in prof.items() if k != "voice"}, **params}
        if payload.get("speed") is not None and "speed" not in params:
            params["speed"] = payload["speed"]
        try:
            max_chunk = int(payload.get("max_chunk") or cfg.queue.chunk_max)
        except (TypeError, ValueError):
            max_chunk = cfg.queue.chunk_max
        max_chunk = max(MAX_CHUNK_MIN, min(max_chunk, MAX_CHUNK_MAX))
        try:
            job = jobs.submit(text, engine, voice=voice,
                              language=lang, max_chunk=max_chunk,
                              params=params,
                              idempotency_key=payload.get("idempotency_key"))
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        except UnknownEngine as e:
            raise HTTPException(400, str(e)) from None
        except QueueFull as e:
            raise HTTPException(429, str(e)) from None
        out = job.public()
        out["reused"] = job.status == "done"
        return JSONResponse(out)

    @app.post("/v1/audio/say", dependencies=[Depends(auth)])
    def speech_say(body: dict[str, Any] | None = None) -> JSONResponse:
        """Alias of the queue entry point; a deployment can plug a delivery hook."""
        resp = speech_queue(body)
        data = json.loads(resp.body)
        data["say"] = True
        return JSONResponse(data)

    @app.get("/v1/audio/queue/{job_id}", dependencies=[Depends(auth)])
    def queue_status(job_id: str) -> dict[str, Any]:
        try:
            return jobs.status(job_id)
        except UnknownJob as e:
            raise HTTPException(404, str(e)) from None

    @app.get("/v1/audio/queue/{job_id}/audio", dependencies=[Depends(auth)])
    def queue_audio(job_id: str, format: str = "wav") -> Response:
        try:
            pcm, sr = jobs.audio(job_id)
        except UnknownJob as e:
            raise HTTPException(404, str(e)) from None
        except JobNotReady as e:
            raise HTTPException(409, str(e)) from None
        audio_s = len(pcm) / 2 / sr
        data, media = encode_audio(pcm, sr, format)
        return Response(content=data, media_type=media,
                        headers={"x-audio-seconds": f"{audio_s:.2f}"})

    @app.delete("/v1/audio/queue/{job_id}", dependencies=[Depends(auth)])
    def queue_cancel(job_id: str) -> dict[str, Any]:
        try:
            return jobs.cancel(job_id)
        except UnknownJob as e:
            raise HTTPException(404, str(e)) from None

    # ── transcription (optional STT) ────────────────────────────────

    @app.post("/v1/audio/transcriptions", dependencies=[Depends(auth)])
    async def transcriptions(
        file: UploadFile = File(...),
        model: str = Form(""),
        language: str | None = Form(None),
        response_format: str = Form("json"),
        prompt: str | None = Form(None),
    ):
        limit = int(cfg.stt.max_upload_mb) * 1024 * 1024
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise HTTPException(413, f"payload over {cfg.stt.max_upload_mb} MB")
            chunks.append(chunk)
        data = b"".join(chunks)
        if not data:
            raise HTTPException(400, "empty file")
        if not stt.enabled:
            raise HTTPException(503, "STT disabled: set stt.enabled: true in the config")
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
            fh.write(data)
            path = Path(fh.name)
        t0 = time.perf_counter()
        try:
            out = await asyncio.to_thread(stt.transcribe, path, language, prompt)
        except SttUnavailable as e:
            raise HTTPException(503, str(e)) from None
        finally:
            path.unlink(missing_ok=True)
        out["elapsed"] = round(time.perf_counter() - t0, 2)
        if response_format == "text":
            return PlainTextResponse(out["text"])
        if response_format == "verbose_json":
            return {
                "task": "transcribe",
                "language": out.get("language"),
                "duration": out.get("duration"),
                "text": out["text"],
                "segments": [
                    {"id": i, **s} for i, s in enumerate(out.get("segments") or [])
                ],
                "elapsed": out["elapsed"],
            }
        return out

    return app
