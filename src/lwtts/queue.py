"""Async synthesis queue: a long text becomes chunks, synthesised one by one.

Jobs carry an idempotency hash (the same request returns the same job while it
is alive), an ETA based on characters, a cancel flag checked between chunks,
and a TTL after which finished jobs are dropped.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import threading
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from . import chunker
from .chunker import profile_from_settings
from .config import Config
from .registry import NoBackend, Registry, UnknownEngine

log = logging.getLogger("lwtts.queue")

# Rough Italian speech rate, only used for the ETA shown while a job waits.
CHARS_PER_SEC = 14.0
SILENCE_MS = 250
# At most max_active syntheses run at once; the queue accepts this many times
# more jobs in flight before answering 429.
INFLIGHT_FACTOR = 4


class QueueFull(RuntimeError):
    """Too many jobs queued or running."""


class UnknownJob(KeyError):
    """No job with this id (never existed or expired)."""


class JobNotReady(RuntimeError):
    """The job exists but has no audio (still queued, failed or cancelled)."""


def stitch(pcm_blocks: list[bytes], sample_rate: int, silence_ms: int = SILENCE_MS) -> bytes:
    """Join PCM blocks (16-bit mono) with a silence gap between them."""
    if not pcm_blocks:
        return b""
    if len(pcm_blocks) == 1 or silence_ms <= 0:
        return b"".join(pcm_blocks)
    gap = b"\x00\x00" * int(sample_rate * silence_ms / 1000)
    return gap.join(pcm_blocks)


def wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    """Wrap 16-bit LE mono PCM into a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


@dataclass
class Job:
    id: str
    engine: str
    voice: str | None
    language: str
    chunks: list[str]
    params: dict[str, Any] = field(default_factory=dict)
    hash: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    status: str = "queued"            # queued | running | done | error | cancelled
    chunks_done: int = 0
    sample_rate: int | None = None
    pcm: bytes = b""
    audio_seconds: float | None = None
    error: str | None = None
    cancelled: bool = False

    @property
    def total_chars(self) -> int:
        return sum(len(c) for c in self.chunks)

    def public(self) -> dict[str, Any]:
        total = max(1, len(self.chunks))
        progress = 1.0 if self.status == "done" else round(self.chunks_done / total, 3)
        elapsed_sec = round((self.finished_at or time.time()) - (self.started_at or self.created_at), 1)
        return {
            "id": self.id,
            "status": self.status,
            "engine": self.engine,
            "voice": self.voice,
            "language": self.language,
            "chunks_total": len(self.chunks),
            "chunks_done": self.chunks_done,
            "progress": progress,
            "elapsed_sec": elapsed_sec,
            "total_chars": self.total_chars,
            "est_seconds": round(self.total_chars / CHARS_PER_SEC, 1),
            "audio_seconds": self.audio_seconds,
            "created_at": self.created_at,
            "error": self.error,
            "status_url": f"/v1/audio/queue/{self.id}",
            "audio_url": f"/v1/audio/queue/{self.id}/audio" if self.status == "done" else None,
        }


class JobQueue:
    def __init__(self, cfg: Config, registry: Registry,
                 on_done: Callable[[Job], None] | None = None) -> None:
        self.cfg = cfg
        self.registry = registry
        self.on_done = on_done
        self._jobs: dict[str, Job] = {}
        self._by_hash: dict[str, str] = {}
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(cfg.queue.max_active)),
                                        thread_name_prefix="lwtts-job")

    # ── submission ───────────────────────────────────────────────────

    def submit(self, text: str, engine: str, voice: str | None = None,
               language: str | None = None, max_chunk: int | None = None,
               params: dict[str, Any] | None = None,
               idempotency_key: str | None = None) -> Job:
        adapter = self.registry.get(engine)          # UnknownEngine before anything else
        lang = (language or self.cfg.language).split("-")[0].lower()
        profile = profile_from_settings(engine, adapter.settings)
        plan = chunker.plan(text, max_chunk=max_chunk, engine=engine, language=lang, profile=profile)
        chunks = [c["text"] for c in plan["chunks"]]
        if not chunks:
            raise ValueError("empty input")
        extra = dict(params or {})
        params_json = json.dumps(extra, sort_keys=True, ensure_ascii=False)
        digest = idempotency_key or hashlib.sha256(
            f"{text}|{engine}|{voice}|{lang}|{max_chunk}|{params_json}".encode("utf-8")
        ).hexdigest()[:32]

        with self._lock:
            old = self._jobs.get(self._by_hash.get(digest, ""))
            if old is not None and old.status in ("queued", "running", "done"):
                return old
            active = sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))
            if active >= int(self.cfg.queue.max_active) * INFLIGHT_FACTOR:
                raise QueueFull(f"queue full: {active} jobs in flight")
            job = Job(id=uuid.uuid4().hex, engine=engine, voice=voice, language=lang,
                      chunks=chunks, params=extra, hash=digest)
            self._jobs[job.id] = job
            self._by_hash[digest] = job.id
        self._pool.submit(self._run, job.id)
        log.info("queue %s: %d chunks, engine=%s, %d chars", job.id[:8], len(chunks), engine, job.total_chars)
        return job

    # ── worker ───────────────────────────────────────────────────────

    def _run(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            if job.cancelled:
                job.status = "cancelled"
                if job.finished_at is None:
                    job.finished_at = time.time()
                return
            job.status = "running"
            job.started_at = time.time()
        blocks: list[bytes] = []
        sample_rate: int | None = None
        try:
            for text in job.chunks:
                with self._lock:
                    if job.cancelled:
                        job.status = "cancelled"
                        job.finished_at = time.time()
                        return
                for attempt in range(2):
                    try:
                        result = self.registry.synthesize(
                            job.engine, text, voice=job.voice, language=job.language, **job.params
                        )
                        break
                    except Exception as exc:  # noqa: BLE001
                        if attempt == 1 or isinstance(exc, (UnknownEngine, NoBackend)) or job.cancelled:
                            raise
                        log.warning("queue %s: chunk retry after %s: %s",
                                    job.id[:8], type(exc).__name__, exc)
                if sample_rate is None:
                    sample_rate = result.sample_rate
                blocks.append(result.pcm)
                job.chunks_done += 1
            pcm = stitch(blocks, sample_rate or 24000)
            sr = sample_rate or 24000
            with self._lock:
                if job.cancelled:
                    job.status = "cancelled"
                    job.finished_at = time.time()
                    return
                job.sample_rate = sr
                job.pcm = pcm
                job.audio_seconds = round(len(pcm) / 2 / sr, 2)
                job.status = "done"
                job.finished_at = time.time()
            log.info("queue %s: done, %.2f s audio", job.id[:8], job.audio_seconds)
            if self.on_done is not None:
                try:
                    self.on_done(job)
                except Exception as e:  # noqa: BLE001 - delivery must not break the job
                    log.warning("queue %s: on_done failed: %s", job.id[:8], e)
        except Exception as e:  # noqa: BLE001 - a job failure is reported, not raised
            with self._lock:
                job.status = "error"
                job.error = f"{type(e).__name__}: {e}"
                job.finished_at = time.time()
            log.warning("queue %s: error: %s", job.id[:8], e)

    # ── inspection / control ─────────────────────────────────────────

    def _job(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise UnknownJob(f"unknown or expired job {job_id!r}")
        return job

    def status(self, job_id: str) -> dict[str, Any]:
        return self._job(job_id).public()

    def audio(self, job_id: str) -> tuple[bytes, int]:
        job = self._job(job_id)
        if job.status != "done" or not job.pcm:
            raise JobNotReady(f"job {job_id} is {job.status}")
        return job.pcm, job.sample_rate or 24000

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._job(job_id)
            if job.status in ("queued", "running"):
                job.cancelled = True
                if job.status == "queued":
                    job.status = "cancelled"
                    job.finished_at = time.time()
            return job.public()

    def cleanup(self, now: float | None = None) -> int:
        """Drop finished jobs older than queue.ttl_s. Returns how many were removed."""
        now = time.time() if now is None else now
        ttl = float(self.cfg.queue.ttl_s)
        with self._lock:
            dead = [
                jid for jid, j in self._jobs.items()
                if j.finished_at is not None and now - j.finished_at > ttl
            ]
            for jid in dead:
                job = self._jobs.pop(jid)
                if self._by_hash.get(job.hash) == jid:
                    self._by_hash.pop(job.hash, None)
        return len(dead)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            active = sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))
            return {"jobs": len(self._jobs), "active": active,
                    "max_active": self.cfg.queue.max_active, "ttl_s": self.cfg.queue.ttl_s}

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
