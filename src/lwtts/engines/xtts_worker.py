"""Resident XTTS-v2 worker — runs inside the engine's own venv.

    python xtts_worker.py --port 8124 --backend cuda --idle 300

Env: LWTT_BACKEND (cuda|cpu), LWTT_IDLE_UNLOAD (seconds, 0 = never),
LWTT_XTTS_MODEL (default tts_models/multilingual/multi-dataset/xtts_v2).

Routes:
    GET  /health  -> {"status": "ok", "loaded": bool, "backend": ...}
    POST /speech  {text, lang, ref, temperature, speed, repetition_penalty, top_k, top_p} -> audio/wav
    POST /unload  -> unloads the model from GPU/RAM

The text arrives already cleaned (the adapter does xtts_text.clean).
One synthesis at a time: two concurrent calls make torch raise
"CUDA error: device-side assert triggered" and poison the context.
"""
from __future__ import annotations

import gc
import io
import os
import threading
import time
import wave
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response

BACKEND = os.environ.get("LWTT_BACKEND", "cuda")
IDLE = float(os.environ.get("LWTT_IDLE_UNLOAD", "300"))
MODEL_ID = os.environ.get("LWTT_XTTS_MODEL", "tts_models/multilingual/multi-dataset/xtts_v2")

app = FastAPI(title="lwtts xtts worker", version="0.1")
_lock = threading.RLock()
_model = None
_last = time.monotonic()


def _release() -> None:
    global _model
    _model = None
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - best effort
        pass


def model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                os.environ.setdefault("COQUI_TOS_AGREED", "1")
                from TTS.api import TTS as Coqui

                t0 = time.time()
                m = Coqui(MODEL_ID)
                _model = m.to(BACKEND) if BACKEND != "cpu" else m.to("cpu")
                print(f"xtts loaded on {BACKEND} in {time.time() - t0:.1f}s", flush=True)
    return _model


def _watchdog() -> None:
    global _last
    while True:
        time.sleep(5)
        if IDLE <= 0:
            continue
        if _model is not None and time.monotonic() - _last >= IDLE:
            unloaded = False
            with _lock:
                if _model is not None and time.monotonic() - _last >= IDLE:
                    _release()
                    unloaded = True
            if unloaded:
                print(f"xtts unloaded (idle {IDLE:.0f}s)", flush=True)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "loaded": _model is not None, "backend": BACKEND,
            "idle_seconds": IDLE, "idle_for": round(time.monotonic() - _last, 1)}


@app.post("/unload")
def unload() -> dict:
    with _lock:
        _release()
    return {"status": "unloaded"}


@app.post("/speech")
def speech(body: dict) -> Response:
    global _last
    text = str(body.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "empty text")
    lang = str(body.get("lang") or "it").split("-")[0].lower()
    ref = str(body.get("ref") or "")
    if not ref or not Path(ref).exists():
        raise HTTPException(400, f"reference audio not found: {ref!r}")
    t0 = time.time()
    _last = time.monotonic()
    with _lock:
        m = model()
        try:
            wav_bytes = _synth(m, text, lang, ref, body)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, f"xtts synthesis failed: {e}") from e
    _last = time.monotonic()
    with wave.open(io.BytesIO(wav_bytes)) as w:
        dur = w.getnframes() / w.getframerate()
    el = time.time() - t0
    rtf = (el / dur) if dur > 0 else 0.0
    return Response(content=wav_bytes, media_type="audio/wav",
                    headers={"x-audio-seconds": f"{dur:.2f}", "x-rtf": f"{rtf:.2f}",
                             "x-wall-seconds": f"{el:.2f}"})


def _synth(m, text: str, lang: str, ref: str, body: dict) -> bytes:
    """Write a temp wav through coqui-tts and read its bytes back."""
    kwargs = dict(
        speaker_wav=ref,
        language=lang,
        temperature=float(body.get("temperature", 0.75)),
        speed=float(body.get("speed", 1.0)),
        repetition_penalty=float(body.get("repetition_penalty", 5.0)),
        top_k=int(body.get("top_k", 20)),
        top_p=float(body.get("top_p", 0.7)),
    )
    tmp = Path(os.environ.get("TEMP", os.environ.get("TMPDIR", "/tmp")))
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / f"lwtts-xtts-{threading.get_ident()}-{int(time.time() * 1000)}.wav"
    try:
        m.tts_to_file(text=text, file_path=str(path), **kwargs)
        return path.read_bytes()
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(prog="xtts_worker")
    ap.add_argument("--port", type=int, default=int(os.environ.get("LWTT_XTTS_PORT", "8124")))
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    threading.Thread(target=_watchdog, daemon=True, name="xtts-idle").start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
