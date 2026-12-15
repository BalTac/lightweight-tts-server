"""One-shot engine runner — executed by the engine's own venv python.

    python one_shot_runner.py <engine> <text> <out.wav> <lang> [voice]

Env: LWTT_ENGINE_SETTINGS (JSON, the engine block from config.yaml),
     LWTT_BACKEND (cuda|cpu|rocm|vulkan).

Engines: supertonic | chatterbox | turbo | qwen3
Each branch imports its library lazily, synthesises one text and exits.

Settings read per engine (all optional):
  supertonic  model (supertonic-3), voice (M1)
  chatterbox  ref (reference wav path)
  turbo       ref (reference wav path; English only)
  qwen3       exe (llama-tts path), model, mmproj, ngl (99), ref (speaker wav)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path


def _device() -> str:
    b = os.environ.get("LWTT_BACKEND", "cpu").strip().lower()
    return "cuda" if b == "cuda" else "cpu"


def _save_numpy(samples, sr: int, path: Path) -> None:
    import numpy as np

    a = np.asarray(samples, dtype="float32").squeeze()
    if a.ndim > 1:
        a = a[0]
    peak = float(np.abs(a).max()) if a.size else 0.0
    if peak > 1.0:
        a = a / peak
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes((np.clip(a, -1.0, 1.0) * 32767).astype("<i2").tobytes())


def _supertonic(text: str, out: Path, lang: str, voice: str, s: dict) -> None:
    from supertonic import TTS

    tts = TTS(model=str(s.get("model", "supertonic-3")))
    style = tts.get_voice_style(voice or str(s.get("voice", "M1")))
    wav, _sr = tts.synthesize(text, lang=lang, voice_style=style)
    tts.save_audio(wav, str(out))


def _chatterbox(text: str, out: Path, lang: str, voice: str, s: dict, *, turbo: bool) -> None:
    import torchaudio as ta

    ref = voice or str(s.get("ref") or "")
    kwargs = {"audio_prompt_path": ref} if ref and Path(ref).exists() else {}
    if turbo:
        from chatterbox.tts_turbo import ChatterboxTurboTTS as Cls
    else:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS as Cls
    model = Cls.from_pretrained(device=_device())
    if turbo:
        wav = model.generate(text, **kwargs)
    else:
        wav = model.generate(text, language_id=lang, **kwargs)
    ta.save(str(out), wav, model.sr, encoding="PCM_S", bits_per_sample=16)


def _qwen3(text: str, out: Path, lang: str, voice: str, s: dict) -> None:
    exe = str(s.get("exe") or "llama-tts")
    cmd = [exe, "-m", str(s["model"]), "-ngl", str(s.get("ngl", 99)),
           "-p", text, "--tts-lang", lang, "-o", str(out)]
    if s.get("mmproj"):
        cmd += ["--mmproj", str(s["mmproj"])]
    ref = voice or str(s.get("ref") or "")
    if ref and Path(ref).exists():
        cmd += ["--tts-speaker-file", ref]
    subprocess.run(cmd, check=True, capture_output=True, timeout=600)


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    engine, text, out, lang = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
    voice = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else ""
    s = json.loads(os.environ.get("LWTT_ENGINE_SETTINGS") or "{}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if engine == "supertonic":
        _supertonic(text, out, lang, voice, s)
    elif engine == "chatterbox":
        _chatterbox(text, out, lang, voice, s, turbo=False)
    elif engine == "turbo":
        _chatterbox(text, out, lang, voice, s, turbo=True)
    elif engine == "qwen3":
        _qwen3(text, out, lang, voice, s)
    else:
        raise SystemExit(f"unknown engine: {engine}")


if __name__ == "__main__":
    main()
