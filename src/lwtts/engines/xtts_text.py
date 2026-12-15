"""XTTS-specific text preparation: quotes, dashes, decimals, pronunciation, unpunctuate.

Measured on XTTS-v2: guillemets and a few English-looking tokens derail it, and a
full stop is read aloud ("punto"). So before synthesis:
  - « » “ ” are removed, em/en dashes become a comma;
  - "12,5" becomes "12 e 5" (XTTS reads the comma as a pause);
  - a pronunciation map (DEFAULT_EXPAND + JSON file) rewrites tokens like GPU/API;
  - "." becomes ";" (keeps the pause, drops the spoken "punto").
Whatever the server already normalised stays: sanitize_for_tts() is idempotent.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..chunker import sanitize_for_tts

DEFAULT_EXPAND: dict[str, str] = {
    "API": "a pi i", "REST": "rest", "GPU": "gi pi iu", "CPU": "ci pi iu", "RAM": "ram",
    "VRAM": "vi ram", "TTS": "ti ti esse", "STT": "esse ti ti", "JSON": "geison",
    "SQL": "esse cu elle", "SSH": "esse esse acca", "USB": "u esse bi", "AI": "a i",
    "cache": "kesh",
    "file": "fìle", "IP": "i pi",
    "XTTS": "iks ti ti esse", "xtts": "iks ti ti esse",
    "UTC": "u ti ci", "utc": "u ti ci", "CNN": "ci enne enne",
    "DMA": "di emme a", "Dma": "di emme a",
    "DSA": "di esse a", "Dsa": "di esse a",
    "AWS": "a vu esse", "Aws": "a vu esse",
    "github": "ghithab", "GitHub": "ghithab", "Github": "ghithab", "GITHUB": "ghithab",
}


def load_expand(path: str | Path | None = None) -> dict[str, str]:
    """DEFAULT_EXPAND plus the entries of a JSON map (the file wins)."""
    expand = dict(DEFAULT_EXPAND)
    if path:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(data, dict):
                expand.update({str(k): str(v) for k, v in data.items()})
        except (OSError, ValueError):
            pass
    return expand


def unpunctuate(text: str) -> str:
    """'.' -> ';' (the pause stays, the spoken 'punto' goes). Measured: WER unchanged, 35s -> 27s."""
    t = re.sub(r"\.(?=\s|$)", ";", text)
    return re.sub(r";{2,}", ";", t)


def clean(text: str, lang: str = "it", expand: dict[str, str] | None = None) -> str:
    """Prepare text for XTTS-v2 synthesis."""
    t = sanitize_for_tts(text, language=lang, normalize_accents=True, normalize_numbers=True)
    t = t.replace("«", "").replace("»", "").replace("“", "").replace("”", "")
    t = t.replace("—", ", ").replace("–", ", ")
    t = re.sub(r"(\d),(\d)", r"\1 e \2", t)          # 12,5 -> 12 e 5
    t = t.replace("%", " per cento").replace("€", " euro").replace("°C", " gradi")
    t = re.sub(r"\bms\b", "millisecondi", t)
    table = DEFAULT_EXPAND if expand is None else expand
    for k, v in sorted(table.items(), key=lambda x: -len(x[0])):
        t = re.sub(rf"\b{re.escape(k)}\b", v, t)
    t = unpunctuate(t)
    return re.sub(r"\s+", " ", t).strip()
