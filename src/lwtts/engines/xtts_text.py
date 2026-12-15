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

from ..chunker import (
    IT_ACRONYMS,
    _PROTECTED_SPAN_RE,
    _restore_spans,
    _stash_spans,
    sanitize_for_tts,
)

DEFAULT_EXPAND: dict[str, str] = {
    **IT_ACRONYMS,
    "REST": "rest", "RAM": "ram",
    "cache": "kesh", "file": "fìle",
    "xtts": "iks ti ti esse", "utc": "u ti ci",
    "Dma": "di emme a", "Dsa": "di esse a", "Aws": "a vu esse",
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
    t = sanitize_for_tts(
        text, language=lang, normalize_accents=True, normalize_numbers=True, normalize_acronyms=False
    )
    t = t.replace("«", "").replace("»", "").replace("“", "").replace("”", "")
    t = t.replace("—", ", ").replace("–", ", ")
    t = re.sub(r"(\d),(\d)", r"\1 e \2", t)          # 12,5 -> 12 e 5
    t = t.replace("%", " per cento").replace("€", " euro").replace("°C", " gradi")
    t = re.sub(r"\bms\b", "millisecondi", t)
    table = DEFAULT_EXPAND if expand is None else expand
    if table:
        t, protected = _stash_spans(t, _PROTECTED_SPAN_RE)
        keys = sorted(table, key=len, reverse=True)
        rx = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in keys) + r")\b")
        t = rx.sub(lambda m: table[m.group(0)], t)
        t = _restore_spans(t, protected)
    t = unpunctuate(t)
    return re.sub(r"\s+", " ", t).strip()
