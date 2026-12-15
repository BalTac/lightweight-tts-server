"""Optional ASR self-check: synthesise -> transcribe -> compare -> regenerate.

OFF by default (`asr_check.enabled: false`) and never used in normal conversation.
When enabled, every synthesis is transcribed by the STT (faster-whisper) and
compared to the text that was sent; if the word error rate is above
`threshold`, the synthesis is repeated up to `max_attempts` times and the best
attempt is kept.

Cost, stated plainly: each attempt is a full synthesis (plus a transcription).
WER can improve, but RTF grows roughly linearly with the number of attempts —
one check can turn a 0.5 RTF engine into 1.0 or 1.5 with one extra run.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Callable


def words(text: str) -> list[str]:
    """Lowercase word list, punctuation stripped (numbers stay as written)."""
    s = text.lower().replace("’", "'")
    s = re.sub(r"[^\w\s']", " ", s)
    return [w for w in s.split() if w]


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate in [0..]: edits / reference words (1.0 when reference is empty)."""
    r, h = words(reference), words(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    matcher = difflib.SequenceMatcher(a=r, b=h, autojunk=False)
    errors = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            errors += max(i2 - i1, j2 - j1)
    return errors / len(r)


def similarity(reference: str, hypothesis: str) -> float:
    """0..1 word-sequence similarity (difflib ratio)."""
    r, h = words(reference), words(hypothesis)
    if not r and not h:
        return 1.0
    return difflib.SequenceMatcher(a=r, b=h, autojunk=False).ratio()


@dataclass
class CheckResult:
    attempts: int
    wer: float
    similarity: float
    threshold: float
    transcripts: list[str] = field(default_factory=list)


def run_checked(
    synth: Callable[[], tuple[bytes, int]],
    transcribe: Callable[[bytes, int], str],
    reference_text: str,
    *,
    threshold: float = 0.20,
    max_attempts: int = 3,
) -> tuple[bytes, int, CheckResult]:
    """Call synth (-> pcm, sr) until the transcript is within `threshold` or attempts run out.

    Returns the best attempt (lowest WER), its sample rate and a CheckResult.
    `synth` is called again for each retry: its audio may differ (sampling).
    """
    attempts_max = max(1, int(max_attempts))
    transcripts: list[str] = []
    best: tuple[float, bytes, int, float] | None = None    # (wer, pcm, sr, similarity)
    attempts = 0
    for _ in range(attempts_max):
        attempts += 1
        pcm, sr = synth()
        hyp = transcribe(pcm, sr)
        transcripts.append(hyp)
        w = wer(reference_text, hyp)
        sim = similarity(reference_text, hyp)
        if best is None or w < best[0]:
            best = (w, pcm, sr, sim)
        if w <= threshold:
            break
    assert best is not None
    w, pcm, sr, sim = best
    return pcm, sr, CheckResult(attempts=attempts, wer=round(w, 4), similarity=round(sim, 4),
                                threshold=threshold, transcripts=transcripts)
