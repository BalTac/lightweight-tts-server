# Benchmarks

Numbers we measured, nothing else. **No quality judgements here**: RTF says how fast the engine
is, ASR word-match says whether the words came back when Whisper listened to the output — it is
not a statement on how pleasant the voice is. For listening comparisons use an external
leaderboard such as [TTS-Arena-V2](https://huggingface.co/spaces/TTS-AGI/TTS-Arena-V2).

## What the numbers mean

- **RTF** (real-time factor) = wall seconds / audio seconds. Below 1 is faster than real time.
- **ASR word-match** = similarity (difflib ratio on words, 100% = identical) between the text
  sent to the TTS and the transcript of the produced audio, transcribed with
  `whisper-large-v3-turbo` (language `it`).
- Machines: **Nitro** = laptop, NVIDIA GTX 1660 Ti 6 GB, Windows; **PC** = desktop with two
  NVIDIA CUDA GPUs.
- Numbers are single runs, warmed-up unless marked "cold"; engines differ in voice, hardware and
  text, so rows are comparable only within a table.

## 1. Long-form Italian test (14–15 December 2026)

Text: first two paragraphs of *Il gigante sepolto* (Kazuo Ishiguro), **1664 characters** in
Italian; the same text for every engine. One voice per engine (voice cloning where given).

| engine | where | voice | wall (s) | audio (s) | RTF | ASR word-match |
|---|---|---:|---:|---:|---:|---:|
| phonon | Nitro, CPU | gigi-lonfo | 27.9 | 101.67 | **0.27** | 99.4% |
| xtts (warm) | Nitro, GPU | gigi-lonfo | n.d. | n.d. | **0.74** | 99.4% |
| xtts (cold) | Nitro, GPU | gigi-lonfo | n.d. | n.d. | 0.88 | — |
| xtts (warm, after text fix) | PC, GPU | riccardo-ricobello | 60–73 | ~120 | **0.50** | 99.4% |
| xtts (cold) | PC, GPU | riccardo-ricobello | n.d. | n.d. | 0.88 | — |
| omnivoice | PC, GPU | n.d. | ~78 | n.d. | **0.40** | 96.9% |
| qwen3tts | PC, GPU | n.d. | 467 | n.d. | **4.10** | 98.2% |
| vibevoice — before smart split | PC, GPU | n.d. | 215.8 | 72.13 | 2.02 | 65.1% |
| vibevoice — after smart split (9 chunks) | PC, GPU | n.d. | 311.8 | 135.60 | 2.06 | 86.3% |

Notes: XTTS on the PC got a punctuation fix the same evening (a spoken full stop became `;`), so
0.50 is measured after that fix. Vibevoice was splitting nothing (one chunk, tail lost); with
the same smart split used by other engines (profile 230/250/50) it produced 9 chunks and a full
length output — ASR match went from 65.1% to 86.3% at the same RTF.

## 2. Earlier timing measurements (same two machines, other texts)

From the deployment log, November–December 2026. Sentence audio ~3–9 s, heated engines unless
noted; they are indicative, not a controlled comparison.

| engine | where | RTF | notes |
|---|---|---:|---|
| kokoro | Nitro, CUDA | 0.11 | 9.75 s of audio in 1.4–1.7 s, load 1.6 s once |
| kokoro (warm, per-phrase bench) | Nitro | 0.14 | 0.84 in a cold-per-phrase bench |
| xtts (service) | Nitro, GPU | 0.80 | ~3.1 s for a 3.7 s phrase; load 38 s |
| supertonic | Nitro, CPU | 0.45 | load 1.5 s, 0 VRAM |
| chatterbox v3 | Nitro, GPU | 1.85 | 4.9 GB VRAM |
| turbo (English only) | Nitro, GPU | 0.86 | |
| qwen3 (llama-tts one-shot) | Nitro, GPU | 1.97 | one process per phrase |

Phonon (Nitro, CPU, f32, 24 kHz mono):

| voice | audio (s) | wall (s) | RTF |
|---|---:|---:|---:|
| cloned voice | 8.88 | 7.45 cold → ~3.0 warm | 0.34 |
| catalogue voice | 8.24 | 4.88 | 0.59 |
| 495-character text (2 chunks) | 29.69 | 18.2 | 0.61 |

WER with `whisper-large-v3-turbo`: 0% on cloned and catalogue Phonon voices.

## 3. ASR (speech-to-text) numbers

| measurement | value |
|---|---:|
| whisper-large-v3-turbo, FLEURS it, 150 clips | WER **3.29%**, RTF 0.09, 1.35 s end-to-end |
| whisper-large-v3-turbo baseline, 6 clips known text | WER 2.86%, CER 8.54% |
| Whisper large-v3-turbo vs another ASR on Italian (benchmark set, 2026-11) | 11.64% vs 14.15% WER, RTF 0.032 vs 0.214 |

## 4. Tuning experiments (not engine comparisons)

**XTTS-v2 parameters** — 750-character paragraph, WER round-trip with Whisper:

| configuration | WER | RTF |
|---|---:|---:|
| base (top_k 50, top_p 0.8, temp 0.75, rep 5) | 0.153 | 0.73 |
| without the final full stop | 0.083 | 0.72 |
| **top_k 20, top_p 0.7** | **0.042** | 0.78 |
| repetition_penalty 2.0 | 0.042 | 0.79 |
| temperature 0.65 | 0.069 | 0.74 |
| temperature 0.85 | 0.278 | 0.77 |
| length_penalty 0.8 | 0.125 | 0.94 |
| gpt_cond_len 12 | 0.181 | 0.97 |

A 1516-character text in 7 chunks of ≤ 300 chars, cloned voice: 1:55 of audio, RTF 0.86, WER 0.011;
with a repetition guard (regenerate a chunk whose audio is longer than 1.25× the expectation):
1:45, RTF 1.08, WER 0.011. Full stops read aloud were fixed by unpunctuating (`.` → `;`): the
same text 35.0 s → 27.1 s with the same WER (0.069).

**OmniVoice on a 6 GB GPU** — 5.9 s sentence; the audio tokenizer ran in fp32 on CUDA by default
and pushed VRAM to 11 GB (spill to shared memory):

| configuration | VRAM peak (MiB) | RTF |
|---|---:|---:|
| default (tokenizer on GPU, 8 steps) | 11,058 | 9.6 |
| tokenizer on CPU, 8 steps | 1,955 | 5.6 |
| tokenizer on CPU, 6 steps | 1,955 | 4.0 |
| tokenizer on CPU, 4 steps | 1,955 | 2.8 |

Below 8 steps words get lost or the first sentence is cut: 8 is the minimum usable.

## Reproducing

TTS timing is easy to reproduce with the server itself: POST `/v1/audio/speech`, read
`x-audio-seconds` and `x-rtf` from the response. ASR word-match needs `stt.enabled: true` and
`POST /v1/audio/transcriptions` on the produced file, then compare words with the input text.
Our two-comparable-run rule: same text, same voice, warm engine, one run per engine.
