# Licences

## This repository

The code of `lightweight-tts-server` is licensed under the **Apache License 2.0**
(see `LICENSE`), with the notices in `NOTICE`.

The Apache-2.0 licence covers this repository's code only. It does **not** relicense the models,
weights or third-party libraries the server downloads or talks to. Cloned voices are not part of
this repository at all.

## Third-party source code

No third-party source code is copied into this repository: external libraries are used as
dependencies (installed with pip), never vendored. The Italian normalisation tables (accents,
abbreviations) are written for this project.

## Models, weights and libraries

| component | what it is | licence | notes |
|---|---|---|---|
| XTTS-v2 weights (Coqui) | model weights | Coqui Public Model License (CPML) | custom licence, read https://coqui.ai/cpml before use |
| coqui-tts (Idiap fork) | library used by the XTTS worker | MPL-2.0 | |
| Kokoro-82M weights | model weights | Apache-2.0 | |
| kokoro-onnx | ONNX runtime wrapper | see the project repository | |
| faster-whisper | ASR runtime | MIT | |
| Whisper weights | ASR model weights | MIT | |
| Phonon / `ptts` | Phonon runtime and model | `ptts`: MIT OR Apache-2.0; the `40m-it` checkpoint is gated on Hugging Face and carries its own licence | |
| Chatterbox / Chatterbox Turbo | model and library (`chatterbox-tts`) | MIT | check the model card for the weights |
| Supertonic | model and library | MIT | |
| Qwen3-TTS (GGUF) | model weights, run through `llama-tts` (llama.cpp, MIT) | check the model card | |
| ONNX Runtime | inference runtime | MIT | |
| PyTorch | runtime for torch-based engines | BSD-3-Clause | |
| FastAPI, Uvicorn, PyYAML, NumPy | server core | MIT / BSD | |

Whatever an engine adapter runs is that engine's business: adding an engine means adding its
licence to this table. When in doubt, the model card or package metadata is the source of truth.
