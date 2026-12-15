# Per-engine requirements

Heavy or conflicting engines never share the server's environment: each one gets
its own venv (`engines/<name>/`) built from one of these files.

| file | engine | kind |
|---|---|---|
| `xtts.txt` | XTTS-v2 (coqui-tts + torch) | resident |
| `chatterbox.txt` | Chatterbox / Chatterbox Turbo | one_shot |
| `supertonic.txt` | Supertonic | one_shot |

Qwen3-TTS runs through the `llama-tts` executable (llama.cpp); it needs no python
venv — point `exe`, `model`, `mmproj` in the engine block at your build.

Create the venv with:

    python -m venv engines/<name>
    engines/<name>/Scripts/python -m pip install -r requirements/<name>.txt   # Windows
    engines/<name>/bin/python     -m pip install -r requirements/<name>.txt   # Linux
