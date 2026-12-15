<p align="center">
  <img src="assets/banner.png" alt="lightweight-tts-server — OpenAI-compatible TTS/STT server with pluggable engines" width="100%">
</p>

# lightweight-tts-server

**A small, hardware-agnostic TTS/STT server with OpenAI-compatible endpoints and pluggable engines.**

One FastAPI process, one YAML file, any machine: CPU always works, a GPU is used when there is
one (CUDA, ROCm, Vulkan where the engine supports it). Engines are adapters: Kokoro, Phonon,
XTTS-v2, Supertonic, Chatterbox, Qwen3-TTS and any OpenAI-compatible TTS on another machine or
in the cloud. Adding a new one means writing one small class — or ask an LLM to write it from
`src/lwtts/adapters/_template.py`.

## What it gives you

- **OpenAI-compatible audio API**: `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`,
  `GET /v1/models`.
- **Long texts**: `/v1/audio/chunk` (text plan, no synthesis) and `/v1/audio/speech/queue`
  (idempotent jobs with ETA and cancel).
- **Discovery**: `/v1/models`, `/v1/audio/voices`, `/health`.
- **Engine adapters** with declared capabilities, per-engine chunk profiles, lazy load, idle unload.
- **Device layer**: `device: auto|cuda|rocm|vulkan|cpu`, per-engine override, automatic fallback
  (a failed load on cuda walks down to cpu; `/health` reports the backend really in use).
- **Optional ASR self-check** (`asr_check.enabled`, off by default): synthesise → transcribe →
  WER → regenerate. It can improve WER and it costs RTF: every retry is another synthesis.
- **Agent-friendly documentation**: `llms.txt` and `docs/agent-usage.md` are recipes an LLM can
  read once and call the server correctly.

## Hardware matrix

| backend | what it means here | notes |
|---|---|---|
| `cuda` | NVIDIA GPU | ONNX Runtime CUDA provider, PyTorch CUDA |
| `rocm` | AMD GPU | ONNX Runtime ROCm provider, PyTorch ROCm wheels |
| `vulkan` | Vulkan | no ONNX Runtime wheel: for engine runtimes that support it (llama.cpp/ggml) |
| `cpu` | CPU | always available, the last of every fallback chain |

Each engine declares the backends it really supports: XTTS-v2 is `cuda` + `cpu`, Phonon is CPU
only, Kokoro is `cuda` + `rocm` + `cpu`. Asking an engine for a backend it does not support is a
config error, not a silent downgrade.

## Install

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .                                  # core only (no ML runtime)
```

Pick ONE hardware extra and the engine extras you need:

| what | command |
|---|---|
| CPU | `pip install -e ".[cpu]"` |
| NVIDIA | `pip install -e ".[cuda]"` (on Windows it also pulls the cuBLAS/cuDNN/nvrtc wheels) |
| AMD (Linux) | `pip install -e ".[rocm]"` |
| STT (faster-whisper) | `pip install -e ".[stt]"` |
| Kokoro | `pip install -e ".[kokoro]"` |
| Phonon | `pip install -e ".[phonon]"` |

`onnxruntime` (CPU) and `onnxruntime-gpu` (CUDA) share the same import name and cannot be
installed together: pick one backend extra, not two.

Heavy or conflicting engines live in their own venv, built from `requirements/`:
`requirements/xtts.txt` (coqui-tts + torch), `requirements/chatterbox.txt`,
`requirements/supertonic.txt`. See `requirements/README.md`.

## Quickstart

```bash
cp config.example.yaml config.yaml       # switch on the engines you installed
lwtts --config config.yaml               # or: python -m lwtts --port 8123
```

```bash
curl -s localhost:8123/health
curl -s localhost:8123/v1/models | jq '.data[].id'
curl -s -X POST localhost:8123/v1/audio/speech \
  -H 'content-type: application/json' \
  -d '{"model":"kokoro","input":"Ciao, questa e una prova.","response_format":"wav"}' -o out.wav
```

`config.example.yaml` is fully commented (server, device, language, stt, voices, profiles,
queue, prewarm, asr_check, engines). Environment overrides: `LWTT_CONFIG`, `LWTT_HOST`,
`LWTT_PORT`, `LWTT_AUTH_TOKEN`, `LWTT_DEVICE`, `LWTT_ENGINE_<NAME>_DEVICE`.

## Engines

| engine | kind | installed in | backends | notes |
|---|---|---|---|---|
| `kokoro` | in_process | server venv (`.[kokoro]`) | cuda, rocm, cpu | Kokoro-82M ONNX, fast, many voices |
| `phonon` | in_process | server venv (`.[phonon]`) | cpu | Gradium Phonon 40M (Rust `ptts`), ~200 MB RAM, cloned voices `.safetensors` |
| `xtts` | resident | own venv (`requirements/xtts.txt`) | cuda, cpu | XTTS-v2 (coqui-tts), voice cloning; worker HTTP on :8124 |
| `supertonic` | one_shot | own venv (`requirements/supertonic.txt`) | cuda, cpu | lightweight multilingual |
| `chatterbox` | one_shot | own venv (`requirements/chatterbox.txt`) | cuda, cpu | Chatterbox Multilingual |
| `turbo` | one_shot | same venv as chatterbox | cuda, cpu | Chatterbox Turbo (English only) |
| `qwen3` | one_shot | `llama-tts` executable | cuda, cpu | Qwen3-TTS GGUF via llama.cpp |
| *remote* | remote | — | — | any OpenAI-compatible TTS over HTTP: another machine (LAN/tailnet) or a cloud API |

## Add an engine

1. Copy `src/lwtts/adapters/_template.py` to `src/lwtts/engines/<name>.py`.
2. Implement `capabilities`, `load()`, `synthesize()`.
3. Add an `engines:` block to `config.yaml` with `adapter: lwtts.engines.<name>:<Class>`.

Full contract, the four kinds and a ready-to-paste "ask an LLM" prompt: `docs/adding-an-engine.md`.

## Documentation

| file | content |
|---|---|
| `docs/api.md` | every endpoint: request, response, headers, status codes |
| `docs/agent-usage.md` | recipes for an LLM driving the server (read this one) |
| `llms.txt` | compact index for agents |
| `docs/adding-an-engine.md` | adapter contract, kinds, template, checklist |
| `docs/benchmarks.md` | measured RTF and ASR word-match, no quality judgements |
| `docs/licenses.md` | code licence and the licences of models and weights |
| `examples/voices/README.md` | voice profile format and cloning pipeline (no voices shipped) |
| `examples/remote-worker/README.md` | distributed inference across machines |

## Licence

Apache-2.0 — see `LICENSE` and `NOTICE`. The Apache-2.0 licence covers the code; model weights
keep their own licences (see `docs/licenses.md`). Cloned voices are not part of this repository.
