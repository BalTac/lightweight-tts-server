# Distributed inference: an engine on another machine

An engine with `kind: remote` does not run locally: the server keeps the same
routes, chunking and queue on this machine and forwards `/v1/audio/speech` over
HTTP to another host. That host can be a desktop on the LAN, a machine reached
through a tailnet / WireGuard address, or a hosted OpenAI-compatible TTS API.

This is how our own deployment works: a laptop (GTX 1660 Ti 6 GB) runs the
server, and a bigger desktop serves the heavy models — `omnivoice`, `qwen3tts`,
`vibevoice` — through a small OpenAI-compatible API on port 8008. The same
pattern works for a resident worker kept on another machine (e.g. an XTTS
worker listening on `:8124`): it answers `/health` and `/speech`.

## Server A (this machine) — config fragment

```yaml
engines:
  omnivoice:
    kind: remote
    base_url: http://192.168.1.50:8008
    model: omnivoice                 # the remote model name
    voice: riccardo-ricobello        # default voice (optional)
    auth_env: VOICE_API_KEY          # env var holding the bearer token (optional)
    languages: [it, en]
    timeout_s: 600

  qwen3tts:
    kind: remote
    base_url: http://192.168.1.50:8008
    model: qwen3tts
```

A hosted cloud API is the same block with its own `base_url` and `auth_env`:

```yaml
  cloud-tts:
    kind: remote
    base_url: https://api.example.com/v1
    model: some-model
    auth_env: CLOUD_TTS_KEY
```

## What the remote host must expose

| method | path | what it is used for |
|---|---|---|
| `POST` | `/v1/audio/speech` | synthesis; JSON body `{model, input, voice, response_format: "wav", language}`, returns a WAV |
| `GET` | `/health` or `/v1/models` | the availability probe (short timeout, at `load()`) |
| `GET` | `/v1/audio/voices?model=<name>` | optional: voice list (`voices_available` in config otherwise) |

The bearer token, when configured, is sent as `Authorization: Bearer <token>`
read from the environment variable named in `auth_env`.

## Things to know

- **Normalisation and chunking stay on server A.** The remote receives chunks
  already normalised and already split by the engine profile (`chunk_max`).
- **Capabilities are declared in the config block** (`languages`, `sample_rate`,
  `chunk_max`, `voices_available`): the server cannot introspect the remote model.
- **Availability is a short probe** (`probe_timeout_s`, default 2 s). When the
  remote is unreachable `load()` fails, the engine stays unloaded and the error
  in the response names the host.
- **No local device**: the remote engine declares `cpu` as its local backend
  (a neutral value) and reports `backend: null` once loaded; `device: cuda`
  on server A does not change anything for it.
- **Same engines, same API**: a second `lightweight-tts-server` with the
  engines enabled is itself a valid remote.
