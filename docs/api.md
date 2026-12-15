# API reference

Base URL: `http://<host>:<port>` (from `config.yaml`: `server.host`, `server.port`, default
`127.0.0.1:8123`). All bodies are JSON unless noted. Audio is 16-bit mono PCM wrapped as WAV,
or encoded mp3/opus by ffmpeg when requested.

**Authentication**: when `server.auth_token` is set, every route except `GET /health` requires
`Authorization: Bearer <token>`.

## Common headers

| header | on | meaning |
|---|---|---|
| `x-audio-seconds` | `/v1/audio/speech`, queue audio | duration of the produced audio |
| `x-rtf` | `/v1/audio/speech` | wall time / audio seconds (real-time factor, < 1 is faster than real time) |
| `x-engine` | `/v1/audio/speech` | engine that produced the audio |
| `x-asr-wer` | `/v1/audio/speech` (only when `asr_check.enabled`) | word error rate of the transcript vs the text |
| `x-asr-attempts` | `/v1/audio/speech` (only when `asr_check.enabled`) | synthesis attempts the check needed |

## Health and models

### `GET /health`

No auth. Returns server state, device layer and every enabled engine:

```json
{
  "status": "ok",
  "version": "0.1.0",
  "device": "auto",
  "detected": ["cuda", "cpu"],
  "engines": {
    "kokoro": {
      "name": "kokoro", "kind": "in_process", "loaded": true, "backend": "cpu",
      "available": true,
      "capabilities": {"languages": ["en", "it"], "voices": true, "sample_rate": 24000,
                       "max_chunk": 300, "formats": ["wav"], "backends": ["cpu", "cuda"], "streaming": false}
    }
  },
  "stt": {"enabled": false, "model": "whisper-large-v3-turbo", "loaded": false, "backend": null, "language": "it"},
  "queue": {"jobs": 0, "active": 0, "max_active": 2, "ttl_s": 1800}
}
```

`backend` is the device really in use (after any fallback); `null` while the engine is not loaded.

### `GET /v1/models`

OpenAI-style list: one entry per enabled engine (id = engine name, `capabilities`, `loaded`,
`backend`), plus the STT model when `stt.enabled`.

### `POST /v1/models/unload`

Unloads every loaded engine and the STT. Returns `{"status": "unloaded", "engines": ["kokoro"], "stt": false}`.

## Voices and profiles

### `GET /v1/audio/voices?model=<engine>`

Voices the engine can use: `{"engine": "kokoro", "voices": [{"name": "if_sara", "kind": "catalogo", "display": "Sara"}]}`.
`model` defaults to the first enabled engine. 400 if the engine is unknown.
For `remote` engines the list comes from the remote `/v1/audio/voices` or the config.

### `GET /v1/audio/profiles`

Named synthesis profiles from the JSON file at `profiles.path`:

```json
{"default": "hi-fi", "profiles": {"hi-fi": {"voice": "voices/my-voice/ref.wav", "temperature": 0.75, "speed": 1.0}}}
```

`{"default": null, "profiles": {}}` when the file does not exist.

## Synthesis

### `POST /v1/audio/speech`

OpenAI-compatible body (blocking; on long texts prefer the queue):

| field | type | default | meaning |
|---|---|---|---|
| `model` (or `engine`) | string | first enabled engine | engine name from `/v1/models` |
| `input` (or `text`) | string | — | text to speak (required) |
| `voice` | string | profile voice | voice name (see `/v1/audio/voices`) or, for xtts, a path to a reference wav |
| `language` | string | `language` from config | `it`, `en`, … |
| `response_format` | string | `wav` | `wav`, `mp3`, `opus` (mp3/opus need ffmpeg on PATH) |
| `profile` | string | `profiles.default` | a profile name: its `voice` and parameters are used |
| `params` | object | `{}` | engine parameters passed through (`speed`, `temperature`, `top_k`, `top_p`, `repetition_penalty`) |

The returned bytes are the audio; `content-type` is `audio/wav`, `audio/mpeg` or `audio/ogg`.

The text is normalised (accents, numbers, symbols, abbreviations) and split by the engine's
chunk profile; blocks are stitched with 250 ms of silence.

Errors: 400 unknown engine / empty input / bad format, 401 auth, 500 synthesis failed,
503 the engine could not load on any backend.

### `POST /v1/audio/chunk`

Plan the split without synthesising anything:

```json
{"input": "long text...", "model": "xtts", "max_chunk": 300, "target_chars": 250, "language": "it", "include_text": true}
```

`max_chunk` is clamped to 80..8000 (default 750); without `max_chunk` the engine profile decides.
Response: `{"engine", "engine_profile", "max_chunk", "target_chars", "total_chars", "count",
"chunks": [{"index", "chars", "text"}]}`. `include_text: false` drops the text from the chunks.

### `POST /v1/audio/speech/queue`

Same fields as `/v1/audio/speech` plus `max_chunk` (default `queue.chunk_max`) and
`idempotency_key`. Answers immediately with the job:

```json
{"id": "...", "status": "queued", "engine": "xtts", "chunks_total": 7, "chunks_done": 0,
 "total_chars": 1664, "est_seconds": 118.9, "audio_seconds": null, "error": null,
 "status_url": "/v1/audio/queue/<id>", "audio_url": null, "reused": false}
```

The same text+engine+voice+language+max_chunk (or the same `idempotency_key`) returns the same
job while it is alive (`reused: true` for a done job). At most `queue.max_active` syntheses run
at once; the queue accepts `4 × max_active` jobs in flight, beyond that: 429.
Finished jobs are dropped after `queue.ttl_s` seconds.

### `POST /v1/audio/say`

Alias of `/v1/audio/speech/queue` with `"say": true` in the response. A deployment can plug a
delivery hook (`create_app(..., deliver=callback)`) — the core ships none.

### `GET /v1/audio/queue/{job_id}`

Job status: same shape as the submit response; `status` is `queued`, `running`, `done`,
`error` or `cancelled`; `audio_url` appears when `done`; `error` explains a failure.

### `GET /v1/audio/queue/{job_id}/audio?format=wav`

The finished audio (`wav` default, `mp3`/`opus` via ffmpeg). 409 while the job is not done,
404 for an unknown or expired job.

### `DELETE /v1/audio/queue/{job_id}`

Cancels: a queued job becomes `cancelled` at once; a running job stops at the next chunk.

### `POST /v1/audio/prewarm`

Loads an engine now instead of at the first request: body `{"engine": "xtts"}` (or `model`).
Returns `{"engine", "action": "loaded", "loaded": true, "backend": "cuda", "elapsed": 12.3}`.
503 when no backend can load it.

## Transcription (optional)

### `POST /v1/audio/transcriptions`

Multipart form: `file` (audio), `language` (default `language`), `model`, `response_format`
(`json` default, `text`), `prompt`. Requires `stt.enabled: true` and faster-whisper installed
(`pip install .[stt]`); otherwise 503.

```json
{"text": "...", "language": "it", "segments": [{"start": 0.0, "end": 1.2, "text": "..."}], "elapsed": 1.35}
```

413 when the upload exceeds `stt.max_upload_mb`.

## Errors

| status | when |
|---|---|
| 400 | empty input, unknown engine, unsupported `response_format`, bad chunk parameter |
| 401 | missing or wrong bearer token (`server.auth_token` set) |
| 404 | unknown or expired queue job |
| 409 | job audio requested before the job is `done` |
| 413 | upload over `stt.max_upload_mb` |
| 429 | queue full (more than `4 × queue.max_active` jobs in flight) |
| 500 | synthesis failed (adapter error) |
| 503 | engine could not load on any backend; STT disabled or unavailable |

Error bodies are FastAPI's `{"detail": "..."}`.

## Limits

- `queue.max_active` syntheses at once; `queue.ttl_s` retention; `queue.chunk_max` chars per chunk.
- `stt.max_upload_mb` upload cap; `chunk` `max_chunk` clamped to 80..8000.
- Engine chunk ceilings from capabilities (e.g. XTTS 300, Kokoro 300, remote `chunk_max`).
- Optional `asr_check`: `threshold` (WER, 0..1) and `max_attempts`; each attempt is a full synthesis.
