# Agent usage — how an LLM drives this server

You are an agent talking to `lightweight-tts-server` over HTTP. Read this once; then you can
call it properly without reading any code.

Base URL: `http://<host>:<port>` (usually `http://127.0.0.1:8123`).
If `server.auth_token` is set in the config, add `Authorization: Bearer <token>` to every call
except `GET /health`.

## 1. Discover before assuming

Never hard-code an engine name or a voice. Ask the server:

```bash
curl -s $BASE/health                       # device, engines, backend really in use, flags
curl -s $BASE/v1/models                     # engines + capabilities (languages, voices, max_chunk…)
curl -s "$BASE/v1/audio/voices?model=kokoro" # voices of one engine
```

`/v1/models` `data[]` entries carry `id` (use it as `model`), `kind`
(`in_process|one_shot|resident|remote`), `capabilities.languages`, `capabilities.voices`,
`capabilities.max_chunk`, `loaded`, `backend`. If the engine you wanted is not listed, it is
switched off in the config (`engines.<name>.enabled`): say so instead of inventing a name.

To choose an engine: take the ones whose `capabilities.languages` contains your language;
prefer a `loaded` one; `one_shot` engines reload on every call (slower first byte);
`remote` engines leave the machine (a missing service means 503).

## 2. Short text → audio (one call)

```bash
curl -s -X POST $BASE/v1/audio/speech \
  -H 'content-type: application/json' \
  -d '{"model":"kokoro","input":"Buongiorno.","voice":"if_sara","response_format":"wav"}' \
  -o out.wav
```

Response: audio bytes (`content-type` `audio/wav|audio/mpeg|audio/ogg`), headers `x-audio-seconds`,
`x-rtf`, `x-engine`. Use `response_format: "mp3"` or `"opus"` when the receiver wants a smaller
file (needs ffmpeg on the server). `voice` may be omitted: the engine default is used. For the
`xtts` engine a voice is a reference wav path or a folder name under `voices/`.

Keep `input` within `capabilities.max_chunk` characters (e.g. 300 for kokoro/xtts).

## 3. Long text → the queue

Do not send a 5000-character text to `/v1/audio/speech`: split it or queue it.

Option A — let the server plan the split (no synthesis):

```bash
curl -s -X POST $BASE/v1/audio/chunk -H 'content-type: application/json' \
  -d '{"input":"...long text...","model":"xtts"}'
# -> {"count": 7, "chunks": [{"index":0,"chars":250,"text":"..."}], "engine_profile": {...}}
```

Option B — the server splits, synthesises chunk by chunk, stitches and keeps the result:

```bash
curl -s -X POST $BASE/v1/audio/speech/queue -H 'content-type: application/json' \
  -d '{"model":"xtts","input":"...long text...","voice":"voices/my-voice/ref.wav"}'
# -> {"id":"...", "status":"queued", "status_url":"/v1/audio/queue/<id>", "audio_url":null,
#     "chunks_total":7, "chunks_done":0, "est_seconds":119.0}

# then poll (every 1-2 s, or wait est_seconds):
curl -s $BASE/v1/audio/queue/<id>          # until status == "done" (or "error")
curl -s $BASE/v1/audio/queue/<id>/audio -o out.wav
# cancel:  curl -s -X DELETE $BASE/v1/audio/queue/<id>
```

The same request (`model` + `input` + `voice` + `language` + `max_chunk`) or the same
`idempotency_key` returns the same job while it lives: retrying does not duplicate work.
A finished job stays alive for `queue.ttl_s` seconds. 429 = queue full: wait, then retry.

`POST /v1/audio/say` is the queue endpoint with `"say": true` in the answer (a deployment can
attach a delivery hook on completion).

## 4. Transcription (if enabled)

```bash
curl -s -X POST $BASE/v1/audio/transcriptions -F file=@out.wav -F language=it
# -> {"text": "...", "language": "it", "segments": [...], "elapsed": 1.35}
```

- 503 `STT disabled` → the config has `stt.enabled: false` (or faster-whisper is not installed).
  Don't retry: report it.
- `response_format=text` returns only the text.
- Max upload size: `stt.max_upload_mb` (413 above).

## 5. Optional ASR self-check

Off by default (`asr_check.enabled: false`): the normal `/v1/audio/speech` does not transcribe
anything. If the user wants a guarantee on the output, enable it in the config together with
`stt.enabled: true`:

```yaml
stt: {enabled: true}
asr_check: {enabled: true, threshold: 0.20, max_attempts: 3}
```

Then every `/v1/audio/speech` synthesises, transcribes with Whisper, computes the word error
rate against the input and — if WER > `threshold` — regenerates up to `max_attempts` times,
keeping the best attempt. The response exposes `x-asr-wer` and `x-asr-attempts`.

Be honest with the user about the price: each attempt is another full synthesis (plus a
transcription). WER may improve, RTF grows roughly linearly with the number of attempts. That
is why it is off by default and never used for normal conversation.

## 6. Small things that save retries

- `language` is a language code (`it`, `en`, …); the config default is in `/health` → `stt.language`
  / the `language` field of the config.
- Text normalisation (accents, numbers, abbreviations) happens inside the server: send plain text,
  do not pre-spell numbers.
- `/v1/audio/prewarm` `{"engine":"xtts"}` loads a slow engine before a batch.
- `POST /v1/models/unload` frees GPU memory when the machine needs it for something else.
- Error bodies are `{"detail": "..."}`:
  - 400 → fix the request (engine name, empty input, format)
  - 401 → token
  - 404/409 → job gone / still working
  - 429 → queue full, back off
  - 500 → synthesis failed: try another engine or report the detail
  - 503 → engine cannot load on any backend, or STT disabled/unavailable
