# Voices: profile format and cloning pipeline

No voices are shipped with the repository: only the format they take, and how they are made.

## XTTS-v2 (kind: resident) — a reference wav

A voice is a directory under `voices.dir` (default `./voices`) containing a reference recording:

```
voices/
  my-voice/
    ref.wav          # 6–10 s, one speaker, clean speech, 24 kHz mono
```

- The name of the folder is the voice name; `voice: my-voice` in the API, or the path
  `voices/my-voice/ref.wav` (the server resolves both).
- The reference is a *prompt*, not an embedding: no transcription, no training step.
  Keep it short and clean (no music, no noise, no other speakers).
- A profile in `profiles.json` can name the reference as `voice: voices/my-voice/ref.wav`.

Preparing a clip from any recording (any OS with ffmpeg):

```bash
ffmpeg -ss 00:01:23 -t 8 -i source.m4a -ac 1 -ar 24000 -af loudnorm voices/my-voice/ref.wav
```

## Phonon (kind: in_process) — a `.safetensors` voice file

```
voices-phonon/
  my-voice.safetensors
```

- The voice file is a speaker embedding produced by the cloning pipeline of the model
  (Gradium Studio for Phonon). The file name is the voice name.
- **Local cloning is not possible with the public Phonon checkpoints**: the speaker encoder is
  not part of the released 40m checkpoint (`supports_voice_cloning == False`, `clone_voice()`
  raises `NotImplementedError`). Voices generated in Gradium Studio are exported as
  `{"speaker_wavs": [1, 512, 125]}` — 10 s at 12.5 Hz — and work as-is: drop the `.safetensors`
  in `voices-phonon/` and call it by name.
- Catalogue voices (Giulia, Martina, Lucia, …) come with the model and need no file.

## Kokoro — built-in voices

No files needed: voices live in `voices-v1.0.bin` (Italian: names starting with `i`, e.g.
`if_sara`, `im_nicola`). `GET /v1/audio/voices?model=kokoro` lists them.

## Cloning pipeline, in general

1. **Pick the source**: a clean clip of one speaker, 6–10 s for XTTS-style prompt cloning;
   more material if the model's pipeline requires training.
2. **Clean it**: mono, 24 kHz, normalise loudness, cut silence at the edges.
3. **Place it** where the engine expects (see above).
4. **Test it**: `POST /v1/audio/speech` with `voice: <name>`, or run `/v1/audio/transcriptions`
   on the result with `stt.enabled: true` to see the words coming back (and, with
   `asr_check.enabled`, let the server do it for you).

The four steps are engine-specific only in step 3; the server itself never converts voices
between engines. Remote engines manage their own voices: the list comes from the remote.
