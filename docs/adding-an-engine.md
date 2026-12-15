# Adding an engine

An engine is an adapter: one class with a few methods. The server core does not know any engine
by name — it asks the registry, the registry asks the class. Adding a new TTS means writing that
class; **an LLM can write it from this page and the template**.

Start from `src/lwtts/adapters/_template.py`:

```python
class MyEngineAdapter(BaseAdapter):
    kind = Kind.IN_PROCESS
    capabilities = Capabilities(languages=frozenset({"it"}), voices=True,
                                sample_rate=24000, max_chunk=300,
                                backends=frozenset({Backend.CUDA, Backend.CPU}))
    idle_timeout_s = 300

    def available(self) -> bool: ...            # cheap probe, never loads
    def load(self, backend: Backend) -> None: ...  # raise if it cannot run on this backend
    def unload(self) -> None: ...
    def synthesize(self, text, voice=None, **params) -> SynthResult: ...   # the only required part
    def list_voices(self) -> list[Voice]: ...
```

## The contract

| member | meaning |
|---|---|
| `kind` | `in_process` / `one_shot` / `resident` / `remote` (below) |
| `capabilities` | what the engine can do — reported by `/v1/models`; the registry uses `backends` to build the fallback chain |
| `idle_timeout_s` | seconds idle before the registry unloads it; `0` = never |
| `available()` | cheap probe (file exists? import works? host answers?). Must not load a model |
| `load(backend)` | load on the backend chosen by the device layer; **raise** if it cannot (the registry falls back to the next candidate) and call `super().load(backend)` on success |
| `unload()` | release memory; safe to call twice; call `super().unload()` |
| `synthesize(text, voice=None, **params)` | return `SynthResult(pcm=<16-bit LE mono PCM bytes>, sample_rate=int)` |
| `list_voices()` | optional: `[Voice(name, kind, display)]` |

`Capabilities(languages, voices, sample_rate, max_chunk, formats, backends, streaming)` — be
honest: if the engine is CUDA-only say `backends=frozenset({Backend.CUDA})`; the fallback chain
will not silently pretend otherwise.

Settings from the engine's block in `config.yaml` arrive in `self.settings`; `self.cfg` gives
`cfg.resolve(path)` (relative to the config file) and the global values (`language`, `voices`).

## The four kinds

| kind | how it runs | fits | examples in this repo |
|---|---|---|---|
| `in_process` | library imported into the server process | small models, sharing the GPU | `kokoro.py`, `phonon.py` |
| `one_shot` | subprocess per request in its own venv | heavy/conflicting dependencies, VRAM freed at exit | `one_shot.py` + `one_shot_runner.py` |
| `resident` | an HTTP worker subprocess started on demand and kept alive | slow-to-load models that are reused | `xtts.py` + `xtts_worker.py` |
| `remote` | HTTP service on another machine / the cloud | distributed inference, hosted APIs | `remote.py` |

## Registering it

1. Put the class where Python can import it: `src/lwtts/engines/<name>.py` (or your own package).
2. Add a block in `config.yaml`:

```yaml
engines:
  my-engine:
    enabled: true
    kind: in_process
    adapter: lwtts.engines.<name>:<Class>     # module:Class, or an entry point name in group "lwtts.engines"
    model_dir: ./models/my-engine
    voice: default-voice
    chunk_max: 300                            # per-engine chunk profile override (also target_len, min_len)
```

`adapter:` is the general way. If you add the class to `BUILTIN_ADAPTERS` in
`src/lwtts/engines/__init__.py` (`"my-engine": "lwtts.engines.my_engine:MyEngineAdapter"`), the
engine block name finds it without `adapter:`. A pip package can expose
`[project.entry-points."lwtts.engines"] my-engine = "my_pkg.adapter:MyEngineAdapter"` and users
just write `adapter: my-engine`.

The `kind:` line is checked against the class's `kind` (a mismatch is a config error).

3. Requirements: if the engine needs packages the core extras do not install, add a file in
   `requirements/` (or an extra in `pyproject.toml`) and document the venv to create.
4. If the engine is a new language's native normalisation, add a branch in
   `src/lwtts/chunker.py` next to the `it` ones (others fall back to `num2words`).

## Testing it

The contract test suite is `tests/test_adapter.py`; a minimal conformance check:

```python
def test_adapter_contract():
    a = MyEngineAdapter("my-engine", {"model_dir": "..."})
    assert a.available() is True
    a.load(Backend.CPU)
    assert a.loaded and a.backend == Backend.CPU
    out = a.synthesize("ciao", voice=None)
    assert isinstance(out, SynthResult) and out.sample_rate > 0 and len(out.pcm) % 2 == 0
    a.unload()
    assert not a.loaded
```

Run the whole suite with `pytest`. A failing `load(Backend.CUDA)` is not a bug if the registry
falls back to CPU — test that too (monkeypatch `lwtts.device.detect`).

## Prompt for an LLM

```
Write a lightweight-tts-server engine adapter for <MODEL> (repository <URL>).

Read docs/adding-an-engine.md and src/lwtts/adapters/_template.py first.
Create src/lwtts/engines/<name>.py with a BaseAdapter subclass:
- kind: in_process | one_shot | resident | remote  (pick the one that fits how <MODEL> runs)
- capabilities: languages, voices, sample_rate, max_chunk, backends (be honest)
- available(): cheap import/file probe, never load a model
- load(backend): raise if it cannot run on that backend; device comes from `backend`
- synthesize(text, voice=None, **params): return SynthResult(pcm=<int16 LE mono>, sample_rate=sr)
- unload(), list_voices() if they make sense
Add an engine block to config.example.yaml and a test in tests/ (fake the library if it
is not installed). Run `pytest`. Explain any assumption you had to make about the model's API.
```
