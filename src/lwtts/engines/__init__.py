"""Engine adapters.

Adapter modules are imported only when the registry discovers the matching
engine block: heavy libraries (torch, onnxruntime, coqui, ...) must never be
imported at server startup.

BUILTIN_ADAPTERS maps an engine name (or a kind) to its adapter class as
"module:Class". An adapter outside this package registers itself through an
entry point in the group `lwtts.engines`.
"""

BUILTIN_ADAPTERS: dict[str, str] = {
    "kokoro": "lwtts.engines.kokoro:KokoroAdapter",
    "phonon": "lwtts.engines.phonon:PhononAdapter",
    "xtts": "lwtts.engines.xtts:XttsAdapter",
    "one_shot": "lwtts.engines.one_shot:OneShotAdapter",
    "remote": "lwtts.engines.remote:RemoteAdapter",
}
