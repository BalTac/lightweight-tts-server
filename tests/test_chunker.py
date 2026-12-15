"""Text normalisation and chunking: the 56 known cases + profiles."""
from __future__ import annotations

import pytest

from lwtts import chunker
from lwtts.chunker import EngineChunkProfile, get_profile, plan, profile_from_settings

CASES = [
    # accenti e apostrofi
    ("la meta' del percorso", "metà"),
    ("un po' di pane", "un po'"),
    ("perche' non vieni?", "perché"),
    ("l hai gia' detto", "l'hai"),
    ("raggiunto la meta", "raggiunto la meta"),
    ("il pero è maturo", "il pero"),
    # numeri
    ("costa 3.500 euro", "tremilacinquecento"),
    ("12.500.000 di euro", "dodici milioni"),
    ("36,6 gradi", "trentasei virgola sei"),
    ("il 2,5 kg di farina", "due chili e mezzo"),
    ("aumento del 12,7%", "dodici virgola sette per cento"),
    ("costa € 1.200,50", "centesimi"),
    # orari
    ("alle 14:30 circa", "quattordici e trenta"),
    ("dalle 9.00 alle 17.45", "dalle nove alle diciassette e quarantacinque"),
    # ordinali contro temperature
    ("arrivo 1° in classifica", "primo in classifica"),
    ("è arrivato 2° posto", "secondo"),
    ("fuori ci sono 20°", "venti gradi"),
    ("febbre a 38,5°C", "Celsius"),
    # protezioni
    ("su 192.168.1.10 porta 8123", "192.168.1.10"),
    ("ssh user@192.168.1.10 -p 8022", "user@192.168.1.10"),
    ("il 2026-11-15 e il 25/12/2026", "2026-11-15"),
    ("versione v1.5.1 uscita ieri", "v1.5.1"),
    ("scrivi a pippo.rossi@example.com", "pippo.rossi@example.com"),
    ("il file server.py e chunker.py", "server.py"),
    ("vedi https://example.com/a?b=1&c=2 qui", "https://example.com/a?b=1&c=2"),
    ("tag <|prosody:rate_0.9|> dentro", "<|prosody:rate_0.9|>"),
    ("il 3,5% e' tanto", "tre virgola cinque per cento"),
    # spazio dopo la moltiplicazione
    ("3x4 fa dodici", "tre per quattro fa"),
]


@pytest.mark.parametrize("src,needle", CASES, ids=[c[0] for c in CASES])
def test_normalization_case(src, needle):
    assert needle in chunker.sanitize_for_tts(src)


@pytest.mark.parametrize("src,_needle", CASES, ids=[c[0] for c in CASES])
def test_normalization_is_idempotent(src, _needle):
    once = chunker.sanitize_for_tts(src)
    assert chunker.sanitize_for_tts(once) == once


def test_profiles_builtin_and_config_override():
    assert get_profile("xtts").max_hard == 200
    assert get_profile("unknown-engine").max_hard == 300       # defensive fallback

    p = profile_from_settings("xtts", {"chunk_max": 250, "min_len": 20})
    assert isinstance(p, EngineChunkProfile)
    assert (p.max_hard, p.target_len, p.min_len) == (250, 170, 20)

    p = profile_from_settings("my-engine", {"target_len": 500, "max_hard": 400})
    assert p.target_len == 400 and p.max_hard == 400           # target clamped to hard


def test_plan_chunks_text_and_normalises():
    out = plan("Costa 3,50 € in tutto. " * 30, engine="xtts", profile=EngineChunkProfile(80, 100, 20))
    assert out["engine"] == "xtts"
    assert out["engine_profile"]["max_hard"] == 100
    assert out["count"] == len(out["chunks"]) > 1
    assert all(c["chars"] <= 100 for c in out["chunks"])
    assert "tre e cinquanta" in out["chunks"][0]["text"]


@pytest.mark.parametrize(
    "text",
    [
        "Ho scaricato una nuova app sul telefono.",
        "Cerco un ago in un pagliaio.",
        "Il set di dati e il mar Mediterraneo.",
        "Apri l'app. Chiudi la tab. Trova un ago.",
        "Il file app.py e https://www.example.com/API/app restano intatti.",
        "Ho parlato ai miei amici in ssh.",
    ],
)
def test_no_abbreviation_or_acronym_false_positives(text):
    out = chunker.sanitize_for_tts(text)
    assert out == text
    assert chunker.sanitize_for_tts(out) == out


def test_dotted_abbreviations_still_expand():
    src = "Il dott. Bianchi, la prof.ssa Rossi, p. es. pag. 12, ecc."
    out = chunker.sanitize_for_tts(src)
    for expected in ("dottore", "professoressa", "per esempio", "pagina", "eccetera"):
        assert expected in out
    assert chunker.sanitize_for_tts(out) == out

    companies = chunker.sanitize_for_tts("Rossi S.r.l. e Bianchi S.p.A.")
    assert "esse erre elle" in companies
    assert "esse pi a" in companies
    assert chunker.sanitize_for_tts(companies) == companies


def test_uppercase_acronyms_expand_and_override():
    src = "La GPU e le API REST su HTTP/HTTPS e il mercato US con modelli AI."
    out = chunker.sanitize_for_tts(src)
    for expected in (
        "gi pi iu",
        "a pi i",
        "acca ti ti pi",
        "acca ti ti pi esse",
        "u esse",
        "a i",
    ):
        assert expected in out
    assert "REST" in out
    assert chunker.sanitize_for_tts(out) == out

    custom = chunker.sanitize_for_tts("La GPU veloce", acronyms={"GPU": "gi pi u"})
    assert custom == "La gi pi u veloce"
    assert chunker.sanitize_for_tts(custom, acronyms={"GPU": "gi pi u"}) == custom
