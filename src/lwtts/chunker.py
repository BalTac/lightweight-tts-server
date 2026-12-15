"""Text normalisation and prosody-aware chunking.

Three punctuation levels (strong, mid, soft), then words: a word is never cut in
half. The packing closes a chunk when getting closer to the target would move it
away, and absorbs the orphan tail when it fits the ceiling.

Normalisation is language-pluggable: Italian has a native path (accents and
homographs, numbers/units/symbols, VITS abbreviations, pronunciation map);
other languages fall back to `num2words` for numbers. Add a language by adding
a branch next to the `it` ones.

Engine chunk profiles: built-in defaults in BUILTIN_PROFILES, overridable per
engine from the config (`engines.<name>.chunk_max | target_len | min_len`) via
`profile_from_settings()`.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Mapping

log = logging.getLogger("lwtts.chunker")


@dataclass(frozen=True)
class EngineChunkProfile:
    target_len: int
    max_hard: int
    min_len: int = 35
    note: str = ""


DEFAULT_FALLBACK_PROFILE = EngineChunkProfile(
    250, 300, min_len=35, note="Defensive fallback profile for uncalibrated engine"
)

BUILTIN_PROFILES: dict[str, EngineChunkProfile] = {
    "higgs": EngineChunkProfile(
        230, 250, min_len=50,
        note="Calibrato: best TTFA (5.14s), WER 0.1656, Dual-GPU speedup 1.98x",
    ),
    "omnivoice": EngineChunkProfile(
        230, 250, min_len=40, note="Calibrato: best TTFA (3.14s), RTF 0.319x, SIM 0.925"
    ),
    "xtts_v2": EngineChunkProfile(
        170, 200, min_len=30,
        note="Calibrato: hard cap 200c per prevenire collasso fonetico oltre 213c",
    ),
    "xtts": EngineChunkProfile(170, 200, min_len=30, note="Alias xtts_v2"),
    "audio8": EngineChunkProfile(140, 160, min_len=30, note="Audio8 DualAR: <=150c consigliato"),
    "chatterbox": EngineChunkProfile(260, 300, min_len=35, note="Chatterbox 300c limit"),
    "vibevoice": EngineChunkProfile(900, 1200, min_len=50, note="VibeVoice long-form"),
    "qwen": EngineChunkProfile(900, 1200, min_len=50, note="Qwen3TTS long-form"),
    "qwen3tts": EngineChunkProfile(900, 1200, min_len=50, note="Alias qwen"),
}

_STRONG_PUNCT = re.compile(r"([.!?…]+[\"')\]]*\s+)")
_MID_PUNCT = re.compile(r"([;:\-—–]+\s+)")
_SOFT_PUNCT = re.compile(r"([,]+\s+)")


def get_profile(engine: str | None = None) -> EngineChunkProfile:
    """Profilo del motore, o fallback difensivo se non calibrato."""
    if not engine:
        return DEFAULT_FALLBACK_PROFILE
    key = engine.lower().replace("-", "_").strip()
    if key in BUILTIN_PROFILES:
        return BUILTIN_PROFILES[key]
    cleaned = key.replace("_", "")
    for name, profile in BUILTIN_PROFILES.items():
        if name.replace("_", "") == cleaned:
            return profile
    log.info("motore '%s' non calibrato: profilo difensivo %dc/%dc",
             engine, DEFAULT_FALLBACK_PROFILE.target_len, DEFAULT_FALLBACK_PROFILE.max_hard)
    return DEFAULT_FALLBACK_PROFILE


def profile_from_settings(
    engine: str | None,
    settings: "Mapping[str, Any] | None" = None,
) -> EngineChunkProfile:
    """Built-in profile for the engine, with the engine's config block as override.

    Recognised keys in the engine block: `chunk_max` (or `max_hard`), `target_len`,
    `min_len`. Unknown engines get the defensive default profile.
    """
    base = get_profile(engine)
    s = dict(settings or {})
    target = int(s.get("target_len", base.target_len))
    hard = int(s.get("max_hard", s.get("chunk_max", base.max_hard)))
    min_len = int(s.get("min_len", base.min_len))
    if target > hard:
        target = hard
    if min_len > hard:
        min_len = hard
    return EngineChunkProfile(target_len=target, max_hard=hard, min_len=min_len, note=base.note)


def _split_with_delimiters(text: str, pattern: re.Pattern) -> list[str]:
    """Divide tenendo il delimitatore attaccato al testo che lo precede."""
    parts = pattern.split(text)
    if len(parts) <= 1:
        return [text] if text else []

    tokens: list[str] = []
    i = 0
    while i < len(parts):
        chunk = parts[i]
        if i + 1 < len(parts):
            chunk += parts[i + 1]
            i += 2
        else:
            i += 1
        if chunk:
            tokens.append(chunk)
    return tokens


def _pack(units: list[str], max_cap: int) -> list[str]:
    """Accumula unità finché ci stanno nel tetto."""
    out: list[str] = []
    curr = ""
    for unit in units:
        if not curr:
            curr = unit
            continue
        if len(curr) + len(unit) + 1 <= max_cap:
            curr = f"{curr} {unit}"
        else:
            out.append(curr)
            curr = unit
    if curr:
        out.append(curr)
    return out


def _break_down(unit: str, max_cap: int) -> list[str]:
    """Scende di livello: medio, poi debole, poi parole. Mai una parola a metà."""
    unit = unit.strip()
    if not unit:
        return []
    if len(unit) <= max_cap:
        return [unit]

    for pattern in (_MID_PUNCT, _SOFT_PUNCT):
        parts = _split_with_delimiters(unit, pattern)
        if len(parts) > 1:
            pieces: list[str] = []
            for piece in parts:
                piece = piece.strip()
                if not piece:
                    continue
                if len(piece) > max_cap:
                    pieces.extend(_break_down(piece, max_cap))
                else:
                    pieces.append(piece)
            if pieces:
                return _pack(pieces, max_cap)

    words = unit.split()
    if len(words) >= 12:
        mid = len(words) // 2
        return _break_down(" ".join(words[:mid]), max_cap) + _break_down(" ".join(words[mid:]), max_cap)
    if len(words) > 1:
        out: list[str] = []
        curr = ""
        for word in words:
            if not curr:
                curr = word
            elif len(curr) + len(word) + 1 <= max_cap:
                curr = f"{curr} {word}"
            else:
                out.append(curr)
                curr = word
        if curr:
            out.append(curr)
        return out
    return [unit]


def split_text_prosody(
    text: str,
    target_len: int | None = None,
    max_hard: int | None = None,
    min_len: int | None = None,
    engine: str | None = None,
) -> list[str]:
    """Divide il testo privilegiando la punteggiatura, poi le parole."""
    if not text or not text.strip():
        return []

    profile = get_profile(engine)
    eff_target = target_len if target_len is not None else profile.target_len
    eff_max = max_hard if max_hard is not None else profile.max_hard
    eff_min = min_len if min_len is not None else profile.min_len

    if eff_max < eff_target:
        eff_target = int(eff_max * 0.85)
    if eff_min > eff_max:
        eff_min = max(1, eff_max // 3)

    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []

    units: list[str] = []
    for strong in _split_with_delimiters(text, _STRONG_PUNCT):
        strong = strong.strip()
        if not strong:
            continue
        if len(strong) > eff_max:
            units.extend(_break_down(strong, eff_max))
        else:
            units.append(strong)

    chunks: list[str] = []
    curr = ""
    for unit in units:
        if not curr:
            curr = unit
            continue
        prospective = len(curr) + len(unit) + 1
        if prospective <= eff_max:
            dist_curr = abs(eff_target - len(curr))
            dist_prosp = abs(eff_target - prospective)
            if len(curr) >= eff_target:
                chunks.append(curr)
                curr = unit
            elif prospective <= eff_target or dist_prosp <= dist_curr:
                curr = f"{curr} {unit}"
            else:
                chunks.append(curr)
                curr = unit
        else:
            chunks.append(curr)
            curr = unit

    if curr:
        if chunks and len(curr) < eff_min and (len(chunks[-1]) + len(curr) + 1) <= eff_max:
            chunks[-1] = f"{chunks[-1]} {curr}"
        else:
            chunks.append(curr)

    return chunks


def split_text_smart(
    text: str,
    max_len: int | None = None,
    engine: str | None = None,
    target_len: int | None = None,
    min_len: int | None = None,
) -> list[str]:
    """Compatibile con l'originale: max_len esplicito oppure profilo del motore."""
    if not text or not text.strip():
        return []
    eff_max = max_len if max_len is not None else (DEFAULT_FALLBACK_PROFILE.max_hard if not engine else None)
    return split_text_prosody(text, target_len=target_len, max_hard=eff_max, min_len=min_len, engine=engine)


_PROTECTED_SPAN_RE = re.compile(
    r"<\|[^|]+\|>"                                  # tag di prosodia e simili
    r"|\[[^\[\]]{1,60}\](?!\()"                    # etichette fra parentesi quadre
    r"|https?://\S+"                                 # URL
    r"|\b(?:\d{1,3}\.){3}\d{1,3}\b"                # IPv4 (2026-11-15)
    r"|\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\b"     # email e utente@host
    r"|\b\d{4}-\d{2}-\d{2}\b"                      # date ISO
    r"|\bv\d+(?:\.\d+)+\b"                         # versioni v1.5.1
    r"|\b[\w.\-/]+\.(?:py|md|json|log|ogg|wav|mp3|php|js|ts|sh|cmd|txt|toml|ini|yml|yaml|env|lnk)\b"
)
# 2026-11-15: la lista proteggeva solo tag, parentesi quadre e URL. IPv4, versioni,
# email, date ISO e percorsi venivano espansi a meta' ("192.168.50.180" -> "centonovantadue.168.50.180").


def _encode_pua_index(idx: int, start: str, end: str, base: int) -> str:
    return start + "".join(chr(base + int(d)) for d in str(idx)) + end


def _stash_spans(
    text: str,
    pattern: re.Pattern[str],
    *,
    start: str = "\uE020",
    end: str = "\uE021",
    base: int = 0xE030,
) -> tuple[str, list[str]]:
    items: list[str] = []

    def _sub(m: re.Match[str]) -> str:
        items.append(m.group(0))
        return _encode_pua_index(len(items) - 1, start, end, base)

    return pattern.sub(_sub, text), items


def _restore_spans(
    text: str,
    items: list[str],
    *,
    start: str = "\uE020",
    end: str = "\uE021",
    base: int = 0xE030,
) -> str:
    if not items:
        return text
    chars = "".join(chr(base + d) for d in range(10))
    pat = re.compile(f"{re.escape(start)}([{re.escape(chars)}]+){re.escape(end)}")

    def _sub(m: re.Match[str]) -> str:
        idx = int("".join(str(ord(ch) - base) for ch in m.group(1)))
        return items[idx] if idx < len(items) else m.group(0)

    return pat.sub(_sub, text)


def _match_case(src: str, target: str) -> str:
    if not src or not target:
        return target
    if src.isupper() and len(src) > 1:
        return target.upper()
    if src[0].isupper():
        return target[0].upper() + target[1:]
    return target


_IT_UNITS = ("", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove")
_IT_TEENS = (
    "dieci", "undici", "dodici", "tredici", "quattordici",
    "quindici", "sedici", "diciassette", "diciotto", "diciannove",
)
_IT_TENS = (
    "", "", "venti", "trenta", "quaranta", "cinquanta",
    "sessanta", "settanta", "ottanta", "novanta",
)


def _it_int_to_words(n: int) -> str:
    """Convert an integer (0 .. 999,999,999,999) into Italian cardinal words."""
    if n < 0:
        return f"meno {_it_int_to_words(-n)}"
    if n == 0:
        return "zero"
    if n < 10:
        return _IT_UNITS[n]
    if n < 20:
        return _IT_TEENS[n - 10]
    if n < 100:
        ten, unit = divmod(n, 10)
        base = _IT_TENS[ten]
        if unit in (1, 8):
            base = base[:-1]
        if unit == 3:
            return base + "tré"
        return base + _IT_UNITS[unit]
    if n < 1000:
        h, rem = divmod(n, 100)
        prefix = "cento" if h == 1 else _IT_UNITS[h] + "cento"
        return prefix if rem == 0 else prefix + _it_int_to_words(rem)
    if n < 1_000_000:
        k, rem = divmod(n, 1000)
        if k == 1:
            prefix = "mille"
        else:
            kw = _it_int_to_words(k)
            if kw.endswith("tré"):
                kw = kw[:-1] + "e"
            prefix = kw + "mila"
        return prefix if rem == 0 else prefix + _it_int_to_words(rem)
    if n < 1_000_000_000:
        m, rem = divmod(n, 1_000_000)
        prefix = "un milione" if m == 1 else f"{_it_int_to_words(m)} milioni"
        return prefix if rem == 0 else f"{prefix} {_it_int_to_words(rem)}"
    if n < 1_000_000_000_000:
        b, rem = divmod(n, 1_000_000_000)
        prefix = "un miliardo" if b == 1 else f"{_it_int_to_words(b)} miliardi"
        return prefix if rem == 0 else f"{prefix} {_it_int_to_words(rem)}"
    return str(n)


def _int_to_words(n: int, language: str = "it") -> str:
    lang = (language or "it").strip().lower().split("-")[0]
    if lang in ("it", "ita", "italian"):
        return _it_int_to_words(n)
    try:
        from num2words import num2words

        return str(num2words(n, lang=lang))
    except Exception:
        return str(n)


_TRUE_APOCOPES = frozenset({"po", "mo", "be", "to", "va", "fa", "sta", "di", "da", "ca", "co", "fe", "de"})

_ACUTE_APOSTROPHE_WORDS: dict[str, str] = {
    "se": "sé",
    "ne": "né",
    "vicere": "viceré",
    "pote": "poté",
    "ripete": "ripeté",
    "crede": "credé",
    "teme": "temé",
    "dove": "dové",  # note: bare "dove'" without context; usually written "dov'è"
    "sede": "sedé",
    "cade": "cadé",
    "tace": "tacé",
    "giace": "giacé",
    "piace": "piacé",
    "vale": "valé",
}

_GRAVE_E_APOSTROPHE_WORDS: dict[str, str] = {
    "e": "è",
    "cioe": "cioè",
    "caffe": "caffè",
    "te": "tè",
    "bebe": "bebè",
    "bide": "bidè",
    "gile": "gilè",
    "pure": "purè",
    "lacche": "lacchè",
    "frappe": "frappè",
    "ahime": "ahimè",
    "ohime": "ohimè",
    "noie": "noiè",
}

_UNACCENTED_TRUNCATED_MAP: dict[str, str] = {
    # Conjunctions / adverbs / interjections / pronouns
    "perche": "perché",
    "poiche": "poiché",
    "finche": "finché",
    "affinche": "affinché",
    "benche": "benché",
    "nonche": "nonché",
    "anziche": "anziché",
    "giacche": "giacché",
    "sicche": "sicché",
    "cosicche": "cosicché",
    "dacche": "dacché",
    "fuorche": "fuorché",
    "macche": "macché",
    "cioe": "cioè",
    "piu": "più",
    "giu": "giù",
    "laggiu": "laggiù",
    "lassu": "lassù",
    "gia": "già",
    "puo": "può",
    "cio": "ciò",
    "cosi": "così",
    "caffe": "caffè",
    # Days of week
    "lunedi": "lunedì",
    "martedi": "martedì",
    "mercoledi": "mercoledì",
    "giovedi": "giovedì",
    "venerdi": "venerdì",
    # Compound numbers in -tre
    "ventitre": "ventitré",
    "trentatre": "trentatré",
    "quarantatre": "quarantatré",
    "cinquantatre": "cinquantatré",
    "sessantatre": "sessantatré",
    "settantatre": "settantatré",
    "ottantatre": "ottantatré",
    "novantatre": "novantatré",
    "centotre": "centotré",
    # Explicit nouns in -tà / -tù
    "prosperita": "prosperità",
    "citta": "città",
    "realta": "realtà",
    "liberta": "libertà",
    "verita": "verità",
    "qualita": "qualità",
    "quantita": "quantità",
    "societa": "società",
    "attivita": "attività",
    "difficolta": "difficoltà",
    "possibilita": "possibilità",
    "capacita": "capacità",
    "velocita": "velocità",
    "autorita": "autorità",
    "umanita": "umanità",
    "felicita": "felicità",
    "opportunita": "opportunità",
    "responsabilita": "responsabilità",
    "sensibilita": "sensibilità",
    "insensibilita": "insensibilità",
    "comunita": "comunità",
    "identita": "identità",
    "novita": "novità",
    "onesta": "onestà",
    "bonta": "bontà",
    "volonta": "volontà",
    "pieta": "pietà",
    "carita": "carità",
    "poverta": "povertà",
    "dignita": "dignità",
    "universita": "università",
    "facolta": "facoltà",
    "umilta": "umiltà",
    "nobilta": "nobiltà",
    "fedelta": "fedeltà",
    "crudelta": "crudeltà",
    "lealta": "lealtà",
    "antichita": "antichità",
    "pubblicita": "pubblicità",
    "semplicita": "semplicità",
    "elettricita": "elettricità",
    "entita": "entità",
    "priorita": "priorità",
    "serenita": "serenità",
    "sanita": "sanità",
    "vanita": "vanità",
    "proprieta": "proprietà",
    "varieta": "varietà",
    "sobrieta": "sobrietà",
    "serieta": "serietà",
    "sazieta": "sazietà",
    "notorieta": "notorietà",
    "ovvieta": "ovvietà",
    "ebrieta": "ebrietà",
    "ansieta": "ansietà",
    "continuita": "continuità",
    "ambiguita": "ambiguità",
    "assiduita": "assiduità",
    "ingenuita": "ingenuità",
    "equita": "equità",
    "ubiquita": "ubiquità",
    "perpetuita": "perpetuità",
    "superfluita": "superfluità",
    "longevita": "longevità",
    "brevita": "brevità",
    "gioventu": "gioventù",
    "servitu": "servitù",
    "virtu": "virtù",
    "schiavitu": "schiavitù",
    "tribu": "tribù",
}

_ITA_SUFFIX_EXCLUSIONS = frozenset({
    "abilita", "disabilita", "riabilita", "stabilita", "ristabilita",
    "visita", "esita", "transita", "necessita", "parassita", "inquisita", "requisita",
    "recita", "eccita", "suscita", "resuscita", "nascita", "rinascita", "uscita", "riuscita",
    "crescita", "ricrescita", "decrescita", "illecita", "sollecita", "esplicita", "implicita", "tacita",
    "salita", "risalita", "assalita", "pulita", "ripulita", "avvilita", "incivilita",
    "indebolita", "fallita", "bollita", "solita", "insolita", "abolita", "demolita",
    "finita", "infinita", "definita", "indefinita", "rifinita", "unita", "riunita", "munita",
    "punita", "fornita", "rifornita", "svanita", "schernita", "ammonita", "incognita",
    "evita", "invita", "lievita", "gravita", "servita", "asservita", "avvita", "svita",
    "quieta", "inquieta", "gratuita", "fortuita", "circuita", "intuita",
    "riferita", "preferita", "trasferita", "differita", "conferita", "favorita",
    "chiarita", "smarrita", "ferita", "guarita", "merita", "eredita", "facilita", "limita", "agita", "imita",
})

_SAFE_TRUNCATED_SUFFIX_RE = re.compile(
    r"^(?:[a-z]{3,}(?:[ai]bilit|ivit|osit|rsit|nsit|icit|alit|rnit)|(?:etern|fratern|matern|patern|modern|immens|seren|curios|generos|divers|intens|creativ|produttiv|passiv|positiv|negativ|sensitiv|oggettiv|soggettiv|relativ|competitiv|connettiv|personal|mental|brutal|neutral|original|fragil|util|ostil|steril|affidabil|disponibil|compatibil|probabil|sostenibil|visibil|accessibil|flessibil|vulnerabil|credibil|incredibil|irresistibil|inevitabil|responsabil|possibil))a$"
)

_PAIRED_SINGLE_QUOTE_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[\"«]))'((?:(?<=[A-Za-zÀ-ÿ])'(?=[A-Za-zÀ-ÿ])|[^'\n]){1,160}?[A-Za-zÀ-ÿ])'(?=$|[\s)\].,!?;:»\"])"
)

_SPACED_ELISION_RE = re.compile(
    r"\b(?:(l)\s+(hai|ho|ha|hanno|altra|altro|anno|età|eta|ora|idea|aria|acqua|alba|anima|arte|erba|"
    r"estate|isola|ombra|opera|onda|oro|uomo|ultima|ultimo|unica|unico|insensibilità|insensibilita|8|11|otto|undici)|"
    r"(un)\s+(altra|ora|idea|anima|estate|isola|opera|ombra|unica|ultima)|"
    r"(quest)\s+(anno|estate|ora|ultima|ultimo|oggi|uomo|altro|altra|idea))\b",
    re.IGNORECASE,
)

_ELIDED_E_RE = re.compile(r"\b(c|cos|dov|com|qual|quant|n)['’]e['’]?\b", re.IGNORECASE)
_META_AFTER_PREP_RE = re.compile(
    r"\b(?:a|per|da|di|oltre|quasi|circa|almeno)\s+(meta)\b",
    re.IGNORECASE,
)
_META_BEFORE_NOUN_RE = re.compile(
    r"\b(meta)\s+(?:del|dello|della|dei|degli|delle|di|strada|prezzo|pomeriggio|mattina|mattinata|"
    r"giornata|serata|notte|nottata|settimana|mese|anno|secolo|campo|gara|percorso|classifica|"
    r"tempo|opera|lavoro|dose|bicchiere|bottiglia|giorno|costo|stipendio|vita|cammino)\b",
    re.IGNORECASE,
)
_BOTANICAL_PERO_PRE_RE = re.compile(
    r"(?:^|\b)(?:il|un|questo|quel|quello|del|al|dal|sul|nel|albero\s+di|pianta\s+di|legno\s+di|rami\s+del|foglie\s+del|frutti\s+del)\s+$",
    re.IGNORECASE,
)
_PERO_WORD_RE = re.compile(r"\bpero\b", re.IGNORECASE)
_CORREL_NE_RE = re.compile(r"\b(ne)\s+((?:(?!\bne\b|[.,!?;:\n])\S+\s+){1,4})(ne)\b", re.IGNORECASE)
_NON_E_RE = re.compile(r"\b(non)\s+(e)\b", re.IGNORECASE)
_CLITIC_E_PARTICIPLE_RE = re.compile(
    r"\b(si|mi|ti|ci|vi)\s+(e)(?=\s+[a-zà-ÿ]+(?:ato|ata|ati|ate|uto|uta|uti|ute|ito|ita|iti|ite|"
    r"to|ta|ti|te|so|sa|si|se|vero|falso|pronto|pronta|stato|stata|fermato|fermata)\b)",
    re.IGNORECASE,
)
_E_CHE_RE = re.compile(
    r"\b(problema|verità|verita|fatto|bello|brutto|meglio|peggio|vero|certo|chiaro|grande|piccolo|"
    r"buono|importante|diverso|simile|difficile|facile|possibile|impossibile|strano|giusto|normale)\s+(e)\s+(che)\b",
    re.IGNORECASE,
)
_PREDICATE_E_RE = re.compile(
    r"\b(però|pero|tuttavia|comunque|forse|magari|adesso|ora|quest['’]anno|l['’]altro|anno|processo|"
    r"risultato|sistema|modello|motore|testo|file|libro|film|giorno|tempo|lavoro|progetto|punto|caso|"
    r"modo|mondo|posto|valore|livello|numero|prezzo|peso|costo|effetto|motivo|resto|cielo|mare|sole|"
    r"treno|cancello|custode|temperatura|casa|storia|vita|cosa|idea|scelta|risposta|domanda|frase|"
    r"parola|voce|gente|città|citta|qualità|qualita|velocità|velocita|media|cifra|distanza|durata|pressione)\s+(e)\s+"
    r"(vero|falso|giusto|sbagliato|diverso|uguale|difficile|facile|importante|pronto|pronta|bello|bella|"
    r"brutto|brutta|lento|veloce|rapido|alto|basso|chiaro|buono|cattivo|pieno|vuoto|aperto|chiuso|"
    r"finito|iniziato|possibile|impossibile|necessario|normale|strano|incredibile|utile|inutile|"
    r"passato|passata|sceso|scesa|salito|salita|cresciuto|cresciuta|diminuito|diminuita|rimasto|rimasta|"
    r"riuscito|riuscita|tornato|tornata|venuto|venuta|caduto|caduta|successo|capitato|migliorato|"
    r"peggiorato|cambiato|aumentato|calato|entrato|entrata|uscito|uscita|nato|nata|morto|morta|"
    r"molto|troppo|abbastanza|davvero|veramente|poco|ancora|già|gia|sempre)\b",
    re.IGNORECASE,
)
_START_E_PRED_RE = re.compile(
    r"(?:^|(?<=[.!?]\s))(E)\s+(vero|falso|giusto|sbagliato|chiaro|possibile|impossibile|necessario|pronto|pronta|stato|stata)\b"
)


def sanitize_italian_accents(text: str) -> str:
    """Repair missing/apostrophe-substituted Italian accents and disambiguate common homographs.

    Handles LLM/ASCII text quirks (``meta'``, ``prosperita'``, ``fermato a meta`` vs
    ``raggiunto la meta``, ``non e``, ``si e fermato``, ``ne ... ne ...``, spaced elisions)
    while preserving true Italian apocopes (``un po'``, ``a mo'``, ``va'``, ``fa'``, ``sta'``),
    paired single quotes (``'raggiunto la meta'``), control tags and URLs.
    """
    if not text:
        return ""

    out = unicodedata.normalize("NFC", text)
    out, protected = _stash_spans(out, _PROTECTED_SPAN_RE)
    # Normalise curly apostrophes attached to words
    out = out.replace("\u2019", "'").replace("\u2018", "'")

    # 1. Reattach common spaced elisions (e.g. "l hai" -> "l'hai", "quest anno" -> "quest'anno")
    def _reattach_elision(m: re.Match[str]) -> str:
        pairs = ((1, 2), (3, 4), (5, 6))
        for g1, g2 in pairs:
            if m.group(g1) is not None:
                return f"{m.group(g1)}'{m.group(g2)}"
        return m.group(0)

    out = _SPACED_ELISION_RE.sub(_reattach_elision, out)

    # 2. Protect closing quotes on paired single-quoted spans so "'raggiunto la meta'" stays intact
    quote_close_positions: set[int] = set()
    for qm in _PAIRED_SINGLE_QUOTE_RE.finditer(out):
        quote_close_positions.add(qm.end() - 1)

    # Convert trailing vowel + apostrophe accents (meta' -> metà, e' -> è, perche' -> perché)
    apostrophe_word_re = re.compile(r"\b([A-Za-z]+)'")

    def _replace_trailing_apostrophe(m: re.Match[str]) -> str:
        apos_idx = m.end() - 1
        if apos_idx in quote_close_positions:
            return m.group(0)
        word = m.group(1)
        low = word.lower()
        if low in _TRUE_APOCOPES:
            return m.group(0)
        if low in _ACUTE_APOSTROPHE_WORDS:
            return _match_case(word, _ACUTE_APOSTROPHE_WORDS[low])
        if low in _GRAVE_E_APOSTROPHE_WORDS:
            return _match_case(word, _GRAVE_E_APOSTROPHE_WORDS[low])
        if len(low) >= 4 and low.endswith("che"):
            return _match_case(word, low[:-1] + "é")
        if len(low) >= 6 and low.endswith("tre") and low not in ("mentre", "oltre", "altre", "nostre", "vostre", "quattre"):
            return _match_case(word, low[:-1] + "é")
        if len(low) < 2:
            return m.group(0)
        last = low[-1]
        vowel_map = {"a": "à", "e": "è", "i": "ì", "o": "ò", "u": "ù"}
        if last in vowel_map:
            return _match_case(word, low[:-1] + vowel_map[last])
        return m.group(0)

    out = apostrophe_word_re.sub(_replace_trailing_apostrophe, out)

    # Repair elided e' after apostrophe (c'e', cos'e, dov'e, n'e)
    out = _ELIDED_E_RE.sub(lambda m: f"{m.group(1)}'è", out)

    # 3. Restore missing accents on unambiguously truncated Italian words
    word_re = re.compile(r"\b([A-Za-z]+)\b")

    def _restore_unaccented(m: re.Match[str]) -> str:
        word = m.group(1)
        low = word.lower()
        if low in _UNACCENTED_TRUNCATED_MAP:
            return _match_case(word, _UNACCENTED_TRUNCATED_MAP[low])
        if len(low) >= 7 and low.endswith("a") and low not in _ITA_SUFFIX_EXCLUSIONS:
            if _SAFE_TRUNCATED_SUFFIX_RE.match(low):
                return _match_case(word, low[:-1] + "à")
        return word

    out = word_re.sub(_restore_unaccented, out)

    # 4. Contextual disambiguation for Italian homographs
    # 4a. meta vs metà ("fermato a meta" / "meta dei presenti" vs "raggiunto la meta")
    out = _META_AFTER_PREP_RE.sub(
        lambda m: m.group(0)[: m.start(1) - m.start()] + _match_case(m.group(1), "metà"),
        out,
    )
    out = _META_BEFORE_NOUN_RE.sub(
        lambda m: _match_case(m.group(1), "metà") + m.group(0)[m.end(1) - m.start() :],
        out,
    )

    # 4b. pero vs però (preserve botanical "il pero", "un pero", "albero di pero")
    def _replace_pero(m: re.Match[str]) -> str:
        prefix = out[: m.start()]
        if _BOTANICAL_PERO_PRE_RE.search(prefix):
            return m.group(0)
        return _match_case(m.group(0), "però")

    out = _PERO_WORD_RE.sub(_replace_pero, out)

    # 4c. Correlative "ne ... ne ..." -> "né ... né ..."
    for _ in range(3):
        updated = _CORREL_NE_RE.sub(
            lambda m: f"{_match_case(m.group(1), 'né')} {m.group(2)}{_match_case(m.group(3), 'né')}",
            out,
        )
        if updated == out:
            break
        out = updated

    # 4d. Safe copular/auxiliary "e" -> "è"
    out = _NON_E_RE.sub(lambda m: f"{m.group(1)} è", out)
    out = _CLITIC_E_PARTICIPLE_RE.sub(lambda m: f"{m.group(1)} è", out)
    out = _E_CHE_RE.sub(lambda m: f"{m.group(1)} è {m.group(3)}", out)
    out = _PREDICATE_E_RE.sub(lambda m: f"{m.group(1)} è {m.group(3)}", out)
    out = _START_E_PRED_RE.sub(lambda m: f"È {m.group(2)}", out)

    return _restore_spans(out, protected)


_IT_UNIT_NAMES: dict[str, tuple[str, str]] = {
    "kg": ("chilo", "chili"),
    "g": ("grammo", "grammi"),
    "mg": ("milligrammo", "milligrammi"),
    "km": ("chilometro", "chilometri"),
    "cm": ("centimetro", "centimetri"),
    "mm": ("millimetro", "millimetri"),
    "m": ("metro", "metri"),
    "ml": ("millilitro", "millilitri"),
    "l": ("litro", "litri"),
    "gradi": ("grado", "gradi"),
    "secondi": ("secondo", "secondi"),
    "minuti": ("minuto", "minuti"),
    "ore": ("ora", "ore"),
    "giorni": ("giorno", "giorni"),
    "mesi": ("mese", "mesi"),
    "anni": ("anno", "anni"),
    "chili": ("chilo", "chili"),
    "metri": ("metro", "metri"),
    "litri": ("litro", "litri"),
    "centimetri": ("centimetro", "centimetri"),
    "millimetri": ("millimetro", "millimetri"),
    "chilometri": ("chilometro", "chilometri"),
    "euro": ("euro", "euro"),
    "dollari": ("dollaro", "dollari"),
    "milioni": ("milione", "milioni"),
    "miliardi": ("miliardo", "miliardi"),
}

_IT_FEMININE_HALF_UNITS = frozenset({"ore"})

_IT_HALF_UNIT_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[\"':,]))(-?)(\d+(?:\.\d{3})*),5\s*"
    r"(kg|g|mg|km|cm|mm|m|ml|l|gradi|secondi|minuti|ore|giorni|mesi|anni|chili|metri|"
    r"litri|centimetri|millimetri|chilometri|euro|dollari|milioni|miliardi)\b",
    re.IGNORECASE,
)
_IT_DIMENSIONS_RE = re.compile(
    r"\b(\d+)\s*[xX×]\s*(\d+)\s*(mm|cm|m|km|kg|g|ml|l)?\b"
)
_TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
# 2026-11-15: orario italiano scritto col punto, solo minuti non ambigui
_IT_DOT_TIME_RE = re.compile(r"(?<![\d.,])([01]?\d|2[0-3])\.(00|15|30|45)(?![\d.,])")
# 2026-11-15: "1° posto" e' un ordinale, non una temperatura
_ORDINAL_DEGREE_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s*°\s*(?=(?:in\s+|al\s+|alla\s+|del\s+|di\s+)?(?:posto|posti|luogo|"
    r"classific|anno|volume|pagina|capitolo|piano|comma|articolo|secolo|elementare|mondo))",
    re.IGNORECASE,
)
# 2026-11-15: le porte si leggono cifra per cifra, non come numeri
_PORT_RE = re.compile(r"\b(porta|-p)\s+(\d{2,5})\b")
_PERCENT_RE = re.compile(r"(?:(?<=^)|(?<=[\s(\[\"']))(-?\d+(?:[.,]\d+)?)\s*%")
_TEMP_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[\"':,]))(-?\d+(?:[.,]\d+)?)\s*°\s*([CF])?(?=$|[\s)\].,!?;:»\"'])"
)
_EURO_RE = re.compile(
    r"(?:€\s*(-?\d{1,3}(?:\.\d{3})*|-?\d+)(?:[.,](\d{1,2}))?\b"
    r"|\b(-?\d{1,3}(?:\.\d{3})*|-?\d+)(?:[.,](\d{1,2}))?\s*(?:€|euro\b))",
    re.IGNORECASE,
)
_IT_THOUSANDS_RE = re.compile(r"(?<![A-Za-z\d.])(\d{1,3}(?:\.\d{3})+)(?![\d.])")
_IT_DECIMAL_COMMA_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[\"':,]))(-?)(\d+),(\d+)(?=$|[\s)\].,!?;:»\"'])"
)
_IT_DECIMAL_DOT_RE = re.compile(r"(?<![A-Za-z\d.])(\d+)\.(\d{1,2})(?![A-Za-z\d.])")
_IT_UNIT_AFTER_INT_RE = re.compile(
    r"\b(\d+)\s*(km/h|kg|mg|km|cm|mm|ml|g|m)(?=$|[\s)\].,!?;:»\"'])",
    re.IGNORECASE,
)
_NEGATIVE_INT_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[\"':,]))-(\d{1,12})(?=$|[\s)\].,!?;:»\"'])"
)
_STANDALONE_INT_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[\"':/«]))(\d{1,12})(?=$|[\s)\].,!?;:»\"'\-/])"
)


_IT_ORDINALS = {
    1: "primo", 2: "secondo", 3: "terzo", 4: "quarto", 5: "quinto", 6: "sesto",
    7: "settimo", 8: "ottavo", 9: "nono", 10: "decimo", 11: "undicesimo",
    12: "dodicesimo", 13: "tredicesimo", 14: "quattordicesimo", 15: "quindicesimo",
    16: "sedicesimo", 17: "diciassettesimo", 18: "diciottesimo", 19: "diciannovesimo",
    20: "ventesimo", 30: "trentesimo", 40: "quarantesimo", 50: "cinquantesimo",
    60: "sessantesimo", 70: "settantesimo", 80: "ottantesimo", 90: "novantesimo",
}


def _it_ordinal(n: int) -> str:
    """Ordinale italiano per 1..99: copre 1-20 e le decine; oltre resta il numero in cifre."""
    if n in _IT_ORDINALS:
        return _IT_ORDINALS[n]
    if 21 <= n <= 99:
        dec, unit = divmod(n, 10)
        base = _IT_ORDINALS.get(dec * 10, "")
        u = _IT_ORDINALS.get(unit, "")
        if unit == 1:
            return base[:-1] + "unesimo"      # ventunesimo
        if unit == 3:
            return base[:-1] + "reesimo"      # ventitreesimo
        return base[:-1] + u                  # ventiduesimo, ventottesimo...
    return str(n)


def _expand_decimal_digits_it(frac: str) -> str:
    if len(frac) > 3 or frac.startswith("0"):
        return " ".join(_it_int_to_words(int(ch)) for ch in frac)
    return _it_int_to_words(int(frac))


def normalize_numbers_and_symbols(text: str, language: str = "it") -> str:
    """Expand numbers, times, decimals, units, and common symbols into speakable words.

    Supports Italian natively (matching `feedback_corpus_accenti_numeri_it.txt`) and falls
    back to `num2words` for English and other supported languages.
    """
    if not text:
        return ""

    out, protected = _stash_spans(text, _PROTECTED_SPAN_RE)
    lang = (language or "it").strip().lower().split("-")[0]

    if lang not in ("it", "ita", "italian"):
        # English / generic path via num2words
        def _en_time(m: re.Match[str]) -> str:
            hh, mm = int(m.group(1)), m.group(2)
            hh_w = _int_to_words(hh, lang)
            if mm == "00":
                return hh_w
            mm_val = int(mm)
            mm_w = f"oh {_int_to_words(mm_val, lang)}" if mm.startswith("0") else _int_to_words(mm_val, lang)
            return f"{hh_w} {mm_w}"

        out = _TIME_RE.sub(_en_time, out)
        out = re.sub(
            r"(?:(?<=^)|(?<=[\s(\[\"']))(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*%",
            lambda m: f"{_en_number_str(m.group(1), lang)} percent",
            out,
        )
        out = re.sub(
            r"\b(\d{1,3}(?:,\d{3})+)\b",
            lambda m: _int_to_words(int(m.group(1).replace(",", "")), lang),
            out,
        )
        out = re.sub(
            r"(?<![A-Za-z\d.])(-?\d+)\.(\d+)(?![A-Za-z\d.])",
            lambda m: _en_number_str(f"{m.group(1)}.{m.group(2)}", lang),
            out,
        )
        out = _NEGATIVE_INT_RE.sub(lambda m: f"minus {_int_to_words(int(m.group(1)), lang)}", out)
        out = _STANDALONE_INT_RE.sub(
            lambda m: _int_to_words(int(m.group(1)), lang),
            out,
        )
        return _restore_spans(out, protected)

    # --- Italian expansion path ---
    # 1. Dimensions: "40 x 30 cm" -> "quaranta per trenta centimetri"
    def _sub_dims(m: re.Match[str]) -> str:
        a_w = _it_int_to_words(int(m.group(1)))
        b_num = int(m.group(2))
        b_w = _it_int_to_words(b_num)
        unit_raw = (m.group(3) or "").lower()
        if not unit_raw:
            # 2026-11-15: senza spazio finale "3x4 fa" diventava "tre per quattrofa"
            return f"{a_w} per {b_w} "
        sing, plur = _IT_UNIT_NAMES.get(unit_raw, (unit_raw, unit_raw))
        unit_w = sing if b_num == 1 else plur
        return f"{a_w} per {b_w} {unit_w}"

    out = _IT_DIMENSIONS_RE.sub(_sub_dims, out)

    # 2. Times: "14:30" -> "quattordici e trenta"
    def _sub_time(m: re.Match[str]) -> str:
        hh, mm_str = int(m.group(1)), m.group(2)
        hh_w = _it_int_to_words(hh)
        if mm_str == "00":
            return hh_w
        mm_val = int(mm_str)
        if mm_str.startswith("0"):
            return f"{hh_w} e zero {_it_int_to_words(mm_val)}"
        return f"{hh_w} e {_it_int_to_words(mm_val)}"

    out = _TIME_RE.sub(_sub_time, out)

    # 2b. Orari con il punto: "9.00" -> "nove", "17.45" -> "diciassette e quarantacinque"
    def _sub_dot_time(m: re.Match[str]) -> str:
        hh, mm_str = int(m.group(1)), m.group(2)
        hh_w = _it_int_to_words(hh)
        if mm_str == "00":
            return hh_w
        return f"{hh_w} e {_it_int_to_words(int(mm_str))}"

    out = _IT_DOT_TIME_RE.sub(_sub_dot_time, out)

    # 2c. Ordinali: "1° posto" -> "primo posto" (la temperatura ha C/F o sta da sola)
    # 2026-11-15: serve lo spazio, altrimenti "1° posto" diventa "primoposto"
    out = _ORDINAL_DEGREE_RE.sub(lambda m: _it_ordinal(int(m.group(1))) + " ", out)

    # 3. Half-units with ,5: "2,5 kg" -> "due chili e mezzo", "-3,5 gradi" -> "meno tre gradi e mezzo"
    def _sub_half_unit(m: re.Match[str]) -> str:
        neg, int_part_s, unit_raw = m.group(1), m.group(2).replace(".", ""), m.group(3).lower()
        val = int(int_part_s)
        sing, plur = _IT_UNIT_NAMES.get(unit_raw, (unit_raw, unit_raw))
        is_fem = unit_raw in _IT_FEMININE_HALF_UNITS
        half_w = "mezza" if is_fem else "mezzo"
        if val == 1:
            int_w = "un'" if is_fem else "un"
            unit_w = sing
            joined = f"{int_w}{unit_w}" if int_w.endswith("'") else f"{int_w} {unit_w}"
        else:
            int_w = _it_int_to_words(val)
            unit_w = plur
            joined = f"{int_w} {unit_w}"
        prefix = "meno " if neg else ""
        return f"{prefix}{joined} e {half_w}"

    out = _IT_HALF_UNIT_RE.sub(_sub_half_unit, out)

    # 4. Percentages: "12%" / "12,5%" -> "dodici per cento"
    def _sub_pct(m: re.Match[str]) -> str:
        raw_num = m.group(1)
        num_w = _it_number_token_to_words(raw_num)
        return f"{num_w} per cento"

    out = _PERCENT_RE.sub(_sub_pct, out)

    # 5. Temperatures / degrees: "36,6°" / "20°C" / "-3°"
    def _sub_temp(m: re.Match[str]) -> str:
        raw_num, scale = m.group(1), (m.group(2) or "").upper()
        num_w = _it_number_token_to_words(raw_num)
        unit_w = "grado" if raw_num in ("1", "-1") else "gradi"
        if scale == "C":
            return f"{num_w} {unit_w} Celsius"
        if scale == "F":
            return f"{num_w} {unit_w} Fahrenheit"
        return f"{num_w} {unit_w}"

    out = _TEMP_RE.sub(_sub_temp, out)

    # 6. Currency Euro (€)
    def _sub_euro(m: re.Match[str]) -> str:
        int_s = (m.group(1) if m.group(1) is not None else m.group(3)).replace(".", "")
        cents = m.group(2) if m.group(1) is not None else m.group(4)
        base_w = _it_int_to_words(int(int_s))
        if cents:
            c_val = int(cents)
            if c_val == 0:
                return f"{base_w} euro"
            # 15/12/2026: i soldi piccoli si dicono all'italiana — 3,50 € -> "tre e cinquanta".
            # Sopra i 999 euro resta la forma distesa ("milleduecento euro e cinquanta centesimi").
            if abs(int(int_s)) < 1000:
                return f"{base_w} e {_it_int_to_words(c_val)}"
            c_word = "centesimo" if c_val == 1 else "centesimi"
            return f"{base_w} euro e {_it_int_to_words(c_val)} {c_word}"
        return f"{base_w} euro"

    out = _EURO_RE.sub(_sub_euro, out)

    # 6b. Porte: "porta 8123" -> "porta otto uno due tre"
    out = _PORT_RE.sub(
        lambda m: m.group(1) + " " + " ".join(_it_int_to_words(int(c)) for c in m.group(2)),
        out,
    )

    # 7. Thousands formatted with dots: "1.250" -> "milleduecentocinquanta"
    out = _IT_THOUSANDS_RE.sub(lambda m: _it_int_to_words(int(m.group(1).replace(".", ""))), out)

    # 8. Standalone negative and positive decimals with comma: "-3,5" -> "meno tre virgola cinque"
    def _sub_dec_comma(m: re.Match[str]) -> str:
        neg, int_s, frac_s = m.group(1), m.group(2), m.group(3)
        prefix = "meno " if neg else ""
        return f"{prefix}{_it_int_to_words(int(int_s))} virgola {_expand_decimal_digits_it(frac_s)}"

    out = _IT_DECIMAL_COMMA_RE.sub(_sub_dec_comma, out)

    # 9. Dot decimals (1-2 digits, e.g. 36.6)
    out = _IT_DECIMAL_DOT_RE.sub(
        lambda m: f"{_it_int_to_words(int(m.group(1)))} virgola {_expand_decimal_digits_it(m.group(2))}",
        out,
    )

    # 10. Numbers followed by units ("10 kg", "50 km/h", "5 g")
    def _sub_unit_int(m: re.Match[str]) -> str:
        val = int(m.group(1))
        unit_raw = m.group(2).lower()
        val_w = _it_int_to_words(val)
        if unit_raw == "km/h":
            return f"{val_w} chilometri orari"
        sing, plur = _IT_UNIT_NAMES.get(unit_raw, (unit_raw, unit_raw))
        return f"{val_w} {sing if val == 1 else plur}"

    out = _IT_UNIT_AFTER_INT_RE.sub(_sub_unit_int, out)

    # 11. Negative integers ("-5" -> "meno cinque", never hyphenated "tts-1")
    out = _NEGATIVE_INT_RE.sub(lambda m: f"meno {_it_int_to_words(int(m.group(1)))}", out)

    # 12. Remaining standalone integers ("1997", "20", "3500", "L'8")
    def _sub_standalone_int(m: re.Match[str]) -> str:
        raw = m.group(1)
        if len(raw) > 1 and raw.startswith("0"):
            return " ".join(_it_int_to_words(int(ch)) for ch in raw)
        return _it_int_to_words(int(raw))

    out = _STANDALONE_INT_RE.sub(_sub_standalone_int, out)

    return _restore_spans(out, protected)


def _it_number_token_to_words(raw: str) -> str:
    neg = raw.startswith("-")
    s = raw[1:] if neg else raw
    prefix = "meno " if neg else ""
    if "," in s:
        i_s, f_s = s.split(",", 1)
        return f"{prefix}{_it_int_to_words(int(i_s.replace('.', '')))} virgola {_expand_decimal_digits_it(f_s)}"
    if "." in s and not _IT_THOUSANDS_RE.fullmatch(s):
        i_s, f_s = s.split(".", 1)
        return f"{prefix}{_it_int_to_words(int(i_s))} virgola {_expand_decimal_digits_it(f_s)}"
    return f"{prefix}{_it_int_to_words(int(s.replace('.', '')))}"


def _en_number_str(raw: str, language: str) -> str:
    cleaned = raw.replace(",", "")
    try:
        from num2words import num2words

        if "." in cleaned:
            val = float(cleaned)
            return str(num2words(val, lang=language))
        return str(num2words(int(cleaned), lang=language))
    except Exception:
        return raw


# ── abbreviazioni italiane (15/12/2026) ─────────────────────────────
# Dalla pipeline VITS di coqui-tts 0.28 (TTS/tts/utils/text/italian/abbreviations.py,
# PR #533 idiap/coqui-ai-TTS): sig. -> signor, dott. -> dottore, ecc. -> eccetera ...
# La lista e' quella che i cleaner VITS usano davvero (abbreviations_it, non la aggressive).
# Il punto finale resta attaccato ("dottore. Bianchi"): su XTTS lo mangia l'unpunctuate.
_ABBREV_END = r"(?=\s|$|[,.;:\)\]\}!?])"


def _abbrev_rx(pattern: str):
    return re.compile(pattern, re.IGNORECASE)


_IT_ABBREV = [
    # --- Courtesy / correspondence
    (_abbrev_rx(r"\bspett\.?\s*(?:le\.?)?\b" + _ABBREV_END), "spettabile"),
    (_abbrev_rx(r"\begr\.?\b" + _ABBREV_END), "egregio"),
    (_abbrev_rx(r"\bgent\.?\s*mo\.?\b" + _ABBREV_END), "gentilissimo"),
    (_abbrev_rx(r"\bgent\.?\s*ma\.?\b" + _ABBREV_END), "gentilissima"),
    (_abbrev_rx(r"\bill\.?\s*mo\.?\b" + _ABBREV_END), "illustrissimo"),
    (_abbrev_rx(r"\bill\.?\s*ma\.?\b" + _ABBREV_END), "illustrissima"),
    (_abbrev_rx(r"\batt\.?\b" + _ABBREV_END), "attenzione"),
    (_abbrev_rx(r"\bc\.?\s*a\.?\b" + _ABBREV_END), "cortese attenzione"),  # often "alla c.a."
    # --- People / titles / professions
    (_abbrev_rx(r"\bsig\.?" + _ABBREV_END), "signor"),
    (_abbrev_rx(r"\bsig\.?\s*ra\.?" + _ABBREV_END), "signora"),
    (_abbrev_rx(r"\bsig\.?\s*na\.?" + _ABBREV_END), "signorina"),
    (_abbrev_rx(r"\bsigg\.?" + _ABBREV_END), "signori"),
    (_abbrev_rx(r"\bdott\.?\b" + _ABBREV_END), "dottore"),
    (_abbrev_rx(r"\bdott\.?\s*ssa\.?\b" + _ABBREV_END), "dottoressa"),
    (_abbrev_rx(r"\bprof\.?\b" + _ABBREV_END), "professore"),
    (_abbrev_rx(r"\bprof\.?\s*ssa\.?\b" + _ABBREV_END), "professoressa"),
    (_abbrev_rx(r"\bing\.?\b" + _ABBREV_END), "ingegnere"),
    (_abbrev_rx(r"\barch\.?\b" + _ABBREV_END), "architetto"),
    (_abbrev_rx(r"\bavv\.?\b" + _ABBREV_END), "avvocato"),
    (_abbrev_rx(r"\bgeom\.?\b" + _ABBREV_END), "geometra"),
    (_abbrev_rx(r"\brag\.?\b" + _ABBREV_END), "ragioniere"),
    (_abbrev_rx(r"\bcomm\.?\b" + _ABBREV_END), "commercialista"),
    (_abbrev_rx(r"\bdott\.?\s*comm\.?\b" + _ABBREV_END), "dottore commercialista"),
    # --- Generic shorthand / Latin-ish
    (_abbrev_rx(r"\becc\.?\b" + _ABBREV_END), "eccetera"),
    (_abbrev_rx(r"\betc\.?\b" + _ABBREV_END), "eccetera"),
    (_abbrev_rx(r"\bes\.?\b" + _ABBREV_END), "per esempio"),
    (_abbrev_rx(r"\bp\.?\s*es\.?\b" + _ABBREV_END), "per esempio"),
    (_abbrev_rx(r"\bad\.?\s*es\.?\b" + _ABBREV_END), "ad esempio"),
    (_abbrev_rx(r"\bcioe\.?\b" + _ABBREV_END), "cioè"),
    (_abbrev_rx(r"\boss\.?\b" + _ABBREV_END), "ossia"),
    (_abbrev_rx(r"\bcfr\.?\b" + _ABBREV_END), "confronta"),
    (_abbrev_rx(r"\bvd\.?\b" + _ABBREV_END), "vedi"),
    (_abbrev_rx(r"\bvv\.?\b" + _ABBREV_END), "vedi"),
    # --- Document structure / references (useful for academic text)
    (_abbrev_rx(r"\bfig\.?\b" + _ABBREV_END), "figura"),
    (_abbrev_rx(r"\btab\.?\b" + _ABBREV_END), "tabella"),
    (_abbrev_rx(r"\beq\.?\b" + _ABBREV_END), "equazione"),
    (_abbrev_rx(r"\bsez\.?\b" + _ABBREV_END), "sezione"),
    (_abbrev_rx(r"\bsec\.?\b" + _ABBREV_END), "sezione"),
    (_abbrev_rx(r"\bcap\.?\b" + _ABBREV_END), "capitolo"),
    (_abbrev_rx(r"\bpar\.?\b" + _ABBREV_END), "paragrafo"),
    (_abbrev_rx(r"\bapp\.?\b" + _ABBREV_END), "appendice"),
    (_abbrev_rx(r"\bpagg\.?\b" + _ABBREV_END), "pagine"),
    (_abbrev_rx(r"\bpag\.?\b" + _ABBREV_END), "pagina"),
    # --- Identifiers / contact / numbering
    (_abbrev_rx(r"\btel\.?\b" + _ABBREV_END), "telefono"),
    (_abbrev_rx(r"\bcell\.?\b" + _ABBREV_END), "cellulare"),
    (_abbrev_rx(r"\bint\.?\b" + _ABBREV_END), "interno"),
    (_abbrev_rx(r"\bn\.?\b" + _ABBREV_END), "numero"),
    (_abbrev_rx(r"\bnn\.?\b" + _ABBREV_END), "numeri"),
    (_abbrev_rx(r"\bnr\.?\b" + _ABBREV_END), "numero"),
    (_abbrev_rx(r"\bcod\.?\s*fisc\.?\b" + _ABBREV_END), "codice fiscale"),
    (_abbrev_rx(r"\bc\.?\s*f\.?\b" + _ABBREV_END), "codice fiscale"),
    (_abbrev_rx(r"\bp\.?\s*iva\.?\b" + _ABBREV_END), "partita iva"),
    (_abbrev_rx(r"\bpiva\b" + _ABBREV_END), "partita iva"),
    # --- Dates / formal ref (common in letters)
    (_abbrev_rx(r"\bu\.?\s*s\.?\b" + _ABBREV_END), "ultimo scorso"),
    (_abbrev_rx(r"\bp\.?\s*v\.?\b" + _ABBREV_END), "prossimo venturo"),
    # --- Company legal forms (common in names)
    (_abbrev_rx(r"\bs\.?\s*p\.?\s*a\.?\b" + _ABBREV_END), "società per azioni"),
    (_abbrev_rx(r"\bs\.?\s*r\.?\s*l\.?\b" + _ABBREV_END), "società a responsabilità limitata"),
    (_abbrev_rx(r"\bs\.?\s*n\.?\s*c\.?\b" + _ABBREV_END), "società in nome collettivo"),
    (_abbrev_rx(r"\bs\.?\s*a\.?\s*s\.?\b" + _ABBREV_END), "società in accomandita semplice"),
    (_abbrev_rx(r"\bcoop\.?\b" + _ABBREV_END), "cooperativa"),
    (_abbrev_rx(r"\bonlus\b" + _ABBREV_END), "organizzazione non lucrativa di utilità sociale"),
    # --- Months (common in dates)
    (_abbrev_rx(r"\bgen\.?\b" + _ABBREV_END), "gennaio"),
    (_abbrev_rx(r"\bfeb\.?\b" + _ABBREV_END), "febbraio"),
    (_abbrev_rx(r"\bmar\.?\b" + _ABBREV_END), "marzo"),
    (_abbrev_rx(r"\bapr\.?\b" + _ABBREV_END), "aprile"),
    (_abbrev_rx(r"\bmag\.?\b" + _ABBREV_END), "maggio"),
    (_abbrev_rx(r"\bgiu\.?\b" + _ABBREV_END), "giugno"),
    (_abbrev_rx(r"\blug\.?\b" + _ABBREV_END), "luglio"),
    (_abbrev_rx(r"\bago\.?\b" + _ABBREV_END), "agosto"),
    (_abbrev_rx(r"\bset\.?\b" + _ABBREV_END), "settembre"),
    (_abbrev_rx(r"\bott\.?\b" + _ABBREV_END), "ottobre"),
    (_abbrev_rx(r"\bnov\.?\b" + _ABBREV_END), "novembre"),
    (_abbrev_rx(r"\bdic\.?\b" + _ABBREV_END), "dicembre"),
    # --- Web/contact tokens (optional but often helpful in prompts)
    (_abbrev_rx(r"\be-?mail\b" + _ABBREV_END), "email"),
    (_abbrev_rx(r"\bwww\.?\b" + _ABBREV_END), "doppia vu doppia vu doppia vu"),
]

# More aggressive abbreviations


def expand_italian_abbreviations(text: str) -> str:
    """sostituisce le abbreviazioni italiane con la parola intera (sig. -> signor)."""
    for rx, repl in _IT_ABBREV:
        text = rx.sub(repl, text)
    return text


def sanitize_for_tts(
    text: str,
    language: str = "it",
    *,
    normalize_accents: bool = True,
    normalize_numbers: bool = True,
) -> str:
    """Normalizza Unicode NFC, accenti/omografi italiani e numeri/orari/simboli."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    lang = (language or "it").strip().lower().split("-")[0]
    if normalize_accents and lang in ("it", "ita", "italian"):
        out = sanitize_italian_accents(out)
    if normalize_numbers:
        out = normalize_numbers_and_symbols(out, language=lang)
    if lang in ("it", "ita", "italian"):
        out = expand_italian_abbreviations(out)
    return out


def plan(
    text: str,
    max_chunk: int | None = None,
    engine: str | None = None,
    target_chars: int | None = None,
    language: str = "it",
    normalize_accents: bool = True,
    normalize_numbers: bool = True,
    profile: EngineChunkProfile | None = None,
) -> dict:
    """Chunk plan for a caller: chunks with lengths, no synthesis.

    Defaults come from the engine profile (`profile.max_hard`, `profile.target_len`);
    `max_chunk` / `target_chars` override them per request.
    """
    text = sanitize_for_tts(
        text,
        language=language,
        normalize_accents=normalize_accents,
        normalize_numbers=normalize_numbers,
    )
    if profile is None:
        profile = get_profile(engine)
    cap = int(max_chunk) if max_chunk is not None else profile.max_hard
    target = int(target_chars) if target_chars is not None else min(profile.target_len, cap)
    chunks = split_text_prosody(text, target_len=target, max_hard=cap,
                                min_len=min(profile.min_len, cap), engine=engine)
    return {
        "engine": engine,
        "engine_profile": {
            "target_len": profile.target_len,
            "max_hard": profile.max_hard,
            "min_len": profile.min_len,
            "note": profile.note,
        },
        "max_chunk": cap,
        "target_chars": target,
        "total_chars": len(text.strip()),
        "count": len(chunks),
        "chunks": [{"index": i, "chars": len(c), "text": c} for i, c in enumerate(chunks)],
    }
