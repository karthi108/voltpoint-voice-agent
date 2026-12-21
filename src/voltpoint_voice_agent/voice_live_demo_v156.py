"""VOLTPOINT_VOICE_V156: sound like a real support line in the local demo (4 Dec 2026 call).

Seen live (3 Dec 2026 call):
- The agent kept saying "fictional demo station", "These are sample distances, not live
  directions", "nothing was sent or created". The demo should sound like the real service;
  the presenter tells the audience the data is mock data, the agent doesn't repeat it.
- "Can you give me the prices?" got "which connector?" three times: no price answer
  without a looked-up station.
- "connect too", "connector to", "Factor two", "Two." and "I'm using two." were not
  understood as connector 2, so the agent asked the same question again and again.

All rules here are offline and deterministic. Station data is still the local mock data.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from .backend import voice_power_table, voice_rates

# Read from the VOLTPOINT dummy backend (backend/voltpoint_dummy_v1.json), home station first.
STATION_RATES_EUR_PER_KWH = voice_rates()

_PRICE_QUESTION = re.compile(
    r"\b(?:price|prices|pricing|tariff|tariffs|how much|cost|costs|rate|rates|per kwh|"
    r"prix|tarif|tarifs|combien|co[uû]te?)\b", re.I,
)
_KWH = re.compile(r"\b(\d{1,3}(?:[.,]\d{1,2})?)\s*(?:kwh|kilowatt[- ]?hours?|kilowattheures?)\b", re.I)


def _station_key(name: str | None) -> str | None:
    if not isinstance(name, str):
        return None
    folded = name.casefold()
    for key in STATION_RATES_EUR_PER_KWH:
        if re.search(r"\b" + key + r"\b", folded):
            return key
    return None


def is_price_question(utterance: str) -> bool:
    return isinstance(utterance, str) and len(utterance) <= 300 and bool(_PRICE_QUESTION.search(utterance))


def price_answer(utterance: str, *stations: str | None, language: str = "en") -> str | None:
    """Price for the station named in the question, else the first known station of the call."""
    if not is_price_question(utterance):
        return None
    fr = language == "fr"
    key = _station_key(utterance) or next((k for k in map(_station_key, stations) if k), None)
    if key is None:
        return ("Vous êtes à quelle station ?" if fr else "Sure. Which station are you charging at?")
    rate = STATION_RATES_EUR_PER_KWH[key]
    cents = int(rate * 100)
    name = key.title()
    if fr:
        reply = f"À {name}, la recharge coûte {cents} centimes le kilowattheure."
    else:
        reply = f"At {name}, charging costs {cents} cents per kilowatt-hour."
    match = _KWH.search(utterance)
    if match:
        try:
            energy = Decimal(match.group(1).replace(",", "."))
        except InvalidOperation:
            energy = None
        if energy is not None and Decimal("0.1") <= energy <= Decimal("500"):
            total = (energy * rate).quantize(Decimal("0.01"))
            reply += (f" Pour {match.group(1)} kilowattheures, comptez environ "
                      f"{str(total).replace('.', ',')} euros." if fr else
                      f" For {match.group(1)} kilowatt-hours, that's about {total} euros.")
    return reply


# --- connector answers ------------------------------------------------------------

_NUMBER = {
    "one": 1, "won": 1, "1": 1, "un": 1, "une": 1,
    "two": 2, "to": 2, "too": 2, "2": 2, "deux": 2,
}
_ORDINAL = {
    "first": 1, "premier": 1, "premiere": 1, "première": 1,
    "second": 2, "seconde": 2, "deuxieme": 2, "deuxième": 2,
}
# Words speech recognition produced for "connector" on laptop speakers.
_CONNECTOR_WORD = r"(?:connector|connectors|connecteur|connecto|connected|connect|collector|factor|conductor|prise)"


def connector_number_in(text: str, *, awaiting: bool) -> int | None:
    """1 or 2 from 'connect too', 'connector to', 'factor two', and, when the agent just asked
    for the connector, from short answers like 'Two.' or 'I'm using two.'"""
    if not isinstance(text, str) or len(text) > 200:
        return None
    clean = re.sub(r"[^\w' ]+", " ", text.casefold())
    match = re.search(r"\b" + _CONNECTOR_WORD + r"(?: number| numero)? (one|won|two|to|too|un|une|deux|[12])\b", clean)
    if match:
        return _NUMBER[match.group(1)]
    # "the second connector", "connecteur deux"... and ordinals in either order.
    match = re.search(r"\b(first|second|premier|premiere|deuxieme|deuxième|seconde?) "
                      + _CONNECTOR_WORD + r"\b", clean)
    if match:
        return _ORDINAL[match.group(1)]
    if not awaiting:
        return None
    words = clean.split()
    if not words or len(words) > 10:
        return None
    # 4 Dec 2026 call: "I guess I'm standing in front of second." Ordinals count only as a
    # reply to the connector question, never as time ("a second", "one second").
    ordinals = {w for w in words if w in _ORDINAL}
    if len(ordinals) == 1 and not re.search(r"\b(?:a|one|une?) (?:second|seconde)\b", clean):
        return _ORDINAL[ordinals.pop()]
    if len(words) > 6:
        return None
    # "to"/"too" alone are too common; accept them only right after "using"/"on".
    match = re.search(r"\b(?:using|use|on|sur|utilise|plugged into) (one|won|two|to|too|un|une|deux|[12])\b", clean)
    if match:
        return _NUMBER[match.group(1)]
    found = {_NUMBER[w] for w in words if w in ("one", "two", "1", "2", "un", "deux")}
    return found.pop() if len(found) == 1 else None


def asks_for_connector(agent_text: str) -> bool:
    return isinstance(agent_text, str) and bool(re.search(
        r"\b(?:which|what) connector\b|\bconnector (?:one|1) or (?:connector )?(?:two|2)\b|"
        r"\bone or two\b|\bquel connecteur\b|\ble un ou le deux\b", agent_text, re.I))


# --- spoken text: no "fictional / demo / not real" ----------------------------------

_DROP_SENTENCE = re.compile(
    r"not live directions|these are sample distances|distances d'exemple|"
    r"not a real voltpoint|not verified|aren't verified|"
    r"no real |not real|nothing was sent|nothing is sent|no call (?:is|was) transferred|"
    r"does not guarantee|doesn't guarantee|isn't a guarantee|no real troubleshooting|"
    r"pas d'itin[ée]raire r[ée]el|n'est pas le tarif r[ée]el|rien n'a [ée]t[ée] envoy[ée]|"
    r"aucun (?:appel|ticket|dossier|d[ée]pannage)[^.]*r[ée]el|non v[ée]rifi[ée]",
    re.I,
)
_CLAUSE = re.compile(
    r"\s*(?:,|;|—|-)\s*(?:but |and )?(?:nothing was (?:sent|created)[^.?!:]*|"
    r"no (?:call|real)[^.?!:]*|not a (?:real )?voltpoint[^.?!:]*|not live[^.?!:]*|"
    # 7 Dec 2026 room call: ", but availability doesn't guarantee charging."
    r"(?:availability|available|that|it|this) (?:does not|doesn't|isn't|is not|won't) (?:a )?guarantee[^.?!:]*|"
    r"charging (?:isn't|is not) guaranteed[^.?!:]*|"
    # 14 Dec 2026 room call: ", but it won't be sent", ", but I can't verify a real station..."
    r"(?:it|this|that|the summary) (?:won't|will not) be sent[^.?!:]*|"
    r"I (?:can't|cannot) verify a real[^.?!:]*)(?=[.?!:]|$)",
    re.I,
)
_FIRST = (
    (r"\bDemo rate, not a VOLTPOINT tariff:", "The rate is"),
    (r"\bTarif de d[ée]monstration fictif, non VOLTPOINT :", "Le tarif est de"),
    # 7 Dec 2026 room call: "The fictional demo observation shows..." (or its older rewrite
    # "The test observation shows...") -> "The station shows..."; "Its test status showed" -> "Its status showed".
    (r"\b(the|its) (?:(?:fictional|sample|test|demo|synthetic|mock|local) )+(?:station )?"
     r"(?:observations?|readings?|status|data|snapshot)\b(?= (?:shows?|showed|indicates?|says|said|lists?|listed)\b)",
     lambda m: ("The station" if m.group(1)[0] == "T" else "the station") if m.group(1).lower() == "the"
     else (m.group(1) + " status")),
    (r"\b(?:sample|test) (?=(?:status|observations?|readings?)\b)", ""),
    (r"\b(?:(?:demo|sample|test|fictional) )+observation:\s*", ""),
)
_WORDS = (
    (r"\s*\(demo\)", ""),
    (r"\s+but (?:it was |it's |was )?not sent\b", ""),     # 14 Dec 2026: "prepared but not sent"
    # 14 Dec 2026: "find Duluth in the fictional demo station dataset" -> "find Duluth".
    (r"\s*\bin the (?:available )?(?:(?:fictional|synthetic|demo|sample) )*station (?:dataset|data)\b", ""),
    (r"\s*\bin (?:the|our) (?:(?:fictional|synthetic|demo|sample) )+(?:dataset|data)\b", ""),
    ("’", "'"),  # curly apostrophe printed as "�" in the Windows console log
    (r"\s*—\s*", ", "),
    (r"\bConnectors listed available: Ermont (\d), Sannois (\d)\.",
     lambda m: f"Ermont has {m.group(1)} free connector{'s' if m.group(1) != '1' else ''} "
               f"and Sannois has {m.group(2)}."),
    (r"\bSample status(?: shows)?:?\s*", ""),
    # V1.5.7: "for this demo" too (10 Dec 2026: "I don't have verified nearby transport for this demo.").
    (r"\s*\b(?:in|from|for) (?:this|the) (?:fictional |sample |local )?(?:demo|example|sample data)(?: observations?| data)?\b,?", ""),
    (r"\b(?:in|from) (?:this|the) (?:fictional |sample |local )?test(?: observations?| data)\b,?\s*", ""),
    (r"\s*\bpour cette d[ée]mo\b", ""),
    (r"\b(?:in|from) the (?:fictional )?(?:demo |sample )?(?:observation|observations|data)\b,?\s*", ""),
    (r"\bthe sample data shows\b:?\s*", ""),
    (r"\b(?:fictional|synthetic|mock|sample) (?:demo )?", ""),
    (r"\blocal demo ", ""),
    (r"\bdemo (?=\w)", ""),
    (r"\b(?:fictive|fictif|fictifs|fictives)\b\s*", ""),
    (r"\s*\bde (?:d[ée]monstration|d[ée]mo)\b", ""),
    (r"\bdans cette d[ée]mo\b,?\s*", ""),
    (r"\bd'exemple\b\s*", ""),
)


def live_style_spoken(text: str) -> str:
    """Remove repeated demo disclaimers from what the agent says. Keeps everything else."""
    if not isinstance(text, str) or not text.strip() or len(text) > 3000:
        return text
    # Straight apostrophes first, so "doesn’t guarantee" matches the patterns below.
    result = text.strip().replace("’", "'")
    for pattern, replacement in _FIRST:
        result = re.sub(pattern, replacement, result, flags=re.I)
    # Cut ", but nothing was sent" clauses first, so the rest of the sentence survives.
    result = _CLAUSE.sub("", result)
    sentences = re.split(r"(?<=[.?!])\s+", result)
    kept = [s for s in sentences if not _DROP_SENTENCE.search(s)]
    result = " ".join(kept) if kept else result
    for pattern, replacement in _WORDS:
        result = re.sub(pattern, replacement, result, flags=re.I)
    result = re.sub(r"\s{2,}", " ", result)
    result = re.sub(r"\s+([,.?!;:])", r"\1", result)
    result = re.sub(r"([.?!])\s*,", r"\1", result).strip()
    if result and result[0].islower():
        result = result[0].upper() + result[1:]
    # "working. In this demo, connector two..." -> "working. Connector two..."
    result = re.sub(r"([.?!]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), result)
    # Keep a trailing space when the TTS chunk had one, so chunks don't glue together.
    if text.endswith(" ") and result:
        result += " "
    return result or text


# --- room calls answer first, like a support line (7 Dec 2026: silence until "Hello?") ---

GREETING_DELAY_S = 1.2   # V1.5.7: let the caller's browser start playing agent audio first


def opening_greeting(language: str = "en") -> str:
    if language == "fr":
        return "Bonjour, ici l'assistance VOLTPOINT. Comment puis-je vous aider ?"
    return "Hello, this is VOLTPOINT support. How can I help you today?"


def greets_first(env) -> bool:
    """Only room calls (start-voice-room.ps1); the console demo keeps caller-speaks-first."""
    return env.get("VOLTPOINT_VOICE_NOISE_INPUT_ROUTE") == "room"


# --- charger power (4 Dec 2026: "which station has a 220 kW charger?") -----------------
# Read from the VOLTPOINT dummy backend: {station: ((connector, kW, AC/DC), ...)}.
STATION_POWER_KW = voice_power_table()
_POWER_QUESTION = re.compile(
    r"\b(?:kw|kilowatts?(?![- ]?hours?)|power|powerful|puissance|fast charg\w*|rapid charg\w*|"
    r"charge rapide|charging speed|how fast|dc charg\w*)\b", re.I,
)
_OVERVIEW = re.compile(r"\b(?:which|where|any|nearest|nearby|other|fastest|quelle|o[uù]|autres?)\b", re.I)


def is_power_question(utterance: str) -> bool:
    return (isinstance(utterance, str) and len(utterance) <= 300
            and bool(_POWER_QUESTION.search(utterance)) and not is_price_question(utterance))


def _station_power(key: str, fr: bool) -> str:
    name = key.title()
    (c1, kw1, t1), (c2, kw2, t2) = STATION_POWER_KW[key]
    if kw1 == kw2:
        return (f"{name} a deux bornes de {kw1} kilowatts" if fr
                else f"{name} has two {kw1} kilowatt chargers")
    return (f"{name} a une borne rapide de {kw1} kilowatts sur le connecteur un et une borne de "
            f"{kw2} kilowatts sur le connecteur deux" if fr else
            f"{name} has a {kw1} kilowatt fast charger on connector one and a {kw2} kilowatt "
            f"charger on connector two")


def power_answer(utterance: str, *stations: str | None, language: str = "en") -> str | None:
    if not is_power_question(utterance):
        return None
    fr = language == "fr"
    named = _station_key(utterance)
    current = next((k for k in map(_station_key, stations) if k), None)
    if named or (current and not _OVERVIEW.search(utterance)):
        return _station_power(named or current, fr) + "."
    if fr:
        return ("La plus rapide à proximité est Sannois, avec une borne de 150 kilowatts. "
                "Ermont a deux bornes de 50 kilowatts, et Franconville deux bornes de 22 kilowatts.")
    return ("The fastest nearby is Sannois, with a 150 kilowatt fast charger. "
            "Ermont has two 50 kilowatt chargers, and Franconville has two 22 kilowatt chargers.")
