"""VOLTPOINT_VOICE_V157: station questions are answered from station data, never from stale topics.

4 Dec 2026 call, after a connector-troubleshooting exchange at Franconville:
  "Clothing. There we are, like, a two twenty kilowatts charger in Franconville or Ermont."
  -> agent: "Which connector are you using, one or two?"
  "I asked in which station we have two twenty kilowatts charger."
  -> agent: "For Franconville, connector two is faulted ... I don't have verified 220-kilowatt information"
Both turns logged DEMO_SUPPORT_PREFETCH: charging_not_starting needs_connector: the support journey
kept replaying its old step. V1.5.6 added a power intercept; V1.5.7 makes it answer the requested
kilowatt value honestly (no station has 220 kW), handles several named stations, says plainly when a
station or a specification is not in the data, and routes price/spec/power in one tested function.

Offline and deterministic. Station data is the same local mock table as V1.5.6; nothing new invented.
"""
from __future__ import annotations

import re

from .voice_live_demo_v156 import (
    STATION_POWER_KW, STATION_RATES_EUR_PER_KWH, is_power_question, is_price_question, price_answer,
)

KNOWN_STATIONS = tuple(STATION_RATES_EUR_PER_KWH)      # franconville, ermont, sannois

# --- requested kilowatts ------------------------------------------------------------

_UNITS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "eighteen": 18}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}
_KW_WORD = r"(?:kw|kilowatts?)(?![- ]?hours?)"


def _words_to_number(words: list[str]) -> int | None:
    words = [w for w in words if w not in ("a", "and")]
    if not words or any(w not in _UNITS and w not in _TENS and w != "hundred" for w in words):
        return None
    # Spoken shorthand: "two twenty" = 220, "one fifty" = 150 (unit followed by tens).
    if (len(words) in (2, 3) and words[0] in _UNITS and _UNITS[words[0]] < 10
            and words[1] in _TENS and (len(words) == 2 or words[2] in _UNITS)):
        return _UNITS[words[0]] * 100 + _TENS[words[1]] + (_UNITS[words[2]] if len(words) == 3 else 0)
    total = 0
    for w in words:
        if w == "hundred":
            total = (total or 1) * 100
        else:
            total += _UNITS.get(w, 0) + _TENS.get(w, 0)
    return total or None


def requested_kw(utterance: str) -> int | None:
    """The kilowatt value the caller asked about: '220 kW', 'two twenty kilowatts', 'a 50 kW charger'."""
    if not isinstance(utterance, str) or len(utterance) > 300:
        return None
    text = utterance.casefold().replace("-", " ")
    match = re.search(r"\b(\d{1,3})\s*" + _KW_WORD + r"\b", text)
    if match:
        return int(match.group(1))
    match = re.search(r"((?:\b(?:a|and|hundred|" + "|".join(_UNITS) + "|" + "|".join(_TENS) + r")\s+){1,4})"
                      + _KW_WORD + r"\b", text)
    return _words_to_number(match.group(1).split()) if match else None


# --- which stations a question is about ---------------------------------------------

_NOT_A_PLACE = {
    "the", "this", "that", "which", "what", "where", "voltpoint", "connector", "station", "charger",
    "least", "most", "all", "home", "work", "night", "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday", "i", "it", "me", "my", "your", "our", "a", "an", "la", "le",
}


def stations_named(utterance: str) -> list[str]:
    """Known stations named in the utterance, in spoken order."""
    if not isinstance(utterance, str):
        return []
    folded = utterance.casefold()
    found = [(m.start(), key) for key in KNOWN_STATIONS for m in [re.search(r"\b" + key + r"\b", folded)] if m]
    return [key for _, key in sorted(found)]


def unknown_place(utterance: str) -> str | None:
    """A capitalized place the caller asked about that is not one of our stations ('at Pontoise')."""
    if not isinstance(utterance, str) or stations_named(utterance):
        return None
    for match in re.finditer(r"\b(?:at|in|for|near|à|pour)\s+([A-Z][\w'À-ÿ-]+(?:\s+[A-Z][\w'À-ÿ-]+)?)",
                             utterance):
        name = match.group(1).strip()
        if name.split()[0].casefold() not in _NOT_A_PLACE:
            return name
    return None


def _current_station(*stations: str | None) -> str | None:
    for name in stations:
        if isinstance(name, str):
            for key in KNOWN_STATIONS:
                if re.search(r"\b" + key + r"\b", name.casefold()):
                    return key
    return None


# --- specifications we do not have --------------------------------------------------

_UNKNOWN_SPEC = re.compile(
    r"\b(?:ccs\d?|combo|chademo|type ?[12]|t2|j1772|nacs|tesla|supercharger|plug types?|"
    r"socket types?|kind of plug|type of plug|types? de prise|volts?|voltage|amps?|amperage|"
    r"cable length|longueur du c[âa]ble)\b", re.I)


def is_unknown_spec_question(utterance: str) -> bool:
    return isinstance(utterance, str) and len(utterance) <= 300 and bool(_UNKNOWN_SPEC.search(utterance))


def unknown_spec_answer(utterance: str, *stations: str | None, language: str = "en") -> str:
    key = (stations_named(utterance) or [None])[0] or _current_station(*stations)
    fr = language == "fr"
    if key is None:
        # Step 5.2: never offer the old demo stations to a caller.
        return ("Je n'ai pas ce détail technique. Je peux vous donner la puissance, le prix et l'état "
                "des bornes d'une station VOLTPOINT : laquelle ?" if fr else
                "I don't have that technical detail. I can give you charger power, prices and status "
                "for a VOLTPOINT station: which one?")
    name = key.title()
    return (f"Je n'ai pas ce détail pour {name}. Je peux vous donner sa puissance, son prix et l'état "
            f"des connecteurs." if fr else
            f"I don't have that detail for {name}. I can tell you its charger power, price and "
            f"connector status.")


# --- charger power ------------------------------------------------------------------

_NUM_EN = {1: "a", 2: "two"}
_NUM_FR = {1: "une", 2: "deux"}


def _chargers_at(key: str, kw: int | None = None) -> list[tuple[int, str]]:
    return [(k, t) for _, k, t in STATION_POWER_KW[key] if kw is None or k == kw]


def _station_line(key: str, fr: bool) -> str:
    rows = _chargers_at(key)
    name = key.title()
    powers = sorted({k for k, _ in rows}, reverse=True)
    if len(powers) == 1:
        n = len(rows)
        return (f"{name} a {_NUM_FR.get(n, n)} borne{'s' if n > 1 else ''} de {powers[0]} kilowatts" if fr
                else f"{name} has {_NUM_EN.get(n, n)} {powers[0]} kilowatt charger{'s' if n > 1 else ''}")
    if fr:
        return f"{name} a " + " et ".join(f"une borne de {k} kilowatts" for k in powers)
    return f"{name} has " + " and ".join(
        f"a {k} kilowatt{' fast' if k >= 50 else ''} charger" for k in powers)


def _fastest() -> tuple[str, int]:
    return max(((key, k) for key in KNOWN_STATIONS for _, k, _ in STATION_POWER_KW[key]), key=lambda x: x[1])


def _join(names: list[str], fr: bool) -> str:
    names = [n.title() for n in names]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + (" et " if fr else " and ") + names[-1]


def power_reply(utterance: str, *stations: str | None, language: str = "en") -> str:
    """Charger power from the station table, honest about values and stations we don't have."""
    fr = language == "fr"
    wanted = requested_kw(utterance)
    named = stations_named(utterance)
    current = _current_station(*stations)
    overview = bool(re.search(r"\b(?:which|where|any|nearest|nearby|other|fastest|quelle|o[uù]|autres?)\b",
                              utterance, re.I))
    scope = named or ([current] if current and not overview and wanted is None else list(KNOWN_STATIONS))
    fast_key, fast_kw = _fastest()

    if wanted is not None:
        holders = [key for key in scope if _chargers_at(key, wanted)]
        if holders:
            lines = []
            for key in holders:
                n = len(_chargers_at(key, wanted))
                lines.append(f"{key.title()} a {_NUM_FR.get(n, n)} borne{'s' if n > 1 else ''} de {wanted} kilowatts"
                             if fr else
                             f"{key.title()} has {_NUM_EN.get(n, n)} {wanted} kilowatt charger{'s' if n > 1 else ''}")
            return ". ".join(lines) + "."
        if named:
            lead = ((f"{_join(named, fr)} n'ont pas de borne de {wanted} kilowatts." if len(named) > 1 else
                     f"{named[0].title()} n'a pas de borne de {wanted} kilowatts.") if fr else
                    (f"Neither {' nor '.join(k.title() for k in named)} has a {wanted} kilowatt charger."
                     if len(named) == 2 else
                     f"{named[0].title()} doesn't have a {wanted} kilowatt charger." if len(named) == 1 else
                     f"None of those stations has a {wanted} kilowatt charger."))
        else:
            lead = (f"Aucune de nos stations proches n'a de borne de {wanted} kilowatts." if fr else
                    f"None of our nearby stations has a {wanted} kilowatt charger.")
        details = [_station_line(key, fr) for key in (named or [])]
        if fast_key not in named:
            details.insert(0, (f"La plus rapide est {fast_key.title()}, avec {fast_kw} kilowatts" if fr else
                               f"The fastest is {fast_key.title()}, with {fast_kw} kilowatts"))
        if not named:
            details += [_station_line(key, fr) for key in KNOWN_STATIONS if key != fast_key]
        return lead + " " + ". ".join(details) + "."

    if scope == list(KNOWN_STATIONS) and not named:
        others = [_station_line(key, fr) for key in KNOWN_STATIONS if key != fast_key]
        return ((f"La plus rapide à proximité est {fast_key.title()}, avec une borne de {fast_kw} kilowatts. "
                 if fr else
                 f"The fastest nearby is {fast_key.title()}, with a {fast_kw} kilowatt fast charger. ")
                + ". ".join(others) + ".")
    return ". ".join(_station_line(key, fr) for key in scope) + "."


# --- one routing decision for station questions --------------------------------------

_FASTEST = re.compile(
    r"\b(?:fastest|quickest|most powerful|highest power|plus rapides?|plus puissantes?)\b", re.I)

def route_station_question(utterance: str, *stations: str | None, language: str = "en",
                           alternative_request: bool = False) -> tuple[str, str] | None:
    """('price' | 'spec' | 'power' | 'unknown_station', reply) answered from station data, else None.

    Runs BEFORE the support journey, so a connector-troubleshooting topic can never swallow a
    price, power or specification question. The call's station and connector are not changed.
    """
    if not isinstance(utterance, str) or not utterance.strip():
        return None
    # A problem report ("the charger has no power", "the fast charger isn't working") belongs to
    # the support journey, not to the station data table.
    if re.search(r"\b(?:no power|not working|isn'?t working|doesn'?t work|won'?t|broken|faulted|"
                 r"error|stopped|ne marche pas|ne fonctionne pas|en panne)\b", utterance, re.I):
        return None
    fr = language == "fr"
    asks_price = is_price_question(utterance) and not alternative_request
    asks_spec = is_unknown_spec_question(utterance)
    # "fastest charger" is not matched by V1.5.6's "fast charg..." pattern.
    asks_power = (is_power_question(utterance) or requested_kw(utterance) is not None
                  or bool(_FASTEST.search(utterance)
                          and re.search(r"charg|station|borne|kw|kilowatt", utterance, re.I)))
    if not (asks_price or asks_spec or asks_power):
        return None
    place = unknown_place(utterance)
    if place is not None:
        return ("unknown_station",
                (f"Je n'ai pas d'informations sur {place}. De quelle station VOLTPOINT parlez-vous ?"
                 if fr else
                 f"I don't have information for {place}. Which VOLTPOINT station do you mean?"))
    if asks_price:
        reply = price_answer(utterance, *stations, language=language)
        if reply is not None:
            return "price", reply
    if asks_spec:
        return "spec", unknown_spec_answer(utterance, *stations, language=language)
    return "power", power_reply(utterance, *stations, language=language)
