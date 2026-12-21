"""VOLTPOINT Voice V1.2: bounded, synthetic-only conversational utilities.

All state is per-call RAM. No SDK, provider, network, database, location or
credential access. A 'wait' heard as another word cannot be corrected reliably
without the audio; only an explicit spoken correction is treated as a command.
"""
from __future__ import annotations

from decimal import Decimal
import re
import unicodedata
from typing import Any

from .voice_call_memory import _station_key
from .voice_orchestrator_v11 import VoiceCallMemoryV11


# Remove only generic station nouns at the *end* of a spoken place name.
# Never fuzzy-match between two station records or infer a new location.
_STATION_TRAIL = re.compile(
    r"\s+(?:ev\s+)?charging\s+station\s*$|"
    r"\s+charge\s+station\s*$|"
    r"\s+charging\s+point\s*$|"
    r"\s+station\s+de\s+recharge\s*$|"
    r"\s+borne\s+de\s+recharge\s*$|"
    r"\s+station\s*$",
    re.IGNORECASE,
)


def normalize_station_query(name: str) -> str:
    """Conservative name cleanup before a SYNTHETIC station lookup.

    This is string canonicalization, not ASR correction or a location guess.
    """
    if not isinstance(name, str):
        return ""
    candidate = " ".join(name.strip().split())
    candidate = re.sub(r"[,.!?]+$", "", candidate).strip()
    if not candidate or len(candidate) > 120:
        return candidate
    for _ in range(2):
        stripped = _STATION_TRAIL.sub("", candidate).strip()
        if len(stripped) < 2 or stripped == candidate:
            break
        candidate = stripped
    return candidate


def _control_words(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    ascii_letters = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.findall(r"[\w']+", ascii_letters))


class VoiceCallMemoryV12(VoiceCallMemoryV11):
    """Pause state and unambiguous explicit corrections, per current call."""

    def clear(self) -> None:
        super().clear()
        self.user_paused = False

    @staticmethod
    def command(text: str) -> str | None:
        previous = VoiceCallMemoryV11.command(text)
        if previous:
            return previous
        if not isinstance(text, str) or len(text) > 145:
            return None
        words = _control_words(text)
        if words in {
            "wait", "wait please", "please wait", "wait a sec", "wait a second",
            "just wait", "hold on", "hold on a second", "one moment", "one sec",
            "one second", "pause", "pause please", "just pause",
            "attends", "attendez", "une seconde", "un instant", "patiente",
            "stop for a moment", "stop a second",
        }:
            return "pause"
        # This is a *user correction*, not a speculative substitution for
        # 'rebate' or any other real customer request.
        if re.fullmatch(
            r"(?:i |you |it )?(?:said|meant|heard) wait (?:not|instead of) "
            r"(?:rebate|rate|weight|way|eight|late)", words
        ) or re.fullmatch(r"(?:i |you |it )?(?:said|meant) wait", words):
            return "pause"
        return None

    def mark_pause(self) -> None:
        # Do not discard the pending speech. LiveKit still owns the interrupt
        # and delivers the completed speech handle asynchronously.
        self.user_paused = True

    def take_continuation(self) -> tuple[str, str]:
        self.user_paused = False
        return super().take_continuation()

    def discard_interrupted_reply(self) -> None:
        self.user_paused = False
        super().discard_interrupted_reply()

    def remember_station_mention(self, name: object) -> None:
        if isinstance(name, str):
            name = normalize_station_query(name)
        super().remember_station_mention(name)

    @property
    def model_reply_inflight(self) -> bool:
        return bool(self._generating_handles)

    @property
    def verified_station_identity(self) -> str | None:
        # Station identity survives the status cache expiry, never a departure.
        # Never use this as evidence of *current* connector availability.
        return self.station if not self.station_change_pending else None

    def matches_verified_station(self, query: str) -> bool:
        return bool(self.verified_station_identity and isinstance(query, str)
                    and _station_key(normalize_station_query(query)) ==
                    _station_key(self.verified_station_identity))


_PRICING = re.compile(
    r"\b(?:price|prices|pricing|tariff|tariffs|cost|costs|rate|rates|"
    r"how much|per kwh|kwh price|kilowatt|prix|tarif|cout|co[uû]te|combien|"
    r"fees?|frais)\b", re.IGNORECASE
)
_NEARBY = re.compile(
    r"\b(?:metro|subway|underground|transit|public transport|"
    r"bus(?: stop)?|train|rail(?:way)?|rer|tram|nearby|nearest|"
    r"close by|walking distance|transport|m[eé]tro|gare|proche|"
    r"alentours|a proximite)\b", re.IGNORECASE
)


# Safe exact recognitions from the already-installed local SYNTHETIC dataset.
# These are not voice correction guesses and never imply real VOLTPOINT locations.
_DEMO_STATION_NAMES = (
    "Franconville", "Ready Town", "Down Town", "Stale Town",
    "Unknown Town", "Riverside North", "Riverside South",
)


def station_explicitly_named_in_question(text: str) -> str | None:
    """Identify one directly named synthetic station, never choose ambiguously.

    Requires a location preposition and full words, and rejects negations.
    Results are untrusted until verified by the existing station lookup.
    """
    if not isinstance(text, str) or len(text) > 500:
        return None
    folded = _control_words(text)
    # If multiple distinct names appear anywhere, do not resolve a choice.
    names_mentioned = [name for name in _DEMO_STATION_NAMES
                       if re.search(r"\b" + re.escape(_control_words(name)) + r"\b", folded)]
    if len(names_mentioned) != 1:
        return None
    found: list[str] = []
    for name in _DEMO_STATION_NAMES:
        k = _control_words(name)
        if re.search(r"\b(?:at|in|for|near|around|of|a|de) (?:the )?" + re.escape(k) + r"\b", folded):
            if re.search(r"\b(?:not|except|instead of) (?:at )?" + re.escape(k) + r"\b", folded):
                continue
            found.append(name)
    return found[0] if len(found) == 1 else None

_KWH = re.compile(
    r"\b(\d{1,4}(?:[.,]\d{1,2})?)\s*(?:kwh|kilowatt[- ]?hours?|kilowattheures?)\b",
    re.IGNORECASE,
)


def demo_service_intents(text: str) -> tuple[str, ...]:
    """Detect domain *questions* only; no LLM or external lookup."""
    if not isinstance(text, str) or len(text) > 1000:
        return ()
    intents = []
    if _PRICING.search(text):
        intents.append("pricing")
    if _NEARBY.search(text):
        intents.append("nearby_transport")
    return tuple(intents)


# These are invented demonstration records, NOT VOLTPOINT public tariffs,
# geospatial observations, transit operating data, or station addresses.
# The Franconville named fixture is *not* the real station.
_DEMO_SERVICE_FIXTURES = {
    "franconville": {
        "sample_price_eur_per_kwh": "0.55",
        "nearby_transport": None,  # no verified geographic data
    },
    "ready town": {
        "sample_price_eur_per_kwh": "0.42",
        "nearby_transport": (
            {"mode": "metro", "name": "Demo Metro Stop", "walk_m": 450},
            {"mode": "bus", "name": "Demo Bus Stop", "walk_m": 150},
        ),
    },
}


def demo_station_service(station_name: str, category: str) -> dict[str, Any]:
    """Return only explicitly invented data, or unknown; never infer live facts."""
    key = _station_key(normalize_station_query(station_name)) if isinstance(station_name, str) else ""
    facts = _DEMO_SERVICE_FIXTURES.get(key)
    result: dict[str, Any] = {
        "outcome": "sample" if facts is not None else "not_available",
        "station_name": station_name if isinstance(station_name, str) else None,
        "category": category,
        "source": "invented_local_voice_v12_fixture",
        "is_synthetic": True,
        "is_verified_live": False,
        "disclaimer": "Fictional examples only. Not VOLTPOINT tariffs or real nearby places.",
    }
    if category == "pricing":
        result["sample_price_eur_per_kwh"] = (
            facts.get("sample_price_eur_per_kwh") if facts is not None else None
        )
        result["parking_fee"] = None
        result["session_fee"] = None
    elif category == "nearby_transport":
        result["nearby_transport"] = (
            list(facts.get("nearby_transport") or ()) if facts is not None else []
        )
    else:
        result["outcome"] = "unsupported"
    return result


def answer_demo_service_question(
    utterance: str, verified_station: str | None,
    *, language: str = "en",
) -> str | None:
    """Short voice answer to price/transport questions, no extra LLM request.

    A verified synthetic station is required (enforced by caller) before
    selecting a fixture; the fixture itself is *not* verified live information.
    """
    intents = demo_service_intents(utterance)
    if not intents:
        return None
    fr = language == "fr"
    if not isinstance(verified_station, str) or not verified_station.strip():
        return ("De quelle station de démonstration parlez-vous ?" if fr else
                "Which demo station do you mean?")
    key = _station_key(verified_station)
    facts = _DEMO_SERVICE_FIXTURES.get(key)
    pieces: list[str] = []
    if "pricing" in intents:
        rate = facts.get("sample_price_eur_per_kwh") if facts else None
        if rate is None:
            pieces.append("Aucun tarif vérifié n'est disponible." if fr
                          else "I don't have a verified charging price for that station.")
        else:
            amount = _KWH.search(utterance)
            est = None
            if amount:
                energy = Decimal(amount.group(1).replace(",", "."))
                if Decimal("0.1") <= energy <= Decimal("500"):
                    est = (energy * Decimal(rate)).quantize(Decimal("0.01"))
            if fr:
                pieces.append(
                    f"Exemple purement fictif : {rate.replace('.', ',')} euro par kilowattheure."
                    + (f" Pour {amount.group(1)} kilowattheures, cela ferait {str(est).replace('.', ',')} euros, hors autres frais." if est is not None and amount else "")
                    + " Ce n'est pas le tarif réel de VOLTPOINT."
                )
            else:
                pieces.append(
                    f"Fictional example only: {rate} euros per kilowatt-hour."
                    + (f" For {amount.group(1)} kilowatt-hours, that's {est} euros before any other fees." if est is not None and amount else "")
                    + " That's not a real VOLTPOINT price."
                )
    if "nearby_transport" in intents:
        places = facts.get("nearby_transport") if facts else None
        if places:
            first = places[0]
            if fr:
                pieces.append(
                    f"Dans cette démo fictive, l'arrêt imaginaire {first['name']} est indiqué à {first['walk_m']} mètres."
                    " Ce n'est pas une vraie station de métro ni une distance vérifiée."
                )
            else:
                pieces.append(
                    f"In this fictional demo, imaginary {first['name']} is listed {first['walk_m']} meters away."
                    " This isn't a real transit stop or verified distance."
                )
        else:
            pieces.append(
                "Je n'ai pas de données géographiques vérifiées pour trouver un métro, bus ou train à proximité."
                if fr else
                "I don't have verified geographic data to identify a nearby metro, bus or train stop."
            )
    return " ".join(pieces)
