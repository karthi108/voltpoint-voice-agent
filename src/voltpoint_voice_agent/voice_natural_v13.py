"""V1.3 local conversational repair: no SDK imports, provider calls, or storage.

Fictional demo only. Station status requires still-fresh, tool-verified evidence.
Human name corrections are caller-provided text, never identity verification.
"""
from __future__ import annotations

from decimal import Decimal
import re

from .voice_conversation_v12 import (
    VoiceCallMemoryV12, _KWH, demo_service_intents, demo_station_service,
)

# Explicit corrections only. Never assume a different ASR output means the
# caller intended a particular name; require the caller to say it.
_NAME_CORRECTION = re.compile(
    r"^\s*(?:(?:no|sorry)[,!.]?\s*)?"
    r"(?:(?:it's|it is)\s+([a-z][a-z'\-]{1,29})\s*,?\s*not\s+[a-z][a-z'\-]{1,29}"
    r"|(?:my name is|my name's|call me)\s+([a-z][a-z'\-]{1,29}))\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_REJECT_NAMES = {"at", "here", "available", "station", "connector", "charging", "not"}

# Ask about a *usable* connector. The word "charging" alone or "port fee"
# does not establish a connector-support request.
_CONNECTOR_REQUEST = re.compile(
    r"(?:\bwhich\s+(?:one|connector|charger|port)\b"
    r"|\b(?:connector|charger|port)\b[^?!.]{0,75}\b(?:use|try|working|available|faulted)\b"
    r"|\b(?:use|try)\s+(?:connector\s+)?(?:one|two|1|2|first|second)\b)",
    re.IGNORECASE,
)


class VoiceCallMemoryV13(VoiceCallMemoryV12):
    """Conversation improvements limited to this current call's RAM."""

    def clear(self) -> None:
        super().clear()
        self._last_name_correction: str | None = None

    def observe_user(self, transcript: str) -> None:
        super().observe_user(transcript)
        self._last_name_correction = None
        if not isinstance(transcript, str) or len(transcript) > 150:
            return
        match = _NAME_CORRECTION.fullmatch(transcript)
        if not match:
            return
        first_name = (match.group(1) or match.group(2) or "").strip()
        if not first_name or first_name.casefold() in _REJECT_NAMES:
            return
        self.caller_name = first_name[0].upper() + first_name[1:].lower()
        self._last_name_correction = self.caller_name

    @property
    def corrected_name_this_turn(self) -> str | None:
        return self._last_name_correction

    def take_continuation(self) -> tuple[str, str]:
        tail, reason = super().take_continuation()
        if reason != "aligned_unspoken_tail":
            return tail, reason
        text = meaningful_tail(tail)
        if text is None:
            return "", "trivial_tail_skipped"
        return text, "aligned_meaningful_tail"


def meaningful_tail(text: str) -> str | None:
    """Reject broken one-word playback; keep meaningful remaining clauses.

    This is intentionally *not* an audio alignment algorithm; V1.1 does
    prefix alignment using LiveKit's estimated spoken transcript.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    tail = text.strip(" \t\r\n,;:!\u2014\u2013-")
    tokens = re.findall(r"[a-zA-Z\u00c0-\u024f0-9]+", tail)
    if len(tail) > 750:
        return None
    substantive = bool(re.search(
        r"\b(?:available|faulted|unavailable|disconnected|connector|"
        r"costs?|euros?|kwh|prix|tarif|disponible|d[eé]faut|m[eé]tro|bus|train|"
        r"try|essayez|continue|first|second)\b", tail, re.I,
    ))
    # 'price.' is not a meaningful new utterance; 'connector two is faulted'
    # is worth saying even though the remainder is short.
    if len(tokens) < 4 and not (substantive and len(tokens) >= 3):
        return None
    if len(tail) < 18 and not substantive:
        return None
    return tail[0].upper() + tail[1:]


def connector_service_intents(text: str) -> tuple[str, ...]:
    """Recognize combined connector+pricing/transport questions conservatively."""
    if not isinstance(text, str) or len(text) > 1000:
        return ()
    labels = []
    if _CONNECTOR_REQUEST.search(text):
        labels.append("connector")
    services = list(demo_service_intents(text))
    if "pricing" in services:
        # V1.2's broad "how much" trigger also matches questions such as
        # "How much time is left?". Only use it for energy/tariff context.
        strong = re.search(
            r"\b(?:prices?|pricing|tariffs?|rates?|costs?|fees?|frais|prix|tarifs?|"
            r"kwh|kilowatt|euro|euros|charging|recharge|charge)\b", text, re.I
        )
        is_time_query = re.search(r"\bhow much (?:time|long|minutes?|hours?)\b", text, re.I)
        if is_time_query or (strong is None and "connector" not in labels):
            services.remove("pricing")
    labels.extend(services)
    return tuple(labels)


def _demo_connector_sentence(evidence: object, language: str) -> str:
    """Don't use stale/unverified connector snapshots to recommend a port."""
    fr = language == "fr"
    if (not isinstance(evidence, dict) or evidence.get("outcome") != "found"
            or evidence.get("is_synthetic") is not True
            or evidence.get("data_fresh") is not True):
        return ("Je ne peux pas confirmer le connecteur disponible actuellement."
                if fr else "I can't confirm which connector is currently available.")
    raw = evidence.get("connectors")
    if not isinstance(raw, list):
        return ("Je n'ai pas d'observation valide des connecteurs."
                if fr else "I don't have valid connector observations.")
    available = []
    faulty = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        identifier = item.get("connector_id")
        status = item.get("status")
        if not isinstance(identifier, str) or not isinstance(status, str):
            continue
        number = re.search(r"(\d+)$", identifier)
        if not number:
            continue
        if status == "Available":
            available.append(number.group(1))
        elif status in {"Faulted", "Unavailable", "Disconnected"}:
            faulty.append(number.group(1))
    if len(available) != 1:
        return ("Aucun choix unique de connecteur n'est confirmé dans cette démo."
                if fr else "The demo doesn't confirm one uniquely available connector.")
    chosen = available[0]
    if fr:
        return f"D'après l'observation fictive, essayez le connecteur {chosen}. Cela ne garantit pas la recharge."
    return f"Demo observation: connector {chosen} appears available, but charging isn't guaranteed."


def compose_demo_service_answer(
    utterance: str,
    station: str | None,
    *,
    evidence: object = None,
    language: str = "en",
) -> tuple[str, tuple[str, ...]] | None:
    """Answer every explicit question in one ordered, bounded response.

    Only engages when pricing or transport is asked. Other connector support
    continues to existing flows; no extra model request or external API.
    """
    intents = connector_service_intents(utterance)
    if not any(x in intents for x in ("pricing", "nearby_transport")):
        return None
    fr = language == "fr"
    if not station:
        return (("De quelle station de démonstration parlez-vous ?" if fr
                 else "Which demo station do you mean?"), intents)
    parts: list[str] = []
    if "connector" in intents:
        parts.append(_demo_connector_sentence(evidence, language))
    if "pricing" in intents:
        price = demo_station_service(station, "pricing").get("sample_price_eur_per_kwh")
        if not isinstance(price, str):
            parts.append("Aucun prix de recharge confirmé." if fr else
                         "There's no confirmed charging price for this station.")
        else:
            amount = _KWH.search(utterance)
            total = None
            if amount:
                kw = Decimal(amount.group(1).replace(",", "."))
                if Decimal("0.1") <= kw <= Decimal("500"):
                    total = (kw * Decimal(price)).quantize(Decimal("0.01"))
            if fr:
                sentence = f"Tarif de démonstration fictif, non VOLTPOINT : {price.replace('.', ',')} euro par kilowattheure."
                if total is not None:
                    sentence += f" Pour {amount.group(1)} kilowattheures, {str(total).replace('.', ',')} euros hors frais."
            else:
                sentence = f"Demo rate, not a VOLTPOINT tariff: {price} euros per kilowatt-hour."
                if total is not None:
                    sentence += f" For {amount.group(1)} kilowatt-hours, {total} euros before fees."
            parts.append(sentence)
    if "nearby_transport" in intents:
        places = demo_station_service(station, "nearby_transport").get("nearby_transport")
        if isinstance(places, list) and places:
            first = places[0]
            if fr:
                parts.append(f"Arrêt imaginaire de démo : {first['name']}, à {first['walk_m']} mètres fictifs.")
            else:
                parts.append(f"Imaginary demo stop: {first['name']}, {first['walk_m']} fictional meters away.")
        else:
            parts.append("Aucune donnée vérifiée sur les transports proches." if fr
                         else "No verified nearby metro, train or bus information is available.")
    return " ".join(parts), intents
