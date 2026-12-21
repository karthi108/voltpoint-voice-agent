"""VOLTPOINT Voice V1.5: offline demo care journeys and deterministic Paris clock.

No provider clients, network access, payment actions, ticket creation, telephone
transfers, persistence, or actual station geography. All case state is per-call RAM.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import re
from typing import Any, Mapping, Sequence


_FR_WEEKDAYS = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")
_FR_MONTHS = (
    "janvier", "f\u00e9vrier", "mars", "avril", "mai", "juin", "juillet", "ao\u00fbt",
    "septembre", "octobre", "novembre", "d\u00e9cembre",
)


def _last_sunday(year: int, month: int) -> int:
    last = calendar.monthrange(year, month)[1]
    weekday = datetime(year, month, last).weekday()
    return last - (weekday + 1) % 7


def _paris_wall_time(instant: datetime) -> datetime:
    """Use current EU DST transitions in UTC, without Windows tzdata packages.

    This handles dates >= 1996, including the skipped/repeated clock hour.
    It is not an NTP-verified timestamp: it trusts the operating system clock.
    """
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError("An aware UTC clock is required")
    utc = instant.astimezone(timezone.utc)
    march = datetime(utc.year, 3, _last_sunday(utc.year, 3), 1, tzinfo=timezone.utc)
    october = datetime(utc.year, 10, _last_sunday(utc.year, 10), 1, tzinfo=timezone.utc)
    summer = march <= utc < october
    offset = timezone(timedelta(hours=2 if summer else 1), "CEST" if summer else "CET")
    return utc.astimezone(offset)


def clock_intent(utterance: str) -> str | None:
    """Recognize natural day/date/time questions, not generic uses of 'time'."""
    if not isinstance(utterance, str) or len(utterance) > 350:
        return None
    text = " ".join(utterance.casefold().replace("\u2019", "'").replace("-", " ").split())
    date_patterns = (
        r"\bwhat(?:'s| is)? (?:the |to)?(?:day|date)(?: of the week)?(?: is it| it is)?(?: today| now)?\b",
        r"\bwhat day (?:it is|is it|is) (?:to(?:p)?day|now)\b",
        r"\b(?:which day|what date) (?:is it|is|it is) (?:today|now)?\b",
        r"\b(?:what|which) day of the week (?:is it|is today|are we in)\b",
        r"\b(?:tell me|do you know|can you tell me) (?:the |what )?(?:day|date) (?:today|it is today|is today)\b",
        r"\b(?:what's|what is|tell me) today's (?:day|date)\b",
        r"\b(?:what day today|what date today|today is what day)\b",
        r"\b(?:today's date|date today|day is today|day it is today)\b",
        r"\b(?:quel jour sommes nous|on est quel jour|nous sommes quel jour|"
        r"quelle est la date aujourd'hui|quelle date sommes nous|quel jour est on)\b",
    )
    time_patterns = (
        r"\b(?:what time is it|what's the time|what is the time|what time it is)"
        r"(?: right now| now| today)?\b",
        r"\b(?:current time|time right now|tell me the time|tell me what time it is|"
        r"do you know what time it is)\b",
        r"\b(?:quelle heure est il|il est quelle heure|quelle heure est il maintenant|"
        r"donne moi l'heure|heure actuelle)\b",
    )
    # Never replace a transactional session/payment date with today's date.
    if re.search(r"\b(?:refund date|payment date|billing date|date of (?:my|the) (?:charge|refund))\b", text):
        return None
    if any(re.search(p, text) for p in date_patterns):
        return "date"
    if any(re.search(p, text) for p in time_patterns):
        return "time"
    return None


def paris_clock_answer(
    utterance: str, language: str = "en", *, now_utc: datetime | None = None,
) -> str | None:
    """Answer from the OS UTC clock converted to Europe/Paris, never an LLM.

    `now_utc` is for deterministic offline tests. A bad host system clock will
    still produce an incorrect answer; callers can correct their OS time.
    """
    kind = clock_intent(utterance)
    if kind is None:
        return None
    fr = language == "fr"
    query = utterance.casefold()
    if re.search(r"\b(?:tokyo|london|new york|india|utc|gmt|sydney|berlin|rome)\b", query):
        return ("Je peux confirmer l'heure de Paris seulement." if fr else
                "I can only provide the Paris date and time from this computer's clock.")
    try:
        current = _paris_wall_time(now_utc if now_utc is not None else datetime.now(timezone.utc))
    except (ValueError, OverflowError):
        return ("Je ne peux pas lire une horloge syst\u00e8me fiable." if fr else
                "I can't read a valid system clock. Please check the computer time.")
    if kind == "time":
        if fr:
            return f"Selon l'horloge de cet ordinateur, il est {current:%H:%M} \u00e0 Paris ({current.tzname()})."
        return f"According to this computer's clock, it's {current:%H:%M} in Paris ({current.tzname()})."
    if fr:
        return (f"Selon l'horloge de cet ordinateur, nous sommes le "
                f"{_FR_WEEKDAYS[current.weekday()]} {current.day} "
                f"{_FR_MONTHS[current.month - 1]} {current.year} \u00e0 Paris.")
    day = current.strftime("%A")
    month = current.strftime("%B")
    answer = f"According to this computer's clock, today in Paris is {day}, {current.day} {month} {current.year}."
    if re.search(r"\bwhat else|what can you help|what else can you help\b", utterance, re.I):
        answer += " I can also help with demo charging stations, refund triage, and preparing a human handoff."
    return answer


# Every station and tariff below is explicitly fictional; rates come from the dummy backend.
from .backend import voice_connector_states, voice_rates

V15_ALT_STATIONS = (
    ("DEMO-ERMONT", "Ermont (DEMO)", str(voice_rates()["ermont"])),
    ("DEMO-SANNOIS", "Sannois (DEMO)", str(voice_rates()["sannois"])),
)


def extended_demo_stations(base_stations: Sequence[Any]) -> tuple[Any, ...]:
    """Add two entirely synthetic snapshot records without touching old fixtures."""
    from .models import ConnectorSnapshot, ConnectorState, StationSnapshot

    base = tuple(base_stations)
    if any(x.station_id in {row[0] for row in V15_ALT_STATIONS} for x in base):
        raise ValueError("Duplicate V1.5 demo station")
    ref = next((s for s in base if s.station_id == "DEMO-FRANCONVILLE"), None)
    if ref is None or not ref.connectors:
        raise ValueError("Expected fictional Franconville station is missing")
    observed = ref.connectors[0].observed_at

    def snapshot(key: str, station_id: str, name: str) -> StationSnapshot:
        # Connector status comes from the VOLTPOINT dummy backend (CPMS-style states).
        return StationSnapshot(station_id, name, tuple(
            ConnectorSnapshot(f"{station_id}-{n}", ConnectorState(state), observed)
            for n, state in enumerate(voice_connector_states(key), start=1)))

    ermont = snapshot("ermont", "DEMO-ERMONT", "Ermont (DEMO)")
    sannois = snapshot("sannois", "DEMO-SANNOIS", "Sannois (DEMO)")
    return base + (ermont, sannois)


def named_v15_station(utterance: str) -> str | None:
    """Only exact new demo names, never fuzzy ASR guessing."""
    if not isinstance(utterance, str) or len(utterance) > 400:
        return None
    names = [name for name in ("Ermont", "Sannois")
             if re.search(r"\b" + name + r"\b", utterance, re.I)]
    return names[0] if len(names) == 1 else None


def asks_alternative_station(utterance: str) -> bool:
    if not isinstance(utterance, str) or len(utterance) > 350:
        return False
    text = utterance.casefold()
    # Do not mistake 'nearest metro' or 'nearby refund' for EV alternatives.
    return bool(
        re.search(r"\b(?:alternative|alternatives|other|another|nearby|nearest|closest|"
                  r"next|elsewhere)\b", text)
        and re.search(r"\b(?:charging stations?|chargers?|charging points?|stations?|"
                      r"place to charge|places to charge|where else can i charge)\b", text)
    ) or bool(re.search(r"\bwhere else can i (?:charge|plug in)\b", text))


def _available_count(evidence: object, expected_id: str) -> int | None:
    if not isinstance(evidence, Mapping):
        return None
    if not (evidence.get("station_id") == expected_id
            and evidence.get("lookup_result") == "found"
            and evidence.get("is_synthetic") is True
            and evidence.get("data_fresh") is True):
        return None
    raw = evidence.get("connectors")
    if not isinstance(raw, list):
        return None
    count = sum(1 for conn in raw
                if isinstance(conn, Mapping) and conn.get("status") == "Available")
    return count


def demo_alternative_answer(evidence: Sequence[object], language: str = "en") -> str:
    """Summarize only validated local synthetic observations; no geo claim."""
    data = tuple(evidence)
    if len(data) != 2:
        raise ValueError("Expected exactly two synthetic station lookups")
    ermont = _available_count(data[0], "DEMO-ERMONT")
    sannois = _available_count(data[1], "DEMO-SANNOIS")
    if ermont is None or sannois is None:
        return ("Ermont et Sannois sont des alternatives de d\u00e9mo fictives ; disponibilit\u00e9 non confirm\u00e9e." if
                language == "fr" else
                "Ermont and Sannois are fictional demo alternatives; I cannot confirm connector availability.")
    if language == "fr":
        return (f"Dans cette d\u00e9mo fictive, Ermont a {ermont} connecteurs disponibles "
                f"et Sannois en a {sannois}. Leurs distances r\u00e9elles ne sont pas v\u00e9rifi\u00e9es.")
    return (f"In this fictional demo, Ermont has {ermont} available connectors and "
            f"Sannois has {sannois}. Their real locations and distances are not verified.")


def v15_service_answer(utterance: str, station: str | None, *, evidence: object = None,
                       language: str = "en") -> tuple[str, tuple[str, ...]] | None:
    """Preserve V1.3 for existing stations; add explicit demo rates for the new two."""
    from .voice_natural_v13 import (
        _demo_connector_sentence, compose_demo_service_answer, connector_service_intents,
    )
    if not isinstance(utterance, str):
        return None
    station_key = re.sub(r"\s*\(demo\)$", "", station or "", flags=re.I).strip().casefold()
    if station_key not in {"ermont", "sannois"}:
        return compose_demo_service_answer(utterance, station, evidence=evidence, language=language)
    intents = connector_service_intents(utterance)
    if not any(x in intents for x in ("pricing", "nearby_transport")):
        return None
    fr = language == "fr"
    rate = voice_rates()[station_key]
    parts: list[str] = []
    if "connector" in intents:
        parts.append(_demo_connector_sentence(evidence, language))
    if "pricing" in intents:
        from .voice_conversation_v12 import _KWH
        match = _KWH.search(utterance)
        amount = None
        if match:
            try:
                energy = Decimal(match.group(1).replace(",", "."))
                if Decimal("0.1") <= energy <= Decimal("500"):
                    amount = (energy * rate).quantize(Decimal("0.01"))
            except InvalidOperation:
                pass
        if fr:
            sentence = f"Tarif fictif de d\u00e9mo \u00e0 {station_key.title()} : {str(rate).replace('.', ',')} euro par kWh."
            if amount is not None:
                sentence += f" Estimation : {str(amount).replace('.', ',')} euros hors frais."
        else:
            sentence = f"Fictional demo rate at {station_key.title()}: {rate} euros per kilowatt-hour, not a VOLTPOINT tariff."
            if amount is not None:
                sentence += f" Estimated charging cost: {amount} euros before fees."
        parts.append(sentence)
    if "nearby_transport" in intents:
        parts.append("Aucune distance ou station de transport r\u00e9elle n'est v\u00e9rifi\u00e9e." if fr
                     else "No real transport stops or walking distances are verified for this demo station.")
    return " ".join(parts), intents


_REFUND_REQUEST = re.compile(
    r"\b(?:refund|reimburse|reimbursement|money back|double charged|charged twice|"
    r"overcharged|duplicate (?:payment|charge)|charged (?:my card|me|but)|"
    r"payment (?:issue|problem|taken|failed|pending)|billing (?:issue|problem)|"
    r"pre.?authori[sz]ation|remboursement|rembourser|pr[e\u00e9]autorisation|"
    r"d[e\u00e9]bit[e\u00e9] deux fois)\b", re.I
)
_HUMAN_REQUEST = re.compile(
    r"\b(?:human (?:agent|support)|real (?:person|agent|customer care)|"
    r"(?:speak|talk|connect|transfer|put me through)\b.{0,30}\b(?:person|human|"
    r"agent|operator|support|customer care|someone|l2|level 2)|"
    r"level ?2|\bl2\b|escalat(?:e|ion)|conseiller humain|service client)\b", re.I
)
_CARD_LIKE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_AMOUNT = re.compile(r"(?:\u20ac\s*(\d{1,4}(?:[.,]\d{1,2})?)|"
                     r"\b(\d{1,4}(?:[.,]\d{1,2})?)\s*(?:euros?|eur)\b)", re.I)
_ISO_DATE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_YES = {"yes", "yes please", "sure", "please do", "i agree", "you can", "oui", "d'accord", "ok yes"}
_NO = {"no", "no thanks", "no thank you", "cancel", "not now", "non", "annuler"}


@dataclass(frozen=True)
class CareResponse:
    message: str
    outcome: str


class MockCareJourneyV15:
    """Ephemeral triage; no true refunds, cases, transfers or verification."""

    def __init__(self, language: str = "en") -> None:
        self.language = language
        self.reset()

    def reset(self) -> None:
        self.topic: str | None = None
        self.payment_state: str = "unknown"
        self.approx_amount_eur: str | None = None
        self.session_date: str | None = None
        self.handoff_consent_pending = False
        self.handoff_prepared = False

    def _collect_optional(self, utterance: str) -> None:
        match = _AMOUNT.search(utterance)
        if match:
            try:
                amount = Decimal((match.group(1) or match.group(2)).replace(",", "."))
                if Decimal("0.01") <= amount <= Decimal("9999.99"):
                    self.approx_amount_eur = str(amount.quantize(Decimal("0.01")))
            except InvalidOperation:
                pass
        date_match = _ISO_DATE.search(utterance)
        if date_match:
            try:
                date = datetime.strptime(date_match.group(1), "%Y-%m-%d").date()
                self.session_date = date.isoformat()
            except ValueError:
                pass

    def _record_payment_kind(self, text: str) -> None:
        if re.search(r"\b(?:duplicate|twice|double|two times)\b", text, re.I):
            self.payment_state = "duplicate_charge_reported"
        elif re.search(r"\b(?:pending|authorization|authorisation|hold|pre.?authori[sz]ation)\b", text, re.I):
            self.payment_state = "pending_authorization_reported"
        elif re.search(r"\b(?:completed|settled|posted|debited|actual charge|bank statement)\b", text, re.I):
            self.payment_state = "completed_charge_reported"

    def summary(self, station: str | None) -> str:
        chunks = ["refund review (mock)"] if self.topic == "refund" else ["general support (mock)"]
        if isinstance(station, str) and station.endswith("(DEMO)"):
            chunks.append("station=" + station)
        if self.payment_state != "unknown":
            chunks.append("payment=" + self.payment_state)
        if self.approx_amount_eur is not None:
            chunks.append("approx_EUR=" + self.approx_amount_eur)
        if self.session_date is not None:
            chunks.append("date=" + self.session_date)
        return "; ".join(chunks)

    def respond(self, text: str, *, station: str | None = None,
                language: str | None = None) -> CareResponse | None:
        if not isinstance(text, str) or not text.strip() or len(text) > 400:
            return None
        fr = (language or self.language) == "fr"
        normalized = " ".join(text.casefold().strip(" .!?\t\n").split())
        if self.handoff_consent_pending:
            if normalized in _YES:
                self.handoff_consent_pending = False
                self.handoff_prepared = True
                # Do not export this to a provider/tool; only synthetic demo audio.
                summary = self.summary(station)
                return CareResponse(
                    ("Accord not\u00e9. R\u00e9sum\u00e9 fictif pr\u00eat pour relecture : " + summary +
                     ". Aucun transfert ni ticket r\u00e9el." if fr else
                     "Consent noted. Mock Level 2 handoff summary ready for review: " + summary +
                     ". No real transfer, ticket, or refund was made."),
                    "handoff_draft_ready",
                )
            if normalized in _NO:
                self.handoff_consent_pending = False
                return CareResponse("D'accord. Aucun transfert." if fr else
                                    "Okay. No handoff will be made.", "handoff_cancelled")
            # A new substantive request replaces a pending consent. Never infer yes.
            self.handoff_consent_pending = False
        if _CARD_LIKE.search(text):
            return CareResponse(
                "Ne communiquez pas de num\u00e9ro complet de carte. Aucun d\u00e9tail de carte n'est requis." if fr else
                "Please don't share full card numbers or security codes. The demo doesn't need them.",
                "sensitive_payment_data_rejected",
            )
        if _HUMAN_REQUEST.search(text):
            self.handoff_consent_pending = True
            return CareResponse(
                "Je peux pr\u00e9parer un r\u00e9sum\u00e9 fictif pour un conseiller de niveau 2. Acceptez-vous que je le pr\u00e9pare ? Aucun appel ne sera transf\u00e9r\u00e9." if fr else
                "I can prepare a mock summary for a Level 2 support agent. May I prepare that summary? No real call will be transferred.",
                "handoff_consent_requested",
            )
        if _REFUND_REQUEST.search(text):
            self.topic = "refund"
            self._record_payment_kind(text)
            self._collect_optional(text)
            if self.payment_state == "pending_authorization_reported":
                return CareResponse(
                    "Cela pourrait \u00eatre une pr\u00e9autorisation, pas un remboursement approuv\u00e9. Je peux pr\u00e9parer une demande de v\u00e9rification fictive." if fr else
                    "A pending authorization may be a temporary hold, not a settled charge. I can prepare a mock review, but cannot release funds.",
                    "refund_pending_authorization",
                )
            if self.payment_state == "duplicate_charge_reported":
                return CareResponse(
                    "Je note un possible double paiement. Pouvez-vous donner le montant approximatif et la date, sans d\u00e9tail de carte ?" if fr else
                    "I noted a possible duplicate charge. What's the approximate amount and session date? Please don't share card details.",
                    "refund_duplicate_triage",
                )
            if self.payment_state == "completed_charge_reported":
                return CareResponse(
                    "Je note un d\u00e9bit d\u00e9clar\u00e9. Quel montant et quelle date, sans num\u00e9ro de carte ?" if fr else
                    "I noted a reported completed charge. What was the approximate amount and date? No card number is needed.",
                    "refund_completed_triage",
                )
            return CareResponse(
                "Je peux aider \u00e0 pr\u00e9parer une demande de remboursement fictive. S'agit-il d'une pr\u00e9autorisation ou d'un d\u00e9bit final ?" if fr else
                "I can help prepare a mock refund review. Does your bank show a pending authorization or a completed charge?",
                "refund_clarify_payment_state",
            )
        if self.topic == "refund":
            before = (self.payment_state, self.approx_amount_eur, self.session_date)
            self._record_payment_kind(text)
            self._collect_optional(text)
            if (self.payment_state, self.approx_amount_eur, self.session_date) != before:
                if before[0] == "unknown" and self.payment_state == "pending_authorization_reported":
                    return CareResponse(
                        "Une pr\u00e9autorisation peut \u00eatre une retenue temporaire. Je ne peux pas d\u00e9bloquer les fonds." if fr else
                        "A pending authorization can be a temporary bank hold, not a settled debit. I cannot release or refund funds.",
                        "refund_pending_authorization",
                    )
                if before[0] == "unknown" and self.payment_state in {"completed_charge_reported", "duplicate_charge_reported"}:
                    return CareResponse(
                        "Quel est le montant approximatif et la date de session, sans num\u00e9ro de carte ?" if fr else
                        "What was the approximate amount and session date? Please don't share card numbers.",
                        "refund_followup_details_requested",
                    )
                if self.payment_state == "unknown":
                    return CareResponse("Bien not\u00e9. Le paiement est-il en attente ou d\u00e9bit\u00e9 ?" if fr else
                                        "Noted for the mock review. Is the payment pending or completed?",
                                        "refund_details_recorded")
                return CareResponse(
                    "D\u00e9tails de d\u00e9mo not\u00e9s. Je peux pr\u00e9parer un r\u00e9sum\u00e9 pour un conseiller, sans remboursement r\u00e9el." if fr else
                    "Demo details noted. I can prepare a Level 2 summary, but I cannot issue or approve a refund.",
                    "refund_details_recorded",
                )
        return None
