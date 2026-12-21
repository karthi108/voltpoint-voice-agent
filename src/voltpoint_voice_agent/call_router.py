"""Per-call router (step 2): call reason + level + VOLTPOINT data for every caller turn.

For each turn the router
  1. classifies the call reason (Aircall codes from the Notion KB V3, see call_reasons.py),
  2. pulls the facts the agent needs from the VOLTPOINT backend (station status, open incidents,
     the caller's account and latest sessions),
  3. either answers directly (account questions such as "why are 49 euros blocked on my card?",
     information on any VOLTPOINT station) or returns a grounding note for the language model with
     the reason, the level policy (L0 answer, L1 guide, L2 Care team, L3 danger) and the facts.

It keeps the call's reasons for the post-call Salesforce tags (step 4). Offline, read-only, no model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
import json
import re

from .backend import ChargingSession, Customer, Station, default_backend
from .call_reasons import LEVEL_POLICY, REASONS, CallReason, classify

_PHONE_DIGITS = re.compile(r"(?:\+|00)?\d[\d .\-]{7,18}\d")
_LAST_SESSION = re.compile(
    r"\b(?:(?:my )?last (?:session|charge|charging)|how much (?:did i|was i|have i) (?:pay|paid|charged|been charged)|"
    r"derni[eè]re (?:session|recharge)|combien (?:j'ai|ai-je) pay[eé])\b", re.I)
_HOURS = re.compile(r"\b(?:open|close[sd]?|hours|24/7|night|ouvert\w*|ferm[eé]\w*|horaires?|nuit)\b", re.I)
_WHERE = re.compile(r"\b(?:where|address|located|access|how do i get|parking|adresse|o[uù]|acc[eè]s)\b", re.I)
_PAY = re.compile(r"\b(?:pay|payment|card|badge|app|payer|paiement|carte)\b", re.I)
_POWER = re.compile(r"\b(?:kw|kilowatts?|power|powerful|fast|rapide|puissance)\b", re.I)
_CONNECTOR_NO = re.compile(r"\b(?:connector|charger|borne|connecteur|point)\s*(?:number\s*)?"
                           r"(one|two|three|four|1|2|3|4|un|deux|trois|quatre)\b|"
                           r"\b(first|second|third|fourth|premier|deuxi[eè]me|troisi[eè]me)\b", re.I)
_NUM = {"one": 1, "1": 1, "un": 1, "first": 1, "premier": 1, "two": 2, "2": 2, "deux": 2, "second": 2,
        "deuxieme": 2, "deuxième": 2, "three": 3, "3": 3, "trois": 3, "third": 3, "troisieme": 3,
        "troisième": 3, "four": 4, "4": 4, "quatre": 4, "fourth": 4}
_RESOLVED = re.compile(
    r"\b(?:it(?:'s| is) (?:working|charging)(?: now)?|it works(?: now)?|it worked|that worked|"
    r"(?:it|the charge|charging) (?:has )?started|problem solved|all good now|"
    r"[çc]a (?:marche|charge|fonctionne|a march[eé]|a d[eé]marr[eé])|c'est bon|c'est r[eé]gl[eé]|"
    r"la (?:charge|recharge) a d[eé]marr[eé])\b", re.I)
_NEGATED = re.compile(r"\b(?:not|n't|never|still not|ne\b|pas|plus|toujours pas)\b", re.I)
_ACCOUNT_REASONS = ("4.5",)
_START_CODES = ("1.1", "1.3", "1.4", "1.5", "1.6", "1.17")
_STATUS_UPGRADE = {"Faulted": "1.9", "Disconnected": "1.7", "Unavailable": "1.12"}
_INFO_REASONS = ("3.1", "3.3", "3.4")


@dataclass
class RouteDecision:
    reason: CallReason | None
    kind: str = "none"            # none, account_ask, account_answer, account_not_found, station_info
    say: str | None = None        # direct answer (no model) when set
    note: str | None = None       # grounding note for the model otherwise
    station: str | None = None

    def log(self) -> str:
        r = self.reason
        return f"{r.code} {r.level} {self.kind}" if r else f"none {self.kind}"


def _number_words() -> dict[str, str]:
    """Spoken numbers 0-99 in English and French -> digits ('thirty nine' -> '39')."""
    en = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
          "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
          "nineteen"]
    fr = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix",
          "onze", "douze", "treize", "quatorze", "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf"]
    words = {w: str(i) for i, w in enumerate(en)}
    words.update({w: str(i) for i, w in enumerate(fr)})
    words.update({"zero": "0", "une": "1"})
    for t, tens in zip(range(2, 10), ["twenty", "thirty", "forty", "fifty", "sixty", "seventy",
                                       "eighty", "ninety"]):
        words[tens] = str(t * 10)
        for u in range(1, 10):
            words[f"{tens}-{en[u]}"] = str(t * 10 + u)
    for t, tens in zip(range(2, 7), ["vingt", "trente", "quarante", "cinquante", "soixante"]):
        words[tens] = str(t * 10)
        words[f"{tens}-et-un"] = str(t * 10 + 1)
        for u in range(2, 10):
            words[f"{tens}-{fr[u]}"] = str(t * 10 + u)
    for u in range(10, 20):                                   # soixante-dix .. soixante-dix-neuf
        words[f"soixante-{fr[u]}"] = str(60 + u)
    words["soixante-et-onze"] = "71"
    words["quatre-vingts"] = words["quatre-vingt"] = "80"
    for u in range(1, 20):
        words[f"quatre-vingt-{fr[u]}"] = str(80 + u)
    return words


_NUMBER_WORDS = _number_words()
_NUMBER_WORD_RE = re.compile(
    r"(?<![\w-])(" + "|".join(
        w.replace("-", r"[\s-]+") for w in sorted(_NUMBER_WORDS, key=len, reverse=True)
    ) + r")(?![\w-])", re.I)
_REPEAT_RE = re.compile(r"\b(double|triple)\s+(\d)\b", re.I)
_OH_RE = re.compile(r"(?<=\d)\s+oh\b|\boh\s+(?=\d)", re.I)


def spoken_digits(text: str) -> str:
    """'zero six three nine nine eight triple zero, two' -> '0 6 3 9 9 8 000 2'."""
    out = _NUMBER_WORD_RE.sub(
        lambda m: " " + _NUMBER_WORDS[re.sub(r"[\s-]+", "-", m.group(1).casefold())] + " ", text)
    out = re.sub(r"\s+", " ", out.replace(",", " "))
    for _ in range(2):                                        # 'double oh oh two'
        out = _OH_RE.sub(" 0 ", out)
    out = _REPEAT_RE.sub(lambda m: " " + m.group(2) * (2 if m.group(1).lower() == "double" else 3) + " ", out)
    return re.sub(r"(?<=\d)[\s.]+(?=\d)", "", out).strip()


def _phone_in(text: str) -> str | None:
    for match in _PHONE_DIGITS.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if digits.startswith("0033"):
            digits = digits[2:]
        if len(digits) == 10 and digits.startswith("0"):
            return "+33" + digits[1:]
        if len(digits) == 11 and digits.startswith("33"):
            return "+" + digits
    return None


def extract_phone(text: str) -> str | None:
    """A French number said as digits ('06 39 98 00 02', '+33 6 39 98 00 02') or in words
    ('zero six three nine nine eight triple zero two', 'zéro six trente-neuf quatre-vingt-dix-huit...')."""
    if not isinstance(text, str):
        return None
    return _phone_in(text) or _phone_in(spoken_digits(text))


def _digit_count(text: str) -> int:
    return len(re.findall(r"\d", spoken_digits(text))) if isinstance(text, str) else 0


PLUG_RULE = ("Live status is per charger, not per plug. A DC charger with two plugs "
             "(e.g. 'CCS + CHAdeMO') marked Available has at least one free plug, but not "
             "necessarily both (15 Dec 2026, Taverny: CHAdeMO unavailable, CCS available). Never "
             "promise a plug type on such a charger: say a plug is free and the caller should "
             "check the charger screen for their plug.")


def multi_plug_dc(c) -> bool:
    """DC charger with more than one plug type, e.g. 'CCS + CHAdeMO'."""
    return getattr(c, "current", None) == "DC" and "+" in (getattr(c, "standard", "") or "")


def not_in_live_system(backend, s) -> bool:
    """CPMS confirmed it doesn't publish this real station (e.g. a churned site)."""
    check = getattr(backend, "in_live_system", None)
    return bool(check) and not s.demo and not check(s.id)


# 15 Dec 2026: "I can't see its status right now" sounded temporary for Autohall Provins, a site
# CPMS lists as churned (long offline). Don't claim it closed: say what we know.
_NOT_LIVE_SAY = {
    False: "I can't find {name} in our live system, so I can't confirm it's in service. "
           "I'll note it for the support team.",
    True: "Je ne trouve pas {name} dans notre système de supervision, donc je ne peux pas "
          "confirmer qu'elle est en service. Je le signale à l'équipe support.",
}
NOT_LIVE_RULE = ("This station is NOT in VOLTPOINT's live supervision system (CPMS): it may no longer "
                 "be in service. Say you can't find it in the live system and can't confirm it's in "
                 "service; offer to note it for the support team. Never say it is available, working "
                 "or closed, and never say 'right now' or 'at the moment' about it.")


def _km_words(km: float, fr: bool) -> str:
    rounded = round(km * 2) / 2 if km < 3 else round(km)
    text = f"{rounded:g}".replace(".", "," if fr else ".")
    return f"{text} kilomètre{'s' if rounded > 1 else ''}" if fr else f"{text} kilometre{'s' if rounded != 1 else ''}"


NEARBY_POOL = 8        # nearest stations checked live; Taverny's live neighbours are 6th and 7th


def nearby_reply(backend, origin, language: str = "en", *, radius_km: float = 20.0, limit: int = 2) -> str:
    """Step 5.2 (15 Dec 2026): nearby VOLTPOINT stations from the real register, straight-line
    distance from the caller's station, availability only where CPMS gave a live status.
    Live-status stations first, so the caller hears where a charger is actually free."""
    fr = language == "fr"
    near = [(backend.station(s.id) or s, km) for s, km in backend.nearby(origin.id, radius_km)
            if not s.demo and not not_in_live_system(backend, s)][:NEARBY_POOL]
    near.sort(key=lambda x: (not any(c.status == "Available" for c in x[0].connectors), x[1]))
    near = near[:limit]
    if not near:
        return (f"Je ne vois pas d'autre station VOLTPOINT à moins de {int(radius_km)} kilomètres de {origin.name}."
                if fr else
                f"I don't see another VOLTPOINT station within {int(radius_km)} kilometres of {origin.name}.")
    parts = []
    for s, km in near:
        part = (f"{s.name}, à environ {_km_words(km, fr)}" if fr else f"{s.name}, about {_km_words(km, fr)} away")
        if s.live_status:
            free = sum(c.status == "Available" for c in s.connectors)
            part += (f", avec {free} bornes libres sur {len(s.connectors)}" if fr else
                     f", with {free} of {len(s.connectors)} chargers free")
        parts.append(part)
    joined = (" ; et " if fr else "; and ").join(parts)
    return (f"Près de {origin.name}, il y a {joined}." if fr else f"Near {origin.name}, there's {joined}.")


def register_station_facts(name: str, backend=None) -> dict | None:
    """Facts on a real VOLTPOINT station for the model's station tool, when the demo tool
    doesn't know the name (14 Dec 2026 call: "I couldn't find Taverny", then Taverny facts a
    turn later from the router). No live status exists for real stations: never say a
    connector is available or faulted. None when no station matches."""
    if not isinstance(name, str) or not name.strip():
        return None
    backend = backend or default_backend()
    matches = backend.match_stations(name)
    if not matches:
        return None
    if len(matches) > 1:
        return {"outcome": "several_stations", "count": len(matches),
                "examples": [s.name for s in matches[:5]],
                "rule": "several VOLTPOINT stations match: ask which one, do not pick"}
    s = matches[0]
    return {
        "outcome": "found", "name": s.name, "network": s.network, "city": s.city,
        **({"address": s.address} if s.address else {}),
        "opening_hours": s.opening_hours,
        "live_status_available": s.live_status,
        "connectors": [{"number": c.number, "power_kw": c.power_kw or "unknown", "standard": c.standard,
                        **({"status": c.status} if s.live_status and c.status != "Unknown" else {}),
                        **({"error_code": c.error_code} if s.live_status and c.error_code else {}),
                        **({"price_eur_per_kwh": str(c.energy_eur_per_kwh)}
                           if c.energy_eur_per_kwh is not None else {})}
                       for c in s.connectors],
        **({"in_live_system": False} if not_in_live_system(backend, s) else {}),
        "rule": (NOT_LIVE_RULE if not_in_live_system(backend, s) else
                 "VOLTPOINT station from the national register. There is no live connector status: "
                 "never say a connector is available, free or faulted. Use the price only if listed."
                 if not s.live_status else
                 "live status from VOLTPOINT supervision (CPMS). Connectors without a status: unknown. "
                 + PLUG_RULE),
    }


def _money(amount: Decimal, fr: bool) -> str:
    euros, cents = divmod(int((amount * 100).quantize(Decimal("1"))), 100)
    if cents == 0:
        return f"{euros} euros"
    return f"{euros} euros {cents:02d}" if fr else f"{euros} euros {cents:02d}"


def _when(started: datetime, now: datetime, fr: bool) -> str:
    hours = (now - started).total_seconds() / 3600
    if hours < 12:
        return "aujourd'hui" if fr else "today"
    if hours < 36:
        return "hier" if fr else "yesterday"
    days = round(hours / 24)
    return f"il y a {days} jours" if fr else f"{days} days ago"


_DAYS = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")
_DAY_NAMES = {
    False: ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    True: ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"),
}
_ALL_DAY = ((0, 24 * 60),)


def _week(hours: str) -> list[tuple[tuple[int, int], ...]] | None:
    """OSM-style 'Mo 08:00-12:00, Mo 14:00-19:00, ...' -> 7 days of (start, end) minutes, or None."""
    week: dict[str, list[tuple[int, int]]] = {d: [] for d in _DAYS}
    for part in hours.split(","):
        m = re.fullmatch(r"\s*(Mo|Tu|We|Th|Fr|Sa|Su)\s+(\d\d):(\d\d)-(\d\d):(\d\d)\s*", part)
        if not m:
            return None
        a, b = int(m.group(2)) * 60 + int(m.group(3)), int(m.group(4)) * 60 + int(m.group(5))
        if b in (0, 23 * 60 + 59):
            b = 24 * 60
        if not 0 <= a < b <= 24 * 60:
            return None
        week[m.group(1)].append((a, b))
    return [tuple(sorted(week[d])) for d in _DAYS]


def _clock_time(minutes: int, fr: bool) -> str:
    h, m = divmod(minutes, 60)
    if fr:
        return f"{h} h {m:02d}" if m else f"{h} h"
    if h in (0, 24) and not m:
        return "midnight"
    if h == 12 and not m:
        return "noon"
    return f"{h % 12 or 12}{f':{m:02d}' if m else ''} {'am' if h < 12 else 'pm'}"


def _slots(slots: tuple[tuple[int, int], ...], fr: bool) -> str:
    if slots == _ALL_DAY:
        return "24 heures sur 24" if fr else "all day"
    parts = [f"de {_clock_time(a, True)} à {_clock_time(b, True)}" if fr else
             f"{_clock_time(a, False)} to {_clock_time(b, False)}" for a, b in slots]
    return (" et ".join(parts)) if fr else "from " + " and ".join(parts)


def _hours_phrase(hours: str, fr: bool) -> str | None:
    """Opening hours as speech, or None when they are missing or unreadable."""
    hours = (hours or "").strip()
    if hours == "24/7":
        return "ouverte 24 heures sur 24, 7 jours sur 7" if fr else "open 24 hours a day, every day"
    m = re.fullmatch(r"(\d\d):\d\d-(\d\d):\d\d", hours)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if fr:
            return f"ouverte de {a} heures à {b if b else 24} heures"

        def en(h: int) -> str:
            return "midnight" if h in (0, 24) else f"{h % 12 or 12} {'am' if h < 12 else 'pm'}"
        return f"open from {en(a)} to {en(b)}"
    week = _week(hours)
    if week is None:
        return None
    if all(day == _ALL_DAY for day in week):
        return _hours_phrase("24/7", fr)
    names = _DAY_NAMES[fr]
    groups: list[tuple[int, int, tuple]] = []          # (first day, last day, slots)
    for i, day in enumerate(week):
        if groups and groups[-1][2] == day and groups[-1][1] == i - 1:
            groups[-1] = (groups[-1][0], i, day)
        else:
            groups.append((i, i, day))
    open_parts, closed = [], []
    for a, b, slots in groups:
        if (a, b) == (0, 6):
            days = "tous les jours" if fr else "every day"
        elif b == a + 1:
            days = f"{names[a]} et {names[b]}" if fr else f"{names[a]} and {names[b]}"
        else:
            days = (names[a] if a == b else
                    (f"du {names[a]} au {names[b]}" if fr else f"{names[a]} to {names[b]}"))
        if not slots:
            closed.append((f"le {days}" if fr else f"on {days}") if a == b else
                          (f"les {days}" if fr else f"on {days}") if b == a + 1 else days)
        elif fr:
            article = "le " if a == b else ("les " if b == a + 1 else "")
            open_parts.append(f"{article}{days} {_slots(slots, True)}")
        else:
            open_parts.append(f"{days} {_slots(slots, False)}")
    and_ = " et " if fr else " and "
    text = ("ouverte " if fr else "open ") + ", ".join(open_parts)
    if closed:
        text += (", fermée " if fr else ", and closed ") + and_.join(closed)
    return text


_PAY_WORDS = {
    "app": ("the VOLTPOINT app", "l'application VOLTPOINT"),
    "webapp_qr": ("the QR code", "le QR code"),
    "rfid": ("an RFID badge", "un badge RFID"),
    "card_terminal": ("a bank card at the terminal", "une carte bancaire au terminal"),
    "roaming": ("another operator's card or app", "la carte ou l'appli d'un autre opérateur"),
}


def _join(items: list[str], fr: bool) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + (" ou " if fr else " or ") + items[-1]


class CallRouter:
    """Per-call RAM only. One instance per call."""

    def __init__(self, backend=None, language: str = "en", clock=None) -> None:
        self.backend = backend or default_backend()
        self.language = language
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.customer: Customer | None = None
        self.current: CallReason | None = None
        self.auth_method: str | None = None
        self.station: Station | None = None
        self.history: list[tuple[str, str]] = []      # (code, level), for Salesforce tags later
        self.articles_used: list[str] = []           # KB V3 ids used for grounding, for the case summary
        # Step 4: facts for the post-call record (Aircall tags, Salesforce case).
        self.statements: dict[str, str] = {}          # first thing the caller said for each reason
        self.resolved = False                         # caller confirmed it works during the call
        self.answered_directly = False                # the agent gave the information from VOLTPOINT data
        self.identification_failed = False
        self._pending: tuple[str, str] | None = None  # (kind, original question) awaiting a phone number
        self._id_attempts = 0
        self._candidates: list[Station] = []          # several stations match the place the caller named
        self._info_question: str | None = None        # last station-information question (price, hours...)

    # --- caller identity ---------------------------------------------------------------
    def identify_caller_id(self, phone: str | None) -> bool:
        """Caller ID from telephony (Aircall later; VOLTPOINT_DEMO_CALLER_ID in the demo)."""
        customer = self.backend.customer_by_phone(phone) if phone else None
        if customer is not None:
            self.customer = customer
        return customer is not None

    # --- main entry ----------------------------------------------------------------------
    def observe(self, text: str, *, station: str | None = None, language: str | None = None) -> RouteDecision:
        if language:
            self.language = language
        fr = self.language == "fr"
        if not isinstance(text, str) or not text.strip():
            return RouteDecision(None)
        if self.station is not None and not self.station.demo:
            # Pick up live CPMS status fetched since the station was first named.
            self.station = self.backend.station(self.station.id) or self.station
        if _RESOLVED.search(text) and not _NEGATED.search(text):
            self.resolved = True                      # KBC-41: SUCCESS only on the caller's own confirmation

        # 1. A phone number answering our identification question.
        if self._pending is not None:
            phone = extract_phone(text)
            if phone is not None:
                return self._identify_and_answer(phone)
            if _digit_count(text) >= 4 and self._id_attempts < 1:
                # Digits heard but not a whole number: ask again instead of letting the model guess.
                self._id_attempts += 1
                return RouteDecision(self.current, "account_ask", say=(
                    "Je n'ai pas eu le numéro complet. Pouvez-vous le redire, chiffre par chiffre ?" if fr else
                    "I didn't catch the whole number. Could you say it again, digit by digit?"))
            if self._id_attempts >= 1 or classify(text) is not None:
                self._pending = None              # caller moved on; don't insist

        # 2. Station: named now, else the call's verified station.
        matches = self.backend.match_stations(text)
        named = matches[0] if len(matches) == 1 else None
        self._candidates = matches if len(matches) > 1 else []
        if self._candidates:
            # 14 Dec 2026: "Is the Toulouse station open?" after Taverny: the caller moved on;
            # keep no old station in the facts, or the model mixes Taverny and Toulouse.
            self.station = None
        if named is not None:
            self.station = named
        elif station and not self._candidates:
            found = self.backend.find_station(station)
            if found is not None:
                self.station = found

        from .call_reasons import auth_method_in
        self.auth_method = auth_method_in(text) or self.auth_method
        status = self._connector_status(text)
        reason = classify(text, auth_method=self.auth_method, connector_status=status)
        if _LAST_SESSION.search(text):
            reason = REASONS["4.3"]
        elif (reason is None and self.current is not None and self.current.code in _START_CODES
              and status in _STATUS_UPGRADE):
            # "It won't start" then "it's connector two": the backend says connector two is
            # Faulted, so this is a Care L2 case (1.9), not an app problem (1.4).
            reason = REASONS[_STATUS_UPGRADE[status]]
        if reason is not None:
            self.current = reason
            if not self.history or self.history[-1][0] != reason.code:
                self.history.append((reason.code, reason.level))
            self.statements.setdefault(reason.code, text.strip()[:160])

        # 3. Account questions: answer from the caller's sessions, identifying them first.
        account_kind = ("hold" if reason is not None and reason.code in _ACCOUNT_REASONS else
                        "last_session" if _LAST_SESSION.search(text) else None)
        if account_kind:
            if self.customer is None:
                self._pending, self._id_attempts = (account_kind, text), 0
                return RouteDecision(reason, "account_ask", say=(
                    "Je peux vérifier. Quel est le numéro de portable de votre compte VOLTPOINT ?" if fr else
                    "I can check that. What's the mobile number on your VOLTPOINT account?"))
            self.answered_directly = True
            return RouteDecision(reason, "account_answer", say=self._account_answer(account_kind, fr))

        # 4. Information on any VOLTPOINT station (hours, access, payment; price/power beyond the demo area).
        question = text
        if reason is not None and reason.code in _INFO_REASONS:
            self._info_question = text
        elif (reason is None and (named is not None or self._candidates) and self._info_question
              and self.current is not None and self.current.code in _INFO_REASONS
              and "?" not in text and len(text.split()) <= 6):
            # 14 Dec 2026: "What's the price at...?" / "Which station?" / "Taverny." -> answer the
            # price at Taverny instead of forgetting the question. Only for a bare station answer:
            # 15 Dec "Is the Provins station working?" is a new question, not the old price one.
            reason, question = self.current, f"{self._info_question} {text}"
        if reason is not None and reason.code in _INFO_REASONS and self._candidates:
            return RouteDecision(reason, "station_choice", say=self._which_station(fr))
        if reason is not None and reason.code in _INFO_REASONS and self.station is not None:
            # 15 Dec 2026: "And what's the price there?" after Taverny asked "which station?" 4 times.
            # A follow-up about the call's real (non-demo) station is answered like a named one.
            info = self._station_info(question, self.station,
                                      named is not None or not self.station.demo, fr)
            if info:
                self._info_question = None        # answered: don't replay it on the next station
                self.answered_directly = True
                return RouteDecision(reason, "station_info", say=info, station=self.station.name)

        # 5. Otherwise: grounding for the model (current reason carries over to follow-ups).
        active = reason or self.current
        return RouteDecision(reason, "note" if active else "none",
                             note=self.grounding_note(active, text) if active else None,
                             station=self.station.name if self.station else None)

    # --- helpers -------------------------------------------------------------------------
    def _connector_status(self, text: str) -> str | None:
        station = self.backend.find_station(text) or self.station
        if station is None:
            return None
        m = _CONNECTOR_NO.search(text)
        if m:
            n = _NUM.get((m.group(1) or m.group(2)).casefold())
            conn = next((c for c in station.connectors if c.number == n), None)
            return conn.status if conn else None
        statuses = {c.status for c in station.connectors}
        return "Disconnected" if statuses == {"Disconnected"} else None

    def _identify_and_answer(self, phone: str) -> RouteDecision:
        fr = self.language == "fr"
        kind, _question = self._pending
        reason = self.current
        customer = self.backend.customer_by_phone(phone)
        if customer is None:
            self._id_attempts += 1
            if self._id_attempts >= 2:
                self._pending = None
                self.identification_failed = True
                return RouteDecision(reason, "account_not_found", say=(
                    "Je ne trouve pas de compte avec ce numéro. Je le note pour l'équipe support." if fr else
                    "I can't find an account with that number. I'll note it for the support team."))
            return RouteDecision(reason, "account_not_found", say=(
                "Je ne trouve pas ce numéro. Pouvez-vous le redire, chiffre par chiffre ?" if fr else
                "I can't find that number. Could you say it again, digit by digit?"))
        self.customer, self._pending = customer, None
        self.answered_directly = True
        greeting =f"Merci, {customer.first_name}. " if fr else f"Thanks, {customer.first_name}. "
        return RouteDecision(reason, "account_answer", say=greeting + self._account_answer(kind, fr))

    def _station_name(self, station_id: str) -> str:
        s = self.backend.station(station_id)
        return s.name if s else station_id

    def _account_answer(self, kind: str, fr: bool) -> str:
        sessions = self.backend.sessions(self.customer.id, limit=5)
        now = self._clock()
        if not sessions:
            return ("Je ne vois aucune recharge récente sur votre compte." if fr else
                    "I don't see any recent charging sessions on your account.")
        if kind == "last_session":
            return self._session_summary(sessions[0], now, fr)
        with_hold = [s for s in sessions if s.preauth is not None]
        if not with_hold:
            return ("Je ne vois pas d'empreinte bancaire sur vos recharges récentes. Elle vient peut-être "
                    "d'un autre opérateur." if fr else
                    "I don't see a card hold on your recent sessions. It may come from another operator.")
        s = next((x for x in with_hold if x.preauth.state == "held"), with_hold[0])
        p, where, when = s.preauth, self._station_name(s.station_id), _when(s.started_at, now, fr)
        amount = _money(p.amount_eur, fr)
        if p.state == "held" and s.status == "charging":
            return (f"Ces {amount} sont une empreinte pour votre recharge en cours à {where}. À la fin, vous ne payez "
                    f"que l'énergie utilisée, {_money(s.amount_eur, fr)} pour l'instant, et le reste est libéré." if fr else
                    f"The hold of {amount} is for your charge in progress at {where}. When you stop, you only pay for "
                    f"what you used, {_money(s.amount_eur, fr)} so far, and the rest is released.")
        if p.state == "held" and s.auth_method != "card_terminal":
            # The 24-hour rule in KBC-17 is for the payment terminal only: no timing for other holds.
            return (f"Votre recharge à {where} {when} n'a pas démarré, donc rien n'a été facturé : les {amount} "
                    f"sont une empreinte, pas un débit. Elle est annulée automatiquement ; votre banque met ensuite "
                    f"à jour votre compte, sans date garantie." if fr else
                    f"Your session at {where} {when} didn't start, so nothing was charged: the {amount} is a hold, "
                    f"not a payment. It's cancelled automatically. Your bank then updates your account, but the "
                    f"exact timing depends on your bank.")
        if p.state == "held":
            # Wording from KB V3 KBC-17 ("Empreinte"): cancelled automatically, usually within 24 hours;
            # the bank then updates the account with no guaranteed date. Never promise a date.
            return (f"Votre recharge à {where} {when} n'a pas démarré, donc rien n'a été facturé : les {amount} "
                    f"sont une empreinte, pas un débit. Elle est annulée automatiquement, en général sous 24 heures ; "
                    f"votre banque met ensuite à jour votre compte, sans date garantie." if fr else
                    f"Your session at {where} {when} didn't start, so nothing was charged: the {amount} is a hold, "
                    f"not a payment. It's cancelled automatically, usually within 24 hours. Your bank then updates "
                    f"your account, but the exact timing depends on your bank.")
        if p.state == "captured":
            return (f"L'empreinte de votre recharge à {where} {when} a servi à la payer : {_money(s.amount_eur, fr)} "
                    f"pour {s.kwh} kilowattheures." if fr else
                    f"The hold from your session at {where} {when} was used to pay for it: "
                    f"{_money(s.amount_eur, fr)} for {s.kwh} kilowatt-hours.")
        return (f"L'empreinte de votre recharge à {where} {when} est déjà annulée de notre côté. Votre banque "
                f"met ensuite à jour votre compte, sans date garantie." if fr else
                f"The hold from your session at {where} {when} has already been cancelled on our side. "
                f"Your bank then updates your account, but the exact timing depends on your bank.")

    def _session_summary(self, s: ChargingSession, now: datetime, fr: bool) -> str:
        where, when = self._station_name(s.station_id), _when(s.started_at, now, fr)
        if s.status == "failed_to_start":
            return (f"Votre dernière recharge, à {where} {when}, n'a pas démarré. Rien n'a été facturé." if fr else
                    f"Your last session, at {where} {when}, didn't start. Nothing was charged.")
        if s.status == "charging":
            return (f"Vous êtes en train de charger à {where} : {s.kwh} kilowattheures pour l'instant, "
                    f"soit {_money(s.amount_eur, fr)}." if fr else
                    f"You're charging at {where} right now: {s.kwh} kilowatt-hours so far, "
                    f"which is {_money(s.amount_eur, fr)}.")
        stopped = s.status == "stopped_by_station"
        if fr:
            return (f"Votre dernière recharge, à {where} {when} : {s.kwh} kilowattheures pour "
                    f"{_money(s.amount_eur, fr)}." + (" La borne l'a arrêtée avant la fin." if stopped else ""))
        return (f"Your last session, at {where} {when}: {s.kwh} kilowatt-hours for {_money(s.amount_eur, fr)}."
                + (" The charger stopped it early." if stopped else ""))

    def _station_info(self, text: str, s: Station, named_now: bool, fr: bool) -> str | None:
        """Hours, access and payment for any station; price, power and availability only outside
        the demo area (the three demo stations keep their existing, tested answers)."""
        in_cluster = s.id in {x.id for x, _ in self.backend.voice_cluster()}
        and_ = " et " if fr else " and "
        parts: list[str] = []
        if _HOURS.search(text):
            hours = _hours_phrase(s.opening_hours, fr)
            if hours is None:
                parts.append(f"Je n'ai pas les horaires de {s.name}." if fr else
                             f"I don't have the opening hours for {s.name}.")
            else:
                parts.append(f"La station {s.name} est {hours}." if fr and s.source != "dummy" else
                             f"La station de {s.name} est {hours}." if fr else f"{s.name} is {hours}.")
        if _WHERE.search(text):
            street = re.sub(r",?\s*\d{4,5}\s+[^,]+$", "", s.address).strip(" ,")
            if street:
                parts.append(f"Elle se trouve {street}, à {s.city}." if fr else f"It's at {street}, in {s.city}.")
            else:
                parts.append(f"Elle se trouve à {s.city}." if fr else
                             f"It's in the {s.site.lower()}, in {s.city}." if s.site else f"It's in {s.city}.")
        if _PAY.search(text) and not re.search(r"\bhow much\b|combien", text, re.I):
            ways = _join([_PAY_WORDS[p][1 if fr else 0] for p in s.payment if p in _PAY_WORDS], fr)
            # CPMS-only stations carry no payment list: say so, never guess.
            parts.append(f"Vous pouvez payer avec {ways}." if fr and ways else
                         f"You can pay with {ways}." if ways else
                         f"Je n'ai pas les moyens de paiement de {s.name}." if fr else
                         f"I don't have the payment options for {s.name}.")
        if not in_cluster and named_now:
            if re.search(r"price|cost|how much|tarif|prix|combien|co[uû]t", text, re.I):
                parts.append(self._price_sentence(s, fr))
            if _POWER.search(text):
                kws = [str(k) for k in sorted({c.power_kw for c in s.connectors if c.power_kw > 0},
                                              reverse=True)]
                parts.append(f"Je n'ai pas la puissance des bornes de {s.name}." if fr and not kws else
                             f"I don't have the charger power for {s.name}." if not kws else
                             f"{s.name} a des bornes de {and_.join(kws)} kilowatts." if fr else
                             f"{s.name} has {and_.join(kws)} kilowatt chargers.")
            if re.search(r"available|free|disponible|libre|working|work|marche|fonctionne", text, re.I):
                if not_in_live_system(self.backend, s):
                    parts.append(_NOT_LIVE_SAY[fr].format(name=s.name))
                elif not s.live_status:
                    parts.append(f"Je ne vois pas la disponibilité en temps réel de {s.name} pour le moment. "
                                 f"La station a {len(s.connectors)} points de charge." if fr else
                                 f"I can't see live availability for {s.name} right now. "
                                 f"It has {len(s.connectors)} charge points.")
                else:
                    free = sum(c.status == "Available" for c in s.connectors)
                    down = sum(c.status == "Faulted" for c in s.connectors)
                    parts.append(f"À {s.name}, {free} bornes sur {len(s.connectors)} sont disponibles en ce moment."
                                 if fr else
                                 f"At {s.name}, {free} of the {len(s.connectors)} chargers are available right now.")
                    if down:
                        parts.append(f"{down} hors service." if fr else f"{down} out of order.")
                    if any(c.status == "Available" and multi_plug_dc(c) for c in s.connectors):
                        # 15 Dec 2026: the longer version made a 37-word reply.
                        parts.append("Sur les bornes rapides, l'écran indique quelle prise est libre."
                                     if fr else
                                     "On the fast chargers, the screen shows which plug is free.")
            if not parts:
                hours = _hours_phrase(s.opening_hours, fr)
                top = max(c.power_kw for c in s.connectors)
                lead = (f"La station {s.name} est {hours}" if fr and hours and not top else
                        f"{s.name} is {hours}" if hours and not top else
                        f"{s.name} a {len(s.connectors)} points de charge" if fr and not top else
                        f"{s.name} has {len(s.connectors)} charge points" if not top else
                        f"{s.name} est {hours}, avec des bornes jusqu'à {top} kilowatts" if fr and hours else
                        f"{s.name} a des bornes jusqu'à {top} kilowatts" if fr else
                        f"{s.name} is {hours}, with chargers up to {top} kilowatts" if hours else
                        f"{s.name} has chargers up to {top} kilowatts")
                t = s.tariff
                if t is not None and t.energy_max_eur_per_kwh is None:
                    cents = int(t.energy_eur_per_kwh * 100)
                    lead += (f", à {cents} centimes le kilowattheure" if fr else f", at {cents} cents per kilowatt-hour")
                parts.append(lead + ".")
        return " ".join(parts) or None

    def _which_station(self, fr: bool) -> str:
        """Several VOLTPOINT stations match: ask which one, never pick for the caller."""
        c = self._candidates
        cities = {s.city for s in c}
        examples = _join([s.name for s in c[:3]], fr)
        if len(cities) == 1:
            city = next(iter(cities))
            lead = (f"VOLTPOINT a {len(c)} stations à {city}." if fr else f"VOLTPOINT has {len(c)} stations in {city}.")
        else:
            lead = (f"{len(c)} stations VOLTPOINT correspondent." if fr else f"{len(c)} VOLTPOINT stations match that name.")
        return (f"{lead} Laquelle ? Par exemple {examples}." if fr else f"{lead} Which one? For example {examples}.")

    @staticmethod
    def _price_sentence(s: Station, fr: bool) -> str:
        """Published price only. Per charger type when the charge points differ."""
        t = s.tariff
        if t is None:
            # 17 Dec call: "published price" confused the caller ("what do you mean by
            # published?"). Plain words, and no offer to "check" something it can't check.
            return (f"Je n'ai pas le tarif de {s.name}, donc je ne peux pas vous dire combien coûte la recharge." if fr else
                    f"I don't have the price for {s.name}, so I can't tell you what charging costs there.")
        fee = ""
        if t.session_fee_eur:
            fee = (f", plus {int(t.session_fee_eur * 100)} centimes par session" if fr else
                   f", plus a {int(t.session_fee_eur * 100)} cent session fee")
        if t.energy_max_eur_per_kwh is None:
            cents = int(t.energy_eur_per_kwh * 100)
            return (f"À {s.name}, la recharge coûte {cents} centimes le kilowattheure{fee}." if fr else
                    f"At {s.name}, charging costs {cents} cents per kilowatt-hour{fee}.")
        by_price: dict[Decimal, set[int]] = {}
        for c in s.connectors:
            if c.energy_eur_per_kwh is not None:
                by_price.setdefault(c.energy_eur_per_kwh, set()).add(c.power_kw)
        items = []
        for price in sorted(by_price):
            kws = (" et " if fr else " and ").join(str(k) for k in sorted(by_price[price]))
            unit = ("" if items else " le kilowattheure") if fr else ("" if items else " per kilowatt-hour")
            items.append(f"{int(price * 100)} centimes{unit} sur les bornes de {kws} kilowatts" if fr else
                         f"{int(price * 100)} cents{unit} on the {kws} kilowatt chargers")
        joined = (" et " if fr else " and ").join(items)
        return (f"À {s.name}, la recharge coûte {joined}{fee}." if fr else
                f"At {s.name}, charging costs {joined}{fee}.")

    def knowledge_for(self, reason: CallReason, text: str | None = None):
        """Step 3: the validated KB V3 article for this reason (keyword fallback), or None."""
        from .knowledge import default_knowledge
        kb = default_knowledge()
        return kb.for_reason(reason.code) or (kb.search(text) if text else None)

    def grounding_note(self, reason: CallReason, text: str | None = None) -> str:
        from .knowledge import default_knowledge
        article = self.knowledge_for(reason, text)
        if article is not None:
            self.articles_used.append(article.kbc_id)
            knowledge = default_knowledge().guidance(article)
        else:
            knowledge = ("No validated VOLTPOINT KB article covers this call reason yet (Notion gate: Publié + "
                         "Voice-ready). Do not invent procedures or steps: clarify the situation, use only the "
                         "facts below, and offer to prepare a summary for the support team.")
        facts: dict[str, object] = {}
        if self.station is not None:
            s = self.station
            facts["station"] = {
                "name": s.name, "network": s.network, "opening_hours": s.opening_hours,
                **({"address": s.address} if s.address else {}),
                "live_status_available": s.live_status,
                "connectors": [{"number": c.number, "power_kw": c.power_kw or "unknown", "current": c.current,
                                "standard": c.standard, "status": c.status,
                                **({"error_code": c.error_code} if c.error_code else {}),
                                **({"price_eur_per_kwh": str(c.energy_eur_per_kwh)}
                                   if c.energy_eur_per_kwh is not None else {})}
                               for c in s.connectors],
                **({"plug_rule": PLUG_RULE}
                   if s.live_status and any(multi_plug_dc(c) for c in s.connectors) else {}),
                **({"in_live_system": False, "live_rule": NOT_LIVE_RULE}
                   if not_in_live_system(self.backend, s) else {}),
                "open_incidents": [{"connector_evse": i.evse_id, "category": i.category,
                                    "what_to_tell_the_caller": i.customer_message}
                                   for i in self.backend.incidents(s.id)],
            }
        elif self._candidates:
            facts["stations_matching_the_place_named"] = {
                "count": len(self._candidates), "examples": [s.name for s in self._candidates[:5]],
                "rule": "several stations match: ask which one, do not pick"}
        if self.customer is not None:
            c = self.customer
            facts["caller"] = {"first_name": c.first_name, "customer_type": c.customer_type,
                               "app_account": c.app_account, "account_status": c.account_status,
                               "has_rfid_badge": bool(c.rfid_badge),
                               "name_rule": f"the account belongs to {c.first_name}; never call the caller by "
                                            "any other name (speech recognition mishears names). If they say "
                                            "it's not their name, say the number is registered to "
                                            f"{c.first_name} and ask if they're calling for that account"}
            last = self.backend.sessions(c.id, limit=1)
            if last:
                s0 = last[0]
                facts["latest_session"] = {"station": self._station_name(s0.station_id), "status": s0.status,
                                           "failure_code": s0.failure_code, "auth_method": s0.auth_method}
        else:
            facts["caller"] = {"identified": False,
                               "rule": "the caller's account is not identified: never say you found, "
                                       "have or confirmed their number or account, and don't call "
                                       "them by a name (speech recognition mishears names)"}
        if self.auth_method:
            facts["caller_starts_charging_with"] = self.auth_method
        return (
            f"Call reason {reason.code} \"{reason.label}\", level {reason.level}. "
            f"{LEVEL_POLICY[reason.level]} Use the facts below as current VOLTPOINT data; do not read "
            f"codes, ids or JSON aloud, and never invent prices, dates or procedures.\n"
            f"{knowledge}\n" + json.dumps(facts, ensure_ascii=False)
        )
