"""Per-session conversational memory and interrupted-speech checkpoints.

Provider independent; no filesystem, network, credentials or persistent storage.
The current adapter only accepts verified *synthetic* station evidence. A real
station adapter requires an independent authorization and provenance contract.
"""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import re
import time
import unicodedata


_WORD = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*", re.UNICODE)
_NAME = re.compile(
    r"\b(?:my name is|this is|i am|i'm)\s+([a-z][a-z'\u2019-]{1,29})\b",
    re.IGNORECASE,
)
_NOT_NAMES = {
    "at", "in", "here", "there", "standing", "charging", "trying", "stuck",
    "having", "looking", "using", "calling", "a", "an", "the", "not", "on",
    "unable", "ready", "fine", "okay", "ok", "good", "from", "going",
}
_STATUSES = {"Available", "Charging", "Faulted", "Unavailable", "Disconnected"}

def _station_key(value: str) -> str:
    """Conservative exact alias matching; never a fuzzy station selection."""
    raw = unicodedata.normalize("NFKD", value.casefold())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    normalized = " ".join(re.findall(r"[a-z0-9]+", raw))
    parts = normalized.split()
    while parts and parts[-1] in ("station", "demo"):
        parts.pop()
    return " ".join(parts)



def _tokens(text: str) -> list[str]:
    return [match.group(0).casefold().replace("\u2019", "'") for match in _WORD.finditer(text)]


def _unsaid_tail(generated: str, heard: str) -> str | None:
    """Return only an aligned suffix; don't guess what actually played."""
    words = list(_WORD.finditer(generated))
    heard_words = _tokens(heard)
    if len(heard_words) < 2 or len(heard_words) > len(words):
        return None
    position = len(heard_words)
    for index, word in enumerate(heard_words):
        if _tokens(words[index].group(0)) != [word]:
            position = _fuzzy_position(words, heard_words)
            if position is None:
                return None
            break
    # Transcript alignment is approximate; repeat at most one word for safety.
    start = words[max(0, min(position, len(words)) - 1)].start()
    remaining = generated[start:].strip()
    if len(remaining) < 16 or len(remaining) > 850:
        return None
    return remaining


def _fuzzy_position(words, heard_words: list[str]) -> int | None:
    """V1.5.5: where the heard prefix ends in the spoken text, tolerating rewording.

    The room transcript holds the raw LLM text ("a fictional demo station") while TTS
    received the shortened text ("a sample station"), so exact alignment failed and
    "continue" lost the interrupted answer (1 Dec 2026 local call). Require most heard
    words to match in order; otherwise refuse, as before.
    """
    import difflib

    spoken = [(_tokens(m.group(0)) or [""])[0] for m in words]
    matcher = difflib.SequenceMatcher(a=heard_words, b=spoken, autojunk=False)
    blocks = [b for b in matcher.get_matching_blocks() if b.size]
    if not blocks or sum(b.size for b in blocks) < 0.6 * len(heard_words):
        return None
    last = blocks[-1]
    trailing = len(heard_words) - (last.a + last.size)
    if trailing > 3:
        return None
    return last.b + last.size + trailing


@dataclass
class _Pending:
    generated: str
    heard: str


class VoiceCallMemory:
    """Per-call state; updates never print or persist caller information."""

    def __init__(self, language: str = "en") -> None:
        self.language = language if language in ("en", "fr") else "en"
        self.clear()

    def clear(self) -> None:
        self.caller_name: str | None = None
        self.station: str | None = None
        self.stated_station: str | None = None
        self.topic: str | None = None
        self.connectors: tuple[tuple[str, str], ...] = ()
        self._verified_evidence: dict[str, object] | None = None
        self._station_aliases: frozenset[str] = frozenset()
        self._observed_monotonic: float | None = None
        self._pending: _Pending | None = None
        self._drafts: dict[str, str] = {}
        self._awaiting: deque[str] = deque()

    def observe_user(self, transcript: str) -> None:
        if not isinstance(transcript, str):
            return
        candidate = _NAME.search(transcript[:250])
        if not candidate:
            return
        name = candidate.group(1)
        if name.casefold() in _NOT_NAMES:
            return
        after = transcript[candidate.end():].lstrip().casefold()
        if after.startswith(("station", "charger", "charging", "connector")):
            return
        self.caller_name = name[0].upper() + name[1:].lower()

    @staticmethod
    def command(text: str) -> str | None:
        if not isinstance(text, str):
            return None
        normalized = " ".join(re.sub(r"[.!?\u2026]+", " ", text.casefold()).split())
        if not normalized or len(normalized) > 115:
            return None
        if normalized in {
            "hello", "hi", "hello there", "hey", "hello again", "are you there",
            "you there", "can you hear me", "allo", "all\u00f4", "vous \u00eates l\u00e0",
        }:
            return "checkin"
        if normalized in {
            "continue", "please continue", "now continue", "just continue",
            "okay now continue", "ok now continue", "yes continue", "go on",
            "carry on", "resume", "keep going", "finish what you were saying",
            "continue what you were saying", "pick up where you left off",
            "continuez", "continuer", "reprends", "reprenez", "vas-y", "poursuis",
        } or (
            ("continue" in normalized or "go on" in normalized or "reprend" in normalized)
            and any(s in normalized for s in (
                "you were saying", "where you left off", "before", "just continue",
                "ce que vous disiez", "o\u00f9 tu en \u00e9tais", "d'avant",
            ))
            and "charging" not in normalized
        ):
            return "resume"
        return None

    def remember_station_mention(self, name: object) -> None:
        """Keep caller-reported location separate from tool-verified observations."""
        if isinstance(name, str) and 2 <= len(name.strip()) <= 85:
            self.stated_station = name.strip()

    def remember_topic(self, topic: object) -> None:
        if isinstance(topic, str) and topic in {
            "charging_not_starting", "alternative_connector", "stuck_cable",
            "charging_stopped", "pricing", "payment", "app", "handover",
        }:
            self.topic = topic

    def remember_verified_station(self, evidence: object) -> bool:
        if not isinstance(evidence, dict):
            return False
        if (evidence.get("outcome") != "found" or
                evidence.get("is_synthetic") is not True or
                evidence.get("data_fresh") is not True):
            return False
        station = evidence.get("station_name")
        if not isinstance(station, str) or not 1 <= len(station) <= 85:
            return False
        connectors = evidence.get("connectors")
        if not isinstance(connectors, list):
            return False
        validated: list[tuple[str, str]] = []
        for entry in connectors[:8]:
            if not isinstance(entry, dict):
                continue
            code, status = entry.get("connector_id"), entry.get("status")
            if (isinstance(code, str) and re.fullmatch(r"[\w-]{1,60}", code)
                    and status in _STATUSES):
                validated.append((code, status))
        if self.station and _station_key(self.station) != _station_key(station):
            self.discard_interrupted_reply()
        self.station = station
        self.stated_station = station
        self.connectors = tuple(validated)
        self._verified_evidence = deepcopy(evidence)
        aliases = (station, evidence.get("requested_station"))
        self._station_aliases = frozenset(
            _station_key(value) for value in aliases
            if isinstance(value, str) and _station_key(value)
        )
        self._observed_monotonic = time.monotonic()
        return True

    def cached_station(self, query: str, *, max_age_s: float = 20.0) -> dict[str, object] | None:
        """Bounded, exact-alias cache. Never upgrades unverified input to fact."""
        if (not isinstance(query, str) or not 0 < max_age_s <= 120
                or self._verified_evidence is None or self._observed_monotonic is None
                or time.monotonic() - self._observed_monotonic > max_age_s
                or _station_key(query) not in self._station_aliases):
            return None
        return deepcopy(self._verified_evidence)

    def public_context(self) -> dict[str, object]:
        # This enters a model prompt only during the live session; never a log.
        context: dict[str, object] = {}
        if self.caller_name:
            context["caller_introduced_first_name"] = self.caller_name
        if self.stated_station and not self.station:
            context["caller_stated_station_unverified"] = self.stated_station
        if self.station:
            context["verified_fictional_station"] = self.station
            context["verified_fictional_connectors"] = [
                {"connector_id": key, "status": status} for key, status in self.connectors
            ]
        if self.topic:
            context["current_issue_topic"] = self.topic
        return context

    def speech_created(self, speech_id: str) -> None:
        if not speech_id or speech_id in self._drafts:
            return
        self._drafts[speech_id] = ""
        self._awaiting.append(speech_id)
        # Memory bounded even if the SDK never delivers a completion callback.
        while len(self._drafts) > 12:
            oldest = next(iter(self._drafts))
            self._drafts.pop(oldest, None)
            self._awaiting = deque(x for x in self._awaiting if x != oldest)

    def begin_utterance(self) -> str | None:
        while self._awaiting:
            candidate = self._awaiting.popleft()
            if candidate in self._drafts:
                return candidate
        return None

    def record_generated(self, speech_id: str | None, text: str) -> None:
        if speech_id not in self._drafts or not isinstance(text, str):
            return
        remaining = 1200 - len(self._drafts[speech_id])
        if remaining > 0:
            self._drafts[speech_id] += text[:remaining]

    def speech_done(self, speech_id: str, interrupted: bool, items: object) -> None:
        self._awaiting = deque(x for x in self._awaiting if x != speech_id)
        generated = self._drafts.pop(speech_id, "").strip()
        if not interrupted or not generated:
            return
        heard = ""
        if isinstance(items, (list, tuple)):
            for item in items:
                if getattr(item, "role", None) == "assistant":
                    candidate = getattr(item, "text_content", None)
                    if isinstance(candidate, str) and candidate.strip():
                        heard = candidate.strip()
        # Preserve the previous context through a check-in; new genuine user
        # questions supersede it separately in on_user_turn_completed.
        self._pending = _Pending(generated=generated, heard=heard)

    @property
    def has_interrupted_reply(self) -> bool:
        return self._pending is not None

    def discard_interrupted_reply(self) -> None:
        self._pending = None

    def _recap(self) -> str:
        if self.station and self.connectors and self.topic in {
            None, "charging_not_starting", "alternative_connector", "charging_stopped"
        }:
            details = []
            french_status = {
                "Available": "disponible", "Charging": "en charge",
                "Faulted": "en défaut", "Unavailable": "indisponible",
                "Disconnected": "déconnecté",
            }
            for connector, status in self.connectors[:3]:
                number = re.search(r"(\d+)$", connector)
                suffix = number.group(1) if number else connector
                if self.language == "fr":
                    details.append(f"connecteur {suffix} : {french_status[status]}")
                else:
                    details.append(f"connector {suffix} is {status.lower()}")
            status_text = ", ".join(details)
            if self.language == "fr":
                return (f"Dans cette démo fictive, à {self.station}, "
                        f"voici l'état observé : {status_text}. "
                        "La disponibilité ne garantit pas une recharge réussie.")
            return (f"In this fictional demo at {self.station}, {status_text}. "
                    "An available connector does not guarantee a successful charge.")
        if self.language == "fr":
            return "Je n'ai pas la suite exacte. Quelle partie souhaitez-vous reprendre ?"
        return "I don't have the exact unfinished sentence. Which part should I revisit?"

    def take_continuation(self) -> tuple[str, str]:
        pending = self._pending
        self._pending = None
        if pending is not None:
            remainder = _unsaid_tail(pending.generated, pending.heard)
            if remainder:
                return remainder, "aligned_remainder"
        return self._recap(), "safe_recap"

    def checkin_reply(self) -> str:
        name = f" {self.caller_name}" if self.caller_name else ""
        if self.language == "fr":
            return (f"Je suis l\u00e0{name}. Voulez-vous que je reprenne ?"
                    if self.has_interrupted_reply else
                    f"Je suis l\u00e0{name}. Que souhaitez-vous savoir ?")
        return (f"I'm here{name}. Would you like me to continue?"
                if self.has_interrupted_reply else
                f"I'm here{name}. What would you like to know next?")
