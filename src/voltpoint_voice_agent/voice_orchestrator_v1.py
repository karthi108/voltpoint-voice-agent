"""VOLTPOINT Voice Agent V1 -- offline-testable, per-call coordination.

No network requests, SDK imports, credentials, disk access, or persistent memory.
LiveKit retains ownership of speech playback and cancellation. This module
only supplies bounded memory, deterministic utilities, and text chunking.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
import re
import time
from collections import deque

from .voice_call_memory import VoiceCallMemory, _station_key


class VoiceCallMemoryV1(VoiceCallMemory):
    """One instance per call; only *synthetic verified* evidence may be cached.

    The superclass enforces provenance, returned-copy isolation, short replies,
    and a conservative alignment guard for interrupted-response continuation.
    """

    SYNTHETIC_CACHE_SECONDS = 90.0
    _DEPARTURE = re.compile(
        r"\b(?:i(?:'m| am) (?:going|moving) somewhere else|"
        r"i(?:'m| am) leaving (?:this |the )?station|"
        r"i(?: have|'ve)? left (?:this |the )?station|"
        r"i(?:'m| am) (?:at|going to) (?:a )?(?:different|another) station|"
        r"je (?:pars|suis parti|suis partie)|"
        r"je (?:vais|suis) (?:a|à) une autre station)\b",
        re.IGNORECASE,
    )

    def clear(self) -> None:
        super().clear()
        self.station_change_pending = False
        self._previous_station = None

    def _forget_station(self) -> None:
        self._previous_station = self.station
        self.station = None
        self.stated_station = None
        self.connectors = ()
        self._verified_evidence = None
        self._station_aliases = frozenset()
        self._observed_monotonic = None
        self.station_change_pending = True
        self.discard_interrupted_reply()

    def observe_user(self, transcript: str) -> None:
        previously_introduced_name = self.caller_name
        super().observe_user(transcript)
        if isinstance(transcript, str) and self._DEPARTURE.search(transcript):
            # "I'm leaving the station" is not an introduction.
            if self.caller_name and self.caller_name.casefold() in {
                "leaving", "moving", "heading", "departing", "going"
            }:
                self.caller_name = previously_introduced_name
            self._forget_station()

    @staticmethod
    def caller_may_be_naming_new_station(text: str) -> bool:
        """Only permits processing; never verifies a station or its status."""
        if not isinstance(text, str) or len(text) > 250:
            return False
        return bool(re.search(
            r"\b(?:i(?:'m| am) (?:at|standing at|in front of)|"
            r"(?:i am |i'm )?now at|i arrived at|at the|at |"
            r"je suis (?:à|a)|devant la|station (?:de |of |at ))\b",
            text.strip(), re.IGNORECASE,
        ))

    def remember_station_mention(self, name: object) -> None:
        if not isinstance(name, str) or not 2 <= len(name.strip()) <= 85:
            return
        if self.station and _station_key(name) != _station_key(self.station):
            self._forget_station()
        # Unverified station mentions never become a verified tool observation.
        super().remember_station_mention(name)

    def remember_verified_station(self, evidence: object) -> bool:
        accepted = super().remember_verified_station(evidence)
        if accepted:
            self.station_change_pending = False
            self._previous_station = None
        return accepted

    def cached_station(self, query: str, *, max_age_s: float = SYNTHETIC_CACHE_SECONDS) -> dict[str, object] | None:
        if self.station_change_pending:
            return None
        return super().cached_station(query, max_age_s=max_age_s)

    def public_context(self) -> dict[str, object]:
        context = super().public_context()
        if self.station_change_pending:
            context.pop("verified_fictional_station", None)
            context.pop("verified_fictional_connectors", None)
            context["station_reconfirmation_required"] = True
        elif self.station and self.cached_station(self.station) is None:
            # Tool results in prompts cannot be treated as current after expiry.
            context.pop("verified_fictional_connectors", None)
            context["station_observation_expired"] = True
        return context

    def record_direct_speech(self, speech_id: str, text: str) -> None:
        """Register a known direct-say reply for interrupted playback recovery."""
        if not isinstance(speech_id, str) or not speech_id:
            return
        if speech_id not in self._drafts:
            self.speech_created(speech_id)
        self._awaiting = deque(x for x in self._awaiting if x != speech_id)
        self.record_generated(speech_id, text)


@dataclass(frozen=True)
class VoiceSessionDeadline:
    """Hard cap is retained; before it, decline new long responses.

    No mechanism can guarantee a complete in-progress reply at the hard cap.
    """
    hard_limit_s: float = 120.0
    drain_at_s: float = 100.0

    def __post_init__(self) -> None:
        if not (5 < self.drain_at_s < self.hard_limit_s):
            raise ValueError("Invalid session deadline")
        if self.hard_limit_s - self.drain_at_s < 10.0:
            raise ValueError("Drain window must be at least ten seconds")

    def closing_message(self, language: str) -> str:
        return ("Cette courte session de test se termine. Merci et à bientôt."
                if language == "fr" else
                "This short test call is ending. Thanks, and goodbye.")


_WEEKDAYS_FR = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")
_MONTHS_FR = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre")


def local_clock_answer(user_text: str, language: str = "en", *, now: datetime | None = None) -> str | None:
    """Deterministic local clock/date; no remote time lookup or invented zone.

    Never claim the workstation clock is externally verified. City/UTC queries
    must not be answered by the workstation's local timezone.
    """
    if not isinstance(user_text, str) or len(user_text) > 180:
        return None
    query = " ".join(user_text.casefold().replace("’", "'").strip(" .!?\t\n").split())
    if any(x in query for x in ("tokyo", "london", "new york", "paris time", "utc", "gmt", "india", "other city")):
        return None
    time_phrases = {
        "what time is it", "what time is it now", "what time is it right now",
        "what's the time", "what's the time now", "what's the time right now",
        "tell me the time", "tell me the time now", "can you tell me the time",
        "can you tell me what time it is", "do you know what time it is",
        "quelle heure est-il", "quelle heure est il", "il est quelle heure",
        "donne-moi l'heure", "quelle heure est-il maintenant",
    }
    date_phrases = {
        "what's today's date", "what is today's date", "what day is it today",
        "what's the date today", "quelle est la date aujourd'hui",
        "on est quel jour", "nous sommes quel jour",
    }
    if query in time_phrases:
        kind = "time"
    elif query in date_phrases:
        kind = "date"
    else:
        return None
    current = now if now is not None else datetime.now().astimezone()
    if current.tzinfo is None or current.utcoffset() is None:
        return ("Je ne peux pas déterminer le fuseau horaire de cet ordinateur."
                if language == "fr" else "I can't determine this computer's local time zone.")
    zone = current.tzname() or current.strftime("%z")
    if kind == "time":
        value = current.strftime("%H:%M")
        return (f"Selon l'horloge de cet ordinateur, il est {value} ({zone})."
                if language == "fr" else f"According to this computer's clock, it's {value} ({zone}).")
    if language == "fr":
        day = _WEEKDAYS_FR[current.weekday()]
        month = _MONTHS_FR[current.month - 1]
        return f"Selon l'horloge de cet ordinateur, nous sommes le {day} {current.day} {month} {current.year}."
    return f"According to this computer's clock, today is {current.strftime('%A, %d %B %Y')}."


def _take_chunk(buffer: str, *, target_chars: int, max_chars: int, timed_out: bool) -> int:
    """Find a boundary without dropping or reordering source text."""
    if not buffer:
        return 0
    punctuation = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", buffer)]
    # Prefer a complete sentence, but not a tiny 2-word TTS request.
    for boundary in punctuation:
        if 30 <= boundary <= max_chars and (boundary <= target_chars or len(buffer) >= target_chars):
            return boundary
    if len(buffer) >= max_chars:
        split = buffer.rfind(" ", 30, max_chars + 1)
        return split if split >= 30 else max_chars
    if timed_out:
        if len(buffer) < 30:
            return 0
        # Prefer a speech-friendly clause boundary when no sentence ends yet.
        for mark in (", ", "; ", ": "):
            index = buffer.rfind(mark, 30)
            if index != -1:
                return index + 1
        split = buffer.rfind(" ", 30)
        return split if split > 30 else 0
    return 0


async def sentence_aware_tts_text(source, *, target_chars: int = 135,
                                  max_chars: int = 240, max_wait_s: float = 0.35):
    """Stream bounded speech-friendly chunks to LiveKit TTS.

    Delivers without waiting for the whole response. Cancellation explicitly
    closes a pending iterator and cannot leak additional old audio frames.
    Audio interruption itself remains exclusively LiveKit's responsibility.
    """
    if not (40 <= target_chars < max_chars <= 400) or not 0.05 <= max_wait_s <= 2.0:
        raise ValueError("Invalid TTS chunk boundaries")
    iterator = source.__aiter__()
    pending = None
    buffer = ""
    started = None
    loop = asyncio.get_running_loop()
    try:
        while True:
            while buffer:
                due = started is not None and loop.time() - started >= max_wait_s
                boundary = _take_chunk(buffer, target_chars=target_chars,
                                       max_chars=max_chars, timed_out=due)
                if not boundary:
                    break
                yield buffer[:boundary]
                buffer = buffer[boundary:]
                if not buffer:
                    started = None
                else:
                    started = loop.time()
            if pending is None:
                pending = asyncio.ensure_future(anext(iterator))
            if buffer and started is not None:
                remaining = max(0.0, max_wait_s - (loop.time() - started))
                done, _ = await asyncio.wait({pending}, timeout=remaining)
                if not done and not pending.done():
                    boundary = _take_chunk(buffer, target_chars=target_chars,
                                           max_chars=max_chars, timed_out=True)
                    if boundary:
                        yield buffer[:boundary]
                        buffer = buffer[boundary:]
                        started = loop.time() if buffer else None
                    # If <30 chars, wait for the next source item rather than spin.
                    else:
                        started = None
                    continue
            try:
                part = await pending
            except StopAsyncIteration:
                pending = None
                if buffer:
                    yield buffer
                return
            pending = None
            if not isinstance(part, str):
                raise TypeError("LiveKit TTS text input must be a string")
            if part:
                if not buffer:
                    started = loop.time()
                buffer += part
    finally:
        if pending is not None:
            if not pending.done():
                pending.cancel()
            try:
                await pending
            except (asyncio.CancelledError, StopAsyncIteration):
                pass
        if hasattr(iterator, "aclose"):
            await iterator.aclose()
