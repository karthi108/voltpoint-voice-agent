"""VOLTPOINT Voice V1.5.2: conservative STT overlap guard and care continuation.

Purely in-memory, offline-testable helpers. No audio processing, speaker ID,
network calls, platform dependencies, payment activity, or authentication.
"""
from __future__ import annotations

import re
import time
from typing import Callable

from .voice_care_v15 import CareResponse, MockCareJourneyV15
from .voice_realtime_v14 import fast_control_command
from .voice_reliability_v151 import simplify_spoken_demo_framing


# Only ambiguous standalone words while agent speech overlaps can be ignored.
# Do not use this list to discard whole sentences or any recognized commands.
_AMBIGUOUS_OVERLAP_WORDS = frozenset({
    "eight", "one", "two", "three", "four", "five", "six", "seven", "nine", "ten",
    "uh", "um", "hmm", "mm", "erm", "ah", "eh", "so", "like", "yeah", "yep",
    "right", "great", "okay", "ok",
})
_CONSENT_WORDS = frozenset({"yes", "no", "sure", "oui", "non", "cancel"})


def normalize_short_text(text: str) -> str:
    return " ".join(re.findall(r"[\w']+", text.casefold()))


class OverlapSpeechGuardV152:
    """Flag likely spurious *single-word* STT while the agent is speaking.

    This is a transcript safeguard, NOT noise reduction or speaker verification.
    A two-word user turn and any explicit WAIT/STOP always pass. False-positive
    risk is why a recently requested numeric or consent reply is never ignored.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._speaking = False
        self._last_speaking_end = float("-inf")
        self._ignored: dict[str, float] = {}

    def agent_state(self, old_state: str, new_state: str) -> None:
        if old_state == "speaking" and new_state != "speaking":
            self._last_speaking_end = self._clock()
        self._speaking = new_state == "speaking"

    def final_transcript(self, transcript: str, *, expecting_number: bool = False,
                         expecting_consent: bool = False) -> bool:
        if not isinstance(transcript, str) or not transcript.strip():
            return False
        if fast_control_command(transcript) is not None:
            return False
        word = normalize_short_text(transcript)
        if not word or word not in _AMBIGUOUS_OVERLAP_WORDS:
            return False
        if expecting_consent or (expecting_number and word in {
            "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"
        }):
            return False
        if word in _CONSENT_WORDS:
            return False
        recently_speaking = self._speaking or (0 <= self._clock() - self._last_speaking_end <= 1.25)
        if not recently_speaking:
            return False
        self._ignored[word] = self._clock() + 5.0
        return True

    def ignore_committed_turn(self, transcript: str) -> bool:
        if not isinstance(transcript, str):
            return False
        word = normalize_short_text(transcript)
        expiry = self._ignored.pop(word, None)
        return expiry is not None and self._clock() <= expiry

    def reset(self) -> None:
        self._ignored.clear()
        self._speaking = False
        self._last_speaking_end = float("-inf")


# Refund confirmation must not be inferred from a vague "No. Nothing." response.
_AMBIGUOUS_REFUND = frozenset({
    "no", "no nothing", "nothing", "none", "not sure", "i dont know", "i don't know",
    "nope", "not showing", "not there",
})
_POSITIVE_CHARGE = re.compile(
    r"\b(?:i (?:was|got|have been|'ve been) charged|my card (?:was|got) charged|"
    r"charged (?:but|me)|i paid but)\b", re.I
)


class CareJourneyV152(MockCareJourneyV15):
    """Only clarifies ambiguous refund follow-ups; retains all V1.5 safety gates."""

    def reset(self) -> None:
        super().reset()
        self.caller_reported_charge = False

    def respond(self, text: str, *, station: str | None = None,
                language: str | None = None) -> CareResponse | None:
        if not isinstance(text, str) or len(text) > 400:
            return super().respond(text, station=station, language=language)
        normalized = normalize_short_text(text)
        # Name the positive evidence without treating it as a verified charge.
        if _POSITIVE_CHARGE.search(text) and not re.search(
            r"\b(?:was not|wasn't|never|didn't get|not actually) charged\b", text, re.I
        ):
            self.caller_reported_charge = True
        if (self.topic == "refund" and normalized in _AMBIGUOUS_REFUND
                and not self.handoff_consent_pending):
            fr = (language or self.language) == "fr"
            if fr:
                message = ("Vous avez signale un paiement. Voulez-vous dire qu'aucun "
                           "debit n'apparait sur votre compte, ou que son statut est inconnu ?")
            else:
                message = ("You mentioned a charge earlier. Do you mean no charge "
                           "appears in your bank app, or you're unsure whether it's pending?")
            return CareResponse(message, "refund_ambiguous_payment_clarification")
        return super().respond(text, station=station, language=language)


def care_resume_reply(care: MockCareJourneyV15, last_focus: str | None,
                      *, language: str = "en") -> tuple[str, str] | None:
    """Keep an explicit pending care task ahead of stale connector/pricing topics.

    A resume command is not consent to send a handoff or approve a refund.
    """
    fr = language == "fr"
    if care.handoff_consent_pending or last_focus == "handoff_consent_requested":
        return (("Nous parlions du service client. Voulez-vous que je prepare "
                 "un resume local pour le niveau 2 ? Aucun appel ne sera transfere."
                 if fr else
                 "We were discussing Level 2 support. May I prepare a local "
                 "handoff summary? No call will be transferred."),
                "handoff_consent_still_pending")
    if last_focus == "handoff_draft_ready":
        return (("Le resume local est pret. Aucun transfert n'a ete effectue." if fr else
                 "The local Level 2 summary is ready for review; no call was transferred."),
                "handoff_draft_reminder")
    if last_focus and last_focus.startswith("refund_") and care.topic == "refund":
        return (("Nous examinions votre paiement. Est-ce une autorisation en "
                 "attente ou un debit effectif ?" if fr else
                 "We were reviewing your payment. Is it a pending authorization "
                 "or a completed charge?"),
                "refund_topic_next_step")
    return None


def concise_spoken_v152(text: str) -> str:
    """Shorten exact safe demo phrases, preserving financial/transfer caveats."""
    text = simplify_spoken_demo_framing(text)
    if not isinstance(text, str) or len(text) > 3000:
        return text
    replacements = (
        (r"\bFrom Franconville, Ermont is the closer of the two: about 3 km away, "
         r"versus 4\.5 km to Sannois\.",
         "From Franconville, Ermont is closer: 3 km versus 4.5 km to Sannois."),
        (r"\bAlex, the sample data shows: ", "Sample status: "),
        (r"\bThe sample data shows: ", "Sample status: "),
        (r"\bSince both failed for you, the snapshot doesn.t guarantee a successful charge\.",
         "Since both attempts failed, let's find an alternative."),
        (r"\bAvailable does not guarantee a successful charge\.",
         "Availability isn't a guarantee."),
        (r"\bThe(?:se)? (?:sample|test) observations? (?:show|indicate)\b", "Sample status shows"),
    )
    result = text
    for pattern, replacement in replacements:
        result = re.sub(pattern, replacement, result, flags=re.I)
    return result


def expects_numeric_reply(message: str) -> bool:
    """Only questions explicitly requesting an amount or energy quantity."""
    if not isinstance(message, str):
        return False
    # V1.5.6: "Which connector, one or two?" expects "Two." (3 Dec 2026 call: it was dropped).
    from .voice_live_demo_v156 import asks_for_connector
    if asks_for_connector(message):
        return True
    return bool(re.search(
        r"\b(?:how many (?:kwh|kilowatt.?hours)|what (?:was|is) the (?:approximate )?amount|"
        r"combien de kilowatt.?heures|quel montant)\b", message, re.I
    ))


def headset_aec_warmup(env: dict[str, str] | None = None) -> float:
    """Safer 3s speaker default; opt-in 1s when caller confirms a headset.

    This is NOT speaker isolation. Reducing AEC warm-up while using loudspeakers
    can increase false interruptions. The option has no provider cost.
    """
    if env is None:
        import os
        env = os.environ
    return 1.0 if env.get('VOLTPOINT_VOICE_HEADSET_CONFIRMED') == 'YES' else 3.0
