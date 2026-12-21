"""Deterministic, model-free voice confirmation for *local demo only*.

This module never calls LiveKit, TTS, a provider, a ticketing system, or a
customer-data service. The caller may render its returned phrase through the
already-configured (and separately approved) voice output.
"""
from __future__ import annotations

from dataclasses import dataclass

from .support_flows import (
    SyntheticSupportJourney,
    _AFFIRMATIVE,
    _DANGER,
    _HUMAN,
    _contains,
    normalize,
)


@dataclass(frozen=True)
class DirectVoiceClosure:
    """Minimal spoken response; intentionally contains no raw caller text or PII."""
    topic: str
    outcome: str
    message: str


def direct_voice_closure(
    journey: SyntheticSupportJourney,
    transcript: str,
    *,
    language: str,
) -> DirectVoiceClosure | None:
    """Route only explicit urgent/human/accepted-handover requests.

    Other turns must not be observed here: the normal voice hook observes them
    exactly once. This avoids duplicate state transitions and wasted lookups.
    """
    if language not in ("fr", "en"):
        raise ValueError("Only English and French demo language modes are supported")
    if not isinstance(transcript, str) or not transcript.strip():
        return None
    if len(transcript) > 2000:
        # Existing hook rejects oversize turns; never route or speak their content.
        return None

    key = normalize(transcript)
    direct_request = (
        any(_contains(key, phrase) for phrase in _HUMAN)
        or any(_contains(key, phrase) for phrase in _DANGER)
        or (key in _AFFIRMATIVE and journey.state.handover_offered)
    )
    if not direct_request:
        return None

    event = journey.observe(transcript, language=language)
    if event["outcome"] not in ("handover_prepared", "urgent_escalation"):
        # Fail closed if the support routing contract changes.
        raise RuntimeError("Direct voice closure must be a local-only escalation")
    if event.get("synthetic") is not True or event.get("no_real_action") is not True:
        raise RuntimeError("Direct voice closure requires synthetic-only evidence")
    preview = event.get("handover_preview")
    if not isinstance(preview, dict) or preview.get("is_synthetic") is not True:
        raise RuntimeError("Direct voice closure has no validated mock handover")
    if preview.get("created_remotely") is not False or preview.get("transferred_to_human") is not False:
        raise RuntimeError("Real ticket or handover operations are forbidden")

    return DirectVoiceClosure(
        topic=str(event["topic"]),
        outcome=str(event["outcome"]),
        message=str(event["message"]),
    )
