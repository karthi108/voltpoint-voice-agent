"""VOLTPOINT V1.4: offline-testable conversation control and guarded room isolation.

Never identifies a speaker, reads credentials, makes provider calls or manipulates
microphone frames. Real competing-speaker suppression requires an explicitly
approved LiveKit Room/SIP voice-isolation processor; TCP Console bypasses it.
"""
from __future__ import annotations

import importlib
import os
import re
from typing import Mapping, Callable, Any

from .voice_natural_v13 import VoiceCallMemoryV13, connector_service_intents
from .voice_turn_rules import classify_voice_turn


# Only short, standalone commands are safe for the fast STT event path. Longer
# clauses can contain "wait" as quoted speech or as part of a normal question.
def fast_control_command(transcript: object) -> str | None:
    if not isinstance(transcript, str) or not (1 <= len(transcript) <= 90):
        return None
    command = VoiceCallMemoryV13.command(transcript)
    if command == "pause":
        return "pause"
    if classify_voice_turn(transcript) == "stop":
        return "stop"
    return None


_RESUME_EXPANSIONS = {
    "go ahead continue", "okay go ahead continue", "okay go ahead and continue",
    "go ahead and continue", "so go ahead continue", "yeah go ahead continue",
    "go ahead please continue", "please go ahead continue", "go ahead and resume",
    "continue please", "okay continue", "so continue", "alright continue",
    "continue with what you were saying", "carry on where you left off",
    "vas y continue", "allez y continuez",
}


def _words(value: str) -> str:
    return " ".join(re.findall(r"[\w']+", value.casefold()))


def _one_available_connector(evidence: object) -> str | None:
    if not isinstance(evidence, dict) or evidence.get("is_synthetic") is not True or \
            evidence.get("data_fresh") is not True or evidence.get("outcome") != "found":
        return None
    connectors = evidence.get("connectors")
    if not isinstance(connectors, list):
        return None
    available = []
    for item in connectors:
        if not isinstance(item, dict) or item.get("status") != "Available":
            continue
        identity = item.get("connector_id")
        if not isinstance(identity, str):
            continue
        num = re.search(r"(\d+)$", identity)
        if num:
            available.append(num.group(1))
    return available[0] if len(available) == 1 else None


class VoiceCallMemoryV14(VoiceCallMemoryV13):
    """Keep a safe topic *next step*, not a repeat of the entire old answer."""

    def clear(self) -> None:
        super().clear()
        self._last_topics: tuple[str, ...] = ()

    @staticmethod
    def command(text: str) -> str | None:
        recognized = VoiceCallMemoryV13.command(text)
        if recognized:
            return recognized
        if isinstance(text, str) and len(text) <= 100 and _words(text) in _RESUME_EXPANSIONS:
            return "resume"
        return None

    def observe_user(self, transcript: str) -> None:
        super().observe_user(transcript)
        if not isinstance(transcript, str) or not transcript.strip():
            return
        # Pause, resume, stop, acknowledgments and name corrections preserve topic.
        if self.command(transcript) or classify_voice_turn(transcript) != "normal" or \
                self.corrected_name_this_turn is not None:
            return
        topics = list(connector_service_intents(transcript))
        if re.search(r"\b(?:charging point|charging port|charge point)\b.*\b(?:use|try)\b", transcript, re.I) \
                or re.search(r"\b(?:which charging point|which charging port)\b", transcript, re.I):
            if "connector" not in topics:
                topics.insert(0, "connector")
        # V1.5.7 (10 Dec 2026 call): "Is there any other station nearby?" set nearby_transport,
        # "So what should I do with my charger?" kept it, and "Continue." then said "I don't
        # have verified nearby transport". Asking for another station is not transport, and
        # every normal question replaces the previous topics (an empty set clears them).
        from .voice_care_v15 import asks_alternative_station
        if asks_alternative_station(transcript) and "nearby_transport" in topics:
            topics.remove("nearby_transport")
        self._last_topics = tuple(topics)

    @property
    def last_topics(self) -> tuple[str, ...]:
        return self._last_topics

    def continue_or_advance(self) -> tuple[str, str]:
        """Speech-tail alignment first; grounded next action if speech already ended.

        The existing V1.3 continuation does estimated word alignment. We never
        guess a word-level playback point or replay the full answer on failure.
        """
        pending = self._pending
        last_item = getattr(self, "_pending_last_item", "")
        text, kind = super().take_continuation()
        if kind == "aligned_meaningful_tail":
            return text, kind
        # V1.5.7 (10 Dec 2026 room call): a short unspoken tail ("for support.") was skipped and
        # "Continue." then answered an old topic. With an interrupted reply waiting, restart the
        # interrupted sentence instead (tolerating TTS rewording); topics are only a last resort.
        if pending is not None and kind in ("trivial_tail_skipped", "alignment_unavailable"):
            from .voice_turns_v157 import resume_interrupted_sentence
            resumed = resume_interrupted_sentence(pending.generated, (pending.heard, last_item))
            if resumed:
                return resumed, "restarted_interrupted_sentence"
        topics = self._last_topics
        station = self.verified_station_identity
        fr = self.language == "fr"
        if station and "connector" in topics:
            evidence = self.cached_station(station)
            number = _one_available_connector(evidence)
            if number is not None:
                return ((f"La prochaine étape : essayez le connecteur {number} s'il est compatible avec votre véhicule. Est-il branché ?"
                         if fr else
                         f"Next, try connector {number} if it's compatible with your car. Is it plugged in?"),
                        "grounded_topic_next_step")
            return (("Je n'ai plus d'observation récente des connecteurs. Voulez-vous vérifier la station ?" if fr
                     else "I don't have fresh connector observations anymore. Shall we check the station?"),
                    "grounded_topic_needs_refresh")
        if station and "pricing" in topics:
            return (("Pour estimer le total, combien de kilowattheures voulez-vous recharger ?" if fr
                     else "For a cost estimate, how many kilowatt-hours do you plan to charge?"),
                    "topic_next_step")
        if station and "nearby_transport" in topics:
            return (("Je n'ai pas d'informations sur les transports à proximité. Sur quoi puis-je vous aider ?" if fr
                     else "I don't have information on nearby transport. What else would help?"),
                    "topic_next_step")
        return text, kind


_NOISE_MODES = {
    "off": None,
    "bvc": "BVC",
    "bvc_telephony": "BVCTelephony",
}


def noise_plan(env: Mapping[str, str] | None = None, *, voice_demo: bool = True) -> tuple[str, str | None]:
    """Validate optional room processor without making requests/importing SDK.

    An environment variable alone cannot authenticate a real microphone speaker.
    Requiring explicit double opt-in prevents accidental chargeable model use.
    """
    env = os.environ if env is None else env
    mode = env.get("VOLTPOINT_VOICE_NOISE_MODE", "off").strip().lower()
    if mode not in _NOISE_MODES:
        raise ValueError("Unsupported noise mode; use off, bvc or bvc_telephony")
    if mode == "off":
        return mode, None
    if not voice_demo:
        raise PermissionError("Opt-in voice isolation is restricted to authorized voice sessions")
    if env.get("VOLTPOINT_VOICE_NOISE_COST_APPROVED") != "YES":
        raise PermissionError("Paid voice isolation requires explicit additional YES opt-in")
    if env.get("VOLTPOINT_VOICE_NOISE_INPUT_ROUTE") != "room":
        raise PermissionError("Room voice isolation cannot be claimed for TCP Console input")
    return mode, _NOISE_MODES[mode]


def room_audio_input(
    room_io: object, *, voice_demo: bool,
    env: Mapping[str, str] | None = None,
    importer: Callable[[str], Any] = importlib.import_module,
) -> tuple[object, str]:
    """Wire *approved* LiveKit Room input processor; off by default.

    `BVC` is the plugin entrypoint for the installed 1.x integration. There is
    no dependency installation or fallback to an unfiltered paid configuration.
    Room/telephony deployment still requires separate live validation.
    """
    mode, constructor_name = noise_plan(env, voice_demo=voice_demo)
    if mode == "off":
        return bool(voice_demo), "off"
    try:
        plugin = importer("livekit.plugins.noise_cancellation")
        factory = getattr(plugin, constructor_name)
        processor = factory()
        value = room_io.AudioInputOptions(noise_cancellation=processor)
    except (ImportError, AttributeError, TypeError) as exc:
        raise RuntimeError("Voice isolation plugin unavailable or incompatible; no session started") from exc
    return value, mode
