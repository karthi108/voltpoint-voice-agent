"""V1.1 speech-handle-aware continuation and verified support context bridge.

Pure Python, per-session RAM. No provider import, network or persistent storage.
LiveKit owns audio playout and cancellation; this code never creates audio.
"""
from __future__ import annotations

from collections import deque
import re

from .voice_call_memory import _Pending, _WORD, _station_key, _tokens
from .voice_orchestrator_v1 import VoiceCallMemoryV1


def _continuation_tail(generated: str, heard: str) -> str | None:
    """Return unspoken text only if a reliable heard-prefix alignment exists.

    `SpeechHandle.chat_items` contains the SDK's *estimated* audible text. It
    cannot guarantee phoneme-perfect playback; never guess the offset when
    alignment fails. LiveKit may omit our short `One moment` filler from items.
    """
    if not isinstance(generated, str) or not isinstance(heard, str):
        return None
    heard_words = _tokens(heard)
    if len(heard_words) < 2:
        return None
    # The wait acknowledgement can be a separate `tts_node` utterance inside
    # the very same speech handle, yet omitted from the final assistant item.
    candidates = [generated]
    for filler in ("One moment.", "Un instant."):
        if generated.startswith(filler):
            candidates.append(generated[len(filler):].lstrip())
    for candidate in candidates:
        generated_words = list(_WORD.finditer(candidate))
        if not (len(heard_words) <= len(generated_words) and len(heard_words) >= 2):
            continue
        if any(_tokens(generated_words[i].group(0)) != [word]
               for i, word in enumerate(heard_words)):
            continue
        # The SDK transcript may be truncated at a word boundary. Resume
        # immediately after that word; never replay previously heard sentences.
        start = generated_words[len(heard_words) - 1].end()
        remainder = candidate[start:].lstrip(" \t\n,;:.!?\u2014\u2013-")
        if 2 <= len(remainder) <= 1000:
            return remainder
    return None


class VoiceCallMemoryV11(VoiceCallMemoryV1):
    """Keep real speaker progress separate from generated-response text.

    A single LiveKit generate_reply may call tts_node repeatedly (a pre-tool
    acknowledgement plus a post-tool answer). All belong to the same speech
    handle; never consume the handle ID on the first TTS invocation.
    """

    def clear(self) -> None:
        super().clear()
        self._generating_handles: set[str] = set()
        self._unresumable_handles: set[str] = set()
        self._epoch = 0
        self._speech_epoch: dict[str, int] = {}
        self._pending_last_item = ""

    @staticmethod
    def command(text: str) -> str | None:
        previous = VoiceCallMemoryV1.command(text)
        if previous:
            return previous
        if not isinstance(text, str) or len(text) > 115:
            return None
        value = " ".join(re.sub(r"[.!?,;:\u2026]+", " ", text.casefold()).split())
        # Handle the precise phrases captured in the 6 Nov acceptance test;
        # never treat 'continue charging' as a playback control.
        words = value.split()
        while words and words[0] in {"so", "okay", "ok", "yes", "yeah", "well", "oh", "and", "alors", "oui"}:
            words.pop(0)
        while words and words[-1] in {"please", "thanks", "merci", "stp", "svp"}:
            words.pop()
        cleaned = " ".join(words)
        if cleaned in {
            "continue", "please continue", "can you continue", "could you continue",
            "you can continue", "go on", "please go on", "carry on",
            "resume", "resume please", "keep going", "finish your sentence",
            "finish what you were saying", "continue where you stopped",
            "continue from where you stopped", "continue from where you left off",
            "continue what you were saying", "reprends", "reprenez", "continuez",
            "poursuis", "vas y", "vous pouvez continuer", "tu peux continuer",
        }:
            return "resume"
        return None

    def track_speech_created(self, speech_id: str, source: str) -> None:
        if not isinstance(speech_id, str) or not speech_id:
            return
        super().speech_created(speech_id)
        self._speech_epoch[speech_id] = self._epoch
        if source == "generate_reply":
            self._generating_handles.add(speech_id)
        else:
            self._generating_handles.discard(speech_id)

    def begin_utterance(self, preferred_speech_id: str | None = None) -> str | None:
        # The public `session.current_speech` handle is preferred, when it
        # refers to a known model reply. Otherwise use a *unique* open reply.
        if (preferred_speech_id in self._generating_handles
                and preferred_speech_id in self._drafts):
            return preferred_speech_id
        eligible = [key for key in self._generating_handles if key in self._drafts]
        return eligible[0] if len(eligible) == 1 else None

    def record_direct_speech(self, speech_id: str, text: str, *, resumable: bool = True) -> None:
        if not isinstance(speech_id, str) or not speech_id:
            return
        if speech_id not in self._speech_epoch:
            self._speech_epoch[speech_id] = self._epoch
        super().record_direct_speech(speech_id, text)
        if not resumable:
            self._unresumable_handles.add(speech_id)

    def speech_done(self, speech_id: str, interrupted: bool, items: object) -> None:
        # Don't allow an old asynchronous completion callback to resurrect a
        # discarded explanation after the caller has changed subjects.
        epoch = self._speech_epoch.pop(speech_id, None)
        self._generating_handles.discard(speech_id)
        unresumable = speech_id in self._unresumable_handles
        self._unresumable_handles.discard(speech_id)
        self._awaiting = deque(key for key in self._awaiting if key != speech_id)
        generated = self._drafts.pop(speech_id, "").strip()
        if (not interrupted or not generated or unresumable
                or epoch is None or epoch != self._epoch):
            return
        parts = []
        if isinstance(items, (list, tuple)):
            for item in items:
                if getattr(item, "role", None) == "assistant":
                    text = getattr(item, "text_content", None)
                    if isinstance(text, str) and text.strip():
                        parts.append(text.strip())
        # Prefer the last item; LiveKit can also create a separate item for
        # 'One moment'. Keep both possibilities to align at continuation time.
        self._pending = _Pending(generated=generated, heard=" ".join(parts))
        self._pending_last_item = parts[-1] if parts else ""

    def discard_interrupted_reply(self) -> None:
        self._epoch += 1
        self._pending_last_item = ""
        super().discard_interrupted_reply()

    def take_continuation(self) -> tuple[str, str]:
        pending = self._pending
        last = getattr(self, "_pending_last_item", "")
        self._pending = None
        self._pending_last_item = ""
        if pending is None:
            return (
                "Je n'ai pas de réponse interrompue à reprendre. Que souhaitez-vous savoir ?"
                if self.language == "fr" else
                "I don't have an unfinished answer to continue. What would you like to know?",
                "no_unfinished_answer",
            )
        for heard in (pending.heard, last):
            tail = _continuation_tail(pending.generated, heard)
            if tail:
                return tail, "aligned_unspoken_tail"
        # Do not replay the station status from the start. The exact spoken
        # point cannot be inferred if SDK playback text does not align.
        return (
            "Je ne peux pas repérer exactement où ma phrase s'est arrêtée. Quel est le dernier passage entendu ?"
            if self.language == "fr" else
            "I can't tell exactly where the audio stopped. What was the last phrase you heard?",
            "alignment_unavailable",
        )

    def restore_support_station(self, support: object) -> bool:
        """Share only still-fresh, tool-verified synthetic evidence with support.

        Never use a caller's station mention alone as verification; never
        overwrite a different support station or a pending station change.
        """
        if not self.station or self.station_change_pending or support is None:
            return False
        evidence = self.cached_station(self.station)
        if not isinstance(evidence, dict) or evidence.get("is_synthetic") is not True:
            return False
        state = getattr(support, "state", None)
        canonical = evidence.get("station_name")
        if not isinstance(canonical, str) or state is None:
            return False
        old_station = getattr(state, "station", None)
        if old_station is not None and _station_key(old_station) != _station_key(canonical):
            return False
        # Canonicalize only exact aliases of the same *verified* station.
        changed = old_station != canonical
        if changed:
            state.station = canonical
        try:
            accepted = support.note_station_observation(evidence) is True
        except (ValueError, TypeError, AttributeError):
            accepted = False
        if not accepted and changed:
            state.station = old_station
        return accepted
