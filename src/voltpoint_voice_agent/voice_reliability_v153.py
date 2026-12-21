"""V1.5.3 conservative overlap handling, no network/audio dependencies.

Extends the V1.5.2 guard for a repeated ambiguous token such as
'Eight Eight' observed while the agent is speaking. The change is intentionally
small: it does not discard arbitrary two-word sentences or interrupt commands.
"""
from __future__ import annotations

from .voice_reliability_v152 import (
    OverlapSpeechGuardV152, normalize_short_text, _AMBIGUOUS_OVERLAP_WORDS,
)
from .voice_realtime_v14 import fast_control_command


class OverlapSpeechGuardV153(OverlapSpeechGuardV152):
    """Treat an echoed ambiguous word repeated exactly twice as one token.

    The duplicate is only eligible under the existing speech-overlap window.
    Numeric responses are preserved when a numeric answer is expected, and
    safety/turn controls never enter the echo filter.
    """

    @staticmethod
    def _single_ambiguous_or_echo(transcript: str) -> str:
        normalized = normalize_short_text(transcript)
        words = normalized.split()
        if len(words) == 2 and words[0] == words[1] and words[0] in _AMBIGUOUS_OVERLAP_WORDS:
            return words[0]
        return normalized

    def final_transcript(self, transcript: str, *, expecting_number: bool = False,
                         expecting_consent: bool = False) -> bool:
        if not isinstance(transcript, str) or fast_control_command(transcript) is not None:
            return False
        normalized = self._single_ambiguous_or_echo(transcript)
        # We keep the *original* committed-text key in the pending map, so an
        # unrelated later turn cannot be accidentally suppressed.
        flagged = super().final_transcript(
            normalized, expecting_number=expecting_number,
            expecting_consent=expecting_consent,
        )
        if flagged and normalized != normalize_short_text(transcript):
            self._ignored.pop(normalized, None)
            self._ignored[normalize_short_text(transcript)] = self._clock() + 5.0
        return flagged
