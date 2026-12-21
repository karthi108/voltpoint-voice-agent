"""VOLTPOINT_VOICE_V155: make WAIT/STOP survive speech-recognition slips (1-3 Dec 2026 local calls).

Seen live, laptop speakers: "Wait" heard as "Eight", "I said date.", "Right. I said wait."
(a backchannel in front) and "You please wait for a while." The control words then reached
the LLM instead of pausing the agent.

Rules, offline and deterministic:
- A short polite wait ("please wait", "wait a moment", "give me a second") counts as WAIT.
- Leading backchannels ("right", "okay", "so", "I said"...) are removed before matching a command.
- A single word that sounds like "wait" ("eight", "date", "weight"...) counts as WAIT only when
  the caller is talking over the agent, or after "I said", and never when the agent just asked
  for a number (connector "eight" stays a number).
"""
from __future__ import annotations

import re

MISHEARD_WAIT = frozenset({
    "wait", "eight", "date", "weight", "wade", "wake", "weigh", "wet", "late", "hate", "way",
    "attends", "attend", "attente",
})
_LEADING = re.compile(
    r"^(?:(?:right|okay|ok|so|no|yeah|yes|hey|um|uh|hmm|please|well|"
    r"i said|i say|i told you|je dis|j'ai dit|non|oui|bon|alors)\b[\s,.!?]*)+",
    re.I,
)
_SAID = re.compile(r"\b(?:i said|i say|i told you|je dis|j'ai dit)\s+([\w']+)[\s.!?]*$", re.I)
_POLITE_WAIT = re.compile(
    r"\b(?:please wait|wait (?:for )?a (?:while|moment|second|sec|minute|bit)|"
    r"give me a (?:second|sec|moment|minute)|attendez un (?:instant|moment)|"
    r"attends un (?:instant|moment|peu))\b",
    re.I,
)


# 14 Dec 2026 room call: "No. No." over the agent did not stop it (barge-in needs 3 words so
# that "I see" / "okay" backchannels don't cut it off). Short "stop me" phrases now pause it.
_BARGE_IN = re.compile(
    r"^(?:(?:no|nope|non|hold on|hang on|sorry|excuse me|pardon|wait a sec|one sec|"
    r"attendez|excusez-moi|pardon|d'accord mais)[\s,.!?]*){1,3}$",
    re.I,
)


def _words(text: str) -> list[str]:
    return re.findall(r"[\w']+", text.casefold())


def control_text(transcript: str, *, agent_speaking: bool, expecting_number: bool = False,
                 barge_in: bool = False) -> str:
    """Text to use for WAIT/STOP/continue matching. Returns the input unchanged when unsure.

    barge_in: the caller is talking over live agent audio (fast STT path only), so a short
    "no" / "hold on" / "sorry" pauses the agent like WAIT.
    """
    if not isinstance(transcript, str) or not transcript.strip() or len(transcript) > 120:
        return transcript
    text = transcript.strip()
    if barge_in and agent_speaking and not expecting_number and _BARGE_IN.match(text):
        return "wait"
    if len(_words(text)) <= 8 and _POLITE_WAIT.search(text):
        return "wait"
    said = _SAID.search(text)
    if said and len(_words(text)) <= 7:
        word = said.group(1).casefold()
        if word in MISHEARD_WAIT and not expecting_number:
            return "wait"
        return word
    stripped = _LEADING.sub("", text).strip()
    words = _words(stripped)
    if len(words) == 1 and words[0] in MISHEARD_WAIT and agent_speaking and not expecting_number:
        return "wait"
    return stripped if stripped else text
