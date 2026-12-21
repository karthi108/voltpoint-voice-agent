"""VOLTPOINT_VOICE_V157 turn helpers from the 10 Dec 2026 room call. Offline and deterministic.

- "I couldn't hear you. What did you say?" got an LLM-invented greeting ("the VOLTPOINT demo voice
  assistant"). Repeat requests now replay the agent's last spoken reply word for word.
- A noise transcript "H." and a cut-off "Is there the" each got a full LLM reply that repeated the
  connector advice. A lone letter is treated as noise; a short fragment that ends mid-sentence waits
  for the caller to finish instead of answering.
"""
from __future__ import annotations

import re

_REPEAT = re.compile(
    r"\b(?:what did (?:you )?say|(?:could|did)n'?t hear|can'?t hear you|could not hear|did not hear|"
    r"say (?:that|it) again|repeat (?:that|it|please)|can you repeat|could you repeat|"
    r"je n'ai pas (?:entendu|compris)|vous pouvez r[ée]p[ée]ter|pouvez-vous r[ée]p[ée]ter|"
    r"r[ée]p[ée]tez|qu'avez-vous dit)\b", re.I)
# Whole-utterance only: "What is that connector?" is a question, "What was that?" is not.
_REPEAT_WHOLE = re.compile(
    r"^(?:sorry|pardon|what|what was that|come again|excuse me|comment|pardon me)[?.!]*$", re.I)


def is_repeat_request(utterance: str) -> bool:
    if not isinstance(utterance, str) or len(utterance) > 120:
        return False
    text = utterance.strip()
    return bool(_REPEAT_WHOLE.match(text)) or (bool(_REPEAT.search(text)) and len(text.split()) <= 12)


def repeat_reply(last_spoken: str | None, language: str = "en") -> str:
    fr = language == "fr"
    if not isinstance(last_spoken, str) or not last_spoken.strip():
        return ("Je n'ai encore rien dit. Comment puis-je vous aider ?" if fr else
                "I haven't said anything yet. How can I help you?")
    # A second "what?" repeats the same words, not "Sure. Sure. ...".
    text = re.sub(r"^(?:Sure|Bien sûr)\.\s*", "", last_spoken.strip())
    return ("Bien sûr. " if fr else "Sure. ") + text


def is_noise_turn(utterance: str) -> bool:
    """A lone letter ("H.", "A.") from noise. Digits and real one-word answers are kept."""
    if not isinstance(utterance, str):
        return False
    tokens = re.findall(r"[^\W\d_]+|\d+", utterance)
    return len(tokens) == 1 and tokens[0].isalpha() and len(tokens[0]) == 1


_DANGLING_END = {
    "the", "a", "an", "to", "of", "for", "at", "in", "on", "is", "are", "any", "and", "or",
    "my", "your", "with", "about", "from", "there", "which", "what", "le", "la", "les", "un",
    "une", "de", "du", "des", "pour", "avec", "et", "ou",
}
_COMPLETE_SHORT = re.compile(
    r"^(?:are you there|is anyone there|you there|over there|in there|i'm in there|"
    r"which one|what about|and the price|and the other)\??$", re.I)


_SENTENCE_END = re.compile(r"[.!?…](?:[\"'”)\]]*)\s+")
_FILLERS = ("One moment.", "Un instant.")


def _cut_offset(generated: str, heard: str) -> int | None:
    """Character offset in `generated` where the heard audio stopped, or None if it can't be aligned."""
    from .voice_call_memory import _WORD, _fuzzy_position, _tokens

    heard_words = _tokens(heard) if isinstance(heard, str) else []
    words = list(_WORD.finditer(generated))
    if len(heard_words) < 2 or len(heard_words) > len(words):
        return None
    if all(_tokens(words[i].group(0)) == [w] for i, w in enumerate(heard_words)):
        position = len(heard_words)
    else:
        # The transcript holds the raw model text, TTS got the tidied text ("doesn’t" vs "doesn't",
        # "The fictional demo observation shows" vs "The station shows"): tolerate rewording.
        position = _fuzzy_position(words, heard_words)
        if position is None or position < 1:
            return None
    return words[min(position, len(words)) - 1].end()


def resume_interrupted_sentence(generated: str, heard_options) -> str | None:
    """Restart the sentence the caller interrupted, the way a person picks up after "wait".

    10 Dec 2026 room call: the reply stopped at "...I can prepare a summary"; the unspoken tail
    ("for support.") was too short to say alone, so "Continue." fell back to a stale topic.
    Resuming with the whole interrupted sentence is natural and never replays earlier sentences.
    """
    if not isinstance(generated, str) or not generated.strip():
        return None
    candidates = [generated.strip()]
    for filler in _FILLERS:
        if candidates[0].startswith(filler):
            candidates.append(candidates[0][len(filler):].lstrip())
    for heard in heard_options:
        for text in candidates:
            cut = _cut_offset(text, heard)
            if cut is None:
                continue
            if not re.search(r"[^\W_]", text[cut:]):
                return None  # the caller heard the whole reply; nothing is left to resume
            start = 0
            for match in _SENTENCE_END.finditer(text, 0, cut):
                start = match.end()
            resumed = text[start:].strip()
            if len(re.findall(r"[^\W_]+", resumed)) < 3 or len(resumed) > 600:
                return None
            return resumed[0].upper() + resumed[1:]
    return None


# 14 Dec 2026 room calls: "That's good, but" / "Not Patrick. It's Alex. So" / "What is the price
# that" / "Now how come you said" / "My charger, Frank bubble," were unfinished, and the turn
# detector still scored some of them as finished (up to 0.47).
_JOINING_END = _DANGLING_END | {
    "but", "so", "that", "that's", "because", "if", "when", "then", "like", "said", "um", "uh",
    "er", "mais", "donc", "que", "parce", "alors", "quand", "si", "euh",
}
_LAST_SENTENCE = re.compile(r"(?<=[.!?…])\s+")

# 14 Dec 2026 room call: "Thank you." went to the model, which re-read the connector status
# and the technician visit. Thanks / goodbye on its own gets a short fixed close instead.
_CLOSING_PART = (
    r"(?:ok(?:ay)?|alright|right|great|perfect|super|parfait|d'accord|"
    r"thanks?(?: you)?(?: (?:so|very) much| a lot| again)?|thank you|cheers|"
    r"merci(?: beaucoup| bien)?|bye(?: bye)?|goodbye|good bye|au revoir|"
    r"that'?s (?:all|it|everything)(?: for now)?|(?:it'?s|that'?s) fine|nothing else|"
    r"c'?est tout|c'?est bon|rien d'autre|have a (?:good|nice|great) (?:day|evening|one)|"
    r"bonne (?:journée|soirée))"
)
_CLOSING = re.compile(rf"^\s*(?:{_CLOSING_PART}[\s,.!]*)+$", re.I)
_THANKS_OR_BYE = re.compile(
    r"\b(?:thanks?|thank you|cheers|merci|bye|goodbye|au revoir|that'?s all|c'?est tout|"
    r"nothing else|rien d'autre|bonne journée|have a (?:good|nice|great))\b", re.I)


def closing_reply(utterance: str, language: str) -> str | None:
    """A short fixed goodbye when the caller only thanks or says goodbye; None otherwise.
    'Okay.' alone is a backchannel (not a goodbye); a question is never a goodbye."""
    if not isinstance(utterance, str) or "?" in utterance or len(utterance) > 120:
        return None
    if not _CLOSING.match(utterance) or not _THANKS_OR_BYE.search(utterance):
        return None
    return ("Je vous en prie. Bonne journée." if language == "fr"
            else "You're welcome. Have a good day.")


# End-of-turn ("has the caller finished?") settings, 14 Dec 2026. Measured on that day's room
# calls with the small v1-mini model: at its English default (0.36) only 11 of 33 finished turns
# were answered without the maximum wait; at 0.20, 26 of 33, and the 5 unfinished turns that
# also pass 0.20 are all held by is_dangling_fragment. 0.15 cut phone numbers mid-dictation.
MINI_EN_THRESHOLD = 0.20


def turn_detector_settings(env: dict) -> dict:
    """TurnDetector arguments. Default: LiveKit's larger cloud model ("v1") with LiveKit's
    calibrated thresholds; it falls back to v1-mini locally if the cloud is unavailable.
    VOLTPOINT_TURN_DETECTOR=mini: the small local model with the measured English threshold.
    VOLTPOINT_TURN_THRESHOLD=0.xx: override the threshold (all languages), for tuning only."""
    if str(env.get("VOLTPOINT_TURN_DETECTOR", "")).strip().lower() == "mini":
        settings = {"version": "v1-mini", "unlikely_threshold": {"en": MINI_EN_THRESHOLD}}
    else:
        settings = {"version": "v1"}
    raw = str(env.get("VOLTPOINT_TURN_THRESHOLD", "")).strip()
    if raw:
        try:
            value = float(raw)
        except ValueError:
            value = None
        if value is not None and 0.05 <= value <= 0.9:
            settings["unlikely_threshold"] = value
    return settings


def is_dangling_fragment(utterance: str) -> bool:
    """The caller stopped mid-sentence: 'Is there the' / 'What's the price of' (2 to 5 words),
    or a last sentence with no final punctuation that ends on a joining word or a comma.
    Speech-to-text adds a full stop or question mark when it hears a finished sentence."""
    if not isinstance(utterance, str) or "?" in utterance:
        return False
    text = utterance.strip().rstrip(".,!…").strip()
    if _COMPLETE_SHORT.match(text):
        return False
    words = re.findall(r"[\w']+", text.casefold())
    if 2 <= len(words) <= 5 and words[-1] in _DANGLING_END:
        return True
    last = _LAST_SENTENCE.split(utterance.strip())[-1]
    if not last or last[-1] in ".!…":
        return False
    if last.endswith(","):
        return bool(re.search(r"[^\W_]", last))
    last_words = re.findall(r"[\w']+", last.casefold())
    return bool(last_words) and last_words[-1] in _JOINING_END
