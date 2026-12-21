import re

STOP_COMMANDS = {
    "stop", "stop stop", "just stop",
    "please stop", "stop please", "stop now",
    "stop talking", "stop speaking", "stop it",
    "wait", "wait wait", "hold on", "one second",
    "just a second", "just a sec", "hang on", "one moment",
    "attends", "ah attends", "attendez", "un instant", "une seconde",
    "i said stop", "just stop i said stop",
    "can you stop talking", "could you stop talking",
    "arrête", "arrête de parler",
    "arrete", "arrete de parler",
    "tais toi",
}

FILLERS = {
    "um", "uh", "erm", "euh",
    "so", "okay", "ok", "right",
    "okay okay", "ok ok", "look", "look look",
    # An isolated "look" can be misrecognized "wait"; ignore it as
    # ambiguous rather than promoting it to a user question.
    "my", "i", "je", "ma",  # Incomplete speech fragments; no LLM call.
    "right right right", "hmm",
}


def classify_voice_turn(text: str) -> str:
    normalized = " ".join(re.findall(r"\w+", text.casefold()))
    if normalized in STOP_COMMANDS:
        return "stop"
    if normalized in FILLERS:
        return "filler"
    return "normal"
