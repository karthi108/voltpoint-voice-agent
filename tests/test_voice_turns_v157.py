"""V1.5.7 offline regressions from the 10 Dec 2026 room call (exact transcripts). No LiveKit."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from voltpoint_voice_agent.voice_live_demo_v156 import GREETING_DELAY_S, live_style_spoken
from voltpoint_voice_agent.voice_realtime_v14 import VoiceCallMemoryV14
from voltpoint_voice_agent.voice_reliability_v152 import concise_spoken_v152
from voltpoint_voice_agent.voice_turns_v157 import (
    is_dangling_fragment, is_noise_turn, is_repeat_request, repeat_reply,
)

AGENT_SRC = (Path(__file__).resolve().parents[1] / "src" / "agent.py").read_text(encoding="utf-8")


def spoken(text):
    return live_style_spoken(concise_spoken_v152(text))


# --- "Continue." resumed a stale topic ---------------------------------------------------

def test_stale_nearby_transport_topic_is_cleared_by_the_next_question():
    memory = VoiceCallMemoryV14("en")
    memory.observe_user("Is there any other station nearby?")
    assert "nearby_transport" not in memory.last_topics        # another station is not transport
    memory.observe_user("What's the nearest metro?")
    assert "nearby_transport" in memory.last_topics
    memory.observe_user("So what should I do with my charger?")
    assert memory.last_topics == ()                             # stale topic cleared


def test_continue_after_cleared_topic_never_says_transport():
    memory = VoiceCallMemoryV14("en")
    memory.observe_user("Is there any other station nearby?")
    memory.observe_user("So what should I do with my charger?")
    memory.mark_pause()
    text, kind = memory.continue_or_advance()
    assert "transport" not in text.lower() and kind != "topic_next_step"


def test_interrupted_reply_resumes_its_unspoken_tail():
    # The 10 Dec reply that was cut off by the caller's "wait".
    memory = VoiceCallMemoryV14("en")
    memory.observe_user("So what should I do with my charger?")
    memory.track_speech_created("s1", "generate_reply")
    sid = memory.begin_utterance("s1")
    for chunk in ("Try connector one instead; connector two is unavailable. ",
                  "If charging still doesn’t start, I can prepare a summary for the support team."):
        memory.record_generated(sid, spoken(chunk))
    heard = ("Try connector one instead; connector two is unavailable. "
             "If charging still doesn’t start, I can prepare a summary")
    memory.speech_done("s1", True, [SimpleNamespace(role="assistant", text_content=heard)])
    memory.mark_pause()
    assert memory.continue_or_advance() == ("For the support team.", "aligned_meaningful_tail")


def _interrupted(memory, generated, heard, *, topic_question=None):
    if topic_question:
        memory.observe_user(topic_question)
    memory.track_speech_created("s1", "generate_reply")
    sid = memory.begin_utterance("s1")
    memory.record_generated(sid, spoken(generated))
    memory.speech_done("s1", True, [SimpleNamespace(role="assistant", text_content=heard)])
    memory.mark_pause()
    return memory


# The real 10 Dec root cause: the model said 126 characters, the caller heard 113, so the unspoken
# tail was 13 characters ("for support."). That tail was skipped as too short and "Continue."
# answered the stale nearby-transport topic instead.
DEC10_FULL = ("Try connector one instead; connector two is unavailable. "
              "If charging still doesn’t start, I can prepare a summary for support.")
DEC10_HEARD = ("Try connector one instead; connector two is unavailable. "
               "If charging still doesn’t start, I can prepare a summary")


def test_dec10_lengths_match_the_call_log():
    assert len(DEC10_HEARD) == 113 and len(DEC10_FULL) == 126


def test_short_unspoken_tail_restarts_the_interrupted_sentence():
    memory = _interrupted(VoiceCallMemoryV14("en"), DEC10_FULL, DEC10_HEARD)
    text, kind = memory.continue_or_advance()
    assert kind == "restarted_interrupted_sentence"
    assert text == "If charging still doesn't start, I can prepare a summary for support."
    assert "Try connector one" not in text                      # earlier sentences not replayed


def test_short_tail_never_falls_back_to_stale_transport_topic():
    memory = VoiceCallMemoryV14("en")
    memory.observe_user("What's the nearest metro?")             # leaves nearby_transport behind
    _interrupted(memory, DEC10_FULL, DEC10_HEARD)
    text, kind = memory.continue_or_advance()
    assert "transport" not in text.lower() and kind == "restarted_interrupted_sentence"


def test_reworded_tts_text_still_resumes():
    # Transcript holds raw model text; TTS got the tidied wording.
    generated = "The fictional demo observation shows connector two is faulted. Please try connector one instead."
    heard = "The fictional demo observation shows connector two is"
    memory = _interrupted(VoiceCallMemoryV14("en"), generated, heard)
    text, kind = memory.continue_or_advance()
    assert "connector one" in text.lower()
    assert kind in ("aligned_meaningful_tail", "restarted_interrupted_sentence")
    assert "demo" not in text.lower()


def test_resume_twice_does_not_repeat():
    memory = _interrupted(VoiceCallMemoryV14("en"), DEC10_FULL, DEC10_HEARD)
    memory.continue_or_advance()
    text, kind = memory.continue_or_advance()
    assert kind == "no_unfinished_answer"


def test_fully_heard_reply_has_nothing_to_restart():
    from voltpoint_voice_agent.voice_turns_v157 import resume_interrupted_sentence
    assert resume_interrupted_sentence("Connector one is available.", ["Connector one is available."]) is None
    assert resume_interrupted_sentence("Connector one is available.", ["Totally unrelated words"]) is None


def test_french_short_tail_restarts_sentence():
    from voltpoint_voice_agent.voice_turns_v157 import resume_interrupted_sentence
    full = "Essayez le connecteur un. Si la recharge ne démarre pas, je peux préparer un résumé pour le support."
    heard = "Essayez le connecteur un. Si la recharge ne démarre pas, je peux préparer un résumé"
    assert resume_interrupted_sentence(full, [heard]) == \
        "Si la recharge ne démarre pas, je peux préparer un résumé pour le support."


def test_resume_diagnostic_is_logged():
    assert "VOICE_V157_RESUME_DIAG" in AGENT_SRC


@pytest.mark.parametrize("raw, expected", [
    ("I don't have verified nearby transport for this demo. What else would help?",
     "I don't have verified nearby transport. What else would help?"),
    ("I said: hello, this is the VOLTPOINT demo voice assistant. How can I help you today?",
     "I said: hello, this is the VOLTPOINT voice assistant. How can I help you today?"),
    ("In this demo, connector one is available.", "Connector one is available."),
])
def test_demo_wording_removed_from_speech(raw, expected):
    assert spoken(raw) == expected


def test_next_step_messages_have_no_demo_wording():
    src = (Path(__file__).resolve().parents[1] / "src" / "voltpoint_voice_agent"
           / "voice_realtime_v14.py").read_text(encoding="utf-8")
    assert "for this demo" not in src and "demo cost estimate" not in src
    assert "pour cette démo" not in src and "total de cette démo" not in src


# --- "What did you say?" -----------------------------------------------------------------

@pytest.mark.parametrize("heard", [
    "I couldn't hear you. What did say?", "What did you say?", "Sorry?", "Pardon?",
    "Can you repeat that?", "Say that again please.", "What was that?", "Vous pouvez répéter ?",
])
def test_repeat_requests(heard):
    assert is_repeat_request(heard), heard


@pytest.mark.parametrize("heard", [
    "What is that connector status?", "What are the prices?", "Sorry, my charger isn't working.",
    "What should I do with my charger?", "I said wait.",
])
def test_not_repeat_requests(heard):
    assert not is_repeat_request(heard), heard


def test_repeat_replays_last_spoken_words():
    greeting = "Hello, this is VOLTPOINT support. How can I help you today?"
    assert repeat_reply(greeting) == "Sure. " + greeting
    assert repeat_reply(repeat_reply(greeting)) == "Sure. " + greeting     # no "Sure. Sure."
    assert repeat_reply("", "en") == "I haven't said anything yet. How can I help you?"
    assert repeat_reply(greeting, "fr").startswith("Bien sûr. ")


# --- noise and cut-off fragments ---------------------------------------------------------

@pytest.mark.parametrize("heard, noise", [
    ("H.", True), ("A", True), ("Two.", False), ("2", False), ("No.", False), ("Okay.", False),
    ("Yes.", False),
])
def test_noise_turns(heard, noise):
    assert is_noise_turn(heard) is noise


@pytest.mark.parametrize("heard, fragment", [
    ("Is there the", True), ("What's the price of", True), ("I want to go to", True),
    ("Is there", True),
    ("Is there any other station nearby?", False), ("Are you there", False), ("Which one", False),
    ("Connector two.", False), ("I'm in front of second one.", False), ("Two.", False),
    ("Is it?", False), ("So what should I do with my charger?", False),
    ("My charger isn't working at Franconville.", False),
])
def test_dangling_fragments(heard, fragment):
    assert is_dangling_fragment(heard) is fragment


def test_agent_handles_repeat_noise_fragment_before_llm():
    for marker in ("VOICE_V157_REPEAT", "VOICE_V157_NOISE", "VOICE_V157_FRAGMENT"):
        assert AGENT_SRC.index(marker) < AGENT_SRC.index("route_station_question(")
        assert AGENT_SRC.index(marker) < AGENT_SRC.index("DEMO_SUPPORT_PREFETCH")
    # Pause/stop commands still come first.
    assert AGENT_SRC.index('print("VOICE_PAUSE: playback paused') < AGENT_SRC.index("VOICE_V157_REPEAT")
    assert "self._last_spoken_v157 = \"\".join(spoken_parts).strip()" in AGENT_SRC


# --- greeting ------------------------------------------------------------------------------

def test_greeting_waits_for_browser_audio_and_skips_if_caller_talks():
    assert 0.5 <= GREETING_DELAY_S <= 2.0
    assert "call_later(GREETING_DELAY_S, say_greeting)" in AGENT_SRC
    assert 'getattr(session, "user_state", None) == "speaking"' in AGENT_SRC
