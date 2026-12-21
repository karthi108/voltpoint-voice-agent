"""V1.5.5: WAIT survives STT slips seen in the 1 Dec 2026 local call."""
from pathlib import Path

from voltpoint_voice_agent.voice_control_v155 import control_text
from voltpoint_voice_agent.voice_realtime_v14 import VoiceCallMemoryV14, fast_control_command
from voltpoint_voice_agent.voice_turn_rules import classify_voice_turn


def cmd(text, **kw):
    return VoiceCallMemoryV14.command(control_text(text, **kw))


def test_misheard_wait_while_agent_speaks():
    for heard in ("Eight", "Date.", "Weight", "Wait."):
        assert cmd(heard, agent_speaking=True) == "pause", heard
        assert fast_control_command(control_text(heard, agent_speaking=True)) == "pause", heard


def test_misheard_word_is_not_wait_when_agent_is_silent_or_asked_a_number():
    assert cmd("Eight", agent_speaking=False) is None
    assert cmd("Eight", agent_speaking=True, expecting_number=True) is None


def test_i_said_wait_and_backchannel_prefix():
    for heard in ("I said wait.", "I said date.", "Right. I said wait.", "Eight I said date.", "Okay, wait."):
        assert cmd(heard, agent_speaking=False) == "pause", heard


def test_real_sentences_untouched():
    for heard in ("My charger won't start at Franconville.", "I'm using connector two.",
                  "So is there any another station near Ermont?"):
        assert control_text(heard, agent_speaking=True) in (heard, heard[3:])
        assert cmd(heard, agent_speaking=True) is None
    assert cmd("Okay. Continue.", agent_speaking=False) == "resume"
    assert classify_voice_turn(control_text("Stop.", agent_speaking=True)) == "stop"


def test_agent_checks_pause_before_stop():
    """'Wait.' is both a STOP word and the WAIT command: it must pause, keeping the unfinished answer."""
    src = (Path(__file__).resolve().parents[1] / "src" / "agent.py").read_text(encoding="utf-8")
    assert src.index('if turn.command == "pause":') < src.index('if turn.action == "stop":')
    assert "control_text(" in src


def test_continue_survives_reworded_tts_text():
    """Heard = raw LLM text, generated = shortened TTS text (1 Dec 2026 call)."""
    from voltpoint_voice_agent.voice_call_memory import _unsaid_tail
    generated = ("Ermont is a sample station; both connectors look available in the sample data. "
                 "You could charge there in about ten minutes.")
    heard = "Ermont is a fictional demo station; both connectors look available in the"
    tail = _unsaid_tail(generated, heard)
    assert tail is not None and tail.startswith("the sample data") and "ten minutes" in tail
    assert _unsaid_tail(generated, "Something completely different was said here today") is None


def test_polite_wait_and_connected_two():
    from voltpoint_voice_agent.support_flows import SyntheticSupportJourney
    for heard in ("You please wait for a while.", "Please wait.", "Give me a second.", "Attendez un instant."):
        assert cmd(heard, agent_speaking=False) == "pause", heard
    assert cmd("Please wait while I check the charger at Franconville station today", agent_speaking=False) is None
    j = SyntheticSupportJourney("en")
    j.observe("My charging won't start at Franconville")
    j.observe("Others, I'm using connected two.")
    assert j.state.connector == "DEMO-CONNECTOR-2"


def test_context_limit_leaves_room_for_voice_prompt():
    from voltpoint_voice_agent.usage_budget import BudgetLimits
    assert BudgetLimits().context_byte_limit >= 32000
