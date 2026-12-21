"""V1.5.6 regressions from the 3 Dec 2026 local call (exact transcripts)."""
from pathlib import Path

import pytest

from voltpoint_voice_agent.support_flows import SyntheticSupportJourney
from voltpoint_voice_agent.voice_care_v15 import v15_service_answer
from voltpoint_voice_agent.voice_live_demo_v156 import (
    STATION_RATES_EUR_PER_KWH, asks_for_connector, connector_number_in,
    live_style_spoken, price_answer,
)
from voltpoint_voice_agent.voice_reliability_v152 import expects_numeric_reply

INTRO = "Hi. This is Alex. My charger isn't working at Franconville."


@pytest.mark.parametrize("heard", [
    "I'm using connect too, I guess.", "Sir, I'm using connector to", "Factor two.",
    "I said connector to", "Two.", "I'm using two.",
])
def test_connector_two_from_call_transcripts(heard):
    j = SyntheticSupportJourney("en")
    assert j.observe(INTRO)["outcome"] == "needs_connector"
    event = j.observe(heard)
    assert j.state.connector == "DEMO-CONNECTOR-2", heard
    assert event["outcome"] != "needs_connector"   # root cause of the repeated question


def test_connector_stays_known_on_later_turns():
    j = SyntheticSupportJourney("en")
    j.observe(INTRO)
    j.observe("Sir, I'm using connector to")
    for later in ("Can you give me the prices?", "Yeah.", "Is there another station nearby?"):
        assert j.observe(later)["outcome"] != "needs_connector", later
        assert j.state.connector == "DEMO-CONNECTOR-2"


def test_bare_to_or_number_not_taken_without_the_question():
    assert connector_number_in("I want to go home", awaiting=True) is None
    assert connector_number_in("Two.", awaiting=False) is None
    assert connector_number_in("I have one or two questions about my bill", awaiting=True) is None
    assert connector_number_in("connector one", awaiting=False) == 1


def test_connector_question_keeps_bare_number_answer():
    for asked in ("Do you know which connector you're using, one or two?",
                  "Which connector are you using—one or two?",
                  "Could you clarify whether you're using connector one or connector two?"):
        assert asks_for_connector(asked) and expects_numeric_reply(asked), asked
    assert not expects_numeric_reply("Ermont is closer: 3 km versus 4.5 km.")


def test_price_uses_existing_mock_rates_only():
    # The same synthetic rates already in the V1.2 / V1.5 fixtures; nothing new invented.
    from voltpoint_voice_agent.voice_care_v15 import V15_ALT_STATIONS
    from voltpoint_voice_agent.voice_conversation_v12 import _DEMO_SERVICE_FIXTURES
    assert str(STATION_RATES_EUR_PER_KWH["franconville"]) == \
        _DEMO_SERVICE_FIXTURES["franconville"]["sample_price_eur_per_kwh"]
    assert {r[1].split()[0].casefold(): r[2] for r in V15_ALT_STATIONS} == {
        "ermont": str(STATION_RATES_EUR_PER_KWH["ermont"]),
        "sannois": str(STATION_RATES_EUR_PER_KWH["sannois"])}


def test_price_question_answered_from_call_station():
    assert price_answer("Can you give me the prices?", None, "Franconville (DEMO)") == \
        "At Franconville, charging costs 55 cents per kilowatt-hour."
    assert "Ermont" in price_answer("What about the price at Ermont?", "Franconville (DEMO)")
    assert "11.00 euros" in price_answer("How much for 20 kWh?", "Franconville")
    assert price_answer("Can you give me the prices?", None) == \
        "Sure. Which station are you charging at?"
    assert price_answer("My charger isn't working", "Franconville") is None
    assert "centimes" in price_answer("Quel est le prix ?", "Franconville", language="fr")


def test_plural_prices_reach_existing_price_shortcut():
    reply = v15_service_answer("Can you give me the prices?", "Franconville (DEMO)")
    assert reply is not None and "pricing" in reply[1]


def test_agent_answers_price_before_llm_and_support_hint():
    src = (Path(__file__).resolve().parents[1] / "src" / "agent.py").read_text(encoding="utf-8")
    assert src.index("VOICE_V156_PRICE") < src.index("DEMO_SUPPORT_PREFETCH")
    assert "Never represent data as live" not in src
    assert "Introduce fictional status" not in src


@pytest.mark.parametrize("raw, spoken", [
    ("Connector two is showing a fault at the fictional demo station. Would you like a local demo handover summary prepared?",
     "Connector two is showing a fault at the station. Would you like a handover summary prepared?"),
    ("Connector two is faulted in the fictional demo observation. I’ve prepared a local demo summary, but nothing was sent or created.",
     "Connector two is faulted. I've prepared a summary."),
    ("From Franconville, Ermont is closer: 3 km versus 4.5 km to Sannois. Connectors listed available: Ermont 2, Sannois 1. These are sample distances, not live directions.",
     "From Franconville, Ermont is closer: 3 km versus 4.5 km to Sannois. Ermont has 2 free connectors and Sannois has 1."),
    ("Demo rate, not a VOLTPOINT tariff: 0.55 euros per kilowatt-hour.",
     "The rate is 0.55 euros per kilowatt-hour."),
])
def test_spoken_replies_have_no_demo_disclaimers(raw, spoken):
    assert live_style_spoken(raw) == spoken


def test_safety_and_normal_sentences_untouched():
    for text in ("If there is immediate danger, stay clear of the equipment and contact local emergency services.",
                 "I cannot verify or approve a refund.",
                 "Do you know which connector you're using, one or two?"):
        assert live_style_spoken(text) == text


# --- 4 Dec 2026 call -------------------------------------------------------------

def test_ordinal_answer_after_connector_question():
    j = SyntheticSupportJourney("en")
    j.observe(INTRO)
    event = j.observe("I guess I'm standing in front of second.")
    assert j.state.connector == "DEMO-CONNECTOR-2"
    assert event["outcome"] != "needs_connector"
    # Later power/station questions must not bring back "which connector?".
    later = j.observe("I asked in which station we have two twenty kilowatts charger.")
    assert later["outcome"] != "needs_connector"


def test_ordinals_and_time_words():
    assert connector_number_in("the first connector", awaiting=False) == 1
    assert connector_number_in("I'm at the second one", awaiting=True) == 2
    assert connector_number_in("Give me a second", awaiting=True) is None
    assert connector_number_in("second", awaiting=False) is None
    assert connector_number_in("Je suis sur la deuxième", awaiting=True) == 2


def test_charger_power_answers():
    from voltpoint_voice_agent.voice_live_demo_v156 import is_power_question, power_answer
    asked = "I asked in which station we have two twenty kilowatts charger."
    reply = power_answer(asked, "Franconville (DEMO)")
    assert reply.startswith("The fastest nearby is Sannois, with a 150 kilowatt")
    assert power_answer("How powerful is this charger?", "Franconville (DEMO)") == \
        "Franconville has two 22 kilowatt chargers."
    assert "150 kilowatt fast charger on connector one" in power_answer("What power at Sannois?")
    assert "kilowatts" in power_answer("Quelle puissance à Ermont ?", language="fr")
    # kilowatt-hours are energy/price, not power
    assert not is_power_question("How much for 20 kilowatt-hours?")
    assert not is_power_question("What's the price per kilowatt hour?")
    for text in (reply, power_answer("What power at Sannois?")):
        assert not any(w in text.lower() for w in ("dummy", "demo", "sample", "fictional", "mock"))


def test_agent_answers_power_without_llm():
    src = (Path(__file__).resolve().parents[1] / "src" / "agent.py").read_text(encoding="utf-8")
    assert src.index("VOICE_V156_POWER") < src.index("DEMO_SUPPORT_PREFETCH")


# --- 7 Dec 2026 room call (LiveKit room + BVC) -----------------------------------

@pytest.mark.parametrize("raw, spoken", [
    ("I’m sorry it isn’t working. The fictional demo observation shows connector one available "
     "and connector two faulted, but availability doesn’t guarantee charging.",
     "I'm sorry it isn't working. The station shows connector one available and connector two faulted."),
    ("We were discussing Franconville (DEMO). Its fictional demo status showed connector one available "
     "and connector two faulted.",
     "We were discussing Franconville. Its status showed connector one available and connector two faulted."),
    ("Demo observation: connector 1 appears available, but charging isn’t guaranteed.",
     "Connector 1 appears available."),
])
def test_room_call_replies_spoken_without_disclaimers(raw, spoken):
    from voltpoint_voice_agent.voice_reliability_v152 import concise_spoken_v152
    # Same order as agent.tts_node: older rewrite first, then the live-style filter.
    assert live_style_spoken(concise_spoken_v152(raw)) == spoken
    assert live_style_spoken(raw) == spoken


def test_unrelated_test_wording_untouched():
    assert live_style_spoken("The test results are fine.") == "The test results are fine."


def test_room_calls_greet_first_console_does_not():
    from voltpoint_voice_agent.voice_live_demo_v156 import greets_first, opening_greeting
    assert greets_first({"VOLTPOINT_VOICE_NOISE_INPUT_ROUTE": "room"})
    assert not greets_first({})
    assert opening_greeting("en") == "Hello, this is VOLTPOINT support. How can I help you today?"
    assert opening_greeting("fr").startswith("Bonjour")
    for text in (opening_greeting("en"), opening_greeting("fr")):
        assert not any(w in text.lower() for w in ("demo", "fictional", "sample", "test"))
    src = (Path(__file__).resolve().parents[1] / "src" / "agent.py").read_text(encoding="utf-8")
    assert "greets_first(os.environ)" in src and 'ctx.room.on("track_subscribed"' in src
