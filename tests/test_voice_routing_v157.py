"""V1.5.7 offline regressions: stale intent routing and per-call memory (4 Dec 2026 call log).

No LiveKit, no network, no model. Exact caller transcripts from the 4 Dec call where shown.
"""
from pathlib import Path

import pytest

from voltpoint_voice_agent.support_flows import SyntheticSupportJourney
from voltpoint_voice_agent.voice_care_v15 import asks_alternative_station
from voltpoint_voice_agent.voice_live_demo_v156 import STATION_POWER_KW, STATION_RATES_EUR_PER_KWH
from voltpoint_voice_agent.voice_routing_v157 import (
    requested_kw, route_station_question, stations_named, unknown_place,
)

INTRO = "Hi. This is Alex. My charger isn't working at Franconville."
STATION = "Franconville (DEMO)"
POWER_220_A = "Clothing. There we are, like, a two twenty kilowatts charger in Franconville or Ermont."
POWER_220_B = "I asked in which station we have two twenty kilowatts charger."
BANNED = ("dummy", "demo", "sample", "fictional", "mock", "synthetic", "not real")


def route(utterance, *stations, language="en"):
    """Same call as agent.on_user_turn_completed, before the support journey."""
    return route_station_question(utterance, *stations, language=language,
                                  alternative_request=asks_alternative_station(utterance))


def journey_after_connector_two():
    j = SyntheticSupportJourney("en")
    assert j.observe(INTRO)["outcome"] == "needs_connector"
    j.observe("I guess I'm standing in front of second.")
    assert j.state.connector == "DEMO-CONNECTOR-2"
    return j


# --- 1. The 4 Dec call, turn by turn -------------------------------------------------

def test_dec4_call_replay_no_connector_question_after_it_was_answered():
    """Every 4 Dec turn after 'second': either answered from station data before the journey,
    or the journey must not replay 'needs_connector'. Station and connector persist throughout."""
    j = SyntheticSupportJourney("en")
    assert j.observe(INTRO)["outcome"] == "needs_connector"
    turns = [
        "I guess I'm standing in front of second.",
        "Is there any other station nearby?",
        "Okay. So, like, what are the prices?",
        POWER_220_A,
        POWER_220_B,
    ]
    for heard in turns:
        routed = route(heard, j.state.station)
        if routed is None:
            event = j.observe(heard)
            assert event["outcome"] != "needs_connector", heard
        assert j.state.station == STATION, heard
        assert j.state.connector == "DEMO-CONNECTOR-2", heard
        assert j.state.topic == "charging_not_starting", heard


@pytest.mark.parametrize("heard", [POWER_220_A, POWER_220_B])
def test_220_kw_questions_routed_to_station_data_not_troubleshooting(heard):
    kind, reply = route(heard, STATION)
    assert kind == "power"
    assert "220 kilowatt charger" in reply and "connector" not in reply.lower()
    assert "150 kilowatts" in reply          # the honest nearest answer: Sannois is the fastest
    assert not any(w in reply.lower() for w in BANNED)


def test_220_kw_answers_exact_wording():
    assert route(POWER_220_A, STATION)[1] == (
        "Neither Franconville nor Ermont has a 220 kilowatt charger. The fastest is Sannois, with "
        "150 kilowatts. Franconville has two 22 kilowatt chargers. Ermont has two 50 kilowatt chargers.")
    assert route(POWER_220_B, STATION)[1] == (
        "None of our nearby stations has a 220 kilowatt charger. The fastest is Sannois, with "
        "150 kilowatts. Franconville has two 22 kilowatt chargers. Ermont has two 50 kilowatt chargers.")


def test_journey_alone_no_longer_replays_needs_connector_for_power_question():
    # Even if the router were bypassed, the journey must not push its old step (root cause).
    j = SyntheticSupportJourney("en")
    j.observe(INTRO)
    for heard in (POWER_220_A, POWER_220_B):
        event = j.observe(heard)
        assert event["outcome"] == "off_topic", heard
        assert event["message"] == ""
        assert j.state.topic == "charging_not_starting"


# --- 2. Topic switching --------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "What are the prices?", "Which station has the fastest charger?", "Is there a 50 kW charger?",
    "Is there any other station nearby?", "Are the toilets open?", "Quel est le prix ?",
    "How far is Ermont?",
])
def test_other_subject_mid_case_is_off_topic_and_keeps_case(question):
    j = journey_after_connector_two()
    before = (j.state.topic, j.state.station, j.state.connector, j.state.observed_connector_states)
    assert j.observe(question)["outcome"] == "off_topic", question
    assert (j.state.topic, j.state.station, j.state.connector, j.state.observed_connector_states) == before


@pytest.mark.parametrize("reply", [
    "Two.", "I'm using two.", "I don't know which one.", "Not sure.", "Yes.",
    "What should I do now?", "Which station is we about?", "The charger has no power.",
    "It's still not working.", "I tried another connector.",
])
def test_answers_and_case_questions_keep_the_case_going(reply):
    j = SyntheticSupportJourney("en")
    j.observe(INTRO)
    assert j.observe(reply)["outcome"] != "off_topic", reply


def test_case_resumes_after_off_topic_question():
    j = SyntheticSupportJourney("en")
    j.observe(INTRO)
    assert j.observe("What are the prices?")["outcome"] == "off_topic"
    event = j.observe("Sir, I'm using connector to")
    assert j.state.connector == "DEMO-CONNECTOR-2"
    assert event["outcome"] not in ("off_topic", "needs_connector")


def test_new_explicit_topic_still_switches():
    j = journey_after_connector_two()
    event = j.observe("I want a refund, I was charged twice.")
    assert event["topic"] != "charging_not_starting"


def test_station_data_routes_never_fire_on_problem_reports():
    for text in ("My charger isn't working at Franconville.", "The charger has no power.",
                 "The fast charger is broken.", "Connector two is faulted.", "Ma borne ne marche pas."):
        assert route(text, STATION) is None, text


# --- 3. Station / connector persistence -------------------------------------------------

def test_answer_about_another_station_does_not_move_the_caller():
    j = journey_after_connector_two()
    for heard in ("What's the price at Ermont?", "What power at Sannois?", POWER_220_A):
        kind, _ = route(heard, j.state.station)
        assert kind in ("price", "power")
        j.observe(heard)
        assert j.state.station == STATION and j.state.connector == "DEMO-CONNECTOR-2"
    # Later "the price?" is still for the caller's own station.
    assert route("And the price?", j.state.station)[1].startswith("At Franconville")


def test_station_named_once_is_remembered_by_router_fallbacks():
    # Station from any memory source: verified identity, support state, or last looked-up station.
    assert route("What are the prices?", None, None, "Franconville (DEMO)")[1].startswith("At Franconville")
    assert route("What are the prices?", None, STATION, None)[1].startswith("At Franconville")
    assert route("What are the prices?")[1] == "Sure. Which station are you charging at?"


# --- 4. Pricing ------------------------------------------------------------------------

@pytest.mark.parametrize("question, expected", [
    ("Can you give me the prices?", "At Franconville, charging costs 55 cents per kilowatt-hour."),
    ("Okay. So, like, what are the prices?", "At Franconville, charging costs 55 cents per kilowatt-hour."),
    ("What's the price at Ermont?", "At Ermont, charging costs 49 cents per kilowatt-hour."),
    ("How much does it cost at Sannois?", "At Sannois, charging costs 59 cents per kilowatt-hour."),
])
def test_pricing_from_mock_rates(question, expected):
    assert route(question, STATION) == ("price", expected)


def test_price_with_energy_and_kwh_is_not_a_power_question():
    kind, reply = route("How much for 20 kWh?", STATION)
    assert kind == "price" and "11.00 euros" in reply
    kind, _ = route("What's the price per kilowatt hour?", STATION)
    assert kind == "price"


def test_price_at_nearby_stations_goes_to_alternatives_not_current_rate():
    assert route("What are the prices at the other stations nearby?", STATION) is None


def test_rates_and_power_table_unchanged_from_v156_baseline():
    assert {k: str(v) for k, v in STATION_RATES_EUR_PER_KWH.items()} == {
        "franconville": "0.55", "ermont": "0.49", "sannois": "0.59"}
    assert STATION_POWER_KW == {
        "franconville": ((1, 22, "AC"), (2, 22, "AC")),
        "ermont": ((1, 50, "DC"), (2, 50, "DC")),
        "sannois": ((1, 150, "DC"), (2, 22, "AC")),
    }


# --- 5. Unknown specifications and stations --------------------------------------------

@pytest.mark.parametrize("question, kw", [
    ("two twenty kilowatts", 220), ("a 220 kW charger", 220), ("two hundred and twenty kilowatts", 220),
    ("one fifty kilowatt", 150), ("twenty two kilowatts", 22), ("50kW", 50),
    ("How much for 20 kWh?", None), ("price per kilowatt hour", None), ("connector two", None),
])
def test_requested_kw_parsing(question, kw):
    assert requested_kw(question) == kw


@pytest.mark.parametrize("question, expected", [
    ("Is there a 50 kW charger?", "Ermont has two 50 kilowatt chargers."),
    ("Which station has a 150 kilowatt charger?", "Sannois has a 150 kilowatt charger."),
    ("Is there a 220 kW charger at Sannois?",
     "Sannois doesn't have a 220 kilowatt charger. Sannois has a 150 kilowatt fast charger and a 22 kilowatt charger."),
    ("Do you have a 350 kW charger?",
     "None of our nearby stations has a 350 kilowatt charger. The fastest is Sannois, with 150 kilowatts. "
     "Franconville has two 22 kilowatt chargers. Ermont has two 50 kilowatt chargers."),
    ("Which station has the fastest charger?",
     "The fastest nearby is Sannois, with a 150 kilowatt fast charger. Franconville has two 22 kilowatt "
     "chargers. Ermont has two 50 kilowatt chargers."),
    ("How powerful is this charger?", "Franconville has two 22 kilowatt chargers."),
])
def test_power_answers_known_and_unknown_values(question, expected):
    assert route(question, STATION) == ("power", expected)


@pytest.mark.parametrize("question", [
    "Is it a CCS plug?", "Do you have CHAdeMO?", "Is there a Type 2 socket at Ermont?",
    "Can a Tesla charge there?", "What voltage is the charger?",
])
def test_unknown_specification_is_not_invented(question):
    kind, reply = route(question, STATION)
    assert kind == "spec"
    assert reply.startswith("I don't have that detail for")
    for invented in ("ccs", "chademo", "type 2", "volt", "amp", "yes", "compatible"):
        assert invented not in reply.lower(), (question, invented)


def test_unknown_station_is_not_answered_with_current_station_data():
    for question in ("What is the price at Pontoise?", "What power at Cergy?",
                     "Is there a 50 kW charger in Saint Denis?"):
        kind, reply = route(question, STATION)
        assert kind == "unknown_station", question
        # Step 5.2: ask which VOLTPOINT station; never offer the old demo trio.
        assert "Which VOLTPOINT station do you mean?" in reply and "cents" not in reply
        assert "Franconville" not in reply
    assert unknown_place("What's the price at Ermont?") is None
    assert unknown_place("What is the price at the station?") is None


def test_french_station_questions():
    kind, reply = route("Quelle puissance à Ermont ?", STATION, language="fr")
    assert kind == "power" and "kilowatts" in reply and "Ermont" in reply
    kind, reply = route("Il y a une borne de 220 kW ?", STATION, language="fr")
    assert kind == "power" and reply.startswith("Aucune de nos stations proches")
    kind, reply = route("Quel est le prix ?", STATION, language="fr")
    assert kind == "price" and "centimes" in reply
    kind, reply = route("C'est une prise CCS ?", STATION, language="fr")
    assert kind == "spec" and reply.startswith("Je n'ai pas ce détail")


def test_spoken_order_of_named_stations():
    assert stations_named(POWER_220_A) == ["franconville", "ermont"]


# --- 6. Agent wiring (source checks, no SDK import) -------------------------------------

def test_agent_routes_station_questions_before_support_journey():
    src = (Path(__file__).resolve().parents[1] / "src" / "agent.py").read_text(encoding="utf-8")
    route_at = src.index("routed = route_station_question(")
    assert route_at < src.index("support_event = (")
    assert route_at < src.index("DEMO_SUPPORT_PREFETCH")
    assert 'support_event["outcome"] not in ("unrouted", "off_topic")' in src
    assert "alternative_request=asks_alternative_station(spoken_input)" in src
