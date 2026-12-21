"""17 Dec 2026 pre-demo stress test: misheard names and everyday wording (58 questions, 56 pass;
the 2 left are safe: an unclear name asks "which station", a joke about fire gets safety advice)."""
import pytest

from voltpoint_voice_agent.backend import DummyVoltPointBackend
from voltpoint_voice_agent.call_reasons import classify
from voltpoint_voice_agent.transfer_rules import transfer_trigger


@pytest.fixture(scope="module")
def backend():
    return DummyVoltPointBackend()          # register only in tests (CPMS stations off)


@pytest.mark.parametrize("text", [
    "Is there a charger free at Tavernyy?",          # one letter off, mid-sentence, capitalised
    "I am at Tavernny, is a charger free?",
])
def test_a_misheard_town_still_finds_the_station(backend, text):
    assert [s.city for s in backend.match_stations(text)] and all(
        s.city == "Taverny" for s in backend.match_stations(text))


@pytest.mark.parametrize("text", [
    "Tavernyy is where I am",                       # first word: never guessed
    "Is there a charger free at tavernyy?",         # not capitalised: never guessed
    "My name is Alex",                       # a name, not a town
    "Is there a charger free at Tavrny?",           # under 7 letters: too short to guess
    "Okay. Where is it?",
])
def test_no_guess_without_a_clear_capitalised_town(backend, text):
    assert backend.match_stations(text) == []


@pytest.mark.parametrize("text, code", [
    ("wheres the Taverny station", "3.1"),
    ("how fast are the chargers at Taverny", "3.1"),
    ("what plugs do they have at Taverny", "3.1"),
    ("Is anything free at Taverny right now?", "3.3"),
    ("Can I charge now at Taverny?", "3.3"),
    ("my cable got stolen at Taverny", "6.9"),
    ("it smells like burning", "CRIT"),
])
def test_everyday_wording_gets_the_right_reason(text, code):
    assert classify(text).code == code


@pytest.mark.parametrize("text", [
    "I'm at the station, I don't know how to connect the charger", "it's my first time, what do I do",
    "do I plug in first or pay first", "the light stays green", "how do I unplug",
    "comment ça marche la borne", "Je ne sais pas comment brancher",
])
def test_how_to_questions_are_plug_sequence_so_the_model_gets_the_no_invention_rule(text):
    # KBC-9 (plug sequence) is "À préparer", not Voice-ready: the note says "do not invent steps".
    assert classify(text).code == "1.21"


@pytest.mark.parametrize("text", [
    "I need customer service", "can I speak to customer support", "I want to speak to your manager",
    "operator", "passez-moi un conseiller", "put me through to a representative",
])
def test_more_ways_to_ask_for_a_person(text):
    assert transfer_trigger(text) == "human_requested"


@pytest.mark.parametrize("text", [
    "can you connect me to a free charger", "which charger should I use", "I was charged twice",
    "thanks someone helped me already",
])
def test_still_not_a_transfer(text):
    reason = classify(text)
    assert transfer_trigger(text, reason.code if reason else None) is None
