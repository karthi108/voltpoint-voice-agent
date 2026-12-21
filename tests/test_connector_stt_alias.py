
from voltpoint_voice_agent.support_flows import SyntheticSupportJourney

def journey():
    j = SyntheticSupportJourney("en")
    j.observe("My charging won't start at Franconville")
    return j

def test_misheard_connector_two():
    j = journey()
    j.observe("I'm using Connecto two.")
    assert j.state.connector == "DEMO-CONNECTOR-2"

def test_attempt_preserves_original():
    j = journey()
    j.observe("I'm using Connecto two.")
    j.observe("I already tried Connecto one, but it still isn't working.")
    assert j.state.connector == "DEMO-CONNECTOR-2"
    assert j.state.attempted_connectors == ("DEMO-CONNECTOR-1",)
    assert "tried_another_connector" in j.state.checks_reported

def test_question_does_not_change_original():
    j = journey()
    j.observe("I'm using Connecto two.")
    j.observe("Is Connecto one working?")
    assert j.state.connector == "DEMO-CONNECTOR-2"

def test_connector_too_is_connector_two():
    # V1.5.6 (3 Dec 2026 call): refusing "too" made the agent ask for the connector 4 times.
    j = journey()
    j.observe("I'm using Connecto too.")
    assert j.state.connector == "DEMO-CONNECTOR-2"


def test_number_the_station_does_not_have_is_not_guessed():
    j = journey()
    j.observe("I'm using connector nine.")
    assert j.state.connector is None
