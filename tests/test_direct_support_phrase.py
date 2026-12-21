
from voltpoint_voice_agent.support_flows import SyntheticSupportJourney
from voltpoint_voice_agent.voice_closure import direct_voice_closure

def test_customer_support_request_prepares_local_handover():
    journey = SyntheticSupportJourney("en")
    journey.observe("My charging won't start at Franconville")
    journey.observe("I'm using connector two")

    result = direct_voice_closure(
        journey, "Can I speak to customer support?", language="en"
    )

    assert result is not None
    assert journey.state.requested_human
    assert journey.handover_preview()["created_remotely"] is False
    assert journey.handover_preview()["transferred_to_human"] is False
