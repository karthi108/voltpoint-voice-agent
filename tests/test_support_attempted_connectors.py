
import unittest
from voltpoint_voice_agent.support_flows import SyntheticSupportJourney

EVIDENCE = {
    "outcome": "found",
    "is_synthetic": True,
    "station_name": "Franconville (DEMO)",
    "data_fresh": True,
    "assessment": "observed_partially_operational",
    "connectors": [
        {"connector_id": "DEMO-CONNECTOR-1", "status": "Available"},
        {"connector_id": "DEMO-CONNECTOR-2", "status": "Faulted"},
    ],
}

class AttemptedConnectorTest(unittest.TestCase):

    def test_english_handover(self):
        j = SyntheticSupportJourney("en")
        j.observe("My charger isn't working at Franconville")
        j.observe("I'm using connector two")
        self.assertTrue(j.note_station_observation(EVIDENCE))

        result = j.observe(
            "I already tried connector one, but charging still won't start."
        )
        self.assertNotIn("Connector one looks available", result["message"])

        j.observe("Can I speak with someone?")
        h = j.handover_preview()

        self.assertEqual(h["connector"], "DEMO-CONNECTOR-2")
        self.assertEqual(
            h["customer_reported_attempted_connectors"],
            ["DEMO-CONNECTOR-1"],
        )
        self.assertIn(
            "tried_another_connector", h["customer_reported_checks"]
        )
        self.assertFalse(h["transferred_to_human"])

    def test_french_handover(self):
        j = SyntheticSupportJourney("fr")
        j.observe("Ma recharge ne d\u00e9marre pas \u00e0 Franconville")
        j.observe("J'utilise le connecteur deux")
        j.observe("J'ai d\u00e9j\u00e0 essay\u00e9 le connecteur un")

        self.assertEqual(j.state.connector, "DEMO-CONNECTOR-2")
        self.assertEqual(
            j.state.attempted_connectors, ("DEMO-CONNECTOR-1",)
        )

    def test_untried_connector_is_not_recorded(self):
        j = SyntheticSupportJourney("en")
        j.observe("My charger isn't working at Franconville")
        j.observe("I'm using connector two")
        j.observe("I have not tried connector one")

        self.assertEqual(j.state.connector, "DEMO-CONNECTOR-2")
        self.assertEqual(j.state.attempted_connectors, ())
