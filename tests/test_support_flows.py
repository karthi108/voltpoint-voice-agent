"""No-network contract tests for the synthetic L0/L1 journey layer."""
import json
import unittest
from datetime import datetime, timedelta, timezone

from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.conversation import ConversationController
from voltpoint_voice_agent.adapters.mock_knowledge import demo_knowledge
from voltpoint_voice_agent.services.knowledge import KnowledgeService
from voltpoint_voice_agent.services.station_status import StationStatusService
from voltpoint_voice_agent.support_flows import (
    TOPICS, SyntheticSupportJourney, detect_topic,
)


class SyntheticSupportFlowTest(unittest.TestCase):
    def test_all_nine_topics_are_routable_in_english(self):
        examples = {
            "How do I start charging?": "start_charging",
            "What is the bank hold for payment?": "payment_preauthorisation",
            "I forgot my app password": "app_login",
            "What is the subscription price?": "pricing_subscription",
            "I need a refund": "refund_request",
            "My charging won't start": "charging_not_starting",
            "Which connector is working?": "alternative_connector",
            "I want to report a charger issue": "report_charger_issue",
            "I want to talk to an agent": "human_support",
        }
        self.assertEqual(set(examples.values()), set(TOPICS))
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(detect_topic(text), expected)

    def test_nine_topics_have_french_routes(self):
        examples = {
            "Comment démarrer une recharge ?": "start_charging",
            "Comment fonctionne l'empreinte bancaire ?": "payment_preauthorisation",
            "J'ai oublié mon mot de passe": "app_login",
            "Quels sont les tarifs ?": "pricing_subscription",
            "Je veux un remboursement": "refund_request",
            "Ma recharge ne démarre pas": "charging_not_starting",
            "Quel connecteur est disponible ?": "alternative_connector",
            "Je veux signaler une panne": "report_charger_issue",
            "Je veux parler à un conseiller": "human_support",
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(detect_topic(text), expected)

    def test_unrouted_is_not_guessed_from_unrelated_text(self):
        for text in ("hello", "just testing", "stop please", "I saw an app advertisement", "unknown model"):
            with self.subTest(text=text):
                self.assertIsNone(detect_topic(text))

    def test_station_required_for_failures(self):
        journey = SyntheticSupportJourney("en")
        result = journey.observe("I cannot start charging")
        self.assertEqual(result["outcome"], "needs_station")
        self.assertIsNone(result["station"])
        self.assertTrue(result["synthetic"])
        self.assertTrue(result["no_real_action"])
        result = journey.observe("Franconville")
        self.assertEqual(result["outcome"], "needs_connector")
        self.assertEqual(result["station"], "Franconville (DEMO)")
        self.assertTrue(result["station_lookup_recommended"])

    def test_station_context_survives_connector_followup(self):
        journey = SyntheticSupportJourney("en")
        first = journey.observe("My charging won't start at Franconville")
        self.assertEqual(first["topic"], "charging_not_starting")
        second = journey.observe("Which connector is working?")
        self.assertEqual(second["topic"], "charging_not_starting")
        self.assertTrue(second["station_lookup_recommended"])
        self.assertIn("connector", second["message"].lower())
        third = journey.observe("I need a human agent")
        self.assertEqual(third["outcome"], "handover_prepared")
        self.assertEqual(third["handover_preview"]["topic"], "charging_not_starting")
        self.assertFalse(third["handover_preview"]["transferred_to_human"])

    def test_french_journey_and_language_switch(self):
        journey = SyntheticSupportJourney("en")
        journey.observe("Ma recharge ne démarre pas à Franconville", language="fr")
        second = journey.observe("Quel connecteur fonctionne ?", language="fr")
        self.assertEqual(second["reply_language"], "fr")
        self.assertIn("connecteurs", second["message"])
        third = journey.observe("Je veux parler à un conseiller", language="fr")
        self.assertEqual(third["outcome"], "handover_prepared")
        self.assertEqual(third["handover_preview"]["station"], "Franconville (DEMO)")

    def test_refund_affirmative_handover_after_offer_only(self):
        journey = SyntheticSupportJourney("en")
        self.assertEqual(journey.observe("yes please")["outcome"], "unrouted")
        self.assertEqual(journey.observe("I need a refund")["topic"], "refund_request")
        preview = journey.observe("Yes please")["handover_preview"]
        self.assertEqual(preview["topic"], "refund_request")
        self.assertFalse(preview["created_remotely"])
        self.assertEqual(preview["next_step"], "human_review_required")

    def test_unrelated_new_topic_does_not_leak_station(self):
        journey = SyntheticSupportJourney("en")
        journey.observe("My charging won't start at Franconville")
        result = journey.observe("I want a refund")
        self.assertEqual(result["topic"], "refund_request")
        self.assertIsNone(result["station"])
        self.assertIsNone(journey.handover_preview()["station"])

    def test_only_known_synthetic_station_is_recorded(self):
        journey = SyntheticSupportJourney("en")
        result = journey.observe("My charging won't start at a private address 36 Somewhere Street")
        self.assertEqual(result["outcome"], "needs_station")
        self.assertIsNone(result["station"])
        self.assertNotIn("Somewhere", json.dumps(journey.handover_preview()))

    def test_guided_troubleshooting_collects_only_structured_fields(self):
        journey = SyntheticSupportJourney("en")
        first = journey.observe("My charging won't start at Franconville")
        self.assertEqual(first["outcome"], "needs_connector")
        second = journey.observe("DEMO-CONNECTOR-2")
        self.assertEqual(second["outcome"], "needs_issue_detail")
        self.assertEqual(journey.handover_preview()["connector"], "DEMO-CONNECTOR-2")
        third = journey.observe("I already tried another connector")
        self.assertEqual(third["outcome"], "scenario_guidance")
        final = journey.observe("I need a human agent")["handover_preview"]
        self.assertEqual(final["reported_symptom"], "charging_did_not_start")
        self.assertEqual(final["customer_reported_checks"], ["tried_another_connector"])
        self.assertEqual(final["connector"], "DEMO-CONNECTOR-2")
        self.assertNotIn("connector_label_if_known", final["missing_information"])
        self.assertFalse(final["transferred_to_human"])

    def test_login_flow_asks_for_issue_without_credentials(self):
        journey = SyntheticSupportJourney("en")
        first = journey.observe("I have a login problem")
        self.assertEqual(first["outcome"], "needs_issue_detail")
        self.assertIn("Never share a password", first["message"])
        second = journey.observe("I have a verification code problem")
        self.assertEqual(second["outcome"], "scenario_guidance")
        preview = journey.handover_preview()
        self.assertEqual(preview["reported_symptom"], "verification_code_issue")
        self.assertNotIn("specific_symptom", preview["missing_information"])

    def test_handover_drops_sensitive_caller_data(self):
        journey = SyntheticSupportJourney("en")
        journey.observe("Refund for my card 4111111111111111 email private@example.com")
        preview = journey.observe("speak to an agent")["handover_preview"]
        data = json.dumps(preview)
        self.assertNotIn("4111111111111111", data)
        self.assertNotIn("private@example.com", data)
        self.assertFalse(preview["personal_details_collected"])
        self.assertNotIn("customer_name", preview)
        self.assertNotIn("card_number", preview)

    def test_safety_is_escalated_without_creating_real_incident(self):
        journey = SyntheticSupportJourney("en")
        result = journey.observe("Smoke is coming from the charger")
        self.assertEqual(result["outcome"], "urgent_escalation")
        self.assertIn("emergency", result["message"])
        preview = result["handover_preview"]
        self.assertEqual(preview["urgency"], "urgent_safety")
        self.assertFalse(preview["created_remotely"])
        self.assertFalse(preview["transferred_to_human"])

    def test_station_observation_requires_trusted_synthetic_matching_evidence(self):
        journey = SyntheticSupportJourney("en")
        journey.observe("The charger won't start at Franconville")
        good = {
            "is_synthetic": True,
            "outcome": "found", "station_name": "Franconville (DEMO)",
            "data_fresh": True, "assessment": "observed_partially_operational",
            "connectors": [
                {"connector_id": "DEMO-CONNECTOR-1", "status": "Available"},
                {"connector_id": "DEMO-CONNECTOR-2", "status": "Faulted"},
            ],
        }
        for change in (
            {"is_synthetic": False},
            {"station_name": "Down Town (DEMO)"},
            {"connectors": [{"connector_id": "EVIL-1", "status": "Available"}]},
            {"connectors": [{"connector_id": "DEMO-CONNECTOR-1", "status": "UnknownStatus"}]},
            {"connectors": [good["connectors"][0], good["connectors"][0]]},
        ):
            with self.subTest(change=change):
                self.assertFalse(journey.note_station_observation({**good, **change}))
        self.assertTrue(journey.note_station_observation(good))
        preview = journey.handover_preview()
        self.assertTrue(preview["station_data_fresh"])
        self.assertEqual(preview["station_assessment"], "observed_partially_operational")
        self.assertEqual(preview["synthetic_connectors"][1]["observed_state"], "Faulted")

    def test_stale_station_data_never_claims_available_connector(self):
        journey = SyntheticSupportJourney("fr")
        journey.observe("Ma recharge ne démarre pas à Stale Town")
        evidence = {
            "is_synthetic": True, "outcome": "found", "station_name": "Stale Town (DEMO)",
            "data_fresh": False, "assessment": "insufficient_data",
            "connectors": [{"connector_id": "DEMO-CONNECTOR-7", "status": "Available"}],
        }
        self.assertTrue(journey.note_station_observation(evidence))
        preview = journey.handover_preview()
        self.assertFalse(preview["station_data_fresh"])
        self.assertEqual(preview["synthetic_connectors"], [])

    def test_trusted_station_dispatch_only_and_blocked_real_actions(self):
        with KnowledgeService(demo_knowledge()) as knowledge:
            fake_clock = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
            controller = ConversationController(
                knowledge, StationStatusService(demo_stations(fake_clock), clock=lambda: fake_clock),
                "en", knowledge_mode="demo",
            )
            journey = SyntheticSupportJourney("en")
            journey.observe("My charging won't start at Franconville")
            evidence = controller.dispatch("get_station_status", {"station_name": "Franconville"})
            self.assertTrue(journey.note_station_observation(evidence))
            self.assertEqual(evidence["outcome"], "found")
            self.assertEqual(evidence["connectors"][0]["status"], "Available")
            self.assertEqual(controller.dispatch("reset_charger", {})["outcome"], "blocked")
            self.assertEqual(controller.dispatch("approve_refund", {})["outcome"], "blocked")
            self.assertEqual(controller.dispatch("create_ticket", {})["outcome"], "blocked")
            handover = journey.observe("I need a human agent")["handover_preview"]
            self.assertFalse(handover["created_remotely"])
            self.assertEqual(len(handover["synthetic_connectors"]), 2)

    def test_wrong_connector_and_multiple_station_mentions_are_not_accepted(self):
        journey = SyntheticSupportJourney("en")
        journey.observe("Charging won't start at Franconville")
        journey.observe("I'm on DEMO-CONNECTOR-10")
        self.assertIsNone(journey.handover_preview()["connector"])
        journey.observe("It's DEMO-CONNECTOR-2")
        self.assertEqual(journey.handover_preview()["connector"], "DEMO-CONNECTOR-2")
        journey.observe("Franconville or Ready Town")
        # Conflicting mentions cannot silently change the trusted station.
        self.assertEqual(journey.handover_preview()["station"], "Franconville (DEMO)")

    def test_input_length_and_language_are_bounded(self):
        journey = SyntheticSupportJourney()
        for value in ("", "x" * 2001, None):
            with self.subTest(value=str(value)[:25]), self.assertRaises(ValueError):
                journey.observe(value)
        with self.assertRaises(ValueError):
            journey.observe("test", language="de")
        with self.assertRaises(ValueError):
            SyntheticSupportJourney("de")


if __name__ == "__main__":
    unittest.main()
