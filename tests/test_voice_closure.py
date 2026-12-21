"""Pure offline acceptance tests. No model, TTS, LiveKit or network."""
import unittest

from voltpoint_voice_agent.support_flows import SyntheticSupportJourney
from voltpoint_voice_agent.voice_closure import direct_voice_closure


class DirectVoiceClosureTest(unittest.TestCase):
    def test_english_charging_handover_without_model(self):
        j = SyntheticSupportJourney("en")
        j.observe("My charger isn't working at Franconville", language="en")
        closure = direct_voice_closure(j, "Can I speak to someone?", language="en")
        self.assertEqual((closure.topic, closure.outcome), ("charging_not_starting", "handover_prepared"))
        self.assertIn("local", closure.message.lower())
        self.assertIn("nothing was sent", closure.message.lower())
        self.assertFalse(j.handover_preview()["transferred_to_human"])
        self.assertFalse(j.handover_preview()["created_remotely"])

    def test_french_handover(self):
        j = SyntheticSupportJourney("fr")
        j.observe("Ma recharge ne démarre pas à Franconville", language="fr")
        closure = direct_voice_closure(j, "Je veux parler à un conseiller", language="fr")
        self.assertEqual(closure.outcome, "handover_prepared")
        self.assertIn("démonstration", closure.message.lower())
        self.assertFalse(j.handover_preview()["transferred_to_human"])

    def test_budget_not_required_to_compute_response(self):
        j = SyntheticSupportJourney("en")
        j.observe("I need a refund", language="en")
        closure = direct_voice_closure(j, "Yes please", language="en")
        self.assertEqual(closure.topic, "refund_request")
        self.assertEqual(closure.outcome, "handover_prepared")

    def test_safety_escalation(self):
        for language, phrase in (("en", "Smoke is coming from the charger"),
                                 ("fr", "Il y a de la fumée sur la borne")):
            with self.subTest(language=language):
                j = SyntheticSupportJourney(language)
                closure = direct_voice_closure(j, phrase, language=language)
                self.assertEqual(closure.outcome, "urgent_escalation")
                self.assertFalse(j.handover_preview()["created_remotely"])

    def test_normal_questions_are_not_touched(self):
        j = SyntheticSupportJourney("en")
        j.observe("My charger isn't working at Franconville")
        old_state = j.state
        for phrase in ("Which connector should I try?", "Hello, how are you?", "Wait, is connector one available?"):
            with self.subTest(phrase=phrase):
                self.assertIsNone(direct_voice_closure(j, phrase, language="en"))
                self.assertIs(j.state, old_state)

    def test_spoken_reply_never_contains_raw_pii(self):
        j = SyntheticSupportJourney("en")
        j.observe("Refund about my card 4111111111111111 email secret@example.com")
        closure = direct_voice_closure(j, "Speak to a human agent, 4111111111111111", language="en")
        self.assertIsNotNone(closure)
        self.assertNotIn("4111111111111111", closure.message)
        self.assertNotIn("secret@example.com", closure.message)

    def test_following_a_handover_new_topic_is_possible(self):
        j = SyntheticSupportJourney("en")
        closure = direct_voice_closure(j, "I want a human agent", language="en")
        self.assertIsNotNone(closure)
        next_turn = j.observe("Hello, how are you?", language="en")
        self.assertEqual(next_turn["outcome"], "unrouted")

    def test_unapproved_languages_fail_closed(self):
        j = SyntheticSupportJourney("en")
        with self.assertRaises(ValueError):
            direct_voice_closure(j, "I need a human agent", language="de")


if __name__ == "__main__":
    unittest.main()
