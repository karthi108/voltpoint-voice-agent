"""Offline quality checks: no model, speech or cloud provider calls."""
import unittest

from voltpoint_voice_agent.voice_style import audit_voice_reply, voice_style_instructions
from voltpoint_voice_agent.support_flows import SyntheticSupportJourney
from voltpoint_voice_agent.voice_turn_rules import classify_voice_turn


class VoiceV05StyleTests(unittest.TestCase):
    def test_bilingual_spoken_rules_keep_safety(self):
        for lang in ("en", "fr"):
            with self.subTest(language=lang):
                prompt = voice_style_instructions(lang)
                self.assertIn("8–25 spoken words", prompt)
                self.assertIn("No payment-card", prompt)
                self.assertIn("never claim a transfer", prompt)
                self.assertIn("never invent a status", prompt)
                self.assertIn("never say demo, fictional", prompt)
                self.assertIn("Never speak Markdown", prompt)
        with self.assertRaises(ValueError):
            voice_style_instructions("de")

    def test_voice_quality_audit_good_short_reply(self):
        report = audit_voice_reply("In this demo, connector two shows a fault. Which one are you using?")
        self.assertEqual(report["issues"], [])

    def test_voice_quality_audit_catches_long_reply_and_speech_markup(self):
        report = audit_voice_reply("**Station**: " + "available " * 36 + "Are you there? Did you hear me?")
        self.assertIn("long_spoken_reply", report["issues"])
        self.assertIn("multiple_questions", report["issues"])
        self.assertIn("spoken_markup_or_reference", report["issues"])
        self.assertNotIn("text", report)

    def test_voice_quality_audit_catches_raw_source_reference(self):
        for text in ('Please visit https://example.invalid', '{"private": 123}', 'DEMO-KB-001'):
            with self.subTest(text=text):
                self.assertIn("spoken_markup_or_reference", audit_voice_reply(text)["issues"])

    def test_incomplete_openers_are_skipped_without_model_request(self):
        for fragment in ("My", "I", "Je", "Ma"):
            with self.subTest(fragment=fragment):
                self.assertEqual(classify_voice_turn(fragment), "filler")
        self.assertEqual(classify_voice_turn("My charger isn't working"), "normal")
        self.assertEqual(classify_voice_turn("How do I stop charging?"), "normal")

    def test_synthetic_charging_guidance_is_short_and_grounded(self):
        for language, question in (("en", "My charging won't start at Franconville"),
                                   ("fr", "Ma recharge ne démarre pas à Franconville")):
            with self.subTest(language=language):
                journey = SyntheticSupportJourney(language)
                event = journey.observe(question)
                self.assertEqual(event["outcome"], "needs_connector")
                self.assertLessEqual(len(event["message"].split()), 24)
                self.assertLessEqual(event["message"].count("?"), 1)

    def test_handover_is_still_local_only(self):
        journey = SyntheticSupportJourney("en")
        journey.observe("My charging won't start at Franconville")
        final = journey.observe("I need a human agent")
        self.assertEqual(final["outcome"], "handover_prepared")
        self.assertFalse(final["handover_preview"]["transferred_to_human"])
        self.assertFalse(final["handover_preview"]["created_remotely"])
        self.assertLessEqual(len(final["message"].split()), 20)


if __name__ == "__main__":
    unittest.main()
