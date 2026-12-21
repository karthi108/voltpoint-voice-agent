"""V1.2 deterministic regressions. Never imports LiveKit or starts inference."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from voltpoint_voice_agent.voice_conversation_v12 import (
    VoiceCallMemoryV12, answer_demo_service_question, demo_service_intents,
    demo_station_service, normalize_station_query, station_explicitly_named_in_question,
)


class TestStationNormalization(unittest.TestCase):
    def test_long_form_from_nov10_voice_log(self):
        self.assertEqual(normalize_station_query("Franconville charging station"), "Franconville")

    def test_suffix_repeated_and_case_insensitive(self):
        self.assertEqual(normalize_station_query("  Franconville EV Charging Station.  "), "Franconville")

    def test_french_suffix(self):
        self.assertEqual(normalize_station_query("Franconville station de recharge"), "Franconville")

    def test_canonical_id_intact(self):
        self.assertEqual(normalize_station_query("DEMO-FRANCONVILLE"), "DEMO-FRANCONVILLE")

    def test_never_guess_unrelated_spoken_station(self):
        self.assertEqual(normalize_station_query("Trankoma"), "Trankoma")

    def test_ambiguous_riverside_still_ambiguous(self):
        self.assertEqual(normalize_station_query("Riverside charging station"), "Riverside")

    def test_no_empty_truncation(self):
        self.assertEqual(normalize_station_query("station"), "station")

    def test_unsafe_long_input_not_transformed(self):
        huge = "X" * 130 + " charging station"
        self.assertEqual(normalize_station_query(huge), huge)


class TestPauseCommands(unittest.TestCase):
    def test_pause_natural(self):
        for text in ("Wait", "Wait please.", "Hold on", "Just pause", "One second", "Attendez"):
            with self.subTest(text=text):
                self.assertEqual(VoiceCallMemoryV12.command(text), "pause")

    def test_explicit_stt_correction(self):
        self.assertEqual(VoiceCallMemoryV12.command("It said wait, not rebate."), "pause")
        self.assertEqual(VoiceCallMemoryV12.command("I said wait, not rebate."), "pause")
        self.assertEqual(VoiceCallMemoryV12.command("I meant wait not rate"), "pause")

    def test_rebate_is_not_assumed_to_mean_wait(self):
        self.assertIsNone(VoiceCallMemoryV12.command("I said rebate"))
        self.assertIsNone(VoiceCallMemoryV12.command("Can I get a rebate?"))

    def test_wait_new_question_is_not_pause(self):
        self.assertIsNone(VoiceCallMemoryV12.command("Wait, what's the price per kWh?"))

    def test_stop_priority_not_clobbered(self):
        self.assertIsNone(VoiceCallMemoryV12.command("Stop talking"))

    def test_resume_variants_preserved(self):
        for text in ("So... okay, continue", "So continue", "Continue", "Go on"):
            with self.subTest(text=text):
                self.assertEqual(VoiceCallMemoryV12.command(text), "resume")

    def test_mark_pause_does_not_discard_text(self):
        memory = VoiceCallMemoryV12()
        memory.track_speech_created("speech1", "generate_reply")
        self.assertEqual(memory.begin_utterance("speech1"), "speech1")
        memory.record_generated("speech1", "Connector one is available and connector two is faulted.")
        memory.mark_pause()
        self.assertTrue(memory.user_paused)
        memory.speech_done("speech1", True, (
            SimpleNamespace(role="assistant", text_content="Connector one is available"),
        ))
        spoken, reason = memory.take_continuation()
        self.assertFalse(memory.user_paused)
        self.assertEqual(reason, "aligned_unspoken_tail")
        self.assertTrue(spoken.startswith("and connector two"), spoken)

    def test_pause_then_backchannel_should_not_discard(self):
        memory = VoiceCallMemoryV12()
        memory.mark_pause()
        self.assertTrue(memory.user_paused)
        self.assertFalse(memory.has_interrupted_reply)
        self.assertTrue(memory.user_paused)

    def test_new_real_question_discards_pause(self):
        memory = VoiceCallMemoryV12()
        memory.mark_pause()
        memory.discard_interrupted_reply()
        self.assertFalse(memory.user_paused)

    def test_no_persistence_between_calls(self):
        first = VoiceCallMemoryV12()
        first.mark_pause()
        first.remember_station_mention("Franconville charging station")
        second = VoiceCallMemoryV12()
        self.assertFalse(second.user_paused)
        self.assertIsNone(second.stated_station)
        first.clear()
        self.assertFalse(first.user_paused)
        self.assertIsNone(first.stated_station)

    def test_verified_identity_survives_status_cache_expiry(self):
        memory = VoiceCallMemoryV12()
        evidence = {
            "outcome": "found", "is_synthetic": True, "data_fresh": True,
            "station_name": "Franconville (DEMO)", "requested_station": "Franconville",
            "connectors": [{"connector_id": "DEMO-CONNECTOR-1", "status": "Available"}],
        }
        self.assertTrue(memory.remember_verified_station(evidence))
        self.assertTrue(memory.matches_verified_station("Franconville charging station"))
        self.assertFalse(memory.matches_verified_station("Ready Town"))
        memory.station_change_pending = True
        self.assertFalse(memory.matches_verified_station("Franconville"))

    def test_direct_say_does_not_claim_model_reply(self):
        m = VoiceCallMemoryV12()
        self.assertFalse(m.model_reply_inflight)
        m.record_direct_speech("direct", "Okay", resumable=False)
        self.assertFalse(m.model_reply_inflight)


class TestDemoPricingAndTransport(unittest.TestCase):
    def test_pricing_detected(self):
        self.assertEqual(demo_service_intents("What's the charging price?"), ("pricing",))

    def test_nearby_transport_detected(self):
        self.assertEqual(demo_service_intents("Is there a metro nearby?"), ("nearby_transport",))

    def test_combined_questions(self):
        self.assertEqual(demo_service_intents("How much per kWh, and what's the nearest metro?"),
                         ("pricing", "nearby_transport"))

    def test_station_status_question_not_intercepted(self):
        self.assertEqual(demo_service_intents("Which connector should I use?"), ())

    def test_price_response_clearly_fake(self):
        answer = answer_demo_service_question("What's the price?", "Franconville (DEMO)")
        self.assertIn("0.55", answer)
        self.assertIn("Fictional", answer)
        self.assertIn("not a real VOLTPOINT price", answer)

    def test_simple_kwh_estimate(self):
        answer = answer_demo_service_question("What's the price for 20 kWh?", "Franconville (DEMO)")
        self.assertIn("11.00 euros", answer)
        self.assertIn("before any other fees", answer)

    def test_unknown_parking_session_fees_preserved(self):
        result = demo_station_service("Franconville", "pricing")
        self.assertIsNone(result["parking_fee"])
        self.assertIsNone(result["session_fee"])

    def test_franconville_metro_not_fabricated(self):
        answer = answer_demo_service_question("Nearest metro or bus?", "Franconville (DEMO)")
        self.assertIn("don't have verified geographic data", answer)
        self.assertNotIn("Demo Metro Stop", answer)

    def test_fictional_transit_fixture_for_ready_town(self):
        answer = answer_demo_service_question("Any metro nearby?", "Ready Town (DEMO)")
        self.assertIn("Demo Metro Stop", answer)
        self.assertIn("fictional", answer)
        self.assertIn("isn't a real transit stop", answer)

    def test_no_verified_station_does_not_guess(self):
        answer = answer_demo_service_question("Price and nearby metro?", None)
        self.assertEqual(answer, "Which demo station do you mean?")

    def test_unknown_station_not_claimed_real(self):
        result = demo_station_service("Unknown Town (DEMO)", "pricing")
        self.assertEqual(result["outcome"], "not_available")
        self.assertFalse(result["is_verified_live"])
        self.assertIsNone(result["sample_price_eur_per_kwh"])

    def test_french_synthetic_label(self):
        answer = answer_demo_service_question("Quel est le prix ?", "Franconville", language="fr")
        self.assertIn("fictif", answer)
        self.assertIn("Ce n'est pas le tarif réel", answer)

    def test_named_station_for_direct_price_question(self):
        self.assertEqual(
            station_explicitly_named_in_question("What's the price at Franconville charging station?"),
            "Franconville",
        )

    def test_unknown_pronunciation_not_guessed(self):
        self.assertIsNone(station_explicitly_named_in_question("Price at Trankoma?"))

    def test_two_named_stations_ambiguous(self):
        self.assertIsNone(station_explicitly_named_in_question("Price at Franconville or Ready Town?"))

    def test_negative_named_station_not_selected(self):
        self.assertIsNone(station_explicitly_named_in_question("Not Franconville, price at another station"))

    def test_no_provider_or_sdk_dependencies(self):
        # Check in a clean interpreter: other test files load livekit into the shared process.
        import os, subprocess, sys
        from pathlib import Path
        src = str(Path(__file__).resolve().parents[1] / "src")
        out = subprocess.run(
            [sys.executable, "-c", "import sys, voltpoint_voice_agent.voice_conversation_v12; "
             "print('livekit.agents' in sys.modules)"],
            capture_output=True, text=True, timeout=60, env={**os.environ, "PYTHONPATH": src},
        )
        self.assertEqual(out.stdout.strip(), "False", out.stderr)


if __name__ == "__main__":
    unittest.main()
