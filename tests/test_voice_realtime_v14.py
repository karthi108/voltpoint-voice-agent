"""Pure stdlib tests; never import LiveKit SDK, network APIs or credentials."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from voltpoint_voice_agent.voice_realtime_v14 import (
    VoiceCallMemoryV14, fast_control_command, noise_plan, room_audio_input,
)


class EarlyCommandTests(unittest.TestCase):
    def test_exact_wait(self):
        self.assertEqual(fast_control_command("Wait."), "pause")
        self.assertEqual(fast_control_command("Hold on."), "pause")
        self.assertEqual(fast_control_command("I said wait, not rebate."), "pause")

    def test_stop(self):
        self.assertEqual(fast_control_command("Stop talking."), "stop")

    def test_no_embedded_wait_or_background_guess(self):
        for item in ("Wait, what was the price?", "I waited here for an hour.",
                     "Someone behind me said wait.", "Rebate", "Right.",
                     "", None, 123, "Please continue charging my car"):
            self.assertIsNone(fast_control_command(item), repr(item))

    def test_no_long_utterance_stops(self):
        self.assertIsNone(fast_control_command("Wait. " + "x" * 100))


class NoisePlanTests(unittest.TestCase):
    def test_off_requires_nothing(self):
        self.assertEqual(noise_plan({}, voice_demo=True), ("off", None))

    def test_unknown_rejected(self):
        with self.assertRaises(ValueError):
            noise_plan({"VOLTPOINT_VOICE_NOISE_MODE": "anything"})

    def test_paid_mode_requires_cost_consent(self):
        with self.assertRaises(PermissionError):
            noise_plan({"VOLTPOINT_VOICE_NOISE_MODE": "bvc",
                        "VOLTPOINT_VOICE_NOISE_INPUT_ROUTE": "room"})

    def test_console_route_is_rejected(self):
        with self.assertRaises(PermissionError):
            noise_plan({"VOLTPOINT_VOICE_NOISE_MODE": "bvc",
                        "VOLTPOINT_VOICE_NOISE_COST_APPROVED": "YES"})

    def test_non_demo_voice_rejected(self):
        with self.assertRaises(PermissionError):
            noise_plan({"VOLTPOINT_VOICE_NOISE_MODE": "bvc",
                        "VOLTPOINT_VOICE_NOISE_COST_APPROVED": "YES",
                        "VOLTPOINT_VOICE_NOISE_INPUT_ROUTE": "room"}, voice_demo=False)

    def test_room_bvc_optin(self):
        env = {"VOLTPOINT_VOICE_NOISE_MODE": "bvc",
               "VOLTPOINT_VOICE_NOISE_COST_APPROVED": "YES",
               "VOLTPOINT_VOICE_NOISE_INPUT_ROUTE": "room"}
        self.assertEqual(noise_plan(env), ("bvc", "BVC"))

    def test_room_telephony_optin(self):
        env = {"VOLTPOINT_VOICE_NOISE_MODE": "bvc_telephony",
               "VOLTPOINT_VOICE_NOISE_COST_APPROVED": "YES",
               "VOLTPOINT_VOICE_NOISE_INPUT_ROUTE": "room"}
        self.assertEqual(noise_plan(env), ("bvc_telephony", "BVCTelephony"))

    def test_off_does_not_import_or_build_processor(self):
        import_attempt = Mock(side_effect=AssertionError("must not import"))
        value, status = room_audio_input(object(), voice_demo=True, env={}, importer=import_attempt)
        self.assertIs(value, True)
        self.assertEqual(status, "off")
        import_attempt.assert_not_called()

    def test_bvc_applied_in_real_room_optin(self):
        processor = object()
        plugin = types.SimpleNamespace(BVC=Mock(return_value=processor))
        room = types.SimpleNamespace(AudioInputOptions=lambda **kw: kw)
        env = {"VOLTPOINT_VOICE_NOISE_MODE": "bvc", "VOLTPOINT_VOICE_NOISE_COST_APPROVED": "YES",
               "VOLTPOINT_VOICE_NOISE_INPUT_ROUTE": "room"}
        value, status = room_audio_input(room, voice_demo=True, env=env,
                                         importer=lambda name: plugin)
        self.assertIs(value["noise_cancellation"], processor)
        self.assertEqual(status, "bvc")
        plugin.BVC.assert_called_once_with()

    def test_missing_plugin_fails_closed(self):
        env = {"VOLTPOINT_VOICE_NOISE_MODE": "bvc", "VOLTPOINT_VOICE_NOISE_COST_APPROVED": "YES",
               "VOLTPOINT_VOICE_NOISE_INPUT_ROUTE": "room"}
        with self.assertRaises(RuntimeError):
            room_audio_input(object(), voice_demo=True, env=env, importer=lambda n: (_ for _ in ()).throw(ImportError()))


class ContextualResumeTests(unittest.TestCase):
    def test_variations(self):
        for text in ("Okay. Go ahead. Continue.", "Go ahead and continue.",
                     "Continue with what you were saying.", "So, continue."):
            self.assertEqual(VoiceCallMemoryV14.command(text), "resume", text)

    def test_no_accidental_resume(self):
        for text in ("Continue charging my car", "Continue with the payment procedure",
                     "I want to continue the charging session"):
            self.assertNotEqual(VoiceCallMemoryV14.command(text), "resume", text)

    def test_topics_survive_acknowledgments(self):
        m = VoiceCallMemoryV14("en")
        m.observe_user("Which connector should I use, and what is the price?")
        self.assertIn("connector", m.last_topics)
        self.assertIn("pricing", m.last_topics)
        m.observe_user("Right.")
        m.observe_user("Wait.")
        self.assertIn("connector", m.last_topics)

    def test_no_pending_reply_falls_back_to_next_step(self):
        m = VoiceCallMemoryV14("en")
        m.observe_user("What is the price at Franconville?")
        message, reason = m.continue_or_advance()
        # A named-but-unverified station must not authorize a tariff calculation.
        self.assertEqual(reason, "no_unfinished_answer")
        self.assertIn("don't have an unfinished answer", message)

    def test_grounded_connector_next_step_without_repetition(self):
        m = VoiceCallMemoryV14("en")
        evidence = {
            "outcome": "found", "is_synthetic": True, "data_fresh": True,
            "station_name": "Franconville (DEMO)", "requested_station": "Franconville",
            "connectors": [
                {"connector_id": "DEMO-CONNECTOR-1", "status": "Available"},
                {"connector_id": "DEMO-CONNECTOR-2", "status": "Faulted"},
            ],
        }
        self.assertTrue(m.remember_verified_station(evidence))
        m.observe_user("Which charging point should I use?")
        message, reason = m.continue_or_advance()
        self.assertEqual(reason, "grounded_topic_next_step")
        self.assertIn("try connector 1", message)
        self.assertIn("plugged in", message)
        self.assertNotIn("connector two is faulted", message)

    def test_stale_status_cannot_recommend_connector(self):
        m = VoiceCallMemoryV14("en")
        evidence = {
            "outcome": "found", "is_synthetic": True, "data_fresh": True,
            "station_name": "Franconville (DEMO)", "requested_station": "Franconville",
            "connectors": [{"connector_id": "DEMO-CONNECTOR-1", "status": "Available"}],
        }
        m.remember_verified_station(evidence)
        m._observed_monotonic -= 91
        m.observe_user("Which connector should I use?")
        message, reason = m.continue_or_advance()
        self.assertEqual(reason, "grounded_topic_needs_refresh")
        self.assertNotIn("try connector 1", message)

    def test_unaligned_resume_keeps_next_step_not_generated_recap(self):
        from types import SimpleNamespace
        m = VoiceCallMemoryV14("en")
        evidence = {
            "outcome": "found", "is_synthetic": True, "data_fresh": True,
            "station_name": "Franconville (DEMO)", "requested_station": "Franconville",
            "connectors": [{"connector_id": "DEMO-CONNECTOR-1", "status": "Available"}],
        }
        m.remember_verified_station(evidence)
        m.observe_user("Which connector should I use?")
        m.track_speech_created("s14", "generate_reply")
        m.record_generated("s14", "The long original explanation starts with this full sentence and more details.")
        m.speech_done("s14", True, [SimpleNamespace(role="assistant", text_content="Unrelated heard phrase")])
        message, reason = m.continue_or_advance()
        self.assertEqual(reason, "grounded_topic_next_step")
        self.assertNotIn("long original explanation", message)

    def test_caller_name_memory_keeps_topic(self):
        m = VoiceCallMemoryV14("en")
        m.observe_user("Which connector should I use?")
        m.observe_user("It's Alex, not Patrick.")
        self.assertIn("connector", m.last_topics)
        self.assertEqual(m.corrected_name_this_turn, "Alex")

    def test_clear_resets_topic(self):
        m = VoiceCallMemoryV14("en")
        m.observe_user("Which connector should I use?")
        m.clear()
        self.assertEqual(m.last_topics, ())


if __name__ == "__main__":
    unittest.main()
