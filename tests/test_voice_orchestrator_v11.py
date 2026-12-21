"""V1.1 offline regression tests, stdlib only; no SDK/provider/billable calls."""
from __future__ import annotations

import unittest
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voltpoint_voice_agent.voice_orchestrator_v11 import (
    VoiceCallMemoryV11, _continuation_tail,
)

STATION = {
    "outcome": "found", "data_fresh": True, "is_synthetic": True,
    "station_name": "Franconville (DEMO)", "requested_station": "Franconville",
    "assessment": "observed_partially_operational",
    "connectors": [
        {"connector_id": "DEMO-CONNECTOR-1", "status": "Available"},
        {"connector_id": "DEMO-CONNECTOR-2", "status": "Faulted"},
    ],
}

class FakeSupport:
    def __init__(self, station=None, accepts=True):
        self.state = SimpleNamespace(station=station, station_data_fresh=None)
        self.accepts = accepts
        self.calls = []

    def note_station_observation(self, evidence):
        self.calls.append(evidence)
        if not self.accepts or self.state.station != evidence.get("station_name"):
            return False
        self.state.station_data_fresh = evidence.get("data_fresh")
        return True


def assistant(text):
    return SimpleNamespace(role="assistant", text_content=text)


class TestCommands(unittest.TestCase):
    def test_variants_in_latest_call(self):
        for command in (
            "So... Okay. Continue.", "So continue.", "Okay. So continue.",
            "Oh, continue please.", "Can you continue?", "Continue from where you stopped.",
            "Alors continue.", "Oui, continuez.", "Just continue.",
        ):
            with self.subTest(command=command):
                self.assertEqual(VoiceCallMemoryV11.command(command), "resume")

    def test_never_confuse_charging_actions_or_stops_with_resume(self):
        for phrase in (
            "I want to continue charging", "Should I continue charging?",
            "Continue my charging session", "Stop talking", "Wait",
            "I'm going to another station", "Can you continue to explain the pricing?",
        ):
            with self.subTest(phrase=phrase):
                self.assertIsNone(VoiceCallMemoryV11.command(phrase))

    def test_checkin_still_works(self):
        self.assertEqual(VoiceCallMemoryV11.command("Hello?"), "checkin")


class TestReplyContinuation(unittest.TestCase):
    def setUp(self):
        self.memory = VoiceCallMemoryV11()

    def test_handle_survives_two_tts_utterances_in_one_generate_reply(self):
        self.memory.track_speech_created("speech-first", "generate_reply")
        self.assertEqual(self.memory.begin_utterance(), "speech-first")
        self.memory.record_generated("speech-first", "One moment. ")
        self.assertEqual(self.memory.begin_utterance(), "speech-first")
        self.memory.record_generated(
            "speech-first", "Connector one looks available. Connector two is faulted."
        )
        self.memory.speech_done("speech-first", True, [
            assistant("Connector one looks available."),
        ])
        tail, reason = self.memory.take_continuation()
        self.assertEqual(reason, "aligned_unspoken_tail")
        self.assertEqual(tail, "Connector two is faulted.")

    def test_actual_interrupted_words_not_repeated(self):
        generated = "Connector one looks available, while connector two is faulted. Try connector one."
        self.memory.track_speech_created("reply", "generate_reply")
        self.memory.record_generated(self.memory.begin_utterance(), generated)
        self.memory.speech_done("reply", True, [
            assistant("Connector one looks available, while connector")
        ])
        tail, reason = self.memory.take_continuation()
        self.assertEqual(reason, "aligned_unspoken_tail")
        self.assertEqual(tail, "two is faulted. Try connector one.")

    def test_direct_reply_supports_second_interruption(self):
        self.memory.record_direct_speech(
            "direct-1", "Connector two is faulted. You can try connector one."
        )
        self.memory.speech_done("direct-1", True, [assistant("Connector two is faulted.")])
        tail, reason = self.memory.take_continuation()
        self.assertEqual(tail, "You can try connector one.")
        self.assertEqual(reason, "aligned_unspoken_tail")

    def test_unheard_response_never_replays_full_answer(self):
        self.memory.track_speech_created("s", "generate_reply")
        self.memory.record_generated("s", "Connector one looks available. Connector two is faulted.")
        self.memory.speech_done("s", True, [])
        tail, reason = self.memory.take_continuation()
        self.assertEqual(reason, "alignment_unavailable")
        self.assertNotIn("connector one", tail.casefold())
        self.assertNotIn("connector two", tail.casefold())

    def test_unaligned_response_never_repeats_full_answer(self):
        self.memory.track_speech_created("s", "generate_reply")
        self.memory.record_generated("s", "Connector one looks available. Connector two is faulted.")
        self.memory.speech_done("s", True, [assistant("This text was never spoken")])
        tail, reason = self.memory.take_continuation()
        self.assertEqual(reason, "alignment_unavailable")
        self.assertNotIn("connector one", tail.casefold())

    def test_no_pending_not_station_recap(self):
        self.memory.remember_verified_station(STATION)
        tail, reason = self.memory.take_continuation()
        self.assertEqual(reason, "no_unfinished_answer")
        self.assertNotIn("connector", tail.casefold())

    def test_completed_speech_cannot_be_replayed(self):
        self.memory.track_speech_created("reply", "generate_reply")
        self.memory.record_generated("reply", "Connector two is faulted.")
        self.memory.speech_done("reply", False, [assistant("Connector two is faulted.")])
        self.assertFalse(self.memory.has_interrupted_reply)

    def test_nonresumable_checkin_does_not_overwrite_previous_pending(self):
        self.memory.track_speech_created("reply", "generate_reply")
        self.memory.record_generated("reply", "Connector one is available. Connector two is faulted.")
        self.memory.speech_done("reply", True, [assistant("Connector one is available.")])
        self.memory.record_direct_speech("checkin", "I'm here. Would you like me to continue?", resumable=False)
        self.memory.speech_done("checkin", True, [assistant("I'm here.")])
        tail, reason = self.memory.take_continuation()
        self.assertEqual(reason, "aligned_unspoken_tail")
        self.assertEqual(tail, "Connector two is faulted.")

    def test_old_completion_cannot_resurrect_after_topic_change(self):
        self.memory.track_speech_created("old", "generate_reply")
        self.memory.record_generated("old", "The old charger was unavailable. New advice follows.")
        self.memory.discard_interrupted_reply()
        self.memory.speech_done("old", True, [assistant("The old charger was unavailable.")])
        self.assertFalse(self.memory.has_interrupted_reply)

    def test_ambiguous_concurrent_model_handles_do_not_guess(self):
        self.memory.track_speech_created("one", "generate_reply")
        self.memory.track_speech_created("two", "generate_reply")
        self.assertIsNone(self.memory.begin_utterance())
        self.assertEqual(self.memory.begin_utterance("two"), "two")
        self.memory.speech_done("one", False, [])
        self.assertEqual(self.memory.begin_utterance(), "two")

    def test_say_handles_do_not_capture_model_tts(self):
        self.memory.track_speech_created("say", "say")
        self.memory.record_direct_speech("say", "One moment.", resumable=False)
        self.memory.track_speech_created("generated", "generate_reply")
        self.assertEqual(self.memory.begin_utterance(), "generated")
        self.memory.speech_done("say", True, [])
        self.assertEqual(self.memory.begin_utterance(), "generated")

    def test_no_generated_tail_beyond_full_heard_reply(self):
        self.memory.track_speech_created("s", "generate_reply")
        self.memory.record_generated("s", "Connector one is available.")
        self.memory.speech_done("s", True, [assistant("Connector one is available.")])
        tail, reason = self.memory.take_continuation()
        self.assertEqual(reason, "alignment_unavailable")
        self.assertNotIn("connector one", tail.casefold())

    def test_call_end_clears_all_tracking(self):
        self.memory.track_speech_created("s", "generate_reply")
        self.memory.observe_user("I'm Alex")
        self.memory.remember_verified_station(STATION)
        self.memory.clear()
        self.assertEqual(self.memory.public_context(), {})
        self.assertIsNone(self.memory.begin_utterance())
        self.assertIsNone(self.memory.cached_station("Franconville"))
        self.assertEqual(self.memory.take_continuation()[1], "no_unfinished_answer")


class TestSupportBridge(unittest.TestCase):
    def setUp(self):
        self.memory = VoiceCallMemoryV11()

    def test_verified_status_restores_missing_station(self):
        self.memory.remember_verified_station(STATION)
        support = FakeSupport()
        self.assertTrue(self.memory.restore_support_station(support))
        self.assertEqual(support.state.station, "Franconville (DEMO)")
        self.assertEqual(support.state.station_data_fresh, True)
        self.assertEqual(len(support.calls), 1)

    def test_verified_alias_is_canonicalized_for_support_validator(self):
        self.memory.remember_verified_station(STATION)
        support = FakeSupport("Franconville")
        self.assertTrue(self.memory.restore_support_station(support))
        self.assertEqual(support.state.station, "Franconville (DEMO)")

    def test_caller_mention_alone_never_populates_support(self):
        self.memory.remember_station_mention("Franconville")
        support = FakeSupport()
        self.assertFalse(self.memory.restore_support_station(support))
        self.assertIsNone(support.state.station)

    def test_different_station_cannot_be_overwritten(self):
        self.memory.remember_verified_station(STATION)
        support = FakeSupport("Auterive (DEMO)")
        self.assertFalse(self.memory.restore_support_station(support))
        self.assertEqual(support.state.station, "Auterive (DEMO)")

    def test_expired_evidence_does_not_populate_support(self):
        self.memory.remember_verified_station(STATION)
        self.memory._observed_monotonic -= 91
        support = FakeSupport()
        self.assertFalse(self.memory.restore_support_station(support))
        self.assertIsNone(support.state.station)

    def test_rejected_evidence_rolls_back_support_station(self):
        self.memory.remember_verified_station(STATION)
        support = FakeSupport(accepts=False)
        self.assertFalse(self.memory.restore_support_station(support))
        self.assertIsNone(support.state.station)

    def test_departure_blocks_reuse(self):
        self.memory.remember_verified_station(STATION)
        self.memory.observe_user("I'm going somewhere else.")
        support = FakeSupport()
        self.assertFalse(self.memory.restore_support_station(support))


if __name__ == "__main__":
    unittest.main()
