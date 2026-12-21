"""Offline stdlib-only tests, no LiveKit or credentials needed."""
import unittest
from types import SimpleNamespace

import importlib.util
from pathlib import Path
import sys

# Isolate this test from the package's __init__.py and all provider imports.
helper_file = Path(__file__).resolve().parents[1] / "src" / "voltpoint_voice_agent" / "voice_call_memory.py"
spec = importlib.util.spec_from_file_location("voice_call_memory_v05_offline", helper_file)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
VoiceCallMemory = module.VoiceCallMemory


STATION = {
    "outcome": "found", "is_synthetic": True, "data_fresh": True,
    "station_name": "Franconville (DEMO)",
    "connectors": [
        {"connector_id": "DEMO-CONNECTOR-1", "status": "Available"},
        {"connector_id": "DEMO-CONNECTOR-2", "status": "Faulted"},
    ],
}


class TestVoiceCallMemory(unittest.TestCase):
    def test_introductions_without_guessing_locations_as_names(self):
        memory = VoiceCallMemory()
        memory.observe_user("Hi, this is Alex, I'm standing in front of Franconville.")
        self.assertEqual(memory.caller_name, "Alex")
        memory2 = VoiceCallMemory()
        memory2.observe_user("I'm standing in front of Franconville station.")
        self.assertIsNone(memory2.caller_name)
        memory2.observe_user("I'm Alex.")
        self.assertEqual(memory2.caller_name, "Alex")

    def test_in_call_facts_are_synthetic_and_verified(self):
        memory = VoiceCallMemory()
        memory.observe_user("My name is Alex")
        memory.remember_topic("charging_not_starting")
        fake = dict(STATION, is_synthetic=False)
        self.assertFalse(memory.remember_verified_station(fake))
        self.assertNotIn("verified_fictional_station", memory.public_context())
        self.assertTrue(memory.remember_verified_station(STATION))
        self.assertEqual(memory.public_context()["caller_introduced_first_name"], "Alex")
        self.assertEqual(len(memory.public_context()["verified_fictional_connectors"]), 2)

    def test_resume_from_estimated_spoken_prefix(self):
        memory = VoiceCallMemory()
        generated = "In this fictional demo, connector one is available, while connector two is faulted."
        heard = "In this fictional demo, connector one is available"
        memory.speech_created("speech_1")
        key = memory.begin_utterance()
        self.assertEqual(key, "speech_1")
        memory.record_generated(key, generated)
        memory.speech_done("speech_1", True, [SimpleNamespace(role="assistant", text_content=heard)])
        self.assertTrue(memory.has_interrupted_reply)
        self.assertIn("connector two is faulted", memory.take_continuation()[0])
        self.assertFalse(memory.has_interrupted_reply)

    def test_unknown_spoken_prefix_uses_verified_recap(self):
        memory = VoiceCallMemory()
        memory.remember_verified_station(STATION)
        memory.speech_created("s")
        memory.record_generated(memory.begin_utterance(), "A completely different text which never aligned with playback")
        memory.speech_done("s", True, [SimpleNamespace(role="assistant", text_content="Hello unrelated words")])
        recap, reason = memory.take_continuation()
        self.assertEqual(reason, "safe_recap")
        self.assertIn("connector 2 is faulted", recap)
        self.assertIn("fictional", recap)

    def test_dont_replay_text_when_not_interrupted(self):
        memory = VoiceCallMemory()
        memory.speech_created("s")
        memory.record_generated(memory.begin_utterance(), "Hello. All done.")
        memory.speech_done("s", False, [])
        self.assertFalse(memory.has_interrupted_reply)

    def test_checkin_preserves_pending_and_skip_tool(self):
        memory = VoiceCallMemory()
        memory.speech_created("s")
        memory.record_generated(memory.begin_utterance(), "One long response about the connectors")
        memory.speech_done("s", True, [])
        self.assertEqual(memory.command("Hello?"), "checkin")
        self.assertTrue(memory.has_interrupted_reply)
        self.assertEqual(memory.command("Okay. Now continue."), "resume")
        self.assertEqual(memory.command("I want to continue charging"), None)

    def test_stop_is_separate_from_continue(self):
        memory = VoiceCallMemory()
        self.assertIsNone(memory.command("Stop charging now"))
        self.assertEqual(memory.command("Now continue. You were saying already before."), "resume")

    def test_exact_station_cache_and_copy_isolation(self):
        memory = VoiceCallMemory()
        memory.remember_verified_station(dict(STATION, requested_station="Franconville station"))
        cached = memory.cached_station("Franconville (DEMO)")
        self.assertIsNotNone(cached)
        self.assertIsNotNone(memory.cached_station("Franconville station"))
        self.assertIsNone(memory.cached_station("Another station"))
        cached["connectors"][0]["status"] = "Faulted"
        self.assertEqual(memory.cached_station("Franconville station")["connectors"][0]["status"], "Available")
        self.assertIsNone(memory.cached_station("Franconville station", max_age_s=0))

    def test_unverified_station_mention_cannot_claim_status(self):
        memory = VoiceCallMemory()
        memory.remember_station_mention("Franconville station")
        self.assertIn("caller_stated_station_unverified", memory.public_context())
        self.assertNotIn("verified_fictional_connectors", memory.public_context())

    def test_new_verified_station_invalidates_old_interrupt(self):
        memory = VoiceCallMemory()
        memory.remember_verified_station(STATION)
        memory.speech_created("s")
        memory.record_generated(memory.begin_utterance(), "These are the current observations for Franconville")
        memory.speech_done("s", True, [])
        self.assertTrue(memory.has_interrupted_reply)
        newer = dict(STATION, station_name="Another (DEMO)", requested_station="Another station")
        memory.remember_verified_station(newer)
        self.assertFalse(memory.has_interrupted_reply)

    def test_clear_and_new_call(self):
        memory = VoiceCallMemory()
        memory.observe_user("This is Alex")
        memory.remember_verified_station(STATION)
        memory.speech_created("s")
        memory.record_generated(memory.begin_utterance(), "Original unfinished response")
        memory.speech_done("s", True, [])
        memory.clear()
        self.assertEqual(memory.public_context(), {})
        self.assertIsNone(memory.cached_station("Franconville"))
        self.assertFalse(memory.has_interrupted_reply)

    def test_french_checkin(self):
        memory = VoiceCallMemory("fr")
        self.assertIn("Je suis", memory.checkin_reply())
        self.assertEqual(memory.command("reprenez"), "resume")


if __name__ == "__main__":
    unittest.main()
