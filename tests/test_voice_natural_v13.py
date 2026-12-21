"""V1.3 offline-only regression tests: representative November call failures."""
from __future__ import annotations

import ast
import sys
import unittest
from types import SimpleNamespace

from voltpoint_voice_agent.voice_natural_v13 import (
    VoiceCallMemoryV13, meaningful_tail, connector_service_intents,
    compose_demo_service_answer,
)


def observed(*statuses):
    return {
        "outcome": "found", "is_synthetic": True, "data_fresh": True,
        "station_name": "Franconville (DEMO)", "requested_station": "Franconville",
        "connectors": [
            {"connector_id": "DEMO-CONNECTOR-" + str(i), "status": state}
            for i, state in enumerate(statuses, 1)
        ],
    }


class TestCallerCorrection(unittest.TestCase):
    def test_spoken_name_correction_overrides_misheard_name(self):
        memory = VoiceCallMemoryV13()
        memory.observe_user("Hi. This is Patrick. I'm at Franconville charging station.")
        self.assertEqual(memory.caller_name, "Patrick")
        memory.observe_user("It's Alex, not Patrick.")
        self.assertEqual(memory.caller_name, "Alex")
        self.assertEqual(memory.corrected_name_this_turn, "Alex")
        self.assertEqual(memory.public_context()["caller_introduced_first_name"], "Alex")

    def test_correction_prefixes(self):
        for text in ("No, it's Alex not Patrick", "Sorry, it is Alex, not Patrick.",
                     "Call me Alex.", "My name is Alex"):
            with self.subTest(text=text):
                memory = VoiceCallMemoryV13()
                memory.observe_user(text)
                self.assertEqual(memory.corrected_name_this_turn, "Alex")

    def test_does_not_guess_from_unrelated_station_sentence(self):
        memory = VoiceCallMemoryV13()
        memory.observe_user("It's Franconville charging station")
        self.assertIsNone(memory.corrected_name_this_turn)

    def test_no_correction_on_next_turn(self):
        memory = VoiceCallMemoryV13()
        memory.observe_user("It's Alex not Patrick.")
        memory.observe_user("Which connector should I use?")
        self.assertIsNone(memory.corrected_name_this_turn)
        self.assertEqual(memory.caller_name, "Alex")

    def test_never_verifies_user_identity(self):
        memory = VoiceCallMemoryV13()
        memory.observe_user("It's Alex not Patrick")
        self.assertNotIn("verified_identity", memory.public_context())

    def test_memory_clears_with_call(self):
        memory = VoiceCallMemoryV13()
        memory.observe_user("It's Alex not Patrick")
        memory.clear()
        self.assertIsNone(memory.caller_name)
        self.assertIsNone(memory.corrected_name_this_turn)
        self.assertIsNone(VoiceCallMemoryV13().caller_name)


class TestNaturalContinuation(unittest.TestCase):
    def test_no_one_word_tail(self):
        for tail in ("price.", "now", "okay.", "and"):
            with self.subTest(tail=tail):
                self.assertIsNone(meaningful_tail(tail))

    def test_meaningful_remaining_clause(self):
        self.assertEqual(meaningful_tail("connector two is faulted. Try connector one."),
                         "Connector two is faulted. Try connector one.")

    def test_preserve_short_substantive_tail(self):
        self.assertEqual(meaningful_tail("two is faulted"), "Two is faulted")

    def test_log_example_price_correction_no_orphan(self):
        memory = VoiceCallMemoryV13()
        speech = "s1"
        original = "Fictional example only: 0.55 euros per kilowatt-hour. That's not a real VOLTPOINT price."
        heard = "Fictional example only: 0.55 euros per kilowatt-hour. That's not a real VOLTPOINT"
        memory.track_speech_created(speech, "generate_reply")
        memory.record_generated(speech, original)
        memory.speech_done(speech, True, (SimpleNamespace(role="assistant", text_content=heard),))
        text, kind = memory.take_continuation()
        self.assertEqual(kind, "trivial_tail_skipped")
        self.assertEqual(text, "")

    def test_meaningful_resume_from_spoken_checkpoint(self):
        memory = VoiceCallMemoryV13()
        memory.track_speech_created("s1", "generate_reply")
        memory.record_generated("s1", "Connector one is available and connector two is faulted. Please use connector one.")
        memory.speech_done("s1", True, (
            SimpleNamespace(role="assistant", text_content="Connector one is available"),
        ))
        text, kind = memory.take_continuation()
        self.assertEqual(kind, "aligned_meaningful_tail")
        self.assertTrue(text.startswith("And connector two is faulted"), text)
        self.assertNotIn("Connector one is available", text)

    def test_unaligned_reply_does_not_replay_from_start(self):
        memory = VoiceCallMemoryV13()
        memory.track_speech_created("s1", "generate_reply")
        memory.record_generated("s1", "This is the answer we generated.")
        memory.speech_done("s1", True, (
            SimpleNamespace(role="assistant", text_content="Completely different"),
        ))
        text, kind = memory.take_continuation()
        self.assertEqual(kind, "alignment_unavailable")
        self.assertNotIn("This is the answer we generated", text)

    def test_straight_pause_command_remains(self):
        self.assertEqual(VoiceCallMemoryV13.command("Wait"), "pause")
        self.assertEqual(VoiceCallMemoryV13.command("So... okay, continue"), "resume")
        self.assertEqual(VoiceCallMemoryV13.command("I said wait, not rebate"), "pause")

    def test_no_resume_when_no_interruption(self):
        memory = VoiceCallMemoryV13()
        self.assertEqual(memory.take_continuation()[1], "no_unfinished_answer")


class TestCombinedCustomerQuestions(unittest.TestCase):
    def test_explicit_multi_intent(self):
        labels = connector_service_intents("Which connector should I use right now, and what's the price?")
        self.assertEqual(labels, ("connector", "pricing"))

    def test_single_price_not_falsely_connector(self):
        self.assertEqual(connector_service_intents("What's the price per charging port?"), ("pricing",))

    def test_how_much_time_not_price(self):
        self.assertEqual(connector_service_intents("How much time until my car is done?"), ())
        self.assertEqual(connector_service_intents("How much to charge 20 kWh?"), ("pricing",))


    def test_one_answer_connector_and_demo_rate(self):
        result = compose_demo_service_answer(
            "Which connector should I use right now, and what's the price?",
            "Franconville (DEMO)", evidence=observed("Available", "Faulted"),
        )
        self.assertIsNotNone(result)
        text, intents = result
        self.assertEqual(intents, ("connector", "pricing"))
        self.assertIn("connector 1", text)
        self.assertIn("0.55", text)
        self.assertIn("not a VOLTPOINT tariff", text)
        self.assertLess(text.index("connector 1"), text.index("0.55"))

    def test_status_not_used_when_stale(self):
        stale = observed("Available", "Faulted")
        stale["data_fresh"] = False
        text, _ = compose_demo_service_answer("Which connector, and how much?", "Franconville", evidence=stale)
        self.assertIn("can't confirm which connector", text)
        self.assertIn("Demo rate", text)
        self.assertNotIn("connector 1 appears available", text)

    def test_no_claim_when_no_evidence(self):
        text, _ = compose_demo_service_answer("Which connector, and what's the price?", "Franconville", evidence=None)
        self.assertIn("can't confirm", text)
        self.assertNotIn("connector 1 appears available", text)

    def test_no_unique_available_port(self):
        text, _ = compose_demo_service_answer("Which connector and price?", "Franconville",
                                               evidence=observed("Faulted", "Disconnected"))
        self.assertIn("doesn't confirm one uniquely available connector", text)

    def test_rate_math(self):
        text, intents = compose_demo_service_answer("What will 20 kWh cost?", "Franconville")
        self.assertEqual(intents, ("pricing",))
        self.assertIn("11.00 euros", text)
        self.assertIn("before fees", text)

    def test_unknown_tariff_not_invented(self):
        text, _ = compose_demo_service_answer("What's the price?", "Unknown Town (DEMO)")
        self.assertIn("no confirmed charging price", text)
        self.assertNotIn("0.55", text)

    def test_no_verified_station_requires_clarification(self):
        text, labels = compose_demo_service_answer("Connector and metro and price?", None)
        self.assertIn("Which demo station", text)
        self.assertIn("pricing", labels)

    def test_nearby_public_transport_not_invented(self):
        text, labels = compose_demo_service_answer("Any metro or train nearby?", "Franconville")
        self.assertIn("nearby_transport", labels)
        self.assertIn("No verified nearby", text)
        self.assertNotIn("Demo Metro Stop", text)

    def test_synthetic_transport_explicitly_imaginary(self):
        text, _ = compose_demo_service_answer("Any metro nearby?", "Ready Town (DEMO)")
        self.assertIn("Imaginary demo stop", text)
        self.assertIn("fictional meters", text)

    def test_three_part_question(self):
        text, labels = compose_demo_service_answer(
            "Which connector to use, what's the price for 20 kWh and is there a metro nearby?",
            "Franconville (DEMO)", evidence=observed("Available", "Faulted"),
        )
        self.assertEqual(labels, ("connector", "pricing", "nearby_transport"))
        self.assertIn("connector 1", text)
        self.assertIn("11.00", text)
        self.assertIn("No verified nearby", text)

    def test_france_language_reply(self):
        text, _ = compose_demo_service_answer("Quel est le tarif?", "Franconville", language="fr")
        self.assertIn("fictif", text)
        self.assertIn("non VOLTPOINT", text)

    def test_pure_connector_routes_to_existing_support_flow(self):
        self.assertIsNone(compose_demo_service_answer("Which connector should I use?", "Franconville"))

    def test_nonquestions_not_intercepted(self):
        self.assertIsNone(compose_demo_service_answer("I'm at Franconville", "Franconville"))


class TestOfflineSafety(unittest.TestCase):
    def test_helper_import_is_offline(self):
        # Check in a clean interpreter: other test files load livekit into the shared process.
        import os, subprocess
        from pathlib import Path
        src = str(Path(__file__).resolve().parents[1] / "src")
        out = subprocess.run(
            [sys.executable, "-c", "import sys, voltpoint_voice_agent.voice_natural_v13; "
             "print('livekit.agents' in sys.modules)"],
            capture_output=True, text=True, timeout=60, env={**os.environ, "PYTHONPATH": src},
        )
        self.assertEqual(out.stdout.strip(), "False", out.stderr)

    def test_no_provider_or_persistence_used(self):
        import inspect
        from voltpoint_voice_agent import voice_natural_v13
        tree = ast.parse(inspect.getsource(voice_natural_v13))
        imports = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        self.assertFalse(any(s.startswith(("livekit", "requests", "httpx", "openai", "sqlite")) for s in imports))


if __name__ == "__main__":
    unittest.main()
