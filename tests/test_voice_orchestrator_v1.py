"""V1 candidate offline tests: stdlib only, no LiveKit, credentials or API calls."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

PROJECT_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(PROJECT_SRC))

from voltpoint_voice_agent.voice_orchestrator_v1 import (
    VoiceCallMemoryV1, VoiceSessionDeadline, local_clock_answer,
    sentence_aware_tts_text,
)


STATION = {
    "outcome": "found", "data_fresh": True, "is_synthetic": True,
    "station_name": "Franconville (DEMO)", "requested_station": "Franconville",
    "connectors": [
        {"connector_id": "DEMO-CONNECTOR-1", "status": "Available"},
        {"connector_id": "DEMO-CONNECTOR-2", "status": "Faulted"},
    ],
}


class TestCallState(unittest.TestCase):
    def test_introduced_name_is_not_verified_identity(self):
        state = VoiceCallMemoryV1()
        state.observe_user("Hi, this is Alex")
        self.assertEqual(state.public_context()["caller_introduced_first_name"], "Alex")
        self.assertNotIn("verified_customer_id", state.public_context())

    def test_verified_synthetic_only(self):
        state = VoiceCallMemoryV1()
        self.assertFalse(state.remember_verified_station(dict(STATION, is_synthetic=False)))
        self.assertNotIn("verified_fictional_station", state.public_context())
        self.assertTrue(state.remember_verified_station(STATION))
        self.assertEqual(len(state.public_context()["verified_fictional_connectors"]), 2)

    def test_90_second_exact_alias_cache(self):
        state = VoiceCallMemoryV1()
        state.remember_verified_station(STATION)
        self.assertIsNotNone(state.cached_station("Franconville station"))
        self.assertIsNotNone(state.cached_station("Franconville (DEMO)"))
        self.assertIsNone(state.cached_station("Auterive station"))
        state._observed_monotonic -= 91
        self.assertIsNone(state.cached_station("Franconville"))
        self.assertTrue(state.public_context()["station_observation_expired"])
        self.assertNotIn("verified_fictional_connectors", state.public_context())

    def test_cached_response_is_copy_not_mutable_reference(self):
        state = VoiceCallMemoryV1()
        state.remember_verified_station(STATION)
        copied = state.cached_station("Franconville")
        copied["connectors"][0]["status"] = "Faulted"
        self.assertEqual(state.cached_station("Franconville")["connectors"][0]["status"], "Available")

    def test_departure_invalidates_station_and_interrupted_reply(self):
        state = VoiceCallMemoryV1()
        state.remember_verified_station(STATION)
        state.speech_created("s1")
        state.record_generated(state.begin_utterance(), "Connector one looks available. Connector two is faulted.")
        state.speech_done("s1", True, [SimpleNamespace(role="assistant", text_content="Connector one looks available.")])
        state.observe_user("Actually, I'm going somewhere else.")
        self.assertTrue(state.station_change_pending)
        self.assertIsNone(state.cached_station("Franconville"))
        self.assertFalse(state.has_interrupted_reply)
        self.assertNotIn("verified_fictional_connectors", state.public_context())
        self.assertTrue(state.caller_may_be_naming_new_station("I'm at Paris Gare"))
        self.assertFalse(state.caller_may_be_naming_new_station("Which connector?"))

    def test_departure_does_not_turn_leaving_into_caller_name(self):
        state = VoiceCallMemoryV1()
        state.observe_user("This is Alex")
        state.observe_user("I'm leaving the station")
        self.assertEqual(state.caller_name, "Alex")
        self.assertTrue(state.station_change_pending)

    def test_new_station_mention_invalidates_old_verification(self):
        state = VoiceCallMemoryV1()
        state.remember_verified_station(STATION)
        state.remember_station_mention("Auterive station")
        self.assertTrue(state.station_change_pending)
        self.assertIsNone(state.cached_station("Franconville"))
        new_station = dict(STATION, station_name="Auterive (DEMO)", requested_station="Auterive")
        self.assertTrue(state.remember_verified_station(new_station))
        self.assertFalse(state.station_change_pending)
        self.assertIsNotNone(state.cached_station("Auterive"))

    def test_direct_speech_can_resume_when_interrupted(self):
        state = VoiceCallMemoryV1()
        original = "In this fictional demo, connector one looks available. Connector two is faulted."
        state.record_direct_speech("speech-direct", original)
        state.speech_done("speech-direct", True, [SimpleNamespace(
            role="assistant", text_content="In this fictional demo, connector one looks available."
        )])
        self.assertTrue(state.has_interrupted_reply)
        remainder, reason = state.take_continuation()
        self.assertEqual(reason, "aligned_remainder")
        self.assertIn("connector two is faulted", remainder.lower())

    def test_session_cleanup_clears_all_memory(self):
        state = VoiceCallMemoryV1()
        state.observe_user("I'm Alex")
        state.remember_verified_station(STATION)
        state.clear()
        self.assertEqual(state.public_context(), {})
        self.assertIsNone(state.cached_station("Franconville"))
        self.assertFalse(state.station_change_pending)


class TestUtility(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 11, 6, 17, 1, tzinfo=timezone(timedelta(hours=1), "CET"))

    def test_english_local_clock(self):
        answer = local_clock_answer("What's the time right now?", now=self.now)
        self.assertIn("17:01", answer)
        self.assertIn("CET", answer)
        self.assertIn("computer's clock", answer)

    def test_french_local_date(self):
        answer = local_clock_answer("Quelle est la date aujourd'hui ?", "fr", now=self.now)
        self.assertIn("vendredi 6 novembre 2026", answer)

    def test_other_city_is_not_guessed_and_clock_is_not_inferred(self):
        self.assertIsNone(local_clock_answer("What time in Tokyo?", now=self.now))
        self.assertIsNone(local_clock_answer("How much is charging?", now=self.now))
        self.assertIn("can't determine", local_clock_answer(
            "What's the time right now?", now=datetime(2026, 11, 6, 17, 1)
        ))

    def test_deadline_preserves_existing_hard_limit(self):
        limit = VoiceSessionDeadline()
        self.assertEqual(limit.hard_limit_s, 120)
        self.assertLess(limit.drain_at_s, limit.hard_limit_s)
        self.assertIn("goodbye", limit.closing_message("en"))
        self.assertRaises(ValueError, VoiceSessionDeadline, 120, 115)


class TestStreaming(unittest.IsolatedAsyncioTestCase):
    async def _collect(self, pieces, **kwargs):
        async def stream():
            for piece in pieces:
                yield piece
        output = []
        async for text in sentence_aware_tts_text(stream(), **kwargs):
            output.append(text)
        return output

    async def test_no_text_loss_or_duplication(self):
        text = "Hello Alex. Connector one looks available. Connector two is faulted."
        pieces = [text[i:i + 7] for i in range(0, len(text), 7)]
        result = await self._collect(pieces)
        self.assertEqual("".join(result), text)
        self.assertGreaterEqual(len(result), 2)

    async def test_hard_cap_for_long_unpunctuated_text(self):
        text = ("This long sentence contains multiple technical details about chargers " * 14).strip()
        result = await self._collect([text])
        self.assertEqual("".join(result), text)
        self.assertTrue(all(len(x) <= 240 for x in result))

    async def test_partial_wait_can_flush_early(self):
        async def stream():
            yield "We can check the station and review the connector status together "
            await asyncio.sleep(0.2)
            yield "before deciding what to do next."
        loop = asyncio.get_running_loop()
        started = loop.time()
        result = []
        async for part in sentence_aware_tts_text(stream(), max_wait_s=0.05):
            result.append((loop.time() - started, part))
        self.assertLess(result[0][0], 0.16)
        self.assertEqual("".join(text for _, text in result),
                         "We can check the station and review the connector status together before deciding what to do next.")

    async def test_cancel_closes_upstream_generator(self):
        closed = []
        async def stream():
            try:
                yield "This is one complete sentence for cancellation testing. "
                await asyncio.sleep(99)
                yield "Never arrive"
            finally:
                closed.append(True)
        iterator = sentence_aware_tts_text(stream(), max_wait_s=0.1)
        first = await asyncio.wait_for(anext(iterator), timeout=1)
        self.assertIn("sentence", first)
        await iterator.aclose()
        self.assertTrue(closed)

    async def test_invalid_stream_settings_or_type(self):
        async def stream():
            yield 42
        with self.assertRaises(TypeError):
            async for _ in sentence_aware_tts_text(stream()):
                pass
        with self.assertRaises(ValueError):
            async for _ in sentence_aware_tts_text(stream(), target_chars=500):
                pass


if __name__ == "__main__":
    unittest.main()
