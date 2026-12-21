"""Offline tests: delayed speech feedback, with no model or audio clients."""
import asyncio
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from agent import _with_voice_wait_feedback


class VoiceWaitingFeedbackTest(unittest.IsolatedAsyncioTestCase):
    async def collect(self, stream, language="en", used=False):
        state = [used]
        def mark():
            state[0] = True
        with redirect_stdout(io.StringIO()):
            result = [item async for item in _with_voice_wait_feedback(
                stream, language, lambda: state[0], mark, delay=0.01
            )]
        return result, state[0]

    async def test_fast_answer_is_unchanged(self):
        async def stream():
            yield "Hello."
        self.assertEqual(await self.collect(stream()), (["Hello."], False))

    async def test_delayed_english_answer_gets_one_acknowledgment(self):
        async def stream():
            await asyncio.sleep(0.03)
            yield "Answer."
            await asyncio.sleep(0.03)
            yield " Finished."
        self.assertEqual(await self.collect(stream()),
                         (["One moment. ", "Answer.", " Finished."], True))

    async def test_french_acknowledgment(self):
        async def stream():
            await asyncio.sleep(0.03)
            yield "Bonjour."
        self.assertEqual((await self.collect(stream(), "fr"))[0],
                         ["Un instant. ", "Bonjour."])

    async def test_no_repeat_across_tool_requests_in_same_turn(self):
        async def stream():
            await asyncio.sleep(0.03)
            yield "Answer."
        self.assertEqual(await self.collect(stream(), used=True), (["Answer."], True))

    async def test_nontext_chunks_preserved_and_do_not_count_as_speech(self):
        chunk = SimpleNamespace(delta=SimpleNamespace(content=None), usage=None)
        answer = SimpleNamespace(delta=SimpleNamespace(content="Answer."))
        async def stream():
            yield chunk
            await asyncio.sleep(0.03)
            yield answer
        result, _ = await self.collect(stream())
        self.assertEqual(result, [chunk, "One moment. ", answer])

    async def test_no_acknowledgment_in_middle_of_answer(self):
        async def stream():
            yield SimpleNamespace(delta=SimpleNamespace(content="First sentence."))
            await asyncio.sleep(0.03)
            yield "Second sentence."
        result, used = await self.collect(stream())
        self.assertEqual(len(result), 2)
        self.assertFalse(used)

    async def test_cancel_before_threshold_leaves_no_pending_request(self):
        closed = asyncio.Event()
        marked = []
        async def stream():
            try:
                await asyncio.Event().wait()
                yield "Unreachable."
            finally:
                closed.set()
        output = _with_voice_wait_feedback(stream(), "en", lambda: False,
                                          lambda: marked.append(True), delay=60)
        task = asyncio.create_task(anext(output))
        await asyncio.sleep(0.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())
        self.assertEqual(marked, [])

    async def test_close_after_acknowledgment_cancels_pending_request(self):
        closed = asyncio.Event()
        async def stream():
            try:
                await asyncio.Event().wait()
                yield "Unreachable."
            finally:
                closed.set()
        output = _with_voice_wait_feedback(stream(), "en", lambda: False,
                                          lambda: None, delay=0.01)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(await anext(output), "One moment. ")
        await output.aclose()
        self.assertTrue(closed.is_set())

    async def test_empty_stream_emits_nothing(self):
        async def stream():
            if False:
                yield ""
        self.assertEqual(await self.collect(stream()), ([], False))

    async def test_stream_failure_propagates_without_retries(self):
        async def stream():
            raise ValueError("synthetic failure")
            yield ""
        with self.assertRaises(ValueError):
            await self.collect(stream())



class SyntheticVoicePermissionTest(unittest.TestCase):
    def settings(self, **changes):
        from voltpoint_voice_agent.config import Settings
        from dataclasses import replace
        return replace(Settings(
            knowledge_mode="demo", data_source="mock",
            model_calls_enabled=True, text_model="openai/gpt-5.6-luna",
            text_model_explicit=True, synthetic_voice_test_approved=True,
            unknown_region_accepted=True, unknown_credit_accepted=True,
        ), **changes)

    def test_explicit_synthetic_consent_works_without_false_verified_values(self):
        permission = self.settings().require_inference_access()
        self.assertTrue(permission.synthetic_only)
        self.assertFalse(permission.care_processing_approved)
        self.assertFalse(permission.route_verified)
        self.assertFalse(permission.free_plan_verified)
        self.assertEqual(permission.available_free_credit_usd, 0)

    def test_each_synthetic_consent_is_required(self):
        from voltpoint_voice_agent.usage_budget import ModelCallsDisabled
        for field in ("synthetic_voice_test_approved", "model_calls_enabled",
                      "unknown_region_accepted", "unknown_credit_accepted"):
            with self.subTest(field=field), self.assertRaises(ModelCallsDisabled):
                self.settings(**{field: False}).require_inference_access()

    def test_synthetic_consent_cannot_enable_care_or_live_data(self):
        from voltpoint_voice_agent.usage_budget import ModelCallsDisabled
        for changes in ({"knowledge_mode": "care"}, {"data_source": "live"}):
            with self.subTest(changes=changes), self.assertRaises(ModelCallsDisabled):
                self.settings(**changes).require_inference_access()

    def test_model_still_must_be_explicit_and_supported(self):
        from voltpoint_voice_agent.usage_budget import ModelCallsDisabled
        for changes in ({"text_model_explicit": False}, {"text_model": "unknown"}):
            with self.subTest(changes=changes), self.assertRaises(ModelCallsDisabled):
                self.settings(**changes).require_inference_access()

    def test_default_and_care_permissions_stay_blocked(self):
        from voltpoint_voice_agent.config import Settings
        from voltpoint_voice_agent.usage_budget import ModelCallsDisabled
        with self.assertRaises(ModelCallsDisabled):
            Settings().require_inference_access()

    def test_environment_requires_all_voice_approval_flags(self):
        from unittest.mock import patch
        from voltpoint_voice_agent.config import Settings
        values = dict(DATA_SOURCE="mock", KNOWLEDGE_MODE="demo",
                      ENABLE_MODEL_CALLS="true", LIVEKIT_TEXT_MODEL="openai/gpt-5.6-luna",
                      SYNTHETIC_VOICE_TEST_APPROVED="true", ENABLE_VOICE_DEMO="true",
                      VOICE_USAGE_APPROVED="true",
                      UNKNOWN_INFERENCE_REGION_ACCEPTED_FOR_SYNTHETIC_TEST="true",
                      UNKNOWN_CREDIT_ACCEPTED_FOR_SYNTHETIC_TEST="true")
        with patch.dict("os.environ", values, clear=True):
            self.assertTrue(Settings.from_env().require_inference_access().synthetic_only)
        for name in ("SYNTHETIC_VOICE_TEST_APPROVED", "ENABLE_VOICE_DEMO", "VOICE_USAGE_APPROVED"):
            missing = dict(values)
            del missing[name]
            with patch.dict("os.environ", missing, clear=True):
                self.assertFalse(Settings.from_env().synthetic_voice_test_approved)

    def test_synthetic_consent_preserves_request_and_token_limits(self):
        from voltpoint_voice_agent.usage_budget import UsageBudget, BudgetLimits, BudgetStopped
        budget = UsageBudget(permission=self.settings().require_inference_access(),
                             limits=BudgetLimits(max_requests_per_case=1))
        budget.begin_case("SYNTHETIC")
        ticket = budget.reserve()
        budget.fail(ticket)
        with self.assertRaises(BudgetStopped):
            budget.reserve()


class InterruptedBudgetAndStationTest(unittest.TestCase):
    def budget(self, **limits):
        from voltpoint_voice_agent.usage_budget import UsageBudget, BudgetLimits
        permission = SyntheticVoicePermissionTest().settings().require_inference_access()
        return UsageBudget(permission=permission, limits=BudgetLimits(**limits))

    def test_cancel_retains_cost_and_counts_but_allows_new_user_turn(self):
        budget = self.budget()
        budget.begin_case("FIRST")
        ticket = budget.reserve()
        budget.cancel(ticket)
        self.assertEqual(budget.unreconciled_exposure_usd, ticket.exposure_usd)
        self.assertEqual(budget.requests_reserved, 1)
        self.assertEqual(budget.usage_recorded, 0)
        self.assertIsNone(budget.active)
        self.assertIsNone(budget.halt_reason)
        budget.begin_case("SECOND")
        self.assertEqual(budget.reserve().request_id, 2)

    def test_cancellation_cannot_evade_spending_ceiling(self):
        from voltpoint_voice_agent.usage_budget import BudgetStopped
        budget = self.budget(ceiling_usd=__import__("decimal").Decimal("0.01"))
        budget.begin_case("FIRST")
        budget.cancel(budget.reserve())
        budget.begin_case("SECOND")
        with self.assertRaises(BudgetStopped):
            budget.reserve()

    def test_cancellation_cannot_evade_request_limit(self):
        from voltpoint_voice_agent.usage_budget import BudgetStopped
        budget = self.budget(max_requests=1)
        budget.begin_case("FIRST")
        budget.cancel(budget.reserve())
        budget.begin_case("SECOND")
        with self.assertRaises(BudgetStopped):
            budget.reserve()

    def test_real_failure_still_halts_and_cancellation_is_not_double_counted(self):
        from voltpoint_voice_agent.usage_budget import BudgetStopped
        budget = self.budget()
        budget.begin_case("FIRST")
        ticket = budget.reserve()
        budget.cancel(ticket)
        with self.assertRaises(ValueError):
            budget.cancel(ticket)
        ticket2 = budget.reserve()
        budget.fail(ticket2)
        with self.assertRaises(BudgetStopped):
            budget.reserve()
        self.assertEqual(budget.unreconciled_exposure_usd,
                         ticket.exposure_usd + ticket2.exposure_usd)

    def test_spoken_station_aliases_resolve_without_changing_requested_text(self):
        from voltpoint_voice_agent.adapters.mock_station import demo_stations
        from voltpoint_voice_agent.services.station_status import StationStatusService
        service = StationStatusService(demo_stations())
        for query in ("Franconville", "Franconville station", "Station Franconville",
                      "  STATION   FRANCONVILLE  "):
            with self.subTest(query=query):
                result = service.lookup(query)
                self.assertEqual(result.lookup_result, "found")
                self.assertEqual(result.station_name, "Franconville (DEMO)")
                self.assertEqual(result.requested_station, query.strip())

    def test_alias_does_not_guess_unsupported_or_ambiguous_names(self):
        from dataclasses import replace
        from voltpoint_voice_agent.adapters.mock_station import demo_stations
        from voltpoint_voice_agent.services.station_status import StationStatusService
        stations = demo_stations()
        service = StationStatusService(stations)
        for query in ("Franconvile station", "UnknownFake station", "Franconville stop charging"):
            with self.subTest(query=query):
                self.assertEqual(service.lookup(query).lookup_result, "not_found")
        duplicate = replace(stations[0], station_id="SECOND-ID")
        service = StationStatusService((*stations, duplicate))
        self.assertEqual(service.lookup("Franconville station").lookup_result, "ambiguous")


class InterruptedVoiceStreamSDKTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        import inspect
        import openai
        from contextlib import ExitStack
        from unittest.mock import patch, PropertyMock
        import agent as project
        from livekit import agents
        from livekit.agents import inference, llm
        from voltpoint_voice_agent.adapters.mock_knowledge import demo_knowledge
        from voltpoint_voice_agent.adapters.mock_station import demo_stations
        from voltpoint_voice_agent.services.knowledge import KnowledgeService
        from voltpoint_voice_agent.services.station_status import StationStatusService
        from voltpoint_voice_agent.conversation import ConversationController
        from voltpoint_voice_agent.usage_budget import UsageBudget

        stack = ExitStack()
        self.addCleanup(stack.close)
        def forbidden(*args, **kwargs):
            raise AssertionError("Real provider client forbidden in offline test")
        stack.enter_context(patch.object(openai.AsyncClient, "__init__", forbidden))
        stack.enter_context(patch.object(openai.OpenAI, "__init__", forbidden))
        stack.enter_context(patch.object(inference.LLM, "__init__", forbidden))
        class Server:
            def rtc_session(self, **kwargs):
                def register(callback):
                    self.callback = callback
                    return callback
                return register
        settings = SyntheticVoicePermissionTest().settings()
        with patch.object(agents, "AgentServer", Server):
            server, _ = project.create_server(settings, voice_demo=True, voice_language="en")
        agent_type = inspect.getclosurevars(server.callback).nonlocals["CustomerCareTextAgent"]
        knowledge = KnowledgeService(demo_knowledge())
        self.addCleanup(knowledge.close)
        controller = ConversationController(knowledge, StationStatusService(demo_stations()),
                                            "en", knowledge_mode="demo")
        self.budget = UsageBudget(permission=settings.require_inference_access())
        self.budget.begin_case("FIRST")
        self.instance = agent_type(controller, self.budget)
        self.chat_ctx = llm.ChatContext()
        self.chat_ctx.add_message(role="user", content="Fictional question")
        self.fake = SimpleNamespace(calls=0, mode="blocked")

        fake = self.fake
        class Stream:
            def __init__(self):
                self.sent = False
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                return False
            def __aiter__(self):
                return self
            async def __anext__(self):
                if fake.mode == "blocked":
                    await asyncio.Event().wait()
                if fake.mode == "empty" or self.sent:
                    raise StopAsyncIteration
                self.sent = True
                if fake.mode == "partial":
                    return llm.ChatChunk(id="fake", delta=llm.ChoiceDelta(content="Hello."))
                return llm.ChatChunk(id="fake", delta=llm.ChoiceDelta(content="Hello."),
                                     usage=llm.CompletionUsage(prompt_tokens=100,
                                                              completion_tokens=5, total_tokens=105))
        def chat(**kwargs):
            fake.calls += 1
            return Stream()
        stack.enter_context(patch.object(agents.Agent, "session", new_callable=PropertyMock,
                                         return_value=SimpleNamespace(llm=SimpleNamespace(chat=chat))))

    async def test_interruption_then_next_turn_can_complete_with_usage(self):
        output = self.instance.llm_node(self.chat_ctx, [], None)
        task = asyncio.create_task(anext(output))
        for _ in range(20):
            if self.budget.active is not None:
                break
            await asyncio.sleep(0)
        self.assertIsNotNone(self.budget.active)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertIsNone(self.budget.halt_reason)
        self.assertGreater(self.budget.unreconciled_exposure_usd, 0)
        self.budget.begin_case("SECOND")
        self.fake.mode = "complete"
        result = [chunk async for chunk in self.instance.llm_node(self.chat_ctx, [], None)]
        self.assertEqual(result[0].delta.content, "Hello.")
        self.assertEqual(self.budget.usage_recorded, 1)
        self.assertEqual(self.fake.calls, 2)
        self.assertFalse(self.instance._voice_budget_exhausted)

    async def test_close_after_partial_text_retains_reservation_without_halt(self):
        self.fake.mode = "partial"
        output = self.instance.llm_node(self.chat_ctx, [], None)
        self.assertEqual((await anext(output)).delta.content, "Hello.")
        await output.aclose()
        self.assertIsNone(self.budget.active)
        self.assertIsNone(self.budget.halt_reason)
        self.assertGreater(self.budget.unreconciled_exposure_usd, 0)

    async def test_missing_usage_still_halts_and_speaks_once_without_new_request(self):
        self.fake.mode = "empty"
        result = [chunk async for chunk in self.instance.llm_node(self.chat_ctx, [], None)]
        self.assertEqual(len(result), 1)
        self.assertIn("cost-accounting limit", result[0])
        self.assertIsNotNone(self.budget.halt_reason)
        self.assertTrue(self.instance._voice_budget_exhausted)
        result = [chunk async for chunk in self.instance.llm_node(self.chat_ctx, [], None)]
        self.assertEqual(result, [])
        self.assertEqual(self.fake.calls, 1)

    async def test_french_accounting_notice(self):
        self.instance._controller.observe_user_text("/lang fr")
        self.fake.mode = "empty"
        result = [chunk async for chunk in self.instance.llm_node(self.chat_ctx, [], None)]
        self.assertEqual(len(result), 1)
        self.assertIn("suivi des coûts", result[0])

    async def test_actual_tts_hook_observes_both_stages_without_altering_frames(self):
        from unittest.mock import patch
        from livekit.agents import Agent
        frames = [SimpleNamespace(duration=0.02), SimpleNamespace(duration=0.02)]
        consumed = []
        async def text():
            yield "PRIVATE "
            yield "TTS TEXT"
        async def fake_tts(agent, input_text, settings):
            async for part in input_text:
                consumed.append(part)
            for frame in frames:
                yield frame
        capture = io.StringIO()
        with patch.object(Agent.default, "tts_node", staticmethod(fake_tts)), redirect_stdout(capture):
            actual = [frame async for frame in self.instance.tts_node(text(), None)]
        self.assertEqual(actual, frames)
        self.assertEqual(consumed, ["PRIVATE TTS TEXT"])
        self.assertIn("'stage': 'tts_audio'", capture.getvalue())
        self.assertIn("'stage': 'tts_text'", capture.getvalue())
        self.assertNotIn("PRIVATE TTS TEXT", capture.getvalue())



class VoiceStageDiagnosticsTest(unittest.IsolatedAsyncioTestCase):
    async def test_model_passes_chunks_unchanged_and_never_logs_content(self):
        from agent import _trace_voice_stage
        records = []
        now = [0.0]
        content = SimpleNamespace(delta=SimpleNamespace(content="PRIVATE TEST WORDS"))
        usage = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=5), delta=None)
        async def stream():
            now[0] = 0.2
            yield content
            now[0] = 0.4
            yield usage
        actual = [x async for x in _trace_voice_stage(
            stream(), "model", {"turn": 1, "request": 2},
            clock=lambda: now[0], emit=lambda _, record: records.append(record))]
        self.assertEqual(actual, [content, usage])
        self.assertEqual([r["event"] for r in records],
                         ["started", "first_item", "first_text", "finished"])
        self.assertEqual(records[1]["elapsed_s"], 0.2)
        self.assertEqual(records[-1]["outcome"], "completed")
        self.assertNotIn("PRIVATE TEST WORDS", str(records))

    async def test_audio_reports_arrival_gap_and_duration_without_audio_contents(self):
        from agent import _trace_voice_stage
        now = [0.0]
        records = []
        frame = SimpleNamespace(duration=0.02, data="PRIVATE AUDIO")
        async def stream():
            now[0] = 0.3
            yield frame
            now[0] = 1.6
            yield frame
        actual = [x async for x in _trace_voice_stage(
            stream(), "tts_audio", {"turn": 1, "utterance": 1},
            clock=lambda: now[0], emit=lambda _, record: records.append(record))]
        self.assertEqual(actual, [frame, frame])
        self.assertEqual(records[-1]["audio_seconds"], 0.04)
        self.assertEqual(records[-1]["max_delivery_gap_s"], 1.3)
        self.assertEqual(sum(r["event"] == "delivery_gap" for r in records), 1)
        self.assertNotIn("PRIVATE AUDIO", str(records))

    async def test_gap_logs_are_bounded(self):
        from agent import _trace_voice_stage
        now = [0.0]
        records = []
        async def stream():
            for _ in range(10):
                now[0] += 2
                yield SimpleNamespace(duration=0.02)
        async for _ in _trace_voice_stage(
            stream(), "tts_audio", {}, clock=lambda: now[0],
            emit=lambda _, record: records.append(record)):
            pass
        self.assertEqual(sum(r["event"] == "delivery_gap" for r in records), 3)

    async def test_cancellation_and_generator_close_report_interrupted_and_close_source(self):
        from agent import _trace_voice_stage
        records = []
        closed = []
        async def stream():
            try:
                yield "private"
                await asyncio.Event().wait()
            finally:
                closed.append(True)
        output = _trace_voice_stage(stream(), "tts_text", {},
                                    emit=lambda _, record: records.append(record))
        await anext(output)
        await output.aclose()
        self.assertEqual(closed, [True])
        self.assertEqual(records[-1]["outcome"], "interrupted")

    async def test_failed_source_records_only_error_type(self):
        from agent import _trace_voice_stage
        records = []
        async def stream():
            raise ValueError("PRIVATE ERROR BODY")
            yield ""
        with self.assertRaises(ValueError):
            async for _ in _trace_voice_stage(
                stream(), "tts_audio", {}, emit=lambda _, record: records.append(record)):
                pass
        self.assertEqual(records[-1]["outcome"], "failed")
        self.assertEqual(records[-2]["error_type"], "ValueError")
        self.assertNotIn("PRIVATE ERROR BODY", str(records))

    async def test_empty_stream_reports_zero_items(self):
        from agent import _trace_voice_stage
        records = []
        async def stream():
            if False:
                yield ""
        async for _ in _trace_voice_stage(
            stream(), "tts_text", {}, emit=lambda _, record: records.append(record)):
            pass
        self.assertEqual(records[-1]["items"], 0)
        self.assertEqual(records[-1]["outcome"], "completed")


class FixedPipelineProbeTest(unittest.IsolatedAsyncioTestCase):
    def test_probe_requires_explicit_consent(self):
        from tts_pipeline_probe import require_probe_consent
        for values in ({}, {"TTS_PIPELINE_PROBE_APPROVED": "false"}):
            with self.assertRaises(PermissionError):
                require_probe_consent(values)

    async def test_actual_session_can_speak_fixed_text_without_model_or_devices(self):
        from unittest.mock import patch
        from livekit import rtc
        from livekit.agents import inference
        import tts_pipeline_probe as probe
        import json
        calls = []
        class FakeStream:
            def __init__(self):
                self.ready = asyncio.Event()
                self.sent = False
            def push_text(self, text):
                calls.append(text)
            def end_input(self):
                self.ready.set()
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                return False
            def __aiter__(self):
                return self
            async def __anext__(self):
                await self.ready.wait()
                if self.sent:
                    raise StopAsyncIteration
                self.sent = True
                return SimpleNamespace(frame=rtc.AudioFrame(
                    data=bytes(960), sample_rate=24000,
                    num_channels=1, samples_per_channel=480))
        original_init = inference.TTS.__init__
        def fake_credentials(instance, *args, **kwargs):
            kwargs.update(api_key="FAKE-NONFUNCTIONAL-KEY", api_secret="FAKE-NONFUNCTIONAL-SECRET")
            original_init(instance, *args, **kwargs)
        capture = io.StringIO()
        with patch.object(inference.TTS, "__init__", fake_credentials), \
             patch.object(inference.TTS, "prewarm", lambda _: None), \
             patch.object(inference.TTS, "stream", lambda *args, **kwargs: FakeStream()), \
             redirect_stdout(capture):
            result = await probe.run_probe("discard")
        self.assertEqual(result, 0, capture.getvalue())
        data = json.loads(capture.getvalue().split("PIPELINE_PROBE_RESULT: ")[-1])
        self.assertEqual(data["outcome"], "completed")
        self.assertEqual("".join(calls), probe.TEXT)
        self.assertFalse(data["microphone"])
        self.assertFalse(data["speakers"])
        self.assertEqual(data["llm_requests"], 0)
        self.assertGreater(data["sink_audio_seconds"], 0)


class VoiceTextBatchTest(unittest.IsolatedAsyncioTestCase):
    async def test_fast_token_stream_becomes_one_unchanged_batch(self):
        from agent import _coalesce_voice_text
        async def source():
            for text in ("Hello", "! ", "How ", "can I help?"):
                yield text
        self.assertEqual([x async for x in _coalesce_voice_text(source())],
                         ["Hello! How can I help?"])

    async def test_character_bound_preserves_all_text(self):
        from agent import _coalesce_voice_text
        text = "A long synthetic sentence. " * 60
        async def source():
            yield text
        batches = [x async for x in _coalesce_voice_text(source(), max_chars=31)]
        self.assertEqual("".join(batches), text)
        self.assertTrue(all(len(x) <= 31 for x in batches))

    async def test_slow_source_flushes_without_waiting_for_completion(self):
        from agent import _coalesce_voice_text
        ready = asyncio.Event()
        async def source():
            yield "First."
            await ready.wait()
            yield " Next."
        output = _coalesce_voice_text(source(), max_wait=0.01)
        self.assertEqual(await asyncio.wait_for(anext(output), 1), "First.")
        ready.set()
        self.assertEqual(await anext(output), " Next.")
        with self.assertRaises(StopAsyncIteration):
            await anext(output)

    async def test_wait_acknowledgment_bypasses_batch_wait(self):
        from agent import _coalesce_voice_text
        closed = []
        async def source():
            try:
                yield "Un instant. "
                await asyncio.Event().wait()
            finally:
                closed.append(True)
        output = _coalesce_voice_text(source(), max_wait=60)
        self.assertEqual(await asyncio.wait_for(anext(output), 1), "Un instant. ")
        await output.aclose()
        self.assertEqual(closed, [True])

    async def test_interruption_cancels_pending_read_and_discards_buffered_text(self):
        from agent import _coalesce_voice_text
        closed = asyncio.Event()
        async def source():
            try:
                yield "Unspoken partial sentence."
                await asyncio.Event().wait()
            finally:
                closed.set()
        output = _coalesce_voice_text(source(), max_wait=60)
        task = asyncio.create_task(anext(output))
        await asyncio.sleep(0.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())

    async def test_source_error_propagates_and_does_not_emit_partial_reply(self):
        from agent import _coalesce_voice_text
        async def source():
            yield "Partial."
            raise ValueError("Synthetic error")
        output = _coalesce_voice_text(source())
        with self.assertRaises(ValueError):
            await anext(output)

    async def test_empty_source_and_empty_fragments(self):
        from agent import _coalesce_voice_text
        async def source():
            yield ""
        self.assertEqual([x async for x in _coalesce_voice_text(source())], [])

    async def test_invalid_batch_settings_are_rejected(self):
        from agent import _coalesce_voice_text
        async def source():
            yield "Text."
        for kwargs in ({"max_chars": 0}, {"max_wait": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                await anext(_coalesce_voice_text(source(), **kwargs))

if __name__ == "__main__":
    unittest.main()
