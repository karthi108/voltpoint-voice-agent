"""A13 installed-SDK regressions. Metadata and fake streams only; no live session.

Run with the documented no-network/read-only harness. The SDK is optional for
the original standard-library suite; A13's recorded environment requires it and
asserts that both tests run without skips.
"""
import asyncio
import importlib.metadata
import inspect
import io
import json
import os
import unittest
from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from voltpoint_voice_agent.adapters.care_knowledge import validated_care_knowledge
from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.config import Settings
from voltpoint_voice_agent.conversation import ConversationController
from voltpoint_voice_agent.services.knowledge import KnowledgeService
from voltpoint_voice_agent.services.station_status import StationStatusService
from voltpoint_voice_agent.usage_budget import BudgetLimits, UsageBudget


def finish_local(awaitable):
    """Complete an immediate local awaitable without opening an event loop."""
    try:
        awaitable.send(None)
    except StopIteration as done:
        return done.value
    else:
        awaitable.close()
        raise AssertionError("Offline fixture unexpectedly requires an event loop")


class RegistrationOnlyServer:
    def __init__(self):
        self.callback = None

    def rtc_session(self, *, agent_name):
        def register(callback):
            self.callback = callback
            return callback
        return register


class FakeStream:
    def __init__(self, chunks):
        self.chunks = iter(chunks)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exception):
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.chunks)
        except StopIteration:
            raise StopAsyncIteration from None


class FakeLLM:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return FakeStream(self.chunks)


class LiveKitCompatibilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            importlib.metadata.version("livekit-agents")
        except importlib.metadata.PackageNotFoundError:
            raise unittest.SkipTest("Optional LiveKit SDK absent; use the approved A12 environment")

        cls.client_attempts = []
        cls.patches = ExitStack()
        cls.addClassCleanup(cls.patches.close)

        def forbid_client(*args, **kwargs):
            cls.client_attempts.append("forbidden constructor")
            raise AssertionError("A13 offline regression forbids provider client construction")

        import openai
        cls.patches.enter_context(patch.object(openai.AsyncClient, "__init__", forbid_client))
        cls.patches.enter_context(patch.object(openai.OpenAI, "__init__", forbid_client))
        from livekit import agents
        from livekit.agents import inference, llm
        cls.agents = agents
        cls.llm = llm
        cls.patches.enter_context(patch.object(inference.LLM, "__init__", forbid_client))

        import agent as project_agent
        # Synthetic constructor assertions only; no actual flags, accounts or credit.
        cls.synthetic_settings = Settings(
            text_model="openai/gpt-6-luna", text_model_explicit=True,
            model_calls_enabled=True, care_processing_approved=True,
            sdk_setup_verified=True, inference_route_verified=True, free_plan_verified=True,
            available_free_credit_usd=Decimal("2.50"),
        )
        with patch.object(agents, "AgentServer", RegistrationOnlyServer):
            server, _ = project_agent.create_server(cls.synthetic_settings)
        cls.agent_type = inspect.getclosurevars(server.callback).nonlocals["CustomerCareTextAgent"]

    def setUp(self):
        self.knowledge = KnowledgeService(validated_care_knowledge(), allow_care=True)
        self.addCleanup(self.knowledge.close)
        self.controller = ConversationController(
            self.knowledge, StationStatusService(demo_stations()), "fr",
        )

    def test_user_hook_updates_bilingual_instructions_and_retains_method(self):
        instance = self.agent_type(self.controller, UsageBudget())
        initial_instructions = instance.instructions
        context = self.llm.ChatContext()
        for text, language, method in (
            ("/lang en", "en", None),
            ("/method app", "en", "voltpoint_app"),
            ("/lang fr", "fr", "voltpoint_app"),
        ):
            with self.subTest(text=text):
                message = self.llm.ChatMessage(role="user", content=[text])
                finish_local(instance.on_user_turn_completed(context, message))
                self.assertIsInstance(instance.instructions, str)
                trusted = json.loads(
                    instance.instructions.split("Trusted session context: ", 1)[1].splitlines()[0]
                )
                self.assertEqual(trusted["reply_language"], language)
                self.assertEqual(trusted["charging_method"], method)
                self.assertEqual(self.controller.state.language, language)
        self.assertNotEqual(instance.instructions, initial_instructions)
        self.assertEqual(self.client_attempts, [])

    def test_llm_hook_records_sdk_reasoning_without_double_counting(self):
        budget = UsageBudget(permission=self.synthetic_settings.require_inference_access())
        budget.begin_case("A13-SDK-USAGE")
        instance = self.agent_type(self.controller, budget)
        usage = self.llm.CompletionUsage(
            prompt_tokens=1000, prompt_cached_tokens=200, completion_tokens=200,
            reasoning_tokens=30, total_tokens=1200,
        )
        chunk = self.llm.ChatChunk(id="A13-FAKE-CHUNK", usage=usage)
        fake_llm = FakeLLM([chunk])
        context = self.llm.ChatContext()
        context.add_message(role="user", content="Synthetic accounting fixture")
        with patch.object(
            self.agents.Agent, "session", new_callable=PropertyMock,
            return_value=SimpleNamespace(llm=fake_llm),
        ):
            generator = instance.llm_node(context, [], None)
            try:
                self.assertIs(finish_local(generator.__anext__()), chunk)
                with self.assertRaises(StopAsyncIteration):
                    finish_local(generator.__anext__())
            finally:
                finish_local(generator.aclose())

        self.assertEqual(len(fake_llm.calls), 1)
        self.assertEqual(fake_llm.calls[0]["conn_options"].max_retry, 0)
        self.assertIs(fake_llm.calls[0]["parallel_tool_calls"], False)
        self.assertEqual(budget.requests_reserved, 1)
        self.assertEqual(budget.usage_recorded, 1)
        self.assertIsNone(budget.active)
        self.assertIsNone(budget.halt_reason)
        self.assertEqual(budget.events[0]["reasoning_output_tokens"], 30)
        self.assertEqual(budget.events[0]["cached_input_tokens"], 200)
        self.assertEqual(budget.events[0]["output_tokens"], 200)
        self.assertEqual(budget.estimated_usage_usd, Decimal("0.00030"))
        self.assertEqual(self.client_attempts, [])

    def test_voice_pipeline_uses_selected_language_and_safe_session_options(self):
        import agent as project_agent

        voice_settings = replace(self.synthetic_settings, knowledge_mode="demo")
        for language, voice in (("fr", "agathe"), ("en", "athena")):
            with self.subTest(language=language):
                with patch.object(self.agents, "AgentServer", RegistrationOnlyServer):
                    server, _ = project_agent.create_server(
                        voice_settings,
                        voice_demo=True,
                        voice_language=language,
                    )

                closure = inspect.getclosurevars(server.callback).nonlocals
                reserved_inference = closure["ReservedInference"]
                session_options = []
                session_starts = []
                shutdown_callbacks = []
                session_handlers = {}

                def fake_session_init(instance, _options=session_options, **kwargs):
                    _options.append(kwargs)

                def fake_session_on(
                    instance,
                    event,
                    callback=None,
                    _handlers=session_handlers,
                ):
                    if callback is None:
                        def register(handler):
                            _handlers[event] = handler
                            return handler

                        return register
                    _handlers[event] = callback
                    return callback

                async def fake_session_start(instance, _starts=session_starts, **kwargs):
                    _starts.append(kwargs)

                async def fake_aclose(instance):
                    return None

                class FakeJobContext:
                    room = object()

                    @staticmethod
                    def add_shutdown_callback(callback, _callbacks=shutdown_callbacks):
                        _callbacks.append(callback)

                with patch.object(reserved_inference, "__init__", lambda self, budget: None), \
                     patch.object(reserved_inference, "aclose", fake_aclose), \
                     patch.object(self.agents.AgentSession, "__init__", fake_session_init), \
                     patch.object(self.agents.AgentSession, "on", fake_session_on), \
                     patch.object(self.agents.AgentSession, "start", fake_session_start), \
                     patch.object(self.agents.AgentSession, "aclose", fake_aclose), \
                     patch.dict(
                         os.environ,
                         {
                             "LIVEKIT_API_KEY": "offline-test-key",
                             "LIVEKIT_API_SECRET": "offline-test-secret",
                         },
                     ):
                    async def run_voice_callback(
                        _server=server,
                        _callbacks=shutdown_callbacks,
                    ):
                        await _server.callback(FakeJobContext())
                        await _callbacks.pop()()

                    asyncio.run(run_voice_callback())

                options = session_options[0]
                self.assertEqual(options["stt"]._opts.language, language)
                # V1.5.4: keyterms are built from every demo station + EV words.
                keyterms = options["stt"]._opts.extra_kwargs["keyterm"]
                for station in ("Franconville", "Ermont", "Sannois", "Riverside North"):
                    self.assertIn(station, keyterms)
                self.assertIn("VOLTPOINT", keyterms)
                self.assertIn("connecteur" if language == "fr" else "connector", keyterms)
                self.assertFalse(any("(DEMO)" in k for k in keyterms))
                self.assertEqual(options["stt"]._opts.fallback, [])
                self.assertEqual(options["tts"]._opts.voice, voice)
                self.assertEqual(options["tts"]._opts.language, language)
                self.assertEqual(options["tts"]._opts.fallback, [])
                self.assertEqual(options["vad"].model, "silero")
                self.assertEqual(options["turn_handling"]["interruption"]["mode"], "vad")
                self.assertIs(options["turn_handling"]["interruption"]["enabled"], True)
                self.assertEqual(options["turn_handling"]["interruption"]["min_words"], 3)
                self.assertIs(
                    options["turn_handling"]["preemptive_generation"]["enabled"],
                    False,
                )
                # 14 Dec 2026: LiveKit's larger cloud end-of-turn model by default (it falls
                # back to v1-mini); VOLTPOINT_TURN_DETECTOR=mini selects the small local model.
                self.assertEqual(
                    options["turn_handling"]["turn_detection"].model,
                    "turn-detector-v1",
                )
                self.assertEqual(options["conn_options"].max_unrecoverable_errors, 0)
                self.assertEqual(options["transcription_timeout"], 8.0)
                agent = session_starts[0]["agent"]
                self.assertEqual(agent._controller.state.language, language)
                self.assertIn("calm, friendly, professional VOLTPOINT customer-care", agent.instructions)
                self.assertIn("Normally respond in one or two short sentences", agent.instructions)
                self.assertIn("Never invent station availability", agent.instructions)
                self.assertIn("VOICE STYLE:", agent.instructions)
                self.assertIn("conversation_item_added", session_handlers)
                self.assertIn("close", session_handlers)
                self.assertEqual(self.client_attempts, [])

                class FakeUsage:
                    provider = "deepgram"
                    model = "nova-3"

                    @staticmethod
                    def model_dump(exclude=None, exclude_none=False):
                        data = {
                            "audio_duration": 1.25,
                            "provider": "deepgram",
                            "optional_value": None,
                        }
                        if exclude_none:
                            data = {
                                key: value
                                for key, value in data.items()
                                if value is not None
                            }
                        return data

                output = io.StringIO()
                with patch.object(
                    self.agents.AgentSession,
                    "usage",
                    new_callable=PropertyMock,
                    return_value=SimpleNamespace(model_usage=[FakeUsage()]),
                ), redirect_stdout(output):
                    session_handlers["conversation_item_added"](
                        SimpleNamespace(
                            item=SimpleNamespace(
                                role="user",
                                metrics={
                                    "transcription_delay": 0.1,
                                    "end_of_turn_delay": 0.2,
                                },
                            )
                        )
                    )
                    session_handlers["conversation_item_added"](
                        SimpleNamespace(
                            item=SimpleNamespace(
                                role="assistant",
                                metrics={
                                    "e2e_latency": 0.3,
                                    "llm_node_ttft": 0.15,
                                    "tts_node_ttfb": 0.08,
                                    "playback_latency": 0.02,
                                },
                            )
                        )
                    )
                    session_handlers["close"](None)
                self.assertIn("VOICE_TIMING: user", output.getvalue())
                self.assertIn("VOICE_TIMING: assistant", output.getvalue())
                self.assertIn("VOICE_USAGE_FINAL:", output.getvalue())
                self.assertIn("'audio_duration': 1.25", output.getvalue())
                self.assertNotIn("'optional_value': None", output.getvalue())
                self.assertNotIn("VOICE_USAGE:", output.getvalue())
                self.assertNotIn("customer transcript", output.getvalue())

    def test_voice_stop_and_fillers_are_handled_without_spending_llm_calls(self):
        from livekit.agents import StopResponse

        import agent as project_agent

        voice_settings = replace(self.synthetic_settings, knowledge_mode="demo")
        with patch.object(self.agents, "AgentServer", RegistrationOnlyServer):
            server, _ = project_agent.create_server(
                voice_settings,
                voice_demo=True,
                voice_language="en",
            )
        agent_type = inspect.getclosurevars(server.callback).nonlocals["CustomerCareTextAgent"]
        instance = agent_type(self.controller, UsageBudget())
        interrupt_calls = []

        async def interrupt(*, force):
            interrupt_calls.append(force)

        with patch.object(
            self.agents.Agent,
            "session",
            new_callable=PropertyMock,
            return_value=SimpleNamespace(interrupt=interrupt),
        ):
            for text in ("Please stop!", "uh...", "How do I stop charging?"):
                with self.subTest(text=text):
                    message = self.llm.ChatMessage(role="user", content=[text])
                    try:
                        finish_local(
                            instance.on_user_turn_completed(
                                self.llm.ChatContext(),
                                message,
                            )
                        )
                    except StopResponse:
                        stopped = True
                    else:
                        stopped = False

                    if text == "How do I stop charging?":
                        self.assertFalse(stopped)
                    else:
                        self.assertTrue(stopped)

        self.assertEqual(interrupt_calls, [True])
        self.assertEqual(instance._budget.requests_reserved, 0)
        self.assertIsNone(instance._budget.active)

    def test_voice_turns_get_separate_six_request_budgets_with_global_caps(self):
        from livekit.agents import StopResponse

        import agent as project_agent

        voice_settings = replace(self.synthetic_settings, knowledge_mode="demo")
        with patch.object(self.agents, "AgentServer", RegistrationOnlyServer):
            server, _ = project_agent.create_server(
                voice_settings,
                voice_demo=True,
                voice_language="en",
            )
        agent_type = inspect.getclosurevars(server.callback).nonlocals["CustomerCareTextAgent"]
        budget = UsageBudget(
            permission=self.synthetic_settings.require_inference_access(),
            limits=BudgetLimits(max_requests=20, max_cases=2),
        )
        instance = agent_type(self.controller, budget)

        for turn_number in (1, 2):
            context = self.llm.ChatContext()
            message = self.llm.ChatMessage(role="user", content=[f"Question {turn_number}"])
            finish_local(instance.on_user_turn_completed(context, message))
            self.assertEqual(budget.summary()["requests_reserved"], (turn_number - 1) * 6)

            calls_this_turn = 6 if turn_number == 1 else 1
            for _ in range(calls_this_turn):
                ticket = budget.reserve()
                budget.reconcile(ticket, {"input_tokens": 1, "output_tokens": 1})

            if turn_number == 1:
                generator = instance.llm_node(
                    self.llm.ChatContext(
                        items=[
                            self.llm.ChatMessage(
                                role="user",
                                content=["one turn is fully accounted for"],
                            )
                        ]
                    ),
                    [],
                    None,
                )

                async def confirm_generation_stops(_generator=generator):
                    with self.assertRaises(StopAsyncIteration):
                        await _generator.__anext__()

                asyncio.run(confirm_generation_stops())

        self.assertEqual(budget.requests_reserved, 7)
        self.assertEqual(budget.limits.max_requests, 20)
        self.assertEqual(budget.limits.max_requests_per_case, 6)
        self.assertEqual(budget.limits.max_cases, 2)

        with self.assertRaises(StopResponse):
            finish_local(
                instance.on_user_turn_completed(
                    self.llm.ChatContext(),
                    self.llm.ChatMessage(role="user", content=["One more"]),
                )
            )
        self.assertEqual(budget.requests_reserved, 7)

    def test_voice_mode_rejects_unsupported_language_and_care_knowledge(self):
        import agent as project_agent

        demo_settings = replace(self.synthetic_settings, knowledge_mode="demo")
        with self.assertRaises(PermissionError):
            project_agent.create_server(
                demo_settings,
                voice_demo=True,
                voice_language="de",
            )
        with self.assertRaises(PermissionError):
            project_agent.create_server(
                self.synthetic_settings,
                voice_demo=True,
                voice_language="en",
            )


if __name__ == "__main__":
    unittest.main()
