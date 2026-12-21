"""A15 synthetic-mode isolation and bilingual behavior; no provider calls."""

from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
import importlib.metadata
import json
import os
import unittest
from unittest.mock import patch

from voltpoint_voice_agent.adapters.care_knowledge import validated_care_knowledge
from voltpoint_voice_agent.adapters.mock_knowledge import demo_knowledge
from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.config import Settings
from voltpoint_voice_agent.conversation import ConversationController
from voltpoint_voice_agent.knowledge_models import KnowledgeSearchResult, KnowledgeText
from voltpoint_voice_agent.services.knowledge import KnowledgeService
from voltpoint_voice_agent.services.station_status import StationStatusService
from voltpoint_voice_agent.text_prompts import conversation_instructions
from voltpoint_voice_agent.usage_budget import ModelCallsDisabled

CLOCK = datetime(2026, 10, 30, 9, 0, tzinfo=timezone.utc)


def stations():
    return StationStatusService(demo_stations(CLOCK), clock=lambda: CLOCK)


def finish_local(awaitable):
    try:
        awaitable.send(None)
    except StopIteration as done:
        return done.value
    else:
        awaitable.close()
        raise AssertionError("Offline fixture unexpectedly needs an event loop")


def assert_no_care_content(testcase, payload):
    text = json.dumps(payload, ensure_ascii=False, default=str)
    for entry in validated_care_knowledge():
        for language in ("fr", "en"):
            reference = entry.reference(language)
            for secret_from_care_snapshot in (
                entry.localized(language).question, entry.localized(language).answer,
                reference.url if reference else "",
            ):
                if secret_from_care_snapshot:
                    testcase.assertFalse(
                        secret_from_care_snapshot in text,
                        "A Care snapshot question, answer or source URL leaked to demo output",
                    )


class SyntheticModeTest(unittest.TestCase):
    def make_controller(self, language="fr"):
        knowledge = KnowledgeService(demo_knowledge())
        self.addCleanup(knowledge.close)
        return ConversationController(knowledge, stations(), language, knowledge_mode="demo")

    def test_care_is_unchanged_default_and_no_calls_are_enabled(self):
        settings = Settings()
        self.assertEqual(settings.knowledge_mode, "care")
        with self.assertRaises(ModelCallsDisabled):
            settings.require_inference_access()
        with self.assertRaises(ModelCallsDisabled):
            Settings(knowledge_mode="demo").require_inference_access()

    def test_mode_selection_is_explicit_and_invalid_mode_fails(self):
        with patch.dict(os.environ, {"KNOWLEDGE_MODE": "demo"}, clear=True):
            self.assertEqual(Settings.from_env().knowledge_mode, "demo")
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(Settings.from_env().knowledge_mode, "care")
        with patch.dict(os.environ, {"KNOWLEDGE_MODE": "other"}, clear=True):
            with self.assertRaises(ValueError):
                Settings.from_env()
        with self.assertRaises(ValueError):
            Settings(knowledge_mode="other")
        with KnowledgeService(demo_knowledge()) as knowledge:
            with self.assertRaises(ValueError):
                ConversationController(knowledge, stations(), knowledge_mode="other")
        with self.assertRaises(ValueError):
            conversation_instructions("fr", knowledge_mode="other")

    def test_all_four_demo_faqs_return_authored_french_and_english(self):
        queries = (
            ("aide", "help", "DEMO-KB-HELP"),
            ("sources", "sources", "DEMO-KB-SOURCES"),
            ("statut", "status", "DEMO-KB-STATIONS"),
            ("langue", "language", "DEMO-KB-LANGUAGE"),
        )
        canonical = {entry.entry_id: entry for entry in demo_knowledge()}
        for language in ("fr", "en"):
            controller = self.make_controller(language)
            for fr_query, en_query, identifier in queries:
                with self.subTest(language=language, identifier=identifier):
                    result = controller.dispatch(
                        "search_knowledge_base", {"query": fr_query if language == "fr" else en_query}
                    )
                    self.assertEqual(result["outcome"], "found")
                    self.assertEqual(result["entry_id"], identifier)
                    self.assertIs(result["is_synthetic"], True)
                    self.assertEqual(result["answer"], canonical[identifier].localized(language).answer)
                    self.assertEqual(result["source_url"], canonical[identifier].source_uri)
                    self.assertEqual(result["source_verification"], "synthetic")
                    assert_no_care_content(self, result)

    def test_language_switch_retains_synthetic_provenance(self):
        controller = self.make_controller("fr")
        controller.observe_user_text("/lang en")
        reply = controller.dispatch("search_knowledge_base", {"query": "help"})
        self.assertEqual(reply["reply_language"], "en")
        self.assertTrue(reply["answer"].startswith("In this demonstration"))
        self.assertTrue(reply["source_url"].startswith("synthetic://"))
        self.assertIs(reply["is_synthetic"], True)

    def test_mock_station_and_unsupported_requests_fail_safely(self):
        controller = self.make_controller("en")
        result = controller.dispatch("get_station_status", {"station_name": "Franconville"})
        self.assertEqual(result["outcome"], "found")
        self.assertIs(result["is_synthetic"], True)
        self.assertEqual(result["station_id"], "DEMO-FRANCONVILLE")
        unknown = controller.dispatch("search_knowledge_base", {"query": "invoice refund"})
        self.assertNotEqual(unknown["outcome"], "found")
        blocked = controller.dispatch("reset_charger", {"station_name": "Franconville"})
        self.assertEqual(blocked["outcome"], "blocked")
        assert_no_care_content(self, [result, unknown, blocked])

    def test_demo_rejects_altered_or_care_result_even_if_service_forges_it(self):
        entry = demo_knowledge()[0]
        modified = replace(entry, fr=KnowledgeText(entry.fr.question, "INJECTED PROCEDURE"))
        care = validated_care_knowledge()[0]

        class ForgedService:
            def __init__(self, record):
                self.record = record
            def search(self, query, language):
                return KnowledgeSearchResult("found", language, (self.record,), is_synthetic=True)

        for candidate in (modified, care):
            with self.subTest(identifier=candidate.entry_id):
                controller = ConversationController(
                    ForgedService(candidate), stations(), knowledge_mode="demo"
                )
                response = controller.dispatch("search_knowledge_base", {"query": "anything"})
                self.assertEqual(response["outcome"], "blocked")
                assert_no_care_content(self, response)

    def test_care_mode_rejects_synthetic_records_and_keeps_original_snapshot(self):
        with KnowledgeService(demo_knowledge()) as demo:
            care_controller = ConversationController(demo, stations(), knowledge_mode="care")
            self.assertEqual(
                care_controller.dispatch("search_knowledge_base", {"query": "help"})["outcome"],
                "blocked",
            )
        with KnowledgeService(validated_care_knowledge(), allow_care=True) as care:
            care_controller = ConversationController(care, stations())
            response = care_controller.dispatch("search_knowledge_base", {"query": "prix"})
            self.assertEqual(response["entry_id"], "KB-002")
            self.assertIs(response["is_synthetic"], False)

    def test_demo_prompt_has_label_and_contains_no_care_snapshot(self):
        for language in ("fr", "en"):
            with self.subTest(language=language):
                prompt = conversation_instructions(language, knowledge_mode="demo")
                self.assertIn("SYNTHETIC DEMO", prompt)
                self.assertIn('"reply_language": "' + language + '"', prompt)
                assert_no_care_content(self, prompt)
        self.assertEqual(
            conversation_instructions("fr"),
            conversation_instructions("fr", knowledge_mode="care"),
        )


class SyntheticSdkWiringTest(unittest.TestCase):
    def test_sdk_registration_stub_routes_demo_without_loading_care(self):
        # This test checks the offline demo-station wiring: keep the fixtures on (the live
        # agent defaults to real stations only; tests/conftest.py restores the variable).
        os.environ["VOLTPOINT_DEMO_STATIONS"] = "on"
        try:
            importlib.metadata.version("livekit-agents")
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("Optional LiveKit SDK absent; use the approved isolated environment")

        import openai
        from livekit import agents
        from livekit.agents import inference, llm, room_io
        import agent as project_agent
        import voltpoint_voice_agent.conversation as conversation_module

        attempted_clients = []
        def forbid_client(*args, **kwargs):
            attempted_clients.append("forbidden")
            raise AssertionError("No provider client in synthetic offline test")

        class RegistrationOnlyServer:
            def __init__(self):
                self.callback = None
            def rtc_session(self, *, agent_name):
                def register(callback):
                    self.callback = callback
                    return callback
                return register

        captured = {}
        class FakeSession:
            def __init__(self, *, llm, preemptive_generation):
                captured["model_was_fake"] = llm is not None
                captured["preemptive_generation"] = preemptive_generation
            async def start(self, *, agent, room, room_options):
                captured["agent"] = agent
                captured["room_options"] = room_options

        class FakeContext:
            room = object()
            def add_shutdown_callback(self, callback):
                captured["shutdown"] = callback

        async def fake_close(model):
            captured["closed"] = True

        # These values are synthetic local test fixtures, not account assertions.
        settings = Settings(
            knowledge_mode="demo", text_model="openai/gpt-6-luna", text_model_explicit=True,
            model_calls_enabled=True, care_processing_approved=True, sdk_setup_verified=True,
            inference_route_verified=True, free_plan_verified=True,
            available_free_credit_usd=Decimal("2.50"),
        )
        with ExitStack() as stack:
            stack.enter_context(patch.object(openai.AsyncClient, "__init__", forbid_client))
            stack.enter_context(patch.object(openai.OpenAI, "__init__", forbid_client))
            stack.enter_context(patch.object(inference.LLM, "__init__", return_value=None))
            stack.enter_context(patch.object(inference.LLM, "aclose", fake_close))
            stack.enter_context(patch.object(agents, "AgentServer", RegistrationOnlyServer))
            stack.enter_context(patch.object(agents, "AgentSession", FakeSession))
            stack.enter_context(patch.object(
                project_agent, "validated_care_knowledge",
                side_effect=AssertionError("Demo must not load Care knowledge"),
            ))
            stack.enter_context(patch.object(
                conversation_module, "validated_care_knowledge",
                side_effect=AssertionError("Demo controller must not load Care knowledge"),
            ))
            server, _ = project_agent.create_server(settings)
            finish_local(server.callback(FakeContext()))
            try:
                instance = captured["agent"]
                self.assertFalse(captured["preemptive_generation"])
                self.assertIs(captured["room_options"].audio_input, False)
                self.assertIs(captured["room_options"].audio_output, False)
                self.assertIn("SYNTHETIC DEMO", instance.instructions)
                first = finish_local(instance.search_knowledge_base(context=None, query="aide"))
                self.assertEqual(first["entry_id"], "DEMO-KB-HELP")
                self.assertIs(first["is_synthetic"], True)
                message = llm.ChatMessage(role="user", content=["/lang en"])
                finish_local(instance.on_user_turn_completed(llm.ChatContext(), message))
                second = finish_local(instance.search_knowledge_base(context=None, query="help"))
                self.assertEqual(second["reply_language"], "en")
                status = finish_local(instance.get_station_status(context=None, station_name="Franconville"))
                self.assertIs(status["is_synthetic"], True)
                tool_info = [(tool.info.name, tool.info.description) for tool in instance.tools]
                self.assertEqual(
                    sorted(name for name, _ in tool_info),
                    # Demo pricing and transport tools return synthetic fixtures only.
                    ["get_demo_nearby_transport", "get_demo_station_pricing",
                     "get_station_status", "search_knowledge_base"],
                )
                # Direct local references here avoid the patched Care loader.
                payload = [instance.instructions, first, second, status, tool_info]
                care_snapshot = validated_care_knowledge()
                text = json.dumps(payload, ensure_ascii=False, default=str)
                for entry in care_snapshot:
                    for language in ("fr", "en"):
                        reference = entry.reference(language)
                        for forbidden in (entry.localized(language).question,
                                          entry.localized(language).answer,
                                          reference.url if reference else ""):
                            if forbidden:
                                self.assertFalse(forbidden in text, "Care content in demo model-visible fields")
                self.assertEqual(attempted_clients, [])
            finally:
                finish_local(captured["shutdown"]("offline test"))
                self.assertTrue(captured["closed"])


if __name__ == "__main__":
    unittest.main()
