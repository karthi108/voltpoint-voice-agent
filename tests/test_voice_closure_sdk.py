"""Installed-SDK *offline* integration test: no clients, calls, audio or network.

The real Windows environment has livekit-agents installed. If the optional SDK
is absent in a source-only review environment, this file is skipped. A green
Windows test result exercises the actual Agent hook with a fake session.
"""
import importlib.metadata
import io
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from voltpoint_voice_agent.adapters.mock_knowledge import demo_knowledge
from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.config import Settings
from voltpoint_voice_agent.conversation import ConversationController
from voltpoint_voice_agent.services.knowledge import KnowledgeService
from voltpoint_voice_agent.services.station_status import StationStatusService
from voltpoint_voice_agent.usage_budget import UsageBudget


class RegistrationOnlyServer:
    def __init__(self):
        self.callback = None

    def rtc_session(self, *, agent_name):
        def decorator(callback):
            self.callback = callback
            return callback
        return decorator


def run_immediate(awaitable):
    try:
        awaitable.send(None)
    except StopIteration as exc:
        return exc.value
    else:
        awaitable.close()
        raise AssertionError("Hook made an unexpected asynchronous call")


class InstalledSDKDirectClosureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            importlib.metadata.version("livekit-agents")
        except importlib.metadata.PackageNotFoundError:
            raise unittest.SkipTest("LiveKit SDK unavailable; Windows SDK acceptance required")

        from livekit import agents
        from livekit.agents import StopResponse, llm
        import agent as project_agent

        cls.agents = agents
        cls.StopResponse = StopResponse
        cls.llm = llm

        settings = Settings(
            knowledge_mode="demo", reply_language="en",
            text_model="openai/gpt-6-luna", text_model_explicit=True,
            model_calls_enabled=True, care_processing_approved=True,
            sdk_setup_verified=True, inference_route_verified=True,
            free_plan_verified=True, available_free_credit_usd=Decimal("2.50"),
        )
        with patch.object(agents, "AgentServer", RegistrationOnlyServer):
            server, _ = project_agent.create_server(settings, voice_demo=True, voice_language="en")
        import inspect
        cls.agent_cls = inspect.getclosurevars(server.callback).nonlocals["CustomerCareTextAgent"]

    def test_session_say_and_no_model_reservation_when_budget_exhausted(self):
        with KnowledgeService(demo_knowledge()) as knowledge:
            ctrl = ConversationController(
                knowledge, StationStatusService(demo_stations()), "en", knowledge_mode="demo"
            )
            budget = UsageBudget()
            instance = self.agent_cls(ctrl, budget)
            instance._support.observe("My charger isn't working at Franconville", language="en")
            instance._voice_budget_exhausted = True
            received = []
            fake_session = SimpleNamespace(say=lambda message, **kwargs: received.append((message, kwargs)))
            turn_ctx = self.llm.ChatContext()
            message = self.llm.ChatMessage(role="user", content=["Can I speak to someone?"])
            with patch.object(
                self.agents.Agent, "session", new_callable=PropertyMock, return_value=fake_session
            ), redirect_stdout(io.StringIO()):
                with self.assertRaises(self.StopResponse):
                    run_immediate(instance.on_user_turn_completed(turn_ctx, message))
            self.assertEqual(len(received), 1)
            # V1.5.6 removed spoken "local demo" disclaimers. The scripted reply may offer a
            # summary, but must never claim a transfer happened.
            reply = received[0][0].lower()
            for claim in ("transferred", "i've connected", "i have connected", "sent to"):
                self.assertNotIn(claim, reply)
            self.assertEqual(received[0][1], {"allow_interruptions": True})
            self.assertEqual(budget.requests_reserved, 0)
            self.assertEqual(budget.usage_recorded, 0)
            self.assertFalse(instance._support.handover_preview()["transferred_to_human"])


if __name__ == "__main__":
    unittest.main()
