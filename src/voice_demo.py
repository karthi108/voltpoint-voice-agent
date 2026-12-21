"""Synthetic LiveKit voice demo. Disabled until readiness checks pass."""
import asyncio
from decimal import Decimal, InvalidOperation
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from voltpoint_voice_agent.adapters.mock_knowledge import demo_knowledge
from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.conversation import ConversationController
from voltpoint_voice_agent.services.knowledge import KnowledgeService
from voltpoint_voice_agent.services.station_status import StationStatusService
from voltpoint_voice_agent.text_prompts import conversation_instructions

LLM_MODEL = "openai/gpt-5.6-luna"
STT_MODEL = "assemblyai/universal-streaming-multilingual"
TTS_MODEL = "fishaudio/s2.1-pro"
MAX_SECONDS = 180
MIN_FREE_CREDIT_USD = Decimal("0.50")

# These are operator assertions, not automatic proof of approval or balance.
# These are operator assertions, not automatic verification.
REQUIRED_FLAGS = (
    "VOICE_DEMO_ENABLED",
    "SYNTHETIC_AUDIO_PROCESSING_APPROVED",
    "LIVEKIT_SDK_SETUP_VERIFIED",
    "FREE_PLAN_VERIFIED",
    "OBSERVABILITY_OFF_VERIFIED",
)


def is_true(values, name):
    return values.get(name, "").strip().lower() == "true"


def validate_settings(values):
    if not all(is_true(values, name) for name in REQUIRED_FLAGS):
        raise PermissionError(
            "Voice demo blocked: readiness approvals are incomplete."
        )

    language = values.get("VOICE_LANGUAGE", "fr").strip().lower()
    if language not in ("fr", "en"):
        raise ValueError("VOICE_LANGUAGE must be fr or en.")

    route_verified = is_true(values, "INFERENCE_ROUTE_VERIFIED")
    route_accepted = is_true(
        values, "UNKNOWN_INFERENCE_REGION_ACCEPTED_FOR_SYNTHETIC_TEST"
    )
    if not (route_verified or route_accepted):
        raise PermissionError(
            "Voice demo blocked: inference region is unverified."
        )

    try:
        credit = Decimal(values.get("VERIFIED_FREE_CREDIT_USD", "0"))
    except InvalidOperation:
        raise ValueError("Invalid verified credit amount.") from None

    credit_verified = credit.is_finite() and credit >= MIN_FREE_CREDIT_USD
    credit_accepted = is_true(
        values, "UNKNOWN_CREDIT_ACCEPTED_FOR_SYNTHETIC_TEST"
    )
    if not (credit_verified or credit_accepted):
        raise PermissionError(
            "Voice demo blocked: available free credit is unverified."
        )

    return language


def check_offline():
    with KnowledgeService(demo_knowledge()) as knowledge:
        controller = ConversationController(
            knowledge,
            StationStatusService(demo_stations()),
            knowledge_mode="demo",
        )

        french = controller.dispatch("search_knowledge_base", {"query": "aide"})
        controller.observe_user_text("/lang en")
        english = controller.dispatch("search_knowledge_base", {"query": "help"})
        station = controller.dispatch(
            "get_station_status",
            {"station_name": "Franconville"},
        )

        if (
            french.get("entry_id") != "DEMO-KB-HELP"
            or english.get("reply_language") != "en"
            or station.get("is_synthetic") is not True
        ):
            raise RuntimeError("Offline check failed.")

        print("OFFLINE CHECK PASSED — synthetic FR/EN FAQ and mock station.")
        print("No voice session or model request was started.")


def create_server(settings):
    # Check readiness before importing or initializing the provider SDK.
    language = validate_settings(settings)

    from livekit import agents
    from livekit.agents import Agent, AgentServer, AgentSession, APIConnectOptions
    from livekit.agents import RunContext, function_tool, inference, room_io

    used = False
    server = AgentServer()

    class DemoAgent(Agent):
        def __init__(self, controller):
            self.controller = controller
            super().__init__(
                instructions=conversation_instructions(
                    language,
                    knowledge_mode="demo",
                )
            )

        @function_tool()
        async def search_knowledge_base(self, context: RunContext, query: str):
            """Search fictional demo FAQs, not real customer policies."""
            return self.controller.dispatch(
                "search_knowledge_base",
                {"query": query},
            )

        @function_tool()
        async def get_station_status(self, context: RunContext, station_name: str):
            """Read fictional demo station observations."""
            return self.controller.dispatch(
                "get_station_status",
                {"station_name": station_name},
            )

    @server.rtc_session(agent_name="voltpoint-synthetic-voice-demo")
    async def demo_entrypoint(ctx):
        nonlocal used

        if used:
            print("A voice session was already used; a new approval is required.")
            return

        used = True
        knowledge = KnowledgeService(demo_knowledge())
        controller = ConversationController(
            knowledge,
            StationStatusService(demo_stations()),
            language,
            knowledge_mode="demo",
        )

        model = None
        speech_to_text = None
        text_to_speech = None
        session = None

        try:
            model = inference.LLM(
            	model=LLM_MODEL,
            )

            speech_to_text = inference.STT(
                model=STT_MODEL,
                language="multi",
                conn_options=APIConnectOptions(max_retry=0),
            )

            text_to_speech = inference.TTS(
                model=TTS_MODEL,
                voice="ee363030f5528b079a5de2df24b10608",
                conn_options=APIConnectOptions(max_retry=0),
            )

            session = AgentSession(
                stt=speech_to_text,
                llm=model,
                tts=text_to_speech,
                preemptive_generation=False,
                max_tool_steps=3,
            )

            @session.on("session_usage_updated")
            def on_usage(event):
                for usage in event.usage.model_usage:
                    if getattr(usage, "type", "") == "llm_usage":
                        print(
                            "Usage (cumulative):",
                            "input tokens", usage.input_tokens,
                            "output tokens", usage.output_tokens,
                        )

            async with asyncio.timeout(MAX_SECONDS):
                await session.start(
                    agent=DemoAgent(controller),
                    room=ctx.room,
                    room_options=room_io.RoomOptions(
                        audio_input=True,
                        audio_output=True,
                    ),
                    record=False,
                )

                print("Synthetic voice demo active. Speak only fictional content.")
                await asyncio.sleep(MAX_SECONDS)

        except TimeoutError:
            print("Voice demo time limit reached.")

        finally:
            try:
                if session is not None:
                    await session.aclose()
            finally:
                try:
                    if text_to_speech is not None:
                        await text_to_speech.aclose()
                finally:
                    try:
                        if speech_to_text is not None:
                            await speech_to_text.aclose()
                    finally:
                        try:
                            if model is not None:
                                await model.aclose()
                        finally:
                            knowledge.close()

    return server, agents


def main():
    if sys.argv[1:] == ["--check"]:
        check_offline()
        return 0

    if sys.argv[1:] != ["console"]:
        print("Usage: voice_demo.py --check OR voice_demo.py console")
        return 2

    try:
        server, agents = create_server(os.environ)
    except (PermissionError, ValueError) as error:
        print(str(error))
        return 2

    agents.cli.run_app(server)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())