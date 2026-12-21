"""Step 5.3: the voice turn runs as one ordered list of named stages (agent.py _VOICE_STAGES)."""
import ast
from pathlib import Path

SRC = (Path(__file__).resolve().parents[1] / "src" / "agent.py").read_text(encoding="utf-8")


def stage_names() -> list[str]:
    for node in ast.walk(ast.parse(SRC)):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "_VOICE_STAGES" for t in node.targets):
            return [elt.value for elt in node.value.elts]
    raise AssertionError("_VOICE_STAGES not found")


def defined_methods() -> set[str]:
    return {n.name for n in ast.walk(ast.parse(SRC))
            if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef))}


def test_every_stage_exists_once_and_is_async():
    names = stage_names()
    assert len(names) == len(set(names)) == 19       # 17 Dec 2026: + _stage_transfer
    methods = defined_methods()
    assert all(n in methods for n in names)
    for n in names:
        assert f"async def {n}(self, turn) -> None:" in SRC


def test_safety_order():
    names = stage_names()
    order = names.index
    # Commands and audio checks come before anything that answers.
    assert names[0] == "_stage_overlap"
    assert order("_stage_pause_or_stop") < order("_stage_audio_dropout") < order("_stage_paris_clock")
    # The VOLTPOINT router answers before the older station shortcuts, and the budget is last.
    assert order("_stage_call_router") < order("_stage_station_question") < order("_stage_station_services")
    assert names[-1] == "_stage_new_question"
    # A goodbye closes before anything can re-read the open case (router, support flow).
    assert order("_stage_backchannel") < order("_stage_goodbye") < order("_stage_call_router")


def test_router_station_can_be_verified_for_nearby_questions():
    """14 Dec check call: "Is there a station nearby?" looped on "Which station are you at?"
    because the model never looked up Franconville. The agent now verifies the router's
    station itself: its name must resolve in the station tool and pass the call memory."""
    from datetime import timedelta
    from voltpoint_voice_agent.adapters.mock_knowledge import demo_knowledge
    from voltpoint_voice_agent.adapters.mock_station import demo_stations
    from voltpoint_voice_agent.call_router import CallRouter
    from voltpoint_voice_agent.conversation import ConversationController
    from voltpoint_voice_agent.services.knowledge import KnowledgeService
    from voltpoint_voice_agent.services.station_status import StationStatusService
    from voltpoint_voice_agent.voice_care_v15 import extended_demo_stations
    from voltpoint_voice_agent.voice_realtime_v14 import VoiceCallMemoryV14

    router = CallRouter()
    router.observe("So my charger at Franconville isn't working.")
    assert router.station is not None and router.station.demo
    with KnowledgeService(demo_knowledge()) as kb:
        controller = ConversationController(
            kb, StationStatusService(extended_demo_stations(demo_stations()),
                                     freshness_limit=timedelta(minutes=30)),
            "en", knowledge_mode="demo")
        evidence = controller.dispatch("get_station_status", {"station_name": router.station.name})
    memory = VoiceCallMemoryV14("en")             # the call memory class agent.py uses
    assert memory.remember_verified_station(evidence)
    assert memory.verified_station_identity.lower().startswith("franconville")
    assert "def _verify_router_station(self):" in SRC
    assert "or self._verify_router_station())" in SRC


def test_turn_end_wait_is_short():
    """14 Dec check call: 3-5 s before each answer; 1.8 s of it was the end-of-turn ceiling."""
    assert '"min_delay": 0.85, "max_delay": 1.2' in SRC


def test_handler_runs_the_stages_in_order():
    assert "for stage in self._VOICE_STAGES:" in SRC
    assert "await getattr(self, stage)(turn)" in SRC
    # Methods are defined in pipeline order, so the file reads top to bottom like a call.
    positions = [SRC.index(f"async def {n}(") for n in stage_names()]
    assert positions == sorted(positions)
