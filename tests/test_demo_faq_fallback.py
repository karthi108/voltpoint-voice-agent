import pytest

from voltpoint_voice_agent.adapters.mock_knowledge import demo_knowledge
from voltpoint_voice_agent.knowledge_models import KnowledgeEntry, KnowledgeText
from voltpoint_voice_agent.services.knowledge import KnowledgeService

from datetime import timedelta
from voltpoint_voice_agent.conversation import ConversationController
from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.services.station_status import StationStatusService

def test_demo_sources_with_extra_descriptors():
    with KnowledgeService(demo_knowledge()) as kb:
        result = kb.search(
            "sources des informations de démonstration références synthétiques",
            "fr",
        )

    assert result.outcome == "found"
    assert result.entries[0].entry_id == "DEMO-KB-SOURCES"


@pytest.mark.parametrize("query", [
    "remboursement recharge échouée",
    "sources informations remboursement recharge",
])
def test_unsupported_questions_remain_not_found(query):
    with KnowledgeService(demo_knowledge()) as kb:
        result = kb.search(query, "fr")

    assert result.outcome == "not_found"


def test_ambiguous_demo_matches_are_not_guessed():
    entries = tuple(
        KnowledgeEntry(
            f"DEMO-KB-{name}",
            f"synthetic://demo-knowledge/{name.lower()}",
            KnowledgeText("Question test", "Réponse test"),
            KnowledgeText("Test question", "Test answer"),
            ("alpha", "beta"),
        )
        for name in ("ONE", "TWO")
    )

    with KnowledgeService(entries) as kb:
        result = kb.search("alpha beta références", "fr")

    assert result.outcome == "ambiguous"
    assert len(result.entries) == 2

def test_plural_french_demo_sources():
    with KnowledgeService(demo_knowledge()) as kb:
        result = kb.search(
            "quelles sont les sources des informations de demonstrations",
            "fr",
        )
    assert result.outcome == "found"
    assert result.entries[0].entry_id == "DEMO-KB-SOURCES"


def test_demo_controller_grounding_and_refusal():
    with KnowledgeService(demo_knowledge()) as kb:
        controller = ConversationController(
            kb,
            StationStatusService(
                demo_stations(),
                freshness_limit=timedelta(minutes=10),
            ),
            "fr",
            knowledge_mode="demo",
        )

        found = controller.dispatch(
            "search_knowledge_base",
            {"query": "sources des informations de demonstrations"},
        )

        missing = controller.dispatch(
            "search_knowledge_base",
            {"query": "remboursement recharge échouée"},
        )

    assert found["outcome"] == "found"
    assert found["entry_id"] == "DEMO-KB-SOURCES"
    assert found["is_synthetic"] is True
    assert found["source_url"] == "synthetic://demo-knowledge/sources"
    assert missing["outcome"] == "not_found"