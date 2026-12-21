"""No-network customer-support journey preview (EN/FR), no models or speech costs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from voltpoint_voice_agent.support_flows import TOPICS, SyntheticSupportJourney
from voltpoint_voice_agent.adapters.mock_knowledge import demo_knowledge
from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.conversation import ConversationController
from voltpoint_voice_agent.services.knowledge import KnowledgeService
from voltpoint_voice_agent.services.station_status import StationStatusService

SAMPLE_JOURNEYS = {
    "charging_en": (
        "en", (
            "My charging won't start at Franconville",
            "Which connector is working?",
            "I need a human agent",
        ),
    ),
    "refund_en": (
        "en", (
            "I need a refund",
            "Yes please",
        ),
    ),
    "charging_fr": (
        "fr", (
            "Ma recharge ne démarre pas à Franconville",
            "Quel connecteur fonctionne ?",
            "Je veux parler à un conseiller",
        ),
    ),
}


def run_samples() -> None:
    print("SYNTHETIC SUPPORT JOURNEYS - no model calls or real customer actions")
    for title, (language, turns) in SAMPLE_JOURNEYS.items():
        journey = SyntheticSupportJourney(language)
        with KnowledgeService(demo_knowledge()) as knowledge:
            controller = ConversationController(
                knowledge, StationStatusService(demo_stations()),
                language, knowledge_mode="demo",
            )
            print("\nJOURNEY", title)
            for line in turns:
                print("CUSTOMER:", line)
                controller.observe_user_text(line)
                outcome = journey.observe(line, language=controller.state.language)
                print("ASSISTANT GUIDANCE:", outcome["message"])
                if outcome["station_lookup_recommended"]:
                    station_result = controller.dispatch(
                        "get_station_status", {"station_name": outcome["station"]}
                    )
                    journey.note_station_observation(station_result)
                    if station_result["outcome"] == "found":
                        print("SYNTHETIC STATION EVIDENCE:", json.dumps({
                            "station": station_result["station_name"],
                            "assessment": station_result["assessment"],
                            "data_fresh": station_result["data_fresh"],
                            "connectors": station_result["connectors"],
                        }, ensure_ascii=False))
                if "handover_preview" in outcome:
                    print("HANDOVER (NOT SENT):", json.dumps(outcome["handover_preview"], ensure_ascii=False))
    print("\nTOPICS:", ", ".join(TOPICS))


def interactive(language: str) -> None:
    journey = SyntheticSupportJourney(language)
    print("Synthetic local support flow, no LLM and no remote actions. /quit to exit.")
    while True:
        try:
            text = input("Customer > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("/quit", "/exit"):
            break
        if not text:
            continue
        try:
            print(json.dumps(journey.observe(text), ensure_ascii=False, indent=2))
        except ValueError:
            print("Input too long or invalid.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--lang", choices=("fr", "en"), default="en")
    args = parser.parse_args()
    if args.interactive:
        interactive(args.lang)
    else:
        run_samples()


if __name__ == "__main__":
    main()
