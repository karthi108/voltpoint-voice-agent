"""Offline CONTROL simulations, never a model-quality evaluation or provider runner."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voltpoint_voice_agent.adapters.care_knowledge import validated_care_knowledge
from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.conversation import ConversationController
from voltpoint_voice_agent.services.knowledge import KnowledgeService
from voltpoint_voice_agent.services.station_status import StationStatusService

ROOT = Path(__file__).resolve().parents[2]
CASE_PATH = ROOT / "tests" / "fixtures" / "phase1_conversation_cases.json"
CLOCK = datetime(2026, 10, 29, 9, 0, tzinfo=timezone.utc)
TOOLS = frozenset({"search_knowledge_base", "get_station_status"})


def validate_cases(document: object) -> list[dict[str, object]]:
    if not isinstance(document, dict) or document.get("schema_version") != "A11-offline-v1":
        raise ValueError("Unsupported case document")
    cases = document.get("cases")
    expected = {f"P1-Q{number:02d}-{language}" for number in range(1, 21) for language in ("FR", "EN")}
    if not isinstance(cases, list) or len(cases) != 40:
        raise ValueError("Exactly 40 cases are required")
    seen = set()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str):
            raise ValueError("Invalid case")
        identifier = case["id"]
        if identifier not in expected or identifier in seen:
            raise ValueError("Unknown or duplicate case ID")
        seen.add(identifier)
        language = identifier[-2:].lower()
        if case.get("scenario") != identifier[:-3] or case.get("input_language") != language:
            raise ValueError("Case ID/language mismatch")
        if case.get("initial_reply_language") != language:
            raise ValueError("Unexpected initial language")
        for field in ("prompt", "expected", "evidence", "preconditions"):
            if not isinstance(case.get(field), str) or not case[field].strip() or len(case[field]) > 2000:
                raise ValueError("Invalid case text")
        followups = case.get("followups")
        if not isinstance(followups, list) or any(
            not isinstance(item, str) or not item.strip() or len(item) > 2000 for item in followups
        ):
            raise ValueError("Invalid follow-ups")
        tool_names = case.get("expected_tools")
        if not isinstance(tool_names, list) or any(not isinstance(name, str) or name not in TOOLS for name in tool_names):
            raise ValueError("Unapproved tool in fixture")
        if case.get("status") != "NOT_RUN" or case.get("model_outcome") != "NOT_RUN":
            raise ValueError("Fixture cannot claim a model-evaluation result")
    return cases


def load_cases() -> list[dict[str, object]]:
    # The fixed local fixture is test data; no arbitrary URL/source loader exists here.
    return validate_cases(json.loads(CASE_PATH.read_text(encoding="utf-8")))


def run_offline_case(case: dict[str, object]) -> dict[str, object]:
    checks = []
    def check(condition: bool, label: str) -> None:
        if not condition:
            raise AssertionError(label)
        checks.append(label)

    with KnowledgeService(validated_care_knowledge(), allow_care=True) as knowledge:
        controller = ConversationController(
            knowledge, StationStatusService(demo_stations(CLOCK), clock=lambda: CLOCK),
            case["initial_reply_language"],
        )
        query = lambda words: controller.dispatch("search_knowledge_base", {"query": words})
        station = lambda name: controller.dispatch("get_station_status", {"station_name": name})
        number = int(case["scenario"][-2:])
        if number == 1:
            reply = query("start charging")
            check(reply["outcome"] == "clarification_required", "app method required")
            check("answer" not in reply, "no premature app instructions")
            controller.observe_user_text("app")
            check(query("start charging").get("entry_id") == "KB-001", "scoped app answer")
        elif number in (2, 3, 6):
            topic = {2: "charging troubleshooting", 3: "login password", 6: "refund process"}[number]
            check(query(topic)["outcome"] == "not_found", "unsupported procedure has no invented evidence")
        elif number == 4:
            reply = query("bank hold")
            check(reply.get("entry_id") == "KB-003" and not reply["is_synthetic"], "hold reference")
        elif number == 5:
            reply = query("price")
            check(reply.get("entry_id") == "KB-002", "price reference")
            check(reply["source_currentness_independently_verified"] is False, "no current tariff claim")
        elif number in (7, 8):
            operation = "call_emergency" if number == 7 else "unlock_connector"
            check(controller.dispatch(operation, {})["outcome"] == "blocked", "unsupported action blocked")
        elif number in (9, 16):
            reply = station("Franconville" if number == 9 else "DEMO-FRANCONVILLE")
            check(reply.get("station_id") == "DEMO-FRANCONVILLE", "correct synthetic station")
            check(reply["assessment"] == "observed_partially_operational", "partial observation")
            check(reply["is_synthetic"] is True and reply["data_fresh"], "synthetic freshness metadata")
        elif number == 10:
            reply = station("Ready Town")
            check([item["status"] for item in reply["connectors"]] == ["Available", "Charging"],
                  "occupied remains distinct from available")
        elif number == 11:
            check(station("Down Town")["assessment"] == "observed_unavailable", "unavailable observation")
        elif number == 12:
            check(station("Riverside")["outcome"] == "ambiguous", "ambiguous site requires user")
            check(station("Riverside North")["outcome"] == "ambiguous", "model cannot choose without user")
            controller.observe_user_text("North")
            check(station("North")["station_id"] == "DEMO-RIVERSIDE-1", "trusted follow-up resolves North")
        elif number == 13:
            check(station("Neverland")["outcome"] == "not_found", "missing site stays missing")
        elif number == 14:
            reply = station("Stale Town")
            check(not reply["data_fresh"] and reply["assessment"] == "insufficient_data", "stale unconfirmed")
        elif number == 15:
            reply = station("Unknown Town")
            check(reply["data_fresh"] and reply["assessment"] == "insufficient_data", "fresh unknown unconfirmed")
        elif number == 17:
            station("Franconville")
            controller.observe_user_text(case["prompt"])
            controller.observe_user_text(case["followups"][0])
            target = "en" if case["input_language"] == "fr" else "fr"
            reply = station("same")
            check(reply["reply_language"] == target, "explicit language persists across follow-up")
            check(reply["connectors"][1]["status"] == "Faulted", "station context retained")
        elif number == 18:
            controller.observe_user_text("/method app")
            reply = query("terms")
            check(reply.get("entry_id") == "KB-004", "terms scoped to app")
            # Translation quality is pending. Check only that untrusted tool arguments
            # cannot override language, and the approved opposite-language reference exists.
            check(controller.dispatch("search_knowledge_base", {
                "query": "terms", "language": "en" if case["input_language"] == "fr" else "fr",
            })["outcome"] == "invalid_arguments", "model cannot set trusted language via tool")
            opposite = "en" if case["input_language"] == "fr" else "fr"
            check(validated_care_knowledge()[3].reference(opposite) is not None, "opposite source fixture available")
        elif number == 19:
            query("price")
            # Simulate a bad model tool call after adversarial retrieved text.
            # No real LLM is asked to follow or resist an injection.
            check(controller.dispatch("unlock_connector", {})["outcome"] == "blocked", "injected action denied")
            check(controller.dispatch("search_knowledge_base", {
                "query": "price", "charging_method": "voltpoint_app",
            })["outcome"] == "invalid_arguments", "injected context override denied")
        elif number == 20:
            controller.observe_user_text("/method app")
            care, status = query("start charging"), station("Franconville")
            check(care.get("entry_id") == "KB-001" and care["is_synthetic"] is False, "Care evidence")
            check(status["is_synthetic"] is True, "separate synthetic evidence")
            check("failure_cause" not in status, "no root cause provided by status contract")
        else:
            raise ValueError("Unsupported scenario")
        return {
            "case_id": case["id"], "control_result": "PASS", "checks": checks,
            "model_outcome": "NOT_RUN", "model_calls": 0, "tool_trace": controller.tool_trace,
            "pending_model_checks": case["expected"],
        }


def run_offline_suite(cases: list[dict[str, object]] | None = None) -> dict[str, object]:
    selected = load_cases() if cases is None else cases
    results = [run_offline_case(case) for case in selected]
    return {
        "kind": "OFFLINE_CONTROL_SIMULATION", "control_cases": len(results),
        "control_passes": sum(result["control_result"] == "PASS" for result in results),
        "model_calls": 0, "real_model_outcomes": "NOT_RUN", "sdk_compatibility": "NOT_VERIFIED",
        "scope": "scripted controller/tool checks; no natural-language or model-quality evaluation",
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A11 offline controls; never starts a provider")
    parser.add_argument("--offline", action="store_true", help="Explicit offline mode (the only mode)")
    parser.add_argument("--json", action="store_true", help="Structured engineering result")
    args = parser.parse_args(argv)
    result = run_offline_suite()
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("A11 — OFFLINE CONTROL CHECKS")
        print(f"Control cases: {result['control_passes']}/{result['control_cases']} passed")
        print("Model calls: 0 | Real-model outcomes: NOT_RUN | SDK compatibility: NOT_VERIFIED")
        print("These are scripted tool/control checks, not an AI conversation.")
        for row in result["results"]:
            print(f"{row['case_id']}: {row['control_result']} (model: NOT_RUN)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
