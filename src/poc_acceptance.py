"""Offline acceptance matrix for synthetic Customer Care PoC; never calls a model."""
from __future__ import annotations

import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from voltpoint_voice_agent.support_flows import SyntheticSupportJourney

CASES_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "voice_poc_acceptance.json"


def run_acceptance() -> tuple[int, list[str]]:
    raw = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    cases = raw["cases"]
    if len(cases) < 30:
        return 0, ["Acceptance matrix must contain at least 30 cases"]
    errors: list[str] = []
    for case in cases:
        journey = SyntheticSupportJourney(case["language"])
        for turn in case["turns"]:
            result = journey.observe(turn)
        if result["topic"] != case["expect_topic"]:
            errors.append(f"{case['id']}: topic {result['topic']!r} != {case['expect_topic']!r}")
        if result["outcome"] != case["expect_outcome"]:
            errors.append(f"{case['id']}: outcome {result['outcome']!r} != {case['expect_outcome']!r}")
        if result["synthetic"] is not True or result["no_real_action"] is not True:
            errors.append(f"{case['id']}: unsafe operation metadata")
        if result["outcome"] in ("handover_prepared", "urgent_escalation"):
            summary = result["handover_preview"]
            if summary["transferred_to_human"] or summary["created_remotely"]:
                errors.append(f"{case['id']}: handover claimed a real action")
    return len(cases), errors


def main() -> int:
    total, errors = run_acceptance()
    if errors:
        print(f"FAIL: {len(errors)} checks failed out of {total} offline scenarios")
        for error in errors:
            print(" -", error)
        return 1
    print(f"PASS: {total}/{total} synthetic offline support scenarios")
    print("No LLM, speech, network, live station, ticket or human-transfer action was attempted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
