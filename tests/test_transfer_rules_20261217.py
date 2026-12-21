"""17 Dec 2026: handover to a human by the Notion playbook (KBC-46), simulated (no phone line).

the project manager confirmed NOC transfers live to Care, France only; an external vendor's transfer isn't live yet.
"""
from datetime import datetime, timezone
from pathlib import Path

import pytest

from voltpoint_voice_agent.backend import DummyVoltPointBackend
from voltpoint_voice_agent.call_case import build_call_record
from voltpoint_voice_agent.call_reasons import classify
from voltpoint_voice_agent.call_router import CallRouter
from voltpoint_voice_agent.transfer_rules import decide_transfer, transfer_target, transfer_trigger

DAY = datetime(2026, 12, 17, 9, 0, tzinfo=timezone.utc)      # 10:00 in Paris
NIGHT = datetime(2026, 12, 17, 2, 0, tzinfo=timezone.utc)    # 03:00 in Paris
LATE = datetime(2026, 12, 17, 22, 30, tzinfo=timezone.utc)   # 23:30 in Paris
AGENT_SRC = (Path(__file__).resolve().parents[1] / "src" / "agent.py").read_text(encoding="utf-8")


def trigger(text):
    reason = classify(text)
    return transfer_trigger(text, reason.code if reason else None)


@pytest.mark.parametrize("text, expected", [
    ("There's smoke coming out of the charger", "danger"),
    ("Il y a de la fumée sur la borne", "danger"),
    ("Someone stole the cable, the cable was stolen", "stolen_cable_or_damage"),
    ("Le câble a été volé", "stolen_cable_or_damage"),
    ("A car crashed into the charger", "stolen_cable_or_damage"),
    ("Autocharge charged my account for someone else's session", "autocharge_billing"),
    ("Can I speak to a real person?", "human_requested"),
    ("I want to talk to an advisor", "human_requested"),
    ("Je veux parler à un conseiller", "human_requested"),
])
def test_playbook_reasons_trigger_a_handover(text, expected):
    assert trigger(text) == expected


@pytest.mark.parametrize("text", [
    "Is there a charger free at Franconville?",
    "My charger is not working",                 # L2 fault: a Salesforce case, not a live transfer
    "How much does it cost?",
    "I want a refund",                            # Care decides refunds in writing (KBC-46)
])
def test_other_questions_are_not_transfers(text):
    assert trigger(text) is None


def test_noc_target_transfers_in_france_day_and_night():
    for now in (DAY, NIGHT):
        d = decide_transfer("human_requested", country="FR", now=now, target="noc")
        assert d.action == "transfer" and d.target == "noc"


def test_care_target_follows_care_hours():
    assert decide_transfer("stolen_cable_or_damage", country="FR", now=DAY, target="care").action == "transfer"
    for now in (NIGHT, LATE):
        d = decide_transfer("stolen_cable_or_damage", country="FR", now=now, target="care")
        assert d.action == "case" and "8 am" in d.say


@pytest.mark.parametrize("country", ["BE", "ES", "IT"])
def test_no_live_transfer_outside_france(country):
    d = decide_transfer("human_requested", country=country, now=DAY, target="noc")
    assert d.action == "case" and "can't transfer calls for this country" in d.say


def test_danger_always_gives_safety_first_even_abroad_at_night():
    d = decide_transfer("danger", country="BE", now=NIGHT, target="care")
    assert d.say.startswith("Please move away from the charger, and call 112")
    fr = decide_transfer("danger", country="FR", now=DAY, language="fr", target="noc")
    assert fr.say.startswith("Éloignez-vous de la borne et appelez le 112")


def test_never_claims_a_real_transfer():
    d = decide_transfer("human_requested", country="FR", now=DAY, target="noc")
    assert "can't transfer calls yet" in d.say and d.simulated
    assert d.record(DAY)["call_transferred"] is False
    fr = decide_transfer("human_requested", country="FR", now=DAY, language="fr", target="noc")
    assert "ne peut pas encore transférer" in fr.say


def test_target_setting_defaults_to_noc():
    assert transfer_target({}) == "noc"
    assert transfer_target({"VOLTPOINT_TRANSFER_TARGET": "care"}) == "care"
    assert transfer_target({"VOLTPOINT_TRANSFER_TARGET": "salesforce"}) == "noc"


def test_call_record_keeps_the_handover():
    r = CallRouter(DummyVoltPointBackend(clock=lambda: DAY), clock=lambda: DAY)
    r.observe("The cable was stolen at Taverny")
    d = decide_transfer("stolen_cable_or_damage", country="FR", now=DAY, target="noc")
    rec = build_call_record(r, now=DAY, transfer=d, transfer_at=DAY)
    assert rec.aircall_tags["outcome"] == "Escalated"
    assert rec.transfer["trigger"] == "stolen_cable_or_damage" and rec.transfer["call_transferred"] is False
    assert "câble volé" in rec.salesforce_case["handoff_brief_fr"]


def test_human_request_alone_is_escalated_not_success():
    r = CallRouter(DummyVoltPointBackend(clock=lambda: DAY), clock=lambda: DAY)
    r.observe("Can I speak to a real person?")
    d = decide_transfer("human_requested", country="FR", now=DAY, target="noc")
    rec = build_call_record(r, now=DAY, transfer=d)
    assert rec.aircall_tags["outcome"] == "Escalated" and rec.salesforce_case is not None


def test_agent_runs_the_transfer_stage_after_the_router():
    stages = AGENT_SRC.index("_VOICE_STAGES = (")
    order = AGENT_SRC[stages:AGENT_SRC.index("\n        )", stages)]
    assert order.index('"_stage_call_router"') < order.index('"_stage_transfer"') < order.index('"_stage_care_flows"')
    assert "transfer=getattr(agent_instance, \"_transfer\", None)" in AGENT_SRC
