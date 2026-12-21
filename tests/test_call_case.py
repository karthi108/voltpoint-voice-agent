"""Step 4: post-call record — Aircall tags (KBC-41 rules) and the Salesforce case when escalated."""
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

from voltpoint_voice_agent.backend import DummyVoltPointBackend
from voltpoint_voice_agent.call_case import build_call_record, mask_digits, save_record
from voltpoint_voice_agent.call_router import CallRouter

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
AGENT_SRC = (Path(__file__).resolve().parents[1] / "src" / "agent.py").read_text(encoding="utf-8")
TAGS = {"customer_type", "customer_type_verified", "station", "outcome", "call_reason"}


def call(*lines, station=None, caller=None, support=None, care=None):
    r = CallRouter(DummyVoltPointBackend(clock=lambda: NOW), clock=lambda: NOW)
    if caller:
        r.identify_caller_id(caller)
    for line in lines:
        r.observe(line, station=station)
    return build_call_record(r, support_state=support, care=care, now=NOW)


# --- outcome rules (KBC-41) -----------------------------------------------------------

def test_faulted_connector_call_is_escalated_with_a_case():
    rec = call("My charger isn't working", "It's connector two", station="Franconville (DEMO)",
               support=SimpleNamespace(connector="2", urgent=False, requested_human=False,
                                       checks_reported=("cable checked",), attempted_connectors=("2",)))
    tags = rec.aircall_tags
    assert set(tags) == TAGS
    assert tags["outcome"] == "Escalated" and tags["station"] == "Franconville"
    assert tags["call_reason"] == "1.9 START - Charger faulted"
    case = rec.salesforce_case
    assert case["priority"] == "High" and case["assigned_team"] == "Care VOLTPOINT"
    assert case["sent_to_salesforce"] is False
    brief = case["handoff_brief_fr"]
    assert "Station : Franconville, connecteur signalé 2" in brief
    assert "2: Faulted (GroundFailure)" in brief and "MAINT-DUMMY-0001" in brief
    assert "Déjà essayé par le conducteur : cable checked, connecteur 2" in brief
    assert "niveau L2/L3" in brief


def test_caller_confirms_fix_is_success_without_case():
    rec = call("The app won't start the charge", "Okay, it's charging now, thanks", station="Franconville (DEMO)")
    assert rec.aircall_tags["outcome"] == "SUCCESS"
    assert rec.salesforce_case is None
    assert rec.kb_articles == ["KBC-1"]
    assert rec.outcome_basis.startswith("caller confirmed")


def test_still_not_working_is_not_success():
    rec = call("The app won't start the charge", "It's still not working", station="Franconville (DEMO)")
    assert rec.aircall_tags["outcome"] == "Escalated"
    assert "unresolved" in rec.salesforce_case["handoff_brief_fr"] or "non résolu" in rec.salesforce_case["handoff_brief_fr"]


def test_information_answered_is_success():
    rec = call("Is the Provins station open at night?")
    assert rec.aircall_tags["outcome"] == "SUCCESS" and rec.salesforce_case is None
    assert rec.aircall_tags["call_reason"] == "3.1 Station Information Request"


def test_hold_question_answered_from_sessions_is_success():
    rec = call("Why do I have 49 euros blocked on my card?", "06 39 98 00 02")
    assert rec.aircall_tags["outcome"] == "SUCCESS"
    assert rec.aircall_tags["customer_type"] == "Customer B2C" and rec.aircall_tags["customer_type_verified"]
    assert rec.customer == {"id": "CUST-0002", "first_name": "Thomas", "customer_type": "Customer B2C",
                            "account_status": "active", "identity_verified": False}


def test_danger_is_urgent_even_if_caller_says_it_is_fine():
    rec = call("There's smoke coming from the charger", "C'est bon", station="Sannois",
               support=SimpleNamespace(urgent=True, requested_human=False))
    assert rec.aircall_tags["outcome"] == "Escalated"
    assert rec.salesforce_case["priority"] == "Urgent"
    assert "danger signalé" in rec.salesforce_case["handoff_brief_fr"]


def test_refund_goes_to_care():
    rec = call("I want a refund for yesterday", care=SimpleNamespace(topic="refund", handoff_prepared=True))
    assert rec.aircall_tags["outcome"] == "Escalated"
    brief = rec.salesforce_case["handoff_brief_fr"]
    assert "remboursement" in brief and "conseiller" in brief


def test_unknown_caller_number_is_escalated():
    rec = call("Why is money blocked on my card?", "07 00 00 00 00", "07 11 11 11 11")
    assert rec.aircall_tags["outcome"] == "Escalated"
    assert "compte non retrouvé" in rec.salesforce_case["handoff_brief_fr"]


def test_empty_call_is_fail():
    rec = call("Hello?", "Okay")
    assert rec.aircall_tags == {"customer_type": "Customer B2C", "customer_type_verified": False,
                                "station": "Station undefined", "outcome": "FAIL",
                                "call_reason": "6 Other / Invalid"}
    assert rec.salesforce_case is None


def test_most_severe_reason_is_the_aircall_reason():
    rec = call("What are the prices at Lyon?", "Also my cable is stuck", station="Franconville (DEMO)")
    assert rec.aircall_tags["call_reason"].startswith("2.1 ")


# --- privacy and output ---------------------------------------------------------------

def test_record_never_contains_contact_details():
    rec = call("Why do I have 49 euros blocked on my card?", "06 39 98 00 02",
               "My badge number is 123456789 and it is refused")
    text = rec.to_json()
    for secret in ("0639980002", "+33639980002", "06 39 98", "@example.com", "Bernard", "123456789"):
        assert secret not in text
    assert "[numéro masqué]" in text


def test_mask_digits():
    assert mask_digits("my number is 06 39 98 00 02 ok") == "my number is [numéro masqué] ok"
    assert mask_digits("connector 2 at 22 kW") == "connector 2 at 22 kW"


def test_outbox_is_opt_in(tmp_path):
    rec = call("Is the Provins station open at night?")
    assert save_record(rec, None) is None
    path = save_record(rec, str(tmp_path / "outbox"))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["aircall_tags"]["outcome"] == "SUCCESS" and data["is_synthetic"] is True


def test_agent_builds_the_record_before_clearing_call_memory():
    close = AGENT_SRC.index('@session.on("close")')
    build = AGENT_SRC.index("build_call_record(", close)
    clear = AGENT_SRC.index("agent_instance._voice_call.clear()", close)
    assert close < build < clear
    assert "VOICE_CASE:" in AGENT_SRC and "VOLTPOINT_CASE_OUTBOX" in AGENT_SRC
