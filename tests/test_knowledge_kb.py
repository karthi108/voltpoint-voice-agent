"""Step 3: validated KB V3 articles from Notion, the voice gate, and grounding in the router."""
import copy
from datetime import datetime, timezone
import json

import pytest

from voltpoint_voice_agent.backend import DummyVoltPointBackend
from voltpoint_voice_agent.call_reasons import REASONS, classify
from voltpoint_voice_agent.call_router import CallRouter
from voltpoint_voice_agent.knowledge import SNAPSHOT, KnowledgeBase, default_knowledge, validate_snapshot

RAW = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
NOW = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)


def router():
    return CallRouter(DummyVoltPointBackend(clock=lambda: NOW), clock=lambda: NOW)


# --- snapshot and gate ----------------------------------------------------------------

def test_snapshot_holds_the_gated_articles_plus_pilot_kbc9():
    kb = default_knowledge()
    assert sorted(a.kbc_id for a in kb.articles) == ["KBC-1", "KBC-17", "KBC-2", "KBC-3", "KBC-30", "KBC-9"]
    for a in RAW["articles"]:
        if a["kbc_id"] == "KBC-9":
            assert a["pilot_approval"]          # owner-approved for the prototype, still À valider in Notion
        else:
            assert a["status"] == "Publié" and "Voice-ready" in a["ia"]


def test_pilot_approval_needs_the_allowlist():
    bad = copy.deepcopy(RAW)
    bad["articles"][0].update(status="À valider", pilot_approval="yes")   # KBC-1 is not on the list
    with pytest.raises(ValueError, match="voice gate"):
        validate_snapshot(bad)


def test_first_time_plug_question_gets_kbc9_steps():
    kb = default_knowledge()
    a = kb.for_reason(classify("How do I connect the charger? It's my first time.").code)
    assert a.kbc_id == "KBC-9"
    g = kb.guidance(a)
    assert "120 seconds" in g and "vehicle side" in g


def test_articles_map_to_their_own_call_reasons():
    for a in default_knowledge().articles:
        for code in a.call_reasons:
            assert code in REASONS
        # The article is the one the Aircall table names for its first reason.
        assert REASONS[a.call_reasons[0]].notion_id == a.notion_id


@pytest.mark.parametrize("mutate, message", [
    (lambda a: a.update(status="À valider"), "voice gate"),
    (lambda a: a.update(ia=["IA interne"]), "voice gate"),
    (lambda a: a["say_to_caller"].append("Écrire à jean.dupont@voltpoint.com"), "email"),
    (lambda a: a["causes"].append("Appeler le 01 99 00 12 34"), "phone number"),
    (lambda a: a["causes"].append("Faire un reboot soft dans OpsDesk"), "internal"),
    (lambda a: a.update(never=[]), "missing"),
])
def test_gate_and_safety_rules_reject_bad_refreshes(mutate, message):
    bad = copy.deepcopy(RAW)
    mutate(bad["articles"][0])
    with pytest.raises(ValueError, match=message):
        validate_snapshot(bad)


def test_public_support_email_is_allowed():
    assert any("support@voltpoint.com" in c for a in default_knowledge().articles for c in a.causes)


# --- retrieval ------------------------------------------------------------------------

@pytest.mark.parametrize("code, kbc", [
    ("1.4", "KBC-1"), ("1.17", "KBC-1"), ("4.6.3", "KBC-1"), ("1.5", "KBC-2"), ("1.6", "KBC-3"),
    ("2.6", "KBC-3"), ("3.5", "KBC-30"), ("1.3", "KBC-17"),
    ("1.9", None), ("2.1", None), ("4.4", None), ("CRIT", None), ("4.5", None),
])
def test_article_for_reason(code, kbc):
    article = default_knowledge().for_reason(code)
    assert (article.kbc_id if article else None) == kbc


def test_keyword_fallback_is_strict():
    kb = default_knowledge()
    assert kb.search("I'm at the Greenway Market").kbc_id == "KBC-2"
    assert kb.search("the terminal refused my bank card").kbc_id == "KBC-17"
    assert kb.search("hello there") is None


def test_other_operator_badge_refused_is_interop_start():
    assert classify("My Chargemap badge is refused").code == "1.6"
    assert classify("Mon badge Shell ne marche pas").code == "1.6"


# --- grounding in the router ----------------------------------------------------------

def test_router_note_carries_the_validated_article():
    r = router()
    d = r.observe("The app won't start the charge", station="Franconville (DEMO)")
    assert d.reason.code == "1.4"
    assert 'Validated VOLTPOINT KB article KBC-1 "APP VOLTPOINT' in d.note
    assert "SMS code" in d.note and "Never promise a refund" in d.note          # approved wording and limits
    assert "cannot restart, reboot" in d.note
    assert r.articles_used == ["KBC-1"]


def test_router_says_when_no_article_is_validated():
    r = router()
    r.observe("My charger isn't working", station="Franconville (DEMO)")
    d = r.observe("It's connector two", station="Franconville (DEMO)")
    assert d.reason.code == "1.9"
    assert "No validated VOLTPOINT KB article covers this call reason yet" in d.note
    assert "Validated VOLTPOINT KB article" not in d.note


def test_note_never_contains_internal_sections():
    r = router()
    for text in ("The app won't start", "My card was declined at the terminal",
                 "My Chargemap badge is refused", "I'm at Greenway Market and it won't start"):
        note = r.observe(text).note or ""
        for internal in ("OpsDesk", "Fixtracker", "reboot soft", "Kiosk Pro", "user://", "Termco", "Flexops"):
            assert internal not in note


def test_terminal_hold_uses_kb_24_hour_wording():
    r = router()
    r.identify_caller_id("+33639980002")
    say = r.observe("Why is 49 euros held on my card?").say
    assert "usually within 24 hours" in say and "depends on your bank" in say


def test_kb_loads_offline_and_fast():
    kb = KnowledgeBase()
    assert kb.snapshot_taken == "2026-12-01"
    assert all(a.url.startswith("https://kb.voltpoint.example/p/") for a in kb.articles)
