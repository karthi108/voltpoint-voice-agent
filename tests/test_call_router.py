"""Step 2: call reasons (Notion/Aircall codes), level policy and the per-call router."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from voltpoint_voice_agent.backend import DummyVoltPointBackend
from voltpoint_voice_agent.call_reasons import LEVEL_POLICY, REASONS, auth_method_in, classify
from voltpoint_voice_agent.call_router import CallRouter, extract_phone

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
AGENT_SRC = (Path(__file__).resolve().parents[1] / "src" / "agent.py").read_text(encoding="utf-8")


def router(lang="en"):
    return CallRouter(DummyVoltPointBackend(clock=lambda: NOW), language=lang, clock=lambda: NOW)


# --- taxonomy -------------------------------------------------------------------------

def test_every_reason_has_level_policy_and_notion_article():
    for r in REASONS.values():
        assert r.level in LEVEL_POLICY
        assert len(r.notion_id) == 32 and r.article_url.startswith("https://kb.voltpoint.example/p/")


@pytest.mark.parametrize("text, code", [
    ("There's smoke coming from the charger", "CRIT"),
    ("Il y a de la fumée", "CRIT"),
    ("Someone pressed the emergency button", "1.15"),
    ("The cable was stolen", "6.9"),
    ("My cable is stuck in the car", "2.1"),
    ("I can't stop the charge with the app", "2.4"),
    ("I can't stop charging, I used my bank card", "2.7"),
    ("My card was declined at the terminal", "1.3"),
    ("Why do I have 49 euros blocked on my card?", "4.5"),
    ("Why is there a bank hold?", "1.22"),
    ("I want a refund", "4.4"),
    ("Can I get my invoice?", "4.3"),
    ("The charging is really slow", "4.2.2"),
    ("The QR code doesn't work", "1.28"),
    ("I can't log in to the app", "4.6.3"),
    ("My promo code doesn't work", "1.26"),
    ("My charger at Franconville isn't working", "1.4"),
    ("It won't start with my badge", "1.17"),
    ("Ma recharge ne démarre pas", "1.4"),
    ("How do I start charging?", "1.21"),
    ("Can I use my Chargemap card?", "3.5"),
    ("Are chargers available in Lyon?", "3.3"),
    ("What are the prices?", "3.4"),
    ("Is the Cergy station open at night?", "3.1"),
    ("Do you have a 220 kilowatt charger?", "3.1"),
    ("I'm not happy with your service", "CLAIM"),
])
def test_classify_matches_the_aircall_table(text, code):
    assert classify(text).code == code


@pytest.mark.parametrize("text", ["Continue.", "Hello", "The second one.", "Wait", "Yes please", ""])
def test_small_talk_and_controls_have_no_reason(text):
    assert classify(text) is None


def test_backend_status_refines_cant_start():
    assert classify("It won't start", connector_status="Faulted").code == "1.9"
    assert classify("It won't start", connector_status="Disconnected").code == "1.7"
    assert classify("It won't start", connector_status="Unavailable").code == "1.12"
    assert classify("It won't start", connector_status="Available").code == "1.4"


def test_auth_method_detection():
    assert auth_method_in("I paid with my bank card") == "card_terminal"
    assert auth_method_in("I scanned the QR code") == "webapp_qr"
    assert auth_method_in("with my VoltPoint badge") == "rfid"
    assert auth_method_in("through the app") == "app"


# --- account questions ----------------------------------------------------------------

@pytest.mark.parametrize("said, phone", [
    ("06 39 98 00 02", "+33639980002"), ("It's 0639980002", "+33639980002"),
    ("+33 6 39 98 00 02", "+33639980002"), ("c'est le 06.39.98.00.01", "+33639980001"),
    ("connector two", None), ("49 euros", None),
    # Spoken numbers, as speech-to-text writes them (live call, 14 Dec 2026).
    ("Zero six three nine nine eight triple zero, two.", "+33639980002"),
    ("oh six, thirty-nine, ninety-eight, double oh, oh two", "+33639980002"),
    ("zero six thirty nine ninety eight zero zero zero one", "+33639980001"),
    ("zéro six, trente-neuf, quatre-vingt-dix-huit, zéro zéro, zéro trois", "+33639980003"),
    ("Why do I have forty nine euros blocked on my card?", None),
    ("zero six three nine", None),
])
def test_extract_phone(said, phone):
    assert extract_phone(said) == phone


def test_partial_number_is_asked_again_not_guessed():
    r = router()
    r.observe("Why do I have forty nine euros blocked? On my card?")
    retry = r.observe("Zero six three nine nine eight")
    assert retry.kind == "account_ask" and "digit by digit" in retry.say
    answer = r.observe("Zero six three nine nine eight triple zero, two.")
    assert answer.kind == "account_answer" and answer.say.startswith("Thanks, Thomas.")


def test_unidentified_caller_note_forbids_claiming_the_number():
    r = router()
    note = r.observe("My charger at Franconville isn't working.").note
    assert '"identified": false' in note and "never say you found" in note


def test_hold_question_identifies_caller_then_answers_from_the_session():
    r = router()
    ask = r.observe("Why do I have 49 euros blocked on my card?")
    assert ask.kind == "account_ask" and "mobile number" in ask.say
    answer = r.observe("06 39 98 00 02")
    assert answer.kind == "account_answer"
    assert answer.say.startswith("Thanks, Thomas.")
    assert "Ermont" in answer.say and "didn't start" in answer.say and "49 euros" in answer.say
    # KB V3 KBC-17 wording: usually within 24 hours, no guaranteed bank date.
    assert "within 24 hours" in answer.say and "depends on your bank" in answer.say
    assert "days" not in answer.say
    # Privacy: first name only, never the number, surname or email.
    for secret in ("0639980002", "06 39", "Bernard", "@example.com"):
        assert secret not in answer.say


def test_identified_caller_is_not_asked_again():
    r = router()
    assert r.identify_caller_id("+33639980003")
    d = r.observe("How much did I pay last time?")
    assert d.kind == "account_answer" and d.reason.code == "4.3"


def test_charging_in_progress_hold():
    r = router()
    r.identify_caller_id("06 39 98 00 03")
    d = r.observe("Why is 30 euros held on my card?")
    assert "charge in progress at Greenway Market Taverny" in d.say and "13 euros 21" in d.say


def test_french_hold_answer():
    r = router("fr")
    assert r.observe("Pourquoi on m'a bloqué 49 euros ?", language="fr").kind == "account_ask"
    d = r.observe("C'est le 06 39 98 00 02", language="fr")
    assert d.say.startswith("Merci, Thomas.") and "Ermont" in d.say and "n'a pas démarré" in d.say


def test_unknown_number_twice_then_gives_up_politely():
    r = router()
    r.observe("Why is money blocked on my card?")
    first = r.observe("07 00 00 00 00")
    assert first.kind == "account_not_found" and "again" in first.say
    second = r.observe("07 11 11 11 11")
    assert "support team" in second.say
    assert r.observe("06 39 98 00 02").kind != "account_answer"     # no longer waiting




# --- station information (real VOLTPOINT stations, national IRVE register) ---------------

PROVINS_HOURS = ("Autohall Provins is open Monday to Friday from 8 am to noon and 2 pm to 7 pm, "
                 "Saturday from 8:30 am to noon and 2 pm to 7 pm, and closed on Sunday.")




def test_real_stations_never_invent_status_or_price():
    r = router()
    assert r.observe("Are chargers available at Taverny?").say == \
        "I can't see live availability for Greenway Market Taverny right now. It has 4 charge points."
    assert r.observe("What's the price at Provins?").say == ("I don't have the price for Autohall Provins, "
                                                              "so I can't tell you what charging costs there.")
    note = r.observe("My charger at Taverny won't start").note
    facts = json.loads(note.rsplit("\n", 1)[1])
    assert facts["station"]["live_status_available"] is False
    assert {c["status"] for c in facts["station"]["connectors"]} == {"Unknown"}






def test_demo_area_price_and_power_keep_their_existing_answers():
    r = router()
    for q in ("What are the prices?", "Do you have a 220 kilowatt charger?", "What's the price at Ermont?"):
        assert r.observe(q, station="Franconville (DEMO)").say is None    # route_station_question answers


def test_demo_area_hours_now_answered():
    assert router().observe("Is the station open at night?", station="Franconville (DEMO)").say == \
        "Franconville is open 24 hours a day, every day."


def test_unknown_station_is_left_to_the_existing_answer():
    assert router().observe("What's the price at Fontonois?").say is None


# --- grounding and levels -------------------------------------------------------------

def test_faulted_connector_upgrades_to_care_level_2():
    r = router()
    assert r.observe("My charger isn't working", station="Franconville (DEMO)").reason.code == "1.4"
    d = r.observe("It's connector two", station="Franconville (DEMO)")
    assert d.reason.code == "1.9" and d.reason.level == "L2"
    assert "Care team" in d.note and "Never promise a repair date" in d.note
    facts = json.loads(d.note.rsplit("\n", 1)[1])
    assert facts["station"]["connectors"][1]["status"] == "Faulted"
    assert facts["station"]["open_incidents"][0]["what_to_tell_the_caller"].startswith("A technician")
    assert r.history == [("1.4", "L1"), ("1.9", "L2")]


def test_follow_up_keeps_the_call_reason():
    r = router()
    r.observe("My cable is stuck", station="Franconville (DEMO)")
    d = r.observe("So what should I do?")
    assert d.reason is None and d.note.startswith('Call reason 2.1 "STOP - Locked Cable"')


def test_danger_note_puts_safety_first():
    d = router().observe("There's smoke coming out of the charger")
    assert d.reason.level == "L3" and "112" in d.note and d.say is None   # existing safety flow speaks


def test_note_includes_identified_caller_without_contact_details():
    r = router()
    r.identify_caller_id("+33639980003")
    d = r.observe("The app says my payment failed")
    facts = json.loads(d.note.rsplit("\n", 1)[1])
    assert facts["caller"]["account_status"] == "blocked_payment"
    assert "phone" not in json.dumps(facts) and "@" not in json.dumps(facts)


# --- agent wiring ---------------------------------------------------------------------

def test_agent_runs_router_after_controls_and_clock_before_care_and_station_routes():
    order = [AGENT_SRC.index(marker) for marker in (
        "VOICE_V157_FRAGMENT", "VOICE_PARIS_CLOCK", "self._router.observe(",
        "care_reply = self._care_v15.respond(", "routed = route_station_question(",
    )]
    assert order == sorted(order)
    assert "VOICE_ROUTE_NOTE" in AGENT_SRC and "VOLTPOINT_DEMO_CALLER_ID" in AGENT_SRC


def test_router_import_is_offline():
    src = str(Path(__file__).resolve().parents[1] / "src")
    out = subprocess.run(
        [sys.executable, "-c", "import sys, voltpoint_voice_agent.call_router; "
         "print(sorted(m for m in ('livekit', 'openai', 'requests', 'httpx') if m in sys.modules))"],
        capture_output=True, text=True, timeout=60, env={**os.environ, "PYTHONPATH": src},
    )
    assert out.stdout.strip() == "[]", out.stderr
