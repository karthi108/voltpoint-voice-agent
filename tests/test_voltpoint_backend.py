"""VOLTPOINT dummy backend (step 1): contract, data safety, and the voice values it now feeds."""
import copy
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from voltpoint_voice_agent.backend import (
    DATASET, REGISTER, DummyVoltPointBackend, STATUSES, default_backend, validate_dataset, validate_register,
    voice_connector_states, voice_distances_km, voice_power_table, voice_rates,
)

RAW = json.loads(DATASET.read_text(encoding="utf-8"))
NOW = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def backend():
    return DummyVoltPointBackend(clock=lambda: NOW)


# --- the voice agent's values are unchanged, now from one source -------------------------

def test_voice_values_match_what_the_agent_said_before():
    assert {k: str(v) for k, v in voice_rates().items()} == \
        {"franconville": "0.55", "ermont": "0.49", "sannois": "0.59"}
    assert list(voice_rates()) == ["franconville", "ermont", "sannois"]   # speech order
    assert voice_power_table() == {
        "franconville": ((1, 22, "AC"), (2, 22, "AC")),
        "ermont": ((1, 50, "DC"), (2, 50, "DC")),
        "sannois": ((1, 150, "DC"), (2, 22, "AC")),
    }
    assert voice_distances_km() == {"ermont": Decimal("3.0"), "sannois": Decimal("4.5")}
    assert voice_connector_states("franconville") == ("Available", "Faulted")
    assert voice_connector_states("sannois") == ("Available", "Faulted")


def test_voice_modules_read_from_the_backend():
    from voltpoint_voice_agent import voice_live_demo_v156, voice_reliability_v151
    from voltpoint_voice_agent.adapters.mock_station import demo_stations
    from voltpoint_voice_agent.voice_care_v15 import extended_demo_stations
    assert voice_live_demo_v156.STATION_RATES_EUR_PER_KWH == voice_rates()
    assert voice_live_demo_v156.STATION_POWER_KW == voice_power_table()
    assert voice_reliability_v151.MOCK_DISTANCES_KM == voice_distances_km()
    stations = {s.station_id: s for s in extended_demo_stations(demo_stations(NOW))}
    assert [c.state.value for c in stations["DEMO-FRANCONVILLE"].connectors] == ["Available", "Faulted"]
    assert [c.state.value for c in stations["DEMO-ERMONT"].connectors] == ["Available", "Available"]
    assert [c.state.value for c in stations["DEMO-SANNOIS"].connectors] == ["Available", "Faulted"]


# --- network ---------------------------------------------------------------------------







def test_longest_name_wins(backend):
    # "Cesson-Sevigne" (Rennes) is not "Cesson" (Seine-et-Marne).
    assert all(s.city.startswith("Cesson-S") for s in backend.match_stations("near Cesson-Sévigné"))
    assert all(s.postcode.startswith("77") for s in backend.match_stations("Cesson"))




def test_voice_cluster_stays_on_the_demo_stations(backend):
    # A real station 4 km away must not change the tested demo answers.
    assert [s.name for s, _ in backend.voice_cluster()] == ["Franconville", "Ermont", "Sannois"]


def test_no_220_kw_nearby_but_300_kw_exists_far_away(backend):
    cluster = backend.voice_cluster()
    assert max(c.power_kw for s, _ in cluster for c in s.connectors) == 150
    assert max(c.power_kw for s in backend.stations() for c in s.connectors) == 300


def test_status_times_follow_the_clock(backend):
    c = backend.station("VPT-FR-95130-01").connectors[1]
    assert c.observed_at == NOW - timedelta(minutes=1) and c.error_code == "GroundFailure"


# --- customers, sessions, incidents ----------------------------------------------------

@pytest.mark.parametrize("phone", ["06 39 98 00 02", "+33639980002", "+33 6 39 98 00 02", "06.39.98.00.02"])
def test_customer_by_caller_number(backend, phone):
    assert backend.customer_by_phone(phone).id == "CUST-0002"


def test_unknown_caller_number(backend):
    assert backend.customer_by_phone("+33600000000") is None
    assert backend.customer_by_phone("") is None


def test_sessions_newest_first_with_preauth(backend):
    sessions = backend.sessions("CUST-0001")
    assert [s.id for s in sessions] == ["SES-DUMMY-1001", "SES-DUMMY-1002"]
    failed = sessions[0]
    assert failed.status == "failed_to_start" and failed.failure_code == "GroundFailure"
    assert failed.preauth.state == "released"
    held = backend.sessions("CUST-0002")[0]
    assert held.auth_method == "card_terminal" and held.preauth.amount_eur == Decimal("49.00")
    assert held.preauth.state == "held" and held.preauth.release_days == 1   # KBC-17: ~24 h


def test_incidents_explain_faulted_connectors(backend):
    [inc] = backend.incidents("VPT-FR-95130-01")
    assert inc.evse_id == "FR*VPT*E9513001*2" and inc.status == "open"
    assert inc.maintenance_ticket.startswith("MAINT-DUMMY-")
    assert backend.incidents("VPT-FR-95120-01") == []


# --- data safety -----------------------------------------------------------------------

def test_dataset_has_no_real_personal_or_payment_data():
    text = DATASET.read_text(encoding="utf-8")
    assert not re.search(r"\b\d{13,19}\b", text)                       # no card-like numbers
    assert "+3397256" not in text and "09 72" not in text               # no real support lines
    for c in RAW["customers"]:
        assert c["phone"].startswith("+3363998") and c["email"].endswith("@example.com")




REGISTER_RAW = json.loads(REGISTER.read_text(encoding="utf-8"))




def test_register_has_no_contact_or_personal_fields():
    text = REGISTER.read_text(encoding="utf-8")
    assert "@" not in text and "telephone" not in text and "num_pdl" not in text


def test_backend_is_read_only_and_offline():
    names = [n for n in dir(DummyVoltPointBackend) if not n.startswith("_")]
    assert not any(n.startswith(("create", "update", "delete", "set", "write")) for n in names)
    src = str(Path(__file__).resolve().parents[1] / "src")
    out = subprocess.run(
        [sys.executable, "-c", "import sys, voltpoint_voice_agent.backend as b; b.default_backend(); "
         "print(sorted(m for m in ('livekit', 'openai', 'requests', 'httpx', 'socket') if m in sys.modules))"],
        capture_output=True, text=True, timeout=60, env={**os.environ, "PYTHONPATH": src},
    )
    assert out.stdout.strip() == "[]", out.stderr


def test_default_backend_is_the_dummy():
    assert isinstance(default_backend(), DummyVoltPointBackend) and default_backend().is_synthetic
