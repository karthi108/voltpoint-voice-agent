"""CPMS live status (VoltPoint MCP API v1.1), read-only, against a fake server: no network."""
import io
import json
from urllib.error import HTTPError

import pytest

from voltpoint_voice_agent.backend import DummyVoltPointBackend
from voltpoint_voice_agent.backend.cpms_live import (
    BASE_URLS, CpmsLiveStatus, latest_status, location_api_id, location_api_ids,
)
from voltpoint_voice_agent.call_router import CallRouter, register_station_facts

TAVERNY = "FRVPTPCRFMKT951501"
TOKEN = "test-token-not-real"


def envelope(data):
    return json.dumps({"status_code": 1000, "status_message": "Success", "data": data,
                       "timestamp": "2026-12-14T12:00:00+00:00"}).encode()


class FakeCPMS:
    """Records requests; serves one location and OCPP logs per EVSE uid."""

    def __init__(self, evse_ids, logs_by_uid, fail_location=None):
        self.requests = []
        self.evses = [{"uid": f"ZChargePoint{i}", "evse_id": e, "connectors": [{"id": "X1"}]}
                      for i, e in enumerate(evse_ids)]
        self.logs = logs_by_uid
        self.fail_location = fail_location

    def __call__(self, request, timeout):
        self.requests.append((request.get_method(), request.full_url,
                              request.get_header("Authorization"), timeout))
        if "/locations/" in request.full_url:
            if self.fail_location:
                raise HTTPError(request.full_url, self.fail_location, "err", {}, None)
            return io.BytesIO(envelope({"id": "FR*VPT*PCRFMKT951501", "evses": self.evses}))
        uid = request.full_url.split("evse_uid=")[1].split("&")[0]
        return io.BytesIO(envelope(self.logs.get(uid, [])))


def status_log(status, connector=1, error="NoError", ts="2026-12-14T11:58:00Z"):
    return {"timestamp": ts, "ocpp_version": "1.6", "action": "StatusNotification",
            "message_id": "m", "direction": "INBOUND",
            "payload": {"connectorId": connector, "status": status, "errorCode": error, "timestamp": ts}}


def taverny_evses():
    backend = DummyVoltPointBackend()
    return backend, [c.evse_id for c in backend.station(TAVERNY).connectors]










def test_latest_status_reads_only_status_notifications():
    logs = [
        {"action": "StartTransaction", "payload": {"idTag": "BADGE-SECRET", "connectorId": 1}},
        status_log("Faulted", error="GroundFailure"),
        status_log("Available", ts="2026-12-14T10:00:00Z"),
    ]
    status, error, when = latest_status(logs)
    assert (status, error) == ("Faulted", "GroundFailure") and when.hour == 11
    assert latest_status([status_log("Charging", connector=0)])[0] == "Charging"
    assert latest_status([{"action": "Heartbeat", "payload": {}}]) is None








def test_token_is_never_shown_and_env_switches_it_on(monkeypatch):
    client = CpmsLiveStatus(TOKEN)
    assert TOKEN not in repr(client) and TOKEN not in str(client)
    monkeypatch.delenv("VOLTPOINT_CPMS_MCP_TOKEN", raising=False)
    assert CpmsLiveStatus.from_env() is None
    monkeypatch.setenv("VOLTPOINT_CPMS_MCP_TOKEN", TOKEN)
    monkeypatch.setenv("VOLTPOINT_CPMS_MCP_ENV", "staging")
    assert CpmsLiveStatus.from_env().env == "staging"
    with pytest.raises(ValueError):
        CpmsLiveStatus(TOKEN, env="https://evil.example")


def test_client_has_no_write_endpoints():
    import inspect
    from voltpoint_voice_agent.backend import cpms_live
    code = inspect.getsource(cpms_live).split('"""', 2)[2]          # skip the module docstring
    for word in ("/commands", "/tickets", "/sessions", "POST", "PUT", "DELETE"):
        assert word not in code
