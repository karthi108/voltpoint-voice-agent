"""Care assistant (written, for Care agents): station summary and KB answer. 21 Dec 2026."""
from __future__ import annotations

from datetime import datetime, timezone
import json

from voltpoint_voice_agent.backend import DummyVoltPointBackend, _norm_evse
from voltpoint_voice_agent.care_assistant import kb_answer, station_summary
from voltpoint_voice_agent.knowledge import default_knowledge


class FakeCpms:
    def __init__(self, statuses=None, error=None):
        self.statuses, self.last_error, self.calls = statuses or {}, error, []

    def connector_status(self, station_id):
        self.calls.append(station_id)
        return self.statuses


def _backend():
    return DummyVoltPointBackend()


def test_one_station_without_token_says_no_live_status():
    out = station_summary(_backend(), "Taverny")
    assert out.station is not None and out.station.name == "Greenway Market Taverny"
    assert out.live == "no_token" and "no live status" in out.message
    assert all(c.status == "Unknown" for c in out.station.connectors)


def test_live_status_from_cpms_is_shown_per_plug():
    b = _backend()
    station = b.find_station("Taverny")
    at = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
    statuses = {_norm_evse(c.evse_id): ("Available", None, at) for c in station.connectors}
    cpms = FakeCpms(statuses)
    out = station_summary(b, "Taverny", cpms)
    assert cpms.calls == [station.id]
    assert out.live == "ok"
    d = out.as_dict()["station"]
    assert d["counts"] == {"Available": len(station.connectors)}
    assert d["connectors"][0]["observed_at"] == "2026-12-21T09:00+00:00"


def test_station_cpms_does_not_publish_is_reported_not_guessed():
    out = station_summary(_backend(), "Provins", FakeCpms({}, "location_http_404"))
    assert out.live == "not_in_cpms" and "does not publish" in out.message
    assert all(c["status"] == "Unknown" for c in out.as_dict()["station"]["connectors"])


def test_cpms_error_never_shows_a_status():
    out = station_summary(_backend(), "Taverny", FakeCpms({}, "rate_limited"))
    assert out.live == "error:rate_limited" and "did not answer" in out.message


def test_no_price_is_said_plainly():
    d = station_summary(_backend(), "Provins").as_dict()["station"]
    assert d["price"] is None


def test_unknown_or_empty_query():
    assert station_summary(_backend(), "zzzz").station is None
    assert "Type" in station_summary(_backend(), "  ").message


def test_invented_demo_stations_are_never_shown(monkeypatch):
    monkeypatch.setenv("VOLTPOINT_DEMO_STATIONS", "1")
    out = station_summary(_backend(), "Ermont Sannois")
    shown = [out.station] if out.station else out.candidates
    assert all(not s.demo for s in shown)




def test_summary_says_sessions_and_tickets_are_not_connected():
    assert "not connected" in station_summary(_backend(), "Taverny").as_dict()["not_connected"]


def test_kb_answer_plug_sequence_gives_kbc9():
    d = kb_answer(default_knowledge(), "how do I plug in the first time").as_dict()
    assert d["article"]["id"] == "KBC-9" and d["reason"]["code"] == "1.21"
    assert d["article"]["tell_customer"] and d["article"]["never"]
    assert d["article"]["url"].startswith("https://kb.voltpoint.example/p/")


def test_kb_answer_without_article_gives_reason_only():
    d = kb_answer(default_knowledge(), "my cable was stolen").as_dict()
    assert d["article"] is None and d["reason"]["code"] == "6.9"
    assert "No validated KB article" in d["message"]


def test_kb_answer_small_talk_and_empty():
    assert kb_answer(default_knowledge(), "hello").article is None
    assert "Type" in kb_answer(default_knowledge(), "").message


def test_web_page_and_api_on_localhost(monkeypatch):
    import threading
    from urllib.request import urlopen
    monkeypatch.delenv("VOLTPOINT_CPMS_MCP_TOKEN", raising=False)
    import care_assistant_web as web
    monkeypatch.setattr(web, "CPMS", None)
    server = web.ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        page = urlopen(base + "/", timeout=5).read().decode("utf-8")
        assert "Station summary" in page and "KB answer" in page and "innerHTML" not in page
        st = json.loads(urlopen(base + "/api/station?q=Taverny", timeout=5).read())
        assert st["station"]["name"] == "Greenway Market Taverny" and st["live"] == "no_token"
        kb = json.loads(urlopen(base + "/api/kb?q=badge%20refused", timeout=5).read())
        assert kb["article"]["id"] == "KBC-1"
    finally:
        server.shutdown()
        server.server_close()


def test_answers_are_json_safe():
    json.dumps(station_summary(_backend(), "Taverny").as_dict(), ensure_ascii=False)
    json.dumps(kb_answer(default_knowledge(), "badge refused").as_dict(), ensure_ascii=False)
