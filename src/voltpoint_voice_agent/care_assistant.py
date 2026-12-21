"""Written assistant for VOLTPOINT Care agents (pivot agreed with the Care lead and the project manager, 18-21 Dec 2026).

Two quick wins, shown as text on the agent's screen during a call:
  1. station_summary("Greenway Taverny") -> the station, its plugs and their live CPMS status;
  2. kb_answer("the light is green")       -> the validated Notion KB article: what it means,
     what to ask, what to tell the customer, what never to say, when to escalate.

No language model: every line comes from a file or from CPMS, so nothing is invented. When a
piece of data is missing, the answer says so ("no published price", "no live status").
Read-only: the CPMS client only reads (GET), the KB and station files are snapshots.
Customer data, last sessions and FixTracker tickets are not connected yet and are reported as such.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .backend import Station
from .call_reasons import classify
from .knowledge import Article, KnowledgeBase

NOT_CONNECTED = ("Last session and FixTracker tickets: not connected yet "
                 "(needs read access to sessions and tickets).")


# --- station summary -----------------------------------------------------------------------

@dataclass
class StationSummary:
    query: str
    station: Station | None = None
    candidates: list[Station] = field(default_factory=list)   # several matches: agent picks one
    live: str = "not_asked"      # "ok", "partial", "not_in_cpms", "no_token", "error:<label>"
    message: str = ""

    def as_dict(self) -> dict:
        s = self.station
        out: dict = {"query": self.query, "message": self.message, "live": self.live,
                     "candidates": [_short(c) for c in self.candidates], "not_connected": NOT_CONNECTED}
        if s is None:
            out["station"] = None
            return out
        connectors = [{
            "evse_id": c.evse_id, "plug": c.standard, "current": c.current, "power_kw": c.power_kw,
            "status": c.status, "error_code": c.error_code,
            "observed_at": c.observed_at.isoformat(timespec="minutes") if c.observed_at else None,
            "price_eur_kwh": str(c.energy_eur_per_kwh) if c.energy_eur_per_kwh is not None else None,
        } for c in s.connectors]
        counts: dict[str, int] = {}
        for c in s.connectors:
            counts[c.status] = counts.get(c.status, 0) + 1
        t = s.tariff
        out["station"] = {
            "id": s.id, "name": s.name, "address": s.address, "city": s.city, "postcode": s.postcode,
            "network": s.network, "opening_hours": s.opening_hours, "payment": list(s.payment),
            "source": {"irve": "national register (data.gouv)", "cpms": "CPMS station list"}.get(s.source, s.source),
            "price": (None if t is None else {
                "energy_eur_kwh": str(t.energy_eur_per_kwh),
                "energy_max_eur_kwh": str(t.energy_max_eur_per_kwh) if t.energy_max_eur_per_kwh else None,
                "session_fee_eur": str(t.session_fee_eur) if t.session_fee_eur is not None else None,
                "idle_fee_eur_min": str(t.idle_fee_eur_per_min) if t.idle_fee_eur_per_min is not None else None,
            }),
            "counts": counts, "connectors": connectors,
        }
        return out


def _short(s: Station) -> dict:
    return {"id": s.id, "name": s.name, "city": s.city, "postcode": s.postcode}


def station_summary(backend, text: str, cpms=None) -> StationSummary:
    """Find the one station named in `text` (real stations only, never the invented demo ones),
    then ask CPMS for its live connector status when a client is given."""
    out = StationSummary(query=(text or "").strip())
    if not out.query:
        out.message = "Type a station name, town or postcode."
        return out
    hits = [s for s in backend.match_stations(out.query) if not s.demo]
    if not hits:
        out.message = "No VOLTPOINT station matches. Try the town or the site name."
        return out
    if len(hits) > 1:
        out.candidates = sorted(hits, key=lambda s: (s.city, s.name))[:15]
        out.message = f"{len(hits)} stations match. Pick one."
        return out
    station = hits[0]
    if cpms is None:
        out.live = "no_token"
    else:
        statuses = cpms.connector_status(station.id)
        covered = backend.apply_live_status(station.id, statuses)
        if covered:
            out.live = "ok" if covered == len(station.connectors) else "partial"
        else:
            error = cpms.last_error or "empty"
            out.live = "not_in_cpms" if error in ("location_http_404", "not_in_cpms") else f"error:{error}"
    out.station = backend.station(station.id) or station
    out.message = {
        "ok": "Live status from CPMS.",
        "partial": "Live status from CPMS for some plugs only.",
        "not_in_cpms": "CPMS does not publish this station: no live status.",
        "no_token": "No CPMS token in this window: no live status.",
    }.get(out.live, "CPMS did not answer: no live status. Try again in a minute.")
    return out


# --- KB answer -------------------------------------------------------------------------------

@dataclass
class KbAnswer:
    query: str
    article: Article | None
    reason_code: str | None
    reason_label: str | None
    message: str

    def as_dict(self) -> dict:
        a = self.article
        return {
            "query": self.query, "message": self.message,
            "reason": None if not self.reason_code else {"code": self.reason_code, "label": self.reason_label},
            "article": None if a is None else {
                "id": a.kbc_id, "title": a.title, "updated": a.updated_at[:10], "url": a.url,
                "summary": a.summary, "ask": list(a.questions), "causes_and_steps": list(a.causes),
                "tell_customer": list(a.say_to_caller), "never": list(a.never),
                "escalate_when": a.escalate_when,
            },
        }


def kb_answer(kb: KnowledgeBase, text: str) -> KbAnswer:
    """The validated article for the question: by call reason first, keywords second. None when
    the KB has no validated article: the agent then follows the usual Care process."""
    query = (text or "").strip()
    if not query:
        return KbAnswer(query, None, None, None, "Type the customer's question or symptom.")
    reason = classify(query)
    article = kb.for_reason(reason.code) if reason else None
    if article is None:
        article = kb.search(query)
    code, label = (reason.code, reason.label) if reason else (None, None)
    if article is None:
        hint = f" Call reason looks like {code} ({label})." if reason else ""
        return KbAnswer(query, None, code, label,
                        "No validated KB article for this yet." + hint)
    return KbAnswer(query, article, code, label, f"KB article {article.kbc_id}.")
