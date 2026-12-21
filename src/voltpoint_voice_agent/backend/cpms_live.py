"""Live connector status from a CPMS (charge point management system) REST API, read-only.

Written against an OCPI-style REST API with a static Bearer token (the hosts below are
placeholders). This client uses only two GET endpoints:
  GET /locations/{location_id}          (GET_LOCATIONS)  -> the station's EVSEs and their uids
  GET /ocpp-logs?evse_uid=...&limit=N   (GET_OCPP_LOGS)  -> latest StatusNotification per EVSE
It implements no command, ticket or session endpoint: the voice agent cannot change anything
on a charger, and reads no customer data. Other OCPP messages in the logs (which may carry
badge ids) are discarded without being stored or printed.

Safety:
  - token from the VOLTPOINT_CPMS_MCP_TOKEN environment variable only, never printed or saved;
  - only the two documented CPMS hosts are allowed;
  - short timeouts and a total time budget: on any error the caller simply has no live
    status ("I can't see live availability right now"), never a guess;
  - responses capped at 1 MB.
Standard library only (urllib), called from a worker thread by the agent.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

TOKEN_ENV = "VOLTPOINT_CPMS_MCP_TOKEN"
ENV_ENV = "VOLTPOINT_CPMS_MCP_ENV"          # "production" (default) or "staging"
BASE_URLS = {
    "production": "https://cpms.voltpoint.example/api/v1",
    "staging": "https://cpms-staging.voltpoint.example/api/v1",
}
MAX_BYTES = 1_000_000

# OCPI 2.2 EVSE status (on GET /locations/{id}) -> the backend's statuses. PLANNED, REMOVED
# and UNKNOWN give no status: the agent then says it can't see live availability.
OCPI_STATUS = {
    "AVAILABLE": "Available", "CHARGING": "Charging",
    "BLOCKED": "Unavailable", "RESERVED": "Unavailable", "INOPERATIVE": "Unavailable",
    "OUTOFORDER": "Faulted",
}

# OCPP 1.6 ChargePointStatus -> the backend's statuses (backend.STATUSES).
OCPP_STATUS = {
    "Available": "Available",
    "Preparing": "Charging", "Charging": "Charging", "SuspendedEV": "Charging",
    "SuspendedEVSE": "Charging", "Finishing": "Charging",
    "Reserved": "Unavailable", "Unavailable": "Unavailable",
    "Faulted": "Faulted",
}


def location_api_id(register_id: str) -> str | None:
    """Register id "FRVPTPCRFMKT951501" -> OCPI/eMI3 id "FR*VPT*PCRFMKT951501"."""
    rid = (register_id or "").strip().upper()
    if len(rid) < 7 or not rid.isalnum() or rid[5] != "P":
        return None
    return f"{rid[:2]}*{rid[2:5]}*{rid[5:]}"


INDEX_PATH = Path(__file__).with_name("cpms_location_index.json")


def site_key(location_id: str) -> str:
    """Id without country, party and '*': CPMS "FR*E11*PLMAJACCIO20090*1" and register
    "FRE11PLMAJACCIO200901" both give "PLMAJACCIO200901". The party code can differ between
    the national register and CPMS (a guessed id can return 404)."""
    s = (location_id or "").replace("*", "").strip().upper()
    return s[5:] if len(s) > 5 else ""


def load_location_index(path: Path = INDEX_PATH) -> dict | None:
    """{"complete": bool, "ids": {site_key: CPMS id}} built by `cpms_probe.py --index`, or None.
    Public station ids and names only."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("ids"), dict):
        return None
    return data


def location_api_ids(register_id: str, index: dict | None = None) -> list[str]:
    """Candidate CPMS location ids, most likely first. The national register drops the "*"
    before CPMS's site number: register "FRVPTPCRFMKT951501" is CPMS "FR*VPT*PCRFMKT95150*1"
    (observed in testing). With an CPMS index, its exact id comes first; a
    station missing from a complete index is not in CPMS's scope: no request at all. A station
    that comes from CPMS itself (cpms_stations.json) already carries its exact CPMS id."""
    if "*" in (register_id or ""):
        return [register_id.strip()]
    plain = location_api_id(register_id)
    if plain is None:
        return []
    out = []
    if index is not None:
        known = index["ids"].get(site_key(register_id))
        if known:
            out.append(known)
        elif index.get("complete"):
            return []
    if len(plain) > 10 and plain[-1] in "123456789" and plain[-1 - 1].isalnum():
        out.append(f"{plain[:-1]}*{plain[-1]}")
    out.append(plain)
    # Most CPMS ids follow the first form; the other two split a whole
    # trailing number off: "FR*CPMS*PGENTILPEUGEOT*89200".
    digits = len(plain) - len(plain.rstrip("0123456789"))
    if 1 < digits < len(plain) - 8:
        out.append(f"{plain[:-digits]}*{plain[-digits:]}")
    return list(dict.fromkeys(out))


def norm_evse(evse_id: str) -> str:
    return (evse_id or "").replace("*", "").replace("-", "").strip().upper()


def _parse_time(value) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def latest_status(logs: list) -> tuple[str, str | None, datetime | None] | None:
    """Most recent StatusNotification in OCPP logs (ordered newest first by the API).
    Prefers a connector-level notification (connectorId > 0) over the charge-point one (0)."""
    charge_point_level = None
    for entry in logs if isinstance(logs, list) else []:
        if not isinstance(entry, dict) or entry.get("action") != "StatusNotification":
            continue
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
        status = OCPP_STATUS.get(str(payload.get("status", "")))
        if status is None:
            continue
        error = payload.get("errorCode")
        error = error if isinstance(error, str) and error not in ("", "NoError") else None
        when = _parse_time(payload.get("timestamp")) or _parse_time(entry.get("timestamp"))
        connector = payload.get("connectorId")
        if isinstance(connector, int) and connector > 0:
            return status, error, when
        if charge_point_level is None:
            charge_point_level = (status, error, when)
    return charge_point_level


class RateLimited(ValueError):
    """The local request budget for CPMS is used up; nothing was sent."""


class RateLimiter:
    """At most `limit` CPMS requests per `window_s`, shared by every client of the process.
    Default: 5 requests per minute, a typical rate limit for such APIs (HTTP 429 beyond). Never waits: a call over budget simply has
    no live status ("I can't see it right now"), so a caller never hears a pause."""

    def __init__(self, limit: int = 5, window_s: float = 60.0, clock=time.monotonic) -> None:
        import threading
        self.limit, self.window_s, self._clock = limit, window_s, clock
        self._sent: list[float] = []
        self._lock = threading.Lock()

    def remaining(self) -> int:
        with self._lock:
            now = self._clock()
            self._sent = [t for t in self._sent if now - t < self.window_s]
            return self.limit - len(self._sent)

    def acquire(self) -> bool:
        with self._lock:
            now = self._clock()
            self._sent = [t for t in self._sent if now - t < self.window_s]
            if len(self._sent) >= self.limit:
                return False
            self._sent.append(now)
            return True


SHARED_LIMITER = RateLimiter()


class CpmsLiveStatus:
    """Read-only CPMS client. `connector_status(register_station_id)` returns
    {normalised evse_id: (status, error_code, observed_at)} or {} when unavailable."""

    def __init__(self, token: str, env: str = "production", *, timeout_s: float = 2.0,
                 budget_s: float = 2.5, opener: Callable | None = None,
                 index: dict | None = None, limiter: RateLimiter | None = None) -> None:
        if env not in BASE_URLS:
            raise ValueError("unknown CPMS environment")
        if not token or not token.strip():
            raise ValueError("missing CPMS token")
        self._token = token.strip()
        self.env = env
        self._base = BASE_URLS[env]
        self._timeout = timeout_s
        self._budget = budget_s
        self._open = opener or urlopen
        self._index = index                     # CPMS id index (cpms_probe.py --index), optional
        self.limiter = limiter                  # None = no local limit (offline tests)
        self.last_error: str | None = None      # short label for the log; never the token or a body

    def copy(self) -> "CpmsLiveStatus":
        """Same settings and the same rate limiter, own last_error: one per thread."""
        return CpmsLiveStatus(self._token, self.env, timeout_s=self._timeout, budget_s=self._budget,
                             opener=self._open, index=self._index, limiter=self.limiter)

    def __repr__(self) -> str:                  # never show the token
        return f"CpmsLiveStatus(env={self.env!r})"

    @classmethod
    def from_env(cls) -> "CpmsLiveStatus | None":
        token = os.environ.get(TOKEN_ENV, "")
        if not token.strip():
            return None
        env = os.environ.get(ENV_ENV, "production").strip().lower() or "production"
        index = load_location_index()
        if index is not None and index.get("env") != env:
            index = None                        # an index from the other CPMS doesn't apply
        return cls(token, env, index=index, limiter=SHARED_LIMITER)

    def _get(self, path: str, query: dict | None = None):
        if self.limiter is not None and not self.limiter.acquire():
            raise RateLimited("local CPMS budget used up")
        url = self._base + path + (("?" + urlencode(query)) if query else "")
        request = Request(url, method="GET", headers={
            "Authorization": f"Bearer {self._token}", "Accept": "application/json",
            "User-Agent": "voltpoint-voice-agent/1.0 (read-only)"})
        with self._open(request, timeout=self._timeout) as response:
            body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise ValueError("response too large")
        data = json.loads(body.decode("utf-8"))
        if not isinstance(data, dict) or data.get("status_code") != 1000:
            raise ValueError("unexpected envelope")
        return data.get("data")

    def connector_status(self, register_station_id: str) -> dict[str, tuple[str, str | None, datetime | None]]:
        self.last_error = None
        candidates = location_api_ids(register_station_id, self._index)
        if not candidates:
            self.last_error = ("not_in_cpms" if location_api_id(register_station_id) else "no_location_id")
            return {}
        started = time.monotonic()
        location = None
        for location_id in candidates:          # a 404 means "try the next id form"
            try:
                location = self._get("/locations/" + quote(location_id, safe=""))
                break
            except HTTPError as exc:
                self.last_error = f"location_http_{exc.code}"
                if exc.code != 404 or time.monotonic() - started > self._budget:
                    return {}
            except RateLimited:
                self.last_error = "rate_limited"
                return {}
            except (URLError, TimeoutError, OSError, ValueError) as exc:
                self.last_error = f"location_{type(exc).__name__}"
                return {}
        if location is None:
            return {}
        self.last_error = None
        evses = [e for e in (location or {}).get("evses", []) if isinstance(e, dict)
                 and isinstance(e.get("uid"), str) and isinstance(e.get("evse_id"), str)][:20]
        if not evses:
            self.last_error = "no_evses"
            return {}

        # The location already carries each EVSE's OCPI status:
        # one request per station, no OCPP-log calls (those hit CPMS's rate limit, HTTP 429).
        out: dict[str, tuple[str, str | None, datetime | None]] = {}
        for e in evses:
            status = OCPI_STATUS.get(str(e.get("status", "")).upper())
            if status is not None:
                out[norm_evse(e["evse_id"])] = (status, None, _parse_time(e.get("last_updated")))
        evses = [e for e in evses if norm_evse(e["evse_id"]) not in out]
        if not evses:
            return out

        def one(evse: dict):
            logs = self._get("/ocpp-logs", {"evse_uid": evse["uid"], "limit": 50})
            return norm_evse(evse["evse_id"]), latest_status(logs)

        remaining = max(0.1, self._budget - (time.monotonic() - started))
        pool = ThreadPoolExecutor(max_workers=min(4, len(evses)))
        try:
            futures = [pool.submit(one, e) for e in evses]
            done, _ = wait(futures, timeout=remaining)
            for f in done:
                try:
                    key, found = f.result()
                except (HTTPError, URLError, TimeoutError, OSError, ValueError):
                    continue
                if found is not None:
                    out[key] = found
            if len(done) < len(futures):
                self.last_error = "budget_exceeded"
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return out
