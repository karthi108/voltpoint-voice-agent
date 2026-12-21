"""VOLTPOINT backend contract and the dummy implementation (step 1 of the production plan).

The voice agent reads stations, connector status, tariffs, customers, charging sessions and
incidents only through `VoltPointBackend`. Today `DummyVoltPointBackend` serves:
  - real VOLTPOINT stations from voltpoint_stations_irve.json (national IRVE register, built by
    import_irve.py): name, address, hours, payment, published price, plugs and power. No live
    status: their connectors are "Unknown";
  - real stations CPMS publishes but the register lacks, from cpms_stations.json (saved by
    `cpms_probe.py --index`): name, address, position, plugs and power; no price, no payment;
  - invented customers, sessions, incidents and three demo stations (Franconville, Ermont,
    Sannois) from voltpoint_dummy_v1.json, which the existing voice demo is built on.
Later a live adapter (CPMS supervision, tariff catalogue, app accounts, sessions, maintenance
tickets) implements the same methods and nothing else in the agent changes.

Read-only by design: no writes, no network, no credentials, standard library only.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Callable, Protocol
import unicodedata

DATASET = Path(__file__).with_name("voltpoint_dummy_v1.json")
REGISTER = Path(__file__).with_name("voltpoint_stations_irve.json")
STATUSES = ("Available", "Charging", "Faulted", "Unavailable", "Disconnected", "Unknown")
_FICTION_PHONE = re.compile(r"^\+3363998\d{4}$")   # ARCEP range reserved for fiction: 06 39 98 xx xx
_SESSION_STATES = ("completed", "failed_to_start", "charging", "stopped_by_station")
_PREAUTH_STATES = ("held", "captured", "released")


DEMO_STATIONS_ENV = "VOLTPOINT_DEMO_STATIONS"


CPMS_STATIONS_ENV = "VOLTPOINT_CPMS_STATIONS"


def cpms_stations_enabled() -> bool:
    """Stations CPMS publishes but the register lacks (cpms_stations.json) are on by default.
    Tests switch them off so they don't depend on the last sweep."""
    return os.environ.get(CPMS_STATIONS_ENV, "on").strip().lower() != "off"


def demo_stations_enabled() -> bool:
    """The invented stations answer callers only in tests and the offline demo. The live agent
    sets VOLTPOINT_DEMO_STATIONS=off. 15 Dec 2026 call: "Lakeside Park - Franconville" is a real
    VOLTPOINT site with about 24 chargers, yet the agent gave the invented 2-charger Franconville
    and called it live data."""
    return os.environ.get(DEMO_STATIONS_ENV, "on").strip().lower() != "off"


def _norm_evse(evse_id: str) -> str:
    """EVSE ids compared without separators: "FR*VPT*E123" == "FRVPTE123"."""
    return (evse_id or "").replace("*", "").replace("-", "").strip().upper()


# --- records ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Connector:
    evse_id: str
    number: int
    standard: str            # Type 2, CCS, CHAdeMO
    current: str             # AC or DC
    power_kw: int
    status: str              # one of STATUSES (CPMS-style); "Unknown" when there is no live data
    observed_at: datetime | None
    error_code: str | None   # OCPP error code when Faulted
    energy_eur_per_kwh: Decimal | None = None   # published price of this charge point, if any


@dataclass(frozen=True)
class Tariff:
    energy_eur_per_kwh: Decimal
    session_fee_eur: Decimal | None
    idle_fee_eur_per_min: Decimal | None
    idle_fee_after_min: int | None
    preauth_app_eur: Decimal | None
    preauth_terminal_eur: Decimal | None
    energy_max_eur_per_kwh: Decimal | None = None   # when charge points have different prices


@dataclass(frozen=True)
class Station:
    id: str
    name: str
    aliases: tuple[str, ...]
    network: str             # "VoltPoint" or "Powered by VoltPoint"
    country: str
    city: str
    postcode: str
    site: str
    lat: float
    lon: float
    opening_hours: str       # "24/7", "07:00-22:00", OSM-style "Mo 08:00-12:00, ..." or "unknown"
    payment: tuple[str, ...]
    tariff: Tariff | None    # None when VOLTPOINT has not published a price for the station
    connectors: tuple[Connector, ...]
    address: str = ""
    demo: bool = False       # invented demo station (Franconville, Ermont, Sannois)
    source: str = "dummy"    # "dummy", "irve" (national register) or "cpms" (CPMS only, cpms_stations.json)

    @property
    def key(self) -> str:
        """Lower-case short name used by the voice layer ("franconville")."""
        return _fold(self.name)

    @property
    def live_status(self) -> bool:
        return any(c.status != "Unknown" for c in self.connectors)


@dataclass(frozen=True)
class Customer:
    id: str
    first_name: str
    last_name: str
    phone: str
    email: str
    language: str
    customer_type: str       # Aircall tag: Customer B2C, Customer B2B, ...
    app_account: bool
    rfid_badge: str | None
    payment_method: str
    account_status: str


@dataclass(frozen=True)
class PreAuth:
    amount_eur: Decimal
    state: str               # held, captured, released
    release_days: int


@dataclass(frozen=True)
class ChargingSession:
    id: str
    customer_id: str
    station_id: str
    evse_id: str
    auth_method: str         # app, webapp_qr, rfid, card_terminal, roaming
    started_at: datetime
    duration_min: int
    kwh: Decimal
    amount_eur: Decimal
    status: str
    failure_code: str | None
    preauth: PreAuth | None
    invoice_id: str | None


@dataclass(frozen=True)
class Incident:
    id: str
    station_id: str
    evse_id: str | None
    category: str
    opened_at: datetime
    status: str
    maintenance_ticket: str
    customer_message: str


# --- contract --------------------------------------------------------------------------

class VoltPointBackend(Protocol):
    """What the agent may read. A live adapter implements exactly this."""

    is_synthetic: bool

    def stations(self) -> tuple[Station, ...]: ...
    def station(self, station_id: str) -> Station | None: ...
    def find_station(self, text: str) -> Station | None: ...
    def match_stations(self, text: str) -> list[Station]: ...
    def nearby(self, station_id: str, radius_km: float) -> list[tuple[Station, float]]: ...
    def customer(self, customer_id: str) -> Customer | None: ...
    def customer_by_phone(self, phone: str) -> Customer | None: ...
    def sessions(self, customer_id: str, limit: int = 5) -> list[ChargingSession]: ...
    def incidents(self, station_id: str) -> list[Incident]: ...


# --- dummy implementation --------------------------------------------------------------

def _fold(text: str) -> str:
    raw = unicodedata.normalize("NFKD", text.casefold())
    raw = "".join(c for c in raw if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", raw))


def _dec(value: object) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def distance_km(a: Station, b: Station) -> float:
    """Great-circle distance; the live adapter may use road distance instead."""
    p1, p2 = math.radians(a.lat), math.radians(b.lat)
    dp, dl = p2 - p1, math.radians(b.lon - a.lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))


def _tariff(t: dict | None) -> Tariff | None:
    if not t:
        return None
    return Tariff(_dec(t["energy_eur_per_kwh"]), _dec(t["session_fee_eur"]),
                  _dec(t["idle_fee_eur_per_min"]), t["idle_fee_after_min"],
                  _dec(t["preauth_app_eur"]), _dec(t["preauth_terminal_eur"]),
                  _dec(t.get("energy_max_eur_per_kwh")))


def _make_station(row: dict, now: datetime | None, source: str, aliases: tuple[str, ...]) -> Station:
    return Station(
        id=row["id"], name=row["name"], aliases=aliases, network=row["network"],
        country=row["country"], city=row["city"], postcode=row["postcode"], site=row["site"],
        lat=row["lat"], lon=row["lon"], opening_hours=row["opening_hours"],
        payment=tuple(row["payment"]), tariff=_tariff(row["tariff"]),
        connectors=tuple(
            Connector(c["evse_id"], c["number"], c["standard"], c["current"], c["power_kw"], c["status"],
                      None if c.get("status_minutes_ago") is None or now is None
                      else now - timedelta(minutes=c["status_minutes_ago"]),
                      c["error_code"], _dec(c.get("energy_eur_per_kwh")))
            for c in row["connectors"]),
        address=row.get("address", ""), demo=bool(row.get("demo")), source=source,
    )


# Town or place names that are also everyday words: never used alone to recognise a station
# ("orange", "nice", "tours" ...). The station's full name still works.
_COMMON_WORDS = frozenset({
    "orange", "nice", "tours", "sens", "cours", "rives", "avion", "marines", "anse", "lens", "vienne",
    "guise", "condom", "lattes", "centre", "midi", "rue", "gap", "apt", "pont", "port", "parc", "gare",
    "auto", "automobiles", "abvv automobiles", "actena automobiles", "bymycar",
})


def _register_aliases(row: dict) -> tuple[str, ...]:
    """Full spoken name, register name, place part of the name, and town (unless a common word)."""
    names = {_fold(row["name"]), _fold(row.get("register_name", "")), _fold(re.sub(
        r"\s*-\s*powered by voltpoint\s*$", "", row.get("register_name", ""), flags=re.I))}
    for extra in (row.get("place"), row.get("city")):
        f = _fold(extra or "")
        if len(f) >= 4 and f not in _COMMON_WORDS and not f.startswith("pdl"):
            names.add(f)
    return tuple(sorted(n for n in names if n))


_NEAR_MISS_SKIP = frozenset({"voltpoint", "greenway", "intermarche", "leclerc", "auchan"})


def _single_word_aliases(index) -> dict[str, list[Station]]:
    """One-word station aliases of 7+ letters (towns, mostly), spaces and hyphens removed."""
    out: dict[str, list[Station]] = {}
    for alias, s in index:
        a = alias.strip()
        if " " in a or len(a) < 7:
            continue
        out.setdefault(a.replace("-", ""), [])
        if s not in out[a.replace("-", "")]:
            out[a.replace("-", "")].append(s)
    return out


def _within(a: str, b: str, limit: int) -> bool:
    """Edit distance between a and b is at most `limit` (small strings, early stop)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        if min(cur) > limit:
            return False
        prev = cur
    return prev[-1] <= limit


@lru_cache(maxsize=4)
def _load_register(path: str) -> tuple[dict, tuple[Station, ...]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_register(raw)
    stations = tuple(_make_station(r, None, "irve", _register_aliases(r)) for r in raw["stations"])
    return {k: v for k, v in raw.items() if k != "stations"}, stations


@lru_cache(maxsize=4)
def _load_cpms_extra(path: str, mtime: float, register: tuple[Station, ...]) -> tuple[Station, ...]:
    """CPMS stations the register lacks: same site (site_key) or a shared EVSE id means the
    register already has it. Invalid rows are skipped, never guessed."""
    from .cpms_live import site_key
    from .cpms_stations import load_cpms_stations, station_row
    known_sites = {site_key(s.id) for s in register}
    known_evses = {_norm_evse(c.evse_id) for s in register for c in s.connectors}
    out: dict[str, Station] = {}
    for loc in load_cpms_stations(Path(path)):
        row = station_row(loc)
        if row is None or site_key(row["id"]) in known_sites or row["id"] in out:
            continue
        evses = [_norm_evse(c["evse_id"]) for c in row["connectors"]]
        if set(evses) & known_evses or len(set(evses)) != len(evses):
            continue
        known_evses.update(evses)
        aliases = set(_register_aliases(row))
        # 17 Dec 2026: "Lakeside Park" said alone (CPMS names are "<site> - <town>").
        site = _fold(row.get("register_name", "").split(" - ")[0])
        if len(site.split()) >= 2 and site not in _COMMON_WORDS:
            aliases.add(site)
        out[row["id"]] = _make_station(row, None, "cpms", tuple(sorted(aliases)))
    return tuple(out.values())


def _cpms_path_default() -> Path:
    from .cpms_stations import CPMS_STATIONS_PATH
    return CPMS_STATIONS_PATH


class DummyVoltPointBackend:
    """Serves the real station register plus the invented accounts, sessions and demo stations.
    Demo status times are relative to `clock()` so data stays fresh."""

    is_synthetic = True      # customers, sessions and incidents are invented

    def __init__(self, path: Path = DATASET,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 register: Path | None = REGISTER, cpms_stations: Path | None = None) -> None:
        self._raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self._clock = clock
        self.register_info, self._real = _load_register(str(register)) if register else ({}, ())
        # CPMS-only stations: an explicit file always; the default file unless switched off.
        cpms_path = cpms_stations or (_cpms_path_default() if cpms_stations_enabled() else None)
        if cpms_path is not None and Path(cpms_path).is_file():
            self._real = self._real + _load_cpms_extra(str(cpms_path), Path(cpms_path).stat().st_mtime,
                                                      self._real)
        validate_dataset(self._raw, known_stations=self._real)
        self._real_by_id = {s.id: s for s in self._real}
        self._index = [(f" {a} ", s) for s in self._real for a in s.aliases]
        # Live connector status from CPMS (cpms_live.py), per station: (monotonic time, statuses).
        self._live: dict[str, tuple[float, dict]] = {}
        self._not_live: dict[str, float] = {}     # stations CPMS doesn't publish (404)

    # live status overlay (CPMS, read-only) ------------------------------------------------
    LIVE_TTL_S = 90.0
    NOT_LIVE_TTL_S = 6 * 3600.0   # a site CPMS doesn't publish stays so for hours: don't re-ask (5 req/min)

    def apply_live_status(self, station_id: str, statuses: dict, *, at: float | None = None) -> int:
        """Store CPMS statuses {normalised evse_id: (status, error_code, observed_at)} for a real
        station. Returns how many of its connectors they cover. Empty input stores nothing."""
        station = self._real_by_id.get(station_id)
        if station is None or not statuses:
            return 0
        self._live[station_id] = (time.monotonic() if at is None else at, dict(statuses))
        self._not_live.pop(station_id, None)
        return sum(1 for c in station.connectors if _norm_evse(c.evse_id) in statuses)

    def mark_not_in_live_system(self, station_id: str, *, at: float | None = None) -> None:
        """CPMS answered "unknown or out of scope" (404) with a proven id form: the station is
        not published in VOLTPOINT supervision. Example: a churned site still listed in the
        public register."""
        if station_id in self._real_by_id:
            self._not_live[station_id] = time.monotonic() if at is None else at

    def in_live_system(self, station_id: str) -> bool:
        """False only when CPMS said the station isn't published (recently, within the TTL)."""
        seen = self._not_live.get(station_id)
        return seen is None or time.monotonic() - seen > self.NOT_LIVE_TTL_S

    def live_status_age(self, station_id: str) -> float | None:
        times = [t for t in (self._live.get(station_id, (None,))[0], self._not_live.get(station_id))
                 if t is not None]
        return None if not times else time.monotonic() - max(times)

    def _with_live(self, s: Station) -> Station:
        entry = self._live.get(s.id)
        if entry is None or time.monotonic() - entry[0] > self.LIVE_TTL_S:
            return s
        statuses = entry[1]
        connectors = []
        for c in s.connectors:
            found = statuses.get(_norm_evse(c.evse_id))
            if found is None:
                connectors.append(c)
                continue
            status, error, observed = found
            connectors.append(replace(c, status=status if status in STATUSES else "Unknown",
                                      error_code=error if status == "Faulted" else None,
                                      observed_at=observed))
        return replace(s, connectors=tuple(connectors))

    # stations
    def _demo_stations(self) -> tuple[Station, ...]:
        now = self._clock()
        return tuple(_make_station(r, now, "dummy", tuple(r["aliases"])) for r in self._raw["stations"])

    def stations(self) -> tuple[Station, ...]:
        return self._demo_stations() + self._real

    def station(self, station_id: str) -> Station | None:
        if station_id in self._real_by_id:
            return self._with_live(self._real_by_id[station_id])
        return next((s for s in self._demo_stations() if s.id == station_id), None)

    def match_stations(self, text: str) -> list[Station]:
        """Every station named in the text (name, place or town, accents ignored, whole words).
        A name inside a longer matched name does not count ("Cesson-Sevigne" is not "Cesson")."""
        if not isinstance(text, str) or not text.strip():
            return []
        folded = f" {_fold(text)} "
        index = ([(f" {_fold(a)} ", s) for s in self._demo_stations() for a in (s.name, *s.aliases)]
                 if demo_stations_enabled() else [])
        hits = []                                           # (start, end, station)
        for alias, s in index + self._index:
            start = folded.find(alias)
            while start != -1:
                hits.append((start, start + len(alias), s))
                start = folded.find(alias, start + 1)
        spans = {(a, b) for a, b, _ in hits}
        out: dict[str, Station] = {}
        for a, b, s in hits:
            inside_longer = any(x <= a and b <= y and (x, y) != (a, b) for x, y in spans)
            if not inside_longer:
                out.setdefault(s.id, s)
        if not out:
            for s in self._near_miss(text):
                out.setdefault(s.id, s)
        return [self._with_live(s) if not s.demo else s for s in out.values()]

    def _near_miss(self, text: str) -> list[Station]:
        """17 Dec 2026: a town name misheard by one or two letters ("Frankonville", "Franco
        ville", "Franconvile"). Only a Capitalised word (speech-to-text capitalises place
        names) of 7+ letters, never the first word, and only when exactly one town is that
        close. Otherwise nothing: the agent asks which station, it never guesses."""
        tokens = list(re.finditer(r"[A-Za-zÀ-ÿ'-]+", text))
        candidates = []
        for i, m in enumerate(tokens):
            w = m.group(0)
            before = text[:m.start()].rstrip()
            sentence_start = not before or before[-1] in ".!?:;"
            if sentence_start or not w[:1].isupper() or _fold(w) in _NEAR_MISS_SKIP:
                continue
            candidates.append(_fold(w))
            if i + 1 < len(tokens):
                candidates.append(_fold(w + tokens[i + 1].group(0)))
        candidates = [c.replace("-", "") for c in candidates if len(c) >= 7 and " " not in c]
        if not candidates:
            return []
        towns = getattr(self, "_towns", None)
        if towns is None:
            towns = self._towns = _single_word_aliases(self._index)
        found: dict[str, list[Station]] = {}
        for c in candidates:
            limit = 1 if len(c) < 8 else 2
            for alias, stations in towns.items():
                if abs(len(alias) - len(c)) <= limit and _within(alias, c, limit):
                    found[alias] = stations
        return list(next(iter(found.values()))) if len(found) == 1 else []

    def find_station(self, text: str) -> Station | None:
        """The one station named in the text, or None when none or several match. Never a guess."""
        hits = self.match_stations(text)
        return hits[0] if len(hits) == 1 else None

    def nearby(self, station_id: str, radius_km: float) -> list[tuple[Station, float]]:
        home = self.station(station_id)
        if home is None:
            return []
        found = [(s, distance_km(home, s)) for s in self.stations() if s.id != station_id]
        return sorted([x for x in found if x[1] <= radius_km], key=lambda x: x[1])

    # customers and sessions
    def customer(self, customer_id: str) -> Customer | None:
        row = next((c for c in self._raw["customers"] if c["id"] == customer_id), None)
        return Customer(**row) if row else None

    def customer_by_phone(self, phone: str) -> Customer | None:
        digits = re.sub(r"[^\d+]", "", phone or "")
        if digits.startswith("0"):
            digits = "+33" + digits[1:]
        row = next((c for c in self._raw["customers"] if c["phone"] == digits), None)
        return Customer(**row) if row else None

    def sessions(self, customer_id: str, limit: int = 5) -> list[ChargingSession]:
        now = self._clock()
        rows = [r for r in self._raw["sessions"] if r["customer_id"] == customer_id]
        rows.sort(key=lambda r: r["started_hours_ago"])
        out = []
        for r in rows[:limit]:
            p = r["preauth"]
            out.append(ChargingSession(
                r["id"], r["customer_id"], r["station_id"], r["evse_id"], r["auth_method"],
                now - timedelta(hours=r["started_hours_ago"]), r["duration_min"], _dec(r["kwh"]),
                _dec(r["amount_eur"]), r["status"], r["failure_code"],
                PreAuth(_dec(p["amount_eur"]), p["state"], p["release_days"]) if p else None,
                r["invoice_id"]))
        return out

    def incidents(self, station_id: str) -> list[Incident]:
        now = self._clock()
        return [Incident(r["id"], r["station_id"], r["evse_id"], r["category"],
                         now - timedelta(hours=r["opened_hours_ago"]), r["status"],
                         r["maintenance_ticket"], r["customer_message"])
                for r in self._raw["incidents"] if r["station_id"] == station_id]

    # voice view: the stations the voice demo talks about today
    def voice_cluster(self) -> list[tuple[Station, float]]:
        """Demo home station first, then demo neighbours within the radius, nearest first.
        Only demo stations: the existing voice demo is built on Franconville, Ermont and Sannois."""
        demo = self._demo_stations()
        home = next(s for s in demo if s.id == self._raw["voice_home_station"])
        near = [(s, distance_km(home, s)) for s in demo if s.id != home.id and s.demo]
        radius = self._raw["voice_cluster_radius_km"]
        return [(home, 0.0)] + sorted([x for x in near if x[1] <= radius], key=lambda x: x[1])


def validate_register(raw: dict) -> None:
    """The station file: declared source and licence, no live status claimed, no contact fields.
    In this portfolio version the register is invented demo data (is_synthetic: true)."""
    if not isinstance(raw.get("is_synthetic"), bool) or "licence" not in raw.get("source", {}):
        raise ValueError("Station register must declare is_synthetic, its source and licence")
    ids = [s["id"] for s in raw["stations"]]
    evses = [c["evse_id"] for s in raw["stations"] for c in s["connectors"]]
    if len(set(ids)) != len(ids) or len(set(evses)) != len(evses):
        raise ValueError("Duplicate station or EVSE id in the register")
    for s in raw["stations"]:
        if set(s) & {"phone", "email", "contact", "telephone_operateur", "contact_operateur"}:
            raise ValueError(f"Station {s['id']} carries contact fields")
        if not s["connectors"]:
            raise ValueError(f"Station {s['id']} has no charge point")
        for c in s["connectors"]:
            if c["status"] != "Unknown" or c.get("error_code"):
                raise ValueError(f"Register cannot claim a live status: {c['evse_id']}")
            if c["current"] not in ("AC", "DC") or c["power_kw"] <= 0:
                raise ValueError(f"Bad connector {c['evse_id']}")


def validate_dataset(raw: dict, known_stations: tuple[Station, ...] = ()) -> None:
    """Reject a dataset that could mislead the agent or contain real-looking personal data."""
    if raw.get("is_synthetic") is not True:
        raise ValueError("Dummy dataset must declare is_synthetic: true")
    ids = [s["id"] for s in raw["stations"]]
    evses = [c["evse_id"] for s in raw["stations"] for c in s["connectors"]]
    if len(set(ids)) != len(ids) or len(set(evses)) != len(evses):
        raise ValueError("Duplicate station or EVSE id")
    if not all(s.get("demo") for s in raw["stations"]):
        raise ValueError("Invented stations must be marked demo: true")
    if set(ids) & {s.id for s in known_stations}:
        raise ValueError("A demo station reuses a real station id")
    demo_ids = set(ids)
    ids = ids + [s.id for s in known_stations]
    evses = evses + [c.evse_id for s in known_stations for c in s.connectors]
    for s in raw["stations"]:
        Decimal(s["tariff"]["energy_eur_per_kwh"])
        for c in s["connectors"]:
            if c["status"] not in STATUSES:
                raise ValueError(f"Unknown status {c['status']} at {c['evse_id']}")
            if c["current"] not in ("AC", "DC") or c["power_kw"] <= 0:
                raise ValueError(f"Bad connector {c['evse_id']}")
            if (c["status"] == "Faulted") != bool(c["error_code"]):
                raise ValueError(f"Faulted connectors need an error code: {c['evse_id']}")
    customers = {c["id"] for c in raw["customers"]}
    for c in raw["customers"]:
        if not _FICTION_PHONE.match(c["phone"]) or not c["email"].endswith("@example.com"):
            raise ValueError(f"Customer {c['id']} must use fiction phone range and example.com")
    for r in raw["sessions"]:
        if r["customer_id"] not in customers or r["station_id"] not in ids or r["evse_id"] not in evses:
            raise ValueError(f"Session {r['id']} references unknown records")
        if r["status"] not in _SESSION_STATES:
            raise ValueError(f"Session {r['id']} has unknown status")
        if r["preauth"] and r["preauth"]["state"] not in _PREAUTH_STATES:
            raise ValueError(f"Session {r['id']} has unknown pre-authorisation state")
    for r in raw["incidents"]:
        if r["station_id"] not in demo_ids or (r["evse_id"] and r["evse_id"] not in evses):
            # Invented faults go on demo stations only, never on a real VOLTPOINT site.
            raise ValueError(f"Incident {r['id']} must reference a demo station")
    if raw["voice_home_station"] not in demo_ids:
        raise ValueError("voice_home_station must be a demo station")


@lru_cache(maxsize=1)
def default_backend() -> DummyVoltPointBackend:
    """The backend the agent uses. Swap this for the live adapter when it is approved."""
    return DummyVoltPointBackend()


# --- views for the existing voice modules (same shapes as their former constants) ----------

def voice_rates() -> dict[str, Decimal]:
    """{"franconville": Decimal("0.55"), ...} in voice order: home first, nearest next."""
    return {s.key: s.tariff.energy_eur_per_kwh for s, _ in default_backend().voice_cluster()}


def voice_power_table() -> dict[str, tuple[tuple[int, int, str], ...]]:
    """{"franconville": ((1, 22, "AC"), (2, 22, "AC")), ...}"""
    return {s.key: tuple((c.number, c.power_kw, c.current) for c in s.connectors)
            for s, _ in default_backend().voice_cluster()}


def voice_distances_km() -> dict[str, Decimal]:
    """Neighbour distances from the home station, rounded to the nearest 0.5 km for speech."""
    return {s.key: Decimal(f"{round(km * 2) / 2:.1f}")
            for s, km in default_backend().voice_cluster()[1:]}


def voice_connector_states(key: str) -> tuple[str, ...]:
    """Current CPMS-style status of each connector of a voice station, by connector number."""
    station = next(s for s, _ in default_backend().voice_cluster() if s.key == key)
    return tuple(c.status for c in sorted(station.connectors, key=lambda c: c.number))
