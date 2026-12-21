"""VOLTPOINT stations that CPMS publishes but the national IRVE register lacks (step 5.2).

17 Dec 2026: the CPMS sweep found 978 locations; about 130 are missing from the register, among
them "Lakeside Park - Franconville" (FR*VPT*PCFRS). `cpms_probe.py --index` saves the public part
of each CPMS location to cpms_stations.json; the backend adds the ones the register lacks.

Public station data only: name, address, coordinates, opening hours, parking type, EVSE ids,
plug standard and power. Never a status (live status is read per call), never operator
contacts. Nothing is invented: a power CPMS doesn't give stays 0 ("unknown"), no price, no
payment list.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

CPMS_STATIONS_PATH = Path(__file__).with_name("cpms_stations.json")

_STANDARD = {"IEC_62196_T2": "Type 2", "IEC_62196_T2_COMBO": "CCS", "CHADEMO": "CHAdeMO",
             "DOMESTIC_E": "E/F", "DOMESTIC_F": "E/F", "IEC_62196_T1": "Type 1",
             "IEC_62196_T1_COMBO": "CCS1", "IEC_62196_T3C": "Type 3", "TESLA_S": "Tesla"}
_PLUG_ORDER = ("CCS", "CHAdeMO", "Type 2", "E/F")
_SITE = {"ON_STREET": "Voirie", "PARKING_LOT": "Parking", "PARKING_GARAGE": "Parking",
         "UNDERGROUND_GARAGE": "Parking", "ON_DRIVEWAY": "Parking privé", "ALONG_MOTORWAY": "Autoroute"}
_TAG = re.compile(r"^\s*\[[^\]]*\]")          # "[CHURN] - Autohall - Provins"
_VOLTPOINT_LEAD = re.compile(r"^\s*voltpoint\s*-\s*", re.I)
_TEST_PARTIES = {"TST"}
_INVISIBLE = re.compile(r"[​-‏ - ⁠-⁯﻿­\x00-\x1f\x7f]")


def _text(value) -> str:
    """CPMS text without hidden characters: the 17 Dec sweep saved "Franconville" with a
    zero-width space (U+200B) after it, which breaks city matching and speech. Spaces are collapsed too."""
    return re.sub(r"\s+", " ", _INVISIBLE.sub(" ", str(value or ""))).strip()


def _float(value) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f else None             # NaN out


def curate_location(loc: dict) -> dict | None:
    """The public fields of one CPMS/OCPI location, or None when it has no usable id."""
    if not isinstance(loc, dict) or not isinstance(loc.get("id"), str):
        return None
    coords = loc.get("coordinates") if isinstance(loc.get("coordinates"), dict) else {}
    hours = loc.get("opening_times") if isinstance(loc.get("opening_times"), dict) else {}
    evses = []
    for e in loc.get("evses") or []:
        if not isinstance(e, dict) or not isinstance(e.get("evse_id"), str):
            continue
        evses.append({"evse_id": e["evse_id"], "connectors": [
            {k: c.get(k) for k in ("standard", "power_type", "max_electric_power", "max_voltage",
                                   "max_amperage") if c.get(k) is not None}
            for c in e.get("connectors") or [] if isinstance(c, dict)]})
    return {
        "id": loc["id"], "name": _text(loc.get("name")), "address": _text(loc.get("address")),
        "city": _text(loc.get("city")), "postal_code": _text(loc.get("postal_code")),
        "country_code": str(loc.get("country_code") or loc["id"][:2]),
        "party_id": str(loc.get("party_id") or (loc["id"].split("*")[1] if "*" in loc["id"] else "")),
        "latitude": _float(coords.get("latitude")), "longitude": _float(coords.get("longitude")),
        "twentyfourseven": hours.get("twentyfourseven") is True,
        "parking_type": str(loc.get("parking_type") or ""), "evses": evses,
    }


def _power_kw(connectors: list[dict]) -> int:
    """Highest power CPMS gives for the EVSE, in kW; 0 when CPMS gives none (unknown)."""
    best = 0.0
    for c in connectors:
        watts = _float(c.get("max_electric_power"))
        if watts is None:
            v, a = _float(c.get("max_voltage")), _float(c.get("max_amperage"))
            phases = 3 if str(c.get("power_type")) == "AC_3_PHASE" else 1
            watts = v * a * phases if v and a else None
        if watts:
            best = max(best, watts)
    return round(best / 1000) if best >= 1000 else 0


def station_row(loc: dict) -> dict | None:
    """A curated CPMS location as a register-shaped station row, or None when the agent can't
    use it honestly: test or tagged sites ([CHURN], ...), no name, no position or no EVSE."""
    loc = {**loc, **{k: _text(loc.get(k)) for k in ("name", "address", "city", "postal_code")}}
    party = loc.get("party_id", "").upper()
    name = loc["name"]
    if party in _TEST_PARTIES or not name or _TAG.match(name):
        return None
    if loc.get("latitude") is None or loc.get("longitude") is None or not loc.get("evses"):
        return None
    register_name = _VOLTPOINT_LEAD.sub("", name)
    parts = [p.strip() for p in register_name.split(" - ") if p.strip()]
    spoken = re.sub(r"\s+", " ", " ".join(parts)).strip()
    connectors = []
    for number, e in enumerate(loc["evses"], 1):
        plugs = {_STANDARD.get(str(c.get("standard")), "Other") for c in e["connectors"] if c.get("standard")}
        dc = any(str(c.get("power_type", "")).upper() == "DC" for c in e["connectors"]) or bool(
            plugs & {"CCS", "CHAdeMO", "CCS1"})
        ordered = [p for p in _PLUG_ORDER if p in plugs] + sorted(plugs - set(_PLUG_ORDER))
        connectors.append({
            "evse_id": e["evse_id"], "number": number, "standard": " + ".join(ordered) or "Unknown",
            "current": "DC" if dc else "AC", "power_kw": _power_kw(e["connectors"]),
            "status": "Unknown", "status_minutes_ago": None, "error_code": None,
            "energy_eur_per_kwh": None,
        })
    address = ", ".join(x for x in (loc.get("address", "").strip(),
                                    " ".join(x for x in (loc.get("postal_code", ""), loc.get("city", "")) if x))
                        if x)
    return {
        "id": loc["id"], "name": spoken, "register_name": register_name,
        "place": parts[1] if len(parts) >= 2 else None,
        "network": "VoltPoint" if party == "VPT" else "Powered by VoltPoint",
        "country": loc.get("country_code", "")[:2].upper(), "city": loc.get("city", ""),
        "postcode": loc.get("postal_code", ""), "address": address,
        "site": _SITE.get(loc.get("parking_type", "").upper(), ""),
        "lat": round(loc["latitude"], 6), "lon": round(loc["longitude"], 6),
        "opening_hours": "24/7" if loc.get("twentyfourseven") else "unknown",
        "payment": [], "tariff": None, "connectors": connectors,
    }


def load_cpms_stations(path: Path = CPMS_STATIONS_PATH) -> list[dict]:
    """Curated CPMS locations saved by `cpms_probe.py --index`, or [] when there is no file."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = data.get("stations") if isinstance(data, dict) else None
    return [r for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str)] if isinstance(rows, list) else []
