"""Business status service: no LLM, network, database or live equipment access."""
from datetime import datetime, timedelta, timezone
from difflib import get_close_matches
from typing import Callable, Sequence
import unicodedata
import re

from voltpoint_voice_agent.models import ConnectorState, StationSnapshot, StatusResult


_OPERATIONAL = frozenset({ConnectorState.AVAILABLE, ConnectorState.CHARGING})


def _normalize(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    return " ".join("".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold().split())


class StationStatusService:
    def __init__(
        self,
        stations: Sequence[StationSnapshot],
        *,
        freshness_limit: timedelta = timedelta(minutes=10),
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if freshness_limit <= timedelta(0):
            raise ValueError("Freshness limit must be positive")
        self._stations = tuple(stations)
        self._freshness_limit = freshness_limit
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def lookup(self, station_name: str) -> StatusResult:
        # Restrict length for prompt-safety, huge input, and accidental sensitive values.
        name = station_name.strip()
        if not name or len(name) > 120:
            return StatusResult("not_found", name[:120], None, None, None, ())
        key = _normalize(name)
        matches = [s for s in self._stations if key == _normalize(s.station_id)
                   or key == _normalize(s.display_name)
                   or key == _normalize(s.display_name.split(" (DEMO)")[0])]
        if not matches:
            # Spoken "Franconville station" / "station Franconville": exact
            # canonical matching only; never promote a fuzzy suggestion.
            alias = re.sub(r"^station\s+|\s+station$", "", key).strip()
            if alias and alias != key:
                matches = [
                    s for s in self._stations
                    if alias in (
                        _normalize(s.station_id), _normalize(s.display_name),
                        _normalize(s.display_name.split(" (DEMO)")[0]),
                    )
                ]
        if not matches:
            matches = [s for s in self._stations if key in _normalize(s.display_name)]
        if len(matches) > 1:
            return StatusResult(
                "ambiguous", name, None, None, None, (),
                options=tuple(s.display_name for s in matches),
                note="Multiple synthetic stations match; ask the customer to clarify.",
            )
        if not matches:
            candidates = get_close_matches(
                key, [_normalize(s.display_name) for s in self._stations], n=3, cutoff=0.68
            )
            suggestions = tuple(
                s.display_name for s in self._stations if _normalize(s.display_name) in candidates
            )
            return StatusResult(
                "not_found", name, None, None, None, (), options=suggestions,
                note="Station was not found in the synthetic dataset; do not guess a status.",
            )

        station = matches[0]
        now = self._clock()
        if now.tzinfo is None:
            raise ValueError("Clock must be timezone-aware")
        # Fail closed if a connector's time is invalid, is in the future, or is too old.
        fresh = bool(station.connectors) and all(
            c.observed_at.tzinfo is not None
            and timedelta(0) <= now - c.observed_at <= self._freshness_limit
            for c in station.connectors
        )
        if not fresh or any(c.state == ConnectorState.UNKNOWN for c in station.connectors):
            assessment = "insufficient_data"
            note = "Synthetic status is stale, missing, or unknown; current availability cannot be confirmed."
        else:
            working = sum(c.state in _OPERATIONAL for c in station.connectors)
            if working == len(station.connectors):
                assessment = "observed_operational"
            elif working > 0:
                assessment = "observed_partially_operational"
            else:
                assessment = "observed_unavailable"
            note = (
                "Synthetic DEMO data only. Observed availability does not guarantee "
                "a successful charging session."
            )
        return StatusResult(
            "found", name, assessment, station.station_id, station.display_name,
            station.connectors, is_synthetic=station.is_synthetic,
            data_fresh=fresh, note=note,
        )
