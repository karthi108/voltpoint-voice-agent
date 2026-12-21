"""Stable, provider-independent domain models for read-only charger status."""
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Literal


class ConnectorState(str, Enum):
    AVAILABLE = "Available"
    CHARGING = "Charging"
    FAULTED = "Faulted"
    UNAVAILABLE = "Unavailable"
    DISCONNECTED = "Disconnected"
    UNKNOWN = "Unknown"


@dataclass(frozen=True)
class ConnectorSnapshot:
    connector_id: str
    state: ConnectorState
    observed_at: datetime


@dataclass(frozen=True)
class StationSnapshot:
    station_id: str
    display_name: str
    connectors: tuple[ConnectorSnapshot, ...]
    is_synthetic: bool = True


StationAssessment = Literal[
    "observed_operational",
    "observed_partially_operational",
    "observed_unavailable",
    "insufficient_data",
]


@dataclass(frozen=True)
class StatusResult:
    lookup_result: Literal["found", "ambiguous", "not_found"]
    requested_station: str
    assessment: StationAssessment | None
    station_id: str | None
    station_name: str | None
    connectors: tuple[ConnectorSnapshot, ...]
    options: tuple[str, ...] = ()
    is_synthetic: bool = True
    data_source: str = "synthetic_mock_v0.1"
    data_fresh: bool = False
    note: str = "This is synthetic demonstration data, not a real VOLTPOINT status."

    def as_public_dict(self) -> dict[str, object]:
        """Deliberately exclude internal tokens, logs and backend identifiers."""
        return {
            "lookup_result": self.lookup_result,
            "requested_station": self.requested_station,
            "station_name": self.station_name,
            "station_id": self.station_id,
            "assessment": self.assessment,
            "data_fresh": self.data_fresh,
            "is_synthetic": self.is_synthetic,
            "data_source": self.data_source,
            "connectors": [
                {
                    "connector_id": connector.connector_id,
                    "status": connector.state.value,
                    "observed_at_utc": connector.observed_at.isoformat(),
                }
                for connector in self.connectors
            ],
            "possible_matches": list(self.options),
            "message": self.note,
        }
