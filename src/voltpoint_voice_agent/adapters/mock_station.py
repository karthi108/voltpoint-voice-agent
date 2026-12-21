"""Approved-for-development synthetic fixtures, never real VOLTPOINT telemetry."""
from datetime import datetime, timedelta, timezone
from voltpoint_voice_agent.models import (
    ConnectorSnapshot,
    ConnectorState,
    StationSnapshot,
)


def demo_stations(now: datetime | None = None) -> tuple[StationSnapshot, ...]:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("Fixture clock must be timezone-aware")

    def connector(code: str, state: ConnectorState, minutes_old: int = 1) -> ConnectorSnapshot:
        return ConnectorSnapshot(code, state, now - timedelta(minutes=minutes_old))

    # Franconville's connector status comes from the VOLTPOINT dummy backend (CPMS-style states).
    # The other towns below are fixed test fixtures (stale, unknown, offline cases).
    from voltpoint_voice_agent.backend import voice_connector_states

    franconville = tuple(
        connector(f"DEMO-CONNECTOR-{n}", ConnectorState(state))
        for n, state in enumerate(voice_connector_states("franconville"), start=1)
    )
    return (
        StationSnapshot("DEMO-FRANCONVILLE", "Franconville (DEMO)", franconville),
        StationSnapshot(
            "DEMO-READY", "Ready Town (DEMO)",
            (
                connector("DEMO-CONNECTOR-3", ConnectorState.AVAILABLE),
                connector("DEMO-CONNECTOR-4", ConnectorState.CHARGING),
            ),
        ),
        StationSnapshot(
            "DEMO-DOWN", "Down Town (DEMO)",
            (
                connector("DEMO-CONNECTOR-5", ConnectorState.FAULTED),
                connector("DEMO-CONNECTOR-6", ConnectorState.DISCONNECTED),
            ),
        ),
        StationSnapshot(
            "DEMO-STALE", "Stale Town (DEMO)",
            (connector("DEMO-CONNECTOR-7", ConnectorState.AVAILABLE, 120),),
        ),
        StationSnapshot(
            "DEMO-UNKNOWN", "Unknown Town (DEMO)",
            (connector("DEMO-CONNECTOR-8", ConnectorState.UNKNOWN),),
        ),
        StationSnapshot(
            "DEMO-RIVERSIDE-1", "Riverside North (DEMO)",
            (connector("DEMO-CONNECTOR-9", ConnectorState.AVAILABLE),),
        ),
        StationSnapshot(
            "DEMO-RIVERSIDE-2", "Riverside South (DEMO)",
            (connector("DEMO-CONNECTOR-10", ConnectorState.FAULTED),),
        ),
    )
