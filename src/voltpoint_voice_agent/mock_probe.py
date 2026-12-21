"""Offline check of tool/business logic. This is NOT the LLM chat session."""
import argparse
import json

from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.models import StatusResult
from voltpoint_voice_agent.services.station_status import StationStatusService


def _format_readable(result: StatusResult) -> str:
    lines = ["DEMO ONLY: Synthetic data, not real VOLTPOINT availability."]
    if result.lookup_result == "found":
        labels = {
            "observed_operational": "Operational (observed)",
            "observed_partially_operational": "Partially operational (observed)",
            "observed_unavailable": "Unavailable (observed)",
            "insufficient_data": "Current availability cannot be confirmed",
        }
        freshness = (
            "Fresh demo observations"
            if result.data_fresh
            else "Unconfirmed (stale, missing or invalid observations)"
        )
        lines.extend([
            f"Station: {result.station_name}",
            f"Station ID: {result.station_id}",
            f"Overall status: {labels.get(result.assessment, 'Current availability cannot be confirmed')}",
            f"Data freshness: {freshness}",
            "",
            (
                "Recorded connector observations (availability unconfirmed):"
                if result.assessment == "insufficient_data"
                else "Connector observations:"
            ),
        ])
        if result.connectors:
            lines.extend(
                f"  {connector.connector_id}: {connector.state.value}"
                for connector in result.connectors
            )
        else:
            lines.append("  No connector observations available.")
        lines.extend(["", "Observed status does not guarantee a successful charging session."])
    elif result.lookup_result == "ambiguous":
        lines.extend([
            f"Station search: {result.requested_station}",
            "Multiple demo stations match. Please choose one:",
        ])
        lines.extend(f"  - {option}" for option in result.options)
    else:
        lines.extend([
            f"Station search: {result.requested_station or '(empty)'}",
            "No matching station found in the demo data.",
        ])
        if result.options:
            lines.append("Possible matches (please confirm):")
            lines.extend(f"  - {option}" for option in result.options)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline synthetic station-status probe")
    parser.add_argument("station", nargs="?", default="Franconville")
    parser.add_argument(
        "--json", action="store_true", help="Print the original structured JSON response."
    )
    args = parser.parse_args()
    result = StationStatusService(demo_stations()).lookup(args.station)
    if args.json:
        print(json.dumps(result.as_public_dict(), ensure_ascii=False, indent=2))
    else:
        print(_format_readable(result))


if __name__ == "__main__":
    main()