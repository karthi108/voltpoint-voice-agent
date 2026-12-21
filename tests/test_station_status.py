"""Deterministic tests requiring no credentials or commercial AI services."""
import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.adapters.voltpoint_api import VoltPointReadOnlyApi, RealVoltPointApiDisabled
from voltpoint_voice_agent.config import Settings
from voltpoint_voice_agent.models import ConnectorSnapshot, ConnectorState, StationSnapshot
from voltpoint_voice_agent.policies.customer_safety import may_invoke
from voltpoint_voice_agent.services.station_status import StationStatusService

CLOCK = datetime(2026, 10, 29, 9, 0, 0, tzinfo=timezone.utc)


class StationStatusTest(unittest.TestCase):
    def setUp(self) -> None:
        self.service = StationStatusService(demo_stations(CLOCK), clock=lambda: CLOCK)

    def test_franconville_partial(self) -> None:
        result = self.service.lookup("Franconville")
        self.assertEqual(result.lookup_result, "found")
        self.assertEqual(result.assessment, "observed_partially_operational")
        self.assertTrue(result.data_fresh)
        self.assertTrue(result.is_synthetic)
        self.assertEqual(result.data_source, "synthetic_mock_v0.1")
        self.assertEqual(len(result.connectors), 2)

    def test_all_operational(self) -> None:
        self.assertEqual(self.service.lookup("Ready Town").assessment, "observed_operational")

    def test_all_unavailable(self) -> None:
        self.assertEqual(self.service.lookup("Down Town").assessment, "observed_unavailable")

    def test_stale_fails_closed(self) -> None:
        result = self.service.lookup("Stale Town")
        self.assertEqual(result.assessment, "insufficient_data")
        self.assertFalse(result.data_fresh)

    def test_unknown_fails_closed(self) -> None:
        self.assertEqual(self.service.lookup("Unknown Town").assessment, "insufficient_data")

    def test_ambiguous_name(self) -> None:
        result = self.service.lookup("Riverside")
        self.assertEqual(result.lookup_result, "ambiguous")
        self.assertEqual(len(result.options), 2)
        self.assertIsNone(result.assessment)

    def test_unknown_name(self) -> None:
        result = self.service.lookup("Neverland")
        self.assertEqual(result.lookup_result, "not_found")
        self.assertIsNone(result.assessment)

    def test_identifiers_resolve(self) -> None:
        self.assertEqual(self.service.lookup("DEMO-FRANCONVILLE").station_id, "DEMO-FRANCONVILLE")

    def test_names_case_insensitive(self) -> None:
        self.assertEqual(self.service.lookup("  fRaNcOnViLlE ").lookup_result, "found")

    def test_empty_and_excessively_long_inputs_fail_closed(self) -> None:
        self.assertEqual(self.service.lookup(" ").lookup_result, "not_found")
        self.assertEqual(self.service.lookup("x" * 10000).lookup_result, "not_found")

    def test_public_result_always_labels_synthetic(self) -> None:
        output = self.service.lookup("Franconville").as_public_dict()
        self.assertIs(output["is_synthetic"], True)
        self.assertIn("DEMO", output["message"])
        self.assertNotIn("credentials", output)
        self.assertNotIn("raw_ocpp", output)

    def test_future_timestamp_fails_closed(self) -> None:
        future = StationSnapshot(
            "future", "Future Station",
            (ConnectorSnapshot("c1", ConnectorState.AVAILABLE, CLOCK + timedelta(minutes=1)),),
        )
        self.assertEqual(
            StationStatusService([future], clock=lambda: CLOCK).lookup("Future Station").assessment,
            "insufficient_data",
        )

    def test_naive_timestamp_fails_closed(self) -> None:
        naive = StationSnapshot(
            "naive", "Naive Station",
            (ConnectorSnapshot("c1", ConnectorState.AVAILABLE, datetime(2026, 10, 29)),),
        )
        self.assertEqual(
            StationStatusService([naive], clock=lambda: CLOCK).lookup("Naive Station").assessment,
            "insufficient_data",
        )

    def test_no_connectors_fails_closed(self) -> None:
        empty = StationSnapshot("empty", "Empty Station", ())
        self.assertEqual(
            StationStatusService([empty], clock=lambda: CLOCK).lookup("Empty Station").assessment,
            "insufficient_data",
        )

    def test_freshness_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            StationStatusService([], freshness_limit=timedelta(0))

    def test_settings_disallow_live_data(self) -> None:
        with patch.dict(os.environ, {"DATA_SOURCE": "voltpoint", "ENABLE_REMOTE_ACTIONS": "false"}):
            with self.assertRaises(ValueError):
                Settings.from_env()

    def test_settings_disallow_remote_actions(self) -> None:
        with patch.dict(os.environ, {"DATA_SOURCE": "mock", "ENABLE_REMOTE_ACTIONS": "true"}):
            with self.assertRaises(ValueError):
                Settings.from_env()

    def test_real_adapter_cannot_be_constructed(self) -> None:
        with self.assertRaises(RealVoltPointApiDisabled):
            VoltPointReadOnlyApi()

    def test_tool_allowlist_read_only(self) -> None:
        self.assertTrue(may_invoke("get_station_status"))
        for item in ("reset_charger", "approve_refund", "unlock_connector", "create_ticket", "unknown"):
            self.assertFalse(may_invoke(item))


if __name__ == "__main__":
    unittest.main()
