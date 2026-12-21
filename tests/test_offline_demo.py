"""Offline behavior and boundary checks; no packages, credentials or live sources."""
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import subprocess
import sys
import unittest
from unittest.mock import patch

from voltpoint_voice_agent.adapters.mock_knowledge import demo_knowledge
from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.knowledge_models import KnowledgeEntry, KnowledgeText
from voltpoint_voice_agent.models import ConnectorSnapshot, ConnectorState, StationSnapshot
from voltpoint_voice_agent.services.knowledge import KnowledgeService
from voltpoint_voice_agent.services.station_status import StationStatusService
from offline_demo import OfflineDemo

ROOT = Path(__file__).resolve().parents[1]
CLOCK = datetime(2026, 10, 29, 9, 0, tzinfo=timezone.utc)


class KnowledgeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = demo_knowledge()
        self.service = KnowledgeService(self.entries)
        self.addCleanup(self.service.close)

    def test_french_authored_answer_and_provenance(self) -> None:
        result = self.service.search("Où trouver l'aide du démonstrateur ?", "fr")
        self.assertEqual(result.outcome, "found")
        self.assertEqual(result.entries[0].entry_id, "DEMO-KB-HELP")
        self.assertTrue(result.is_synthetic)
        self.assertIn("tapez /help", result.entries[0].localized("fr").answer)
        self.assertEqual(result.entries[0].source_uri, "synthetic://demo-knowledge/help")

    def test_english_authored_answer(self) -> None:
        result = self.service.search("Where is the demo help?", "en")
        self.assertEqual(result.outcome, "found")
        self.assertIn("type /help", result.entries[0].localized("en").answer)

    def test_accent_and_case_normalization(self) -> None:
        for query in ("DONNÉES", "donnees", "Français", "FRANCAIS"):
            with self.subTest(query=query):
                self.assertEqual(self.service.search(query, "fr").outcome, "found")

    def test_query_language_does_not_override_selected_response_language(self) -> None:
        result = self.service.search("aide", "en")
        self.assertEqual(result.language, "en")
        self.assertIn("available commands", result.entries[0].localized(result.language).answer)

    def test_each_fixture_is_retrievable_in_both_languages(self) -> None:
        for entry in self.entries:
            for language in ("fr", "en"):
                with self.subTest(entry=entry.entry_id, language=language):
                    result = self.service.search(entry.localized(language).question, language)
                    self.assertEqual(result.outcome, "found")
                    self.assertEqual(result.entries[0].entry_id, entry.entry_id)

    def test_unrelated_request_is_not_answered_from_a_shared_keyword(self) -> None:
        self.assertEqual(self.service.search("refund help", "en").outcome, "not_found")
        self.assertEqual(self.service.search("remboursement", "fr").outcome, "not_found")

    def test_empty_large_or_nontext_input_is_rejected(self) -> None:
        for query in ("", "  ", "help " * 101, None, "the and le la", "123 " * 200):
            with self.subTest(query_type=type(query).__name__):
                self.assertEqual(self.service.search(query, "en").outcome, "invalid_input")

    def test_too_many_distinct_terms_is_rejected(self) -> None:
        query = " ".join("term" + str(number) for number in range(33))
        self.assertEqual(self.service.search(query, "en").outcome, "invalid_input")

    def test_sql_and_fts_syntax_cannot_execute(self) -> None:
        for query in ('"; DROP TABLE knowledge; --', 'help OR "refund"', "*", "NEAR(help refund)"):
            with self.subTest(query=query):
                self.assertIn(self.service.search(query, "en").outcome, ("not_found", "invalid_input"))
        self.assertEqual(self.service.search("help", "en").outcome, "found")

    def test_ambiguous_match_requests_clarification(self) -> None:
        duplicate_topic = replace(
            self.entries[0], entry_id="DEMO-KB-OTHER", source_uri="synthetic://demo-knowledge/other"
        )
        with KnowledgeService((self.entries[0], duplicate_topic)) as service:
            result = service.search("help", "en")
            self.assertEqual(result.outcome, "ambiguous")
            self.assertEqual(len(result.entries), 2)

    def test_non_synthetic_metadata_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            KnowledgeService((replace(self.entries[0], is_synthetic=False),))

    def test_draft_metadata_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            KnowledgeService((replace(self.entries[0], review_state="draft"),))

    def test_external_provenance_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            KnowledgeService((replace(self.entries[0], source_uri="https://example.invalid/faq"),))

    def test_duplicate_or_non_demo_identifier_is_rejected(self) -> None:
        for entries in ((self.entries[0], self.entries[0]), (replace(self.entries[0], entry_id="CARE-1"),)):
            with self.assertRaises(ValueError):
                KnowledgeService(entries)

    def test_missing_translation_or_malformed_record_is_rejected(self) -> None:
        for entry in (
            replace(self.entries[0], en=KnowledgeText("Question", "")),
            replace(self.entries[0], fr=None),
            replace(self.entries[0], keywords=(17,)),
            object(),
        ):
            with self.subTest(entry_type=type(entry).__name__), self.assertRaises(ValueError):
                KnowledgeService((entry,))

    def test_invalid_language_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.service.search("help", "de")

    def test_index_is_in_memory_and_query_only_after_setup(self) -> None:
        databases = self.service._connection.execute("PRAGMA database_list").fetchall()
        self.assertEqual(databases[0][2], "")
        with self.assertRaises(sqlite3.OperationalError):
            self.service._connection.execute("INSERT INTO knowledge(terms) VALUES ('unexpected')")
        self.assertEqual(self.service.search("help", "en").outcome, "found")

    def test_close_is_idempotent_and_use_after_close_fails(self) -> None:
        self.service.close()
        self.service.close()
        with self.assertRaises(RuntimeError):
            self.service.search("help", "en")


class OfflineConsoleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.knowledge = KnowledgeService(demo_knowledge())
        self.addCleanup(self.knowledge.close)
        self.stations = StationStatusService(demo_stations(CLOCK), clock=lambda: CLOCK)
        self.demo = OfflineDemo(self.knowledge, self.stations)

    def test_default_french_and_explicit_english_switch(self) -> None:
        self.assertIn("DÉMO HORS LIGNE", self.demo.respond("aide"))
        self.assertIn("Language: English", self.demo.respond("/lang en"))
        answer = self.demo.respond("aide")
        self.assertIn("type /help", answer)
        self.assertIn("DEMO-KB-HELP", answer)
        self.assertIn("synthetic://demo-knowledge/help", answer)
        self.assertIn("Langue : français", self.demo.respond("/lang fr"))

    def test_invalid_language_preserves_current_selection(self) -> None:
        self.demo.respond("/lang en")
        self.assertIn("Choose /lang", self.demo.respond("/lang de"))
        self.assertEqual(self.demo.language, "en")

    def test_help_explains_fixed_retrieval_and_commands(self) -> None:
        self.assertIn("sans IA générative", self.demo.respond("/aide"))
        self.demo.respond("/lang en")
        help_text = self.demo.respond("/help")
        self.assertIn("without generative AI", help_text)
        self.assertIn("/station <name>", help_text)

    def test_unknown_empty_and_oversized_input_fail_safely(self) -> None:
        self.demo.respond("/lang en")
        self.assertIn("No confirmed answer", self.demo.respond("refund"))
        for query in ("", " " * 501, "x" * 501, None):
            self.assertIn("500 characters maximum", self.demo.respond(query))
        self.assertIn("Unknown command", self.demo.respond("/reset"))

    def test_knowledge_ambiguity_lists_ids_without_selecting_an_answer(self) -> None:
        entry = demo_knowledge()[0]
        other = replace(entry, entry_id="DEMO-KB-OTHER", source_uri="synthetic://demo-knowledge/other")
        with KnowledgeService((entry, other)) as knowledge:
            demo = OfflineDemo(knowledge, self.stations, "en")
            answer = demo.respond("help")
        self.assertIn("Several records match", answer)
        self.assertIn("DEMO-KB-OTHER", answer)
        self.assertNotIn("type /help to see", answer)

    def test_french_status_includes_connector_states_time_and_provenance(self) -> None:
        answer = self.demo.respond("/station Franconville")
        for expected in (
            "Fonctionnement partiel", "DEMO-FRANCONVILLE", "DEMO-CONNECTOR-1",
            "Disponible", "En défaut", "2026-10-29T08:59:00+00:00", "synthetic_mock_v0.1",
        ):
            self.assertIn(expected, answer)

    def test_english_status_does_not_call_occupied_connector_available(self) -> None:
        self.demo.respond("/lang en")
        answer = self.demo.respond("/station Ready Town")
        self.assertIn("may be occupied", answer)
        self.assertIn("DEMO-CONNECTOR-4 : Charging", answer)
        self.assertNotIn("DEMO-CONNECTOR-4 : Available", answer)
        self.assertIn("do not guarantee", answer)

    def test_stale_and_unknown_status_cannot_confirm_availability_in_either_language(self) -> None:
        for language, expected in (("fr", "Disponibilité actuelle non confirmée"), ("en", "Current availability unconfirmed")):
            self.demo.respond("/lang " + language)
            for station in ("Stale Town", "Unknown Town"):
                with self.subTest(language=language, station=station):
                    self.assertIn(expected, self.demo.respond("/station " + station))
        self.assertIn("Fresh observations: no", self.demo.respond("/station Stale Town"))

    def test_ambiguous_station_requires_a_name_without_guessing_status(self) -> None:
        answer = self.demo.respond("/station Riverside")
        self.assertIn("Plusieurs stations", answer)
        self.assertIn("Riverside North", answer)
        self.assertIn("Riverside South", answer)
        self.assertNotIn("Disponible", answer)

    def test_missing_station_and_missing_argument_fail_safely(self) -> None:
        self.assertIn("Station absente", self.demo.respond("/station Neverland"))
        self.assertIn("120 caractères maximum", self.demo.respond("/station"))
        self.assertIn("120 caractères maximum", self.demo.respond("/station " + "x" * 121))

    def test_naive_timestamp_is_never_labelled_as_utc(self) -> None:
        station = StationSnapshot("DEMO-NAIVE", "Naive", (
            ConnectorSnapshot("DEMO-C", ConnectorState.AVAILABLE, datetime(2026, 10, 29)),
        ))
        demo = OfflineDemo(self.knowledge, StationStatusService((station,), clock=lambda: CLOCK), "en")
        answer = demo.respond("/station Naive")
        self.assertIn("unconfirmed timestamp without timezone", answer)
        self.assertIn("Current availability unconfirmed", answer)

    def test_non_synthetic_station_output_is_refused(self) -> None:
        station = replace(demo_stations(CLOCK)[0], is_synthetic=False)
        demo = OfflineDemo(self.knowledge, StationStatusService((station,), clock=lambda: CLOCK), "en")
        self.assertIn("Non-synthetic data is refused", demo.respond("/station Franconville"))

    def test_network_attempts_blocked_while_both_features_work(self) -> None:
        with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")), \
             patch("socket.create_connection", side_effect=AssertionError("Network forbidden")), \
             patch("socket.getaddrinfo", side_effect=AssertionError("Network forbidden")):
            self.assertIn("DEMO-KB-HELP", self.demo.respond("aide"))
            self.assertIn("DEMO-FRANCONVILLE", self.demo.respond("/station Franconville"))

    def test_quit_ends_session(self) -> None:
        self.assertIn("Session terminée", self.demo.respond("/quitter"))
        self.assertTrue(self.demo.stopped)
        self.assertNotIn("DEMO-FRANCONVILLE", self.demo.respond("/station Franconville"))


class EntrypointTest(unittest.TestCase):
    def run_cli(self, *arguments: str, input_text: str | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", str(ROOT / "src" / "offline_demo.py"), *arguments],
            input=input_text, capture_output=True, text=True, encoding="utf-8", timeout=15, cwd=ROOT,
        )

    def test_one_shot_french_and_english_without_pythonpath(self) -> None:
        for language, query, expected in (("fr", "aide", "tapez /help"), ("en", "help", "type /help")):
            with self.subTest(language=language):
                process = self.run_cli("--lang", language, "--question", query)
                self.assertEqual(process.returncode, 0, process.stderr)
                self.assertEqual(process.stderr, "")
                self.assertIn(expected, process.stdout)

    def test_interactive_language_switch_status_and_quit(self) -> None:
        process = self.run_cli(input_text="/lang en\n/station Franconville\n/quit\n")
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("Language: English", process.stdout)
        self.assertIn("Partially working", process.stdout)
        self.assertIn("Session ended", process.stdout)

    def test_invalid_language_exits_with_usage_error(self) -> None:
        process = self.run_cli("--lang", "de", "--question", "help")
        self.assertEqual(process.returncode, 2)
        self.assertIn("invalid choice", process.stderr)

    def test_eof_exits_without_traceback(self) -> None:
        process = self.run_cli(input_text="")
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertNotIn("Traceback", process.stderr)


if __name__ == "__main__":
    unittest.main()
