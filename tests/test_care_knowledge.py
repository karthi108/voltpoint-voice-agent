"""A09 selected-care content, approval boundary and offline FR/EN checks."""
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from voltpoint_voice_agent.adapters.care_knowledge import validated_care_knowledge
from voltpoint_voice_agent.adapters.mock_knowledge import demo_knowledge
from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.knowledge_models import KnowledgeText
from voltpoint_voice_agent.services.knowledge import KnowledgeService
from voltpoint_voice_agent.services.station_status import StationStatusService
from offline_demo import OfflineDemo

ROOT = Path(__file__).resolve().parents[1]
CLOCK = datetime(2026, 10, 29, 9, 0, tzinfo=timezone.utc)


class CareKnowledgeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = validated_care_knowledge()
        self.service = KnowledgeService(self.entries, allow_care=True)
        self.addCleanup(self.service.close)


    def test_care_records_need_explicit_opt_in(self) -> None:
        with self.assertRaises(ValueError):
            KnowledgeService(self.entries)

    def test_exact_bilingual_questions_are_retrievable(self) -> None:
        for entry in self.entries:
            for language in ("fr", "en"):
                with self.subTest(entry=entry.entry_id, language=language):
                    result = self.service.search(entry.localized(language).question, language)
                    self.assertEqual(result.outcome, "found")
                    self.assertEqual(result.entries, (entry,))
                    self.assertFalse(result.is_synthetic)

    def test_accents_and_cross_language_queries_use_chosen_answer(self) -> None:
        result = self.service.search("EMPREINTE BANCAIRE", "en")
        self.assertEqual(result.entries[0].entry_id, "KB-003")
        self.assertIn("authorization hold", result.entries[0].localized("en").answer)
        self.assertEqual(self.service.search("cout", "fr").entries[0].entry_id, "KB-002")

    def test_real_content_cannot_be_authorized_by_id_and_flag_alone(self) -> None:
        edited = replace(self.entries[0], en=KnowledgeText("Question", "Invented operational instruction"))
        unknown = replace(self.entries[0], entry_id="KB-999")
        for entry in (edited, unknown):
            with self.subTest(identifier=entry.entry_id), self.assertRaises(ValueError):
                KnowledgeService((entry,), allow_care=True)

    def test_changes_to_source_date_scope_or_review_are_rejected(self) -> None:
        entry = self.entries[0]
        changes = (
            replace(entry, fr_reference=replace(entry.fr_reference, url="https://example.invalid")),
            replace(entry, fr_reference=replace(entry.fr_reference, last_edited="2026-10-29")),
            replace(entry, validated_on="2026-10-30"),
            replace(entry, required_method=None),
            replace(entry, review_state="draft"),
        )
        for record in changes:
            with self.subTest(record=record.entry_id), self.assertRaises(ValueError):
                KnowledgeService((record,), allow_care=True)

    def test_care_record_cannot_be_relabelled_as_synthetic(self) -> None:
        with self.assertRaises(ValueError):
            KnowledgeService((replace(self.entries[0], is_synthetic=True),), allow_care=True)

    def test_duplicate_care_id_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            KnowledgeService((self.entries[0], self.entries[0]), allow_care=True)

    def test_qr_question_is_ambiguous_instead_of_guessing_a_procedure(self) -> None:
        result = self.service.search("qr code", "fr")
        self.assertEqual(result.outcome, "ambiguous")
        self.assertEqual({entry.entry_id for entry in result.entries}, {"KB-001", "KB-004"})

    def test_payment_amount_deadline_and_live_status_requests_are_not_answered(self) -> None:
        for query in ("refund deadline", "hold amount", "prix 0.30", "live status", "unlock connector"):
            with self.subTest(query=query):
                result = self.service.search(query, "en")
                self.assertEqual(result.outcome, "not_found")
                self.assertFalse(result.is_synthetic)

    def test_mixed_collection_preserves_per_result_synthetic_label(self) -> None:
        with KnowledgeService((*self.entries, *demo_knowledge()), allow_care=True) as service:
            self.assertFalse(service.is_synthetic)
            self.assertTrue(service.search("help", "en").is_synthetic)
            self.assertFalse(service.search("bank hold", "en").is_synthetic)


class CareConsoleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.service = KnowledgeService(validated_care_knowledge(), allow_care=True)
        self.addCleanup(self.service.close)
        self.demo = OfflineDemo(
            self.service, StationStatusService(demo_stations(CLOCK), clock=lambda: CLOCK), "fr",
        )

    def test_knowledge_is_labelled_user_validated_and_source_date_is_not_freshness(self) -> None:
        answer = self.demo.respond("prix")
        self.assertIn("FAQ relues par l'utilisateur", answer)
        self.assertNotIn("données synthétiques", answer)
        self.assertIn("KB-002", answer)
        self.assertIn("cf71ecbfc80315b9acd03253bc396cbb", answer)
        self.assertIn("Source modifiée le 2025-03-13", answer)
        self.assertIn("relecture utilisateur le 2026-10-29", answer)
        self.assertIn("actualité non revérifiée", answer)

    def test_language_switch_uses_english_answer_and_source(self) -> None:
        self.demo.respond("/lang en")
        answer = self.demo.respond("prix")
        self.assertIn("Check the price shown", answer)
        self.assertIn("632db79174a9a4b6b0db1bf7cbeb6565", answer)
        self.assertIn("user-validated FAQs", answer)

    def test_app_guidance_waits_for_method_and_pending_answer_follows_language(self) -> None:
        answer = self.demo.respond("démarrer")
        self.assertIn("/method app", answer)
        self.assertNotIn("scannez", answer)
        self.demo.respond("/lang en")
        answer = self.demo.respond("/method app")
        self.assertIn("scan the QR code", answer)
        self.assertIn("KB-001", answer)

    def test_other_method_never_gets_app_specific_instructions(self) -> None:
        self.demo.respond("démarrer")
        answer = self.demo.respond("/method other")
        self.assertIn("ne couvre pas cet autre parcours", answer)
        self.assertNotIn("scannez", answer)
        answer = self.demo.respond("CGV")
        self.assertNotIn("après avoir scanné", answer)

    def test_method_can_be_reset_and_invalid_choice_preserves_scope(self) -> None:
        self.demo.respond("/method app")
        self.assertIn("Choisissez /method", self.demo.respond("/method greenway"))
        self.assertEqual(self.demo.charging_method, "voltpoint_app")
        self.demo.respond("/method unknown")
        answer = self.demo.respond("CGV")
        self.assertIn("Quelle méthode", answer)
        self.assertNotIn("Vous pouvez consulter", answer)

    def test_terms_answer_requires_app_scope(self) -> None:
        self.demo.respond("/lang en")
        self.assertIn("Which method", self.demo.respond("terms"))
        answer = self.demo.respond("/method app")
        self.assertIn("terms and conditions are available", answer)
        self.assertIn("KB-004", answer)

    def test_general_price_and_hold_answers_do_not_require_app_scope(self) -> None:
        self.demo.respond("/method other")
        self.assertIn("Consultez le tarif", self.demo.respond("prix"))
        self.assertIn("réserve temporairement", self.demo.respond("empreinte bancaire"))

    def test_station_data_keeps_synthetic_label_in_care_mode(self) -> None:
        self.demo.respond("/lang en")
        answer = self.demo.respond("/station Franconville")
        self.assertIn("[OFFLINE DEMO — synthetic data]", answer)
        self.assertNotIn("user-validated FAQs", answer)
        self.assertIn("synthetic_mock_v0.1", answer)
        self.assertIn("2026-10-29T08:59:00+00:00", answer)
        self.assertIn("Current availability unconfirmed", self.demo.respond("/station Stale Town"))

    def test_missing_and_ambiguous_queries_do_not_invent_answers(self) -> None:
        self.demo.respond("/lang en")
        self.assertIn("No confirmed answer", self.demo.respond("refund deadline"))
        answer = self.demo.respond("qr code")
        self.assertIn("Several records match", answer)
        self.assertNotIn("scan the QR code for", answer)
        self.assertNotIn("after you scan", answer)

    def test_help_and_unsupported_actions_explain_bounded_mode(self) -> None:
        answer = self.demo.respond("/help")
        self.assertIn("4 FAQ relues", answer)
        self.assertIn("/method app|other|unknown", answer)
        self.assertIn("Unknown command", self.demo.respond("/lang en") + self.demo.respond("/unlock"))

    def test_pending_question_is_replaced_by_new_question(self) -> None:
        self.demo.respond("démarrer")
        self.demo.respond("prix")
        answer = self.demo.respond("/method app")
        self.assertIn("Méthode :", answer)
        self.assertNotIn("scannez", answer)

    def test_urls_are_displayed_without_opening_network_connections(self) -> None:
        with patch("socket.create_connection", side_effect=AssertionError("No network")), \
             patch("socket.socket.connect", side_effect=AssertionError("No network")), \
             patch("socket.getaddrinfo", side_effect=AssertionError("No DNS")):
            self.assertIn("https://kb.voltpoint.example", self.demo.respond("prix"))
            self.assertIn("DEMO-FRANCONVILLE", self.demo.respond("/station Franconville"))


class CareEntrypointTest(unittest.TestCase):
    def run_cli(self, *arguments: str, input_text: str | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", str(ROOT / "src/offline_demo.py"), *arguments],
            input=input_text, capture_output=True, text=True, encoding="utf-8", timeout=15, cwd=ROOT,
        )

    def test_one_shot_care_answers_in_both_languages(self) -> None:
        for language, query, expected in (
            ("fr", "prix", "Consultez le tarif"), ("en", "bank hold", "temporarily reserves an amount"),
        ):
            with self.subTest(language=language):
                result = self.run_cli("--knowledge", "care", "--lang", language, "--question", query)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                self.assertIn(expected, result.stdout)

    def test_interactive_care_clarification_language_status_and_exit(self) -> None:
        result = self.run_cli(
            "--knowledge", "care",
            input_text="démarrer\n/lang en\n/method app\n/station Franconville\n/quit\n",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Quelle méthode", result.stdout)
        self.assertIn("scan the QR code", result.stdout)
        self.assertIn("[OFFLINE DEMO — synthetic data]", result.stdout)
        self.assertIn("Session ended", result.stdout)

    def test_invalid_knowledge_mode_is_rejected(self) -> None:
        result = self.run_cli("--knowledge", "production", "--question", "price")
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid choice", result.stderr)

    def test_care_unknown_question_still_uses_safe_fallback(self) -> None:
        result = self.run_cli("--knowledge", "care", "--lang", "en", "--question", "refund deadline")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("No confirmed answer", result.stdout)


if __name__ == "__main__":
    unittest.main()
