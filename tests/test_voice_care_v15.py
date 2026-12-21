"""Offline V1.5 regression tests: no provider SDK or paid calls."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import unittest

from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.services.station_status import StationStatusService
from voltpoint_voice_agent.voice_care_v15 import (
    MockCareJourneyV15, asks_alternative_station, clock_intent,
    demo_alternative_answer, extended_demo_stations, named_v15_station,
    paris_clock_answer, v15_service_answer,
)


class ClockV15Tests(unittest.TestCase):
    def setUp(self):
        self.utc = datetime(2026, 11, 12, 14, 30, tzinfo=timezone.utc)

    def test_natural_variations_route_to_deterministic_clock(self):
        inputs = (
            "What day is today?", "What day it is today?", "What day is it today?",
            "Like, what day it is today?", "What is the date today?",
            "What's today's date?", "What day of the week is it?",
            "What is the date?", "Tell me the day today.",
            "What day today?", "What date today?", "What is today's day?",
        )
        for phrase in inputs:
            with self.subTest(phrase=phrase):
                self.assertEqual(clock_intent(phrase), "date")
                response = paris_clock_answer(phrase, now_utc=self.utc)
                self.assertIn("Thursday, 12 November 2026", response)
                self.assertNotIn("March", response)
                self.assertNotIn("February", response)

    def test_conversational_mixed_prompt_still_hits_clock(self):
        actual = paris_clock_answer(
            "So what else can you help me with? What day it is today?",
            now_utc=self.utc,
        )
        self.assertIn("Thursday, 12 November 2026", actual)
        self.assertIn("refund triage", actual)

    def test_time_in_paris(self):
        ans = paris_clock_answer("What time is it right now?", now_utc=self.utc)
        self.assertIn("15:30", ans)
        self.assertIn("CET", ans)

    def test_french_day_and_time(self):
        ans = paris_clock_answer("On est quel jour ?", "fr", now_utc=self.utc)
        self.assertIn("jeudi 12 novembre 2026", ans)
        ans = paris_clock_answer("Quelle heure est-il maintenant", "fr", now_utc=self.utc)
        self.assertIn("15:30", ans)

    def test_paris_dst_spring_forward(self):
        before = datetime(2026, 3, 29, 0, 59, tzinfo=timezone.utc)
        after = datetime(2026, 3, 29, 1, 1, tzinfo=timezone.utc)
        self.assertIn("01:59", paris_clock_answer("What time is it?", now_utc=before))
        self.assertIn("03:01", paris_clock_answer("What time is it?", now_utc=after))

    def test_paris_dst_fall_back(self):
        before = datetime(2026, 10, 25, 0, 30, tzinfo=timezone.utc)
        after = datetime(2026, 10, 25, 1, 30, tzinfo=timezone.utc)
        self.assertIn("02:30 in Paris (CEST)", paris_clock_answer("What time is it?", now_utc=before))
        self.assertIn("02:30 in Paris (CET)", paris_clock_answer("What time is it?", now_utc=after))

    def test_midnight_crossing_and_year_change(self):
        utc = datetime(2026, 12, 31, 23, 30, tzinfo=timezone.utc)
        self.assertIn("Friday, 1 January 2027", paris_clock_answer("What day is today?", now_utc=utc))

    def test_unsafe_questions_do_not_guess(self):
        for phrase in (
            "When was my refund dated?", "What's the payment date?", "How much time left?",
            "Which station is close to me?", "Today is November twelfth, 2026.",
            "What is my appointment date?", "What time does the train arrive?",
        ):
            with self.subTest(phrase=phrase):
                self.assertIsNone(clock_intent(phrase))
        ans = paris_clock_answer("What time is it in Tokyo?", now_utc=self.utc)
        self.assertIn("only provide the Paris", ans)

    def test_naive_time_refused(self):
        ans = paris_clock_answer("What day is today?", now_utc=datetime(2026, 11, 12))
        self.assertIn("can't read a valid system clock", ans)


class NewStationsV15Tests(unittest.TestCase):
    def setUp(self):
        self.clock = datetime(2026, 11, 12, 14, 35, tzinfo=timezone.utc)
        self.original = demo_stations(self.clock)
        self.extended = extended_demo_stations(self.original)
        self.service = StationStatusService(
            self.extended, freshness_limit=timedelta(minutes=10), clock=lambda: self.clock,
        )

    def test_two_extra_stations_and_existing_unchanged(self):
        self.assertEqual(len(self.extended), len(self.original) + 2)
        self.assertEqual(self.extended[:len(self.original)], self.original)
        self.assertEqual(self.extended[-2].display_name, "Ermont (DEMO)")
        self.assertEqual(self.extended[-1].display_name, "Sannois (DEMO)")
        self.assertTrue(all(s.is_synthetic for s in self.extended))

    def test_names_resolve_without_guessing(self):
        for name, station_id in (("Ermont", "DEMO-ERMONT"), ("Sannois", "DEMO-SANNOIS")):
            with self.subTest(name=name):
                result = self.service.lookup(name)
                self.assertEqual(result.station_id, station_id)
                self.assertTrue(result.data_fresh)
        self.assertIsNone(named_v15_station("Do you mean Ermont or Sannois?"))
        self.assertEqual(named_v15_station("How much is Ermont?"), "Ermont")

    def test_alternatives_validate_synthetic_evidence(self):
        evidence = (self.service.lookup("Ermont").as_public_dict(),
                    self.service.lookup("Sannois").as_public_dict())
        ans = demo_alternative_answer(evidence)
        self.assertIn("2 available", ans)
        self.assertIn("1", ans)
        self.assertIn("not verified", ans)

    def test_stale_data_cannot_claim_available(self):
        good = self.service.lookup("Ermont").as_public_dict()
        bad = self.service.lookup("Sannois").as_public_dict()
        bad["data_fresh"] = False
        ans = demo_alternative_answer((good, bad))
        self.assertIn("cannot confirm", ans)
        self.assertNotIn("has 1", ans)

    def test_evidence_cannot_be_swapped(self):
        a = self.service.lookup("Sannois").as_public_dict()
        b = self.service.lookup("Ermont").as_public_dict()
        self.assertIn("cannot confirm", demo_alternative_answer((a, b)))

    def test_detect_nearby_chargers_not_transit(self):
        for text in ("Are there nearby charging stations?", "Any other charger?",
                     "Where else can I charge?", "I need another station"):
            with self.subTest(text=text):
                self.assertTrue(asks_alternative_station(text))
        for text in ("Is there a metro nearby?", "Find my refund", "How much is the price?"):
            with self.subTest(text=text):
                self.assertFalse(asks_alternative_station(text))

    def test_new_station_demo_pricing_per_station(self):
        first = v15_service_answer("How much for 20 kWh?", "Ermont (DEMO)")
        second = v15_service_answer("How much for 20 kWh?", "Sannois (DEMO)")
        self.assertIn("0.49", first[0])
        self.assertIn("9.80", first[0])
        self.assertIn("0.59", second[0])
        self.assertIn("11.80", second[0])
        self.assertIn("not a VOLTPOINT tariff", first[0])

    def test_new_station_multitopic_requires_evidence(self):
        question = "Which connector should I use, and what's the price?"
        without = v15_service_answer(question, "Ermont (DEMO)")[0]
        self.assertIn("can't confirm", without)
        with_evidence = v15_service_answer(
            question, "Ermont (DEMO)", evidence=self.service.lookup("Ermont").as_public_dict()
        )[0]
        self.assertIn("0.49", with_evidence)
        self.assertIn("available", with_evidence)

    def test_no_fabricated_transit(self):
        result = v15_service_answer("Is the metro nearby?", "Sannois (DEMO)")
        self.assertIn("No real transport stops", result[0])

    def test_unknown_station_does_not_gain_new_price(self):
        result = v15_service_answer("What's the price?", "Other Unknown Station")
        self.assertIn("no confirmed", result[0].lower())

    def test_duplicate_fixtures_fail_closed(self):
        with self.assertRaises(ValueError):
            extended_demo_stations(self.extended)


class CareV15Tests(unittest.TestCase):
    def setUp(self):
        self.care = MockCareJourneyV15()

    def test_refund_request_triage(self):
        reply = self.care.respond("I want a refund because charging failed")
        self.assertEqual(reply.outcome, "refund_clarify_payment_state")
        self.assertIn("pending authorization", reply.message)
        self.assertEqual(self.care.topic, "refund")

    def test_pending_authorization_never_promises_refund(self):
        reply = self.care.respond("I need a refund for a pending authorization")
        self.assertEqual(reply.outcome, "refund_pending_authorization")
        self.assertIn("cannot release funds", reply.message)

    def test_pending_authorization_followup_is_explained(self):
        self.care.respond("I want a refund")
        reply = self.care.respond("It's still pending")
        self.assertEqual(reply.outcome, "refund_pending_authorization")
        self.assertIn("temporary bank hold", reply.message)

    def test_completed_charge_followup_asks_for_non_sensitive_details(self):
        self.care.respond("I want a refund")
        reply = self.care.respond("It's a completed charge")
        self.assertEqual(reply.outcome, "refund_followup_details_requested")
        self.assertIn("session date", reply.message)

    def test_duplicate_charge_collects_sanitized_amount_and_date(self):
        self.care.respond("I was charged twice")
        reply = self.care.respond("18.50 euros on 2026-11-10")
        self.assertEqual(reply.outcome, "refund_details_recorded")
        self.assertEqual(self.care.approx_amount_eur, "18.50")
        self.assertEqual(self.care.session_date, "2026-11-10")
        self.assertIn("duplicate_charge_reported", self.care.summary("Franconville (DEMO)"))

    def test_completed_charge_classification(self):
        reply = self.care.respond("My payment was completed and I need a refund")
        self.assertEqual(reply.outcome, "refund_completed_triage")

    def test_ordinary_charging_not_a_refund(self):
        self.assertIsNone(self.care.respond("Where do I charge my car?"))
        self.assertIsNone(self.care.respond("How do I connect my charger?"))

    def test_real_human_request_is_consent_gated(self):
        req = self.care.respond("Please connect me to a real human L2 agent")
        self.assertEqual(req.outcome, "handoff_consent_requested")
        self.assertFalse(self.care.handoff_prepared)
        reply = self.care.respond("Yes please", station="Franconville (DEMO)")
        self.assertEqual(reply.outcome, "handoff_draft_ready")
        self.assertIn("No real transfer", reply.message)
        self.assertTrue(self.care.handoff_prepared)

    def test_no_consent_no_handoff(self):
        self.care.respond("I want to talk to a human agent")
        cancelled = self.care.respond("No thanks")
        self.assertEqual(cancelled.outcome, "handoff_cancelled")
        self.assertFalse(self.care.handoff_prepared)

    def test_yes_without_request_does_not_transfer(self):
        self.assertIsNone(self.care.respond("yes"))
        self.assertFalse(self.care.handoff_prepared)

    def test_unrelated_input_does_not_infer_consent(self):
        self.care.respond("Transfer me to an agent")
        self.care.respond("Can you tell me the price?")
        self.assertFalse(self.care.handoff_consent_pending)
        self.assertFalse(self.care.handoff_prepared)

    def test_suspicious_card_data_is_rejected_and_not_stored(self):
        self.care.respond("I need a refund")
        reply = self.care.respond("Card number 4111 1111 1111 1111")
        self.assertEqual(reply.outcome, "sensitive_payment_data_rejected")
        summary = self.care.summary("Franconville (DEMO)")
        self.assertNotIn("4111", summary)

    def test_wrong_or_excessive_amount_not_saved(self):
        self.care.respond("Need a refund")
        self.care.respond("20000 euros on 2026-11-11")
        self.assertIsNone(self.care.approx_amount_eur)
        self.assertEqual(self.care.session_date, "2026-11-11")

    def test_no_real_customer_data_leaves_memory(self):
        self.care.respond("I want a refund 13 euros")
        self.care.respond("I want to talk to a human")
        self.care.respond("Yes")
        self.care.reset()
        self.assertIsNone(self.care.topic)
        self.assertIsNone(self.care.approx_amount_eur)
        self.assertFalse(self.care.handoff_prepared)


class AgentRoutingV15Tests(unittest.TestCase):
    def test_clock_route_before_llm_request(self):
        agent = (Path(__file__).resolve().parents[1] / "src" / "agent.py").read_text(encoding="utf-8-sig")
        self.assertIn("VOLTPOINT_VOICE_V15", agent)
        idx = agent.index("paris_clock_answer(spoken_input")
        budget_idx = agent.index('self._budget.begin_case(', idx)
        self.assertLess(idx, budget_idx)
        self.assertIn("VOICE_PARIS_CLOCK: deterministic", agent)

    def test_integration_contains_no_new_providers(self):
        agent = (Path(__file__).resolve().parents[1] / "src" / "agent.py").read_text(encoding="utf-8-sig")
        self.assertIn('VOICE_DEMO_TIMER_ARMED: 300s', agent)
        self.assertIn('max_retry=0', agent)
        self.assertIn('VOICE_NOISE_ISOLATION:', agent)
        self.assertIn('extended_demo_stations(demo_stations())', agent)
        self.assertIn('VOICE_CARE_V15:', agent)


if __name__ == "__main__":
    unittest.main()
