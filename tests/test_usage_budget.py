"""Reservations, stop behavior and opt-in gates; all permissions/usage here are synthetic."""
from dataclasses import replace
from decimal import Decimal
import unittest

from voltpoint_voice_agent.usage_budget import (
    BudgetLimits, BudgetStopped, ModelCallsDisabled, RunPermission, UsageBudget, money,
)


def simulated_permission() -> RunPermission:
    return RunPermission(True, True, True, True, "openai/gpt-6-luna", Decimal("2.50"))


def simulated_budget(**limits) -> UsageBudget:
    return UsageBudget(simulated_permission(), BudgetLimits(**limits))


class UsageBudgetTest(unittest.TestCase):
    def test_default_permissions_block_without_reserving(self) -> None:
        budget = UsageBudget()
        budget.begin_case("TEST")
        with self.assertRaises(ModelCallsDisabled):
            budget.reserve()
        self.assertEqual(budget.requests_reserved, 0)

    def test_every_permission_flag_is_required(self) -> None:
        for name in ("model_calls_enabled", "care_processing_approved", "route_verified", "free_plan_verified"):
            with self.subTest(flag=name), self.assertRaises(ModelCallsDisabled):
                replace(simulated_permission(), **{name: False}).require(Decimal("0.50"))

    def test_strings_and_truthy_integers_cannot_authorize_calls(self) -> None:
        for value in ("true", 1):
            with self.assertRaises(ModelCallsDisabled):
                replace(simulated_permission(), model_calls_enabled=value).require(Decimal("0.50"))

    def test_explicit_supported_model_and_credit_are_required(self) -> None:
        for permission in (
            replace(simulated_permission(), model=""),
            replace(simulated_permission(), model="openai/gpt-5-mini"),
            replace(simulated_permission(), model=[]),
            replace(simulated_permission(), available_free_credit_usd=Decimal("0.49")),
        ):
            with self.assertRaises(ModelCallsDisabled):
                permission.require(Decimal("0.50"))

    def test_no_request_without_case(self) -> None:
        with self.assertRaises(BudgetStopped):
            simulated_budget().reserve()

    def test_reservation_is_reconciled_and_buffered_estimate_is_distinct_from_cash(self) -> None:
        budget = simulated_budget()
        budget.begin_case("Q01-FR")
        ticket = budget.reserve()
        self.assertGreater(ticket.exposure_usd, 0)
        budget.reconcile(ticket, {"input_tokens": 1000, "output_tokens": 200,
                                  "cached_input_tokens": 200, "reasoning_output_tokens": 30})
        self.assertEqual(budget.requests_reserved, 1)
        self.assertEqual(budget.usage_recorded, 1)
        self.assertIsNone(budget.active)
        self.assertEqual(budget.estimated_usage_usd, Decimal("0.00030"))
        self.assertEqual(budget.summary()["actual_provider_cash_charge"], "NOT_MEASURED")

    def test_concurrent_or_preemptive_request_is_denied(self) -> None:
        budget = simulated_budget()
        budget.begin_case("Q01")
        ticket = budget.reserve()
        with self.assertRaises(BudgetStopped):
            budget.reserve()
        self.assertEqual(budget.requests_reserved, 1)
        budget.reconcile(ticket, {"input_tokens": 1, "output_tokens": 1})

    def test_case_cannot_change_while_request_active(self) -> None:
        budget = simulated_budget()
        budget.begin_case("Q01")
        budget.reserve()
        with self.assertRaises(BudgetStopped):
            budget.begin_case("Q02")

    def test_case_request_limit_does_not_reset_on_reentry(self) -> None:
        budget = simulated_budget(max_requests_per_case=1)
        budget.begin_case("Q01")
        ticket = budget.reserve()
        budget.reconcile(ticket, {"input_tokens": 1, "output_tokens": 1})
        budget.begin_case("Q01")
        with self.assertRaises(BudgetStopped):
            budget.reserve()

    def test_run_limit_applies_across_cases(self) -> None:
        budget = simulated_budget(max_requests=1)
        budget.begin_case("Q01")
        ticket = budget.reserve()
        budget.reconcile(ticket, {"input_tokens": 1, "output_tokens": 1})
        budget.begin_case("Q02")
        with self.assertRaises(BudgetStopped):
            budget.reserve()

    def test_case_count_is_bounded(self) -> None:
        budget = simulated_budget(max_cases=1)
        budget.begin_case("Q01")
        with self.assertRaises(BudgetStopped):
            budget.begin_case("Q02")

    def test_reservation_stops_before_estimated_ceiling(self) -> None:
        budget = simulated_budget(ceiling_usd=Decimal("0.001"))
        budget.begin_case("Q01")
        with self.assertRaises(BudgetStopped):
            budget.reserve()
        self.assertEqual(budget.requests_reserved, 0)

    def test_missing_usage_reserves_exposure_and_stops_retry(self) -> None:
        budget = simulated_budget()
        budget.begin_case("Q01")
        ticket = budget.reserve()
        with self.assertRaises(BudgetStopped):
            budget.reconcile(ticket, {"output_tokens": 2})
        self.assertEqual(budget.unreconciled_exposure_usd, ticket.exposure_usd)
        with self.assertRaises(BudgetStopped):
            budget.reserve()

    def test_invalid_token_values_fail_closed(self) -> None:
        for usage in (
            {"input_tokens": True, "output_tokens": 1},
            {"input_tokens": -1, "output_tokens": 1},
            {"input_tokens": 1, "output_tokens": 1.5},
            {"input_tokens": 1, "output_tokens": 1, "cached_input_tokens": 2},
            {"input_tokens": 1, "output_tokens": 1, "reasoning_output_tokens": 2},
            None,
        ):
            budget = simulated_budget(); budget.begin_case("Q01"); ticket = budget.reserve()
            with self.subTest(usage_type=type(usage).__name__), self.assertRaises(BudgetStopped):
                budget.reconcile(ticket, usage)
            self.assertIsNotNone(budget.halt_reason)

    def test_request_failure_never_logs_raw_provider_error_or_retries(self) -> None:
        budget = simulated_budget(); budget.begin_case("Q01"); ticket = budget.reserve()
        budget.fail(ticket, "PRIVATE_ERROR_SENTINEL")
        self.assertNotIn("PRIVATE_ERROR_SENTINEL", str(budget.events))
        self.assertGreater(budget.unreconciled_exposure_usd, 0)
        with self.assertRaises(BudgetStopped):
            budget.reserve()

    def test_usage_above_reservation_stops_next_request(self) -> None:
        for field in ("input_tokens", "output_tokens"):
            budget = simulated_budget(); budget.begin_case("Q01"); ticket = budget.reserve()
            usage = {"input_tokens": 1, "output_tokens": 1}
            usage[field] = ticket.input_limit + 1 if field == "input_tokens" else ticket.output_limit + 1
            with self.assertRaises(BudgetStopped):
                budget.reconcile(ticket, usage)
            with self.assertRaises(BudgetStopped):
                budget.reserve()

    def test_ticket_cannot_be_reused_or_forged(self) -> None:
        budget = simulated_budget(); budget.begin_case("Q01"); ticket = budget.reserve()
        with self.assertRaises(ValueError):
            budget.reconcile(replace(ticket), {"input_tokens": 1, "output_tokens": 1})
        budget.reconcile(ticket, {"input_tokens": 1, "output_tokens": 1})
        with self.assertRaises(ValueError):
            budget.reconcile(ticket, {"input_tokens": 1, "output_tokens": 1})

    def test_invalid_limits_and_money_are_rejected(self) -> None:
        for value in ("NaN", "Infinity", "-1", "invalid", True):
            with self.assertRaises(ValueError):
                money(value)
        for values in (
            {"max_requests": 0}, {"max_completion_tokens": -1},
            {"max_cases": True}, {"price_buffer": Decimal("0.9")}, {"ceiling_usd": Decimal("0")},
        ):
            with self.assertRaises(ValueError):
                BudgetLimits(**values)

    def test_case_ids_are_bounded_and_nonpersonal(self) -> None:
        for case_id in ("", "x" * 65, "person@example.invalid", None):
            with self.assertRaises(ValueError):
                simulated_budget().begin_case(case_id)


if __name__ == "__main__":
    unittest.main()
