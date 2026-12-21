"""Local per-run accounting controls. No provider client, credentials or file I/O."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
from typing import Mapping


class ModelCallsDisabled(PermissionError):
    pass


class BudgetStopped(RuntimeError):
    pass


def money(value: object) -> Decimal:
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError("Invalid monetary value") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError("Money must be finite and non-negative")
    return amount


def count(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(name + " must be a non-negative integer")
    return value


# Published nominal short-context rates checked during A10, not account billing proof.
MODEL_RATES = {
    "openai/gpt-5.6-luna": (Decimal("0.20"), Decimal("1.20")),
    "openai/gpt-6-luna": (Decimal("0.10"), Decimal("0.50")),
}


@dataclass(frozen=True)
class RunPermission:
    model_calls_enabled: bool = False
    care_processing_approved: bool = False
    route_verified: bool = False
    free_plan_verified: bool = False
    model: str = ""
    available_free_credit_usd: Decimal = Decimal("0")

    synthetic_only: bool = False
    synthetic_processing_approved: bool = False
    unknown_region_accepted: bool = False
    unknown_credit_accepted: bool = False

    def require(self, ceiling: Decimal) -> None:
        if self.synthetic_only is True:
            if self.model_calls_enabled is not True or self.synthetic_processing_approved is not True:
                raise ModelCallsDisabled("Synthetic model execution and processing consent required")
            if self.route_verified is not True and self.unknown_region_accepted is not True:
                raise ModelCallsDisabled("Unknown synthetic inference region requires acceptance")
            if not isinstance(self.model, str) or self.model not in MODEL_RATES:
                raise ModelCallsDisabled("An explicitly selected supported model is required; no fallback")
            if money(self.available_free_credit_usd) < ceiling and self.unknown_credit_accepted is not True:
                raise ModelCallsDisabled("Unknown synthetic credit requires acceptance")
            return
        if not all(value is True for value in (
            self.model_calls_enabled, self.care_processing_approved,
            self.route_verified, self.free_plan_verified,
        )):
            raise ModelCallsDisabled("Model calls require separate execution, processing and route approval")
        if not isinstance(self.model, str) or self.model not in MODEL_RATES:
            raise ModelCallsDisabled("An explicitly selected supported model is required; no fallback")
        if money(self.available_free_credit_usd) < ceiling:
            raise ModelCallsDisabled("Insufficient verified free credit for the proposed ceiling")


@dataclass(frozen=True)
class BudgetLimits:
    ceiling_usd: Decimal = Decimal("0.50")
    max_requests: int = 240
    max_requests_per_case: int = 6
    max_cases: int = 40
    input_reservation_tokens: int = 24576
    max_completion_tokens: int = 500
    # 3 Dec 2026 local call: 16000 bytes left the agent silent 3 times (system prompt +
    # station tool JSON). 32000 bytes is ~8k tokens, inside input_reservation_tokens.
    context_byte_limit: int = 32000
    price_buffer: Decimal = Decimal("1.5")

    def __post_init__(self) -> None:
        if money(self.ceiling_usd) <= 0:
            raise ValueError("A positive usage ceiling is required")
        for name in ("max_requests", "max_requests_per_case", "max_cases",
                     "input_reservation_tokens", "max_completion_tokens", "context_byte_limit"):
            if count(getattr(self, name), name) == 0:
                raise ValueError(name + " must be positive")
        if money(self.price_buffer) < 1:
            raise ValueError("Price buffer cannot discount the published nominal rate")


@dataclass(frozen=True)
class Reservation:
    request_id: int
    case_id: str
    exposure_usd: Decimal
    input_limit: int
    output_limit: int


class UsageBudget:
    """Serial, in-memory reservations. Operator flags are not independent approval proof."""

    def __init__(self, permission: RunPermission | None = None, limits: BudgetLimits | None = None) -> None:
        self.permission = permission or RunPermission()
        self.limits = limits or BudgetLimits()
        self.requests_reserved = 0
        self.usage_recorded = 0
        self.estimated_usage_usd = Decimal("0")
        self.unreconciled_exposure_usd = Decimal("0")
        self._active: Reservation | None = None
        self._case_id: str | None = None
        self._case_counts: dict[str, int] = {}
        self.halt_reason: str | None = None
        self.events: list[dict[str, object]] = []

    def begin_case(self, case_id: str) -> None:
        if not isinstance(case_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", case_id):
            raise ValueError("Use a bounded, non-personal case identifier")
        if self._active is not None:
            raise BudgetStopped("Cannot change case during an active request")
        if case_id not in self._case_counts:
            if len(self._case_counts) >= self.limits.max_cases:
                raise BudgetStopped("Case limit reached")
            self._case_counts[case_id] = 0
        self._case_id = case_id

    def _cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        input_rate, output_rate = MODEL_RATES[self.permission.model]
        return (
            (Decimal(input_tokens) * input_rate + Decimal(output_tokens) * output_rate)
            * money(self.limits.price_buffer) / Decimal("1000000")
        )

    def reserve(self) -> Reservation:
        self.permission.require(money(self.limits.ceiling_usd))
        if self.halt_reason:
            raise BudgetStopped(self.halt_reason)
        if self._active is not None:
            raise BudgetStopped("Concurrent or preemptive requests are not approved")
        if self._case_id is None:
            raise BudgetStopped("Begin an explicit case before requesting inference")
        if self.requests_reserved >= self.limits.max_requests:
            raise BudgetStopped("Run request limit reached")
        if self._case_counts[self._case_id] >= self.limits.max_requests_per_case:
            raise BudgetStopped("Case request limit reached")
        exposure = self._cost(self.limits.input_reservation_tokens, self.limits.max_completion_tokens)
        if self.estimated_usage_usd + self.unreconciled_exposure_usd + exposure > money(self.limits.ceiling_usd):
            raise BudgetStopped("Conservative usage reservation would exceed the ceiling")
        self.requests_reserved += 1
        self._case_counts[self._case_id] += 1
        ticket = Reservation(self.requests_reserved, self._case_id, exposure,
                             self.limits.input_reservation_tokens, self.limits.max_completion_tokens)
        self._active = ticket
        return ticket

    def _require_active(self, ticket: Reservation) -> None:
        if ticket is not self._active:
            raise ValueError("Reservation is not the active request")

    def reconcile(self, ticket: Reservation, usage: Mapping[str, object]) -> None:
        self._require_active(ticket)
        try:
            input_tokens = count(usage.get("input_tokens"), "input_tokens")
            output_tokens = count(usage.get("output_tokens"), "output_tokens")
            cached = count(usage.get("cached_input_tokens", 0), "cached_input_tokens")
            reasoning = usage.get("reasoning_output_tokens")
            if reasoning is not None:
                reasoning = count(reasoning, "reasoning_output_tokens")
            if cached > input_tokens or (reasoning is not None and reasoning > output_tokens):
                raise ValueError("Usage subcategories exceed total tokens")
        except (ValueError, AttributeError):
            self.fail(ticket, "usage_missing_or_invalid")
            raise BudgetStopped("Missing or invalid usage; further requests stopped") from None
        self.estimated_usage_usd += self._cost(input_tokens, output_tokens)
        self.usage_recorded += 1
        self._active = None
        self.events.append({
            "request_id": ticket.request_id, "case_id": ticket.case_id,
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "cached_input_tokens": cached, "reasoning_output_tokens": reasoning,
        })
        if input_tokens > ticket.input_limit or output_tokens > ticket.output_limit:
            self.halt_reason = "Reported usage exceeded the conservative reservation"
        if self.estimated_usage_usd + self.unreconciled_exposure_usd > money(self.limits.ceiling_usd):
            self.halt_reason = "Reported usage exceeded the application ceiling"
        if self.halt_reason:
            raise BudgetStopped(self.halt_reason)

    def cancel(self, ticket: Reservation) -> None:
        """Retain the full unknown exposure after an intentional interruption.

        No refund, reconciliation claim, automatic retry or new request is made.
        Future user turns still have to pass every reservation limit.
        """
        self._require_active(ticket)
        self.unreconciled_exposure_usd += ticket.exposure_usd
        self._active = None
        self.events.append({"request_id": ticket.request_id, "case_id": ticket.case_id,
                            "event": "request_interrupted"})

    def fail(self, ticket: Reservation, reason: str = "request_failed") -> None:
        self._require_active(ticket)
        self.unreconciled_exposure_usd += ticket.exposure_usd
        self._active = None
        # No exception body, prompt, credential or provider response is stored.
        self.halt_reason = "Request failed or accounting unavailable; no automatic retry/fallback"
        self.events.append({"request_id": ticket.request_id, "case_id": ticket.case_id,
                            "event": reason if reason in ("request_failed", "usage_missing_or_invalid")
                            else "request_failed"})

    @property
    def active(self) -> Reservation | None:
        return self._active

    def summary(self) -> dict[str, object]:
        reserved = self._active.exposure_usd if self._active else Decimal("0")
        remaining = max(Decimal("0"), money(self.limits.ceiling_usd) - self.estimated_usage_usd
                        - self.unreconciled_exposure_usd - reserved)
        return {
            "requests_reserved": self.requests_reserved, "usage_recorded": self.usage_recorded,
            "estimated_usage_usd_with_buffer": str(self.estimated_usage_usd),
            "unreconciled_exposure_usd": str(self.unreconciled_exposure_usd),
            "active_reservation_usd": str(reserved), "remaining_ceiling_usd": str(remaining),
            "halt_reason": self.halt_reason, "actual_provider_cash_charge": "NOT_MEASURED",
            "scope": "local per-run estimate; not a provider billing guarantee",
        }
