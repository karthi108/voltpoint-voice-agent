"""Fail-closed configuration. Reading settings never reads credentials or calls a provider."""
from dataclasses import dataclass
from decimal import Decimal
import os

from voltpoint_voice_agent.usage_budget import BudgetLimits, ModelCallsDisabled, RunPermission, money


def _flag(name: str) -> bool:
    value = os.getenv(name, "false").strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no", ""):
        return False
    raise ValueError(name + " must be an explicit boolean")


@dataclass(frozen=True)
class Settings:
    data_source: str = "mock"
    text_model: str = "openai/gpt-5-mini"
    voice_model: str = "openai/gpt-realtime-2.1-mini"
    status_max_age_minutes: int = 10
    reply_language: str = "fr"
    model_calls_enabled: bool = False
    care_processing_approved: bool = False
    sdk_setup_verified: bool = False
    inference_route_verified: bool = False
    free_plan_verified: bool = False
    text_model_explicit: bool = False
    available_free_credit_usd: Decimal = Decimal("0")
    knowledge_mode: str = "care"
    synthetic_voice_test_approved: bool = False
    unknown_region_accepted: bool = False
    unknown_credit_accepted: bool = False

    def __post_init__(self) -> None:
        if self.knowledge_mode not in ("care", "demo"):
            raise ValueError("KNOWLEDGE_MODE must be care or demo")

    def require_inference_access(self) -> RunPermission:
        # Operator flags are technical interlocks, not independent business-approval evidence.
        if self.synthetic_voice_test_approved is True and (
            self.knowledge_mode != "demo" or self.data_source != "mock"
        ):
            raise ModelCallsDisabled("Synthetic test consent cannot authorize Care or live data")
        permission = RunPermission(
            model_calls_enabled=self.model_calls_enabled,
            care_processing_approved=self.care_processing_approved,
            route_verified=self.sdk_setup_verified is True and self.inference_route_verified is True,
            free_plan_verified=self.free_plan_verified,
            model=self.text_model if self.text_model_explicit is True else "",
            available_free_credit_usd=self.available_free_credit_usd,
            synthetic_only=self.synthetic_voice_test_approved is True,
            synthetic_processing_approved=self.synthetic_voice_test_approved is True,
            unknown_region_accepted=self.unknown_region_accepted,
            unknown_credit_accepted=self.unknown_credit_accepted,
        )
        permission.require(money(BudgetLimits().ceiling_usd))
        return permission

    @classmethod
    def from_env(cls) -> "Settings":
        source = os.getenv("DATA_SOURCE", "mock").strip().lower()
        if source != "mock":
            raise ValueError("Only DATA_SOURCE=mock is enabled")
        if os.getenv("ENABLE_REMOTE_ACTIONS", "false").lower() not in ("false", "0", "no", ""):
            raise ValueError("Remote actions are permanently disabled")
        minutes = int(os.getenv("STATUS_MAX_AGE_MINUTES", "10"))
        if not 1 <= minutes <= 60:
            raise ValueError("STATUS_MAX_AGE_MINUTES must be between 1 and 60")
        language = os.getenv("REPLY_LANGUAGE", "fr").strip().lower()
        if language not in ("fr", "en"):
            raise ValueError("REPLY_LANGUAGE must be fr or en")
        selected = os.getenv("LIVEKIT_TEXT_MODEL", "").strip()
        knowledge_mode = os.getenv("KNOWLEDGE_MODE", "care").strip().lower()
        return cls(
            knowledge_mode=knowledge_mode,
            data_source=source, text_model=selected or "openai/gpt-5-mini",
            voice_model=os.getenv("LIVEKIT_VOICE_MODEL", "openai/gpt-realtime-2.1-mini"),
            status_max_age_minutes=minutes, reply_language=language,
            model_calls_enabled=_flag("ENABLE_MODEL_CALLS"),
            care_processing_approved=_flag("CARE_MODEL_PROCESSING_APPROVED"),
            sdk_setup_verified=_flag("LIVEKIT_SDK_SETUP_VERIFIED"),
            inference_route_verified=_flag("INFERENCE_ROUTE_VERIFIED"),
            free_plan_verified=_flag("FREE_PLAN_VERIFIED"),
            text_model_explicit=bool(selected),
            available_free_credit_usd=money(os.getenv("VERIFIED_FREE_CREDIT_USD", "0")),
            synthetic_voice_test_approved=(
                _flag("SYNTHETIC_VOICE_TEST_APPROVED")
                and _flag("ENABLE_VOICE_DEMO")
                and _flag("VOICE_USAGE_APPROVED")
            ),
            unknown_region_accepted=_flag("UNKNOWN_INFERENCE_REGION_ACCEPTED_FOR_SYNTHETIC_TEST"),
            unknown_credit_accepted=_flag("UNKNOWN_CREDIT_ACCEPTED_FOR_SYNTHETIC_TEST"),
        )
