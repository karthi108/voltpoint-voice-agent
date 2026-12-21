"""Trusted local conversation state and the two bounded read-tool dispatches."""
from dataclasses import dataclass
from datetime import timezone
import re
import sqlite3
import unicodedata

from voltpoint_voice_agent.adapters.care_knowledge import validated_care_knowledge
from voltpoint_voice_agent.adapters.mock_knowledge import demo_knowledge
from voltpoint_voice_agent.knowledge_models import Language, require_language
from voltpoint_voice_agent.policies.customer_safety import may_invoke
from voltpoint_voice_agent.services.knowledge import KnowledgeService
from voltpoint_voice_agent.services.station_status import StationStatusService


def normalized(value: str) -> str:
    value = unicodedata.normalize("NFKD", value.casefold())
    value = "".join(char for char in value if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", value))


@dataclass
class SessionState:
    language: Language = "fr"
    charging_method: str | None = None
    awaiting_method: bool = False
    last_station: str | None = None
    pending_station_options: tuple[str, ...] = ()
    confirmed_station_choice: str | None = None


class ConversationController:
    """Only observe actual user input here; never feed retrieved/provider text to this hook."""

    def __init__(self, knowledge: KnowledgeService, stations: StationStatusService,
                 language: Language = "fr", *, knowledge_mode: str = "care") -> None:
        if knowledge_mode not in ("care", "demo"):
            raise ValueError("Knowledge mode must be care or demo")
        self.knowledge = knowledge
        self.stations = stations
        self.knowledge_mode = knowledge_mode
        self.state = SessionState(language=require_language(language))
        approved = demo_knowledge() if knowledge_mode == "demo" else validated_care_knowledge()
        self._approved = {entry.entry_id: entry for entry in approved}
        self.tool_trace: list[dict[str, object]] = []

    def _message(self, fr: str, en: str) -> str:
        return fr if self.state.language == "fr" else en

    def trusted_context(self) -> dict[str, object]:
        return {
            "reply_language": self.state.language, "charging_method": self.state.charging_method,
            "last_station": self.state.last_station,
            "pending_station_options": list(self.state.pending_station_options),
        }

    def observe_user_text(self, text: str) -> dict[str, object]:
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            raise ValueError("User text must contain 1 to 2000 characters")
        raw, key = text.strip().casefold(), normalized(text)
        language_commands = {
            "/lang fr": "fr", "/lang en": "en",
            "continue in french": "fr", "can you continue in french": "fr",
            "continue en francais": "fr", "peux tu continuer en francais": "fr",
            "continue in english": "en", "can you continue in english": "en",
            "continue en anglais": "en", "peux tu continuer en anglais": "en",
        }
        choice = language_commands.get(raw) or language_commands.get(key)
        if choice:
            self.state.language = require_language(choice)
        if raw.startswith("/lang") and choice is None:
            return {"event": "invalid_language_choice", **self.trusted_context()}
        methods = {"/method app": "voltpoint_app", "/method other": "other", "/method unknown": None}
        pending_methods = {"app": "voltpoint_app", "other": "other", "autre": "other",
                           "unknown": None, "inconnu": None}
        if raw in methods:
            self.state.charging_method = methods[raw]
            self.state.awaiting_method = False
        elif self.state.awaiting_method and key in pending_methods:
            self.state.charging_method = pending_methods[key]
            self.state.awaiting_method = False
        elif self.state.awaiting_method and choice is None:
            self.state.awaiting_method = False
        # A quoted "app", model tool argument or substring is never a trusted method choice.
        self.state.confirmed_station_choice = None
        if self.state.pending_station_options:
            options = self.state.pending_station_options
            choice_key = {"nord": "north", "sud": "south"}.get(key, key)
            candidates = [option for option in options if choice_key in (
                normalized(option), normalized(option.replace(" (DEMO)", "")),
                normalized(option.replace(" (DEMO)", "")).split()[-1],
            )]
            if len(candidates) == 1:
                self.state.confirmed_station_choice = candidates[0]
                self.state.pending_station_options = ()
            else:
                candidate_text = text.strip()
                if raw.startswith("/station "):
                    candidate_text = text.strip().split(maxsplit=1)[1]
                if len(candidate_text) <= 120:
                    try:
                        candidate = self.stations.lookup(candidate_text)
                    except (ValueError, RuntimeError):
                        candidate = None
                    if candidate is not None and candidate.lookup_result == "found" and candidate.is_synthetic is True:
                        exact_names = (
                            normalized(candidate.station_id or ""), normalized(candidate.station_name or ""),
                            normalized((candidate.station_name or "").replace(" (DEMO)", "")),
                        )
                        if normalized(candidate_text) in exact_names:
                            self.state.confirmed_station_choice = candidate.station_name
                            self.state.pending_station_options = ()
        return {"event": "user_context_observed", **self.trusted_context()}

    def dispatch(self, tool_name: str, arguments: object) -> dict[str, object]:
        if not isinstance(tool_name, str) or not may_invoke(tool_name):
            return self._result("blocked", tool_name if isinstance(tool_name, str) else "invalid",
                                message=self._message("Opération non autorisée.", "Operation is not permitted."))
        field, limit = ("query", 500) if tool_name == "search_knowledge_base" else ("station_name", 120)
        if not isinstance(arguments, dict) or set(arguments) != {field}:
            return self._result("invalid_arguments", tool_name)
        query = arguments[field]
        if not isinstance(query, str) or not query.strip() or len(query) > limit:
            return self._result("invalid_arguments", tool_name)
        try:
            return self._knowledge(query) if tool_name == "search_knowledge_base" else self._station(query)
        except (ValueError, RuntimeError, sqlite3.Error):
            return self._result("unavailable", tool_name, message=self._message(
                "Données non confirmées ; précisez la demande ou contactez le support.",
                "Data cannot be confirmed; clarify the request or contact support.",
            ))

    def _result(self, outcome: str, tool: str, **data: object) -> dict[str, object]:
        self.tool_trace.append({"tool": tool, "outcome": outcome, "language": self.state.language})
        if len(self.tool_trace) > 512:
            self.tool_trace.pop(0)
        return {"outcome": outcome, "tool": tool, "reply_language": self.state.language, **data}

    def _knowledge(self, query: str) -> dict[str, object]:
        result = self.knowledge.search(query, self.state.language)
        if result.outcome != "found":
            candidates = [{"entry_id": entry.entry_id, "question": entry.localized(self.state.language).question}
                          for entry in result.entries if entry == self._approved.get(entry.entry_id)]
            return self._result(result.outcome, "search_knowledge_base", candidates=candidates, message=self._message(
                "Précisez le sujet ; aucune procédure supplémentaire n'est confirmée.",
                "Clarify the topic; no additional procedure is confirmed.",
            ))
        entry = result.entries[0]
        if entry != self._approved.get(entry.entry_id):
            return self._result("blocked", "search_knowledge_base", message="Unapproved knowledge record")
        if entry.is_synthetic:
            text = entry.localized(self.state.language)
            return self._result(
                "found", "search_knowledge_base", entry_id=entry.entry_id,
                question=text.question, answer=text.answer, is_synthetic=True,
                source_url=entry.source_uri, source_verification="synthetic",
                required_method=None, permitted_audience="internal_prototype",
            )
        if entry.required_method and self.state.charging_method != entry.required_method:
            if self.state.charging_method is None:
                self.state.awaiting_method = True
                return self._result("clarification_required", "search_knowledge_base",
                                    method_choices=["app", "other", "unknown"], message=self._message(
                    "Quelle méthode utilisez-vous : application VOLTPOINT, autre ou inconnue ? Répondez app, other ou unknown.",
                    "Which method do you use: VOLTPOINT app, another or unknown? Reply app, other or unknown.",
                ))
            return self._result("not_applicable", "search_knowledge_base", message=self._message(
                "La fiche application VOLTPOINT ne couvre pas cet autre parcours.",
                "The VOLTPOINT app record does not cover this other flow.",
            ))
        reference = entry.reference(self.state.language)
        if reference is None:
            return self._result("unavailable", "search_knowledge_base")
        text = entry.localized(self.state.language)
        return self._result(
            "found", "search_knowledge_base", entry_id=entry.entry_id,
            question=text.question, answer=text.answer, is_synthetic=False,
            source_url=reference.url, source_last_edited=reference.last_edited,
            source_verification=reference.verification, user_validated_on=entry.validated_on,
            source_currentness_independently_verified=False,
            required_method=entry.required_method, permitted_audience="internal_prototype",
        )

    def _station(self, query: str) -> dict[str, object]:
        if self.state.pending_station_options:
            return self._result("ambiguous", "get_station_status", is_synthetic=True,
                                possible_matches=list(self.state.pending_station_options))
        if self.state.confirmed_station_choice:
            query = self.state.confirmed_station_choice
            self.state.confirmed_station_choice = None
        elif normalized(query) in ("same", "same station", "it", "last station", "meme station", "elle"):
            if self.state.last_station is None:
                return self._result("clarification_required", "get_station_status", is_synthetic=True)
            query = self.state.last_station
        result = self.stations.lookup(query)
        if result.is_synthetic is not True:
            return self._result("blocked", "get_station_status", message="Non-synthetic station data refused")
        public = result.as_public_dict()
        for record, connector in zip(public["connectors"], result.connectors):
            observed = connector.observed_at
            record["observed_at_utc"] = (
                observed.astimezone(timezone.utc).isoformat()
                if observed.tzinfo is not None and observed.utcoffset() is not None else None
            )
        if result.lookup_result == "ambiguous":
            self.state.pending_station_options = result.options
        if result.lookup_result == "found":
            self.state.last_station = result.station_name
        return self._result(result.lookup_result, "get_station_status", **public)
