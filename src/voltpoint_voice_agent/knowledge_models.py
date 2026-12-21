"""Provider-independent types for bounded offline knowledge retrieval."""
from dataclasses import dataclass
from typing import Literal

Language = Literal["fr", "en"]
SearchOutcome = Literal["found", "ambiguous", "not_found", "invalid_input"]


def require_language(language: str) -> Language:
    if language not in ("fr", "en"):
        raise ValueError("Language must be fr or en")
    return language


@dataclass(frozen=True)
class KnowledgeText:
    question: str
    answer: str


@dataclass(frozen=True)
class KnowledgeReference:
    url: str
    last_edited: str
    verification: Literal["unverified"] = "unverified"


@dataclass(frozen=True)
class KnowledgeEntry:
    entry_id: str
    source_uri: str
    fr: KnowledgeText
    en: KnowledgeText
    keywords: tuple[str, ...] = ()
    is_synthetic: bool = True
    review_state: Literal["demo_approved", "user_validated", "draft"] = "demo_approved"
    fr_reference: KnowledgeReference | None = None
    en_reference: KnowledgeReference | None = None
    validated_on: str | None = None
    required_method: Literal["voltpoint_app"] | None = None

    def localized(self, language: Language) -> KnowledgeText:
        require_language(language)
        return self.fr if language == "fr" else self.en

    def reference(self, language: Language) -> KnowledgeReference | None:
        require_language(language)
        return self.fr_reference if language == "fr" else self.en_reference


@dataclass(frozen=True)
class KnowledgeSearchResult:
    outcome: SearchOutcome
    language: Language
    entries: tuple[KnowledgeEntry, ...] = ()
    is_synthetic: bool = True
