"""Bounded offline FAQ search: demo fixtures or an explicitly enabled Care snapshot."""
import re
import sqlite3
import unicodedata
from typing import Iterable

from voltpoint_voice_agent.knowledge_models import (
    KnowledgeEntry,
    KnowledgeSearchResult,
    KnowledgeText,
    Language,
    require_language,
)

_STOP_WORDS = frozenset("""
a an and are as at be can could do does for from how i in is it me my of on or please
show that the these this to was what when where which who why with would like get find
all
a au aux avec ce ces cet cette comment dans de des du en est et il ils je la le les
leur lui ma mais me mes mon ne nous on ou par pas pour pouvez quel quelle quelles
quels que qui quoi sa se ses son sur tu un une vos votre vous y
demo demonstration demonstrateur fictif fictive synthetique prototype
""".split())

# Generic descriptors that may be ignored ONLY in synthetic demo FAQ fallback.
_DEMO_QUERY_DESCRIPTORS = frozenset({
    "reference", "references",
    "synthetiques", "fictifs", "fictives",
    "demonstrations", "sont",
})


def _tokens(value: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFKD", value.casefold())
    normalized = "".join(c for c in normalized if not unicodedata.combining(c))
    words = re.findall(r"[a-z0-9]+", normalized)
    return tuple(dict.fromkeys(word for word in words if len(word) > 1 and word not in _STOP_WORDS))


class KnowledgeService:
    """Keep synthetic defaults; Care mode allows only the exact A09 snapshot."""

    def __init__(self, entries: Iterable[KnowledgeEntry], *, allow_care: bool = False) -> None:
        records = tuple(entries)
        approved_care: dict[str, KnowledgeEntry] = {}
        if allow_care:
            from voltpoint_voice_agent.adapters.care_knowledge import validated_care_knowledge
            approved_care = {entry.entry_id: entry for entry in validated_care_knowledge()}
        identifiers: set[str] = set()
        for entry in records:
            if not isinstance(entry, KnowledgeEntry):
                raise ValueError("Expected a KnowledgeEntry")
            if entry.is_synthetic is True:
                if entry.review_state != "demo_approved":
                    raise ValueError("Synthetic fixtures must be demo-approved")
                if not isinstance(entry.entry_id, str) or not re.fullmatch(r"DEMO-KB-[A-Z0-9-]+", entry.entry_id):
                    raise ValueError("A stable DEMO-KB identifier is required")
                if not isinstance(entry.source_uri, str) or not re.fullmatch(r"synthetic://demo-knowledge/[a-z0-9-]+", entry.source_uri):
                    raise ValueError("Only synthetic provenance is enabled for demo fixtures")
                if any(value is not None for value in (
                    entry.fr_reference, entry.en_reference, entry.validated_on, entry.required_method
                )):
                    raise ValueError("Demo fixtures cannot carry Care metadata")
            elif entry.is_synthetic is False:
                # Compare the entire immutable record, including wording and provenance.
                # A user_validated flag or matching ID alone cannot authorize other content.
                if not isinstance(entry.entry_id, str) or entry != approved_care.get(entry.entry_id):
                    raise ValueError("Only the explicitly enabled, exact A09 Care selection is allowed")
            else:
                raise ValueError("is_synthetic must be a boolean")
            if entry.entry_id in identifiers:
                raise ValueError("Duplicate knowledge identifier")
            identifiers.add(entry.entry_id)
            for text in (entry.fr, entry.en):
                if not isinstance(text, KnowledgeText):
                    raise ValueError("Both languages need authored KnowledgeText")
                if not isinstance(text.question, str) or not text.question.strip():
                    raise ValueError("Both languages need a question")
                if not isinstance(text.answer, str) or not text.answer.strip():
                    raise ValueError("Both languages need an answer")
            if any(not isinstance(word, str) for word in entry.keywords):
                raise ValueError("Keywords must be text")

        self._records = records
        self._closed = False
        self._connection = sqlite3.connect(":memory:")
        try:
            self._connection.execute(
                "CREATE VIRTUAL TABLE knowledge USING fts5(terms, tokenize='unicode61 remove_diacritics 2')"
            )
            for row_id, entry in enumerate(records, 1):
                search_text = " ".join((entry.fr.question, entry.en.question, *entry.keywords))
                self._connection.execute(
                    "INSERT INTO knowledge(rowid, terms) VALUES (?, ?)",
                    (row_id, " ".join(_tokens(search_text))),
                )
            self._connection.commit()
            self._connection.execute("PRAGMA query_only = ON")
        except Exception:
            self._connection.close()
            self._closed = True
            raise

    @property
    def is_synthetic(self) -> bool:
        return all(entry.is_synthetic for entry in self._records)

    def search(self, query: str, language: Language) -> KnowledgeSearchResult:
        require_language(language)
        if self._closed:
            raise RuntimeError("Knowledge service is closed")
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            return KnowledgeSearchResult("invalid_input", language, is_synthetic=self.is_synthetic)
        tokens = _tokens(query)
        if not tokens or len(tokens) > 32:
            return KnowledgeSearchResult("invalid_input", language, is_synthetic=self.is_synthetic)
        # Tokens contain ASCII letters/digits only. Bind MATCH as data; never execute user SQL.
        expression = " AND ".join('"' + token + '"' for token in tokens)
        rows = self._connection.execute(
            "SELECT rowid FROM knowledge WHERE knowledge MATCH ? ORDER BY rowid",
            (expression,),
        ).fetchall()
        matches = tuple(self._records[row_id - 1] for (row_id,) in rows)

        # Conservative fallback for fully synthetic demo knowledge only.
        # Validated Care knowledge keeps its original strict matching.
        if not matches and self.is_synthetic:
            core_tokens = set(tokens) - _DEMO_QUERY_DESCRIPTORS

            if len(core_tokens) >= 2:
                matches = tuple(
                entry for entry in self._records
                if core_tokens.issubset(
                    set(_tokens(" ".join((
                        entry.fr.question,
                        entry.en.question,
                        *entry.keywords,
                ))))
            )
        )

        if not matches:
            return KnowledgeSearchResult(
                "not_found", language, is_synthetic=self.is_synthetic
    )

        # Multiple matches require clarification; do not silently choose by a ranking score.
        return KnowledgeSearchResult(
            "found" if len(matches) == 1 else "ambiguous", language, matches,
            is_synthetic=all(entry.is_synthetic for entry in matches),
        )

    def close(self) -> None:
        if not self._closed:
            self._connection.close()
            self._closed = True

    def __enter__(self) -> "KnowledgeService":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
