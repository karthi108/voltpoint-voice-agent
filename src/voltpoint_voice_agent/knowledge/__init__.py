"""VOLTPOINT knowledge (step 3): validated KB V3 articles from Notion, for the voice agent.

Only articles that pass the Notion voice gate (Statut = Publié AND IA contains Voice-ready) are
in the snapshot, and only their caller-safe sections. The loader re-checks the gate and refuses
anything that looks like internal or personal data, so a bad refresh cannot reach a caller.

Retrieval is deterministic: the router's call reason picks the article; keyword overlap is the
fallback. No network, no model, no Notion access at call time.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

SNAPSHOT = Path(__file__).with_name("kb_v3_voice_snapshot.json")
_ALLOWED_EMAILS = {"support@voltpoint.com"}          # public customer support address
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?:\+\d{2}[ .-]?\d|\b0\d)(?:[ .-]?\d{2}){4}\b")
# Articles the project owner approved for the prototype before Notion shows Publié + Voice-ready
# (18 Dec 2026: KBC-9 content is correct; the Care lead is still adding extras). Each needs a pilot_approval note.
_PILOT_APPROVED = {"KBC-9"}
_INTERNAL = re.compile(r"\b(?:opsdesk|fixtracker|cpms|ocpp|kiosk pro|reboot|user://|#care-to-exploit|"
                       r"termco|paybox|crmtool|webops|flexops)\b", re.I)


@dataclass(frozen=True)
class Article:
    kbc_id: str
    notion_id: str
    title: str
    updated_at: str
    call_reasons: tuple[str, ...]
    keywords: tuple[str, ...]
    summary: str
    questions: tuple[str, ...]
    causes: tuple[str, ...]
    say_to_caller: tuple[str, ...]
    never: tuple[str, ...]
    voice_opening: str
    escalate_when: str

    @property
    def url(self) -> str:
        return "https://kb.voltpoint.example/p/" + self.notion_id


def _fold(text: str) -> str:
    raw = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in raw if not unicodedata.combining(c))


def validate_snapshot(raw: dict) -> None:
    """The gate and the caller-safety rules, checked on every load."""
    seen = set()
    for a in raw["articles"]:
        pilot = a["kbc_id"] in _PILOT_APPROVED and bool(a.get("pilot_approval"))
        if not pilot and (a["status"] != "Publié" or "Voice-ready" not in a["ia"]):
            raise ValueError(f"{a['kbc_id']} does not pass the voice gate (Publié + Voice-ready)")
        if a["notion_id"] in seen:
            raise ValueError(f"Duplicate article {a['kbc_id']}")
        seen.add(a["notion_id"])
        text = json.dumps({k: v for k, v in a.items() if k != "notion_id"}, ensure_ascii=False)
        emails = set(_EMAIL.findall(text)) - _ALLOWED_EMAILS
        if emails:
            raise ValueError(f"{a['kbc_id']} contains an email address that is not public support")
        if _PHONE.search(text):
            raise ValueError(f"{a['kbc_id']} contains a phone number")
        if _INTERNAL.search(text):
            raise ValueError(f"{a['kbc_id']} contains internal tool or procedure names")
        if not a["call_reasons"] or not a["say_to_caller"] or not a["never"]:
            raise ValueError(f"{a['kbc_id']} is missing call reasons, caller wording or limits")


class KnowledgeBase:
    def __init__(self, path: Path = SNAPSHOT) -> None:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        validate_snapshot(raw)
        self.snapshot_taken = raw["snapshot_taken"]
        self.articles = tuple(
            Article(a["kbc_id"], a["notion_id"], a["title"], a["updated_at"], tuple(a["call_reasons"]),
                    tuple(a["keywords"]), a["summary"], tuple(a["questions"]), tuple(a["causes"]),
                    tuple(a["say_to_caller"]), tuple(a["never"]), a["voice_opening"], a["escalate_when"])
            for a in raw["articles"])

    def for_reason(self, code: str | None) -> Article | None:
        """The validated article for an Aircall call reason, if the KB has one."""
        if not code:
            return None
        return next((a for a in self.articles if code in a.call_reasons), None)

    def search(self, text: str) -> Article | None:
        """Keyword fallback: the article with the most keyword hits (at least one), else None."""
        if not isinstance(text, str) or not text.strip():
            return None
        folded = f" {_fold(text)} "
        scored = [(sum(f" {_fold(k)} " in folded or (len(k) > 6 and _fold(k) in folded)
                       for k in a.keywords), a) for a in self.articles]
        best = max(scored, key=lambda x: x[0])
        tied = [a for score, a in scored if score == best[0]]
        return best[1] if best[0] >= 1 and len(tied) == 1 else None

    def guidance(self, article: Article) -> str:
        """Compact, caller-safe guidance for the model's note (French source; answer in the call's language)."""
        lines = [
            f"Validated VOLTPOINT KB article {article.kbc_id} \"{article.title}\" (Notion, updated "
            f"{article.updated_at[:10]}). It is written in French; answer in the caller's language. "
            f"Follow it; do not add procedures that are not in it.",
            "Summary: " + article.summary,
            "Questions to ask, one at a time: " + " | ".join(article.questions),
            "Causes and steps: " + " | ".join(article.causes),
            "Approved wording for the caller: " + " | ".join(article.say_to_caller),
            "Never: " + " | ".join(article.never),
            "Hand over to the support team when: " + article.escalate_when,
            "This voice agent cannot restart, reboot, stop or unlock chargers, change accounts, cancel holds "
            "or refund: offer to prepare a summary for the support team instead.",
        ]
        return "\n".join(lines)


@lru_cache(maxsize=1)
def default_knowledge() -> KnowledgeBase:
    return KnowledgeBase()
