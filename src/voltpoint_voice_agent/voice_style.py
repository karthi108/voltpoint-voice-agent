"""V0.5 spoken conversation guidance and offline-only style diagnostics.

No LiveKit/model imports, network, state changes or I/O. Never logs user text.
"""
from __future__ import annotations

import re


def voice_style_instructions(language: str) -> str:
    if language not in ("en", "fr"):
        raise ValueError("Voice style supports only English and French")
    locale = (
        "Use natural, simple spoken French, with 'vous'. Avoid English words "
        "unless they are exact station or connector identifiers."
        if language == "fr" else
        "Use natural, simple spoken English. Avoid corporate or scripted phrasing."
    )
    return (
        "\nVOICE CONVERSATION V0.5 — applies to spoken output only. "
        "These style rules do NOT override safety, evidence provenance, permissions "
        "or the approved tool boundaries. "
        + locale + " "
        "Keep an ordinary reply to 8–25 spoken words, ideally one sentence; "
        "never more than 2 short sentences or 1 question in a turn. "
        "Safety emergencies may be longer when essential. "
        "Answer the customer's current concern first, then ask exactly one useful "
        "follow-up only when needed. Don't ask permission for routine read-only "
        "station lookups; use the tool if its preconditions are met. "
        "Treat trusted support-scenario messages as GUIDANCE, not text to read verbatim. "
        "Remember the connector the customer already identified, and never "
        "ask for it again unless they change it or correct themselves. "
        "Do not recite station status just to fill a conversational turn. "
        "No long introductions, repeated greetings, repetitive apologies, service "
        "menus, scripts, internal process narration, or unnecessary qualifications. "
        "Never speak Markdown, formatting symbols, URLs, citations, source IDs, "
        "JSON, raw timestamps or bullet points; evidence remains available in tool "
        "records for audit. Say connector one / connector two when unambiguous. "
        "Do not pretend to be a human: if asked, say truthfully that you are "
        "VOLTPOINT's automated voice assistant. "
        # Step 5.1 (14 Dec 2026): the agent speaks like a real support line. The old
        # "say it's fictional on the first answer" rule contradicted agent.py and was spoken live.
        "Speak about station data as the station's current status, like a real "
        "support line: never say demo, fictional, synthetic, sample, mock or test. "
        "Use ONLY facts from tools and the application's notes: never invent a "
        "status, availability, price, date or procedure. When live status is not "
        "available for a station, say you can't see it right now. "
        "For a handover, say briefly that you've noted it for the VOLTPOINT support "
        "team; never claim a transfer, refund, ticket number or callback time. "
        "If a transcript is unclear, ask ONE short clarification rather than guess. "
        "No payment-card or identifying information. No unsupported procedures."
    )


def audit_voice_reply(text: str) -> dict[str, object]:
    """Offline, nonblocking audit. Emits counts/issue names; never caller content."""
    if not isinstance(text, str):
        return {"word_count": 0, "issues": ["invalid_text"]}
    count = len(re.findall(r"\b\w+(?:['’]\w+)*\b", text, flags=re.UNICODE))
    issues: list[str] = []
    if count > 32:
        issues.append("long_spoken_reply")
    if text.count("?") > 1:
        issues.append("multiple_questions")
    if ("**" in text or "`" in text or re.search(r"(?m)^\s*(?:#{1,4}|[-*])\s", text)
            or re.search(r"(?:https?://|\[[^\]]+\]\(|\bDEMO-KB-\w+\b|\{\s*\")", text, re.I)):
        issues.append("spoken_markup_or_reference")
    return {"word_count": count, "issues": issues}
