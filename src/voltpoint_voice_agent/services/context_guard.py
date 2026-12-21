"""Bound model context without altering the original conversation."""

import json

from voltpoint_voice_agent.usage_budget import BudgetStopped


def bound_context(chat_ctx, max_bytes: int):
    if max_bytes <= 0:
        raise ValueError("Context limit must be positive")

    for max_items in (12, 8, 6, 4):
        candidate = chat_ctx.copy().truncate(max_items=max_items)
        size = len(
            json.dumps(
                candidate.to_dict(),
                ensure_ascii=False,
                default=str,
            ).encode("utf-8")
        )
        if size <= max_bytes:
            return candidate

    raise BudgetStopped("Context byte limit reached; no model request made")
