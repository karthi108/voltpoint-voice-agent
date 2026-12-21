import json

import pytest
from livekit.agents import ChatContext

from voltpoint_voice_agent.services.context_guard import bound_context
from voltpoint_voice_agent.usage_budget import BudgetStopped


def test_long_history_is_bounded():
    ctx = ChatContext()
    ctx.add_message(role="system", content="Use verified evidence.")
    for i in range(20):
        ctx.add_message(
            role="user",
            content=f"turn {i} " + "x" * 600,
        )

    original_count = len(ctx.items)
    bounded = bound_context(ctx, 5000)
    assert len(
        json.dumps(bounded.to_dict()).encode("utf-8")
    ) <= 5000
    assert "turn 19" in bounded.items[-1].text_content
    assert len(ctx.items) == original_count


def test_oversized_latest_message_still_blocks():
    ctx = ChatContext()
    ctx.add_message(role="user", content="x" * 20000)

    with pytest.raises(BudgetStopped):
        bound_context(ctx, 16000)


def test_nonpositive_limit_is_rejected():
    with pytest.raises(ValueError, match="Context limit must be positive"):
        bound_context(ChatContext(), 0)
