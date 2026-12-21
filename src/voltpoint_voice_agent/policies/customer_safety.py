"""Business policy common to the future text and voice interfaces."""

# A separate allowlist is easier to review than relying only on a model prompt.
ALLOWED_TOOLS = frozenset({"get_station_status", "search_knowledge_base"})
BLOCKED_OPERATIONS = frozenset({
    "reset_charger", "unlock_connector", "stop_session", "approve_refund",
    "create_ticket", "start_session", "change_availability", "remote_start",
})


def may_invoke(tool_name: str) -> bool:
    return tool_name in ALLOWED_TOOLS
