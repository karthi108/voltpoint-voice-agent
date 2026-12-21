"""French/English synthetic voice demo. Disabled by default."""

import os

if os.getenv("ENABLE_VOICE_DEMO") != "true":
    raise PermissionError("Voice demo is disabled")
if os.getenv("VOICE_USAGE_APPROVED") != "true":
    raise PermissionError("Separate speech inference approval required")

from agent import create_server
from voltpoint_voice_agent.config import Settings
from voltpoint_voice_agent.services.stt_diagnostic import (
    require_english_stt_diagnostics,
)

language = os.getenv("VOICE_DEMO_LANGUAGE", "fr").strip().lower()
if language not in ("fr", "en"):
    raise PermissionError("Only French and English voice demos are approved")
stt_diagnostics = os.getenv("VOICE_STT_DIAGNOSTICS_APPROVED") == "true"
require_english_stt_diagnostics(language, stt_diagnostics)

server, _agents = create_server(
    Settings.from_env(),
    voice_demo=True,
    voice_language=language,
    stt_diagnostics=stt_diagnostics,
)
