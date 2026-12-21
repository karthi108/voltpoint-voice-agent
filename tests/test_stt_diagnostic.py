"""Offline tests for the separately approved English STT diagnostic."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from livekit import rtc

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from voltpoint_voice_agent.services.stt_diagnostic import (
    SttDiagnosticCapture,
    captured_audio_frames,
    require_english_stt_diagnostics,
)


class SttDiagnosticTests(unittest.TestCase):
    def test_diagnostic_is_disabled_unless_approved_and_english(self):
        self.assertFalse(require_english_stt_diagnostics("fr", False))
        self.assertTrue(require_english_stt_diagnostics("en", True))
        with self.assertRaises(PermissionError):
            require_english_stt_diagnostics("fr", True)

    def test_server_rejects_missing_approval_and_french_capture(self):
        script = """
import os
from types import SimpleNamespace
from agent import create_server

def no_inference_access():
    raise AssertionError("inference permission check should not be reached")

settings = SimpleNamespace(
    knowledge_mode="demo",
    data_source="mock",
    require_inference_access=no_inference_access,
)
for language, approval in (("en", "false"), ("fr", "true")):
    os.environ["VOICE_STT_DIAGNOSTICS_APPROVED"] = approval
    try:
        create_server(
            settings,
            voice_demo=True,
            voice_language=language,
            stt_diagnostics=True,
        )
    except PermissionError:
        continue
    raise AssertionError("diagnostic guard allowed an unapproved mode")
print("STT DIAGNOSTIC GUARDS OK")
"""
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(SRC)
        result = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("STT DIAGNOSTIC GUARDS OK", result.stdout)

    def test_default_storage_is_local_and_rejects_onedrive_roots(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            local = Path(temp_dir) / "local"
            sync = Path(temp_dir) / "OneDrive"
            with patch.dict(
                os.environ,
                {"LOCALAPPDATA": str(local), "OneDrive": str(sync)},
            ):
                capture = SttDiagnosticCapture.create_default()
                self.assertTrue(capture.directory.is_relative_to(local.resolve()))
                capture.close()

            with (
                patch.dict(
                    os.environ,
                    {
                        "LOCALAPPDATA": str(sync / "LocalAppData"),
                        "OneDrive": str(sync),
                    },
                ),
                self.assertRaises(PermissionError),
            ):
                SttDiagnosticCapture.create_default()

    def test_capture_preserves_frame_bytes_and_timestamps_continuity(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            capture = SttDiagnosticCapture(Path(temp_dir) / "session")
            first_data = b"\x01\x00\x02\x00\x03\x00\x04\x00"
            second_data = b"\x05\x00\x06\x00\x07\x00\x08\x00"
            first = rtc.AudioFrame(first_data, 16000, 1, 4)
            second = rtc.AudioFrame(second_data, 16000, 1, 4)
            with patch(
                "voltpoint_voice_agent.services.stt_diagnostic.time.monotonic_ns",
                side_effect=(1_000_000_000, 1_020_000_000),
            ):
                capture.record_frame(first)
                capture.record_frame(second)
            capture.record_transcription(
                SimpleNamespace(
                    transcript="Franconville sample station",
                    is_final=False,
                    language="en",
                )
            )
            capture.record_transcription(
                SimpleNamespace(
                    transcript="Franconville sample station.",
                    is_final=True,
                    language="en",
                )
            )
            capture.close()

            self.assertEqual(
                (capture.directory / "input_frames.pcm").read_bytes(),
                first_data + second_data,
            )
            frames = [
                json.loads(line)
                for line in (capture.directory / "audio_frames.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual([frame["frame_index"] for frame in frames], [0, 1])
            self.assertEqual([frame["byte_offset"] for frame in frames], [0, 8])
            self.assertIsNone(frames[0]["arrival_interval_ms"])
            self.assertEqual(frames[1]["arrival_interval_ms"], 20.0)
            self.assertEqual(frames[1]["expected_interval_ms"], 0.25)
            self.assertEqual(
                frames[0]["sha256"], hashlib.sha256(first_data).hexdigest()
            )

            events = [
                json.loads(line)
                for line in (capture.directory / "transcriptions.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(events), 2)
            self.assertFalse(events[0]["is_final"])
            self.assertTrue(events[1]["is_final"])
            self.assertEqual(events[1]["transcript"], "Franconville sample station.")
            self.assertTrue(events[1]["received_at_utc"].endswith("+00:00"))
            self.assertNotIn(
                "Franconville",
                (capture.directory / "manifest.json").read_text(encoding="utf-8"),
            )

            manifest = json.loads(
                (capture.directory / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "session_closed")
            self.assertEqual(manifest["frame_count"], 2)
            self.assertEqual(manifest["transcription_event_count"], 2)

    def test_frame_tee_preserves_stream_and_continues_if_capture_fails(self):
        async def run():
            frame = rtc.AudioFrame(b"\0\0" * 4, 16000, 1, 4)
            errors = []

            class FailedCapture:
                calls = 0

                def record_frame(self, _frame):
                    self.calls += 1
                    raise OSError("disk unavailable")

            capture = FailedCapture()

            async def source():
                yield frame
                yield frame

            result = [
                item
                async for item in captured_audio_frames(
                    source(), capture, errors.append
                )
            ]
            self.assertEqual(result, [frame, frame])
            self.assertEqual(capture.calls, 1)
            self.assertEqual([type(error) for error in errors], [OSError])

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
