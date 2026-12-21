"""Offline checks for the manually created synthetic voice draft."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import voice_demo


def approved_fixture():
    # Fictional test values only; these do not verify the real account.
    values = {name: "true" for name in voice_demo.REQUIRED_FLAGS}
    values["VERIFIED_FREE_CREDIT_USD"] = "0.50"
    values["INFERENCE_ROUTE_VERIFIED"] = "true"
    values["VOICE_LANGUAGE"] = "fr"
    return values


class VoiceDemoTest(unittest.TestCase):
    def test_disabled_by_default(self):
        with self.assertRaises(PermissionError):
            voice_demo.validate_settings({})

        with patch.dict(sys.modules, {"livekit": None}), self.assertRaises(PermissionError):
            voice_demo.create_server({})

    def test_each_permission_is_required(self):
        for name in voice_demo.REQUIRED_FLAGS:
            values = approved_fixture()
            values[name] = "false"
            with self.subTest(flag=name), self.assertRaises(PermissionError):
                voice_demo.validate_settings(values)

    def test_credit_must_be_valid_and_sufficient(self):
        for amount in ("0", "0.49", "NaN", "Infinity", "bad"):
            values = approved_fixture()
            values["VERIFIED_FREE_CREDIT_USD"] = amount
            with self.subTest(amount=amount), self.assertRaises(
                (ValueError, PermissionError)
            ):
                voice_demo.validate_settings(values)
    def test_unknowns_require_explicit_acceptance(self):
        values = approved_fixture()
        values["INFERENCE_ROUTE_VERIFIED"] = "false"
        values["VERIFIED_FREE_CREDIT_USD"] = "0"

        with self.assertRaises(PermissionError):
            voice_demo.validate_settings(values)

        values["UNKNOWN_INFERENCE_REGION_ACCEPTED_FOR_SYNTHETIC_TEST"] = "true"
        with self.assertRaises(PermissionError):
            voice_demo.validate_settings(values)

        values["UNKNOWN_CREDIT_ACCEPTED_FOR_SYNTHETIC_TEST"] = "true"
        self.assertEqual(voice_demo.validate_settings(values), "fr")

    def test_french_and_english_only(self):
        for language in ("fr", "en"):
            values = approved_fixture()
            values["VOICE_LANGUAGE"] = language
            self.assertEqual(voice_demo.validate_settings(values), language)

        values = approved_fixture()
        values["VOICE_LANGUAGE"] = "de"
        with self.assertRaises(ValueError):
            voice_demo.validate_settings(values)

    def test_offline_check_needs_no_livekit(self):
        output = io.StringIO()

        with patch.dict(sys.modules, {"livekit": None}), redirect_stdout(output):
            voice_demo.check_offline()

        self.assertIn("OFFLINE CHECK PASSED", output.getvalue())
        self.assertIn("No voice session or model request", output.getvalue())

    def test_models_and_time_limit(self):
     	self.assertEqual(voice_demo.LLM_MODEL, "openai/gpt-5.6-luna")
     	self.assertEqual(
            voice_demo.STT_MODEL,
            "assemblyai/universal-streaming-multilingual",
     	)
     	self.assertEqual(voice_demo.TTS_MODEL, "fishaudio/s2.1-pro")
     	self.assertEqual(voice_demo.MAX_SECONDS, 180)  # raised from 120 s for longer demo calls


if __name__ == "__main__":
    unittest.main()
