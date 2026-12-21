import unittest

from voltpoint_voice_agent.voice_turn_rules import classify_voice_turn


class VoiceTurnRulesTest(unittest.TestCase):
    def test_stop_commands_are_recognized_case_insensitively(self):
        for command in ("stop", "Please stop!", "ARRÊTE de parler", "arrete,"):
            with self.subTest(command=command):
                self.assertEqual(classify_voice_turn(command), "stop")

    def test_pause_commands_interrupt(self):
        for phrase in ("Wait.", "Wait. Wait.", "Hold on.",
                       "One second.", "Ah, attends."):
            with self.subTest(phrase=phrase):
                self.assertEqual(classify_voice_turn(phrase), "stop")
        self.assertEqual(
            classify_voice_turn("Wait, my charger isn't working"),
            "normal",
        )

    def test_fillers_are_skipped(self):
        for filler in ("um", "Uh...", "okay", "right right right", "hmm"):
            with self.subTest(filler=filler):
                self.assertEqual(classify_voice_turn(filler), "filler")

    def test_questions_about_stopping_remain_normal(self):
        self.assertEqual(classify_voice_turn("How do I stop charging?"), "normal")
        self.assertEqual(classify_voice_turn("Can you stop talking about fees?"), "normal")


if __name__ == "__main__":
    unittest.main()
