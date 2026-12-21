"""Focused V1.5.3 guard regression tests; offline only."""
import unittest
from voltpoint_voice_agent.voice_reliability_v153 import OverlapSpeechGuardV153


class Clock:
    def __init__(self):
        self.now = 10.0
    def __call__(self):
        return self.now


class RepeatEchoRegression(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.guard = OverlapSpeechGuardV153(clock=self.clock)
        self.guard.agent_state('listening', 'speaking')

    def test_repeated_eight_echo_suppressed_once(self):
        self.assertTrue(self.guard.final_transcript('Eight Eight.'))
        self.assertTrue(self.guard.ignore_committed_turn('Eight Eight.'))
        self.assertFalse(self.guard.ignore_committed_turn('Eight Eight.'))

    def test_repeated_eight_as_numeric_answer_is_preserved(self):
        self.assertFalse(self.guard.final_transcript('Eight Eight', expecting_number=True))

    def test_complete_user_requests_preserved(self):
        for text in ['Wait.', 'Stop.', 'Continue.', 'Eight kilowatt hours',
                     'Eight connectors?', 'I need a refund', 'Which station is closer?',
                     'Please connect me to support', 'Wait wait a minute']:
            with self.subTest(text=text):
                self.assertFalse(self.guard.final_transcript(text))
                self.assertFalse(self.guard.ignore_committed_turn(text))

    def test_no_block_after_speech_overlap(self):
        self.guard.agent_state('speaking', 'listening')
        self.clock.now += 2.0
        self.assertFalse(self.guard.final_transcript('Eight Eight'))

    def test_unrelated_two_word_utterances_pass(self):
        for text in ('Eight nine', 'No nothing', 'Yes yes please', 'Stop stop'):
            self.assertFalse(self.guard.final_transcript(text))

    def test_reset_removes_pending_echo(self):
        self.assertTrue(self.guard.final_transcript('Eight Eight'))
        self.guard.reset()
        self.assertFalse(self.guard.ignore_committed_turn('Eight Eight'))

    def test_pending_key_does_not_suppress_other_word(self):
        self.assertTrue(self.guard.final_transcript('Eight Eight'))
        self.assertFalse(self.guard.ignore_committed_turn('Eight'))
        self.assertTrue(self.guard.ignore_committed_turn('Eight Eight'))


if __name__ == '__main__':
    unittest.main()
