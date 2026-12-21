"""VOLTPOINT V1.5.2 offline reliability tests; no SDK/provider imports or calls."""
import unittest
from datetime import datetime, timezone
from pathlib import Path

from voltpoint_voice_agent.voice_reliability_v152 import (
    OverlapSpeechGuardV152, CareJourneyV152, care_resume_reply,
    concise_spoken_v152, expects_numeric_reply, headset_aec_warmup,
)
from voltpoint_voice_agent.voice_care_v15 import paris_clock_answer


class FakeTime:
    def __init__(self):
        self.now = 10.0
    def __call__(self):
        return self.now
    def add(self, seconds):
        self.now += seconds


class OverlapGuardTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeTime()
        self.guard = OverlapSpeechGuardV152(clock=self.clock)

    def test_eight_during_speech_is_flagged_once(self):
        self.guard.agent_state('listening', 'speaking')
        self.assertTrue(self.guard.final_transcript('Eight'))
        self.assertTrue(self.guard.ignore_committed_turn('Eight'))
        self.assertFalse(self.guard.ignore_committed_turn('Eight'))

    def test_eight_just_after_speaking_is_flagged(self):
        self.guard.agent_state('listening', 'speaking')
        self.guard.agent_state('speaking', 'listening')
        self.clock.add(.31)
        self.assertTrue(self.guard.final_transcript('Eight'))
        self.assertTrue(self.guard.ignore_committed_turn('Eight'))

    def test_eight_outside_overlap_is_not_ignored(self):
        self.guard.agent_state('speaking', 'listening')
        self.clock.add(2.0)
        self.assertFalse(self.guard.final_transcript('Eight'))
        self.assertFalse(self.guard.ignore_committed_turn('Eight'))

    def test_a_full_question_while_agent_speaking_is_not_blocked(self):
        self.guard.agent_state('listening', 'speaking')
        for speech in ('So which station is nearer to me?',
                       'I was charged but my car did not charge.',
                       'What day is today and what is the price?',
                       'Eight kilowatt hours.',
                       'Connect me to a real person.'):
            with self.subTest(speech=speech):
                self.assertFalse(self.guard.final_transcript(speech))
                self.assertFalse(self.guard.ignore_committed_turn(speech))

    def test_explicit_wait_always_survives_overlap(self):
        self.guard.agent_state('listening', 'speaking')
        for speech in ('Wait.', 'Stop.', 'I said wait.'):
            with self.subTest(speech=speech):
                self.assertFalse(self.guard.final_transcript(speech))
                self.assertFalse(self.guard.ignore_committed_turn(speech))

    def test_single_numeric_when_question_asked_is_allowed(self):
        self.guard.agent_state('listening', 'speaking')
        self.assertFalse(self.guard.final_transcript('Eight.', expecting_number=True))
        self.assertFalse(self.guard.ignore_committed_turn('Eight.'))

    def test_consent_context_does_not_discard_yes_or_no(self):
        self.guard.agent_state('listening', 'speaking')
        for s in ('yes', 'no', 'sure', 'cancel', 'oui', 'non'):
            with self.subTest(s=s):
                self.assertFalse(self.guard.final_transcript(s, expecting_consent=True))

    def test_no_leak_to_future_turns_or_calls(self):
        self.guard.agent_state('listening', 'speaking')
        self.assertTrue(self.guard.final_transcript('Eight'))
        self.clock.add(5.1)
        self.assertFalse(self.guard.ignore_committed_turn('Eight'))
        self.guard.reset()
        self.assertFalse(self.guard.ignore_committed_turn('Eight'))

    def test_only_ambiguous_word_is_ignored(self):
        self.guard.agent_state('listening', 'speaking')
        self.assertFalse(self.guard.final_transcript('Refund.'))
        self.assertFalse(self.guard.final_transcript('Franconville'))
        self.assertTrue(self.guard.final_transcript('um'))
        self.assertFalse(self.guard.ignore_committed_turn('wait'))


class CareContextTests(unittest.TestCase):
    def setUp(self):
        self.care = CareJourneyV152()

    def test_reported_charge_is_not_negated_by_no_nothing(self):
        first = self.care.respond('I was charged but I could not charge. Can I get a refund?')
        self.assertEqual(first.outcome, 'refund_clarify_payment_state')
        self.assertTrue(self.care.caller_reported_charge)
        second = self.care.respond('No. Nothing.')
        self.assertEqual(second.outcome, 'refund_ambiguous_payment_clarification')
        self.assertIn('You mentioned a charge earlier', second.message)
        self.assertIn('no charge appears', second.message)
        self.assertNotIn('there is no bank charge', second.message.lower())

    def test_no_nothing_does_not_falsify_customer_report(self):
        self.care.respond('Can I get a refund?')
        self.assertFalse(self.care.caller_reported_charge)
        reply = self.care.respond('No. Nothing.')
        self.assertEqual(reply.outcome, 'refund_ambiguous_payment_clarification')
        self.assertEqual(self.care.payment_state, 'unknown')

    def test_genuine_completed_payment_followup_still_working(self):
        self.care.respond('I was charged. Can I get a refund?')
        reply = self.care.respond('My bank shows a completed charge.')
        self.assertEqual(reply.outcome, 'refund_followup_details_requested')
        self.assertEqual(self.care.payment_state, 'completed_charge_reported')

    def test_sensitive_card_numbers_remain_rejected(self):
        reply = self.care.respond('My bank card is 4111 1111 1111 1111.')
        self.assertEqual(reply.outcome, 'sensitive_payment_data_rejected')
        self.assertNotIn('4111', reply.message)

    def test_handoff_resume_keeps_l2_instead_of_pricing(self):
        request = self.care.respond('Please connect me to a real customer care agent.')
        self.assertEqual(request.outcome, 'handoff_consent_requested')
        proposed = care_resume_reply(self.care, request.outcome)
        self.assertEqual(proposed[1], 'handoff_consent_still_pending')
        self.assertIn('Level 2 support', proposed[0])
        self.assertIn('No call will be transferred', proposed[0])
        self.assertTrue(self.care.handoff_consent_pending)
        self.assertFalse(self.care.handoff_prepared)

    def test_resume_is_not_implicit_handoff_consent(self):
        request = self.care.respond('Transfer me to a human agent.')
        care_resume_reply(self.care, request.outcome)
        self.assertFalse(self.care.handoff_prepared)
        accepted = self.care.respond('Yes')
        self.assertEqual(accepted.outcome, 'handoff_draft_ready')
        self.assertTrue(self.care.handoff_prepared)
        reminder = care_resume_reply(self.care, accepted.outcome)
        self.assertIn('no call was transferred', reminder[0])

    def test_resume_refund_not_stale_price(self):
        self.care.respond('I was charged but could not charge. Can I get a refund?')
        answer = care_resume_reply(self.care, 'refund_ambiguous_payment_clarification')
        self.assertIn('reviewing your payment', answer[0])
        self.assertNotIn('kilowatt', answer[0])

    def test_care_reset_clears_charge_report(self):
        self.care.respond('I was charged but could not charge. Refund?')
        self.care.reset()
        self.assertFalse(self.care.caller_reported_charge)
        self.assertIsNone(self.care.topic)

    def test_clock_is_still_deterministic(self):
        reply = paris_clock_answer('What day is today?',
                                   now_utc=datetime(2026,11,12,15,30,tzinfo=timezone.utc))
        self.assertIn('Thursday, 12 November 2026', reply)


class VoiceStyleAndSafetyTests(unittest.TestCase):
    def test_shorter_nearby_reply_keeps_both_distances(self):
        sample = ('From Franconville, Ermont is the closer of the two: about 3 km away, '
                  'versus 4.5 km to Sannois. These are sample distances, not live directions.')
        result = concise_spoken_v152(sample)
        self.assertIn('3 km versus 4.5 km', result)
        self.assertIn('not live directions', result)
        self.assertLess(len(result), len(sample))

    def test_preserve_no_live_refund_or_transfer(self):
        message = 'Sample information: no real refund or transfer was made. Not a VOLTPOINT tariff.'
        self.assertEqual(concise_spoken_v152(message), message)

    def test_no_fictional_demo_repeated(self):
        response = concise_spoken_v152('Alex, these are fictional demo observations: connector one looks available.')
        self.assertNotIn('fictional demo', response.lower())
        self.assertIn('connector one', response)

    def test_numeric_prompt_detection(self):
        self.assertTrue(expects_numeric_reply('How many kilowatt-hours do you plan to charge?'))
        self.assertTrue(expects_numeric_reply('What was the approximate amount?'))
        self.assertFalse(expects_numeric_reply('Which charger is available?'))

    def test_safe_headset_default_and_opt_in(self):
        self.assertEqual(headset_aec_warmup({}), 3.0)
        self.assertEqual(headset_aec_warmup({'VOLTPOINT_VOICE_HEADSET_CONFIRMED':'NO'}), 3.0)
        self.assertEqual(headset_aec_warmup({'VOLTPOINT_VOICE_HEADSET_CONFIRMED':'YES'}), 1.0)
        self.assertEqual(headset_aec_warmup({'VOLTPOINT_VOICE_HEADSET_CONFIRMED':'yes'}), 3.0)

    def test_agent_contains_both_fast_wait_and_guard(self):
        root=Path(__file__).resolve().parents[1]
        source=(root/'src/agent.py').read_text(encoding='utf-8-sig')
        self.assertIn('VOICE_FAST_CONTROL:', source)
        self.assertIn('VOICE_V152_OVERLAP:', source)
        self.assertIn('"min_words": 3', source)
        self.assertIn('VOICE_V152_CARE_RESUME:', source)
        self.assertIn('"min_delay": 0.85', source)  # V1.5.4: was 0.65
        self.assertIn('VOICE_DEMO_TIMER_ARMED: 300s', source)
        self.assertIn('max_retry=0', source)
        self.assertIn('VOICE_NOISE_ISOLATION:', source)
        self.assertIn('aec_warmup_duration=headset_aec_warmup()', source)

    def test_still_no_paid_isolation_enabled(self):
        root=Path(__file__).resolve().parents[1]
        source=(root/'src/agent.py').read_text(encoding='utf-8-sig')
        self.assertIn('room_audio_input', source)
        self.assertIn('noise_plan', (root/'src/voltpoint_voice_agent/voice_realtime_v14.py').read_text())


if __name__ == '__main__':
    unittest.main()
