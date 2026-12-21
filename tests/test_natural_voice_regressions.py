"""Offline regression for exact problems from English speech acceptance 2026-11-01.

No model, LiveKit, TTS, STT or network calls.
"""
import unittest
from pathlib import Path

from voltpoint_voice_agent.support_flows import SyntheticSupportJourney, detect_topic
from voltpoint_voice_agent.voice_closure import direct_voice_closure
from voltpoint_voice_agent.voice_style import voice_style_instructions
from voltpoint_voice_agent.voice_turn_rules import classify_voice_turn

class NaturalVoiceRegressionTest(unittest.TestCase):
    def test_speak_with_someone_calls_local_handover(self):
        j = SyntheticSupportJourney('en')
        j.observe("My charger isn't working at Franconville")
        j.observe("I'm using connector two.")
        handover = direct_voice_closure(j, "It's still not working. Can I speak with someone?", language='en')
        self.assertIsNotNone(handover)
        self.assertEqual(handover.outcome, 'handover_prepared')
        self.assertEqual(j.handover_preview()['connector'], 'DEMO-CONNECTOR-2')
        self.assertFalse(j.handover_preview()['transferred_to_human'])
        self.assertFalse(j.handover_preview()['created_remotely'])

    def test_english_and_french_human_variants(self):
        for lang, text in [('en','Can I speak with someone?'), ('en','Talk with an agent.'),
                           ('fr','Je peux parler avec un conseiller ?')]:
            with self.subTest(text=text):
                j = SyntheticSupportJourney(lang)
                self.assertEqual(direct_voice_closure(j,text,language=lang).outcome,'handover_prepared')

    def test_spoken_connector_as_user_answer(self):
        for msg in ["I'm using connector two", "I am on connector 2", "DEMO-CONNECTOR-2"]:
            with self.subTest(msg=msg):
                j=SyntheticSupportJourney('en')
                j.observe("My charger isn't working at Franconville")
                j.observe(msg)
                self.assertEqual(j.state.connector, 'DEMO-CONNECTOR-2')
        j=SyntheticSupportJourney('fr')
        j.observe('Ma recharge ne démarre pas à Franconville')
        j.observe("J'utilise le connecteur deux")
        self.assertEqual(j.state.connector,'DEMO-CONNECTOR-2')

    def test_question_about_connector_is_not_user_own_connector(self):
        j=SyntheticSupportJourney('en')
        j.observe("My charger isn't working at Franconville")
        j.observe('Is connector two available?')
        self.assertIsNone(j.state.connector)

    def test_no_duplicate_station_lookup_after_verified_observation(self):
        j=SyntheticSupportJourney('en')
        first=j.observe("My charger isn't working at Franconville")
        self.assertTrue(first['station_lookup_recommended'])
        accepted=j.note_station_observation({
            'is_synthetic':True,'outcome':'found','station_name':'Franconville (DEMO)',
            'data_fresh':True,'assessment':'observed_partially_operational',
            'connectors':[
                {'connector_id':'DEMO-CONNECTOR-1','status':'Available'},
                {'connector_id':'DEMO-CONNECTOR-2','status':'Faulted'},
            ],
        })
        self.assertTrue(accepted)
        self.assertFalse(j.observe("I'm using connector two")['station_lookup_recommended'])
        self.assertFalse(j.observe('Which connector should I try?')['station_lookup_recommended'])
        self.assertEqual(j.state.connector,'DEMO-CONNECTOR-2')

    def test_look_as_ambiguous_short_fragment_not_normal_utterance(self):
        self.assertEqual(classify_voice_turn('Wait.'),'stop')
        self.assertEqual(classify_voice_turn('Look.'),'filler')
        self.assertEqual(classify_voice_turn('Okay. Okay.'),'filler')
        self.assertEqual(classify_voice_turn('Stop it.'),'stop')
        self.assertEqual(classify_voice_turn('Look, which connector should I try?'),'normal')

    def test_one_time_disclosure_prompt(self):
        prompt=voice_style_instructions('en')
        # Step 5.1 (14 Dec 2026): no "it's fictional" disclosure is spoken at all any more.
        self.assertNotIn('FIRST station-status answer',prompt)
        self.assertIn('never say demo, fictional, synthetic',prompt)
        self.assertIn("can't see it right now",prompt)
        self.assertNotIn("once in the relevant response",prompt)

    def test_agent_explicitly_prevents_repeated_station_lookup(self):
        code=Path(__file__).resolve().parents[1]/'src/agent.py'
        text=code.read_text(encoding='utf-8')
        self.assertIn('ONLY if station_lookup_recommended is true',text)
        self.assertIn('DEMO_DIRECT_CLOSURE:',text)
        # The call limit moved from a fixed 120 s sleep to a bounded VoiceSessionDeadline.
        self.assertIn('VoiceSessionDeadline(hard_limit_s=300.0, drain_at_s=280.0)',text)
        self.assertIn('VOICE_DEMO_TIME_LIMIT: closing session',text)

if __name__ == '__main__': unittest.main()
