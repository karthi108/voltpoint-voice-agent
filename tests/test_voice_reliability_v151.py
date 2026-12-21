"""V1.5.1 non-billable regression tests; no provider clients or SDK imports."""
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.services.station_status import StationStatusService
from voltpoint_voice_agent.voice_care_v15 import extended_demo_stations, paris_clock_answer, v15_service_answer
from voltpoint_voice_agent.voice_reliability_v151 import (
    MOCK_DISTANCES_KM, station_proximity_reply,
    simplify_spoken_demo_framing, wants_station_distance,
)


class VoiceNearbyV151Tests(unittest.TestCase):
    def setUp(self):
        clock = datetime(2026, 11, 12, 15, 30, tzinfo=timezone.utc)
        self.service = StationStatusService(
            extended_demo_stations(demo_stations(clock)),
            freshness_limit=timedelta(minutes=10), clock=lambda: clock,
        )
        self.stations = (
            self.service.lookup('Ermont').as_public_dict(),
            self.service.lookup('Sannois').as_public_dict(),
        )

    def test_mock_distances_are_explicit_and_ordered(self):
        self.assertEqual(float(MOCK_DISTANCES_KM['ermont']), 3.0)
        self.assertEqual(float(MOCK_DISTANCES_KM['sannois']), 4.5)

    def test_nearby_alternative_directly_answers_from_known_station(self):
        ans = station_proximity_reply('Are there any other stations nearby?',
                                      'Franconville (DEMO)', evidence=self.stations)
        self.assertIn('From Franconville', ans)
        self.assertIn('Ermont is the closer', ans)
        self.assertIn('3 km', ans)
        self.assertIn('4.5 km', ans)
        self.assertIn('Ermont 2, Sannois 1', ans)
        self.assertIn('not live directions', ans)
        self.assertNotIn('fictional demo', ans.lower())

    def test_which_is_nearer_reuses_previous_charger_context(self):
        self.assertTrue(wants_station_distance('Which is nearer to me?', alternatives_discussed=True))
        ans = station_proximity_reply('Which is nearer to me?', 'Franconville (DEMO)',
                                      comparative=True, notice_given=True)
        self.assertIn('Ermont is the closer', ans)
        self.assertNotIn('not live directions', ans)  # already disclosed once
        self.assertNotIn('location hasn', ans.lower())

    def test_incomplete_referent_does_not_guess_other_questions(self):
        self.assertFalse(wants_station_distance('Which is nearer to me?'))
        self.assertTrue(wants_station_distance('Which nearest charger is there?'))
        self.assertTrue(wants_station_distance('How far is Ermont?'))
        self.assertTrue(wants_station_distance('What is the distance to Sannois?'))

    def test_specific_station_distance(self):
        answer = station_proximity_reply('How far is Sannois?', 'Franconville (DEMO)',
                                         comparative=True)
        self.assertIn('Sannois is about 4.5 km', answer)
        self.assertNotIn('Ermont is the closer', answer)

    def test_no_transit_or_refund_false_positive(self):
        for text in ('Which metro station is nearer to me?', 'Is there a train nearby?',
                     'How far is the bus stop?', 'When can I get my refund?',
                     'Which support desk is nearest to me?', 'What day is today?'):
            with self.subTest(text=text):
                self.assertFalse(wants_station_distance(text, alternatives_discussed=True))

    def test_no_origin_never_invents_location(self):
        answer = station_proximity_reply('Which is nearer?', None)
        self.assertIn('Which station are you at?', answer)
        self.assertNotIn('3 km', answer)

    def test_different_station_rejects_franconville_reference(self):
        answer = station_proximity_reply('How near is Franconville?', 'Ermont (DEMO)')
        self.assertIn('only have sample distances from Franconville', answer)
        self.assertNotIn('3 km', answer)

    def test_stale_station_status_not_claimed(self):
        self.stations[1]['data_fresh'] = False
        answer = station_proximity_reply('Any alternative chargers nearby?',
                                         'Franconville (DEMO)', evidence=self.stations)
        self.assertIn("availability isn't confirmed", answer)
        self.assertNotIn('Sannois 1', answer)
        self.assertIn('3 km', answer)

    def test_swapped_station_ids_not_claimed(self):
        answer = station_proximity_reply('Any other nearby stations?', 'Franconville (DEMO)',
                                         evidence=self.stations[::-1])
        self.assertIn("availability isn't confirmed", answer)
        self.assertNotIn('Connectors listed available', answer)

    def test_current_station_not_deleted_by_recommendation(self):
        answer = station_proximity_reply('Which of these is nearer?', 'Franconville (DEMO)')
        self.assertIn('From Franconville', answer)

    def test_french_sample_comparison(self):
        answer = station_proximity_reply('Quelle est la plus proche?', 'Franconville (DEMO)',
                                         language='fr')
        self.assertIn('Ermont est la plus proche', answer)
        self.assertIn('4,5 km', answer)

    def test_large_untrusted_text_rejected(self):
        self.assertFalse(wants_station_distance('nearest charger ' * 1000,
                                                alternatives_discussed=True))


class SpokenStyleV151Tests(unittest.TestCase):
    def test_repetitive_demo_words_are_concise(self):
        for phrase in (
            'Alex, these are fictional demo observations: connector one looks available.',
            'This is a fictional demo station.',
            'Fictional demo rate at Ermont: 0.49 euros per kilowatt-hour.',
            'In this fictional demo, Sannois has one connector available.',
            'The fictional Franconville demo station has two chargers.',
        ):
            with self.subTest(phrase=phrase):
                revised = simplify_spoken_demo_framing(phrase)
                self.assertNotIn('fictional', revised.lower())
                self.assertNotIn('fictional demo', revised.lower())
                self.assertTrue(revised)

    def test_franconville_not_called_a_fictional_demo_each_time(self):
        revised = simplify_spoken_demo_framing(
            "You're at the fictional Franconville demo station. Connector one is Available."
        )
        self.assertEqual(revised, "You're at Franconville. Connector one is Available.")

    def test_sample_rate_name_without_erasing_tariff_boundary(self):
        revised = simplify_spoken_demo_framing(
            "Demo rate, not a VOLTPOINT tariff: 0.55 euros per kilowatt-hour."
        )
        self.assertIn('Sample rate, not a VOLTPOINT tariff', revised)

    def test_precise_safety_caveats_preserved(self):
        phrase = ('Fictional demo rate: 0.55 euros/kWh, not a VOLTPOINT tariff. '
                  'No real transfer, payment, ticket, or refund was made.')
        reply = simplify_spoken_demo_framing(phrase)
        self.assertIn('not a VOLTPOINT tariff', reply)
        self.assertIn('No real transfer, payment, ticket, or refund was made.', reply)

    def test_no_change_to_unrelated_speech(self):
        sentence = 'Ermont is closer to Franconville than Sannois.'
        self.assertEqual(simplify_spoken_demo_framing(sentence), sentence)

    def test_non_string_no_processing(self):
        self.assertIsNone(simplify_spoken_demo_framing(None))
        self.assertEqual(simplify_spoken_demo_framing('X'*3000), 'X'*3000)


class IntegrationGuardV151Tests(unittest.TestCase):
    def test_current_paris_clock_still_deterministic(self):
        fixed = datetime(2026, 11, 12, 15, 30, tzinfo=timezone.utc)
        date = paris_clock_answer('What day is today?', now_utc=fixed)
        self.assertIn('Thursday, 12 November 2026', date)

    def test_existing_station_price_still_from_fixture(self):
        result = v15_service_answer('How much is the price?', 'Franconville (DEMO)')
        self.assertIn('0.55', result[0])

    def test_source_routes_nearer_without_language_model(self):
        path = Path(__file__).resolve().parents[1] / 'src/agent.py'
        code = path.read_text(encoding='utf-8-sig')
        self.assertIn('VOICE_V151_PROXIMITY: sample origin used; no GPS/network', code)
        self.assertIn('alternatives_discussed=self._alternatives_discussed', code)
        self.assertIn('self._voice_call.verified_station_identity', code)
        self.assertIn('VOICE_V151_COMBINED: services + clock', code)
        self.assertIn('simplify_spoken_demo_framing(piece)', code)

    def test_protection_markers_remain(self):
        code = (Path(__file__).resolve().parents[1] / 'src/agent.py').read_text(encoding='utf-8-sig')
        for marker in ('VOICE_NOISE_ISOLATION:', 'VOICE_DEMO_TIMER_ARMED: 300s',
                       'VOICE_DEMO_DRAIN_STARTED', 'max_retry=0', '"min_delay": 0.85'):  # V1.5.4
            self.assertIn(marker, code)


if __name__ == '__main__':
    unittest.main()
