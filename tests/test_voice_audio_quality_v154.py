"""V1.5.4: audio dropout guard and generated speech-recognition keyterms (offline)."""
import asyncio
import sys
import unittest
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voltpoint_voice_agent.adapters.mock_station import demo_stations  # noqa: E402
from voltpoint_voice_agent.voice_audio_quality import (  # noqa: E402
    AudioDropoutMeter, metered_audio_frames, repeat_request, stt_keyterms, zero_share,
)
from voltpoint_voice_agent.voice_care_v15 import extended_demo_stations  # noqa: E402


class Frame:
    """Minimal stand-in for livekit.rtc.AudioFrame (s16 mono)."""

    def __init__(self, samples, rate=24000):
        self.data = memoryview(array("h", samples))
        self.sample_rate = rate
        self.num_channels = 1
        self.samples_per_channel = len(samples)


def speech(n=480):
    return [((i * 37) % 2000) - 1000 or 1 for i in range(n)]  # never exactly zero


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class DropoutMeterTest(unittest.TestCase):
    def feed(self, meter, clock, frames, step=0.02):
        for f in frames:
            clock.t += step
            meter.observe(f)

    def test_clean_speech_is_not_degraded(self):
        clock = Clock(); m = AudioDropoutMeter(clock); m.start()
        self.feed(m, clock, [Frame(speech()) for _ in range(60)])  # 1.2 s
        r = m.end_turn()
        self.assertAlmostEqual(r.seconds, 1.2, places=2)
        self.assertEqual(r.zero_ratio, 0.0)
        self.assertFalse(r.degraded)

    def test_71_percent_zeros_is_degraded(self):
        # The 24 Nov 'Kino' turn: most of the audio was exact zeros.
        clock = Clock(); m = AudioDropoutMeter(clock); m.start()
        frames = [Frame(speech()) for _ in range(17)] + [Frame([0] * 480) for _ in range(43)]
        self.feed(m, clock, frames)
        r = m.end_turn()
        self.assertAlmostEqual(r.zero_ratio, 43 / 60, places=2)
        self.assertTrue(r.degraded)
        self.assertIn("degraded=True", r.log_line())

    def test_short_turn_is_never_degraded(self):
        # A short 'yes' or 'stop' must never trigger a repeat request.
        clock = Clock(); m = AudioDropoutMeter(clock); m.start()
        self.feed(m, clock, [Frame([0] * 480) for _ in range(20)])  # 0.4 s, all zeros
        self.assertFalse(m.end_turn().degraded)

    def test_nothing_counted_outside_a_turn(self):
        clock = Clock(); m = AudioDropoutMeter(clock)
        self.feed(m, clock, [Frame([0] * 480) for _ in range(100)])  # agent talking, no start()
        self.assertEqual(m.end_turn().seconds, 0.0)

    def test_window_resets_after_each_turn(self):
        clock = Clock(); m = AudioDropoutMeter(clock); m.start()
        self.feed(m, clock, [Frame([0] * 480) for _ in range(60)])
        self.assertTrue(m.end_turn().degraded)
        m.start()
        self.feed(m, clock, [Frame(speech()) for _ in range(60)])
        self.assertFalse(m.end_turn().degraded)

    def test_late_frames_are_reported(self):
        clock = Clock(); m = AudioDropoutMeter(clock); m.start()
        self.feed(m, clock, [Frame(speech()) for _ in range(10)])
        clock.t += 0.5  # 0.5 s stall in delivery
        m.observe(Frame(speech()))
        self.assertGreater(m.end_turn().late_gap_ms, 400)

    def test_bad_frames_never_raise(self):
        m = AudioDropoutMeter(); m.start()
        m.observe(object())
        bad = Frame(speech()); bad.sample_rate = 0
        m.observe(bad)
        self.assertEqual(m.end_turn().seconds, 0.0)

    def test_frames_pass_through_unchanged(self):
        m = AudioDropoutMeter(); m.start()
        frames = [Frame(speech()) for _ in range(3)]

        async def source():
            for f in frames:
                yield f

        async def collect():
            return [f async for f in metered_audio_frames(source(), m)]

        self.assertEqual(asyncio.run(collect()), frames)
        self.assertGreater(m.end_turn().seconds, 0)

    def test_zero_share(self):
        self.assertEqual(zero_share([0, 0, 5, 5]), 0.5)
        self.assertEqual(zero_share([]), 0.0)

    def test_repeat_request_languages(self):
        self.assertIn("répéter", repeat_request("fr"))
        self.assertIn("say that again", repeat_request("en"))


class KeytermTest(unittest.TestCase):
    def test_every_station_and_language_words(self):
        stations = extended_demo_stations(demo_stations())
        fr, en = stt_keyterms(stations, "fr"), stt_keyterms(stations, "en")
        for name in ("Franconville", "Ermont", "Sannois", "Ready Town", "Riverside South"):
            self.assertIn(name, fr)
            self.assertIn(name, en)
        self.assertIn("borne", fr)
        self.assertNotIn("borne", en)
        self.assertIn("connector", en)
        self.assertFalse(any("(DEMO)" in k for k in fr + en))
        self.assertEqual(len(fr), len(set(fr)))

    def test_deepgram_limits_respected(self):
        class S:
            def __init__(self, n):
                self.display_name = f"Station {n:03d} (DEMO)"
        terms = stt_keyterms([S(i) for i in range(300)], "en")
        self.assertLessEqual(len(terms), 100)
        self.assertLessEqual(sum(len(t) for t in terms), 1200)


class AgentWiringTest(unittest.TestCase):
    def test_agent_uses_meter_guard_and_generated_keyterms(self):
        source = (Path(__file__).resolve().parents[1] / "src/agent.py").read_text(encoding="utf-8-sig")
        self.assertIn("metered_audio_frames(audio, self._audio_meter)", source)
        self.assertIn("VOICE_V154_DROPOUT:", source)
        self.assertIn('"keyterm": stt_keyterms(stations, voice_language, register_places())', source)
        # STOP and WAIT must be handled before the dropout guard.
        self.assertLess(source.index('VOICE_PAUSE: playback paused'), source.index("VOICE_V154_DROPOUT:"))


if __name__ == "__main__":
    unittest.main()
