"""VOLTPOINT_VOICE_V154: audio dropout guard and speech-recognition vocabulary.

Why: on 24 Nov a live English turn reached Deepgram with 71% digital zeros
(exact-zero samples), and Chrome DSP gating produced 17 s of zeros mid-call.
A transcript built from a third of the audio ("Hi. This crafting among kilo.")
is not a model error, and answering it sounds broken. A real microphone never
produces long runs of exact zeros, even in a quiet room, so they mark audio that
was lost before speech recognition.

The meter only counts samples and timing. It never stores or sends audio.
Offline: no LiveKit import, so tests run without the SDK.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

# A turn is "degraded" when at least this share of its audio was exact zeros.
DROPOUT_ZERO_RATIO = 0.20
# Too little audio to judge (a short "yes" or "stop"): never ask to repeat.
DROPOUT_MIN_SECONDS = 0.6
# A frame arriving this many times later than its own length counts as a gap.
LATE_FRAME_FACTOR = 3.0


@dataclass(frozen=True)
class TurnAudioReport:
    seconds: float
    zero_seconds: float
    late_gap_ms: float

    @property
    def zero_ratio(self) -> float:
        return self.zero_seconds / self.seconds if self.seconds > 0 else 0.0

    @property
    def degraded(self) -> bool:
        return self.seconds >= DROPOUT_MIN_SECONDS and self.zero_ratio >= DROPOUT_ZERO_RATIO

    def log_line(self) -> str:
        return (f"VOICE_AUDIO_QUALITY: seconds={self.seconds:.2f} zeros={self.zero_ratio:.0%} "
                f"late_gap_ms={self.late_gap_ms:.0f} degraded={self.degraded}")


class AudioDropoutMeter:
    """Counts exact-zero audio between the caller starting to speak and the turn commit.

    The window opens on the first frame after `start()` (user starts speaking) and
    stays open until `end_turn()`, so zeros in the middle of a sentence count even
    when voice detection briefly drops. Agent playback time is outside the window.
    """

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._active = False
        self._reset_counts()

    def _reset_counts(self) -> None:
        self._seconds = 0.0
        self._zero_seconds = 0.0
        self._late_gap_s = 0.0
        self._last_arrival: float | None = None
        self._last_duration = 0.0

    def start(self) -> None:
        if not self._active:
            self._active = True
            self._reset_counts()

    def observe(self, frame) -> None:
        """Record one LiveKit AudioFrame (s16 interleaved). Never raises on odd frames."""
        if not self._active:
            return
        try:
            rate, channels, per_channel = frame.sample_rate, frame.num_channels, frame.samples_per_channel
            if rate <= 0 or channels <= 0 or per_channel <= 0:
                return
            samples = frame.data.cast("h") if frame.data.format != "h" else frame.data
        except (AttributeError, TypeError, ValueError):
            return
        duration = per_channel / rate
        now = self._clock()
        if self._last_arrival is not None and self._last_duration > 0:
            late = (now - self._last_arrival) - self._last_duration
            if late > self._last_duration * (LATE_FRAME_FACTOR - 1):
                self._late_gap_s += late
        self._last_arrival, self._last_duration = now, duration
        self._seconds += duration
        self._zero_seconds += duration * zero_share(samples)

    def end_turn(self) -> TurnAudioReport:
        report = TurnAudioReport(round(self._seconds, 3), round(self._zero_seconds, 3),
                                 round(self._late_gap_s * 1000, 1))
        self._active = False
        self._reset_counts()
        return report


def zero_share(samples: Iterable[int]) -> float:
    """Share of samples that are exactly zero (0.0-1.0)."""
    total = zeros = 0
    for s in samples:
        total += 1
        zeros += s == 0
    return zeros / total if total else 0.0


async def metered_audio_frames(audio, meter: AudioDropoutMeter):
    """Pass frames through unchanged, measuring them on the way."""
    async for frame in audio:
        meter.observe(frame)
        yield frame


def repeat_request(language: str) -> str:
    if language == "fr":
        return "Désolé, je vous ai mal entendu. Pouvez-vous répéter, s'il vous plaît ?"
    return "Sorry, I lost you for a moment. Could you say that again?"


# ---------------------------------------------------------------- vocabulary

_VOCAB = {
    "fr": ("VOLTPOINT", "borne", "connecteur", "recharge", "kilowattheure", "kWh", "préautorisation",
           "attends", "stop", "continue"),
    "en": ("VOLTPOINT", "charger", "connector", "charging", "kilowatt-hour", "kWh", "pre-authorisation",
           "wait", "stop", "continue"),
}


# Towns callers are most likely to name first (runbook tests, the demo area), then the towns
# with the most VOLTPOINT stations. 14 Dec 2026 live call: "Taverny" was heard as "Colony",
# "Toulouse" as "Duluth": Deepgram only knew the three demo names.
# Step 5.2 (15 Dec 2026): the demo stations are Taverny, Jouy-le-Moutier and Montesson (live in
# CPMS); Provins is no longer featured.
# 17 Dec 2026: Franconville is back: Lakeside Park - Franconville comes from CPMS (cpms_stations.json).
# Without the keyterm it was heard as "From Google", "frackable" and "Frank combo".
_FEATURED_PLACES = ("Taverny", "Franconville", "Jouy-le-Moutier", "Montesson", "Toulouse", "Vélizy",
                    "Menucourt", "Paris")


def register_places(limit: int = 60) -> list[str]:
    """Town names of VOLTPOINT's real stations (public register), most stations first."""
    try:
        from collections import Counter
        from .backend import default_backend
        backend = default_backend()
        counts = Counter(s.city.strip() for s in backend.stations()
                         if not s.demo and s.country == "FR" and s.city.strip())
    except Exception:                                         # keyterms are a nice-to-have
        return list(_FEATURED_PLACES)
    ranked = [c for c, _ in counts.most_common()]
    return list(dict.fromkeys([*_FEATURED_PLACES, *ranked]))[:limit]


def stt_keyterms(stations, language: str, places=()) -> list[str]:
    """Deepgram keyterms: every demo station name, EV words in the call language, then
    VOLTPOINT town names (cut first when the limit is reached).

    Built from the station fixtures so a new station is never forgotten (the
    hand-typed list missed station names before). Station and town names only, no
    caller names or personal data. Deepgram limit: 100 terms, 1200 characters.
    """
    names: list[str] = []
    for s in stations:
        name = str(getattr(s, "display_name", None) or getattr(s, "name", "") or "")
        name = name.replace("(DEMO)", "").strip()
        if name:
            names.append(name)
    terms = list(dict.fromkeys([*names, *_VOCAB.get(language, _VOCAB["en"]), *places]))
    out, size = [], 0
    for t in terms:
        if len(out) >= 100 or size + len(t) > 1200:
            break
        out.append(t)
        size += len(t)
    return out
