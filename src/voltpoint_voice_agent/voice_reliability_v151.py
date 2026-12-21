"""V1.5.1 offline-only station comparison and concise voice formatting.

Distances are invented examples, NOT geocoded, routed, or live measurements.
This module never reads GPS, audio, accounts, provider keys, or network data.
"""
from __future__ import annotations

from decimal import Decimal
import re
from typing import Mapping, Sequence

# Distances from the home station, read from the VOLTPOINT dummy backend (rounded to 0.5 km).
from .backend import voice_distances_km

MOCK_DISTANCES_KM = voice_distances_km()
_TRANSIT = re.compile(r"\b(?:metro|subway|bus|tram|train|rer|rail|gare)\b", re.I)
_DISTANCE = re.compile(
    r"\b(?:closer|closest|nearest|nearer|how far|how near|distance|"
    r"nearby|near me|around me|plus proche|le plus pres|a quelle distance)\b", re.I,
)
_CHARGER = re.compile(r"\b(?:charg(?:e|er|ing|ers)|stations?|points?|bornes?|recharge)\b", re.I)
_COMPARATIVE = re.compile(
    r"\b(?:which (?:one |of (?:these |the )?two )?is (?:nearer|closer|nearest|closest)|"
    r"which is (?:nearer|closer)|which (?:one|station) is (?:nearer|closer)|"
    r"how far (?:is|are)|quelle est la plus proche)\b", re.I,
)


def wants_station_distance(text: str, *, alternatives_discussed: bool = False) -> bool:
    """Don't mistake transit proximity for charging-alternative proximity."""
    if not isinstance(text, str) or len(text) > 350 or _TRANSIT.search(text):
        return False
    if not _DISTANCE.search(text):
        return False
    if re.search(r"\b(?:ermont|sannois)\b", text, re.I):
        return True
    if _CHARGER.search(text):
        return True
    return bool(alternatives_discussed and _COMPARATIVE.search(text))


def _available_count(evidence: object, expected_id: str) -> int | None:
    if not isinstance(evidence, Mapping):
        return None
    if not (evidence.get("station_id") == expected_id
            and evidence.get("lookup_result") == "found"
            and evidence.get("is_synthetic") is True
            and evidence.get("data_fresh") is True):
        return None
    connectors = evidence.get("connectors")
    if not isinstance(connectors, list):
        return None
    return sum(1 for c in connectors if isinstance(c, Mapping)
               and c.get("status") == "Available")


def station_proximity_reply(
    question: str, origin: str | None, *,
    evidence: Sequence[object] | None = None,
    language: str = "en", notice_given: bool = False,
    comparative: bool = False,
) -> str:
    """Answer two demo choices using the caller's verified origin.

    Only Franconville has sample distances. Never imply user GPS or real routes.
    Verified status evidence is optional and must match both exact station IDs.
    """
    fr = language == "fr"
    key = re.sub(r"\s*\(demo\)\s*$", "", origin or "", flags=re.I).strip().casefold()
    if not key:
        return ("Dans quelle station etes-vous ?" if fr else
                "Which station are you at? Then I can compare the two sample options.")
    if key != "franconville":
        return ("Je ne dispose de distances d'exemple que depuis Franconville." if fr else
                "I only have sample distances from Franconville, not from your new station.")

    named = [n for n in MOCK_DISTANCES_KM if re.search(r"\b" + n + r"\b", question, re.I)]
    specific = len(named) == 1 and bool(re.search(
        r"\b(?:how far|how near|distance|km|kilomet|a quelle distance)\b", question, re.I
    ))
    if specific:
        name = named[0]
        km = MOCK_DISTANCES_KM[name]
        reply = (f"Depuis Franconville, {name.title()} se trouve a environ {km} km dans cet exemple." if fr
                 else f"From Franconville, {name.title()} is about {km} km away in this test.")
    else:
        reply = ("Depuis Franconville, Ermont est la plus proche des deux : environ 3 km, "
                 "contre 4,5 km pour Sannois." if fr else
                 "From Franconville, Ermont is the closer of the two: about 3 km away, "
                 "versus 4.5 km to Sannois.")
    if evidence is not None and not comparative:
        snapshots = tuple(evidence)
        if len(snapshots) == 2:
            ermont = _available_count(snapshots[0], "DEMO-ERMONT")
            sannois = _available_count(snapshots[1], "DEMO-SANNOIS")
            if ermont is not None and sannois is not None:
                reply += (f" Connecteurs indiques disponibles : Ermont {ermont}, Sannois {sannois}." if fr
                          else f" Connectors listed available: Ermont {ermont}, Sannois {sannois}.")
            else:
                reply += (" Disponibilite non confirmee." if fr else
                          " Connector availability isn't confirmed.")
    if not notice_given:
        reply += (" Distances d'exemple, pas d'itineraire reel." if fr else
                  " These are sample distances, not live directions.")
    return reply


def simplify_spoken_demo_framing(chunk: str) -> str:
    """Replace repeated 'fictional demo' wording, preserving safety caveats."""
    if not isinstance(chunk, str) or len(chunk) > 2000:
        return chunk
    patterns = (
        (r"\bFranconville is a fictional demo station observation\b", "At Franconville, the sample data shows"),
        (r"\bDemo rate\b", "sample rate"),
        (r"\bthese are fictional demo observations\b", "the sample data shows"),
        (r"\bfictional demo station observation\b", "sample station reading"),
        (r"\bfictional demo observations\b", "sample readings"),
        (r"\bfictional demo rate\b", "sample rate"),
        (r"\bfictional demo station\b", "sample station"),
        (r"\bfictional demo\b", "test"),
        (r"\bfictional\b", "sample"),
    )
    result = re.sub(
        r"\b(?:the )?fictional (Franconville|Ermont|Sannois) demo station\b",
        lambda m: m.group(1), chunk, flags=re.I,
    )
    for pattern, replacement in patterns:
        result = re.sub(pattern, lambda m: replacement[0].upper() + replacement[1:]
                        if m.group(0)[0].isupper() else replacement, result, flags=re.I)
    return result
