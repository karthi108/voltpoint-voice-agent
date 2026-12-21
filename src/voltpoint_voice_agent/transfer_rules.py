"""When the voice agent hands a call to a human (17 Dec 2026), in SIMULATED mode.

Rules copied from the Notion KB V3 (all "À valider"):
  - Playbook NOC x VoltPoint (KBC-46): live transfer to Care only for stolen cables, damage or
    accidents on a charger, an immediate safety risk, and an Autocharge charge billed to the wrong
    account; France only; Care hours 8:00-23:00 every day (office 8-18 Mon-Fri, on-call otherwise);
    23:00-8:00 and Belgium / Spain / Italy: no transfer, a documented case for the next Care slot.
    Danger: safety first, at any hour and in any country, never waiting for Care.
  - an external vendor target (KBW-46, 30 Nov 2026): an AI agent that needs a human transfers to NOC
    (France line announced 24/7), NOC escalates to Care if needed. Test phase: straight to Care.
  - the project manager (17 Dec 2026): NOC live transfer is France only, in French; an external vendor transfer not
    live yet (Marie leads it).

VOLTPOINT_TRANSFER_TARGET=noc (default, the Notion target) or care (the an external vendor test phase).
Every other L2/L3 case is not a live transfer: it becomes an Escalated Salesforce case
(call_case.py), as NOC does today.

No phone line exists yet (step 6, Aircall SIP): nothing is ever transferred. The agent says what a
real transfer would say, then says plainly that this test line can't transfer and the case is
saved. It never claims a transfer that did not happen.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
import re

TARGET_ENV = "VOLTPOINT_TRANSFER_TARGET"
TARGETS = ("noc", "care")
CARE_OPEN_HOUR, CARE_CLOSE_HOUR = 8, 23          # KBC-46: office + on-call, every day
LIVE_TRANSFER_COUNTRIES = ("FR",)                # KBC-46 / the project manager: France only

_HUMAN = re.compile(
    r"\b(?:human (?:agent|support|being)|real (?:person|agent|human)|"
    r"(?:speak|talk|connect|transfer|put me through)\b.{0,30}\b(?:person|human|agent|operator|"
    r"advisor|adviser|someone|somebody|colleague|representative|manager|supervisor|"
    r"customer (?:service|support|care)|support team)|"
    r"(?:need|want|get me|reach|contact)\b.{0,12}\bcustomer (?:service|support|care)|"
    r"(?:parler|pass(?:er|ez|e))\b.{0,25}\b(?:conseiller|quelqu'?un|humain|agent|op[eé]rateur|"
    r"responsable)|"
    r"conseiller humain|un vrai conseiller|transf[eé]r\w* (?:moi|l'appel))|"
    r"^\W*(?:operator|human|agent|representative|conseiller)\W*$", re.I)
_DAMAGE = re.compile(
    r"\b(?:accident|crash(?:ed)? into|hit the (?:charger|station)|(?:charger|station|borne) "
    r"(?:is |was |has been )?(?:damaged|destroyed|knocked over)|damaged (?:charger|station|borne)|"
    r"endommag[eé]e?|d[eé]truite?|percut[eé]e?|"
    r"c[aâ]ble (?:a [eé]t[eé] |est |s'est fait )?(?:vol[eé]|coup[eé]|sectionn[eé])|"
    r"(?:vol[eé]|coup[eé]) (?:le|mon|notre) c[aâ]ble|stole (?:the|my|our) cable)\b", re.I)
_AUTOCHARGE_BILLED = re.compile(
    r"\bautocharge\b.{0,60}\b(?:charged|billed|debited|paid|wrong account|someone else|"
    r"d[eé]bit[eé]|factur[eé]|pr[eé]lev[eé]|pay[eé])|"
    r"\b(?:charged|billed|debited|d[eé]bit[eé]|factur[eé]|pr[eé]lev[eé])\b.{0,60}\bautocharge\b", re.I)

# Why the agent hands over, in the order they are checked (danger always wins).
TRIGGERS = ("danger", "stolen_cable_or_damage", "autocharge_billing", "human_requested")


def transfer_target(environ=os.environ) -> str:
    value = environ.get(TARGET_ENV, "noc").strip().lower()
    return value if value in TARGETS else "noc"


def transfer_trigger(text: str, reason_code: str | None = None) -> str | None:
    """The playbook reason to hand this caller to a human, or None."""
    if not isinstance(text, str) or not text.strip():
        return None
    if reason_code == "CRIT":
        return "danger"
    if reason_code == "6.9" or _DAMAGE.search(text):
        return "stolen_cable_or_damage"
    if _AUTOCHARGE_BILLED.search(text):
        return "autocharge_billing"
    if _HUMAN.search(text):
        return "human_requested"
    return None


def _paris_hour(now: datetime) -> int:
    from .voice_care_v15 import _paris_wall_time
    return _paris_wall_time(now.astimezone(timezone.utc)).hour


@dataclass(frozen=True)
class TransferDecision:
    trigger: str
    action: str                 # "transfer" (allowed now) or "case" (documented for the team)
    target: str                 # noc / care
    rule: str                   # which rule decided, for the record and the logs
    say: str
    simulated: bool = True

    def record(self, now: datetime) -> dict:
        return {"trigger": self.trigger, "action": self.action, "target": self.target,
                "rule": self.rule, "simulated": self.simulated,
                "call_transferred": False,            # no phone line yet (step 6)
                "decided_at": now.astimezone(timezone.utc).isoformat(timespec="seconds")}


def decide_transfer(trigger: str, *, country: str | None, now: datetime, language: str = "en",
                    target: str | None = None) -> TransferDecision:
    """Apply the KBC-46 rules to one trigger. `country` is the station's (FR when unknown)."""
    if trigger not in TRIGGERS:
        raise ValueError(trigger)
    fr = language == "fr"
    target = target if target in TARGETS else transfer_target()
    country = (country or "FR").upper()[:2]
    hour = _paris_hour(now)
    care_open = CARE_OPEN_HOUR <= hour < CARE_CLOSE_HOUR

    if country not in LIVE_TRANSFER_COUNTRIES:
        action, rule = "case", f"no live transfer outside France ({country})"
    elif target == "care" and not care_open:
        action, rule = "case", "Care closed 23:00-8:00: case for the next Care slot"
    else:
        action = "transfer"
        rule = ("NOC France line, 24/7" if target == "noc" else "France, Care hours 8:00-23:00")

    safety = ("Éloignez-vous de la borne et appelez le 112 si quelqu'un est en danger. " if fr else
              "Please move away from the charger, and call 112 if anyone is in danger. ")
    if action == "transfer":
        say = ("Je vous passe un conseiller VOLTPOINT, avec les informations que vous m'avez données, "
               "pour que vous n'ayez pas à répéter. Cette ligne de test ne peut pas encore transférer "
               "d'appel, donc votre dossier est enregistré pour l'équipe." if fr else
               "I'm passing you to a VOLTPOINT advisor with the details you gave me, so you won't have "
               "to repeat them. This test line can't transfer calls yet, so your case is saved for "
               "the team instead.")
    elif country not in LIVE_TRANSFER_COUNTRIES:
        say = ("Je ne peux pas transférer d'appel pour ce pays. J'ai enregistré votre dossier avec "
               "vos informations pour que l'équipe le reprenne." if fr else
               "I can't transfer calls for this country. I've saved your case with the details you "
               "gave, so the team can follow up.")
    else:
        say = ("Notre équipe est disponible à partir de 8 heures. J'ai enregistré votre dossier avec "
               "vos informations, pour qu'elle le reprenne à l'ouverture." if fr else
               "Our team is available from 8 am. I've saved your case with the details you gave, "
               "so they can pick it up when they open.")
    if trigger == "danger":
        say = safety + say
    return TransferDecision(trigger, action, target, rule, say)


def already_handed_over(language: str = "en") -> str:
    return ("Votre dossier est déjà enregistré pour l'équipe." if language == "fr" else
            "Your case is already saved for the team.")
