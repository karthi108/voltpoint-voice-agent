"""Post-call record (step 4): Aircall tags for every call, a Salesforce case when escalated.

Rules from the Notion KB V3 article "Aircall : téléphonie" (KBC-41):
- four tags on every call: customer type, station, call outcome, call reason;
- outcome decided in this order: the caller got satisfaction during the call -> SUCCESS;
  otherwise another team must act -> Escalated; otherwise a callback is planned -> Callback;
  otherwise -> FAIL. Never infer SUCCESS from the end of a call or a transfer;
- handoff content for the Voice Agent: station/charger, authentication method, cause, exact
  message, live data, guided actions, result, reason for the transfer (KBC-1).

Dummy mode: nothing is sent to Aircall or Salesforce. The record is logged as one VOICE_CASE line
and, if VOLTPOINT_CASE_OUTBOX names a folder, written there as JSON. No phone number or email is
ever included; digits in caller quotes are masked.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from .call_reasons import REASONS

_LEVEL_RANK = {"L0": 0, "L1": 1, "L2": 2, "L3": 3}
_PRIORITY = {"L0": "Low", "L1": "Medium", "L2": "High", "L3": "Urgent"}
# L1 reasons the agent fully answers from the caller's own sessions (hold status, last session).
_ANSWERABLE = {"4.5", "4.3"}
_AUTH_FR = {
    "app": "App VOLTPOINT", "webapp_qr": "QR code / page web", "rfid": "Badge RFID",
    "card_terminal": "Terminal de paiement (TPE)", "roaming": "Badge ou appli d'un autre opérateur",
}
_REASON_FR = {
    "urgent_safety": "danger signalé par le conducteur",
    "human_requested": "le conducteur a demandé un conseiller",
    "care_level": "niveau L2/L3 : action de l'équipe Care nécessaire",
    "refund": "demande de remboursement (décision Care)",
    "unresolved": "problème non résolu pendant l'appel",
    "account_not_found": "compte non retrouvé avec le numéro donné",
    "stolen_cable_or_damage": "câble volé, dommage ou accident sur une borne",
    "autocharge_billing": "charge Autocharge débitée sur le mauvais compte",
}
_TRANSFER_ESCALATION = {"danger": "urgent_safety", "human_requested": "human_requested",
                        "stolen_cable_or_damage": "stolen_cable_or_damage",
                        "autocharge_billing": "autocharge_billing"}


def mask_digits(text: str) -> str:
    """Caller quotes keep words, never long numbers (phone, card, badge)."""
    return re.sub(r"(?:\d[\s.\-]?){6,}", "[numéro masqué] ", text).strip()


@dataclass
class CallRecord:
    call_id: str
    created_at: str
    channel: str
    language: str
    aircall_tags: dict
    customer: dict | None
    station: dict | None
    reasons: list
    kb_articles: list
    outcome_basis: str
    salesforce_case: dict | None = None
    transfer: dict | None = None        # KBC-46 handover decision (simulated: never transferred)
    is_synthetic: bool = True

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def _primary(history: list[tuple[str, str]]) -> str | None:
    """Most severe reason; the latest one on a tie."""
    best = None
    for code, level in history:
        if best is None or _LEVEL_RANK[level] >= _LEVEL_RANK[best[1]]:
            best = (code, level)
    return best[0] if best else None


def build_call_record(router, *, support_state=None, care=None, language: str = "en",
                      now: datetime | None = None, transfer=None,
                      transfer_at: datetime | None = None) -> CallRecord:
    now = now or datetime.now(timezone.utc)
    history = list(router.history)
    levels = {lvl for _, lvl in history}
    primary = _primary(history)
    handed = _TRANSFER_ESCALATION.get(getattr(transfer, "trigger", None))
    urgent = (bool(getattr(support_state, "urgent", False)) or "L3" in levels
              or handed == "urgent_safety")
    human = (bool(getattr(support_state, "requested_human", False))
             or bool(getattr(care, "handoff_prepared", False)) or handed == "human_requested")
    refund = getattr(care, "topic", None) == "refund" or any(c == "4.4" for c, _ in history)

    # Escalation reasons, in the order the Care team reads them.
    escalation = [r for r, on in (
        ("urgent_safety", urgent), ("human_requested", human),
        ("stolen_cable_or_damage", handed == "stolen_cable_or_damage"),
        ("autocharge_billing", handed == "autocharge_billing"),
        ("care_level", bool(levels & {"L2", "L3"})), ("refund", refund),
        ("account_not_found", router.identification_failed),
    ) if on]

    # KBC-41 decision order. "Callback" is never chosen: the agent cannot schedule one.
    if router.resolved and not urgent:
        outcome, basis = "SUCCESS", "caller confirmed it was solved during the call"
    elif escalation:
        outcome, basis = "Escalated", "another team must act: " + ", ".join(escalation)
    elif history and router.answered_directly and all(
            lvl == "L0" or code in _ANSWERABLE for code, lvl in history):
        outcome, basis = "SUCCESS", "information given from VOLTPOINT data during the call"
    elif history:
        outcome, basis = "Escalated", "not solved during the call; Care follow-up needed"
        escalation = ["unresolved"]
    else:
        outcome, basis = "FAIL", "no request identified (empty or invalid call)"

    customer = router.customer
    station = router.station
    connector = getattr(support_state, "connector", None)
    live = None
    if station is not None:
        incidents = router.backend.incidents(station.id)
        live = {
            "id": station.id, "name": station.name, "network": station.network,
            "connector_reported": connector,
            "connectors": [{"number": c.number, "status": c.status, "power_kw": c.power_kw,
                            **({"error_code": c.error_code} if c.error_code else {})} for c in station.connectors],
            "open_maintenance_tickets": [i.maintenance_ticket for i in incidents],
        }
    reasons = [{"code": c, "label": REASONS[c].label, "level": lvl,
                "caller_said": mask_digits(router.statements.get(c, ""))} for c, lvl in history]
    tags = {
        "customer_type": customer.customer_type if customer else "Customer B2C",
        "customer_type_verified": customer is not None,
        "station": station.name if station else "Station undefined",
        "outcome": outcome,
        "call_reason": f"{primary} {REASONS[primary].label}" if primary else "6 Other / Invalid",
    }
    record = CallRecord(
        call_id="CALL-DUMMY-" + now.strftime("%Y%m%d-%H%M%S"),
        created_at=now.isoformat(timespec="seconds"), channel="voice_agent", language=language,
        aircall_tags=tags,
        customer={"id": customer.id, "first_name": customer.first_name,
                  "customer_type": customer.customer_type, "account_status": customer.account_status,
                  "identity_verified": False} if customer else None,
        station=live, reasons=reasons, kb_articles=list(dict.fromkeys(router.articles_used)),
        outcome_basis=basis,
    )
    if transfer is not None:
        record.transfer = transfer.record(transfer_at or now)
    if outcome == "Escalated":
        top_level = max((lvl for _, lvl in history), key=_LEVEL_RANK.get, default="L1")
        if urgent:
            top_level = "L3"
        record.salesforce_case = {
            "case_number": "CASE-DUMMY-" + now.strftime("%Y%m%d-%H%M%S"),
            "status": "New",
            "origin": "Voice agent",
            "priority": _PRIORITY[top_level],
            "assigned_team": "Care VOLTPOINT",
            "subject": f"{REASONS[primary].label if primary else 'Appel'} — "
                       f"{station.name if station else 'station non identifiée'}",
            "handoff_brief_fr": _brief(router, record, support_state, escalation),
            "sent_to_salesforce": False,
        }
    return record


def _brief(router, record: CallRecord, support_state, escalation: list[str]) -> str:
    """The handoff the KB asks for, in French for the Care team."""
    st = record.station
    lines = []
    if st:
        conn = f", connecteur signalé {st['connector_reported']}" if st["connector_reported"] else ""
        states = ", ".join(f"{c['number']}: {c['status']}" + (f" ({c['error_code']})" if c.get("error_code") else "")
                           for c in st["connectors"])
        lines.append(f"Station : {st['name']}{conn}. État des connecteurs : {states}.")
        if st["open_maintenance_tickets"]:
            lines.append("Tickets maintenance ouverts : " + ", ".join(st["open_maintenance_tickets"]) + ".")
    else:
        lines.append("Station : non identifiée pendant l'appel.")
    if router.auth_method:
        lines.append("Moyen utilisé : " + _AUTH_FR.get(router.auth_method, router.auth_method) + ".")
    for r in record.reasons:
        said = f" — le conducteur : « {r['caller_said']} »" if r["caller_said"] else ""
        lines.append(f"Motif {r['code']} {r['label']} ({r['level']}){said}.")
    checks = list(getattr(support_state, "checks_reported", ()) or ())
    tried = list(getattr(support_state, "attempted_connectors", ()) or ())
    if checks or tried:
        lines.append("Déjà essayé par le conducteur : " + ", ".join(checks + [f"connecteur {t}" for t in tried]) + ".")
    if record.kb_articles:
        lines.append("Articles KB suivis : " + ", ".join(record.kb_articles) + ".")
    if record.customer:
        c = record.customer
        lines.append(f"Client : {c['first_name']} ({c['id']}, {c['customer_type']}, compte {c['account_status']}), "
                     f"identifié par numéro de téléphone, identité non vérifiée.")
    lines.append("Résultat : " + record.aircall_tags["outcome"] + ".")
    lines.append("Raison du transfert : " + "; ".join(_REASON_FR[e] for e in escalation) + ".")
    return "\n".join(lines)


def save_record(record: CallRecord, outbox: str | None) -> Path | None:
    """Write the record to a local folder only when VOLTPOINT_CASE_OUTBOX is set."""
    if not outbox:
        return None
    folder = Path(outbox)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record.call_id}.json"
    path.write_text(json.dumps(asdict(record), ensure_ascii=False, indent=2), encoding="utf-8")
    return path
