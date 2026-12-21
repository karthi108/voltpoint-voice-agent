"""VOLTPOINT call reasons (step 2): the Aircall call-reason table from the Notion KB V3, as code.

Source: Notion "Aircall : téléphonie" (KBC-41), table "Motifs d'appel et article de la KB à utiliser".
Each reason keeps its Aircall code, its usual support level and the KB article to use:
  L0 information the agent answers fully, L1 guided fix, L2 Care team action, L3 crisis / danger.
Classification is deterministic (FR/EN keyword rules), offline, and never calls a model.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

NOTION = "https://kb.voltpoint.example/p/"


@dataclass(frozen=True)
class CallReason:
    code: str          # Aircall call-reason code ("1.9"), or CRIT / CLAIM
    label: str         # Aircall tag label
    level: str         # L0, L1, L2, L3
    article: str       # KB V3 article title
    notion_id: str     # KB V3 page id

    @property
    def article_url(self) -> str:
        return NOTION + self.notion_id


def _r(code, label, level, article, notion_id):
    return CallReason(code, label, level, article, notion_id)


REASONS = {r.code: r for r in (
    _r("1.1", "START - Payment Issue (app)", "L1", "Paiement refusé — app VoltPoint", "0c3afdd4dfd7e8d73a101893056e841b"),
    _r("1.3", "START - Payment Issue (TPE)", "L1", "TPE - Paiement refusé", "6ed7d336705883d0eec33b9520aa38c7"),
    _r("1.4", "START - Unable to start (app)", "L1", "APP VOLTPOINT - Problème de démarrage de charge", "4eddcfdbad4e17cc52ca6629686aeb58"),
    _r("1.5", "START - Unable to start (WebApp)", "L1", "WEBAPP GREENWAY - Problème de démarrage de charge", "dc7c3eb601fc20906769131fa4c3dd28"),
    _r("1.6", "START - Unable to start (Interop)", "L1", "INTEROPÉRABILITÉ - Démarrage ou Arrêt impossible", "a2695d30c60f60b9b976a6e1024d1ae5"),
    _r("1.7", "START - Charger Disconnected", "L2", "Borne hors ligne (déconnectée)", "faa95d9081339ea04a587af597985b20"),
    _r("1.9", "START - Charger faulted", "L2", "Borne en défaut (Faulted)", "369ff7a909476b9a187a856525580896"),
    _r("1.11", "START - EV communication error", "L2", "Erreur de communication véhicule ↔ borne", "c0563c3962ce842dd75319d16a88f949"),
    _r("1.12", "START - Charger Unavailable", "L1", "Borne indisponible (Unavailable)", "94188fb32b45a9fced4f347f40a41d17"),
    _r("1.15", "START - Emergency button pushed", "L2", "Bouton d'arrêt d'urgence d'une borne enclenché", "09e5d4fa534c1be106cbb6e6f5e03705"),
    _r("1.17", "START - VPT RFID Issue", "L1", "BADGE RFID - Démarrage et Arrêt impossible", "86b1934a808ab3c3fee43c0d4df35bdc"),
    _r("1.21", "START - User Knowledge: Plug sequence", "L0", "Ordre de branchement : la bonne séquence", "dce9eb189a8632507c336410e06e7324"),
    _r("1.22", "START - User Knowledge: Payment flow", "L0", "Empreinte bancaire (pré-autorisation) : montant, durée, libération", "5666feda4aadcb0fb75f97a65732d6e5"),
    _r("1.26", "START - Promocode Issue", "L1", "Codes promo", "6e378b96e66d65628470a78edef430f9"),
    _r("1.28", "START - QRcode Issue", "L1", "QR code illisible ou qui ne mène nulle part", "d9bba63628081b8e3159148bbaaa1ca4"),
    _r("2.1", "STOP - Locked Cable", "L1", "Câble bloqué - borne AC", "c3b7bc6a70dc2c6d08feeaa5cebfe399"),
    _r("2.4", "STOP - Unable to stop (app)", "L1", "APP VOLTPOINT / WEBBAPP GREENWAY - Arrêt impossible", "6cd8fee51a2d8565dc6f4dbf12e850cb"),
    _r("2.6", "STOP - Unable to stop Interoperability", "L1", "INTEROPÉRABILITÉ - Démarrage ou Arrêt impossible", "a2695d30c60f60b9b976a6e1024d1ae5"),
    _r("2.7", "STOP - Unable to stop TPE", "L1", "TPE - Arrêt impossible", "c46038634f42e6d5b31c40256a3c4c5e"),
    _r("2.8", "STOP - Unable to stop RFID VoltPoint", "L1", "BADGE RFID - Démarrage et Arrêt impossible", "86b1934a808ab3c3fee43c0d4df35bdc"),
    _r("3.1", "Station Information Request", "L0", "Informations station : accès, horaires, équipement", "7667c78936e1f31637f7f41ba85ae22c"),
    _r("3.3", "Charger Availability Request", "L0", "Informations station : accès, horaires, équipement", "7667c78936e1f31637f7f41ba85ae22c"),
    _r("3.4", "Pricing Information Request", "L0", "Tarifs : trouver et expliquer le prix d'une recharge", "4ebf017b73b2754c25f06d9888f4e5e9"),
    _r("3.5", "Interoperation Availability Request", "L0", "Interopérabilité : comment ça marche (eMSP, roaming)", "5c26695e6d4f821be5a52a5535d7b80a"),
    _r("4.2.2", "Claim - Charger Default: slow or interrupted", "L1", "Charge lente, interrompue ou « MODE 3 / High temperature (KP)»", "cff2a546d13e28024de2966861f0ba7a"),
    _r("4.3", "Billing - Invoice Check-up", "L1", "Obtenir une facture ou un reçu", "5836417b6bbdba984afa66268b81583e"),
    _r("4.4", "Billing - Refund Request", "L1", "Remboursement : règles et traitement", "04fcb77a22cd6e920ef72c8dda6c6c65"),
    _r("4.5", "Billing - Deposit Status Request", "L1", "Empreinte bancaire (pré-autorisation) : montant, durée, libération", "5666feda4aadcb0fb75f97a65732d6e5"),
    _r("4.6.3", "VPT User Info Update / app account", "L1", "APP VOLTPOINT : compte, connexion par SMS, fonctionnalités, etc.", "3171e32f291dcf3b80f48c8a4f7a6cdc"),
    _r("6.9", "Vandalism / Damage", "L2", "Vol de câble ou câble sectionné", "bf9d7b75490962341d1675771129f47e"),
    _r("CRIT", "Critical situation (danger)", "L3", "Situation critique : fumée, feu, personne en danger, matériel dangereux", "07e5f304ff91771b41d93909f97ec37d"),
    _r("CLAIM", "Unhappy customer / complaint", "L1", "Client mécontent ou réclamation", "4dde0ddabde9954b4a97b0e4476809b0"),
)}


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.I)


# Ordered: the first matching rule wins (danger first, generic questions last).
_DANGER = _rx(r"\b(?:smoke|smoking|fire|flames?|sparks?|burning smell|smells? (?:like |of )?burn\w*|"
              r"electric(?:al)? shock|electrocut\w*|"
              r"injured|hurt|fum[eé]e|feu|incendie|[eé]tincelles?|odeur de br[uû]l[eé]|bless[eé]e?)\b")
_EMERGENCY_BUTTON = _rx(r"\b(?:emergency (?:stop|button)|red button|arr[eê]t d'urgence|bouton (?:rouge|d'urgence))\b")
_VANDALISM = _rx(r"\b(?:vandali[sz]\w*|cable (?:was |has been |is |got |been )?(?:cut|stolen)|stolen cable|"
                 r"stole (?:the|my|our) cable|"
                 r"c[aâ]ble (?:coup[eé]|vol[eé]|sectionn[eé])|vol de c[aâ]ble|smashed|broken screen)\b")
_LOCKED_CABLE = _rx(r"\b(?:cable|plug|connector)\b.{0,25}\b(?:stuck|locked|won'?t (?:come out|unplug|release)|"
                    r"can'?t (?:remove|unplug|get out))|can'?t unplug|c[aâ]ble (?:est )?bloqu[eé]|"
                    r"(?:impossible de|n'arrive pas [aà]) d[eé]brancher")
_CANT_STOP = _rx(r"\b(?:can'?t|cannot|unable to|won'?t|doesn'?t|does not)\b.{0,15}\bstop\b|"
                 r"\b(?:won'?t|doesn'?t) end\b|impossible d'arr[eê]ter|n'arrive pas [aà] arr[eê]ter|"
                 r"ne s'arr[eê]te pas")
_PAYMENT_REFUSED = _rx(r"\b(?:payment|card)\b.{0,15}\b(?:refused|declined|rejected|failed|not accepted)|"
                       r"(?:paiement|carte)\s+(?:a [eé]t[eé] )?refus[eé]e?")
_HOLD = _rx(r"\b(?:bank|card|authori[sz]ation|payment) hold\b|"
            r"\b(?:hold|held|blocked|pre-?auth\w*|deposit|reserved)\b.{0,40}\b(?:card|bank|account|euros?|€)|"
            r"\b(?:euros?|€)\b.{0,30}\b(?:hold|held|blocked|reserved|taken)\b|empreinte|"
            r"pr[eé]-?autorisation|(?:bloqu[eé]|r[eé]serv[eé])s? sur ma carte|on m'a bloqu[eé]")
_REFUND = _rx(r"\b(?:refund|reimburse\w*|money back|charged twice|double charged|overcharged|"
              r"rembours\w*|d[eé]bit[eé] deux fois)\b")
_INVOICE = _rx(r"\b(?:invoice|receipt|facture|re[çc]u)\b")
_SLOW = _rx(r"\b(?:slow(?:ly)?|very long|stopp(?:ed|ing) (?:by itself|on its own|after)|cut (?:out|off)|"
            r"interrupted|lentement|lente|s'arr[eê]te tout seul|coup[eé]e?|interrompue?)\b")
_QR = _rx(r"\bqr\s?code\b|\bqr\b")
_BADGE = _rx(r"\b(?:rfid|badge|charging card|key ?fob|carte de recharge)\b")
_APP_ACCOUNT = _rx(r"\b(?:log ?in|sign ?in|password|sms code|code sms|verification code|account (?:is )?(?:locked|blocked)|"
                   r"connexion|me connecter|mot de passe|compte bloqu[eé])\b")
_PROMO = _rx(r"\b(?:promo(?:tion(?:al)?)? code|discount code|voucher|code promo)\b")
_CANT_START = _rx(r"\b(?:won'?t|doesn'?t|does not|isn'?t|is not|not|can'?t|cannot|unable to)\b.{0,15}"
                  r"\b(?:start|starting|charg(?:e|ing)|work(?:ing)?)\b|"
                  r"ne (?:d[eé]marre|marche|fonctionne|charge) pas|impossible de (?:d[eé]marrer|charger)")
_EV_COMM = _rx(r"\b(?:communication error|car (?:is )?not (?:detected|recognized)|v[eé]hicule non (?:d[eé]tect|reconnu))")
_HOW_TO = _rx(r"\bhow (?:do|can|should) i (?:charge|start|plug|use|connect|unplug)\b|comment (?:recharger|d[eé]marrer|brancher)|"
              # 17 Dec 2026: KBC-9 plug-sequence wording (Notion: 260 calls analysed, the most
              # frequent "won't start" cause). No approved article yet: the model must not invent.
              r"(?:don'?t|do not|didn'?t) know how to (?:connect|plug|use|charge|start)|how to (?:connect|plug in|use) the charger|"
              r"(?:my )?first time (?:charging|here|using)|it'?s my first time|plug (?:it )?in first|pay first|"
              r"\bnow what\b|(?:light|charger) (?:stays|is still|remains) green|how (?:do i|to) unplug|"
              r"comment [çc]a (?:marche|fonctionne)|je ne sais pas comment|premi[eè]re fois|reste vert")
_AVAILABILITY = _rx(r"\b(?:(?:available|free) (?:chargers?|connectors?|spots?)|"
                    r"(?:chargers?|connectors?|spots?) (?:are |is )?(?:free|available)|any (?:free|available)|"
                    r"(?:anything|any ?one|a (?:place|space|spot)|somewhere) (?:free|available)|"
                    r"can i (?:charge|plug in) (?:now|right now|there|at)|"
                    r"bornes? (?:libres?|disponibles?))\b")
_PRICE = _rx(r"\b(?:price|prices|pricing|tariff|how much|cost|costs|rate|per kwh|prix|tarifs?|combien|co[uû]te)\b")
_INFO = _rx(r"\b(?:how (?:do|can) i pay|payment methods?|comment payer|moyens? de paiement|"
            r"kw|kilowatts?|power|powerful|fastest|fast charg\w*|how fast|puissance|"
            r"(?:what|which) (?:plugs?|connectors?|sockets?)|plug types?|connector types?|"
            r"open(?:ing)?(?: hours)?|close[sd]?|hours|24/7|night|address|where is|where'?s|located|access|"
            r"how do i get|parking|horaires?|ouvert\w*|ferm[eé]\w*|adresse|o[uù] (?:est|se trouve)|acc[eè]s)\b")
_INTEROP = _rx(r"\b(?:chargemap|shell(?: recharge)?|totalenergies|total energies|izivia|plugsurfing|"
               r"electromaps|electroverse|octopus|dkv|freshmile|electra|lev?plein|roaming|other operator|"
               r"another operator|emsp|autre op[eé]rateur|interop\w*)\b")
_COMPLAINT = _rx(r"\b(?:complain\w*|complaint|unacceptable|not happy|unhappy|r[eé]clamation|pas content|"
                 r"m[eé]content|inadmissible)\b")

_AUTH = (
    ("roaming", _INTEROP),               # another operator's badge is not a VOLTPOINT badge (KBC-1)
    ("card_terminal", _rx(r"\b(?:card terminal|terminal|bank card|credit card|contactless|tpe|carte bancaire|"
                          r"carte bleue|cb)\b")),
    ("rfid", _BADGE),
    ("webapp_qr", _QR),
    ("app", _rx(r"\b(?:app|application|appli)\b")),
)


def auth_method_in(text: str) -> str | None:
    """How the caller starts charging, if they say it (app, QR web app, badge, card terminal, other operator)."""
    if not isinstance(text, str):
        return None
    for method, rx in _AUTH:
        if rx.search(text):
            return method
    return None


def classify(text: str, *, auth_method: str | None = None,
             connector_status: str | None = None) -> CallReason | None:
    """Map one caller utterance to an Aircall call reason, or None for small talk and control words.

    `auth_method` and `connector_status` (from the backend) refine "it won't start" into the
    precise reason: a Faulted connector is 1.9 (Care L2), not an app problem.
    """
    if not isinstance(text, str) or not text.strip() or len(text) > 600:
        return None
    t = text.strip()
    method = auth_method_in(t) or auth_method
    if _DANGER.search(t):
        return REASONS["CRIT"]
    if _EMERGENCY_BUTTON.search(t):
        return REASONS["1.15"]
    if _VANDALISM.search(t):
        return REASONS["6.9"]
    if _LOCKED_CABLE.search(t):
        return REASONS["2.1"]
    if _CANT_STOP.search(t):
        return REASONS[{"card_terminal": "2.7", "rfid": "2.8", "roaming": "2.6"}.get(method, "2.4")]
    if _PAYMENT_REFUSED.search(t):
        return REASONS["1.3" if method == "card_terminal" else "1.1"]
    if _REFUND.search(t):
        return REASONS["4.4"]
    if _HOLD.search(t):
        return REASONS["4.5" if re.search(r"\b(?:my|mon|ma|mes|i|me|m')\b|j'ai|on m'a", t, re.I) else "1.22"]
    if _INVOICE.search(t):
        return REASONS["4.3"]
    if _EV_COMM.search(t):
        return REASONS["1.11"]
    if _SLOW.search(t) and re.search(r"charg|recharge|borne", t, re.I):
        return REASONS["4.2.2"]
    if _QR.search(t) and not _PRICE.search(t):
        return REASONS["1.28"]
    if _APP_ACCOUNT.search(t):
        return REASONS["4.6.3"]
    if _PROMO.search(t):
        return REASONS["1.26"]
    if _CANT_START.search(t):
        if connector_status == "Faulted":
            return REASONS["1.9"]
        if connector_status == "Disconnected":
            return REASONS["1.7"]
        if connector_status == "Unavailable":
            return REASONS["1.12"]
        return REASONS[{"card_terminal": "1.3", "rfid": "1.17", "webapp_qr": "1.5",
                        "roaming": "1.6"}.get(method, "1.4")]
    if _INTEROP.search(t) and re.search(r"refus|declin|reject|invalid|doesn'?t work|not working|"
                                        r"marche pas|fonctionne pas", t, re.I):
        return REASONS["1.6"]            # another operator's badge or app refused (KBC-3)
    if _BADGE.search(t) and re.search(r"\b(?:work|problem|issue|lost|refus|declin|reject|marche|perdu)\w*",
                                      t, re.I):
        return REASONS["1.17"]
    if _HOW_TO.search(t):
        return REASONS["1.21"]
    if _INTEROP.search(t):
        return REASONS["3.5"]
    if _AVAILABILITY.search(t):
        return REASONS["3.3"]
    if _PRICE.search(t):
        return REASONS["3.4"]
    if _INFO.search(t):
        return REASONS["3.1"]
    if _COMPLAINT.search(t):
        return REASONS["CLAIM"]
    return None


# What the agent may do at each level (Notion: "L'article dit quoi faire ; le droit d'agir est
# défini dans la configuration de l'agent").
LEVEL_POLICY = {
    "L0": "Information request. Answer directly and briefly from the facts below; no escalation needed.",
    "L1": ("Guided fix. Give one step at a time and check the result before the next step. If the steps "
           "don't solve it, offer to prepare a summary for the support team."),
    "L2": ("Care team action needed. Don't troubleshoot beyond safe basics. Confirm the station and "
           "connector, give the known status or incident message, suggest an available connector if there "
           "is one, and offer to prepare a summary for the Care team. Never promise a repair date."),
    "L3": ("Danger. Safety first: tell the caller to move away from the charger and call 112 if anyone is "
           "in danger. Do not troubleshoot. Prepare an urgent summary for the Care team."),
}
