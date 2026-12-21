"""Deterministic, offline-only L0/L1 demo journeys and *local* handover previews.

No provider, customer account, persistence, live station status or network access.
Unverified business policies are never generated from these routing records.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Literal

Language = Literal["fr", "en"]

TOPICS = (
    "start_charging",
    "payment_preauthorisation",
    "app_login",
    "pricing_subscription",
    "refund_request",
    "charging_not_starting",
    "alternative_connector",
    "report_charger_issue",
    "human_support",
)

# Canonical tokens only. No raw caller speech, card numbers, email or customer PII is retained.
_STATIONS = {
    "franconville": ("Franconville (DEMO)", ("DEMO-CONNECTOR-1", "DEMO-CONNECTOR-2")),
    "ready town": ("Ready Town (DEMO)", ("DEMO-CONNECTOR-3", "DEMO-CONNECTOR-4")),
    "down town": ("Down Town (DEMO)", ("DEMO-CONNECTOR-5", "DEMO-CONNECTOR-6")),
    "stale town": ("Stale Town (DEMO)", ("DEMO-CONNECTOR-7",)),
    "unknown town": ("Unknown Town (DEMO)", ("DEMO-CONNECTOR-8",)),
    "riverside north": ("Riverside North (DEMO)", ("DEMO-CONNECTOR-9",)),
    "riverside south": ("Riverside South (DEMO)", ("DEMO-CONNECTOR-10",)),
}

# Priority order matters: specific problems override broad words like "charging" or "payment".
_PATTERNS = {
    "refund_request": (
        "refund", "reimbursement", "money back", "remboursement", "rembourser",
    ),
    "charging_not_starting": (
        "cant start", "can t start", "cannot start", "can not start", "will not start", "wont start", "won t start", "doesnt start", "doesn t start",
        "not starting", "charging failed", "charge failed", "failed charging",
        "not charging", "charging wont", "charging won t", "charging isnt", "charging isn t", "unable to charge",
        "charger isnt working", "charger isn t working", "charger is not working",
        "charger doesnt work", "charger doesn t work",
        "charging isnt working", "charging isn t working",
        "unable to start", "charger not working", "station not working",
        "charge ne demarre pas", "recharge ne demarre pas", "ne demarre pas",
        "impossible de charger", "recharge impossible", "borne ne fonctionne pas",
        "je narrive pas a charger", "probleme de recharge",
    ),
    "alternative_connector": (
        "which connector", "another connector", "other connector", "available connector",
        "connector working", "connector is working", "alternative connector",
        "which plug", "station status", "station working", "station available",
        "charger status", "connector available", "which charge point",
        "quel connecteur", "quelle prise", "autre connecteur", "prise disponible",
        "borne fonctionne", "statut de la station", "station disponible",
    ),
    "report_charger_issue": (
        "report an issue", "report a problem", "report a charger", "report broken",
        "report fault", "report charger", "broken charger", "raise a ticket",
        "signaler un probleme", "signaler une panne", "signaler la borne",
        "declarer une panne", "borne en panne", "panne de borne",
    ),
    "start_charging": (
        "how to start charging", "how do i start", "how can i start",
        "start a charge", "start charging", "begin charging", "start a session",
        "commencer une recharge", "demarrer une recharge", "lancer une recharge",
        "comment charger", "comment demarrer", "commencer a charger",
    ),
    "payment_preauthorisation": (
        "pre authorisation", "pre authorization", "preauthorisation", "preauthorization",
        "bank hold", "payment", "pay by card", "card charged", "deposit", "bank card",
        "paiement", "preautorisation", "pre autorisation", "empreinte bancaire",
        "carte bancaire", "caution bancaire", "debite", "prelevement",
    ),
    "app_login": (
        "log in", "login", "sign in", "password", "account access",
        "verification code", "login code", "app not working", "app access",
        "connecter", "connexion application", "mot de passe", "code de verification",
        "application ne marche pas", "acces au compte",
    ),
    "pricing_subscription": (
        "price", "pricing", "cost", "tariff", "subscription", "membership", "fee",
        "prix", "tarif", "tarifs", "abonnement", "combien coute", "cout de recharge",
    ),
}

_HUMAN = (
    "can i speak to customer support",
    "human support", "human agent", "real person", "talk to someone", "speak to someone",
    "speak with someone", "talk with someone", "speak with a person",
    "speak with an agent", "talk with an agent",
    "parler avec un conseiller", "parler avec quelqu un",
    "speak to an agent", "talk to an agent", "transfer me", "need an agent",
    "customer support agent", "contact support", "contact human support",
    "parler a un agent", "parler a un conseiller", "parler a quelqu un",
    "conseiller humain", "contacter un conseiller", "assistance humaine",
    "transferer a un agent", "service client humain", "je veux un conseiller",
)
_DANGER = (
    "fire", "smoke", "sparks", "electrical shock", "burning smell", "injured",
    "emergency", "dangerous", "incendie", "fumee", "etincelles", "electrocution",
    "odeur de brule", "blesse", "urgence", "danger immediat",
)
_AFFIRMATIVE = frozenset({"yes", "yes please", "oui", "oui svp", "d accord", "ok please"})

# Categorize only known, non-identifying symptoms and confirmed customer-reported checks.
_SYMPTOM_TERMS = (
    ("payment_rejected", ("card declined", "payment rejected", "paiement refuse", "carte refusee")),
    ("sign_in_failure", ("cant sign in", "can t sign in", "cannot login", "forgot password", "mot de passe oublie")),
    ("verification_code_issue", ("verification code", "code de verification", "code non recu")),
    ("displayed_error", ("error code", "error on screen", "code erreur", "message d erreur")),
    ("charging_interrupted", ("stopped unexpectedly", "stopped mid session", "recharge interrompue", "s est arrete")),
    ("charging_did_not_start", ("wont start", "won t start", "cannot start", "can t start", "ne demarre pas", "charge failed")),
)
_CHECK_TERMS = (
    ("tried_another_connector", ("tried another connector", "tried another plug", "essaye un autre connecteur", "essaye une autre prise")),
    ("reopened_app", ("reopened the app", "restarted the app", "relance l application", "redemarre l application")),
)

_MESSAGES = {
    "station_needed": (
        "Vous êtes à quelle station de démonstration ?",
        "Which demo station are you at?",
    ),
    "charging_not_starting": (
        "Je peux examiner les observations fictives et préparer une synthèse pour un conseiller. Aucun dépannage réel n'est effectué. Voulez-vous une synthèse ?",
        "I can check the fictional station observations and prepare a Care handover preview. No real troubleshooting is performed. Would you like a summary?",
    ),
    "charging_connector_needed": (
        "Vous savez quel connecteur vous utilisez, le un ou le deux ?",
        "Do you know which connector you are using, one or two?",
    ),
    "charging_checks": (
        "Vous avez vu un message d'erreur sur la borne ?",
        "Did the charger show an error message?",
    ),
    "report_symptom": (
        "Que s'est-il passé : échec de démarrage, interruption ou message d'erreur ? Ne communiquez aucune donnée personnelle.",
        "What happened: failed start, unexpected stop or an error on the display? Please don't share personal details.",
    ),
    "app_login_symptom": (
        "Impossible de vous connecter ou code de vérification non reçu ? Ne communiquez jamais de mot de passe.",
        "Are you unable to sign in or missing a verification code? Never share a password.",
    ),
    "alternative_connector": (
        "Je vérifie les connecteurs de la démo.",
        "I will check the demo connector statuses.",
    ),
    "start_charging": (
        "Il me manque une procédure VOLTPOINT confirmée pour démarrer la recharge. Je peux recueillir la station fictive et préparer un relais humain.",
        "This demo has no verified VOLTPOINT charging-start procedure. I can collect a mock station and prepare a human handover.",
    ),
    "payment_preauthorisation": (
        "Une préautorisation et un paiement final sont distincts, mais je ne peux confirmer ni votre transaction ni son délai. Voulez-vous une synthèse pour l'équipe Care ?",
        "A bank hold is different from a completed payment, but I cannot verify your transaction or timing. Would you like a Care handover preview?",
    ),
    "app_login": (
        "Je ne peux pas accéder aux comptes ni réinitialiser les mots de passe. Je peux préparer une synthèse fictive pour le support.",
        "I cannot access accounts or reset passwords. I can prepare a fictional support handover summary.",
    ),
    "pricing_subscription": (
        "Aucun tarif ni abonnement VOLTPOINT en vigueur n'est vérifié dans cette démo. Consultez les informations officielles ou demandez le support.",
        "This demo has no verified current VOLTPOINT prices or subscription terms. Use an official source or ask for human support.",
    ),
    "refund_request": (
        "Je ne peux ni vérifier ni approuver un remboursement. Je peux préparer une synthèse fictive pour examen humain, sans données bancaires.",
        "I cannot verify or approve a refund. I can prepare a fictional human-review summary without collecting payment details.",
    ),
    "report_charger_issue": (
        "Je peux identifier la station fictive et préparer un signalement local. Aucun ticket ni intervention réelle n'est créé.",
        "I can identify the fictional station and prepare a local issue summary. No real ticket or intervention will be created.",
    ),
    "human_support": (
        "Je peux préparer un résumé local pour un conseiller. Aucun appel n'est transféré et aucun dossier réel n'est créé.",
        "I can prepare a local handover summary. No call is transferred and no real case is created.",
    ),
    "urgent": (
        "En cas de danger immédiat, éloignez-vous du matériel et contactez les secours locaux. Cette démo ne déclenche aucune intervention ou transfert.",
        "If there is immediate danger, stay clear of the equipment and contact local emergency services. This demo does not trigger a response or transfer.",
    ),
    "unrouted": (
        "Je peux simuler neuf catégories d'assistance : démarrer une charge, paiement, application, tarifs, remboursement, panne, connecteur, signalement et relais humain.",
        "I can demonstrate nine support topics: starting a charge, payment, app login, pricing, refunds, failed charging, connectors, issue reporting and human handover.",
    ),
    "handover": (
        "J'ai préparé un résumé local de démonstration. Rien n'a été envoyé.",
        "I prepared a local demo summary. Nothing was sent to support.",
    ),
}


def normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold())
    ascii_text = "".join(char for char in folded if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text))


def _contains(text: str, phrase: str) -> bool:
    return f" {phrase} " in f" {text} "


def detect_topic(text: str) -> str | None:
    """Route only explicit patterns; no guess based on generic 'help' or 'station'."""
    clean = normalize(text)
    for topic, phrases in _PATTERNS.items():
        if any(_contains(clean, phrase) for phrase in phrases):
            return topic
    if any(_contains(clean, phrase) for phrase in _HUMAN):
        return "human_support"
    return None


def _station_in(text: str) -> str | None:
    from voltpoint_voice_agent.backend import demo_stations_enabled
    if not demo_stations_enabled():         # live agent: the fixtures never answer a caller
        return None
    clean = normalize(text)
    names = [record[0] for key, record in _STATIONS.items() if _contains(clean, key)]
    return names[0] if len(names) == 1 else None


def _connector_in(text: str, station: str | None) -> str | None:
    if not station:
        return None
    # Speech recognition usually returns "connector two" rather than DEMO-CONNECTOR-2.
    clean = normalize(text)
    match = re.search(
        r"\b(?:demo )?(?:connector|connecteur|connecto|connected|prise)(?: number| numero)? "
        r"(10|[1-9]|one|two|three|four|five|six|seven|eight|nine|ten|un|une|deux|trois|quatre|cinq|sept|huit|neuf|dix)\b",
        clean,
    )
    if match is None:
        return None
    words = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4,
        "cinq": 5, "sept": 7, "huit": 8, "neuf": 9, "dix": 10,
    }
    token = match.group(1)
    connector = f"DEMO-CONNECTOR-{words[token] if token in words else int(token)}"
    allowed = next((codes for name, codes in _STATIONS.values() if name == station), ())
    return connector if connector in allowed else None


# V1.5.7: subjects that are not the open troubleshooting step. A generic question about the
# case ("What should I do now?", "Which station is it about?") is NOT off-topic.
_OTHER_SERVICE = (
    "price", "prices", "pricing", "cost", "costs", "tariff", "tariffs", "rate", "rates",
    "how much", "kw", "kilowatt", "kilowatts", "power", "powerful", "fastest", "fast charger",
    "other station", "another station", "other stations", "nearby", "nearest", "closest",
    "how far", "opening hours", "open at night", "toilet", "toilets", "metro", "bus", "train",
    "prix", "tarif", "tarifs", "combien", "puissance", "plus rapide", "autre station",
    "autres stations", "a proximite", "horaires", "ccs", "chademo", "type 2", "plug type",
)
_STILL_ANSWERING = (
    "don t know", "not sure", "no idea", "je ne sais pas", "je sais pas", "aucune idee",
    # Problem reports stay in the case even when they mention power ("the charger has no power").
    "no power", "not working", "isn t working", "doesn t work", "won t", "broken", "fault",
    "faulted", "error", "stopped", "ne marche pas", "ne fonctionne pas", "en panne",
)


def _off_topic_question(text: str, key: str) -> bool:
    """A question about another subject, not an answer to the open support step.

    Short answers ("Two.", "I don't know which one", "Yes") keep the case going.
    """
    if any(_contains(key, phrase) for phrase in _STILL_ANSWERING):
        return False
    return (any(_contains(key, phrase) for phrase in _OTHER_SERVICE)
            or re.search(r"\b\d{1,3} ?kw\b", key) is not None)


@dataclass
class SupportState:
    topic: str | None = None
    station: str | None = None
    connector: str | None = None
    requested_human: bool = False
    urgent: bool = False
    handover_offered: bool = False
    station_assessment: str | None = None
    station_data_fresh: bool | None = None
    observed_connector_states: tuple[tuple[str, str], ...] = ()
    reported_symptom: str | None = None
    checks_reported: tuple[str, ...] = ()
    attempted_connectors: tuple[str, ...] = ()


class SyntheticSupportJourney:
    """Short-lived, local-only multi-turn support flow with no raw utterance retention."""

    def __init__(self, language: Language = "en") -> None:
        if language not in ("fr", "en"):
            raise ValueError("Only French and English are supported")
        self.language = language
        self.state = SupportState()

    def _say(self, key: str) -> str:
        fr, en = _MESSAGES[key]
        return fr if self.language == "fr" else en

    def observe(self, text: str, *, language: Language | None = None) -> dict[str, object]:
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            raise ValueError("User turn must contain 1 to 2000 characters")
        if language is not None:
            if language not in ("fr", "en"):
                raise ValueError("Only French and English are supported")
            self.language = language
        key = normalize(text)
        detected = detect_topic(text)
        unsafe = any(_contains(key, phrase) for phrase in _DANGER)
        human_requested = any(_contains(key, phrase) for phrase in _HUMAN)
        affirmative = key in _AFFIRMATIVE and self.state.handover_offered

        # Preserve the same charging case when the caller resumes after handover.
        related = {"charging_not_starting", "alternative_connector", "report_charger_issue"}
        if self.state.requested_human and not human_requested and not unsafe:
            if self.state.topic in related and detected in related:
                self.state.requested_human = False
                self.state.handover_offered = False
            else:
                self.state = SupportState()
                affirmative = False

        # V1.5.7: a price question in the middle of a charging case is a side question, not a new
        # case. Switching topic here wiped the station, connector and observed connector states.
        if detected == "pricing_subscription" and self.state.topic in related \
                and not any(_contains(key, word) for word in ("subscription", "membership", "abonnement")):
            detected = None

        connector_followup = (
            self.state.topic == "charging_not_starting" and detected == "alternative_connector"
        )
        if detected and detected != "human_support" and detected != self.state.topic and not connector_followup:
            if self.state.topic in related and detected in related:
                self.state.topic = detected
            else:
                self.state = SupportState(topic=detected)
        elif detected == "human_support" and self.state.topic is None:
            self.state.topic = "human_support"

        if unsafe:
            self.state.urgent = True
            self.state.requested_human = True
            if self.state.topic is None:
                self.state.topic = "human_support"
        if human_requested or affirmative:
            self.state.requested_human = True
            if self.state.topic is None:
                self.state.topic = "human_support"

        # Extract categorical evidence only. Raw text must never reach the case summary.
        case_detail = False   # V1.5.7: did this turn add anything to the open case?
        for code, terms in _SYMPTOM_TERMS:
            if any(_contains(key, term) for term in terms):
                self.state.reported_symptom = code
                case_detail = True
                break
        for code, terms in _CHECK_TERMS:
            if any(_contains(key, term) for term in terms):
                case_detail = True
                if code not in self.state.checks_reported:
                    self.state.checks_reported = (*self.state.checks_reported, code)

        found_station = _station_in(text)
        if found_station and found_station != self.state.station:
            self.state.station = found_station
            self.state.connector = None
            self.state.attempted_connectors = ()
            self.state.station_assessment = None
            self.state.station_data_fresh = None
            self.state.observed_connector_states = ()
        found_connector = _connector_in(text, self.state.station)
        if found_connector is None and self.state.station:
            # V1.5.6: "connect too", "factor two", or a bare "Two." after the connector question.
            from .voice_live_demo_v156 import connector_number_in
            number = connector_number_in(
                text, awaiting=self.state.connector is None and self.state.topic in related)
            allowed = next((codes for name, codes in _STATIONS.values() if name == self.state.station), ())
            if number is not None and f"DEMO-CONNECTOR-{number}" in allowed:
                found_connector = f"DEMO-CONNECTOR-{number}"

        # Distinguish an attempted alternative from the original connector.
        explicitly_tried = bool(
            found_connector
            and re.search(
                r"\b(?:i|we)\s+(?:(?:have|ve|already|just|also)\s+)*(?:tried|tested)\b"
                r"|\b(?:j\s+ai|nous\s+avons)\s+(?:deja\s+)?(?:essaye|teste)\b",
                key,
            )
        )

        if explicitly_tried:
            if found_connector not in self.state.attempted_connectors:
                self.state.attempted_connectors = (
                    *self.state.attempted_connectors, found_connector
                )
            if (
                self.state.connector is not None
                and found_connector != self.state.connector
                and "tried_another_connector" not in self.state.checks_reported
            ):
                self.state.checks_reported = (
                    *self.state.checks_reported, "tried_another_connector"
                )

        # A negated attempt is neither a completed check nor a
        # selection of a different active connector.
        negated_attempt = bool(
            found_connector and re.search(
                r"\b(?:i|we)\s+(?:(?:have|had|did)\s+)?(?:not|never)\s+(?:tried|tested|try|test)\b"
                r"|\b(?:i|we)\s+(?:haven|didn)\s+t\s+(?:tried|tested|try|test)\b"
                r"|\b(?:je\s+n\s+ai|j\s+ai|nous\s+n\s+avons)\s+(?:pas\s+(?:encore\s+)?|jamais\s+)(?:essaye|teste)\b",
                key,
            )
        )
        if found_connector:
            # A question about connector two does not establish the customer's
            # plug choice. A short label answer or a first-person statement does.
            is_question = "?" in text or any(_contains(key, term) for term in (
                "which connector", "quel connecteur", "should i", "can i use",
                "is connector", "est ce que", "quelle prise",
            ))
            self_identified = any(_contains(key, term) for term in (
                "i m using", "i am using", "im using", "i use", "we are using",
                "i m on", "i am on", "i m at", "i am at", "plugged into",
                "j utilise", "je suis sur", "je suis au", "je suis branche",
                "je me branche", "sur le connecteur",
            ))
            if not (explicitly_tried or negated_attempt) and (not is_question or self_identified):
                self.state.connector = found_connector

        if not self.state.topic:
            return self._event("unrouted", self._say("unrouted"))
        # V1.5.7 (4 Dec 2026 call): a different question in the middle of a troubleshooting
        # case ("which station has a 220 kW charger?") replayed "needs_connector" every turn.
        # Keep the case (station, connector, checks) in memory, but don't push its next step.
        if (detected is None and self.state.topic in related and not self.state.urgent
                and not self.state.requested_human and not affirmative
                and found_station in (None, self.state.station) and found_connector is None
                and not case_detail
                and _off_topic_question(text, key)):
            return self._event("off_topic", "")
        if self.state.urgent:
            return self._event("urgent_escalation", self._say("urgent"), handover=True)
        if self.state.requested_human:
            return self._event("handover_prepared", self._say("handover"), handover=True)
        if self.state.topic in ("charging_not_starting", "alternative_connector", "report_charger_issue") and not self.state.station:
            return self._event("needs_station", self._say("station_needed"))
        if self.state.topic == "start_charging" and not self.state.station:
            # The user can continue with a mock station, but no procedure is invented.
            return self._event("scenario_guidance", self._say("start_charging"))
        # Prefer verified synthetic connector evidence to repetitive questions.
        if (
            self.state.topic in ("charging_not_starting", "alternative_connector")
            and self.state.station_data_fresh is True
            and self.state.connector is not None
        ):
            states = dict(self.state.observed_connector_states)
            current_status = states.get(self.state.connector)
            options = [
                code for code, status in states.items()
                if code != self.state.connector and status == "Available"
                and code not in self.state.attempted_connectors
            ]
            if current_status in ("Faulted", "Unavailable", "Disconnected") and len(options) == 1:
                words = {
                    "en": {"1": "one", "2": "two", "3": "three", "4": "four"},
                    "fr": {"1": "un", "2": "deux", "3": "trois", "4": "quatre"},
                }[self.language]
                current = self.state.connector.rsplit("-", 1)[-1]
                alternate = options[0].rsplit("-", 1)[-1]
                if current in words and alternate in words:
                    # 14 Dec 2026: say what the station data says (a Faulted connector was
                    # called "unavailable" in the room calls).
                    state_word = {
                        "en": {"Faulted": "out of order", "Unavailable": "unavailable",
                               "Disconnected": "offline"},
                        "fr": {"Faulted": "hors service", "Unavailable": "indisponible",
                               "Disconnected": "hors ligne"},
                    }[self.language][current_status]
                    if self.language == "fr":
                        message = (
                            f"Le connecteur {words[current]} est {state_word}. "
                            f"Le connecteur {words[alternate]} semble disponible. "
                            "Vous pouvez essayer celui-là."
                        )
                    else:
                        message = (
                            f"Connector {words[current]} is {state_word}. "
                            f"Connector {words[alternate]} looks available. "
                            "You can try that one."
                        )
                    self.state.handover_offered = True
                    return self._event("scenario_guidance", message)

        if self.state.topic == "charging_not_starting" and not connector_followup:
            if self.state.connector is None:
                return self._event("needs_connector", self._say("charging_connector_needed"))

            states = dict(self.state.observed_connector_states)
            selected_status = states.get(self.state.connector)
            alternative_available = any(
                code != self.state.connector and status == "Available"
                and code not in self.state.attempted_connectors
                for code, status in states.items()
            )

            if (
                self.state.station_data_fresh is True
                and selected_status in {"Faulted", "Unavailable", "Disconnected"}
                and alternative_available
            ):
                self.state.handover_offered = True
                return self._event("scenario_guidance", self._say("alternative_connector"))

            if not self.state.checks_reported and self.state.reported_symptom != "displayed_error":
                return self._event("needs_issue_detail", self._say("charging_checks"))
        if self.state.topic == "report_charger_issue" and self.state.reported_symptom is None:
            return self._event("needs_issue_detail", self._say("report_symptom"))
        if self.state.topic == "app_login" and self.state.reported_symptom is None:
            return self._event("needs_issue_detail", self._say("app_login_symptom"))
        self.state.handover_offered = True
        guidance_topic = "alternative_connector" if connector_followup else self.state.topic
        return self._event("scenario_guidance", self._say(guidance_topic))

    def note_station_observation(self, evidence: dict[str, object]) -> bool:
        """Accept only a fresh, synthetic, matching station result from trusted dispatch."""
        station = self.state.station
        if not station or not isinstance(evidence, dict):
            return False
        if (evidence.get("is_synthetic") is not True or evidence.get("outcome") != "found"
                or evidence.get("station_name") != station):
            return False
        fresh = evidence.get("data_fresh") is True
        statuses = {"Available", "Charging", "Faulted", "Unavailable", "Disconnected", "Unknown"}
        approved_connectors = next((set(codes) for name, codes in _STATIONS.values() if name == station), set())
        connectors = evidence.get("connectors")
        if not isinstance(connectors, list) or not connectors:
            return False
        checked = []
        for row in connectors:
            if not isinstance(row, dict) or row.get("connector_id") not in approved_connectors or row.get("status") not in statuses:
                return False
            checked.append((row["connector_id"], row["status"]))
        if len(checked) != len(approved_connectors) or {name for name, _ in checked} != approved_connectors:
            return False
        if not fresh:
            self.state.station_data_fresh = False
            self.state.station_assessment = "insufficient_data"
            self.state.observed_connector_states = ()
            return True
        assessment = evidence.get("assessment")
        if assessment not in {"observed_operational", "observed_partially_operational", "observed_unavailable", "insufficient_data"}:
            return False
        self.state.station_data_fresh = True
        self.state.station_assessment = assessment
        self.state.observed_connector_states = tuple(sorted(checked)) if assessment != "insufficient_data" else ()
        return True

    def handover_preview(self) -> dict[str, object]:
        """No identity, contact details, payment data, creation or network transfer."""
        state = self.state
        missing: list[str] = []
        if state.topic in ("charging_not_starting", "alternative_connector", "report_charger_issue"):
            if state.station is None:
                missing.append("synthetic_station_name")
            elif state.station_data_fresh is not True:
                missing.append("fresh_synthetic_station_observation")
            if state.connector is None:
                missing.append("connector_label_if_known")
        if state.reported_symptom is None and state.topic in ("report_charger_issue", "app_login"):
            missing.append("specific_symptom")
        # Personal details are deliberately excluded, not silently requested.
        return {
            "kind": "local_mock_handover_only",
            "created_remotely": False,
            "transferred_to_human": False,
            "personal_details_collected": False,
            "topic": state.topic,
            "station": state.station,
            "connector": state.connector,
            "reported_symptom": state.reported_symptom,
            "customer_reported_checks": list(state.checks_reported),
            "customer_reported_attempted_connectors": list(state.attempted_connectors),
            "missing_information": missing,
            "urgency": "urgent_safety" if state.urgent else "routine",
            "escalation_reason": "urgent_safety" if state.urgent else "human_requested" if state.requested_human else "preview_only",
            "station_data_fresh": state.station_data_fresh,
            "station_assessment": state.station_assessment,
            "synthetic_connectors": [
                {"connector_id": name, "observed_state": status}
                for name, status in state.observed_connector_states
            ],
            "next_step": "human_review_required",
            "is_synthetic": True,
        }

    def _event(self, outcome: str, message: str, *, handover: bool = False) -> dict[str, object]:
        # Never echo raw caller speech or private identifiers through this API.
        event: dict[str, object] = {
            "outcome": outcome,
            "topic": self.state.topic,
            "reply_language": self.language,
            "synthetic": True,
            "message": message,
            "station": self.state.station,
            "station_lookup_recommended": (
                self.state.station is not None and self.state.topic in (
                    "charging_not_starting", "alternative_connector", "report_charger_issue"
                )
                and not self.state.urgent and not handover
                and self.state.station_data_fresh is None
            ),
            "human_escalation_available": True,
            "no_real_action": True,
        }
        if handover:
            event["handover_preview"] = self.handover_preview()
        return event
