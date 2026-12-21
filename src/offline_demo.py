"""Offline FR/EN retrieval/status console. No model, accounts, network or disk index."""
import argparse
from datetime import timezone
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from voltpoint_voice_agent.adapters.mock_knowledge import demo_knowledge
from voltpoint_voice_agent.adapters.mock_station import demo_stations
from voltpoint_voice_agent.knowledge_models import KnowledgeEntry, Language, require_language
from voltpoint_voice_agent.models import ConnectorState
from voltpoint_voice_agent.services.knowledge import KnowledgeService
from voltpoint_voice_agent.services.station_status import StationStatusService


class OfflineDemo:
    """Explicit commands plus fixed, authored FAQ answers; no generative conversation."""

    def __init__(
        self, knowledge: KnowledgeService, stations: StationStatusService, language: Language = "fr"
    ) -> None:
        self.knowledge = knowledge
        self.stations = stations
        self.language = require_language(language)
        self.stopped = False
        self.charging_method: str | None = None
        self._pending_query: str | None = None

    def _text(self, fr: str, en: str) -> str:
        return fr if self.language == "fr" else en

    def _label(self, body: str, *, synthetic: bool | None = None) -> str:
        synthetic = self.knowledge.is_synthetic if synthetic is None else synthetic
        header = self._text(
            "[DÉMO HORS LIGNE — données synthétiques]",
            "[OFFLINE DEMO — synthetic data]",
        ) if synthetic else self._text(
            "[PROTOTYPE HORS LIGNE — FAQ relues par l'utilisateur]",
            "[OFFLINE PROTOTYPE — user-validated FAQs]",
        )
        return header + "\n" + body

    def _station_label(self, body: str) -> str:
        return self._label(body, synthetic=True)

    def help(self) -> str:
        if not self.knowledge.is_synthetic:
            return self._label(self._text(
                "4 FAQ relues par l'utilisateur ; réponses fixes, sans IA générative.\n"
                "Essayez : prix | empreinte bancaire | démarrer | CGV\n"
                "/method app|other|unknown : préciser la méthode de recharge\n"
                "Les sujets application/conditions demandent la méthode avant de répondre.\n"
                "/lang fr|en : langue ; /help : commandes ; /quit : quitter\n"
                "/station <nom> : état SYNTHÉTIQUE, par exemple /station Franconville\n"
                "Usage interne ; aucune connexion aux sources ou bornes réelles.",
                "4 user-validated FAQs; fixed answers, without generative AI.\n"
                "Try: price | bank hold | start charging | terms\n"
                "/method app|other|unknown: specify the charging method\n"
                "App/terms topics ask for the method before answering.\n"
                "/lang fr|en: language; /help: commands; /quit: exit\n"
                "/station <name>: SYNTHETIC status, for example /station Franconville\n"
                "Internal use; no connection to source systems or real chargers.",
            ))
        return self._label(self._text(
            "Recherche par mots-clés dans 4 FAQ fictives ; réponses fixes, sans IA générative.\n"
            "Essayez : aide | sources | langue | station\n"
            "/lang fr|en : choisir la langue\n"
            "/station <nom> : état fictif, par exemple /station Franconville\n"
            "/help ou /aide : commandes ; /quit ou /quitter : quitter\n"
            "Aucune connexion ni action sur une borne réelle.",
            "Keyword search across 4 invented FAQs; fixed answers, without generative AI.\n"
            "Try: help | sources | language | station\n"
            "/lang fr|en: choose the language\n"
            "/station <name>: mock status, for example /station Franconville\n"
            "/help or /aide: commands; /quit or /quitter: exit\n"
            "No connection or action on a real charger.",
        ))

    def respond(self, text: str) -> str:
        if self.stopped:
            return self._label(self._text("Session terminée.", "Session ended."))
        if not isinstance(text, str) or not text.strip() or len(text) > 500:
            return self._label(self._text(
                "Saisissez quelques mots-clés ou /help (500 caractères maximum).",
                "Enter a few keywords or /help (500 characters maximum).",
            ))
        query = text.strip()
        if query.startswith("/"):
            command, *rest = query.split(maxsplit=1)
            argument = rest[0].strip() if rest else ""
            command = command.casefold()
            if command in ("/help", "/aide") and not argument:
                return self.help()
            if command in ("/quit", "/quitter") and not argument:
                self.stopped = True
                return self._label(self._text("Session terminée.", "Session ended."))
            if command == "/lang":
                language = argument.casefold()
                if language not in ("fr", "en"):
                    return self._label(self._text(
                        "Choisissez /lang fr ou /lang en.", "Choose /lang fr or /lang en.",
                    ))
                self.language = require_language(language)
                return self._label(self._text("Langue : français.", "Language: English."))
            if command == "/method" and not self.knowledge.is_synthetic:
                methods = {"app": "voltpoint_app", "other": "other", "unknown": None}
                selected = argument.casefold()
                if selected not in methods:
                    return self._label(self._text(
                        "Choisissez /method app, /method other ou /method unknown.",
                        "Choose /method app, /method other or /method unknown.",
                    ))
                self.charging_method = methods[selected]
                pending, self._pending_query = self._pending_query, None
                if pending is not None:
                    return self.respond(pending)
                return self._label(self._text(
                    "Méthode : " + {"app": "application VOLTPOINT", "other": "autre parcours", "unknown": "non précisée"}[selected] + ".",
                    "Method: " + {"app": "VOLTPOINT app", "other": "another charging flow", "unknown": "unspecified"}[selected] + ".",
                ))
            if command == "/station":
                if not argument or len(argument) > 120:
                    return self._label(self._text(
                        "Précisez /station <nom> (120 caractères maximum).",
                        "Use /station <name> (120 characters maximum).",
                    ))
                return self._station(argument)
            return self._label(self._text(
                "Commande inconnue. Consultez /help.", "Unknown command. See /help.",
            ))

        self._pending_query = None
        result = self.knowledge.search(query, self.language)
        if result.outcome == "found":
            entry = result.entries[0]
            if entry.required_method and self.charging_method != entry.required_method:
                if self.charging_method is None:
                    self._pending_query = query
                    return self._label(self._text(
                        "Cette fiche concerne le parcours application VOLTPOINT. "
                        "Quelle méthode utilisez-vous ? /method app, /method other ou /method unknown.",
                        "This record concerns the VOLTPOINT app flow. "
                        "Which method are you using? /method app, /method other or /method unknown.",
                    ))
                return self._label(self._text(
                    "La fiche application VOLTPOINT ne couvre pas cet autre parcours. "
                    "Vérifiez les instructions du parcours utilisé ou contactez le support.",
                    "The VOLTPOINT app record does not cover this other flow. "
                    "Check that flow's instructions or contact support.",
                ))
            return self._knowledge_answer(entry)
        if result.outcome == "ambiguous":
            prompt = self._text(
                "Plusieurs fiches correspondent. Précisez votre recherche :",
                "Several records match. Please make the search more specific:",
            )
            options = "\n".join(
                "- " + entry.localized(self.language).question + " [" + entry.entry_id + "]"
                for entry in result.entries
            )
            return self._label(prompt + "\n" + options)
        if not self.knowledge.is_synthetic:
            return self._label(self._text(
                "Aucune réponse confirmée dans les quatre FAQ validées. "
                "Essayez prix, empreinte bancaire, démarrer ou CGV ; /help affiche les commandes.",
                "No confirmed answer in the four validated FAQs. "
                "Try price, bank hold, start charging or terms; /help lists the commands.",
            ))
        return self._label(self._text(
            "Aucune réponse confirmée dans les FAQ fictives. Essayez aide, sources, langue ou station.",
            "No confirmed answer in the invented FAQs. Try help, sources, language or station.",
        ))

    def _knowledge_answer(self, entry: KnowledgeEntry) -> str:
        localized = entry.localized(self.language)
        body = localized.question + "\n" + localized.answer
        reference = entry.reference(self.language)
        if reference is None:
            body += "\nSource : " + entry.entry_id + " | " + entry.source_uri
        else:
            body += "\nSource : " + entry.entry_id + " | " + reference.url
            body += "\n" + self._text("Source modifiée le ", "Source edited ")
            body += reference.last_edited
            body += self._text(" ; relecture utilisateur le ", "; user validation ")
            body += str(entry.validated_on)
            body += "\n" + self._text(
                "Référence interne ; actualité non revérifiée auprès du propriétaire.",
                "Internal reference; currentness not rechecked with the source owner.",
            )
        return self._label(body, synthetic=entry.is_synthetic)

    def _station(self, name: str) -> str:
        result = self.stations.lookup(name)
        if result.is_synthetic is not True:
            return self._station_label(self._text(
                "Données non synthétiques refusées dans cette démo.",
                "Non-synthetic data is refused in this demo.",
            ))
        source = "\nSource : " + result.data_source
        if result.lookup_result != "found":
            message = self._text(
                "Plusieurs stations fictives correspondent. Précisez /station <nom>."
                if result.lookup_result == "ambiguous" else
                "Station absente des données fictives. Aucun état confirmé.",
                "Several mock stations match. Specify /station <name>."
                if result.lookup_result == "ambiguous" else
                "Station missing from the mock data. No confirmed status.",
            )
            options = "\n".join("- " + item for item in result.options)
            return self._station_label(message + ("\n" + options if options else "") + source)
        assessments = {
            "observed_operational": (
                "Connecteurs observés en service ; certains peuvent être occupés.",
                "Connectors observed working; some may be occupied.",
            ),
            "observed_partially_operational": (
                "Fonctionnement partiel observé.", "Partially working in this observation.",
            ),
            "observed_unavailable": (
                "Aucun connecteur observé en service.", "No connector observed working.",
            ),
            "insufficient_data": (
                "Disponibilité actuelle non confirmée : données anciennes, absentes ou inconnues.",
                "Current availability unconfirmed: stale, missing or unknown data.",
            ),
        }
        assessment = assessments.get(result.assessment, assessments["insufficient_data"])
        lines = [
            f"{result.station_name} | {result.station_id}",
            self._text(*assessment),
            self._text("Observations récentes : ", "Fresh observations: ")
            + self._text("oui" if result.data_fresh else "non", "yes" if result.data_fresh else "no"),
        ]
        states_fr = {
            ConnectorState.AVAILABLE: "Disponible",
            ConnectorState.CHARGING: "En charge",
            ConnectorState.FAULTED: "En défaut",
            ConnectorState.UNAVAILABLE: "Indisponible",
            ConnectorState.DISCONNECTED: "Déconnecté",
            ConnectorState.UNKNOWN: "Inconnu",
        }
        for connector in result.connectors:
            state = self._text(states_fr[connector.state], connector.state.value)
            observed = connector.observed_at
            stamp = (
                observed.astimezone(timezone.utc).isoformat()
                if observed.tzinfo is not None and observed.utcoffset() is not None else
                self._text("horodatage sans fuseau non confirmé", "unconfirmed timestamp without timezone")
            )
            lines.append(
                f"- {connector.connector_id} : {state} | "
                + self._text("observation : ", "observed: ") + stamp
            )
        lines.append(self._text(
            "Ces observations fictives ne garantissent pas la réussite d'une recharge.",
            "These mock observations do not guarantee a successful charge.",
        ))
        return self._station_label("\n".join(lines) + source)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bounded offline FR/EN FAQ retrieval and synthetic station status")
    parser.add_argument("--knowledge", choices=("demo", "care"), default="demo")
    parser.add_argument("--lang", choices=("fr", "en"), default="fr")
    parser.add_argument("--question", help="One query/command, then exit; otherwise use interactive mode")
    args = parser.parse_args(argv)
    if args.knowledge == "care":
        from voltpoint_voice_agent.adapters.care_knowledge import validated_care_knowledge
        entries = validated_care_knowledge()
    else:
        entries = demo_knowledge()
    with KnowledgeService(entries, allow_care=args.knowledge == "care") as knowledge:
        demo = OfflineDemo(knowledge, StationStatusService(demo_stations()), args.lang)
        if args.question is not None:
            print(demo.respond(args.question))
            return 0
        print(demo.help())
        while not demo.stopped:
            try:
                query = input("> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            print(demo.respond(query))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
