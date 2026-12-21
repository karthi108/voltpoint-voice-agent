"""Invented demo FAQs about this console, not VOLTPOINT customer procedures."""
from voltpoint_voice_agent.knowledge_models import KnowledgeEntry, KnowledgeText


def demo_knowledge() -> tuple[KnowledgeEntry, ...]:
    return (
        KnowledgeEntry(
            "DEMO-KB-HELP",
            "synthetic://demo-knowledge/help",
            KnowledgeText(
                "Où trouver l'aide du démonstrateur ?",
                "Dans ce démonstrateur, tapez /help pour afficher les commandes disponibles.",
            ),
            KnowledgeText(
                "Where is the demo help?",
                "In this demonstration, type /help to see the available commands.",
            ),
            ("aide", "help", "menu", "commandes", "commands", "assistance"),
        ),
        KnowledgeEntry(
            "DEMO-KB-SOURCES",
            "synthetic://demo-knowledge/sources",
            KnowledgeText(
                "D'où viennent les informations de démonstration ?",
                "Ces réponses proviennent de fiches fictives intégrées au prototype. "
                "Elles ne sont pas des procédures VOLTPOINT validées.",
            ),
            KnowledgeText(
                "Where does the demo information come from?",
                "These answers come from invented records bundled with the prototype. "
                "They are not validated VOLTPOINT procedures.",
            ),
            ("source", "sources", "provenance", "donnees", "information", "informations", "records"),
        ),
        KnowledgeEntry(
            "DEMO-KB-STATIONS",
            "synthetic://demo-knowledge/stations",
            KnowledgeText(
                "Comment consulter une station fictive ?",
                "Tapez /station suivi du nom, par exemple /station Franconville. "
                "L'état retourné est synthétique.",
            ),
            KnowledgeText(
                "How do I check a demo station?",
                "Type /station followed by a name, for example /station Franconville. "
                "The returned status is synthetic.",
            ),
            ("station", "stations", "statut", "status", "connecteur", "connector", "check", "consulter"),
        ),
        KnowledgeEntry(
            "DEMO-KB-LANGUAGE",
            "synthetic://demo-knowledge/language",
            KnowledgeText(
                "Comment changer de langue ?",
                "Utilisez /lang fr ou /lang en. Le choix s'applique aux réponses du démonstrateur.",
            ),
            KnowledgeText(
                "How do I switch language?",
                "Use /lang fr or /lang en. Your choice applies to the demonstration's replies.",
            ),
            ("langue", "langues", "language", "languages", "changer", "change", "switch",
             "francais", "french", "anglais", "english"),
        ),
    )
