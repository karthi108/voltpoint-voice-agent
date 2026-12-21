"""A09 exact four-entry selection: user-validated wording, internal offline prototype only.

Copied from docs/project/KNOWLEDGE_SELECTION.md under explicit A09 approval.
Source edits are historical metadata; no source page is fetched at runtime.
"""
from voltpoint_voice_agent.knowledge_models import KnowledgeEntry, KnowledgeReference, KnowledgeText

_VALIDATED_ON = "2026-10-29"


def validated_care_knowledge() -> tuple[KnowledgeEntry, ...]:
    """Immutable approved snapshot; changing this content requires a new approval."""
    return (
        KnowledgeEntry(
            entry_id="KB-001",
            source_uri="local://care-knowledge/KB-001",
            fr=KnowledgeText(
                "Comment démarrer une recharge avec l’application VOLTPOINT ?",
                "Dans l’application VOLTPOINT, scannez le QR code du point de charge souhaité, "
                "puis suivez les instructions affichées.",
            ),
            en=KnowledgeText(
                "How do I start charging with the VOLTPOINT app?",
                "In the VOLTPOINT app, scan the QR code for your chosen charging point, "
                "then follow the instructions shown.",
            ),
            keywords=("démarrer", "start", "application", "app", "qr", "code"),
            is_synthetic=False, review_state="user_validated", validated_on=_VALIDATED_ON,
            required_method="voltpoint_app",
            fr_reference=KnowledgeReference(
                "https://kb.voltpoint.example/p/d9758decec617ee1a204f1c41d82ccc5?pvs=204", "2025-03-13",
            ),
            en_reference=KnowledgeReference(
                "https://kb.voltpoint.example/p/3d1b499ab09daa46147732a484ed25e5?pvs=204", "2025-03-13",
            ),
        ),
        KnowledgeEntry(
            entry_id="KB-002",
            source_uri="local://care-knowledge/KB-002",
            fr=KnowledgeText(
                "Où trouver le prix de ma recharge ?",
                "Consultez le tarif affiché dans le parcours de recharge avant de démarrer. "
                "Si vous utilisez un autre opérateur de mobilité, vérifiez sa propre grille tarifaire.",
            ),
            en=KnowledgeText(
                "Where can I find the price of my charging session?",
                "Check the price shown in the charging flow before you start. "
                "If you use another mobility provider, check that provider’s own tariff.",
            ),
            keywords=("prix", "tarif", "tarification", "price", "pricing", "cost", "coût"),
            is_synthetic=False, review_state="user_validated", validated_on=_VALIDATED_ON,
            fr_reference=KnowledgeReference(
                "https://kb.voltpoint.example/p/cf71ecbfc80315b9acd03253bc396cbb?pvs=204", "2025-03-13",
            ),
            en_reference=KnowledgeReference(
                "https://kb.voltpoint.example/p/632db79174a9a4b6b0db1bf7cbeb6565?pvs=204", "2025-03-13",
            ),
        ),
        KnowledgeEntry(
            entry_id="KB-003",
            source_uri="local://care-knowledge/KB-003",
            fr=KnowledgeText(
                "Qu’est-ce qu’une empreinte bancaire ?",
                "Une empreinte bancaire réserve temporairement une somme avant la recharge. "
                "Elle est distincte du paiement définitif de la session.",
            ),
            en=KnowledgeText(
                "What is a bank authorization hold?",
                "A bank authorization hold temporarily reserves an amount before charging. "
                "It is separate from the final payment for the session.",
            ),
            keywords=("empreinte", "bancaire", "préautorisation", "preauthorization", "authorization", "hold", "bank"),
            is_synthetic=False, review_state="user_validated", validated_on=_VALIDATED_ON,
            fr_reference=KnowledgeReference(
                "https://kb.voltpoint.example/p/f874e82021fb46c1fd9d1ba9d79399b5?pvs=204", "2025-07-28",
            ),
            en_reference=KnowledgeReference(
                "https://kb.voltpoint.example/p/dfe61b5ee3610dc41dcc6387d86d8b61?pvs=204", "2025-07-28",
            ),
        ),
        KnowledgeEntry(
            entry_id="KB-004",
            source_uri="local://care-knowledge/KB-004",
            fr=KnowledgeText(
                "Où trouver les CGV et les CGU ?",
                "Vous pouvez consulter les conditions après avoir scanné le QR code du point de charge "
                "et avant de démarrer la recharge.",
            ),
            en=KnowledgeText(
                "Where can I find the terms and conditions?",
                "The terms and conditions are available after you scan the charging point’s QR code "
                "and before you start charging.",
            ),
            keywords=("conditions", "cgv", "cgu", "terms", "qr", "code"),
            is_synthetic=False, review_state="user_validated", validated_on=_VALIDATED_ON,
            required_method="voltpoint_app",
            fr_reference=KnowledgeReference(
                "https://kb.voltpoint.example/p/cf71ecbfc80315b9acd03253bc396cbb?pvs=204", "2025-03-13",
            ),
            en_reference=KnowledgeReference(
                "https://kb.voltpoint.example/p/632db79174a9a4b6b0db1bf7cbeb6565?pvs=204", "2025-03-13",
            ),
        ),
    )
