"""
Schema Registry — définition du schéma interne standard.
Toutes les transactions passent par FeatureAdapter avant d'arriver ici.
Ce module valide et documente les champs attendus par les modèles.
"""

from dataclasses import dataclass, field
from typing import Any

# ── Définition des champs du schéma interne ───────────────────────────────────

@dataclass
class FieldSpec:
    name: str
    dtype: str             # "float", "str", "bool", "int"
    default: Any
    required: bool
    description: str
    example: Any = None


INTERNAL_SCHEMA: list[FieldSpec] = [
    # Champs obligatoires (required=True)
    FieldSpec("amount",       "float", 0.0,       True,  "Montant en unité locale",          example=25000.0),
    FieldSpec("sender_id",    "str",   "UNKNOWN",  True,  "Identifiant compte émetteur",      example="ACC_001"),
    FieldSpec("receiver_id",  "str",   "UNKNOWN",  True,  "Identifiant compte récepteur",     example="ACC_882"),
    FieldSpec("timestamp",    "float", 0.0,        True,  "Epoch seconds UTC",                example=1714950000.0),
    FieldSpec("tx_type",      "str",   "PAYMENT",  True,  "Type de transaction",              example="PAYMENT"),

    # Champs importants (required=False mais très utiles)
    FieldSpec("currency",     "str",   "TND",      False, "Code devise ISO-4217",             example="TND"),
    FieldSpec("country",      "str",   "TN",       False, "Code pays ISO-3166-2 expéditeur",  example="TN"),
    FieldSpec("device_id",    "str",   None,       False, "Identifiant appareil/terminal",    example="DEV_99"),
    FieldSpec("email",        "str",   None,       False, "Domaine email client",             example="gmail.com"),
    FieldSpec("ip_country",   "str",   None,       False, "Pays d'origine connexion IP",      example="TN"),
    FieldSpec("channel",      "str",   None,       False, "Canal d'accès (web/mobile/pos)",   example="web"),
    FieldSpec("payment_type", "str",   None,       False, "Instrument de paiement",           example="Wire"),
    FieldSpec("merchant_category", "str", None,   False, "Catégorie marchand (MCC)",          example="W"),

    # Champs booléens dérivés
    FieldSpec("is_deposit",   "bool",  False,      False, "True si opération de dépôt",       example=False),

    # Champs identité (affichage UI, non modèle)
    FieldSpec("client_name",  "str",   "—",        False, "Nom client (affichage seul)",      example="Karim Ben Ali"),
    FieldSpec("merchant",     "str",   "—",        False, "Nom bénéficiaire (affichage seul)", example="Banque XYZ"),
    FieldSpec("location",     "str",   "—",        False, "Localisation géographique",        example="Tunis"),
]

# Index rapide par nom de champ
SCHEMA_BY_NAME: dict[str, FieldSpec] = {f.name: f for f in INTERNAL_SCHEMA}

# Champs utilisés directement par les modèles ML (GNN 11-dim + LGBM/XGB features derivées)
MODEL_INPUT_FIELDS = [
    "amount", "sender_id", "receiver_id", "timestamp",
    "currency", "country", "device_id", "payment_type",
    "merchant_category", "channel", "is_deposit", "tx_type",
]

# Champs nécessaires pour le scoring GNN (graphe réseau)
GNN_REQUIRED_FIELDS = [
    "sender_id", "receiver_id", "amount", "timestamp",
]

# Champs nécessaires pour les règles AML (minimum viable)
AML_REQUIRED_FIELDS = [
    "amount", "sender_id", "receiver_id",
]


def validate(tx: dict, strict: bool = False) -> tuple[bool, list[str]]:
    """
    Valide un dict transaction contre le schéma interne.

    Args:
        tx:     transaction normalisée par FeatureAdapter
        strict: si True, lève une erreur si un champ required est manquant

    Returns:
        (is_valid, list_of_warnings)
    """
    warnings: list[str] = []

    for spec in INTERNAL_SCHEMA:
        value = tx.get(spec.name)
        if value is None or value == spec.default:
            if spec.required:
                msg = f"Champ requis manquant ou par défaut: '{spec.name}'"
                if strict:
                    raise ValueError(msg)
                warnings.append(msg)
            continue

        # Vérification de type légère
        if spec.dtype == "float":
            try:
                float(value)
            except (TypeError, ValueError):
                warnings.append(f"'{spec.name}' attendu float, reçu {type(value).__name__}")
        elif spec.dtype == "bool":
            if not isinstance(value, bool):
                warnings.append(f"'{spec.name}' attendu bool")

    return len(warnings) == 0, warnings


def describe() -> str:
    """Retourne une description lisible du schéma pour la documentation."""
    lines = ["Schéma interne standard (FeatureAdapter output)\n", "-" * 60]
    for spec in INTERNAL_SCHEMA:
        req = "✓" if spec.required else " "
        lines.append(
            f"[{req}] {spec.name:<20} {spec.dtype:<6}  default={str(spec.default):<10}  {spec.description}"
        )
    lines.append("-" * 60)
    lines.append(f"Total: {len(INTERNAL_SCHEMA)} champs | {sum(1 for f in INTERNAL_SCHEMA if f.required)} requis")
    return "\n".join(lines)


def gnn_viable(tx: dict) -> bool:
    """Retourne True si les champs minimum GNN sont présents et non-défaut."""
    return all(
        tx.get(f) not in (None, "UNKNOWN", 0, 0.0)
        for f in GNN_REQUIRED_FIELDS
    )


def aml_viable(tx: dict) -> bool:
    """Retourne True si les champs minimum AML sont présents."""
    return all(tx.get(f) not in (None, 0, 0.0) for f in AML_REQUIRED_FIELDS)
