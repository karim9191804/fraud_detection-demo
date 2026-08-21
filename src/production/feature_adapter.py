"""
Feature Adapter — couche universelle de normalisation des transactions.
Mappe n'importe quel schéma transactionnel (Tunisie, France, USA, etc.)
vers le schéma interne standard avant de passer aux modèles ML/GNN/AML.
"""

import hashlib
import logging
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

# ── Alias mapping : schéma source → champ standard interne ───────────────────
# Ordre de priorité : le premier alias trouvé dans la transaction gagne.
FIELD_ALIASES: dict[str, list[str]] = {
    "amount": [
        "amount", "TransactionAmt", "montant", "MontantOperation",
        "txn_amount", "transaction_amount", "Montant", "amt", "value",
        "tx_amount", "Amount",
    ],
    "currency": [
        "currency", "devise", "Currency", "Devise", "currency_code",
        "CurrencyCode",
    ],
    "sender_id": [
        "account_from", "Account_From", "from_account", "sender",
        "client_id", "account_number", "account_id", "card1",
        "source_account", "debiteur", "payer_id", "ClientID",
    ],
    "receiver_id": [
        "account_to", "Account_To", "to_account", "beneficiary",
        "receiver", "merchant", "addr1", "destination_account",
        "creditor", "payee_id", "BeneficiaryID",
    ],
    "timestamp": [
        "timestamp", "transaction_date", "TransactionDT", "tx_date",
        "date", "Date", "datetime", "created_at", "tx_timestamp",
        "EventTimestamp",
    ],
    "country": [
        "country", "country_code", "location", "pays", "addr1",
        "Pays", "CountryCode", "origin_country", "sender_country",
    ],
    "device_id": [
        "device_id", "device", "terminal_id", "DeviceType",
        "device_type", "terminal", "pos_id", "channel_device",
    ],
    "email": [
        "email", "P_emaildomain", "email_domain", "client_email",
        "sender_email", "Email",
    ],
    "ip_country": [
        "ip_country", "ip_region", "R_emaildomain", "ip_location",
        "remote_country",
    ],
    "merchant_category": [
        "merchant_category", "ProductCD", "category", "merchant_type",
        "mcc", "MCC", "BusinessType", "sector",
    ],
    "channel": [
        "channel", "DeviceType", "card4", "payment_channel",
        "access_channel", "Canal",
    ],
    "payment_type": [
        "payment_type", "PaymentMethod", "moyen_paiement",
        "instrument", "card6",
    ],
    "is_deposit": ["is_deposit", "is_debit", "direction"],
    "tx_type": [
        "tx_type", "transaction_type", "type", "Type",
        "TransactionType", "operation_type",
    ],
    "client_name": [
        "client_name", "name", "full_name", "nom_client",
        "ClientName", "holder_name",
    ],
    "merchant": [
        "merchant", "merchant_name", "beneficiary_name",
        "MerchantName", "receiver_name",
    ],
}

# ── Valeurs par défaut du schéma interne ─────────────────────────────────────
SCHEMA_DEFAULTS: dict[str, Any] = {
    "amount":            0.0,
    "currency":          "TND",
    "sender_id":         "UNKNOWN",
    "receiver_id":       "UNKNOWN",
    "timestamp":         0.0,
    "country":           "TN",
    "device_id":         None,
    "email":             None,
    "ip_country":        None,
    "merchant_category": None,
    "channel":           None,
    "payment_type":      None,
    "is_deposit":        False,
    "tx_type":           "PAYMENT",
    "client_name":       "—",
    "merchant":          "—",
}

# ── Détection de devise → code pays probable ──────────────────────────────────
CURRENCY_TO_COUNTRY: dict[str, str] = {
    "TND": "TN", "EUR": "FR", "USD": "US", "GBP": "GB",
    "CHF": "CH", "MAD": "MA", "DZD": "DZ", "SAR": "SA",
    "AED": "AE", "JPY": "JP", "CNY": "CN", "CAD": "CA",
    "AUD": "AU", "INR": "IN",
}


class FeatureAdapter:
    """
    Adapte n'importe quel dict de transaction vers le schéma standard interne.

    Usage:
        adapter = FeatureAdapter()
        standard_tx = adapter.adapt(raw_transaction_dict)
    """

    def __init__(self):
        self._alias_index: dict[str, str] = {}
        for standard_field, aliases in FIELD_ALIASES.items():
            for alias in aliases:
                self._alias_index[alias.lower()] = standard_field

    # ── Public API ────────────────────────────────────────────────────────────

    def adapt(self, raw_tx: dict) -> dict:
        """
        Normalise raw_tx vers le schéma standard.
        Préserve tous les champs originaux sous leur clé d'origine
        et ajoute les champs standard résolus + flags de données manquantes.
        """
        standard: dict = dict(raw_tx)

        resolved_fields: set[str] = set()

        for raw_key, raw_value in raw_tx.items():
            canonical = self._alias_index.get(raw_key.lower())
            if canonical and canonical not in resolved_fields:
                if standard.get(canonical) is None or canonical == raw_key:
                    standard[canonical] = raw_value
                resolved_fields.add(canonical)

        # Appliquer les valeurs par défaut pour les champs manquants
        missing_flags: dict[str, int] = {}
        for field, default in SCHEMA_DEFAULTS.items():
            if standard.get(field) is None:
                standard[field] = default
                missing_flags[f"missing_{field}"] = 1
            else:
                missing_flags[f"missing_{field}"] = 0

        standard.update(missing_flags)

        # Dériver le pays depuis la devise si absent
        if missing_flags.get("missing_country") and not missing_flags.get("missing_currency"):
            standard["country"] = CURRENCY_TO_COUNTRY.get(
                str(standard.get("currency", "")).upper(), "UNKNOWN"
            )
            standard["missing_country"] = 0

        # Normaliser le timestamp en float (secondes epoch)
        standard["timestamp"] = _normalize_timestamp(standard.get("timestamp", 0))

        # Calculer un identifiant stable si absent
        if not raw_tx.get("transaction_id") and not raw_tx.get("tx_id"):
            standard.setdefault("transaction_id", _derive_tx_id(standard))

        # Score de complétude des données (0.0–1.0)
        standard["data_completeness"] = self._completeness_score(missing_flags)

        logger.debug(
            "FeatureAdapter: completeness=%.2f, missing=%s",
            standard["data_completeness"],
            [k for k, v in missing_flags.items() if v == 1],
        )

        return standard

    def completeness_tier(self, tx: dict) -> str:
        """
        Retourne le tier de complétude pour le model_router.

          FULL    — ≥ 0.80 : toutes les features clés disponibles
          MEDIUM  — ≥ 0.50 : features principales présentes, secondaires manquantes
          MINIMAL — < 0.50 : données insuffisantes, AML rules seulement
        """
        score = float(tx.get("data_completeness", self._completeness_score(
            {f"missing_{f}": int(tx.get(f) is None) for f in SCHEMA_DEFAULTS}
        )))
        if score >= 0.80:
            return "FULL"
        elif score >= 0.50:
            return "MEDIUM"
        return "MINIMAL"

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _completeness_score(missing_flags: dict[str, int]) -> float:
        """Fraction de champs clés non manquants (pondérés par importance)."""
        # Poids : champs critiques pour ML/GNN ont plus d'importance
        weights = {
            "missing_amount":    3.0,
            "missing_sender_id": 2.0,
            "missing_receiver_id": 2.0,
            "missing_timestamp": 2.0,
            "missing_tx_type":   1.5,
            "missing_currency":  1.0,
            "missing_country":   1.0,
            "missing_device_id": 0.5,
            "missing_email":     0.5,
            "missing_channel":   0.5,
            "missing_payment_type": 0.5,
        }
        total_w = sum(weights.values())
        missing_w = sum(
            w for key, w in weights.items()
            if missing_flags.get(key, 0) == 1
        )
        return round(1.0 - missing_w / total_w, 4)


# ── Utilitaires ───────────────────────────────────────────────────────────────

def _normalize_timestamp(ts: Any) -> float:
    """Convertit timestamp sous n'importe quel format en float (epoch seconds)."""
    if isinstance(ts, (int, float)):
        return float(ts)
    if isinstance(ts, str) and ts:
        for fmt in (
            "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
            "%d/%m/%Y %H:%M:%S", "%Y-%m-%d",
        ):
            try:
                return datetime.strptime(ts, fmt).timestamp()
            except ValueError:
                continue
        try:
            return float(ts)
        except (ValueError, TypeError):
            pass
    if hasattr(ts, "timestamp"):
        return float(ts.timestamp())
    return 0.0


def _derive_tx_id(tx: dict) -> str:
    """Génère un identifiant déterministe depuis les champs clés."""
    key = f"{tx.get('sender_id')}|{tx.get('receiver_id')}|{tx.get('amount')}|{tx.get('timestamp')}"
    return "TX_" + hashlib.md5(key.encode()).hexdigest()[:12].upper()


# ── Singleton ─────────────────────────────────────────────────────────────────
_adapter_instance: FeatureAdapter | None = None


def get_adapter() -> FeatureAdapter:
    global _adapter_instance
    if _adapter_instance is None:
        _adapter_instance = FeatureAdapter()
    return _adapter_instance
