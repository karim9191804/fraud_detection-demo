"""
Model Router — sélection dynamique du pipeline de scoring selon la complétude des données.

Tier FULL    → GNN + LGBM + XGB + AML rules (pipeline complet)
Tier MEDIUM  → LGBM + XGB + AML rules (pas assez de données graphe pour GNN)
Tier MINIMAL → AML rules seules (données insuffisantes pour les modèles ML)

Usage:
    router = get_router(ensemble, aml_detector)
    result = router.route(tx)
"""

import logging
from typing import Any, Protocol

from src.production.feature_adapter import get_adapter
from src.production.schema_registry import gnn_viable, aml_viable, validate
from src.production.country_rules_registry import get_rules, get_bct_note

logger = logging.getLogger(__name__)


# ── Protocoles pour injection de dépendance ──────────────────────────────────

class EnsembleProtocol(Protocol):
    def predict(self, tx: dict) -> dict: ...


class AMLProtocol(Protocol):
    def predict(self, tx: dict) -> dict: ...


# ── Résultat standardisé ─────────────────────────────────────────────────────

def _make_result(
    tx_id: str,
    fraud_prob: float,
    decision: str,
    action: str,
    tier: str,
    details: dict,
) -> dict:
    return {
        "transaction_id": tx_id,
        "fraud_prob":     round(fraud_prob, 4),
        "fraud_probability": round(fraud_prob, 4),
        "decision":       decision,
        "action":         action,
        "routing_tier":   tier,
        **details,
    }


# ── Router ───────────────────────────────────────────────────────────────────

class ModelRouter:
    """
    Accepte n'importe quel schéma transactionnel et route vers le bon pipeline.
    Normalisation via FeatureAdapter → validation → routing → scoring.
    """

    def __init__(self, ensemble: EnsembleProtocol, aml_detector: AMLProtocol):
        self._ensemble = ensemble
        self._aml      = aml_detector
        self._adapter  = get_adapter()

    def route(self, raw_tx: dict) -> dict:
        """
        Point d'entrée unique pour toute transaction, quel que soit son origine.

        1. Normalise via FeatureAdapter (alias resolution + defaults)
        2. Valide le schéma interne
        3. Enrichit avec les règles pays
        4. Route vers le pipeline approprié selon le tier de complétude
        5. Ajoute la note réglementaire dans le résultat
        """
        # ── Étape 1 : normalisation ───────────────────────────────────────
        tx = self._adapter.adapt(raw_tx)

        # ── Étape 2 : validation ──────────────────────────────────────────
        is_valid, warnings = validate(tx)
        if warnings:
            logger.debug("Schema warnings for %s: %s", tx.get("transaction_id"), warnings)

        # ── Étape 3 : enrichissement réglementaire ─────────────────────────
        country = str(tx.get("country", "TN")).upper()
        currency = str(tx.get("currency", "TND")).upper()
        amount   = float(tx.get("amount", 0))
        rules    = get_rules(country)

        tx["country_rules"] = rules.country_code
        tx["regulator"]     = rules.regulator
        tx["bct_note"]      = get_bct_note(amount, country, currency)
        tx["report_types"]  = rules.report_types

        # ── Étape 4 : routing ─────────────────────────────────────────────
        tier = self._adapter.completeness_tier(tx)

        if tier == "FULL" and gnn_viable(tx):
            result = self._route_full(tx)
        elif tier in ("FULL", "MEDIUM") and aml_viable(tx):
            result = self._route_medium(tx)
        else:
            result = self._route_minimal(tx)

        # ── Étape 5 : note réglementaire dans le résultat ─────────────────
        result["bct_note"]      = tx["bct_note"]
        result["regulator"]     = tx["regulator"]
        result["data_completeness"] = tx.get("data_completeness", 1.0)

        logger.info(
            "Router[%s] tx=%s amt=%.0f %s → %s (score=%.3f)",
            result["routing_tier"],
            tx.get("transaction_id", "?"),
            amount, currency,
            result["action"],
            result["fraud_prob"],
        )

        return result

    # ── Pipelines ─────────────────────────────────────────────────────────────

    def _route_full(self, tx: dict) -> dict:
        """Pipeline complet : GNN + LGBM + XGB + AML rules."""
        try:
            result = self._ensemble.predict(tx)
            result["routing_tier"] = "FULL"
            return result
        except Exception as exc:
            logger.warning("FULL pipeline failed (%s), falling back to MEDIUM", exc)
            return self._route_medium(tx)

    def _route_medium(self, tx: dict) -> dict:
        """
        Pipeline moyen : LGBM + XGB + AML rules (GNN désactivé).
        Utilisé quand les features graphe sont insuffisantes.
        """
        tx_copy = dict(tx)
        tx_copy["_skip_gnn"] = True
        try:
            result = self._ensemble.predict(tx_copy)
            result["routing_tier"] = "MEDIUM"
            result["gnn_prob"] = 0.0
            return result
        except Exception as exc:
            logger.warning("MEDIUM pipeline failed (%s), falling back to MINIMAL", exc)
            return self._route_minimal(tx)

    def _route_minimal(self, tx: dict) -> dict:
        """
        Pipeline minimal : règles AML seules.
        Utilisé quand les données sont trop incomplètes pour les modèles ML.
        """
        try:
            aml_result = self._aml.predict(tx)
        except Exception:
            aml_result = {}

        aml_score = float(aml_result.get("aml_score", aml_result.get("score", 0.0)))
        amount    = float(tx.get("amount", 0))

        # Règle conservative : montant élevé → score minimal 0.3
        if amount >= 50_000:
            aml_score = max(aml_score, 0.30)

        fraud_prob = aml_score
        threshold  = 0.60
        decision   = "FRAUD" if fraud_prob >= threshold else "LEGIT"
        action     = "BLOCK" if fraud_prob >= threshold else (
            "COMPLIANCE_REVIEW" if fraud_prob >= 0.40 else "ALLOW"
        )

        return _make_result(
            tx_id=str(tx.get("transaction_id", "?")),
            fraud_prob=fraud_prob,
            decision=decision,
            action=action,
            tier="MINIMAL",
            details={
                "aml_score":   round(aml_score, 4),
                "fusion_prob": 0.0,
                "gnn_prob":    0.0,
                "lgbm_prob":   0.0,
                "xgb_prob":    0.0,
                "aml_pattern": aml_result.get("aml_pattern", "UNKNOWN"),
                "aml_reasons": aml_result.get("aml_reasons", [
                    "Scoring ML indisponible — données insuffisantes",
                    f"AML rules seules appliquées (tier MINIMAL)",
                ]),
                "confidence":  {"score": 0.40, "level": "LOW", "agreement": 0.0},
            },
        )


# ── Singleton ─────────────────────────────────────────────────────────────────
_router_instance: ModelRouter | None = None


def get_router(ensemble: Any = None, aml_detector: Any = None) -> ModelRouter:
    """
    Retourne le router singleton.
    Si ensemble/aml_detector ne sont pas fournis au premier appel,
    les importe depuis les singletons de production.
    """
    global _router_instance
    if _router_instance is None:
        if ensemble is None or aml_detector is None:
            from src.production.ensemble_pipeline import EnsemblePipeline
            from src.production.aml_detector import get_aml_detector
            ensemble     = ensemble     or EnsemblePipeline()
            aml_detector = aml_detector or get_aml_detector()
        _router_instance = ModelRouter(ensemble, aml_detector)
    return _router_instance
