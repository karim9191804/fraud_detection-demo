"""
Explainability Layer — Sprint 7

Combine des contributions SHAP (quand disponibles), des raisons de règles
AML/BCT/réseau déjà calculées et du contexte de décision déjà calculé en une
explication technique unique, traçable et auditable.

STRICTEMENT READ-ONLY vis-à-vis du scoring : ce module ne recalcule et
n'influence jamais `fraud_prob_final`, `decision`, ni `action`. Il reçoit ces
valeurs déjà calculées par `KafkaFraudProcessor._infer()`/`_process()` et
`DecisionEngine.process_decision()`, et se contente de les mettre en forme
avec le contexte disponible.

Limites documentées (honnêteté scientifique — voir SPRINT_7_REPORT.md §9) :
  - SHAP (TreeExplainer) explique LightGBM et XGBoost — pas HybridGAT (GNN,
    réseau de neurones, non compatible TreeExplainer).
  - SHAP explique les contributions individuelles de chaque modèle à son
    propre score, pas le mécanisme de fusion (pondération / meta-learner)
    qui combine ensuite ces scores en `fraud_prob`.
  - Les règles AML/BCT/réseau sont expliquées par leurs propres signaux
    (booléens, raisons textuelles déjà produites par `AMLDetector` et par
    `KafkaFraudProcessor._process()`), jamais par des valeurs SHAP.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def _build_ml_explanation(shap_explainer, ml_feature_df, ml_scores: dict) -> dict:
    result = {
        "method": "SHAP (TreeExplainer)",
        "available": False,
        "reason": None,
        "models_explained": [],
        "top_features": [],
        "not_explained": {
            "gnn": (
                "HybridGAT est un réseau de neurones — non supporté par "
                "shap.TreeExplainer. Score GNN rapporté tel quel dans "
                "ml_scores, sans attribution de feature."
            ),
        },
        "limitation": (
            "SHAP explique les contributions de LGBM et XGBoost à leur "
            "propre score respectif, pas le mécanisme de fusion "
            "(pondération / meta-learner) qui produit fraud_prob."
        ),
    }

    if shap_explainer is None:
        result["reason"] = "SHAPExplainer non initialisé (bundle v8 absent ou init échouée)"
        return result
    if ml_feature_df is None:
        result["reason"] = "Vecteur de features indisponible pour cette transaction"
        return result

    try:
        expl = shap_explainer.explain(ml_feature_df)
    except Exception as e:
        logger.warning("[EXPLAINABILITY] SHAP explain() a échoué (non bloquant) : %s", e)
        result["reason"] = f"SHAP explain() a levé une exception : {e}"
        return result

    if not expl.get("available"):
        result["reason"] = expl.get("reason", "SHAP indisponible")
        return result

    result["available"] = True
    if expl.get("lgbm_top") and not expl.get("lgbm_error"):
        result["models_explained"].append("lgbm")
    if expl.get("xgb_top") and not expl.get("xgb_error"):
        result["models_explained"].append("xgb")
    result["top_features"] = [
        {
            "feature": f["feature"],
            "contribution": f["shap_mean"],
            "direction": f["direction"],
        }
        for f in expl.get("combined_top", [])
    ]
    result["lgbm_error"] = expl.get("lgbm_error")
    result["xgb_error"] = expl.get("xgb_error")
    return result


def _build_rule_explanation(tx: dict, aml_details: Optional[dict]) -> dict:
    # Sprint 26 — Partie D. `aml_details.reasons` (AMLDetector.predict())
    # est toujours inclus ici, MÊME quand `is_laundering=False` : dans ce
    # cas, `KafkaFraudProcessor._process()` n'injecte PAS
    # `aml_result['score']`/`aml_result['expert_boost']` dans
    # `tx['aml_score']`/`tx['expert_boost']` (voir kafka_streaming.py,
    # bloc `if aml_result['is_laundering']:`), donc ces raisons
    # n'influencent NUMÉRIQUEMENT ni `unified_graph_score` ni
    # `fraud_prob_final` — elles restent un SIGNAL DÉTECTÉ
    # (`detected_signal`), pas nécessairement une CAUSE de la décision
    # (`decision_contributor`). Preuve complète (3 cas contrôlés) :
    # SPRINT_26_REPORT.md §Partie D. Ce booléen est purement additif —
    # ne modifie ni la liste `reasons` (rétrocompatible avec les
    # consommateurs existants : dashboard, tests) ni aucune formule de
    # scoring.
    aml_reasons = list((aml_details or {}).get("reasons", []) or [])
    aml_is_decision_contributor = bool((aml_details or {}).get("is_laundering", False))

    reasons = list(aml_reasons)

    if tx.get("aml_flag"):
        reasons.append(
            "BCT zone grise — montant > 8000 (art.34), suspect sans fraude directe"
        )
    if tx.get("extreme_rule_triggered"):
        reasons.append(
            "Règle plancher paiement extrême (montant ≥15000 + géo impossible + "
            "vélocité + pays à risque)"
        )
    if tx.get("expert_payment_rule_triggered"):
        reasons.append("Merchant paiement très suspect (crypto/offshore/casino)")

    result = {"triggered": bool(reasons), "reasons": reasons}
    if aml_reasons:
        result["aml_signal_status"] = (
            "decision_contributor" if aml_is_decision_contributor else "detected_signal"
        )
        if not aml_is_decision_contributor:
            result["aml_signal_note"] = (
                "Les raisons AML listées ci-dessus ont été détectées par "
                "AMLDetector mais n'ont PAS été injectées numériquement dans "
                "le score final pour cette transaction (is_laundering=False "
                "côté AMLDetector) — elles documentent un signal observé, "
                "pas nécessairement une cause de la décision affichée."
            )
    return result


def _build_network_explanation(tx: dict) -> dict:
    reasons = []

    if tx.get("cycle_detected"):
        reasons.append(f"Cycle de blanchiment détecté (path={tx.get('cycle_path', '')})")
    if tx.get("laundering_source_detected"):
        reasons.append("Compte source à fan-out élevé (≥3 destinataires distincts)")
    if tx.get("graph_hard_rule_triggered"):
        reasons.append("Règle réseau dure : score graphe AML élevé + ≥2 triplet hits")
    if tx.get("network_hard_rule_triggered"):
        reasons.append("Règle réseau dure : ≥3 hub sources + ≥6 arêtes du graphe")
    if tx.get("historical_target_rule"):
        reasons.append("Compte destinataire connu du réseau de fraude historique")
    if tx.get("historical_source_rule"):
        reasons.append("Compte source connu du réseau de fraude historique")

    return {"triggered": bool(reasons), "reasons": reasons}


def _build_summary(ml_explanation: dict, rule_explanation: dict,
                    network_explanation: dict, decision_context: dict) -> str:
    parts = []
    if ml_explanation.get("available") and ml_explanation.get("top_features"):
        top = ml_explanation["top_features"][0]
        parts.append(f"ML top feature: {top['feature']} ({top['contribution']:+.3f})")
    if rule_explanation.get("triggered"):
        parts.append(f"{len(rule_explanation['reasons'])} AML/BCT rule(s) triggered")
    if network_explanation.get("triggered"):
        parts.append(f"{len(network_explanation['reasons'])} network rule(s) triggered")
    if not parts:
        parts.append("Decision based on ML fusion score only — no rule/SHAP signal available")
    return " | ".join(parts) + f" → {decision_context.get('decision')}/{decision_context.get('action')}"


def build_explanation(
    tx: dict,
    decision_result: dict,
    ml_scores: dict,
    aml_details: Optional[dict] = None,
    shap_explainer=None,
    ml_feature_df=None,
) -> dict:
    """
    Construit une explication globale, read-only, à partir de résultats déjà
    calculés. N'appelle jamais un modèle en mode scoring (`.predict`/
    `.predict_proba`) — seulement `shap_explainer.explain()`, un calcul
    d'attribution qui ne modifie ni le modèle ni la décision.
    """
    ml_explanation = _build_ml_explanation(shap_explainer, ml_feature_df, ml_scores)
    rule_explanation = _build_rule_explanation(tx, aml_details)
    network_explanation = _build_network_explanation(tx)
    decision_context = {
        "fraud_prob": decision_result.get("final_score"),
        "decision": decision_result.get("decision"),
        "action": decision_result.get("action"),
        "review_required": decision_result.get("review_required"),
    }

    return {
        "ml_explanation": ml_explanation,
        "rule_explanation": rule_explanation,
        "network_explanation": network_explanation,
        "decision_context": decision_context,
        "summary": _build_summary(
            ml_explanation, rule_explanation, network_explanation, decision_context
        ),
    }
