"""
SHAPExplainer — Explicabilité locale pour LGBM + XGBoost
Produit les top features qui ont poussé le score vers FRAUD ou LEGIT.
Compatible IEEE article (Section 4 : Explainability).
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_shap_available = False
try:
    import shap
    _shap_available = True
except Exception:
    logger.warning("shap non disponible (numpy/matplotlib incompatibilité). Explanations désactivées.")


class SHAPExplainer:
    """
    Calcule les SHAP values (TreeExplainer) pour LGBM et XGBoost.
    Renvoie les top-k features avec contribution signée.

    Usage:
        explainer = SHAPExplainer(lgbm_model, xgb_model, feature_names)
        explanation = explainer.explain(X_df)
    """

    def __init__(self, lgbm_model, xgb_model, feature_names: list,
                 top_k: int = 10):
        self.feature_names = feature_names
        self.top_k = top_k
        self._lgbm_exp = None
        self._xgb_exp  = None

        if not _shap_available:
            return

        try:
            self._lgbm_exp = shap.TreeExplainer(lgbm_model)
            logger.info("SHAP TreeExplainer LGBM initialisé")
        except Exception as e:
            logger.warning("SHAP LGBM init : %s", e)

        try:
            self._xgb_exp = shap.TreeExplainer(xgb_model)
            logger.info("SHAP TreeExplainer XGB initialisé")
        except Exception as e:
            logger.warning("SHAP XGB init : %s", e)

    def _top_features(self, shap_values: np.ndarray, feature_names: list,
                      top_k: int) -> list:
        """Retourne les top_k features triées par |SHAP| décroissant."""
        if shap_values.ndim == 2:
            vals = shap_values[0]
        else:
            vals = shap_values

        idx = np.argsort(np.abs(vals))[::-1][:top_k]
        result = []
        for i in idx:
            name = feature_names[i] if i < len(feature_names) else f"f{i}"
            contribution = float(vals[i])
            result.append({
                "feature":      name,
                "shap_value":   round(contribution, 5),
                "direction":    "FRAUD" if contribution > 0 else "LEGIT",
                "importance":   round(abs(contribution), 5),
            })
        return result

    def explain(self, X: pd.DataFrame) -> dict:
        """
        Calcule les SHAP values pour une transaction (1 ligne).
        Retourne:
            {
              "lgbm_top": [...],
              "xgb_top":  [...],
              "combined_top": [...],
              "text_summary": "...",
              "available": True/False
            }
        """
        if not _shap_available or (self._lgbm_exp is None and self._xgb_exp is None):
            return {"available": False, "reason": "shap non disponible"}

        result = {"available": True, "lgbm_top": [], "xgb_top": [], "combined_top": []}

        # ── LGBM SHAP ───────────────────────────────────────────
        if self._lgbm_exp is not None:
            try:
                sv = self._lgbm_exp.shap_values(X)
                # LGBM peut retourner [neg_class, pos_class] pour binaire
                if isinstance(sv, list) and len(sv) == 2:
                    sv = sv[1]
                result["lgbm_top"] = self._top_features(sv, self.feature_names, self.top_k)
                result["lgbm_expected_value"] = float(
                    self._lgbm_exp.expected_value[1]
                    if hasattr(self._lgbm_exp.expected_value, '__len__')
                    else self._lgbm_exp.expected_value
                )
            except Exception as e:
                logger.debug("SHAP LGBM compute : %s", e)

        # ── XGB SHAP ────────────────────────────────────────────
        if self._xgb_exp is not None:
            try:
                sv = self._xgb_exp.shap_values(X)
                if isinstance(sv, list) and len(sv) == 2:
                    sv = sv[1]
                result["xgb_top"] = self._top_features(sv, self.feature_names, self.top_k)
                result["xgb_expected_value"] = float(
                    self._xgb_exp.expected_value[1]
                    if hasattr(self._xgb_exp.expected_value, '__len__')
                    else self._xgb_exp.expected_value
                )
            except Exception as e:
                logger.debug("SHAP XGB compute : %s", e)

        # ── Combined top features (moyenne |SHAP| des deux modèles) ──
        combined: dict[str, dict] = {}
        for entry in result["lgbm_top"] + result["xgb_top"]:
            feat = entry["feature"]
            if feat not in combined:
                combined[feat] = {"shap_values": [], "direction": entry["direction"]}
            combined[feat]["shap_values"].append(entry["shap_value"])

        combined_sorted = sorted(
            [
                {
                    "feature":    feat,
                    "shap_mean":  round(float(np.mean(v["shap_values"])), 5),
                    "importance": round(float(np.mean(np.abs(v["shap_values"]))), 5),
                    "direction":  "FRAUD" if np.mean(v["shap_values"]) > 0 else "LEGIT",
                }
                for feat, v in combined.items()
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )
        result["combined_top"] = combined_sorted[: self.top_k]

        # ── Résumé texte ─────────────────────────────────────────
        result["text_summary"] = self._build_text(result["combined_top"])
        return result

    def _build_text(self, combined_top: list) -> str:
        if not combined_top:
            return "Aucune explication disponible."

        fraud_drivers = [f for f in combined_top if f["direction"] == "FRAUD"][:5]
        legit_drivers = [f for f in combined_top if f["direction"] == "LEGIT"][:3]

        lines = ["── Facteurs de risque (SHAP) ──"]
        if fraud_drivers:
            lines.append("Vers FRAUDE :")
            for f in fraud_drivers:
                lines.append(f"  + {f['feature']:<30} +{f['importance']:.4f}")
        if legit_drivers:
            lines.append("Vers LÉGITIME :")
            for f in legit_drivers:
                lines.append(f"  - {f['feature']:<30} -{f['importance']:.4f}")
        return "\n".join(lines)

    def format_for_dashboard(self, explanation: dict) -> str:
        """Format HTML/Markdown pour le dashboard Gradio."""
        if not explanation.get("available"):
            return "_SHAP non disponible (pip install shap)_"

        top = explanation.get("combined_top", [])
        if not top:
            return "_Aucune explication calculée_"

        lines = ["**Explication SHAP — Top features**\n"]
        for entry in top:
            bar_len  = int(entry["importance"] * 200)
            bar_char = "█" if entry["direction"] == "FRAUD" else "░"
            bar      = bar_char * min(bar_len, 30)
            sign     = "+" if entry["direction"] == "FRAUD" else "-"
            lines.append(
                f"`{entry['feature']:<30}` {sign}{entry['importance']:.4f}  {bar}"
            )

        return "\n".join(lines)
