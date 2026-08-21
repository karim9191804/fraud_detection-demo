"""
EnsemblePipeline — production temps réel
GNN AML (HybridGAT 11 features) + Fusion bundle (LGBM + XGB)

API unique:
    predict(tx: dict) -> dict
"""

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.production.sliding_graph_processor import SlidingGraphProcessor
from src.production.shap_explainer import SHAPExplainer
from src.models.gnn_model import HybridGAT

logger = logging.getLogger(__name__)

FUSION_BUNDLE_AML_PATH  = Path("outputs/models/fusion_bundle_aml.pkl")
FUSION_BUNDLE_IEEE_PATH = Path("outputs/models/fusion_bundle_v8_gnn.pkl")
GNN_AML_PATH            = Path("outputs/models/gnn_aml.pt")

CURRENCY_RISK = {
    "Euro": 0.0, "US Dollar": 0.0, "Yuan": 0.3,
    "Swiss Franc": 0.1, "Pound": 0.0, "Shekel": 0.2,
}

PAYMENT_TYPE_MAP = {"ACH": 0, "Wire": 1, "Credit Card": 2, "Cheque": 3}

# ── Poids de fusion recommandés (basés sur performance empirique) ─────────────
_W_LGBM_IEEE = 0.35
_W_XGB_IEEE  = 0.65
_W_LGBM_AML  = 0.15   # AML-LGBM overfitté (F1=1.0) → rôle secondaire
_W_XGB_AML   = 0.85   # XGBoost AML (AUC=0.9757) = modèle AML principal

# ── Feature specialization — view-based ensemble ──────────────────────────────
# XGBoost : features statiques (valeurs brutes, robuste aux outliers)
XGB_STATIC_FEATURES = [
    "amount",           # montant brut
    "fan_out",          # destinations distinctes (brut)
    "fan_in",           # sources vers destinataire (brut)
    "is_cycle_node",    # flag binaire : émetteur = ancien destinataire
    "currency_risk",    # risque devise
    "dest_risk",        # risque compte destination (GNN checkpoint)
    "neigh_fraud_src",  # fraude voisinage émetteur (GNN checkpoint)
    "payment_type_enc", # encodage moyen de paiement
]

# LightGBM : features dérivées (transformées, ratios, anomalies continues)
LGBM_DERIVED_FEATURES = [
    # Features brutes de base (nécessaires — log seul perd l'échelle absolue)
    "amount",           # valeur absolue requise
    "fan_out",          # destinations brut
    # Features dérivées / anomalies — spécialité LightGBM leaf-wise
    "log_amount",       # log(1 + amount)
    "amt_zscore",       # anomalie par rapport à l'historique du compte
    "velocity",         # volume d'activité brut
    "log_velocity",     # log(1 + velocity)
    "log_fan_out",      # log(1 + fan_out)
    "amt_per_dest",     # amount / (fan_out + 1) — montant moyen par destination
]


def _encode_bank(name: str) -> float:
    return float(abs(hash(str(name))) % 1000)


def _load_fusion_bundle(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Fusion bundle introuvable: {path}")

    with open(path, "rb") as f:
        b = pickle.load(f)

    logger.info(
        "Fusion bundle chargé : %s | features=%s | threshold=%.2f | w_lgbm=%.2f | w_xgb=%.2f",
        b.get("version", "unknown"),
        b.get("n_features", "unknown"),
        float(b.get("threshold", 0.5)),
        float(b.get("w_lgbm", 0.5)),
        float(b.get("w_xgb", 0.5)),
    )
    return b


def _pick_fusion_bundle_path() -> Path:
    """Prefer AML bundle when available, fall back to IEEE-CIS bundle."""
    if FUSION_BUNDLE_AML_PATH.exists():
        return FUSION_BUNDLE_AML_PATH
    return FUSION_BUNDLE_IEEE_PATH


def _load_gnn_aml(path: Path, device: str):
    """Load HybridGAT from gnn_aml.pt checkpoint."""
    ckpt = torch.load(path, map_location=device)
    in_ch = ckpt.get("in_channels", 11)
    model = HybridGAT(in_ch=in_ch, hidden=64, heads=4, dropout=0.3)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    dest_risk_map   = ckpt.get("dest_risk_map", {})
    neigh_fraud_map = ckpt.get("neigh_fraud_map", {})
    logger.info(
        "GNN AML chargé | in_ch=%d | dest_risk_map=%d | neigh_fraud_map=%d | test_auc=%.4f",
        in_ch, len(dest_risk_map), len(neigh_fraud_map),
        float(ckpt.get("test_auc", 0.0)),
    )
    return model, dest_risk_map, neigh_fraud_map


class EnsemblePipeline:
    def __init__(self, gnn_model=None, xgb_path=None, cols_path=None, device="cpu"):
        self.device = device

        # ── Fusion bundle (LGBM + XGB) ───────────────────────────────────
        bundle_path     = _pick_fusion_bundle_path()
        self._bundle    = _load_fusion_bundle(bundle_path)
        self._is_aml_bundle = (self._bundle.get("version", "").startswith("aml"))
        self._lgbm      = self._bundle["lgbm_model"]
        self._xgb       = self._bundle["xgb_model"]
        # Override bundle weights with empirically-optimized values
        # (bundle defaults were 0.75/0.25, reversed from what performance warrants)
        if self._is_aml_bundle:
            self._w_lgbm = _W_LGBM_AML
            self._w_xgb  = _W_XGB_AML
        else:
            self._w_lgbm = _W_LGBM_IEEE
            self._w_xgb  = _W_XGB_IEEE
        self._threshold = float(self._bundle.get("threshold", 0.14))
        self._features  = list(self._bundle.get("all_features", []))
        self._medians   = self._bundle.get("medians", {})
        self._top_vcols = self._bundle.get("top_v_cols", [])

        # ── GNN AML (HybridGAT 11 features) ─────────────────────────────
        if GNN_AML_PATH.exists():
            self.gnn, self._dest_risk_map, self._neigh_fraud_map = \
                _load_gnn_aml(GNN_AML_PATH, device)
        else:
            logger.warning("gnn_aml.pt introuvable — utilisation du modèle injecté")
            self.gnn              = gnn_model
            self._dest_risk_map   = {}
            self._neigh_fraud_map = {}

        # ── In-memory account histories for real-time feature computation ─
        self._from_acc: dict    = {}   # from_account -> {"dests": set, "amts": list, "cnt": int}
        self._to_acc_srcs: dict = {}   # to_account   -> set of from_accounts
        self._all_dests: set    = set()  # all to_accounts ever seen (for is_cycle_node)

        # ── Sliding graph for real-time GNN context (11-dim nodes) ───────
        self.sgp = SlidingGraphProcessor(window_size=20, feature_dim=11)

        # ── Legacy velocity tracker (for LGBM/XGB feature vector) ────────
        self._card_history     = {}
        self._gnn_addr_history = {}

        # ── Fusion weights ────────────────────────────────────────────────
        self._gnn_weight = 0.20   # raised from 0.10 — GNN F1=0.80 on AML test set
        self.expert_feedback_history = []   # expert-in-the-loop feedback (formerly rlhf_history)
        self.rlhf_history = self.expert_feedback_history  # backward-compat alias

        # ── Adaptive fusion calibration (rolling disagreement percentiles) ──
        # Warm-up defaults used until _disagreement_buf reaches min size.
        # After that, thresholds are updated from observed production data.
        self._disagreement_buf: list[float] = []
        self._DISAGREEMENT_BUF_MAX  = 500     # keep last N observations
        self._DISAGREEMENT_WARMUP   = 100     # min samples before calibration
        self._DISAGREEMENT_HIGH     = 0.50    # default (overridden after warmup)
        self._DISAGREEMENT_MEDIUM   = 0.25    # default (overridden after warmup)
        self._NEW_ACCOUNT_TX_THRESH = 5       # tx_count < 5 → "new account"
        self._FANOUT_THRESHOLD      = 3       # fan_out >= 3 → structural AML signal

        # ── SHAP explainer (non-blocking) ─────────────────────────────────
        self._shap = SHAPExplainer(
            lgbm_model=self._lgbm,
            xgb_model=self._xgb,
            feature_names=self._features,
            top_k=10,
        )

        logger.info(
            "EnsemblePipeline prêt | %d features | thr=%.2f | gnn_w=%.2f",
            len(self._features),
            self._threshold,
            self._gnn_weight,
        )

    @property
    def gnn_weight(self) -> float:
        return self._gnn_weight

    @property
    def xgb_weight(self) -> float:
        return self._w_xgb

    # ── AML Pattern detection thresholds ─────────────────────────────────────
    # Each pattern sets a minimum GNN weight (overrides base adaptive weight)
    # when gnn_prob confirms suspicion (>= 0.40).
    _PATTERN_MIN_GNN_W = {
        "HUB":     0.72,   # high both fan-in AND fan-out → relay node
        "FAN-OUT": 0.65,   # 1 source → many destinations (scatter-gather)
        "FAN-IN":  0.65,   # many sources → 1 destination (aggregation)
        "CYCLE":   0.60,   # source was previously a destination (loop)
        "SCATTER": 0.50,   # moderate fan-out (2-4 destinations)
        "NORMAL":  0.35,   # no structural signal → defer to XGB/LGBM
    }

    def _detect_aml_pattern(self, fan_out: float, fan_in: float,
                             is_cycle: float) -> tuple:
        """
        Detect AML laundering pattern from real-time structural features.
        Returns (pattern_name, min_gnn_weight).

        Rules mirror IBM AML taxonomy:
          HUB      — both fan-out>=5 AND fan-in>=5  (relay account)
          FAN-OUT  — 1 source to many destinations  (scatter)
          FAN-IN   — many sources to 1 destination  (aggregation)
          CYCLE    — source account was a prior destination (loop)
          SCATTER  — 2-4 destinations (early fan-out signal)
          NORMAL   — no structural anomaly
        """
        if fan_out >= 5 and fan_in >= 5:
            pattern = "HUB"
        elif fan_out >= 5:
            pattern = "FAN-OUT"
        elif fan_in >= 5:
            pattern = "FAN-IN"
        elif is_cycle >= 1.0:
            pattern = "CYCLE"
        elif fan_out >= 2:
            pattern = "SCATTER"
        else:
            pattern = "NORMAL"

        return pattern, self._PATTERN_MIN_GNN_W[pattern]

    @staticmethod
    def _compute_decision_action(fraud_prob: float, threshold: float,
                                  aml_pattern: str, gnn_prob: float) -> str:
        """
        Translate fraud probability + AML pattern into an operational action.

          BLOCK              — score >= threshold
          COMPLIANCE_REVIEW  — score >= 65% of threshold AND network pattern detected
          ENHANCED_MONITORING— GNN sees network signal but score below alert threshold
          ALLOW              — no alert
        """
        if fraud_prob >= threshold:
            return "BLOCK"
        if (fraud_prob >= threshold * 0.65
                and aml_pattern in ("FAN-OUT", "FAN-IN", "HUB", "CYCLE")):
            return "COMPLIANCE_REVIEW"
        if gnn_prob >= 0.50 and aml_pattern in ("FAN-OUT", "FAN-IN", "HUB",
                                                  "CYCLE", "SCATTER"):
            return "ENHANCED_MONITORING"
        return "ALLOW"

    @staticmethod
    def _compute_context_weights(
        fan_out: float,
        fan_in: float,
        gnn_prob: float,
        aml_pattern: str,
    ) -> tuple[float, float, float, str]:
        """
        Context-Aware Adaptive Ensemble weights (3-way: XGB / GNN / LGBM).

        Le contexte graphe décide qui domine :

          ISOLATED  (graph_score < 2)
            → pas de réseau → XGB principal (features statiques + règles AML)
            → GNN n'a aucun signal → poids quasi-nul

          SMALL_NETWORK  (graph_score 2–5)
            → début de réseau → GNN commence à apporter du signal
            → XGB reste dominant mais GNN monte progressivement

          DENSE_NETWORK  (graph_score >= 6)
            → réseau riche → GNN extrêmement puissant (blanchiment en cascade)
            → GNN dominant, XGB conserve un rôle de stabilisation

        Si GNN confirme le réseau (gnn_prob >= 0.40) ET pattern AML détecté,
        le poids GNN est encore boosté (convergence topologie + ML).

        Returns (w_xgb, w_gnn, w_lgbm, context_label)
        """
        graph_score = fan_out + fan_in

        if graph_score < 2:
            w_xgb, w_gnn, w_lgbm = 0.85, 0.05, 0.10
            ctx = "ISOLATED"

        elif graph_score < 6:
            # Interpolation progressive : plus le réseau est dense, plus GNN monte
            t = (graph_score - 2) / 4.0          # t ∈ [0, 1]
            w_gnn  = round(0.05 + t * 0.25, 3)   # 0.05 → 0.30
            w_lgbm = 0.10
            w_xgb  = round(1.0 - w_gnn - w_lgbm, 3)
            ctx = "SMALL_NETWORK"

        else:
            w_xgb, w_gnn, w_lgbm = 0.40, 0.55, 0.05
            ctx = "DENSE_NETWORK"

        # Boost GNN si topologie + ML convergent sur fraude
        network_patterns = ("FAN-OUT", "FAN-IN", "HUB", "CYCLE")
        if gnn_prob >= 0.40 and aml_pattern in network_patterns:
            boost  = min(0.15, gnn_prob * 0.20)
            w_gnn  = min(0.70, w_gnn + boost)
            w_xgb  = max(0.20, 1.0 - w_gnn - w_lgbm)
            w_lgbm = round(1.0 - w_xgb - w_gnn, 3)
            ctx += "+GNN_BOOST"

        return float(w_xgb), float(w_gnn), float(w_lgbm), ctx

    def _compute_adaptive_weight(self, gnn_prob: float, fusion_prob: float) -> float:
        """Legacy — remplacé par _compute_context_weights dans predict()."""
        if gnn_prob >= 0.70:
            return 0.60
        elif gnn_prob >= 0.40:
            return 0.40
        elif gnn_prob >= 0.15:
            return 0.15
        else:
            return 0.04

    @staticmethod
    def _compute_confidence(gnn_prob: float, fusion_prob: float,
                            final_prob: float) -> dict:
        """
        Confidence score for the expert UI.
        Measures agreement between GNN and LGBM/XGB ensemble.
        """
        agreement = 1.0 - abs(gnn_prob - fusion_prob)
        raw = float(max(final_prob, 1.0 - final_prob)) * agreement

        if raw >= 0.80:
            level = "HIGH"
        elif raw >= 0.60:
            level = "MEDIUM"
        else:
            level = "LOW"

        return {
            "score":     round(raw, 4),
            "level":     level,
            "agreement": round(agreement, 4),
        }

    def update_weights_from_f1(self, new_gnn_f1: float) -> None:
        if new_gnn_f1 > 0.85:
            self._gnn_weight = round(min(0.65, self._gnn_weight + 0.05), 4)
        elif new_gnn_f1 < 0.50:
            self._gnn_weight = round(max(0.20, self._gnn_weight - 0.05), 4)
        logger.info("GNN weight updated to %.2f (F1=%.4f)", self._gnn_weight, new_gnn_f1)

    def _update_disagreement_calibration(self, disagreement: float) -> None:
        """
        Met à jour le buffer de désaccord pour calibration des seuils.
        Après warmup, recalibre DISAGREEMENT_HIGH (p90) et MEDIUM (p65)
        depuis les données de production observées.
        """
        self._disagreement_buf.append(disagreement)
        if len(self._disagreement_buf) > self._DISAGREEMENT_BUF_MAX:
            self._disagreement_buf = self._disagreement_buf[-self._DISAGREEMENT_BUF_MAX:]

        if len(self._disagreement_buf) >= self._DISAGREEMENT_WARMUP:
            arr = np.array(self._disagreement_buf)
            self._DISAGREEMENT_HIGH   = float(np.percentile(arr, 90))
            self._DISAGREEMENT_MEDIUM = float(np.percentile(arr, 65))

    def _adaptive_fusion(
        self,
        lgbm_prob: float,
        xgb_prob: float,
        tx_count: float = 0.0,
        fan_out: float = 0.0,
    ) -> tuple[float, str]:
        """
        Fusion adaptative LGBM/XGB — 4 stratégies calibrées :

        1. Disagreement gate  — seuils auto-calibrés depuis données prod (percentiles)
        2. Account gating     — tx_count < 5 → nouveau compte → XGB dominant
        3. Fan-out logarithmique — boost XGB proportionnel à log(fan_out), plafonné à +20%
        4. LGBM penalty       — désaccord moyen → fusion 70/30 vers XGB

        Returns (fusion_prob, fusion_strategy_label)
        """
        disagreement = abs(xgb_prob - lgbm_prob)

        # Mise à jour calibration (non-bloquant, rolling)
        self._update_disagreement_calibration(disagreement)

        is_new_account = tx_count < self._NEW_ACCOUNT_TX_THRESH

        # ── Stratégie 1 : Désaccord élevé → confiance XGBoost seul ──────
        if disagreement > self._DISAGREEMENT_HIGH:
            fusion   = xgb_prob
            strategy = "XGB_ONLY_DISAGREEMENT"

        # ── Stratégie 2 : Nouveau compte → XGB dominant (95/5) ───────────
        elif is_new_account:
            fusion   = 0.95 * xgb_prob + 0.05 * lgbm_prob
            strategy = "XGB_DOMINANT_NEW_ACCOUNT"

        # ── Stratégie 3 : Fan-out AML → boost logarithmique XGB ──────────
        elif fan_out >= self._FANOUT_THRESHOLD:
            boost    = min(0.20, 0.05 * float(np.log1p(fan_out)))
            w_xgb_b  = min(0.95, self._w_xgb  + boost)
            w_lgbm_b = max(0.05, self._w_lgbm - boost)
            total    = w_xgb_b + w_lgbm_b
            fusion   = (w_xgb_b / total) * xgb_prob + (w_lgbm_b / total) * lgbm_prob
            strategy = "XGB_BOOSTED_FANOUT"

        # ── Stratégie 4 : Désaccord moyen → pénalisation LGBM ───────────
        elif disagreement > self._DISAGREEMENT_MEDIUM:
            fusion   = 0.70 * xgb_prob + 0.30 * lgbm_prob
            strategy = "LGBM_PENALIZED"

        # ── Standard : poids calibrés (0.10 LGBM / 0.90 XGB) ────────────
        else:
            fusion   = self._w_xgb * xgb_prob + self._w_lgbm * lgbm_prob
            strategy = "STANDARD_WEIGHTED"

        logger.debug(
            "AdaptiveFusion[%s] lgbm=%.3f xgb=%.3f disagree=%.3f "
            "(thr_hi=%.3f thr_med=%.3f) tx=%.0f fo=%.0f → %.3f",
            strategy, lgbm_prob, xgb_prob, disagreement,
            self._DISAGREEMENT_HIGH, self._DISAGREEMENT_MEDIUM,
            tx_count, fan_out, fusion,
        )
        return float(np.clip(fusion, 0.0, 1.0)), strategy

    def set_fusion_weights(self, w_lgbm: float, w_xgb: float) -> None:
        """
        Ajuste les poids de fusion LGBM/XGB à la volée.
        Utile pour l'étude de sensibilité IEEE (variation des poids AML).
        Les poids sont normalisés automatiquement pour sommer à 1.0.
        """
        total = w_lgbm + w_xgb
        if total <= 0:
            raise ValueError("w_lgbm + w_xgb doit être > 0")
        self._w_lgbm = round(w_lgbm / total, 4)
        self._w_xgb  = round(w_xgb  / total, 4)
        logger.info(
            "Fusion weights updated: w_lgbm=%.2f w_xgb=%.2f",
            self._w_lgbm, self._w_xgb,
        )

    def _update_velocity(self, card_id, dt, amt):
        """Legacy velocity tracker for LGBM/XGB feature vector (IEEE-CIS schema)."""
        hist = self._card_history.get(card_id, [])

        tx_count  = len(hist)
        amt_mean  = float(np.mean([h[1] for h in hist])) if hist else amt
        amt_max   = float(np.max([h[1] for h in hist])) if hist else amt
        amt_ratio = amt / (amt_mean + 1)
        max_ratio = amt / (amt_max + 1)
        is_first  = 1 if tx_count == 0 else 0
        delta_t   = float(dt - hist[-1][0]) if hist else 0.0
        fast_tx   = 1 if 0 < delta_t < 300 else 0

        hist.append((dt, amt))
        self._card_history[card_id] = hist[-50:]

        return {
            "tx_count": tx_count, "amt_mean": amt_mean, "amt_max": amt_max,
            "amt_ratio": amt_ratio, "max_ratio": max_ratio, "is_first": is_first,
            "delta_t": delta_t, "fast_tx": fast_tx,
        }

    def _build_feature_vector(self, tx: dict) -> pd.DataFrame:
        """Build feature vector for LGBM/XGB (IEEE-CIS feature schema)."""
        amt = float(tx.get("amount", tx.get("TransactionAmt", 0)))
        dt  = float(tx.get("TransactionDT", 0))
        c1  = tx.get("card1", -1)
        c2  = tx.get("card2", -1)
        a1  = tx.get("addr1", -1)

        v1 = self._update_velocity(f"c1_{c1}", dt, amt)
        v2 = self._update_velocity(f"c2_{c2}", dt, amt)
        va = self._update_velocity(f"a1_{a1}", dt, amt)

        hour        = int((dt // 3600) % 24) if dt > 0 else 0
        day_of_week = int((dt // 86400) % 7) if dt > 0 else 0

        row = {
            "TransactionAmt": amt,
            "log_amt": float(np.log1p(amt)),
            "is_round_amt": 1 if amt % 1 == 0 else 0,
            "is_high_amt": 1 if amt > 500 else 0,
            "is_very_high": 1 if amt > 2000 else 0,
            "card1": float(c1), "card2": float(tx.get("card2", -1)),
            "card3": float(tx.get("card3", -1)), "card5": float(tx.get("card5", -1)),
            "addr1": float(tx.get("addr1", -1)), "addr2": float(tx.get("addr2", -1)),
            "dist1": float(tx.get("dist1", -1)), "dist2": float(tx.get("dist2", -1)),
            "C1": float(tx.get("C1", 0)), "C2": float(tx.get("C2", 0)),
            "C3": float(tx.get("C3", 0)), "C4": float(tx.get("C4", 0)),
            "C5": float(tx.get("C5", 0)), "C6": float(tx.get("C6", 0)),
            "C7": float(tx.get("C7", 0)), "C8": float(tx.get("C8", 0)),
            "C9": float(tx.get("C9", 0)), "C10": float(tx.get("C10", 0)),
            "C11": float(tx.get("C11", 0)), "C12": float(tx.get("C12", 0)),
            "C13": float(tx.get("C13", 0)), "C14": float(tx.get("C14", 0)),
            "D1": float(tx.get("D1", -1)), "D2": float(tx.get("D2", -1)),
            "D3": float(tx.get("D3", -1)), "D4": float(tx.get("D4", -1)),
            "D5": float(tx.get("D5", -1)), "D6": float(tx.get("D6", -1)),
            "D7": float(tx.get("D7", -1)), "D8": float(tx.get("D8", -1)),
            "D9": float(tx.get("D9", -1)), "D10": float(tx.get("D10", -1)),
            "D11": float(tx.get("D11", -1)), "D12": float(tx.get("D12", -1)),
            "D13": float(tx.get("D13", -1)), "D14": float(tx.get("D14", -1)),
            "D15": float(tx.get("D15", -1)),
            "hour": hour, "day_of_week": day_of_week,
            "hour_sin": float(np.sin(2 * np.pi * hour / 24)),
            "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
            "is_night": 1 if hour < 6 or hour >= 22 else 0,
            "is_weekend": 1 if day_of_week >= 5 else 0,
            "ProductCD": float(tx.get("ProductCD", 0)),
            "card4": float(tx.get("card4", 0)), "card6": float(tx.get("card6", 0)),
            "email_match": float(tx.get("email_match", 0)),
            "card1_tx_count": v1["tx_count"], "card1_amt_mean": v1["amt_mean"],
            "card1_amt_max": v1["amt_max"], "card1_amt_ratio": v1["amt_ratio"],
            "card1_max_ratio": v1["max_ratio"], "card1_is_first": v1["is_first"],
            "card1_delta_t": v1["delta_t"], "card1_fast_tx": v1["fast_tx"],
            "card2_tx_count": v2["tx_count"], "card2_amt_mean": v2["amt_mean"],
            "card2_amt_max": v2["amt_max"], "card2_amt_ratio": v2["amt_ratio"],
            "card2_max_ratio": v2["max_ratio"], "card2_is_first": v2["is_first"],
            "card2_delta_t": v2["delta_t"], "card2_fast_tx": v2["fast_tx"],
            "addr1_tx_count": va["tx_count"], "addr1_amt_mean": va["amt_mean"],
            "addr1_amt_max": va["amt_max"], "addr1_amt_ratio": va["amt_ratio"],
            "addr1_max_ratio": va["max_ratio"], "addr1_is_first": va["is_first"],
            "addr1_delta_t": va["delta_t"], "addr1_fast_tx": va["fast_tx"],
            "addr1_missing": 1 if tx.get("addr1") is None else 0,
            "addr2_missing": 1 if tx.get("addr2") is None else 0,
            "addr_changed": 1 if tx.get("addr1") is None or tx.get("addr2") is None else 0,
        }

        for vcol in self._top_vcols:
            row[vcol] = float(tx.get(vcol, self._medians.get(vcol, -999)))

        X = pd.DataFrame([row])
        for col in self._features:
            if col not in X.columns:
                X[col] = self._medians.get(col, -999)

        return X[self._features].fillna(-999)

    def _extract_gnn_features(self, tx: dict) -> np.ndarray:
        """
        Build 11-dim AML feature vector for HybridGAT.

        Features (matches FEATURE_COLS in train_gnn_aml.py):
          amount, fan_out, fan_in, amt_zscore, log_velocity,
          log_fan_out, log_fan_in, is_cycle_node, currency_risk,
          dest_risk, neigh_fraud_src
        """
        amt      = float(tx.get("amount", tx.get("TransactionAmt", 0.0)))
        from_acc = str(tx.get("from_account", tx.get("card1", "UNK")))
        to_acc   = str(tx.get("to_account",   tx.get("addr1", "UNK")))
        currency = str(tx.get("currency", ""))

        # ── Structural features from account history ──────────────────
        src_hist = self._from_acc.get(from_acc, {"dests": set(), "amts": [], "cnt": 0})
        fan_out  = float(len(src_hist["dests"]))
        velocity = float(src_hist["cnt"])

        amts = src_hist["amts"]
        if amts:
            mu    = float(np.mean(amts))
            sigma = float(np.std(amts)) + 1e-9
            amt_z = float(np.clip((amt - mu) / sigma, -5, 5))
        else:
            amt_z = 0.0

        fan_in   = float(len(self._to_acc_srcs.get(to_acc, set())))
        is_cycle = 1.0 if from_acc in self._all_dests else 0.0

        # ── Label-based features from training checkpoint lookup ──────
        dest_risk   = float(self._dest_risk_map.get(to_acc, 0.0))
        neigh_fraud = float(self._neigh_fraud_map.get(from_acc, 0.0))

        currency_risk = float(CURRENCY_RISK.get(currency, 0.0))

        # ── Update account histories (after feature computation) ──────
        src_hist["dests"].add(to_acc)
        src_hist["amts"] = (src_hist["amts"] + [amt])[-50:]
        src_hist["cnt"]  = src_hist["cnt"] + 1
        self._from_acc[from_acc] = src_hist

        srcs = self._to_acc_srcs.get(to_acc, set())
        srcs.add(from_acc)
        self._to_acc_srcs[to_acc] = srcs

        self._all_dests.add(to_acc)

        feat = np.array([
            amt,
            fan_out,
            fan_in,
            amt_z,
            np.log1p(velocity),
            np.log1p(fan_out),
            np.log1p(fan_in),
            is_cycle,
            currency_risk,
            dest_risk,
            neigh_fraud,
        ], dtype=np.float32)

        return np.nan_to_num(feat, nan=0.0, posinf=1.0, neginf=-1.0)

    def _build_aml_row(self, tx: dict, src_hist: dict,
                       to_acc: str, fan_in: float) -> dict:
        """Construit le dict de features AML brutes (partagé entre XGB et LGBM views)."""
        amt      = float(tx.get("amount", 0.0))
        from_acc = str(tx.get("from_account", "UNK"))
        currency = str(tx.get("currency", ""))
        payment  = str(tx.get("payment_type", ""))

        fan_out  = float(len(src_hist["dests"]))
        velocity = float(src_hist["cnt"])

        amts = src_hist["amts"]
        if amts:
            mu    = float(np.mean(amts))
            sigma = float(np.std(amts)) + 1e-9
            amt_z = float(np.clip((amt - mu) / sigma, -5, 5))
        else:
            amt_z = 0.0

        is_cycle      = 1.0 if from_acc in self._all_dests else 0.0
        currency_risk = float(CURRENCY_RISK.get(currency, 0.0))
        dest_risk     = float(self._dest_risk_map.get(to_acc, 0.0))
        neigh_fraud   = float(self._neigh_fraud_map.get(from_acc, 0.0))
        payment_enc   = float(PAYMENT_TYPE_MAP.get(payment, -1))

        return {
            "amount": amt,           "log_amount": float(np.log1p(amt)),
            "fan_out": fan_out,       "fan_in": fan_in,
            "amt_zscore": amt_z,      "log_velocity": float(np.log1p(velocity)),
            "log_fan_out": float(np.log1p(fan_out)),
            "log_fan_in":  float(np.log1p(fan_in)),
            "is_cycle_node": is_cycle, "currency_risk": currency_risk,
            "velocity": velocity,      "neigh_fraud_src": neigh_fraud,
            "dest_risk": dest_risk,    "payment_type_enc": payment_enc,
            "from_bank_enc": _encode_bank(tx.get("from_bank", "")),
            "to_bank_enc":   _encode_bank(tx.get("to_bank", "")),
            "pattern_id":    float(tx.get("pattern_id", 0)),
        }

    def _build_feature_vector_aml(self, tx: dict, src_hist: dict,
                                   to_acc: str, fan_in: float) -> pd.DataFrame:
        """Build AML tabular feature vector for LGBM/XGB (matches train_fusion_aml.py)."""
        row = self._build_aml_row(tx, src_hist, to_acc, fan_in)
        X = pd.DataFrame([row])
        for col in self._features:
            if col not in X.columns:
                X[col] = self._medians.get(col, 0.0)
        return X[self._features].fillna(0.0)

    def _build_specialized_views(
        self, row: dict, fan_out: float, fan_in: float,
        velocity: float, amt: float
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Construit deux vues spécialisées depuis le dict de features AML :

        XGB_VIEW  — features statiques (valeurs brutes, robuste outliers)
        LGBM_VIEW — features dérivées (ratios, z-scores, anomalies continues)

        Si le bundle n'a pas encore été re-entraîné sur ces vues (check via
        self._is_specialized_bundle), on utilise le masking : les features
        hors-vue sont remplacées par leur médiane de training.
        Cette approche permet de tester la spécialisation sans re-training.
        """
        # Feature dérivée supplémentaire pour LGBM
        row["amt_per_dest"] = float(amt / (fan_out + 1.0))

        full_df = pd.DataFrame([row])
        for col in self._features:
            if col not in full_df.columns:
                full_df[col] = self._medians.get(col, 0.0)
        full_df = full_df[self._features].fillna(0.0)

        if not getattr(self, "_is_specialized_bundle", False):
            # Masking : neutraliser les features hors-vue avec leur médiane
            xgb_df  = full_df.copy()
            lgbm_df = full_df.copy()

            for col in self._features:
                if col not in XGB_STATIC_FEATURES:
                    xgb_df[col] = float(self._medians.get(col, 0.0))
                if col not in LGBM_DERIVED_FEATURES:
                    lgbm_df[col] = float(self._medians.get(col, 0.0))

            return xgb_df, lgbm_df

        # Bundle spécialisé : chaque modèle a ses propres features
        xgb_cols  = [c for c in XGB_STATIC_FEATURES  if c in full_df.columns]
        lgbm_cols = [c for c in LGBM_DERIVED_FEATURES if c in full_df.columns]
        return full_df[xgb_cols], full_df[lgbm_cols]

    def predict(self, tx: dict) -> dict:
        gnn_prob         = 0.0
        fusion_prob      = 0.5
        lgbm_prob        = 0.5
        xgb_prob         = 0.5
        _fusion_strategy = "DEFAULT"

        # ── GNN AML inference ─────────────────────────────────────────
        _gnn_fan_in  = 0.0   # shared with AML feature builder below
        _gnn_src_hist: dict = {}
        _gnn_to_acc  = str(tx.get("to_account", "UNK"))

        try:
            gnn_feats = self._extract_gnn_features(tx)

            # Capture account state computed during GNN feature extraction
            _from_acc    = str(tx.get("from_account", tx.get("card1", "UNK")))
            _gnn_to_acc  = str(tx.get("to_account", tx.get("addr1", "UNK")))
            _gnn_src_hist = self._from_acc.get(_from_acc, {"dests": set(), "amts": [], "cnt": 0})
            _gnn_fan_in   = float(len(self._to_acc_srcs.get(_gnn_to_acc, set())))

            # Augment metadata so SlidingGraphProcessor can detect AML relations
            meta = dict(tx)
            meta.setdefault("client_id",  tx.get("from_account"))
            meta.setdefault("account_to", tx.get("to_account"))

            self.sgp.add_transaction(gnn_feats, meta)
            x_graph, edge_index = self.sgp.get_graph_tensors(device=self.device)

            if self.gnn is not None:
                self.gnn.eval()
                with torch.no_grad():
                    out = self.gnn(x_graph, edge_index)
                    if isinstance(out, tuple):
                        out = out[0]

                    if out.ndim == 2 and out.shape[1] == 2:
                        probs    = torch.softmax(out, dim=1)
                        gnn_prob = float(probs[-1, 1].item())
                    else:
                        gnn_prob = float(torch.sigmoid(out[-1]).item())
        except Exception as e:
            logger.warning("GNN skip: %s", e)
            gnn_prob = 0.0

        # ── LGBM / XGB inference ──────────────────────────────────────
        try:
            _tx_count  = float(_gnn_src_hist.get("cnt", 0))
            _fan_out_f = float(len(_gnn_src_hist.get("dests", set())))

            if self._is_aml_bundle:
                # Build shared row then split into specialized views
                _amt = float(tx.get("amount", 0.0))
                _row = self._build_aml_row(tx, _gnn_src_hist, _gnn_to_acc, _gnn_fan_in)
                X_xgb, X_lgbm = self._build_specialized_views(
                    _row, _fan_out_f, _gnn_fan_in, _tx_count, _amt
                )
                lgbm_prob = float(self._lgbm.predict_proba(X_lgbm)[0, 1])
                xgb_prob  = float(self._xgb.predict_proba(X_xgb)[0, 1])
            else:
                X = self._build_feature_vector(tx)
                lgbm_prob = float(self._lgbm.predict_proba(X)[0, 1])
                xgb_prob  = float(self._xgb.predict_proba(X)[0, 1])

            fusion_prob, _fusion_strategy = self._adaptive_fusion(
                lgbm_prob, xgb_prob, _tx_count, _fan_out_f
            )
        except Exception as e:
            logger.warning("Fusion LGBM/XGB erreur: %s", e)
            _fusion_strategy = "ERROR_FALLBACK"

        # ── AML pattern detection from real-time structural features ──────
        _fan_out  = float(len(_gnn_src_hist.get("dests", set())))
        _is_cycle = 1.0 if str(tx.get("from_account", tx.get("card1", "UNK"))) \
                    in self._all_dests else 0.0
        aml_pattern, pattern_min_w = self._detect_aml_pattern(
            _fan_out, _gnn_fan_in, _is_cycle
        )

        # ── Context-Aware 3-way weighting (XGB / GNN / LGBM) ─────────────
        w_xgb_ctx, w_gnn_ctx, w_lgbm_ctx, _ctx_label = \
            self._compute_context_weights(_fan_out, _gnn_fan_in, gnn_prob, aml_pattern)

        fraud_prob_final = (
            w_xgb_ctx  * xgb_prob
            + w_gnn_ctx  * gnn_prob
            + w_lgbm_ctx * lgbm_prob
        )
        adaptive_w = w_gnn_ctx  # kept for backward-compat fields in return dict
        is_fraud         = fraud_prob_final >= self._threshold
        confidence       = self._compute_confidence(gnn_prob, fusion_prob, fraud_prob_final)
        decision_action  = self._compute_decision_action(
            fraud_prob_final, self._threshold, aml_pattern, gnn_prob
        )

        logger.debug(
            "pattern=%s fan_out=%.0f fan_in=%.0f gnn_w=%.2f prob=%.3f action=%s",
            aml_pattern, _fan_out, _gnn_fan_in, adaptive_w,
            fraud_prob_final, decision_action,
        )

        graph_size  = len(self.sgp.features_buf)
        edge_index  = self.sgp.build_edge_index()
        graph_edges = int(edge_index.shape[1]) if edge_index.numel() > 0 else 0

        # ── SHAP explanation — utilise la vue XGB (features statiques = plus lisibles) ──
        shap_explanation: dict = {"available": False}
        try:
            if self._is_aml_bundle:
                _row_shap = self._build_aml_row(tx, _gnn_src_hist, _gnn_to_acc, _gnn_fan_in)
                X_shap, _ = self._build_specialized_views(
                    _row_shap, _fan_out, _gnn_fan_in, float(_gnn_src_hist.get("cnt", 0)),
                    float(tx.get("amount", 0.0)),
                )
            else:
                X_shap = self._build_feature_vector(tx)
            shap_explanation = self._shap.explain(X_shap)
        except Exception as e:
            logger.debug("SHAP skip: %s", e)

        # ── LLM Audit Explanation (REVIEW / BLOCK only) ───────────────────
        llm_audit: str = ""
        if decision_action in ("REVIEW", "BLOCK"):
            try:
                from src.production.llm_explainer import explain_transaction
                _tx_enriched = dict(tx)
                _tx_enriched.update({
                    "fraud_prob":      float(fraud_prob_final),
                    "fusion_prob":     float(fusion_prob),
                    "gnn_prob":        float(gnn_prob),
                    "lgbm_prob":       float(lgbm_prob),
                    "xgb_prob":        float(xgb_prob),
                    "aml_score":       float(gnn_prob),
                    "decision":        decision_action,
                    "decision_action": decision_action,
                    "aml_pattern":     aml_pattern,
                    "aml_fan_out":     int(_fan_out),
                    "aml_fan_in":      int(_gnn_fan_in),
                    "aml_tx_count":    int(float(_gnn_src_hist.get("cnt", 0))),
                    "shap_reasons": [
                        f"{e['feature']}={e.get('shap_mean', 0):+.4f} ({e['direction']})"
                        for e in shap_explanation.get("combined_top", [])
                    ] if shap_explanation.get("available") else [],
                })
                llm_audit = explain_transaction(_tx_enriched)
            except Exception as _llm_err:
                logger.debug("LLM audit skip: %s", _llm_err)

        return {
            "fraud_prob":       float(fraud_prob_final),
            "fraud_prob_final": float(fraud_prob_final),
            "is_fraud":         bool(is_fraud),
            "threshold":        float(self._threshold),
            "lgbm_prob":        float(lgbm_prob),
            "xgb_prob":         float(xgb_prob),
            "gnn_prob":         float(gnn_prob),
            "fusion_prob":      float(fusion_prob),
            "lgbm_weight":      float(w_lgbm_ctx),
            "xgb_weight":       float(w_xgb_ctx),
            "gnn_weight":       float(w_gnn_ctx),
            "fusion_strategy":  _fusion_strategy,
            "ensemble_context": _ctx_label,
            "graph_size":       int(graph_size),
            "graph_edges":      int(graph_edges),
            "aml_pattern":      aml_pattern,
            "fan_out":          int(_fan_out),
            "fan_in":           int(_gnn_fan_in),
            "decision_action":  decision_action,
            "confidence":       confidence,
            "shap":             shap_explanation,
            "llm_audit":        llm_audit,
        }
