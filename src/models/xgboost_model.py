"""
xgboost_model.py  -  Ensemble dynamique GAT + XGBoost (IEEE-CIS et AML)
Poids initiaux  : GAT=0.35 / XGB=0.65
Poids cibles    : GAT=0.90 / XGB=0.10  (via RLHF, +0.05 par cycle)
Routing         : PAYMENT -> XGB_IEEE | DEPOSIT/TRANSFER -> XGB_AML | ATM -> GAT only
"""
import json
import os
import numpy as np
import xgboost as xgb
import logging

logger = logging.getLogger(__name__)

WEIGHTS_PATH   = "./outputs/models/ensemble_weights.json"
XGB_IEEE_PATH  = "./outputs/models/xgboost_ieee.json"
XGB_AML_PATH   = "./outputs/models/xgboost_aml.json"
COLS_IEEE_PATH = "./outputs/models/xgboost_ieee_cols.json"
COLS_AML_PATH  = "./outputs/models/xgboost_aml_cols.json"
AML_THRESHOLD  = 0.8539

AML_TYPES     = {"DEPOSIT", "TRANSFER", "DEBIT", "WIRE", "ACH",
                 "REINVESTMENT", "CHEQUE", "BITCOIN", "CASH"}
UNKNOWN_TYPES = {"ATM", "WITHDRAWAL", "UNKNOWN", ""}

W_GAT_INIT = 0.35
W_GAT_MIN  = 0.35
W_GAT_MAX  = 0.90
DELTA_W    = 0.05

def load_weights():
    if os.path.exists(WEIGHTS_PATH):
        try:
            data  = json.load(open(WEIGHTS_PATH))
            w_gat = float(data.get("w_gat", W_GAT_INIT))
            w_xgb = float(data.get("w_xgb", 1.0 - W_GAT_INIT))
            total = w_gat + w_xgb
            if total > 0:
                w_gat /= total
                w_xgb /= total
            return round(w_gat, 4), round(w_xgb, 4)
        except Exception:
            pass
    return W_GAT_INIT, round(1.0 - W_GAT_INIT, 4)

def save_weights(w_gat, w_xgb, cycle=None, note=""):
    """Sauvegarde les poids en préservant le format tri-modèle si existant."""
    try:
        existing = json.load(open(WEIGHTS_PATH))
    except Exception:
        existing = {}
    if "lgbm_weight" in existing:
        # ── Format tri-modèle détecté → préserver lgbm/gnn/xgb_weight ──
        existing["phase"] = _get_phase(w_gat)
        existing["cycle"] = cycle
        existing["note"]  = note
        json.dump(existing, open(WEIGHTS_PATH, "w"), indent=2)
        print(f"[save_weights] Tri-modèle préservé → "
              f"GNN={existing['gnn_weight']:.2f} | "
              f"LGBM={existing['lgbm_weight']:.2f} | "
              f"XGB={existing['xgb_weight']:.2f} | "
              f"Phase={existing['phase']}")
        return
    # ── Ancien format bi-modèle ──────────────────────────────────
    data = {"w_gat": round(w_gat,4), "w_xgb": round(w_xgb,4),
            "cycle": cycle, "note": note, "phase": _get_phase(w_gat)}
    json.dump(data, open(WEIGHTS_PATH, "w"), indent=2)
    print(f"[save_weights] GAT={w_gat:.2f} | XGB={w_xgb:.2f} | Phase={data['phase']}")

def _get_phase(w_gat):
    if w_gat < 0.50:   return "BOOTSTRAP"
    elif w_gat < 0.70: return "TRANSITION"
    elif w_gat < 0.90: return "MATURE"
    else:               return "OPTIMAL"

def update_weights_rlhf(f1_gat, f1_xgb, cycle=None):
    w_gat, w_xgb = load_weights()
    old_phase    = _get_phase(w_gat)
    if f1_gat > f1_xgb and w_gat < W_GAT_MAX:
        w_gat  = min(round(w_gat + DELTA_W, 4), W_GAT_MAX)
        w_xgb  = round(1.0 - w_gat, 4)
        reason = f"GAT F1={f1_gat:.4f} > XGB F1={f1_xgb:.4f} -> GAT+{DELTA_W}"
    elif f1_xgb > f1_gat:
        reason = f"XGB F1={f1_xgb:.4f} > GAT F1={f1_gat:.4f} -> stabilite"
    else:
        reason = "F1 egal -> aucun changement"
    new_phase = _get_phase(w_gat)
    note = f"Cycle {cycle} | {reason}"
    if old_phase != new_phase:
        note += f" | Phase: {old_phase} -> {new_phase}"
    save_weights(w_gat, w_xgb, cycle=cycle, note=note)
    return w_gat, w_xgb

class FraudXGBoost:
    def __init__(self, n_features=442):
        self.model_ieee = xgb.Booster()
        self.model_ieee.load_model(XGB_IEEE_PATH)
        self.cols_ieee  = json.load(open(COLS_IEEE_PATH))
        if os.path.exists(XGB_AML_PATH) and os.path.exists(COLS_AML_PATH):
            self.model_aml = xgb.Booster()
            self.model_aml.load_model(XGB_AML_PATH)
            self.cols_aml  = json.load(open(COLS_AML_PATH))
            print(f"OK XGB_AML charge ({len(self.cols_aml)} features, threshold={AML_THRESHOLD})")
        else:
            self.model_aml = None
            self.cols_aml  = None
            print("WARN XGB_AML non disponible -> GAT-only pour AML")
        self.w_gat, self.w_xgb = load_weights()
        print(f"OK XGB_IEEE charge ({len(self.cols_ieee)} features)")
        print(f"Poids -> GAT={self.w_gat:.2f} | XGB={self.w_xgb:.2f} | Phase={_get_phase(self.w_gat)}")

    def _route(self, tx_type: str):
        t = tx_type.upper().strip()
        if t in UNKNOWN_TYPES: return "none"
        if t in AML_TYPES:     return "aml" if self.model_aml is not None else "none"
        return "ieee"

    def predict(self, features: np.ndarray, tx_type: str = "PAYMENT"):
        self.w_gat, self.w_xgb = load_weights()
        route = self._route(tx_type)
        if route == "none":
            return {"gnn_weight": 1.00, "xgb_weight": 0.00, "xgb_score": 0.50,
                    "route": route, "tx_type": tx_type,
                    "phase": _get_phase(self.w_gat), "xgb_active": False}
        model  = self.model_ieee if route == "ieee" else self.model_aml
        cols   = self.cols_ieee  if route == "ieee" else self.cols_aml
        thresh = AML_THRESHOLD   if route == "aml"  else 0.5
        feat   = np.array(features, dtype=np.float32)
        if feat.ndim == 1: feat = feat.reshape(1, -1)
        if feat.shape[1] != len(cols):
            fa = np.zeros((feat.shape[0], len(cols)), dtype=np.float32)
            n  = min(feat.shape[1], len(cols))
            fa[:, :n] = feat[:, :n]
            feat = fa
        dmat     = xgb.DMatrix(feat, feature_names=cols)
        xgb_prob = float(model.predict(dmat)[0])
        return {"gnn_weight": self.w_gat, "xgb_weight": self.w_xgb,
                "xgb_score": xgb_prob, "xgb_thresh": thresh,
                "route": route, "tx_type": tx_type,
                "phase": _get_phase(self.w_gat), "xgb_active": True}

    def ensemble_score(self, gnn_score: float, features: np.ndarray,
                       tx_type: str = "PAYMENT") -> dict:
        result    = self.predict(features, tx_type)
        xgb_score = result["xgb_score"]
        w_gat     = result["gnn_weight"]
        w_xgb     = result["xgb_weight"]
        final     = w_gat * gnn_score + w_xgb * xgb_score if result["xgb_active"] else gnn_score
        result["gnn_score"]   = round(float(gnn_score), 4)
        result["final_score"] = round(float(final),     4)
        return result

    def update_weights(self, f1_gat, f1_xgb, cycle=None):
        self.w_gat, self.w_xgb = update_weights_rlhf(f1_gat, f1_xgb, cycle)
        return self.w_gat, self.w_xgb

    def get_status(self) -> dict:
        w_gat, w_xgb = load_weights()
        return {
            "w_gat": w_gat, "w_xgb": w_xgb,
            "phase": _get_phase(w_gat),
            "xgb_ieee_ready": True,
            "xgb_aml_ready" : self.model_aml is not None,
            "n_feat_ieee"   : len(self.cols_ieee),
            "n_feat_aml"    : len(self.cols_aml) if self.cols_aml else 0,
            "aml_threshold" : AML_THRESHOLD,
            "progress_pct"  : round((w_gat - W_GAT_MIN) / (W_GAT_MAX - W_GAT_MIN) * 100, 1),
        }


# ══════════════════════════════════════════════════════════════
# COMPATIBILITE BACKWARD – main_production_final.py
# ══════════════════════════════════════════════════════════════

def load_ensemble_weights():
    """Lit outputs/ensemble_weights.json — poids tri-modèle LGBM/GNN/XGB."""
    try:
        data = json.load(open(WEIGHTS_PATH))
        # Format tri-modèle v2 (lgbm_weight / gnn_weight / xgb_weight)
        if "lgbm_weight" in data:
            return {
                "lgbm_weight":  float(data.get("lgbm_weight",  0.70)),
                "gnn_weight":   float(data.get("gnn_weight",   0.10)),
                "xgb_weight":   float(data.get("xgb_weight",   0.20)),
                "lgbm_f1":      float(data.get("lgbm_f1",      0.9934)),
                "gnn_f1":       float(data.get("gnn_f1",       0.9981)),
                "xgb_ieee_f1":  float(data.get("xgb_ieee_f1",  0.7452)),
                "fraud_threshold": float(data.get("fraud_threshold", 0.75)),
                "phase":        data.get("phase", "TRI_MODEL_V2"),
            }
        # Fallback : ancien format binaire GAT/XGB
        w_gat, w_xgb = load_weights()
        return {"gnn_weight": w_gat, "xgb_weight": w_xgb,
                "lgbm_weight": 0.0, "phase": _get_phase(w_gat)}
    except Exception:
        return {"lgbm_weight": 0.70, "gnn_weight": 0.10, "xgb_weight": 0.20,
                "lgbm_f1": 0.9934, "gnn_f1": 0.9981, "xgb_ieee_f1": 0.7452,
                "fraud_threshold": 0.75, "phase": "TRI_MODEL_V2"}


class EnsemblePredictor:
    """
    Wrapper de compatibilite pour main_production_final.py.
    Encapsule FraudXGBoost + GAT dans une interface unifiee.
    """
    def __init__(self, gnn_model, xgb_model, device):
        self.gnn    = gnn_model
        self.xgb    = xgb_model
        self.device = device

    def ensemble_score(self, gnn_score: float, features, tx_type: str = "PAYMENT") -> dict:
        """Delegate vers FraudXGBoost.ensemble_score avec vrai gnn_score."""
        import numpy as np
        if self.xgb is not None and hasattr(self.xgb, "ensemble_score"):
            return self.xgb.ensemble_score(gnn_score, np.array(features), tx_type=tx_type)
        # Fallback GAT seul
        return {
            "gnn_score":   round(float(gnn_score), 4),
            "xgb_score":   0.5,
            "final_score": round(float(gnn_score), 4),
            "gnn_weight":  1.0,
            "xgb_weight":  0.0,
            "route":       "none",
            "phase":       "BOOTSTRAP",
            "xgb_active":  False,
            "fraud_prob":  round(float(gnn_score), 4),
        }

    def predict(self, x, edge_index=None, batch=None):
        """Appel GNN seul (fallback sans XGBoost)."""
        import torch
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32).to(self.device)
        self.gnn.eval()
        with torch.no_grad():
            out = self.gnn(x, edge_index if edge_index is not None
                          else torch.zeros((2,0), dtype=torch.long).to(self.device))
        if isinstance(out, tuple): out = out[0]
        return float(torch.sigmoid(out).mean().item())

    def predict_ensemble(self, features, metadata=None):
        """
        Prediction ensemble complete avec routing dual-model.
        Appele par EnsembleKafkaAdapter.predict_ensemble().
        """
        import torch
        import numpy as np

        metadata   = metadata or {}
        tx_type    = metadata.get("tx_type", "PAYMENT")

        # Score GNN
        try:
            feat_t = torch.tensor(
                features[:self.gnn.in_channels if hasattr(self.gnn, "in_channels") else 64],
                dtype=torch.float32
            ).unsqueeze(0).to(self.device)
            edge = torch.zeros((2, 0), dtype=torch.long).to(self.device)
            self.gnn.eval()
            with torch.no_grad():
                out = self.gnn(feat_t, edge)
            if isinstance(out, tuple): out = out[0]
            gnn_score = float(torch.sigmoid(out).mean().item())
        except Exception as e:
            logger.warning(f"GNN inference error: {e}")
            gnn_score = 0.5

        # Score XGBoost avec routing dual-model
        try:
            feat_np = np.array(features, dtype=np.float32)
            result  = self.xgb.ensemble_score(gnn_score, feat_np, tx_type=tx_type)
            fraud_prob = result["final_score"]
            xgb_prob   = result["xgb_score"]
            gnn_weight = result["gnn_weight"]
            xgb_weight = result["xgb_weight"]
            route      = result["route"]
            phase      = result["phase"]
        except Exception as e:
            logger.warning(f"XGBoost routing error: {e}")
            fraud_prob = gnn_score
            xgb_prob   = 0.5
            gnn_weight = 1.0
            xgb_weight = 0.0
            route      = "none"
            phase      = _get_phase(load_weights()[0])

        return {
            "fraud_prob"  : round(fraud_prob, 4),
            "gnn_prob"    : round(gnn_score,  4),
            "xgb_prob"    : round(xgb_prob,   4),
            "gnn_weight"  : gnn_weight,
            "xgb_weight"  : xgb_weight,
            "route"       : route,
            "phase"       : phase,
            "tx_type"     : tx_type,
            "graph_size"  : metadata.get("graph_size",  0),
            "graph_edges" : metadata.get("graph_edges", 0),
        }
