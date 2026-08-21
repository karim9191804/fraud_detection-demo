"""
EMBEDDING FUSION — GNN embeddings → XGB/LGBM + SHAP
"""
import numpy as np
import torch
import pickle
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

class EmbeddingFusion:
    def __init__(self, gnn_model, device, lgbm_model=None, n_pca=10):
        self.gnn     = gnn_model
        self.device  = device
        self.lgbm    = lgbm_model
        self.n_pca   = n_pca
        self.pca     = PCA(n_components=n_pca)
        self.scaler  = StandardScaler()
        self._fitted = False
        self._explainer = None

        self.feature_names = (
            ['amount_norm','velocity_1h','velocity_24h',
             'country_risk','impossible_geo','is_night',
             'distance_km','hour','is_weekend',
             'amount_log','is_round','is_high','vel_ratio']
            + [f'gnn_emb_{i}' for i in range(n_pca)]
        )
        print(f"✅ EmbeddingFusion | PCA={n_pca} | SHAP={SHAP_AVAILABLE}")

    def get_embedding(self, feat14: list) -> np.ndarray:
        x  = torch.tensor([feat14], dtype=torch.float32).to(self.device)
        ei = torch.zeros((2,0), dtype=torch.long).to(self.device)
        self.gnn.eval()
        with torch.no_grad():
            _, emb = self.gnn(x, ei)
        return emb.cpu().numpy()[0]

    def fit_pca(self, feat14_batch: list):
        embs = np.array([self.get_embedding(f) for f in feat14_batch])
        self.pca.fit(embs)
        self._fitted = True
        var = self.pca.explained_variance_ratio_.sum() * 100
        print(f"✅ PCA fitted | variance expliquée: {var:.1f}%")

    def fuse(self, feat14: list) -> np.ndarray:
        emb = self.get_embedding(feat14)
        if self._fitted:
            emb_pca = self.pca.transform(emb.reshape(1,-1))[0]
        else:
            emb_pca = emb[:self.n_pca]
        return np.concatenate([feat14, emb_pca])

    def init_shap(self, X_background: np.ndarray):
        if not SHAP_AVAILABLE or self.lgbm is None:
            return
        self._explainer = shap.TreeExplainer(self.lgbm)
        print("✅ SHAP TreeExplainer initialisé")

    def explain(self, feat14: list) -> dict:
        """SHAP sur les 13 features LGBM (pas les features fusionnées GNN)."""
        if not SHAP_AVAILABLE or self._explainer is None:
            return self._fallback_explain(feat14)

        # LGBM attend 13 features — on prend les 13 premières de feat14
        feat_lgbm = np.array(feat14[:13], dtype=np.float32).reshape(1, -1)
        sv = self._explainer.shap_values(feat_lgbm)
        if isinstance(sv, list):
            sv = sv[1]
        sv = sv[0]

        # Noms des 13 features LGBM
        lgbm_names = [
            "amount_norm", "velocity_1h", "velocity_24h",
            "country_risk", "impossible_geo", "night_flag",
            "distance_norm", "hour_norm", "is_weekend",
            "log_amount", "round_amount", "is_high_amount",
            "velocity_ratio"
        ]

        idx = np.argsort(np.abs(sv))[::-1][:5]
        top = []
        for i in idx:
            name = lgbm_names[i] if i < len(lgbm_names) else f"f{i}"
            top.append({
                "feature":    name,
                "shap_value": round(float(sv[i]), 4),
                "direction":  "→ FRAUDE" if sv[i] > 0 else "→ LÉGITIME"
            })

        return {
            "top_features": top,
            "decision":     self._human_text(top, feat14),
            "base_value":   float(self._explainer.expected_value
                                  if not isinstance(self._explainer.expected_value, list)
                                  else self._explainer.expected_value[1]),
            "shap_ok":      True
        }

    def _human_text(self, top: list, feat14: list) -> str:
        MAP = {
            'impossible_geo': "géolocalisation impossible",
            'velocity_1h':    f"velocity élevée ({feat14[1]:.0f} TX/h)",
            'country_risk':   "pays à risque élevé",
            'is_night':       "transaction nocturne (02h-05h)",
            'distance_km':    f"distance géo ({feat14[6]*2000:.0f} km)",
            'amount_norm':    "montant anormal",
            'is_high':        "montant très élevé",
        }
        reasons = []
        for f in top:
            if f["shap_value"] > 0:
                for k, v in MAP.items():
                    if k in f["feature"]:
                        reasons.append(v)
                        break
                else:
                    if "gnn_emb" in f["feature"]:
                        reasons.append("comportement réseau suspect (GNN)")
        if not reasons:
            return "✅ Aucun signal suspect"
        return "🚨 " + " | ".join(reasons[:3])

    def _fallback_explain(self, feat14: list) -> dict:
        names   = ['amount','velocity_1h','velocity_24h','country_risk',
                   'impossible_geo','is_night','distance_km','hour',
                   'is_weekend','amount_log','is_round','is_high','vel_ratio']
        weights = [0.15,0.20,0.10,0.15,0.25,0.05,0.10,0.02,0.01,0.05,0.03,0.08,0.05]
        scores  = [abs(v)*w for v,w in zip(feat14, weights)]
        idx     = np.argsort(scores)[::-1][:5]
        top     = [{"feature": names[i] if i<len(names) else f"f{i}",
                    "shap_value": round(feat14[i]*weights[i],4),
                    "direction": "→ FRAUDE" if feat14[i]>0 else "→ LÉGITIME"}
                   for i in idx]
        return {"top_features": top,
                "decision":     self._human_text(top, feat14),
                "base_value":   0.5, "shap_ok": False}

    def save(self, path="./outputs/models/embedding_fusion.pkl"):
        with open(path,"wb") as f:
            pickle.dump({"pca":self.pca,"scaler":self.scaler,
                         "fitted":self._fitted,"n_pca":self.n_pca}, f)
        print(f"✅ EmbeddingFusion sauvegardé → {path}")

    def load(self, path="./outputs/models/embedding_fusion.pkl"):
        if os.path.exists(path):
            with open(path,"rb") as f:
                d = pickle.load(f)
            self.pca=d["pca"]; self.scaler=d["scaler"]
            self._fitted=d["fitted"]; self.n_pca=d["n_pca"]
            print(f"✅ EmbeddingFusion chargé ← {path}")
