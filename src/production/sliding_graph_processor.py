"""
SlidingGraphProcessor — Graphe glissant pour GAT en production temps réel.
Maintient un buffer des N dernières transactions et construit edge_index
automatiquement basé sur les relations client/montant/device.
"""
import torch
import numpy as np
from collections import deque
from typing import Optional
import logging

logger = logging.getLogger(__name__)

class SlidingGraphProcessor:
    """
    Buffer glissant de N transactions qui construit automatiquement
    le graphe de relations pour le GAT.
    
    Relations détectées :
    - Même client_id
    - Même montant (±5%)
    - Même device/localisation
    - Similarité cosine features > 0.85
    """

    def __init__(self, window_size: int = 20, feature_dim: int = 11,
                 sim_threshold: float = 0.85):
        self.window_size    = window_size
        self.feature_dim    = feature_dim
        self.sim_threshold  = sim_threshold

        # Buffers
        self.features_buf   = deque(maxlen=window_size)
        self.metadata_buf   = deque(maxlen=window_size)
        self.labels_buf     = deque(maxlen=window_size)

        # Stats RLHF
        self.rlhf_updates   = 0
        self.gnn_weight     = 0.35
        self.xgb_weight     = 0.65

    def add_transaction(self, features: np.ndarray, metadata: dict,
                        label: Optional[int] = None):
        """Ajoute une transaction au buffer glissant."""
        feat = np.array(features, dtype=np.float32).flatten()
        feat = np.nan_to_num(feat, nan=0.0, posinf=1.0, neginf=-1.0)
        if feat.shape[0] != self.feature_dim:
            raise ValueError(
                f"SlidingGraphProcessor: vecteur de {feat.shape[0]} features reçu, "
                f"feature_dim={self.feature_dim} attendu. "
                f"Instanciez avec SlidingGraphProcessor(feature_dim={feat.shape[0]}) "
                f"ou vérifiez _extract_gnn_features()."
            )
        feat_padded = self._pad_features(feat)
        self.features_buf.append(feat_padded)
        self.metadata_buf.append(metadata)
        self.labels_buf.append(label)

    def _pad_features(self, feat: np.ndarray) -> np.ndarray:
        """Pad ou tronque les features à feature_dim."""
        if len(feat) >= self.feature_dim:
            return feat[:self.feature_dim]
        return np.pad(feat, (0, self.feature_dim - len(feat)))

    def build_edge_index(self) -> torch.Tensor:
        """
        Construit edge_index depuis le buffer courant.
        Connecte deux transactions si elles partagent une relation.
        """
        n = len(self.features_buf)
        if n < 2:
            return torch.zeros(2, 0, dtype=torch.long)

        buf_feat = list(self.features_buf)
        buf_meta = list(self.metadata_buf)
        edges = set()

        for i in range(n):
            for j in range(i + 1, n):
                if self._are_related(buf_feat[i], buf_feat[j],
                                     buf_meta[i],  buf_meta[j]):
                    edges.add((i, j))
                    edges.add((j, i))

        if not edges:
            # Connecter chaque TX à ses 2 voisins temporels
            for i in range(n - 1):
                edges.add((i, i + 1))
                edges.add((i + 1, i))

        edge_list = list(edges)
        return torch.tensor(edge_list, dtype=torch.long).t().contiguous()

    def _are_related(self, feat_i, feat_j, meta_i, meta_j) -> bool:
        """Vérifie si deux transactions sont liées."""
        # Relation 1 — même client
        if (meta_i.get('client_id') and
                meta_i.get('client_id') == meta_j.get('client_id')):
            return True

        # Relation 2 — même montant ±5%
        amt_i = meta_i.get('amount', 0)
        amt_j = meta_j.get('amount', 0)
        if amt_i > 0 and amt_j > 0:
            if abs(amt_i - amt_j) / max(amt_i, amt_j) < 0.05:
                return True

        # Relation 3 — même compte destination
        if (meta_i.get('account_to') and
                meta_i.get('account_to') == meta_j.get('account_to')):
            return True

        # Relation 4 — même localisation
        if (meta_i.get('location') and meta_i.get('location') != 'IEEE-CIS-REAL'
                and meta_i.get('location') == meta_j.get('location')):
            return True

        # Relation 5 — similarité cosine features > threshold
        norm_i = np.linalg.norm(feat_i)
        norm_j = np.linalg.norm(feat_j)
        if norm_i > 0 and norm_j > 0:
            sim = np.dot(feat_i, feat_j) / (norm_i * norm_j)
            if sim > self.sim_threshold:
                return True

        return False

    def get_graph_tensors(self, device='cpu'):
        """
        Retourne (x, edge_index) pour le GAT.
        x           : [N, feature_dim] features de toutes les TX du buffer
        edge_index  : [2, E] relations entre TX
        """
        if not self.features_buf:
            x = torch.zeros(1, self.feature_dim)
            edge_index = torch.zeros(2, 0, dtype=torch.long)
            return x.to(device), edge_index.to(device)

        x = torch.FloatTensor(np.array(list(self.features_buf)))
        edge_index = self.build_edge_index()
        return x.to(device), edge_index.to(device)

    def update_gnn_weight_rlhf(self, gnn_f1: float):
        """
        Met à jour le poids GNN selon son F1 RLHF.
        Plus le F1 GNN augmente, plus son poids augmente.
        """
        self.rlhf_updates += 1
        # Poids GNN augmente progressivement avec F1
        if gnn_f1 > 0.80:
            self.gnn_weight = min(0.60, self.gnn_weight + 0.05)
        elif gnn_f1 > 0.70:
            self.gnn_weight = min(0.50, self.gnn_weight + 0.02)
        elif gnn_f1 < 0.50:
            self.gnn_weight = max(0.10, self.gnn_weight - 0.05)
        
        self.xgb_weight = 1.0 - self.gnn_weight
        logger.info(
            f"RLHF update #{self.rlhf_updates} | "
            f"GNN F1={gnn_f1:.3f} | "
            f"Poids: GNN={self.gnn_weight:.2f} XGB={self.xgb_weight:.2f}"
        )
        return self.gnn_weight, self.xgb_weight
