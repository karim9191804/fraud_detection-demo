"""
gnn_model.py — HybridGAT for IBM AML fraud detection.
Replaces the deprecated HybridTGAT (IEEE-CIS).
Trained on IBM AML dataset (real account->account graph).
Checkpoint: outputs/models/gnn_aml.pt
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class HybridGAT(torch.nn.Module):
    """
    2-layer Graph Attention Network for AML detection.
    in_ch=11 features (structural + train-lookup label features).
    """
    def __init__(self, in_ch=11, hidden=64, heads=4, dropout=0.3):
        super().__init__()
        self.drop  = dropout
        self.conv1 = GATConv(in_ch,        hidden, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden*heads, hidden, heads=1,     dropout=dropout)
        self.bn1   = torch.nn.BatchNorm1d(hidden * heads)
        self.bn2   = torch.nn.BatchNorm1d(hidden)
        self.head  = torch.nn.Sequential(
            torch.nn.Linear(hidden, 32),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(32, 1),
        )

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.drop, training=self.training)
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.elu(x)
        return self.head(x).squeeze(-1)
