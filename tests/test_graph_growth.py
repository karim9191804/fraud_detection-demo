import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from src.production.sliding_graph_processor import SlidingGraphProcessor
import numpy as np

def main():
    sgp = SlidingGraphProcessor(window_size=5, feature_dim=14)

    txs = [
        (np.ones(14), {"client_id": "c1", "amount": 100, "location": "Tunis"}),
        (np.ones(14) * 1.01, {"client_id": "c1", "amount": 102, "location": "Tunis"}),
        (np.ones(14) * 0.99, {"client_id": "c2", "amount": 101, "location": "Tunis"}),
    ]

    for i, (feat, meta) in enumerate(txs, 1):
        sgp.add_transaction(feat, meta)
        x, edge_index = sgp.get_graph_tensors()
        print(f"STEP {i}: nodes={x.shape[0]}, edges={edge_index.shape[1]}")

if __name__ == "__main__":
    main()
