import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from src.core.pipeline import FraudDetectionSystem
from src.models.gnn_model import HybridGAT

def main():
    gnn = HybridGAT()
    system = FraudDetectionSystem(gnn_model=gnn, threshold=0.75, device="cpu")

    tx = {
        "amount": 100.0,
        "TransactionAmt": 100.0,
        "TransactionDT": 100000,
        "card1": 1234,
        "card2": 200,
        "addr1": 10,
        "addr2": 20,
        "C1": 1,
        "C2": 2,
        "C5": 0,
        "C11": 1,
        "C13": 0,
        "C14": 0,
        "D1": 5,
        "D3": 0,
        "D4": 0,
        "D10": 1
    }

    result = system.predict(tx)
    print("RESULT =", result)

if __name__ == "__main__":
    main()
