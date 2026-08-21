from src.production.ensemble_pipeline import EnsemblePipeline

class FraudDetectionSystem:
    def __init__(self, gnn_model, threshold=0.75, device="cpu"):
        self.threshold = threshold
        self.pipeline = EnsemblePipeline(
            gnn_model=gnn_model,
            xgb_path=None,
            cols_path=None,
            device=device
        )

    def predict(self, tx: dict):
        result = self.pipeline.predict(tx)
        score = result.get("fraud_prob", result.get("score", 0.0))

        if score >= self.threshold:
            decision = "RED"
        elif score >= 0.50:
            decision = "ORANGE"
        else:
            decision = "GREEN"

        return {
            "score": score,
            "decision": decision,
            "details": result
        }
