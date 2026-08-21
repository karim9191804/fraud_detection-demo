"""
Drift Detector v1 — KS Tests sur features critiques
Détecte quand la distribution de production s'éloigne du dataset d'entraînement.
Alerte via Kafka topic fraud.alerts si p-value < 0.05.
"""

import os
import json
import logging
import threading
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from scipy import stats
from typing import Dict, List, Optional

logger = logging.getLogger("drift_detector")

# ── Configuration ────────────────────────────────────────────
REFERENCE_CSV     = "data/train_transaction.csv"
PRODUCTION_JSONL  = "data/production/transactions_2026-03.jsonl"
ALERT_THRESHOLD   = 0.05   # p-value KS test
MIN_SAMPLES       = 50     # minimum transactions pour tester
FEATURES_TO_WATCH = ["TransactionAmt", "hour", "card1", "addr1"]

# Mapping champs production → noms IEEE-CIS
FIELD_MAP = {
    "TransactionAmt": ["TransactionAmt", "amount"],
    "hour":           ["hour"],
    "card1":          ["card1"],
    "addr1":          ["addr1"],
}


class DriftDetector:
    """
    Détecte le drift entre distribution de référence (IEEE-CIS train)
    et transactions de production via test de Kolmogorov-Smirnov.
    """

    def __init__(self,
                 reference_csv: str = REFERENCE_CSV,
                 alert_threshold: float = ALERT_THRESHOLD,
                 kafka_producer=None):
        self.alert_threshold = alert_threshold
        self.kafka_producer  = kafka_producer
        self._lock           = threading.Lock()
        self._ref_data: Dict[str, np.ndarray] = {}
        self._prod_buffer: Dict[str, List[float]] = {f: [] for f in FEATURES_TO_WATCH}
        self._alert_history: List[dict] = []
        self._last_check_time = None

        # Charger les distributions de référence
        self._load_reference(reference_csv)

    def _load_reference(self, csv_path: str):
        """Charge les distributions de référence depuis le CSV d'entraînement."""
        if not os.path.exists(csv_path):
            logger.warning(f"Référence CSV absente: {csv_path}")
            return
        try:
            # Lire seulement les colonnes nécessaires (CSV lourd)
            cols_needed = list(set(
                c for aliases in FIELD_MAP.values() for c in aliases
                if c in ["TransactionAmt", "card1", "addr1"]
            ))
            # Lire un échantillon représentatif (50k lignes)
            df = pd.read_csv(csv_path,
                             usecols=lambda c: c in ["TransactionAmt", "card1",
                                                      "addr1", "TransactionDT"],
                             nrows=100_000)

            # TransactionAmt
            if "TransactionAmt" in df.columns:
                vals = df["TransactionAmt"].dropna().values
                self._ref_data["TransactionAmt"] = vals
                logger.info(f"Référence TransactionAmt: {len(vals)} samples "
                           f"(median={np.median(vals):.1f})")

            # Hour depuis TransactionDT
            if "TransactionDT" in df.columns:
                # TransactionDT = secondes depuis référence
                hours = ((df["TransactionDT"] / 3600) % 24).dropna().values
                self._ref_data["hour"] = hours
                logger.info(f"Référence hour: {len(hours)} samples "
                           f"(median={np.median(hours):.1f}h)")

            # card1
            if "card1" in df.columns:
                vals = df["card1"].dropna().values
                self._ref_data["card1"] = vals
                logger.info(f"Référence card1: {len(vals)} samples")

            # addr1
            if "addr1" in df.columns:
                vals = df["addr1"].dropna().values
                self._ref_data["addr1"] = vals
                logger.info(f"Référence addr1: {len(vals)} samples")

            logger.info(f"✅ Drift detector initialisé — "
                       f"{len(self._ref_data)} features de référence chargées")

        except Exception as e:
            logger.error(f"Erreur chargement référence: {e}")

    def add_transaction(self, tx: dict):
        """Ajoute une transaction au buffer de production."""
        with self._lock:
            for feat, aliases in FIELD_MAP.items():
                val = None
                for alias in aliases:
                    if tx.get(alias) is not None:
                        try:
                            val = float(tx[alias])
                            break
                        except (ValueError, TypeError):
                            continue
                if val is not None and not np.isnan(val):
                    self._prod_buffer[feat].append(val)

    def check_drift(self) -> Dict[str, dict]:
        """
        Lance les KS tests sur le buffer de production.
        Retourne un dict de résultats par feature.
        """
        results = {}
        with self._lock:
            buffer_snapshot = {k: list(v) for k, v in self._prod_buffer.items()}

        for feat, prod_vals in buffer_snapshot.items():
            if len(prod_vals) < MIN_SAMPLES:
                results[feat] = {
                    "status": "insufficient_data",
                    "n_prod": len(prod_vals),
                    "min_required": MIN_SAMPLES
                }
                continue

            ref_vals = self._ref_data.get(feat)
            if ref_vals is None or len(ref_vals) == 0:
                results[feat] = {"status": "no_reference"}
                continue

            try:
                # Test KS bilatéral
                ks_stat, p_value = stats.ks_2samp(ref_vals, prod_vals)
                is_drift = p_value < self.alert_threshold

                results[feat] = {
                    "status":    "drift" if is_drift else "ok",
                    "ks_stat":   round(float(ks_stat), 4),
                    "p_value":   round(float(p_value), 6),
                    "n_prod":    len(prod_vals),
                    "n_ref":     len(ref_vals),
                    "prod_mean": round(float(np.mean(prod_vals)), 2),
                    "ref_mean":  round(float(np.mean(ref_vals)),  2),
                    "prod_median": round(float(np.median(prod_vals)), 2),
                    "ref_median":  round(float(np.median(ref_vals)),  2),
                    "is_drift":  is_drift,
                }

                if is_drift:
                    logger.warning(
                        f"🚨 DRIFT DÉTECTÉ — {feat}: "
                        f"KS={ks_stat:.4f} p={p_value:.6f} "
                        f"(prod_median={np.median(prod_vals):.1f} vs "
                        f"ref_median={np.median(ref_vals):.1f})"
                    )
                else:
                    logger.info(
                        f"✅ Pas de drift — {feat}: "
                        f"KS={ks_stat:.4f} p={p_value:.4f}"
                    )

            except Exception as e:
                results[feat] = {"status": "error", "error": str(e)}

        return results

    def run_and_alert(self) -> Dict[str, dict]:
        """
        Lance les KS tests et envoie des alertes Kafka si drift détecté.
        """
        self._last_check_time = datetime.now()
        results = self.check_drift()

        drifted = [f for f, r in results.items() if r.get("is_drift")]

        if drifted:
            alert = {
                "type":      "drift_alert",
                "timestamp": self._last_check_time.isoformat(),
                "features":  drifted,
                "details":   {f: results[f] for f in drifted},
                "message":   f"Drift détecté sur {len(drifted)} features: {drifted}",
            }
            self._alert_history.append(alert)

            # Envoyer alerte Kafka
            if self.kafka_producer:
                try:
                    self.kafka_producer.send(
                        "fraud.alerts",
                        value=json.dumps(alert).encode()
                    )
                    logger.info(f"Alerte drift envoyée sur fraud.alerts")
                except Exception as e:
                    logger.warning(f"Alerte Kafka échouée: {e}")

            # Sauvegarder alerte locale
            alert_path = Path("logs/drift_alerts.json")
            alert_path.parent.mkdir(exist_ok=True)
            history = []
            if alert_path.exists():
                try:
                    history = json.loads(alert_path.read_text())
                except Exception:
                    history = []
            history.append(alert)
            # Convertir numpy types en types Python natifs
            def _to_native(obj):
                if isinstance(obj, dict):
                    return {k: _to_native(v) for k, v in obj.items()}
                if isinstance(obj, list):
                    return [_to_native(v) for v in obj]
                if isinstance(obj, (np.bool_, np.integer)):
                    return int(obj)
                if isinstance(obj, np.floating):
                    return float(obj)
                return obj
            alert_path.write_text(json.dumps(_to_native(history), indent=2))

        return results

    def reset_buffer(self):
        """Vide le buffer de production (après chaque check)."""
        with self._lock:
            for feat in self._prod_buffer:
                self._prod_buffer[feat] = []

    def get_status(self) -> dict:
        """Retourne le statut du drift detector."""
        with self._lock:
            buffer_sizes = {k: len(v) for k, v in self._prod_buffer.items()}
        return {
            "reference_features": list(self._ref_data.keys()),
            "buffer_sizes":       buffer_sizes,
            "alert_threshold":    self.alert_threshold,
            "n_alerts":           len(self._alert_history),
            "last_check":         self._last_check_time.isoformat()
                                  if self._last_check_time else None,
        }


# ── Singleton ────────────────────────────────────────────────
_detector: Optional[DriftDetector] = None

def get_drift_detector(kafka_producer=None) -> DriftDetector:
    global _detector
    if _detector is None:
        _detector = DriftDetector(kafka_producer=kafka_producer)
    return _detector


# ── Test standalone ──────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    detector = DriftDetector()
    print("\n=== Status ===")
    print(json.dumps(detector.get_status(), indent=2))

    # Simuler 100 transactions de production
    import random
    print("\n=== Simulation 100 TX production ===")
    for _ in range(100):
        tx = {
            "TransactionAmt": random.expovariate(1/150),   # montants plus élevés
            "hour":           random.randint(0, 23),
            "card1":          random.randint(1000, 18000),
            "addr1":          random.randint(100, 500),
        }
        detector.add_transaction(tx)

    print("\n=== KS Tests ===")
    results = detector.run_and_alert()
    for feat, res in results.items():
        status = res.get("status", "?")
        if status == "ok":
            print(f"  ✅ {feat}: KS={res['ks_stat']} p={res['p_value']}")
        elif status == "drift":
            print(f"  🚨 {feat}: DRIFT KS={res['ks_stat']} p={res['p_value']} "
                  f"(prod={res['prod_median']} vs ref={res['ref_median']})")
        else:
            print(f"  ⚠️  {feat}: {status}")
