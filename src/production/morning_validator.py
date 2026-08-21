"""
╔══════════════════════════════════════════════════════════════╗
║     VALIDATION MATINALE — DÉPLOIEMENT AUTOMATIQUE           ║
║                                                              ║
║  Démarre automatiquement à 07h00.                           ║
║  Compare le modèle candidat (staging) avec le modèle        ║
║  actuellement en production.                                 ║
║                                                              ║
║  Règle simple:                                               ║
║    → F1 amélioré ou stable  : déployer le nouveau modèle    ║
║    → F1 dégradé             : garder l'ancien modèle         ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import json
import time
import shutil
import logging
import threading
from datetime import datetime
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class MorningValidator:
    """
    Validation matinale automatique à 07h00.

    Workflow:
        1. Lire le rapport nocturne (night_report.json)
        2. Si fine-tuning n'a pas eu lieu → continuer avec l'ancien modèle
        3. Évaluer le modèle candidat (staging) sur le test set
        4. Comparer F1 candidat vs F1 production actuelle
        5. Décision:
               F1_candidat >= F1_production - epsilon  → DÉPLOYER
               F1_candidat <  F1_production - epsilon  → ROLLBACK
        6. Publier dans Kafka fraud.model_updates si déployé
        7. Sauvegarder rapport matin (morning_report.json)
    """

    MORNING_HOUR    = 7       # Heure de validation
    F1_TOLERANCE    = 0.002   # Tolérance: -0.2% F1 acceptée
    STAGING_PATH    = "./outputs/models/best_model_staging.pt"
    PRODUCTION_PATH = "./outputs/models/best_model_optimized.pt"
    NIGHT_REPORT    = "./outputs/metrics/night_report.json"
    MORNING_REPORT  = "./outputs/metrics/morning_report.json"

    def __init__(self,
                 test_loader,
                 device,
                 kafka_system=None,
                 rlhf_manager=None):
        """
        Args:
            test_loader  : DataLoader test set (évaluation finale)
            device       : torch device
            kafka_system : KafkaStreamingSystem pour hot-reload (optionnel)
            rlhf_manager : Pour vider les cas après déploiement
        """
        self.test_loader   = test_loader
        self.device        = device
        self.kafka_system  = kafka_system
        self.rlhf_manager  = rlhf_manager
        self._thread:      Optional[threading.Thread] = None
        self._running      = False
        self.last_report:  Optional[dict] = None

    # ── Scheduler automatique ─────────────────────────────────

    def start_scheduler(self):
        """Lance le scheduler en arrière-plan."""
        self._running = True
        self._thread  = threading.Thread(
            target=self._scheduler_loop,
            daemon=True, name="MorningValidator")
        self._thread.start()
        print(f"⏰ MorningValidator scheduler démarré "
              f"(validation automatique à {self.MORNING_HOUR}h00)")

    def stop_scheduler(self):
        self._running = False

    def _scheduler_loop(self):
        """Boucle qui attend 07h00 puis lance la validation."""
        while self._running:
            now = datetime.now()
            if now.hour == self.MORNING_HOUR and now.minute == 0:
                logger.info("🌅 07h00 — Démarrage validation matinale")
                self.run()
                time.sleep(61)
            time.sleep(30)

    # ── Validation ────────────────────────────────────────────

    def run(self, model=None) -> dict:
        """Lance la validation et décide du déploiement."""
        import torch
        from sklearn.metrics import (
            f1_score, precision_score, recall_score,
            roc_auc_score, confusion_matrix
        )

        started_at = datetime.now().isoformat()

        print("\n" + "═"*60)
        print(f"🌅 VALIDATION MATINALE — {datetime.now().strftime('%d/%m/%Y %H:%M')}")
        print("═"*60)

        # ── Lire rapport nocturne ─────────────────────────────
        night_report = self._load_night_report()

        if night_report.get("status") == "skipped":
            print(f"ℹ️  Fine-tuning ignoré hier: {night_report.get('reason','')}")
            report = {
                "status":    "no_action",
                "reason":    "Fine-tuning nocturne non exécuté",
                "night":     night_report,
                "started_at": started_at,
                "finished_at": datetime.now().isoformat(),
            }
            self._save_report(report)
            self.last_report = report
            return report

        if night_report.get("status") == "error":
            print(f"❌ Erreur nocturne: {night_report.get('reason')}")
            report = {"status": "no_action", "reason": "Erreur nocturne",
                      "night": night_report, "started_at": started_at,
                      "finished_at": datetime.now().isoformat()}
            self._save_report(report)
            return report

        # ── Charger modèle candidat ───────────────────────────
        if not os.path.exists(self.STAGING_PATH):
            print(f"❌ Modèle candidat introuvable: {self.STAGING_PATH}")
            report = {"status": "error",
                      "reason": "Fichier staging introuvable"}
            self._save_report(report)
            return report

        staging_ck = torch.load(self.STAGING_PATH, weights_only=False)

        # Charger modèle de production actuel
        prod_f1 = 0.0
        if os.path.exists(self.PRODUCTION_PATH):
            prod_ck  = torch.load(self.PRODUCTION_PATH, weights_only=False)
            prod_f1  = prod_ck.get("best_f1", 0.0)
        else:
            prod_ck  = staging_ck

        print(f"\n📊 F1 production actuelle : {prod_f1:.4f}")
        print(f"   F1 après fine-tuning   : {night_report.get('f1_after', 0):.4f}")

        # ── Charger le modèle candidat ────────────────────────
        if model is None:
            from src.models.gnn_model import HybridGAT
            candidate_model = HybridGAT(
                in_channels=14, hidden=64, heads=4, dropout=0.3, emb_dim=32
            ).to(self.device)
        else:
            candidate_model = model

        candidate_model.load_state_dict(staging_ck["model_state_dict"])
        candidate_model.eval()
        threshold = staging_ck.get("best_threshold", 0.60)

        # ── Évaluation sur test set ───────────────────────────
        print(f"\n🔬 Évaluation test set (threshold={threshold:.3f})...")
        all_probs, all_labels = [], []
        with torch.no_grad():
            for batch in self.test_loader:
                batch = batch.to(self.device)
                out   = candidate_model(batch.x, batch.edge_index)
                probs = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
                lbs   = batch.y.cpu().numpy()
                all_probs.extend(probs)
                all_labels.extend(lbs)

        all_probs  = np.array(all_probs)
        all_labels = np.array(all_labels)
        preds      = (all_probs >= threshold).astype(int)

        cand_f1        = f1_score(all_labels, preds, zero_division=0)
        cand_precision = precision_score(all_labels, preds, zero_division=0)
        cand_recall    = recall_score(all_labels, preds, zero_division=0)
        cand_auc       = roc_auc_score(all_labels, all_probs)
        cm             = confusion_matrix(all_labels, preds)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        cand_fpr       = fp / (fp + tn) if (fp + tn) > 0 else 0

        delta_f1  = cand_f1 - prod_f1
        deploy    = cand_f1 >= (prod_f1 - self.F1_TOLERANCE)

        print(f"\n   F1        : {cand_f1:.4f}  (Δ{delta_f1:+.4f})")
        print(f"   Precision : {cand_precision:.4f}")
        print(f"   Recall    : {cand_recall:.4f}")
        print(f"   ROC-AUC   : {cand_auc:.4f}")
        print(f"   FPR       : {cand_fpr:.4f}")

        # ── Décision ─────────────────────────────────────────
        print(f"\n{'═'*60}")
        if deploy:
            decision = "DEPLOYED"
            self._deploy(staging_ck, cand_f1, model)
            print(f"✅ DÉCISION: DÉPLOIEMENT")
            print(f"   Nouveau modèle activé (ΔF1={delta_f1:+.4f})")
        else:
            decision = "ROLLBACK"
            print(f"❌ DÉCISION: ROLLBACK")
            print(f"   Ancien modèle conservé (ΔF1={delta_f1:+.4f} < -{self.F1_TOLERANCE})")
        print(f"{'═'*60}\n")

        report = {
            "status":          decision,
            "deploy":          deploy,
            "f1_production":   round(prod_f1,        4),
            "f1_candidate":    round(cand_f1,         4),
            "delta_f1":        round(delta_f1,        4),
            "precision":       round(cand_precision,  4),
            "recall":          round(cand_recall,     4),
            "roc_auc":         round(cand_auc,        4),
            "fpr":             round(cand_fpr,        4),
            "threshold":       threshold,
            "night_cases":     night_report.get("cases_count", 0),
            "tolerance_used":  self.F1_TOLERANCE,
            "started_at":      started_at,
            "finished_at":     datetime.now().isoformat(),
        }
        self._save_report(report)
        self.last_report = report

        # Vider les cas RLHF après déploiement (ou rollback)
        if self.rlhf_manager:
            self.rlhf_manager.clear_after_training()

        return report

    # ── Déploiement ───────────────────────────────────────────

    def _deploy(self, checkpoint: dict, new_f1: float, live_model=None):
        """
        Copie le modèle staging → production et met à jour
        le modèle en mémoire + Kafka hot-reload.
        """
        import torch

        # Mise à jour métadonnées
        checkpoint["best_f1"]       = new_f1
        checkpoint["deployed_at"]   = datetime.now().isoformat()
        checkpoint["deployed_from"] = "rlhf_night_finetune"

        # Backup de l'ancien modèle
        if os.path.exists(self.PRODUCTION_PATH):
            backup = self.PRODUCTION_PATH.replace(".pt", "_backup.pt")
            shutil.copy2(self.PRODUCTION_PATH, backup)
            logger.info(f"Backup: {backup}")

        # Sauvegarder le nouveau modèle en production
        torch.save(checkpoint, self.PRODUCTION_PATH)
        print(f"💾 Nouveau modèle déployé: {self.PRODUCTION_PATH}")

        # Hot-reload via Kafka (si disponible)
        if self.kafka_system:
            ok = self.kafka_system.publish_model_update(
                self.PRODUCTION_PATH,
                version=f"rlhf_{datetime.now().strftime('%Y%m%d_%H%M')}"
            )
            if ok:
                print(f"📢 Hot-reload Kafka envoyé → fraud.model_updates")

        # Hot-reload en mémoire (si modèle fourni)
        if live_model is not None:
            import torch as _torch
            live_model.load_state_dict(checkpoint["model_state_dict"])
            live_model.eval()
            print(f"🔄 Modèle en mémoire rechargé")

    # ── Utils ─────────────────────────────────────────────────

    def _load_night_report(self) -> dict:
        if os.path.exists(self.NIGHT_REPORT):
            with open(self.NIGHT_REPORT) as f:
                return json.load(f)
        return {"status": "skipped", "reason": "Rapport nocturne introuvable"}

    def _save_report(self, report: dict):
        os.makedirs("./outputs", exist_ok=True)
        with open(self.MORNING_REPORT, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info(f"Rapport matin: {self.MORNING_REPORT}")

    def get_last_report(self) -> Optional[dict]:
        """Retourne le dernier rapport, ou charge depuis disque."""
        if self.last_report:
            return self.last_report
        if os.path.exists(self.MORNING_REPORT):
            with open(self.MORNING_REPORT) as f:
                return json.load(f)
        return None
