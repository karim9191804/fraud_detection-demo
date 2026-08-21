"""
╔══════════════════════════════════════════════════════════════╗
║    EXPERT FEEDBACK LEARNING MANAGER V2 (Human-in-the-Loop)  ║
║                                                              ║
║  Collecte décisions EXPERT avec signaux réels complets       ║
║  velocity / géographie / device / heure / z-score montant   ║
║  Fine-tuning GNN + XGBoost chaque nuit à 22h00               ║
║  Poids ensemble mis à jour après chaque cycle réussi         ║
║                                                              ║
║  Note IEEE : ce module implémente un "expert-in-the-loop     ║
║  feedback learning" (et non RLHF au sens LLM du terme).      ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import json
import logging
import threading
import numpy as np
from datetime import datetime, time as dtime
from typing import List, Dict, Optional, Any

logger = logging.getLogger(__name__)

RLHF_DATA_FILE   = "./outputs/metrics/rlhf_training_data.json"
METRICS_LOG_FILE = "./outputs/metrics/metrics_history.json"


class RLHFCase:
    """
    Un cas RLHF enrichi avec tous les signaux réels.
    Chaque signal aide le modèle à comprendre POURQUOI c'est une fraude.
    """
    def __init__(
        self,
        tx_id:        str,
        features:     list,
        expert_label: int,        # 1=FRAUD, 0=LEGIT
        expert_note:  str   = "",
        fraud_prob:   float = 0.0,
        gnn_prob:     float = 0.0,
        xgb_prob:     float = 0.0,
        amount:       float = 0.0,
        tx_type:      str   = "",
        client_name:  str   = "",
        device:       str   = "",
        location:     str   = "",
        # ── Signaux réels (nouveaux) ───────────────────────────
        velocity_1h:      int   = 0,
        velocity_24h:     int   = 0,
        velocity_alert:   bool  = False,
        impossible_geo:   bool  = False,
        device_is_new:    bool  = False,
        night_transaction:bool  = False,
        amount_zscore:    float = 0.0,
        is_ambiguous:     bool  = False,
    ):
        self.tx_id         = tx_id
        self.features      = features
        self.expert_label  = expert_label
        self.expert_note   = expert_note
        self.fraud_prob    = fraud_prob
        self.gnn_prob      = gnn_prob
        self.xgb_prob      = xgb_prob
        self.amount        = amount
        self.tx_type       = tx_type
        self.client_name   = client_name
        self.device        = device
        self.location      = location
        self.timestamp     = datetime.now().isoformat()

        # ── Signaux réels ──────────────────────────────────────
        self.velocity_1h       = velocity_1h
        self.velocity_24h      = velocity_24h
        self.velocity_alert    = velocity_alert
        self.impossible_geo    = impossible_geo
        self.device_is_new     = device_is_new
        self.night_transaction = night_transaction
        self.amount_zscore     = amount_zscore
        self.is_ambiguous      = is_ambiguous

        # ── Nombre de signaux actifs (0-5) ─────────────────────
        self.risk_signals = sum([
            velocity_alert,
            impossible_geo,
            device_is_new,
            night_transaction,
            amount_zscore > 3.0,
        ])

        # ── Erreurs modèle ─────────────────────────────────────
        model_said_fraud         = fraud_prob >= 0.40
        self.is_false_positive   = (model_said_fraud and expert_label == 0)
        self.is_false_negative   = (not model_said_fraud and expert_label == 1)
        self.is_true_positive    = (model_said_fraud and expert_label == 1)
        self.is_true_negative    = (not model_said_fraud and expert_label == 0)

    def to_dict(self) -> dict:
        return {
            # ── Identifiant
            "tx_id":            self.tx_id,
            "timestamp":        self.timestamp,
            # ── Label expert
            "expert_label":     self.expert_label,
            "expert_note":      self.expert_note,
            # ── Scores IA
            "fraud_prob":       self.fraud_prob,
            "gnn_prob":         self.gnn_prob,
            "xgb_prob":         self.xgb_prob,
            # ── Transaction
            "amount":           self.amount,
            "tx_type":          self.tx_type,
            "client_name":      self.client_name,
            "device":           self.device,
            "location":         self.location,
            # ── Erreurs modèle
            "is_fp":            self.is_false_positive,
            "is_fn":            self.is_false_negative,
            "is_tp":            self.is_true_positive,
            "is_tn":            self.is_true_negative,
            # ── Signaux réels (production bancaire)
            "velocity_1h":      self.velocity_1h,
            "velocity_24h":     self.velocity_24h,
            "velocity_alert":   self.velocity_alert,
            "impossible_geo":   self.impossible_geo,
            "device_is_new":    self.device_is_new,
            "night_transaction":self.night_transaction,
            "amount_zscore":    self.amount_zscore,
            "is_ambiguous":     self.is_ambiguous,
            "risk_signals":     self.risk_signals,
            # ── Features GNN
            "features_len":     len(self.features),
            "features":         self.features,
        }


class RLHFManagerV2:
    """
    Gestionnaire RLHF complet — production bancaire réelle.
    Collecte → Stratification → Fine-tuning nocturne.
    """

    def __init__(self):
        self.cases: List[RLHFCase] = []
        self._lock = threading.Lock()
        self.min_f1_threshold = 0.50  # seuil RLHF déploiement
        self._load_existing()

    def _load_existing(self):
        if os.path.exists(RLHF_DATA_FILE):
            try:
                with open(RLHF_DATA_FILE) as f:
                    data = json.load(f)
                for d in data:
                    try:
                        case = RLHFCase(
                            tx_id        = d.get("tx_id", ""),
                            features     = d.get("features", []),
                            expert_label = int(d.get("label", d.get("expert_label", 0))),
                            expert_note  = d.get("expert_note", ""),
                            fraud_prob   = float(d.get("fraud_prob", 0.5)),
                            amount       = float(d.get("amount", 0)),
                        )
                        self.cases.append(case)
                    except Exception as e:
                        logger.warning(f"Erreur cas RLHF: {e}")
                logger.info(f"📂 RLHF: {len(self.cases)} cas chargés")
            except Exception as e:
                logger.warning(f"Erreur chargement RLHF: {e}")

    def _save(self):
        os.makedirs("./outputs", exist_ok=True)
        with open(RLHF_DATA_FILE, "w") as f:
            json.dump([c.to_dict() for c in self.cases], f,
                      indent=2, ensure_ascii=False)

    def record_expert_decision(
        self,
        tx_id:        str,
        features:     list,
        expert_label: int,
        expert_note:  str  = "",
        tx_info:      dict = None,
    ) -> RLHFCase:
        """
        Enregistre une décision expert avec tous les signaux réels.
        Appelé dès que l'expert valide une transaction.
        """
        tx_info = tx_info or {}

        case = RLHFCase(
            tx_id         = tx_id,
            features      = features,
            expert_label  = expert_label,
            expert_note   = expert_note,
            # Scores IA
            fraud_prob    = tx_info.get("fraud_prob",  0),
            gnn_prob      = tx_info.get("gnn_prob",    0),
            xgb_prob      = tx_info.get("xgb_prob",    0),
            # Transaction
            amount        = tx_info.get("amount",      0),
            tx_type       = tx_info.get("tx_type",     ""),
            client_name   = tx_info.get("client_name", ""),
            device        = tx_info.get("device",      ""),
            location      = tx_info.get("location",    ""),
            # ── Signaux réels — extraits de la transaction ─────
            velocity_1h       = int(tx_info.get("velocity_1h",       0)),
            velocity_24h      = int(tx_info.get("velocity_24h",      0)),
            velocity_alert    = bool(tx_info.get("velocity_alert",   False)),
            impossible_geo    = bool(tx_info.get("impossible_geo",   False)),
            device_is_new     = bool(tx_info.get("device_is_new",    False)),
            night_transaction = bool(tx_info.get("night_transaction",False)),
            amount_zscore     = float(tx_info.get("amount_zscore",   0.0)),
            is_ambiguous      = bool(tx_info.get("is_ambiguous",     False)),
        )

        with self._lock:
            existing_ids = {c.tx_id for c in self.cases}
            if tx_id not in existing_ids:
                self.cases.append(case)
                self._save()
                label_str = "FRAUD" if expert_label == 1 else "LÉGIT"
                signals   = f"vel={case.velocity_alert} geo={case.impossible_geo} night={case.night_transaction}"
                logger.info(f"✅ RLHF: {tx_id} → {label_str} [{signals}]")
            else:
                logger.info(f"⚠️  Doublon ignoré: {tx_id}")
        return case

    def get_stats(self) -> dict:
        with self._lock:
            cases = list(self.cases)
        if not cases:
            return {"total": 0, "fraud": 0, "legit": 0,
                    "fp": 0, "fn": 0, "tp": 0, "tn": 0}

        fraud = sum(1 for c in cases if c.expert_label == 1)
        legit = sum(1 for c in cases if c.expert_label == 0)
        fp    = sum(1 for c in cases if c.is_false_positive)
        fn    = sum(1 for c in cases if c.is_false_negative)

        # Signaux actifs dans les erreurs
        fp_fn_cases = [c for c in cases if c.is_false_positive or c.is_false_negative]
        vel_in_errors = sum(1 for c in fp_fn_cases if c.velocity_alert)
        geo_in_errors = sum(1 for c in fp_fn_cases if c.impossible_geo)

        return {
            "total":          len(cases),
            "fraud":          fraud,
            "legit":          legit,
            "balance_pct":    round(fraud / len(cases) * 100, 1),
            "fp":             fp,
            "fn":             fn,
            "tp":             sum(1 for c in cases if c.is_true_positive),
            "tn":             sum(1 for c in cases if c.is_true_negative),
            "ambiguous":      sum(1 for c in cases if c.is_ambiguous),
            # Signaux dans les erreurs → aide diagnostic
            "vel_in_errors":  vel_in_errors,
            "geo_in_errors":  geo_in_errors,
            "last_case":      cases[-1].timestamp if cases else None,
        }

    def get_training_batch(self, min_cases: int = 5) -> Optional[dict]:
        """
        Prépare un batch STRATIFIÉ pour le fine-tuning.
        Priorité FP+FN → modèle apprend ses erreurs en premier.
        """
        with self._lock:
            cases = list(self.cases)

        if len(cases) < min_cases:
            return None

        # ── Stratification ─────────────────────────────────────
        import random
        fp_fn     = [c for c in cases if c.is_false_positive or c.is_false_negative]
        tp_ambig  = [c for c in cases if c.is_true_positive and c.is_ambiguous]
        tp_normal = [c for c in cases if c.is_true_positive and not c.is_ambiguous]
        tn        = [c for c in cases if c.is_true_negative]

        # TN : max 2× les fraudes pour éviter déséquilibre
        n_fraud  = len(fp_fn) + len(tp_ambig) + len(tp_normal)
        max_tn   = max(n_fraud * 2, min_cases)
        tn_sample = random.sample(tn, min(len(tn), max_tn)) if tn else []

        stratified = fp_fn + tp_ambig + tp_normal + tn_sample

        # Fallback si stratification vide
        if not stratified:
            stratified = cases

        features_list = [c.features for c in stratified]
        labels        = [c.expert_label for c in stratified]

        logger.info(f"📊 Batch RLHF stratifié: "
                    f"FP+FN={len(fp_fn)} TP_ambig={len(tp_ambig)} "
                    f"TP={len(tp_normal)} TN={len(tn_sample)}")

        return {
            "features":  features_list,
            "labels":    labels,
            "cases":     stratified,
            "n_fraud":   sum(labels),
            "n_legit":   len(labels) - sum(labels),
            "total":     len(labels),
            # Métadonnées pour le fine-tuning
            "n_fp_fn":   len(fp_fn),
            "n_ambig":   len(tp_ambig),
        }

    def clear_after_finetune(self):
        backup = f"./outputs/metrics/rlhf_backup_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
        with open(backup, "w") as f:
            json.dump([c.to_dict() for c in self.cases], f, indent=2)
        with self._lock:
            self.cases = []
        self._save()
        logger.info(f"✅ RLHF réinitialisé (backup: {backup})")


    # ══════════════════════════════════════════════════════════════
    # MÉTHODES UTILITAIRES
    # ══════════════════════════════════════════════════════════════

    def save_cases(self):
        """Sauvegarde les cas RLHF sur disque."""
        with self._lock:
            os.makedirs(os.path.dirname(RLHF_DATA_FILE), exist_ok=True)
            with open(RLHF_DATA_FILE, "w") as f:
                json.dump([c.to_dict() for c in self.cases], f,
                          indent=2, ensure_ascii=False)
        logger.info(f"💾 RLHF sauvegardé: {len(self.cases)} cas → {RLHF_DATA_FILE}")

    def load_cases(self):
        """Recharge les cas depuis le disque."""
        self._load_existing()

    def add_case(self, case: "RLHFCase"):
        """Ajoute un cas et auto-save tous les 10 cas."""
        with self._lock:
            # Éviter doublons
            existing_ids = {c.tx_id for c in self.cases}
            if case.tx_id in existing_ids:
                return
            self.cases.append(case)
            if len(self.cases) % 10 == 0:
                # save sans lock (déjà dans le lock)
                os.makedirs(os.path.dirname(RLHF_DATA_FILE), exist_ok=True)
                with open(RLHF_DATA_FILE, "w") as f:
                    json.dump([c.to_dict() for c in self.cases], f,
                              indent=2, ensure_ascii=False)

    def export_to_csv(self, path: str = "data/rlhf_export.csv"):
        """Exporte les cas RLHF en CSV."""
        import csv
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with self._lock:
            cases = list(self.cases)
        if not cases:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cases[0].to_dict().keys())
            writer.writeheader()
            for c in cases:
                writer.writerow(c.to_dict())
        logger.info(f"📊 Export CSV: {len(cases)} cas → {path}")

    # ══════════════════════════════════════════════════════════════
    # CYCLE RLHF NOCTURNE
    # ══════════════════════════════════════════════════════════════

    def run_gnn_rlhf_cycle(self) -> dict:
        """Cycle RLHF nocturne : fine-tune GNN sur les cas collectés."""
        from sklearn.metrics import f1_score, precision_score, recall_score

        min_cases = 20
        with self._lock:
            n_cases = len(self.cases)

        if n_cases < min_cases:
            return {"status": "insufficient_data",
                    "message": f"{n_cases}/{min_cases} cas disponibles"}

        batch = self.get_training_batch(min_cases=min_cases)
        if batch is None:
            return {"status": "insufficient_data", "message": "Batch vide"}

        X = [x for x in batch["features"] if x and len(x) >= 13]
        y_full = batch["labels"]
        y = [y_full[i] for i, x in enumerate(batch["features"])
             if x and len(x) >= 13]

        if not X:
            return {"status": "insufficient_data",
                    "message": f"{n_cases} cas chargés mais 0 features valides"}

        # Split 80/20 stratifié
        try:
            from sklearn.model_selection import train_test_split
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y)
        except ValueError:
            split  = int(0.8 * len(X))
            X_train, X_val = X[:split], X[split:]
            y_train, y_val = y[:split], y[split:]

        logger.info(f"  train_size={len(X_train)}, val_size={len(X_val)}")

        ft_result  = self._fine_tune_gnn(X_train, y_train, epochs=2)
        val_preds  = self._evaluate_gnn(X_val)
        val_f1     = f1_score(y_val, val_preds, zero_division=0)
        val_prec   = precision_score(y_val, val_preds, zero_division=0)
        val_recall = recall_score(y_val, val_preds, zero_division=0)

        logger.info(f"  val_f1={val_f1:.4f}  prec={val_prec:.4f}  "
                    f"recall={val_recall:.4f}")

        min_f1 = getattr(self, "min_f1_threshold", 0.65)
        if val_f1 >= min_f1:
            deploy_result = self._deploy_gnn()
            weight_result = self._update_ensemble_weights(val_f1)
            # save_metrics_snapshot est définie au niveau module
            save_metrics_snapshot({
                "f1": val_f1, "precision": val_prec,
                "recall": val_recall,
                "gnn_weight": weight_result.get("new_gnn_weight", 0.10),
                "xgb_weight": weight_result.get("new_xgb_weight", 0.20),
                "rlhf_cycle": weight_result.get("cycle_count",    0),
            })
            self.clear_after_finetune()
            return {"status": "deployed", "val_f1": val_f1,
                    "val_prec": val_prec, "val_recall": val_recall,
                    "deploy": deploy_result, "weights": weight_result}
        else:
            return {"status": "low_f1", "val_f1": val_f1,
                    "message": f"F1 {val_f1:.4f} < seuil {min_f1:.2f}"}

    def _fine_tune_gnn(self, X_train: list, y_train: list,
                       epochs: int = 2) -> dict:
        """Fine-tune le GNN HybridGAT sur les cas RLHF."""
        try:
            import torch
            from src.models.gnn_model import HybridGAT

            model_path = "./outputs/models/best_model_optimized.pt"
            if not os.path.exists(model_path):
                return {"val_f1": 0.0, "error": "best_model.pt absent"}

            checkpoint = torch.load(model_path, map_location="cpu",
                                    weights_only=False)
            model = HybridGAT(in_channels=14, hidden=64, heads=4)
            raw_sd   = checkpoint.get("model_state_dict", checkpoint)
            fixed_sd = {k.replace("classifier.", "cls."): v for k, v in raw_sd.items()}
            model.load_state_dict(fixed_sd, strict=False)
            model.train()

            optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
            criterion = torch.nn.CrossEntropyLoss()

            # Padding 13 → 14 dimensions (GNN attend in_channels=14)
            X_padded = [x[:13] + [0.0] for x in X_train]
            X_tensor = torch.tensor(X_padded, dtype=torch.float32)
            y_tensor = torch.tensor(y_train,  dtype=torch.long)
            edge_index = torch.zeros((2, 0),  dtype=torch.long)

            losses = []
            for epoch in range(epochs):
                optimizer.zero_grad()
                logits, _ = model(X_tensor, edge_index)
                loss = criterion(logits, y_tensor)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
                logger.info(f"    epoch {epoch+1}/{epochs}  loss={loss:.4f}")

            # FIX : évaluation sur split val interne (20% des données)
            model.eval()
            n_val  = max(1, len(X_train) // 5)
            n_tr   = len(X_train) - n_val
            X_val_t = X_tensor[n_tr:]
            y_val_t = y_tensor[n_tr:]

            with torch.no_grad():
                logits_ft, _ = model(X_val_t, torch.zeros((2,0), dtype=torch.long))
                preds_val = torch.argmax(logits_ft, dim=1).numpy()
            from sklearn.metrics import f1_score
            val_f1 = f1_score(y_val_t.numpy(), preds_val, zero_division=0)

            # Sauvegarder les poids fine-tunés
            torch.save({"model_state_dict": model.state_dict(),
                        "rlhf_fine_tuned":  True,
                        "val_f1":           val_f1,
                        "losses":           losses,
                        "fine_tune_ts":     __import__("datetime").datetime.now().isoformat()},
                       "./outputs/models/best_model_rlhf.pt")

            logger.info(f"✅ _fine_tune_gnn terminé | val_f1={val_f1:.4f} | losses={[round(l,4) for l in losses]}")
            return {"val_f1": val_f1, "losses": losses, "epochs": epochs}

        except Exception as e:
            logger.warning(f"⚠️  _fine_tune_gnn error: {e}")
            return {"val_f1": 0.0, "error": str(e)}

    def _evaluate_gnn(self, X_val: list, y_val: list = None) -> dict:
        """Évalue le GNN sur le jeu de validation RLHF.
        Retourne un dict de métriques {f1, auc, precision, recall}.
        """
        try:
            import torch, numpy as np
            from src.models.gnn_model import HybridGAT
            from sklearn.metrics import (f1_score, roc_auc_score,
                                         precision_score, recall_score,
                                         precision_recall_curve)

            if not X_val:
                return {"f1": 0.0, "auc": 0.0, "precision": 0.0, "recall": 0.0, "n": 0}

            # FIX : utiliser best_model_rlhf.pt si disponible, sinon best_model_optimized.pt
            model_path = ("./outputs/models/best_model_rlhf.pt"
                          if os.path.exists("./outputs/models/best_model_rlhf.pt")
                          else "./outputs/models/best_model_optimized.pt")

            checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
            model = HybridGAT(in_channels=14, hidden=64, heads=4)
            raw_sd   = checkpoint.get("model_state_dict", checkpoint)
            fixed_sd = {k.replace("classifier.", "cls."): v for k, v in raw_sd.items()}
            model.load_state_dict(fixed_sd, strict=False)
            model.eval()

            X_padded   = [x[:13] + [0.0] for x in X_val]
            X_tensor   = torch.tensor(X_padded, dtype=torch.float32)
            edge_index = torch.zeros((2, 0), dtype=torch.long)

            with torch.no_grad():
                logits_v, _ = model(X_tensor, edge_index)
                probs = torch.softmax(logits_v, dim=1)[:, 1].numpy()
                preds = (probs >= 0.5).astype(int).tolist()

            # FIX : calculer métriques si y_val fourni
            if y_val and len(y_val) == len(preds) and len(set(y_val)) >= 2:
                prec_c, rec_c, thr_c = precision_recall_curve(y_val, probs)
                f1_scores = 2 * prec_c * rec_c / (prec_c + rec_c + 1e-9)
                best_t    = float(thr_c[np.argmax(f1_scores[:-1])]) if len(thr_c) > 0 else 0.5
                best_preds = (probs >= best_t).astype(int)
                return {
                    "f1":        round(float(f1_score(y_val, best_preds, zero_division=0)), 4),
                    "auc":       round(float(roc_auc_score(y_val, probs)), 4),
                    "precision": round(float(precision_score(y_val, best_preds, zero_division=0)), 4),
                    "recall":    round(float(recall_score(y_val, best_preds, zero_division=0)), 4),
                    "threshold": round(best_t, 4),
                    "n":         len(X_val),
                    "preds":     best_preds.tolist(),
                }

            # Sans labels → retourner seulement les prédictions
            return {"f1": 0.0, "auc": 0.0, "precision": 0.0, "recall": 0.0,
                    "n": len(X_val), "preds": preds}

        except Exception as e:
            logger.warning(f"⚠️  _evaluate_gnn error: {e}")
            return {"f1": 0.0, "auc": 0.0, "precision": 0.0, "recall": 0.0,
                    "n": 0, "error": str(e)}

    def _deploy_gnn(self) -> dict:
        """Sauvegarde le GNN fine-tuné dans best_model_rlhf.pt.
        Ne touche JAMAIS à best_model_optimized.pt (modèle original).
        """
        try:
            import shutil, torch
            rlhf_path   = "./outputs/models/best_model_rlhf.pt"
            backup_path = (f"./outputs/models/best_model_backup_"
                           f"{datetime.now().strftime('%Y%m%d_%H%M')}.pt")

            # Backup du modèle RLHF précédent (si existant)
            if os.path.exists(rlhf_path):
                shutil.copy(rlhf_path, backup_path)

            # Le modèle fine-tuné a été sauvegardé par _fine_tune_gnn()
            # dans best_model_rlhf.pt — rien d'autre à faire ici
            logger.info(f"✅ GNN RLHF déployé → {rlhf_path}")
            return {"status": "deployed", "backup": backup_path,
                    "rlhf_model": rlhf_path}
        except Exception as e:
            logger.warning(f"⚠️  _deploy_gnn error: {e}")
            return {"status": "error", "error": str(e)}


    def _update_ensemble_weights(self, val_f1: float) -> dict:
        """Met à jour les poids GNN/LGBM/XGB dans config_light.yaml (clés racine)."""
        try:
            import yaml
            config_path = "./configs/config_light.yaml"
            with open(config_path, encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}

            # FIX : lire à la RACINE (pas dans cfg["ensemble"])
            current_gnn  = float(cfg.get("gnn_weight",  0.10))
            current_lgbm = float(cfg.get("lgbm_weight", 0.70))
            current_xgb  = float(cfg.get("xgb_weight",  0.20))

            step     = min(0.05, max(0.0, (val_f1 - 0.50) * 0.20))
            new_gnn  = round(min(0.40, current_gnn  + step),       2)
            new_lgbm = round(max(0.30, current_lgbm - step * 0.6), 2)
            new_xgb  = round(max(0.10, current_xgb  - step * 0.4), 2)
            total    = new_gnn + new_lgbm + new_xgb
            new_gnn  = round(new_gnn  / total, 3)
            new_lgbm = round(new_lgbm / total, 3)
            new_xgb  = round(1.0 - new_gnn - new_lgbm, 3)

            cycle_count = int(cfg.get("rlhf_cycles", 0)) + 1

            # FIX : écrire à la RACINE
            cfg["gnn_weight"]  = new_gnn
            cfg["lgbm_weight"] = new_lgbm
            cfg["xgb_weight"]  = new_xgb
            cfg["rlhf_cycles"] = cycle_count
            cfg["last_val_f1"] = round(float(val_f1), 4)
            cfg["weights_updated_at"] = __import__("datetime").datetime.now().isoformat()

            with open(config_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, allow_unicode=True)

            logger.info(f"✅ Poids: GNN {current_gnn:.2f}→{new_gnn:.3f} "
                        f"LGBM {current_lgbm:.2f}→{new_lgbm:.3f} "
                        f"XGB {current_xgb:.2f}→{new_xgb:.3f} | cycle={cycle_count}")
            return {"new_gnn_weight": new_gnn, "new_lgbm_weight": new_lgbm,
                    "new_xgb_weight": new_xgb, "cycle_count": cycle_count}
        except Exception as e:
            logger.warning(f"⚠️  _update_ensemble_weights error: {e}")
            return {"new_gnn_weight": 0.10, "new_xgb_weight": 0.20,
                    "cycle_count": 0, "error": str(e)}


# ── Fonctions module-level ────────────────────────────────────────────────────

def save_metrics_snapshot(metrics: dict):
    """Sauvegarde un snapshot des métriques RLHF."""
    import os, json
    from datetime import datetime
    os.makedirs("./outputs", exist_ok=True)
    f = "./outputs/metrics/rlhf_metrics_history.json"
    history = []
    if os.path.exists(f):
        try:
            history = json.load(open(f))
        except Exception:
            history = []
    history.append({
        "date":       datetime.now().strftime("%Y-%m-%d"),
        "timestamp":  datetime.now().isoformat(),
        "f1":         float(metrics.get("f1",         0)),
        "precision":  float(metrics.get("precision",  0)),
        "recall":     float(metrics.get("recall",     0)),
        "gnn_weight": float(metrics.get("gnn_weight", 0.10)),
        "xgb_weight": float(metrics.get("xgb_weight", 0.20)),
        "rlhf_cycle": int(metrics.get("rlhf_cycle",   0)),
    })
    history = history[-365:]
    with open(f, "w") as fh:
        json.dump(history, fh, indent=2)
    return history


def load_metrics_history() -> list:
    """Charge l'historique des métriques RLHF."""
    import os, json
    f = "./outputs/metrics/rlhf_metrics_history.json"
    if not os.path.exists(f):
        return []
    with open(f) as fh:
        return json.load(fh)
