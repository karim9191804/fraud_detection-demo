import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from src.core.pipeline import FraudDetectionSystem
import warnings
warnings.filterwarnings("ignore", message=".*LightGBM.*binary.*")
warnings.filterwarnings("ignore", message=".*XGBoost.*")


# â”€â”€ Patch HybridGAT fallback (auto) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def _normalize_gnn_cfg(cfg: dict) -> dict:
    """Normalise les clÃ©s du config checkpoint vers la signature HybridGAT(in_ch, hidden, heads, dropout)."""
    c = dict(cfg)
    if 'in_channels' in c:
        c['in_ch'] = c.pop('in_channels')
    return {k: v for k, v in c.items() if k in ('in_ch', 'hidden', 'heads', 'dropout')}


def _load_gnn_with_fallback(ckpt_path, device='cpu'):
    """Charge HybridGAT directement depuis le checkpoint."""
    import torch
    from src.models.gnn_model import HybridGAT as _HybridGAT
    ckpt = torch.load(ckpt_path, weights_only=False)
    cfg  = _normalize_gnn_cfg(ckpt.get('config', {'in_ch': 14, 'hidden': 64, 'heads': 4, 'dropout': 0.3}))
    state = {k.replace('classifier.', 'cls.'): v for k, v in ckpt['model_state_dict'].items()}
    model = _HybridGAT(**cfg)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model.to(device)

"""
â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
â•‘   MAIN PRODUCTION FINAL â€” SYSTÃˆME ANTI-FRAUDE COMPLET       â•‘
â• â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•£
â•‘  Kafka Streaming (temps rÃ©el)                                â•‘
â•‘  GNN (GAT patterns) âˆ¥ XGBoost (features) â†’ Fusion parallÃ¨le â•‘
â•‘  Cycle Jour/Nuit/Matin automatique                           â•‘
â•‘  Expert (7860) + MLOps (7861) interfaces                     â•‘
â•‘  Emails automatiques client/entreprise/expert/devops         â•‘
â•‘  RLHF nocturne â†’ dÃ©ploiement si F1 amÃ©liorÃ©                  â•‘
â•‘  â™»ï¸  Reload Ã  chaud : nouveau modÃ¨le actif sans redÃ©marrage  â•‘
â• â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•£
â•‘  DÃ‰MARRAGE:                                                   â•‘
â•‘    bash scripts/kafka_start.sh                               â•‘
â•‘    python main_production_final.py                           â•‘
â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
"""

import os, sys, time, logging, argparse, threading, json, subprocess
import urllib.request
import torch, yaml
import numpy as np
import logging
import gradio as gr
logging.getLogger('kafka').setLevel(logging.WARNING)
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('httpcore').setLevel(logging.WARNING)
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('gradio').setLevel(logging.WARNING)
logging.getLogger('urllib3').setLevel(logging.WARNING)
logging.getLogger('asyncio').setLevel(logging.WARNING)

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

for d in ["outputs", "outputs/plots", "checkpoints", "logs", "memory", "data"]:
    os.makedirs(d, exist_ok=True)

from logging.handlers import RotatingFileHandler as _RotatingFileHandler
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
    handlers=[
        _RotatingFileHandler("./logs/production_final.log", maxBytes=10*1024*1024, backupCount=5),
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger("production_final")


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# CONFIG
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def parse_args():
    p = argparse.ArgumentParser(description="SystÃ¨me Anti-Fraude Production")
    p.add_argument("--config",        default="configs/config_prod.yaml",
                                      help="Chemin vers le fichier de configuration YAML")
    p.add_argument("--brokers",       default="kafka:9092")
    p.add_argument("--rate",          type=float, default=2.0)
    p.add_argument("--simulate",      action="store_true", help="Mode sans Kafka")
    p.add_argument("--port-expert",   type=int, default=7860)
    p.add_argument("--port-mlops",    type=int, default=7861)
    p.add_argument("--no-scheduler",       action="store_true")
    p.add_argument("--threshold",          type=float, default=0.75)  # bundle v8_gnn
    p.add_argument("--no-docker-compose",  action="store_true",
                                           help="Ne pas lancer docker compose automatiquement")
    p.add_argument("--compose-file",       default="docker-compose.yml",
                                           help="Chemin vers le fichier docker-compose")
    p.add_argument("--compose-down-on-exit", action="store_true",
                                           help="docker compose down automatique Ã  l'arrÃªt")
    return p.parse_args()


def load_config(config_path: str = None):
    candidates = []
    if config_path:
        candidates.append(os.path.join(BASE, config_path))
        candidates.append(config_path)
    candidates += [
        os.path.join(BASE, "configs/config_prod.yaml"),
        os.path.join(BASE, "configs/config_light.yaml"),
    ]

    for path in candidates:
        if os.path.exists(path):
            with open(path) as f:
                cfg = yaml.safe_load(f)
                logger.info(f"Config chargÃ©e: {path}")
                return cfg

    return {
        "app": {"mode": "dev"},
        "runtime": {
            "threshold_red": 0.50,
            "threshold_orange": 0.25,
            "threshold_default": 0.75,
        },
        "ports": {"expert": 7860, "mlops": 7861, "api": 8000},
        "kafka": {
            "bootstrap_servers": "kafka:9092",
            "rate_per_second": 2.0,
            "replication_factor": 1,
            "topics": {
                "transactions": "fraud.transactions",
                "alerts": "fraud.alerts",
                "metrics": "fraud.metrics",
                "rlhf_feedback": "fraud.rlhf_feedback",
                "model_updates": "fraud.model_updates",
            },
        },
    }


def get_app_mode(config: dict) -> str:
    mode = str(config.get("app", {}).get("mode", "dev")).strip().lower()
    if mode not in {"dev", "validation", "prod"}:
        logger.warning(f"Mode invalide '{mode}' -> fallback dev")
        return "dev"
    return mode


def ieee_patch_allowed(mode: str) -> bool:
    return mode == "validation"


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# DOCKER ORCHESTRATION
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class DockerOrchestrator:
    """
    GÃ¨re le cycle de vie Docker Compose (V1 / V2).
    Compatible Windows, WSL, Linux. Ne lance pas Docker Desktop.exe.
    """

    REQUIRED_SERVICES = ["fraud_zookeeper", "fraud_kafka", "fraud_api"]
    OPTIONAL_SERVICES = ["fraud_kafdrop", "fraud_pipeline", "fraud_kafka_init"]
    HEALTH_ENDPOINTS  = [
        ("FastAPI",  "http://127.0.0.1:8000/health", 60),
        ("Kafdrop",  "http://127.0.0.1:9000",        30),
    ]

    def __init__(self, compose_file: str = "docker-compose.yml"):
        self.compose_file = os.path.abspath(compose_file)
        self._cmd         = self._detect_compose_cmd()

    # â”€â”€ DÃ©tecte docker compose V2 ou docker-compose V1 â”€â”€â”€â”€â”€â”€â”€
    @staticmethod
    def _detect_compose_cmd():
        for probe in (["docker", "compose", "version"], ["docker-compose", "version"]):
            try:
                r = subprocess.run(probe, capture_output=True, timeout=5)
                if r.returncode == 0:
                    return probe[:-1]   # retire "version"
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass
        return None

    # â”€â”€ VÃ©rifie que le daemon Docker rÃ©pond â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def check_docker(self) -> bool:
        try:
            r = subprocess.run(["docker", "info"], capture_output=True, timeout=10)
            return r.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False

    # â”€â”€ Lance docker compose up -d â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def compose_up(self) -> bool:
        if self._cmd is None:
            logger.error("docker compose / docker-compose introuvable dans PATH.")
            return False
        cmd = self._cmd + ["-f", self.compose_file, "up", "-d", "--remove-orphans"]
        logger.info("Lancement : %s", " ".join(cmd))
        try:
            r = subprocess.run(cmd, timeout=120)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            logger.error("docker compose up a dÃ©passÃ© le timeout (120 s).")
            return False

    # â”€â”€ Attend que les conteneurs soient running / healthy â”€â”€â”€â”€
    def wait_for_services(self, timeout: int = 90) -> dict:
        all_svc  = self.REQUIRED_SERVICES + self.OPTIONAL_SERVICES
        status   = {s: False for s in all_svc}
        pending  = set(all_svc)
        deadline = time.time() + timeout

        while pending and time.time() < deadline:
            try:
                r = subprocess.run(
                    self._cmd + ["-f", self.compose_file, "ps", "--format", "json"],
                    capture_output=True, text=True, timeout=15
                )
                if r.returncode == 0 and r.stdout.strip():
                    raw = r.stdout.strip()
                    try:
                        rows = (json.loads(raw) if raw.startswith("[")
                                else [json.loads(ln) for ln in raw.splitlines() if ln.strip()])
                        for row in rows:
                            name  = row.get("Name", row.get("Service", ""))
                            state = row.get("State", row.get("Status", "")).lower()
                            for svc in list(pending):
                                if svc in name and (
                                    "running" in state or "healthy" in state or "up" in state
                                ):
                                    status[svc] = True
                                    pending.discard(svc)
                    except (json.JSONDecodeError, TypeError):
                        pass
            except (subprocess.TimeoutExpired, FileNotFoundError):
                pass

            # PrÃ¨s du timeout : retirer les optionnels de pending et sortir
            if time.time() > deadline - 10:
                for svc in self.OPTIONAL_SERVICES:
                    pending.discard(svc)
                break

            if pending:
                time.sleep(3)

        # Services optionnels non vus â†’ None (non bloquant)
        for svc in self.OPTIONAL_SERVICES:
            if not status[svc]:
                status[svc] = None

        return status

    # â”€â”€ VÃ©rifie les endpoints HTTP â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def wait_for_endpoints(self) -> dict:
        results = {}
        for label, url, timeout in self.HEALTH_ENDPOINTS:
            deadline = time.time() + timeout
            ok = False
            while time.time() < deadline:
                try:
                    urllib.request.urlopen(url, timeout=3)
                    ok = True
                    break
                except Exception:
                    time.sleep(2)
            results[label] = ok
        return results

    # â”€â”€ Affiche le tableau de statut â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def print_status(self, svc_status: dict, ep_status: dict):
        icons = {True: "âœ”", False: "âœ—", None: "â€“"}
        print("\n" + "â”€" * 56)
        print("  Docker Compose â€” Ã©tat des services")
        print("â”€" * 56)
        for svc in self.REQUIRED_SERVICES:
            st = svc_status.get(svc, False)
            print(f"  {icons[st]}  {svc:35s}  {'running' if st else 'ABSENT/FAILED'}")
        for svc in self.OPTIONAL_SERVICES:
            st = svc_status.get(svc)
            lbl = "running" if st is True else ("optionnel absent" if st is None else "absent")
            print(f"  {icons[st]}  {svc:35s}  {lbl}")
        print("â”€" * 56)
        for label, ok in ep_status.items():
            print(f"  {icons[ok]}  {label:35s}  {'OK' if ok else 'non disponible'}")
        print("â”€" * 56 + "\n")

    # â”€â”€ docker compose down â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def compose_down(self):
        if self._cmd is None:
            return
        cmd = self._cmd + ["-f", self.compose_file, "down"]
        logger.info("docker compose down (%s)", self.compose_file)
        try:
            subprocess.run(cmd, timeout=60)
        except Exception as e:
            logger.warning("compose_down: %s", e)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# CHARGEMENT MODÃˆLES
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def load_gnn(config, device):
    """Charge HybridGAT depuis le checkpoint final disponible."""
    candidates = [
        "./outputs/models/best_model_optimized.pt",
        "./outputs/models/gnn_aml.pt",
        "./outputs/best_model.pt",
    ]
    cp = next((c for c in candidates if os.path.exists(c)), None)

    from src.models.gnn_model import HybridGAT as _HybridGAT

    if cp:
        try:
            ck = torch.load(cp, weights_only=False, map_location=device)
            ck_cfg = ck.get("config", {})
            if "in_channels" in ck and "model_state" in ck:
                ck_cfg = {
                    "in_ch": int(ck.get("in_channels", 11)),
                    "hidden": 64,
                    "heads": 4,
                    "dropout": 0.3,
                }
            cfg_norm = _normalize_gnn_cfg(ck_cfg)
            model = _HybridGAT(**cfg_norm).to(device)
            raw_state = ck.get("model_state_dict") or ck.get("model_state")
            if raw_state is None:
                raise KeyError("checkpoint sans model_state/model_state_dict")
            state = {k.replace("classifier.", "cls."): v for k, v in raw_state.items()}
            model.load_state_dict(state, strict=False)
            model.eval()
            metric = ck.get("best_f1", ck.get("f1_pay", ck.get("test_auc", ck.get("val_auc", 0.0))))
            thr = ck.get("best_threshold", ck.get("threshold", 0.40))
            in_ch = cfg_norm.get("in_ch", 11)
            logger.info(
                "GNN HybridGAT charge | checkpoint=%s in_ch=%s metric=%.4f thr=%.3f",
                cp, in_ch, float(metric), float(thr),
            )
            return model, in_ch, thr
        except Exception as e:
            logger.warning("Erreur chargement GNN: %s -- mode demo", e)

    model = _HybridGAT().to(device)
    logger.warning("GNN en mode demo (poids aleatoires)")
    return model, 11, 0.40


def load_ensemble(gnn_model, n_features, device):
    from src.models.xgboost_model import FraudXGBoost, EnsemblePredictor, load_ensemble_weights
    xgb      = FraudXGBoost(n_features=46)   # âœ… 32 GNN embed + 14 biz features (AML)
    ensemble = EnsemblePredictor(gnn_model, xgb, device)
    w        = load_ensemble_weights()
    logger.info(
        f"âœ… Ensemble GNN+XGBoost prÃªt | "
        f"LGBM {w.get('lgbm_weight',0.70)*100:.0f}% + GNN {w.get('gnn_weight',0.10)*100:.0f}% + XGB {w.get('xgb_weight',0.20)*100:.0f}%"
    )
    return ensemble, xgb


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# KAFKA ADAPTER
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class EnsembleKafkaAdapter:
    """Adapte l'EnsemblePredictor pour le systeme Kafka.
    Pipeline: GNN graphe glissant + XGBoost IEEE-CIS + RLHF adaptatif.
    """

    def __init__(self, ensemble, threshold=0.75):  # âœ… calibrÃ© IEEE-CIS
        self.ensemble  = ensemble
        self.threshold = threshold
        self.core_system = None  # â† branchÃ© depuis main()

        # Injecter le pipeline dynamique
        try:
            from src.production.ensemble_pipeline import EnsemblePipeline
            self._pipeline = EnsemblePipeline(
                gnn_model=ensemble.gnn,
                xgb_path=None,
                cols_path=None,
                device=next(ensemble.gnn.parameters()).device
            )
            print("âœ… EnsemblePipeline (graphe glissant + RLHF) actif")
        except Exception as e:
            import traceback
            print(f"âš ï¸  EnsemblePipeline non disponible: {e}")
            print(traceback.format_exc())
            self._pipeline = None

    def __call__(self, x, edge_index, batch=None):
        gnn_out = self.ensemble.gnn(x, edge_index)
        if isinstance(gnn_out, tuple):
            gnn_out = gnn_out[0]
        return gnn_out

    def predict(self, x_numpy, metadata=None):
        return self.predict_ensemble(x_numpy, metadata)

    def predict_ensemble(self, x_numpy, metadata=None):
        import numpy as np, logging
        _log = logging.getLogger(__name__)

        # â”€â”€ Si le core system existe et que metadata est un dict transactionnel,
        #    on peut l'utiliser directement pour un scoring propre.
        if self.core_system is not None and isinstance(metadata, dict) and metadata:
            try:
                # ðŸ”¥ FIX FINAL â€” injecter les features mÃ©tier dans metadata
                metadata = metadata or {}
                metadata.setdefault("velocity_1h", 0)
                metadata.setdefault("velocity_24h", 0)
                metadata.setdefault("amount_zscore", 0)
                metadata.setdefault("device_is_new", 0)
                metadata.setdefault("location_is_new", 0)
                metadata.setdefault("impossible_geo", 0)
                metadata.setdefault("night_transaction", 0)
                metadata.setdefault("country_risk", 0)
                metadata.setdefault("aml_score", 0)

                core_result = self.core_system.predict(metadata)
                details = core_result.get("details", {})
                return {
                    'fraud_prob':  float(core_result.get('score', details.get('fraud_prob', 0.0)) or 0.0),
                    'lgbm_prob':   float(details.get('lgbm_prob', 0.0) or 0.0),
                    'gnn_prob':    float(details.get('gnn_prob',  0.0) or 0.0),
                    'xgb_prob':    float(details.get('xgb_prob',  0.0) or 0.0),
                    'lgbm_weight': float(details.get('lgbm_weight', 0.70) or 0.70),
                    'gnn_weight':  float(details.get('gnn_weight',  0.10) or 0.10),
                    'xgb_weight':  float(details.get('xgb_weight',  0.20) or 0.20),
                    'graph_size':  int(details.get('graph_size', 0) or 0),
                    'graph_edges': int(details.get('graph_edges', 0) or 0),
                    'rlhf_cycles': len(getattr(self._pipeline, 'rlhf_history', [])) if self._pipeline else 0
                }
            except Exception as e:
                _log.warning(f"âš ï¸ core_system.predict fallback vers pipeline interne: {e}")

        if self._pipeline is not None:
            try:
                meta = metadata or {}
                result = self._pipeline.predict(meta)
                return {
                    'fraud_prob':  float(result.get('fraud_prob', 0.0) or 0.0),
                    'lgbm_prob':   float(result.get('lgbm_prob', 0.0) or 0.0),
                    'gnn_prob':    float(result.get('gnn_prob',  0.0) or 0.0),
                    'xgb_prob':    float(result.get('xgb_prob',  0.0) or 0.0),
                    'lgbm_weight': result.get('lgbm_weight', 0.70),
                    'gnn_weight':  result.get('gnn_weight',  0.10),
                    'xgb_weight':  result.get('xgb_weight',  0.20),
                    'graph_size':  result.get('graph_size', 0),
                    'graph_edges': result.get('graph_edges', 0),
                    'rlhf_cycles': len(getattr(self._pipeline, 'rlhf_history', []))
                }
            except Exception as e:
                import traceback
                _log.error(f"Pipeline error: {e}\n{traceback.format_exc()}")

        # â”€â”€ Fallback ultime : AML rules seules (Ã©vite crash si tous les modÃ¨les Ã©chouent)
        _log.error(
            "EnsembleKafkaAdapter: tous les pipelines ML ont Ã©chouÃ© â€” "
            "retour dÃ©cision AML minimale (score=0.30)."
        )
        try:
            from src.production.aml_detector import get_aml_detector
            _meta = metadata if isinstance(metadata, dict) else {}
            _aml_res = get_aml_detector().predict(_meta)
            _score = float(_aml_res.get('score', 0.30))
        except Exception:
            _score = 0.30
        return {
            'fraud_prob':  _score,
            'lgbm_prob':   0.0,
            'gnn_prob':    0.0,
            'xgb_prob':    0.0,
            'lgbm_weight': 0.0,
            'gnn_weight':  0.0,
            'xgb_weight':  1.0,
            'graph_size':  0,
            'graph_edges': 0,
            'rlhf_cycles': 0,
            'routing_tier': 'MINIMAL_FALLBACK',
        }

    def eval(self):
        self.ensemble.gnn.eval()
        return self

    def train(self):
        self.ensemble.gnn.train()
        return self

    def state_dict(self):
        return self.ensemble.gnn.state_dict()

    def load_state_dict(self, sd):
        return self.ensemble.gnn.load_state_dict(sd)

    def parameters(self):
        return self.ensemble.gnn.parameters()

    def to(self, device):
        self.ensemble.gnn.to(device)
        return self


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# MAIN
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def main():
    args   = parse_args()
    config = load_config(args.config)
    app_mode = get_app_mode(config)

    # â”€â”€ Docker Compose orchestration â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # DÃ©sactivÃ© automatiquement Ã  l'intÃ©rieur d'un container Docker pour Ã©viter
    # une boucle rÃ©cursive (container â†’ docker compose up â†’ nouveau container).
    # La variable RUNNING_IN_DOCKER=true est injectÃ©e par le Dockerfile et
    # par chaque service application dans docker-compose.yml.
    if os.getenv("RUNNING_IN_DOCKER", "false").lower() == "true":
        print("[INFO] Running inside Docker container â€” docker compose orchestration skipped.")
        args.no_docker_compose = True

    _orchestrator = None
    if not args.no_docker_compose:
        _orchestrator = DockerOrchestrator(compose_file=args.compose_file)
        if not _orchestrator.check_docker():
            print(
                "\n[ERREUR] Docker Desktop n'est pas dÃ©marrÃ©.\n"
                "  â€¢ Lance Docker Desktop manuellement, ou\n"
                "  â€¢ Active  Settings â†’ General â†’ Start Docker Desktop when you sign in\n"
                "  Puis relance :\n"
                "    python main_production_final.py --config configs/config_prod.yaml\n"
                "  Pour dÃ©marrer sans Docker :\n"
                "    python main_production_final.py --no-docker-compose\n"
            )
            sys.exit(1)

        print("\nðŸ³ Docker disponible â€” lancement de docker compose...")
        up_ok = _orchestrator.compose_up()
        if not up_ok:
            logger.warning("docker compose up a Ã©chouÃ© â€” continuation sans services Docker")
        else:
            print("   Attente des conteneurs (max 90 s)...", flush=True)
            svc_status = _orchestrator.wait_for_services(timeout=90)
            ep_status  = _orchestrator.wait_for_endpoints()
            _orchestrator.print_status(svc_status, ep_status)
            missing = [s for s in DockerOrchestrator.REQUIRED_SERVICES
                       if not svc_status.get(s)]
            if missing:
                logger.warning("Services requis non prÃªts : %s", missing)

    if getattr(args, "compose_down_on_exit", False) and _orchestrator:
        import atexit
        atexit.register(_orchestrator.compose_down)

    kafka_cfg   = config.get("kafka", {}) or {}
    ports_cfg   = config.get("ports", {}) or {}
    runtime_cfg = config.get("runtime", {}) or {}

    resolved_brokers     = kafka_cfg.get("bootstrap_servers", args.brokers)
    resolved_port_expert = int(ports_cfg.get("expert", args.port_expert))
    resolved_port_mlops  = int(ports_cfg.get("mlops", args.port_mlops))
    resolved_threshold   = float(runtime_cfg.get("threshold_default", args.threshold))

    force_cpu = bool(config.get("dev", {}).get("force_cpu", False))
    use_cuda = torch.cuda.is_available() and not (app_mode == "dev" and force_cpu)
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu    = f" ({torch.cuda.get_device_name(0)})" if use_cuda else ""

    print("\n" + "â•"*65)
    print("ðŸ¦  SYSTÃˆME ANTI-FRAUDE â€” PRODUCTION COMPLÃˆTE")
    print("â•"*65)
    print(f"\nðŸ’» Device   : {device}{gpu}")
    print(f"ðŸ“¡ Kafka    : {resolved_brokers}")
    print(f"ðŸ§­ Mode     : {app_mode}")
    print(f"ðŸŽ¯ Threshold: {resolved_threshold}")
    print(f"ðŸŒ Expert   : http://localhost:{resolved_port_expert}")
    print(f"ðŸ”¬ MLOps    : http://localhost:{resolved_port_mlops}")

    # â”€â”€ ModÃ¨les â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("\nðŸ“¦ Chargement modÃ¨les...")
    gnn_model, n_features, gnn_threshold = load_gnn(config, device)

    # â”€â”€ Charger bundle v8_gnn (meta-learner LogReg 35D) â”€â”€â”€â”€â”€â”€
    _bundle_v8_gnn = None
    try:
        import pickle as _pkl
        _bundle_v8_gnn = _pkl.load(open("outputs/models/fusion_bundle_v8_gnn.pkl", "rb"))
        _thr_bundle    = float(_bundle_v8_gnn.get("threshold", 0.75))
        logger.info(
            f"âœ… Bundle v8_gnn chargÃ© | "
            f"features={len(_bundle_v8_gnn['all_features'])} | "
            f"meta={'OK' if _bundle_v8_gnn.get('meta_learner_gnn') else 'ABSENT'} | "
            f"thr={_thr_bundle}"
        )
    except Exception as _e:
        logger.warning(f"âš ï¸  Bundle v8_gnn non chargÃ©: {_e} â€” fallback ensemble_weights")
        _thr_bundle = 0.75

    # âœ… PrioritÃ© : bundle v8_gnn > CLI > ensemble_weights.json
    try:
        import json as _json_thr
        _ew = _json_thr.load(open("outputs/models/ensemble_weights.json"))
        _thr_json = float(_ew.get("fraud_threshold", 0.75))
    except Exception:
        _thr_json = 0.75

    threshold = _thr_bundle if _bundle_v8_gnn else (
        resolved_threshold if resolved_threshold != 0.75 else _thr_json
    )

    ensemble, xgb_model = load_ensemble(gnn_model, n_features, device)

    # â”€â”€ Core system propre (paper + prod) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    core_system = FraudDetectionSystem(
        gnn_model=gnn_model,
        threshold=threshold,
        device=device
    )
    logger.info("âœ… FraudDetectionSystem core initialisÃ©")

    # â”€â”€ Adapter Kafka existant conservÃ© â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    adapter = EnsembleKafkaAdapter(ensemble, threshold)
    adapter.core_system = core_system
    logger.info("âœ… Core system attachÃ© Ã  l'adapter Kafka")

    # â”€â”€ Embedding Fusion (GNN embeddings + SHAP) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    emb_fusion = None
    if app_mode != "dev":
        try:
            from src.production.embedding_fusion import EmbeddingFusion
            import lightgbm as _lgbm_shap
            from src.models.gnn_model import HybridGAT as _HybridGAT

            _ckpt_ef  = torch.load('./outputs/models/best_model_optimized.pt',
                                   map_location='cpu', weights_only=False)
            _state_ef = _ckpt_ef.get('model_state_dict', {})
            _cfg_ef   = _normalize_gnn_cfg(_ckpt_ef.get('config', {}))
            _gnn_ef   = _HybridGAT(**_cfg_ef)
            try:
                _gnn_ef.load_state_dict(_state_ef, strict=False)
            except RuntimeError:
                pass  # poids incompatibles â€” emb_fusion.load() restaure l'Ã©tat sauvegardÃ©
            _gnn_ef.eval()

            _lgbm_for_shap = _lgbm_shap.Booster(model_file="./outputs/models/lgbm_behavioral.txt")
            emb_fusion = EmbeddingFusion(_gnn_ef, torch.device('cpu'),
                                         lgbm_model=_lgbm_for_shap, n_pca=10)
            emb_fusion.load()
            import numpy as _np_shap
            _batch14 = [[float(i)/13 for i in range(14)] for _ in range(100)]
            emb_fusion.fit_pca(_batch14)
            _bg = _np_shap.array([emb_fusion.fuse(f) for f in _batch14])
            emb_fusion.init_shap(_bg)
            emb_fusion.save()
            import sys as _sys
            _sys.modules["__main__"].emb_fusion = emb_fusion
            logger.info("âœ… EmbeddingFusion + SHAP initialisÃ©s")
        except Exception as _ef_err:
            logger.warning(f"âš ï¸  EmbeddingFusion dÃ©sactivÃ© (checkpoint incompatible): {_ef_err}")
    else:
        logger.info("âœ… Mode dev: EmbeddingFusion + SHAP dÃ©sactivÃ©s")

    # â”€â”€ Base clients â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    clients_db = None
    cp_path = "./data/tunisia/clients.csv"
    if os.path.exists(cp_path):
        import pandas as pd
        clients_db = pd.read_csv(cp_path)
        logger.info(f"âœ… Base clients: {len(clients_db)} clients")

    # â”€â”€ SystÃ¨me Email â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    import src.production.email_system_v2 as email_sys
    logger.info("âœ… SystÃ¨me email prÃªt")

    # â”€â”€ RLHF Manager â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    from src.production.rlhf_manager_v2 import RLHFManagerV2
    rlhf_mgr = RLHFManagerV2()
    logger.info(f"âœ… RLHF Manager prÃªt ({len(rlhf_mgr.cases)} cas collectÃ©s)")

    # â”€â”€ GÃ©nÃ©rateur transactions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    from src.production.transaction_generator_v2 import ClientDatabase, TransactionGeneratorV2
    client_db_obj = ClientDatabase("./data/tunisia")
    tx_gen = TransactionGeneratorV2(n_features=n_features, client_db=client_db_obj)
    try:
        pass  # patch applique directement dans TransactionProducerWorker
    except Exception as e:
        logger.warning(f"Patch IEEE-CIS non appliquÃ©: {e} â†’ simulation active")
    logger.info("âœ… GÃ©nÃ©rateur transactions prÃªt")

    # â”€â”€ Feeder simulation rÃ©elle : brute -> modÃ¨les -> AML -> Decision Engine -> UI â”€â”€
    def _start_real_scoring_simulation_feed():
        import threading
        import time
        from src.production.aml_detector import get_aml_detector
        from src.production.decision_engine import process_decision

        _aml = get_aml_detector()

        def _worker():
            print("âœ… Feeder simulation rÃ©elle dÃ©marrÃ©")
            while True:
                try:
                    tx = tx_gen.generate()

                    if not isinstance(tx, dict):
                        time.sleep(0.5)
                        continue

                    # â”€â”€ Ã‰TAPE 1 : Ensemble IA (LGBM + XGB + GNN) â”€â”€â”€â”€â”€â”€â”€â”€â”€
                    result = adapter.core_system.predict(tx)
                    details = result.get("details", {})
                    fusion_score = float(result.get("score", 0.0) or 0.0)

                    tx["lgbm_prob"]       = float(details.get("lgbm_prob", 0.0) or 0.0)
                    tx["xgb_prob"]        = float(details.get("xgb_prob",  0.0) or 0.0)
                    tx["gnn_prob"]        = float(details.get("gnn_prob",  0.0) or 0.0)
                    tx["fusion_prob"]     = float(details.get("fusion_prob", fusion_score) or 0.0)
                    tx["lgbm_weight"]     = float(details.get("lgbm_weight", 0.79))
                    tx["xgb_weight"]      = float(details.get("xgb_weight",  0.21))
                    tx["gnn_weight"]      = float(details.get("gnn_weight",  0.10))
                    tx["graph_size"]      = int(details.get("graph_size",   0))
                    tx["graph_edges"]     = int(details.get("graph_edges",  0))
                    # SHAP â€” top features pour dashboard expert
                    shap_data = details.get("shap", {})
                    if shap_data.get("available"):
                        top = shap_data.get("combined_top", [])
                        tx["shap_top"]     = top
                        tx["shap_summary"] = shap_data.get("text_summary", "")
                        # Convertir en shap_reasons (format attendu par l'interface)
                        tx["shap_reasons"] = [
                            f"{f['feature']} ({'+' if f['direction']=='FRAUD' else '-'}{f['importance']:.3f} â†’ {f['direction']})"
                            for f in top[:8]
                        ]
                        tx["shap_source"] = "real"
                    else:
                        tx["shap_top"]     = []
                        tx["shap_summary"] = ""
                        tx["shap_reasons"] = []

                    # â”€â”€ Ã‰TAPE 2 : AML Detector â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
                    try:
                        aml_result = _aml.predict(tx)
                        aml_score  = float(aml_result.get("score", 0.0))
                        tx["aml_score"]       = aml_score
                        tx["aml_total_score"] = float(aml_result.get("aml_total_score", aml_score))
                        tx["aml_reasons"]     = aml_result.get("reasons", [])
                        tx["aml_fan_out"]     = int(aml_result.get("fan_out", 0))
                        tx["is_laundering"]   = bool(aml_result.get("is_laundering", False))
                    except Exception:
                        aml_score = 0.0

                    # â”€â”€ Ã‰TAPE 3 : Decision Engine â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
                    dec = process_decision(tx, fusion_score, aml_score, config)
                    final_score = float(dec["final_score"])
                    decision    = dec["decision"]    # LEGIT / SUSPECT / FRAUD
                    action      = dec["action"]      # ALLOW / REVIEW / BLOCK

                    tx["fraud_prob"]       = final_score
                    tx["fraud_probability"]= final_score
                    tx["decision"]         = decision
                    tx["action"]           = action
                    tx["risk_level"]       = decision
                    tx["is_fraud_predicted"] = final_score >= float(
                        config.get("decision", {}).get("suspect_max", 0.45))

                    if action == "BLOCK":
                        tx["status"] = "BLOCKED"
                    elif action == "REVIEW":
                        tx["status"] = "PENDING_EXPERT"
                    else:
                        tx["status"] = "ALLOWED"

                    tx_id = tx.get("tx_id") or tx.get("transaction_id") or f"SIM_{int(time.time()*1000)}"
                    tx["tx_id"] = tx_id

                    # â”€â”€ Ã‰TAPE 4 : Dashboard Expert â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
                    try:
                        import src.interfaces.expert_interface as expert_interface_runtime
                        if hasattr(expert_interface_runtime, "_add_transaction"):
                            expert_interface_runtime._add_transaction(tx)
                            logger.info(
                                "PIPELINE %s | LGBM=%.3f GNN=%.3f XGB=%.3f "
                                "FUSION=%.3f AML=%.3f FINAL=%.3f â†’ %s/%s",
                                tx_id,
                                tx["lgbm_prob"], tx["gnn_prob"], tx["xgb_prob"],
                                fusion_score, aml_score, final_score,
                                decision, action,
                            )
                    except Exception as e:
                        logger.warning("add_transaction error: %s", e)

                    time.sleep(0.5)

                except Exception as e:
                    logger.warning("feeder rÃ©el error: %s", e)
                    time.sleep(1.0)

        threading.Thread(target=_worker, daemon=True).start()

    # â”€â”€ Feeder simulation locale pour dashboard expert â”€â”€â”€â”€â”€â”€â”€â”€
    def _start_local_simulation_feed():
        import threading
        import time

        def _worker():
            print("âœ… Feeder simulation locale dÃ©marrÃ©")
            while True:
                try:
                    tx = tx_gen.generate()

                    if isinstance(tx, dict):
                        tx_id = tx.get("tx_id") or tx.get("transaction_id") or f"SIM_{int(time.time()*1000)}"
                        tx["tx_id"] = tx_id
                        tx.setdefault("fraud_prob", float(tx.get("xgb_prob", tx.get("xgb_prob_direct", 0.0)) or 0.0))
                        tx.setdefault("fraud_probability", float(tx.get("fraud_prob", 0.0)))
                        tx.setdefault("status", "PENDING_EXPERT")
                        tx.setdefault("is_fraud_predicted", float(tx.get("fraud_prob", 0.0)) >= 0.5)

                        try:
                            import src.interfaces.expert_interface as expert_interface_runtime
                            if hasattr(expert_interface_runtime, "_add_transaction"):
                                expert_interface_runtime._add_transaction(tx)
                                print(f"DEBUG feeder tx -> {tx_id}")
                        except Exception as e:
                            print(f"âš ï¸ feeder add_transaction error: {e}")

                    time.sleep(0.5)

                except Exception as e:
                    print(f"âš ï¸ feeder simulation error: {e}")
                    time.sleep(1.0)

        threading.Thread(target=_worker, daemon=True).start()

    # â”€â”€ Fine-tuner nocturne â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    from src.production.night_fine_tuner_v2 import NightFineTunerV2
    fine_tuner = NightFineTunerV2(
        rlhf_manager = rlhf_mgr,
        gnn_model    = gnn_model,
        xgb_model    = xgb_model,
        ensemble     = adapter,
        val_loader   = None,
        device       = device,
        email_system = email_sys,
    )

    rlhf_finetune_enabled = os.getenv("RLHF_FINETUNE_ENABLED", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }

    if rlhf_finetune_enabled and not args.no_scheduler and app_mode != "dev":
        fine_tuner.start_scheduler()
        logger.info("âœ… Scheduler 22h00 (RLHF) + 07h00 (validation) actif")
    elif not rlhf_finetune_enabled:
        logger.info("âœ… Scheduler RLHF dÃ©sactivÃ© par RLHF_FINETUNE_ENABLED=false")
    else:
        logger.info(f"âœ… Mode {app_mode}: scheduler auto dÃ©sactivÃ©")

    # â”€â”€ Kafka Streaming â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    kafka_system = None

    if args.simulate:
        _start_real_scoring_simulation_feed()

    if not args.simulate:
        try:
            from src.production.kafka_streaming import KafkaStreamingSystem
            from src.production.email_system_v2 import AutoFraudSystem

            fraud_system = AutoFraudSystem(
                model=adapter, device=device,
                threshold=threshold, clients_db=clients_db)

            kafka_system = KafkaStreamingSystem(
                bootstrap_servers=resolved_brokers,
                n_features=n_features,
                rate_per_second=args.rate,
                fraud_threshold=threshold,
                replication_factor=config.get("kafka", {}).get("replication_factor", 1),
                enable_internal_producer=False,
                config=config,
            )
            kafka_system.start(
                model=adapter, device=device,
                fraud_system=fraud_system,
                rlhf_manager=rlhf_mgr,
                use_class=1, threshold=threshold,
                ensemble=ensemble,
            )
            if kafka_system._processor is not None:
                kafka_system._processor.emb_fusion = emb_fusion
            logger.info("âœ… Kafka streaming dÃ©marrÃ©")

        except Exception as e:
            logger.warning(f"âš ï¸  Kafka non disponible: {e} â€” mode simulation")
            kafka_system = None
            args.simulate = True

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # INTERFACES GRADIO
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    try:
        import src.interfaces.expert_interface as expert_interface
        import src.interfaces.mlops_interface as mlops_interface

        init_expert_interface = expert_interface.init_expert_interface
        build_expert_interface = expert_interface.build_expert_interface

        init_mlops_interface = mlops_interface.init_mlops_interface
        build_mlops_interface = mlops_interface.build_mlops_interface

    except Exception:
        import expert_interface as expert_interface
        import mlops_interface as mlops_interface

        init_expert_interface = expert_interface.init_expert_interface
        build_expert_interface = expert_interface.build_expert_interface

        init_mlops_interface = mlops_interface.init_mlops_interface
        build_mlops_interface = mlops_interface.build_mlops_interface

    init_mlops_interface(
        fine_tuner  = fine_tuner,
        rlhf_manager= rlhf_mgr,
        email_sys   = email_sys,
        gnn_model   = gnn_model,
        ensemble    = ensemble,
    )

    init_expert_interface(
        stream_manager=kafka_system,
        realtime_processor=(kafka_system._processor if kafka_system is not None else None),
        rlhf_manager=rlhf_mgr,
        fine_tuner=fine_tuner,
        tx_generator=tx_gen,
        email_system=email_sys,
    )

    disable_gradio = bool(config.get("dev", {}).get("disable_gradio", False)) if app_mode == "dev" else False

    if not disable_gradio:
        expert_demo = build_expert_interface()
        mlops_demo  = build_mlops_interface()

        def launch_expert():
            expert_demo.launch(
                server_port=resolved_port_expert, server_name="0.0.0.0",
                share=False, quiet=True,
                theme=gr.themes.Base(primary_hue="red"),
                css=expert_interface.CSS
            )

        def launch_mlops():
            mlops_demo.launch(
                server_port=resolved_port_mlops, server_name="0.0.0.0",
                share=False, quiet=True,
                theme=gr.themes.Base(primary_hue="purple"),
                css=mlops_interface.CSS
            )

        t1 = threading.Thread(target=launch_expert, daemon=True)
        t2 = threading.Thread(target=launch_mlops,  daemon=True)
        t1.start()
        time.sleep(2)
        t2.start()
        time.sleep(2)
    else:
        logger.info("âœ… Mode dev: interfaces Gradio dÃ©sactivÃ©es")

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # RÃ‰SUMÃ‰ DÃ‰MARRAGE
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    print("\n" + "â•"*65)
    print("âœ… SYSTÃˆME DÃ‰MARRÃ‰ COMPLÃˆTEMENT")
    print("â•"*65)
    print("PUBLIC DEMO MODE - synthetic/untrained model artifacts (see README.md \"Public Demo Mode\")")
    print(f"\nðŸ¦ Expert  â†’ http://localhost:{resolved_port_expert}")
    print(f"   [Tab 1] Dashboard transactions temps rÃ©el")
    print(f"   [Tab 2] Validation expert (FRAUD / LÃ‰GITIME)")
    print(f"   [Tab 3] RÃ©seaux de fraude")
    print(f"\nðŸ”¬ MLOps   â†’ http://localhost:{resolved_port_mlops}")
    print(f"   [Tab 1] RLHF pipeline + contrÃ´les manuels")
    print(f"   [Tab 2] Courbes mÃ©triques continues (Combined)")
    print(f"   [Tab 3] Dataset RLHF collectÃ©")
    print(f"\nðŸ”„ CYCLE AUTOMATIQUE:")
    print(f"   ðŸŒž Jour    (09h-21h) : Kafka â†’ GNNâˆ¥XGB â†’ Email client")
    print(f"   ðŸŒ™ 22h00             : Fine-tuning RLHF sur dÃ©cisions expert")
    print(f"   ðŸŒ… 07h00             : Validation â†’ dÃ©ploiement si F1â†‘")
    print(f"                          + Reload Ã  chaud modÃ¨le en RAM")
    print(f"                          + Email rapport chef DevOps")
    print(f"\nâ™»ï¸  RELOAD Ã€ CHAUD:")
    print(f"   AprÃ¨s chaque RLHF rÃ©ussi â†’ new_f1 > best_f1 ?")
    print(f"   âœ… OUI â†’ load_state_dict() en RAM (sans redÃ©marrage)")
    print(f"   âš ï¸  NON â†’ rollback, ancien modÃ¨le conservÃ©")
    print(f"\nðŸ“§ EMAILS AUTOMATIQUES:")
    print(f"   â†’ Client    : Alerte fraude (paiement + dÃ©pÃ´t)")
    print(f"   â†’ Entreprise: ConformitÃ© dÃ©pÃ´t suspect")
    print(f"   â†’ Expert    : Validation requise")
    print(f"   â†’ DevOps    : Rapport quotidien 07h00 (mÃ©triques COMBINED)")
    print(f"\nâš–ï¸  ENSEMBLE:")
    from src.models.xgboost_model import load_ensemble_weights as _lew
    _w = _lew()
    print(f"   LightGBM v8 (bÃ©havior): {_w.get('lgbm_weight', 0.70)*100:.0f}%  (metrics: see private engineering docs, not applicable to synthetic public weights)")
    print(f"   HybridGAT v7 (graphe) : {_w.get('gnn_weight',  0.10)*100:.0f}%  (metrics: see private engineering docs, not applicable to synthetic public weights)")
    print(f"   XGBoost IEEE (features): {_w.get('xgb_weight',  0.20)*100:.0f}%  (metrics: see private engineering docs, not applicable to synthetic public weights)")
    print("   â†’ Fusion adaptative dynamique selon type de fraude")
    print("   â†’ Modes: PAYMENT_BEHAVIORAL | DEPOSIT_AML | NETWORK_FRAUD | HYBRID_COMPLEX")
    print("   â†’ Score final UI = fusion recalculÃ©e en temps rÃ©el")
    print(f"   â†’ Seuil fraude: {threshold:.2f} (bundle v8_gnn) | metrics not applicable to synthetic public weights")
    print(f"\nðŸ“¡ Mode : {'Simulation' if args.simulate else 'Kafka rÃ©el'}")
    print(f"ðŸ›‘ Ctrl+C pour arrÃªter")
    print("â•"*65)

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # BOUCLE PRINCIPALE
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    try:
        cycle_n = 0
        while True:
            time.sleep(30)
            cycle_n += 1

            if cycle_n % 10 == 0:   # toutes les 5 min
                rlhf_stats = rlhf_mgr.get_stats()
                _w2 = _lew()
                logger.info(
                    f"ðŸ“Š RLHF: {rlhf_stats.get('total',0)} cas | "
                    f"Fraudes: {rlhf_stats.get('fraud',0)} | "
                    f"LÃ©gitimes: {rlhf_stats.get('legit',0)} | "
                    f"LGBM: {_w2.get('lgbm_weight', 0.70)*100:.0f}% | "
                    f"GNN: {_w2.get('gnn_weight',  0.10)*100:.0f}% | "
                    f"XGB: {_w2.get('xgb_weight',  0.20)*100:.0f}%"
                )

    except KeyboardInterrupt:
        print("\nðŸ›‘ ArrÃªt du systÃ¨me...")
    finally:
        if kafka_system:
            kafka_system.stop()
        logger.info("âœ… ArrÃªt propre")


if __name__ == "__main__":
    main()

