"""
╔══════════════════════════════════════════════════════════════╗
║     KAFKA STREAMING RÉEL — FRAUD DETECTION V3 UNIFIED      ║
║                                                              ║
║  ✅ TransactionGeneratorV2 intégré (taux réalistes 3.5%)   ║
║  ✅ TransactionNormalizer intégré (velocity/geo/heure)      ║
║  ✅ KafkaFraudProcessor avec features réelles               ║
║  ✅ Ajustement score géo impossible + velocity alert        ║
║  ✅ RLHFFeedbackConsumer + ModelUpdateConsumer              ║
║  ✅ Hot-reload modèle sans interruption                     ║
╚══════════════════════════════════════════════════════════════╝

PRÉREQUIS:
    pip install kafka-python>=2.0.2
    docker-compose up -d

ARCHITECTURE:
   TransactionGeneratorV2 (3.5% fraude, velocity, géo, profil)
        ↓
   Kafka fraud.transactions (TCP:9092)
        ↓
   KafkaFraudProcessor
     → TransactionNormalizer → features réelles [100]
     → GNN + XGBoost Ensemble
     → +0.85 min si géo impossible
     → +0.75 min si velocity alert
        ↓
   fraud.alerts → Email SLA
   fraud.rlhf_feedback → RLHF nocturne
   fraud.model_updates → Hot-reload
"""

import atexit
import hashlib
import os
import json
import math
import signal
import threading
import time
import random
import logging
import numpy as np
from datetime import datetime
from collections import defaultdict, OrderedDict
from typing import Optional, List
from src.production.decision_engine import process_decision

# ── Tri‑modèle imports (GNN + XGBoost) ──────────────────────────
try:
    import torch
    import torch.nn.functional as _F
    from src.models.gnn_model import HybridGAT as _HybridGAT
    from src.production.sliding_graph_processor import SlidingGraphProcessor as _SGP
    import xgboost as _xgb
    _TRI_MODEL_AVAILABLE = True
except ImportError as _ie:
    _TRI_MODEL_AVAILABLE = False
    print(f"⚠️  Tri‑modèle non disponible: {_ie}")

logger = logging.getLogger(__name__)

# ── AML Graph snapshot on shutdown ───────────────────────────────
def _save_aml_graph_on_exit(*_args):
    """Persist StreamingAMLGraph state on SIGTERM/SIGINT/atexit."""
    try:
        from src.production.streaming_aml_graph import get_streaming_aml_graph
        get_streaming_aml_graph().save_snapshot()
        logger.info("[AML_GRAPH] snapshot saved on shutdown")
    except Exception as _e:
        logger.warning("[AML_GRAPH] snapshot save failed on shutdown: %s", _e)

atexit.register(_save_aml_graph_on_exit)
try:
    signal.signal(signal.SIGTERM, _save_aml_graph_on_exit)
except (OSError, ValueError):
    pass  # SIGTERM may not be settable in all contexts

# ══════════════════════════════════════════════════════════════
# KAFKA IMPORTS
# ══════════════════════════════════════════════════════════════

try:
    from kafka import KafkaProducer, KafkaConsumer, KafkaAdminClient
    from kafka.admin import NewTopic
    from kafka.errors import (
        KafkaConnectionError, KafkaTimeoutError,
        TopicAlreadyExistsError, NoBrokersAvailable,
        NodeNotReadyError,
    )
    KAFKA_INSTALLED = True
except ImportError:
    KAFKA_INSTALLED = False


def _require_kafka():
    if not KAFKA_INSTALLED:
        raise RuntimeError(
            "\n╔══════════════════════════════════════════════════╗\n"
            "║  kafka-python non installé !                     ║\n"
            "║  pip install kafka-python>=2.0.2                 ║\n"
            "╚══════════════════════════════════════════════════╝"
        )


def _require_broker(bootstrap_servers: str, timeout_ms: int = 5000):
    _require_kafka()
    try:
        # KafkaProducer plus fiable que KafkaAdminClient avec kafka-python 2.3.0
        probe = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            api_version=(2,6,0),
            request_timeout_ms=timeout_ms,
            max_block_ms=timeout_ms,
        )
        probe.close()
    except (NoBrokersAvailable, KafkaConnectionError, NodeNotReadyError) as e:
        raise ConnectionError(
            f"\n╔══════════════════════════════════════════════════╗\n"
            f"║  Kafka inaccessible sur {bootstrap_servers:<23}║\n"
            f"║  Démarrer: docker-compose up -d                  ║\n"
            f"╚══════════════════════════════════════════════════╝\n"
            f"  Détail: {e}"
        )


# ══════════════════════════════════════════════════════════════
# TOPICS KAFKA
# ══════════════════════════════════════════════════════════════

TOPICS_CONFIG = {
    "fraud.transactions":  {"partitions": 3, "retention_ms": 86_400_000},
    "fraud.alerts":        {"partitions": 1, "retention_ms": 604_800_000},
    "fraud.metrics":       {"partitions": 1, "retention_ms": 3_600_000},
    "fraud.rlhf_feedback": {"partitions": 1, "retention_ms": 604_800_000},
    "fraud.model_updates": {"partitions": 1, "retention_ms": 86_400_000},
    "fraud.dead_letter":   {"partitions": 1, "retention_ms": 604_800_000},
}


def create_topics(bootstrap_servers: str, replication_factor: int = 1):
    _require_kafka()
    try:
        admin = KafkaAdminClient(
            bootstrap_servers=bootstrap_servers,
            api_version=(2,6,0),
            client_id="fraud-topic-creator",
            request_timeout_ms=10_000,
        )
    except Exception as e:
        logger.warning(f"KafkaAdminClient indisponible ({e}) — topics supposés existants")
        return
    try:
        existing = set(admin.list_topics())
        to_create = []
        for name, cfg in TOPICS_CONFIG.items():
            if name not in existing:
                t = NewTopic(
                    name=name,
                    num_partitions=cfg["partitions"],
                    replication_factor=replication_factor,
                    topic_configs={
                        "retention.ms": str(cfg["retention_ms"]),
                        "compression.type": "gzip",
                    },
                )
                to_create.append(t)
        if to_create:
            admin.create_topics(to_create, validate_only=False)
            for t in to_create:
                print(f"   ✅ Topic créé : {t.name} ({t.num_partitions} partitions)")
        else:
            print("   ✅ Tous les topics existent déjà")
    except TopicAlreadyExistsError:
        pass
    finally:
        admin.close()


# ══════════════════════════════════════════════════════════════
# SECTION 1 — TRANSACTION GENERATOR V2 (INTÉGRÉ)
# Taux réalistes 3.5% | Velocity | Géo | Profil client | Zone grise
# ══════════════════════════════════════════════════════════════

# ── Constantes réalistes ──────────────────────────────────────
FRAUD_RATE_PAYMENT   = 0.035   # 3.5% paiements frauduleux (IEEE-CIS réel)
FRAUD_RATE_DEPOSIT   = 0.010   # 1.0% dépôts blanchiment (AML réel)
AMBIGUOUS_RATE       = 0.100   # 10.0% zone grise 0.30-0.70 (SMS/3DS)
ATM_RATE             = 0.005   # 0.5% retraits ATM

# ── Routing principal ─────────────────────────────────────────
def route_transaction(tx: dict) -> str:
    """
    Determine le pipeline selon le type de transaction.
    PAYMENT  -> GAT + XGB_IEEE (463 features) -> regles fraude carte
    DEPOSIT  -> GAT + XGB_AML  (82 features)  -> regles blanchiment AML
    ATM      -> GAT only                       -> regles retrait suspect
    """
    tx_type = tx.get("tx_type_internal", tx.get("tx_type", ""))

    # DEPOSIT : virement compte a compte
    if tx_type in ("DEPOSIT_SUSPECT", "DEPOSIT_NORMAL",
                   "TRANSFER", "WIRE", "ACH",
                   "VIREMENT_ENTRANT", "VIREMENT_SORTANT"):
        return "DEPOSIT"

    # ATM : retrait especes
    elif tx_type in ("ATM", "ATM_NORMAL", "ATM_SUSPECT", "RETRAIT"):
        return "ATM"

    # PAYMENT : paiement carte (defaut)
    else:
        return "PAYMENT"
LEGIT_SAMPLE_RATE    = 0.200   # 20% TX légitimes présentées à l'expert

# ── Données Tunisie réalistes ─────────────────────────────────
PRENOMS_TN = [
    "Mohamed", "Ahmed", "Ali", "Fatima", "Leila", "Amina", "Sami",
    "Khaled", "Nour", "Youssef", "Ines", "Rania", "Bilel", "Mariem",
    "Hatem", "Zied", "Hela", "Sarra", "Malek", "Mehdi", "Sihem",
    "Hafedh", "Manel", "Wael", "Rim", "Anis", "Dorra", "Tarek"
]
NOMS_TN = [
    "Ben Ali", "Saidi", "Trabelsi", "Karray", "Hamdi", "Haddad",
    "Jlassi", "Belhaj", "Chedly", "Brahmi", "Maaroufi", "Zouari",
    "Gharbi", "Slimane", "Boughanmi", "Mbarki", "Fakhfakh", "Chahed",
    "Ben Salah", "Missaoui", "Ayadi", "Kefi", "Dridi", "Turki"
]
VILLES_TN = [
    "Tunis", "Sfax", "Sousse", "Monastir", "Nabeul", "Bizerte",
    "Gabès", "Kairouan", "Ariana", "Ben Arous", "La Marsa", "Hammamet",
    "Djerba", "Gafsa", "Kasserine", "Médenine", "Beja", "Jendouba"
]
VILLES_COORDS = {
    "Tunis": (36.8065, 10.1815), "Sfax": (34.7406, 10.7603),
    "Sousse": (35.8256, 10.6369), "Monastir": (35.7643, 10.8113),
    "Nabeul": (36.4561, 10.7376), "Bizerte": (37.2744, 9.8739),
    "Gabès": (33.8881, 10.0975), "Kairouan": (35.6712, 10.1005),
    "Ariana": (36.8625, 10.1956), "Ben Arous": (36.7531, 10.2289),
    "La Marsa": (36.8781, 10.3246), "Hammamet": (36.4000, 10.6167),
    "Djerba": (33.8075, 10.8451), "Gafsa": (34.4311, 8.7757),
    "Kasserine": (35.1676, 8.8365), "Médenine": (33.3549, 10.5055),
    "Beja": (36.7256, 9.1817), "Jendouba": (36.5011, 8.7803),
}
PAYS_SUSPECTS = ["Dubai", "Moscou", "Lagos", "Bucarest", "Minsk", "Panama"]
COORDS_SUSPECTS = {
    "Dubai": (25.2048, 55.2708), "Moscou": (55.7558, 37.6173),
    "Lagos": (6.5244, 3.3792), "Bucarest": (44.4268, 26.1025),
    "Minsk": (53.9045, 27.5615), "Panama": (8.9936, -79.5197),
}
EMAIL_DOMAINS_LEGIT  = ["gmail.com", "outlook.com", "yahoo.fr",
                         "topnet.tn", "planet.tn", "hexabyte.tn"]
EMAIL_DOMAINS_FRAUD  = ["yopmail.com", "mailnull.com",
                         "guerrillamail.com", "tempmail.org"]
DEVICES_LEGIT   = ["iPhone 14", "Samsung Galaxy S23", "MacBook Pro",
                    "PC Bureau", "iPad", "Huawei P50"]
DEVICES_SUSPECT = ["Appareil Inconnu", "VPN Android", "Tor Browser",
                    "Device #Unknown", "VM-Windows"]
MCC_LEGIT  = ["Carrefour", "Géant", "Monoprix", "STEG", "SONEDE",
               "Pharmacie", "Restaurant", "Station Essence", "Clinique"]
MCC_FRAUD  = ["Casino Online", "Crypto Exchange", "Wire Transfer Int.",
               "Luxury Watch", "Gold Dealer", "Anonymous Payment"]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance en km entre deux points GPS."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))



def _enrich_runtime_risk_fields(tx: dict) -> dict:
    """Sécurité runtime : convertit les champs API en features modèles."""
    tx = dict(tx)

    amount = float(tx.get("amount", tx.get("TransactionAmt", 0)) or 0)
    tx["amount"] = amount
    tx["TransactionAmt"] = amount

    velocity_alert = bool(tx.get("velocity_alert", False))
    impossible_geo = bool(tx.get("impossible_geo", False))

    tx["velocity_1h"] = max(float(tx.get("velocity_1h", 0) or 0), 3.0 if velocity_alert else 0.0)
    tx["velocity_24h"] = max(float(tx.get("velocity_24h", 0) or 0), 8.0 if velocity_alert else 0.0)
    tx["impossible_geo"] = impossible_geo

    device = str(tx.get("device", "") or "").lower()
    tx["device_is_new"] = bool(
        tx.get("device_is_new", False)
        or tx.get("device_new", False)
        or "unknown" in device
        or "new" in device
        or "inconnu" in device
    )
    tx["device_new"] = tx["device_is_new"]

    location = str(tx.get("location", "") or "").lower()
    high_risk_location = any(x in location for x in [
        "highrisk", "high risk", "vpn", "dubai", "lagos", "moscou",
        "casablanca", "panama", "unknown", "inconnue"
    ])
    tx["location_new"] = bool(tx.get("location_new", False) or high_risk_location or impossible_geo)
    tx["country_risk"] = 1.0 if high_risk_location else float(tx.get("country_risk", 0) or 0)

    merchant = str(tx.get("merchant", "") or "").lower()
    tx["merchant_risk"] = 1.0 if any(x in merchant for x in [
        "crypto", "exchange", "casino", "betting", "offshore", "wire transfer"
    ]) else float(tx.get("merchant_risk", 0) or 0)

    return tx


class TransactionGeneratorV2:
    """
    Générateur de transactions bancaires réalistes V2.

    Caractéristiques :
      ✅ Taux fraude 3.5% (identique IEEE-CIS et banques réelles)
      ✅ Velocity : comptage TX réel par client sur 1h/24h
      ✅ Géographie : distance Haversine + géo impossible détectée
      ✅ Profil client : moyenne et écart-type calculés dynamiquement
      ✅ Zone grise 5% : score 40-65% → force l'expert à décider
      ✅ Heure : fraudes 3× plus fréquentes entre 2h et 5h
      ✅ Features[0-8] : signaux réels calculés (pas aléatoires)
      ✅ MCC : marchands légitimes vs suspects
    """

    def __init__(self, n_features: int = 377):
        self.n_features   = n_features
        self._counter     = 0
        # Historique par client : velocity + profil
        self._client_hist: dict = defaultdict(lambda: {
            "tx_times": [],       # timestamps des 24 dernières TX
            "amounts":  [],       # montants historiques
            "devices":  set(),    # appareils connus
            "last_location": None,
            "last_tx_time":  None,
        })

    def _get_client_id(self) -> str:
        """Sélectionne un client parmi une base fixe de 2000."""
        return f"CLIENT_{random.randint(1, 2000):04d}"

    def _compute_velocity(self, client_id: str, now: datetime) -> dict:
        """Calcule la velocity réelle sur 1h et 24h."""
        hist = self._client_hist[client_id]
        now_ts = now.timestamp()
        # Nettoyage : garder 24h
        hist["tx_times"] = [t for t in hist["tx_times"] if now_ts - t < 86400]
        v1h  = sum(1 for t in hist["tx_times"] if now_ts - t < 3600)
        v24h = len(hist["tx_times"])
        hist["tx_times"].append(now_ts)
        return {
            "velocity_1h":   v1h,
            "velocity_24h":  v24h,
            "velocity_alert": v1h >= 10,  # card testing : ≥10 TX en 1h
        }

    def _compute_geo(self, client_id: str, location: str) -> dict:
        """Détecte la géolocalisation impossible (ex: Tunis → Dubai en 30min)."""
        hist      = self._client_hist[client_id]
        last_loc  = hist.get("last_location")
        last_time = hist.get("last_tx_time")
        impossible = False
        distance_km = 0.0

        if last_loc and last_time and location != last_loc:
            all_coords = {**VILLES_COORDS, **COORDS_SUSPECTS}
            c1 = all_coords.get(last_loc)
            c2 = all_coords.get(location)
            if c1 and c2:
                distance_km = _haversine_km(c1[0], c1[1], c2[0], c2[1])
                elapsed_h   = (datetime.now().timestamp() - last_time) / 3600
                max_speed   = 900  # km/h (avion)
                # Seuil: 200km ET 2min écoulées
                min_elapsed_h = 2 / 60  # 2 minutes minimum
                if (elapsed_h > min_elapsed_h and
                    distance_km > 200 and
                    distance_km / elapsed_h > max_speed):
                    impossible = True

        hist["last_location"] = location
        hist["last_tx_time"]  = datetime.now().timestamp()
        return {
            "location":      location,
            "distance_km":   round(distance_km, 1),
            "impossible_geo": impossible,
        }

    def _compute_profile(self, client_id: str, amount: float) -> dict:
        """Calcule le z-score du montant par rapport à l'historique client."""
        hist = self._client_hist[client_id]
        amounts = hist["amounts"]
        z_score = 0.0
        if len(amounts) >= 5:
            mu  = np.mean(amounts)
            sig = np.std(amounts) + 1e-6
            z_score = (amount - mu) / sig
        hist["amounts"].append(amount)
        if len(hist["amounts"]) > 100:
            hist["amounts"] = hist["amounts"][-100:]
        return {"amount_zscore": round(z_score, 3)}

    def _build_features(self, tx_type: str, amount: float,
                         signals: dict, n: int) -> list:
        """
        Construit le vecteur features[100] avec signaux réels.
        features[0-9]   : signaux comportementaux calculés
        features[10-99] : bruit gaussien (à remplacer par PCA réel en prod)
        """
        features = (np.random.randn(n) * 0.3).tolist()

        # features[0]  log-montant normalisé
        features[0] = min(math.log1p(amount) / 12.0, 1.0)
        # features[1]  montant extrême (> 10 000 TND)
        features[1] = 1.0 if amount > 10_000 else (amount / 10_000)
        # features[2]  nuit profonde (02h-05h)
        features[2] = signals.get("night_deep", 0.0)
        # features[3]  heure suspecte (22h-06h)
        features[3] = signals.get("night_tx", 0.0)
        # features[4]  device inconnu
        features[4] = signals.get("device_is_new", 0.0)
        # features[5]  pays suspect
        features[5] = signals.get("country_risk", 0.0)
        # features[6]  géo impossible
        features[6] = 1.0 if signals.get("impossible_geo") else 0.0
        # features[7]  velocity 1h (normalisé)
        features[7] = min(signals.get("velocity_1h", 0) / 10.0, 1.0)
        # features[8]  z-score montant
        features[8] = min(abs(signals.get("amount_zscore", 0.0)) / 5.0, 1.0)
        # features[9]  MCC risk
        features[9] = signals.get("mcc_risk", 0.0)
        # features[10] dépôt (0/1)
        features[10] = 1.0 if tx_type == "DEPOSIT_SUSPECT" else 0.0
        # features[11] weekend
        features[11] = signals.get("is_weekend", 0.0)
        # features[12] montant rond (fraude card testing)
        features[12] = 1.0 if amount % 1000 == 0 and amount >= 1000 else 0.0

        # Renforcement pattern selon type TX
        is_fraud_type = tx_type in ("PAYMENT_FRAUD", "DEPOSIT_SUSPECT")
        is_ambiguous  = tx_type == "PAYMENT_AMBIGUOUS"

        if is_fraud_type:
            for i in range(13, min(50, n)):
                features[i] = random.uniform(0.5, 0.9)
        elif is_ambiguous:
            for i in range(13, min(30, n)):
                features[i] = random.uniform(0.2, 0.6)

        # Composite risk score
        active_signals = sum([
            signals.get("impossible_geo", False),
            signals.get("velocity_alert", False),
            signals.get("night_deep", False),
            signals.get("device_is_new", False),
            signals.get("country_risk", 0) > 0.5,
            amount > 10_000,
            signals.get("amount_zscore", 0) > 3,
        ])
        if len(features) > 70:
            features[70] = min(active_signals / 7.0, 1.0)   # composite risk
            features[71] = 1.0 if active_signals >= 3 else 0.0  # multi-signal flag

        return features

    def generate(self, force_fraud: bool = False) -> dict:
        """Génère une transaction réaliste avec tous les signaux calculés."""
        self._counter += 1
        now        = datetime.now()
        hour       = now.hour
        weekday    = now.weekday()
        is_weekend = weekday >= 5
        night_tx   = hour >= 22 or hour < 6
        night_deep = 2 <= hour < 5     # fraudes 3× plus fréquentes

        # ── Type de transaction ───────────────────────────────
        r = random.random()
        if force_fraud:
            tx_type = "PAYMENT_FRAUD"
        elif r < FRAUD_RATE_PAYMENT:
            tx_type = "PAYMENT_FRAUD"          # 3.5% fraude paiement
        elif r < FRAUD_RATE_PAYMENT + FRAUD_RATE_DEPOSIT:
            tx_type = "DEPOSIT_SUSPECT"         # 1.0% blanchiment depot
        elif r < FRAUD_RATE_PAYMENT + FRAUD_RATE_DEPOSIT + AMBIGUOUS_RATE:
            tx_type = "PAYMENT_AMBIGUOUS"       # 10.0% zone grise paiement
        elif r < FRAUD_RATE_PAYMENT + FRAUD_RATE_DEPOSIT + AMBIGUOUS_RATE + 0.15:
            tx_type = "DEPOSIT_NORMAL"          # 15.0% depot legitime
        elif r < FRAUD_RATE_PAYMENT + FRAUD_RATE_DEPOSIT + AMBIGUOUS_RATE + 0.15 + ATM_RATE:
            tx_type = "ATM_NORMAL"              # 0.5% retrait ATM normal
        else:
            tx_type = "PAYMENT_NORMAL"          # 70.0% paiement normal

        is_fraud   = tx_type in ("PAYMENT_FRAUD", "DEPOSIT_SUSPECT")  # labels ground truth
        is_deposit = tx_type in ("DEPOSIT_SUSPECT", "DEPOSIT_NORMAL")
        is_atm     = tx_type in ("ATM", "ATM_NORMAL", "ATM_SUSPECT")

        # ── Montant réaliste ──────────────────────────────────
        if tx_type == "PAYMENT_FRAUD":
            amount = round(random.uniform(1_500, 18_000), 2)
            if random.random() < 0.4:      # montant rond = card testing
                amount = float(round(amount / 1000) * 1000)
        elif tx_type == "DEPOSIT_SUSPECT":
            amount = round(random.uniform(8_000, 65_000), 2)
        elif tx_type == "PAYMENT_AMBIGUOUS":
            amount = round(random.uniform(400, 3_500), 2)
        else:
            # Légitime : distribution log-normale (salaires TN)
            amount = round(abs(random.lognormvariate(5.5, 0.8)), 2)
            amount = max(15.0, min(amount, 2_500.0))

        # ── Client ────────────────────────────────────────────
        client_id = self._get_client_id()
        prenom    = random.choice(PRENOMS_TN)
        nom       = random.choice(NOMS_TN)

        # ── Localisation ──────────────────────────────────────
        if is_fraud and random.random() < 0.55:
            location  = random.choice(PAYS_SUSPECTS)
            country_risk = 1.0
        else:
            location  = random.choice(VILLES_TN)
            country_risk = 0.0

        # ── Device ───────────────────────────────────────────
        hist       = self._client_hist[client_id]
        if is_fraud and random.random() < 0.70:
            device = random.choice(DEVICES_SUSPECT)
        else:
            if hist["devices"]:
                device = random.choice(list(hist["devices"]))
            else:
                device = random.choice(DEVICES_LEGIT)
                hist["devices"].add(device)

        device_is_new = device not in hist["devices"]
        if device not in hist["devices"] and len(hist["devices"]) < 5:
            hist["devices"].add(device)

        # ── MCC ──────────────────────────────────────────────
        if is_fraud:
            merchant = random.choice(MCC_FRAUD)
            mcc_risk  = 0.9
        elif tx_type == "PAYMENT_AMBIGUOUS":
            merchant = random.choice(MCC_FRAUD[:2] + MCC_LEGIT)
            mcc_risk  = 0.4
        else:
            merchant = random.choice(MCC_LEGIT)
            mcc_risk  = 0.05

        # ── Email ─────────────────────────────────────────────
        domain = random.choice(EMAIL_DOMAINS_FRAUD if is_fraud and random.random() < 0.4
                               else EMAIL_DOMAINS_LEGIT)

        # ── Signaux calculés ─────────────────────────────────
        velocity_data = self._compute_velocity(client_id, now)
        geo_data      = self._compute_geo(client_id, location)

        # ── Injection signaux réalistes pour PAYMENT_FRAUD ──────────────
        # _compute_geo retourne impossible=False si pas d'historique client
        # On force les signaux pour que le modèle détecte correctement
        if tx_type == "PAYMENT_FRAUD":
            import random as _rnd
            if _rnd.random() < 0.65:           # 65% des fraudes ont geo impossible
                geo_data["impossible_geo"] = True
                geo_data["distance_km"]    = _rnd.uniform(400, 1500)
            signals_override = {
                "velocity_1h":    _rnd.randint(4, 10),
                "velocity_24h":   _rnd.randint(8, 18),
                "velocity_alert": True,
                "night_deep":     True if (hour < 5 or hour >= 22) else _rnd.random() < 0.4,
            }
        elif tx_type == "DEPOSIT_SUSPECT":
            import random as _rnd
            signals_override = {
                "velocity_1h":  _rnd.randint(2, 6),
                "velocity_24h": _rnd.randint(5, 12),
                "velocity_alert": _rnd.random() < 0.5,
            }
        else:
            signals_override = {}
        profile_data  = self._compute_profile(client_id, amount)

        signals = {
            "night_tx":      1.0 if night_tx   else 0.0,
            "night_deep":    1.0 if night_deep  else 0.0,
            "is_weekend":    1.0 if is_weekend  else 0.0,
            "device_is_new": 1.0 if device_is_new else 0.0,
            "country_risk":  country_risk,
            "mcc_risk":      mcc_risk,
            **velocity_data,
            **geo_data,
            **profile_data,
        }

        # ── Appliquer signals_override pour PAYMENT_FRAUD / DEPOSIT_SUSPECT ──
        if 'signals_override' in dir():
            signals.update(signals_override)
            # Aussi mettre à jour geo_data si override contient geo
            if signals_override.get('impossible_geo') is not None:
                signals['impossible_geo'] = signals_override['impossible_geo']
            if signals_override.get('distance_km') is not None:
                signals['distance_km'] = signals_override['distance_km']
        # ── Score fraude simulé (cohérent avec les signaux) ───
        if tx_type == "PAYMENT_FRAUD":
            base = random.uniform(0.45, 0.72)
            if signals["impossible_geo"]:     base = min(base + 0.15, 0.75)
            if signals["velocity_alert"]:     base = min(base + 0.10, 0.65)
            if signals["night_deep"]:         base = min(base + 0.03, 0.75)
        elif tx_type == "DEPOSIT_SUSPECT":
            base = random.uniform(0.45, 0.70)
        elif tx_type == "PAYMENT_AMBIGUOUS":
            base = random.uniform(0.40, 0.64)   # zone grise
        else:
            base = random.uniform(0.04, 0.38)   # clairement légitime

        features = self._build_features(tx_type, amount, signals, self.n_features)

        # ── ID transaction ────────────────────────────────────
        suffix = f"{random.randint(0, 0xFFFF):04X}"
        tx_id  = f"TX_{self._counter:05d}_{suffix}"

        return {
            # Identifiants
            "tx_id":             tx_id,
            "transaction_id":    tx_id,     # compatibilité Kafka
            "client_id":         client_id,
            "client_name":       f"{prenom} {nom}",
            "client_email":      f"{prenom.lower()}.{nom.lower().replace(' ','')}@{domain}",
            "account_type":      random.choices(
                ["Standard", "Premium", "Gold", "Business"],
                weights=[60, 25, 10, 5]
            )[0],
            # Transaction
            "amount":            amount,
            "merchant":          merchant,
            "is_deposit":        is_deposit,
            "tx_type":           tx_type,  # expose PAYMENT_FRAUD / DEPOSIT_SUSPECT directement
            "route":             route_transaction({"tx_type_internal": tx_type}),
            "tx_type_internal":  tx_type,
            "is_fraud_gt":       is_fraud,
            "product_cd":        "W" if is_deposit else "C",
            # Contexte
            "device":            device,
            "location":          location,
            "hour":              hour,
            "weekday":           weekday,
            "is_weekend":        is_weekend,
            "timestamp":         now.isoformat(),
            # Signaux réels calculés
            "velocity_1h":       signals["velocity_1h"],
            "velocity_24h":      signals["velocity_24h"],
            "velocity_alert":    signals["velocity_alert"],
            "impossible_geo":    signals["impossible_geo"],
            "distance_km":       signals["distance_km"],
            "device_is_new":     device_is_new,
            "night_transaction": night_tx,
            "night_deep":        night_deep,
            "amount_zscore":     signals["amount_zscore"],
            "country_risk":      country_risk,
            "mcc_risk":          mcc_risk,
            "is_ambiguous":      tx_type == "PAYMENT_AMBIGUOUS",
            "is_legit_sample":   False,     # sera mis à True si présenté à expert
            # Score simulé générateur (seed uniquement)
            # IMPORTANT: ne pas le confondre avec les vrais scores modèles
            "fraud_prob_seed":   round(base, 4),
            # Features GNN
            "features":          features,
            # Fraude reasons (pour interface)
            "fraud_reasons":     self._build_reasons(signals, amount, tx_type),
        }

    def _build_reasons(self, signals: dict, amount: float, tx_type: str) -> list:
        reasons = []
        if signals.get("impossible_geo"):
            reasons.append(f"Géolocalisation impossible ({signals.get('distance_km',0):.0f} km en <30min)")
        if signals.get("velocity_alert"):
            reasons.append(f"Velocity élevée : {signals.get('velocity_1h',0)} TX en 1h (card testing)")
        if signals.get("night_deep"):
            reasons.append("Heure suspecte : 02h-05h (fraudes 3× plus fréquentes)")
        if signals.get("device_is_new"):
            reasons.append("Appareil jamais utilisé (first-seen device)")
        if signals.get("country_risk", 0) > 0.5:
            reasons.append(f"Localisation à risque : {signals.get('location','?')}")
        if signals.get("amount_zscore", 0) > 3:
            reasons.append(f"Montant anormal : z-score = {signals.get('amount_zscore',0):.1f}σ")
        if amount > 10_000:
            reasons.append(f"Montant élevé : {amount:,.0f} TND")
        if tx_type == "DEPOSIT_SUSPECT":
            reasons.append("Dépôt suspect : possible blanchiment")
        return reasons


# ══════════════════════════════════════════════════════════════
# SECTION 2 — TRANSACTION NORMALIZER (INTÉGRÉ)
# Convertit TX brute → features[100] normalisées pour GNN
# ══════════════════════════════════════════════════════════════

class TransactionNormalizer:
    """
    Couche d'abstraction entre le générateur/API et le GNN.

    Garantit que le GNN reçoit toujours les mêmes features[100]
    qu'il vienne de la simulation V2 ou d'une vraie API bancaire.

    features[0-12]  : signaux comportementaux calculés
    features[13-69] : features supplémentaires contextuelles
    features[70]    : composite risk score (0-7 signaux)
    features[71]    : multi-signal flag (≥3 signaux actifs)
    features[72-99] : bruit gaussien (remplacer par PCA en prod réelle)
    """

    def __init__(self, n_features: int = 377):
        self.n_features = n_features
        print("✅ TransactionNormalizer chargé — features réelles activées")

    def normalize(self, tx: dict) -> np.ndarray:
        """
        Entrée  : dict transaction (simulation V2 ou API réelle)
        Sortie  : np.ndarray[100] normalisé pour GNN
        """
        features = np.zeros(self.n_features, dtype=np.float32)
        amount   = float(tx.get("amount", 0))

        # ── Signaux comportementaux [0-12] ────────────────────
        features[0]  = min(math.log1p(amount) / 12.0, 1.0)
        features[1]  = 1.0 if amount > 10_000 else amount / 10_000
        features[2]  = float(tx.get("night_deep",        False))
        features[3]  = float(tx.get("night_transaction", False))
        features[4]  = float(tx.get("device_is_new",     False))
        features[5]  = float(tx.get("country_risk",      0.0))
        features[6]  = float(tx.get("impossible_geo",    False))
        features[7]  = min(float(tx.get("velocity_1h",  0)) / 10.0, 1.0)
        features[8]  = min(abs(float(tx.get("amount_zscore", 0.0))) / 5.0, 1.0)
        features[9]  = float(tx.get("mcc_risk",          0.0))
        features[10] = float(tx.get("is_deposit",        False))
        features[11] = float(tx.get("is_weekend",        False))
        features[12] = 1.0 if amount % 1000 == 0 and amount >= 1000 else 0.0

        # ── Velocity 24h [13-14] ──────────────────────────────
        features[13] = min(float(tx.get("velocity_24h", 0)) / 50.0, 1.0)
        features[14] = float(tx.get("velocity_alert", False))

        # ── Distance géo [15] ────────────────────────────────
        features[15] = min(float(tx.get("distance_km", 0)) / 10_000.0, 1.0)

        # ── Heure normalisée [16] ─────────────────────────────
        hour = int(tx.get("hour", datetime.now().hour))
        features[16] = hour / 23.0

        # ── Ambiguïté [17] ────────────────────────────────────
        features[17] = float(tx.get("is_ambiguous", False))

        # ── Si TX vient de simulation V2 → copier features existantes
        existing = tx.get("features", [])
        if existing and len(existing) >= 18:
            for i in range(18, min(70, self.n_features, len(existing))):
                features[i] = float(existing[i])

        # ── Composite risk [70-71] ────────────────────────────
        active = sum([
            bool(tx.get("impossible_geo")),
            bool(tx.get("velocity_alert")),
            bool(tx.get("night_deep")),
            bool(tx.get("device_is_new")),
            float(tx.get("country_risk", 0)) > 0.5,
            amount > 10_000,
            abs(float(tx.get("amount_zscore", 0))) > 3,
        ])
        features[70] = min(active / 7.0, 1.0)
        features[71] = 1.0 if active >= 3 else 0.0

        # ── Bruit résiduel [72-99] ────────────────────────────
        if existing and len(existing) > 71:
            for i in range(72, min(self.n_features, len(existing))):
                features[i] = float(existing[i])
        else:
            features[72:] = np.random.randn(self.n_features - 72) * 0.1

        return features

    def from_bank_api(self, api_tx: dict) -> dict:
        """
        Adaptateur pour vraie API bancaire (Attijari / BIAT / STB).
        Convertit le format API réel → format interne.
        À personnaliser selon l'API de la banque partenaire.
        """
        return {
            "tx_id":             api_tx.get("id") or api_tx.get("transactionId", ""),
            "transaction_id":    api_tx.get("id") or api_tx.get("transactionId", ""),
            "amount":            float(api_tx.get("amount") or api_tx.get("montant", 0)),
            "is_deposit":        api_tx.get("type") in ("DEPOT", "VIREMENT_ENTRANT", "CREDIT"),
            "client_name":       api_tx.get("clientName") or api_tx.get("nomClient", ""),
            "client_email":      api_tx.get("email", ""),
            "device":            api_tx.get("device") or api_tx.get("appareil", ""),
            "location":          api_tx.get("location") or api_tx.get("localisation", ""),
            "merchant":          api_tx.get("merchant") or api_tx.get("marchand", ""),
            "account_from":      api_tx.get("account_from") or api_tx.get("Account_From") or api_tx.get("source_account") or api_tx.get("compte_source", ""),
            "account_to":        api_tx.get("account_to") or api_tx.get("Account_To") or api_tx.get("destination_account") or api_tx.get("compte_destination", ""),
            "timestamp":         api_tx.get("timestamp") or datetime.now().isoformat(),
            # Signaux à calculer après conversion
            "velocity_1h":       0,
            "velocity_alert":    False,
            "impossible_geo":    False,
            "device_is_new":     True,
            "night_transaction": False,
            "amount_zscore":     0.0,
        }


# ══════════════════════════════════════════════════════════════
# SECTION 3 — KAFKA PRODUCER
# ══════════════════════════════════════════════════════════════

class FraudKafkaProducer:
    """Producteur Kafka — acks=all, gzip, retries=5."""

    def __init__(self, bootstrap_servers: str = "kafka:9092"):
        _require_broker(bootstrap_servers)
        self.bootstrap_servers = bootstrap_servers
        self._producer = KafkaProducer(
            bootstrap_servers    = bootstrap_servers,
            api_version          = (2,6,0),
            client_id            = "fraud-producer",
            value_serializer     = lambda v: json.dumps(v, default=str).encode("utf-8"),
            key_serializer       = lambda k: k.encode("utf-8") if k else None,
            acks                 = "all",
            retries              = 5,
            retry_backoff_ms     = 200,
            linger_ms            = 10,
            batch_size           = 32_768,
            compression_type     = "gzip",
            max_block_ms         = 5_000,
            request_timeout_ms   = 10_000,
            delivery_timeout_ms  = 30_000,
        )
        logger.info(f"✅ KafkaProducer connecté: {bootstrap_servers}")

    def send(self, topic: str, key: str, value: dict,
             partition: Optional[int] = None) -> bool:
        def on_error(e):
            logger.error(f"❌ Kafka send error [{topic}]: {e}")
        try:
            future = self._producer.send(topic, key=key, value=value, partition=partition)
            future.add_errback(on_error)
            return True
        except KafkaTimeoutError as e:
            logger.error(f"❌ Kafka timeout [{topic}]: {e}")
            return False

    def send_transaction(self, tx: dict) -> bool:
        tx_id = tx.get("transaction_id") or tx.get("tx_id", "unknown")
        return self.send("fraud.transactions", tx_id, {
            **tx, "kafka_ts": datetime.now().isoformat(),
            "producer_id": "fraud-gnn-service",
        })

    def send_alert(self, alert: dict) -> bool:
        return self.send("fraud.alerts", alert.get("transaction_id", ""), alert)

    def send_metrics(self, metrics: dict) -> bool:
        return self.send("fraud.metrics", "metrics", metrics)

    def send_model_update(self, checkpoint_path: str, version: str = "latest") -> bool:
        return self.send("fraud.model_updates", "update", {
            "checkpoint_path": checkpoint_path,
            "version": version,
            "ts": datetime.now().isoformat(),
        })

    def flush(self, timeout: float = 10.0):
        self._producer.flush(timeout=timeout)

    def close(self):
        self._producer.flush(timeout=10.0)
        self._producer.close()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()


# ══════════════════════════════════════════════════════════════
# SECTION 4 — KAFKA CONSUMER
# ══════════════════════════════════════════════════════════════

class FraudKafkaConsumer:
    """Consommateur Kafka générique avec heartbeat et reconnexion."""

    def __init__(self, topics: List[str], group_id: str,
                 bootstrap_servers: str = "kafka:9092",
                 auto_offset_reset: str = "latest",
                 max_poll_records: int  = 50,
                 enable_auto_commit: bool = True):
        _require_broker(bootstrap_servers)
        self._enable_auto_commit = enable_auto_commit
        self._consumer = KafkaConsumer(
            *topics,
            bootstrap_servers       = bootstrap_servers,
            api_version             = (2,6,0),
            group_id                = group_id,
            client_id               = f"{group_id}-client",
            value_deserializer      = lambda v: json.loads(v.decode("utf-8")),
            key_deserializer        = lambda k: k.decode("utf-8") if k else None,
            auto_offset_reset       = auto_offset_reset,
            enable_auto_commit      = enable_auto_commit,
            auto_commit_interval_ms = 1_000,
            session_timeout_ms      = 30_000,
            heartbeat_interval_ms   = 10_000,
            max_poll_interval_ms    = 300_000,
            max_poll_records        = max_poll_records,
            fetch_min_bytes         = 1,
            fetch_max_wait_ms       = 500,
            request_timeout_ms      = 60_000,
        )
        logger.info("KafkaConsumer connecté: %s [%s] auto_commit=%s",
                    topics, group_id, enable_auto_commit)

    def poll(self, timeout_ms: int = 1000) -> Optional[dict]:
        records = self._consumer.poll(timeout_ms=timeout_ms)
        for tp, msgs in records.items():
            if msgs: return msgs[0].value
        return None

    def poll_all(self, timeout_ms: int = 1000) -> List[dict]:
        records = self._consumer.poll(timeout_ms=timeout_ms)
        return [msg.value for tp, msgs in records.items() for msg in msgs]

    def __iter__(self):
        for msg in self._consumer: yield msg.value

    def commit(self): self._consumer.commit()
    def close(self):
        try: self._consumer.close()
        except Exception: pass
    def __enter__(self): return self
    def __exit__(self, *_): self.close()


# ══════════════════════════════════════════════════════════════
# SECTION 5 — TRANSACTION PRODUCER WORKER
# ══════════════════════════════════════════════════════════════

class TransactionProducerWorker:
    """
    Thread qui génère des transactions via TransactionGeneratorV2
    et les publie dans fraud.transactions à débit constant.
    """

    def __init__(self, producer: FraudKafkaProducer,
                 n_features: int = 100,
                 rate_per_second: float = 2.0):
        self.producer        = producer
        self.rate_per_second = rate_per_second
        # 🔥 FIX FINAL — utiliser generator enrichi avec client_db
        from src.production.transaction_generator_v2 import ClientDatabase, TransactionGeneratorV2

        client_db = ClientDatabase("./data/tunisia")
        self.generator = TransactionGeneratorV2(
            n_features=n_features,
            client_db=client_db
        )
        # Patch IEEE-CIS reel
        try:
            from src.production.real_producer_patch import patch_generator
            # self.generator = patch_generator(self.generator, "data/train_transaction.csv")  # DISABLED: use synthetic generator
        except Exception as e:
            import logging; logging.getLogger(__name__).warning(f"patch_generator non applique: {e}")
        self.running         = False
        self._thread: Optional[threading.Thread] = None
        self.stats = {
            "total_produced": 0, "fraud_produced": 0,
            "deposit_produced": 0, "payment_produced": 0, "errors": 0,
        }
        print("✅ TransactionGeneratorV2 chargé — taux réalistes 3.5%")

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="KafkaTxProducer")
        self._thread.start()
        print(f"✅ TransactionProducer démarré → fraud.transactions ({self.rate_per_second} TX/s)")

    def stop(self):
        self.running = False
        self.producer.flush()
        print(f"⛔ TransactionProducer arrêté ({self.stats['total_produced']} TX produits)")

    def _loop(self):
        interval = 1.0 / max(0.01, self.rate_per_second)
        while self.running:
            t0 = time.perf_counter()
            tx = self.generator.generate()
            # Assurer compatibilité transaction_id
            if "tx_id" in tx and "transaction_id" not in tx:
                tx["transaction_id"] = tx["tx_id"]
            ok = self.producer.send_transaction(tx)
            if ok:
                self.stats["total_produced"] += 1
                is_fraud = tx.get("is_fraud_gt",
                    tx.get("tx_type_internal", "") in ("PAYMENT_FRAUD", "DEPOSIT_SUSPECT"))
                if is_fraud:          self.stats["fraud_produced"]   += 1
                if tx.get("is_deposit"): self.stats["deposit_produced"] += 1
                else:                 self.stats["payment_produced"] += 1
            else:
                self.stats["errors"] += 1
            elapsed = time.perf_counter() - t0
            time.sleep(max(0.0, interval - elapsed))


# ══════════════════════════════════════════════════════════════
# SECTION 5b — DÉDUPLICATION tx_id (Sprint 20 — idempotence)
# ══════════════════════════════════════════════════════════════

class _TxDedupCache:
    """Cache borné, en mémoire, pour la déduplication par tx_id.

    C'est un raccourci de PERFORMANCE uniquement — jamais la source de
    vérité. La source de vérité restart-safe est audit_store.get_by_tx_id()
    (déjà persistant en SQLite/PostgreSQL, déjà indexé sur tx_id, déjà
    écrit à la fin de chaque traitement réussi — voir KafkaFraudProcessor
    ._check_duplicate()). Une absence dans ce cache ne peut donc jamais
    provoquer un faux NEW : l'appelant retombe toujours sur audit_store.
    Une entrée n'est écrite ici QU'APRÈS confirmation que la persistance
    a réussi (voir le point d'appel de .put() dans _process()), afin
    qu'une transaction dont le traitement a échoué reste toujours
    retraitable (voir SPRINT_20_REPORT.md §26).
    """

    def __init__(self, maxsize: int = 2000):
        self._maxsize = maxsize
        self._data: "OrderedDict[str, tuple]" = OrderedDict()

    def get(self, tx_id: str):
        if tx_id in self._data:
            self._data.move_to_end(tx_id)
            return self._data[tx_id]
        return None

    def put(self, tx_id: str, signature: tuple) -> None:
        self._data[tx_id] = signature
        self._data.move_to_end(tx_id)
        while len(self._data) > self._maxsize:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


# ══════════════════════════════════════════════════════════════
# SECTION 6 — KAFKA FRAUD PROCESSOR (avec Normalizer intégré)
# ══════════════════════════════════════════════════════════════

class KafkaFraudProcessor:
    """
    Consomme fraud.transactions, applique GNN + XGBoost,
    ajuste le score selon les signaux réels, publie les alertes.

    Pipeline par transaction :
      Kafka msg → TransactionNormalizer → features[100]
               → GNN + XGBoost Ensemble
               → +0.85 si géo impossible
               → +0.75 si velocity alert
               → Alerte si score ≥ threshold
    """

    def __init__(self, model, device,
                 consumer: FraudKafkaConsumer,
                 producer: FraudKafkaProducer,
                 fraud_system=None,
                 threshold: float = 0.75,  # ✅ calibré IEEE-CIS
                 use_class: int = 1,
                 config: dict | None = None):
        self.model        = model
        self.device       = device
        self.consumer     = consumer
        self.producer     = producer
        self.fraud_system = fraud_system
        self.threshold    = threshold
        self.use_class    = use_class
        self.config       = config or {}
        self.running      = False
        self._thread: Optional[threading.Thread] = None
        self.fraud_history: List[dict] = []
        self._latencies:    List[float] = []
        self.stats = {
            "total_processed": 0, "frauds_detected": 0, "emails_sent": 0,
            "deposits_detected": 0, "payments_detected": 0,
            "geo_impossible_caught": 0, "velocity_caught": 0,
            "legit": 0, "suspect": 0, "fraud": 0,
            "avg_latency_ms": 0.0, "throughput_per_s": 0.0,
        }
        self._t_start = time.time()

        # ── TransactionNormalizer intégré ─────────────────────
        self._normalizer = TransactionNormalizer()

        # ── Sliding Graph Processor (GNN réel) ─────────────────
        # Sprint 9 : feature_dim aligné sur le contrat réel du GNN — le
        # checkpoint gnn_aml.pt déclare in_channels=11 (vérifié :
        # ckpt['in_channels']==11, conv1.lin.weight.shape==[256, 11]), et
        # _gnn_feat14() (malgré son nom hérité) retourne bien 11 valeurs
        # (voir son docstring). feature_dim=14 était incohérent avec les deux
        # — voir SPRINT_9_REPORT.md §5 pour la démonstration complète.
        try:
            from src.production.sliding_graph_processor import SlidingGraphProcessor
            self._sgp = SlidingGraphProcessor(
                window_size=50,
                feature_dim=11,
                sim_threshold=0.85
            )
            print("✅ SlidingGraphProcessor ACTIVÉ (graph streaming)")
        except Exception as e:
            self._sgp = None
            print(f"⚠️ SlidingGraphProcessor désactivé: {e}")

    # ────────────────────────────────────────────────────────────
    # TRI-MODEL ENSEMBLE — HybridGAT v7-fixed + LightGBM v8 + XGBoost AML v7
    # ────────────────────────────────────────────────────────────
    _tri_loaded    : bool = False
    _lgbm          = None
    _lgbm_cols     = None
    _gnn           = None
    _xgb           = None
    _xgb_cols      = None
    _w_gnn         : float = 0.10
    _w_lgbm        : float = 0.70
    _w_xgb         : float = 0.20
    _thr_gnn       : float = 0.40
    _thr_lgbm      : float = 0.84
    _thr_xgb       : float = 0.90
    _ens_mtime     : float = 0.0
    _LOG_MAX       : float = 9.2166   # log1p(25000)
    _AMT_MEAN      : float = 3000.0
    _AMT_STD       : float = 4000.0
    # Cache fraud_network.json — chargé une fois, rafraîchi sur changement fichier
    _fraud_nodes   : set   = None   # set des account_id connus comme frauduleux
    _fraud_net_mtime: float = -1.0

    def _reload_weights_if_needed(self):
        """Recharge ensemble_weights.json si modifié (toutes les 5 min)."""
        import os, time
        p = './outputs/models/ensemble_weights.json'
        try:
            mtime = os.path.getmtime(p)
            if mtime > self._ens_mtime:
                ens = json.load(open(p))
                self._w_gnn    = float(ens.get('gnn_weight',  0.10))
                self._w_lgbm   = float(ens.get('lgbm_weight', 0.70))
                self._w_xgb    = float(ens.get('xgb_weight',  0.20))
                self._thr_gnn  = float(ens.get('gnn_threshold',  0.40))
                self._thr_lgbm = float(ens.get('lgbm_threshold', 0.75))  # ✅ cohérent
                self._thr_xgb  = float(ens.get('xgb_threshold',  0.90))
                self._ens_mtime = mtime
        except Exception as _ew_err:
            # Sprint 19 : repli sûr (poids/seuils précédents conservés),
            # journalisé à titre de diagnostic — ne bloque jamais le scoring.
            logger.debug("[ENSEMBLE_WEIGHTS] Rechargement échoué, valeurs précédentes conservées : %s", _ew_err)

    def _load_tri_models(self):
        """Charge les 3 modèles + meta-learner LogReg 35D (lazy loading)."""
        if self._tri_loaded:
            return
        import lightgbm as lgb, xgboost as xgb_lib
        import torch, json, pickle
        import logging
        _log = logging.getLogger("infer")
        from src.models.gnn_model import HybridGAT as _HybridGAT

        # ── GNN HybridGAT AML (gnn_aml.pt — 11 features) ───────
        _gnn_path = './outputs/models/gnn_aml.pt'
        if os.path.exists(_gnn_path):
            try:
                ckpt = torch.load(_gnn_path, map_location='cpu', weights_only=False)
                in_ch = int(ckpt.get('in_channels', 11))
                self._gnn = _HybridGAT(in_ch=in_ch, hidden=64, heads=4, dropout=0.3)
                self._gnn.load_state_dict(ckpt['model_state'], strict=False)
                self._gnn.eval()
                self._gnn_dest_risk   = ckpt.get('dest_risk_map',   {})
                self._gnn_neigh_fraud = ckpt.get('neigh_fraud_map', {})
                self._gnn_in_ch       = in_ch
                _log.info(
                    f"GNN AML chargé | in_ch={in_ch} | "
                    f"val_auc={ckpt.get('val_auc',0):.4f} | "
                    f"test_auc={ckpt.get('test_auc',0):.4f}"
                )
            except Exception as _e_gnn:
                _log.warning(f"GNN load failed ({_e_gnn}) — GNN désactivé, fallback score neutre")
                self._gnn = None
        else:
            _log.warning("gnn_aml.pt absent — GNN désactivé, fallback score neutre")
            self._gnn = None

        # ── Bundle v8_gnn : LGBM v8 + XGB v8 + Meta-learner ────
        _bundle_path = './outputs/models/fusion_bundle_v8_gnn.pkl'
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _bundle = pickle.load(open(_bundle_path, 'rb'))

            # LGBM v8 (114 features IEEE)
            self._lgbm      = _bundle['lgbm_model']
            self._lgbm_cols = _bundle['all_features']

            # XGB v8 (114 features IEEE)
            self._xgb_v8      = _bundle['xgb_model']
            self._xgb_v8_cols = _bundle['all_features']

            # LGBM Booster avec vrais noms de features
            _lgbm_booster = _bundle.get('lgbm_booster_fixed')
            if _lgbm_booster is None and _os.path.exists('outputs/models/lgbm_v8_fixed.txt'):
                import lightgbm as _lgb2
                _lgbm_booster = _lgb2.Booster(model_file='outputs/models/lgbm_v8_fixed.txt')
            if _lgbm_booster is not None:
                self._lgbm_booster = _lgbm_booster
                _log.info("LGBM booster_fixed chargé ✅ (noms IEEE corrects)")

            # Meta-learner LogReg 35D
            self._meta_lr     = _bundle.get('meta_learner_gnn')
            self._meta_scaler = _bundle.get('meta_scaler_gnn')
            self._meta_active = (self._meta_lr is not None and
                                 self._meta_scaler is not None)
            self._bundle_medians  = _bundle.get('medians', {})
            self._bundle_cat_enc  = _bundle.get('cat_encoders', {})
            self._bundle_freq_map = _bundle.get('freq_maps', {})
            _log.info(f"Bundle v8_gnn charge | features={len(self._lgbm_cols)} | "
                      f"meta={'OK' if self._meta_active else 'ABSENT'}")
        except Exception as e:
            _log.warning(f"Bundle v8_gnn echec ({e}) — fallback lgbm_behavioral")
            self._lgbm      = lgb.Booster(model_file='./outputs/models/lgbm_behavioral.txt')
            _lgbm_meta      = json.load(open('./outputs/models/lgbm_behavioral_cols.json'))
            self._lgbm_cols = _lgbm_meta['columns'] if isinstance(_lgbm_meta, dict) else _lgbm_meta
            self._meta_active = False

        # ── XGBoost AML v7 (442D bancaire) ──────────────────────
        self._xgb = xgb_lib.Booster()
        self._xgb.load_model('./outputs/models/xgboost_aml.json')
        self._xgb_cols = json.load(open('./outputs/models/xgboost_aml_cols.json'))

        self._reload_weights_if_needed()
        self._tri_loaded = True
        _log.warning(
            "XGB-AML 46-dim neutralisé : feature mismatch — "
            "gnn_emb(32)+biz14(14) != features bancaires attendues. "
            "AML scoring actif uniquement via AMLDetector (dépôts) "
            "et streaming_aml_graph."
        )
        _log.info("Tri-model + meta-learner loaded OK")

        # ── Explainability Layer (Sprint 7) — SHAPExplainer lazy, read-only ──
        # Construit une seule fois, sur les MÊMES objets modèles que ceux
        # réellement utilisés pour scorer dans _infer() (même sélection
        # lgbm_booster/lgbm que L1332-1335, même self._xgb_v8). N'affecte
        # jamais le scoring : explain() est un calcul d'attribution, pas une
        # prédiction. Absent si le bundle v8 n'a pas chargé (fallback
        # lgbm_behavioral) — le scoring continue alors sans explicabilité SHAP,
        # voir src/production/explainability.py.
        self._shap_explainer = None
        if hasattr(self, '_xgb_v8') and hasattr(self, '_xgb_v8_cols'):
            try:
                from src.production.shap_explainer import SHAPExplainer
                _lgbm_for_shap = getattr(self, '_lgbm_booster', None) or self._lgbm
                self._shap_explainer = SHAPExplainer(
                    lgbm_model=_lgbm_for_shap,
                    xgb_model=self._xgb_v8,
                    feature_names=self._xgb_v8_cols,
                )
                _log.info("SHAPExplainer (Sprint 7) initialisé sur les modèles réellement utilisés")
            except Exception as _shap_init_err:
                _log.warning("SHAPExplainer init échouée (non bloquant) : %s", _shap_init_err)
                self._shap_explainer = None

    # ── Feature builders ────────────────────────────────────────
    def _lgbm_feat(self, tx: dict) -> list:
        import math
        a = float(tx.get('amount', 0)); h = int(tx.get('hour', 12))
        return [a, float(tx.get('velocity_1h',0)), float(tx.get('velocity_24h',0)),
                float(tx.get('country_risk',0)), float(tx.get('impossible_geo',0)),
                float(tx.get('night_deep',0)), float(tx.get('distance_km',0)),
                h, int(tx.get('is_weekend',0)), math.log1p(a),
                int(round(a)==a), int(a>1000), int(h<6 or h>=22)]

    def _gnn_feat14(self, tx: dict) -> list:
        """Produit 11 features AML pour gnn_aml.pt (HybridGAT in_ch=11).

        Ordre : amount, fan_out, fan_in, amt_zscore, log_velocity,
                log_fan_out, log_fan_in, is_cycle_node, currency_risk,
                dest_risk, neigh_fraud_src
        """
        import math, numpy as _np
        a        = float(tx.get('amount', 0))
        fan_out  = float(tx.get('aml_fan_out', tx.get('fan_out', 0)))
        fan_in   = float(tx.get('fan_in', 0))
        velocity = float(tx.get('velocity_1h', 0))
        z        = float(_np.clip((a - self._AMT_MEAN) / (self._AMT_STD + 1e-9), -5, 5))
        is_cycle = float(bool(tx.get('is_cycle_node', False)))
        currency = str(tx.get('currency', ''))
        _CURRENCY_RISK = {'TND': 0.1, 'USD': 0.2, 'EUR': 0.15, 'GBP': 0.15,
                          'RUB': 0.7, 'CNY': 0.5, 'AED': 0.4, 'SAR': 0.35}
        currency_risk = float(_CURRENCY_RISK.get(currency, 0.3))
        dest_risk    = float(getattr(self, '_gnn_dest_risk',   {}).get(
                             str(tx.get('account_to', '')), 0.0))
        neigh_fraud  = float(getattr(self, '_gnn_neigh_fraud', {}).get(
                             str(tx.get('account_from', '')), 0.0))
        return [
            a / 25000.0,
            fan_out / 10.0,
            fan_in  / 10.0,
            z / 10.0 + 0.5,
            math.log1p(velocity) / math.log1p(20),
            math.log1p(fan_out)  / math.log1p(10),
            math.log1p(fan_in)   / math.log1p(10),
            is_cycle,
            currency_risk,
            dest_risk,
            neigh_fraud,
        ]


    def _build_114_features(self, tx: dict) -> list:
        """Construit le vecteur 114 features IEEE pour LGBM v8 + XGB v8."""
        import math
        a   = float(tx.get('amount', 0))
        h   = int(tx.get('hour', 12))
        dw  = int(tx.get('dayofweek', 0))
        v1  = float(tx.get('velocity_1h', 0))
        v24 = float(tx.get('velocity_24h', 0))
        med = getattr(self, '_bundle_medians', {})
        frq = getattr(self, '_bundle_freq_map', {})
        cols= getattr(self, '_lgbm_cols', [])

        feat = {}
        feat['TransactionAmt'] = a
        feat['hour']           = h
        feat['dayofweek']      = dw
        feat['is_weekend']     = int(dw in [5, 6])
        feat['is_night']       = int(h < 6 or h >= 22)
        feat['hour_sin']       = math.sin(2*math.pi*h/24)
        feat['hour_cos']       = math.cos(2*math.pi*h/24)
        feat['log_amt']        = math.log1p(a)
        feat['is_round_amt']   = int(round(a) == a)
        feat['is_high_amt']    = int(a > 500)
        feat['is_very_high']   = int(a > 2000)
        feat['velocity_1h']    = v1
        feat['velocity_24h']   = v24
        feat['velocity_ratio'] = v1 / (v24 + 1.0)
        feat['country_risk']   = float(tx.get('country_risk', 0))
        feat['impossible_geo'] = float(tx.get('impossible_geo', 0))
        feat['distance_norm']  = float(tx.get('distance_km', 0)) / 2000.0
        feat['hour_norm']      = h / 23.0

        for col, fmap in frq.items():
            val = tx.get(col)
            feat[col + '_freq'] = fmap.get(str(val), 0) if val is not None else 0

        result = []
        for col in cols:
            result.append(float(feat.get(col, med.get(col, 0))))
        return result

    def _infer(self, features_or_tx, tx: dict = None) -> float:
        if tx is None:
            tx = features_or_tx
        """Inférence tri-modèle : LightGBM + HybridGAT + XGBoost."""
        tx = _enrich_runtime_risk_fields(tx)
        import numpy as _np, torch as _torch, xgboost as _xgb, pandas as _pd
        self._load_tri_models()
        self._reload_weights_if_needed()

        # ── 0. Scores pré-calculés par le générateur ────────────
        # TransactionGeneratorV2 calcule déjà fraud_prob/gnn_prob/xgb_prob
        _pre_fraud = tx.get('fraud_prob')
        _pre_gnn   = tx.get('gnn_prob')
        _pre_xgb   = tx.get('xgb_prob')
        _scores_precomputed = bool(tx.get('scores_precomputed', False))

        if _scores_precomputed and _pre_fraud is not None:
            # Utiliser seulement les scores explicitement pré-calculés
            lgbm_score   = float(tx.get('lgbm_prob', _pre_fraud))
            gnn_score    = float(tx.get('gnn_prob',  _pre_fraud))
            xgb_v8_score = float(tx.get('xgb_prob',  _pre_fraud))
            import numpy as _np2
            _gnn_w = float(tx.get('gnn_weight', 0.10))
            _lgbm_w = float(tx.get('lgbm_weight', 0.70))
            _xgb_w = float(tx.get('xgb_weight', 0.20))
            fraud_prob = float(_lgbm_w * lgbm_score + _gnn_w * gnn_score + _xgb_w * xgb_v8_score)
            self._last_lgbm_prob   = lgbm_score
            self._last_gnn_prob    = gnn_score
            self._last_xgb_prob    = xgb_v8_score
            self._last_fusion_mode = "pre_calculated"
            return float(_np2.clip(fraud_prob, 0.0, 1.0))

        # ── 1. LightGBM v8 ──────────────────────────────────────
        try:
            if getattr(self, '_meta_active', False):
                # LGBM v8 — 114 features IEEE (bundle v8_gnn)
                _lgbm_feats = self._build_114_features(tx)
                _lgbm_df    = _pd.DataFrame([_lgbm_feats], columns=self._lgbm_cols)
                # Utiliser lgbm_booster_fixed si disponible (noms corrects)
                if hasattr(self, '_lgbm_booster'):
                    lgbm_score = float(self._lgbm_booster.predict(_lgbm_df)[0])
                else:
                    lgbm_score = float(self._lgbm.predict(_lgbm_df)[0])
            else:
                # Fallback — 13 features comportementales
                lgbm_score = float(
                    self._lgbm.predict(
                        _pd.DataFrame([self._lgbm_feat(tx)], columns=self._lgbm_cols)
                    )[0])
        except Exception as e:
            lgbm_score = 0.5
            import logging; logging.getLogger("infer").warning(f"LGBM err: {e}")

        # ── 2. HybridGAT AML (gnn_aml.pt — 11 features) ────────
        gnn_score = 0.5
        gnn_emb   = _np.zeros(32, dtype=_np.float32)
        try:
            if self._gnn is None:
                raise RuntimeError("GNN checkpoint absent — score neutre utilisé")
            feat11 = self._gnn_feat14(tx)   # retourne maintenant 11 features
            x_node = _torch.tensor([feat11], dtype=_torch.float32)
            ei     = _torch.zeros((2, 0), dtype=_torch.long)
            # SlidingGraphProcessor — enrichit le graphe au fil des TX
            # Sprint 9 : l'échec de ce bloc n'est plus avalé silencieusement
            # (except: pass) — journalisé en warning, avec fallback explicite
            # sur le graphe à une seule transaction (x_node/ei déjà définis
            # ci-dessus), comportement inchangé pour le reste du pipeline.
            if hasattr(self, '_sgp') and self._sgp is not None:
                import logging as _logging_sgp  # nom local dédié — évite le
                # piège de portée Python : un `import logging` local existe
                # plus haut dans cette même fonction (bloc LGBM, conditionnel),
                # ce qui rend `logging` local à TOUTE la fonction _infer() et
                # lève UnboundLocalError ici si ce bloc LGBM ne s'est pas
                # exécuté. Constaté et corrigé pendant le Sprint 9 (voir
                # SPRINT_9_REPORT.md) — sans ce nom dédié, l'except ci-dessous
                # levait systématiquement, masquant le vrai succès/échec du
                # contexte GNN derrière un "GNN err" trompeur.
                try:
                    self._sgp.add_transaction(feat11, tx)
                    x_buf, ei_buf = self._sgp.get_graph_tensors()
                    tx["graph_size"]  = int(x_buf.shape[0])  if x_buf  is not None else 0
                    tx["graph_edges"] = int(ei_buf.shape[1]) if ei_buf is not None else 0
                    if ei_buf is not None and ei_buf.shape[1] > 0:
                        x_node = x_buf
                        ei = ei_buf
                    _logging_sgp.getLogger("infer").debug(
                        "GNN graph context successfully updated | buffer_size=%d",
                        tx.get("graph_size", 0),
                    )
                except Exception as e:
                    _logging_sgp.getLogger("infer").warning(
                        "GNN graph context failed (non bloquant, fallback single-tx) : %s", e
                    )
            with _torch.no_grad():
                out = self._gnn(x_node, ei)
                logits = out[0] if isinstance(out, tuple) else out
                if logits.ndim == 2 and logits.shape[1] == 2:
                    gnn_score = float(_torch.softmax(logits, dim=-1)[-1, 1])
                else:
                    gnn_score = float(_torch.sigmoid(logits[-1]))
                if isinstance(out, tuple) and len(out) > 1:
                    gnn_emb = out[1][-1].numpy()
        except Exception as e:
            import logging; logging.getLogger("infer").warning(f"GNN err: {e}")

        # ── 3. XGBoost AML v7 — neutralisé (feature mismatch 45D) ──────
        # Modèle entraîné sur 45 features : 32 gnn_emb + 13 feat_bancaires
        # (feat_total_paid, feat_n_tx, feat_log_paid, feat_is_reinvest, etc.)
        # Ces 13 features ne sont pas disponibles dans le contexte streaming.
        # AML couvert par AMLDetector (dépôts) + streaming_aml_graph (tous types).
        xgb_score = 0.5

        # ── 4. XGBoost v8 (114 features IEEE) ──────────────────
        xgb_v8_score = 0.5
        self._last_ml_feat_df = None
        try:
            if hasattr(self, '_xgb_v8') and hasattr(self, '_xgb_v8_cols'):
                import pandas as _pd2
                _xgb_feat = self._build_114_features(tx)
                _xgb_df   = _pd2.DataFrame([_xgb_feat],
                                           columns=self._xgb_v8_cols)
                xgb_v8_score = float(
                    self._xgb_v8.predict_proba(_xgb_df)[0][1]
                )
                # Sprint 7 — mémorise le vecteur EXACT utilisé pour scorer,
                # réutilisé (pas recalculé) par l'Explainability Layer.
                self._last_ml_feat_df = _xgb_df
        except Exception:
            xgb_v8_score = 0.5

        # ── 4b. Stocker gnn_emb dans tx pour AML ───────────────
        try:
            for _i, _v in enumerate(gnn_emb.tolist()):
                tx[f'gnn_emb_{_i}'] = float(_v)
        except Exception:
            pass

        # ── 5. Fusion : meta-learner 35D ou pondérée ────────────
        if getattr(self, '_meta_active', False):
            try:
                # Meta-learner LogReg 35D : [p_lgbm, p_xgb, p_gnn, emb(32)]
                meta_input = _np.array(
                    [lgbm_score, xgb_v8_score, gnn_score] + gnn_emb.tolist(),
                    dtype=_np.float32
                ).reshape(1, -1)
                meta_sc    = self._meta_scaler.transform(meta_input)
                fraud_prob = float(
                    self._meta_lr.predict_proba(meta_sc)[0][1]
                )
                _fusion_mode = "meta_lr_35D"
            except Exception as _me:
                import logging
                logging.getLogger("infer").warning(f"Meta-LR err: {_me}")
                fraud_prob   = (0.70*lgbm_score + 0.20*gnn_score + 0.10*xgb_v8_score)
                _fusion_mode = "weighted_fallback"
        else:
            # Fallback : fusion pondérée
            _lgbm_thr = getattr(self, '_thr_lgbm', 0.84)
            if lgbm_score >= _lgbm_thr:
                lgbm_cal = 0.75 + (lgbm_score - _lgbm_thr)/(1.0-_lgbm_thr+1e-9)*0.25
            else:
                lgbm_cal = lgbm_score/(_lgbm_thr+1e-9)*0.75
            # Use XGBoost v8 score in weighted fallback; xgb_score is AML v7 and may be neutralized.
            fraud_prob   = (self._w_lgbm*lgbm_cal +
                            self._w_gnn*gnn_score  +
                            self._w_xgb*xgb_v8_score)
            _fusion_mode = "weighted_v8"

        # Stocker les scores individuels pour le dashboard
        self._last_lgbm_prob   = float(lgbm_score)
        self._last_gnn_prob    = float(gnn_score)
        self._last_xgb_prob    = float(xgb_v8_score)
        self._last_fusion_prob = float(fraud_prob)
        self._last_fusion_mode = _fusion_mode

        return float(_np.clip(fraud_prob, 0.0, 1.0))


    # ── Sprint 20 : déduplication tx_id (idempotence) ──────────────────
    def _dedup_signature(self, tx: dict) -> tuple:
        """Signature FAIBLE historique (Sprint 20/21) — conservée
        UNIQUEMENT comme repli de compatibilité pour les enregistrements
        audit persistés AVANT le Sprint 22 (qui n'ont pas d'empreinte
        forte dans extra_json — voir _dedup_fingerprint ci-dessous et
        SPRINT_22_REPORT.md §16 pour la stratégie de compatibilité
        ascendante). N'est plus le mécanisme principal de détection de
        conflit pour les nouveaux enregistrements.
        """
        return (
            round(float(tx.get("amount", 0.0) or 0.0), 2),
            str(tx.get("currency", "TND") or "TND"),
            str(tx.get("country", "") or ""),
        )

    def _dedup_fingerprint(self, tx: dict) -> str:
        """Empreinte d'identité canonique (Sprint 22) — SHA256 d'une chaîne
        déterministe, à ordre fixe, des champs d'IDENTITÉ d'une
        transaction : account_from, account_to, amount, currency,
        country, payment_type. Deux transactions partageant le même
        tx_id mais une empreinte différente sont un CONFLIT.

        Champs délibérément EXCLUS (classés ENRICHMENT, pas IDENTITY —
        voir SPRINT_22_REPORT.md §13) : device, client_email, merchant.
        Preuve concrète que ces champs sont impropres à l'identité d'une
        transaction : _process() lui-même leur assigne une valeur
        ALÉATOIRE différente à chaque appel quand ils sont absents en
        amont (voir plus bas dans cette même méthode :
        `if not tx.get("merchant"): tx["merchant"] = random.choice(...)`)
        — deux soumissions de la MÊME transaction métier pourraient donc
        légitimement arriver avec des valeurs device/merchant différentes
        sans qu'il s'agisse d'un conflit réel. `timestamp` est également
        exclu (VOLATILE — une redélivrance a normalement un timestamp de
        traitement différent de l'original, sans changer la nature de la
        transaction).
        """
        parts = [
            str(tx.get("account_from", tx.get("account_id", tx.get("account_number", ""))) or ""),
            str(tx.get("account_to", "") or ""),
            f"{round(float(tx.get('amount', 0.0) or 0.0), 2):.2f}",
            str(tx.get("currency", "TND") or "TND"),
            str(tx.get("country", "") or ""),
            str(tx.get("payment_type", tx.get("tx_type", "")) or ""),
        ]
        canonical = "|".join(parts)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _get_dedup_cache(self) -> "_TxDedupCache":
        cache = getattr(self, "_tx_dedup_cache", None)
        if cache is None:
            cache = _TxDedupCache(maxsize=2000)
            self._tx_dedup_cache = cache
        return cache

    def _check_duplicate(self, tx_id: str, tx: dict) -> str:
        """Retourne "NEW" / "DUPLICATE" / "CONFLICT" pour ce tx_id.

        Sprint 22 : comparaison FORTE par empreinte canonique
        (_dedup_fingerprint — account_from/account_to/amount/currency/
        country/payment_type) quand une empreinte est disponible. Le
        cache mémoire (peuplé uniquement par CE process depuis le
        Sprint 22) ne contient jamais que des empreintes fortes. La
        persistance (audit_store) peut contenir soit une empreinte forte
        (enregistrement Sprint 22+), soit aucune (enregistrement
        Sprint 20/21 hérité) — dans ce dernier cas, repli explicite sur
        la signature faible historique (_dedup_signature), pour ne
        JAMAIS rejeter incorrectement un enregistrement existant comme
        illisible (voir SPRINT_22_REPORT.md §16, aucune migration
        destructive).

        Toute erreur (store cassé, mock de test non configuré renvoyant
        un objet qui n'est pas un dict, etc.) est traitée comme
        "impossible à déterminer" → NEW : fail-open, cohérent avec le
        reste du pipeline (voir SPRINT_20_REPORT.md §27).
        """
        fp = self._dedup_fingerprint(tx)

        cached = self._get_dedup_cache().get(tx_id)
        if cached is not None:
            return "DUPLICATE" if cached == fp else "CONFLICT"

        try:
            from src.production.audit_store import get_audit_store
            existing = get_audit_store().get_by_tx_id(tx_id)
        except Exception:
            # Sprint 22 — comportement fail-open INCHANGÉ (toujours NEW),
            # mais désormais visible via un compteur dédié plutôt que
            # totalement indiscernable d'une transaction réellement
            # nouvelle (voir SPRINT_21_REPORT.md §27, gap explicitement
            # laissé ouvert au Sprint 21).
            try:
                from src.production.counters import record_dedup_lookup_failure
                record_dedup_lookup_failure()
            except Exception:
                pass
            return "NEW"

        if not isinstance(existing, dict) or not existing:
            return "NEW"

        existing_fp = None
        try:
            raw_extra = existing.get("extra_json")
            if raw_extra:
                extra_data = json.loads(raw_extra) if isinstance(raw_extra, str) else raw_extra
                if isinstance(extra_data, dict):
                    existing_fp = extra_data.get("_dedup_fingerprint")
        except Exception:
            existing_fp = None

        if existing_fp:
            # Enregistrement Sprint 22+ : comparaison forte.
            self._get_dedup_cache().put(tx_id, existing_fp)
            return "DUPLICATE" if existing_fp == fp else "CONFLICT"

        # Enregistrement hérité (Sprint 20/21, sans empreinte) : repli
        # explicite sur la signature faible historique — comportement
        # IDENTIQUE à avant le Sprint 22 pour ces lignes-là uniquement.
        sig = self._dedup_signature(tx)
        existing_sig = (
            round(float(existing.get("amount", 0.0) or 0.0), 2),
            str(existing.get("currency", "TND") or "TND"),
            str(existing.get("country", "") or ""),
        )
        return "DUPLICATE" if existing_sig == sig else "CONFLICT"

    def _process(self, tx: dict):
        t0       = time.perf_counter()

        # ── Sprint 20 : porte de déduplication — DOIT s'exécuter avant
        # toute mutation d'état métier. La toute première mutation du
        # pipeline est SlidingGraphProcessor.add_transaction(), appelée
        # depuis self._infer() juste en dessous (voir SPRINT_20_REPORT.md
        # §5/§9 pour la preuve de l'ordre exact des effets de bord).
        _tx_id = str(tx.get("tx_id", tx.get("transaction_id", "")) or "")
        if _tx_id:
            _dedup_status = self._check_duplicate(_tx_id, tx)
            if _dedup_status == "DUPLICATE":
                logger.info(
                    "[DEDUP] tx_id=%s déjà traité — redélivrance ignorée "
                    "(aucune mutation d'état métier)", _tx_id,
                )
                try:
                    from src.production.counters import record_dedup
                    record_dedup("DUPLICATE")
                except Exception:
                    pass
                return {"tx_id": _tx_id, "dedup_status": "DUPLICATE", "skipped": True}
            if _dedup_status == "CONFLICT":
                logger.error(
                    "[DEDUP] tx_id=%s : CONFLIT détecté — même tx_id que la "
                    "transaction déjà traitée, mais identité différente "
                    "(account_from/account_to/amount/currency/country/"
                    "payment_type — empreinte canonique Sprint 22, ou "
                    "repli amount/currency/country pour un enregistrement "
                    "hérité). Transaction originale préservée, celle-ci "
                    "n'est PAS retraitée.", _tx_id,
                )
                try:
                    from src.production.counters import record_dedup
                    record_dedup("CONFLICT")
                except Exception:
                    pass
                try:
                    self.producer.send("fraud.dead_letter", _tx_id, {
                        "original_tx": {k: v for k, v in tx.items() if k != "features"},
                        "error": "DEDUP_CONFLICT: tx_id already processed with a different payload",
                        "timestamp": time.time(),
                    })
                except Exception as _dle:
                    logger.warning("[DEDUP] Dead letter publish (conflict) erreur: %s", _dle)
                return {"tx_id": _tx_id, "dedup_status": "CONFLICT", "skipped": True}

        features = tx.get("features", [0.0] * 100)

        # ── Inférence avec features réelles ──────────────────
        _t1 = time.perf_counter()
        fusion_prob = self._infer(features, tx)
        fraud_prob = fusion_prob
        fraud_prob_final = fusion_prob

        # ── Fusion adaptative dynamique ─────────────────
        lgbm_dyn = float(getattr(self, '_last_lgbm_prob', 0.0) or 0.0)
        gnn_dyn  = float(getattr(self, '_last_gnn_prob',  0.0) or 0.0)
        xgb_dyn  = float(getattr(self, '_last_xgb_prob',  0.0) or 0.0)

        if (
            (tx.get("is_deposit") and (tx.get("velocity_alert") or tx.get("impossible_geo")))
            or
            (tx.get("velocity_alert") and tx.get("impossible_geo"))
            or
            (float(tx.get("amount", 0) or 0) >= 10000 and (tx.get("velocity_alert") or tx.get("impossible_geo")))
        ):
            adapt_mode = "HYBRID_COMPLEX"
            dynamic_prob = (
                0.15 * lgbm_dyn +
                0.60 * gnn_dyn +
                0.25 * xgb_dyn
            )
            fraud_prob_final = max(fraud_prob_final, dynamic_prob)

        elif tx.get("is_deposit"):
            adapt_mode = "DEPOSIT_AML"
            dynamic_prob = (
                0.25 * lgbm_dyn +
                0.10 * gnn_dyn +
                0.65 * xgb_dyn
            )
            fraud_prob_final = max(fraud_prob_final, dynamic_prob)

        elif tx.get("velocity_alert") or tx.get("impossible_geo"):
            adapt_mode = "NETWORK_FRAUD"
            dynamic_prob = (
                0.20 * lgbm_dyn +
                0.65 * gnn_dyn +
                0.15 * xgb_dyn
            )
            fraud_prob_final = max(fraud_prob_final, dynamic_prob)

        elif fraud_prob_final < 0.30:
            adapt_mode = "LOW_RISK"
            dynamic_prob = fusion_prob

        else:
            adapt_mode = "PAYMENT_BEHAVIORAL"
            dynamic_prob = (
                0.65 * lgbm_dyn +
                0.20 * gnn_dyn +
                0.15 * xgb_dyn
            )
            fraud_prob_final = max(fraud_prob_final, dynamic_prob)
        _t_infer = (time.perf_counter() - _t1) * 1000

        # ── Ajustement signaux critiques ──────────────────────
        if tx.get("impossible_geo"):
            pass  # bonus geo supprimé — déjà capturé par LightGBM feature impossible_geo
            self.stats["geo_impossible_caught"] += 1
        if tx.get("velocity_alert"):
            pass  # bonus velocity supprimé — déjà capturé par LightGBM feature velocity_1h
            self.stats["velocity_caught"] += 1

        # Systeme 3 niveaux bancaire (seuils adaptés scores pré-calculés)
        if fraud_prob_final < 0.25:
            risk_level = "LEGITIME"
            is_fraud   = False
        elif fraud_prob_final < 0.50:
            risk_level = "ZONE_GRISE"
            is_fraud   = False  # verification supplementaire
        else:
            risk_level = "FRAUDE"
            is_fraud   = True
        tx_type  = "DEPOSIT" if tx.get("is_deposit") else "PAYMENT"

        # Graph AML live (toutes transactions)
        try:
            tx = _enrich_runtime_risk_fields(tx)
            from src.production.streaming_aml_graph import get_streaming_aml_graph
            aml_graph = get_streaming_aml_graph()
            aml_graph_result = aml_graph.score(tx)
            tx["aml_graph_score"] = aml_graph_result.get("aml_graph_score", 0.0)
            tx["aml_graph_reasons"] = aml_graph_result.get("aml_graph_reasons", [])
            tx["aml_graph_triplet_hits"] = aml_graph_result.get("triplet_hits", 0)
            tx["aml_graph_device_shared"] = aml_graph_result.get("device_shared_accounts", 0)
            tx["aml_graph_email_shared"] = aml_graph_result.get("email_shared_accounts", 0)
            tx["aml_graph_distinct_dests"] = aml_graph_result.get("distinct_dests", 0)
            tx["aml_graph_source_fanout"] = aml_graph_result.get("aml_graph_source_fanout", 0)
            tx["aml_graph_laundering_source"] = aml_graph_result.get("laundering_source_account", "")
            tx["aml_graph_affected_accounts"] = aml_graph_result.get("affected_accounts", [])
            tx["aml_graph_hub_sources"] = aml_graph_result.get("hub_sources", 0)
            tx["aml_graph_target"] = aml_graph_result.get("hub_target_account", "")
            tx["aml_graph_sources"] = aml_graph_result.get("affected_sources", [])
            tx["cycle_detected"]   = aml_graph_result.get("cycle_detected", False)
            tx["cycle_path"]       = aml_graph_result.get("cycle_path", "")

            graph_boost = min(0.20, float(tx["aml_graph_score"]) * 0.35)
            fraud_prob_final = min(1.0, max(fraud_prob_final, fraud_prob_final + graph_boost))

            # Sprint 11 : le boost direct et immédiat (+0.25) précédemment
            # appliqué ici en plus de la contribution déjà pondérée du cycle
            # dans aml_graph_score (streaming_aml_graph.py score(), terme
            # `+0.35 if cycle_detected`) constituait un double comptage
            # prouvé du même signal (voir SPRINT_10_REPORT.md §11 point 2,
            # décomposition numérique dans SPRINT_11_REPORT.md §5). Retiré :
            # le cycle influence désormais fraud_prob_final par un seul
            # chemin pondéré (via aml_graph_score → graph_boost, comme tous
            # les autres signaux de graphe — fan-out, hub, triplets), au
            # lieu de deux. Le label reste posé pour l'explicabilité/l'audit
            # (n'affecte pas le score).
            if tx.get("cycle_detected"):
                tx["network_pattern"] = "CYCLE"
        except Exception as e:
            # Sprint 19 : le repli (score neutre 0.0, raison consignée dans
            # l'audit) existait déjà, mais n'était visible que via une
            # requête sur l'audit store — ajout d'un log opérationnel pour
            # permettre la détection d'un pattern de pannes en temps réel.
            logger.warning(
                "[AML_GRAPH] Calcul aml_graph_score échoué (tx_id=%s) : %s",
                tx.get("transaction_id", tx.get("tx_id", "?")), e,
            )
            tx["aml_graph_score"] = 0.0
            tx["aml_graph_reasons"] = [f"graph_error: {e}"]

        aml_details_for_decision = None

        # Règles AML/BCT — exécutées pour toutes les transactions (dépôts et paiements/virements).
        # (Sprint 1 fix : ce bloc était auparavant restreint à `if tx.get("is_deposit"):`,
        #  ce qui empêchait AMLDetector.predict() de s'exécuter pour les paiements.
        #  Le câblage seul a changé — logique, seuils et scores internes inchangés.)
        try:
            from src.production.aml_detector import get_aml_detector
            aml = get_aml_detector()
            aml_result = aml.predict(tx)
            aml_details_for_decision = aml_result
            aml_score  = aml_result['score']
            if aml_result['is_laundering']:
                fraud_prob_final = max(fraud_prob_final, aml_score)
                is_fraud   = True
                tx['aml_reasons']      = aml_result['reasons']
                tx['aml_score']        = aml_score
                tx['aml_fan_out']      = aml_result['fan_out']
                tx['aml_tx_count']     = aml_result['tx_count']
                tx['network_score']    = aml_result.get('network_score', 0.0)
                tx['network_view']     = aml_result.get('network_view', [])
                tx['expert_boost']     = aml_result.get('expert_boost', 0.0)
                tx['aml_total_score']  = aml_result.get('aml_total_score', aml_score)
            elif tx.get("amount", 0) > 8000:
                # ✅ Zone grise BCT art.34 — suspect mais pas fraude directe
                tx["aml_flag"] = True
                if tx.get("amount", 0) > 30000:
                    fraud_prob_final = max(fraud_prob_final, 0.76)  # > seuil → fraude
                    is_fraud = True
                else:
                    fraud_prob_final = max(fraud_prob_final, 0.60)  # zone grise 8k-30k
        except Exception as _aml_err:
            # Sprint 19 : AMLDetector.predict() peut échouer pour de nombreuses
            # raisons (modèle/scaler/encoder corrompu, bug interne...) — le
            # comportement de repli (règles montant seules) est intentionnel
            # (DEGRADED MODE, pas d'échec de la transaction), mais était
            # auparavant totalement silencieux : une panne complète du
            # sous-système AML pouvait passer inaperçue indéfiniment.
            logger.error(
                "[AML] AMLDetector.predict() a échoué — repli sur règles montant "
                "seules (tx_id=%s) : %s",
                tx.get("transaction_id", tx.get("tx_id", "?")), _aml_err,
            )
            # Fallback règles basiques si AML detector indisponible
            if tx.get("amount", 0) > 8000:
                # ✅ Zone grise BCT art.34 — suspect mais pas fraude directe
                tx["aml_flag"] = True
                if tx.get("amount", 0) > 30000:
                    fraud_prob_final = max(fraud_prob_final, 0.76)  # > seuil → fraude
                    is_fraud = True
                else:
                    fraud_prob_final = max(fraud_prob_final, 0.60)  # zone grise 8k-30k
        # Décision métier centralisée via decision_engine
        try:
            from src.production.streaming_aml_graph import get_streaming_aml_graph
            get_streaming_aml_graph().update(tx)
        except Exception as _sag_err:
            # Sprint 19 : DEGRADED MODE volontaire — cette transaction ne
            # doit pas échouer si la mise à jour de l'état du graphe échoue
            # (le score de CETTE transaction a déjà été calculé plus haut,
            # à partir de l'état AVANT mise à jour). Mais un échec silencieux
            # signifiait que la contribution de cette transaction au graphe
            # (fan-out/fan-in/cycle) était perdue sans aucune trace pour les
            # transactions FUTURES qui s'appuient sur cet état.
            logger.warning(
                "[AML_GRAPH] StreamingAMLGraph.update() a échoué — état du "
                "graphe non mis à jour pour cette transaction (tx_id=%s) : %s",
                tx.get("transaction_id", tx.get("tx_id", "?")), _sag_err,
            )

        aml_score = float(tx.get("aml_score", 0.0) or 0.0)

        # Boost conditionnel intelligent (pro banque)
        location_val = str(tx.get("location", "") or "").strip().lower()
        impossible_geo_flag = bool(tx.get("impossible_geo", False))
        velocity_alert_flag = bool(tx.get("velocity_alert", False))

        conditional_boost = 0.0
        amount_val = float(tx.get("amount", 0) or 0)
        is_deposit_flag = bool(tx.get("is_deposit", False))

        if (
            (not is_deposit_flag)
            and amount_val >= 15000
            and impossible_geo_flag
            and velocity_alert_flag
            and location_val == "highriskcountry"
        ):
            conditional_boost = 0.25
        elif impossible_geo_flag and velocity_alert_flag and location_val == "highriskcountry":
            conditional_boost = 0.15
        elif impossible_geo_flag and velocity_alert_flag:
            conditional_boost = 0.08

        aml_score = min(1.0, aml_score + conditional_boost)
        tx["aml_score"] = aml_score
        tx["conditional_boost"] = conditional_boost

        # 🔥 RÈGLE RÉSEAU FORTE — fraude paiement répétitive
        merchant_norm = str(tx.get("merchant", "") or "").strip().lower()
        aml_graph_score_now = float(tx.get("aml_graph_score", 0.0) or 0.0)
        aml_graph_triplet_hits_now = int(tx.get("aml_graph_triplet_hits", 0) or 0)

        if (
            (not is_deposit_flag)
            and aml_graph_score_now >= 0.75
            and aml_graph_triplet_hits_now >= 2
        ):
            fraud_prob_final = max(fraud_prob_final, 0.76)
            tx["graph_hard_rule_triggered"] = True
        else:
            tx["graph_hard_rule_triggered"] = False

        # 🔥 EXPERT PAYMENT BOOST — merchants paiement très suspects
        if (
            (not is_deposit_flag)
            and merchant_norm in {"crypto exchange", "offshore transfer", "casino online"}
        ):
            current_expert = float(tx.get("expert_boost", 0.0) or 0.0)
            tx["expert_boost"] = max(current_expert, 0.20)
            fraud_prob_final = max(fraud_prob_final, 0.60)
            tx["expert_payment_rule_triggered"] = True
        else:
            tx["expert_payment_rule_triggered"] = False

        # 🔥 RÈGLE PLANCHER — paiement extrême très risqué
        if (
            (not is_deposit_flag)
            and amount_val >= 15000
            and impossible_geo_flag
            and velocity_alert_flag
            and location_val == "highriskcountry"
        ):
            fraud_prob_final = max(fraud_prob_final, 0.46)
            tx["extreme_rule_triggered"] = True
        else:
            tx["extreme_rule_triggered"] = False

        # 🔥 UNIFIED GRAPH FUSION (paiement + AML)
        aml_graph_score = float(tx.get("aml_graph_score", 0.0) or 0.0)
        network_score   = float(tx.get("network_score", 0.0) or 0.0)
        expert_boost    = float(tx.get("expert_boost", 0.0) or 0.0)
        aml_total_score = float(tx.get("aml_total_score", tx.get("aml_score", 0.0)) or 0.0)

        aml_signal = min(1.0, aml_total_score)

        # 🔥 HUB LIVE + HISTORIQUE CONFIRMÉ → NETWORK CRIME BOOST
        hub_sources = int(tx.get("aml_graph_hub_sources", 0) or 0)
        graph_edges = int(tx.get("graph_edges", 0) or 0)

        account_to = str(tx.get("account_to", "") or "")
        account_from = str(tx.get("account_from", "") or "")

        known_target = False
        known_source = False
        try:
            import json as _json_fn, os as _os_fn
            _nf = "outputs/fraud_network.json"
            if _os_fn.path.exists(_nf):
                _mtime = _os_fn.path.getmtime(_nf)
                if self._fraud_nodes is None or _mtime != self._fraud_net_mtime:
                    with open(_nf, "r", encoding="utf-8") as _fh:
                        _net = _json_fn.load(_fh)
                    # nodes est un dict {account_id: {...}} — on extrait les clés en set
                    self._fraud_nodes    = set(_net.get("nodes", {}).keys())
                    self._fraud_net_mtime = _mtime
            if self._fraud_nodes:
                known_target = bool(account_to   and account_to   in self._fraud_nodes)
                known_source = bool(account_from and account_from in self._fraud_nodes)
        except Exception as _fn_err:
            # Sprint 19 : repli sûr conservé (pas de faux positif inventé),
            # mais désormais journalisé — un échec silencieux ici pouvait
            # faire manquer la règle "cible/source de fraude connue"
            # (boost 0.90/0.85) sans aucune trace.
            logger.warning(
                "[FRAUD_NETWORK] Lecture du fichier fraud_network échouée — "
                "règle known_target/known_source non appliquée pour cette "
                "transaction : %s", _fn_err,
            )
            known_target = False
            known_source = False

        tx["known_fraud_target"] = known_target
        tx["known_fraud_source"] = known_source

        network_crime_score = 0.0

        # 💜 BLANCHIMENT LIVE
        fanout = int(tx.get("aml_graph_source_fanout", 0) or 0)

        if fanout >= 3:
            network_crime_score += 0.35
            tx["laundering_source_detected"] = True
        else:
            tx["laundering_source_detected"] = False


        if hub_sources >= 3:
            network_crime_score += 0.30

        if graph_edges >= 10:
            network_crime_score += 0.20

        if aml_graph_score >= 0.5:
            network_crime_score += 0.20

        if known_target:
            network_crime_score += 0.40

        if known_source:
            network_crime_score += 0.35

        network_crime_score = min(1.0, network_crime_score)

        tx["network_crime_score"] = round(network_crime_score, 4)

        # 🔥 HARD RULE → réseau criminel live
        if hub_sources >= 3 and graph_edges >= 6:
            fraud_prob_final = max(fraud_prob_final, 0.78)
            tx["network_hard_rule_triggered"] = True
        else:
            tx["network_hard_rule_triggered"] = False

        # 🔴 HISTORIQUE CONFIRMÉ → BLOCAGE PRIORITAIRE
        if known_target:
            fraud_prob_final = max(fraud_prob_final, 0.90)
            tx["historical_target_rule"] = True
        else:
            tx["historical_target_rule"] = False

        if known_source:
            fraud_prob_final = max(fraud_prob_final, 0.85)
            tx["historical_source_rule"] = True
        else:
            tx["historical_source_rule"] = False


        unified_graph_score = min(
            1.0,
            0.30 * aml_graph_score +
            0.20 * network_score +
            0.15 * expert_boost +
            0.15 * aml_signal +
            0.20 * network_crime_score
        )

        unified_risk_score = min(
            1.0,
            0.55 * float(fraud_prob_final) +
            0.45 * unified_graph_score
        )

        tx["unified_graph_score"] = round(unified_graph_score, 4)
        tx["unified_risk_score"]  = round(unified_risk_score, 4)

        # 🔥 injecter dans décision
        fraud_prob_final = unified_risk_score

        # 🔒 RE-APPLY hard rules AFTER unified_risk_score so they are never overwritten
        _decision_locked = False
        _hard_rule_reason = ""
        if known_target:
            fraud_prob_final = max(fraud_prob_final, 0.90)
            _decision_locked = True
            _hard_rule_reason = "Known mule/fraud account (target)"
        elif known_source:
            fraud_prob_final = max(fraud_prob_final, 0.85)
            _decision_locked = True
            _hard_rule_reason = "Known fraud source account"

        tx_for_decision = dict(tx)
        tx_for_decision["tx_type"] = "deposit" if tx.get("is_deposit") else "payment"

        decision_result = process_decision(
            tx=tx_for_decision,
            fusion_score=float(fraud_prob_final),
            aml_score=aml_score,
            config=self.config,
            aml_details=aml_details_for_decision,
        )

        fraud_prob_final = float(decision_result["final_score"])
        decision_label   = decision_result["decision"]
        action_label     = decision_result["action"]
        review_required  = bool(decision_result["review_required"])

        # 🔒 If locked by hard rule, override process_decision — decision is final
        if _decision_locked:
            fraud_prob_final = max(fraud_prob_final, 0.90 if known_target else 0.85)
            decision_label   = "FRAUD"
            action_label     = "BLOCK"
            review_required  = True
            decision_result["final_score"]     = round(fraud_prob_final, 4)
            decision_result["decision"]        = "FRAUD"
            decision_result["action"]          = "BLOCK"
            decision_result["review_required"] = True

        if decision_label == "LEGIT":
            risk_level = "LEGITIME"
            is_fraud   = False
        elif decision_label == "SUSPECT":
            risk_level = "ZONE_GRISE"
            is_fraud   = False
        else:
            risk_level = "FRAUDE"
            is_fraud   = True

        tx.update(decision_result)

        # ── Explainability Layer (Sprint 7) — read-only, après décision ────
        # Combine SHAP (si disponible), raisons de règles AML/BCT/réseau déjà
        # calculées, et contexte de décision déjà calculé. N'appelle aucune
        # fonction de scoring : reçoit fraud_prob_final/decision_label/
        # action_label déjà figés ci-dessus, ne les modifie jamais. Un échec
        # ici est journalisé et n'empêche ni la décision ni sa persistance
        # (voir src/production/explainability.py).
        explanation = None
        try:
            from src.production.explainability import build_explanation
            explanation = build_explanation(
                tx=tx,
                decision_result=decision_result,
                ml_scores={
                    "xgb":  round(float(tx.get("xgb_prob",  getattr(self, '_last_xgb_prob',  0.0)) or 0.0), 4),
                    "lgbm": round(float(tx.get("lgbm_prob", getattr(self, '_last_lgbm_prob', 0.0)) or 0.0), 4),
                    "gnn":  round(float(tx.get("gnn_prob",  getattr(self, '_last_gnn_prob',  0.0)) or 0.0), 4),
                },
                aml_details=aml_details_for_decision,
                shap_explainer=getattr(self, '_shap_explainer', None),
                ml_feature_df=getattr(self, '_last_ml_feat_df', None),
            )
        except Exception as _expl_err:
            logger.warning("[EXPLAINABILITY] build_explanation() failed (non bloquant): %s", _expl_err)
            explanation = None

        # ── Audit store (Sprint 4 — traçabilité des décisions) ────────────
        # Persiste la décision pour relecture ultérieure via
        # GET /transactions/{tx_id} (src/api/transaction_api.py). N'affecte
        # jamais la décision elle-même : toute erreur de persistance est
        # journalisée et ignorée, exactement comme les autres effets de bord
        # non critiques de ce pipeline (graphe AML, fraud_network, etc.).
        try:
            from src.production.audit_store import get_audit_store
            # Sprint 22 : l'empreinte d'identité canonique est persistée
            # dans extra_json (colonne déjà existante, TEXT libre — aucune
            # migration de schéma) pour permettre une comparaison FORTE
            # lors d'une future détection de doublon/conflit sur cette
            # transaction (voir _dedup_fingerprint()/_check_duplicate()).
            _extra_payload = {"_dedup_fingerprint": self._dedup_fingerprint(tx)}
            if explanation is not None:
                _extra_payload["explanation"] = explanation
            get_audit_store().record(
                tx_id=str(tx.get("tx_id", tx.get("transaction_id", "?"))),
                amount=float(tx.get("amount", 0.0) or 0.0),
                currency=str(tx.get("currency", "TND")),
                country=str(tx.get("country", "")),
                fraud_prob=float(fraud_prob_final),
                decision=decision_label,
                action=action_label,
                gnn_prob=round(float(tx.get("gnn_prob", getattr(self, '_last_gnn_prob', 0.0)) or 0.0), 4),
                xgb_prob=round(float(tx.get("xgb_prob", getattr(self, '_last_xgb_prob', 0.0)) or 0.0), 4),
                lgbm_prob=round(float(tx.get("lgbm_prob", getattr(self, '_last_lgbm_prob', 0.0)) or 0.0), 4),
                extra=_extra_payload,
            )
            # Sprint 20 : marque cette transaction comme traitée avec succès
            # dans le cache de déduplication — UNIQUEMENT après persistance
            # réussie, pour ne jamais marquer "vue" une transaction dont le
            # traitement a échoué avant ce point (voir SPRINT_20_REPORT.md
            # §26 — une transaction en échec doit rester retraitable).
            # Sprint 22 : le cache stocke désormais l'empreinte forte, plus
            # jamais la signature faible historique.
            if _tx_id:
                self._get_dedup_cache().put(_tx_id, self._dedup_fingerprint(tx))
        except Exception as _audit_err:
            logger.warning("[AUDIT_STORE] record() failed (non bloquant): %s", _audit_err)

        if decision_label == "LEGIT":
            self.stats["legit"] += 1
        elif decision_label == "SUSPECT":
            self.stats["suspect"] += 1
        else:
            self.stats["fraud"] += 1

        # Enrichir les champs manquants pour l'affichage interface
        MERCHANTS = ['Carrefour Tunis','Monoprix','BIAT ATM','STB Paiement','Amazon','Jumia TN','Total Energie','Orange TN','Telecom Tunisie','Attijari Bank']
        DEVICES   = ['iPhone 14','Samsung S23','Huawei P50','PC Windows','MacBook','iPad Pro','Tablette Android']
        LOCATIONS = ['Tunis Centre','La Marsa','Sfax','Sousse','Monastir','Ariana','Ben Arous','Nabeul','Bizerte','Gabès']
        PRENOMS   = ['Mohamed','Ahmed','Karim','Sami','Youssef','Nour','Rania','Dorra','Fatma','Leila']
        NOMS      = ['Ben Ali','Trabelsi','Bouzid','Gharbi','Hamdi','Mansouri','Jelassi','Karray','Meddeb','Sghaier']
        if not tx.get("merchant"):  tx["merchant"]     = random.choice(MERCHANTS)
        if not tx.get("device"):    tx["device"]       = random.choice(DEVICES)
        if not tx.get("location") or tx.get("location") == "IEEE-CIS-REAL":
            tx["location"] = random.choice(LOCATIONS)
        if not tx.get("client_name") or tx.get("client_name","").startswith("Client_"):
            tx["client_name"] = random.choice(PRENOMS) + " " + random.choice(NOMS)

        self.stats["total_processed"] += 1
        if tx_type == "DEPOSIT": self.stats["deposits_detected"] += 1
        else:                    self.stats["payments_detected"] += 1

        # Periodic AML graph snapshot every 100 TX (guards against SIGKILL loss)
        if self.stats["total_processed"] % 100 == 0:
            _save_aml_graph_on_exit()

        # Forcer is_deposit et tx_type APRES bloc AML
        _final_is_deposit = tx.get("is_deposit", False)
        _final_tx_type    = "DEPOSIT" if _final_is_deposit else "PAYMENT"
        # ── SHAP explainability ──────────────────────────────
        shap_reasons = []
        try:
            _ef = getattr(self, "emb_fusion", None)
            if _ef is None:
                import sys as _sys2
                _main2 = _sys2.modules.get("__main__")
                _ef = getattr(_main2, "emb_fusion", None)
            pass  # SHAP debug supprimé
            if _ef is not None:
                import math as _math
                feat14 = [
                    float(tx.get("amount", 0)) / 25000.0,           # 0  amount_norm
                    float(tx.get("velocity_1h", 0)) / 15.0,         # 1  velocity_1h
                    float(tx.get("velocity_24h", 0)) / 40.0,        # 2  velocity_24h
                    float(tx.get("country_risk", 0)),                # 3  country_risk
                    float(tx.get("impossible_geo", False)),          # 4  impossible_geo
                    float(int(tx.get("hour", 12)) < 6 or int(tx.get("hour", 12)) >= 22),  # 5  night_flag
                    float(tx.get("distance_km", 0)) / 2000.0,       # 6  distance_norm
                    float(tx.get("hour", 12)) / 23.0,               # 7  hour_norm
                    float(tx.get("is_weekend", False)),              # 8  is_weekend
                    float(_math.log1p(tx.get("amount", 0))) / 9.21, # 9  log_amount
                    float(round(tx.get("amount", 0)) == tx.get("amount", 0)),  # 10 round_amount
                    float(tx.get("amount", 0) > 1000),              # 11 is_high_amount
                    float(tx.get("velocity_1h", 0)) / max(float(tx.get("velocity_24h", 1)), 1),  # 12 velocity_ratio
                    float(tx.get("aml_score", 0)),                   # 13 aml_score  ← 14ème feature
                ]
                expl = _ef.explain(feat14)
                decision = expl.get("decision", "")
                top = expl.get("top_features", [])
                if decision:
                    shap_reasons.append(f"🧠 SHAP: {decision}")
                for f in top[:6]:
                    if abs(f["shap_value"]) > 0.005:
                        direction = f.get("direction", "FRAUD" if f["shap_value"] > 0 else "LEGIT")
                        shap_reasons.append(
                            f"{f['feature']} ({f['shap_value']:+.3f} → {direction})"
                        )
        except Exception as _shap_err:
            shap_reasons = ["[heuristic explanation] Score basé sur règles métier: montant, vélocité, géographie, risque pays"]

        fraud_prob = fraud_prob_final

        logger.info(
            f"[TX] id={tx.get('tx_id', tx.get('transaction_id', 'N/A'))} | "
            f"fusion={float(fusion_prob):.4f} | "
            f"dynamic={float(locals().get('dynamic_prob', fusion_prob)):.4f} | "
            f"final={float(fraud_prob_final):.4f} | "
            f"aml_adj={float(fraud_prob_final) - float(fusion_prob):.4f} | "
            f"risk={locals().get('risk_level', 'LEGITIME')} | adapt={locals().get('adapt_mode','N/A')}"
        )

        result = {
            **{k: v for k, v in tx.items() if k != "features"},
            "fraud_probability":  round(fraud_prob, 4),
            "fraud_prob":         round(fraud_prob, 4),
            "fraud_prob_final":   round(fraud_prob_final, 4),
            "final_score":        round(float(fraud_prob_final), 4),
            "decision":           decision_label,
            "action":             action_label,
            "review_required":    review_required,
            "_decision_locked":   _decision_locked,
            "hard_rule_triggered": _decision_locked,
            "hard_rule_reason":   _hard_rule_reason,
            "shap_reasons":       shap_reasons,
            "is_fraud_predicted": is_fraud,
            "is_deposit":         _final_is_deposit,
            "risk_level":         locals().get("risk_level", "LEGITIME"),
            "tx_type":            _final_tx_type,
            "adapt_mode":         adapt_mode,
            "status":             (
                "BLOCKED" if tx.get("decision") == "FRAUD"
                else "PENDING_REVIEW" if tx.get("decision") == "SUSPECT"
                else "OK"
            ),
            "threshold_used":     self.threshold,
            "processed_at":       datetime.now().isoformat(),
            "aml_score":          tx.get("aml_score", 0.0),
            "aml_reasons":        tx.get("aml_reasons", []),
            "aml_fan_out":        tx.get("aml_fan_out", 0),
            "network_score":      tx.get("network_score", 0.0),
            "network_view":       tx.get("network_view", []),
            "expert_boost":       tx.get("expert_boost", 0.0),
            "aml_total_score":    tx.get("aml_total_score", tx.get("aml_score", 0.0)),
            "aml_tx_count":       tx.get("aml_tx_count", 0),
            "aml_graph_score":    tx.get("aml_graph_score", 0.0),
            "aml_graph_reasons":  tx.get("aml_graph_reasons", []),
            "aml_graph_triplet_hits": tx.get("aml_graph_triplet_hits", 0),
            "aml_graph_device_shared": tx.get("aml_graph_device_shared", 0),
            "aml_graph_email_shared": tx.get("aml_graph_email_shared", 0),
            "account_from": tx.get("account_from", ""),
            "account_to": tx.get("account_to", ""),
            "aml_graph_distinct_dests": tx.get("aml_graph_distinct_dests", 0),
            "aml_graph_source_fanout": tx.get("aml_graph_source_fanout", 0),
            "aml_graph_laundering_source": tx.get("aml_graph_laundering_source", ""),
            "aml_graph_affected_accounts": tx.get("aml_graph_affected_accounts", []),
            "aml_graph_hub_sources": tx.get("aml_graph_hub_sources", 0),
            "aml_graph_target": tx.get("aml_graph_target", ""),
            "aml_graph_sources": tx.get("aml_graph_sources", []),
            "unified_graph_score": tx.get("unified_graph_score", 0.0),
            "unified_risk_score": tx.get("unified_risk_score", 0.0),
            "graph_hard_rule_triggered": tx.get("graph_hard_rule_triggered", False),
            "network_hard_rule_triggered": tx.get("network_hard_rule_triggered", False),
            "known_fraud_target": tx.get("known_fraud_target", False),
            "known_fraud_source": tx.get("known_fraud_source", False),
            "network_crime_score": tx.get("network_crime_score", 0.0),
            "expert_payment_rule_triggered": tx.get("expert_payment_rule_triggered", False),

            "fusion_prob":        round(float(fusion_prob), 4),
            "aml_adjustment": round((float(tx.get("aml_score", 0.0)) / 100.0 if float(tx.get("aml_score", 0.0)) > 1 else float(tx.get("aml_score", 0.0))), 4),

            # 🔥 SOURCE DE VÉRITÉ — utiliser TX si dispo sinon fallback
            "lgbm_prob":          round(float(tx.get("lgbm_prob", getattr(self, '_last_lgbm_prob', 0.0)) or 0.0), 4),
            "gnn_prob":           round(float(tx.get("gnn_prob",  getattr(self, '_last_gnn_prob',  0.0)) or 0.0), 4),
            "xgb_prob":           round(float(tx.get("xgb_prob",  getattr(self, '_last_xgb_prob',  0.0)) or 0.0), 4),
            "lgbm_weight":        0.70,
            "gnn_weight":         0.10,
            "xgb_weight":         0.20,
            "graph_size":         tx.get("graph_size", 0),
            "graph_edges":        tx.get("graph_edges", 0),
            "network_neighbors": int(tx.get("graph_edges", 0)),
            "network_confirmed_links": int(tx.get("graph_edges", 0)),
        }

        # 🔥 historiser pour dashboard expert
        try:
            if not hasattr(self, "fraud_history") or self.fraud_history is None:
                self.fraud_history = []
            self.fraud_history.append(result)
            if len(self.fraud_history) > 500:
                self.fraud_history = self.fraud_history[-500:]
        except Exception:
            pass


        # ── Persistance production (monthly retrain) ────────────────────
        try:
            import pathlib, json as _json
            from datetime import datetime as _dt
            _prod_dir = pathlib.Path('data/production')
            _prod_dir.mkdir(parents=True, exist_ok=True)
            _month = _dt.now().strftime('%Y-%m')
            _prod_file = _prod_dir / f'transactions_{_month}.jsonl'
            _record = {
                'tx_id':          result.get('tx_id',''),
                'timestamp':      result.get('processed_at',''),
                'amount':         result.get('amount', 0),
                'fraud_prob':     result.get('fraud_prob', 0),
                'is_fraud':       result.get('is_fraud_predicted', False),
                'lgbm_prob':      result.get('lgbm_prob', 0),
                'gnn_prob':       result.get('gnn_prob', 0),
                'xgb_prob':       result.get('xgb_prob', 0),

                'account_id':     result.get('account_id',''),
                'client_email':   result.get('client_email',''),
                'client_name':    result.get('client_name',''),
                'device':         result.get('device',''),

                'location':       result.get('location',''),
                'merchant':       result.get('merchant',''),
                'hour':           result.get('hour', 0),
                'is_weekend':     result.get('is_weekend', False),
                'velocity_1h':    result.get('velocity_1h', 0),
                'velocity_24h':   result.get('velocity_24h', 0),
                'night_transaction': result.get('night_transaction', False),
                'impossible_geo': result.get('impossible_geo', False),
                'is_deposit':     result.get('is_deposit', False),

                'aml_score':      result.get('aml_score', 0),
                'network_score':  result.get('network_score', 0),
                'expert_boost':   result.get('expert_boost', 0),
                'aml_total_score': result.get('aml_total_score', 0),
                'aml_graph_score': result.get('aml_graph_score', 0),
                'aml_graph_triplet_hits': result.get('aml_graph_triplet_hits', 0),
                'aml_graph_device_shared': result.get('aml_graph_device_shared', 0),
                'aml_graph_email_shared': result.get('aml_graph_email_shared', 0),
                'aml_graph_distinct_dests': result.get('aml_graph_distinct_dests', 0),
                'graph_hard_rule_triggered': result.get('graph_hard_rule_triggered', False),
                'expert_payment_rule_triggered': result.get('expert_payment_rule_triggered', False),
                'risk_level':     result.get('risk_level',''),
                'status':         result.get('status',''),
                'decision':       result.get('decision',''),
                # ── Champs réseau pour test_network_detection_live.py ──
                'action':         result.get('action', 'ALLOW'),
                'adapt_mode':     result.get('adapt_mode', ''),
                'lgbm_prob':      result.get('lgbm_prob', 0),
                'gnn_prob':       result.get('gnn_prob',  0),
                'xgb_prob':       result.get('xgb_prob',  0),
                'fusion_prob':    result.get('fusion_prob', 0),
                'final_score':    result.get('final_score', 0),
                'aml_adj':        result.get('aml_adjustment', 0),
                'fan_in':         result.get('aml_graph_hub_sources', 0),
                'fan_out':        result.get('aml_graph_source_fanout', result.get('aml_fan_out', 0)),
                'known_target':   result.get('known_fraud_target', False),
                'network_hard_rule_triggered': result.get('network_hard_rule_triggered', False),
                'network_crime_score': result.get('network_crime_score', 0.0),
                'aml_graph_hub_sources': result.get('aml_graph_hub_sources', 0),
                'aml_graph_source_fanout': result.get('aml_graph_source_fanout', 0),
                'aml_graph_reasons': result.get('aml_graph_reasons', []),
                'account_from':   result.get('account_from', ''),
                'account_to':     result.get('account_to', ''),
                'shap_reasons':   result.get('shap_reasons', []),
                'aml_reasons':    result.get('aml_reasons', []),
                '_decision_locked':    result.get('_decision_locked', False),
                'hard_rule_triggered': result.get('hard_rule_triggered', False),
                'hard_rule_reason':    result.get('hard_rule_reason', ''),
                'cycle_detected':      result.get('cycle_detected', tx.get('cycle_detected', False)),
                'cycle_path':          result.get('cycle_path',     tx.get('cycle_path', '')),
                'network_pattern':     result.get('network_pattern', tx.get('network_pattern', '')),
            }
            with open(_prod_file, 'a', encoding='utf-8') as _f:
                _f.write(_json.dumps(_record, ensure_ascii=False) + '\n')
        except Exception as _pe:
            logger.debug(f'Persistance TX erreur: {_pe}')

        if is_fraud:
            self.stats["frauds_detected"] += 1
            self.fraud_history.append(result)
            self.producer.send_alert(result)

            if self.fraud_system:
                # Asynchrone — ne bloque pas le thread principal
                import threading
                def _async_process():
                    try:
                        self.fraud_system.process_transaction(
                            tx_id        = tx.get("transaction_id", tx.get("tx_id", "")),
                            fraud_prob   = fraud_prob,
                            amount       = tx.get("amount", 0),
                            client_email = tx.get("client_email", ""),
                            product_cd   = tx.get("product_cd"),
                            client_name  = tx.get("client_name", "Client"),
                            account_type = tx.get("account_type", "Standard"),
                        )
                        self.stats["emails_sent"] += 1
                    except Exception as e:
                        logger.error(f"Email error: {e}")
                threading.Thread(target=_async_process, daemon=True).start()

        # ── Drift detector — désactivé (données synthétiques) ──
        # À réactiver quand connecté à de vraies transactions bancaires
        # get_drift_detector().add_transaction(tx)

        # ── Latence ──────────────────────────────────────────
        lat_ms = (time.perf_counter() - t0) * 1000
        # Profiling détaillé toutes les 50 TX
        if self.stats.get("total_processed", 0) % 50 == 0:
            try:
                logger.info(f"[PROFIL] Inférence: {_t_infer:.1f}ms | Total: {lat_ms:.1f}ms | Overhead: {lat_ms-_t_infer:.1f}ms")
            except Exception:
                pass
        self._latencies.append(lat_ms)
        if len(self._latencies) > 200: self._latencies.pop(0)
        self.stats["avg_latency_ms"] = round(sum(self._latencies) / len(self._latencies), 2)

        # ── Runtime counters (shared volume → /metrics endpoint) ──────────────
        try:
            from src.production.counters import record as _cnt_record
            _cnt_record(
                locals().get("action_label", "ALLOW"),
                tx.get("tx_id", tx.get("transaction_id", "")),
                lat_ms,
            )
        except Exception:
            pass

        elapsed = time.time() - self._t_start
        if elapsed > 0:
            self.stats["throughput_per_s"] = round(self.stats["total_processed"] / elapsed, 1)

        if self.stats["total_processed"] % 50 == 0:
            n, f = self.stats["total_processed"], self.stats["frauds_detected"]
            self.producer.send_metrics(self.stats)
            logger.info(
                f"[Kafka] {n} TX | Fraudes:{f} ({f/n*100:.1f}%) | "
                f"LEGIT:{self.stats['legit']} | "
                f"SUSPECT:{self.stats['suspect']} | "
                f"FRAUD:{self.stats['fraud']} | "
                f"GéoImpossible:{self.stats['geo_impossible_caught']} | "
                f"Velocity:{self.stats['velocity_caught']} | "
                f"Latence:{self.stats['avg_latency_ms']:.1f}ms | "
                f"Throughput:{self.stats['throughput_per_s']:.1f} tx/s"
            )
            # ── Drift detection — désactivé (données synthétiques) ──
            # À réactiver quand connecté à de vraies transactions bancaires
            # _dd = get_drift_detector(); _dd.run_and_alert(); _dd.reset_buffer()

    def _consume_loop(self):
        _manual_commit = not getattr(self.consumer, "_enable_auto_commit", True)
        logger.info(
            "KafkaFraudProcessor en écoute | fraud.transactions | manual_commit=%s",
            _manual_commit,
        )
        while self.running:
            msgs = self.consumer.poll_all(timeout_ms=500)
            for msg in msgs:
                if not self.running:
                    break
                try:
                    # ── 1. Score ── 2. Décision ── 3. Persistance ── 4. Alerte
                    self._process(msg)
                    # Commit uniquement après traitement complet (at-least-once)
                    if _manual_commit:
                        try:
                            self.consumer.commit()
                        except Exception as _ce:
                            logger.warning("Kafka commit erreur (non bloquant): %s", _ce)
                except Exception as e:
                    logger.error(
                        "Erreur traitement TX — offset non committé: %s",
                        e, exc_info=True,
                    )
                    # Publier vers dead letter pour investigation
                    try:
                        self.producer.send("fraud.dead_letter",
                                           str(msg.get("tx_id", "unknown")), {
                            "original_tx": {k: v for k, v in msg.items()
                                            if k != "features"},
                            "error":       str(e),
                            "timestamp":   time.time(),
                        })
                    except Exception as _dle:
                        logger.warning("Dead letter publish erreur: %s", _dle)
                    # Ne PAS committer → Kafka relivrera ce message au redémarrage

    def start(self):
        self.running  = True
        self._t_start = time.time()
        self._thread  = threading.Thread(
            target=self._consume_loop, daemon=True, name="KafkaFraudProcessor")
        self._thread.start()

    def stop(self):
        self.running = False
        self.consumer.close()
        print(f"⛔ KafkaFraudProcessor arrêté ({self.stats['total_processed']} TX traités)")


# ══════════════════════════════════════════════════════════════
# SECTION 7 — RLHF FEEDBACK CONSUMER
# ══════════════════════════════════════════════════════════════

class RLHFFeedbackConsumer:

    def __init__(self, rlhf_manager, bootstrap_servers: str = "kafka:9092"):
        self.rlhf_manager = rlhf_manager
        self.consumer = FraudKafkaConsumer(
            topics=["fraud.rlhf_feedback"], group_id="fraud-rlhf-trainers",
            bootstrap_servers=bootstrap_servers, auto_offset_reset="latest",
        )
        self.running = False
        self._thread: Optional[threading.Thread] = None
        self.processed = 0

    @staticmethod
    def send_feedback(producer: FraudKafkaProducer, tx_id: str, tx_type: str,
                      client_response: str, expert_decision: str,
                      fraud_prob: float, amount: float, priority: str = "NORMAL") -> bool:
        return producer.send("fraud.rlhf_feedback", tx_id, {
            "tx_id": tx_id, "tx_type": tx_type,
            "client_response": client_response, "expert_decision": expert_decision,
            "fraud_prob": fraud_prob, "amount": amount, "priority": priority,
            "ts": datetime.now().isoformat(),
        })

    def _loop(self):
        logger.info("✅ RLHFFeedbackConsumer en écoute sur fraud.rlhf_feedback")
        for msg in self.consumer:
            if not self.running: break
            try:
                self.rlhf_manager.add_feedback(
                    tx_id=msg["tx_id"], tx_type=msg["tx_type"],
                    client_response=msg["client_response"],
                    expert_decision=msg["expert_decision"],
                    fraud_prob=msg["fraud_prob"], amount=msg["amount"],
                    priority=msg.get("priority", "NORMAL"),
                )
                self.processed += 1
            except Exception as e:
                logger.error(f"RLHF feedback error: {e}")

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="RLHFConsumer")
        self._thread.start()
        print("✅ RLHFFeedbackConsumer démarré → fraud.rlhf_feedback")

    def stop(self):
        self.running = False
        self.consumer.close()


# ══════════════════════════════════════════════════════════════
# SECTION 8 — MODEL UPDATE CONSUMER (HOT-RELOAD)
# ══════════════════════════════════════════════════════════════

class ModelUpdateConsumer:
    """Recharge le modèle à chaud après RLHF nocturne."""

    def __init__(self, processor: KafkaFraudProcessor,
                 bootstrap_servers: str = "kafka:9092"):
        self.processor = processor
        self.consumer  = FraudKafkaConsumer(
            topics=["fraud.model_updates"], group_id="fraud-model-reloaders",
            bootstrap_servers=bootstrap_servers, auto_offset_reset="latest",
        )
        self.running = False
        self._thread: Optional[threading.Thread] = None
        self.reloads = 0

    def _loop(self):
        import torch
        logger.info("✅ ModelUpdateConsumer en écoute sur fraud.model_updates")
        for msg in self.consumer:
            if not self.running: break
            path = msg.get("checkpoint_path", "")
            if not os.path.exists(path):
                logger.error(f"❌ Checkpoint introuvable: {path}")
                continue
            try:
                ck = torch.load(path, weights_only=False)
                self.processor.model.load_state_dict(ck["model_state_dict"])
                self.processor.model.eval()
                new_thr = ck.get("best_threshold", self.processor.threshold)
                old_thr = self.processor.threshold
                self.processor.threshold = new_thr
                self.reloads += 1
                print(f"\n🔄 HOT-RELOAD modèle v{self.reloads}: {path}\n"
                      f"   threshold: {old_thr:.3f} → {new_thr:.3f} | "
                      f"F1: {ck.get('best_f1', '?')}")
            except Exception as e:
                logger.error(f"Hot-reload error: {e}", exc_info=True)

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="ModelUpdater")
        self._thread.start()
        print("✅ ModelUpdateConsumer démarré → fraud.model_updates")

    def stop(self):
        self.running = False
        self.consumer.close()


# ══════════════════════════════════════════════════════════════
# SECTION 9 — KAFKA STREAMING SYSTEM (FAÇADE PRINCIPALE)
# ══════════════════════════════════════════════════════════════

class KafkaStreamingSystem:
    """
    Orchestre l'ensemble du pipeline Kafka V3.

    Usage:
        system = KafkaStreamingSystem.from_config(config)
        system.start(model, device, fraud_system=fraud_system)
        system.stop()
    """

    def __init__(self, bootstrap_servers: str = "kafka:9092",
                 n_features: int = 377, rate_per_second: float = 2.0,
                 fraud_threshold: float = 0.75,  # ✅ calibré IEEE-CIS
                 replication_factor: int = 1,
                 enable_internal_producer: bool = True,
                 config: dict | None = None):
        self.bootstrap_servers  = bootstrap_servers
        self.n_features         = n_features
        self.rate_per_second    = rate_per_second
        self.fraud_threshold    = fraud_threshold
        self.replication_factor = replication_factor
        self.enable_internal_producer = enable_internal_producer
        self.config             = config or {}
        self._producer_worker: Optional[TransactionProducerWorker] = None
        self._processor:       Optional[KafkaFraudProcessor]       = None
        self._rlhf_consumer:   Optional[RLHFFeedbackConsumer]      = None
        self._model_updater:   Optional[ModelUpdateConsumer]       = None
        self._shared_producer: Optional[FraudKafkaProducer]        = None
        self._running = False

    @classmethod
    def from_config(cls, config: dict) -> "KafkaStreamingSystem":
        kafka_cfg = config.get("kafka", {})
        return cls(
            bootstrap_servers  = kafka_cfg.get("bootstrap_servers", "kafka:9092"),
            n_features         = config.get("gnn", {}).get("in_channels", 100),
            rate_per_second    = kafka_cfg.get("rate_per_second", 2.0),
            fraud_threshold    = config.get("training", {}).get("fraud_threshold", 0.75),
            replication_factor = kafka_cfg.get("replication_factor", 1),
            config             = config,   # pass full config so process_decision() uses config_prod.yaml values
        )

    def start(self, model, device, fraud_system=None, rlhf_manager=None,
              use_class: int = 1, threshold: float = None, ensemble=None):
        if self._running:
            logger.warning("KafkaStreamingSystem déjà démarré")
            return
        th = threshold or self.fraud_threshold

        print("\n" + "═"*65)
        print("🚀 KAFKA STREAMING SYSTEM V3 — DÉMARRAGE")
        print(f"   Brokers     : {self.bootstrap_servers}")
        print(f"   Threshold   : {th:.3f}")
        print(f"   TX/s        : {self.rate_per_second}")
        print(f"   Taux fraude : {(FRAUD_RATE_PAYMENT+FRAUD_RATE_DEPOSIT)*100:.1f}% (réaliste)")
        print(f"   Zone grise  : {AMBIGUOUS_RATE*100:.1f}%")
        print("═"*65)

        print("\n📋 Création topics Kafka...")
        _require_broker(self.bootstrap_servers)
        create_topics(self.bootstrap_servers, self.replication_factor)

        self._shared_producer = FraudKafkaProducer(self.bootstrap_servers)

        self._producer_worker = TransactionProducerWorker(
            producer=FraudKafkaProducer(self.bootstrap_servers),
            n_features=self.n_features,
            rate_per_second=self.rate_per_second,
        )

        _consumer_cfg       = getattr(self, "config", {}).get("kafka", {}).get("consumer", {})
        _enable_auto_commit = bool(_consumer_cfg.get("enable_auto_commit", True))
        tx_consumer = FraudKafkaConsumer(
            topics=["fraud.transactions"],
            group_id="fraud-gnn-processors",
            bootstrap_servers=self.bootstrap_servers,
            enable_auto_commit=_enable_auto_commit,
        )
        self._processor = KafkaFraudProcessor(
            model=model, device=device, consumer=tx_consumer,
            producer=self._shared_producer, fraud_system=fraud_system,
            threshold=th, use_class=use_class,
            config=getattr(self, "config", {}),
        )
        # Désactivé : l'adapter contient déjà EnsemblePipeline (LightGBM behavioral)
        # if ensemble is not None:
        #     self._processor.ensemble = ensemble
        if ensemble is not None:
            print("ℹ️  Ancien ensemble ignoré — EnsemblePipeline behavioral actif")

        if rlhf_manager:
            self._rlhf_consumer = RLHFFeedbackConsumer(
                rlhf_manager=rlhf_manager,
                bootstrap_servers=self.bootstrap_servers,
            )
            self._rlhf_consumer.start()

        self._model_updater = ModelUpdateConsumer(
            processor=self._processor,
            bootstrap_servers=self.bootstrap_servers,
        )
        self._model_updater.start()

        self._processor.start()
        time.sleep(0.3)

        if self.enable_internal_producer:
            self._producer_worker.start()

        self._running = True
        print("\n✅ Kafka Streaming System V3 OPÉRATIONNEL")
        if self.enable_internal_producer:
            print("   → TransactionGeneratorV2 actif (3.5% fraude)")
        else:
            print("   → TransactionGeneratorV2 désactivé (API/Kafka externe)")
        print("   → TransactionNormalizer actif (features réelles)")
        print("   → GNN + XGBoost Ensemble actif")
        print("   → Signaux : velocity | géo | heure | profil client\n")

    def stop(self):
        if not self._running: return
        print("\n⛔ Arrêt du Kafka Streaming System...")
        if self._producer_worker:  self._producer_worker.stop()
        if self._processor:        self._processor.stop()
        if self._rlhf_consumer:    self._rlhf_consumer.stop()
        if self._model_updater:    self._model_updater.stop()
        if self._shared_producer:  self._shared_producer.close()
        _save_aml_graph_on_exit()
        self._running = False
        print("✅ Kafka Streaming System arrêté proprement")

    def get_stats(self) -> dict:
        stats = {"running": self._running, "mode": "kafka_v3"}
        if self._producer_worker: stats["producer"]  = self._producer_worker.stats
        if self._processor:       stats["processor"] = self._processor.stats
        return stats

    def get_fraud_history(self) -> list:
        return self._processor.fraud_history if self._processor else []

    def publish_model_update(self, checkpoint_path: str, version: str = "latest") -> bool:
        if not self._shared_producer: return False
        ok = self._shared_producer.send_model_update(checkpoint_path, version)
        if ok: print(f"📢 Model update publié: {checkpoint_path}")
        return ok

    def __enter__(self): return self
    def __exit__(self, *_): self.stop()


# ══════════════════════════════════════════════════════════════
# CLI TEST
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Test Kafka Streaming V3")
    parser.add_argument("--brokers",  default="kafka:9092")
    parser.add_argument("--rate",     type=float, default=5.0)
    parser.add_argument("--duration", type=int,   default=30)
    args = parser.parse_args()

    import torch, torch.nn as nn, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    class MockGNN(nn.Module):
        def __init__(self): super().__init__(); self.fc = nn.Linear(100, 2)
        def forward(self, x, edge_index=None): return self.fc(x)

    device = torch.device("cpu")
    model  = MockGNN().to(device)
    system = KafkaStreamingSystem(bootstrap_servers=args.brokers,
                                   n_features=100, rate_per_second=args.rate)
    try:
        system.start(model=model, device=device)
        print(f"\n⏱  Test pendant {args.duration}s...\n")
        for i in range(args.duration):
            time.sleep(1)
            s    = system.get_stats()
            proc = s.get("processor", {})
            prod = s.get("producer",  {})
            tot  = proc.get("total_processed", 0)
            fr   = proc.get("frauds_detected", 0)
            rate = fr / tot * 100 if tot else 0
            print(f"  [{i+1:2d}s] Produits:{prod.get('total_produced',0):5d} | "
                  f"Traités:{tot:5d} | Fraudes:{fr}({rate:.1f}%) | "
                  f"GéoImpossible:{proc.get('geo_impossible_caught',0)} | "
                  f"Velocity:{proc.get('velocity_caught',0)} | "
                  f"Latence:{proc.get('avg_latency_ms',0):.1f}ms")
    except ConnectionError as e:
        print(e); sys.exit(1)
    except KeyboardInterrupt:
        pass
    finally:
        system.stop()
    print("\n📊 Stats finales:")
    print(json.dumps(system.get_stats(), indent=2))
