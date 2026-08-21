"""
╔══════════════════════════════════════════════════════════════════╗
║   GÉNÉRATEUR TRANSACTIONS V2 — SIMULATION PRODUCTION RÉELLE     ║
║                                                                  ║
║  ✅ Taux réalistes    : 2.5% fraudes + 1.0% dépôts = 3.5%      ║
║  ✅ Zone grise        : 5% transactions ambiguës (40%-65%)      ║
║  ✅ Velocity          : comptage TX par client 1h/24h/7j        ║
║  ✅ Profil client     : dépense moyenne, device/lieu habituel   ║
║  ✅ Géographie        : distance impossible                     ║
║  ✅ Patterns temporels: nuit/weekend = risque élevé             ║
║  ✅ Anomalie montant  : écart vs moyenne client                 ║
║  ✅ Features GNN      : features + features_raw                 ║
║  ✅ Features tabulaires enrichies IEEE-like                     ║
║  ✅ Calibration douce pour éviter trop de RED                   ║
╚══════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import random
import uuid
import csv
import os
import math
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Optional, Dict, List


FRAUD_RATE = 0.025
SUSPICIOUS_DEP_RATE = 0.010
AMBIGUOUS_RATE = 0.050

VELOCITY_1H_LIMIT = 3
VELOCITY_24H_LIMIT = 10
VELOCITY_7D_LIMIT = 30

CITY_COORDS = {
    "Tunis": (36.8065, 10.1815),
    "Sfax": (34.7400, 10.7600),
    "Sousse": (35.8256, 10.6369),
    "Monastir": (35.7643, 10.8113),
    "Bizerte": (37.2746, 9.8739),
    "Gabès": (33.8833, 10.0833),
    "Nabeul": (36.4500, 10.7333),
    "Kairouan": (35.6781, 10.0964),
    "Dubai": (25.2048, 55.2708),
    "Genève": (46.2044, 6.1432),
    "Moscou": (55.7558, 37.6176),
    "Casablanca": (33.5731, -7.5898),
    "Lagos": (6.5244, 3.3792),
    "Localisation Inconnue": (0.0, 0.0),
    "VPN Détecté": (0.0, 0.0),
}

PLANE_SPEED_KMH = 850

PRODUCT_CODES = {
    "W": "DÉPÔT Espèces",
    "H": "DÉPÔT Chèque",
    "C": "PAIEMENT Carte",
    "R": "REMBOURSEMENT",
    "S": "VIREMENT",
}

PRODUCT_CODE_NUM = {
    "C": 1,
    "R": 2,
    "S": 3,
    "W": 4,
    "H": 5,
}

DEVICES = [
    "iPhone 14 Pro",
    "Samsung Galaxy S23",
    "MacBook Pro",
    "Windows PC",
    "iPad Air",
    "Huawei P50",
    "Appareil Inconnu",
    "Linux Desktop",
]

LOCATIONS = [
    "Tunis", "Sfax", "Sousse", "Monastir", "Bizerte",
    "Gabès", "Nabeul", "Kairouan",
    "Dubai", "Genève", "Moscou", "Casablanca", "Lagos",
    "Localisation Inconnue", "VPN Détecté",
]

MERCHANTS = [
    "Carrefour Tunis",
    "Monoprix La Marsa",
    "Géant Ben Arous",
    "Restaurant El Asr",
    "Hôtel Africa",
    "Pharmacie Centrale",
    "Station Shell",
    "Amazon.fr",
    "AliExpress",
    "Crypto Exchange (Suspecte)",
    "Casino Online (Suspecte)",
    "Transfert International (Suspecte)",
]

DEPOSIT_SOURCES = [
    ("SALAIRE", "Salaire mensuel", "Fiche de paie"),
    ("HERITAGE", "Héritage familial", "Acte notarial"),
    ("VENTE", "Vente immobilier", "Compromis de vente"),
    ("EPARGNE", "Retrait épargne", "Relevé bancaire"),
    ("ACTIVITE", "Revenus commerciaux", "Factures clients"),
    ("DONATION", "Donation familiale", "Acte de donation"),
    ("INCONNU", "Origine inconnue", "❌ Aucun document"),
    ("ESPECES", "Espèces en circ.", "❌ Aucun document"),
]


class ClientProfile:
    def __init__(self, client_id: str):
        self.client_id: str = client_id
        self.amounts: List[float] = []
        self.devices: Dict[str, int] = {}
        self.locations: Dict[str, int] = {}
        self.tx_hours: List[int] = []
        self.last_location: Optional[str] = None
        self.last_tx_time: Optional[datetime] = None

    def update(self, amount: float, device: str, location: str, ts: datetime):
        self.amounts.append(amount)
        if len(self.amounts) > 100:
            self.amounts = self.amounts[-100:]
        self.devices[device] = self.devices.get(device, 0) + 1
        self.locations[location] = self.locations.get(location, 0) + 1
        self.tx_hours.append(ts.hour)
        self.last_location = location
        self.last_tx_time = ts

    @property
    def avg_amount(self) -> float:
        return float(np.mean(self.amounts)) if self.amounts else 500.0

    @property
    def std_amount(self) -> float:
        return float(np.std(self.amounts)) if len(self.amounts) > 1 else 200.0

    @property
    def usual_device(self) -> Optional[str]:
        return max(self.devices, key=self.devices.get) if self.devices else None

    @property
    def usual_location(self) -> Optional[str]:
        return max(self.locations, key=self.locations.get) if self.locations else None

    def amount_zscore(self, amount: float) -> float:
        if not self.amounts or self.std_amount == 0:
            return 0.0
        return abs(amount - self.avg_amount) / max(self.std_amount, 1.0)

    def device_risk(self, device: str) -> float:
        if not self.devices:
            return 0.5
        total = sum(self.devices.values())
        uses = self.devices.get(device, 0)
        return 1.0 - (uses / total)

    def location_risk(self, location: str) -> float:
        if not self.locations:
            return 0.5
        total = sum(self.locations.values())
        uses = self.locations.get(location, 0)
        return 1.0 - (uses / total)


class VelocityTracker:
    def __init__(self):
        self._history: Dict[str, List[datetime]] = defaultdict(list)

    def record(self, client_id: str, ts: datetime):
        self._history[client_id].append(ts)
        cutoff = ts - timedelta(days=7)
        self._history[client_id] = [t for t in self._history[client_id] if t > cutoff]

    def get_velocity(self, client_id: str, ts: datetime) -> dict:
        history = self._history.get(client_id, [])
        v1h = sum(1 for t in history if (ts - t).total_seconds() < 3600)
        v24h = sum(1 for t in history if (ts - t).total_seconds() < 86400)
        v7d = len(history)
        return {
            "v1h": v1h,
            "v24h": v24h,
            "v7d": v7d,
            "alert_1h": v1h > VELOCITY_1H_LIMIT,
            "alert_24h": v24h > VELOCITY_24H_LIMIT,
            "alert_7d": v7d > VELOCITY_7D_LIMIT,
        }

    def velocity_risk_score(self, client_id: str, ts: datetime) -> float:
        v = self.get_velocity(client_id, ts)
        score = 0.0
        if v["alert_1h"]:
            score += 0.50
        if v["alert_24h"]:
            score += 0.30
        if v["alert_7d"]:
            score += 0.20
        return min(score, 1.0)


def haversine_km(loc1: str, loc2: str) -> float:
    c1 = CITY_COORDS.get(loc1)
    c2 = CITY_COORDS.get(loc2)
    if not c1 or not c2 or c1 == (0, 0) or c2 == (0, 0):
        return 0.0
    lat1, lon1 = math.radians(c1[0]), math.radians(c1[1])
    lat2, lon2 = math.radians(c2[0]), math.radians(c2[1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(a))


def is_impossible_location(last_loc: str, curr_loc: str,
                           last_time: datetime, curr_time: datetime) -> bool:
    if not last_loc or not last_time or last_loc == curr_loc:
        return False
    dist_km = haversine_km(last_loc, curr_loc)
    elapsed_h = max((curr_time - last_time).total_seconds() / 3600, 0.01)
    speed_kmh = dist_km / elapsed_h
    return speed_kmh > PLANE_SPEED_KMH


def geography_risk(last_loc: str, curr_loc: str,
                   last_time: datetime, curr_time: datetime) -> float:
    if not last_loc or not last_time:
        return 0.0
    if is_impossible_location(last_loc, curr_loc, last_time, curr_time):
        return 1.0
    dist = haversine_km(last_loc, curr_loc)
    if dist > 3000:
        return 0.8
    if dist > 1000:
        return 0.5
    if dist > 200:
        return 0.2
    return 0.0


def time_risk_score(ts: datetime) -> float:
    score = 0.0
    if 2 <= ts.hour <= 5:
        score += 0.40
    elif ts.hour >= 23 or ts.hour <= 1:
        score += 0.20
    if ts.weekday() >= 5:
        score += 0.10
    return min(score, 1.0)


class ClientDatabase:
    def __init__(self, path: str = "./data/tunisia"):
        self.clients = []
        self._load(path)

    def _load(self, path: str):
        csv_path = os.path.join(path, "clients.csv")
        if not os.path.exists(csv_path):
            self._generate_demo_clients()
            return
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            self.clients = list(reader)
        print(f"✅ Base clients: {len(self.clients)} clients chargés")

    def _generate_demo_clients(self):
        names = [
            ("Ahmed Ben Ali", "ahmed.benali@gmail.com", "+216 20 111 222", "Premium"),
            ("Fatma Trabelsi", "fatma.trabelsi@topnet.tn", "+216 51 333 444", "Standard"),
            ("Mohamed Khelifi", "m.khelifi@hotmail.com", "+216 90 555 666", "Gold"),
            ("Leila Boukadida", "leila.bkd@gmail.com", "+216 22 777 888", "Standard"),
            ("Youssef Hammami", "y.hammami@banktn.tn", "+216 55 999 000", "Business"),
            ("Sana Jlassi", "sana.jlassi@yahoo.fr", "+216 98 121 212", "Premium"),
            ("Khalil Fakhfakh", "k.fakhfakh@gmail.com", "+216 73 343 434", "Standard"),
            ("Nour Ben Salah", "nour.bensalah@gmail.com", "+216 26 565 656", "Gold"),
        ]
        cities = ["Tunis", "Sfax", "Sousse", "Monastir", "Bizerte", "Nabeul"]
        for i, (name, email, phone, acc_type) in enumerate(names, 1):
            self.clients.append({
                "customer_id": str(i),
                "name": name,
                "email": email,
                "phone": phone,
                "account_number": f"TN5910{i:06d}",
                "city": random.choice(cities),
                "account_type": acc_type,
                "daily_transaction_limit": str(random.randint(2000, 10000)),
            })

    def random_client(self) -> dict:
        return random.choice(self.clients) if self.clients else {
            "customer_id": "0",
            "name": "Client Test",
            "email": "test@banktn.tn",
            "phone": "+216 00 000 000",
            "account_number": "TN5910000000",
            "city": "Tunis",
            "account_type": "Standard",
            "daily_transaction_limit": "3000",
        }


class TransactionGeneratorV2:
    def __init__(self, n_features: int = 100, client_db: ClientDatabase = None):
        self.n_features = n_features
        self.client_db = client_db or ClientDatabase()
        self.tx_counter = 0
        self._tx_history: list = []
        self.velocity = VelocityTracker()
        self.profiles: Dict[str, ClientProfile] = {}

    def _get_profile(self, client_id: str) -> ClientProfile:
        if client_id not in self.profiles:
            self.profiles[client_id] = ClientProfile(client_id)
        return self.profiles[client_id]

    def generate(self, force_fraud: bool = False, force_deposit: bool = False) -> dict:
        self.tx_counter += 1
        tx_id = f"TX_{self.tx_counter:05d}_{uuid.uuid4().hex[:6].upper()}"
        client = self.client_db.random_client()

        r = random.random()
        if force_deposit or (r < SUSPICIOUS_DEP_RATE and not force_fraud):
            tx_type = "DEPOSIT_SUSPECT"
        elif force_fraud or (r < FRAUD_RATE + SUSPICIOUS_DEP_RATE):
            tx_type = "PAYMENT_FRAUD"
        elif r < FRAUD_RATE + SUSPICIOUS_DEP_RATE + AMBIGUOUS_RATE:
            tx_type = "PAYMENT_AMBIGUOUS"
        else:
            tx_type = "PAYMENT_NORMAL"

        tx = self._build_transaction(tx_id, client, tx_type)

        if tx_type == "PAYMENT_NORMAL":
            cid = client.get("customer_id", "0")
            profile = self._get_profile(cid)
            profile.update(tx["amount"], tx["device"], tx["location"], datetime.now())

        self.velocity.record(client.get("customer_id", "0"), datetime.now())

        self._tx_history.append({
            "tx_id": tx_id,
            "amount": tx["amount"],
            "features": tx["features"][:10],
            "ts": datetime.now().timestamp(),
        })
        if len(self._tx_history) > 500:
            self._tx_history = self._tx_history[-500:]

        return tx

    def _build_transaction(self, tx_id: str, client: dict, tx_type: str) -> dict:
        now = datetime.now()
        cid = client.get("customer_id", "0")
        profile = self._get_profile(cid)
        vel = self.velocity.get_velocity(cid, now)

        if tx_type == "DEPOSIT_SUSPECT":
            amount = round(random.uniform(8000, 80000), 2)
            product_cd = random.choice(["W", "H"])

            risky_devices = ["Tor Browser", "Appareil Inconnu", "Linux Desktop", "Huawei P50"]
            risky_locations = ["Panama", "Dubai", "Lagos", "Moscou", "Casablanca", "VPN Détecté", "Localisation Inconnue"]
            risky_sources = [
                "Wire Transfer Int.",
                "Offshore Transfer",
                "Crypto Exchange",
                "Anonymous Wallet",
                "International Transfer Suspect"
            ]

            device = random.choice(risky_devices if random.random() < 0.7 else DEVICES[:5])
            location = random.choice(risky_locations if random.random() < 0.75 else [client.get("city", "Tunis")])
            merchant = random.choice(risky_sources if random.random() < 0.8 else ["Guichet BankTN"])

            is_suspicious = True
            extra = {
                "velocity_1h": random.randint(3, 8),
                "velocity_24h": random.randint(6, 20),
                "velocity_alert": random.random() < 0.8,
                "amount_zscore": round(random.uniform(2.5, 6.0), 3),
                "device_is_new": random.random() < 0.8,
                "location_is_new": random.random() < 0.7,
                "country_risk": round(random.uniform(0.65, 1.0), 3),
                "night_transaction": random.random() < 0.5,
                "impossible_geo": random.random() < 0.35,
            }
        elif tx_type == "PAYMENT_FRAUD":
            amount = round(random.uniform(2000, 60000), 2)
            product_cd = random.choice(["C", "R", "S"])

            risky_devices = ["Tor Browser", "Linux Desktop", "Appareil Inconnu"]
            risky_locations = ["Panama", "Dubai", "Lagos", "Moscou", "VPN Détecté"]
            risky_merchants = ["Crypto Exchange", "Offshore Transfer", "Dark Web Market", "International Transfer Suspect"]

            device = random.choice(risky_devices)
            location = random.choice(risky_locations)
            merchant = random.choice(risky_merchants)

            is_suspicious = True
            extra = {
                "velocity_1h": random.randint(4, 10),
                "velocity_24h": random.randint(12, 35),
                "velocity_alert": True,
                "device_is_new": True,
                "location_is_new": True,
                "impossible_geo": random.random() < 0.85,
                "night_transaction": random.random() < 0.7,
                "country_risk": round(random.uniform(0.75, 1.0), 3),
                "amount_zscore": round(random.uniform(3.0, 7.0), 3),
                "is_suspicious": True
            }
        elif tx_type == "PAYMENT_AMBIGUOUS":
            limit = int(client.get("daily_transaction_limit", 3000))
            amount = round(random.uniform(limit * 0.5, limit * 1.8), 2)
            product_cd = random.choice(["C", "S"])
            device = random.choice(DEVICES[3:6])
            location = random.choice(LOCATIONS[3:8])
            merchant = random.choice(MERCHANTS[5:10])
            is_suspicious = True
            extra = {"is_ambiguous": True}
        else:
            limit = int(client.get("daily_transaction_limit", 3000))
            if profile.amounts:
                mean = profile.avg_amount
                amount = round(max(10, np.random.normal(mean, mean * 0.3)), 2)
                amount = min(amount, limit * 0.3)
            else:
                amount = round(random.uniform(20, min(limit * 0.3, 2000)), 2)
            product_cd = random.choice(["C", "R", "S"])
            device = profile.usual_device or random.choice(DEVICES[:5])
            location = profile.usual_location or client.get("city", "Tunis")
            merchant = random.choice(MERCHANTS[:7])
            is_suspicious = False
            extra = {}

            # AML high-amount payment enrichment
            if amount >= 30000:
                extra = {
                    "amount_zscore": round(random.uniform(2.0, 5.0), 3),
                    "velocity_1h": random.randint(1, 4),
                    "velocity_24h": random.randint(3, 12),
                    "velocity_alert": random.random() < 0.35,
                    "device_is_new": random.random() < 0.35,
                    "location_is_new": random.random() < 0.30,
                    "night_transaction": random.random() < 0.25,
                    "impossible_geo": random.random() < 0.15,
                    "country_risk": round(random.uniform(0.15, 0.60), 3),
                }

        vel_risk = self.velocity.velocity_risk_score(cid, now)
        amount_z = profile.amount_zscore(amount)
        device_risk = profile.device_risk(device)
        loc_risk = profile.location_risk(location)
        geo_risk = geography_risk(profile.last_location, location, profile.last_tx_time, now)
        impossible_geo = (geo_risk == 1.0)
        t_risk = time_risk_score(now)

        if tx_type == "PAYMENT_NORMAL" and not profile.amounts:
            device_risk = 0.1
            loc_risk = 0.1

        if tx_type == "PAYMENT_AMBIGUOUS":
            base_fraud_prob = random.uniform(0.40, 0.65)
        elif tx_type in ("PAYMENT_FRAUD", "DEPOSIT_SUSPECT"):
            base = random.uniform(0.55, 0.90)
            base_fraud_prob = min(1.0, base + vel_risk * 0.10 + geo_risk * 0.15 + t_risk * 0.05)
        else:
            base = random.uniform(0.03, 0.20)
            base_fraud_prob = min(0.85, base + vel_risk * 0.20 + geo_risk * 0.30 + t_risk * 0.10 + min(amount_z * 0.05, 0.20))

        features = self._generate_features(
            amount, is_suspicious, tx_type,
            vel_risk, amount_z, device_risk, loc_risk, geo_risk, t_risk
        )

        email_domain = client.get("email", "")
        email_domain = email_domain.split("@")[-1] if "@" in email_domain else "unknown.tn"

        card1 = int(cid) if str(cid).isdigit() else abs(hash(cid)) % 10000
        card2 = abs(hash(device)) % 1000
        card3 = 150
        card4 = 1 if any(x in device for x in ["iPhone", "Samsung", "Huawei"]) else 2
        card5 = 200 + (abs(hash(location)) % 50)
        card6 = 1 if product_cd in ["C", "R", "S"] else 2
        addr1 = abs(hash(location)) % 500
        addr2 = 1
        transaction_dt = int(now.timestamp())

        tx = {
            "tx_id": tx_id,
            "timestamp": now.strftime("%d/%m/%Y %H:%M:%S"),
            "timestamp_iso": now.isoformat(),

            "client_name": client.get("name", "Client"),
            "client_email": client.get("email", ""),
            "client_phone": client.get("phone", ""),
            "account_number": client.get("account_number", ""),
            "account_type": client.get("account_type", "Standard"),

            "amount": amount,
            "TransactionAmt": amount,
            "TransactionDT": transaction_dt,

            "product_cd": product_cd,
            "ProductCD": PRODUCT_CODE_NUM.get(product_cd, 0),

            "tx_type_label": PRODUCT_CODES.get(product_cd, product_cd),
            "tx_type": "DÉPÔT" if product_cd in ["W", "H"] else "PAIEMENT",
            "is_deposit": product_cd in ["W", "H"],

            "device": device,
            "location": location,
            "merchant": merchant,

            "card1": card1,
            "card2": card2,
            "card3": card3,
            "card4": card4,
            "card5": card5,
            "card6": card6,

            "addr1": addr1,
            "addr2": addr2,
            "dist1": 0.0 if not impossible_geo else 3000.0,
            "dist2": 0.0 if not impossible_geo else 1.0,

            "P_emaildomain": email_domain,
            "R_emaildomain": email_domain,

            "features": features,
            "features_raw": features,

            "fraud_prob": round(base_fraud_prob, 4),
            "gnn_prob": round(base_fraud_prob * 0.95, 4),
            "xgb_prob": round(min(base_fraud_prob * 1.05, 1.0), 4),
            "gnn_weight": 0.30,
            "xgb_weight": 0.70,

            "velocity_1h": extra.get("velocity_1h", vel["v1h"]),
            "velocity_24h": extra.get("velocity_24h", vel["v24h"]),
            "velocity_7d": vel["v7d"],
            "velocity_alert": extra.get("velocity_alert", vel["alert_1h"] or vel["alert_24h"]),

            "aml_score": round(
                min(
                    0.95,
                    (
                        (0.55 if tx_type == "DEPOSIT_SUSPECT" else 0.0)
                        + (0.15 if amount >= 30000 else 0.0)
                        + (0.10 if "Transfer" in merchant or "Crypto" in merchant or "Offshore" in merchant else 0.0)
                        + (0.08 if location in ["Panama", "Dubai", "Lagos", "Moscou", "Casablanca", "VPN Détecté", "Localisation Inconnue"] else 0.0)
                        + (0.05 if device in ["Tor Browser", "Appareil Inconnu", "Linux Desktop"] else 0.0)
                    )
                ),
                4
            ),

            "amount_zscore": extra.get("amount_zscore", round(amount_z, 2)),
            "amount_vs_avg": f"{amount:.0f} TND vs moy. {profile.avg_amount:.0f} TND",
            "device_is_new": extra.get("device_is_new", (device_risk > 0.8) or (tx_type == "DEPOSIT_SUSPECT" and device in ["Tor Browser", "Appareil Inconnu", "Linux Desktop"])),
            "location_is_new": extra.get("location_is_new", (loc_risk > 0.8) or (tx_type == "DEPOSIT_SUSPECT" and location in ["Panama", "Dubai", "Lagos", "Moscou", "Casablanca", "VPN Détecté", "Localisation Inconnue"])),
            "impossible_geo": extra.get("impossible_geo", impossible_geo),
            "night_transaction": extra.get("night_transaction", (now.hour < 6 or now.hour >= 23) or (tx_type == "DEPOSIT_SUSPECT" and random.random() < 0.35)),
            "weekend": now.weekday() >= 5,

            "C1": vel["v1h"],
            "C2": vel["v24h"],
            "C3": vel["v7d"],
            "C4": int(is_suspicious),
            "C5": int(amount_z),
            "C6": int(device_risk * 10),
            "C7": int(loc_risk * 10),
            "C8": int(geo_risk * 10),
            "C9": int(t_risk * 10),
            "C10": int(vel_risk * 10),
            "C11": int(device_risk > 0.8),
            "C12": int(loc_risk > 0.8),
            "C13": int(impossible_geo),
            "C14": int(now.weekday() >= 5),

            "D1": round(amount_z, 2),
            "D2": round(profile.avg_amount, 2),
            "D3": round(profile.std_amount, 2),
            "D4": now.hour,
            "D5": now.weekday(),
            "D6": vel["v1h"],
            "D7": vel["v24h"],
            "D8": vel["v7d"],
            "D9": round(device_risk, 2),
            "D10": round(loc_risk, 2),
            "D11": round(geo_risk, 2),
            "D12": round(t_risk, 2),
            "D13": int(now.hour < 6 or now.hour >= 23),
            "D14": int(now.weekday() >= 5),
            "D15": round(base_fraud_prob, 4),

            "id_01": int(device_risk * 10),
            "id_02": int(loc_risk * 10),
            "id_03": int(geo_risk * 10),
            "id_04": int(t_risk * 10),
            "id_05": int(vel_risk * 10),
            "id_06": int(amount_z > 3.0),
            "id_07": int(is_suspicious),
            "id_08": int(product_cd in ["W", "H"]),
            "id_09": int(product_cd in ["C", "R", "S"]),
            "id_10": len(device),
            "id_11": len(location),
            "id_13": abs(hash(client.get("account_type", "Standard"))) % 100,
            "id_14": abs(hash(merchant)) % 100,
            "id_17": abs(hash(client.get("account_number", ""))) % 1000,
            "id_18": abs(hash(client.get("email", ""))) % 1000,
            "id_19": abs(hash(client.get("phone", ""))) % 1000,
            "id_20": abs(hash(client.get("city", "Tunis"))) % 1000,
            "id_21": abs(hash(device + location)) % 1000,
            "id_22": abs(hash(product_cd + merchant)) % 1000,
            "id_24": abs(hash(client.get("name", "Client"))) % 1000,
            "id_25": abs(hash(tx_type)) % 1000,
            "id_26": abs(hash(tx_id)) % 1000,
            "id_32": 32,

            "payment_type": (
                random.choices(["Wire", "ACH"],          weights=[0.70, 0.30])[0] if "DEPOSIT" in tx_type
                else random.choices(["Credit Card", "ACH"], weights=[0.80, 0.20])[0] if tx_type == "PAYMENT_FRAUD"
                else random.choices(["Credit Card", "ACH", "Wire"], weights=[0.50, 0.30, 0.20])[0] if tx_type == "PAYMENT_AMBIGUOUS"
                else random.choices(["Credit Card", "ACH", "Cheque"], weights=[0.55, 0.35, 0.10])[0]
            ),

            "is_suspicious": is_suspicious,
            "tx_type_internal": tx_type,
            "status": "PENDING_EXPERT" if is_suspicious else "AUTO_APPROVED",
            "emails_sent": 0,
            "validated_by": None,
            "expert_decision": None,
            "expert_note": "",
            **extra,
        }
        return tx

    def _generate_features(self, amount: float, is_fraud: bool, tx_type: str,
                           vel_risk: float, amount_z: float,
                           device_risk: float, loc_risk: float,
                           geo_risk: float, t_risk: float) -> list:
        feats = np.random.randn(self.n_features).astype(float)

        feats[0] = np.log1p(amount) / 15.0

        if tx_type == "PAYMENT_AMBIGUOUS":
            feats[1] = random.uniform(0.35, 0.65)
            feats[2] = random.uniform(0.30, 0.60)
            feats[3] = random.uniform(0.40, 0.70)
            feats[4] = random.uniform(0.40, 0.70)
            feats[5] = random.uniform(0.30, 0.60)
            feats[6] = t_risk
            feats[7] = 0.2
            feats[8] = min(amount_z / 10.0, 1.0)

        elif is_fraud:
            feats[1] = random.uniform(0.7, 1.0)
            feats[2] = vel_risk
            feats[3] = min(amount_z / 5.0, 1.0)
            feats[4] = device_risk
            feats[5] = loc_risk
            feats[6] = t_risk
            feats[7] = geo_risk
            feats[8] = 0.9 if "DEPOSIT" in tx_type else 0.5

        else:
            feats[1] = random.uniform(0.0, 0.3)
            feats[2] = vel_risk
            feats[3] = min(amount_z / 10.0, 0.4)
            feats[4] = 1.0 - device_risk
            feats[5] = random.uniform(0.0, 0.3)
            feats[6] = t_risk
            feats[7] = geo_risk
            feats[8] = 0.0

        return feats.tolist()

    def get_client_history(self, client_name: str, days: int = 30) -> list:
        history = []
        base = datetime.now() - timedelta(days=days)
        for _ in range(random.randint(5, 15)):
            date = base + timedelta(days=random.randint(0, days))
            is_fraud_h = random.random() < 0.035
            history.append({
                "date": date.strftime("%d/%m/%Y"),
                "amount": round(random.uniform(50, 3000), 2),
                "type": random.choice(["PAIEMENT Carte", "VIREMENT", "DÉPÔT"]),
                "is_fraud": is_fraud_h,
                "status": "FRAUDE" if is_fraud_h else "OK",
            })
        history.sort(key=lambda x: x["date"])
        return history