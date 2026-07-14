"""
demo/send_10_transactions.py — Envoie 10 transactions variées via API JWT.

NOTE (public showcase repo): ce script est fourni à titre illustratif pour montrer
le format des requêtes et la variété des scénarios testés (paiements légitimes,
dépôts AML, fraude géo/vélocité). Il nécessite un déploiement du pipeline complet
(privé) pour fonctionner — il n'y a pas de serveur public à l'adresse par défaut.

Usage :
    python demo/send_10_transactions.py

Variables d'environnement :
    FRAUD_API_KEY  (depuis .env)
    API_HOST       (défaut: http://localhost:8000)
"""

import json
import os
import sys
import time

try:
    import requests
except ImportError:
    print("pip install requests")
    sys.exit(1)

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
except ImportError:
    pass

HOST    = os.getenv("API_HOST", "http://localhost:8000")
API_KEY = os.getenv("FRAUD_API_KEY", "")

TRANSACTIONS = [
    # 1 — Paiement légitime normal
    {"amount": 120.0,  "tx_type": "payment",  "location": "Tunis",
     "merchant": "Carrefour Tunis", "device": "iPhone 14",
     "account_from": "TN59-1001-0001", "account_to": "TN59-2001-0001",
     "velocity_1h": 1.0, "velocity_24h": 2.0,
     "velocity_alert": False, "impossible_geo": False},

    # 2 — Paiement montant moyen
    {"amount": 850.0,  "tx_type": "payment",  "location": "Sfax",
     "merchant": "BIAT ATM", "device": "Samsung Galaxy",
     "account_from": "TN59-1002-0001", "account_to": "TN59-2002-0001",
     "velocity_1h": 1.0, "velocity_24h": 3.0,
     "velocity_alert": False, "impossible_geo": False},

    # 3 — Dépôt normal sous seuil BCT
    {"amount": 3500.0, "tx_type": "deposit",  "is_deposit": True,
     "location": "Sousse", "merchant": "Banque Zitouna",
     "account_from": "CASH", "account_to": "TN59-3001-0001",
     "velocity_1h": 1.0, "velocity_24h": 1.0,
     "velocity_alert": False, "impossible_geo": False},

    # 4 — Paiement suspect : velocity élevée
    {"amount": 2200.0, "tx_type": "payment",  "location": "Tunis",
     "merchant": "Electronic Shop", "device": "Unknown Device",
     "account_from": "TN59-1004-0001", "account_to": "TN59-2004-0001",
     "velocity_1h": 8.0, "velocity_24h": 15.0,
     "velocity_alert": True, "impossible_geo": False,
     "extra": {"night_deep": 0, "country_risk": 0.1}},

    # 5 — Paiement fraude : geo impossible + nuit
    {"amount": 4800.0, "tx_type": "payment",  "location": "Dubai",
     "merchant": "Crypto Exchange", "device": "Unknown",
     "account_from": "TN59-1005-0001", "account_to": "TN59-9999-0001",
     "velocity_1h": 12.0, "velocity_24h": 22.0,
     "velocity_alert": True, "impossible_geo": True,
     "extra": {"night_deep": 1, "country_risk": 0.9, "distance_km": 3200.0}},

    # 6 — Dépôt AML structuré (proche seuil BCT 8000 TND)
    {"amount": 7850.0, "tx_type": "deposit",  "is_deposit": True,
     "location": "Tunis", "merchant": "STB Agence",
     "account_from": "CASH", "account_to": "TN59-4001-0001",
     "velocity_1h": 1.0, "velocity_24h": 2.0,
     "velocity_alert": False, "impossible_geo": False},

    # 7 — Paiement légitime haut montant
    {"amount": 12000.0, "tx_type": "payment", "location": "Tunis",
     "merchant": "Automobile Concessionnaire", "device": "Desktop Chrome",
     "account_from": "TN59-1007-0001", "account_to": "TN59-2007-0001",
     "velocity_1h": 1.0, "velocity_24h": 1.0,
     "velocity_alert": False, "impossible_geo": False},

    # 8 — Transfert international suspect
    {"amount": 9500.0, "tx_type": "payment",  "location": "Moscou",
     "merchant": "Wire Transfer", "device": "VPN Client",
     "account_from": "TN59-1008-0001", "account_to": "TN59-9998-0002",
     "velocity_1h": 3.0, "velocity_24h": 5.0,
     "velocity_alert": False, "impossible_geo": True,
     "extra": {"country_risk": 0.85, "merchant_risk": 0.9}},

    # 9 — Paiement e-commerce normal
    {"amount": 340.0,  "tx_type": "payment",  "location": "Ariana",
     "merchant": "Jumia Tunisia", "device": "Firefox Mobile",
     "account_from": "TN59-1009-0001", "account_to": "TN59-2009-0001",
     "velocity_1h": 2.0, "velocity_24h": 4.0,
     "velocity_alert": False, "impossible_geo": False},

    # 10 — Dépôt montant élevé (au-dessus seuil BCT 30000 TND)
    {"amount": 32000.0, "tx_type": "deposit", "is_deposit": True,
     "location": "Tunis", "merchant": "Amen Bank Siège",
     "account_from": "CASH", "account_to": "TN59-5001-0001",
     "velocity_1h": 1.0, "velocity_24h": 1.0,
     "velocity_alert": False, "impossible_geo": False},
]


def get_token(api_key: str) -> str:
    resp = requests.post(f"{HOST}/auth/token",
                         json={"api_key": api_key}, timeout=10)
    if resp.status_code != 200:
        print(f"ERREUR auth: {resp.status_code} — {resp.text}")
        sys.exit(1)
    return resp.json()["access_token"]


def main():
    if not API_KEY:
        print("ERREUR: FRAUD_API_KEY non défini")
        sys.exit(1)

    print(f"\n=== Sprint 2 — 10 Transactions Test ===")
    print(f"API: {HOST}\n")

    token = get_token(API_KEY)
    print(f"Token JWT obtenu ({len(token)} chars)\n")

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    results   = []
    tx_ids    = []
    errors    = []

    for i, tx in enumerate(TRANSACTIONS, 1):
        try:
            resp = requests.post(f"{HOST}/transactions",
                                 headers=headers, json=tx, timeout=30)
            if resp.status_code == 200:
                data  = resp.json()
                tx_id = data.get("tx_id", "?")
                tx_ids.append(tx_id)
                results.append(("PASS", i, tx["amount"], tx["tx_type"], tx_id))
                print(f"  TX {i:2d} [{tx['tx_type']:8s}] {tx['amount']:8.1f} TND → ACCEPTED  tx_id={tx_id}")
            else:
                errors.append((i, resp.status_code, resp.text[:100]))
                results.append(("FAIL", i, tx["amount"], tx["tx_type"], f"HTTP {resp.status_code}"))
                print(f"  TX {i:2d} [{tx['tx_type']:8s}] {tx['amount']:8.1f} TND → ERREUR {resp.status_code}: {resp.text[:80]}")
        except Exception as e:
            errors.append((i, 0, str(e)))
            results.append(("FAIL", i, tx["amount"], tx["tx_type"], str(e)[:60]))
            print(f"  TX {i:2d} → EXCEPTION: {e}")

        time.sleep(0.3)  # 0.3s entre transactions (< 2 tx/s rate limit Kafka)

    n_pass = sum(1 for r in results if r[0] == "PASS")
    n_fail = len(results) - n_pass

    print(f"\n{'='*50}")
    print(f"Résultat : {n_pass}/10 PASS, {n_fail}/10 FAIL")
    print(f"tx_ids envoyés : {tx_ids}")

    if errors:
        print(f"\nErreurs :")
        for tx_num, code, msg in errors:
            print(f"  TX {tx_num}: HTTP {code} — {msg}")

    return n_pass, n_fail, tx_ids


if __name__ == "__main__":
    n_pass, n_fail, tx_ids = main()
    sys.exit(0 if n_fail == 0 else 1)
