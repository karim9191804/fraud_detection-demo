"""
demo/get_demo_token.py — Obtenir un JWT de démonstration et afficher les curl examples.

NOTE (public showcase repo): ce script est fourni à titre illustratif pour montrer
comment un client interagit avec l'API (auth JWT, endpoints, format des requêtes).
Il nécessite un déploiement du pipeline complet (privé) pour fonctionner — il n'y a
pas de serveur public à l'adresse par défaut ci-dessous.

Usage :
    python demo/get_demo_token.py [--host http://localhost:8000] [--api-key <key>]

Variables d'environnement lues si --api-key absent :
    FRAUD_API_KEY (depuis .env ou export)
"""

import argparse
import json
import os
import sys

try:
    import requests
except ImportError:
    print("ERREUR : 'requests' non installé. Lancer : pip install requests")
    sys.exit(1)


def get_token(host: str, api_key: str) -> str:
    url = f"{host}/auth/token"
    resp = requests.post(url, json={"api_key": api_key}, timeout=10)
    if resp.status_code == 401:
        print(f"ERREUR 401 : API key invalide.\n{resp.text}")
        sys.exit(1)
    resp.raise_for_status()
    data = resp.json()
    return data["access_token"], data.get("expires_in", 3600)


def check_health(host: str) -> None:
    try:
        resp = requests.get(f"{host}/health", timeout=5)
        health = resp.json()
        status = health.get("status", "?")
        symbol = "OK" if status == "ok" else "DEGRADED"
        print(f"  /health → {symbol} (runtime_mode={health.get('runtime_mode')},"
              f" kafka={health.get('kafka_reachable')},"
              f" auth_required={health.get('auth_required')})")
    except Exception as e:
        print(f"  /health → injoignable ({e})")


def main():
    parser = argparse.ArgumentParser(description="Obtenir un JWT de démonstration")
    parser.add_argument("--host",    default=os.getenv("API_HOST", "http://localhost:8000"))
    parser.add_argument("--api-key", default=os.getenv("FRAUD_API_KEY", ""))
    args = parser.parse_args()

    if not args.api_key:
        print("ERREUR : FRAUD_API_KEY non défini.\n"
              "  Option 1 : export FRAUD_API_KEY=<valeur-depuis-.env>\n"
              "  Option 2 : python demo/get_demo_token.py --api-key <valeur>")
        sys.exit(1)

    print(f"\n=== Fraud Detection — JWT Demo Flow ===")
    print(f"  API : {args.host}")
    print()

    print("[1] Health check...")
    check_health(args.host)

    print("\n[2] Obtention du token JWT...")
    token, expires_in = get_token(args.host, args.api_key)
    print(f"  Token obtenu (expires_in={expires_in}s)")
    print(f"\n  BEARER TOKEN :\n  {token}\n")

    print("=" * 70)
    print("CURL EXAMPLES — copier-coller directement\n")

    print("# 1. Health (sans auth)")
    print(f'curl -s {args.host}/health | python -m json.tool\n')

    print("# 2. Obtenir un token")
    print(f'curl -s -X POST {args.host}/auth/token \\')
    print(f'  -H "Content-Type: application/json" \\')
    print(f'  -d \'{{"api_key": "<FRAUD_API_KEY>"}}\' | python -m json.tool\n')

    print("# 3. Transaction légitime (paiement standard)")
    tx_legit = json.dumps({
        "amount": 150.00, "tx_type": "payment",
        "location": "Tunis", "merchant": "Carrefour Tunis",
        "device": "iPhone 14", "client_name": "Ahmed Ben Ali",
        "account_from": "TN59-1234-5678", "account_to": "TN59-8765-4321",
        "velocity_1h": 1.0, "velocity_24h": 3.0,
        "velocity_alert": False, "impossible_geo": False,
    })
    print(f'curl -s -X POST {args.host}/transactions \\')
    print(f'  -H "Authorization: Bearer {token[:40]}..." \\')
    print(f'  -H "Content-Type: application/json" \\')
    print(f"  -d '{tx_legit}' | python -m json.tool\n")

    print("# 4. Transaction suspecte (velocity élevée + nuit + géo impossible)")
    tx_fraud = json.dumps({
        "amount": 4500.00, "tx_type": "payment",
        "location": "Dubai", "merchant": "Crypto Exchange",
        "device": "Unknown Device", "client_name": "Test Client",
        "account_from": "TN59-1234-5678", "account_to": "TN59-9999-0001",
        "velocity_1h": 12.0, "velocity_24h": 25.0,
        "velocity_alert": True, "impossible_geo": True,
        "extra": {"night_deep": 1, "country_risk": 0.9, "distance_km": 3200.0},
    })
    print(f'curl -s -X POST {args.host}/transactions \\')
    print(f'  -H "Authorization: Bearer {token[:40]}..." \\')
    print(f'  -H "Content-Type: application/json" \\')
    print(f"  -d '{tx_fraud}' | python -m json.tool\n")

    print("# 5. Dépôt AML structuré (sous seuil BCT)")
    tx_aml = json.dumps({
        "amount": 7800.00, "tx_type": "deposit", "is_deposit": True,
        "location": "Sfax", "merchant": "Banque Zitouna",
        "device": "Agence", "client_name": "Societe XYZ",
        "account_from": "CASH", "account_to": "TN59-5555-1234",
        "velocity_1h": 1.0, "velocity_24h": 2.0,
        "velocity_alert": False, "impossible_geo": False,
    })
    print(f'curl -s -X POST {args.host}/transactions \\')
    print(f'  -H "Authorization: Bearer {token[:40]}..." \\')
    print(f'  -H "Content-Type: application/json" \\')
    print(f"  -d '{tx_aml}' | python -m json.tool\n")

    print("# 6. Sans token → doit retourner 401")
    print(f'curl -s -X POST {args.host}/transactions \\')
    print(f'  -H "Content-Type: application/json" \\')
    print(f'  -d \'{{"amount": 100}}\'\n')

    print("=" * 70)
    print(f"Token complet (pour export) :\nexport DEMO_TOKEN='{token}'")
    print()


if __name__ == "__main__":
    main()
