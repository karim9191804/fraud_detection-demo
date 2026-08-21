"""
Fraud Transaction Ingestion API — FastAPI + Kafka + JWT Auth
"""

import json
import logging
import math
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ── Runtime mode ─────────────────────────────────────────────────────────────
# RUNTIME_MODE: dev | staging | production
# In staging/production the JWT secret must be supplied via env var.
RUNTIME_MODE = os.getenv("RUNTIME_MODE", "dev").strip().lower()
if RUNTIME_MODE not in {"dev", "staging", "production"}:
    RUNTIME_MODE = "dev"

# ── Auth configuration ────────────────────────────────────────────────────────
_jwt_secret_env = os.getenv("JWT_SECRET_KEY", "")

if RUNTIME_MODE in {"staging", "production"}:
    if not _jwt_secret_env:
        raise RuntimeError(
            "JWT_SECRET_KEY environment variable must be set in staging/production mode.\n"
            "Generate one with: python -c \"import secrets; print(secrets.token_hex(32))\"\n"
            "Then export JWT_SECRET_KEY=<value> before starting the API."
        )
    JWT_SECRET_KEY = _jwt_secret_env
else:
    # dev only — explicit placeholder, never used in real traffic
    JWT_SECRET_KEY = _jwt_secret_env or "dev-only-secret-not-for-production"

JWT_ALGORITHM  = os.getenv("JWT_ALGORITHM", "HS256")
JWT_EXPIRE_MIN = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))
API_KEY        = os.getenv("FRAUD_API_KEY", "dev-api-key-change-in-production")

# Auth optionnelle en dev (AUTH_REQUIRED=false désactive la vérification JWT)
AUTH_REQUIRED  = os.getenv("AUTH_REQUIRED", "true").lower() == "true"

# ── Kafka configuration ───────────────────────────────────────────────────────
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_TOPIC     = os.getenv("KAFKA_TOPIC_TRANSACTIONS", "fraud.transactions")

# ── JWT helpers ───────────────────────────────────────────────────────────────

def _create_access_token(subject: str, expires_delta: Optional[timedelta] = None) -> str:
    try:
        from jose import jwt as _jwt
    except ImportError:
        raise RuntimeError("python-jose non installé. pip install python-jose[cryptography]")

    expire = datetime.now(timezone.utc) + (expires_delta or timedelta(minutes=JWT_EXPIRE_MIN))
    payload = {"sub": subject, "exp": expire, "iat": datetime.now(timezone.utc)}
    return _jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def _verify_token(token: str) -> dict:
    try:
        from jose import jwt as _jwt, JWTError
    except ImportError:
        raise RuntimeError("python-jose non installé. pip install python-jose[cryptography]")

    try:
        payload = _jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        return payload
    except JWTError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Token invalide ou expiré : {e}",
            headers={"WWW-Authenticate": "Bearer"},
        )


_bearer = HTTPBearer(auto_error=False)


async def require_auth(credentials: Optional[HTTPAuthorizationCredentials] = Security(_bearer)):
    """Dépendance FastAPI — vérifie le token JWT Bearer."""
    if not AUTH_REQUIRED:
        return {"sub": "dev", "auth": "disabled"}

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authorization header manquant (Bearer token requis)",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _verify_token(credentials.credentials)


# ── Feature enrichment ────────────────────────────────────────────────────────

def enrich_risk_fields(payload: dict) -> dict:
    tx = dict(payload)

    amount = float(tx.get("amount", tx.get("TransactionAmt", 0)) or 0)
    tx["amount"] = amount
    tx["TransactionAmt"] = amount

    velocity_alert = bool(tx.get("velocity_alert", False))
    impossible_geo = bool(tx.get("impossible_geo", False))

    tx["velocity_1h"]  = max(float(tx.get("velocity_1h", 0) or 0), 3.0 if velocity_alert else 0.0)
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
    tx["country_risk"]  = 1.0 if high_risk_location else float(tx.get("country_risk", 0) or 0)

    merchant = str(tx.get("merchant", "") or "").lower()
    tx["merchant_risk"] = 1.0 if any(x in merchant for x in [
        "crypto", "exchange", "casino", "betting", "offshore", "wire transfer"
    ]) else float(tx.get("merchant_risk", 0) or 0)

    return tx


# ── Kafka helper ──────────────────────────────────────────────────────────────

def build_producer():
    try:
        from kafka import KafkaProducer
    except ImportError as e:
        raise RuntimeError("kafka-python non installé. pip install kafka-python>=2.0.2") from e
    return KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda v: v.encode("utf-8") if isinstance(v, str) else v,
        # Durability: wait for all in-sync replicas before ack
        acks="all",
        retries=3,
        # Prevent out-of-order retries
        max_in_flight_requests_per_connection=1,
        # Compression reduces broker load
        compression_type="gzip",
        # Latency/throughput balance
        linger_ms=10,
        request_timeout_ms=30_000,
    )


# ── FastAPI app ───────────────────────────────────────────────────────────────
#
# Sprint 2 fix (latence d'ingestion) : le KafkaProducer utilisé par
# POST /transactions était auparavant recréé (build_producer()) puis
# fermé (producer.close()) à CHAQUE requête — chaque appel payait le coût
# complet de connexion/négociation de version/métadonnées avec le broker.
# Il est maintenant créé UNE SEULE FOIS au démarrage de l'application
# (via `lifespan`), réutilisé pour toutes les requêtes, et fermé
# proprement à l'arrêt. kafka-python's KafkaProducer.send() est
# thread-safe pour un usage concurrent (Starlette exécute les routes
# synchrones dans un threadpool), donc le partager entre requêtes est sûr.
# Le contrat de publication n'a pas changé : la réponse HTTP n'est
# envoyée qu'après future.get() (ack broker confirmé, acks="all").

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.kafka_producer = build_producer()
    try:
        yield
    finally:
        producer = getattr(app.state, "kafka_producer", None)
        if producer is not None:
            producer.close()


app = FastAPI(
    title="Fraud Detection Transaction API",
    version="2.0.0",
    description=(
        "API d'ingestion de transactions pour le système de détection de fraude/AML. "
        "Authentification via JWT Bearer token. "
        "Endpoint /auth/token pour obtenir un token à partir d'une API key."
    ),
    lifespan=lifespan,
)


def _json_safe(value: Any) -> Any:
    """Sprint 26 — remplace récursivement tout float non fini (nan/inf/-inf)
    par sa représentation texte. Starlette sérialise SES réponses avec
    `allow_nan=False` (JSON strict) — un float non fini n'importe où dans
    le corps d'une réponse (y compris le détail d'une erreur de validation,
    qui échoue ainsi que Pydantic échoue) provoque un 500 au lieu du code
    d'erreur attendu. Utilisé UNIQUEMENT pour construire la réponse
    d'erreur elle-même — ne touche jamais aux valeurs utilisées par le
    scoring (ce handler s'exécute avant que la route ne soit appelée,
    la transaction rejetée n'atteint jamais `create_transaction`)."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request: Request, exc: RequestValidationError):
    """Sprint 26 — voir `_json_safe` ci-dessus. Le handler par défaut de
    FastAPI échoue à sérialiser sa propre réponse 422 quand la valeur
    rejetée est nan/inf/-inf (reproduit et documenté dans
    SPRINT_26_REPORT.md §Partie A) — ce handler ne change RIEN au
    comportement de validation lui-même (mêmes erreurs, même code 422),
    seulement la sérialisation de leur détail."""
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": _json_safe(exc.errors())},
    )


# ── Schemas ───────────────────────────────────────────────────────────────────

# ── Whitelist champ extra ─────────────────────────────────────────────────────
# Seules ces clés sont acceptées via le champ `extra`.
# Toute clé hors whitelist déclenche un WARNING. Les clés dangereuses → HTTP 400.
_EXTRA_ALLOWED_KEYS: frozenset = frozenset({
    # Enrichissement temporel
    "hour", "is_weekend", "night_deep",
    # Enrichissement géographique / risque
    "distance_km", "country_risk", "merchant_risk",
    # Signaux device / compte
    "device_is_new", "device_new", "location_new",
    "client_id", "card_hash", "account_age_days",
    # Comportement
    "avg_tx_amount_30d", "n_tx_last_30d",
    # Scores précalculés (replay/test)
    "aml_score", "fraud_prob", "graph_score",
    # Champs IEEE-CIS additionnels
    "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20",
    # AML
    "fan_out", "fan_in", "is_cycle", "hub_score",
    # Métadonnées bancaires
    "branch_code", "channel", "currency", "exchange_rate",
})

# Regex : clé dangereuse si elle contient des caractères hors alphanum/underscore
# ou commence par __ (dunder Python)
_DANGEROUS_KEY_RE = re.compile(r"(^__|[^a-zA-Z0-9_])")


class TransactionIn(BaseModel):
    tx_id: Optional[str] = None
    transaction_id: Optional[str] = None
    # Sprint 26 — `gt=0` seul n'exclut pas les floats non finis : math.inf
    # satisfait `inf > 0` (donc passait la validation avant ce correctif),
    # tandis que nan/-inf étaient déjà rejetés par `gt=0` mais faisaient
    # ensuite planter la réponse d'erreur elle-même (voir le handler
    # `_validation_exception_handler` plus bas — Starlette sérialise ses
    # réponses avec `allow_nan=False`, donc TOUTE valeur non finie, y
    # compris dans le détail d'une erreur 422, provoque un 500). Preuve
    # de reproduction complète : SPRINT_26_REPORT.md §Partie A.
    # `allow_inf_nan=False` fait rejeter nan/inf/-inf par Pydantic-core
    # lui-même, de façon uniforme, AVANT tout traitement — voir
    # `_validation_exception_handler` pour la garantie que le 422 qui en
    # résulte reste lui-même sérialisable.
    amount: float = Field(..., gt=0, allow_inf_nan=False)
    card1: Optional[int] = None
    card2: Optional[int] = None
    card3: Optional[int] = None
    card5: Optional[int] = None
    addr1: Optional[int] = None
    addr2: Optional[int] = None
    C1:  Optional[float] = 0
    C2:  Optional[float] = 0
    C5:  Optional[float] = 0
    C11: Optional[float] = 0
    C13: Optional[float] = 0
    C14: Optional[float] = 0
    D1:  Optional[float] = 0
    D3:  Optional[float] = 0
    D4:  Optional[float] = 0
    D10: Optional[float] = 0
    D15: Optional[float] = 0
    velocity_alert: Optional[bool] = False
    impossible_geo: Optional[bool] = False
    velocity_1h:   Optional[float] = 0
    velocity_24h:  Optional[float] = 0
    ProductCD:     Optional[float] = 0
    card4:         Optional[float] = 0
    card6:         Optional[float] = 0
    email_match:   Optional[float] = 0
    dist1:         Optional[float] = -1
    dist2:         Optional[float] = -1
    is_deposit:    Optional[bool]  = False
    tx_type:       Optional[str]   = "payment"
    location:      Optional[str]   = "Tunis"
    merchant:      Optional[str]   = "API Transaction"
    device:        Optional[str]   = "API Client"
    client_name:   Optional[str]   = "Client API"
    account_id:    Optional[str]   = ""
    account_from:  Optional[str]   = None
    account_to:    Optional[str]   = None
    client_email:  Optional[str]   = ""
    TransactionDT: Optional[float] = None
    extra:         Optional[Dict[str, Any]] = None


class TokenRequest(BaseModel):
    api_key: str = Field(..., description="Clé API pour obtenir un JWT")


# ── Auth endpoints ────────────────────────────────────────────────────────────

@app.post("/auth/token", tags=["Auth"])
def get_token(body: TokenRequest):
    """
    Échange une API key contre un JWT Bearer token.
    Token valide {JWT_EXPIRE_MIN} minutes.
    """
    if body.api_key != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key invalide",
        )
    token = _create_access_token(subject="fraud-api-client")
    return {
        "access_token": token,
        "token_type":   "bearer",
        "expires_in":   JWT_EXPIRE_MIN * 60,
    }


# ── Health / Metrics ──────────────────────────────────────────────────────────

@app.get("/health", tags=["Ops"])
def health():
    from pathlib import Path
    models = {
        "fusion_bundle_aml":  Path("outputs/models/fusion_bundle_aml.pkl").exists(),
        "fusion_bundle_ieee": Path("outputs/models/fusion_bundle_v8_gnn.pkl").exists(),
        "gnn_aml":            Path("outputs/models/gnn_aml.pt").exists(),
    }
    kafka_ok = False
    try:
        from kafka import KafkaProducer as _KP
        p = _KP(bootstrap_servers=KAFKA_BOOTSTRAP,
                request_timeout_ms=2000, api_version_auto_timeout_ms=2000)
        p.close(timeout=1)
        kafka_ok = True
    except Exception:
        pass

    overall = "ok" if (all(models.values()) and kafka_ok) else "degraded"

    return {
        "status":                overall,
        "timestamp":             datetime.utcnow().isoformat() + "Z",
        "runtime_mode":          RUNTIME_MODE,
        "kafka_bootstrap":       KAFKA_BOOTSTRAP,
        "kafka_reachable":       kafka_ok,
        "topic":                 KAFKA_TOPIC,
        "models":                models,
        "auth_required":         AUTH_REQUIRED,
        "jwt_secret_configured": bool(JWT_SECRET_KEY and JWT_SECRET_KEY != "dev-only-secret-not-for-production"),
        "version":               "fraud-detection-v2.0-hybridgat",
    }



# ── In-process operational counters (reset on restart) ───────────────────────
_op_counters: dict = {
    "processed_transactions": 0,
    "blocked_count":          0,
    "review_count":           0,
    "allow_count":            0,
    "total_latency_ms":       0.0,
    "last_tx_id":             "",
}


def _record_decision(action: str, tx_id: str, latency_ms: float = 0.0) -> None:
    """Called by the scoring path to update operational counters."""
    _op_counters["processed_transactions"] += 1
    _op_counters["total_latency_ms"] += latency_ms
    _op_counters["last_tx_id"] = tx_id
    if action == "BLOCK":
        _op_counters["blocked_count"] += 1
    elif action == "REVIEW":
        _op_counters["review_count"] += 1
    else:
        _op_counters["allow_count"] += 1


@app.get("/metrics", tags=["Ops"])
def metrics():
    """Operational runtime metrics. Does NOT expose frozen research/paper metrics."""
    from pathlib import Path

    # ── Pipeline decision counters (written by fraud-pipeline via shared volume) ─
    pipeline = {}
    try:
        from src.production.counters import read as _cnt_read
        pipeline = _cnt_read()
    except Exception:
        pass

    # ── API-side ingestion counters (transactions successfully sent to Kafka) ──
    ingested = _op_counters["processed_transactions"]

    # Pipeline is the authoritative source for decision breakdown
    pipeline_processed = pipeline.get("processed_transactions", 0)

    models_loaded = {
        "fusion_bundle_aml":  Path("outputs/models/fusion_bundle_aml.pkl").exists(),
        "fusion_bundle_ieee": Path("outputs/models/fusion_bundle_v8_gnn.pkl").exists(),
        "gnn_aml":            Path("outputs/models/gnn_aml.pt").exists(),
        "xgboost_aml":        Path("outputs/models/xgboost_aml.json").exists(),
    }

    kafka_ok = False
    try:
        from kafka import KafkaProducer as _KP
        p = _KP(bootstrap_servers=KAFKA_BOOTSTRAP,
                request_timeout_ms=2000, api_version_auto_timeout_ms=2000)
        p.close(timeout=1)
        kafka_ok = True
    except Exception:
        pass

    return {
        # Pipeline-side decision counts (actual ALLOW/REVIEW/BLOCK from scoring)
        "processed_transactions": pipeline_processed,
        "allow_count":            pipeline.get("allow_count",  0),
        "review_count":           pipeline.get("review_count", 0),
        "block_count":            pipeline.get("block_count",  0),
        "average_latency_ms":     pipeline.get("average_latency_ms", 0.0),
        "last_processed_tx_id":   pipeline.get("last_tx_id", ""),
        "pipeline_counters_at":   pipeline.get("updated_at", ""),
        # Sprint 21 — visibilité du mécanisme de déduplication (Sprint 20)
        "duplicate_tx_count":            pipeline.get("duplicate_tx_count", 0),
        "conflicting_duplicate_count":   pipeline.get("conflicting_duplicate_count", 0),
        # Sprint 22 — visibilité des échecs internes de la vérification de
        # dédup (fail-open inchangé) + histogramme de latence à buckets fixes
        "dedup_lookup_failure_count":    pipeline.get("dedup_lookup_failure_count", 0),
        "process_latency_buckets_ms":    pipeline.get("latency_buckets_ms", {}),
        # API-side ingestion count (transactions accepted by API and sent to Kafka)
        "transactions_ingested":  ingested,
        "model_loaded_status":    models_loaded,
        "kafka_bootstrap":        KAFKA_BOOTSTRAP,
        "kafka_status":           "reachable" if kafka_ok else "unreachable",
        "timestamp":              datetime.utcnow().isoformat() + "Z",
        "api_version":            "fraud-detection-v2.0-hybridgat",
    }


# ── Transaction endpoint (protégé) ───────────────────────────────────────────

@app.post("/transaction", tags=["Transactions"], include_in_schema=False)
@app.post("/transactions", tags=["Transactions"])
def create_transaction(
    tx: TransactionIn,
    request: Request,
    _auth: dict = Depends(require_auth),
):
    """
    Soumet une transaction au pipeline de détection de fraude via Kafka.
    Requiert un JWT Bearer token (obtenu via /auth/token).
    """
    payload = tx.model_dump(exclude_none=True)

    tx_id = payload.get("tx_id") or payload.get("transaction_id") or f"API_{uuid.uuid4().hex[:12]}"
    payload["tx_id"]           = tx_id
    payload["transaction_id"]  = tx_id

    if "TransactionDT" not in payload or payload["TransactionDT"] is None:
        payload["TransactionDT"] = datetime.utcnow().timestamp()

    if payload.get("extra") and isinstance(payload["extra"], dict):
        extra = payload.pop("extra")
        dangerous = [k for k in extra if _DANGEROUS_KEY_RE.search(k)]
        if dangerous:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Champ extra : clés invalides refusées : {dangerous}",
            )
        unknown = [k for k in extra if k not in _EXTRA_ALLOWED_KEYS]
        if unknown:
            logger.warning(
                "extra contient des clés non reconnues (ignorées) : %s — tx_id=%s",
                unknown, tx_id,
            )
        for k in extra:
            if k in _EXTRA_ALLOWED_KEYS:
                payload[k] = extra[k]

    _t0 = time.perf_counter()
    try:
        payload = enrich_risk_fields(payload)
        # Producteur partagé, créé une fois au démarrage (lifespan) — voir
        # commentaire au-dessus de la définition de `app`. Ne pas recréer
        # ni fermer ici : sa durée de vie couvre toute la durée de l'app.
        producer = request.app.state.kafka_producer
        # Block until broker acknowledges (acks="all" set in build_producer).
        # Raises KafkaTimeoutError if broker does not ack within request_timeout_ms.
        future = producer.send(KAFKA_TOPIC, key=tx_id, value=payload)
        future.get(timeout=30)   # raises on broker error or timeout
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Kafka publish failed — transaction NOT accepted: {e}")
    _record_decision("ALLOW", tx_id, round((time.perf_counter() - _t0) * 1000, 2))

    return {
        "status":   "accepted",
        "tx_id":    tx_id,
        "topic":    KAFKA_TOPIC,
        "sent_at":  datetime.utcnow().isoformat() + "Z",
        "payload_preview": {
            "amount":       payload.get("amount"),
            "is_deposit":   payload.get("is_deposit", False),
            "location":     payload.get("location"),
            "merchant":     payload.get("merchant"),
            "account_from": payload.get("account_from"),
            "account_to":   payload.get("account_to"),
        },
    }


# ── Decision retrieval (Sprint 4) ────────────────────────────────────────────
#
# POST /transactions est fire-and-forget (publie sur Kafka et répond sans
# attendre le scoring, qui a lieu de façon asynchrone dans fraud-pipeline).
# Cet endpoint permet de relire la décision une fois qu'elle a été calculée
# et persistée par fraud-pipeline dans l'audit store partagé (SQLite par
# défaut, volume ./outputs monté par les deux conteneurs — voir
# src/production/audit_store.py). Si la décision n'est pas encore prête
# (transaction encore en cours de traitement, ou tx_id inconnu), retourne
# 404 — le client est censé réessayer (polling) après un court délai.

@app.get("/transactions/{tx_id}", tags=["Transactions"])
def get_transaction_decision(tx_id: str, _auth: dict = Depends(require_auth)):
    """
    Relit la décision d'une transaction déjà soumise via POST /transactions.
    Requiert un JWT Bearer token (même mécanisme que l'ingestion).
    """
    from src.production.audit_store import get_audit_store

    try:
        row = get_audit_store().get_by_tx_id(tx_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audit store query failed: {e}")

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Aucune décision trouvée pour tx_id={tx_id!r}. "
                "La transaction est peut-être encore en cours de traitement "
                "(réessayer dans quelques secondes) ou l'identifiant est inconnu."
            ),
        )

    # Sprint 7 — explication (si présente) stockée dans la colonne extra_json
    # déjà existante (voir src/production/audit_store.py). Les transactions
    # antérieures au Sprint 7 n'ont pas ce champ : extra_json vaut '{}' ou est
    # absent, explanation reste None — pas une erreur, pas de 404.
    explanation = None
    try:
        extra_raw = row.get("extra_json")
        if extra_raw:
            extra = extra_raw if isinstance(extra_raw, dict) else json.loads(extra_raw)
            explanation = extra.get("explanation")
    except Exception as e:
        logger.warning("Échec du parsing extra_json pour tx_id=%s: %s", tx_id, e)
        explanation = None

    response = {
        "tx_id":        row.get("tx_id"),
        "decision":     row.get("decision"),
        "action":       row.get("action"),
        "fraud_prob":   row.get("fraud_prob"),
        "amount":       row.get("amount"),
        "currency":     row.get("currency"),
        "gnn_prob":     row.get("gnn_prob"),
        "xgb_prob":     row.get("xgb_prob"),
        "lgbm_prob":    row.get("lgbm_prob"),
        "ml_scores": {
            "gnn":  row.get("gnn_prob"),
            "xgb":  row.get("xgb_prob"),
            "lgbm": row.get("lgbm_prob"),
        },
        "explanation":  explanation,
        "recorded_at":  row.get("recorded_at"),
    }

    # Sprint 26 — garde de lecture (Partie B). Un enregistrement persisté
    # AVANT le correctif de validation d'entrée (Partie A) peut contenir
    # une valeur non finie (ex. amount=inf, voir SPRINT_26_REPORT.md
    # §Partie B) — Starlette refuse de sérialiser toute réponse contenant
    # un float non fini (`allow_nan=False`), ce qui cassait cette route
    # de façon permanente pour l'enregistrement concerné. Ce correctif ne
    # modifie JAMAIS la donnée persistée en base (row/DB inchangés) —
    # seule la représentation JSON renvoyée est assainie, et l'anomalie
    # est journalisée explicitement plutôt que masquée silencieusement.
    _non_finite = [
        k for k, v in response.items()
        if isinstance(v, float) and not math.isfinite(v)
    ]
    if _non_finite:
        logger.warning(
            "tx_id=%s : valeur(s) non finie(s) détectée(s) dans "
            "l'enregistrement audit persisté (champs: %s) — probablement "
            "un enregistrement antérieur au correctif de validation "
            "d'entrée Sprint 26. Donnée persistée INCHANGÉE ; réponse "
            "JSON assainie (valeurs remplacées par leur représentation "
            "texte) pour rester servable.",
            tx_id, _non_finite,
        )
        response = _json_safe(response)

    return response
