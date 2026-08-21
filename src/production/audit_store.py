"""
Audit Store — trace réglementaire immuable de toutes les décisions.

Exigences conformité (BCT/CTAF, ACPR, FinCEN) :
  - Chaque décision de scoring doit être tracée avec son contexte complet
  - Traçabilité pour audit externe (5–7 ans de rétention selon pays)
  - Export CSV/JSON pour rapports STR/SAR/CTR

Backends supportés :
  - PostgreSQL (production bancaire)  → via psycopg2
  - SQLite     (dev / fallback)       → stdlib, aucune dépendance
  - InMemory   (tests)

Variables d'environnement :
    AUDIT_BACKEND     = postgres | sqlite | memory  (défaut: sqlite)
    POSTGRES_DSN      = postgresql://user:pwd@host:5432/fraud_db
    SQLITE_AUDIT_PATH = outputs/audit/decisions.db

Usage:
    store = get_audit_store()
    store.record(tx_id, amount, currency, country, fraud_prob,
                 decision, action, model_details)
    rows = store.query_suspicious(min_prob=0.5, limit=100)
"""

import json
import logging
import os
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

AUDIT_BACKEND     = os.getenv("AUDIT_BACKEND", "sqlite")
POSTGRES_DSN      = os.getenv("POSTGRES_DSN", "")
SQLITE_AUDIT_PATH = Path(os.getenv("SQLITE_AUDIT_PATH", "outputs/audit/decisions.db"))

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS audit_decisions (
    id              SERIAL PRIMARY KEY,
    tx_id           TEXT NOT NULL,
    recorded_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    amount          REAL,
    currency        TEXT,
    country         TEXT,
    fraud_prob      REAL NOT NULL,
    decision        TEXT NOT NULL,
    action          TEXT NOT NULL,
    aml_pattern     TEXT,
    ensemble_context TEXT,
    gnn_prob        REAL,
    xgb_prob        REAL,
    lgbm_prob       REAL,
    gnn_weight      REAL,
    xgb_weight      REAL,
    lgbm_weight     REAL,
    routing_tier    TEXT,
    regulator       TEXT,
    bct_note        TEXT,
    model_version   TEXT,
    extra_json      TEXT
);
CREATE INDEX IF NOT EXISTS idx_tx_id ON audit_decisions(tx_id);
CREATE INDEX IF NOT EXISTS idx_recorded_at ON audit_decisions(recorded_at);
CREATE INDEX IF NOT EXISTS idx_fraud_prob ON audit_decisions(fraud_prob);
CREATE INDEX IF NOT EXISTS idx_action ON audit_decisions(action);
"""

# SQLite : SERIAL→AUTOINCREMENT, TIMESTAMPTZ→TEXT, NOW()→CURRENT_TIMESTAMP
_CREATE_TABLE_SQLITE = _CREATE_TABLE_SQL.replace(
    "SERIAL PRIMARY KEY",
    "INTEGER PRIMARY KEY AUTOINCREMENT",
).replace("TIMESTAMPTZ", "TEXT"
).replace("DEFAULT NOW()", "DEFAULT CURRENT_TIMESTAMP")


# ── Interface abstraite ───────────────────────────────────────────────────────

class AuditStore(ABC):
    @abstractmethod
    def record(
        self,
        tx_id:            str,
        amount:           float,
        currency:         str,
        country:          str,
        fraud_prob:       float,
        decision:         str,
        action:           str,
        aml_pattern:      str = "UNKNOWN",
        ensemble_context: str = "",
        gnn_prob:         float = 0.0,
        xgb_prob:         float = 0.0,
        lgbm_prob:        float = 0.0,
        gnn_weight:       float = 0.0,
        xgb_weight:       float = 0.0,
        lgbm_weight:      float = 0.0,
        routing_tier:     str = "FULL",
        regulator:        str = "",
        bct_note:         str = "",
        model_version:    str = "v2.0",
        extra:            Optional[dict] = None,
    ) -> None: ...

    @abstractmethod
    def get_by_tx_id(self, tx_id: str) -> Optional[dict]: ...

    @abstractmethod
    def query_suspicious(self, min_prob: float = 0.5, limit: int = 100) -> list[dict]: ...

    @abstractmethod
    def count_by_action(self, since_hours: int = 24) -> dict: ...

    @abstractmethod
    def export_str_candidates(self, country: str = "TN",
                               min_amount: float = 8000, limit: int = 500) -> list[dict]: ...


# ── Implémentation mémoire (tests) ────────────────────────────────────────────

class InMemoryAuditStore(AuditStore):
    def __init__(self):
        self._rows: list[dict] = []
        logger.info("AuditStore: mode mémoire (non persistant)")

    def record(self, tx_id, amount, currency, country, fraud_prob, decision, action,
               aml_pattern="UNKNOWN", ensemble_context="", gnn_prob=0.0,
               xgb_prob=0.0, lgbm_prob=0.0, gnn_weight=0.0, xgb_weight=0.0,
               lgbm_weight=0.0, routing_tier="FULL", regulator="", bct_note="",
               model_version="v2.0", extra=None):
        self._rows.append({
            "tx_id": tx_id, "recorded_at": datetime.now(timezone.utc).isoformat(),
            "amount": amount, "currency": currency, "country": country,
            "fraud_prob": fraud_prob, "decision": decision, "action": action,
            "aml_pattern": aml_pattern, "ensemble_context": ensemble_context,
            "gnn_prob": gnn_prob, "xgb_prob": xgb_prob, "lgbm_prob": lgbm_prob,
            "routing_tier": routing_tier, "regulator": regulator, "bct_note": bct_note,
            # Sprint 7 — `extra` était accepté mais jamais stocké ici (bug
            # pré-existant ; SQLite/PostgreSQL le stockaient déjà via
            # extra_json). Corrigé pour permettre l'explicabilité en mémoire.
            "extra_json": json.dumps(extra or {}),
        })

    def get_by_tx_id(self, tx_id: str) -> Optional[dict]:
        matches = [r for r in self._rows if r["tx_id"] == tx_id]
        return matches[-1] if matches else None

    def query_suspicious(self, min_prob=0.5, limit=100):
        rows = [r for r in self._rows if r["fraud_prob"] >= min_prob]
        return sorted(rows, key=lambda x: x["fraud_prob"], reverse=True)[:limit]

    def count_by_action(self, since_hours=24):
        from collections import Counter
        return dict(Counter(r["action"] for r in self._rows))

    def export_str_candidates(self, country="TN", min_amount=8000, limit=500):
        return [
            r for r in self._rows
            if r.get("country") == country
            and float(r.get("amount", 0)) >= min_amount
            and r.get("action") in ("BLOCK", "COMPLIANCE_REVIEW")
        ][:limit]


# ── Implémentation SQLite ─────────────────────────────────────────────────────

class SQLiteAuditStore(AuditStore):
    def __init__(self, db_path: Path = SQLITE_AUDIT_PATH):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._path = db_path
        # Sprint 25 — connexion persistante réutilisée entre appels (au
        # lieu d'une nouvelle sqlite3.connect() par opération, identifié
        # comme facteur causal majeur du coût audit_persistence/dedup au
        # Sprint 24 §18, confirmé et quantifié au Sprint 25 §Phase 2).
        # `_lock` sérialise l'accès à cette connexion partagée entre
        # threads DE CE PROCESS (fraud_api et fraud_pipeline restent des
        # process séparés, chacun avec sa propre connexion — le
        # verrouillage/isolation entre process reste géré nativement par
        # SQLite, inchangé par cette optimisation). `timeout=30.0` donne
        # à SQLite une marge d'attente avant SQLITE_BUSY en cas de
        # contention inter-process sur le fichier partagé (bind mount
        # partagé entre fraud_api/fraud_pipeline/fraud_dashboard).
        self._lock = threading.Lock()
        self._persistent_conn = None
        self._init_db()
        logger.info("AuditStore: SQLite @ %s (connexion persistante)", db_path)

    def _conn(self):
        if self._persistent_conn is None:
            conn = sqlite3.connect(str(self._path), check_same_thread=False, timeout=30.0)
            conn.row_factory = sqlite3.Row
            self._persistent_conn = conn
        return self._persistent_conn

    def close(self) -> None:
        """Ferme proprement le store (utile pour les tests et le cleanup)."""
        with self._lock:
            if self._persistent_conn is not None:
                try:
                    self._persistent_conn.close()
                except Exception:
                    pass
                self._persistent_conn = None

    def _init_db(self):
        with self._lock, self._conn() as conn:
            for stmt in _CREATE_TABLE_SQLITE.strip().split(";"):
                s = stmt.strip()
                if s:
                    conn.execute(s)

    def record(self, tx_id, amount, currency, country, fraud_prob, decision, action,
               aml_pattern="UNKNOWN", ensemble_context="", gnn_prob=0.0,
               xgb_prob=0.0, lgbm_prob=0.0, gnn_weight=0.0, xgb_weight=0.0,
               lgbm_weight=0.0, routing_tier="FULL", regulator="", bct_note="",
               model_version="v2.0", extra=None):
        with self._lock, self._conn() as conn:
            conn.execute("""
                INSERT INTO audit_decisions
                  (tx_id, recorded_at, amount, currency, country,
                   fraud_prob, decision, action, aml_pattern, ensemble_context,
                   gnn_prob, xgb_prob, lgbm_prob, gnn_weight, xgb_weight, lgbm_weight,
                   routing_tier, regulator, bct_note, model_version, extra_json)
                VALUES (?,?,?,?,?, ?,?,?,?,?, ?,?,?,?,?,?, ?,?,?,?,?)
            """, (
                tx_id, datetime.now(timezone.utc).isoformat(),
                amount, currency, country,
                round(fraud_prob, 6), decision, action, aml_pattern, ensemble_context,
                round(gnn_prob, 6), round(xgb_prob, 6), round(lgbm_prob, 6),
                round(gnn_weight, 4), round(xgb_weight, 4), round(lgbm_weight, 4),
                routing_tier, regulator, bct_note, model_version,
                json.dumps(extra or {}),
            ))

    def get_by_tx_id(self, tx_id: str) -> Optional[dict]:
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM audit_decisions WHERE tx_id = ? "
                "ORDER BY id DESC LIMIT 1",
                (tx_id,),
            ).fetchone()
        return dict(row) if row else None

    def query_suspicious(self, min_prob=0.5, limit=100):
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_decisions WHERE fraud_prob >= ? "
                "ORDER BY fraud_prob DESC LIMIT ?",
                (min_prob, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def count_by_action(self, since_hours=24):
        cutoff = datetime.now(timezone.utc).timestamp() - since_hours * 3600
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT action, COUNT(*) as cnt FROM audit_decisions "
                "WHERE recorded_at > datetime(?, 'unixepoch') GROUP BY action",
                (cutoff,),
            ).fetchall()
        return {r["action"]: r["cnt"] for r in rows}

    def export_str_candidates(self, country="TN", min_amount=8000, limit=500):
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_decisions "
                "WHERE country=? AND amount>=? AND action IN ('BLOCK','COMPLIANCE_REVIEW') "
                "ORDER BY recorded_at DESC LIMIT ?",
                (country, min_amount, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def export_csv(self, output_path: Path, since_hours: int = 24 * 30) -> int:
        import csv
        cutoff = datetime.now(timezone.utc).timestamp() - since_hours * 3600
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_decisions WHERE recorded_at > datetime(?, 'unixepoch') "
                "ORDER BY recorded_at DESC",
                (cutoff,),
            ).fetchall()
        if not rows:
            return 0
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows([dict(r) for r in rows])
        logger.info("Exported %d audit rows → %s", len(rows), output_path)
        return len(rows)


# ── Implémentation PostgreSQL ─────────────────────────────────────────────────

class PostgreSQLAuditStore(AuditStore):
    def __init__(self, dsn: str):
        import psycopg2
        import psycopg2.pool
        self._pool = psycopg2.pool.ThreadedConnectionPool(1, 10, dsn)
        self._init_db()
        logger.info("AuditStore: PostgreSQL connecté")

    def _conn(self):
        return self._pool.getconn()

    def _release(self, conn):
        self._pool.putconn(conn)

    def _init_db(self):
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(_CREATE_TABLE_SQL)
            conn.commit()
        finally:
            self._release(conn)

    def record(self, tx_id, amount, currency, country, fraud_prob, decision, action,
               aml_pattern="UNKNOWN", ensemble_context="", gnn_prob=0.0,
               xgb_prob=0.0, lgbm_prob=0.0, gnn_weight=0.0, xgb_weight=0.0,
               lgbm_weight=0.0, routing_tier="FULL", regulator="", bct_note="",
               model_version="v2.0", extra=None):
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO audit_decisions
                      (tx_id, recorded_at, amount, currency, country,
                       fraud_prob, decision, action, aml_pattern, ensemble_context,
                       gnn_prob, xgb_prob, lgbm_prob, gnn_weight, xgb_weight, lgbm_weight,
                       routing_tier, regulator, bct_note, model_version, extra_json)
                    VALUES (%s,%s,%s,%s,%s, %s,%s,%s,%s,%s, %s,%s,%s,%s,%s,%s, %s,%s,%s,%s,%s)
                """, (
                    tx_id, datetime.now(timezone.utc),
                    amount, currency, country,
                    round(fraud_prob, 6), decision, action, aml_pattern, ensemble_context,
                    gnn_prob, xgb_prob, lgbm_prob, gnn_weight, xgb_weight, lgbm_weight,
                    routing_tier, regulator, bct_note, model_version,
                    json.dumps(extra or {}),
                ))
            conn.commit()
        finally:
            self._release(conn)

    def get_by_tx_id(self, tx_id: str) -> Optional[dict]:
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM audit_decisions WHERE tx_id = %s "
                    "ORDER BY id DESC LIMIT 1",
                    (tx_id,),
                )
                row = cur.fetchone()
                if row is None:
                    return None
                cols = [d[0] for d in cur.description]
                return dict(zip(cols, row))
        finally:
            self._release(conn)

    def query_suspicious(self, min_prob=0.5, limit=100):
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM audit_decisions WHERE fraud_prob >= %s "
                    "ORDER BY fraud_prob DESC LIMIT %s",
                    (min_prob, limit),
                )
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]
        finally:
            self._release(conn)

    def count_by_action(self, since_hours=24):
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT action, COUNT(*) FROM audit_decisions "
                    "WHERE recorded_at > NOW() - INTERVAL '%s hours' GROUP BY action",
                    (since_hours,),
                )
                return {row[0]: row[1] for row in cur.fetchall()}
        finally:
            self._release(conn)

    def export_str_candidates(self, country="TN", min_amount=8000, limit=500):
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM audit_decisions "
                    "WHERE country=%s AND amount>=%s AND action IN ('BLOCK','COMPLIANCE_REVIEW') "
                    "ORDER BY recorded_at DESC LIMIT %s",
                    (country, min_amount, limit),
                )
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]
        finally:
            self._release(conn)


# ── Factory ───────────────────────────────────────────────────────────────────

_audit_instance: Optional[AuditStore] = None


def get_audit_store() -> AuditStore:
    """Retourne le store audit singleton selon AUDIT_BACKEND."""
    global _audit_instance
    if _audit_instance is not None:
        return _audit_instance

    backend = AUDIT_BACKEND.lower()

    if backend == "postgres" and POSTGRES_DSN:
        try:
            _audit_instance = PostgreSQLAuditStore(POSTGRES_DSN)
            return _audit_instance
        except Exception as e:
            logger.warning("PostgreSQL indisponible (%s) — bascule SQLite", e)

    if backend in ("postgres", "sqlite"):
        try:
            _audit_instance = SQLiteAuditStore()
            return _audit_instance
        except Exception as e:
            logger.warning("SQLite indisponible (%s) — bascule mémoire", e)

    _audit_instance = InMemoryAuditStore()
    return _audit_instance


def reset_audit_store() -> None:
    global _audit_instance
    _audit_instance = None
