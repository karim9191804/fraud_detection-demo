"""
Redis Account History Store — production infrastructure.

Remplace les dicts Python en mémoire (self._from_acc, self._to_acc_srcs)
par Redis pour permettre :
  - Partage d'état entre plusieurs workers (horizontal scaling)
  - Persistance redémarrage serveur
  - TTL automatique sur les comptes inactifs (GDPR compliance)

Fallback automatique vers InMemoryStore si Redis indisponible.

Usage:
    store = get_account_store()           # auto-détecte Redis ou mémoire
    store.add_tx(from_acc, to_acc, amt)   # met à jour l'historique
    hist = store.get_src_history(from_acc)
    srcs = store.get_dest_sources(to_acc)
"""

import json
import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB   = int(os.getenv("REDIS_DB", "0"))
REDIS_TTL  = int(os.getenv("REDIS_ACCOUNT_TTL", str(7 * 24 * 3600)))  # 7 jours

# Préfixes de clé Redis
_KEY_SRC   = "fraud:src:"   # {account} → {dests, amts, cnt}
_KEY_DEST  = "fraud:dst:"   # {account} → set of sources
_KEY_DESTS = "fraud:all_dests"  # set global des comptes destinataires


# ── Interface abstraite ───────────────────────────────────────────────────────

class AccountStore(ABC):
    @abstractmethod
    def add_tx(self, from_acc: str, to_acc: str, amt: float) -> None: ...

    @abstractmethod
    def get_src_history(self, from_acc: str) -> dict: ...

    @abstractmethod
    def get_dest_sources(self, to_acc: str) -> set: ...

    @abstractmethod
    def is_cycle_node(self, from_acc: str) -> bool: ...

    def compute_features(self, from_acc: str, to_acc: str, amt: float) -> dict:
        """Calcule les features structurelles depuis l'historique."""
        hist   = self.get_src_history(from_acc)
        fan_out = float(len(hist.get("dests", set())))
        fan_in  = float(len(self.get_dest_sources(to_acc)))
        velocity = float(hist.get("cnt", 0))

        amts = hist.get("amts", [])
        if amts:
            mu    = float(np.mean(amts))
            sigma = float(np.std(amts)) + 1e-9
            amt_z = float(np.clip((amt - mu) / sigma, -5, 5))
        else:
            amt_z = 0.0

        is_cycle = 1.0 if self.is_cycle_node(from_acc) else 0.0

        return {
            "fan_out":     fan_out,
            "fan_in":      fan_in,
            "velocity":    velocity,
            "amt_zscore":  amt_z,
            "is_cycle":    is_cycle,
            "log_fan_out": float(np.log1p(fan_out)),
            "log_fan_in":  float(np.log1p(fan_in)),
            "log_velocity": float(np.log1p(velocity)),
        }


# ── Implémentation mémoire (fallback) ─────────────────────────────────────────

class InMemoryStore(AccountStore):
    def __init__(self, max_amts: int = 50):
        self._from_acc:    dict[str, dict]  = {}
        self._to_acc_srcs: dict[str, set]   = {}
        self._all_dests:   set[str]         = set()
        self._max_amts = max_amts
        logger.info("AccountStore: mode mémoire (Redis indisponible)")

    def add_tx(self, from_acc: str, to_acc: str, amt: float) -> None:
        hist = self._from_acc.get(from_acc, {"dests": set(), "amts": [], "cnt": 0})
        hist["dests"].add(to_acc)
        hist["amts"]  = (hist["amts"] + [amt])[-self._max_amts:]
        hist["cnt"]  += 1
        self._from_acc[from_acc] = hist

        srcs = self._to_acc_srcs.get(to_acc, set())
        srcs.add(from_acc)
        self._to_acc_srcs[to_acc] = srcs
        self._all_dests.add(to_acc)

    def get_src_history(self, from_acc: str) -> dict:
        h = self._from_acc.get(from_acc, {"dests": set(), "amts": [], "cnt": 0})
        return {"dests": set(h["dests"]), "amts": list(h["amts"]), "cnt": h["cnt"]}

    def get_dest_sources(self, to_acc: str) -> set:
        return set(self._to_acc_srcs.get(to_acc, set()))

    def is_cycle_node(self, from_acc: str) -> bool:
        return from_acc in self._all_dests


# ── Implémentation Redis ───────────────────────────────────────────────────────

class RedisStore(AccountStore):
    def __init__(self, host: str, port: int, db: int, ttl: int = REDIS_TTL,
                 max_amts: int = 50):
        import redis
        self._r      = redis.Redis(host=host, port=port, db=db, decode_responses=True,
                                   socket_timeout=1.0, socket_connect_timeout=1.0)
        self._r.ping()  # lève ConnectionError si Redis est down
        self._ttl    = ttl
        self._max_amts = max_amts
        logger.info("AccountStore: Redis connecté %s:%d db=%d TTL=%ds", host, port, db, ttl)

    def add_tx(self, from_acc: str, to_acc: str, amt: float) -> None:
        pipe = self._r.pipeline(transaction=False)

        src_key  = _KEY_SRC  + from_acc
        dest_key = _KEY_DEST + to_acc

        # Lecture état courant
        raw = self._r.get(src_key)
        if raw:
            hist = json.loads(raw)
            hist["dests"] = list(set(hist.get("dests", [])) | {to_acc})
            hist["amts"]  = (hist.get("amts", []) + [amt])[-self._max_amts:]
            hist["cnt"]   = hist.get("cnt", 0) + 1
        else:
            hist = {"dests": [to_acc], "amts": [amt], "cnt": 1}

        pipe.setex(src_key,  self._ttl, json.dumps(hist))
        pipe.sadd(dest_key, from_acc)
        pipe.expire(dest_key, self._ttl)
        pipe.sadd(_KEY_DESTS, to_acc)
        pipe.execute()

    def get_src_history(self, from_acc: str) -> dict:
        raw = self._r.get(_KEY_SRC + from_acc)
        if not raw:
            return {"dests": set(), "amts": [], "cnt": 0}
        h = json.loads(raw)
        return {"dests": set(h.get("dests", [])), "amts": h.get("amts", []), "cnt": h.get("cnt", 0)}

    def get_dest_sources(self, to_acc: str) -> set:
        return set(self._r.smembers(_KEY_DEST + to_acc) or set())

    def is_cycle_node(self, from_acc: str) -> bool:
        return bool(self._r.sismember(_KEY_DESTS, from_acc))

    def flush_all(self) -> None:
        """Vide toutes les clés fraud: (ATTENTION — irréversible)."""
        keys = self._r.keys("fraud:*")
        if keys:
            self._r.delete(*keys)
        logger.warning("RedisStore: %d clés supprimées", len(keys))

    def stats(self) -> dict:
        n_src   = len(self._r.keys(_KEY_SRC  + "*"))
        n_dest  = len(self._r.keys(_KEY_DEST + "*"))
        n_dests = self._r.scard(_KEY_DESTS)
        return {"n_src_accounts": n_src, "n_dest_accounts": n_dest,
                "n_all_dests": n_dests, "backend": "redis"}


# ── Factory ───────────────────────────────────────────────────────────────────

_store_instance: Optional[AccountStore] = None


def get_account_store(force_memory: bool = False) -> AccountStore:
    """
    Retourne le store singleton.
    Tente Redis en premier, bascule sur mémoire si indisponible.
    """
    global _store_instance
    if _store_instance is not None:
        return _store_instance

    if not force_memory:
        try:
            _store_instance = RedisStore(
                host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB, ttl=REDIS_TTL
            )
            return _store_instance
        except Exception as e:
            logger.warning("Redis indisponible (%s) — bascule sur InMemoryStore", e)

    _store_instance = InMemoryStore()
    return _store_instance


def reset_store() -> None:
    """Force la réinitialisation du singleton (tests seulement)."""
    global _store_instance
    _store_instance = None
