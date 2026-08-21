"""
Runtime operational counters — thread-safe, persisted to outputs/metrics/runtime_counters.json.

Written by kafka_streaming.py (fraud-pipeline container).
Read by transaction_api.py (fraud-api container).
Both containers share the ./outputs volume mount.

Sprint 22 — these counters are now CUMULATIVE ACROSS PROCESS RESTARTS
(read back from the persisted file at import time), not "since process
start" as before. See SPRINT_22_REPORT.md §18-20 for the design
rationale and corruption-handling contract. This module is
observability state only — every failure mode here must degrade to a
safe default (start at zero, log a warning) and must NEVER raise into
the caller, since a metrics problem must never block fraud processing.
"""
import json
import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

_COUNTER_FILE = os.path.join("outputs", "metrics", "runtime_counters.json")
_lock = threading.Lock()

# Sprint 22 — bornes de latence (ms), fixes, en nombre borné (5 buckets) :
# pas d'étiquette à cardinalité élevée (aucun tx_id), cohérent avec le
# reste du module. Permet une estimation approximative de la distribution
# (médiane/p95/p99) sans stocker un échantillon non borné.
_LATENCY_BUCKET_BOUNDS_MS = (10.0, 50.0, 200.0, 1000.0)  # 5e bucket = >= 1000ms
_LATENCY_BUCKET_KEYS = (
    "latency_lt_10ms", "latency_lt_50ms", "latency_lt_200ms",
    "latency_lt_1000ms", "latency_gte_1000ms",
)

_DEFAULT_MEM: dict = {
    "processed_transactions": 0,
    "allow_count":            0,
    "review_count":           0,
    "block_count":            0,
    "total_latency_ms":       0.0,
    "last_tx_id":             "",
    "updated_at":             "",
    # Sprint 21 — compteurs scalaires de déduplication (aucun label à
    # cardinalité élevée type tx_id, cohérent avec le reste de ce module).
    "duplicate_tx_count":            0,
    "conflicting_duplicate_count":   0,
    # Sprint 22 — visibilité des échecs internes de la vérification de
    # dédup (comportement fail-open inchangé — voir _check_duplicate()) :
    "dedup_lookup_failure_count":    0,
    # Sprint 22 — histogramme de latence à buckets fixes.
    "latency_lt_10ms":       0,
    "latency_lt_50ms":       0,
    "latency_lt_200ms":      0,
    "latency_lt_1000ms":     0,
    "latency_gte_1000ms":    0,
}


def _fresh_mem() -> dict:
    return dict(_DEFAULT_MEM)


def _load_from_disk() -> dict:
    """Sprint 22 — restaure l'état persisté au démarrage du process, pour
    que les compteurs soient cumulatifs À TRAVERS les redémarrages
    (auparavant remis à zéro à chaque restart — voir
    SPRINT_21_REPORT.md §15/§27-2). Ne lève JAMAIS : fichier absent, vide,
    JSON malformé, écriture partielle, champs incompatibles ou valeurs
    négatives aboutissent tous à un repli sûr (valeur par défaut pour le
    champ concerné), jamais à un crash du pipeline."""
    mem = _fresh_mem()
    try:
        with open(_COUNTER_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("le fichier de compteurs ne contient pas un objet JSON")
        for key, default in _DEFAULT_MEM.items():
            val = data.get(key, default)
            if isinstance(default, bool) or isinstance(default, str):
                mem[key] = val if isinstance(val, str) else default
            elif isinstance(default, (int, float)):
                if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
                    mem[key] = val
                else:
                    mem[key] = default
            else:
                mem[key] = val
        logger.info(
            "counters.py: état restauré depuis %s (processed_transactions=%s, "
            "duplicate_tx_count=%s)", _COUNTER_FILE,
            mem.get("processed_transactions"), mem.get("duplicate_tx_count"),
        )
    except FileNotFoundError:
        logger.info("counters.py: aucun fichier de compteurs existant — démarrage à zéro")
    except Exception as e:
        logger.warning(
            "counters.py: échec de restauration des compteurs (%s) — "
            "démarrage à zéro (repli sûr, observabilité uniquement)", e,
        )
        mem = _fresh_mem()
    return mem


_mem: dict = _load_from_disk()


def _bucket_latency(latency_ms: float) -> None:
    for bound, key in zip(_LATENCY_BUCKET_BOUNDS_MS, _LATENCY_BUCKET_KEYS):
        if latency_ms < bound:
            _mem[key] += 1
            return
    _mem[_LATENCY_BUCKET_KEYS[-1]] += 1


def record(action: str, tx_id: str, latency_ms: float = 0.0) -> None:
    """Called once per processed transaction, after the pipeline decision."""
    with _lock:
        _mem["processed_transactions"] += 1
        _mem["total_latency_ms"]       += latency_ms
        _mem["last_tx_id"]              = tx_id or ""
        _mem["updated_at"]              = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _bucket_latency(float(latency_ms or 0.0))
        a = (action or "ALLOW").upper()
        if a == "BLOCK":
            _mem["block_count"]  += 1
        elif a == "REVIEW":
            _mem["review_count"] += 1
        else:
            _mem["allow_count"]  += 1
        _flush()


def record_dedup(status: str) -> None:
    """Sprint 21 — appelé par KafkaFraudProcessor._process() sur verdict
    DUPLICATE/CONFLICT (jamais pour NEW, qui est déjà compté via
    processed_transactions dans record()). Aucun tx_id enregistré ici —
    seulement un compteur scalaire par type de verdict."""
    with _lock:
        s = (status or "").upper()
        if s == "DUPLICATE":
            _mem["duplicate_tx_count"] += 1
        elif s == "CONFLICT":
            _mem["conflicting_duplicate_count"] += 1
        else:
            return
        _mem["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _flush()


def record_dedup_lookup_failure() -> None:
    """Sprint 22 — appelé par KafkaFraudProcessor._check_duplicate() quand
    la vérification de doublon échoue en interne (store cassé, etc.) et
    retombe sur NEW (fail-open, comportement INCHANGÉ — voir
    SPRINT_20_REPORT.md §27). Rend ce cas visible sans jamais le rendre
    bloquant."""
    with _lock:
        _mem["dedup_lookup_failure_count"] += 1
        _mem["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _flush()


def _flush() -> None:
    # Sprint 22 — déjà atomique (fichier temporaire + os.replace, atomique
    # sur POSIX et Windows au sein du même système de fichiers) : aucun
    # risque de corruption par écriture partielle démontré, donc aucun
    # changement à ce mécanisme (voir SPRINT_22_REPORT.md §19 — "implement
    # only if a demonstrated corruption risk exists").
    try:
        os.makedirs(os.path.dirname(_COUNTER_FILE), exist_ok=True)
        tmp = _COUNTER_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(_mem, fh)
        os.replace(tmp, _COUNTER_FILE)
    except Exception:
        pass


def read() -> dict:
    """Read counters from the shared file. Returns zeros if file absent or unreadable."""
    try:
        with open(_COUNTER_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        n         = int(data.get("processed_transactions", 0))
        total_lat = float(data.get("total_latency_ms", 0.0))
        return {
            "processed_transactions": n,
            "allow_count":            int(data.get("allow_count",  0)),
            "review_count":           int(data.get("review_count", 0)),
            "block_count":            int(data.get("block_count",  0)),
            "average_latency_ms":     round(total_lat / n, 2) if n > 0 else 0.0,
            "last_tx_id":             data.get("last_tx_id", ""),
            "updated_at":             data.get("updated_at", ""),
            "duplicate_tx_count":            int(data.get("duplicate_tx_count", 0)),
            "conflicting_duplicate_count":   int(data.get("conflicting_duplicate_count", 0)),
            "dedup_lookup_failure_count":    int(data.get("dedup_lookup_failure_count", 0)),
            "latency_buckets_ms": {
                "lt_10":    int(data.get("latency_lt_10ms", 0)),
                "lt_50":    int(data.get("latency_lt_50ms", 0)),
                "lt_200":   int(data.get("latency_lt_200ms", 0)),
                "lt_1000":  int(data.get("latency_lt_1000ms", 0)),
                "gte_1000": int(data.get("latency_gte_1000ms", 0)),
            },
        }
    except Exception:
        return {
            "processed_transactions": 0,
            "allow_count":            0,
            "review_count":           0,
            "block_count":            0,
            "average_latency_ms":     0.0,
            "last_tx_id":             "",
            "updated_at":             "",
            "duplicate_tx_count":            0,
            "conflicting_duplicate_count":   0,
            "dedup_lookup_failure_count":    0,
            "latency_buckets_ms": {
                "lt_10": 0, "lt_50": 0, "lt_200": 0, "lt_1000": 0, "gte_1000": 0,
            },
        }
