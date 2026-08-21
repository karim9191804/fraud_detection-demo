"""
Prometheus Metrics Collector — MLOps monitoring production.

Expose les métriques ML et opérationnelles au format Prometheus
sur l'endpoint /metrics de l'API FastAPI.

Métriques suivies :
  Compteurs  : transactions totales, fraudes détectées, actions (BLOCK/REVIEW/ALLOW)
  Histogrammes : latence scoring (p50/p95/p99), montant des transactions
  Jauges     : taux de fraude glissant, scores modèles moyens
  Info       : version des modèles, routing tier distribution

Usage avec FastAPI :
    from src.production.metrics_collector import get_metrics, metrics_endpoint
    app.add_route("/metrics", metrics_endpoint)

    metrics = get_metrics()
    with metrics.time_scoring():
        result = pipeline.predict(tx)
    metrics.record_decision(result)
"""

import os
import time
import logging
from contextlib import contextmanager
from typing import Optional

logger = logging.getLogger(__name__)

# Optionnel — pas d'erreur si prometheus_client n'est pas installé
try:
    from prometheus_client import (
        Counter, Histogram, Gauge, Info,
        generate_latest, CONTENT_TYPE_LATEST,
        CollectorRegistry, REGISTRY,
    )
    _PROMETHEUS_AVAILABLE = True
except ImportError:
    _PROMETHEUS_AVAILABLE = False
    logger.warning("prometheus_client non installé — métriques désactivées. "
                   "pip install prometheus-client")


MODEL_VERSION = os.getenv("MODEL_VERSION", "v2.0-hybridgat")


# ── Implémentation No-Op (fallback si Prometheus absent) ─────────────────────

class _NoOpCounter:
    def inc(self, *a, **kw): pass
    def labels(self, **kw): return self

class _NoOpHistogram:
    def observe(self, *a): pass
    def labels(self, **kw): return self
    def time(self): return _NoOpContext()

class _NoOpGauge:
    def set(self, v): pass
    def inc(self, v=1): pass
    def dec(self, v=1): pass
    def labels(self, **kw): return self

class _NoOpContext:
    def __enter__(self): return self
    def __exit__(self, *a): pass


# ── Metrics registry ──────────────────────────────────────────────────────────

class FraudMetrics:
    """Conteneur de toutes les métriques Prometheus du système.

    `registry` : registre Prometheus cible. Par défaut (None), utilise
    le registre global par défaut de prometheus_client — comportement
    de production inchangé. Passer un `CollectorRegistry()` dédié
    permet d'isoler des instances (tests, notamment) sans toucher à
    l'état global partagé du process.
    """

    def __init__(self, registry: Optional["CollectorRegistry"] = None):
        if not _PROMETHEUS_AVAILABLE:
            self._enabled = False
            self._init_noop()
            return

        self._enabled = True
        self._registry = registry if registry is not None else REGISTRY
        ns = "fraud_detection"

        # Compteurs opérationnels
        self.tx_total = Counter(
            f"{ns}_transactions_total",
            "Nombre total de transactions scorées",
            ["routing_tier", "country"],
            registry=self._registry,
        )
        self.fraud_detected = Counter(
            f"{ns}_fraud_detected_total",
            "Nombre de transactions détectées comme fraude",
            ["action", "aml_pattern"],
            registry=self._registry,
        )
        self.decisions = Counter(
            f"{ns}_decisions_total",
            "Décisions par action",
            ["action"],
            registry=self._registry,
        )

        # Latence de scoring
        self.scoring_latency = Histogram(
            f"{ns}_scoring_latency_seconds",
            "Latence de scoring bout-en-bout",
            ["routing_tier"],
            buckets=[.005, .01, .025, .05, .075, .1, .25, .5, 1.0, 2.5],
            registry=self._registry,
        )
        self.gnn_latency = Histogram(
            f"{ns}_gnn_latency_seconds",
            "Latence GNN seul",
            buckets=[.001, .005, .01, .025, .05, .1],
            registry=self._registry,
        )

        # Distribution des montants
        self.tx_amount = Histogram(
            f"{ns}_transaction_amount",
            "Distribution des montants de transactions",
            ["currency"],
            buckets=[100, 500, 1_000, 5_000, 10_000, 30_000, 50_000, 100_000, 500_000],
            registry=self._registry,
        )

        # Scores modèles (jauges glissantes — EMA)
        self.fraud_prob_avg = Gauge(
            f"{ns}_fraud_prob_avg",
            "Score de fraude moyen (fenêtre glissante 100 tx)",
            registry=self._registry,
        )
        self.gnn_prob_avg = Gauge(
            f"{ns}_gnn_prob_avg",
            "Score GNN moyen",
            registry=self._registry,
        )
        self.xgb_prob_avg = Gauge(
            f"{ns}_xgb_prob_avg",
            "Score XGB moyen",
            registry=self._registry,
        )
        self.fraud_rate_1h = Gauge(
            f"{ns}_fraud_rate_1h",
            "Taux de fraude détectée sur la dernière heure",
            registry=self._registry,
        )

        # Routing tier distribution
        self.routing_tier = Counter(
            f"{ns}_routing_tier_total",
            "Transactions par tier de routing",
            ["tier"],
            registry=self._registry,
        )

        # Info version
        self.model_info = Info(
            f"{ns}_model",
            "Informations sur les modèles en production",
            registry=self._registry,
        )
        self.model_info.info({
            "version":       MODEL_VERSION,
            "gnn_type":      "HybridGAT",
            "gnn_auc":       "not-applicable-synthetic-public-weights",
            "xgb_auc":       "not-applicable-synthetic-public-weights",
            "fusion_variant": "A-overlap-85-15",
        })

        # État interne pour les jauges EMA
        self._ema_alpha = 0.05  # fenêtre ~20 observations
        self._ema_fraud_prob = 0.0
        self._ema_gnn       = 0.0
        self._ema_xgb       = 0.0
        self._window_frauds = []
        self._window_start  = time.time()

        logger.info("FraudMetrics: Prometheus activé (model=%s)", MODEL_VERSION)

    def _init_noop(self):
        self.tx_total        = _NoOpCounter()
        self.fraud_detected  = _NoOpCounter()
        self.decisions       = _NoOpCounter()
        self.scoring_latency = _NoOpHistogram()
        self.gnn_latency     = _NoOpHistogram()
        self.tx_amount       = _NoOpHistogram()
        self.fraud_prob_avg  = _NoOpGauge()
        self.gnn_prob_avg    = _NoOpGauge()
        self.xgb_prob_avg    = _NoOpGauge()
        self.fraud_rate_1h   = _NoOpGauge()
        self.routing_tier    = _NoOpCounter()
        self.model_info      = _NoOpGauge()

    # ── API publique ──────────────────────────────────────────────────────────

    def record_decision(self, result: dict, country: str = "TN") -> None:
        """
        Enregistre toutes les métriques d'une décision de scoring.
        À appeler après chaque predict().
        """
        action   = result.get("decision_action", result.get("action", "ALLOW"))
        pattern  = result.get("aml_pattern", "NORMAL")
        tier     = result.get("routing_tier", "FULL")
        currency = result.get("currency", "TND")
        amount   = float(result.get("amount", result.get("fraud_prob", 0) * 0))
        fp       = float(result.get("fraud_prob", 0.0))
        gnn_p    = float(result.get("gnn_prob",   0.0))
        xgb_p    = float(result.get("xgb_prob",   0.0))
        is_fraud = bool(result.get("is_fraud", False))

        self.tx_total.labels(routing_tier=tier, country=country).inc()
        self.decisions.labels(action=action).inc()
        self.routing_tier.labels(tier=tier).inc()

        if is_fraud:
            self.fraud_detected.labels(action=action, aml_pattern=pattern).inc()

        if amount > 0:
            self.tx_amount.labels(currency=currency).observe(amount)

        # EMA des scores
        if self._enabled:
            alpha = self._ema_alpha
            self._ema_fraud_prob = (1 - alpha) * self._ema_fraud_prob + alpha * fp
            self._ema_gnn        = (1 - alpha) * self._ema_gnn        + alpha * gnn_p
            self._ema_xgb        = (1 - alpha) * self._ema_xgb        + alpha * xgb_p
            self.fraud_prob_avg.set(round(self._ema_fraud_prob, 4))
            self.gnn_prob_avg.set(round(self._ema_gnn, 4))
            self.xgb_prob_avg.set(round(self._ema_xgb, 4))

            # Taux de fraude sur 1h glissante
            now = time.time()
            self._window_frauds = [
                (t, f) for t, f in self._window_frauds if now - t < 3600
            ]
            self._window_frauds.append((now, int(is_fraud)))
            if self._window_frauds:
                rate = sum(f for _, f in self._window_frauds) / len(self._window_frauds)
                self.fraud_rate_1h.set(round(rate, 4))

    @contextmanager
    def time_scoring(self, tier: str = "FULL"):
        """Context manager pour mesurer la latence de scoring."""
        if self._enabled:
            start = time.perf_counter()
            try:
                yield
            finally:
                self.scoring_latency.labels(routing_tier=tier).observe(
                    time.perf_counter() - start
                )
        else:
            yield

    @contextmanager
    def time_gnn(self):
        """Context manager pour mesurer la latence GNN seule."""
        if self._enabled:
            start = time.perf_counter()
            try:
                yield
            finally:
                self.gnn_latency.observe(time.perf_counter() - start)
        else:
            yield

    def prometheus_output(self) -> tuple[bytes, str]:
        """Retourne (content, content_type) pour l'endpoint /metrics."""
        if not self._enabled:
            return b"# prometheus_client not installed\n", "text/plain"
        return generate_latest(self._registry), CONTENT_TYPE_LATEST

    @property
    def enabled(self) -> bool:
        return self._enabled


# ── FastAPI endpoint ──────────────────────────────────────────────────────────

async def metrics_endpoint(request):
    """
    Endpoint ASGI /metrics compatible Prometheus scrape.
    À monter via : app.add_route("/metrics", metrics_endpoint)
    """
    from starlette.responses import Response
    content, content_type = get_metrics().prometheus_output()
    return Response(content=content, media_type=content_type)


# ── Singleton ─────────────────────────────────────────────────────────────────

_metrics_instance: Optional[FraudMetrics] = None


def get_metrics() -> FraudMetrics:
    global _metrics_instance
    if _metrics_instance is None:
        _metrics_instance = FraudMetrics()
    return _metrics_instance
