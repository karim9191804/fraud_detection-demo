"""
Tests pytest pour les nouveaux modules de production.
Tous les tests fonctionnent sans Redis, PostgreSQL, ni données ML.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
import numpy as np


# ── redis_store ───────────────────────────────────────────────────────────────

class TestInMemoryStore:
    def setup_method(self):
        from src.production.redis_store import InMemoryStore, reset_store
        reset_store()
        self.store = InMemoryStore()

    def test_add_and_get_src_history(self):
        self.store.add_tx("ACC_A", "ACC_B", 500.0)
        hist = self.store.get_src_history("ACC_A")
        assert hist["cnt"] == 1
        assert "ACC_B" in hist["dests"]
        assert hist["amts"] == [500.0]

    def test_fan_out_increments(self):
        self.store.add_tx("ACC_A", "ACC_B", 100.0)
        self.store.add_tx("ACC_A", "ACC_C", 200.0)
        self.store.add_tx("ACC_A", "ACC_D", 300.0)
        hist = self.store.get_src_history("ACC_A")
        assert hist["cnt"] == 3
        assert len(hist["dests"]) == 3

    def test_fan_in_via_dest_sources(self):
        self.store.add_tx("ACC_X", "ACC_Z", 100.0)
        self.store.add_tx("ACC_Y", "ACC_Z", 200.0)
        srcs = self.store.get_dest_sources("ACC_Z")
        assert "ACC_X" in srcs
        assert "ACC_Y" in srcs
        assert len(srcs) == 2

    def test_is_cycle_node(self):
        # ACC_B reçoit de l'argent → devient nœud "destination"
        self.store.add_tx("ACC_A", "ACC_B", 100.0)
        # ACC_B envoie de l'argent → is_cycle = True
        assert self.store.is_cycle_node("ACC_B") is True
        # ACC_A n'a jamais reçu → pas cycle
        assert self.store.is_cycle_node("ACC_A") is False

    def test_compute_features_keys(self):
        self.store.add_tx("S1", "D1", 1000.0)
        self.store.add_tx("S1", "D2",  500.0)
        self.store.add_tx("S2", "D1",  200.0)
        feats = self.store.compute_features("S1", "D1", 750.0)
        assert "fan_out" in feats
        assert "fan_in" in feats
        assert "velocity" in feats
        assert "amt_zscore" in feats
        assert "log_fan_out" in feats
        assert feats["fan_out"] == 2.0  # D1, D2
        assert feats["fan_in"] >= 1.0

    def test_amts_capped_at_50(self):
        for i in range(60):
            self.store.add_tx("ACC_A", f"D{i}", float(i))
        hist = self.store.get_src_history("ACC_A")
        assert len(hist["amts"]) <= 50

    def test_get_unknown_account(self):
        hist = self.store.get_src_history("NONEXISTENT")
        assert hist["cnt"] == 0
        assert len(hist["dests"]) == 0
        srcs = self.store.get_dest_sources("NONEXISTENT")
        assert len(srcs) == 0


class TestGetAccountStoreFallback:
    def test_falls_back_to_memory_when_redis_absent(self):
        from src.production.redis_store import get_account_store, reset_store, InMemoryStore
        reset_store()
        store = get_account_store(force_memory=True)
        assert isinstance(store, InMemoryStore)
        reset_store()


# ── audit_store ───────────────────────────────────────────────────────────────

class TestInMemoryAuditStore:
    def setup_method(self):
        from src.production.audit_store import InMemoryAuditStore, reset_audit_store
        reset_audit_store()
        self.store = InMemoryAuditStore()

    def test_record_and_query(self):
        self.store.record(
            tx_id="TX001", amount=5000.0, currency="TND", country="TN",
            fraud_prob=0.82, decision="FRAUD", action="BLOCK",
            aml_pattern="FAN-OUT",
        )
        self.store.record(
            tx_id="TX002", amount=200.0, currency="EUR", country="FR",
            fraud_prob=0.10, decision="LEGIT", action="ALLOW",
        )
        suspects = self.store.query_suspicious(min_prob=0.5)
        assert len(suspects) == 1
        assert suspects[0]["tx_id"] == "TX001"

    def test_count_by_action(self):
        for i in range(3):
            self.store.record(f"TX_B{i}", 1000.0, "TND", "TN", 0.9, "FRAUD", "BLOCK")
        for i in range(2):
            self.store.record(f"TX_A{i}", 100.0, "TND", "TN", 0.05, "LEGIT", "ALLOW")
        counts = self.store.count_by_action()
        assert counts.get("BLOCK", 0) == 3
        assert counts.get("ALLOW", 0) == 2

    def test_export_str_candidates(self):
        self.store.record("TX_STR", 35000.0, "TND", "TN", 0.75, "FRAUD", "BLOCK")
        self.store.record("TX_SMALL", 500.0, "TND", "TN", 0.9, "FRAUD", "BLOCK")
        candidates = self.store.export_str_candidates(country="TN", min_amount=8000)
        ids = [c["tx_id"] for c in candidates]
        assert "TX_STR" in ids
        assert "TX_SMALL" not in ids

    def test_query_suspicious_sorted_by_prob(self):
        self.store.record("LOW",  500.0, "TND", "TN", 0.55, "FRAUD", "BLOCK")
        self.store.record("HIGH", 500.0, "TND", "TN", 0.95, "FRAUD", "BLOCK")
        self.store.record("MED",  500.0, "TND", "TN", 0.75, "FRAUD", "BLOCK")
        results = self.store.query_suspicious(min_prob=0.5)
        probs = [r["fraud_prob"] for r in results]
        assert probs == sorted(probs, reverse=True)


class TestSQLiteAuditStore:
    def setup_method(self):
        import tempfile
        from pathlib import Path
        from src.production.audit_store import SQLiteAuditStore, reset_audit_store
        reset_audit_store()
        # Fichier unique par test — évite les conflits de lock Windows
        self._tmpfile = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmpfile.close()
        self.db_path = Path(self._tmpfile.name)
        self.store = SQLiteAuditStore(db_path=self.db_path)

    def teardown_method(self):
        import gc, time
        gc.collect()  # libère les connexions sqlite3 en attente
        time.sleep(0.05)
        try:
            if self.db_path.exists():
                self.db_path.unlink()
        except PermissionError:
            pass  # Windows — fichier encore locké, nettoyage lors du prochain run

    def test_record_and_persist(self):
        self.store.record(
            tx_id="TX_SQL_1", amount=12000.0, currency="EUR", country="FR",
            fraud_prob=0.88, decision="FRAUD", action="BLOCK",
            aml_pattern="HUB", regulator="ACPR",
        )
        results = self.store.query_suspicious(min_prob=0.5)
        assert len(results) == 1
        assert results[0]["tx_id"] == "TX_SQL_1"
        assert results[0]["regulator"] == "ACPR"

    def test_multiple_records(self):
        for i in range(5):
            self.store.record(
                tx_id=f"TX_{i}", amount=float(i * 1000), currency="TND", country="TN",
                fraud_prob=float(i) / 5.0, decision="FRAUD" if i > 2 else "LEGIT",
                action="BLOCK" if i > 2 else "ALLOW",
            )
        all_results = self.store.query_suspicious(min_prob=0.0, limit=10)
        assert len(all_results) == 5


# ── metrics_collector ─────────────────────────────────────────────────────────

class TestFraudMetrics:
    def setup_method(self):
        # Instance isolée par test : un CollectorRegistry dédié, injecté
        # dans FraudMetrics, plutôt que de passer par le singleton
        # get_metrics() (registre global partagé du process). Réinitialiser
        # uniquement mc_mod._metrics_instance ne suffisait pas — le
        # registre global de prometheus_client, lui, retenait les
        # métriques déjà enregistrées par le test précédent, provoquant
        # un DuplicateTimeseries dès le 2e test de cette classe.
        from src.production.metrics_collector import FraudMetrics
        try:
            from prometheus_client import CollectorRegistry
            registry = CollectorRegistry()
        except ImportError:
            registry = None
        self.metrics = FraudMetrics(registry=registry)

    def test_record_decision_no_crash(self):
        result = {
            "fraud_prob": 0.85, "gnn_prob": 0.70, "xgb_prob": 0.90,
            "lgbm_prob": 0.30, "is_fraud": True, "decision_action": "BLOCK",
            "aml_pattern": "FAN-OUT", "routing_tier": "FULL",
            "amount": 5000.0, "currency": "TND",
        }
        # Ne doit pas lever d'exception
        self.metrics.record_decision(result, country="TN")

    def test_time_scoring_context_manager(self):
        with self.metrics.time_scoring(tier="FULL"):
            _ = 1 + 1

    def test_time_gnn_context_manager(self):
        with self.metrics.time_gnn():
            _ = sum(range(100))

    def test_prometheus_output_returns_bytes(self):
        content, content_type = self.metrics.prometheus_output()
        assert isinstance(content, bytes)
        assert len(content) > 0


# ── feature_adapter ───────────────────────────────────────────────────────────

class TestFeatureAdapter:
    def setup_method(self):
        from src.production.feature_adapter import FeatureAdapter
        self.adapter = FeatureAdapter()

    def test_ieee_schema(self):
        tx = {"TransactionAmt": 250.0, "card1": 1234, "addr1": 10}
        result = self.adapter.adapt(tx)
        assert result["amount"] == 250.0

    def test_tunisian_schema(self):
        tx = {"MontantOperation": 5000.0, "devise": "TND", "pays": "TN"}
        result = self.adapter.adapt(tx)
        assert result["amount"] == 5000.0
        assert result["currency"] == "TND"
        assert result["country"] == "TN"

    def test_french_schema(self):
        tx = {"montant": 1500.0, "Devise": "EUR"}
        result = self.adapter.adapt(tx)
        assert result["amount"] == 1500.0
        assert result["currency"] == "EUR"

    def test_aml_ibm_schema(self):
        tx = {"Amount": 8000.0, "Account": "ACC_1", "Account.1": "ACC_2"}
        result = self.adapter.adapt(tx)
        assert result["amount"] == 8000.0

    def test_completeness_full(self):
        tx = {
            "amount": 100.0, "currency": "TND",
            "sender_id": "A1", "receiver_id": "A2",
            "timestamp": 1700000000.0, "country": "TN",
            "tx_type": "PAYMENT",
        }
        result = self.adapter.adapt(tx)
        assert result["data_completeness"] >= 0.80

    def test_completeness_minimal(self):
        tx = {"some_unknown_field": "xyz"}
        result = self.adapter.adapt(tx)
        assert result["data_completeness"] < 0.50

    def test_completeness_tier(self):
        full_tx = self.adapter.adapt({
            "amount": 100.0, "currency": "EUR",
            "sender_id": "A", "receiver_id": "B",
            "timestamp": 1700000000.0, "country": "FR",
            "tx_type": "WIRE",
        })
        assert self.adapter.completeness_tier(full_tx) == "FULL"

    def test_currency_derives_country(self):
        tx = {"amount": 100.0, "currency": "USD"}
        result = self.adapter.adapt(tx)
        assert result["country"] == "US"

    def test_missing_flags(self):
        tx = {"amount": 100.0}
        result = self.adapter.adapt(tx)
        assert result["missing_sender_id"] == 1
        assert result["missing_amount"] == 0

    def test_tx_id_derived(self):
        tx = {"amount": 100.0, "sender_id": "A", "receiver_id": "B"}
        result = self.adapter.adapt(tx)
        assert result.get("transaction_id", "").startswith("TX_")


# ── country_rules_registry ────────────────────────────────────────────────────

class TestCountryRules:
    def test_get_tn_rules(self):
        from src.production.country_rules_registry import get_rules
        rules = get_rules("TN")
        assert rules.country_code == "TN"
        assert "BCT" in rules.regulator or "CTAF" in rules.regulator

    def test_get_fr_rules(self):
        from src.production.country_rules_registry import get_rules
        rules = get_rules("FR")
        assert rules.country_code == "FR"
        assert "ACPR" in rules.regulator

    def test_get_us_rules(self):
        from src.production.country_rules_registry import get_rules
        rules = get_rules("US")
        assert rules.country_code == "US"

    def test_unknown_country_fallback(self):
        from src.production.country_rules_registry import get_rules
        rules = get_rules("XX")
        assert rules is not None  # doit retourner FATF/DEFAULT

    def test_bct_note_below_threshold(self):
        from src.production.country_rules_registry import get_bct_note
        note = get_bct_note(500.0, "TN", "TND")
        assert isinstance(note, str)

    def test_bct_note_above_threshold(self):
        from src.production.country_rules_registry import get_bct_note
        note = get_bct_note(50000.0, "TN", "TND")
        assert len(note) > 0

    def test_eu_member_inherits_eu_rules(self):
        from src.production.country_rules_registry import get_rules
        # Allemagne — doit utiliser les règles EU
        rules = get_rules("DE")
        assert rules is not None
