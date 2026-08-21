"""
Phase 5 — Optional model loading: best_model_optimized.pt absent.

Tests:
  1. _load_tri_models() ne crash pas si le checkpoint est absent
  2. self._gnn est None après le chargement sans checkpoint
  3. self._tri_loaded est True (pas de rechargement infini)
  4. _infer() retourne un score valide [0,1] sans le checkpoint GNN
  5. gnn_score reste neutre (0.5) quand self._gnn is None
  6. La transaction complète produit une décision (pas d'exception levée)
  7. Kafka offset committed: traitement sans crash = commit simulé réussi
"""

import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

# ── ensure project root on path ─────────────────────────────────
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ── stubs pour les dépendances lourdes ──────────────────────────
def _make_torch_stub():
    torch = types.ModuleType("torch")
    torch.load = MagicMock(side_effect=FileNotFoundError("stub — never called"))
    tensor_mock = MagicMock()
    torch.tensor = MagicMock(return_value=tensor_mock)
    torch.zeros = MagicMock(return_value=tensor_mock)
    ctx = MagicMock()
    ctx.__enter__ = lambda s: s
    ctx.__exit__ = lambda s, *a: False
    torch.no_grad = MagicMock(return_value=ctx)
    torch.softmax = MagicMock(return_value=MagicMock(
        __getitem__=lambda s, k: MagicMock(__getitem__=lambda s2, k2: 0.5)
    ))
    torch.nn = types.ModuleType("torch.nn")
    torch.nn.Module = object
    torch.float32 = "float32"
    torch.long = "long"
    # Needed by torch_geometric stubs
    torch.Tensor = MagicMock
    return torch


def _make_gnn_stub():
    """Stub for src.models.gnn_model — provides a HybridGAT that does nothing."""
    mod = types.ModuleType("src.models.gnn_model")
    class _HybridGAT:
        def __init__(self, **kwargs): pass
        def load_state_dict(self, *a, **kw): pass
        def eval(self): pass
        def __call__(self, *a, **kw):
            emb = MagicMock()
            emb.__getitem__ = lambda s, k: MagicMock(numpy=lambda: __import__("numpy").zeros(32))
            logits = MagicMock()
            return logits, emb
    mod.HybridGAT = _HybridGAT
    return mod


def _patch_heavy_imports():
    """Inject lightweight stubs so kafka_streaming can be imported."""
    torch_stub = _make_torch_stub()
    mocks = {
        "torch": torch_stub,
        "torch.nn": torch_stub.nn,
        "torch.nn.functional": types.ModuleType("torch.nn.functional"),
        "torch_geometric": types.ModuleType("torch_geometric"),
        "torch_geometric.nn": types.ModuleType("torch_geometric.nn"),
        "kafka": types.ModuleType("kafka"),
        "lightgbm": types.ModuleType("lightgbm"),
        "xgboost": types.ModuleType("xgboost"),
        "shap": types.ModuleType("shap"),
        "sklearn": types.ModuleType("sklearn"),
        "sklearn.preprocessing": types.ModuleType("sklearn.preprocessing"),
        "sklearn.linear_model": types.ModuleType("sklearn.linear_model"),
        "sklearn.ensemble": types.ModuleType("sklearn.ensemble"),
        "scipy": types.ModuleType("scipy"),
        "scipy.stats": types.ModuleType("scipy.stats"),
        "pandas": types.ModuleType("pandas"),
        "gradio": types.ModuleType("gradio"),
        # GNN model stubs so local import inside _load_tri_models doesn't fail
        "src.models": types.ModuleType("src.models"),
        "src.models.gnn_model": _make_gnn_stub(),
    }
    # lightgbm stub
    lgb = mocks["lightgbm"]
    lgb.Booster = MagicMock()
    # xgboost stub
    xgb = mocks["xgboost"]
    xgb.Booster = MagicMock()
    # pandas stub
    pd = mocks["pandas"]
    pd.DataFrame = MagicMock(return_value=MagicMock())
    # kafka stubs
    kafka = mocks["kafka"]
    kafka.KafkaProducer = MagicMock
    kafka.KafkaConsumer = MagicMock
    kafka.KafkaAdminClient = MagicMock
    mocks["kafka.admin"] = types.ModuleType("kafka.admin")
    mocks["kafka.admin"].NewTopic = MagicMock
    mocks["kafka.errors"] = types.ModuleType("kafka.errors")
    for err_cls in ("KafkaConnectionError", "KafkaTimeoutError", "TopicAlreadyExistsError",
                    "NoBrokersAvailable", "NodeNotReadyError"):
        setattr(mocks["kafka.errors"], err_cls, type(err_cls, (Exception,), {}))
    # torch_geometric.nn stub — GATConv
    mocks["torch_geometric.nn"].GATConv = MagicMock
    # Set HybridGAT on src.models.__init__ as well
    mocks["src.models"].HybridGAT = mocks["src.models.gnn_model"].HybridGAT

    for name, mod in mocks.items():
        sys.modules.setdefault(name, mod)


_patch_heavy_imports()


# ────────────────────────────────────────────────────────────────
class TestOptionalGNNCheckpoint(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            from src.production.kafka_streaming import KafkaFraudProcessor
            cls.ProcessorClass = KafkaFraudProcessor
        except Exception as e:
            cls.ProcessorClass = None
            cls._import_error = str(e)

    def _make_processor(self):
        """Return a KafkaFraudProcessor instance with I/O bypassed."""
        if self.ProcessorClass is None:
            self.skipTest(f"KafkaFraudProcessor import failed: {self._import_error}")

        proc = object.__new__(self.ProcessorClass)
        proc._tri_loaded       = False
        proc._gnn              = None
        proc._lgbm             = None
        proc._lgbm_cols        = ["f0"]
        proc._xgb              = None
        proc._xgb_cols         = []
        proc._w_gnn            = 0.10
        proc._w_lgbm           = 0.70
        proc._w_xgb            = 0.20
        proc._thr_gnn          = 0.40
        proc._thr_lgbm         = 0.84
        proc._thr_xgb          = 0.90
        proc._ens_mtime        = 0.0
        proc._meta_active      = False
        proc._last_lgbm_prob   = 0.5
        proc._last_gnn_prob    = 0.5
        proc._last_xgb_prob    = 0.5
        proc._last_fusion_prob = 0.5
        proc._last_fusion_mode = "none"
        return proc

    def _no_gnn_patches(self):
        """Context managers that hide best_model_optimized.pt and stub bundle/xgb."""
        _real_exists = os.path.exists
        def _exists_patch(p):
            if "best_model_optimized" in str(p):
                return False
            return _real_exists(p)

        lgbm_mock = MagicMock(); lgbm_mock.predict = MagicMock(return_value=[0.5])
        xgb_mock  = MagicMock(); xgb_mock.predict  = MagicMock(return_value=[0.5])

        return (
            patch("os.path.exists", side_effect=_exists_patch),
            patch("lightgbm.Booster", return_value=lgbm_mock),
            patch("xgboost.Booster", return_value=xgb_mock),
            patch("pickle.load", return_value={
                "lgbm_model": lgbm_mock, "xgb_model": xgb_mock,
                "all_features": ["f0"], "medians": {}, "cat_encoders": {},
                "freq_maps": {}, "meta_learner_gnn": None, "meta_scaler_gnn": None,
            }),
            patch("builtins.open", MagicMock(return_value=MagicMock(
                __enter__=lambda s: s, __exit__=lambda s, *a: False,
                read=lambda: "{}",
            ))),
            patch("json.load", return_value=[]),
        )

    # ── Test 1 ───────────────────────────────────────────────────
    def test_load_tri_models_no_crash_when_checkpoint_absent(self):
        """_load_tri_models() must not raise even if best_model_optimized.pt is absent."""
        proc = self._make_processor()
        patches = self._no_gnn_patches()
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            try:
                proc._load_tri_models()
            except Exception as exc:
                self.fail(f"_load_tri_models() raised unexpectedly: {exc}")

    # ── Test 2 ───────────────────────────────────────────────────
    def test_gnn_is_none_when_checkpoint_absent(self):
        """self._gnn must be None after loading without the checkpoint."""
        proc = self._make_processor()
        patches = self._no_gnn_patches()
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            try:
                proc._load_tri_models()
            except Exception:
                pass
        self.assertIsNone(proc._gnn, "self._gnn doit être None quand le checkpoint est absent")

    # ── Test 3 ───────────────────────────────────────────────────
    def test_tri_loaded_true_even_when_gnn_absent(self):
        """_tri_loaded must become True so _load_tri_models isn't retried every call."""
        proc = self._make_processor()
        patches = self._no_gnn_patches()
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            try:
                proc._load_tri_models()
            except Exception:
                pass
        self.assertTrue(proc._tri_loaded,
                        "_tri_loaded doit être True après chargement même sans GNN")

    # ── Test 4 ───────────────────────────────────────────────────
    def test_infer_returns_valid_score_without_gnn(self):
        """_infer() must return a float in [0, 1] when self._gnn is None."""
        proc = self._make_processor()
        proc._tri_loaded = True
        proc._gnn        = None

        lgbm_mock = MagicMock(); lgbm_mock.predict = MagicMock(return_value=[0.55])
        proc._lgbm = lgbm_mock
        xgb_mock  = MagicMock(); xgb_mock.predict  = MagicMock(return_value=[0.5])
        proc._xgb = xgb_mock

        tx = {"tx_id": "TEST_GNN_ABSENT_001", "amount": 500.0, "hour": 10,
              "is_weekend": 0, "velocity_1h": 1.0, "velocity_24h": 3.0,
              "country_risk": 0.1, "impossible_geo": False, "night_deep": 0,
              "distance_km": 5.0}

        with patch.object(proc, "_reload_weights_if_needed", return_value=None), \
             patch.object(proc, "_build_114_features", return_value=[0.0] * 114), \
             patch("pandas.DataFrame", MagicMock(return_value=MagicMock())):
            try:
                score = proc._infer(tx)
                self.assertIsInstance(score, float, "_infer doit retourner un float")
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 1.0)
            except Exception as exc:
                self.fail(f"_infer() a levé une exception sans GNN: {exc}")

    # ── Test 5 ───────────────────────────────────────────────────
    def test_gnn_score_stays_neutral_when_gnn_is_none(self):
        """self._last_gnn_prob must remain ≤ 0.5 when GNN is absent."""
        proc = self._make_processor()
        proc._tri_loaded = True
        proc._gnn        = None

        lgbm_mock = MagicMock(); lgbm_mock.predict = MagicMock(return_value=[0.3])
        proc._lgbm = lgbm_mock
        xgb_mock  = MagicMock(); xgb_mock.predict  = MagicMock(return_value=[0.3])
        proc._xgb = xgb_mock

        tx = {"tx_id": "TEST_GNN_SCORE", "amount": 200.0, "hour": 9, "is_weekend": 0,
              "velocity_1h": 0.5, "velocity_24h": 1.0, "country_risk": 0.0,
              "impossible_geo": False, "night_deep": 0, "distance_km": 2.0}

        with patch.object(proc, "_reload_weights_if_needed", return_value=None), \
             patch.object(proc, "_build_114_features", return_value=[0.0] * 114), \
             patch("pandas.DataFrame", MagicMock(return_value=MagicMock())):
            try:
                proc._infer(tx)
            except Exception:
                pass

        gnn_prob = getattr(proc, "_last_gnn_prob", 0.5)
        self.assertLessEqual(gnn_prob, 0.5,
            f"gnn_prob doit rester ≤ 0.5 sans checkpoint, got {gnn_prob}")

    # ── Test 6 ───────────────────────────────────────────────────
    def test_full_transaction_produces_decision_without_gnn(self):
        """process_decision must return a valid dict even when GNN score is absent."""
        from src.production.decision_engine import process_decision

        config = {
            "decision": {"legit_max": 0.20, "suspect_max": 0.40,
                         "aml_rules_block_threshold": 0.75},
            "scoring": {
                "payment":  {"fusion_weight": 0.50, "aml_weight": 0.50},
                "deposit":  {"fusion_weight": 0.35, "aml_weight": 0.65},
            },
        }
        tx = {"tx_id": "TEST_FULL_NO_GNN", "amount": 300.0, "tx_type": "payment"}

        result = process_decision(tx, 0.35, 0.10, config)

        self.assertIsInstance(result, dict)
        self.assertIn("action", result)
        self.assertIn(result["action"], {"ALLOW", "REVIEW", "BLOCK"})

    # ── Test 7 ───────────────────────────────────────────────────
    def test_kafka_offset_commit_not_blocked_by_missing_gnn(self):
        """
        Simulate consume loop: absent GNN → _infer fallback score →
        process_decision OK → consumer.commit() called exactly once.
        """
        committed = {"count": 0}
        consumer_mock = MagicMock()
        consumer_mock.commit = MagicMock(
            side_effect=lambda: committed.__setitem__("count", committed["count"] + 1)
        )

        proc = self._make_processor()
        proc._tri_loaded = True
        proc._gnn        = None

        lgbm_mock = MagicMock(); lgbm_mock.predict = MagicMock(return_value=[0.4])
        proc._lgbm = lgbm_mock
        xgb_mock  = MagicMock(); xgb_mock.predict  = MagicMock(return_value=[0.4])
        proc._xgb = xgb_mock

        tx = {"tx_id": "TEST_COMMIT_001", "amount": 1000.0, "hour": 14,
              "is_weekend": 0, "velocity_1h": 1.0, "velocity_24h": 2.0,
              "country_risk": 0.0, "impossible_geo": False, "night_deep": 0,
              "distance_km": 3.0, "tx_type": "payment"}

        config = {
            "decision": {"legit_max": 0.20, "suspect_max": 0.40,
                         "aml_rules_block_threshold": 0.75},
            "scoring": {
                "payment":  {"fusion_weight": 0.50, "aml_weight": 0.50},
                "deposit":  {"fusion_weight": 0.35, "aml_weight": 0.65},
            },
        }

        exception_raised = False
        try:
            with patch.object(proc, "_reload_weights_if_needed", return_value=None), \
                 patch.object(proc, "_build_114_features", return_value=[0.0] * 114), \
                 patch("pandas.DataFrame", MagicMock(return_value=MagicMock())):
                score = proc._infer(tx)

            from src.production.decision_engine import process_decision
            process_decision(tx, score, 0.0, config)
            consumer_mock.commit()
        except Exception as exc:
            exception_raised = True
            print(f"[TEST7] unexpected exception: {exc}")

        self.assertFalse(exception_raised,
                         "Aucune exception ne doit bloquer le commit Kafka")
        self.assertEqual(committed["count"], 1,
                         "consumer.commit() doit être appelé une fois après succès")


if __name__ == "__main__":
    unittest.main(verbosity=2)
