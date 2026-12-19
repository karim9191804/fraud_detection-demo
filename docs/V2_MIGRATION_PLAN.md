# Selective V1 migration plan

Status: PROPOSED, reconciled with Phase 1B `09_COMPONENT_REUSABILITY_MATRIX.csv`. No V1 implementation was migrated in Increment 1.

| V1 source | Future treatment | Reason / gate |
| --- | --- | --- |
| `src/api/transaction_api.py` | Refactor into V2 API after canonical contract | Existing API couples authentication, Kafka, and transaction behavior. |
| `src/production/kafka_streaming.py` | Extract ingestion, deduplication, processing, and persistence separately | Avoid monolithic runtime and implicit model dependencies. |
| `src/production/feature_adapter.py` | Rebuild against versioned feature registry | Old fixed feature dimensions and fallback values are unsuitable. |
| `src/production/decision_engine.py` | Adapt only after approved policy contract | Existing thresholds and jurisdiction assumptions require review. |
| `src/production/audit_store.py` | Evaluate for durable V2 audit interface | Requires retention, isolation, and schema review. |
| `src/production/sliding_graph_processor.py`, `streaming_aml_graph.py` | Preserve concepts, redesign temporal graph boundary | Prevent historical edge leakage. |
| `src/production/metrics_collector.py` | Review isolated `CollectorRegistry` pattern | The corrected public implementation avoids duplicate global metrics in tests. |
| `src/production/model_router.py`, `explainability.py`, `shap_explainer.py` | Reassess after model and feature contracts | No placeholder model or unvalidated score can enter V2. |
| `src/interfaces/expert_interface.py` | Review for case and feedback workflow | Feedback must not change models automatically. |

Public V1 source provenance is repository commit `28a77064e4a8328183a09c91e548203b294fe98d`. The audit matrix classifies 12 components for reuse after refactoring, three for redesign, four for archive, and two for exclusion. It specifically marks `aml_detector.py` and `kafka_streaming.py` for redesign. The Swiss bank requirements matrix lists 24 proposed fields; none is confirmed available. Phase 1B corrects the Phase 1A inventory statement: the local project has eight CSV datasets, not 14.

Historical model artifacts under `outputs/models/` are tracked V1 demonstration files. They are not loaded by V2. Removing them from the repository would require a separate decision because it changes historical V1 behavior.
