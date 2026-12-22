# Real estimator validation — synthetic fixtures only

Local Windows/Python 3.11.9, NumPy 2.2.6, XGBoost 3.1.3 and LightGBM 4.7.0. `scripts/smoke_increment7b2_native.py` ran each library twice on the same deterministic 100-row synthetic train, 30-row inner early-stop and 30-row outer validation matrices. Both fitted on CPU with two workers, returned class order `(0, 1)`, finite in-range probabilities, identical reload predictions within `1e-8`, and repeated probabilities within `1e-6`. Model output remained under ignored private scratch. The parent process monitored its child tree with psutil; a separate synthetic sleep and allocation test confirmed deadline and RSS failure handling.

| Synthetic model | Inner-stop best iteration | Outer AP | Native artifact | Observed peak process-tree RSS | One observed elapsed run |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 40 | 1.0000 | 34,336 bytes | 235,556,864 bytes | 3.11 s |
| LightGBM | 40 | 0.9833 | 23,667 bytes | 131,743,744 bytes | 2.00 s |

`scripts/smoke_increment7b2_pipeline.py` separately exercised 450 synthetic ULB-shaped source rows through complete ingestion receipt, five disk-indexed source-time folds, fold-local preprocessing, 29-column memory-mapped matrices, both native fits and a sealed holdout. Its first outer validation fold contained 50 rows; observed synthetic AP was 1.0 for both models. These scores characterize only deliberately separable synthetic data and are **not** dataset, Kaggle or bank model results. Startup and host load varied between runs; these timings are not full-scale budgets.

The native worker uses inner chronology for log-loss early stopping and the shared `evaluate_binary` implementation for outer Average Precision. XGBoost's internal `aucpr` is not reported as cross-model Average Precision. CPU execution is explicit; no GPU fallback occurs. Native models are saved and reloaded in the worker before success is reported. A failed or timed-out worker cannot return a valid candidate manifest.
