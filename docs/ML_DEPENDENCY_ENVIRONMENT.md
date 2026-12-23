# Increment 7B.2 optional ML environment

The local experiment environment is ignored `data/ml-venv` on Windows/Python 3.11.9. It is separate from the foundation `.venv`. The project was installed editable into that environment; no optional ML library was installed into the foundation environment. The authoritative reviewed ML pins are in `requirements-ml-experiment.txt`, which is also installed by the CI `ml-smoke` job. The legacy `requirements-benchmark.optional.txt` delegates to that file; it no longer declares conflicting versions. CatBoost remains a lazy optional benchmark interface and is not part of the validated 7B.2 XGBoost/LightGBM environment.

| Package | Verified local version |
| --- | --- |
| NumPy | 2.2.6 |
| SciPy | 1.15.3 |
| scikit-learn | 1.7.2 |
| joblib | 1.5.2 |
| threadpoolctl | 3.6.0 |
| XGBoost | 3.1.3 |
| LightGBM | 4.7.0 |
| narwhals | 2.31.0 |
| psutil | 7.2.2 |

`pip check` passed locally. The project core resolved to FastAPI 0.115.6, Pydantic 2.10.4, Starlette 0.41.3, Uvicorn 0.34.0 and tzdata 2026.6. Exact local package versions are observations, not proof that Kaggle has matching binary wheels or native GPU support. The [XGBoost 3.1.3 package](https://pypi.org/project/xgboost/3.1.3/) supports Python 3.11, while newer releases have changed Python requirements; the [LightGBM 4.7.0 package](https://pypi.org/project/lightgbm/4.7.0/) also lists Python 3.11. Kaggle execution must print and verify its own Python, package, CPU/GPU, RAM and disk state before approval is exercised.

Version pins do not authenticate wheel bytes. The optional requirements have no artifact hashes; platform-specific wheels and transient build dependencies may differ. A release artifact should add reviewed platform-specific hashes or an immutable private wheelhouse. The separate `ml-smoke` CI job installs optional libraries solely for small synthetic checks. CPU execution was tested; GPU availability and output parity were not tested and the approved public runner rejects GPU configurations.
