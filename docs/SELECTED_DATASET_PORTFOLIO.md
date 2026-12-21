# Evidence-gated dataset portfolio

The full seven-candidate comparison is in `DATASET_COMPARISON_MATRIX.csv`. Scores use the requested weights: feature 25%, temporal 20%, target 15%, banking representativeness 15%, AML/graph 10%, Cold Start 5%, provenance/access 10%. Each criterion is 0–5. Weighted result is `sum(weight × score)/100`, also on 0–5. Scores are **qualitative research assessments informed by three measured profiles**, not model performance. Blocking gates are evaluated separately and cannot be overridden by a score.

| Role | Candidate | Why selected | Conditions and interpretation |
| --- | --- | --- | --- |
| Primary fraud research | [PaySim v2](https://www.kaggle.com/datasets/ealaxi/paysim1) | Synthetic payment/transfer origins, destinations and fraud target support relative-time experiments. | Restricted benchmark only; no per-row currency, absolute time, label-availability or bank postings. Review CC BY-SA obligations. |
| Complementary fraud benchmark | [MLG-ULB v3](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | Independent anonymized card fraud target and extreme class-imbalance literature. | Amount/PCA/relative time only; cannot test bank account features or Cold Start. Review ODbL/content terms. |
| Primary AML research | [IBM AML HI-Small v8](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) | Synthetic multi-account flows, paid/received currencies and laundering pattern flag. | Synthetic pattern labels are not confirmed real AML; local file lineage, as-of temporal support and CDLA duties require review. |
| Primary graph methodology | [Elliptic v1](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) | Published temporal transaction graph with 49 steps and licit/illicit/unknown classes. | Bitcoin transaction nodes are not bank accounts; CC BY-NC-ND review before derivations or training. |

IEEE-CIS is research-relevant but its [competition terms](https://www.kaggle.com/c/ieee-fraud-detection/rules) restrict data use; BAF is a different account-opening target with noncommercial terms; AMLSim's mirror rights/schema remain unresolved. They are not selected for automated acquisition. Fraud, AML and graph targets stay in separate dataset-specific pipelines. No merged training table or cross-dataset balance/currency/identity synthesis is proposed.

**Decision:** GO for measured-profile research review and synthetic integration, NO-GO for training until license, schema, as-of label and temporal support gates pass.
