# Benchmark feature leakage controls

| Dataset | Primary predictors | Excluded from predictors | Reason |
| --- | --- | --- | --- |
| PaySim | Source amount, transaction type, prior-step origin/destination counts | `isFraud`, `isFlaggedFraud`, old/new origin/destination balances, raw account IDs | Fraud label is target; flagged fraud is a simulator rule signal that can encode the target policy; post-transaction balances and uncertain decision-time balances can leak future state. IDs are grouping keys only. No per-row ISO currency exists. |
| ULB | Anonymous `V1`–`V28`, Amount | `Class`, inferred card/account/customer IDs | `Class` is target; PCA components have unknown original meanings. Relative `Time` partitions rows but is not a bank event timestamp. |
| IBM HI-Small | Paid/received amounts and named currencies, payment format, prior-minute sender/receiver counts | `Is Laundering`, raw bank/account IDs as predictors, derived debit/credit posting labels | Synthetic laundering tag is target; IDs serve strictly prior grouping. Paid and received amounts/currencies remain separate. Source minute has no verified timezone or availability. |

The same-bin history rule prevents a transaction from seeing another transaction at the same source time, even if CSV order differs. The source row ID is an audit key, never a predictor. Dataset-specific FeatureSets cannot be substituted for the 24 reference or seven implemented candidate banking features. Fitted preprocessors, resampling, calibration and thresholds must use training/validation only; the final holdout cannot drive feature or hyperparameter selection.
