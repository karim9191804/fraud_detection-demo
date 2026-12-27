# PaySim baseline feature availability and experiment boundary

The verified PaySim CSV has relative simulator steps and source account IDs. It does not supply bank-certified ingestion time, absolute event time, an ISO currency, feed coverage or confirmed label availability. The restricted benchmark is retrospective simulator-step research, not a bank-ready point-in-time replay.

The first reviewed baseline uses the **same** features for XGBoost and LightGBM:

| Feature | Availability rule | Interpretation |
| --- | --- | --- |
| `amount` | Target-row amount at the simulator step | Transactional magnitude in unspecified local currency. |
| `transaction_type` | Target-row type | Transactional category; simulator types are not bank rails. |
| `prior_origin_count` | Origin events from **strictly earlier** steps | Observed historical outgoing/source activity. Equal-step records are excluded. |
| `prior_destination_count` | Destination events from **strictly earlier** steps | Observed historical incoming/destination activity. Equal-step records are excluded. |

The source `isFraud` label, `isFlaggedFraud` rule signal, `newbalanceOrig` and `newbalanceDest` are **never predictors**. The first baseline also excludes `oldbalanceOrg` and `oldbalanceDest` rather than assuming their decision-time availability. Origin/destination activity counts are visible dataset history only; the Cold Start framework marks bank-wide newness unverified and does not fabricate missing account history.

The initial ten fits are immutable. A separate `paysim-quality-v2` research feature stream is now proposed for review. It adds the following strictly earlier-step values to the four baseline features:

| Additional feature | Definition | Availability and missing-history rule |
| --- | --- | --- |
| `prior_origin_count_24_steps` | Count of observed origin events in steps `[decision_step-24, decision_step)` | Equal-step and future events excluded; zero means none in the *observed simulator file*, not certified empty bank history. |
| `prior_destination_count_24_steps` | Count of observed destination events in the same interval | Same observed-history limitation. |
| `prior_origin_amount_24_steps` | Exact sum of source `amount` for prior origin events in the same interval | Unspecified simulator currency; no conversion, target label or balances. |
| `prior_destination_amount_24_steps` | Exact sum of source `amount` for prior destination events in the same interval | Same limitation; ambient Decimal precision cannot change the result. |
| `prior_pair_count` | Count of observed origin → destination pairs in all strictly earlier steps | Zero means no observed prior pair, not bank-wide counterparty novelty. |
| `origin_amount_pattern_24_steps` | Compare target amount with the observed origin's prior 24-step mean | `NO_OBSERVED_PRIOR`, `ABOVE_PRIOR_MEAN`, or `AT_OR_BELOW_PRIOR_MEAN`; no fabricated ratio for unseen accounts. |
| `destination_amount_pattern_24_steps` | Same comparison for the observed destination | Same explicit unknown-history category. |

The three locked comparison families are transactional (`amount`, `transaction_type`), behavioral (the seven strictly prior-history features), and combined (both families plus the two current-versus-history amount patterns, eleven source features total). The patterns are combined-only because they use the current transaction amount. Both estimators must receive the same family schema in a comparison. The source hash, feature-set ID, selected family, chronological fold, fitted preprocessing schema, class support, early-stop metric and model configuration must be recorded together in every future candidate manifest. The gated research runner can select this stream only with a separate exact feature-experiment authorization; no such authorization has been issued. Baseline-v1 artifacts remain unchanged.

The generator keeps account-step aggregates and pair counts in SQLite; it only retains the current simulator step in memory. At a step boundary, it commits the previous step. Thus events with equal steps cannot see each other. Historical values are observed synthetic file history only: incomplete account coverage and true bank Cold Start remain unknown. Source `isFraud`, `isFlaggedFraud`, both post-transaction balances and both unverified pre-transaction balances remain excluded. No production or bank point-in-time claim follows from these features.

The no-fit full-source diagnostic counts nonconstant numerical values, zero and no-observed-history rates, observed account and pair recurrence, amount-pattern categories, and positive support for those cohorts. It measures these on development rows and separately by chronological outer-validation window; the final holdout is not scored. These are dataset-specific availability and usefulness diagnostics, not evidence that bank account history is complete. Any additional window, dispersion, deviation, counterparty diversity or incoming/outgoing feature requires a separately versioned feature set and an independently reviewed execution scope before public-data fitting.
