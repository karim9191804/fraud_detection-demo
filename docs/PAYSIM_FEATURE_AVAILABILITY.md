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

Velocity windows, amount aggregates, counterparty novelty and separate transactional/behavioral/combined feature-family experiments are **not part of the initial ten fits**. They need explicit versioned definitions, strict earlier-step parity tests, independent review and a new execution scope after baseline results are known. XGBoost and LightGBM are compared on identical initial features; no algorithm specialization or hybrid weight is assigned in advance.
