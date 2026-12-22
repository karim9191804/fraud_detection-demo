# Increment 7B.2 Cold Start evaluation status

Phase B has no approved public prediction stream, so **no new Cold Start metric or cohort count exists**. ULB account/customer cohorts remain unsupported. PaySim and IBM cohort evaluation remains dataset-specific and blocked, with IBM additionally blocked by acquisition-lineage evidence.

No public-source validation predictions exist, so no dataset Cold Start performance or cohort support is reported. The disk-backed training-history adapter is checked against the reference index on a synthetic PaySim fixture; future and equal-time observations remain excluded by the strictly earlier source-bin policy. The approved runner constructs first-seen source indexes from training-visible metadata for each fold, then attaches supported cohort metrics to outer validation predictions.

For PaySim and IBM, the supported source-observed cohorts are known or unseen origin/account, observed or unseen counterparty, and missing or limited observable history. These are **not** bank-certified newness claims. ULB has no source account/customer IDs, so account-level and customer-level Cold Start remain unsupported; no identifiers are fabricated. Public cohort counts, metrics and uncertainty remain blocked until dataset-specific runs are approved and completed.
