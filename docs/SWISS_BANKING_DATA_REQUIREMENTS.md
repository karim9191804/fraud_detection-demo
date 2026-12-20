# Swiss banking candidate data requirements

This is a bank-neutral requirements inventory, not a confirmed institution schema. `SWISS_BANKING_FIELD_MAPPING.csv` classifies each proposed field by current contract support, extension need, optionality, bank confirmation and availability. No source column name in the synthetic profile is a production mapping.

The Phase 1A and 1B audit inventories were checked against this candidate list. They explicitly mark all Swiss bank fields as proposed and unconfirmed; their legacy feature catalogs mix public placeholders, local model columns and simulation dimensions. None is accepted here as a confirmed bank input or model feature.

## Transaction feed and lifecycle

Minimum candidate posting inputs are tenant-scoped transaction identity, impacted account, signed exact amount, original currency, direction, transaction type and event time. The adapter supplies a trusted ingestion time. Economic-transfer ID, counterparty, transfer scope, original posting reference, source event ID and source availability are optional until a source contract validates them. A separate immutable `TransactionObservation` must carry status, observation time, effective time, trusted ingestion, availability, source and revision. A current status column alone cannot reconstruct historical decisions. Refunds and reversals require an original posting reference. Linked internal transfers require bank-approved reciprocal leg semantics.

## Customer and account context

Customer pseudonyms, account type and opening date, segment, risk class and KYC verification are candidate extensions only. They require purpose authorization, stable tenant-scoped tokenization, a versioned relationship or attribute observation and a known-at timestamp. No such context is present in `BankingPostingV2`; absent context remains unavailable. Sensitive attributes require explicit privacy and access review before use.

## Payment coverage

The current generic transaction enum can represent transfer, card payment, withdrawal, deposit, refund and reversal. It does not prove that a bank provides those feeds or that standing orders, instant payments, domestic versus cross-border classification or cash operations map cleanly to these categories. CHF, EUR and USD in the synthetic example are demonstration allowlist values; the real bank must provide supported currency and FX policies. Counts may span currencies; monetary sums remain within one original-currency cohort.

## Availability and controls

Every source field used by a feature needs event time, observation time where mutable, effective availability, revision identity and tenant boundary. Historical coverage must be independently asserted for each feed, account and event-type scope. Source completeness, late arrival, corrections and supersession ordering need bank certification. No field may be backfilled into an earlier decision. Candidate data are excluded from production scoring until validated contracts, feature execution configuration and model manifest are approved.
