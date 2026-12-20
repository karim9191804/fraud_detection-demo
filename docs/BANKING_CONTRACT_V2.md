# Banking posting contract v2

`BankingPostingV2` is an immutable account posting, version `2`. Its signed `amount` is the exact balance impact on `(bank_namespace, impacted_account_token)`: `DEBIT` is negative and `CREDIT` is positive. Currency is the original three-letter denomination; no FX conversion or cross-currency netting occurs. `transaction_id` identifies one logical posting within a tenant. `economic_transfer_id`, when supplied by a trusted source, links two observations of one economic transfer. It is optional and never inferred. A missing `counterparty_account_token` remains missing.

`TRANSFER` supports both directions. `INTERNAL` requires a known counterparty token; `EXTERNAL` and `UNKNOWN` can have missing context. A `REFUND` or `REVERSAL` is an independently identified posting with `original_transaction_id`; a lifecycle status change to `REVERSED` does not manufacture a compensating posting. `event_time`, trusted `ingested_at`, and optional later `data_available_at` are separate UTC-normalized instants. Identifiers are scoped by tenant. The amount parser preserves Decimal scale and rejects floats, nonfinite values, zero, excess digits and sign mismatches.

Examples: an internal CHF 123.4500 transfer may have a debit posting `-123.4500` on account A and credit `+123.4500` on B, each naming the other as counterparty and sharing an explicit transfer ID. An external transfer can expose only one side. A refund or reversal references the original posting without implying that the original status changed at the same instant. See `BIDIRECTIONAL_TRANSACTION_PROTOCOL.md` and `BANKING_V2_DATA_DICTIONARY.csv`.

`configs/banking/postings_v2.synthetic.example.json` contains seven validated synthetic postings: an internal pair, external outgoing and incoming transfers, a refund, a reversal and an incoming observation with no counterparty.

This generic representation is not a confirmed Swiss bank feed schema. Account-token topology, source linkage, refund conventions, currencies and status mappings require institution approval. Canonical v1 remains unchanged.
