# Bank adapter architecture

Status: generic adapter IMPLEMENTED and TESTED with synthetic configuration; Swiss bank adapter PROPOSED / NOT CONFIGURED. The `TransactionAdapter` protocol accepts a source payload plus source schema identifier and returns an `AdaptationResult`. `AdapterRegistry` rejects duplicate registration and unknown schemas. There is no fallback adapter.

`GenericAdapterConfig` validates top-level mappings, source types, allowed transformations, required canonical targets, duplicate sources/targets, currencies, enum maps, adapter version, timezone, and monetary parser bounds. Only predefined conversions run; configuration cannot contain executable expressions. `GenericAdapter` takes a validated deep snapshot and private immutable copies of all five value maps. Mutating the caller's configuration or a returned copy cannot silently change runtime behavior. A SHA-256 `config_id` of canonicalized configuration JSON provides traceable adapter identity; it is an identity checksum, not a signature or model provenance proof.

The adapter rejects unmapped source fields, including labels and model outputs. It supplies `schema_version`, `bank_namespace`, and trusted ingestion time itself. Required missing and null fields are errors. Optional fields use their declared `error` or `omit` policy: `error` blocks adaptation, while `omit` yields a warning and `None`. Issues expose safe reason codes and canonical field names without raw source values.

The Swiss class always returns `ADAPTER_NOT_CONFIGURED`. Its JSON template has no mappings or confirmed fields. A real institution must approve its data dictionary, timestamp and amount semantics, pseudonymization, permitted fields, and source schema version before configuration. Future Kaggle dataset adapters must implement the same protocol and prove both field mapping and business-semantic equivalence; no dataset is selected or mapped here.

Increment 4B introduces a separate schema-2 posting contract but does not configure a real bank adapter for it. The current generic adapter still emits canonical v1 transactions only. A future v2 adapter needs approved signed-amount and account-role mapping, explicit economic-transfer linkage rules and lifecycle observation provenance. It cannot infer an incoming leg from a v1 outgoing record.

Features, inference, AML decisions, graph construction, and policy actions are outside adapters. No historical V1 implementation or model artifact was migrated.
# Increment 5 schema-2 synthetic mapping

`GenericPostingAdapter` accepts a validated version-1 `PostingAdapterConfig` and maps a synthetic source record into `BankingPostingV2`. It uses exact Decimal parsing, strict source field allowlists, explicit enum maps and UTC normalization. Lifecycle status is returned separately; a status value alone does not create the versioned `TransactionObservation` required for historical replay. `configs/banking/postings_v2.synthetic.mapping.json` demonstrates the contract. `SwissBankAdapter` remains unconfigured pending a bank-approved source dictionary and status chronology.
