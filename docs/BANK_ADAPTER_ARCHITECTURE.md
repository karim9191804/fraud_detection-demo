# Bank adapter architecture

Status: generic adapter IMPLEMENTED and TESTED with synthetic configuration; Swiss bank adapter PROPOSED / NOT CONFIGURED. The `TransactionAdapter` protocol accepts a source payload plus source schema identifier and returns an `AdaptationResult`. `AdapterRegistry` rejects duplicate registration and unknown schemas. There is no fallback adapter.

`GenericAdapterConfig` validates top-level mappings, source types, allowed transformations, required canonical targets, duplicate sources/targets, currencies, enum maps, adapter version, and timezone. Only predefined conversions run; configuration cannot contain executable expressions. `GenericAdapter` rejects unmapped source fields, including labels and model outputs. It supplies `schema_version`, `bank_namespace`, and trusted ingestion time itself. It reports missing optional fields as warnings, missing required fields as errors, and exposes only safe reason codes and canonical field names. It does not log or return raw source values in issues.

The Swiss class always returns `ADAPTER_NOT_CONFIGURED`. Its JSON template has no mappings or confirmed fields. A real institution must approve its data dictionary, timestamp and amount semantics, pseudonymization, permitted fields, and source schema version before configuration. Future Kaggle dataset adapters must implement the same protocol and prove both field mapping and business-semantic equivalence; no dataset is selected or mapped here.

Features, inference, AML decisions, graph construction, and policy actions are outside adapters. No historical V1 implementation or model artifact was migrated.
