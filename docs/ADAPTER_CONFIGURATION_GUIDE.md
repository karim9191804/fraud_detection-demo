# Generic adapter configuration

Status: IMPLEMENTED for the synthetic example `configs/banks/generic.example.json`. Load JSON using `GenericAdapterConfig.model_validate(json.load(...))`, create `GenericAdapter(config, clock=trusted_clock)`, then call `adapt(payload, schema_id=config.schema_id)`. The clock must return an aware `datetime` from trusted runtime code. Do not map an external ingestion timestamp to `ingested_at`.

Each mapping declares `source`, `target`, `source_type`, `transform`, `required`, and `missing_policy`. Source types are `string`, `decimal_string`, and `datetime_string`. Transforms are a fixed allowlist: `text`, `decimal`, `timestamp`, `currency`, `direction`, `transaction_type`, `payment_channel`, and `transaction_status`. Optional mappings use `required: false` with either `missing_policy: omit` (warning and `None`) or `missing_policy: error` (blocking error), for both absent and explicit null input. Required mappings always error on absence or null.

Money accepts only plain signed decimal strings; no whitespace, exponent, or underscores are normalized. Optional `amount_max_characters`, `amount_max_digits`, and `amount_max_fractional_digits` can tighten the canonical safety bounds (64, 36, and 12 respectively) but cannot exceed them. No alternate money syntax is supported in v1. The adapter's immutable runtime snapshot has a stable `config_id` checksum; record it with future replay and serving metadata.

`timestamp_format` is `iso8601` or `%Y-%m-%d %H:%M:%S`. ISO event timestamps must include a full date and time through seconds. Naive event timestamps require a configured IANA `source_timezone`; ambiguous and nonexistent daylight-saving local times are rejected. Date-only values and unsupported UTC offsets are errors. Currency, direction, type, channel, and status maps are explicit. Unknown map values fail.

Example synthetic payload: `{"transaction_identifier":"tx-1","payment_amount":"-12.3400","ccy":"chf","flow":"OUT","kind":"TRANSFER","booking_time":"2026-03-01T11:00:00+01:00","debtor_account":"account-1","creditor_account":"account-2"}`. With the example mapping and trusted ingestion time `2026-03-01T12:00:00Z`, the result has tenant `synthetic-bank`, transaction `tx-1`, amount `-12.3400` as `Decimal`, currency `CHF`, and event time `2026-03-01T10:00:00Z`. These names and values are examples, not Swiss bank fields.

`configs/banks/swiss_bank.example.json` is a deliberately inactive template. It must not be passed to `GenericAdapterConfig` until an institution-specific mapping is approved and versioned.
