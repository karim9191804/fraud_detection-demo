# Data quality and safe errors

Status: IMPLEMENTED for canonical validation and generic adaptation. `AdaptationResult.valid` requires a canonical transaction and no ERROR issues. Issues contain `code`, optional canonical `field`, and `severity`; they never contain a source value. The adapter maps Pydantic validation errors to reason codes without including validation input. Direct Pydantic errors are for trusted internal use; external APIs must expose only the safe `DataQualityIssue` representation.

| Code | Meaning |
| --- | --- |
| `UNSUPPORTED_SOURCE_SCHEMA`, `ADAPTER_NOT_CONFIGURED` | No usable adapter |
| `UNMAPPED_SOURCE_FIELD` | Payload contains an unconfigured field; field name withheld |
| `MISSING_REQUIRED`, `MISSING_OPTIONAL` | Mapped field absent; optional follows configured `error` or `omit` severity |
| `NULL_REQUIRED`, `NULL_OPTIONAL` | Field explicitly present as null; optional follows configured `error` or `omit` severity |
| `INVALID_SOURCE_VALUE`, `INVALID_TRUSTED_CLOCK` | Source conversion or trusted clock invalid |
| `UNSUPPORTED_CONTRACT_VERSION`, `INVALID_TEXT`, `INVALID_AMOUNT`, `INVALID_CURRENCY`, `INVALID_COUNTRY`, `INVALID_TIMESTAMP`, `INVALID_TIMEZONE` | Canonical field invalid |
| `MISSING_DESTINATION`, `MISSING_ORIGINAL_TRANSACTION`, `DIRECTION_MISMATCH`, `INVALID_AVAILABILITY_TIME`, `FUTURE_EVENT_TIME` | Conditional or temporal semantic violation |
| `INVALID_CANONICAL_FIELD` | Other Pydantic validation failure, such as unsupported enum |

Canonical extra fields are forbidden. Amounts must be finite, exact decimals and non-zero for supported transaction types. Unsupported string representations and precision over the shared bounds return `INVALID_AMOUNT`; no rounding is applied. Invalid event timestamps return `INVALID_TIMESTAMP`, including unsafe UTC conversion. Currency is syntactically three uppercase letters, further restricted by adapter configuration; this is not a complete ISO currency registry check. Country is syntactically two uppercase letters, not a full jurisdiction lookup. No missing event timestamp is replaced by current time.
