"""Swiss bank adapter template. There are no assumed institution mappings."""

from collections.abc import Mapping

from fraudguard.contracts.data_quality import AdaptationResult, DataQualityIssue


class SwissBankAdapter:
    schema_id = "swiss-bank-unconfigured"
    adapter_version = "0-proposed"

    def adapt(self, payload: Mapping[str, object], *, schema_id: str) -> AdaptationResult:
        return AdaptationResult(None, (DataQualityIssue("ADAPTER_NOT_CONFIGURED"),))
