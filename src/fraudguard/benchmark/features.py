"""Versioned benchmark predictors, separate from bank FeatureSets and labels."""

from dataclasses import dataclass
from decimal import Decimal

from fraudguard.benchmark.contracts import BenchmarkRecord, Value


@dataclass(frozen=True)
class BenchmarkFeatureSpec:
    dataset_id: str
    feature_set_id: str
    feature_set_version: str
    feature_id: str
    feature_version: str
    source_fields: str
    business_definition: str
    computation: str
    data_type: str
    temporal_availability: str
    missing_policy: str
    train_serve_policy: str
    limitations: str


FEATURE_SETS = {
    "paysim-v2": "paysim-restricted-v1",
    "ulb-creditcard-v3": "ulb-anonymous-v1",
    "ibm-aml-hi-small-v8": "ibm-aml-restricted-v1",
}


def _spec(dataset: str, identifier: str, fields: str, definition: str,
          computation: str, data_type: str, limitation: str) -> BenchmarkFeatureSpec:
    return BenchmarkFeatureSpec(dataset, FEATURE_SETS[dataset], "1", identifier, "1",
                                fields, definition, computation, data_type,
                                "SOURCE_EVENT_OR_STRICTLY_PRIOR_SOURCE_BIN",
                                "EXCLUDE_ROW_IF_REQUIRED_VALUE_INVALID",
                                "SAME_SOURCE_FIELDS_AND_PRIOR_ONLY_REPLAY",
                                limitation)


REGISTRY = (
    _spec("paysim-v2", "amount", "amount", "Synthetic transaction amount", "direct",
          "decimal", "Source local currency has no verified ISO code"),
    _spec("paysim-v2", "transaction_type", "type", "Synthetic transaction category", "direct",
          "category", "Simulator categories are not bank rails"),
    _spec("paysim-v2", "prior_origin_count", "step|nameOrig", "Earlier-step origin activity",
          "strictly earlier step count", "integer", "Observable dataset history only"),
    _spec("paysim-v2", "prior_destination_count", "step|nameDest",
          "Earlier-step destination activity", "strictly earlier step count", "integer",
          "Observable dataset history only"),
    *(_spec("ulb-creditcard-v3", f"V{i}", f"V{i}", "Anonymous PCA component",
            "direct", "decimal", "PCA meaning and bank feature equivalence unknown")
      for i in range(1, 29)),
    _spec("ulb-creditcard-v3", "amount", "Amount", "Card transaction amount", "direct",
          "decimal", "Per-row currency and account identity absent"),
    *(_spec("ibm-aml-hi-small-v8", name, field, definition, "direct", data_type,
            "Synthetic transfer, not an observed bank posting") for name, field, definition,
      data_type in (
          ("amount_received", "Amount Received", "Received-side amount", "decimal"),
          ("receiving_currency", "Receiving Currency", "Received-side named currency",
           "category"),
          ("amount_paid", "Amount Paid", "Paid-side amount", "decimal"),
          ("payment_currency", "Payment Currency", "Paid-side named currency", "category"),
          ("payment_format", "Payment Format", "Source payment format", "category"),
      )),
    _spec("ibm-aml-hi-small-v8", "prior_sender_count", "Timestamp|From Bank|Account",
          "Earlier-minute sender activity", "strictly earlier minute count", "integer",
          "Source timezone and trusted availability unknown"),
    _spec("ibm-aml-hi-small-v8", "prior_receiver_count", "Timestamp|To Bank|Account",
          "Earlier-minute receiver activity", "strictly earlier minute count", "integer",
          "Source timezone and trusted availability unknown"),
)


def extract_features(target: BenchmarkRecord,
                     prior: tuple[BenchmarkRecord, ...]) -> tuple[tuple[str, Value], ...]:
    if any(item.dataset_id != target.dataset_id
           or item.source_file_sha256 != target.source_file_sha256
           or item.time_bin >= target.time_bin for item in prior):
        raise ValueError("History must be from one dataset and strictly earlier bins")
    values = dict(target.predictors)
    if target.dataset_id == "paysim-v2":
        values["prior_origin_count"] = Decimal(sum(
            item.grouping_ids[0] == target.grouping_ids[0] for item in prior
        ))
        values["prior_destination_count"] = Decimal(sum(
            item.grouping_ids[1] == target.grouping_ids[1] for item in prior
        ))
    elif target.dataset_id == "ibm-aml-hi-small-v8":
        values["prior_sender_count"] = Decimal(sum(
            item.grouping_ids[0] == target.grouping_ids[0] for item in prior
        ))
        values["prior_receiver_count"] = Decimal(sum(
            item.grouping_ids[1] == target.grouping_ids[1] for item in prior
        ))
    expected = tuple(spec.feature_id for spec in REGISTRY if spec.dataset_id == target.dataset_id)
    if set(values) != set(expected):
        raise ValueError("FeatureSet mismatch")
    return tuple((name, values[name]) for name in expected)


def build_feature_rows_reference(records: tuple[BenchmarkRecord, ...]) -> tuple[
    tuple[tuple[str, Value], ...], ...
]:
    """Quadratic small-fixture oracle retained for optimized engine parity."""
    if not records:
        return ()
    if len({(item.dataset_id, item.source_file_sha256) for item in records}) != 1:
        raise ValueError("Mixed source files cannot share benchmark history")
    ordered = sorted(enumerate(records), key=lambda pair: (pair[1].time_bin,
                                                             pair[1].source_row))
    prior: list[BenchmarkRecord] = []
    output: list[tuple[tuple[str, Value], ...] | None] = [None] * len(records)
    position = 0
    while position < len(ordered):
        end = position + 1
        while end < len(ordered) and ordered[end][1].time_bin == ordered[position][1].time_bin:
            end += 1
        for original_index, item in ordered[position:end]:
            output[original_index] = extract_features(item, tuple(prior))
        prior.extend(item for _, item in ordered[position:end])
        position = end
    return tuple(item for item in output if item is not None)


def build_feature_rows(records: tuple[BenchmarkRecord, ...]) -> tuple[
    tuple[tuple[str, Value], ...], ...
]:
    """Compatibility API; large jobs must consume ``iter_feature_rows`` directly."""
    if not records:
        return ()
    from fraudguard.benchmark.scalable import ScalableFeatureConfig, iter_feature_rows

    config = ScalableFeatureConfig(records[0].dataset_id, records[0].source_file_sha256)
    by_source_row = {item.record.source_row: item.values
                     for item in iter_feature_rows(records, config)}
    return tuple(by_source_row[item.source_row] for item in records)
