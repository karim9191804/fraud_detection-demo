"""Synthetic mapping and candidate feature safeguards for Increment 5."""

import csv
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
from pathlib import Path

import pytest
from pydantic import ValidationError

from fraudguard.adapters.posting_v2 import GenericPostingAdapter, PostingAdapterConfig
from fraudguard.contracts.feature import FeatureExecutionConfigV2, FeatureStatus
from fraudguard.contracts.lifecycle import LifecycleStatus, TransactionObservation
from fraudguard.contracts.transaction import Direction, TransactionType
from fraudguard.contracts.transaction_v2 import BankingPostingV2, TransferScope
from fraudguard.feature_store.coverage_v2 import (
    Certification,
    CoverageAssertion,
    CoverageClaim,
    CoverageHistoryStore,
    EntityScope,
)
from fraudguard.feature_store.versioned import VersionedHistoricalStore
from fraudguard.features.availability_v2 import InputProfile, candidate_input_profiles
from fraudguard.features.banking_v2 import FEATURE_IDS, BidirectionalFeatureEngine
from fraudguard.features.registry import REFERENCE_REGISTRY
from fraudguard.features.source_binding import SourceFeedBinding

ROOT = Path(__file__).parents[2]
START = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)


def synthetic_config() -> PostingAdapterConfig:
    payload = json.loads((ROOT / "configs/banking/postings_v2.synthetic.mapping.json")
                         .read_text(encoding="utf-8"))
    return PostingAdapterConfig.model_validate(payload)


def synthetic_payload() -> dict[str, str]:
    return {
        "synthetic_id": "posting-1", "synthetic_kind": "WIRE",
        "synthetic_direction": "OUT", "synthetic_amount": "-123.4567",
        "synthetic_currency": "SFR", "synthetic_account": "account-a",
        "synthetic_counterparty": "account-b", "synthetic_transfer_id": "flow-1",
        "synthetic_scope": "INSIDE", "synthetic_event_time": "2026-01-01T01:00:00+01:00",
        "synthetic_status": "BOOKED",
    }


def posting(identifier: str, account: str, direction: Direction, amount: str,
            *, day: int = 0, currency: str = "CHF", counterparty: str | None = "other",
            tenant: str = "bank-a", transfer_id: str | None = None,
            scope: TransferScope = TransferScope.UNKNOWN) -> BankingPostingV2:
    instant = START + day * DAY
    return BankingPostingV2(
        bank_namespace=tenant, transaction_id=identifier,
        transaction_type=TransactionType.TRANSFER, direction=direction,
        amount=amount, currency=currency, impacted_account_token=account,
        counterparty_account_token=counterparty, economic_transfer_id=transfer_id,
        transfer_scope=scope, event_time=instant, ingested_at=instant,
    )


def add_posted(store: VersionedHistoricalStore, item: BankingPostingV2,
               available_day: int | None = None,
               source_id: str = "synthetic-feed", revision_id: str = "posted") -> bool:
    instant = START + (available_day if available_day is not None
                       else (item.event_time - START).days) * DAY
    return store.ingest_observation(TransactionObservation(
        bank_namespace=item.bank_namespace, transaction_id=item.transaction_id,
        revision_id=revision_id, transaction=item, event_time=item.event_time,
        status=LifecycleStatus.POSTED, status_observed_at=instant,
        ingested_at=instant, available_at=instant, source_id=source_id,
        source_snapshot="snapshot-1", status_provenance="synthetic-test",
    ))


def certified_history(history: CoverageHistoryStore, account: str,
                      *, tenant: str = "bank-a") -> None:
    end = START + 5 * DAY
    history.ingest(CoverageAssertion(
        bank_namespace=tenant, entity_scope=EntityScope.ACCOUNT,
        entity_token=account, event_types=tuple(TransactionType),
        source_feed="synthetic-feed", source_id="synthetic-source",
        source_snapshot="snapshot-1", revision_id="complete",
        start=end - 30 * DAY, end=end, observed_at=end,
        ingested_at=end, available_at=end, claim=CoverageClaim.COMPLETE,
        certification=Certification.CERTIFIED, watermark=end,
    ))


def synthetic_binding(*, tenant: str = "bank-a", available_at: datetime = START,
                      status: str = "SYNTHETIC_VERIFIED",
                      observation_sources: tuple[str, ...] = ("synthetic-feed",),
                      coverage_sources: tuple[str, ...] = ("synthetic-source",)
                      ) -> SourceFeedBinding:
    return SourceFeedBinding(
        bank_namespace=tenant, source_feed="synthetic-feed",
        observation_source_ids=observation_sources,
        coverage_source_ids=coverage_sources, revision_id="synthetic-v1",
        available_at=available_at, provenance="synthetic-test",
        status=status,
    )


def test_bidirectional_synthetic_mapping_and_quality_errors():
    config = synthetic_config()
    adapter = GenericPostingAdapter(config, clock=lambda: START)
    result = adapter.adapt(synthetic_payload(), schema_id=config.schema_id)
    assert result.valid and result.posting is not None
    assert result.posting.bank_namespace == "synthetic-bank"
    assert result.posting.amount == Decimal("-123.4567")
    assert result.posting.event_time == START
    assert result.posting.currency == "CHF"
    assert result.lifecycle_status is LifecycleStatus.POSTED
    assert adapter.config_id == config.identity
    assert adapter.adapt({**synthetic_payload(), "unexpected": "x"},
                         schema_id=config.schema_id).issues[0].code == "UNMAPPED_SOURCE_FIELD"
    assert adapter.adapt(synthetic_payload(), schema_id="unknown").issues[0].code == (
        "UNSUPPORTED_SOURCE_SCHEMA"
    )
    for field, value, expected in (
        ("synthetic_amount", 123.45, "INVALID_AMOUNT"),
        ("synthetic_currency", "GBP", "INVALID_SOURCE_VALUE"),
        ("synthetic_status", "FRAUD", "INVALID_SOURCE_VALUE"),
        ("synthetic_event_time", "2026-01-01T01:00:00+00:99", "INVALID_TIMESTAMP"),
    ):
        bad = adapter.adapt({**synthetic_payload(), field: value}, schema_id=config.schema_id)
        assert not bad.valid and any(issue.code == expected for issue in bad.issues)
    omitted = synthetic_payload()
    omitted.pop("synthetic_counterparty")
    omitted["synthetic_scope"] = "UNSPECIFIED"
    result = adapter.adapt(omitted, schema_id=config.schema_id)
    assert result.valid and result.posting.counterparty_account_token is None
    assert any(issue.code == "MISSING_OPTIONAL" for issue in result.issues)


def test_mapping_configuration_rejects_ambiguous_or_unsupported_rules():
    payload = synthetic_config().model_dump()
    for change in (
        {"adapter_version": "2"},
        {"source_timezone": "Not/A_Zone"},
        {"mappings": payload["mappings"][:-1] + (payload["mappings"][0],)},
        {"currency_map": {"SFR": "GBP"}},
    ):
        with pytest.raises(ValidationError):
            PostingAdapterConfig.model_validate({**payload, **change})


def test_bidirectional_features_are_point_in_time_currency_safe_and_tenant_scoped():
    coverage = CoverageHistoryStore()
    for account in ("a", "b"):
        certified_history(coverage, account)
    store = VersionedHistoricalStore(coverage, "synthetic-feed")
    debit = posting("debit", "a", Direction.DEBIT, "-123.4567",
                    counterparty="b", transfer_id="flow", scope=TransferScope.INTERNAL)
    credit = posting("credit", "b", Direction.CREDIT, "123.4567",
                     counterparty="a", transfer_id="flow", scope=TransferScope.INTERNAL)
    eur = posting("eur", "a", Direction.CREDIT, "50.00", currency="EUR")
    missing = posting("missing", "a", Direction.DEBIT, "-1.00", counterparty=None)
    other_tenant = posting("foreign", "a", Direction.CREDIT, "10000", tenant="bank-b")
    for item in (debit, credit, eur, missing, other_tenant):
        add_posted(store, item)
    target = posting("target", "a", Direction.CREDIT, "2.00", day=5)
    engine = BidirectionalFeatureEngine(
        store, source_feed="synthetic-feed", source_binding=synthetic_binding(),
        execution_config=FeatureExecutionConfigV2.from_runtime("Europe/Zurich"),
    )
    result = engine.compute(target, target.event_time)
    assert result.feature_set_id == "banking-bidirectional-candidate"
    assert result.by_id("incoming_posting_count_30d").value == 1
    assert result.by_id("outgoing_posting_count_30d").value == 2
    assert result.by_id("incoming_amount_same_currency_30d").value == Decimal(0)
    assert result.by_id("outgoing_amount_same_currency_30d").value == Decimal("-124.4567")
    assert result.by_id("net_flow_same_currency_30d").value == Decimal("-124.4567")
    assert result.by_id("distinct_counterparties_30d").status is FeatureStatus.MISSING_INPUT
    other_account = engine.compute(
        posting("target-b", "b", Direction.DEBIT, "-2", day=5), target.event_time
    )
    assert other_account.by_id("incoming_posting_count_30d").value == 1
    assert other_account.by_id("outgoing_posting_count_30d").value == 0
    assert result.manifest_compatibility_key[2] == engine.compute(
        target, target.event_time
    ).execution_config_id
    online_engine = BidirectionalFeatureEngine(
        store, source_feed="synthetic-feed", source_binding=synthetic_binding(),
        execution_config=FeatureExecutionConfigV2.from_runtime("Europe/Zurich"),
    )
    assert online_engine.compute(target, target.event_time) == result
    with localcontext() as context:
        context.prec = 4
        assert engine.compute(target, target.event_time) == result
    future = posting("late", "a", Direction.CREDIT, "999", day=1)
    add_posted(store, future, available_day=8)
    assert engine.compute(target, target.event_time) == result
    assert len(REFERENCE_REGISTRY.feature_set().feature_ids) == 24
    assert len(FEATURE_IDS) == 7
    forged = FeatureExecutionConfigV2.from_runtime("UTC").model_copy(
        update={"tzdb_sha256": "0" * 64}
    )
    with pytest.raises(ValueError, match="timezone database differs"):
        BidirectionalFeatureEngine(store, source_feed="synthetic-feed",
                                   source_binding=synthetic_binding(),
                                   execution_config=forged)
    with pytest.raises(ValueError, match="unavailable"):
        engine.compute(posting("future-target", "a", Direction.DEBIT, "-1", day=6),
                       target.event_time)


def test_feature_coverage_and_cold_start_profiles_never_fabricate_history():
    coverage = CoverageHistoryStore()
    store = VersionedHistoricalStore(coverage, "synthetic-feed")
    engine = BidirectionalFeatureEngine(
        store, source_feed="synthetic-feed", source_binding=synthetic_binding(),
        execution_config=FeatureExecutionConfigV2.from_runtime("UTC"),
    )
    target = posting("target", "new", Direction.CREDIT, "1", day=5)
    missing = engine.compute(target, target.event_time)
    assert missing.by_id("incoming_posting_count_30d").value is None
    assert missing.by_id("incoming_posting_count_30d").status is (
        FeatureStatus.HISTORY_UNAVAILABLE
    )
    certified_history(coverage, "new")
    empty = engine.compute(target, target.event_time)
    assert empty.by_id("incoming_posting_count_30d").value == 0
    assert empty.by_id("outgoing_posting_count_30d").value == 0
    profiles = candidate_input_profiles(
        known_account=False, known_customer=False, history_coverage="MISSING",
        known_counterparty=False, kyc_available=False,
        payment_context_available=False, graph_snapshot_available=False,
    )
    assert profiles[0].profile is InputProfile.TRANSACTION_ONLY and profiles[0].eligible
    assert not profiles[1].eligible and "HISTORY_MISSING" in profiles[1].unavailable_reasons
    assert not profiles[2].eligible and "GRAPH_UNAVAILABLE" in profiles[2].unavailable_reasons
    assert candidate_input_profiles(
        known_account=False, known_customer=False, history_coverage="CERTIFIED_EMPTY",
        known_counterparty=False, kyc_available=False,
        payment_context_available=False, graph_snapshot_available=False,
    )[1].eligible
    with pytest.raises(ValueError, match="coverage"):
        candidate_input_profiles(
            known_account=True, known_customer=True, history_coverage="GUESS",
            known_counterparty=True, kyc_available=True,
            payment_context_available=True, graph_snapshot_available=True,
        )


def test_dataset_mapping_template_is_explicitly_unverified():
    path = ROOT / "docs/DATASET_FEATURE_MAPPING_TEMPLATE.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows and {row["compatibility"] for row in rows} == {"UNVERIFIED"}
    assert {row["feature_id"] for row in rows} == set(FEATURE_IDS)
    assert all(row["candidate_dataset_field"] == "" for row in rows)
    with (ROOT / "docs/FEATURESET_V2_REGISTRY.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        registry = list(csv.DictReader(stream))
    assert len(registry) == 27
    assert {row["feature_id"] for row in registry if row["implementation_status"] == (
        "IMPLEMENTED"
    )} == set(FEATURE_IDS)
    assert {row["category"] for row in registry} == {
        "TRANSACTIONAL", "TEMPORAL", "VELOCITY", "BEHAVIORAL", "CASH_FLOW",
        "COUNTERPARTY", "CURRENCY", "GEOGRAPHIC", "CUSTOMER_CONTEXT",
        "COLD_START", "AML", "GRAPH",
    }
    assert all(row["swiss_confirmation"] == "UNCONFIRMED" for row in registry)
    assert all(all(value for value in row.values()) for row in registry)
    with (ROOT / "docs/FEATURE_V2_COMPATIBILITY_MATRIX.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        compatibility = list(csv.DictReader(stream))
    assert sum(row["v1_status"] == "UNCHANGED" for row in compatibility) == 24
    assert {row["feature_id"] for row in compatibility if row["v1_status"] == (
        "NOT_IN_V1"
    )} == set(FEATURE_IDS)


def test_conflicting_economic_legs_fail_before_aggregation_and_respect_cutoff():
    coverage = CoverageHistoryStore()
    certified_history(coverage, "a")
    store = VersionedHistoricalStore(coverage, "synthetic-feed")
    first = posting("debit-1", "a", Direction.DEBIT, "-50", transfer_id="flow",
                    counterparty="b", scope=TransferScope.INTERNAL)
    conflicting = posting("debit-2", "b", Direction.DEBIT, "-50", transfer_id="flow",
                          counterparty="a", scope=TransferScope.INTERNAL)
    add_posted(store, first)
    add_posted(store, posting("unrelated-1", "c", Direction.DEBIT, "-3",
                              transfer_id="unrelated-flow", counterparty="d",
                              scope=TransferScope.INTERNAL))
    add_posted(store, posting("unrelated-2", "d", Direction.DEBIT, "-3",
                              transfer_id="unrelated-flow", counterparty="c",
                              scope=TransferScope.INTERNAL))
    engine = BidirectionalFeatureEngine(
        store, source_feed="synthetic-feed", source_binding=synthetic_binding(),
        execution_config=FeatureExecutionConfigV2.from_runtime("UTC"),
    )
    target = posting("target", "a", Direction.CREDIT, "2", day=5)
    before = engine.compute(target, target.event_time)
    assert before.by_id("outgoing_posting_count_30d").value == 1
    add_posted(store, conflicting, available_day=8)
    assert engine.compute(target, target.event_time) == before
    with pytest.raises(ValueError, match="Inconsistent economic transfer linkage"):
        engine.compute(target, START + 8 * DAY)


def test_valid_internal_pair_counts_one_leg_per_account_without_fabrication():
    coverage = CoverageHistoryStore()
    certified_history(coverage, "a")
    certified_history(coverage, "b")
    store = VersionedHistoricalStore(coverage, "synthetic-feed")
    debit = posting("debit", "a", Direction.DEBIT, "-50", transfer_id="flow",
                    counterparty="b", scope=TransferScope.INTERNAL)
    credit = posting("credit", "b", Direction.CREDIT, "50", transfer_id="flow",
                     counterparty="a", scope=TransferScope.INTERNAL)
    add_posted(store, debit)
    engine = BidirectionalFeatureEngine(
        store, source_feed="synthetic-feed", source_binding=synthetic_binding(),
        execution_config=FeatureExecutionConfigV2.from_runtime("UTC"),
    )
    target_a = posting("target-a", "a", Direction.CREDIT, "1", day=5)
    only_debit = engine.compute(target_a, target_a.event_time)
    assert only_debit.by_id("outgoing_posting_count_30d").value == 1
    assert only_debit.by_id("incoming_posting_count_30d").value == 0
    add_posted(store, credit)
    assert engine.compute(target_a, target_a.event_time) == only_debit
    engine_b = BidirectionalFeatureEngine(
        store, source_feed="synthetic-feed", source_binding=synthetic_binding(tenant="bank-a"),
        execution_config=FeatureExecutionConfigV2.from_runtime("UTC"),
    )
    target_b = posting("target-b", "b", Direction.DEBIT, "-1", day=5)
    assert engine_b.compute(target_b, target_b.event_time).by_id(
        "incoming_posting_count_30d"
    ).value == 1


def test_duplicate_posting_identity_is_idempotent_or_rejected():
    coverage = CoverageHistoryStore()
    certified_history(coverage, "a")
    store = VersionedHistoricalStore(coverage, "synthetic-feed")
    debit = posting("same", "a", Direction.DEBIT, "-50")
    assert add_posted(store, debit)
    assert not add_posted(store, debit)
    conflicting = BankingPostingV2.model_validate({**debit.model_dump(), "amount": "-75"})
    with pytest.raises(ValueError, match="Conflicting logical transaction identity"):
        add_posted(store, conflicting, revision_id="other")
    engine = BidirectionalFeatureEngine(
        store, source_feed="synthetic-feed", source_binding=synthetic_binding(),
        execution_config=FeatureExecutionConfigV2.from_runtime("UTC"),
    )
    target = posting("target", "a", Direction.CREDIT, "1", day=5)
    assert engine.compute(target, target.event_time).by_id(
        "outgoing_posting_count_30d"
    ).value == 1


def test_target_identity_guard_allows_matching_and_unseen_targets_only():
    coverage = CoverageHistoryStore()
    certified_history(coverage, "a")
    store = VersionedHistoricalStore(coverage, "synthetic-feed")
    target = posting("target", "a", Direction.CREDIT, "2", day=5)
    engine = BidirectionalFeatureEngine(
        store, source_feed="synthetic-feed", source_binding=synthetic_binding(),
        execution_config=FeatureExecutionConfigV2.from_runtime("UTC"),
    )
    unseen = engine.compute(target, target.event_time)
    add_posted(store, target, available_day=8)
    assert engine.compute(target, target.event_time) == unseen
    matching = engine.compute(target, START + 8 * DAY)
    assert matching.by_id("posting_amount_signed").value == Decimal("2")
    forged = BankingPostingV2.model_validate({**target.model_dump(), "amount": "999"})
    with pytest.raises(ValueError, match="Conflicting stored target posting identity"):
        engine.compute(forged, START + 8 * DAY)
    other_tenant = posting("target", "a", Direction.CREDIT, "999", day=5,
                           tenant="bank-b")
    add_posted(store, other_tenant, available_day=8)
    assert engine.compute(target, START + 8 * DAY) == matching
    with pytest.raises(ValueError, match="tenant differs"):
        engine.compute(other_tenant, START + 8 * DAY)
    future_store = VersionedHistoricalStore(coverage, "synthetic-feed")
    future_engine = BidirectionalFeatureEngine(
        future_store, source_feed="synthetic-feed", source_binding=synthetic_binding(),
        execution_config=FeatureExecutionConfigV2.from_runtime("UTC"),
    )
    before_future = future_engine.compute(target, target.event_time)
    add_posted(future_store, forged, available_day=8)
    assert future_engine.compute(target, target.event_time) == before_future
    with pytest.raises(ValueError, match="Conflicting stored target posting identity"):
        future_engine.compute(target, START + 8 * DAY)


def test_source_binding_filters_unrelated_observations_and_records_evidence():
    coverage = CoverageHistoryStore()
    certified_history(coverage, "a")
    store = VersionedHistoricalStore(coverage, "synthetic-feed")
    unrelated = posting("unrelated", "a", Direction.DEBIT, "-50")
    add_posted(store, unrelated, source_id="unrelated-feed")
    target = posting("target", "a", Direction.CREDIT, "1", day=5)
    binding = synthetic_binding()
    engine = BidirectionalFeatureEngine(
        store, source_feed="synthetic-feed", source_binding=binding,
        execution_config=FeatureExecutionConfigV2.from_runtime("UTC"),
    )
    result = engine.compute(target, target.event_time)
    count = result.by_id("outgoing_posting_count_30d")
    assert count.value is None and count.status is FeatureStatus.HISTORY_UNAVAILABLE
    assert "UNBOUND_SOURCE_OBSERVATION" in result.history_unavailable_reasons
    assert result.source_binding_id == binding.identity
    assert result.source_feed == "synthetic-feed"
    assert result.coverage_assertion_revisions == ("complete",)
    assert result.coverage_evidence_id is not None
    add_posted(store, posting("future-unbound", "a", Direction.DEBIT, "-5", day=1),
               available_day=8, source_id="unrelated-feed")
    assert engine.compute(target, target.event_time) == result


def test_missing_uncertified_or_late_source_provenance_never_yields_zero():
    coverage = CoverageHistoryStore()
    certified_history(coverage, "a")
    store = VersionedHistoricalStore(coverage, "synthetic-feed")
    target = posting("target", "a", Direction.CREDIT, "1", day=5)
    execution = FeatureExecutionConfigV2.from_runtime("UTC")
    for binding in (
        synthetic_binding(status="UNVERIFIED"),
        synthetic_binding(available_at=START + 8 * DAY),
        synthetic_binding(coverage_sources=("unrelated-certifier",)),
    ):
        result = BidirectionalFeatureEngine(
            store, source_feed="synthetic-feed", source_binding=binding,
            execution_config=execution,
        ).compute(target, target.event_time)
        count = result.by_id("incoming_posting_count_30d")
        assert count.value is None and count.status is FeatureStatus.HISTORY_UNAVAILABLE
        assert result.history_unavailable_reasons
    with pytest.raises(TypeError):
        BidirectionalFeatureEngine(store, source_feed="synthetic-feed",
                                   execution_config=execution)
    example = SourceFeedBinding.model_validate_json(
        (ROOT / "configs/banking/source_feed_binding.synthetic.json").read_text(
            encoding="utf-8"
        )
    )
    assert example.source_feed not in example.observation_source_ids
    assert example.coverage_source_ids != example.observation_source_ids
    assert len(example.identity) == 64
    with pytest.raises(ValidationError):
        SourceFeedBinding.model_validate({
            **example.model_dump(), "observation_source_ids": ("same", "same"),
        })
