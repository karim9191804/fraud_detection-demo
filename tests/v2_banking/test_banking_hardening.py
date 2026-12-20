"""Synthetic contract, lifecycle, label, coverage and timezone regression tests."""

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
from pathlib import Path

import pytest
from pydantic import ValidationError

from fraudguard.adapters.config import GenericAdapterConfig
from fraudguard.adapters.generic import _parse_timestamp
from fraudguard.contracts.evaluation import EvaluationLabel, EvaluationSample, LabelState
from fraudguard.contracts.feature import FeatureExecutionConfig, FeatureExecutionConfigV2
from fraudguard.contracts.label_history import (
    LabelHistoryStore,
    LabelObservation,
    OutcomeState,
)
from fraudguard.contracts.lifecycle import LifecycleStatus, TransactionObservation
from fraudguard.contracts.transaction import (
    CanonicalTransaction,
    Direction,
    TransactionStatus,
    TransactionType,
)
from fraudguard.contracts.transaction_v2 import (
    BankingPostingV2,
    TransferScope,
    group_economic_transfers,
    migrate_v1_posting,
)
from fraudguard.core.temporal_provenance import load_zone_with_provenance
from fraudguard.evaluation.asof import build_v1_sample_as_of
from fraudguard.evaluation.config import TemporalEvaluationConfig
from fraudguard.evaluation.graph_projection import project_transfer_edges_as_of
from fraudguard.evaluation.graph_protocol import GraphNodeObservation, GraphSnapshot
from fraudguard.evaluation.manifests import EvaluationManifest
from fraudguard.evaluation.metrics import evaluate_available_labels
from fraudguard.evaluation.temporal_split import TemporalSplitter
from fraudguard.feature_store import CoverageInterval, MemoryHistoricalStore
from fraudguard.feature_store.coverage_v2 import (
    Certification,
    CoverageAssertion,
    CoverageClaim,
    CoverageHistoryStore,
    EntityScope,
)
from fraudguard.feature_store.versioned import VersionedHistoricalStore
from fraudguard.features import FeatureEngine
from fraudguard.features.registry import REFERENCE_REGISTRY

START = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)


def tx(day: int, identifier: str, *, tenant: str = "bank-a", account: str = "a"):
    instant = START + day * DAY
    return CanonicalTransaction(
        schema_version="1", bank_namespace=tenant, transaction_id=identifier,
        amount="-10.00", currency="CHF", direction=Direction.DEBIT,
        transaction_type=TransactionType.CARD_PAYMENT, event_time=instant,
        ingested_at=instant, source_account_token=account,
    )


def posting(
    identifier: str, direction: Direction, amount: str, *,
    tenant: str = "bank-a", account: str = "a", counterparty: str | None = "b",
    transfer_id: str | None = None, scope: TransferScope = TransferScope.UNKNOWN,
    kind: TransactionType = TransactionType.TRANSFER,
    original: str | None = None,
) -> BankingPostingV2:
    return BankingPostingV2(
        bank_namespace=tenant, transaction_id=identifier,
        transaction_type=kind, direction=direction, amount=amount, currency="CHF",
        impacted_account_token=account, counterparty_account_token=counterparty,
        economic_transfer_id=transfer_id, transfer_scope=scope,
        original_transaction_id=original, event_time=START, ingested_at=START,
    )


def observation(
    transaction: CanonicalTransaction | BankingPostingV2, revision: str,
    status: LifecycleStatus, day: int, *, effective_day: int | None = None,
) -> TransactionObservation:
    instant = START + day * DAY
    return TransactionObservation(
        bank_namespace=transaction.bank_namespace,
        transaction_id=transaction.transaction_id, revision_id=revision,
        transaction=transaction, event_time=transaction.event_time,
        status=status, status_effective_at=(START + effective_day * DAY
                                           if effective_day is not None else None),
        status_observed_at=instant, ingested_at=instant, available_at=instant,
        source_id="synthetic-status-feed", source_snapshot="snapshot-a",
        status_provenance="synthetic-test",
    )


def label(
    identifier: str, revision: str, state: OutcomeState, day: int,
    *, tenant: str = "bank-a", target: str = "fraud_v1",
) -> LabelObservation:
    instant = START + day * DAY
    return LabelObservation(
        bank_namespace=tenant, transaction_id=identifier,
        target_definition=target, revision_id=revision, state=state,
        observed_at=instant, ingested_at=instant, available_at=instant,
        source_id="synthetic-outcomes", source_snapshot="snapshot-a",
        dataset_provenance="synthetic-test",
    )


def coverage(
    revision: str, claim: CoverageClaim, certification: Certification,
    day: int, *, source: str = "feed-a", tenant: str = "bank-a",
) -> CoverageAssertion:
    instant = START + day * DAY
    return CoverageAssertion(
        bank_namespace=tenant, entity_scope=EntityScope.ACCOUNT,
        entity_token="a", event_types=tuple(TransactionType),
        source_feed="payments", source_id=source, source_snapshot="snapshot-a",
        revision_id=revision, start=START, end=START + 4 * DAY,
        observed_at=instant, ingested_at=instant, available_at=instant,
        claim=claim, certification=certification,
        watermark=instant if claim is CoverageClaim.COMPLETE else None,
    )


def test_bidirectional_internal_transfer_counts_one_economic_event():
    debit = posting("debit", Direction.DEBIT, "-123.4500", transfer_id="flow-1",
                    scope=TransferScope.INTERNAL)
    credit = posting("credit", Direction.CREDIT, "123.4500", account="b",
                     counterparty="a", transfer_id="flow-1", scope=TransferScope.INTERNAL)
    grouped = group_economic_transfers((credit, debit, debit))
    assert len(grouped) == 1 and len(grouped[0].postings) == 2
    assert debit.amount == Decimal("-123.4500")
    assert credit.amount == Decimal("123.4500")
    assert debit.scoped_impacted_account == ("bank-a", "a")
    later_credit = BankingPostingV2.model_validate({
        **credit.model_dump(), "event_time": START + DAY,
        "ingested_at": START + DAY,
    })
    assert len(group_economic_transfers((debit, later_credit))) == 1


def test_synthetic_v2_example_covers_both_flows_and_incomplete_context():
    path = (Path(__file__).parents[2]
            / "configs/banking/postings_v2.synthetic.example.json")
    items = json.loads(path.read_text(encoding="utf-8"))
    postings = tuple(BankingPostingV2.model_validate_json(json.dumps(item)) for item in items)
    assert len(postings) == 7
    assert len(group_economic_transfers(postings)) == 6
    assert any(item.transaction_type is TransactionType.REFUND for item in postings)
    assert any(item.transaction_type is TransactionType.REVERSAL for item in postings)
    assert any(item.direction is Direction.CREDIT and item.counterparty_account_token is None
               for item in postings)
    offset_item = {**items[0], "event_time": "2026-03-01T11:00:00+01:00",
                   "ingested_at": "2026-03-01T11:00:01+01:00"}
    normalized = BankingPostingV2.model_validate_json(json.dumps(offset_item))
    assert normalized.event_time == datetime(2026, 3, 1, 10, tzinfo=UTC)


def test_external_and_missing_counterparty_remain_single_observations():
    external = posting("external", Direction.DEBIT, "-20", scope=TransferScope.EXTERNAL)
    unknown = posting("unknown", Direction.CREDIT, "20", account="b",
                      counterparty=None)
    assert len(group_economic_transfers((external, unknown))) == 2
    assert unknown.counterparty_account_token is None
    assert unknown.economic_transfer_id is None
    other_tenant = posting("debit", Direction.DEBIT, "-20", tenant="bank-b")
    assert len(group_economic_transfers((external, other_tenant))) == 2


def test_refund_reversal_and_invalid_transfer_semantics():
    refund = posting("refund", Direction.CREDIT, "10", kind=TransactionType.REFUND,
                     scope=TransferScope.UNKNOWN, transfer_id=None, original="original")
    reversal = posting("reversal", Direction.DEBIT, "-10", kind=TransactionType.REVERSAL,
                       scope=TransferScope.UNKNOWN, transfer_id=None, original="refund")
    assert refund.original_transaction_id == "original"
    assert reversal.original_transaction_id == "refund"
    with pytest.raises(ValidationError):
        posting("wrong", Direction.DEBIT, "10")
    with pytest.raises(ValidationError):
        posting("missing-original", Direction.CREDIT, "10", kind=TransactionType.REFUND,
                transfer_id=None, scope=TransferScope.UNKNOWN)
    with pytest.raises(ValidationError):
        posting("bad-internal", Direction.DEBIT, "-10", counterparty=None,
                scope=TransferScope.INTERNAL)
    with pytest.raises(ValueError, match="Linked transfer legs disagree"):
        group_economic_transfers((
            posting("a", Direction.DEBIT, "-10", transfer_id="x",
                    scope=TransferScope.INTERNAL),
            posting("b", Direction.DEBIT, "-10", account="b", counterparty="a",
                    transfer_id="x", scope=TransferScope.INTERNAL),
        ))


def test_v1_migration_is_one_way_and_does_not_invent_linkage():
    legacy = CanonicalTransaction(
        schema_version="1", bank_namespace="bank-a", transaction_id="legacy",
        amount="-5.00", currency="CHF", direction=Direction.DEBIT,
        transaction_type=TransactionType.TRANSFER, event_time=START,
        ingested_at=START, source_account_token="a", destination_account_token="b",
    )
    migrated = migrate_v1_posting(legacy)
    assert migrated.schema_version == "2"
    assert migrated.impacted_account_token == "a"
    assert migrated.counterparty_account_token == "b"
    assert migrated.economic_transfer_id is None
    assert migrated.transfer_scope is TransferScope.UNKNOWN
    assert CanonicalTransaction.model_fields["schema_version"] is not None
    with pytest.raises(ValidationError):
        CanonicalTransaction.model_validate(migrated.model_dump())


def test_lifecycle_as_of_pending_posted_reversed_and_out_of_order_ingestion():
    history = VersionedHistoricalStore()
    original = tx(0, "tx-1")
    pending = observation(original, "r1", LifecycleStatus.PENDING, 0)
    posted = observation(original, "r2", LifecycleStatus.POSTED, 2, effective_day=0)
    reversed_status = observation(original, "r3", LifecycleStatus.REVERSED, 5,
                                  effective_day=1)
    history.ingest_observation(reversed_status)
    history.ingest_observation(posted)
    assert history.ingest_observation(pending)
    assert not history.ingest_observation(pending)
    assert history.resolve_as_of("bank-a", "tx-1", START + DAY).status is LifecycleStatus.PENDING
    assert history.resolve_as_of("bank-a", "tx-1", START + 3 * DAY).status is LifecycleStatus.POSTED
    assert history.resolve_as_of("bank-a", "tx-1", START + 6 * DAY).status is (
        LifecycleStatus.REVERSED
    )
    assert history.resolve_as_of("bank-b", "tx-1", START + 6 * DAY) is None
    assert history.resolve_as_of("bank-a", "tx-1", START - DAY) is None


def test_lifecycle_conflicting_revision_and_missing_status_are_explicit():
    history = VersionedHistoricalStore()
    original = tx(0, "tx-1")
    history.ingest_observation(observation(original, "r1", LifecycleStatus.UNKNOWN, 0))
    with pytest.raises(ValueError, match="Conflicting transaction revision"):
        history.ingest_observation(observation(original, "r1", LifecycleStatus.POSTED, 0))
    with pytest.raises(ValueError, match="Ambiguous"):
        history.ingest_observation(observation(original, "r2", LifecycleStatus.POSTED, 0))


def test_future_effective_status_waits_until_its_effective_time():
    history = VersionedHistoricalStore()
    original = tx(0, "tx-1")
    history.ingest_observation(observation(original, "pending", LifecycleStatus.PENDING, 0))
    history.ingest_observation(observation(original, "future-posted",
                                            LifecycleStatus.POSTED, 1, effective_day=3))
    assert history.resolve_as_of("bank-a", "tx-1", START + 2 * DAY).status is (
        LifecycleStatus.PENDING
    )
    assert history.resolve_as_of("bank-a", "tx-1", START + 3 * DAY).status is (
        LifecycleStatus.POSTED
    )


def test_embedded_v1_status_cannot_override_as_of_history():
    history = VersionedHistoricalStore()
    base = tx(0, "status-tx")
    posted_snapshot = base.model_copy(update={"transaction_status": TransactionStatus.POSTED})
    pending_snapshot = base.model_copy(update={"transaction_status": TransactionStatus.PENDING})
    history.ingest_observation(observation(posted_snapshot, "posted", LifecycleStatus.POSTED, 2))
    history.ingest_observation(observation(pending_snapshot, "pending", LifecycleStatus.PENDING, 0))
    assert history.get("bank-a", "status-tx").transaction_status is None
    assert build_v1_sample_as_of(
        history, "bank-a", "status-tx", START
    ).transaction.transaction_status is None
    assert history.resolve_as_of("bank-a", "status-tx", START).status is LifecycleStatus.PENDING


def test_future_status_correction_cannot_change_past_features_or_parity():
    history = VersionedHistoricalStore()
    prior = tx(0, "prior")
    target = tx(4, "target")
    history.ingest_observation(observation(prior, "pending", LifecycleStatus.PENDING, 0))
    history.ingest_observation(observation(prior, "posted", LifecycleStatus.POSTED, 1))
    history.ingest_observation(observation(target, "target", LifecycleStatus.POSTED, 4))
    history.declare_coverage(CoverageInterval("bank-a", "a", target.event_time - 30 * DAY,
                                              target.event_time, target.event_time))
    offline = build_v1_sample_as_of(history, "bank-a", "target", target.event_time)
    online = FeatureEngine(history).compute(target, target.event_time)
    assert offline.features == online
    assert offline.features.by_id("tx_count_30d").value == 1
    history.ingest_observation(observation(prior, "reversed", LifecycleStatus.REVERSED, 6,
                                            effective_day=2))
    assert build_v1_sample_as_of(history, "bank-a", "target", target.event_time).features == (
        offline.features
    )
    assert FeatureEngine(history).compute(target, START + 7 * DAY).by_id("tx_count_30d").value == 0


def test_future_transaction_observation_does_not_change_past_features():
    history = VersionedHistoricalStore()
    target = tx(4, "target")
    history.ingest_observation(observation(target, "r1", LifecycleStatus.POSTED, 4))
    first = build_v1_sample_as_of(history, "bank-a", "target", target.event_time).features
    future = tx(5, "future")
    history.ingest_observation(observation(future, "r1", LifecycleStatus.POSTED, 5))
    assert build_v1_sample_as_of(history, "bank-a", "target", target.event_time).features == first


def test_rejected_status_never_enters_posted_history():
    history = VersionedHistoricalStore()
    prior = tx(0, "rejected")
    target = tx(4, "target")
    history.ingest_observation(observation(prior, "r1", LifecycleStatus.REJECTED, 1))
    history.declare_coverage(CoverageInterval("bank-a", "a", target.event_time - 30 * DAY,
                                              target.event_time, target.event_time))
    result = FeatureEngine(history).compute(target, target.event_time)
    assert result.by_id("tx_count_30d").value == 0


def test_independent_reversal_posting_is_not_a_status_overwrite():
    history = VersionedHistoricalStore()
    original = posting("original", Direction.DEBIT, "-10")
    reverse = posting("reverse", Direction.CREDIT, "10", kind=TransactionType.REVERSAL,
                      scope=TransferScope.UNKNOWN, transfer_id=None, original="original")
    history.ingest_observation(observation(original, "r1", LifecycleStatus.POSTED, 0))
    history.ingest_observation(observation(reverse, "r1", LifecycleStatus.POSTED, 0))
    assert len(history.postings_as_of("bank-a", START)) == 2
    assert history.postings_as_of("bank-b", START) == ()


def test_graph_projection_deduplicates_linked_legs_and_exposes_missing_context():
    history = VersionedHistoricalStore()
    debit = posting("debit", Direction.DEBIT, "-15", transfer_id="flow",
                    scope=TransferScope.INTERNAL)
    credit = posting("credit", Direction.CREDIT, "15", account="b", counterparty="a",
                     transfer_id="flow", scope=TransferScope.INTERNAL)
    missing = posting("missing", Direction.DEBIT, "-7", counterparty=None)
    future = posting("future", Direction.DEBIT, "-3")
    for item in (debit, credit, missing):
        history.ingest_observation(observation(item, "r1", LifecycleStatus.POSTED, 0))
    history.ingest_observation(observation(future, "r1", LifecycleStatus.POSTED, 3))
    past = project_transfer_edges_as_of(history, "bank-a", START)
    assert len(past.edges) == 1
    assert past.edges[0].transaction_id == "transfer:flow"
    assert (past.edges[0].source_token, past.edges[0].destination_token) == ("a", "b")
    assert past.missing_counterparty_postings == ("missing",)
    assert past.unlinked_posting_count == 1
    assert project_transfer_edges_as_of(history, "bank-a", START) == past
    assert project_transfer_edges_as_of(history, "bank-b", START).edges == ()
    assert len(project_transfer_edges_as_of(history, "bank-a", START + 3 * DAY).edges) == 2


def test_unlinked_internal_legs_are_withheld_to_avoid_double_counting():
    history = VersionedHistoricalStore()
    debit = posting("internal-debit", Direction.DEBIT, "-5",
                    scope=TransferScope.INTERNAL)
    credit = posting("internal-credit", Direction.CREDIT, "5", account="b",
                     counterparty="a", scope=TransferScope.INTERNAL)
    for item in (debit, credit):
        history.ingest_observation(observation(item, "r1", LifecycleStatus.POSTED, 0))
    result = project_transfer_edges_as_of(history, "bank-a", START)
    assert result.edges == ()
    assert result.unlinked_internal_postings == ("internal-credit", "internal-debit")


def test_label_history_delayed_correction_retraction_and_aml_separation():
    history = LabelHistoryStore()
    items = (
        label("tx", "unknown", OutcomeState.UNKNOWN, 0),
        label("tx", "pending", OutcomeState.PENDING, 1),
        label("tx", "fraud", OutcomeState.CONFIRMED_FRAUD, 2),
        label("tx", "corrected", OutcomeState.CONFIRMED_LEGITIMATE, 4),
        label("tx", "retracted", OutcomeState.RETRACTED, 6),
        label("tx", "reopened", OutcomeState.REOPENED, 7),
        label("tx", "aml", OutcomeState.CONFIRMED_POSITIVE, 3, target="aml_v1"),
    )
    for item in reversed(items):
        assert history.ingest(item)
    assert not history.ingest(items[0])
    assert history.evaluation_label_as_of("bank-a", "tx", "fraud_v1", START + DAY).value is None
    assert history.evaluation_label_as_of("bank-a", "tx", "fraud_v1", START + 3 * DAY).value
    assert history.evaluation_label_as_of(
        "bank-a", "tx", "fraud_v1", START + 5 * DAY
    ).value is False
    assert history.evaluation_label_as_of("bank-a", "tx", "fraud_v1", START + 6 * DAY).value is None
    assert history.evaluation_label_as_of("bank-a", "tx", "aml_v1", START + 3 * DAY).value
    assert history.evaluation_label_as_of("bank-b", "tx", "fraud_v1", START + 3 * DAY) is None
    with pytest.raises(ValueError, match="Conflicting label revision"):
        history.ingest(label("tx", "fraud", OutcomeState.CONFIRMED_LEGITIMATE, 2))


def test_coverage_certified_empty_partial_unknown_conflicting_and_uncertified():
    store = CoverageHistoryStore()
    query = ("bank-a", EntityScope.ACCOUNT, "a", "payments",
             tuple(TransactionType), START, START + 4 * DAY)
    complete = coverage("r1", CoverageClaim.COMPLETE, Certification.CERTIFIED, 4)
    assert store.resolve_as_of(*query, START + 3 * DAY).state == "MISSING"
    with pytest.raises(ValueError, match="Invalid coverage query"):
        store.resolve_as_of("bank-a", EntityScope.ACCOUNT, "a", "payments", (),
                            START, START + 4 * DAY, START + 4 * DAY)
    store.ingest(complete)
    assert store.resolve_as_of(*query, START + 4 * DAY, observed_count=0).state == (
        "CERTIFIED_EMPTY"
    )
    assert store.resolve_as_of(*query, START + 4 * DAY, observed_count=1).state == (
        "CERTIFIED_COMPLETE"
    )
    store.ingest(coverage("other", CoverageClaim.INCOMPLETE,
                          Certification.CERTIFIED, 5, source="feed-b"))
    assert store.resolve_as_of(*query, START + 5 * DAY).state == "CONFLICTING"
    assert store.complete_intervals_as_of("bank-a", "a", "payments", START + 5 * DAY) == ()
    partial = CoverageHistoryStore()
    partial.ingest(coverage("r1", CoverageClaim.PARTIAL, Certification.CERTIFIED, 4))
    assert partial.resolve_as_of(*query, START + 4 * DAY).state == "PARTIAL"
    uncertified = CoverageHistoryStore()
    uncertified.ingest(coverage("r1", CoverageClaim.COMPLETE,
                                Certification.UNCERTIFIED, 4))
    assert uncertified.resolve_as_of(*query, START + 4 * DAY).state == "UNCERTIFIED"
    assert uncertified.complete_intervals_as_of("bank-a", "a", "payments", START + 4 * DAY) == ()
    with pytest.raises(ValidationError):
        CoverageAssertion.model_validate({
            **complete.model_dump(), "watermark": START + 5 * DAY,
        })


def test_coverage_late_correction_does_not_rewrite_prior_certification():
    store = CoverageHistoryStore()
    store.ingest(coverage("complete", CoverageClaim.COMPLETE, Certification.CERTIFIED, 4))
    prior = store.complete_intervals_as_of("bank-a", "a", "payments", START + 4 * DAY)
    store.ingest(coverage("retracted", CoverageClaim.UNKNOWN,
                          Certification.RETRACTED, 6))
    assert store.complete_intervals_as_of("bank-a", "a", "payments", START + 4 * DAY) == prior
    assert store.complete_intervals_as_of("bank-a", "a", "payments", START + 6 * DAY) == ()


def test_certified_empty_history_reaches_v1_engine_only_after_availability():
    assertions = CoverageHistoryStore()
    store = VersionedHistoricalStore(assertions, "payments")
    target = tx(4, "target")
    with pytest.raises(ValueError, match="cannot mix"):
        store.declare_coverage(CoverageInterval("bank-a", "a", START,
                                                target.event_time, target.event_time))
    before = FeatureEngine(store).compute(target, target.event_time)
    assert before.by_id("tx_count_30d").value is None
    source = coverage("complete", CoverageClaim.COMPLETE, Certification.CERTIFIED, 5)
    full_window = CoverageAssertion.model_validate({
        **source.model_dump(), "start": target.event_time - 30 * DAY,
        "end": target.event_time,
    })
    assertions.ingest(full_window)
    assert FeatureEngine(store).compute(target, target.event_time) == before
    after = FeatureEngine(store).compute(target, START + 5 * DAY)
    assert after.by_id("tx_count_30d").value == 0


def test_timezone_provenance_and_daylight_saving_are_pinned():
    utc = FeatureExecutionConfigV2.from_runtime("UTC")
    zurich = FeatureExecutionConfigV2.from_runtime("Europe/Zurich")
    assert utc.identity != zurich.identity
    assert zurich.tzdb_verified and len(zurich.tzdb_sha256) == 64
    first = datetime(2026, 3, 29, 0, 30, tzinfo=UTC)
    second = datetime(2026, 3, 29, 1, 30, tzinfo=UTC)
    values = []
    for instant in (first, second):
        event = tx(0, "temporary").model_copy(update={"event_time": instant,
                                                "ingested_at": instant})
        result = FeatureEngine(MemoryHistoricalStore(), execution_config=zurich).compute(
            event, instant
        )
        assert result.execution_config_id == zurich.identity
        assert result.execution_config.version == "2"
        values.append(result.by_id("hour_of_day").value)
    assert values == [1, 3]
    fall = []
    for instant in (datetime(2026, 10, 25, 0, 30, tzinfo=UTC),
                    datetime(2026, 10, 25, 1, 30, tzinfo=UTC)):
        event = tx(0, "fall").model_copy(update={"event_time": instant,
                                           "ingested_at": instant})
        fall.append(FeatureEngine(MemoryHistoricalStore(), execution_config=zurich)
                    .compute(event, instant).by_id("hour_of_day").value)
    assert fall == [2, 2]
    forged = zurich.model_copy(update={"tzdb_sha256": "0" * 64})
    assert forged.identity != zurich.identity
    with pytest.raises(ValueError, match="timezone database differs"):
        FeatureEngine(MemoryHistoricalStore(), execution_config=forged)
    assert FeatureExecutionConfig().version == "1"
    assert FeatureExecutionConfig().identity == (
        "d73b37c561b7a3c06f06dad4d2b9ac35c3fcbd39c7729b005a8757583effbb5c"
    )
    assert len(REFERENCE_REGISTRY.feature_set().feature_ids) == 24
    with pytest.raises(ValueError, match="Invalid IANA timezone key"):
        load_zone_with_provenance("..\\secret")


def test_ambiguous_and_nonexistent_zurich_local_times_remain_rejected():
    path = Path(__file__).parents[2] / "configs/banks/generic.example.json"
    config = GenericAdapterConfig.model_validate(json.loads(path.read_text(encoding="utf-8")))
    for value in ("2026-10-25T02:30:00", "2026-03-29T02:30:00"):
        with pytest.raises(ValueError):
            _parse_timestamp(value, config)


def test_temporal_folds_resolve_each_label_cutoff_and_record_protocol_versions():
    coverage_history = CoverageHistoryStore()
    transaction_history = VersionedHistoricalStore(coverage_history, "payments")
    label_history = LabelHistoryStore()
    samples = []
    for day in range(11):
        transaction = tx(day, f"tx-{day}")
        transaction_history.ingest_observation(observation(
            transaction, "base", LifecycleStatus.POSTED, day
        ))
        label_history.ingest(label(f"tx-{day}", "base", OutcomeState.CONFIRMED_FRAUD, day))
        samples.append(build_v1_sample_as_of(
            transaction_history, "bank-a", f"tx-{day}", transaction.event_time
        ))
    label_history.ingest(label("tx-0", "corrected", OutcomeState.CONFIRMED_LEGITIMATE, 4))
    execution_id = FeatureExecutionConfig().identity
    config = TemporalEvaluationConfig(
        protocol_version="2",
        dataset_id="synthetic", dataset_provenance="synthetic-test",
        dataset_schema_version="1", feature_set_id="banking-reference",
        feature_set_version="1", feature_execution_config_id=execution_id,
        target_definition="fraud_v1", min_train_seconds=2 * 86400,
        validation_seconds=86400, holdout_start_utc=START + 9 * DAY,
        holdout_end_utc=START + 12 * DAY,
        transaction_observation_protocol_version="2",
        label_observation_protocol_version="2",
        coverage_observation_protocol_version="2",
    )
    splitter = TemporalSplitter(config, label_history=label_history,
                                transaction_history=transaction_history,
                                coverage_history=coverage_history)
    manifest = splitter.split(tuple(samples))
    assert len(manifest.folds) == 5 and manifest.holdout_indices == (9, 10)
    assert manifest.transaction_observation_protocol_version == "2"
    assert manifest.label_observation_protocol_version == "2"
    assert manifest.coverage_observation_protocol_version == "2"
    assert dict(manifest.observation_fingerprints)["label"] == label_history.identity
    assert dict(manifest.observation_fingerprints)["coverage"] == coverage_history.identity
    assert manifest.folds[0].train_indices == (0, 1)
    assert label_history.evaluation_label_as_of("bank-a", "tx-0", "fraud_v1",
                                                START + 2 * DAY).value is True
    assert label_history.evaluation_label_as_of("bank-a", "tx-0", "fraud_v1",
                                                START + 5 * DAY).value is False
    as_of = evaluate_available_labels((samples[0],), (0.8,),
        as_of=START + 2 * DAY, threshold=0.5, alert_budget=1, fpr_limit=0.1,
        label_history=label_history, target_definition="fraud_v1",
        dataset_provenance="synthetic-test")
    assert as_of.support == 1 and as_of.positives == 1
    corrected = evaluate_available_labels((samples[0],), (0.8,),
        as_of=START + 5 * DAY, threshold=0.5, alert_budget=1, fpr_limit=0.1,
        label_history=label_history, target_definition="fraud_v1",
        dataset_provenance="synthetic-test")
    assert corrected.support == 1 and corrected.positives == 0
    with pytest.raises(ValueError, match="coverage history differs"):
        TemporalSplitter(config, label_history=label_history,
                         transaction_history=transaction_history,
                         coverage_history=CoverageHistoryStore())


def test_as_of_metrics_reject_label_observed_before_transaction():
    history = LabelHistoryStore()
    transaction = tx(1, "future-event")
    features = FeatureEngine(MemoryHistoricalStore()).compute(transaction,
                                                               transaction.event_time)
    history.ingest(label("future-event", "r1", OutcomeState.CONFIRMED_FRAUD, 0))
    with pytest.raises(ValueError, match="precedes transaction"):
        evaluate_available_labels((EvaluationSample(transaction, features),), (0.9,),
            as_of=START + 2 * DAY, threshold=0.5, alert_budget=1, fpr_limit=0.1,
            label_history=history, target_definition="fraud_v1")


def test_temporal_manifest_records_v2_timezone_provenance():
    execution = FeatureExecutionConfigV2.from_runtime("Europe/Zurich")
    samples = []
    for day in range(11):
        transaction = tx(day, f"tx-{day}")
        result = FeatureEngine(MemoryHistoricalStore(), execution_config=execution).compute(
            transaction, transaction.event_time
        )
        outcome = EvaluationLabel(
            bank_namespace="bank-a", transaction_id=transaction.transaction_id,
            target_definition="fraud_v1", state=LabelState.CONFIRMED,
            value=False, state_observed_at=transaction.event_time,
            available_at=transaction.event_time, dataset_provenance="synthetic-test",
        )
        samples.append(EvaluationSample(transaction, result, outcome))
    config = TemporalEvaluationConfig(
        dataset_id="synthetic", dataset_provenance="synthetic-test",
        dataset_schema_version="1", feature_set_id="banking-reference",
        feature_set_version="1", feature_execution_config_id=execution.identity,
        target_definition="fraud_v1", min_train_seconds=2 * 86400,
        validation_seconds=86400, holdout_start_utc=START + 9 * DAY,
        holdout_end_utc=START + 12 * DAY,
    )
    manifest = TemporalSplitter(config).split(tuple(samples))
    assert dict(manifest.environment)["feature_tzdb_sha256"] == execution.tzdb_sha256
    assert dict(manifest.environment)["feature_tzdb_verified"] == "True"
    legacy_payload = manifest.model_dump()
    for name in (
        "transaction_observation_protocol_version", "label_observation_protocol_version",
        "coverage_observation_protocol_version", "observation_fingerprints",
    ):
        legacy_payload.pop(name)
    restored = EvaluationManifest.model_validate(legacy_payload)
    assert restored.identity == manifest.identity


def test_subset_coverage_contradiction_blocks_resolution_and_v1_export():
    history = CoverageHistoryStore()
    full = coverage("full", CoverageClaim.COMPLETE, Certification.CERTIFIED, 4)
    history.ingest(full)
    query = ("bank-a", EntityScope.ACCOUNT, "a", "payments",
             tuple(TransactionType), START, START + 4 * DAY)
    assert history.resolve_as_of(*query, START + 4 * DAY).state == "CERTIFIED_COMPLETE"
    earlier = history.complete_intervals_as_of("bank-a", "a", "payments", START + 4 * DAY)
    assert len(earlier) == 1
    subset = CoverageAssertion.model_validate({
        **full.model_dump(), "revision_id": "transfer-gap", "source_id": "other-source",
        "event_types": (TransactionType.TRANSFER,),
        "claim": CoverageClaim.INCOMPLETE, "watermark": None,
        "observed_at": START + 5 * DAY, "ingested_at": START + 5 * DAY,
        "available_at": START + 5 * DAY,
    })
    history.ingest(subset)
    assert history.resolve_as_of(*query, START + 4 * DAY).state == "CERTIFIED_COMPLETE"
    assert history.complete_intervals_as_of("bank-a", "a", "payments", START + 4 * DAY) == earlier
    assert history.resolve_as_of(*query, START + 5 * DAY).state == "CONFLICTING"
    assert history.complete_intervals_as_of("bank-a", "a", "payments", START + 5 * DAY) == ()
    assert VersionedHistoricalStore(history, "payments").coverage_known_at(
        "bank-a", "a", START + 5 * DAY
    ) == ()
    assert history.resolve_as_of(
        "bank-a", EntityScope.ACCOUNT, "a", "payments",
        (TransactionType.CARD_PAYMENT,), START, START + 4 * DAY, START + 5 * DAY
    ).state == "CERTIFIED_COMPLETE"
    for change in (
        {"event_types": (TransactionType.REFUND,), "source_feed": "other-feed"},
        {"event_types": (TransactionType.REFUND,), "entity_token": "other-account"},
        {"event_types": (TransactionType.REFUND,), "bank_namespace": "bank-b"},
    ):
        isolated = CoverageHistoryStore()
        isolated.ingest(full)
        isolated.ingest(CoverageAssertion.model_validate({
            **subset.model_dump(), "revision_id": "isolated", **change,
        }))
        assert isolated.resolve_as_of(*query, START + 5 * DAY).state == "CERTIFIED_COMPLETE"
        assert len(isolated.complete_intervals_as_of(
            "bank-a", "a", "payments", START + 5 * DAY
        )) == 1


def test_graph_edges_wait_for_status_and_all_transfer_legs():
    history = VersionedHistoricalStore()
    external = posting("external", Direction.DEBIT, "-2")
    debit = posting("debit", Direction.DEBIT, "-15", transfer_id="flow",
                    scope=TransferScope.INTERNAL)
    credit = posting("credit", Direction.CREDIT, "15", account="b", counterparty="a",
                     transfer_id="flow", scope=TransferScope.INTERNAL)
    history.ingest_observation(observation(external, "pending", LifecycleStatus.PENDING, 0))
    history.ingest_observation(observation(external, "posted", LifecycleStatus.POSTED, 3,
                                            effective_day=2))
    history.ingest_observation(observation(debit, "pending", LifecycleStatus.PENDING, 0))
    history.ingest_observation(observation(debit, "posted", LifecycleStatus.POSTED, 3,
                                            effective_day=2))
    history.ingest_observation(observation(credit, "posted", LifecycleStatus.POSTED, 5))
    assert project_transfer_edges_as_of(history, "bank-a", START + 2 * DAY).edges == ()
    one_leg = project_transfer_edges_as_of(history, "bank-a", START + 3 * DAY)
    assert len(one_leg.edges) == 1
    assert one_leg.edges[0].transaction_id == "posting:external"
    assert one_leg.incomplete_internal_postings == ("debit",)
    assert one_leg.edges[0].available_at == START + 3 * DAY
    nodes = (GraphNodeObservation("bank-a", "a", START),
             GraphNodeObservation("bank-a", "b", START))
    with pytest.raises(ValueError, match="Future edge"):
        GraphSnapshot("bank-a", START + 2 * DAY, nodes, one_leg.edges)
    joined = project_transfer_edges_as_of(history, "bank-a", START + 5 * DAY)
    assert len(joined.edges) == 2
    assert {item.transaction_id: item.available_at for item in joined.edges} == {
        "posting:external": START + 3 * DAY,
        "transfer:flow": START + 5 * DAY,
    }
    GraphSnapshot("bank-a", START + 5 * DAY, nodes, joined.edges)
    assert project_transfer_edges_as_of(history, "bank-b", START + 5 * DAY).edges == ()


def test_graph_edge_identity_separates_transfer_and_posting_ids():
    history = VersionedHistoricalStore()
    linked = posting("debit", Direction.DEBIT, "-3", transfer_id="same")
    unrelated = posting("same", Direction.DEBIT, "-4")
    for item in (linked, unrelated):
        history.ingest_observation(observation(item, "posted", LifecycleStatus.POSTED, 0))
    edges = project_transfer_edges_as_of(history, "bank-a", START).edges
    assert {item.transaction_id for item in edges} == {"transfer:same", "posting:same"}


def test_graph_edge_waits_for_base_availability_and_status_effective_time():
    history = VersionedHistoricalStore()
    base = posting("delayed-base", Direction.DEBIT, "-3")
    base = BankingPostingV2.model_validate({
        **base.model_dump(), "data_available_at": START + 4 * DAY,
    })
    history.ingest_observation(observation(base, "posted", LifecycleStatus.POSTED, 4,
                                            effective_day=5))
    assert project_transfer_edges_as_of(history, "bank-a", START + 4 * DAY).edges == ()
    edges = project_transfer_edges_as_of(history, "bank-a", START + 5 * DAY).edges
    assert len(edges) == 1
    assert edges[0].available_at == START + 5 * DAY


def test_exact_transfer_reconciliation_ignores_ambient_decimal_precision():
    amount = "12345678901234567890.1234567"
    debit = posting("debit", Direction.DEBIT, f"-{amount}", transfer_id="flow",
                    scope=TransferScope.INTERNAL)
    credit = posting("credit", Direction.CREDIT, amount, account="b",
                     counterparty="a", transfer_id="flow", scope=TransferScope.INTERNAL)
    expected = group_economic_transfers((debit, credit))
    with localcontext() as context:
        context.prec = 4
        assert group_economic_transfers((debit, credit)) == expected
        assert debit.amount == credit.amount.copy_negate()
