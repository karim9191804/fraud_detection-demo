"""Synthetic temporal validation, label, cohort, metric, and graph protocol tests."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from fraudguard.contracts.evaluation import EvaluationLabel, EvaluationSample, LabelState
from fraudguard.contracts.feature import FeatureExecutionConfig
from fraudguard.contracts.transaction import CanonicalTransaction
from fraudguard.evaluation import TemporalEvaluationConfig, TemporalSplitter
from fraudguard.evaluation.cold_start import (
    assign_cohorts,
    entity_disjoint_validation_indices,
    summarize_cohorts,
)
from fraudguard.evaluation.graph_protocol import (
    GraphEdgeObservation,
    GraphNodeObservation,
    GraphSnapshot,
    validate_inductive_nodes,
)
from fraudguard.evaluation.metrics import binary_metrics, evaluate_available_labels
from fraudguard.feature_store import CoverageInterval, MemoryHistoricalStore
from fraudguard.features import FeatureEngine

START = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
CONFIG_ID = FeatureExecutionConfig().identity


def transaction(
    day: float,
    transaction_id: str,
    *,
    tenant: str = "tenant-a",
    customer: str | None = "customer-a",
    account: str = "account-a",
) -> CanonicalTransaction:
    event_time = START + day * DAY
    return CanonicalTransaction.model_validate({
        "schema_version": "1", "bank_namespace": tenant, "transaction_id": transaction_id,
        "amount": "-10", "currency": "CHF", "direction": "DEBIT",
        "transaction_type": "CARD_PAYMENT", "event_time": event_time,
        "ingested_at": event_time, "source_account_token": account,
        "customer_token": customer, "transaction_status": "POSTED",
    })


def sample(
    day: float,
    transaction_id: str,
    *,
    tenant: str = "tenant-a",
    customer: str | None = "customer-a",
    account: str = "account-a",
    label_state: LabelState = LabelState.CONFIRMED,
    label_delay: timedelta = timedelta(hours=2),
    with_label: bool = True,
) -> EvaluationSample:
    tx = transaction(day, transaction_id, tenant=tenant, customer=customer, account=account)
    features = FeatureEngine(MemoryHistoricalStore()).compute(tx, tx.ingested_at)
    label = None
    if with_label:
        observed = tx.event_time + label_delay
        label = EvaluationLabel(
            bank_namespace=tenant, transaction_id=transaction_id,
            target_definition="confirmed_fraud_v1", state=label_state,
            value=(int(day) % 2 == 0) if label_state is LabelState.CONFIRMED else None,
            state_observed_at=observed,
            available_at=observed if label_state is LabelState.CONFIRMED else None,
            dataset_provenance="synthetic-fixture",
        )
    return EvaluationSample(tx, features, label)


def records() -> tuple[EvaluationSample, ...]:
    return tuple(sample(day, f"tx-{day}") for day in range(11))


def config(**changes) -> TemporalEvaluationConfig:
    values = {
        "dataset_id": "synthetic-evaluation", "dataset_provenance": "synthetic-fixture",
        "dataset_schema_version": "1", "feature_set_id": "banking-reference",
        "feature_set_version": "1", "feature_execution_config_id": CONFIG_ID,
        "target_definition": "confirmed_fraud_v1", "folds": 5,
        "min_train_seconds": 2 * 86400, "validation_seconds": 86400,
        "holdout_start_utc": START + 9 * DAY,
        "holdout_end_utc": START + 12 * DAY,
    }
    values.update(changes)
    return TemporalEvaluationConfig.model_validate(values)


def test_default_five_expanding_folds_and_independent_holdout():
    manifest = TemporalSplitter(config()).split(records())
    assert len(manifest.folds) == 5
    assert manifest.holdout_indices == (9, 10)
    assert manifest.feature_execution_config_id == CONFIG_ID
    assert manifest.folds[0].train_indices == (0, 1)
    assert manifest.folds[0].validation_indices == (2,)
    for fold in manifest.folds:
        assert fold.train_end_utc <= fold.validation_start_utc
        assert set(fold.train_indices).isdisjoint(fold.validation_indices)
        assert set(manifest.holdout_indices).isdisjoint(
            (*fold.train_indices, *fold.validation_indices)
        )
    assert manifest.folds[4].validation_indices == (6,)
    assert manifest.cohort_definition_version == "1"
    assert manifest.folds[0].cohort_counts


def test_example_json_configuration_loads_strictly():
    path = Path(__file__).parents[2] / "configs/evaluation/temporal_kfold.example.json"
    example = TemporalEvaluationConfig.model_validate_json(path.read_text(encoding="utf-8"))
    assert example.folds == 5
    assert example.feature_execution_config_id == CONFIG_ID


def test_rolling_window_discards_old_training_observations():
    rolling = config(mode="rolling", folds=3, min_train_seconds=86400,
                     rolling_train_seconds=2 * 86400)
    manifest = TemporalSplitter(rolling).split(records())
    assert manifest.folds[0].train_indices == (0,)
    assert manifest.folds[2].train_indices == (1, 2)
    assert manifest.folds[2].validation_indices == (3,)


def test_equal_timestamps_never_cross_a_boundary():
    data = (*records(), sample(2, "same-time"))
    manifest = TemporalSplitter(config()).split(data)
    fold = manifest.folds[0]
    assert len(fold.validation_indices) == 2
    assert all(index not in fold.train_indices for index in fold.validation_indices)


def test_gap_purge_and_embargo_are_explicit():
    data = (
        sample(0, "train-0"), sample(0.75, "train-1"),
        sample(1.25, "purged"), sample(1.75, "gap"),
        sample(2, "val-1"), sample(2.5, "embargo"),
        sample(3, "val-2"), sample(9, "holdout"),
    )
    split_config = config(folds=2, min_train_seconds=86400,
                          purge_seconds=43200, gap_seconds=43200,
                          validation_seconds=43200, embargo_seconds=43200)
    manifest = TemporalSplitter(split_config).split(data)
    first = manifest.folds[0]
    assert first.train_indices == (0, 1)
    assert first.purged_indices == (2,)
    assert first.gap_indices == (3,)
    assert first.validation_indices == (4,)
    assert first.embargo_indices == (5,)
    assert 5 not in manifest.folds[1].train_indices


def test_impossible_or_empty_split_is_rejected_without_reducing_folds():
    with pytest.raises(ValidationError):
        config(mode="rolling", rolling_train_seconds=None)
    with pytest.raises(ValidationError):
        config(folds=0)
    with pytest.raises(ValueError, match="Requested folds"):
        TemporalSplitter(config(folds=20)).split(records())
    with pytest.raises(ValueError, match="holdout is empty"):
        TemporalSplitter(config(holdout_start_utc=START + 11 * DAY)).split(records())


def test_duplicate_scoped_id_is_rejected_but_same_id_across_tenants_is_allowed():
    data = (*records(), sample(3, "tx-2"))
    with pytest.raises(ValueError, match="Duplicate"):
        TemporalSplitter(config()).split(data)
    cross_tenant = (*records(), sample(2, "tx-2", tenant="tenant-b"))
    assert len(TemporalSplitter(config()).split(cross_tenant).folds) == 5


def test_delayed_or_unknown_training_labels_are_excluded_not_negative():
    data = list(records())
    data[0] = sample(0, "tx-0", label_state=LabelState.UNKNOWN)
    data[1] = sample(1, "tx-1", label_delay=4 * DAY)
    with pytest.raises(ValueError, match="No confirmed training labels"):
        TemporalSplitter(config()).split(tuple(data))
    data[0] = sample(0, "tx-0")
    first = TemporalSplitter(config()).split(tuple(data)).folds[0]
    assert first.train_indices == (0,)
    assert first.excluded_unavailable_label_indices == (1,)
    with pytest.raises(ValidationError):
        EvaluationLabel(
            bank_namespace="tenant-a", transaction_id="x",
            target_definition="confirmed_fraud_v1", state=LabelState.UNKNOWN,
            value=False, state_observed_at=START, dataset_provenance="synthetic-fixture",
        )


def test_feature_configuration_and_label_tenant_guards():
    with pytest.raises(ValueError, match="configuration mismatch"):
        TemporalSplitter(config(feature_execution_config_id="0" * 64)).split(records())
    first = sample(0, "x")
    wrong = EvaluationLabel(
        bank_namespace="other-tenant", transaction_id="x",
        target_definition="confirmed_fraud_v1", state=LabelState.CONFIRMED,
        value=True, state_observed_at=START, available_at=START,
        dataset_provenance="synthetic-fixture",
    )
    with pytest.raises(ValueError, match="Cross-tenant"):
        EvaluationSample(first.transaction, first.features, wrong)


def test_future_coverage_cannot_enter_evaluation_sample():
    original = sample(2, "future-coverage")
    feature = original.features.features[0]
    from fraudguard.contracts.feature import CoverageMetadata, CoverageStatus

    forged = feature.model_copy(update={"coverage": CoverageMetadata(
        status=CoverageStatus.COMPLETE, window_start=START,
        window_end=original.transaction.event_time,
        known_at=original.features.decision_cutoff + DAY,
    )})
    features = original.features.model_copy(update={
        "features": (forged, *original.features.features[1:])
    })
    with pytest.raises(ValueError, match="Future historical coverage"):
        EvaluationSample(original.transaction, features, original.label)


def test_manifest_is_deterministic_and_future_holdout_event_does_not_move_folds():
    baseline = TemporalSplitter(config()).split(records())
    reordered = TemporalSplitter(config()).split(tuple(reversed(records())))
    assert baseline == reordered
    assert baseline.identity == reordered.identity
    extended = TemporalSplitter(config()).split((*records(), sample(10.5, "future-holdout")))
    assert baseline.folds == extended.folds
    assert baseline.holdout_indices != extended.holdout_indices
    assert baseline.dataset_fingerprint != extended.dataset_fingerprint
    assert baseline.holdout_indices == (9, 10)  # Previously frozen manifest is unchanged.


def test_cold_start_cohorts_distinguish_training_novelty_and_missing_history():
    target = sample(4, "target", customer="customer-new", account="account-new")
    training = (sample(0, "train", customer="customer-old", account="account-old"),)
    cohorts = assign_cohorts(target, training, START + 3 * DAY)
    assert "UNSEEN_CUSTOMER_IN_TRAINING" in cohorts
    assert "UNSEEN_ACCOUNT_IN_TRAINING" in cohorts
    assert "MISSING_HISTORICAL_COVERAGE" in cohorts
    assert "BANK_NEWNESS_UNVERIFIED" in cohorts
    assert "CERTIFIED_EMPTY_HISTORY_30D" not in cohorts
    counts, overlaps = summarize_cohorts((cohorts, cohorts))
    assert dict(counts)["UNSEEN_ACCOUNT_IN_TRAINING"] == 2
    assert any("UNSEEN_ACCOUNT_IN_TRAINING" in pair[:2] for pair in overlaps)


def test_configured_cohort_subset_is_recorded():
    selected = ("KNOWN_ACCOUNT_IN_TRAINING", "MISSING_HISTORICAL_COVERAGE")
    manifest = TemporalSplitter(config(enabled_cohorts=selected)).split(records())
    assert manifest.cohort_definitions == selected
    assert set(dict(manifest.folds[0].cohort_counts)) == set(selected)
    with pytest.raises(ValidationError):
        config(enabled_cohorts=("NOT_A_COHORT",))


def test_certified_empty_and_partial_coverage_are_separate_cohorts():
    target_tx = transaction(40, "target")
    for start, expected in (
        (target_tx.event_time - 31 * DAY, "CERTIFIED_EMPTY_HISTORY_30D"),
        (target_tx.event_time - 20 * DAY, "LIMITED_HISTORICAL_COVERAGE"),
    ):
        store = MemoryHistoricalStore()
        store.declare_coverage(CoverageInterval(
            "tenant-a", "account-a", start, target_tx.event_time, target_tx.event_time
        ))
        result = FeatureEngine(store).compute(target_tx, target_tx.event_time)
        sample_with_history = EvaluationSample(target_tx, result)
        assert expected in assign_cohorts(sample_with_history, (), START + 30 * DAY)


def test_future_entity_observation_does_not_rewrite_past_cohort():
    target = sample(4, "target", customer="new", account="new-account")
    prior = (sample(0, "prior", customer="old", account="old-account"),)
    baseline = assign_cohorts(target, prior, START + 3 * DAY)
    future = sample(5, "future", customer="new", account="new-account")
    assert baseline == assign_cohorts(target, (*prior, future), START + 3 * DAY)


def test_future_event_does_not_change_past_feature_result():
    store = MemoryHistoricalStore()
    target = transaction(4, "past-target")
    engine = FeatureEngine(store)
    before = engine.compute(target, target.event_time)
    store.ingest(transaction(5, "later-event"))
    assert before == engine.compute(target, target.event_time)


def test_entity_disjoint_is_an_optional_view_within_temporal_validation():
    data = list(records())
    data[2] = sample(2, "tx-2", account="unseen-account")
    ordered = tuple(sorted(data, key=lambda item: (
        item.transaction.event_time, item.transaction.bank_namespace,
        item.transaction.transaction_id,
    )))
    fold = TemporalSplitter(config()).split(tuple(data)).folds[0]
    assert entity_disjoint_validation_indices(fold, ordered, "account") == (2,)
    assert fold.validation_indices == (2,)


def test_binary_metrics_handle_ties_single_class_and_undefined_values():
    report = binary_metrics((True, False, True, False), (0.9, 0.8, 0.7, 0.1),
                            threshold=0.5, alert_budget=2, fpr_limit=0.5)
    assert report.confusion == (1, 1, 0, 2)
    assert report.get("roc_auc").value == 0.75
    assert report.get("average_precision").value == pytest.approx(5 / 6)
    assert report.get("precision_at_alert_budget").value == 0.5
    tied = binary_metrics((True, False), (0.5, 0.5), threshold=0.5,
                          alert_budget=1, fpr_limit=0)
    assert tied.get("roc_auc").value == 0.5
    assert tied.get("average_precision").value == 0.5
    single = binary_metrics((False, False), (0.1, 0.2), threshold=0.5,
                            alert_budget=1, fpr_limit=0.1)
    assert single.get("roc_auc").value is None
    assert single.get("average_precision").undefined_reason == "single_class_or_empty"
    assert single.get("recall").value is None
    assert single.get("precision").value is None
    zero_f1 = binary_metrics((True, False), (0.1, 0.9), threshold=0.5,
                             alert_budget=1, fpr_limit=0.5)
    assert zero_f1.get("f1").value == 0
    with pytest.raises(ValueError):
        binary_metrics((True,), (0.5,), threshold=float("nan"),
                       alert_budget=1, fpr_limit=0.5)


def test_label_availability_filters_retrospective_metrics():
    confirmed = sample(0, "confirmed")
    delayed = sample(0, "delayed", label_delay=3 * DAY)
    unknown = sample(0, "unknown", label_state=LabelState.UNKNOWN)
    report = evaluate_available_labels((confirmed, delayed, unknown), (0.8, 0.6, 0.4),
        as_of=START + DAY, threshold=0.5, alert_budget=1, fpr_limit=0.1)
    assert report.support == 1
    assert report.excluded_unconfirmed == 2
    assert report.get("roc_auc").value is None


def test_graph_snapshot_rejects_future_cross_tenant_and_inductive_contamination():
    early = START + DAY
    nodes = (GraphNodeObservation("tenant-a", "a", early),
             GraphNodeObservation("tenant-a", "b", early))
    edge = GraphEdgeObservation("tenant-a", "edge-1", "a", "b", early, early)
    training = GraphSnapshot("tenant-a", early, nodes, (edge,))
    future_node = GraphNodeObservation("tenant-a", "c", early + DAY)
    with pytest.raises(ValueError, match="Future node"):
        GraphSnapshot("tenant-a", early, (*nodes, future_node), (edge,))
    with pytest.raises(ValueError, match="Cross-tenant"):
        GraphSnapshot("tenant-a", early, (GraphNodeObservation("tenant-b", "x", early),), ())
    with pytest.raises(ValueError, match="Future edge"):
        GraphSnapshot("tenant-a", early, nodes, (
            GraphEdgeObservation("tenant-a", "edge-2", "a", "b", early + DAY,
                                 early + DAY),
        ))
    evaluation = GraphSnapshot("tenant-a", early + DAY, (*nodes, future_node), (edge,))
    validate_inductive_nodes(training, evaluation, ("c",))
    with pytest.raises(ValueError, match="contamination"):
        validate_inductive_nodes(training, evaluation, ("a",))


def timed_sample(
    event_day: float, transaction_id: str, *, available_day: float,
    decision_day: float, label_day: float | None = None, tenant: str = "tenant-a",
) -> EvaluationSample:
    tx = transaction(event_day, transaction_id, tenant=tenant)
    tx = CanonicalTransaction.model_validate({
        **tx.model_dump(), "ingested_at": START + available_day * DAY,
    })
    features = FeatureEngine(MemoryHistoricalStore()).compute(
        tx, START + decision_day * DAY
    )
    observed = START + (event_day + 0.1 if label_day is None else label_day) * DAY
    label = EvaluationLabel(
        bank_namespace=tenant, transaction_id=transaction_id,
        target_definition="confirmed_fraud_v1", state=LabelState.CONFIRMED,
        value=True, state_observed_at=observed, available_at=observed,
        dataset_provenance="synthetic-fixture",
    )
    return EvaluationSample(tx, features, label)


def test_training_rejects_late_transaction_and_records_both_reasons():
    data = list(records())
    data[1] = timed_sample(1, "tx-1", available_day=4, decision_day=4)
    fold = TemporalSplitter(config()).split(tuple(data)).folds[0]
    assert fold.train_candidate_indices == (0, 1)
    assert fold.train_indices == (0,)
    assert fold.excluded_training[0].index == 1
    assert fold.excluded_training[0].reasons == (
        "transaction_unavailable_by_train_cutoff", "decision_after_train_cutoff"
    )
    assert fold.excluded_unavailable_label_indices == ()


def test_training_rejects_late_feature_decision_even_with_early_transaction():
    data = list(records())
    data[1] = timed_sample(1, "tx-1", available_day=1, decision_day=4)
    fold = TemporalSplitter(config()).split(tuple(data)).folds[0]
    assert fold.train_indices == (0,)
    assert fold.excluded_training[0].reasons == ("decision_after_train_cutoff",)


def test_validation_late_decision_stays_in_event_partition_with_reason():
    data = (*records(), sample(2, "valid-at-day-2"))
    data = tuple(timed_sample(2, "tx-2", available_day=2, decision_day=7)
                 if item.transaction.transaction_id == "tx-2" else item for item in data)
    manifest = TemporalSplitter(config()).split(data)
    fold = manifest.folds[0]
    assert len(fold.validation_partition_indices) == 2
    assert len(fold.validation_indices) == 1
    assert fold.excluded_validation[0].reasons == ("decision_after_validation_cutoff",)
    assert fold.excluded_validation[0].index not in fold.train_indices
    assert fold.excluded_validation[0].index not in manifest.holdout_indices


def test_late_arrival_is_not_backdated_or_moved_to_another_fold():
    data = (*records(), sample(2, "valid-at-day-2"))
    data = tuple(timed_sample(2, "tx-2", available_day=4, decision_day=4)
                 if item.transaction.transaction_id == "tx-2" else item for item in data)
    manifest = TemporalSplitter(config()).split(data)
    first = manifest.folds[0]
    assert first.excluded_validation[0].reasons == (
        "transaction_unavailable_by_validation_cutoff",
        "decision_after_validation_cutoff",
    )
    assert first.excluded_validation[0].index in first.validation_partition_indices
    assert all(first.excluded_validation[0].index not in fold.validation_indices
               for fold in manifest.folds)


def test_holdout_late_decision_is_excluded_without_moving_event():
    data = list(records())
    data[9] = timed_sample(9, "tx-9", available_day=9, decision_day=13)
    manifest = TemporalSplitter(config()).split(tuple(data))
    assert manifest.holdout_partition_indices == (9, 10)
    assert manifest.holdout_indices == (10,)
    assert manifest.excluded_holdout[0].index == 9
    assert manifest.excluded_holdout[0].reasons == ("decision_after_holdout_cutoff",)


def test_exact_cutoffs_are_eligible_and_keep_valid_assignments():
    baseline = TemporalSplitter(config()).split(records())
    data = list(records())
    data[1] = timed_sample(1, "tx-1", available_day=2,
                           decision_day=2, label_day=2)
    data[2] = timed_sample(2, "tx-2", available_day=3, decision_day=3)
    data[9] = timed_sample(9, "tx-9", available_day=12, decision_day=12)
    boundary = TemporalSplitter(config()).split(tuple(data))
    assert tuple((fold.train_indices, fold.validation_indices) for fold in boundary.folds) == (
        tuple((fold.train_indices, fold.validation_indices) for fold in baseline.folds)
    )
    assert boundary.holdout_indices == baseline.holdout_indices
    assert boundary.folds[0].excluded_training == ()
    assert boundary.folds[0].excluded_validation == ()
    assert boundary.excluded_holdout == ()


def test_exclusion_manifest_is_deterministic_and_tenant_scoped():
    data = (*records(), timed_sample(2, "other-tenant-valid", available_day=2,
                                     decision_day=2, tenant="tenant-b"))
    data = tuple(timed_sample(1, "tx-1", available_day=4, decision_day=4)
                 if item.transaction.transaction_id == "tx-1" else item for item in data)
    first = TemporalSplitter(config()).split(data)
    second = TemporalSplitter(config()).split(tuple(reversed(data)))
    assert first == second
    assert first.identity == second.identity
    assert len(first.folds[0].validation_indices) == 2


def test_as_of_metrics_separate_unavailable_decisions_and_labels():
    samples = (
        timed_sample(0, "valid", available_day=0, decision_day=0),
        timed_sample(0, "late-transaction", available_day=2, decision_day=2),
        timed_sample(0, "late-decision", available_day=0, decision_day=2),
        timed_sample(0, "late-label", available_day=0, decision_day=0, label_day=3),
        timed_sample(0, "exact-boundary", available_day=1, decision_day=1,
                     label_day=1),
    )
    report = evaluate_available_labels(samples, (0.9, 0.8, 0.7, 0.6, 0.5),
        as_of=START + DAY, threshold=0.5, alert_budget=1, fpr_limit=0.1)
    assert report.support == 2
    assert report.excluded_unavailable_transaction == 1
    assert report.excluded_future_decision == 1
    assert report.excluded_unavailable_decision == 2
    assert report.excluded_unconfirmed == 1
