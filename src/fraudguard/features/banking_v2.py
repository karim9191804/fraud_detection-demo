"""Conservative point-in-time posting features; separate from FeatureSet v1."""

from datetime import datetime, timedelta
from decimal import Context, Decimal, localcontext

from fraudguard.contracts.feature import (
    CoverageMetadata,
    CoverageStatus,
    FeatureExecutionConfigV2,
    FeatureResult,
    FeatureStatus,
    FeatureValue,
)
from fraudguard.contracts.lifecycle import LifecycleStatus
from fraudguard.contracts.transaction import Direction, TransactionType, normalize_utc
from fraudguard.contracts.transaction_v2 import BankingPostingV2, group_economic_transfers
from fraudguard.core.temporal_provenance import load_zone_with_provenance
from fraudguard.feature_store.coverage_v2 import EntityScope
from fraudguard.feature_store.versioned import VersionedHistoricalStore
from fraudguard.features.source_binding import SourceFeedBinding

FEATURE_SET_ID = "banking-bidirectional-candidate"
FEATURE_SET_VERSION = "1"
FEATURE_IDS = (
    "posting_amount_signed",
    "incoming_posting_count_30d",
    "outgoing_posting_count_30d",
    "incoming_amount_same_currency_30d",
    "outgoing_amount_same_currency_30d",
    "net_flow_same_currency_30d",
    "distinct_counterparties_30d",
)
_WINDOW = timedelta(days=30)


class BankingFeatureResult(FeatureResult):
    """Candidate result with source and as-of coverage evidence for future manifests."""

    source_feed: str
    source_binding_id: str
    coverage_state: str
    coverage_assertion_revisions: tuple[str, ...]
    coverage_evidence_id: str | None
    history_unavailable_reasons: tuple[str, ...]


def _exact_sum(values: tuple[Decimal, ...]) -> Decimal:
    """Use enough local precision for every allowed source amount and the cohort size."""
    if not values:
        return Decimal(0)
    integer_digits = max(max(1, value.adjusted() + 1) for value in values)
    fractional_digits = max(max(0, -value.as_tuple().exponent) for value in values)
    precision = integer_digits + fractional_digits + len(str(len(values))) + 2
    with localcontext(Context(prec=max(96, precision))):
        return sum(values, Decimal(0))


class BidirectionalFeatureEngine:
    """One calculation path for replay and online simulation; no model manifest approval."""

    def __init__(self, store: VersionedHistoricalStore, *, source_feed: str,
                 source_binding: SourceFeedBinding,
                 execution_config: FeatureExecutionConfigV2) -> None:
        if not isinstance(source_binding, SourceFeedBinding):
            raise ValueError("A validated source binding is required")
        if (store.coverage_history is None or store.coverage_source_feed != source_feed
            or source_binding.source_feed != source_feed
            or not source_feed or source_feed != source_feed.strip()):
            raise ValueError("Certified coverage history and a source feed are required")
        if not execution_config.tzdb_verified:
            raise ValueError("Verified feature timezone provenance is required")
        _, actual = load_zone_with_provenance(execution_config.timezone_name)
        if (actual.source != execution_config.tzdb_source
            or actual.sha256 != execution_config.tzdb_sha256
            or actual.verified != execution_config.tzdb_verified
            or actual.tzdata_package_version != execution_config.tzdata_package_version):
            raise ValueError("Runtime timezone database differs from execution configuration")
        self._store = store
        self._feed = source_feed
        self._binding = SourceFeedBinding.model_validate(source_binding.model_dump())
        self._execution = execution_config

    def compute(self, target: BankingPostingV2, decision_cutoff: datetime) -> BankingFeatureResult:
        cutoff = normalize_utc(decision_cutoff)
        if target.event_time > cutoff or target.effective_available_at > cutoff:
            raise ValueError("Target posting is unavailable at decision cutoff")
        if target.bank_namespace != self._binding.bank_namespace:
            raise ValueError("Target tenant differs from source binding")
        known_target = self._store.resolve_as_of(
            target.bank_namespace, target.transaction_id, cutoff
        )
        if known_target is not None:
            if (not isinstance(known_target.transaction, BankingPostingV2)
                or known_target.transaction != target):
                raise ValueError("Conflicting stored target posting identity")
            if known_target.source_id not in self._binding.observation_source_ids:
                raise ValueError("Stored target source is not bound to the feature feed")
        start = target.event_time - _WINDOW
        binding_ready = (self._binding.status == "SYNTHETIC_VERIFIED"
                         and self._binding.available_at <= cutoff)
        coverage = (self._store.coverage_history.resolve_as_of(
            target.bank_namespace, EntityScope.ACCOUNT, target.impacted_account_token,
            self._feed, tuple(TransactionType), start, target.event_time, cutoff,
            source_ids=self._binding.coverage_source_ids,
        ) if binding_ready else None)
        evidence_id = (self._store.coverage_history.evidence_identity_as_of(
            target.bank_namespace, EntityScope.ACCOUNT, target.impacted_account_token,
            self._feed, tuple(TransactionType), start, target.event_time, cutoff,
            source_ids=self._binding.coverage_source_ids,
        ) if binding_ready else None)
        observations = self._store.posting_observations_as_of(target.bank_namespace, cutoff)
        visible_bound = tuple(item for item in observations
                              if item.source_id in self._binding.observation_source_ids
                              and item.event_time <= target.event_time
                              and item.transaction.effective_available_at <= cutoff)
        if binding_ready:
            linked_ids = {item.transaction.economic_transfer_id for item in visible_bound
                          if item.transaction.impacted_account_token
                          == target.impacted_account_token
                          and start <= item.event_time <= target.event_time
                          and item.transaction.economic_transfer_id is not None}
            if target.economic_transfer_id is not None:
                linked_ids.add(target.economic_transfer_id)
            to_validate = [item.transaction for item in visible_bound
                           if item.transaction.economic_transfer_id in linked_ids]
            if known_target is None:
                to_validate.append(target)
            try:
                group_economic_transfers(tuple(to_validate))
            except ValueError as error:
                raise ValueError("Inconsistent economic transfer linkage") from error
        unbound_history = any(
            item.source_id not in self._binding.observation_source_ids
            and item.status is LifecycleStatus.POSTED
            and item.transaction.impacted_account_token == target.impacted_account_token
            and start <= item.event_time < target.event_time
            and item.transaction.effective_available_at <= cutoff
            for item in observations
        )
        reasons = []
        if not binding_ready:
            reasons.append("SOURCE_BINDING_UNVERIFIED_OR_UNAVAILABLE")
        if coverage is None or coverage.state not in ("CERTIFIED_COMPLETE", "CERTIFIED_EMPTY"):
            reasons.append(f"COVERAGE_{coverage.state if coverage is not None else 'MISSING'}")
        if unbound_history:
            reasons.append("UNBOUND_SOURCE_OBSERVATION")
        coverage_status = (
            CoverageStatus.COMPLETE if not reasons else
            CoverageStatus.PARTIAL if coverage is not None and coverage.state == "PARTIAL"
            else CoverageStatus.UNKNOWN
        )
        metadata = CoverageMetadata(status=coverage_status, window_start=start,
                                    window_end=target.event_time)
        history_status = (
            FeatureStatus.AVAILABLE if not reasons else
            FeatureStatus.INSUFFICIENT_HISTORY if coverage_status is CoverageStatus.PARTIAL else
            FeatureStatus.HISTORY_UNAVAILABLE
        )
        prior = tuple(item.transaction for item in visible_bound
                      if item.status is LifecycleStatus.POSTED
                      and item.transaction.transaction_id != target.transaction_id
                      and item.transaction.impacted_account_token == target.impacted_account_token
                      and start <= item.event_time < target.event_time
                      and item.transaction.effective_available_at <= cutoff)
        incoming = tuple(item for item in prior if item.direction is Direction.CREDIT)
        outgoing = tuple(item for item in prior if item.direction is Direction.DEBIT)
        incoming_same = tuple(item.amount for item in incoming if item.currency == target.currency)
        outgoing_same = tuple(item.amount for item in outgoing if item.currency == target.currency)

        def historical(identifier: str, value: Decimal | int | None,
                       *, missing: tuple[str, ...] = ()) -> FeatureValue:
            status = history_status
            if status is FeatureStatus.AVAILABLE and missing:
                status = FeatureStatus.MISSING_INPUT
            return FeatureValue(
                feature_id=identifier, feature_version="1",
                value=value if status is FeatureStatus.AVAILABLE else None,
                status=status, missing_inputs=missing + tuple(reasons), coverage=metadata,
            )

        missing_counterparty = ("counterparty_account_token",) if any(
            item.counterparty_account_token is None for item in prior
        ) else ()
        incoming_total = _exact_sum(incoming_same)
        outgoing_total = _exact_sum(outgoing_same)
        features = (
            FeatureValue(feature_id="posting_amount_signed", feature_version="1",
                         value=target.amount, status=FeatureStatus.AVAILABLE),
            historical("incoming_posting_count_30d", len(incoming)),
            historical("outgoing_posting_count_30d", len(outgoing)),
            historical("incoming_amount_same_currency_30d", incoming_total),
            historical("outgoing_amount_same_currency_30d", outgoing_total),
            historical("net_flow_same_currency_30d", _exact_sum((incoming_total,
                                                                  outgoing_total))),
            historical("distinct_counterparties_30d", len({
                item.counterparty_account_token for item in prior
                if item.counterparty_account_token is not None
            }), missing=missing_counterparty),
        )
        return BankingFeatureResult(
            bank_namespace=target.bank_namespace, transaction_id=target.transaction_id,
            feature_set_id=FEATURE_SET_ID, feature_set_version=FEATURE_SET_VERSION,
            feature_timezone=self._execution.timezone_name,
            execution_config=self._execution, execution_config_id=self._execution.identity,
            decision_cutoff=cutoff, features=features,
            source_feed=self._feed, source_binding_id=self._binding.identity,
            coverage_state=coverage.state if coverage is not None else "MISSING",
            coverage_assertion_revisions=(coverage.assertion_revisions
                                          if coverage is not None else ()),
            coverage_evidence_id=evidence_id,
            history_unavailable_reasons=tuple(reasons),
        )
