"""Conservative as-of transfer-edge preparation; no graph model is built."""

from dataclasses import dataclass
from datetime import datetime

from fraudguard.contracts.lifecycle import LifecycleStatus
from fraudguard.contracts.transaction import Direction, TransactionType, normalize_utc
from fraudguard.contracts.transaction_v2 import TransferScope, group_economic_transfers
from fraudguard.evaluation.graph_protocol import GraphEdgeObservation
from fraudguard.feature_store.versioned import VersionedHistoricalStore


@dataclass(frozen=True)
class GraphProjection:
    edges: tuple[GraphEdgeObservation, ...]
    missing_counterparty_postings: tuple[str, ...]
    unlinked_posting_count: int
    unlinked_internal_postings: tuple[str, ...]
    incomplete_internal_postings: tuple[str, ...] = ()


def project_transfer_edges_as_of(
    store: VersionedHistoricalStore, bank_namespace: str, cutoff: datetime
) -> GraphProjection:
    """Only explicit economic links de-duplicate internal debit/credit observations."""
    when = normalize_utc(cutoff)
    selected = tuple(item for item in store.posting_observations_as_of(bank_namespace, when)
                     if item.status is LifecycleStatus.POSTED
                     and item.transaction.transaction_type is TransactionType.TRANSFER
                     and item.event_time <= when
                     and item.transaction.effective_available_at <= when)
    postings = tuple(item.transaction for item in selected)
    availability = {item.transaction.scoped_transaction_id: max(
        item.transaction.effective_available_at, item.available_at,
        item.status_effective_at or item.available_at,
    ) for item in selected}
    groups = group_economic_transfers(postings)
    edges = []
    missing = []
    unlinked_internal = []
    incomplete_internal = []
    for group in groups:
        preferred = next((item for item in group.postings
                          if item.direction is Direction.DEBIT), group.postings[0])
        if (preferred.transfer_scope is TransferScope.INTERNAL
            and group.economic_transfer_id is None):
            unlinked_internal.extend(item.transaction_id for item in group.postings)
            continue
        if (preferred.transfer_scope is TransferScope.INTERNAL
            and len(group.postings) < 2):
            incomplete_internal.extend(item.transaction_id for item in group.postings)
            continue
        if preferred.counterparty_account_token is None:
            missing.extend(item.transaction_id for item in group.postings)
            continue
        source, destination = (
            (preferred.impacted_account_token, preferred.counterparty_account_token)
            if preferred.direction is Direction.DEBIT else
            (preferred.counterparty_account_token, preferred.impacted_account_token)
        )
        edges.append(GraphEdgeObservation(
            bank_namespace=bank_namespace,
            transaction_id=(f"transfer:{group.economic_transfer_id}"
                            if group.economic_transfer_id is not None else
                            f"posting:{preferred.transaction_id}"),
            source_token=source, destination_token=destination,
            event_time=preferred.event_time,
            available_at=max(availability[item.scoped_transaction_id]
                             for item in group.postings),
        ))
    return GraphProjection(
        edges=tuple(sorted(edges, key=lambda item: (item.event_time, item.transaction_id))),
        missing_counterparty_postings=tuple(sorted(missing)),
        unlinked_posting_count=sum(item.economic_transfer_id is None for item in postings),
        unlinked_internal_postings=tuple(sorted(unlinked_internal)),
        incomplete_internal_postings=tuple(sorted(incomplete_internal)),
    )
