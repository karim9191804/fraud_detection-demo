"""Build v1 evaluation samples through the same point-in-time engine used online."""

from datetime import datetime

from fraudguard.contracts.evaluation import EvaluationSample
from fraudguard.contracts.label_history import LabelHistoryStore
from fraudguard.contracts.transaction import CanonicalTransaction, normalize_utc
from fraudguard.feature_store.versioned import VersionedHistoricalStore
from fraudguard.features.engine import FeatureEngine


def build_v1_sample_as_of(
    store: VersionedHistoricalStore,
    bank_namespace: str,
    transaction_id: str,
    decision_cutoff: datetime,
    *,
    label_history: LabelHistoryStore | None = None,
    target_definition: str | None = None,
) -> EvaluationSample:
    """Require an observation available by cutoff; never use the latest status by default."""
    when = normalize_utc(decision_cutoff)
    observation = store.resolve_as_of(bank_namespace, transaction_id, when)
    if observation is None or not isinstance(observation.transaction, CanonicalTransaction):
        raise ValueError("No v1 transaction observation available at decision cutoff")
    if label_history is not None and not target_definition:
        raise ValueError("Target definition required for label history")
    transaction = observation.transaction.model_copy(update={"transaction_status": None})
    features = FeatureEngine(store).compute(transaction, when)
    label = (label_history.evaluation_label_as_of(
        bank_namespace, transaction_id, target_definition, when
    ) if label_history is not None else None)
    return EvaluationSample(transaction, features, label)
