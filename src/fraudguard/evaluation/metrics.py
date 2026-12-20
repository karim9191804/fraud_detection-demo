"""Dependency-free binary metric contracts; undefined is never replaced by zero."""

import math
from dataclasses import dataclass
from datetime import datetime

from fraudguard.contracts.evaluation import EvaluationSample
from fraudguard.contracts.label_history import LabelHistoryStore
from fraudguard.contracts.transaction import normalize_utc


@dataclass(frozen=True)
class Metric:
    value: float | None
    undefined_reason: str | None = None


@dataclass(frozen=True)
class BinaryMetrics:
    support: int
    positives: int
    negatives: int
    excluded_unconfirmed: int
    excluded_unavailable_transaction: int
    excluded_future_decision: int
    confusion: tuple[int, int, int, int]  # TN, FP, FN, TP
    values: tuple[tuple[str, Metric], ...]

    def get(self, name: str) -> Metric:
        return dict(self.values)[name]

    @property
    def excluded_unavailable_decision(self) -> int:
        return self.excluded_unavailable_transaction + self.excluded_future_decision


def _metric(numerator: float, denominator: float, reason: str) -> Metric:
    return Metric(numerator / denominator) if denominator else Metric(None, reason)


def binary_metrics(
    labels: tuple[bool, ...],
    scores: tuple[float, ...],
    *,
    threshold: float,
    alert_budget: int,
    fpr_limit: float,
    calibration_bins: int = 10,
    excluded_unconfirmed: int = 0,
    excluded_unavailable_transaction: int = 0,
    excluded_future_decision: int = 0,
) -> BinaryMetrics:
    if len(labels) != len(scores) or not all(type(label) is bool for label in labels):
        raise ValueError("Aligned confirmed boolean labels are required")
    if any(type(score) not in (int, float) or not math.isfinite(score)
           or not 0 <= score <= 1 for score in scores):
        raise ValueError("Finite probabilities in [0,1] are required")
    if (type(threshold) not in (int, float) or type(fpr_limit) not in (int, float)
        or not math.isfinite(threshold) or not math.isfinite(fpr_limit)
        or not (0 <= threshold <= 1 and 0 <= fpr_limit <= 1)):
        raise ValueError("Threshold and FPR limit must be in [0,1]")
    if (type(alert_budget) is not int or type(calibration_bins) is not int
        or any(type(count) is not int or count < 0 for count in (
            excluded_unconfirmed, excluded_unavailable_transaction, excluded_future_decision
        ))
        or alert_budget <= 0 or calibration_bins <= 0):
        raise ValueError("Positive alert budget and calibration bins required")
    size = len(labels)
    positives = sum(labels)
    negatives = size - positives
    predicted = tuple(score >= threshold for score in scores)
    tp = sum(label and prediction for label, prediction in zip(labels, predicted, strict=True))
    fp = sum(not label and prediction for label, prediction in zip(labels, predicted, strict=True))
    fn = positives - tp
    tn = negatives - fp
    values: dict[str, Metric] = {
        "class_prevalence": _metric(positives, size, "empty_support"),
        "precision": _metric(tp, tp + fp, "no_predicted_positives"),
        "recall": _metric(tp, positives, "no_actual_positives"),
        "false_positive_rate": _metric(fp, negatives, "no_actual_negatives"),
        "false_negative_rate": _metric(fn, positives, "no_actual_positives"),
        "brier_score": _metric(sum((score - int(label)) ** 2 for label, score
                                   in zip(labels, scores, strict=True)), size, "empty_support"),
    }
    precision, recall = values["precision"].value, values["recall"].value
    values["f1"] = (Metric(2 * precision * recall / (precision + recall)
                           if precision + recall else 0.0)
                    if precision is not None and recall is not None
                    else Metric(None, "undefined_precision_or_recall"))
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    values["mcc"] = _metric(tp * tn - fp * fn, denominator, "zero_mcc_denominator")
    if not positives or not negatives:
        values["roc_auc"] = Metric(None, "single_class_or_empty")
        values["average_precision"] = Metric(None, "single_class_or_empty")
        values["recall_at_fpr"] = Metric(None, "single_class_or_empty")
    else:
        ascending = sorted(range(size), key=lambda index: scores[index])
        positive_rank_sum = 0.0
        cursor = 0
        while cursor < size:
            end = cursor + 1
            while end < size and scores[ascending[end]] == scores[ascending[cursor]]:
                end += 1
            average_rank = (cursor + 1 + end) / 2
            positive_rank_sum += average_rank * sum(labels[ascending[index]]
                                                     for index in range(cursor, end))
            cursor = end
        auc = (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
        values["roc_auc"] = Metric(auc)
        descending = sorted(range(size), key=lambda index: (-scores[index], index))
        tp_seen = fp_seen = 0
        ap = 0.0
        best_recall = 0.0
        cursor = 0
        while cursor < size:
            end = cursor + 1
            while end < size and scores[descending[end]] == scores[descending[cursor]]:
                end += 1
            new_positives = sum(labels[descending[index]] for index in range(cursor, end))
            tp_seen += new_positives
            fp_seen += end - cursor - new_positives
            ap += new_positives / positives * tp_seen / (tp_seen + fp_seen)
            if fp_seen / negatives <= fpr_limit:
                best_recall = max(best_recall, tp_seen / positives)
            cursor = end
        values["average_precision"] = Metric(ap)
        values["recall_at_fpr"] = Metric(best_recall)
    if alert_budget > size:
        values["precision_at_alert_budget"] = Metric(None, "budget_exceeds_support")
        values["recall_at_alert_budget"] = Metric(None, "budget_exceeds_support")
    else:
        alerted = sorted(range(size), key=lambda index: (-scores[index], index))[:alert_budget]
        alert_tp = sum(labels[index] for index in alerted)
        values["precision_at_alert_budget"] = Metric(alert_tp / alert_budget)
        values["recall_at_alert_budget"] = _metric(
            alert_tp, positives, "no_actual_positives"
        )
    if size:
        error = 0.0
        for bin_index in range(calibration_bins):
            members = [index for index, score in enumerate(scores)
                       if min(int(score * calibration_bins), calibration_bins - 1) == bin_index]
            if members:
                observed = sum(labels[index] for index in members) / len(members)
                predicted_mean = sum(scores[index] for index in members) / len(members)
                error += len(members) / size * abs(observed - predicted_mean)
        values["expected_calibration_error"] = Metric(error)
    else:
        values["expected_calibration_error"] = Metric(None, "empty_support")
    return BinaryMetrics(size, positives, negatives, excluded_unconfirmed,
                         excluded_unavailable_transaction, excluded_future_decision,
                         (tn, fp, fn, tp), tuple(sorted(values.items())))


def evaluate_available_labels(
    samples: tuple[EvaluationSample, ...],
    scores: tuple[float, ...],
    *,
    as_of: datetime,
    threshold: float,
    alert_budget: int,
    fpr_limit: float,
    label_history: LabelHistoryStore | None = None,
    target_definition: str | None = None,
    dataset_provenance: str | None = None,
) -> BinaryMetrics:
    if len(samples) != len(scores):
        raise ValueError("Score count does not match evaluation samples")
    if label_history is not None and not target_definition:
        raise ValueError("Target definition required for as-of label history")
    cutoff = normalize_utc(as_of)
    unavailable_transaction = tuple(index for index, sample in enumerate(samples)
                                    if sample.transaction.effective_available_at > cutoff)
    future_decision = tuple(index for index, sample in enumerate(samples)
                            if sample.transaction.effective_available_at <= cutoff
                            and sample.features.decision_cutoff > cutoff)
    decision_eligible = tuple(index for index, sample in enumerate(samples)
                              if sample.transaction.effective_available_at <= cutoff
                              and sample.features.decision_cutoff <= cutoff)
    def known_label(index: int):
        sample = samples[index]
        if label_history is None:
            return sample.label
        tx = sample.transaction
        label = label_history.evaluation_label_as_of(
            tx.bank_namespace, tx.transaction_id, target_definition, cutoff
        )
        if label is not None and dataset_provenance is not None:
            if label.dataset_provenance != dataset_provenance:
                raise ValueError("As-of label provenance mismatch")
        if label is not None and label.state_observed_at < tx.event_time:
            raise ValueError("As-of label precedes transaction event")
        return label

    resolved = {index: known_label(index) for index in decision_eligible}
    eligible = tuple(index for index in decision_eligible
                     if resolved[index] is not None and resolved[index].usable_at(cutoff))
    return binary_metrics(
        tuple(resolved[index].value for index in eligible),
        tuple(scores[index] for index in eligible),
        threshold=threshold, alert_budget=alert_budget, fpr_limit=fpr_limit,
        excluded_unconfirmed=len(decision_eligible) - len(eligible),
        excluded_unavailable_transaction=len(unavailable_transaction),
        excluded_future_decision=len(future_decision),
    )
