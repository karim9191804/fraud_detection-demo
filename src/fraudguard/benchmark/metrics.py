"""Deterministic binary benchmark metrics with explicit undefined states."""

from math import isfinite, sqrt
from statistics import mean, pstdev


def evaluate_binary(labels: tuple[int, ...], probabilities: tuple[float, ...], *,
                    threshold: float = 0.5, alert_budget: int = 0,
                    target_fpr: float = 0.01) -> dict:
    if (not labels or len(labels) != len(probabilities)
        or any(type(label) is not int or label not in (0, 1) for label in labels)
        or any(not isinstance(value, float | int) or isinstance(value, bool)
               or not isfinite(value) or not 0 <= value <= 1 for value in probabilities)
        or not 0 <= threshold <= 1 or not 0 <= target_fpr <= 1
        or alert_budget < 0):
        raise ValueError("Invalid binary evaluation input")
    positives = sum(labels)
    negatives = len(labels) - positives
    predictions = tuple(int(score >= threshold) for score in probabilities)
    tp = sum(label == 1 and prediction == 1
             for label, prediction in zip(labels, predictions, strict=True))
    fp = sum(label == 0 and prediction == 1
             for label, prediction in zip(labels, predictions, strict=True))
    fn = positives - tp
    tn = negatives - fp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / positives if positives else None
    f1 = (2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None
    mcc_denominator = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / mcc_denominator if mcc_denominator else None
    order = sorted(range(len(labels)), key=lambda index: (-probabilities[index], index))
    points = [(0.0, 0.0)]
    average_precision = 0.0
    seen_positive = seen_negative = 0
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and probabilities[order[end]] == probabilities[order[position]]:
            end += 1
        group = order[position:end]
        group_positive = sum(labels[index] for index in group)
        seen_positive += group_positive
        seen_negative += len(group) - group_positive
        if positives and group_positive:
            average_precision += (group_positive / positives) * (
                seen_positive / (seen_positive + seen_negative)
            )
        if positives and negatives:
            points.append((seen_negative / negatives, seen_positive / positives))
        position = end
    roc_auc = None
    recall_at_fpr = None
    if positives and negatives:
        roc_auc = sum((right[0] - left[0]) * (left[1] + right[1]) / 2
                      for left, right in zip(points, points[1:], strict=False))
        recall_at_fpr = max(tpr for fpr, tpr in points if fpr <= target_fpr)
    chosen = order[:min(alert_budget, len(order))]
    selected_positive = sum(labels[index] for index in chosen)
    budget_precision = selected_positive / len(chosen) if chosen else None
    budget_recall = selected_positive / positives if positives else None
    brier = mean((score - label) ** 2 for label, score in zip(labels, probabilities, strict=False))
    calibration_error = 0.0
    for bucket in range(10):
        selected = [index for index, score in enumerate(probabilities)
                    if min(9, int(score * 10)) == bucket]
        if selected:
            calibration_error += (len(selected) / len(labels)) * abs(
                mean(probabilities[index] for index in selected)
                - mean(labels[index] for index in selected)
            )
    return {
        "observations": len(labels), "positive": positives, "negative": negatives,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "average_precision": average_precision if positives else None,
        "roc_auc": roc_auc, "precision": precision, "recall": recall,
        "f1": f1, "mcc": mcc,
        "false_positive_rate": fp / negatives if negatives else None,
        "false_negative_rate": fn / positives if positives else None,
        "alert_budget_precision": budget_precision,
        "alert_budget_recall": budget_recall,
        "recall_at_target_fpr": recall_at_fpr,
        "brier": brier, "calibration_error": calibration_error,
        "undefined_reasons": tuple(name for name, condition in (
            ("NO_POSITIVE_LABELS", not positives), ("NO_NEGATIVE_LABELS", not negatives),
        ) if condition),
        "alert_budget_scope": "CONDITIONAL_ON_EVALUATED_LABELS",
    }


def summarize_fold_stability(fold_reports: tuple[dict, ...]) -> dict:
    values = [report["average_precision"] for report in fold_reports
              if report["average_precision"] is not None]
    return {"defined_folds": len(values), "total_folds": len(fold_reports),
            "mean_average_precision": mean(values) if values else None,
            "sd_average_precision": pstdev(values) if len(values) > 1 else None}


def evaluate_cohorts(labels: tuple[int, ...], probabilities: tuple[float, ...],
                     cohorts: tuple[tuple[str, ...], ...]) -> dict[str, dict]:
    if len(labels) != len(cohorts) or len(labels) != len(probabilities):
        raise ValueError("Cohort assignments do not align with observations")
    names = sorted({name for assignment in cohorts for name in assignment})
    return {name: evaluate_binary(
        tuple(labels[index] for index, assignment in enumerate(cohorts)
              if name in assignment),
        tuple(probabilities[index] for index, assignment in enumerate(cohorts)
              if name in assignment),
    ) for name in names}


def wilson_recall_interval(true_positive: int, positives: int,
                           z: float = 1.96) -> tuple[float, float] | None:
    if positives < 0 or true_positive < 0 or true_positive > positives:
        raise ValueError("Invalid recall counts")
    if positives == 0:
        return None
    estimate = true_positive / positives
    denominator = 1 + z * z / positives
    center = (estimate + z * z / (2 * positives)) / denominator
    half_width = z * sqrt(estimate * (1 - estimate) / positives
                          + z * z / (4 * positives * positives)) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)
