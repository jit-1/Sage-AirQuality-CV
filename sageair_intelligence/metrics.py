from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -50, 50)
    return 1.0 / (1.0 + np.exp(-clipped))


def binary_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    labels = np.asarray(labels).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    false_healthy_rate = fn / (fn + tp) if (fn + tp) else 0.0
    result = {
        "threshold": float(threshold),
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "precision_unhealthy": precision_score(labels, predictions, zero_division=0),
        "recall_unhealthy": recall_score(labels, predictions, zero_division=0),
        "f1_unhealthy": f1_score(labels, predictions, zero_division=0),
        "specificity_healthy": specificity,
        "false_healthy_rate": false_healthy_rate,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    if np.unique(labels).size == 2:
        result["roc_auc"] = roc_auc_score(labels, probabilities)
        result["pr_auc"] = average_precision_score(labels, probabilities)
    else:
        result["roc_auc"] = float("nan")
        result["pr_auc"] = float("nan")
    return result


def select_operating_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    target_unhealthy_recall: float = 0.90,
) -> tuple[float, dict[str, float]]:
    candidates: list[dict[str, float]] = []
    for threshold in np.linspace(0.02, 0.98, 193):
        metrics = binary_metrics(labels, probabilities, float(threshold))
        candidates.append(metrics)

    feasible = [m for m in candidates if m["recall_unhealthy"] >= target_unhealthy_recall]
    if feasible:
        best = max(
            feasible,
            key=lambda m: (m["specificity_healthy"], m["f1_unhealthy"], -m["threshold"]),
        )
    else:
        best = max(candidates, key=lambda m: (m["f1_unhealthy"], m["recall_unhealthy"]))
    return float(best["threshold"]), best
