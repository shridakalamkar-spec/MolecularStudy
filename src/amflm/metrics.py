"""Task losses and the manuscript metrics (RMSE, ROC-AUC)."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def task_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    task_type: str,
) -> torch.Tensor:
    """Mean loss over labeled entries. Unlabeled entries have ``mask`` 0."""

    if task_type == "regression":
        per_entry = (logits - target) ** 2
    elif task_type == "classification":
        per_entry = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    else:
        raise ValueError(f"Unknown task type '{task_type}'")
    weighted = per_entry * mask
    return weighted.sum() / mask.sum().clamp_min(1.0)


def _finite(value: float) -> float | None:
    if math.isnan(value) or math.isinf(value):
        return None
    return float(value)


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    task_names: list[str],
) -> dict:
    per_task: dict[str, float | None] = {}
    for index, name in enumerate(task_names):
        labeled = mask[:, index] > 0.5
        if not np.any(labeled):
            per_task[name] = None
            continue
        error = y_true[labeled, index] - y_pred[labeled, index]
        per_task[name] = float(np.sqrt(np.mean(error**2)))
    labeled = mask > 0.5
    if np.any(labeled):
        micro = float(np.sqrt(np.mean((y_true[labeled] - y_pred[labeled]) ** 2)))
    else:
        micro = float("nan")
    return {"rmse": _finite(micro), "per_task": per_task}


def classification_metrics(
    y_true: np.ndarray,
    probability: np.ndarray,
    mask: np.ndarray,
    task_names: list[str],
) -> dict:
    """Macro ROC-AUC over tasks that have both classes in the evaluated rows."""

    per_task: dict[str, float | None] = {}
    scores: list[float] = []
    for index, name in enumerate(task_names):
        labeled = mask[:, index] > 0.5
        labels = y_true[labeled, index]
        if labels.size == 0 or np.unique(labels).size < 2:
            per_task[name] = None
            continue
        score = float(roc_auc_score(labels, probability[labeled, index]))
        per_task[name] = score
        scores.append(score)
    macro = float(np.mean(scores)) if scores else float("nan")
    return {"roc_auc": _finite(macro), "per_task": per_task}


def score_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    task_names: list[str],
    task_type: str,
) -> dict:
    if task_type == "regression":
        metrics = regression_metrics(y_true, y_pred, mask, task_names)
        metrics["primary_metric"] = "rmse"
        metrics["primary"] = metrics["rmse"]
        metrics["higher_is_better"] = False
        return metrics
    if task_type == "classification":
        metrics = classification_metrics(y_true, y_pred, mask, task_names)
        metrics["primary_metric"] = "roc_auc"
        metrics["primary"] = metrics["roc_auc"]
        metrics["higher_is_better"] = True
        return metrics
    raise ValueError(f"Unknown task type '{task_type}'")


def is_improved(score: float | None, best: float | None, higher_is_better: bool) -> bool:
    if score is None:
        return False
    if best is None:
        return True
    return score > best if higher_is_better else score < best
