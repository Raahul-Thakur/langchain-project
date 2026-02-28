"""Evaluation hooks for model and agent monitoring."""

from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from app.explanations.engine import RiskExplanationEngine
from app.models.schemas import EvaluationMetrics


def compute_classification_metrics(y_true, y_pred) -> tuple[float, float, float]:
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return precision, recall, fpr


def timed_call(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    latency_ms = (time.perf_counter() - start) * 1000.0
    return result, latency_ms


def build_evaluation_snapshot(y_true, y_pred, explanations) -> EvaluationMetrics:
    precision, recall, fpr = compute_classification_metrics(y_true, y_pred)
    consistency = RiskExplanationEngine.explanation_consistency(explanations)
    return EvaluationMetrics(
        precision=precision,
        recall=recall,
        false_positive_rate=fpr,
        latency_ms=float(np.nan),
        explanation_consistency=consistency,
    )
