from __future__ import annotations
import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    precision: float
    recall: float
    f1: float

def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0

def metrics_at_threshold(y_true: np.ndarray, y_proba: np.ndarray, thr: float) -> ThresholdResult:
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba).astype(float)
    y_pred = (y_proba >= thr).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return ThresholdResult(threshold=float(thr), precision=precision, recall=recall, f1=f1)

def choose_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    objective: str = "f1",
    min_precision: float | None = None,
    grid_points: int = 401,
) -> ThresholdResult:
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba).astype(float)

    thrs = np.linspace(0.01, 0.99, grid_points)
    best_score = -1.0
    best_res: ThresholdResult | None = None

    for thr in thrs:
        res = metrics_at_threshold(y_true, y_proba, float(thr))
        if min_precision is not None and res.precision < min_precision:
            continue

        score = res.f1 if objective == "f1" else res.recall
        if score > best_score:
            best_score = score
            best_res = res

    return best_res if best_res is not None else metrics_at_threshold(y_true, y_proba, 0.5)
