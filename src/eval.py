from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay,
    average_precision_score,
    PrecisionRecallDisplay,
)

def _mkdir_parent(p: str | Path) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)

def save_confusion_matrix(y_true, y_pred, out_path: str) -> None:
    _mkdir_parent(out_path)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    plt.figure()
    disp.plot()
    plt.title("Confusion matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def save_roc(y_true, y_proba, out_path: str) -> None:
    _mkdir_parent(out_path)
    plt.figure()
    RocCurveDisplay.from_predictions(y_true, y_proba)
    plt.title("ROC curve")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def save_pr(y_true, y_proba, out_path: str) -> None:
    _mkdir_parent(out_path)
    plt.figure()
    PrecisionRecallDisplay.from_predictions(y_true, y_proba)
    plt.title("Precision–Recall curve")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def save_threshold_sweep(y_true, y_proba, out_path: str) -> None:
    _mkdir_parent(out_path)
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba).astype(float)
    thrs = np.linspace(0.01, 0.99, 199)
    prec, rec, f1 = [], [], []
    for t in thrs:
        y_pred = (y_proba >= t).astype(int)
        tp = ((y_true == 1) & (y_pred == 1)).sum()
        fp = ((y_true == 0) & (y_pred == 1)).sum()
        fn = ((y_true == 1) & (y_pred == 0)).sum()
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = (2*p*r/(p+r)) if (p+r) else 0.0
        prec.append(p); rec.append(r); f1.append(f)
    plt.figure()
    plt.plot(thrs, prec, label="precision")
    plt.plot(thrs, rec, label="recall")
    plt.plot(thrs, f1, label="f1")
    plt.title("Threshold sweep")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def evaluate_and_save(
    y_true,
    y_pred,
    y_proba,
    *,
    out_json: str,
    out_cm: str,
    out_roc: str,
    out_pr: str,
    out_thr: str,
) -> dict:
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    roc_auc = float(roc_auc_score(y_true, y_proba))
    pr_auc = float(average_precision_score(y_true, y_proba))
    metrics = {"roc_auc": roc_auc, "pr_auc": pr_auc, "report": report}

    _mkdir_parent(out_json)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    save_confusion_matrix(y_true, y_pred, out_cm)
    save_roc(y_true, y_proba, out_roc)
    save_pr(y_true, y_proba, out_pr)
    save_threshold_sweep(y_true, y_proba, out_thr)
    return metrics
