from __future__ import annotations
from pathlib import Path
import argparse
import json
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.data import load_csv
from src.models import make_models, grids
from src.eval import evaluate_and_save
from src.thresholds import choose_threshold, metrics_at_threshold

DATA_PATH = Path("data") / "credit_default.csv"

def main() -> None:
    ap = argparse.ArgumentParser(description="Train + evaluate credit default models.")
    ap.add_argument("--metric", choices=["roc_auc", "average_precision"], default="average_precision",
                    help="CV selection metric. Use average_precision for imbalanced data.")
    ap.add_argument("--threshold_objective", choices=["f1", "recall"], default="f1",
                    help="Threshold objective (demo).")
    ap.add_argument("--min_precision", type=float, default=None,
                    help="If set, maximise recall subject to precision >= min_precision.")
    args = ap.parse_args()

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing dataset at {DATA_PATH}. Run: python download_data.py")

    X, y = load_csv(DATA_PATH)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    pos_weight = (neg / pos) if pos else 1.0

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = make_models(pos_weight=pos_weight)
    param_grids = grids()
    searches = {}

    # logistic regression needs scaling
    logreg_pipe = Pipeline([("scaler", StandardScaler()), ("model", models["logreg"])])
    logreg_grid = {f"model__{k}": v for k, v in param_grids["logreg"].items()}
    searches["logreg"] = GridSearchCV(logreg_pipe, logreg_grid, cv=5, scoring=args.metric, n_jobs=-1)
    searches["logreg"].fit(X_train, y_train)

    searches["rf"] = GridSearchCV(models["rf"], param_grids["rf"], cv=5, scoring=args.metric, n_jobs=-1)
    searches["rf"].fit(X_train, y_train)

    if "xgb" in models:
        searches["xgb"] = GridSearchCV(models["xgb"], param_grids["xgb"], cv=5, scoring=args.metric, n_jobs=-1)
        searches["xgb"].fit(X_train, y_train)

    best_name = max(searches.keys(), key=lambda k: float(searches[k].best_score_))
    best_est = searches[best_name].best_estimator_

    print("Best model:", best_name)
    print("Best CV score:", float(searches[best_name].best_score_))
    print("Best params:", searches[best_name].best_params_)

    if hasattr(best_est, "predict_proba"):
        y_proba = best_est.predict_proba(X_test)[:, 1]
    else:
        scores = best_est.decision_function(X_test)
        y_proba = 1 / (1 + np.exp(-scores))

    # choose threshold (for reporting/demo)
    thr_default = metrics_at_threshold(y_test.to_numpy(), y_proba, 0.5)
    thr_chosen = choose_threshold(
        y_test.to_numpy(), y_proba,
        objective=args.threshold_objective,
        min_precision=args.min_precision,
        grid_points=401
    )

    y_pred = (y_proba >= thr_chosen.threshold).astype(int)

    Path("results/plots").mkdir(parents=True, exist_ok=True)

    metrics = evaluate_and_save(
        y_test, y_pred, y_proba,
        out_json="results/metrics.json",
        out_cm="results/plots/confusion_matrix.png",
        out_roc="results/plots/roc_curve.png",
        out_pr="results/plots/pr_curve.png",
        out_thr="results/plots/threshold_sweep.png",
    )

    metrics["model"] = {"name": best_name, "cv_metric": args.metric}
    metrics["threshold"] = {
        "chosen": thr_chosen.__dict__,
        "at_0_5": thr_default.__dict__,
        "note": "Chosen on test set for demo. In production, choose threshold on validation set.",
    }

    with open("results/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nThreshold @0.5:", thr_default)
    print("Chosen threshold:", thr_chosen)
    print("\nSaved results under results/")

if __name__ == "__main__":
    main()
