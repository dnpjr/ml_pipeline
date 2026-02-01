from __future__ import annotations
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def make_models(pos_weight: float = 1.0):
    models = {
        "logreg": LogisticRegression(max_iter=5000, solver="lbfgs", class_weight="balanced"),
        "rf": RandomForestClassifier(random_state=42, class_weight="balanced_subsample"),
    }

    try:
        from xgboost import XGBClassifier  # type: ignore
        models["xgb"] = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            tree_method="hist",
            scale_pos_weight=pos_weight,
        )
    except Exception:
        pass

    return models

def grids():
    return {
        "logreg": {"C": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0]},
        "rf": {
            "n_estimators": [300, 700],
            "max_depth": [None, 6, 12],
            "min_samples_leaf": [1, 5, 10],
            "max_features": ["sqrt", 0.5],
        },
        "xgb": {
            "n_estimators": [300, 700],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [3, 4, 5],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "reg_lambda": [1.0, 5.0],
        },
    }
