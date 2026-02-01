from __future__ import annotations
from pathlib import Path
import pandas as pd


def load_csv(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load the credit default dataset from CSV.

    Returns:
        X: feature DataFrame
        y: target Series (0/1)
    """
    df = pd.read_csv(path)

    if "default" not in df.columns:
        raise ValueError("Expected a 'default' column in the dataset.")

    X = df.drop(columns=["default"])
    y = df["default"].astype(int)

    return X, y
