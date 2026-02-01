from __future__ import annotations
from pathlib import Path
import pandas as pd

def main() -> None:
    from ucimlrepo import fetch_ucirepo
    out_path = Path("data") / "credit_default.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = fetch_ucirepo(id=350)
    X = dataset.data.features
    y = dataset.data.targets
    if hasattr(y, "shape") and y.shape[1] == 1:
        y = y.iloc[:, 0]
    else:
        y = y.squeeze()
    df = pd.concat([X, y.rename("default")], axis=1)
    df["default"] = df["default"].astype(int)
    df.to_csv(out_path, index=False)
    print(f"Saved: {out_path} (shape={df.shape})")

if __name__ == "__main__":
    main()
