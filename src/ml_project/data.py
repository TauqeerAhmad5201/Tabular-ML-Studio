from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification


def load_dataset(data_path: str | None) -> pd.DataFrame:
    """Load a CSV dataset, or generate synthetic data when no path is provided."""
    if data_path:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {data_path}")
        return pd.read_csv(path)

    features, labels = make_classification(
        n_samples=1000,
        n_features=12,
        n_informative=8,
        n_redundant=2,
        n_classes=2,
        random_state=42,
    )
    df = pd.DataFrame(features, columns=[f"feature_{idx}" for idx in range(features.shape[1])])
    df["target"] = labels
    return df
