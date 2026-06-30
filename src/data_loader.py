"""Data-loading helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_customer_data(path: str | Path) -> pd.DataFrame:
    """Load a telecom churn CSV file into a DataFrame."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find dataset at {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Dataset is empty: {csv_path}")

    return df
