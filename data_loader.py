"""
data_loader.py
--------------
Reusable module for loading and cleaning data.
"""

import numpy as np
import pandas as pd


def load_csv(filepath: str) -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    df = pd.read_csv(filepath)
    print(f"[data_loader] Loaded {len(df)} rows, {len(df.columns)} columns from '{filepath}'")
    return df


def generate_sample_data(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic dataset for demonstration.
    Simulates: sales ~ 3.5 * advertising + 10 * season_index + noise
    """
    rng = np.random.default_rng(seed)
    advertising = rng.uniform(5, 50, n)
    season_index = rng.uniform(0, 1, n)
    noise = rng.normal(0, 15, n)
    sales = 3.5 * advertising + 10 * season_index + 50 + noise

    df = pd.DataFrame({
        "advertising": advertising,
        "season_index": season_index,
        "sales": sales
    })
    print(f"[data_loader] Generated {n} synthetic rows.")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean DataFrame:
    - Drop duplicate rows
    - Drop rows with missing values
    - Reset index
    """
    original_len = len(df)
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    removed = original_len - len(df)
    print(f"[data_loader] Cleaned data: removed {removed} rows. {len(df)} rows remaining.")
    return df


def summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for each numeric column."""
    stats = df.describe().T
    stats["skew"] = df.skew()
    stats["kurtosis"] = df.kurt()
    return stats
