"""Load the housing data, check it, and split it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[4] / "datasets" / "samples" / "housing.csv"

FEATURES = ["area_sqm", "bedrooms", "age_years", "distance_km"]
TARGET = "price_thousands"
TEST_SIZE = 0.2
SPLIT_SEED = 7


def load_housing(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the data and raise ``ValueError`` if it is not safe to train on."""
    if not path.is_file():
        raise FileNotFoundError(f"No data file at {path}. Run this from a full clone.")

    frame = pd.read_csv(path)
    missing = [name for name in ["property_id", *FEATURES, TARGET] if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if frame.empty:
        raise ValueError("The data file has no rows")
    # The same property in both training and test data would leak its price.
    if frame["property_id"].isna().any() or frame["property_id"].duplicated().any():
        raise ValueError("property_id must be present and unique")

    for name in [*FEATURES, TARGET]:
        if not pd.api.types.is_numeric_dtype(frame[name]):
            raise ValueError(f"{name} must contain only numbers")
        if not np.isfinite(frame[name]).all():
            raise ValueError(f"{name} has missing or infinite values")
    if (frame[["area_sqm", "bedrooms", TARGET]] <= 0).any().any():
        raise ValueError("Area, bedrooms and price must be positive")
    if (frame[["age_years", "distance_km"]] < 0).any().any():
        raise ValueError("Age and distance cannot be negative")
    return frame


def split_housing(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test). The test part is for one final evaluation only."""
    train, test = train_test_split(frame, test_size=TEST_SIZE, random_state=SPLIT_SEED)
    return train, test
