"""Compare candidate models, and save the chosen one as plain JSON."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from house_prices.data import FEATURES, TARGET

FORMAT_VERSION = 1
LINEAR = "linear, all features"


def candidates() -> dict[str, tuple[RegressorMixin, list[str]]]:
    """Return each model with the columns it may use, simplest first."""
    return {
        "predict the mean": (DummyRegressor(), FEATURES),
        "linear, area only": (LinearRegression(), ["area_sqm"]),
        LINEAR: (LinearRegression(), FEATURES),
        "random forest": (RandomForestRegressor(n_estimators=200, random_state=0), FEATURES),
    }


def compare(train: pd.DataFrame) -> dict[str, float]:
    """Return each candidate's mean cross-validated RMSE, using training rows only."""
    folds = KFold(n_splits=5, shuffle=True, random_state=0)
    return {
        name: float(
            -cross_val_score(
                model, train[columns], train[TARGET], cv=folds, scoring="neg_root_mean_squared_error"
            ).mean()
        )
        for name, (model, columns) in candidates().items()
    }


def _is_number(value: object) -> bool:
    # bool is a subclass of int, so True would otherwise be accepted as 1.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class PriceModel:
    """A linear model, plus the feature ranges it was trained on."""

    intercept: float
    coefficients: dict[str, float]
    ranges: dict[str, tuple[float, float]]

    @classmethod
    def fit(cls, train: pd.DataFrame) -> PriceModel:
        fitted = LinearRegression().fit(train[FEATURES], train[TARGET])
        return cls(
            intercept=float(fitted.intercept_),
            coefficients={n: float(c) for n, c in zip(FEATURES, fitted.coef_, strict=True)},
            ranges={n: (float(train[n].min()), float(train[n].max())) for n in FEATURES},
        )

    def predict(self, home: Mapping[str, object]) -> float:
        """Return a price in thousands, or raise ``ValueError`` for input it cannot support."""
        if set(home) != set(FEATURES):
            raise ValueError(f"Expected exactly these fields: {FEATURES}")
        total = self.intercept
        for name in FEATURES:
            value = home[name]
            if not _is_number(value):
                raise ValueError(f"{name} must be a finite number")
            low, high = self.ranges[name]
            if not low <= value <= high:
                raise ValueError(f"{name}={value:g} is outside the training range {low:g} to {high:g}")
            if name == "bedrooms" and value != int(value):
                raise ValueError("bedrooms must be a whole number")
            total += self.coefficients[name] * value
        return total

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        document = {"format_version": FORMAT_VERSION, **asdict(self)}
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> PriceModel:
        """Read and check a saved model. Unlike pickle, JSON cannot run code when loaded."""
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError(f"{path} is not valid JSON") from error

        if not isinstance(document, dict) or document.get("format_version") != FORMAT_VERSION:
            raise ValueError("Unsupported model file")
        intercept = document.get("intercept")
        coefficients = document.get("coefficients")
        ranges = document.get("ranges")
        if not _is_number(intercept):
            raise ValueError("Model file has an invalid intercept")
        for section in (coefficients, ranges):
            if not isinstance(section, dict) or set(section) != set(FEATURES):
                raise ValueError("Model file does not match the expected features")
        if not all(_is_number(value) for value in coefficients.values()):
            raise ValueError("Model file has an invalid coefficient")
        for pair in ranges.values():
            valid = isinstance(pair, list) and len(pair) == 2 and all(_is_number(v) for v in pair)
            if not valid or pair[0] > pair[1]:
                raise ValueError("Model file has an invalid range")
        return cls(intercept, coefficients, {name: (low, high) for name, (low, high) in ranges.items()})
