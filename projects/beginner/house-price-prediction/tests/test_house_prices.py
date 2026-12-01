"""Tests for the house-price project: data checks, model choice, predictions and saved files."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT.parents[2]
sys.path.insert(0, str(PROJECT))

from house_prices import predict, train  # noqa: E402
from house_prices.data import FEATURES, TARGET, load_housing, split_housing  # noqa: E402
from house_prices.model import LINEAR, PriceModel, compare  # noqa: E402

HOME = {"area_sqm": 120.0, "bedrooms": 3, "age_years": 10, "distance_km": 5.0}
ARGUMENTS = ["--area-sqm", "120", "--bedrooms", "3", "--age-years", "10", "--distance-km", "5"]


@pytest.fixture(scope="module")
def housing() -> pd.DataFrame:
    return load_housing()


@pytest.fixture(scope="module")
def train_rows(housing: pd.DataFrame) -> pd.DataFrame:
    return split_housing(housing)[0]


@pytest.fixture(scope="module")
def model(train_rows: pd.DataFrame) -> PriceModel:
    return PriceModel.fit(train_rows)


# --- data ---------------------------------------------------------------------------


def test_split_is_repeatable_and_shares_no_property(housing):
    first_train, first_test = split_housing(housing)
    second_train, second_test = split_housing(housing)

    assert (len(first_train), len(first_test)) == (120, 30)
    assert not set(first_train["property_id"]) & set(first_test["property_id"])
    pd.testing.assert_frame_equal(first_train, second_train)
    pd.testing.assert_frame_equal(first_test, second_test)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.drop(columns="area_sqm"), "Missing columns"),
        (lambda f: f.iloc[:0], "no rows"),
        (lambda f: pd.concat([f, f.iloc[[0]]]), "unique"),
        (lambda f: f.assign(area_sqm=f["area_sqm"].where(f.index != 0)), "missing or infinite"),
        (lambda f: f.assign(distance_km=np.inf), "missing or infinite"),
        (lambda f: f.assign(age_years="old"), "only numbers"),
        (lambda f: f.assign(price_thousands=0.0), "must be positive"),
        (lambda f: f.assign(distance_km=-1.0), "cannot be negative"),
    ],
)
def test_bad_data_is_rejected(housing, tmp_path, change, message):
    path = tmp_path / "housing.csv"
    change(housing).to_csv(path, index=False)

    with pytest.raises(ValueError, match=message):
        load_housing(path)


def test_missing_data_file_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="full clone"):
        load_housing(tmp_path / "absent.csv")


# --- model --------------------------------------------------------------------------


def test_linear_model_wins_and_beats_the_baseline(train_rows):
    scores = compare(train_rows)

    assert min(scores, key=scores.__getitem__) == LINEAR
    assert scores[LINEAR] < 0.2 * scores["predict the mean"]


def test_model_recovers_the_published_formula(model):
    # These values come from datasets/samples/README.md. Real data has no such answer key.
    expected = {"area_sqm": 3.2, "bedrooms": 12.0, "age_years": -1.4, "distance_km": -4.5}

    for name, value in expected.items():
        assert model.coefficients[name] == pytest.approx(value, rel=0.1)


def test_prediction_matches_the_formula_by_hand(model):
    by_hand = model.intercept + sum(model.coefficients[name] * HOME[name] for name in FEATURES)

    assert model.predict(HOME) == pytest.approx(by_hand)


def test_training_edges_are_accepted(model, train_rows):
    for edge in (0, 1):
        home = {name: model.ranges[name][edge] for name in FEATURES}
        assert np.isfinite(model.predict(home))
    assert TARGET not in model.coefficients


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"area_sqm": 900.0}, "outside the training range"),
        ({"area_sqm": float("nan")}, "finite number"),
        ({"distance_km": float("inf")}, "finite number"),
        ({"bedrooms": True}, "finite number"),
        ({"bedrooms": "3"}, "finite number"),
        ({"bedrooms": 2.5}, "whole number"),
        ({"garden": 1}, "exactly these fields"),
    ],
)
def test_unsupported_input_is_rejected(model, change, message):
    with pytest.raises(ValueError, match=message):
        model.predict({**HOME, **change})


def test_missing_field_is_rejected(model):
    with pytest.raises(ValueError, match="exactly these fields"):
        model.predict({name: HOME[name] for name in FEATURES[1:]})


# --- saved files --------------------------------------------------------------------


def test_saved_model_gives_the_same_prediction(model, tmp_path):
    path = tmp_path / "nested" / "model.json"
    model.save(path)

    assert PriceModel.load(path) == model
    assert PriceModel.load(path).predict(HOME) == model.predict(HOME)


@pytest.mark.parametrize(
    "change",
    [
        {"format_version": 99},
        {"intercept": None},
        {"intercept": float("nan")},
        {"coefficients": {"area_sqm": 1.0}},
        {"coefficients": dict.fromkeys(FEATURES, "1")},
        {"ranges": dict.fromkeys(FEATURES, [2, 1])},
        {"ranges": dict.fromkeys(FEATURES, 5)},
    ],
)
def test_changed_model_file_is_rejected(model, tmp_path, change):
    path = tmp_path / "model.json"
    model.save(path)
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))

    with pytest.raises(ValueError, match=r"[Mm]odel file"):
        PriceModel.load(path)


@pytest.mark.parametrize("content", [b"not json", b"\xff\xfe", b"[]"])
def test_unreadable_model_file_is_rejected(tmp_path, content):
    path = tmp_path / "model.json"
    path.write_bytes(content)

    with pytest.raises(ValueError, match="JSON|model file"):
        PriceModel.load(path)


# --- commands and documentation -----------------------------------------------------


def test_readme_shows_the_real_output(tmp_path, capsys):
    """CI does not run the README's shell commands, so check their output here."""
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```text\n(.*?)```", readme, re.DOTALL)
    path = tmp_path / "house_prices.json"

    assert train.main(["--output", str(path)]) == 0
    assert capsys.readouterr().out in blocks

    assert predict.main([*ARGUMENTS, "--model", str(path)]) == 0
    assert capsys.readouterr().out in blocks

    too_large = ["--area-sqm", "900", *ARGUMENTS[2:], "--model", str(path)]
    assert predict.main(too_large) == 1
    assert capsys.readouterr().err in blocks


def test_training_stops_if_another_model_wins(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(train, "compare", lambda rows: {LINEAR: 2.0, "random forest": 1.0})
    path = tmp_path / "model.json"

    assert train.main(["--output", str(path)]) == 1
    assert not path.exists()
    assert "can be saved" in capsys.readouterr().err


def test_predict_without_a_model_explains_what_to_do(tmp_path, capsys):
    assert predict.main([*ARGUMENTS, "--model", str(tmp_path / "absent.json")]) == 1
    assert "house_prices.train" in capsys.readouterr().err


def test_project_pins_match_the_repository():
    shared = (REPO_ROOT / "requirements.txt").read_text() + (REPO_ROOT / "requirements-dev.txt").read_text()
    pins = [line for line in (PROJECT / "requirements.txt").read_text().splitlines() if "==" in line]

    assert pins
    assert set(pins) <= set(shared.splitlines())
