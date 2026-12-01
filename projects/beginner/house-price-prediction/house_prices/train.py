"""Compare models on the training rows, then test the chosen one once and save it."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from house_prices.data import FEATURES, TARGET, load_housing, split_housing
from house_prices.model import LINEAR, PriceModel, compare

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "house_prices.json"


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODEL_PATH, help="where to save the model")
    options = parser.parse_args(arguments)

    try:
        train, test = split_housing(load_housing())
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"training rows: {len(train)}   test rows: {len(test)}\n")
    print("cross-validated RMSE on the training rows (thousands)")
    scores = compare(train)
    for name, score in scores.items():
        print(f"  {name:<22}{score:>7.1f}")

    best = min(scores, key=scores.__getitem__)
    print(f"\nchosen: {best}")
    if best != LINEAR:
        # PriceModel can only save the linear model. Do not quietly save a worse one.
        print(f"error: {best!r} won, but only {LINEAR!r} can be saved", file=sys.stderr)
        return 1

    model = PriceModel.fit(train)
    predictions = [model.predict(home) for home in train[FEATURES].to_dict("records")]
    train_rmse = root_mean_squared_error(train[TARGET], predictions)

    # Test rows outside the training range would be refused in real use, so report them.
    homes = test[FEATURES].to_dict("records")
    supported = [all(model.ranges[n][0] <= h[n] <= model.ranges[n][1] for n in FEATURES) for h in homes]
    kept = test[supported]
    predictions = [model.predict(home) for home in kept[FEATURES].to_dict("records")]
    print(f"\ntest rows scored: {len(kept)} of {len(test)}")
    print(f"train RMSE: {train_rmse:.1f}")
    print(f"test RMSE:  {root_mean_squared_error(kept[TARGET], predictions):.1f}")
    print(f"test MAE:   {mean_absolute_error(kept[TARGET], predictions):.1f}")

    model.save(options.output)
    print(f"\nsaved {options.output.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
