"""Predict one home's price with the saved model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from house_prices.model import PriceModel
from house_prices.train import MODEL_PATH


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area-sqm", type=float, required=True)
    parser.add_argument("--bedrooms", type=int, required=True)
    parser.add_argument("--age-years", type=float, required=True)
    parser.add_argument("--distance-km", type=float, required=True)
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="path to the saved model")
    options = vars(parser.parse_args(arguments))
    path = options.pop("model")

    if not path.is_file():
        print("error: no saved model. Run: python -m house_prices.train", file=sys.stderr)
        return 1
    try:
        price = PriceModel.load(path).predict(options)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"estimated price: {price:.1f} thousand")
    return 0


if __name__ == "__main__":
    sys.exit(main())
