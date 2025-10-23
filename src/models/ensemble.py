"""Blend multiple prediction CSVs for the PriceSense AI.

Usage (example):
    python blend_predictions.py \
        --pred-files quick_improve_test_out.csv outlier_robust_test_out.csv \
        --weights 0.55 0.45 \
        --output blended_test_out.csv

The script validates that each input file contains the same set of sample_ids
and outputs a weighted average of the price column.
"""

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blend prediction CSV files.")
    parser.add_argument(
        "--pred-files",
        nargs="+",
        required=True,
        help="Paths to prediction CSV files (must contain columns sample_id and price).",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        help=(
            "Optional weights for each prediction file. Must match the number of "
            "--pred-files. If omitted, equal weights are used."
        ),
    )
    parser.add_argument(
        "--output",
        default="blended_test_out.csv",
        help="Path to save the blended predictions.",
    )
    return parser.parse_args()


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required_cols = {"sample_id", "price"}
    if not required_cols.issubset(df.columns):
        missing = ", ".join(sorted(required_cols - set(df.columns)))
        raise ValueError(f"{path} is missing required columns: {missing}")
    if df["sample_id"].duplicated().any():
        raise ValueError(f"Duplicate sample_id values found in {path}")
    return df[["sample_id", "price"]].copy()


def main() -> None:
    args = parse_args()
    files = [Path(p) for p in args.pred_files]

    if args.weights is not None:
        weights = np.array(args.weights, dtype=float)
        if len(weights) != len(files):
            raise ValueError("Number of weights must match number of prediction files")
        if not np.isclose(weights.sum(), 1.0):
            weights = weights / weights.sum()
    else:
        weights = np.ones(len(files)) / len(files)

    base_df = load_predictions(files[0]).set_index("sample_id")
    blended = base_df["price"] * weights[0]

    for weight, path in zip(weights[1:], files[1:]):
        df = load_predictions(path).set_index("sample_id")
        if not df.index.equals(base_df.index):
            raise ValueError("sample_id mismatch between prediction files")
        blended += weight * df["price"]

    output_df = base_df.copy()
    output_df["price"] = np.clip(blended.values, 0.1, None)
    output_path = Path(args.output)
    output_df.reset_index().to_csv(output_path, index=False)
    print(f"Blended predictions saved to {output_path}")


if __name__ == "__main__":
    main()
