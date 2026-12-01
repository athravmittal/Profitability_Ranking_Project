"""Predict reference-population ranks and five-category probabilities from CSV or Excel."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data_utils import CLASSES, FEATURES, RANK_MAX, RANK_MIN, ROOT, clean_headers, numeric_features
from src.train import predict_batches


def predict_file(source, output, mode):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.suffix.lower() != ".csv":
        raise ValueError("Output must have a .csv extension.")
    if source == output:
        raise ValueError("Output must be a separate CSV file.")
    if source.suffix.lower() == ".csv":
        # Strings preserve user-supplied identifiers such as 0001.
        raw = pd.read_csv(source, dtype="string", keep_default_na=False, na_values=[""])
    elif source.suffix.lower() in {".xlsx", ".xls", ".xlsb", ".xlsm"}:
        raw = pd.read_excel(source, engine="calamine", keep_default_na=False, na_values=[""])
    else:
        raise ValueError("Use an Excel workbook or a CSV file.")
    raw = clean_headers(raw)
    if raw.empty:
        raise ValueError("Prediction input has no records.")
    X, invalid = numeric_features(raw)
    if invalid.sum():
        print(f"Converted {invalid.sum():,} invalid feature cells to missing values.")
    model_dir = ROOT / "models" / mode
    paths = [model_dir / "regression.joblib", model_dir / "classification.joblib"]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError(f"Train both {mode.upper()} pipelines first: {model_dir}")
    regression, classification = [joblib.load(path) for path in paths]
    with threadpool_limits(limits=2):
        ranks = predict_batches(regression, X)
        labels = predict_batches(classification, X)
        result = pd.DataFrame({
            "id": raw["id"] if "id" in raw else np.arange(1, len(raw) + 1),
            "predicted_rank": ranks,
            "predicted_profitability_category": np.asarray(CLASSES)[labels],
            "ranking_within_prediction_batch": pd.Series(ranks).rank(method="first").astype(int),
        })
        if hasattr(classification, "predict_proba"):
            proba = predict_batches(classification, X, "predict_proba")
            for i, label in enumerate(classification.classes_):
                result[f"prob_{CLASSES[label].lower().replace(' ', '_')}"] = proba[:, i]
    if "rank" in raw:
        actual = pd.to_numeric(raw["rank"], errors="coerce")
        actual = actual.where(actual.between(RANK_MIN, RANK_MAX) & actual.mod(1).eq(0))
        result["actual_rank"] = actual.astype("Int32")
        result["absolute_rank_error"] = result["actual_rank"].astype(float).sub(ranks).abs()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as temporary:
        path = Path(temporary.name)
    try:
        result.to_csv(path, index=False)
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--mode", choices=["full", "quick"], default="full")
    args = parser.parse_args()
    result = predict_file(args.input, args.output, args.mode)
    print(f"Saved {len(result):,} predictions to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
