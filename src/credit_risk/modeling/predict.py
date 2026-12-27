"""Offline scoring with an explicit feature contract and trusted artifact checks."""

import csv
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from credit_risk.modeling.compare import _versions, choose_model
from credit_risk.modeling.train import CATEGORICAL_FEATURES, FEATURE_NAMES, positive_probability


class PredictionError(ValueError):
    """Invalid prediction input or incompatible model artifact."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise PredictionError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise PredictionError(f"Non-finite JSON value: {value}; use null for missing values.")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object,
                      parse_constant=_reject_constant)


def read_frozen_reports(reports_dir: Path) -> tuple[dict, dict]:
    """Check the published selection and final result refer to the original pipeline."""
    comparison = read_json(reports_dir / "comparison.json")
    final = read_json(reports_dir / "final_test.json")
    try:
        name = comparison["selected_model"]
        threshold = comparison["selected_threshold"]
        features = comparison["input_features"]
        if (comparison["stage"] != 5 or comparison["test_evaluated"] is not False
                or final["stage"] != 5 or final["test_evaluated"] is not True
                or name != choose_model(comparison["validation_metrics"])
                or name != final["selected_model"]
                or comparison["pipeline_sha256"] != final["pipeline_sha256"]
                or comparison["split_sha256"] != final["split_sha256"]
                or threshold != comparison["validation_metrics"][name]["threshold"]
                or threshold != final["metrics"]["threshold"]
                or not 0 <= threshold <= 1
                or len(features) != len(FEATURE_NAMES) or set(features) != FEATURE_NAMES
                or final["test_clients"] != comparison["test_clients_reserved"]):
            raise PredictionError("Comparison and final test reports are inconsistent.")
    except (KeyError, TypeError, AttributeError) as exc:
        raise PredictionError("Invalid frozen report structure.") from exc
    return comparison, final


def load_scoring_pipeline(reports_dir: Path, artifact_dir: Path, *, restored: bool = False):
    """Verify report binding, versions and checksum BEFORE deserializing a trusted file."""
    comparison, _ = read_frozen_reports(reports_dir)
    if comparison["versions"] != _versions():
        raise PredictionError("Library versions differ from the frozen experiment. Use uv sync --locked.")
    model_path = artifact_dir / "selected.joblib"
    metadata = read_json(artifact_dir / "metadata.json")
    if restored:
        if (metadata.get("kind") != "restored_train_only"
                or metadata.get("source_comparison_sha256") != sha256_file(reports_dir / "comparison.json")
                or metadata.get("source_final_test_sha256") != sha256_file(reports_dir / "final_test.json")
                or metadata.get("versions") != comparison["versions"]):
            raise PredictionError("Restored artifact does not match the frozen reports.")
        expected = metadata.get("pipeline_sha256")
    else:
        if metadata != comparison:
            raise PredictionError("Original artifact metadata differs from comparison.json.")
        expected = comparison["pipeline_sha256"]
    if sha256_file(model_path) != expected:
        raise PredictionError("Pipeline SHA-256 mismatch. Refusing to load artifact.")
    # Hash verification detects corruption, not malicious replacement of both file and metadata.
    model = joblib.load(model_path)
    if (not isinstance(model, Pipeline)
            or list(getattr(model, "feature_names_in_", [])) != comparison["input_features"]
            or set(getattr(model, "classes_", [])) != {0, 1}):
        raise PredictionError("Loaded pipeline has an incompatible feature or class schema.")
    return model, comparison


def validate_records(records: list[dict], feature_names: list[str], *, csv_input: bool = False) -> pd.DataFrame:
    if not records:
        raise PredictionError("Input must contain at least one client.")
    expected = set(feature_names)
    if len(feature_names) != len(FEATURE_NAMES) or expected != FEATURE_NAMES:
        raise PredictionError("Invalid model feature schema.")
    rows = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise PredictionError(f"Row {index}: expected an object with named features.")
        missing, extra = expected - set(record), set(record) - expected
        if missing or extra:
            raise PredictionError(f"Row {index}: missing={sorted(missing)}, unknown={sorted(extra)}")
        row = {}
        for name in feature_names:
            value = record[name]
            if value is None or (csv_input and value == ""):
                row[name] = np.nan
                continue
            if csv_input:
                if not isinstance(value, str):
                    raise PredictionError(f"Row {index}: malformed CSV field {name}.")
                try:
                    value = float(value)
                except ValueError as exc:
                    raise PredictionError(f"Row {index}: {name} must be numeric.") from exc
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise PredictionError(f"Row {index}: {name} must be a number or null.")
            try:
                number = float(value)
            except (ValueError, OverflowError) as exc:
                raise PredictionError(f"Row {index}: {name} is outside numeric range.") from exc
            if not math.isfinite(number):
                raise PredictionError(f"Row {index}: {name} must be finite.")
            if name in CATEGORICAL_FEATURES and not number.is_integer():
                raise PredictionError(f"Row {index}: {name} requires an integer category code.")
            row[name] = number
        rows.append(row)
    return pd.DataFrame(rows, columns=feature_names, dtype="float64")


def read_prediction_input(path: Path, feature_names: list[str]) -> pd.DataFrame:
    if path.suffix.lower() == ".json":
        raw = read_json(path)
        return validate_records(raw if isinstance(raw, list) else [raw], feature_names)
    if path.suffix.lower() == ".csv":
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream, strict=True)
                header = next(reader, None)
                if header is None or len(header) != len(set(header)) or set(header) != set(feature_names):
                    raise PredictionError("CSV header must contain each model feature exactly once.")
                rows = []
                for index, row in enumerate(reader, start=2):
                    if len(row) != len(header):
                        raise PredictionError(f"CSV line {index}: wrong number of fields.")
                    rows.append(dict(zip(header, row, strict=True)))
        except csv.Error as exc:
            raise PredictionError(f"Malformed CSV: {exc}") from exc
        return validate_records(rows, feature_names, csv_input=True)
    raise PredictionError("Input file must have extension .json or .csv.")


def predict_file(input_path: Path, output_path: Path, *, reports_dir: Path,
                 artifact_dir: Path, restored: bool = False) -> int:
    if input_path.resolve() == output_path.resolve():
        raise PredictionError("Input and output must be different files.")
    if output_path.suffix.lower() not in {".json", ".csv"}:
        raise PredictionError("Output file must have extension .json or .csv.")
    model, metadata = load_scoring_pipeline(reports_dir, artifact_dir, restored=restored)
    X = read_prediction_input(input_path, metadata["input_features"])
    with threadpool_limits(limits=1):
        probability = positive_probability(model, X)
    threshold = metadata["selected_threshold"]
    result = pd.DataFrame({"row_number": np.arange(1, len(X) + 1),
                           "default_probability": probability,
                           "prediction": (probability >= threshold).astype(int),
                           "threshold": threshold})
    # Never overwrite inputs, reports or an existing prediction output accidentally.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="") as stream:
        if output_path.suffix.lower() == ".csv":
            result.to_csv(stream, index=False)
        else:
            json.dump(result.to_dict(orient="records"), stream, indent=2, allow_nan=False)
            stream.write("\n")
    return len(result)
