"""Reconstruct the frozen winner on train and document the original evaluation."""

import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from credit_risk.features.build import FeatureDataset
from credit_risk.modeling.compare import (
    _development_hash,
    _partition,
    _search_models,
    _split_hash,
    _versions,
)
from credit_risk.modeling.evaluate import binary_metrics
from credit_risk.modeling.predict import PredictionError, read_frozen_reports, sha256_file
from credit_risk.modeling.split import RANDOM_STATE, training_subset
from credit_risk.modeling.train import BaselineConfig, make_baseline_models, positive_probability


def restore_frozen_model(dataset: FeatureDataset, assignment, *, reports_dir: Path,
                         artifact_dir: Path) -> dict:
    """Fit only the recorded winner; never search parameters or score test."""
    comparison, _ = read_frozen_reports(reports_dir)
    if (comparison["versions"] != _versions()
            or comparison["seed"] != RANDOM_STATE
            or comparison["split_sha256"] != _split_hash(assignment)
            or comparison["development_sha256"] != _development_hash(dataset, assignment)):
        raise PredictionError("Frozen versions, split or development data mismatch; cannot restore.")
    X_train, y_train = training_subset(dataset, assignment)
    X_val, y_val = _partition(dataset, assignment, "validation")
    if X_train.columns.tolist() != comparison["input_features"]:
        raise PredictionError("Frozen input feature order differs.")
    name = comparison["selected_model"]
    if name == "logistic":
        config = comparison["baseline_configuration"]
        model = make_baseline_models(BaselineConfig(C=config["C"], max_iter=config["max_iter"]))[name]
    else:
        model = _search_models()[name]
        model.set_params(**comparison["cv_results"][name]["best_params"])
        # Explicitly reuse the frozen fixed settings, not a new search configuration.
        fixed = comparison["search_configuration"]
        if name == "random_forest":
            model.set_params(model__n_estimators=fixed["random_forest_n_estimators"],
                             model__max_features=fixed["random_forest_max_features"])
        else:
            model.set_params(model__max_iter=fixed["boosting_max_iter"],
                             model__min_samples_leaf=fixed["boosting_min_samples_leaf"],
                             model__early_stopping=fixed["boosting_early_stopping"])
    with threadpool_limits(limits=1):
        model.fit(X_train, y_train)
        probability = positive_probability(model, X_val)
    actual = binary_metrics(y_val, probability, threshold=comparison["selected_threshold"])
    expected = comparison["validation_metrics"][name]
    for key, value in expected.items():
        if key == "confusion_matrix":
            matches = actual[key] == value
        else:
            matches = bool(np.isclose(actual[key], value, rtol=1e-9, atol=1e-9))
        if not matches:
            raise PredictionError(f"Restored validation metric differs: {key}. Keep original artifact.")
    # Reconstructed binaries are not claimed to be identical to the original test-evaluated artifact.
    artifact_dir.mkdir(parents=True, exist_ok=True)
    path = artifact_dir / "selected.joblib"
    meta_path = artifact_dir / "metadata.json"
    if path.exists() or meta_path.exists():
        raise PredictionError("Restored artifact already exists; refusing to overwrite it.")
    temporary = path.with_suffix(".joblib.tmp")
    joblib.dump(model, temporary, compress=3)
    temporary.replace(path)
    result = {"kind": "restored_train_only", "selected_model": name,
              "source_comparison_sha256": sha256_file(reports_dir / "comparison.json"),
              "source_final_test_sha256": sha256_file(reports_dir / "final_test.json"),
              "original_pipeline_sha256": comparison["pipeline_sha256"],
              "pipeline_sha256": sha256_file(path), "versions": _versions(),
              "validation_metrics": actual, "test_evaluated": False,
              "metric_tolerance": {"rtol": 1e-9, "atol": 1e-9}}
    meta_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def write_model_card(reports_dir: Path) -> Path:
    comparison, final = read_frozen_reports(reports_dir)
    name = comparison["selected_model"]
    metrics = final["metrics"]
    validation = comparison["validation_metrics"][name]
    parameters = (comparison["baseline_configuration"] if name == "logistic"
                  else comparison["cv_results"][name]["best_params"])
    lines = ["# Model card: Credit Risk Scoring System", "",
             "## Intended use", "",
             "Educational offline binary classification of next-month credit card default. "
             "Output is an estimated probability of class 1 and a threshold-based label. "
             "**Not for real lending, credit approval, pricing or other decisions about people.**", "",
             "## Data and training", "",
             "- UCI Default of Credit Card Clients, dataset 350; I-Cheng Yeh; "
             "[DOI](https://doi.org/10.24432/C55S3H); CC BY 4.0.",
             "- Historical Taiwanese credit card clients; payment history April–September 2005. "
             "Target: default at the next payment (0/1).",
             "- Source CSV and SHA-256 manifest; PostgreSQL normalized tables and SQL feature view. "
             "30 input features; client ID and target excluded.",
             f"- Stratified client split (seed {comparison['seed']}): train {comparison['train_clients']:,}, "
             f"validation {comparison['validation_clients']:,}, test {final['test_clients']:,}.",
             "- Numeric median imputation and scaling; categorical most-frequent imputation and "
             "one-hot encoding with unknown categories ignored. Original category codes retained. "
             "Preprocessing fitted on train (within each CV training fold for search).", "",
             "## Model and selection", "",
             f"- Selected algorithm: `{name}`.",
             f"- Recorded parameters: `{json.dumps(parameters, sort_keys=True)}`.",
             f"- Fixed search settings: `{json.dumps(comparison['search_configuration'], sort_keys=True)}`.",
             f"- Selection: {comparison['selection_rule']}",
             f"- Fixed classification threshold: `{comparison['selected_threshold']:.17g}`; "
             "maximizes validation F1. No test tuning or recalibration.",
             "- Original pipeline remains fitted on train only; test evaluated once at stage 5.", "",
             "## Evaluation", "", "| Metric | Validation | Independent test |", "|---|---:|---:|"]
    for key in ("roc_auc", "average_precision", "precision", "recall", "f1", "brier_score"):
        lines.append(f"| {key} | {validation[key]:.6f} | {metrics[key]:.6f} |")
    lines += ["", f"Test default prevalence: {final['test_default_rate']:.6f}.",
              f"Test confusion matrix (actual rows, predicted columns, 0/1): `{metrics['confusion_matrix']}`.",
              "See [comparison](comparison.md) and [final test](final_test.md) for full results. "
              "Validation metrics are selection-dependent. ROC-AUC is ranking quality, not accuracy. "
              "The calibration graph is descriptive; probabilities have not been separately calibrated.", "",
              "## Limitations, fairness and model risk", "",
              "- Historical data from one geography/time period; no external or prospective validation. "
              "Population drift and new underwriting policies may invalidate results.",
              "- Sex, age, education and marital status may encode demographic bias or proxies. "
              "No subgroup fairness audit or legal/compliance assessment has been performed.",
              "- Unusual category codes and negative bills are retained; missing features are imputed. "
              "Unknown categories are ignored by the encoder; this does not establish suitability for out-of-domain data.",
              "- Engineered aggregates may be correlated; importance is associative, not causal. "
              "The small difference between top validation models is not a demonstrated statistically significant improvement.",
              "- No business cost optimization, production monitoring, security certification or lending authorization.", "",
              "## Reproducibility and artifact identity", "",
              f"- Original evaluated pipeline SHA-256: `{comparison['pipeline_sha256']}`.",
              f"- Frozen split SHA-256: `{comparison['split_sha256']}`.",
              f"- Development-data SHA-256: `{comparison['development_sha256']}`.",
              f"- Library versions: `{json.dumps(comparison['versions'], sort_keys=True)}`.",
              "- Restore uses the frozen winner and parameters, fits on the original train partition, "
              "and checks validation metrics at the original threshold. It never re-scores test. "
              "A reconstructed artifact has its own hash and is not claimed byte-identical to the evaluated original.",
              "- Only deserialize locally produced trusted joblib artifacts. Checksums are integrity checks, not signatures.", "",
              "## Input contract", "", "All 30 named model features must be supplied; null is allowed for missing values. "
              "CSV empty fields mean missing. No ID or target in input. Numeric category codes must be integers. "
              "Monthly aggregates must be computed consistently with the SQL view; the predictor does not derive them.", "",
              ", ".join(f"`{feature}`" for feature in comparison["input_features"]), ""]
    path = reports_dir / "model_card.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
