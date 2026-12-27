"""Offline inference, input contracts and frozen reconstruction tests."""

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pytest
from test_stage4_baseline import synthetic_dataset

from credit_risk.modeling.compare import evaluate_final_test, fit_comparison
from credit_risk.modeling.predict import (
    PredictionError,
    load_scoring_pipeline,
    predict_file,
    read_prediction_input,
    sha256_file,
    validate_records,
)
from credit_risk.modeling.release import restore_frozen_model, write_model_card
from credit_risk.modeling.split import make_splits
from credit_risk.modeling.train import BaselineConfig, positive_probability


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    root = tmp_path_factory.mktemp("stage6_frozen")
    data = synthetic_dataset()
    splits = make_splits(data)
    model, summary, _, _ = fit_comparison(data, splits, BaselineConfig())
    reports = root / "reports"
    artifacts = root / "selected"
    reports.mkdir()
    artifacts.mkdir()
    joblib.dump(model, artifacts / "selected.joblib", compress=3)
    summary["pipeline_sha256"] = sha256_file(artifacts / "selected.joblib")
    payload = json.dumps(summary, indent=2)
    (reports / "comparison.json").write_text(payload, encoding="utf-8")
    (artifacts / "metadata.json").write_text(payload, encoding="utf-8")
    evaluate_final_test(data, splits, reports_dir=reports, artifacts_dir=artifacts)
    return data, splits, reports, artifacts, summary


def test_examples_conform_to_feature_schema(frozen):
    _, _, _, _, summary = frozen
    root = Path(__file__).resolve().parents[1]
    for filename, count in (("client.json", 1), ("clients.csv", 2)):
        frame = read_prediction_input(root / "examples" / filename, summary["input_features"])
        assert frame.shape == (count, 30)
        assert list(frame.columns) == summary["input_features"]


def test_predictions_match_saved_pipeline_and_threshold(frozen, tmp_path):
    data, _, reports, artifacts, summary = frozen
    source = tmp_path / "in.csv"
    output = tmp_path / "out.json"
    data.X.head(4).iloc[:, ::-1].to_csv(source, index=False)
    assert predict_file(source, output, reports_dir=reports, artifact_dir=artifacts) == 4
    result = json.loads(output.read_text())
    original = joblib.load(artifacts / "selected.joblib")
    expected = positive_probability(original, data.X.head(4))
    assert np.allclose([row["default_probability"] for row in result], expected)
    assert [row["prediction"] for row in result] == (expected >= summary["selected_threshold"]).astype(int).tolist()
    assert [row["row_number"] for row in result] == [1, 2, 3, 4]
    assert all(0 <= row["default_probability"] <= 1 for row in result)
    with pytest.raises(FileExistsError):
        predict_file(source, output, reports_dir=reports, artifact_dir=artifacts)


@pytest.mark.parametrize("bad_field,value,match", [
    ("client_id", 1, "unknown"),
    ("default_next_month", 1, "unknown"),
    ("age", "35", "number or null"),
    ("age", True, "number or null"),
    ("age", float("inf"), "finite"),
    ("sex", 1.5, "integer category"),
])
def test_invalid_input_rejected(frozen, bad_field, value, match):
    data, _, _, _, summary = frozen
    record = data.X.iloc[1].to_dict()
    record[bad_field] = value
    with pytest.raises(PredictionError, match=match):
        validate_records([record], summary["input_features"])


def test_missing_and_duplicate_fields_rejected(frozen, tmp_path):
    data, _, _, _, summary = frozen
    features = summary["input_features"]
    record = data.X.iloc[1].to_dict()
    del record["age"]
    with pytest.raises(PredictionError, match="missing"):
        validate_records([record], features)
    source = tmp_path / "duplicate.json"
    source.write_text('{"age": 1, "age": 2}', encoding="utf-8")
    with pytest.raises(PredictionError, match="Duplicate JSON"):
        read_prediction_input(source, features)
    source = tmp_path / "duplicate.csv"
    source.write_text(",".join([*features, features[0]]) + "\n", encoding="utf-8")
    with pytest.raises(PredictionError, match="CSV header"):
        read_prediction_input(source, features)


def test_null_values_and_unknown_categories_supported(frozen):
    data, _, reports, artifacts, summary = frozen
    record = data.X.iloc[1].to_dict()
    record["age"] = None
    record["sex"] = 99
    X = validate_records([record], summary["input_features"])
    model, _ = load_scoring_pipeline(reports, artifacts)
    assert X["age"].isna().all()
    assert 0 <= positive_probability(model, X)[0] <= 1


def test_corruption_rejected_before_deserialization(frozen, tmp_path, monkeypatch):
    _, _, reports, artifacts, _ = frozen
    copied = tmp_path / "copy"
    shutil.copytree(artifacts, copied)
    with (copied / "selected.joblib").open("ab") as stream:
        stream.write(b"corruption")

    def forbidden_load(*args, **kwargs):
        pytest.fail("Deserialization should not be called")

    monkeypatch.setattr(joblib, "load", forbidden_load)
    with pytest.raises(PredictionError, match="SHA-256"):
        load_scoring_pipeline(reports, copied)


def test_restore_matches_validation_and_preserves_original(frozen, tmp_path):
    data, splits, reports, artifacts, summary = frozen
    original_hash = sha256_file(artifacts / "selected.joblib")
    report_hash = sha256_file(reports / "final_test.json")
    restored = tmp_path / "restored"
    changed = synthetic_dataset()
    mask = data.client_ids.isin(splits.loc[splits["split"] == "test", "client_id"])
    changed.X.loc[mask, "limit_bal"] = 1e10
    metadata = restore_frozen_model(changed, splits, reports_dir=reports, artifact_dir=restored)
    assert metadata["test_evaluated"] is False
    assert metadata["validation_metrics"] == summary["validation_metrics"][summary["selected_model"]]
    model, _ = load_scoring_pipeline(reports, restored, restored=True)
    original, _ = load_scoring_pipeline(reports, artifacts)
    X = data.X.loc[~mask].head(10)
    assert np.allclose(positive_probability(model, X), positive_probability(original, X))
    assert sha256_file(artifacts / "selected.joblib") == original_hash
    assert sha256_file(reports / "final_test.json") == report_hash
    with pytest.raises(PredictionError, match="already exists"):
        restore_frozen_model(data, splits, reports_dir=reports, artifact_dir=restored)


def test_restore_rejects_changed_development_data(frozen, tmp_path):
    data, splits, reports, _, _ = frozen
    changed = synthetic_dataset()
    mask = data.client_ids.isin(splits.loc[splits["split"] == "train", "client_id"])
    changed.X.loc[mask, "limit_bal"] += 10
    with pytest.raises(PredictionError, match="development data mismatch"):
        restore_frozen_model(changed, splits, reports_dir=reports, artifact_dir=tmp_path / "restored")


def test_model_card_uses_frozen_metrics(frozen):
    _, _, reports, _, summary = frozen
    card = write_model_card(reports).read_text(encoding="utf-8")
    final = json.loads((reports / "final_test.json").read_text())
    assert summary["selected_model"] in card
    assert f"{final['metrics']['roc_auc']:.6f}" in card
    assert "Not for real lending" in card
    assert "fairness" in card
    assert summary["pipeline_sha256"] in card
