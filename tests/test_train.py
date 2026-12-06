import dataclasses
import json

import joblib
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from src import config, train as train_module
from src.data import load_data, split_data
from src.predict import file_sha256, load_artifacts
from src.train import QualityGateError, train


def test_three_models_are_compared_and_the_best_is_kept(metadata):
    scores = metadata["cv_scores"]
    assert set(scores) == {"Logistic Regression", "SVM (RBF kernel)", "Random Forest"}
    assert metadata["model_name"] == max(scores, key=lambda name: scores[name]["mean"])


def test_final_score_passes_the_gate_and_files_are_consistent(settings, metadata):
    assert metadata["metrics"]["test_accuracy"] >= settings.min_test_accuracy
    model_path = settings.model_dir / config.MODEL_FILE
    saved = json.loads((settings.model_dir / config.METADATA_FILE).read_text())
    assert saved["model_sha256"] == file_sha256(model_path)
    assert saved["model_version"] == config.MODEL_VERSION
    matrix = np.array(metadata["metrics"]["confusion_matrix"])
    assert matrix.shape == (10, 10) and matrix.sum() == metadata["n_test"]


def test_feature_ranges_come_from_the_training_part_only(settings, metadata):
    X, y = load_data()
    X_train, _, _, _ = split_data(X, y)
    ranges = metadata["feature_ranges"]
    assert list(ranges) == config.FEATURE_NAMES
    assert [ranges[n]["max"] for n in config.FEATURE_NAMES] == X_train.max(axis=0).tolist()


def test_scaler_is_saved_inside_the_pipeline(settings, metadata):
    pipeline = joblib.load(settings.model_dir / config.MODEL_FILE)
    assert isinstance(pipeline.steps[0][1], StandardScaler)


def test_scaler_learned_from_the_training_part_only(settings, metadata):
    X, y = load_data()
    X_train, X_test, _, _ = split_data(X, y)
    scaler = joblib.load(settings.model_dir / config.MODEL_FILE).steps[0][1]
    assert np.allclose(scaler.mean_, X_train.mean(axis=0))
    assert not np.allclose(scaler.mean_, X.mean(axis=0))


def test_pipeline_scales_raw_pixels_by_itself(settings, metadata):
    X, _ = load_data()
    pipeline = joblib.load(settings.model_dir / config.MODEL_FILE)
    scaler, model = pipeline.steps[0][1], pipeline.steps[1][1]
    assert np.allclose(pipeline.predict_proba(X[:20]), model.predict_proba(scaler.transform(X[:20])))


def test_quality_gate_blocks_a_weak_model_and_saves_nothing(tmp_path):
    settings = config.load_settings({"MODEL_DIR": str(tmp_path / "m"), "MIN_TEST_ACCURACY": "1"})
    with pytest.raises(QualityGateError, match="No model was saved"):
        train(settings)
    assert not (tmp_path / "m").exists()


def test_failed_gate_leaves_an_existing_model_untouched(settings, metadata):
    before = {p.name: p.read_bytes() for p in settings.model_dir.iterdir()}
    strict = dataclasses.replace(settings, min_test_accuracy=1.0)
    with pytest.raises(QualityGateError):
        train(strict)
    assert {p.name: p.read_bytes() for p in settings.model_dir.iterdir()} == before
    load_artifacts(settings.model_dir)


def test_training_script_reports_the_gate_failure_plainly(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "m"))
    monkeypatch.setenv("MIN_TEST_ACCURACY", "1")
    with pytest.raises(SystemExit) as stop:
        train_module.main()
    assert "Quality gate failed" in str(stop.value)


def test_training_script_rejects_a_bad_setting(monkeypatch):
    monkeypatch.setenv("MIN_TEST_ACCURACY", "abc")
    with pytest.raises(SystemExit) as stop:
        train_module.main()
    assert "MIN_TEST_ACCURACY" in str(stop.value)


def test_a_crashing_model_stops_training_instead_of_scoring_nan(tmp_path, monkeypatch):
    from sklearn.linear_model import LogisticRegression

    class Broken(LogisticRegression):
        def fit(self, X, y, **kwargs):
            raise ValueError("this model cannot be trained")

    monkeypatch.setattr(train_module, "candidates", lambda: {"Broken": Broken()})
    settings = config.load_settings({"MODEL_DIR": str(tmp_path / "m")})
    with pytest.raises(ValueError, match="cannot be trained"):
        train(settings)
    assert not (tmp_path / "m").exists()
