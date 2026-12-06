"""Train, compare and save the model.

Run from the project folder:   python -m src.train

Order of work: check the data, split into train and test, compare three models with
cross-validation on the TRAIN part only, refit the winner, score it once on the test part,
and save it only if the score passes the quality gate.
"""

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.data import DataError, check_data, drop_duplicates, load_data, split_data
from src.predict import file_sha256, predict_with_probabilities


class QualityGateError(RuntimeError):
    """Raised when the best model is not accurate enough to be saved."""


def candidates():
    """The models to compare. Each gets its own scaler so no state is shared between them."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        # Calibration gives the SVM real probabilities (SVC(probability=True) is deprecated).
        "SVM (RBF kernel)": CalibratedClassifierCV(
            SVC(random_state=config.RANDOM_STATE), method="sigmoid", ensemble=False
        ),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=config.RANDOM_STATE),
    }


def build_pipeline(estimator):
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def _accuracy(pipeline, X, y):
    labels, _ = predict_with_probabilities(pipeline, X)
    return accuracy_score(y, labels)


def _write_atomically(path, write):
    """Write to a temporary file and rename it, so a crash never leaves a half-written file."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def train(settings):
    """Run the whole training. Returns the metadata. Raises QualityGateError and saves nothing if too weak."""
    X, y = load_data()
    check_data(X, y)
    X, y = drop_duplicates(X, y)
    X_train, X_test, y_train, y_test = split_data(X, y)

    folds = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    cv_scores = {}
    for name, estimator in candidates().items():
        # The scaler is refitted inside every fold, so validation rows never influence it.
        scores = cross_val_score(build_pipeline(estimator), X_train, y_train, cv=folds, scoring=_accuracy, error_score="raise")
        cv_scores[name] = {"mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4)}

    best_name = max(cv_scores, key=lambda name: cv_scores[name]["mean"])
    pipeline = build_pipeline(candidates()[best_name])
    pipeline.fit(X_train, y_train)

    # The test part is used exactly once, for the final score.
    labels, _ = predict_with_probabilities(pipeline, X_test)
    test_accuracy = float(accuracy_score(y_test, labels))
    if test_accuracy < settings.min_test_accuracy:
        raise QualityGateError(
            f"Quality gate failed: the best model ({best_name}) scored test accuracy {test_accuracy:.4f}, "
            f"below the required {settings.min_test_accuracy:.4f}. No model was saved."
        )

    settings.model_dir.mkdir(parents=True, exist_ok=True)
    model_path = settings.model_dir / config.MODEL_FILE
    _write_atomically(model_path, lambda tmp: joblib.dump(pipeline, tmp))

    metadata = {
        "model_name": best_name,
        "model_version": config.MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "scikit-learn digits (8x8 handwritten digits)",
        "sklearn_version": sklearn.__version__,
        "model_file": config.MODEL_FILE,
        "model_sha256": file_sha256(model_path),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "classes": config.CLASSES,
        "feature_names": config.FEATURE_NAMES,
        # Observed in the training part only; the allowed input range is the pixel scale itself.
        "feature_ranges": {
            name: {"min": float(lo), "max": float(hi)}
            for name, lo, hi in zip(config.FEATURE_NAMES, X_train.min(axis=0), X_train.max(axis=0))
        },
        "input_range": {"min": config.PIXEL_MIN, "max": config.PIXEL_MAX},
        "cv_scores": cv_scores,
        "metrics": {
            "test_accuracy": round(test_accuracy, 4),
            "test_macro_f1": round(float(f1_score(y_test, labels, average="macro")), 4),
            "confusion_matrix": confusion_matrix(y_test, labels, labels=config.CLASSES).tolist(),
        },
        "min_test_accuracy": settings.min_test_accuracy,
    }
    metadata_path = settings.model_dir / config.METADATA_FILE
    _write_atomically(metadata_path, lambda tmp: Path(tmp).write_text(json.dumps(metadata, indent=2)))
    return metadata


def main():
    try:
        settings = config.load_settings()
        metadata = train(settings)
    except (config.ConfigError, DataError, QualityGateError) as err:
        sys.exit(f"ERROR: {err}")

    print("Cross-validation accuracy on the training part:")
    for name, score in metadata["cv_scores"].items():
        print(f"  {name:<22} {score['mean']:.4f} (+/- {score['std']:.4f})")
    print(f"Best model: {metadata['model_name']}")
    print(f"Test accuracy: {metadata['metrics']['test_accuracy']:.4f} "
          f"(gate: at least {settings.min_test_accuracy:.4f})")
    print(f"Saved to {settings.model_dir}")


if __name__ == "__main__":
    main()
