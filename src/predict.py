"""Load the saved pipeline and predict with it."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config

REQUIRED_METADATA = (
    "model_name", "model_version", "trained_at", "sklearn_version", "model_sha256",
    "dataset", "feature_names", "feature_ranges", "input_range", "classes", "metrics", "cv_scores",
    "min_test_accuracy", "n_train", "n_test",
)


class ArtifactError(RuntimeError):
    """Raised when the model files are missing, damaged or do not match this code."""


@dataclass(frozen=True)
class LoadedModel:
    pipeline: Pipeline
    metadata: dict


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict_with_probabilities(pipeline, X):
    """Return (labels, probabilities). The label is always the most probable class.

    Using one rule for both numbers means they can never disagree, and training measures
    accuracy with exactly the same rule the API uses.
    """
    probabilities = np.asarray(pipeline.predict_proba(X), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[0] != len(X) or not np.isfinite(probabilities).all():
        raise ArtifactError("the model produced invalid probabilities")
    labels = np.asarray(pipeline.classes_)[probabilities.argmax(axis=1)]
    return labels, probabilities


def load_artifacts(model_dir) -> LoadedModel:
    """Load and verify the model. Any problem raises ArtifactError with a message that says what to do."""
    model_dir = Path(model_dir)
    model_path = model_dir / config.MODEL_FILE
    metadata_path = model_dir / config.METADATA_FILE

    missing = [p.name for p in (model_path, metadata_path) if not p.is_file()]
    if missing:
        raise ArtifactError(
            f"Model files not found in {model_dir}: {', '.join(missing)}. "
            "Train the model first with:  python -m src.train"
        )

    try:
        metadata = json.loads(metadata_path.read_text())
    except (OSError, ValueError) as err:
        raise ArtifactError(f"Could not read {metadata_path}: {err}. Retrain with:  python -m src.train") from err
    if not isinstance(metadata, dict):
        raise ArtifactError(f"{metadata_path} is not a metadata file. Retrain with:  python -m src.train")
    absent = [key for key in REQUIRED_METADATA if key not in metadata]
    if absent:
        raise ArtifactError(f"{metadata_path} is missing {absent}. Retrain with:  python -m src.train")

    if file_sha256(model_path) != metadata["model_sha256"]:
        raise ArtifactError(
            f"{model_path.name} does not match its metadata (damaged, or from a different training run). "
            "Retrain with:  python -m src.train"
        )
    if metadata["sklearn_version"] != sklearn.__version__:
        raise ArtifactError(
            f"The model was trained with scikit-learn {metadata['sklearn_version']} but this is "
            f"{sklearn.__version__}. Retrain with:  python -m src.train"
        )
    if metadata["feature_names"] != config.FEATURE_NAMES:
        raise ArtifactError("The model was trained on different features than this app expects. Retrain.")

    try:
        pipeline = joblib.load(model_path)
    except Exception as err:  # unreadable pickle: report it plainly
        raise ArtifactError(f"Could not load {model_path}: {err}. Retrain with:  python -m src.train") from err

    # The scaler must be inside the saved pipeline, or the API could feed raw pixels to the model.
    if not isinstance(pipeline, Pipeline) or not isinstance(pipeline.steps[0][1], StandardScaler):
        raise ArtifactError("The saved model is not a scaler+model pipeline. Retrain with:  python -m src.train")
    if metadata["classes"] != config.CLASSES or list(pipeline.classes_) != config.CLASSES:
        raise ArtifactError("The saved model does not predict the digits 0 to 9. Retrain.")

    # One real prediction now, so a broken model fails at startup and not on someone's first request.
    predict_with_probabilities(pipeline, np.zeros((1, config.N_PIXELS)))
    return LoadedModel(pipeline=pipeline, metadata=metadata)
