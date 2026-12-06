"""Load, check and split the digits dataset."""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from src import config


class DataError(ValueError):
    """Raised when the data is not safe to train on."""


def load_data():
    """Return (X, y): 1797 images of handwritten digits as 64 pixel values, and their labels."""
    digits = load_digits()
    if list(digits.feature_names) != config.FEATURE_NAMES:
        raise DataError("the dataset's feature names do not match config.FEATURE_NAMES")
    return digits.data, digits.target


def check_data(X, y, min_per_class=20):
    """Stop with a clear error if anything about the data looks wrong. Nothing is fixed silently."""
    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 2 or X.shape[1] != config.N_PIXELS:
        raise DataError(f"expected a table with {config.N_PIXELS} columns, got shape {X.shape}")
    if y.ndim != 1 or len(y) != len(X):
        raise DataError(f"X has {len(X)} rows but y has shape {y.shape}")
    if not np.issubdtype(X.dtype, np.number) or not np.issubdtype(y.dtype, np.integer):
        raise DataError("pixels must be numbers and labels must be whole numbers")
    if not np.isfinite(X).all():
        raise DataError("some pixel values are missing, NaN or infinite")
    if X.min() < config.PIXEL_MIN or X.max() > config.PIXEL_MAX:
        raise DataError(
            f"pixel values must be between {config.PIXEL_MIN:g} and {config.PIXEL_MAX:g}, "
            f"found {X.min():g} to {X.max():g}"
        )

    counts = {label: int((y == label).sum()) for label in config.CLASSES}
    unknown = sorted(set(y.tolist()) - set(config.CLASSES))
    if unknown:
        raise DataError(f"unexpected labels {unknown}; labels must be 0 to 9")
    too_few = {label: n for label, n in counts.items() if n < min_per_class}
    if too_few:
        raise DataError(f"too few images for digits {too_few} (need at least {min_per_class} each)")

    # The same picture with two different labels cannot be learned from.
    _, inverse, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    for group in np.flatnonzero(counts > 1):
        if len(set(y[inverse == group].tolist())) > 1:
            raise DataError("the same image appears with different labels")


def drop_duplicates(X, y):
    """Remove exact repeats so the same image cannot end up in both train and test."""
    _, keep = np.unique(X, axis=0, return_index=True)
    keep = np.sort(keep)
    return X[keep], y[keep]


def split_data(X, y):
    """Split FIRST. Everything that learns from data (the scaler, the models) sees only the train part."""
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
