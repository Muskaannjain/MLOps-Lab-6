import numpy as np
import pytest

from src import config
from src.data import DataError, check_data, drop_duplicates, load_data, split_data


@pytest.fixture()
def data():
    X, y = load_data()
    return X.copy(), y.copy()


def test_real_data_passes_the_checks(data):
    X, y = data
    assert X.shape == (1797, 64)
    check_data(X, y)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -1.0, 16.5, 1e9])
def test_bad_pixel_values_are_rejected(data, bad):
    X, y = data
    X[3, 7] = bad
    with pytest.raises(DataError):
        check_data(X, y)


def test_wrong_column_count_is_rejected(data):
    X, y = data
    with pytest.raises(DataError, match="64 columns"):
        check_data(X[:, :63], y)


def test_length_mismatch_is_rejected(data):
    X, y = data
    with pytest.raises(DataError):
        check_data(X, y[:-1])


def test_text_data_is_rejected(data):
    X, y = data
    with pytest.raises(DataError):
        check_data(X.astype(str), y)


def test_float_labels_are_rejected(data):
    X, y = data
    with pytest.raises(DataError):
        check_data(X, y.astype(float))


def test_unknown_label_is_rejected(data):
    X, y = data
    y[0] = 10
    with pytest.raises(DataError, match="labels"):
        check_data(X, y)


def test_a_class_with_too_few_images_is_rejected(data):
    X, y = data
    keep = (y != 4) | (np.cumsum(y == 4) <= 5)
    with pytest.raises(DataError, match="too few"):
        check_data(X[keep], y[keep])


def test_same_image_with_two_labels_is_rejected(data):
    X, y = data
    X[1] = X[0]
    y[1] = (y[0] + 1) % 10
    with pytest.raises(DataError, match="different labels"):
        check_data(X, y)


def test_drop_duplicates_removes_exact_repeats(data):
    X, y = data
    X2, y2 = drop_duplicates(np.vstack([X, X[:10]]), np.concatenate([y, y[:10]]))
    assert len(X2) == len(X)


def test_split_has_no_overlap_and_keeps_every_class(data):
    X, y = data
    X_train, X_test, y_train, y_test = split_data(X, y)
    assert len(X_train) + len(X_test) == len(X)
    assert abs(len(X_test) / len(X) - config.TEST_SIZE) < 0.01
    assert not ({tuple(r) for r in X_train} & {tuple(r) for r in X_test})
    assert set(y_train) == set(y_test) == set(config.CLASSES)


def test_split_is_repeatable(data):
    X, y = data
    first = split_data(X, y)
    second = split_data(X, y)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
