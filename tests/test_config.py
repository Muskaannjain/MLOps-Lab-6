import pytest

from src import config
from src.config import ConfigError, load_settings


def test_defaults_when_nothing_is_set():
    s = load_settings({})
    assert (s.port, s.max_batch_size, s.min_test_accuracy, s.host) == (8000, 100, 0.95, "127.0.0.1")
    assert s.model_dir == config.PROJECT_ROOT / "model"


def test_valid_overrides():
    s = load_settings({"PORT": "9001", "MAX_BATCH_SIZE": "7", "MIN_TEST_ACCURACY": "0.8",
                       "HOST": "0.0.0.0", "MODEL_DIR": "/tmp/somewhere"})
    assert (s.port, s.max_batch_size, s.min_test_accuracy, s.host) == (9001, 7, 0.8, "0.0.0.0")
    assert str(s.model_dir).endswith("somewhere")


def test_body_limit_grows_with_batch_size():
    small = load_settings({"MAX_BATCH_SIZE": "1"})
    large = load_settings({"MAX_BATCH_SIZE": "100"})
    assert large.max_body_bytes > small.max_body_bytes


@pytest.mark.parametrize("value", ["abc", "0", "65536", "-1", "1_0", "8e3", " 80", "80 ", "", "+80", "8000.0", "٣"])
def test_bad_port_is_rejected(value):
    with pytest.raises(ConfigError, match="PORT"):
        load_settings({"PORT": value})


@pytest.mark.parametrize("value", ["0", "1001", "x", "1_0", "-5", "", "2.5"])
def test_bad_batch_size_is_rejected(value):
    with pytest.raises(ConfigError, match="MAX_BATCH_SIZE"):
        load_settings({"MAX_BATCH_SIZE": value})


@pytest.mark.parametrize("value", ["0", "1.5", "abc", "nan", "inf", "-0.5", "0_9", "1e-1", " .9", ".9", ""])
def test_bad_accuracy_threshold_is_rejected(value):
    with pytest.raises(ConfigError, match="MIN_TEST_ACCURACY"):
        load_settings({"MIN_TEST_ACCURACY": value})


@pytest.mark.parametrize("value", ["", " 1.2.3.4", "a b", "1.2.3.4 "])
def test_bad_host_is_rejected(value):
    with pytest.raises(ConfigError, match="HOST"):
        load_settings({"HOST": value})


def test_empty_model_dir_is_rejected():
    with pytest.raises(ConfigError, match="MODEL_DIR"):
        load_settings({"MODEL_DIR": "  "})
