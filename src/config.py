"""Settings and constants shared by training and serving.

Every setting can be changed with an environment variable. A variable that is not set
uses the documented default. A variable that is set to something invalid is an error;
it is never replaced with a default.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_FILE = "digits_pipeline.joblib"
METADATA_FILE = "metadata.json"
MODEL_VERSION = "1.0.0"

# The digits dataset: 8x8 grey images, each pixel is a whole number from 0 to 16.
N_PIXELS = 64
PIXEL_MIN = 0.0
PIXEL_MAX = 16.0
FEATURE_NAMES = [f"pixel_{row}_{col}" for row in range(8) for col in range(8)]
CLASSES = list(range(10))

TEST_SIZE = 0.25
RANDOM_STATE = 42
CV_FOLDS = 5

# Request size limit: room for every number of a full batch, written as long text.
BYTES_PER_PIXEL_BUDGET = 32
BODY_OVERHEAD_BYTES = 1024


class ConfigError(ValueError):
    """Raised when an environment variable holds an invalid value."""


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    min_test_accuracy: float
    max_batch_size: int
    host: str
    port: int

    @property
    def max_body_bytes(self) -> int:
        return self.max_batch_size * N_PIXELS * BYTES_PER_PIXEL_BUDGET + BODY_OVERHEAD_BYTES


_INT = re.compile(r"[0-9]+")
_FLOAT = re.compile(r"[0-9]+(\.[0-9]+)?")


def _int_setting(env, name, default, low, high):
    raw = env.get(name)
    if raw is None:
        return default
    # Plain digits only: int() would also accept "1_0", " 7 " and "+7".
    if not _INT.fullmatch(raw) or not low <= int(raw) <= high:
        raise ConfigError(f"{name}={raw!r} is invalid: use a whole number from {low} to {high}.")
    return int(raw)


def _accuracy_setting(env, name, default):
    raw = env.get(name)
    if raw is None:
        return default
    if not _FLOAT.fullmatch(raw) or not 0 < float(raw) <= 1:
        raise ConfigError(f"{name}={raw!r} is invalid: use a number above 0 and up to 1, such as 0.95.")
    return float(raw)


def load_settings(env=None) -> Settings:
    """Read the settings from the environment (or from a dict passed in for tests)."""
    env = os.environ if env is None else env

    host = env.get("HOST", "127.0.0.1")
    if not host or host != host.strip() or " " in host:
        raise ConfigError(f"HOST={host!r} is invalid: use an address such as 127.0.0.1 or 0.0.0.0.")

    model_dir = env.get("MODEL_DIR")
    if model_dir is None:
        model_path = PROJECT_ROOT / "model"
    elif not model_dir.strip():
        raise ConfigError("MODEL_DIR is set but empty: give a folder path or unset it.")
    else:
        model_path = Path(model_dir).expanduser().resolve()

    return Settings(
        model_dir=model_path,
        min_test_accuracy=_accuracy_setting(env, "MIN_TEST_ACCURACY", 0.95),
        max_batch_size=_int_setting(env, "MAX_BATCH_SIZE", 100, 1, 1000),
        host=host,
        port=_int_setting(env, "PORT", 8000, 1, 65535),
    )
