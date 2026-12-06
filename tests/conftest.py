import pytest
from fastapi.testclient import TestClient

from src import config
from src.main import create_app
from src.train import train

BATCH_LIMIT = 5  # small on purpose, so "too many" is cheap to test


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    return config.load_settings(
        {"MODEL_DIR": str(tmp_path_factory.mktemp("model")), "MAX_BATCH_SIZE": str(BATCH_LIMIT)}
    )


@pytest.fixture(scope="session")
def metadata(settings):
    """Train once for the whole test run."""
    return train(settings)


@pytest.fixture(scope="session")
def client(settings, metadata):
    # raise_server_exceptions=False so a crash shows up as a 500 response we can assert on
    with TestClient(create_app(settings), raise_server_exceptions=False) as test_client:
        yield test_client
