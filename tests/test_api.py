import math

import joblib
import numpy as np
import pytest

from src import config
from tests.conftest import BATCH_LIMIT
from tests.helpers import digit, digit_label


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client, metadata):
    info = client.get("/model-info").json()
    assert info["model_name"] == metadata["model_name"]
    assert info["model_version"] == config.MODEL_VERSION
    assert info["metrics"]["test_accuracy"] == metadata["metrics"]["test_accuracy"]
    assert info["feature_names"] == config.FEATURE_NAMES
    assert set(info["feature_ranges"]) == set(config.FEATURE_NAMES)
    assert info["feature_ranges"]["pixel_3_3"].keys() == {"min", "max"}
    assert info["accepted_input_range"] == {"min": 0.0, "max": 16.0}
    assert info["max_batch_size"] == BATCH_LIMIT
    assert info["classes"] == config.CLASSES


def test_docs_and_openapi_are_available(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/model-info", "/predict", "/predict/batch"} <= set(paths)


def test_predict_returns_digit_and_probabilities(client):
    response = client.post("/predict", json={"pixels": digit(0)})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"prediction", "confidence", "probabilities", "model_version"}
    assert body["prediction"] == 0
    assert list(body["probabilities"]) == [str(c) for c in config.CLASSES]
    assert math.isclose(sum(body["probabilities"].values()), 1.0, abs_tol=1e-6)
    assert body["confidence"] == max(body["probabilities"].values())
    assert body["probabilities"][str(body["prediction"])] == body["confidence"]
    assert body["model_version"] == config.MODEL_VERSION


def test_predict_matches_the_saved_pipeline(client, settings):
    pipeline = joblib.load(settings.model_dir / config.MODEL_FILE)
    for index in (1, 25, 300, 1000):
        body = client.post("/predict", json={"pixels": digit(index)}).json()
        expected = pipeline.predict_proba(np.array([digit(index)]))[0]
        assert np.allclose([body["probabilities"][str(c)] for c in config.CLASSES], expected)
        assert body["prediction"] == int(expected.argmax())


def test_predict_is_accurate_on_real_images(client):
    hits = sum(
        client.post("/predict", json={"pixels": digit(i)}).json()["prediction"] == digit_label(i)
        for i in range(0, 1797, 60)
    )
    assert hits / len(range(0, 1797, 60)) >= 0.9


def test_predict_is_repeatable(client):
    first = client.post("/predict", json={"pixels": digit(7)}).json()
    assert client.post("/predict", json={"pixels": digit(7)}).json() == first


def test_whole_numbers_and_boundary_values_are_accepted(client):
    for pixels in ([0] * 64, [16] * 64, [0.0] * 32 + [16.0] * 32, [-0.0] * 64, [7] * 64):
        assert client.post("/predict", json={"pixels": pixels}).status_code == 200


def test_charset_in_content_type_is_fine(client):
    response = client.post(
        "/predict", content=b'{"pixels": %s}' % str(digit(0)).encode(),
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    assert response.status_code == 200


def test_batch_predicts_every_image_in_order(client):
    indexes = [0, 1, 2, 3, 4]
    response = client.post("/predict/batch", json={"samples": [{"pixels": digit(i)} for i in indexes]})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 5 and body["model_version"] == config.MODEL_VERSION
    assert [p["index"] for p in body["predictions"]] == list(range(5))
    for i, item in zip(indexes, body["predictions"]):
        single = client.post("/predict", json={"pixels": digit(i)}).json()
        assert item["prediction"] == single["prediction"]
        assert item["probabilities"] == pytest.approx(single["probabilities"])


def test_batch_of_one_and_batch_at_the_limit_are_accepted(client):
    assert client.post("/predict/batch", json={"samples": [{"pixels": digit(0)}]}).status_code == 200
    full = {"samples": [{"pixels": digit(i)} for i in range(BATCH_LIMIT)]}
    assert client.post("/predict/batch", json=full).json()["count"] == BATCH_LIMIT
