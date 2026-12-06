from src import main as main_module
from tests.helpers import assert_error, digit


def test_unexpected_failure_is_a_clean_500_that_hides_details(client, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("internal secret detail")

    monkeypatch.setattr(main_module, "predict_with_probabilities", explode)
    response = client.post("/predict", json={"pixels": digit(0)})
    assert_error(response, 500, "internal_error")
    assert "internal secret detail" not in response.text
    assert_error(client.post("/predict/batch", json={"samples": [{"pixels": digit(0)}]}), 500, "internal_error")


def test_server_keeps_working_after_a_failure(client, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(main_module, "predict_with_probabilities", lambda *a, **k: 1 / 0)
        assert client.post("/predict", json={"pixels": digit(0)}).status_code == 500
    assert client.post("/predict", json={"pixels": digit(0)}).status_code == 200
