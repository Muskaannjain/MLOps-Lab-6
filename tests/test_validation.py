"""Every kind of bad input must be refused with a clear error, never fixed quietly."""

import pytest

from tests.conftest import BATCH_LIMIT
from tests.helpers import NAN_TOKEN, assert_error, body_for, digit, post_text, raw_json

ENDPOINTS = ["/predict", "/predict/batch"]


def with_value_at(index, value):
    pixels = digit(0)
    pixels[index] = value
    return pixels


BAD_PIXEL_LISTS = {
    "string number": with_value_at(5, "5"),
    "underscore string": with_value_at(5, "1_0"),
    "exponent string": with_value_at(5, "1e2"),
    "nan string": with_value_at(5, "nan"),
    "infinity string": with_value_at(5, "inf"),
    "padded string": with_value_at(5, " 5"),
    "hex string": with_value_at(5, "0x10"),
    "empty string": with_value_at(5, ""),
    "true": with_value_at(5, True),
    "false": with_value_at(5, False),
    "null": with_value_at(5, None),
    "nested list": with_value_at(5, [3]),
    "object": with_value_at(5, {"v": 3}),
    "just above max": with_value_at(5, 16.0001),
    "17": with_value_at(5, 17),
    "just below zero": with_value_at(5, -0.0001),
    "negative": with_value_at(5, -1),
    "huge": with_value_at(5, 1e308),
    "tiny negative": with_value_at(5, -1e-300),
    "too short": digit(0)[:63],
    "too long": digit(0) + [1.0],
    "empty list": [],
    "one value": [3],
    "all strings": ["5"] * 64,
    "all null": [None] * 64,
}


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("name", BAD_PIXEL_LISTS)
def test_bad_pixels_are_rejected(client, endpoint, name):
    response = client.post(endpoint, json=body_for(endpoint, BAD_PIXEL_LISTS[name]))
    error = assert_error(response, 422, "validation_error")
    assert error["details"] and all(d["field"] and d["message"] for d in error["details"])


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("token", [NAN_TOKEN, "__INF__", "__NEGINF__"])
def test_nan_and_infinity_are_rejected(client, endpoint, token):
    text = raw_json(body_for(endpoint, with_value_at(9, token)))
    assert_error(post_text(client, endpoint, text), 422, "validation_error")


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("literal", ["1e999", "-1e999", "1" + "0" * 400, "-" + "1" * 400])
def test_numbers_too_big_for_a_float_are_rejected(client, endpoint, literal):
    pixels = ",".join(literal if i == 3 else "1" for i in range(64))
    text = '{"pixels": [%s]}' % pixels if endpoint == "/predict" else '{"samples": [{"pixels": [%s]}]}' % pixels
    assert_error(post_text(client, endpoint, text), 422, "validation_error")


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("pixels", [None, "abc", 5, {"a": 1}, True])
def test_pixels_of_the_wrong_kind_are_rejected(client, endpoint, pixels):
    assert_error(client.post(endpoint, json=body_for(endpoint, pixels)), 422, "validation_error")


def test_missing_field_is_rejected(client):
    error = assert_error(client.post("/predict", json={}), 422, "validation_error")
    assert error["details"][0]["field"] == "body.pixels"
    assert_error(client.post("/predict/batch", json={}), 422, "validation_error")
    assert_error(client.post("/predict/batch", json={"samples": [{}]}), 422, "validation_error")


def test_unknown_fields_are_rejected(client):
    error = assert_error(client.post("/predict", json={"pixels": digit(0), "extra": 1}), 422, "validation_error")
    assert error["details"][0]["field"] == "body.extra"
    assert_error(client.post("/predict", json={"pixels": digit(0), "pixel_0_0": 1}), 422, "validation_error")
    assert_error(client.post("/predict/batch", json={"samples": [{"pixels": digit(0)}], "x": 1}), 422, "validation_error")
    assert_error(client.post("/predict/batch", json={"samples": [{"pixels": digit(0), "x": 1}]}), 422, "validation_error")


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("body", [[], 1, "x", None, True, [1, 2, 3], [{"pixels": [0] * 64}]])
def test_body_of_the_wrong_kind_is_rejected(client, endpoint, body):
    # Sent as text so that a JSON null really is sent (json=None would send no body at all).
    assert_error(post_text(client, endpoint, raw_json(body)), 422, "validation_error")


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_no_body_at_all_is_rejected(client, endpoint):
    assert client.post(endpoint).status_code in (415, 422)
    assert_error(post_text(client, endpoint, ""), 422, "validation_error")


def test_empty_batch_is_rejected(client):
    error = assert_error(client.post("/predict/batch", json={"samples": []}), 422, "validation_error")
    assert error["details"][0]["field"] == "body.samples"


def test_oversized_batch_is_rejected(client):
    too_many = {"samples": [{"pixels": digit(i)} for i in range(BATCH_LIMIT + 1)]}
    error = assert_error(client.post("/predict/batch", json=too_many), 422, "validation_error")
    assert error["details"][0]["field"] == "body.samples"
    assert "predictions" not in client.post("/predict/batch", json=too_many).json()


@pytest.mark.parametrize("samples", [None, "x", 5, {"pixels": [0] * 64}, [None], ["x"], [[0] * 64], [5]])
def test_batch_samples_of_the_wrong_kind_are_rejected(client, samples):
    assert_error(client.post("/predict/batch", json={"samples": samples}), 422, "validation_error")


def test_one_bad_image_rejects_the_whole_batch_and_names_it(client):
    samples = [{"pixels": digit(i)} for i in range(4)]
    samples[2]["pixels"][10] = "7"
    response = client.post("/predict/batch", json={"samples": samples})
    error = assert_error(response, 422, "validation_error")
    assert error["details"][0]["field"] == "body.samples.2.pixels.10"
    assert "predictions" not in response.json()


def test_many_problems_are_capped_but_counted(client):
    error = assert_error(client.post("/predict", json={"pixels": ["x"] * 64}), 422, "validation_error")
    assert len(error["details"]) == 20 and "64 problems" in error["message"]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("text", ["", "{", "not json", '{"pixels": [1,2,}', "[1, 2", "{'pixels': []}", "\x00", "NaN"])
def test_broken_json_is_rejected(client, endpoint, text):
    response = post_text(client, endpoint, text)
    assert response.status_code in (400, 422), response.text
    assert set(response.json()) == {"error"}


def test_invalid_json_gets_its_own_code(client):
    assert_error(post_text(client, "/predict", "{not json"), 400, "invalid_json")


def test_invalid_utf8_is_rejected(client):
    assert_error(post_text(client, "/predict", b'{"pixels": "\xff\xfe"}'), 400, "bad_request")


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded", "application/xml", None])
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_body_must_be_sent_as_json(client, endpoint, content_type):
    text = raw_json(body_for(endpoint, digit(0)))
    assert_error(post_text(client, endpoint, text, content_type), 415, "unsupported_media_type")


def test_oversized_body_is_rejected_before_parsing(client):
    response = post_text(client, "/predict", " " * 200_000)
    assert_error(response, 413, "payload_too_large")


def test_bad_content_length_header_is_rejected(client):
    response = client.post("/predict", content=b"{}", headers={"Content-Type": "application/json", "Content-Length": "abc"})
    assert response.status_code == 400
    assert set(response.json()) == {"error"}


def test_error_messages_never_echo_the_submitted_value(client):
    secret = "SECRET-VALUE-123"
    for pixels in (with_value_at(1, secret), with_value_at(1, 98765.4321)):
        text = client.post("/predict", json={"pixels": pixels}).text
        assert "SECRET-VALUE-123" not in text and "98765" not in text
    nan_response = post_text(client, "/predict", raw_json({"pixels": with_value_at(1, NAN_TOKEN)}))
    assert nan_response.status_code == 422 and "NaN" not in nan_response.text


def test_unknown_path_uses_the_same_error_format(client):
    assert_error(client.get("/nope"), 404, "not_found")
    assert_error(client.post("/predict/nothing", json={}), 404, "not_found")


@pytest.mark.parametrize("method,path", [("get", "/predict"), ("get", "/predict/batch"), ("post", "/health"),
                                         ("post", "/model-info"), ("put", "/predict"), ("delete", "/health")])
def test_wrong_method_is_405_with_allow_header(client, method, path):
    response = getattr(client, method)(path)
    assert_error(response, 405, "method_not_allowed")
    assert response.headers["allow"]
