"""Throw many random bad inputs at the API. The only acceptable answers are clean 4xx errors."""

import json
import random

import pytest

from tests.helpers import digit

CLEAN_ERRORS = {400, 413, 415, 422}

# Every scalar here is invalid as a pixel, so every payload built from them is invalid.
BAD_SCALARS = [
    None, True, False, "", "5", "1_0", "1e2", "nan", "inf", "-5", " 7", "abc", "٣", "\x00",
    -1, -0.5, 16.5, 17, 100, 1e308, -1e308, 1e-300 * -1, 10**30, -(10**30), [], {}, [1], {"a": 1},
]
RAW_NUMBERS = ["NaN", "Infinity", "-Infinity", "1e999", "-1e999", "1" + "0" * 400, "0x10", "1_0", "--1", ".", "1e"]


def random_bad_value(rng, depth=0):
    if depth < 2 and rng.random() < 0.25:
        return [random_bad_value(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    if depth < 2 and rng.random() < 0.15:
        return {rng.choice(["a", "pixels", "samples", ""]): random_bad_value(rng, depth + 1)}
    return rng.choice(BAD_SCALARS)


def mutated_valid_pixels(rng):
    pixels = digit(rng.randrange(1797))
    for _ in range(rng.randint(1, 6)):
        pixels[rng.randrange(64)] = rng.choice(BAD_SCALARS)
    return pixels


def random_payload(rng):
    kind = rng.randrange(6)
    if kind == 0:
        return {"pixels": mutated_valid_pixels(rng)}
    if kind == 1:
        return {"pixels": [rng.choice(BAD_SCALARS) for _ in range(rng.randint(0, 70))]}
    if kind == 2:
        return {"samples": [{"pixels": mutated_valid_pixels(rng)} for _ in range(rng.randint(1, 4))]}
    if kind == 3:
        return {rng.choice(["pixels", "samples", "x", ""]): random_bad_value(rng)}
    if kind == 4:
        return {"pixels": digit(0), rng.choice(["extra", "", "pixel_0_0", "samples"]): random_bad_value(rng)}
    return random_bad_value(rng)


def random_text(rng):
    if rng.random() < 0.4:
        pixels = [str(rng.choice(RAW_NUMBERS)) if rng.random() < 0.3 else "1" for _ in range(64)]
        return '{"pixels": [%s]}' % ",".join(pixels)
    return json.dumps(random_payload(rng))


def check_clean(response):
    assert response.status_code in CLEAN_ERRORS, (response.status_code, response.text[:200])
    body = response.json()
    assert set(body) == {"error"} and body["error"]["code"] and body["error"]["message"]


@pytest.mark.parametrize("path", ["/predict", "/predict/batch"])
def test_random_bad_json_never_crashes(client, path):
    rng = random.Random(20261205)
    for _ in range(400):
        check_clean(client.post(path, json=random_payload(rng)))


@pytest.mark.parametrize("path", ["/predict", "/predict/batch"])
def test_random_bad_raw_text_never_crashes(client, path):
    rng = random.Random(7)
    for _ in range(300):
        check_clean(client.post(path, content=random_text(rng).encode(), headers={"Content-Type": "application/json"}))


@pytest.mark.parametrize("path", ["/predict", "/predict/batch"])
def test_random_bytes_never_crash(client, path):
    rng = random.Random(99)
    for _ in range(200):
        blob = rng.randbytes(rng.randint(0, 300))
        content_type = rng.choice(["application/json", "text/plain", "multipart/form-data", "", "x/y; z"])
        headers = {"Content-Type": content_type} if content_type else {}
        check_clean(client.post(path, content=blob, headers=headers))


def test_random_paths_and_methods_never_crash(client):
    rng = random.Random(3)
    paths = ["/", "/predict", "/predict/", "/predict/batch", "/health", "/model-info", "/docs", "//", "/%00", "/predict/%ff", "/a/b/c"]
    for _ in range(150):
        response = client.request(rng.choice(["GET", "POST", "PUT", "DELETE", "PATCH"]), rng.choice(paths), content=rng.randbytes(rng.randint(0, 20)))
        assert response.status_code != 500, (response.status_code, response.text[:200])


def test_random_valid_images_always_succeed(client):
    rng = random.Random(11)
    for _ in range(100):
        pixels = [rng.choice([rng.randint(0, 16), round(rng.uniform(0, 16), 3)]) for _ in range(64)]
        response = client.post("/predict", json={"pixels": pixels})
        assert response.status_code == 200
        assert abs(sum(response.json()["probabilities"].values()) - 1) < 1e-6
