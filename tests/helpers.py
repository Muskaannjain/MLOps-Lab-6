import json

from sklearn.datasets import load_digits

_DIGITS = load_digits()
NAN_TOKEN = "__NAN__"


def digit(index=0):
    """The 64 pixels of one real image, as plain Python numbers."""
    return [float(v) for v in _DIGITS.data[index]]


def digit_label(index=0):
    return int(_DIGITS.target[index])


def body_for(endpoint, pixels):
    """Wrap a pixel list the way each endpoint expects it."""
    if endpoint == "/predict":
        return {"pixels": pixels}
    return {"samples": [{"pixels": pixels}]}


def raw_json(value):
    """Turn a Python value into JSON text. Strings equal to '__NAN__' etc. become bare NaN tokens."""
    text = json.dumps(value)
    for token, literal in (("__NAN__", "NaN"), ("__INF__", "Infinity"), ("__NEGINF__", "-Infinity")):
        text = text.replace(f'"{token}"', literal)
    return text


def post_text(client, path, text, content_type="application/json"):
    headers = {"Content-Type": content_type} if content_type else {}
    data = text.encode() if isinstance(text, str) else text
    return client.post(path, content=data, headers=headers)


def assert_error(response, status, code):
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    assert isinstance(body["error"]["details"], list)
    return body["error"]
