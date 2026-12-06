"""The size limit must hold when the client does not say how big the body is (chunked uploads)."""

import http.client
import json
import threading
import time

import pytest
import uvicorn

from src.main import create_app
from tests.helpers import assert_error, digit

VALID = json.dumps({"pixels": digit(0)}).encode()


def pieces(payload, size):
    return [payload[i:i + size] for i in range(0, len(payload), size)]


def over_limit_pieces(settings):
    """A body that starts as valid JSON and keeps going with spaces until it passes the limit."""
    padding = b" " * (settings.max_body_bytes + 2000)
    return pieces(VALID + padding, 1000)


def test_chunked_body_over_the_limit_is_rejected(client, settings):
    response = client.post("/predict", content=iter(over_limit_pieces(settings)),
                           headers={"Content-Type": "application/json"})
    assert "content-length" not in response.request.headers
    assert response.request.headers["transfer-encoding"] == "chunked"
    error = assert_error(response, 413, "payload_too_large")
    assert str(settings.max_body_bytes) in error["message"]


def test_chunked_body_under_the_limit_is_accepted(client):
    response = client.post("/predict", content=iter(pieces(VALID, 100)),
                           headers={"Content-Type": "application/json"})
    assert "content-length" not in response.request.headers
    assert response.status_code == 200
    assert response.json()["prediction"] == 0


@pytest.fixture(scope="module")
def live_server(settings, metadata):
    """The real uvicorn server on a free port, so the chunks really arrive one by one."""
    server = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    assert server.started, "the test server did not start"
    yield server.servers[0].sockets[0].getsockname()[1]
    server.should_exit = True
    thread.join(timeout=10)


def post_chunked(port, chunks):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        try:
            connection.request("POST", "/predict", body=iter(chunks), encode_chunked=True,
                               headers={"Content-Type": "application/json"})
        except (BrokenPipeError, ConnectionResetError):
            pass  # the server may answer 413 and hang up before we finish sending
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def test_real_server_rejects_a_chunked_body_over_the_limit(live_server, settings):
    status, body = post_chunked(live_server, over_limit_pieces(settings))
    assert status == 413
    assert body["error"]["code"] == "payload_too_large"


def test_real_server_accepts_a_chunked_body_under_the_limit(live_server):
    status, body = post_chunked(live_server, pieces(VALID, 100))
    assert status == 200
    assert body["prediction"] == 0
