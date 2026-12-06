"""The FastAPI app.

Run from the project folder:   python -m src.main
(PORT, HOST, MODEL_DIR and MAX_BATCH_SIZE can be set as environment variables.)
There is no ready-made `app` object on purpose: building it reads the settings, and a bad
setting should end in a short message from main(), not a traceback while importing.
To use uvicorn directly:       uvicorn --factory src.main:create_app
"""

import logging
import socket
import sys
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
import uvicorn
from fastapi import Body, Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException as StarletteHTTPException

from src import config
from src.predict import ArtifactError, load_artifacts, predict_with_probabilities
from src.schemas import (
    BatchResponse, ErrorResponse, HealthResponse, PredictResponse, Sample,
    batch_request_model, example_pixels,
)

log = logging.getLogger("digits_api")

ERROR_CODES = {
    400: "bad_request", 404: "not_found", 405: "method_not_allowed", 413: "payload_too_large",
    415: "unsupported_media_type", 422: "validation_error", 500: "internal_error",
}
MAX_ERROR_DETAILS = 20
ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "The body is not valid JSON."},
    413: {"model": ErrorResponse, "description": "The request body is too large."},
    415: {"model": ErrorResponse, "description": "The body must be sent as application/json."},
    422: {"model": ErrorResponse, "description": "The input is invalid."},
}


def error_response(status_code, code, message, details=None, headers=None):
    body = {"error": {"code": code, "message": message, "details": details or []}}
    return JSONResponse(status_code=status_code, content=body, headers=headers)


def require_json(request: Request):
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type != "application/json":
        raise HTTPException(415, "Send the body as JSON with the header 'Content-Type: application/json'.")


class LimitBodySize:
    """Refuse bodies over the limit, whether or not the client says how big the body will be.

    A Content-Length header is checked before anything is read. Without one (for example a
    chunked upload) the bytes are counted as the route reads them, and the 413 is raised as
    soon as the count passes the limit.
    """

    def __init__(self, app, max_bytes):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = Headers(scope=scope).get("content-length")
        if declared is not None:
            if not declared.isdecimal():
                response = error_response(400, "bad_request", "Content-Length is not a valid number.")
                await response(scope, receive, send)
                return
            if int(declared) > self.max_bytes:
                response = error_response(
                    413, "payload_too_large",
                    f"The request body is {declared} bytes; the limit is {self.max_bytes}.")
                await response(scope, receive, send)
                return

        received = 0

        async def counting_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise HTTPException(413, f"The request body is over the limit of {self.max_bytes} bytes.")
            return message

        await self.app(scope, counting_receive, send)


def create_app(settings=None) -> FastAPI:
    settings = settings or config.load_settings()

    @asynccontextmanager
    async def lifespan(app):
        # Fail here, with a clear message, if the model is missing or damaged.
        app.state.model = load_artifacts(settings.model_dir)
        yield

    app = FastAPI(
        title="Handwritten Digits API",
        description="Predicts a digit (0 to 9) from an 8x8 image given as 64 pixel values.",
        version=config.MODEL_VERSION,
        lifespan=lifespan,
    )

    BatchRequest = batch_request_model(settings.max_batch_size)
    example = {"pixels": example_pixels()}

    # ---- errors: every failure uses the same JSON shape ----

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request, exc):
        problems = exc.errors()
        if any(p["type"] == "json_invalid" for p in problems):
            return error_response(400, "invalid_json", "The request body is not valid JSON.")
        # Only where and why; never the submitted value (it could be NaN or huge).
        details = [
            {"field": ".".join(str(part) for part in p["loc"]), "message": p["msg"], "type": p["type"]}
            for p in problems[:MAX_ERROR_DETAILS]
        ]
        message = f"The request body is invalid ({len(problems)} problem{'s' if len(problems) != 1 else ''})."
        if len(problems) > MAX_ERROR_DETAILS:
            message += f" Showing the first {MAX_ERROR_DETAILS}."
        return error_response(422, "validation_error", message, details)

    @app.exception_handler(StarletteHTTPException)
    async def on_http_error(request, exc):
        code = ERROR_CODES.get(exc.status_code, "http_error")
        return error_response(exc.status_code, code, str(exc.detail), headers=getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def on_unexpected_error(request, exc):
        log.exception("unexpected error on %s %s", request.method, request.url.path)
        return error_response(500, "internal_error", "Something went wrong on the server. See the server log.")

    app.add_middleware(LimitBodySize, max_bytes=settings.max_body_bytes)

    # ---- endpoints ----

    @app.get("/health", response_model=HealthResponse, tags=["service"])
    def health(request: Request):
        return {"status": "ok", "model_loaded": request.app.state.model is not None}

    @app.get("/model-info", tags=["service"])
    def model_info(request: Request):
        """Which model is served, how it scored, and what input it accepts."""
        meta = request.app.state.model.metadata
        return {
            "model_name": meta["model_name"],
            "model_version": meta["model_version"],
            "trained_at": meta["trained_at"],
            "dataset": meta["dataset"],
            "classes": meta["classes"],
            "metrics": meta["metrics"],
            "cv_scores": meta["cv_scores"],
            "min_test_accuracy": meta["min_test_accuracy"],
            "n_train": meta["n_train"],
            "n_test": meta["n_test"],
            "feature_names": meta["feature_names"],
            "feature_ranges": meta["feature_ranges"],
            "accepted_input_range": meta["input_range"],
            "max_batch_size": settings.max_batch_size,
        }

    def run_model(request: Request, samples):
        X = np.array([s.pixels for s in samples], dtype=float)
        labels, probabilities = predict_with_probabilities(request.app.state.model.pipeline, X)
        classes = request.app.state.model.pipeline.classes_
        return [
            {
                "prediction": int(label),
                "confidence": float(row.max()),
                "probabilities": {str(c): float(p) for c, p in zip(classes, row)},
            }
            for label, row in zip(labels, probabilities)
        ]

    @app.post("/predict", response_model=PredictResponse, tags=["predict"],
              dependencies=[Depends(require_json)], responses=ERROR_RESPONSES)
    def predict(request: Request, sample: Annotated[Sample, Body(examples=[example])]):
        """Predict one digit. Returns the digit and the probability of every digit."""
        result = run_model(request, [sample])[0]
        return {**result, "model_version": request.app.state.model.metadata["model_version"]}

    @app.post("/predict/batch", response_model=BatchResponse, tags=["predict"],
              dependencies=[Depends(require_json)], responses=ERROR_RESPONSES)
    def predict_batch(
        request: Request,
        batch: Annotated[BatchRequest, Body(examples=[{"samples": [example, example]}])],
    ):
        """Predict many digits at once (the maximum size is shown in /model-info)."""
        results = run_model(request, batch.samples)
        return {
            "count": len(results),
            "predictions": [{"index": i, **r} for i, r in enumerate(results)],
            "model_version": request.app.state.model.metadata["model_version"],
        }

    return app



def check_port_is_free(host, port):
    shown = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    try:
        # The host decides the address family (IPv4 or IPv6); a name can map to several addresses.
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
        for family, kind, proto, _, address in addresses:
            with socket.socket(family, kind, proto) as probe:
                probe.bind(address)
    except OSError as err:
        raise config.ConfigError(
            f"Cannot use {shown} ({err.strerror or err}). Pick another port, for example:  PORT=8001 python -m src.main"
        ) from err


def main():
    try:
        settings = config.load_settings()
        load_artifacts(settings.model_dir)  # fail early and plainly, without a long traceback
        check_port_is_free(settings.host, settings.port)
    except (config.ConfigError, ArtifactError) as err:
        sys.exit(f"ERROR: {err}")
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
