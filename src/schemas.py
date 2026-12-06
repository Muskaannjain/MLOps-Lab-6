"""Request and response shapes. Everything about what the API accepts is decided here.

Strict mode means a value must already be the right JSON type: the text "5" is not a number,
true is not 1, and null is not 0. Nothing is converted for the caller.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, create_model
from sklearn.datasets import load_digits

from src import config

# One pixel: a real JSON number from 0 to 16. NaN and infinity are refused.
Pixel = Annotated[
    float,
    Field(strict=True, ge=config.PIXEL_MIN, le=config.PIXEL_MAX, allow_inf_nan=False),
]
Pixels = Annotated[
    list[Pixel],
    Field(min_length=config.N_PIXELS, max_length=config.N_PIXELS,
          description="The 64 pixels of an 8x8 image, row by row, each from 0 to 16."),
]


class Sample(BaseModel):
    """One image."""

    model_config = ConfigDict(extra="forbid", strict=True)

    pixels: Pixels


def batch_request_model(max_size: int):
    """The batch request, with the size limit built into the model so Pydantic enforces it."""
    return create_model(
        "BatchRequest",
        __config__=ConfigDict(extra="forbid", strict=True),
        samples=(
            Annotated[list[Sample], Field(min_length=1, max_length=max_size,
                                          description=f"Between 1 and {max_size} images.")],
            ...,
        ),
    )


class PredictionResult(BaseModel):
    prediction: int = Field(description="The predicted digit, 0 to 9.")
    confidence: float = Field(description="Probability of the predicted digit.")
    probabilities: dict[str, float] = Field(description="Probability of each digit, keyed '0' to '9'.")


class PredictResponse(PredictionResult):
    model_version: str


class BatchItem(PredictionResult):
    index: int = Field(description="Position of the image in the request.")


class BatchResponse(BaseModel):
    count: int
    predictions: list[BatchItem]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ErrorDetail(BaseModel):
    field: str | None = None
    message: str
    type: str | None = None


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[ErrorDetail] = []


class ErrorResponse(BaseModel):
    error: ErrorBody


def example_pixels() -> list[float]:
    """A real digit (a '0') used as the example in the interactive docs."""
    return [float(v) for v in load_digits().data[0]]
