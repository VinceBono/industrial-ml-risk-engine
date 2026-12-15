"""FastAPI entry point for local scoring of synthetic vehicle-day records."""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from longitudinal import FEATURES
from model_bundle import DEFAULT_BUNDLE, ModelBundle, load_bundle

LOGGER = logging.getLogger(__name__)
FLOAT32_MAX = float(np.finfo(np.float32).max)


class Features(BaseModel):
    """Known fleet measurements at the end of the prediction day."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    hours_7d: float = Field(ge=0, le=168, description="Motion hours over seven days")
    impacts_7d: int = Field(ge=0, le=2**31 - 1, description="Recorded lower-severity impacts")
    age: float = Field(ge=0, le=FLOAT32_MAX, description="Vehicle age in years")
    temperature: float = Field(
        ge=-273.15, le=FLOAT32_MAX, description="Sensor temperature in Celsius"
    )


class ModelStatus(BaseModel):
    model_version: str
    data_source: Literal["synthetic-site-history-v1"]


class Prediction(ModelStatus):
    raw_probability: float = Field(ge=0, le=1)
    calibrated_probability: float = Field(ge=0, le=1)


def create_app(model_path: Path | None = None) -> FastAPI:
    """Load exactly one trusted model at startup and hold it for the app's lifetime."""
    bundle: ModelBundle

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        nonlocal bundle
        path = (
            model_path
            if model_path is not None
            else Path(os.getenv("RISK_MODEL_BUNDLE", str(DEFAULT_BUNDLE)))
        )
        bundle = load_bundle(path)
        LOGGER.info(
            "model_loaded version=%s source=%s", bundle.model_version, bundle.manifest.data_source
        )
        yield

    service = FastAPI(
        title="Industrial ML Risk Engine",
        version="1.0.0",
        description="Next-day event scoring for a synthetic fleet research demonstration.",
        lifespan=lifespan,
    )

    @service.exception_handler(RequestValidationError)
    async def bad_request(_: Request, error: RequestValidationError) -> JSONResponse:
        # Avoid reflecting invalid values, including NaN, in the JSON error response.
        errors = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @service.get("/healthz")
    def health() -> ModelStatus:
        return ModelStatus(
            model_version=bundle.model_version, data_source=bundle.manifest.data_source
        )

    @service.post("/v1/predict")
    def predict(request: Features) -> Prediction:
        row = pd.DataFrame([request.model_dump()], columns=FEATURES)
        raw, calibrated = bundle.predict(row)
        return Prediction(
            model_version=bundle.model_version,
            data_source=bundle.manifest.data_source,
            raw_probability=float(raw[0]),
            calibrated_probability=float(calibrated[0]),
        )

    return service


app = create_app()
