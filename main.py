"""FastAPI application for fraud detection model serving."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse,
    ErrorResponse,
)

from src.predict import ModelPredictor, MODEL_PATH


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained model once during application startup."""

    app.state.predictor = None

    try:
        app.state.predictor = ModelPredictor(str(MODEL_PATH))
        logger.info("Model loaded and API ready.")

    except Exception:
        logger.exception("Model could not be loaded.")

    yield

    app.state.predictor = None
    logger.info("API shutdown completed.")


app = FastAPI(
    title="Fraud Detection Model Serving API",
    description="REST API for financial transaction fraud detection.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    """Return a standardised HTTP 422 response."""

    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "message": "Invalid request payload.",
            "details": [
                {
                    "field": ".".join(
                        str(part) for part in error["loc"]
                    ),
                    "message": error["msg"],
                }
                for error in exc.errors()
            ],
        },
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
):
    """Return standardised HTTP error responses."""

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "message": str(exc.detail),
        },
        headers=exc.headers,
    )


@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception,
):
    """Prevent internal errors from exposing stack traces."""

    logger.error(
        "Unexpected server error.",
        exc_info=exc,
    )

    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": "Internal server error.",
        },
    )


@app.get("/")
def root():
    """Display basic API information."""

    return {
        "message": "Fraud Detection Model Serving API",
        "version": "2.0.0",
        "documentation": "/docs",
        "health": "/health",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
def health_check(request: Request):
    """Check whether the model is loaded in memory."""

    predictor = getattr(
        request.app.state, "predictor", None
    )

    if predictor is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "model_loaded": False,
            },
        )

    return HealthResponse(
        status="healthy",
        model_loaded=True,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def predict(
    payload: PredictionRequest,
    request: Request,
):
    """Generate a prediction using the preloaded model."""

    predictor = getattr(
        request.app.state, "predictor", None
    )

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available.",
        )

    try:
        result = predictor.predict(payload.features)

        if result["status"] != "success":
            logger.error(
                "Model prediction failed: %s",
                result.get("message"),
            )

            raise HTTPException(
                status_code=500,
                detail="Model prediction failed.",
            )

        return PredictionResponse(**result)

    except HTTPException:
        raise

    except Exception:
        logger.exception("Prediction error.")

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error.",
        )