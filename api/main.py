
"""FastAPI application that serves the frozen spam classifier."""

import logging
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

from api.inference import load_model_store, predict_email
from api.schemas import EmailIn, HealthOut, PredictionOut

logger = logging.getLogger("spam_api")


@asynccontextmanager
async def lifespan(app):
    """Load the model when the server starts."""
    app.state.store = load_model_store()

    if app.state.store.is_ready:
        logger.info("Model and vectorizer loaded.")
    else:
        logger.error("Model not loaded: %s", app.state.store.error)

    yield


app = FastAPI(
    title="Spam Email Detection API",
    version="1.0.0",
    description="Classifies emails using a saved TF-IDF + Linear SVM model.",
    lifespan=lifespan,
)


# Prometheus metrics
REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total number of HTTP requests",
    ["method", "endpoint", "http_status"],
)

REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request processing time",
    ["method", "endpoint"],
)
SPAM_PREDICTIONS = Counter(
    "spam_predictions_total",
    "Total number of emails classified as spam",
)

HAM_PREDICTIONS = Counter(
    "ham_predictions_total",
    "Total number of emails classified as ham",
)


# Middleware for collecting request metrics
@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start_time = perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        duration = perf_counter() - start_time

        if request.url.path != "/metrics":
            route = request.scope.get("route")
            endpoint = route.path if route else request.url.path

            REQUEST_COUNT.labels(
                request.method,
                endpoint,
                str(status_code),
            ).inc()

            REQUEST_LATENCY.labels(
                request.method,
                endpoint,
            ).observe(duration)


# Prometheus metrics endpoint
@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get(
    "/health",
    response_model=HealthOut,
    responses={503: {"model": HealthOut, "description": "The model is not loaded."}},
)
def health(request: Request):
    """Check API and model readiness."""
    store = request.app.state.store

    body = HealthOut(
        status="ok" if store.is_ready else "unavailable",
        model_loaded=store.model is not None,
        vectorizer_loaded=store.vectorizer is not None,
        model_name=type(store.model).__name__ if store.model is not None else None,
        error=store.error,
    )

    if not store.is_ready:
        return JSONResponse(status_code=503, content=body.model_dump())

    return body


@app.post(
    "/predict",
    response_model=PredictionOut,
    responses={
        422: {"description": "The input is invalid, for example both fields are empty."},
        503: {"description": "The model is not loaded."},
        500: {"description": "An unexpected error happened while predicting."},
    },
)
def predict(email: EmailIn, request: Request):
    """Classify an email as spam or ham."""
    store = request.app.state.store

    if not store.is_ready:
        raise HTTPException(
            status_code=503,
            detail=f"Model is not available: {store.error}",
        )

    try:
        result = predict_email(store, email.subject, email.message)

        if result["prediction"].lower() == "spam":
            SPAM_PREDICTIONS.inc()
        else:
            HAM_PREDICTIONS.inc()

        return result

    except Exception:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. The error was written to the server log.",
        )