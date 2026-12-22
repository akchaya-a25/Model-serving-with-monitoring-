"""FastAPI application that serves the frozen spam classifier.

Run from the project root:
    uvicorn api.main:app --reload

Then open http://127.0.0.1:8000/docs for the interactive API documentation.

Endpoints:
- POST /predict : classify one email (subject and/or message)
- GET  /health  : check that the API and the model are ready
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from api.inference import load_model_store, predict_email
from api.schemas import EmailIn, HealthOut, PredictionOut

logger = logging.getLogger("spam_api")


@asynccontextmanager
async def lifespan(app):
    """Runs once when the server starts: load the model before serving requests."""
    app.state.store = load_model_store()
    if app.state.store.is_ready:
        logger.info("Model and vectorizer loaded.")
    else:
        logger.error("Model not loaded: %s", app.state.store.error)
    yield


app = FastAPI(
    title="Spam Email Detection API",
    version="1.0.0",
    description="Classifies an email as spam or ham (genuine) using a saved TF-IDF + Linear SVM model.",
    lifespan=lifespan,
)


@app.get(
    "/health",
    response_model=HealthOut,
    responses={503: {"model": HealthOut, "description": "The model is not loaded."}},
)
def health(request: Request):
    """Report whether the API and its model are ready. Returns 503 if the model is missing."""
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
    """Classify an email as spam or ham, and report how long the prediction took."""
    store = request.app.state.store
    if not store.is_ready:
        raise HTTPException(status_code=503, detail=f"Model is not available: {store.error}")

    try:
        return predict_email(store, email.subject, email.message)
    except Exception:
        # The details go to the server log. The client gets a safe, generic message.
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. The error was written to the server log.",
        )
