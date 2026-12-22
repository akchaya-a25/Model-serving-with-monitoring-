"""Tests for the HTTP endpoints in api/main.py.

TestClient runs the app in memory, so no server needs to be started.
Tests that need the saved model are skipped until `python -m src.train` has run.
"""

import pytest
from fastapi.testclient import TestClient

from api import inference as inf
from api import main as api_main
from api.schemas import MAX_MESSAGE_CHARS
from src.predict import predict_labels

ARTIFACTS_READY = inf.MODEL_PATH.exists() and inf.VECTORIZER_PATH.exists()
SKIP_NO_ARTIFACTS = pytest.mark.skipif(not ARTIFACTS_READY, reason="Run python -m src.train first")


@pytest.fixture
def client():
    """A client with the real model loaded through the normal startup code."""
    with TestClient(api_main.app) as test_client:
        yield test_client


def broken_store(message="Model file missing for this test"):
    """A store that behaves as if loading failed."""
    return inf.ModelStore(error=message)


# ---------- /health ----------

@SKIP_NO_ARTIFACTS
def test_health_reports_ok_with_the_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["vectorizer_loaded"] is True
    assert body["model_name"] == "LinearSVC"
    assert body["error"] is None


def test_health_reports_unavailable_when_model_failed(monkeypatch):
    monkeypatch.setattr(api_main, "load_model_store", lambda: broken_store("FileNotFoundError: gone"))
    with TestClient(api_main.app) as client:
        response = client.get("/health")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "unavailable"
    assert body["model_loaded"] is False
    assert "FileNotFoundError" in body["error"]


# ---------- /predict: valid inputs ----------

@SKIP_NO_ARTIFACTS
def test_predict_with_subject_and_message(client):
    response = client.post("/predict", json={
        "subject": "Quarterly report",
        "message": "Please find the project report attached for review.",
    })
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in {"spam", "ham"}
    assert body["is_spam"] == (body["prediction"] == "spam")
    assert body["model"] == "LinearSVC"
    assert isinstance(body["execution_time_ms"], float)
    assert body["execution_time_ms"] >= 0


@SKIP_NO_ARTIFACTS
def test_predict_with_only_a_subject(client):
    response = client.post("/predict", json={"subject": "Free prize inside"})
    assert response.status_code == 200
    assert response.json()["prediction"] in {"spam", "ham"}


@SKIP_NO_ARTIFACTS
def test_predict_with_only_a_message(client):
    response = client.post("/predict", json={"message": "Lunch at noon?"})
    assert response.status_code == 200
    assert response.json()["prediction"] in {"spam", "ham"}


@SKIP_NO_ARTIFACTS
def test_api_prediction_matches_direct_model_call(client):
    subject = "Action required"
    message = "Verify your account now to avoid suspension"
    response = client.post("/predict", json={"subject": subject, "message": message})
    store = inf.load_model_store()
    direct = predict_labels([inf.build_email_text(subject, message)], store.model, store.vectorizer)[0]
    assert response.json()["prediction"] == direct


# ---------- /predict: empty inputs ----------

@pytest.mark.parametrize("payload", [
    {},
    {"subject": "", "message": ""},
    {"subject": "   ", "message": "\n\t"},
])
def test_both_fields_empty_is_rejected(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "Both are empty" in response.text


# ---------- /predict: invalid inputs ----------

def test_missing_body_is_rejected(client):
    response = client.post("/predict")
    assert response.status_code == 422


def test_invalid_json_is_rejected(client):
    response = client.post("/predict", content=b"{not json", headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_wrong_type_is_rejected(client):
    response = client.post("/predict", json={"subject": 12345, "message": "hello"})
    assert response.status_code == 422


def test_unknown_field_is_rejected(client):
    response = client.post("/predict", json={"body": "hello there"})
    assert response.status_code == 422
    assert "extra_forbidden" in response.text


def test_too_long_message_is_rejected(client):
    response = client.post("/predict", json={"message": "a" * (MAX_MESSAGE_CHARS + 1)})
    assert response.status_code == 422


def test_too_long_subject_is_rejected(client):
    response = client.post("/predict", json={"subject": "s" * 1001, "message": "hello"})
    assert response.status_code == 422


# ---------- /predict: model not available ----------

def test_predict_returns_503_when_model_failed(monkeypatch):
    monkeypatch.setattr(api_main, "load_model_store", lambda: broken_store("corrupt file"))
    with TestClient(api_main.app) as client:
        response = client.post("/predict", json={"subject": "hello", "message": "world"})
    assert response.status_code == 503
    assert "corrupt file" in response.json()["detail"]


def test_unexpected_prediction_error_returns_generic_500(monkeypatch, client):
    def explode(*args, **kwargs):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(api_main, "predict_email", explode)
    response = client.post("/predict", json={"subject": "hello", "message": "world"})
    assert response.status_code == 500
    assert "secret internal detail" not in response.text
    assert "server log" in response.json()["detail"]


# ---------- documentation ----------

def test_swagger_docs_are_served(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
