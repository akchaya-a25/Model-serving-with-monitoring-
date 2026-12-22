"""Build model input from an email, load the saved artifacts, and predict.

build_email_text must produce the same text that training used. A unique email
was stored in the training data as "subject | body", so this module reuses the
same cleaning function and separator from src/preprocess.py.

Nothing here retrains or changes the model. It only loads and uses the saved files.
"""

import time
from dataclasses import dataclass
from pathlib import Path

from src.predict import VALID_LABELS, load_artifacts, predict_labels
from src.preprocess import SUBJECT_SEPARATOR, clean_whitespace

# Paths are built from this file's location, so the API works from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "spam_model.pkl"
VECTORIZER_PATH = PROJECT_ROOT / "models" / "tfidf_vectorizer.pkl"


def build_email_text(subject, message):
    """Return the text the model reads: cleaned subject and message joined by " | ".

    Empty parts are skipped, so an email with only a message gives just the message.
    """
    parts = [clean_whitespace(subject or ""), clean_whitespace(message or "")]
    return SUBJECT_SEPARATOR.join(part for part in parts if part)


@dataclass
class ModelStore:
    """Holds the loaded model, or the reason it could not be loaded."""

    model: object = None
    vectorizer: object = None
    error: str = None

    @property
    def is_ready(self):
        return self.model is not None and self.vectorizer is not None


def load_model_store(model_path=MODEL_PATH, vectorizer_path=VECTORIZER_PATH):
    """Load both artifacts. Never raises: a failure is stored in .error instead.

    Keeping the failure instead of crashing lets the API start, so /health can
    explain the problem.
    """
    try:
        model, vectorizer = load_artifacts(model_path, vectorizer_path)
        return ModelStore(model=model, vectorizer=vectorizer)
    except Exception as exc:  # any loading problem is reported, not raised
        return ModelStore(error=f"{type(exc).__name__}: {exc}")


def predict_email(store, subject, message):
    """Classify one email. Returns a dict with the prediction and the time it took."""
    start = time.perf_counter()
    text = build_email_text(subject, message)
    label = predict_labels([text], store.model, store.vectorizer)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    if label not in VALID_LABELS:  # defensive check, should never trigger
        raise ValueError(f"Model returned an unexpected label: {label!r}")

    return {
        "prediction": label,
        "is_spam": label == "spam",
        "model": type(store.model).__name__,
        "execution_time_ms": round(elapsed_ms, 3),
    }
