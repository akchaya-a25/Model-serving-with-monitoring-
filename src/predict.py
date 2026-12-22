"""Phase 3: load the saved model and vectorizer, and predict labels.

The saved files are:
- models/spam_model.pkl        the trained classifier
- models/tfidf_vectorizer.pkl  the TF-IDF vectorizer fitted on the training data

Both are needed. The vectorizer turns text into numbers in exactly the same way
as during training, and the model reads those numbers.

Phase 4 (the FastAPI service) will use these same functions.
"""

from pathlib import Path

import joblib

MODEL_PATH = Path("models/spam_model.pkl")
VECTORIZER_PATH = Path("models/tfidf_vectorizer.pkl")

VALID_LABELS = {"spam", "ham"}


def load_artifacts(model_path=MODEL_PATH, vectorizer_path=VECTORIZER_PATH):
    """Load the classifier and vectorizer from disk. Returns (model, vectorizer).

    Raises FileNotFoundError with a helpful message if either file is missing.
    """
    model_path = Path(model_path)
    vectorizer_path = Path(vectorizer_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run python -m src.train first.")
    if not vectorizer_path.exists():
        raise FileNotFoundError(
            f"Vectorizer not found at {vectorizer_path}. Run python -m src.train first."
        )
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def predict_labels(texts, model, vectorizer):
    """Return one label ("spam" or "ham") for each text in the list.

    The vectorizer is only transformed here, never refitted.
    """
    if isinstance(texts, str):
        texts = [texts]
    features = vectorizer.transform(texts)
    return [str(label) for label in model.predict(features)]
