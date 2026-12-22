"""Tests for Phase 3: model training, prediction, loading and consistency.

Tests on small synthetic data run anywhere. Tests on the saved artifacts are
skipped until `python -m src.train` has produced them.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src import evaluate as ev
from src import predict as pr
from src.model import (
    ALGORITHMS,
    TEST_PATH,
    build_param_grid,
    make_pipeline,
)

MODELS = Path("models")
MODEL_PATH = MODELS / "spam_model.pkl"
VECTORIZER_PATH = MODELS / "tfidf_vectorizer.pkl"
RESULTS_PATH = MODELS / "evaluation_results.json"
CONFIG_PATH = MODELS / "model_config.json"

ARTIFACTS_READY = MODEL_PATH.exists() and VECTORIZER_PATH.exists() and RESULTS_PATH.exists()
SKIP_NO_ARTIFACTS = pytest.mark.skipif(not ARTIFACTS_READY, reason="Run python -m src.train first")


def tiny_dataset():
    """A small, clearly separable dataset: spam words versus ordinary office words."""
    spam = [f"win free money prize offer {i}" for i in range(12)]
    ham = [f"meeting agenda project report update {i}" for i in range(12)]
    texts = spam + ham
    labels = ["spam"] * 12 + ["ham"] * 12
    return texts, labels


# ---------- pipeline construction and training ----------

@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_pipeline_has_vectorizer_then_classifier(name):
    pipe = make_pipeline(name)
    assert [step for step, _ in pipe.steps] == ["tfidf", "clf"]


def test_parameter_grid_uses_pipeline_step_names():
    grid = build_param_grid("Linear SVM")
    assert "tfidf__ngram_range" in grid
    assert "tfidf__max_features" in grid
    assert "clf__C" in grid


def test_model_trains_and_predicts_valid_labels():
    texts, labels = tiny_dataset()
    pipe = make_pipeline("Multinomial Naive Bayes", ngram_range=(1, 1), max_features=1000)
    pipe.set_params(tfidf__min_df=1)
    pipe.fit(texts, labels)
    predictions = pipe.predict(texts)
    assert set(predictions) <= {"spam", "ham"}
    assert len(predictions) == len(texts)


def test_training_learns_the_simple_pattern():
    texts, labels = tiny_dataset()
    pipe = make_pipeline("Linear SVM", ngram_range=(1, 1), max_features=1000)
    pipe.set_params(tfidf__min_df=1)
    pipe.fit(texts, labels)
    predictions = pipe.predict(["claim your free prize", "project meeting agenda"])
    assert list(predictions) == ["spam", "ham"]


def test_vectorizer_is_fitted_on_training_data_only():
    """Transforming new (test) text must not change the vocabulary or IDF weights."""
    texts, labels = tiny_dataset()
    pipe = make_pipeline("Logistic Regression", ngram_range=(1, 1), max_features=1000)
    pipe.set_params(tfidf__min_df=1)
    pipe.fit(texts, labels)
    vectorizer = pipe.named_steps["tfidf"]
    vocab_before = dict(vectorizer.vocabulary_)
    idf_before = vectorizer.idf_.copy()

    unseen = ["completely new words zebra quantum banana"]
    vectorizer.transform(unseen)

    assert dict(vectorizer.vocabulary_) == vocab_before
    assert np.array_equal(vectorizer.idf_, idf_before)


def test_evaluation_metrics_on_known_predictions():
    y_true = ["spam", "spam", "ham", "ham"]
    y_pred = ["spam", "ham", "ham", "spam"]
    metrics = ev.compute_metrics(y_true, y_pred)
    assert metrics["accuracy"] == 0.5
    assert metrics["precision_spam"] == 0.5
    assert metrics["recall_spam"] == 0.5
    cm = metrics["confusion_matrix"]
    assert cm["true_positive_spam_as_spam"] == 1
    assert cm["false_negative_spam_as_ham"] == 1
    assert cm["false_positive_ham_as_spam"] == 1
    assert cm["true_negative_ham_as_ham"] == 1


# ---------- saving and loading ----------

def test_load_artifacts_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model not found"):
        pr.load_artifacts(tmp_path / "missing_model.pkl", tmp_path / "missing_vec.pkl")


def test_saved_then_loaded_model_gives_same_predictions(tmp_path):
    texts, labels = tiny_dataset()
    pipe = make_pipeline("Linear SVM", ngram_range=(1, 1), max_features=1000)
    pipe.set_params(tfidf__min_df=1)
    pipe.fit(texts, labels)
    model_file = tmp_path / "m.pkl"
    vec_file = tmp_path / "v.pkl"
    joblib.dump(pipe.named_steps["clf"], model_file)
    joblib.dump(pipe.named_steps["tfidf"], vec_file)

    model, vectorizer = pr.load_artifacts(model_file, vec_file)
    loaded = pr.predict_labels(texts, model, vectorizer)
    assert loaded == list(pipe.predict(texts))


def test_predict_labels_accepts_single_string_and_returns_valid_labels(tmp_path):
    texts, labels = tiny_dataset()
    pipe = make_pipeline("Multinomial Naive Bayes", ngram_range=(1, 1), max_features=1000)
    pipe.set_params(tfidf__min_df=1)
    pipe.fit(texts, labels)
    out = pr.predict_labels("win a free prize", pipe.named_steps["clf"], pipe.named_steps["tfidf"])
    assert len(out) == 1
    assert out[0] in {"spam", "ham"}


# ---------- real artifacts from the Phase 3 run ----------

@SKIP_NO_ARTIFACTS
def test_saved_model_and_vectorizer_load():
    model, vectorizer = pr.load_artifacts()
    assert hasattr(model, "predict")
    assert hasattr(vectorizer, "transform")
    assert len(vectorizer.vocabulary_) > 0


@SKIP_NO_ARTIFACTS
def test_saved_model_type_matches_configuration():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    model, _ = pr.load_artifacts()
    expected = {
        "Multinomial Naive Bayes": "MultinomialNB",
        "Logistic Regression": "LogisticRegression",
        "Linear SVM": "LinearSVC",
    }[config["selected_algorithm"]]
    assert type(model).__name__ == expected


@SKIP_NO_ARTIFACTS
def test_saved_predictions_use_only_valid_labels():
    model, vectorizer = pr.load_artifacts()
    test_df = pd.read_csv(TEST_PATH, keep_default_na=False).head(200)
    predictions = pr.predict_labels(test_df["text"].tolist(), model, vectorizer)
    assert set(predictions) <= {"spam", "ham"}
    assert len(predictions) == 200


@SKIP_NO_ARTIFACTS
def test_saved_model_reproduces_recorded_test_metrics():
    """Recomputing test metrics from the saved files must match the saved results."""
    model, vectorizer = pr.load_artifacts()
    test_df = pd.read_csv(TEST_PATH, keep_default_na=False)
    predictions = pr.predict_labels(test_df["text"].tolist(), model, vectorizer)
    recomputed = ev.compute_metrics(test_df["label"].tolist(), predictions)

    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    selected = results["selected_algorithm"]
    recorded = results["algorithms"][selected]["test"]
    for key in ["accuracy", "precision_spam", "recall_spam", "f1_spam", "f1_macro"]:
        assert recomputed[key] == pytest.approx(recorded[key], abs=1e-9), key
    assert recomputed["confusion_matrix"]["matrix"] == recorded["confusion_matrix"]["matrix"]


@SKIP_NO_ARTIFACTS
def test_selected_algorithm_has_highest_cross_validated_macro_f1():
    """Selection must follow cross-validation on the training set, not the test set."""
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    cv_scores = {name: data["cv"]["macro_f1"]["mean"] for name, data in results["algorithms"].items()}
    assert results["selected_algorithm"] == max(cv_scores, key=cv_scores.get)


@SKIP_NO_ARTIFACTS
def test_saved_metrics_are_in_valid_ranges():
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    for name, data in results["algorithms"].items():
        for key in ["accuracy", "precision_spam", "recall_spam", "f1_spam", "f1_macro"]:
            assert 0.0 <= data["test"][key] <= 1.0, (name, key)
        assert data["training_time_s"] > 0, name
        assert data["prediction_time_s"] > 0, name


@SKIP_NO_ARTIFACTS
def test_confusion_matrix_totals_match_test_size():
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    test_size = len(pd.read_csv(TEST_PATH, keep_default_na=False))
    for name, data in results["algorithms"].items():
        matrix = np.array(data["test"]["confusion_matrix"]["matrix"])
        assert matrix.sum() == test_size, name


@SKIP_NO_ARTIFACTS
def test_model_configuration_is_documented():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    for key in ["selected_algorithm", "selected_params", "selection_rule", "cv",
                "random_state", "versions", "fixed_tfidf_settings"]:
        assert key in config
    assert "test set not used" in config["selection_rule"]
