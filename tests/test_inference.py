"""Tests for api/inference.py: building model input and loading the model.

The most important check here is that the API builds exactly the text that
training used. Tests that need the saved artifacts are skipped until
`python -m src.train` has produced them.
"""

import re

import pandas as pd
import pytest

from api import inference as inf
from src.data_loader import DEFAULT_DATASET_PATH
from src.preprocess import SUBJECT_SEPARATOR

ARTIFACTS_READY = inf.MODEL_PATH.exists() and inf.VECTORIZER_PATH.exists()
SKIP_NO_ARTIFACTS = pytest.mark.skipif(not ARTIFACTS_READY, reason="Run python -m src.train first")


# ---------- building the text ----------

def test_subject_and_message_are_joined_with_the_training_separator():
    assert inf.build_email_text("Win money", "Click now") == f"Win money{SUBJECT_SEPARATOR}Click now"


def test_subject_only_gives_the_subject():
    assert inf.build_email_text("Only a subject", "") == "Only a subject"


def test_message_only_gives_the_message():
    assert inf.build_email_text("", "Only a message") == "Only a message"


def test_whitespace_is_collapsed_and_trimmed():
    text = inf.build_email_text("  Hello \n  there ", "\tbody   text\n")
    assert text == f"Hello there{SUBJECT_SEPARATOR}body text"


def test_case_and_symbols_are_kept():
    # Spam signals such as capitals and "$!!!" must reach the model unchanged.
    assert inf.build_email_text("FREE $$$", "Act NOW!!!") == f"FREE $$${SUBJECT_SEPARATOR}Act NOW!!!"


def test_none_values_are_treated_as_empty():
    assert inf.build_email_text(None, "body") == "body"


def test_text_matches_saved_training_text_for_unique_emails():
    """Unique emails in the processed data must rebuild to exactly the saved text.

    A body that appears once in the raw data was not merged with any other email,
    so its saved text is just subject | body. Those rows check the format.
    """
    if not DEFAULT_DATASET_PATH.exists():
        pytest.skip("Raw dataset not available")
    processed_files = [p for p in [inf.PROJECT_ROOT / "dataset/processed/train.csv",
                                   inf.PROJECT_ROOT / "dataset/processed/test.csv"] if p.exists()]
    if not processed_files:
        pytest.skip("Run python -m src.preprocess first")

    raw = pd.read_csv(DEFAULT_DATASET_PATH, keep_default_na=False)
    raw["body_key"] = raw["Message"].map(lambda m: re.sub(r"\s+", " ", m).strip().lower())
    body_counts = raw.loc[raw["body_key"] != "", "body_key"].value_counts()
    unique_body_ids = set(raw.loc[raw["body_key"].map(lambda b: b != "" and body_counts.get(b, 0) == 1),
                                  "Message ID"])

    saved = pd.concat([pd.read_csv(p, keep_default_na=False) for p in processed_files])
    saved = saved[saved["Message ID"].isin(unique_body_ids)].sample(500, random_state=0)
    assert len(saved) == 500

    raw_by_id = raw.set_index("Message ID")
    mismatches = 0
    for message_id, saved_text in zip(saved["Message ID"], saved["text"]):
        row = raw_by_id.loc[message_id]
        if inf.build_email_text(row["Subject"], row["Message"]) != saved_text:
            mismatches += 1
    assert mismatches == 0


# ---------- loading the model ----------

def test_missing_files_give_an_error_not_an_exception(tmp_path):
    store = inf.load_model_store(tmp_path / "no_model.pkl", tmp_path / "no_vec.pkl")
    assert not store.is_ready
    assert "FileNotFoundError" in store.error


def test_corrupt_model_file_gives_an_error_not_an_exception(tmp_path):
    bad_model = tmp_path / "bad_model.pkl"
    bad_vec = tmp_path / "bad_vec.pkl"
    bad_model.write_bytes(b"this is not a pickle file")
    bad_vec.write_bytes(b"this is not a pickle file either")
    store = inf.load_model_store(bad_model, bad_vec)
    assert not store.is_ready
    assert store.error is not None


@SKIP_NO_ARTIFACTS
def test_saved_artifacts_load_successfully():
    store = inf.load_model_store()
    assert store.is_ready
    assert store.error is None


@SKIP_NO_ARTIFACTS
def test_predict_email_returns_valid_fields():
    store = inf.load_model_store()
    result = inf.predict_email(store, "Meeting tomorrow", "Agenda attached for the project report.")
    assert result["prediction"] in {"spam", "ham"}
    assert result["is_spam"] == (result["prediction"] == "spam")
    assert result["model"] == "LinearSVC"
    assert result["execution_time_ms"] >= 0
