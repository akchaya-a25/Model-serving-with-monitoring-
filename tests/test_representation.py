"""Shows the difference between training text and real API input.

Phase 2 merged emails that shared a body and label into one training record.
That record holds every distinct subject of the group, followed by the body,
joined with " | ". A real API request normally has one subject.

These tests use real records. They rebuild the expected training text from the
group's members and compare it exactly. Counting " | " in the saved text would be
unreliable, because some Enron email bodies contain " | " (table borders).

See "Known limitation: training text vs API input" in README.md.
Tests that need the processed files are skipped until `python -m src.preprocess` has run.
"""

import re
from pathlib import Path

import pandas as pd
import pytest

from api.inference import build_email_text
from src.data_loader import DEFAULT_DATASET_PATH
from src.preprocess import SUBJECT_SEPARATOR, clean_whitespace

PROCESSED_FILES = [Path("dataset/processed/train.csv"), Path("dataset/processed/test.csv")]
# Message ID 3888 was the largest merged group in the Phase 2 run: 61 distinct subjects.
MERGED_EXAMPLE_ID = 3888
MERGED_EXAMPLE_SUBJECTS = 61

FILES_READY = all(p.exists() for p in PROCESSED_FILES) and DEFAULT_DATASET_PATH.exists()
SKIP_NO_DATA = pytest.mark.skipif(not FILES_READY, reason="Run python -m src.preprocess first")


def normalised_body(message):
    """The same body key Phase 2 used: spaces collapsed and lowercased."""
    return clean_whitespace(message).lower()


def load_raw():
    return pd.read_csv(DEFAULT_DATASET_PATH, keep_default_na=False)


def load_saved():
    return pd.concat([pd.read_csv(p, keep_default_na=False) for p in PROCESSED_FILES], ignore_index=True)


def group_members(raw, message_id):
    """Every raw email in the same Phase 2 group as message_id (same body, same label)."""
    row = raw[raw["Message ID"] == message_id].iloc[0]
    body = normalised_body(row["Message"])
    same_body = raw["Message"].map(normalised_body) == body
    same_label = raw["Spam/Ham"] == row["Spam/Ham"]
    return raw[same_body & same_label].sort_values("Message ID")


def expected_training_text(members):
    """Rebuild the Phase 2 text for one group: distinct subjects, then the body once.

    Mirrors merge_duplicate_groups in src/preprocess.py: the first spelling of each
    subject is kept, empty subjects are skipped, and the body comes from the kept
    record (lowest Message ID).
    """
    seen, subjects = set(), []
    for subject in members["Subject"]:
        cleaned = clean_whitespace(subject)
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            subjects.append(cleaned)
    kept_body = clean_whitespace(members.iloc[0]["Message"])
    return SUBJECT_SEPARATOR.join(subjects + ([kept_body] if kept_body else []))


def find_unique_body_example(raw, saved_ids):
    """A saved email whose body appears only once and whose subject and body are present."""
    bodies = raw["Message"].map(normalised_body)
    counts = bodies[bodies != ""].value_counts()
    for message_id in sorted(saved_ids):
        row = raw[raw["Message ID"] == message_id].iloc[0]
        body = normalised_body(row["Message"])
        if body and counts.get(body, 0) == 1 and row["Subject"].strip() and row["Message"].strip():
            return message_id
    return None


# ---------- 1. normal training record: one subject ----------

@SKIP_NO_DATA
def test_normal_training_record_has_one_subject_and_a_body():
    raw, saved = load_raw(), load_saved()
    message_id = find_unique_body_example(raw, saved["Message ID"])
    assert message_id is not None, "no unique-body example found"

    members = group_members(raw, message_id)
    assert len(members) == 1, "a unique body should form a group of one"

    saved_text = saved.loc[saved["Message ID"] == message_id, "text"].iloc[0]
    assert saved_text == expected_training_text(members)
    assert saved_text == build_email_text(members.iloc[0]["Subject"], members.iloc[0]["Message"])


# ---------- 2. merged training record: many subjects ----------

@SKIP_NO_DATA
def test_merged_training_record_holds_all_distinct_subjects():
    raw, saved = load_raw(), load_saved()
    members = group_members(raw, MERGED_EXAMPLE_ID)
    assert len(members) > 1, "the example should be a merged group"

    saved_row = saved[saved["Message ID"] == MERGED_EXAMPLE_ID]
    assert len(saved_row) == 1, f"Message ID {MERGED_EXAMPLE_ID} is not in the processed splits"
    saved_text = saved_row["text"].iloc[0]

    # The saved text is exactly the rebuilt group text.
    assert saved_text == expected_training_text(members)

    # Count the distinct subjects directly, not by counting separators in the text.
    distinct = {clean_whitespace(s).lower() for s in members["Subject"] if clean_whitespace(s)}
    assert len(distinct) == MERGED_EXAMPLE_SUBJECTS
    assert saved_text.startswith(clean_whitespace(members.iloc[0]["Subject"]) + SUBJECT_SEPARATOR)


# ---------- 3. the matching real API input: one subject ----------

@SKIP_NO_DATA
def test_api_input_with_one_subject_differs_from_merged_training_text():
    raw, saved = load_raw(), load_saved()
    merged_text = saved.loc[saved["Message ID"] == MERGED_EXAMPLE_ID, "text"].iloc[0]
    body = raw.loc[raw["Message ID"] == MERGED_EXAMPLE_ID, "Message"].iloc[0]

    # A client sends one subject and the body, as an ordinary email would.
    api_text = build_email_text("meet local women", body)

    # Exactly one subject, then the body, as the API builds it.
    assert api_text == clean_whitespace("meet local women") + SUBJECT_SEPARATOR + clean_whitespace(body)
    # The merged training text is longer, because it carries every subject of the group.
    assert len(merged_text) > len(api_text) * 5
    # Both shapes share the same body text.
    assert merged_text.endswith(clean_whitespace(body)[-30:])
    assert api_text.endswith(clean_whitespace(body)[-30:])


def test_separator_shape_without_data():
    """Runs without processed files: one subject gives one separator, as expected."""
    assert build_email_text("one", "body") == "one" + SUBJECT_SEPARATOR + "body"
    assert build_email_text("", "body") == "body"
