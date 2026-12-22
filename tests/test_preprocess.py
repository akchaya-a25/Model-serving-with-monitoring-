"""Tests for src/preprocess.py.

Most tests use tiny hand-made tables, so each rule can be checked by eye.
The last group checks the real output files and is skipped if they are missing.
"""

import pandas as pd
import pytest

from src import preprocess as pp


def make_frame(rows):
    """Build a frame in the same layout the data loader returns."""
    return pd.DataFrame(rows, columns=["Message ID", "Subject", "Message", "Spam/Ham", "Date"])


def prepared(rows):
    """Add the duplicate-group key, as the pipeline does before merging."""
    return pp.add_helper_columns(make_frame(rows))


# ---------- whitespace and keys ----------

def test_clean_whitespace_collapses_spaces_and_newlines():
    assert pp.clean_whitespace("  hello \n\t world  ") == "hello world"


def test_key_ignores_case_and_spacing_in_body():
    assert pp.make_duplicate_key("a", "Hello   World") == pp.make_duplicate_key("b", "hello world")


def test_key_uses_subject_when_body_is_empty():
    assert pp.make_duplicate_key("Sale", "") == "subject:sale"


def test_body_and_subject_keys_cannot_collide():
    assert pp.make_duplicate_key("hi", "") != pp.make_duplicate_key("x", "hi")


# ---------- removing empty records ----------

def test_removes_only_records_with_both_fields_empty():
    df = prepared(
        [
            [1, "", "", "ham", "2001-01-01"],
            [2, "subject only", "", "spam", "2001-01-01"],
            [3, "", "body only", "ham", "2001-01-01"],
        ]
    )
    kept, log = pp.remove_empty_records(df)
    assert list(kept["Message ID"]) == [2, 3]
    assert list(log["Message ID"]) == [1]
    assert log.iloc[0]["reason"] == pp.REASON_BOTH_EMPTY


# ---------- conflicting labels ----------

def test_conflicting_group_is_excluded_entirely():
    df = prepared(
        [
            [1, "a", "same body", "ham", "2001-01-01"],
            [2, "b", "same body", "spam", "2001-01-02"],
            [3, "c", "other body", "ham", "2001-01-03"],
        ]
    )
    kept, log, _ = pp.merge_duplicate_groups(df)
    assert list(kept["Message ID"]) == [3]
    conflicts = log[log["reason"] == pp.REASON_CONFLICT]
    assert sorted(conflicts["Message ID"]) == [1, 2]


def test_no_label_is_chosen_for_a_conflicting_group():
    df = prepared(
        [
            [1, "", "x", "ham", "2001-01-01"],
            [2, "", "x", "spam", "2001-01-01"],
        ]
    )
    kept, _, _ = pp.merge_duplicate_groups(df)
    assert kept.empty


# ---------- merging same-label duplicates ----------

def test_group_becomes_one_record_with_body_once():
    df = prepared(
        [
            [1, "first subject", "buy now", "spam", "2001-01-01"],
            [2, "second subject", "buy now", "spam", "2001-01-02"],
        ]
    )
    kept, _, _ = pp.merge_duplicate_groups(df)
    assert len(kept) == 1
    text = kept.iloc[0]["text"]
    assert text == "first subject | second subject | buy now"
    assert text.count("buy now") == 1


def test_every_distinct_subject_is_kept():
    df = prepared(
        [
            [1, "order verification", "body", "spam", "2001-01-01"],
            [2, "your order details", "body", "spam", "2001-01-02"],
            [3, "order verification", "body", "spam", "2001-01-03"],  # same subject again
        ]
    )
    kept, _, stats = pp.merge_duplicate_groups(df)
    text = kept.iloc[0]["text"]
    assert "order verification" in text
    assert "your order details" in text
    assert text.count("order verification") == 1  # distinct subjects appear once
    assert stats["subjects_added"] == 1


def test_kept_record_is_the_lowest_message_id():
    df = prepared(
        [
            [9, "z", "same", "spam", "2001-01-01"],
            [2, "a", "same", "spam", "2001-01-01"],
        ]
    )
    kept, _, _ = pp.merge_duplicate_groups(df)
    assert kept.iloc[0]["Message ID"] == 2


def test_removal_reasons_are_accurate():
    df = prepared(
        [
            [1, "alpha", "same body", "spam", "2001-01-01"],  # kept
            [2, "beta", "same body", "spam", "2001-01-02"],   # new subject -> added
            [3, "alpha", "same body", "spam", "2001-01-03"],  # subject already included
            [4, "", "same body", "spam", "2001-01-04"],       # empty subject
        ]
    )
    _, log, _ = pp.merge_duplicate_groups(df)
    reasons = dict(zip(log["Message ID"], log["reason"]))
    assert reasons[2] == pp.REASON_SUBJECT_ADDED
    assert reasons[3] == pp.REASON_NO_NEW_SUBJECT
    assert reasons[4] == pp.REASON_NO_NEW_SUBJECT
    assert set(log["kept_message_id"]) == {"1"}


def test_subject_only_group_keeps_its_subject():
    df = prepared(
        [
            [1, "Free Trial", "", "spam", "2001-01-01"],
            [2, "Free Trial", "", "spam", "2001-01-02"],
        ]
    )
    kept, _, _ = pp.merge_duplicate_groups(df)
    assert kept.iloc[0]["text"] == "Free Trial"


def test_unique_records_pass_through_unchanged():
    df = prepared(
        [
            [1, "one", "body one", "ham", "2001-01-01"],
            [2, "two", "body two", "spam", "2001-01-02"],
        ]
    )
    kept, log, stats = pp.merge_duplicate_groups(df)
    assert list(kept["text"]) == ["one | body one", "two | body two"]
    assert log.empty
    assert stats["groups_merged"] == 0


# ---------- splitting ----------

def make_balanced_kept(n_per_class=50):
    rows = []
    for i in range(n_per_class):
        rows.append([i, f"s{i}", f"spam text {i}", "spam", "2001-01-01"])
        rows.append([1000 + i, f"h{i}", f"ham text {i}", "ham", "2001-01-01"])
    kept, _, _ = pp.merge_duplicate_groups(prepared(rows))
    return kept


def test_split_is_80_20_and_stratified():
    train, test = pp.split_dataset(make_balanced_kept(50))
    assert len(train) == 80
    assert len(test) == 20
    assert (test["Spam/Ham"] == "spam").sum() == 10


def test_split_is_reproducible():
    kept = make_balanced_kept(50)
    _, test_a = pp.split_dataset(kept)
    _, test_b = pp.split_dataset(kept)
    assert list(test_a["Message ID"]) == list(test_b["Message ID"])


def test_duplicate_group_is_never_split_across_train_and_test():
    # 30 spam groups, each made of 3 copies with different subjects,
    # plus 30 unique ham emails. Each spam group must stay in one split.
    rows = []
    for g in range(30):
        for copy in range(3):
            rows.append([g * 10 + copy, f"subject {g}-{copy}", f"same body {g}", "spam", "2001-01-01"])
    for h in range(30):
        rows.append([1000 + h, f"ham subject {h}", f"unique ham body {h}", "ham", "2001-01-01"])
    kept, log, stats = pp.merge_duplicate_groups(prepared(rows))
    assert stats["groups_merged"] == 30
    train, test = pp.split_dataset(kept)
    shared = set(train["dup_key"]) & set(test["dup_key"])
    assert shared == set()
    assert len(kept) == 60  # 30 merged spam groups + 30 ham records


# ---------- verification ----------

def build_outputs(rows):
    """Run the whole in-memory pipeline on a small table and return its parts."""
    raw = make_frame(rows)
    df = pp.add_helper_columns(raw)
    df, log_empty = pp.remove_empty_records(df)
    kept, log_merge, _ = pp.merge_duplicate_groups(df)
    train, test = pp.split_dataset(kept)
    train_out = pp.to_output_format(train)
    test_out = pp.to_output_format(test)
    removed = pd.concat([log_empty, log_merge], ignore_index=True)
    return raw, train_out, test_out, removed


# Realistic-sized small dataset that contains every case the pipeline handles:
# unique spam and ham, two merged same-label groups, an empty record,
# and a conflicting-label group.
SMALL = (
    [[i, f"spam subject {i}", f"spam body {i}", "spam", "2001-01-01"] for i in range(1, 11)]
    + [[i, f"ham subject {i}", f"ham body {i}", "ham", "2001-01-01"] for i in range(11, 21)]
    + [
        [21, "dup a", "dup body x", "spam", "2001-01-01"],
        [22, "dup b", "dup body x", "spam", "2001-01-02"],
        [23, "dup c", "dup body y", "ham", "2001-01-03"],
        [24, "dup d", "dup body y", "ham", "2001-01-04"],
        [25, "", "", "ham", "2001-01-05"],
        [26, "conflict", "conflict body", "ham", "2001-01-06"],
        [27, "conflict", "conflict body", "spam", "2001-01-07"],
    ]
)


def test_verification_passes_on_correct_outputs():
    raw, train_out, test_out, removed = build_outputs(SMALL)
    results = pp.verify_outputs(raw, train_out, test_out, removed)
    failed = [name for name, _, passed in results if not passed]
    assert failed == []


def test_verification_detects_a_body_split_across_sets():
    raw, train_out, test_out, removed = build_outputs(SMALL)
    # Corrupt the output on purpose: put a copy of one record into the other set.
    extra = train_out.iloc[[0]].copy()
    extra["Message ID"] = 999999
    bad_test = pd.concat([test_out, extra], ignore_index=True)
    results = pp.verify_outputs(raw, train_out, bad_test, removed)
    failed = [name for name, _, passed in results if not passed]
    assert failed != []


def test_verification_detects_lost_subject():
    raw, train_out, test_out, removed = build_outputs(SMALL)
    broken = train_out.copy()
    # Remove every "spam subject" phrase from the training text, as if subjects were dropped.
    broken["text"] = broken["text"].str.replace("spam subject", "", regex=False)
    results = pp.verify_outputs(raw, broken, test_out, removed)
    failed = [name for name, _, passed in results if not passed]
    assert any("Subject lines lost" in name for name in failed)


def test_output_format_has_expected_columns():
    _, train_out, _, _ = build_outputs(SMALL)
    assert list(train_out.columns) == ["Message ID", "text", "label"]


# ---------- real output files ----------

REAL_FILES_READY = (
    pp.TRAIN_PATH.exists() and pp.TEST_PATH.exists() and pp.REMOVED_PATH.exists()
)


@pytest.mark.skipif(not REAL_FILES_READY, reason="Run python -m src.preprocess first")
def test_real_outputs_pass_every_verification_check():
    raw = pp.load_dataset(pp.DEFAULT_DATASET_PATH)
    train = pd.read_csv(pp.TRAIN_PATH, keep_default_na=False)
    test = pd.read_csv(pp.TEST_PATH, keep_default_na=False)
    removed = pd.read_csv(pp.REMOVED_PATH, keep_default_na=False)
    results = pp.verify_outputs(raw, train, test, removed)
    failed = [(name, value) for name, value, passed in results if not passed]
    assert failed == []


@pytest.mark.skipif(not REAL_FILES_READY, reason="Run python -m src.preprocess first")
def test_real_outputs_have_no_empty_text_and_valid_labels():
    for path in (pp.TRAIN_PATH, pp.TEST_PATH):
        df = pd.read_csv(path, keep_default_na=False)
        assert (df["text"].str.strip() != "").all()
        assert set(df["label"]) <= {"spam", "ham"}


@pytest.mark.skipif(not REAL_FILES_READY, reason="Run python -m src.preprocess first")
def test_real_report_numbers_match_saved_csvs():
    import re

    report = pp.REPORT_PATH.read_text(encoding="utf-8")
    train = pd.read_csv(pp.TRAIN_PATH, keep_default_na=False)
    test = pd.read_csv(pp.TEST_PATH, keep_default_na=False)
    removed = pd.read_csv(pp.REMOVED_PATH, keep_default_na=False)

    def grab(pattern):
        match = re.search(pattern, report)
        assert match, f"pattern not found in report: {pattern}"
        return int(match.group(1))

    assert grab(r"Training records: (\d+)") == len(train)
    assert grab(r"Testing records:\s+(\d+)") == len(test)
    assert grab(r"Final records \(one per duplicate group\): (\d+)") == len(train) + len(test)
    assert grab(r"Total records not kept as their own row: (\d+)") == len(removed)
    assert grab(r"Training records: \d+ \(spam: (\d+)") == int((train["label"] == "spam").sum())
    assert grab(r"Testing records:\s+\d+ \(spam: (\d+)") == int((test["label"] == "spam").sum())
    assert "ALL CHECKS PASSED" in report
