"""Tests for src/data_loader.py.

Two kinds of test here:
- Small fake CSV files, to check the loader logic. These run anywhere.
- Checks on the real downloaded dataset. These are skipped if the file is missing.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import (
    DEFAULT_DATASET_PATH,
    EXPECTED_COLUMNS,
    load_dataset,
)

HEADER = ",".join(EXPECTED_COLUMNS)


def write_csv(tmp_path, body, header=HEADER):
    path = tmp_path / "data.csv"
    path.write_text(header + "\n" + body, encoding="utf-8")
    return path


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "does_not_exist.csv")


def test_loads_valid_small_file(tmp_path):
    path = write_csv(
        tmp_path,
        '0,hello,"win money now",spam,2001-01-01\n'
        "1,meeting,see you at 3,ham,2001-01-02\n",
    )
    df = load_dataset(path)
    assert list(df.columns) == EXPECTED_COLUMNS
    assert len(df) == 2


def test_empty_cells_stay_empty_strings(tmp_path):
    path = write_csv(tmp_path, "0,,,ham,2001-01-01\n")
    df = load_dataset(path)
    assert df.loc[0, "Subject"] == ""
    assert df.loc[0, "Message"] == ""


def test_missing_column_raises(tmp_path):
    path = write_csv(
        tmp_path,
        "0,hello,spam,2001-01-01\n",
        header="Message ID,Subject,Spam/Ham,Date",
    )
    with pytest.raises(ValueError, match="missing expected columns"):
        load_dataset(path)


def test_unknown_label_raises(tmp_path):
    path = write_csv(tmp_path, "0,hello,body,maybe,2001-01-01\n")
    with pytest.raises(ValueError, match="Unexpected labels"):
        load_dataset(path)


def test_real_dataset_structure():
    if not DEFAULT_DATASET_PATH.exists():
        pytest.skip("Real dataset not downloaded yet")
    df = load_dataset(DEFAULT_DATASET_PATH)
    assert list(df.columns) == EXPECTED_COLUMNS
    assert set(df["Spam/Ham"].unique()) == {"spam", "ham"}
    assert len(df) == 33716
    assert df["Message ID"].is_unique
