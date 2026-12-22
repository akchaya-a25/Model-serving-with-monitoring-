"""Load the Enron-Spam CSV and check that it has the structure we expect.

This module only reads and validates the data. It does not clean or
change any records; that happens in Phase 2.
"""

from pathlib import Path

import pandas as pd

# Column names exactly as they appear in enron_spam_data.csv
EXPECTED_COLUMNS = ["Message ID", "Subject", "Message", "Spam/Ham", "Date"]

# Labels used in the "Spam/Ham" column
VALID_LABELS = {"spam", "ham"}

# Default location after extracting enron_spam_data.zip (see README)
DEFAULT_DATASET_PATH = Path("dataset/raw/enron_spam_data.csv")


def load_dataset(path=DEFAULT_DATASET_PATH):
    """Read the CSV and return it as a pandas DataFrame.

    Raises:
        FileNotFoundError: if the CSV is not at ``path``.
        ValueError: if columns are missing or labels are not spam/ham.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download and extract "
            "enron_spam_data.zip first (see README.md)."
        )

    # keep_default_na=False stops pandas turning empty cells into NaN,
    # so missing text stays visible as "" and can be counted directly.
    df = pd.read_csv(path, encoding="utf-8", keep_default_na=False)

    validate_columns(df)
    validate_labels(df)
    return df


def validate_columns(df):
    """Raise ValueError if any expected column is missing."""
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")


def validate_labels(df):
    """Raise ValueError if the label column has values other than spam/ham."""
    unknown = set(df["Spam/Ham"].unique()) - VALID_LABELS
    if unknown:
        raise ValueError(f"Unexpected labels found: {sorted(unknown)}")
