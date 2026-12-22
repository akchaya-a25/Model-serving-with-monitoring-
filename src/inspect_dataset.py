"""Inspect the Enron-Spam dataset and save a plain-text report.

Run from the project root:
    python -m src.inspect_dataset

The report is written to dataset/processed/inspection_report.txt.
Every number in it is computed from the file on disk. Nothing is typed in by hand.
"""

from pathlib import Path

from src.data_loader import DEFAULT_DATASET_PATH, load_dataset

REPORT_PATH = Path("dataset/processed/inspection_report.txt")


def build_report(df):
    """Return the inspection report as a string."""
    lines = []
    add = lines.append

    add("ENRON-SPAM DATASET INSPECTION REPORT")
    add("=" * 40)
    add(f"Rows: {len(df)}")
    add(f"Columns: {list(df.columns)}")
    add("")

    # Label distribution
    add("Label distribution (Spam/Ham):")
    counts = df["Spam/Ham"].value_counts()
    for label, count in counts.items():
        share = 100 * count / len(df)
        add(f"  {label}: {count} ({share:.2f}%)")
    add("")

    # Missing values. The loader keeps empty cells as "", so count those.
    add("Empty values per column (empty string counts as missing):")
    for col in df.columns:
        empty = int((df[col].astype(str).str.strip() == "").sum())
        add(f"  {col}: {empty}")
    add("")

    # Duplicates
    add("Duplicates:")
    add(f"  Exact duplicate rows (all columns): {int(df.duplicated().sum())}")
    add(f"  Duplicate Message ID values: {int(df['Message ID'].duplicated().sum())}")

    non_empty = df[df["Message"].str.strip() != ""]
    dup_text = int(non_empty.duplicated(subset=["Message"]).sum())
    add(f"  Repeated non-empty Message text (extra copies): {dup_text}")

    # Texts that appear with more than one label (label noise / leakage risk)
    repeated = non_empty[non_empty.duplicated(subset=["Message"], keep=False)]
    conflicts = repeated.groupby("Message")["Spam/Ham"].nunique()
    conflicting = int((conflicts > 1).sum())
    add(f"  Non-empty Message texts with conflicting labels: {conflicting}")
    add("")

    # Date range
    add("Date range:")
    add(f"  Earliest: {df['Date'].min()}")
    add(f"  Latest: {df['Date'].max()}")
    add("")

    # Text encoding
    non_ascii = int(df["Message"].str.contains(r"[^\x00-\x7F]", regex=True).sum())
    add(f"Messages containing non-ASCII characters: {non_ascii}")

    return "\n".join(lines) + "\n"


def main():
    df = load_dataset(DEFAULT_DATASET_PATH)
    report = build_report(df)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")

    print(report)
    print(f"Report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
