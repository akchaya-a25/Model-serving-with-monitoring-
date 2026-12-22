"""Phase 2: clean the Enron-Spam data and split it into train and test sets.

What this module does, in order:

1. Load the raw CSV (through src/data_loader.py). The raw file is never changed.
2. Remove records where BOTH Subject and Message are empty.
3. Group duplicate emails. Two emails are in the same group when their message
   body is the same after lowercasing and collapsing spaces. Emails with an empty
   body are grouped by their subject instead.
   - Conflicting labels: if a group has both spam and ham, EVERY record in the
     group is excluded. Labels are never picked at random.
   - Same label: the group becomes ONE record. Its body is kept once, and the
     distinct subject lines of all its members are merged into the text, joined
     with " | ". Subjects are not thrown away, because words such as "verification"
     or "your order" can be spam signals.
4. Build the model text: merged subjects, then the body. Only whitespace is tidied.
   Case, punctuation and symbols are kept, because "$", "!!!" and capitals are
   useful spam signals.
5. Split into 80% train and 20% test, stratified by label, with a fixed random seed.
   Each group is ONE record at this point, so all of a group's records are in the
   same split by construction.
6. Verify the saved files against the raw data (see verify_outputs).

Every removed or merged record is written to dataset/processed/removed_records.csv
with its reason, so nothing disappears silently.

Run from the project root:
    python -m src.preprocess
"""

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import DEFAULT_DATASET_PATH, load_dataset

PROCESSED_DIR = Path("dataset/processed")
TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"
REMOVED_PATH = PROCESSED_DIR / "removed_records.csv"
REPORT_PATH = PROCESSED_DIR / "preprocessing_report.txt"

RANDOM_STATE = 42  # fixed seed so the split is reproducible
TEST_SIZE = 0.2    # 20% test, 80% train
SUBJECT_SEPARATOR = " | "  # placed between merged subject lines

REASON_BOTH_EMPTY = "subject and message both empty (excluded)"
REASON_CONFLICT = "same message body but conflicting labels; whole group excluded"
REASON_SUBJECT_ADDED = (
    "same message body and label as kept record; its subject was added to the kept record"
)
REASON_NO_NEW_SUBJECT = (
    "same message body and label as kept record; subject empty or already included "
    "(nothing new to keep)"
)
MERGE_REASONS = {REASON_SUBJECT_ADDED, REASON_NO_NEW_SUBJECT}


def clean_whitespace(value):
    """Turn tabs and runs of spaces/newlines into single spaces, and trim the ends."""
    return re.sub(r"\s+", " ", str(value)).strip()


def make_duplicate_key(subject, message):
    """Return the key that decides which emails belong to the same group.

    The key is lowercased with spaces collapsed. Bodies and subjects get
    different prefixes, so a subject can never be mistaken for a body.
    """
    body = clean_whitespace(message).lower()
    if body:
        return "body:" + body
    return "subject:" + clean_whitespace(subject).lower()


def add_helper_columns(df):
    """Return a copy with the duplicate-group key added."""
    out = df.copy()
    out["dup_key"] = [
        make_duplicate_key(s, m) for s, m in zip(out["Subject"], out["Message"])
    ]
    return out


def make_log(rows, reason, kept_id=""):
    """Build removal-log rows for the given records."""
    return pd.DataFrame(
        {
            "Message ID": rows["Message ID"].values,
            "Spam/Ham": rows["Spam/Ham"].values,
            "reason": reason,
            "kept_message_id": kept_id if isinstance(kept_id, str) else kept_id.values,
        },
        columns=["Message ID", "Spam/Ham", "reason", "kept_message_id"],
    )


def remove_empty_records(df):
    """Split off records where both Subject and Message are empty.

    Returns (kept_df, removed_log_df).
    """
    both_empty = (df["Subject"].str.strip() == "") & (df["Message"].str.strip() == "")
    log = make_log(df[both_empty], REASON_BOTH_EMPTY)
    return df[~both_empty].copy(), log


def find_conflicting_groups(df):
    """Return the group keys whose records carry more than one label."""
    labels_per_key = df.groupby("dup_key")["Spam/Ham"].nunique()
    return set(labels_per_key[labels_per_key > 1].index)


def merge_duplicate_groups(df):
    """Turn each duplicate group into one record.

    Returns (kept_df, removed_log_df, stats).
    - kept_df has one row per group. Its text holds the distinct subjects and
      the body once.
    - removed_log_df lists every excluded or merged record and why.
    - stats holds counts for the report.
    """
    df = df.sort_values("Message ID").reset_index(drop=True)

    conflict_keys = find_conflicting_groups(df)
    in_conflict = df["dup_key"].isin(conflict_keys)
    conflict_log = make_log(df[in_conflict], REASON_CONFLICT)
    df = df[~in_conflict]

    kept_rows = []
    merge_log_rows = []
    stats = {
        "groups_merged": 0,
        "records_merged": 0,
        "subjects_added": 0,
        "example": None,
    }

    for _, group in df.groupby("dup_key", sort=False):
        group = group.sort_values("Message ID")
        kept = group.iloc[0]
        kept_id = kept["Message ID"]
        body = clean_whitespace(kept["Message"])

        # Collect distinct subjects in order. Keep the first spelling.
        seen = set()
        subjects = []
        for position, (_, row) in enumerate(group.iterrows()):
            subject = clean_whitespace(row["Subject"])
            is_new = bool(subject) and subject.lower() not in seen
            if is_new:
                seen.add(subject.lower())
                subjects.append(subject)
            if position > 0:
                merge_log_rows.append(
                    {
                        "Message ID": row["Message ID"],
                        "Spam/Ham": row["Spam/Ham"],
                        "reason": REASON_SUBJECT_ADDED if is_new else REASON_NO_NEW_SUBJECT,
                        "kept_message_id": str(kept_id),
                    }
                )

        parts = subjects + ([body] if body else [])
        text = SUBJECT_SEPARATOR.join(parts)

        kept_subject_count = 1 if clean_whitespace(kept["Subject"]) else 0
        kept_rows.append(
            {
                "Message ID": kept_id,
                "Spam/Ham": kept["Spam/Ham"],
                "dup_key": kept["dup_key"],
                "text": text,
                "members": len(group),
            }
        )

        if len(group) > 1:
            stats["groups_merged"] += 1
            stats["records_merged"] += len(group) - 1
            stats["subjects_added"] += len(subjects) - kept_subject_count

    kept_df = pd.DataFrame(
        kept_rows, columns=["Message ID", "Spam/Ham", "dup_key", "text", "members"]
    ).sort_values("Message ID").reset_index(drop=True)

    if not kept_df.empty:
        most = kept_df.loc[kept_df["members"].idxmax()]
        stats["example"] = {
            "Message ID": int(most["Message ID"]),
            "members": int(most["members"]),
            "text": most["text"],
        }

    merge_log = pd.DataFrame(
        merge_log_rows, columns=["Message ID", "Spam/Ham", "reason", "kept_message_id"]
    )
    removed_log = pd.concat([conflict_log, merge_log], ignore_index=True)
    return kept_df, removed_log, stats


def split_dataset(df):
    """Stratified 80/20 split with a fixed seed. Returns (train_df, test_df)."""
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df["Spam/Ham"],
        random_state=RANDOM_STATE,
    )
    return train_df.sort_values("Message ID"), test_df.sort_values("Message ID")


def to_output_format(df):
    """Keep only the columns the training code needs, with clear names."""
    return pd.DataFrame(
        {
            "Message ID": df["Message ID"],
            "text": df["text"],
            "label": df["Spam/Ham"],
        }
    )


def verify_outputs(raw_df, train_out, test_out, removed_log):
    """Check the output files against the raw data.

    Returns a list of (check name, value, passed) tuples. Every check should pass.
    """
    raw = add_helper_columns(raw_df)
    raw["body_norm"] = raw["Message"].map(lambda m: clean_whitespace(m).lower())
    raw["subj_norm"] = raw["Subject"].map(lambda s: clean_whitespace(s).lower())
    raw_ids = set(raw["Message ID"])

    train_ids = set(train_out["Message ID"])
    test_ids = set(test_out["Message ID"])
    kept_ids = train_ids | test_ids
    removed_ids = set(removed_log["Message ID"])

    results = []

    def check(name, value, passed):
        results.append((name, value, bool(passed)))

    # --- accounting ---
    unaccounted = raw_ids - (kept_ids | removed_ids)
    check("Raw records not accounted for", len(unaccounted), len(unaccounted) == 0)
    unknown = (kept_ids | removed_ids) - raw_ids
    check("Output IDs that do not exist in raw data", len(unknown), len(unknown) == 0)
    both = kept_ids & removed_ids
    check("Records both kept and removed", len(both), len(both) == 0)
    in_both_splits = train_ids & test_ids
    check("Records in both train and test", len(in_both_splits), len(in_both_splits) == 0)

    # --- merged copies must point at a kept record ---
    merged = removed_log[removed_log["reason"].isin(MERGE_REASONS)]
    kept_of = {i: i for i in kept_ids}
    for rid, kid in zip(merged["Message ID"], merged["kept_message_id"]):
        kept_of[int(rid)] = int(kid)
    dangling = [k for k in kept_of.values() if k not in kept_ids]
    check("Merged copies pointing to a missing kept record", len(dangling), len(dangling) == 0)

    excluded = removed_log[~removed_log["reason"].isin(MERGE_REASONS)]
    has_ref = (excluded["kept_message_id"].astype(str) != "").sum()
    check("Excluded records carrying a kept reference", int(has_ref), has_ref == 0)

    # --- one record per group, one split per group ---
    split_of = {i: "train" for i in train_ids}
    split_of.update({i: "test" for i in test_ids})
    mapped = raw[raw["Message ID"].isin(kept_of.keys())].copy()
    mapped["kept_id"] = mapped["Message ID"].map(kept_of)
    mapped["split"] = mapped["kept_id"].map(split_of)
    mapped["kept_text"] = mapped["kept_id"].map(
        dict(zip(pd.concat([train_out, test_out])["Message ID"],
                 pd.concat([train_out, test_out])["text"]))
    )

    kept_records = mapped[mapped["Message ID"].isin(kept_ids)]
    extra_kept = len(kept_records) - kept_records["dup_key"].nunique()
    check("Output records sharing a duplicate group", extra_kept, extra_kept == 0)

    splits_per_group = mapped.groupby("dup_key")["split"].nunique()
    split_breaks = int((splits_per_group > 1).sum())
    check("Duplicate groups split between train and test", split_breaks, split_breaks == 0)

    body_train = set(mapped.loc[(mapped["split"] == "train") & (mapped["body_norm"] != ""), "body_norm"])
    body_test = set(mapped.loc[(mapped["split"] == "test") & (mapped["body_norm"] != ""), "body_norm"])
    check("Duplicate message bodies across train and test", len(body_train & body_test), len(body_train & body_test) == 0)

    shared_text = set(train_out["text"]) & set(test_out["text"])
    check("Identical text across train and test", len(shared_text), len(shared_text) == 0)

    # --- conflicts ---
    kept_keys = set(kept_records["dup_key"])
    spread = raw[raw["dup_key"].isin(kept_keys)].groupby("dup_key")["Spam/Ham"].nunique()
    conflicts_left = int((spread > 1).sum())
    check("Conflicting-label groups remaining in output", conflicts_left, conflicts_left == 0)

    output_labels = dict(zip(pd.concat([train_out, test_out])["Message ID"],
                             pd.concat([train_out, test_out])["label"]))
    label_mismatch = int(
        (kept_records["Message ID"].map(output_labels) != kept_records["Spam/Ham"]).sum()
    )
    check("Output labels that differ from raw labels", label_mismatch, label_mismatch == 0)

    # --- subject information preserved ---
    kt = mapped["kept_text"].fillna("").map(lambda t: clean_whitespace(t).lower())
    subject_in_text = [s == "" or s in t for s, t in zip(mapped["subj_norm"], kt)]
    subjects_checked = int((mapped["subj_norm"] != "").sum())
    subjects_lost = int((~pd.Series(subject_in_text, index=mapped.index)).sum())
    check(
        f"Subject lines lost from the text (of {subjects_checked} checked)",
        subjects_lost,
        subjects_lost == 0,
    )

    # --- body appears once, at the end of each kept text ---
    kept_nonempty = kept_records[kept_records["body_norm"] != ""]
    body_at_end = [
        clean_whitespace(t).lower().endswith(b)
        for t, b in zip(kept_nonempty["kept_text"].fillna(""), kept_nonempty["body_norm"])
    ]
    body_missing = int((~pd.Series(body_at_end, dtype=bool)).sum()) if body_at_end else 0
    check("Kept records whose body is not at the end of the text", body_missing, body_missing == 0)

    return results


def label_counts(df):
    """Return counts and percentages per label as a readable string."""
    counts = df["label"].value_counts() if "label" in df else df["Spam/Ham"].value_counts()
    total = len(df)
    lines = []
    for label in ["spam", "ham"]:
        n = int(counts.get(label, 0))
        pct = 100 * n / total if total else 0
        lines.append(f"{label}: {n} ({pct:.2f}%)")
    return ", ".join(lines)


def build_report(stages, conflict_rows, merge_stats, removed_log, verification,
                 train_out, test_out, raw_df, final_out):
    """Return the preprocessing report as text. Numbers come from the saved files."""
    lines = []
    add = lines.append
    add("PHASE 2 PREPROCESSING REPORT")
    add("=" * 40)
    add("")
    add(f"Original records (raw CSV): {len(raw_df)}")
    add(f"Original label distribution: {label_counts(raw_df.rename(columns={'Spam/Ham': 'label'}))}")
    add("")

    add("Missing values in the raw data (empty strings):")
    add(f"  Empty Subject: {int((raw_df['Subject'].str.strip() == '').sum())}")
    add(f"  Empty Message: {int((raw_df['Message'].str.strip() == '').sum())}")
    add("")

    add("Processing steps (record counts before -> after):")
    for name, before, after in stages:
        add(f"  {name}: {before} -> {after} (removed {before - after})")
    add("")

    add("Duplicate groups and merging:")
    add(f"  Groups with the same body and label that were merged: {merge_stats['groups_merged']}")
    add(f"  Records merged into kept records: {merge_stats['records_merged']}")
    add(f"  Distinct subject lines added to kept records: {merge_stats['subjects_added']}")
    add(f"  Groups with conflicting labels (excluded entirely): {conflict_rows['dup_key'].nunique()}")
    add("")

    add("Removed and merged records by reason (full list in removed_records.csv):")
    for reason, n in removed_log["reason"].value_counts().items():
        add(f"  {reason}: {n}")
    add(f"  Total records not kept as their own row: {len(removed_log)}")
    add("")

    add("Conflicting-label records (excluded, not resolved):")
    for _, row in conflict_rows.iterrows():
        add(
            f"  Message ID {row['Message ID']} | label {row['Spam/Ham']} | "
            f"subject: {row['Subject'][:60]!r} | body: {row['Message'][:60]!r}"
        )
    add("")

    if merge_stats.get("example"):
        ex = merge_stats["example"]
        add(f"Example of a merged record (Message ID {ex['Message ID']}, "
            f"{ex['members']} original emails):")
        text = ex["text"]
        shown = text if len(text) <= 400 else text[:250] + " ... " + text[-120:]
        add(f"  {shown}")
        add("")

    add(f"Final records (one per duplicate group): {len(final_out)}")
    add(f"Final label distribution: {label_counts(final_out)}")
    add("")

    add(f"Split (stratified, test_size={TEST_SIZE}, random_state={RANDOM_STATE}):")
    add(f"  Training records: {len(train_out)} ({label_counts(train_out)})")
    add(f"  Testing records:  {len(test_out)} ({label_counts(test_out)})")
    add("")

    add("Verification against the saved files:")
    all_passed = all(passed for _, _, passed in verification)
    for name, value, passed in verification:
        add(f"  [{'PASS' if passed else 'FAIL'}] {name}: {value}")
    add(f"  Overall: {'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")
    add("")

    add("Known limitation: near-duplicates that differ in more than case or spacing")
    add("(for example, a reply that quotes the original with extra words) are not")
    add("detected. They are kept as separate records, so similar emails may land in both sets.")
    return "\n".join(lines) + "\n"


def run_preprocessing(raw_path=DEFAULT_DATASET_PATH):
    """Run the whole Phase 2 pipeline, save the outputs and verify them."""
    raw_df = load_dataset(raw_path)
    stages = []

    df = add_helper_columns(raw_df)
    before = len(df)
    df, log_empty = remove_empty_records(df)
    stages.append(("Remove records with both subject and message empty", before, len(df)))

    conflict_rows = df[df["dup_key"].isin(find_conflicting_groups(df))].sort_values("Message ID")
    before = len(df)
    kept_df, log_merge, merge_stats = merge_duplicate_groups(df)
    stages.append(("Merge duplicate groups (excluding conflicting groups)", before, len(kept_df)))

    train_df, test_df = split_dataset(kept_df)
    train_out = to_output_format(train_df)
    test_out = to_output_format(test_df)

    removed_log = pd.concat([log_empty, log_merge], ignore_index=True)
    removed_log = removed_log.sort_values("Message ID").reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_out.to_csv(TRAIN_PATH, index=False, encoding="utf-8")
    test_out.to_csv(TEST_PATH, index=False, encoding="utf-8")
    removed_log.to_csv(REMOVED_PATH, index=False, encoding="utf-8")

    # Verify the files as they now are on disk, not the in-memory frames.
    train_saved = pd.read_csv(TRAIN_PATH, keep_default_na=False)
    test_saved = pd.read_csv(TEST_PATH, keep_default_na=False)
    removed_saved = pd.read_csv(REMOVED_PATH, keep_default_na=False)
    verification = verify_outputs(raw_df, train_saved, test_saved, removed_saved)

    final_out = pd.concat([train_saved, test_saved]).sort_values("Message ID")
    report = build_report(
        stages, conflict_rows, merge_stats, removed_saved, verification,
        train_saved, test_saved, raw_df, final_out,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")

    return {
        "raw": len(raw_df),
        "final": len(final_out),
        "train": len(train_saved),
        "test": len(test_saved),
        "removed": len(removed_saved),
        "verification_passed": all(p for _, _, p in verification),
    }


def main():
    summary = run_preprocessing()
    print(REPORT_PATH.read_text(encoding="utf-8"))
    print(f"Train file: {TRAIN_PATH}")
    print(f"Test file:  {TEST_PATH}")
    print(f"Removed-record log: {REMOVED_PATH}")
    print(f"Summary: {summary}")


if __name__ == "__main__":
    main()
