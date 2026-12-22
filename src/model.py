"""Phase 3: shared model definitions.

Everything here describes the models. Nothing here trains on the test set.

A "pipeline" in this project is two steps chained together:
1. TF-IDF vectorizer: turns email text into numbers.
2. Classifier: decides SPAM or GENUINE (stored as "spam" / "ham") from those numbers.

Putting both steps in one scikit-learn Pipeline means the vectorizer is fitted
only on the data the pipeline is trained on. During cross-validation, each fold
gets its own vectorizer, so validation words never leak into training.
"""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROCESSED_DIR = Path("dataset/processed")
TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"

RANDOM_STATE = 42
POSITIVE_LABEL = "spam"   # the class we care most about detecting
LABELS = ["ham", "spam"]  # fixed order for confusion matrices

# Settings kept fixed for every experiment. They are not tuned.
TFIDF_MIN_DF = 2        # ignore words that appear in fewer than 2 emails
TFIDF_SUBLINEAR = True  # use 1 + log(tf) so very long emails do not dominate

# Candidate settings searched with cross-validation on the TRAINING set only.
#
# Search version 2 (expanded). Version 1 used max_features [20000, 50000] and
# C [0.1, 1.0, 10.0]. Version 2 adds max_features=100000 and C=100.
# The version 1 results are kept in models/previous_search/ for comparison.
SEARCH_VERSION = 2
TFIDF_GRID = {
    "ngram_range": [(1, 1), (1, 2)],
    "max_features": [20000, 50000, 100000],
}

ALGORITHMS = {
    "Multinomial Naive Bayes": {
        "make": lambda: MultinomialNB(),
        "grid": {"alpha": [0.1, 0.5, 1.0]},
    },
    "Logistic Regression": {
        "make": lambda: LogisticRegression(solver="liblinear", max_iter=2000,
                                           random_state=RANDOM_STATE),
        "grid": {"C": [0.1, 1.0, 10.0, 100.0]},
    },
    "Linear SVM": {
        "make": lambda: LinearSVC(max_iter=5000, random_state=RANDOM_STATE),
        "grid": {"C": [0.1, 1.0, 10.0, 100.0]},
    },
}


def make_pipeline(algorithm_name, ngram_range=(1, 2), max_features=50000):
    """Return an untrained pipeline: TF-IDF followed by the named classifier."""
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=TFIDF_MIN_DF,
        sublinear_tf=TFIDF_SUBLINEAR,
        lowercase=True,
    )
    classifier = ALGORITHMS[algorithm_name]["make"]()
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def build_param_grid(algorithm_name):
    """Return the parameter grid for GridSearchCV: TF-IDF settings plus classifier settings."""
    grid = {f"tfidf__{key}": values for key, values in TFIDF_GRID.items()}
    for key, values in ALGORITHMS[algorithm_name]["grid"].items():
        grid[f"clf__{key}"] = values
    return grid


def load_split(path):
    """Load a processed split. Returns (DataFrame, X texts, y labels)."""
    df = pd.read_csv(path, keep_default_na=False)
    return df, df["text"].tolist(), df["label"].tolist()


def describe_split(df, name):
    """Return a dictionary describing one split: size, columns and label counts."""
    counts = df["label"].value_counts().to_dict()
    total = len(df)
    return {
        "name": name,
        "rows": total,
        "columns": list(df.columns),
        "label_counts": {label: int(counts.get(label, 0)) for label in LABELS},
        "label_share": {label: round(counts.get(label, 0) / total, 4) for label in LABELS},
    }
