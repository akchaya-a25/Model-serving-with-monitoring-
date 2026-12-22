"""Phase 3: evaluation helpers.

These functions turn true labels and predicted labels into the numbers reported
for each model. They do not choose anything. Every value is computed, never typed in.

The positive class is "spam". Precision, recall and F1 are reported for spam,
and macro-F1 averages the spam and ham scores equally.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from src.model import LABELS, POSITIVE_LABEL


def compute_metrics(y_true, y_pred):
    """Return the headline metrics plus the confusion matrix, as plain Python numbers.

    The confusion matrix uses rows = true label and columns = predicted label,
    in the order given by LABELS (ham first, then spam).
    """
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    tn, fp = int(cm[0, 0]), int(cm[0, 1])  # true ham: correct / flagged as spam
    fn, tp = int(cm[1, 0]), int(cm[1, 1])  # true spam: missed / caught

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_spam": float(precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)),
        "recall_spam": float(recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)),
        "f1_spam": float(f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": cm.tolist(),
            "true_negative_ham_as_ham": tn,
            "false_positive_ham_as_spam": fp,
            "false_negative_spam_as_ham": fn,
            "true_positive_spam_as_spam": tp,
        },
    }


def per_class_metrics(y_true, y_pred):
    """Return precision, recall, F1 and support for each class (ham and spam)."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    return {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(LABELS)
    }


def cv_summary(search, metric_names):
    """Summarise cross-validation scores for the best setting of one search.

    For each metric returns the mean and standard deviation across the folds.
    """
    index = search.best_index_
    summary = {}
    for name in metric_names:
        means = search.cv_results_[f"mean_test_{name}"]
        stds = search.cv_results_[f"std_test_{name}"]
        summary[name] = {"mean": float(means[index]), "std": float(stds[index])}
    return summary


def time_predictions(pipeline, texts):
    """Return (predictions, seconds) for transforming and predicting all texts."""
    import time

    start = time.perf_counter()
    predictions = pipeline.predict(texts)
    seconds = time.perf_counter() - start
    return np.asarray(predictions), seconds
