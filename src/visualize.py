"""Phase 3: charts for the model comparison.

Every chart is drawn from numbers already computed in train.py. Nothing is typed in.
The matplotlib backend is set to "Agg" so charts can be saved without a display.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must come after the backend is set)
import numpy as np  # noqa: E402

from src.model import LABELS  # noqa: E402


def plot_model_comparison(rows, path):
    """Grouped bar chart: test-set metrics for each algorithm.

    rows is a list of dicts with keys "algorithm", "precision_spam",
    "recall_spam", "f1_spam" and "f1_macro".
    """
    metrics = ["precision_spam", "recall_spam", "f1_spam", "f1_macro"]
    labels = [row["algorithm"] for row in rows]
    x = np.arange(len(labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, metric in enumerate(metrics):
        values = [row[metric] for row in rows]
        bars = ax.bar(x + (offset - 1.5) * width, values, width, label=metric)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.005, f"{value:.3f}",
                    ha="center", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score on the test set")
    ax.set_title("Model comparison on the test set (computed once, after selection)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion_matrix(matrix, path, title):
    """Draw a labelled confusion matrix (rows = true label, columns = predicted label)."""
    cm = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046)

    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS)
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    threshold = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_classification_performance(per_class, path, title):
    """Bar chart of precision, recall and F1 for each class.

    per_class maps each label to a dict with "precision", "recall" and "f1".
    """
    metrics = ["precision", "recall", "f1"]
    x = np.arange(len(LABELS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for offset, metric in enumerate(metrics):
        values = [per_class[label][metric] for label in LABELS]
        bars = ax.bar(x + (offset - 1) * width, values, width, label=metric)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}",
                    ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
