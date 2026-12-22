"""Phase 3: train, compare and save the spam classifiers.

The order of work is strict, so the test set cannot influence the choice of model:

1. Data understanding: check the processed splits and that no body group crosses them.
2. Search: for each algorithm, grid-search TF-IDF and classifier settings with
   5-fold cross-validation on the TRAINING set only.
3. Selection: the algorithm whose best setting has the highest mean cross-validated
   macro-F1 is chosen. This uses training data only.
4. Save the selected model, its TF-IDF vectorizer, and the configuration.
5. Test set: only now is the test set used. Every algorithm's best setting is
   scored on it, for the comparison table. This does not change the selection.

Run from the project root:
    python -m src.train
"""

import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src import evaluate as ev
from src import visualize as viz
from src.data_loader import DEFAULT_DATASET_PATH, load_dataset
from src.model import (
    ALGORITHMS,
    LABELS,
    SEARCH_VERSION,
    POSITIVE_LABEL,
    RANDOM_STATE,
    TEST_PATH,
    TFIDF_GRID,
    TFIDF_MIN_DF,
    TFIDF_SUBLINEAR,
    TRAIN_PATH,
    build_param_grid,
    describe_split,
    load_split,
    make_pipeline,
)
from src.preprocess import clean_whitespace

MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "spam_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
CONFIG_PATH = MODELS_DIR / "model_config.json"
RESULTS_PATH = MODELS_DIR / "evaluation_results.json"
COMPARISON_PATH = MODELS_DIR / "comparison_table.csv"
CV_RESULTS_PATH = MODELS_DIR / "cv_results.csv"
FIG_DIR = MODELS_DIR / "figures"

# Results of search version 1, kept for comparison. Copied before version 2 ran.
PREVIOUS_DIR = MODELS_DIR / "previous_search"
PREVIOUS_CV_PATH = PREVIOUS_DIR / "cv_results.csv"
PREVIOUS_EVAL_PATH = PREVIOUS_DIR / "evaluation_results.json"
SEARCH_COMPARISON_PATH = MODELS_DIR / "search_comparison.csv"

PREVIOUS_TEST_NOTE = (
    "The test set was evaluated during the initial comparison (search version 1). "
    "Test-set numbers in this run are a second look at the same test set, so they are "
    "not an unbiased estimate of performance on unseen email. Neither search used the "
    "test set to choose hyperparameters."
)

CV_FOLDS = 5
N_JOBS = 2  # the machine has 2 CPU cores
SELECTION_METRIC = "macro_f1"  # decided before any results were seen

SCORING = {
    "macro_f1": "f1_macro",
    "accuracy": "accuracy",
    "precision_spam": make_scorer(precision_score, pos_label=POSITIVE_LABEL, zero_division=0),
    "recall_spam": make_scorer(recall_score, pos_label=POSITIVE_LABEL, zero_division=0),
    "f1_spam": make_scorer(f1_score, pos_label=POSITIVE_LABEL, zero_division=0),
}


def check_split_overlap(train_df, test_df):
    """Check that no non-empty body appears in both splits, using the raw data.

    The processed files do not keep the body separately, so it is looked up by
    Message ID in the raw CSV. The raw file itself is only read.
    """
    raw = load_dataset(DEFAULT_DATASET_PATH)
    raw["body"] = raw["Message"].map(lambda m: clean_whitespace(m).lower())
    train_bodies = set(raw.loc[raw["Message ID"].isin(train_df["Message ID"]) & (raw["body"] != ""), "body"])
    test_bodies = set(raw.loc[raw["Message ID"].isin(test_df["Message ID"]) & (raw["body"] != ""), "body"])
    shared_text = set(train_df["text"]) & set(test_df["text"])
    return {
        "train_distinct_bodies": len(train_bodies),
        "test_distinct_bodies": len(test_bodies),
        "shared_bodies_across_splits": len(train_bodies & test_bodies),
        "shared_text_across_splits": len(shared_text),
    }


def search_algorithm(name, X_train, y_train, cv):
    """Grid-search one algorithm with cross-validation on the training set only."""
    search = GridSearchCV(
        estimator=make_pipeline(name),
        param_grid=build_param_grid(name),
        scoring=SCORING,
        refit=SELECTION_METRIC,
        cv=cv,
        n_jobs=N_JOBS,
    )
    start = time.perf_counter()
    search.fit(X_train, y_train)
    search.search_seconds = time.perf_counter() - start
    return search


def cv_results_frame(name, search):
    """Return every candidate's cross-validation scores as one readable table."""
    frame = pd.DataFrame(search.cv_results_)
    keep = ["params", "mean_test_macro_f1", "std_test_macro_f1", "mean_test_accuracy",
            "mean_test_precision_spam", "mean_test_recall_spam", "mean_test_f1_spam",
            "mean_fit_time"]
    frame = frame[keep].copy()
    frame["params"] = frame["params"].astype(str)
    frame.insert(0, "algorithm", name)
    return frame.sort_values("mean_test_macro_f1", ascending=False)


def compute_resources(searches, run_start):
    """Record the machine and run costs, measured during this run. Nothing is estimated.

    Peak memory is read from the main process only. The joblib worker processes
    used for the search are not included, and the report says so.
    """
    page_size = os.sysconf("SC_PAGE_SIZE")
    phys_pages = os.sysconf("SC_PHYS_PAGES")
    return {
        "cpu_cores_visible": os.cpu_count(),
        "n_jobs_used": N_JOBS,
        "ram_total_gb": round(page_size * phys_pages / 1e9, 2),
        "python": platform.python_version(),
        "total_wall_time_s": round(time.perf_counter() - run_start, 1),
        "peak_memory_main_process_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "note_memory": "peak memory covers the main process only; joblib workers are not included",
        "per_algorithm": {
            name: {
                "candidates": len(search.cv_results_["params"]),
                "cv_fits": len(search.cv_results_["params"]) * CV_FOLDS,
                "search_time_s": round(search.search_seconds, 1),
                "refit_time_s": round(search.refit_time_, 3),
                "mean_fit_time_per_candidate_fold_s": round(
                    float(search.cv_results_["mean_fit_time"].mean()), 3),
            }
            for name, search in searches.items()
        },
    }


def compare_with_previous(searches, comparison_rows):
    """Compare this search with search version 1, saved in models/previous_search/.

    Returns one row per algorithm, or None if no earlier run is saved. The earlier
    test-set numbers are shown for reference only. They are not used for any decision.
    """
    if not PREVIOUS_CV_PATH.exists() or not PREVIOUS_EVAL_PATH.exists():
        return None
    previous_cv = pd.read_csv(PREVIOUS_CV_PATH)
    previous_eval = json.loads(PREVIOUS_EVAL_PATH.read_text(encoding="utf-8"))
    test_by_name = {row["algorithm"]: row for row in comparison_rows}

    rows = []
    for name, search in searches.items():
        block = previous_cv[previous_cv["algorithm"] == name]
        best_prev = block.loc[block["mean_test_macro_f1"].idxmax()]
        new_idx = search.best_index_
        new_mean = float(search.cv_results_["mean_test_macro_f1"][new_idx])
        new_std = float(search.cv_results_["std_test_macro_f1"][new_idx])
        prev_mean = float(best_prev["mean_test_macro_f1"])
        rows.append({
            "algorithm": name,
            "previous_best_params": best_prev["params"],
            "previous_cv_macro_f1_mean": round(prev_mean, 4),
            "previous_cv_macro_f1_std": round(float(best_prev["std_test_macro_f1"]), 4),
            "new_best_params": str({k: str(v) for k, v in search.best_params_.items()}),
            "new_cv_macro_f1_mean": round(new_mean, 4),
            "new_cv_macro_f1_std": round(new_std, 4),
            "change_in_cv_macro_f1": round(new_mean - prev_mean, 4),
            "candidates_previous": len(block),
            "candidates_new": len(search.cv_results_["params"]),
            "previous_test_f1_macro_reference_only": previous_eval["algorithms"][name]["test"]["f1_macro"],
            "new_test_f1_macro_reference_only": test_by_name[name]["f1_macro"],
        })
    return pd.DataFrame(rows)


def run_training():
    """Run the whole Phase 3 pipeline and save every output. Returns a summary dict."""
    run_start = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Task 1: data understanding ----
    train_df, X_train, y_train = load_split(TRAIN_PATH)
    test_df, X_test, y_test = load_split(TEST_PATH)
    data_info = {
        "train": describe_split(train_df, "train"),
        "test": describe_split(test_df, "test"),
    }
    overlap = check_split_overlap(train_df, test_df)
    print("Data understanding:")
    print(f"  train rows {len(train_df)}, test rows {len(test_df)}")
    print(f"  train label counts {data_info['train']['label_counts']}")
    print(f"  test label counts  {data_info['test']['label_counts']}")
    print(f"  shared bodies across splits: {overlap['shared_bodies_across_splits']}")
    if overlap["shared_bodies_across_splits"] or overlap["shared_text_across_splits"]:
        raise RuntimeError("Duplicate bodies or texts found across splits. Stop and fix Phase 2.")

    # ---- Task 2 and 3: search on the training set only ----
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    searches = {}
    print("\nCross-validation search (training set only):")
    for name in ALGORITHMS:
        searches[name] = search_algorithm(name, X_train, y_train, cv)
        best = searches[name].best_index_
        print(f"  {name}: best CV macro-F1 "
              f"{searches[name].cv_results_['mean_test_macro_f1'][best]:.4f}, "
              f"search time {searches[name].search_seconds:.1f}s")

    # ---- Task 5: selection, based on cross-validation only ----
    selected_name = max(searches, key=lambda n: searches[n].best_score_)
    selected = searches[selected_name]
    print(f"\nSelected (highest CV macro-F1): {selected_name}")

    # ---- Task 4: test-set evaluation of every algorithm's best setting ----
    comparison_rows = []
    per_algorithm = {}
    for name, search in searches.items():
        best_pipeline = search.best_estimator_
        predictions, predict_seconds = ev.time_predictions(best_pipeline, X_test)
        test_metrics = ev.compute_metrics(y_test, predictions)
        cv_scores = ev.cv_summary(search, ["macro_f1", "accuracy", "precision_spam",
                                           "recall_spam", "f1_spam"])
        row = {
            "algorithm": name,
            "best_params": {k: str(v) for k, v in search.best_params_.items()},
            "cv_macro_f1_mean": round(cv_scores["macro_f1"]["mean"], 4),
            "cv_macro_f1_std": round(cv_scores["macro_f1"]["std"], 4),
            "accuracy": round(test_metrics["accuracy"], 4),
            "precision_spam": round(test_metrics["precision_spam"], 4),
            "recall_spam": round(test_metrics["recall_spam"], 4),
            "f1_spam": round(test_metrics["f1_spam"], 4),
            "f1_macro": round(test_metrics["f1_macro"], 4),
            "training_time_s": round(search.refit_time_, 3),
            "prediction_time_s": round(predict_seconds, 4),
            "prediction_time_ms_per_email": round(1000 * predict_seconds / len(X_test), 4),
        }
        comparison_rows.append(row)
        per_algorithm[name] = {
            "best_params": {k: str(v) for k, v in search.best_params_.items()},
            "cv": cv_scores,
            "test": test_metrics,
            "per_class_test": ev.per_class_metrics(y_test, predictions),
            "training_time_s": search.refit_time_,
            "prediction_time_s": predict_seconds,
            "search_time_s": search.search_seconds,
        }

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(COMPARISON_PATH, index=False, encoding="utf-8")
    pd.concat([cv_results_frame(n, s) for n, s in searches.items()]).to_csv(
        CV_RESULTS_PATH, index=False, encoding="utf-8")

    previous_comparison = compare_with_previous(searches, comparison_rows)
    if previous_comparison is not None:
        previous_comparison.to_csv(SEARCH_COMPARISON_PATH, index=False, encoding="utf-8")

    compute = compute_resources(searches, run_start)

    # ---- Task 6: save the selected model, vectorizer and configuration ----
    best_pipeline = selected.best_estimator_
    vectorizer = best_pipeline.named_steps["tfidf"]
    model = best_pipeline.named_steps["clf"]
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    config = {
        "selected_algorithm": selected_name,
        "selected_params": {k: str(v) for k, v in selected.best_params_.items()},
        "selection_rule": f"highest mean cross-validated {SELECTION_METRIC} on the training set; "
                          "test set not used",
        "selection_metric": SELECTION_METRIC,
        "candidates": {
            name: {
                "grid": {k: [str(v) for v in vals] for k, vals in build_param_grid(name).items()},
            }
            for name in ALGORITHMS
        },
        "fixed_tfidf_settings": {"min_df": TFIDF_MIN_DF, "sublinear_tf": TFIDF_SUBLINEAR,
                                 "lowercase": True},
        "searched_tfidf_settings": {k: [str(v) for v in vals] for k, vals in TFIDF_GRID.items()},
        "cv": {"folds": CV_FOLDS, "shuffle": True, "stratified": True, "random_state": RANDOM_STATE},
        "positive_label": POSITIVE_LABEL,
        "labels": LABELS,
        "random_state": RANDOM_STATE,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
        "model_file": str(MODEL_PATH),
        "vectorizer_file": str(VECTORIZER_PATH),
        "data": data_info,
        "search_version": SEARCH_VERSION,
        "previously_evaluated_test_set": PREVIOUS_TEST_NOTE,
        "previous_search_dir": str(PREVIOUS_DIR),
        "compute": compute,
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # ---- Task 7: charts ----
    viz.plot_model_comparison(comparison_rows, FIG_DIR / "model_comparison.png")
    selected_cm = per_algorithm[selected_name]["test"]["confusion_matrix"]
    viz.plot_confusion_matrix(selected_cm["matrix"], FIG_DIR / "confusion_matrix_selected.png",
                              f"Confusion matrix: {selected_name} (test set)")
    viz.plot_classification_performance(per_algorithm[selected_name]["per_class_test"],
                                        FIG_DIR / "classification_performance_selected.png",
                                        f"Per-class performance: {selected_name} (test set)")

    results = {
        "selected_algorithm": selected_name,
        "search_version": SEARCH_VERSION,
        "previously_evaluated_test_set": PREVIOUS_TEST_NOTE,
        "compute": compute,
        "overlap_check": overlap,
        "algorithms": per_algorithm,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return {
        "selected": selected_name,
        "comparison": comparison,
        "files": [str(p) for p in [MODEL_PATH, VECTORIZER_PATH, CONFIG_PATH, RESULTS_PATH,
                                   COMPARISON_PATH, CV_RESULTS_PATH]],
    }


def main():
    summary = run_training()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print("\nComparison table (test set, after selection):")
    print(summary["comparison"].drop(columns=["best_params"]).to_string(index=False))
    print(f"\nSelected model: {summary['selected']}")
    print("Saved files:")
    for path in summary["files"]:
        print(f"  {path}")


if __name__ == "__main__":
    main()
