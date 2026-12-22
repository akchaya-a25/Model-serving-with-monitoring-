"""Tests for the expanded hyperparameter search (search version 2).

Grid tests use the code directly. Artifact tests read the saved files from
the expanded run and are skipped until `python -m src.train` has produced them.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from src import model as m
from src import predict as pr
from src import train as t

MODELS = Path("models")
CONFIG_PATH = MODELS / "model_config.json"
RESULTS_PATH = MODELS / "evaluation_results.json"
COMPARISON_PATH = MODELS / "search_comparison.csv"
CV_PATH = MODELS / "cv_results.csv"
PREVIOUS_CV = MODELS / "previous_search" / "cv_results.csv"
PREVIOUS_EVAL = MODELS / "previous_search" / "evaluation_results.json"

ARTIFACTS_READY = (
    CONFIG_PATH.exists() and RESULTS_PATH.exists() and COMPARISON_PATH.exists()
    and PREVIOUS_CV.exists() and PREVIOUS_EVAL.exists()
)
SKIP = pytest.mark.skipif(not ARTIFACTS_READY, reason="Run python -m src.train first")


# ---------- the expanded search space ----------

def test_c_grid_extends_to_100_for_both_linear_models():
    assert 100.0 in m.ALGORITHMS["Logistic Regression"]["grid"]["C"]
    assert 100.0 in m.ALGORITHMS["Linear SVM"]["grid"]["C"]


def test_max_features_grid_includes_100000():
    assert 100000 in m.TFIDF_GRID["max_features"]


def test_previous_values_are_still_in_the_grid():
    # The expansion adds values; it does not remove the ones already searched.
    assert {20000, 50000} <= set(m.TFIDF_GRID["max_features"])
    assert {0.1, 1.0, 10.0} <= set(m.ALGORITHMS["Linear SVM"]["grid"]["C"])


def test_search_version_is_two():
    assert m.SEARCH_VERSION == 2


def test_grid_size_matches_documented_candidates():
    # 2 n-gram ranges x 3 feature limits x 4 C values = 24 linear-model candidates.
    grid = m.build_param_grid("Linear SVM")
    total = 1
    for values in grid.values():
        total *= len(values)
    assert total == 2 * 3 * 4


# ---------- comparison with the previous search ----------

def test_compare_returns_none_when_no_previous_run(monkeypatch, tmp_path):
    monkeypatch.setattr(t, "PREVIOUS_CV_PATH", tmp_path / "missing.csv")
    monkeypatch.setattr(t, "PREVIOUS_EVAL_PATH", tmp_path / "missing.json")
    assert t.compare_with_previous({}, []) is None


@SKIP
def test_comparison_table_has_one_row_per_algorithm():
    comparison = pd.read_csv(COMPARISON_PATH)
    assert len(comparison) == len(m.ALGORITHMS)
    assert set(comparison["algorithm"]) == set(m.ALGORITHMS)


@SKIP
def test_comparison_change_column_matches_the_two_scores():
    comparison = pd.read_csv(COMPARISON_PATH)
    diff = comparison["new_cv_macro_f1_mean"] - comparison["previous_cv_macro_f1_mean"]
    assert (diff.round(4) - comparison["change_in_cv_macro_f1"]).abs().max() <= 1e-4


@SKIP
def test_previous_scores_match_the_backed_up_run():
    """The version 1 numbers in the comparison must match the backup file exactly."""
    comparison = pd.read_csv(COMPARISON_PATH)
    previous = pd.read_csv(PREVIOUS_CV)
    for _, row in comparison.iterrows():
        block = previous[previous["algorithm"] == row["algorithm"]]
        best = block["mean_test_macro_f1"].max()
        assert round(best, 4) == pytest.approx(row["previous_cv_macro_f1_mean"], abs=1e-9)


@SKIP
def test_new_search_has_more_candidates_than_previous():
    comparison = pd.read_csv(COMPARISON_PATH)
    assert (comparison["candidates_new"] > comparison["candidates_previous"]).all()


# ---------- selection and configuration ----------

@SKIP
def test_selection_uses_only_cross_validation_scores():
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    cv = {n: d["cv"]["macro_f1"]["mean"] for n, d in results["algorithms"].items()}
    assert results["selected_algorithm"] == max(cv, key=cv.get)


@SKIP
def test_config_and_results_agree_on_selected_settings():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    name = config["selected_algorithm"]
    assert config["selected_params"] == results["algorithms"][name]["best_params"]


@SKIP
def test_config_records_search_version_and_previous_test_use():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert config["search_version"] == 2
    note = config["previously_evaluated_test_set"]
    assert "evaluated during the initial comparison" in note
    assert "not an unbiased estimate" in note


@SKIP
def test_config_records_compute_costs():
    compute = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["compute"]
    assert compute["cpu_cores_visible"] >= 1
    assert compute["ram_total_gb"] > 0
    assert compute["total_wall_time_s"] > 0
    assert compute["peak_memory_main_process_mb"] > 0
    for name in m.ALGORITHMS:
        info = compute["per_algorithm"][name]
        assert info["cv_fits"] == info["candidates"] * 5
        assert info["search_time_s"] > 0


@SKIP
def test_saved_vectorizer_respects_its_feature_limit():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    _, vectorizer = pr.load_artifacts()
    limit = int(config["selected_params"]["tfidf__max_features"])
    assert len(vectorizer.vocabulary_) <= limit


@SKIP
def test_saved_vectorizer_settings_match_config():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    _, vectorizer = pr.load_artifacts()
    ngram = tuple(int(x) for x in config["selected_params"]["tfidf__ngram_range"].strip("()").split(","))
    assert tuple(vectorizer.ngram_range) == ngram
    assert vectorizer.min_df == config["fixed_tfidf_settings"]["min_df"]
    assert vectorizer.sublinear_tf == config["fixed_tfidf_settings"]["sublinear_tf"]


@SKIP
def test_previous_search_backup_is_intact():
    """The backed-up version 1 config must still record its own settings."""
    old = json.loads((MODELS / "previous_search" / "model_config.json").read_text(encoding="utf-8"))
    assert old["selected_params"]["clf__C"] == "10.0"
    assert old["selected_params"]["tfidf__max_features"] == "50000"
