"""Подбор гиперпараметров Ridge и CatBoost внутри обучающей части."""

import argparse
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import tempfile

from sklearn.metrics import root_mean_squared_error

import build_madrid_h3_stage2 as s2
import build_madrid_h3_stage3 as s3
import build_madrid_h3_stage4 as s4
from project_paths import METRICS_DIR, PROCESSED_DIR, REFERENCE_DIR


OUTPUT_FILENAME = "madrid_chronological_hyperparameter_search_2024Q2.json"
VALIDATION_WEEKS = 3
INNER_RANDOM_SEED = 43
VALIDATION_DISTRICTS = ("02", "07", "13")
BASELINE_CATBOOST = {
    name: s4.CATBOOST_PARAMS[name]
    for name in ("iterations", "depth", "learning_rate", "l2_leaf_reg")
}
CANDIDATES = {
    "ridge": [
        {"alpha": alpha} for alpha in (s3.RIDGE_ALPHA, 0.01, 0.1, 10.0, 100.0, 1000.0)
    ],
    "catboost": [
        BASELINE_CATBOOST,
        {**BASELINE_CATBOOST, "iterations": 360},
        {**BASELINE_CATBOOST, "iterations": 360, "learning_rate": 0.06},
        {**BASELINE_CATBOOST, "depth": 4},
        {**BASELINE_CATBOOST, "depth": 8},
        {**BASELINE_CATBOOST, "l2_leaf_reg": 10.0},
    ],
}


def fit_predict(model_name, parameters, x_train, y_train, x_eval):
    if model_name == "ridge":
        model = s3.ridge_pipeline(**parameters)
        return model.fit(x_train, y_train).predict(x_eval)
    _, prediction = s4.train_catboost(x_train, y_train, x_eval, s3.FEATURES, parameters)
    return prediction


def chronological_folds(state):
    test_start = datetime.fromisoformat(s3.CHRONOLOGICAL_CUTOFF)
    for weeks_before_test in range(VALIDATION_WEEKS, 0, -1):
        start = (test_start - timedelta(weeks=weeks_before_test)).isoformat()
        end = (test_start - timedelta(weeks=weeks_before_test - 1)).isoformat()
        yield (
            {"validation_start": start, "validation_end_exclusive": end},
            s3.model_rows(state, "train", end_hour=start),
            s3.model_rows(state, "train", start_hour=start, end_hour=end),
        )


def inner_folds(split):
    districts = s4.load_districts(REFERENCE_DIR / s4.DISTRICTS_FILENAME)
    fold_districts = VALIDATION_DISTRICTS if split == s3.COLD_START else (None,)
    for code in fold_districts:
        state = s2.load_hourly_grid(PROCESSED_DIR / s2.INPUT_FILENAME)
        outer_test, outer_buffer = (
            s3.carabanchel_cells(state, REFERENCE_DIR / s3.BOUNDARY_FILENAME)
            if code is not None else ([], [])
        )
        s3.assign_split(state, split, outer_test, outer_buffer)
        evaluation = state.evaluation_rows
        outer_train_rows = int(evaluation["role"].eq("train").sum())
        if code is None:
            train_ids = evaluation.loc[
                evaluation["role"].eq("train"), "row_id"
            ].to_numpy()
            selected = s3.hashed_selection(
                train_ids, INNER_RANDOM_SEED,
                math.ceil(outer_train_rows * s3.TEST_FRACTION),
            )
            evaluation.loc[
                evaluation["role"].eq("train") & evaluation["row_id"].isin(selected),
                "role",
            ] = "validation"
            fold = {"random_seed": INNER_RANDOM_SEED, "validation_fraction": s3.TEST_FRACTION}
        else:
            name, polygon = districts[code]
            validation, buffer = s3.district_cells(state, polygon)
            training = evaluation["role"].eq("train")
            evaluation.loc[
                training & evaluation["h3_cell"].isin(set(validation)), "role"
            ] = "validation"
            evaluation.loc[
                training & evaluation["h3_cell"].isin(set(buffer)), "role"
            ] = "inner_buffer"
            cells = {}
            for role in ("validation", "inner_buffer"):
                values = sorted(evaluation.loc[evaluation["role"].eq(role), "h3_cell"].unique())
                if values:
                    cells[role] = values
            fold = {"district_code": code, "district": name, "cells": cells}
        s3.mask_held_out_history(state)
        s2.build_features(state)
        yield fold, s3.model_rows(state, "train"), s3.model_rows(state, "validation")


def search(fold_data):
    trials = {
        model: [{"parameters": parameters, "fold_rmse_veh_h": []} for parameters in candidates]
        for model, candidates in CANDIDATES.items()
    }
    folds = []
    for details, (x_train, y_train), (x_valid, y_valid) in fold_data:
        folds.append({**details, "train_rows": len(y_train), "validation_rows": len(y_valid)})
        for model, model_trials in trials.items():
            for trial in model_trials:
                prediction = fit_predict(model, trial["parameters"], x_train, y_train, x_valid)
                rmse = float(root_mean_squared_error(y_valid, prediction))
                trial["fold_rmse_veh_h"].append(rmse)
                print(f"Fold {len(folds)} / {model} / {trial['parameters']} / RMSE {rmse:.4f}", flush=True)

    for model_trials in trials.values():
        for trial in model_trials:
            trial["mean_validation_rmse_veh_h"] = sum(trial["fold_rmse_veh_h"]) / len(folds)
    return folds, trials


def evaluate_on_test(state, trials):
    x_train, y_train = s3.model_rows(state, "train")
    x_test, y_test = s3.model_rows(state, "test")
    results = {}
    for model, model_trials in trials.items():
        baseline = model_trials[0]
        selected = min(model_trials, key=lambda trial: trial["mean_validation_rmse_veh_h"])
        baseline_prediction = fit_predict(model, baseline["parameters"], x_train, y_train, x_test)
        selected_prediction = (
            baseline_prediction if selected is baseline else
            fit_predict(model, selected["parameters"], x_train, y_train, x_test)
        )
        results[model] = {
            "candidates": model_trials,
            "baseline": {
                **baseline,
                "test_metrics": s4.metrics(
                    "chronological", model, "full", len(y_train), y_test,
                    baseline_prediction, s3.FEATURES,
                ),
            },
            "selected": {
                **selected,
                "test_metrics": s4.metrics(
                    "chronological", model, "full", len(y_train), y_test,
                    selected_prediction, s3.FEATURES,
                ),
            },
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tuning_splits = tuple(split for split in s3.SPLITS if split != s3.TRANSFER_WITH_HISTORY)
    parser.add_argument("--split", choices=tuning_splits, default="chronological")
    split = parser.parse_args().split
    if split != "chronological":
        folds, trials = search(inner_folds(split))
        report = {
            "split": split,
            "selection_metric": "mean_validation_rmse_veh_h",
            "validation_folds": folds,
            "models": {
                model: {
                    "candidates": candidates,
                    "selected": min(candidates, key=lambda row: row["mean_validation_rmse_veh_h"]),
                }
                for model, candidates in trials.items()
            },
        }
        write_report(f"madrid_{split}_hyperparameter_search_2024Q2.json", report)
        return
    state = s2.load_hourly_grid(PROCESSED_DIR / s2.INPUT_FILENAME)
    s3.assign_split(state, "chronological", [], [])
    s2.build_features(state)
    folds, trials = search(chronological_folds(state))
    report = {
        "test_start": s3.CHRONOLOGICAL_CUTOFF,
        "selection_metric": "mean_validation_rmse_veh_h",
        "validation_folds": folds,
        "models": evaluate_on_test(state, trials),
    }
    write_report(OUTPUT_FILENAME, report)


def write_report(filename, report):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    output = METRICS_DIR / filename
    with tempfile.TemporaryDirectory(dir=METRICS_DIR, prefix="madrid-tuning-") as scratch:
        report_path = Path(scratch) / output.name
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        report_path.replace(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
