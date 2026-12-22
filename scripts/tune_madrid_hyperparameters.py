"""Подбор гиперпараметров Ridge, GWR и CatBoost внутри обучающей части."""

import argparse
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import tempfile

import duckdb
from sklearn.metrics import root_mean_squared_error

import build_madrid_h3_stage2 as s2
import build_madrid_h3_stage3 as s3
import build_madrid_h3_stage4 as s4
from gwr_model import BANDWIDTH_CANDIDATES_KM, fit_gwr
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
    "gwr": [{"bandwidth_km": bandwidth} for bandwidth in BANDWIDTH_CANDIDATES_KM],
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
    if model_name == "gwr":
        feature_indices = tuple(range(len(s3.FEATURES)))
        model = fit_gwr(x_train, y_train, feature_indices, **parameters)
        return model.predict(x_eval)
    _, prediction = s4.train_catboost(x_train, y_train, x_eval, s3.FEATURES, parameters)
    return prediction


def chronological_folds(db):
    test_start = datetime.fromisoformat(s3.CHRONOLOGICAL_CUTOFF)
    for weeks_before_test in range(VALIDATION_WEEKS, 0, -1):
        start = (test_start - timedelta(weeks=weeks_before_test)).isoformat()
        end = (test_start - timedelta(weeks=weeks_before_test - 1)).isoformat()
        yield (
            {"validation_start": start, "validation_end_exclusive": end},
            s3.model_rows(db, "train", end_hour=start),
            s3.model_rows(db, "train", start_hour=start, end_hour=end),
        )


def inner_folds(scratch, split):
    districts = s4.load_districts(REFERENCE_DIR / s4.DISTRICTS_FILENAME)
    fold_districts = VALIDATION_DISTRICTS if split == "spatial_carabanchel" else (None,)
    for code in fold_districts:
        with duckdb.connect(config={
            "threads": s4.THREADS, "memory_limit": "2GB", "temp_directory": scratch,
        }) as db:
            s2.load_hourly_grid(db, PROCESSED_DIR / s2.INPUT_FILENAME)
            outer_test, outer_buffer = (
                s3.carabanchel_cells(db, REFERENCE_DIR / s3.BOUNDARY_FILENAME)
                if code is not None else ([], [])
            )
            s3.assign_split(db, split, outer_test, outer_buffer)
            outer_train_rows = db.execute(
                "SELECT count(*) FROM evaluation_rows WHERE role = 'train'"
            ).fetchone()[0]
            if code is None:
                db.execute("""
                    UPDATE evaluation_rows SET role = 'validation'
                    WHERE row_id IN (
                        SELECT row_id FROM evaluation_rows WHERE role = 'train'
                        ORDER BY hash(row_id, ?::BIGINT), row_id LIMIT ?
                    )
                """, [INNER_RANDOM_SEED, math.ceil(outer_train_rows * s3.TEST_FRACTION)])
                fold = {"random_seed": INNER_RANDOM_SEED, "validation_fraction": s3.TEST_FRACTION}
            else:
                name, polygon = districts[code]
                validation, buffer = s3.district_cells(db, polygon)
                db.execute("""
                    UPDATE evaluation_rows SET role = 'validation'
                    WHERE role = 'train' AND h3_cell IN (SELECT unnest(?::VARCHAR[]))
                """, [validation])
                db.execute("""
                    UPDATE evaluation_rows SET role = 'inner_buffer'
                    WHERE role = 'train' AND h3_cell IN (SELECT unnest(?::VARCHAR[]))
                """, [buffer])
                cells = db.execute("""
                    SELECT role, list(DISTINCT h3_cell ORDER BY h3_cell)
                    FROM evaluation_rows WHERE role IN ('validation', 'inner_buffer')
                    GROUP BY role
                """).fetchall()
                fold = {"district_code": code, "district": name, "cells": dict(cells)}
            s3.mask_held_out_history(db)
            s2.build_features(db)
            yield fold, s3.model_rows(db, "train"), s3.model_rows(db, "validation")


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


def evaluate_on_test(db, trials):
    x_train, y_train = s3.model_rows(db, "train")
    x_test, y_test = s3.model_rows(db, "test")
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
    with tempfile.TemporaryDirectory(prefix="madrid-tuning-") as scratch:
        if split != "chronological":
            folds, trials = search(inner_folds(scratch, split))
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
        with duckdb.connect(config={
            "threads": s4.THREADS, "memory_limit": "2GB", "temp_directory": scratch,
        }) as db:
            s2.load_hourly_grid(db, PROCESSED_DIR / s2.INPUT_FILENAME)
            s3.assign_split(db, "chronological", [], [])
            s2.build_features(db)
            folds, trials = search(chronological_folds(db))
            report = {
                "test_start": s3.CHRONOLOGICAL_CUTOFF,
                "selection_metric": "mean_validation_rmse_veh_h",
                "validation_folds": folds,
                "models": evaluate_on_test(db, trials),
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
