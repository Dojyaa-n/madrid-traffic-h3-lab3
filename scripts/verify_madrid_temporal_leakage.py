"""Проверка отсутствия временной утечки в признаках Мадрида.

Запуск: py scripts/verify_madrid_temporal_leakage.py. Использует stage-1 сетку
madrid_h3_8_hourly_2024Q2.csv и функции build_madrid_h3_stage2.
Цели и история с момента CUTOFF_LOCAL и далее заменяются детерминированной
функцией, после чего признаки строятся заново. Все признаки на строках до
CUTOFF_LOCAL включительно должны совпасть с исходным прогоном; после cutoff
признаки должны измениться, что подтверждает чувствительность теста.
Результат сохраняется в madrid_temporal_leakage_test_2024Q2.json.
"""

import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

import build_madrid_h3_stage2 as stage2

from project_paths import METRICS_DIR, PROCESSED_DIR


OUTPUT_FILENAME = "madrid_temporal_leakage_test_2024Q2.json"
CUTOFF_LOCAL = "2024-06-13T00:00:00+02:00"
KEY_COLUMNS = ("h3_cell", "hour_utc", "hour_start_madrid")


def snapshot_features(state, expected_rows):
    snapshot = state.features.merge(
        state.hourly[["h3_cell", "hour_start_madrid", "hour_utc"]],
        on=["h3_cell", "hour_start_madrid"],
        how="left",
        validate="many_to_one",
    )
    rows = len(snapshot)
    matched_rows = int(snapshot["hour_utc"].notna().sum())
    keys = int(len(snapshot.drop_duplicates(subset=["h3_cell", "hour_utc"])))
    if (rows, matched_rows, keys) != (expected_rows, expected_rows, expected_rows):
        raise ValueError("features: expected one feature row per grid cell and hour.")
    return snapshot


def count_differences(before, after, columns, cutoff):
    merged = before.merge(
        after, on=list(KEY_COLUMNS), how="outer",
        suffixes=("_before", "_after"), indicator=True,
    )
    missing_keys = int(merged["_merge"].ne("both").sum())
    if missing_keys:
        raise ValueError("The grid keys changed after the temporal perturbation.")
    mismatch = np.zeros(len(merged), dtype=bool)
    for column in columns:
        left = merged[f"{column}_before"]
        right = merged[f"{column}_after"]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            left_values = left.to_numpy(dtype=float)
            right_values = right.to_numpy(dtype=float)
            unequal = ~(
                (left_values == right_values)
                | (np.isnan(left_values) & np.isnan(right_values))
            )
        else:
            unequal = ~(left.eq(right) | (left.isna() & right.isna())).to_numpy()
        mismatch |= unequal
    before_mask = merged["hour_utc"].le(cutoff).to_numpy()
    after_mask = merged["hour_utc"].gt(cutoff).to_numpy()
    return int((mismatch & before_mask).sum()), int((mismatch & after_mask).sum())


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    state = stage2.load_hourly_grid(PROCESSED_DIR / stage2.INPUT_FILENAME)
    rows = len(state.hourly)
    cells = int(state.hourly["h3_cell"].nunique())
    hours = int(state.hourly["hour_utc"].nunique())
    stage2.build_features(state)
    before = snapshot_features(state, rows)
    excluded = {"h3_cell", "hour_start_madrid", "hour_utc", stage2.TARGET}
    columns = [column for column in before.columns if column not in excluded]
    cutoff = pd.Timestamp(CUTOFF_LOCAL)
    before_rows = int(before["hour_utc"].le(cutoff).sum())
    after_rows = int(before["hour_utc"].gt(cutoff).sum())
    if not before_rows or not after_rows:
        raise ValueError("Cutoff must split the feature grid into nonempty parts.")

    future_mask = state.hourly["hour_utc"].ge(cutoff)
    for column in (stage2.TARGET, stage2.HISTORY):
        state.hourly.loc[future_mask, column] = (
            100000.0 - state.hourly.loc[future_mask, column].fillna(0.0)
        )
    stage2.build_features(state)
    after = snapshot_features(state, rows)

    mismatches_before, mismatches_after = count_differences(before, after, columns, cutoff)
    result = {
        "check": "temporal_leakage_perturbation",
        "input_grid": stage2.INPUT_FILENAME,
        "cutoff_local": CUTOFF_LOCAL,
        "perturbation": (
            "traffic_intensity_veh_h and history_intensity_veh_h from cutoff "
            "onward replaced by 100000 - coalesce(value, 0)"
        ),
        "grid_rows": int(rows),
        "grid_cells": int(cells),
        "grid_hours": int(hours),
        "compared_feature_columns": columns,
        "compared_feature_count": len(columns),
        "rows_at_or_before_cutoff": int(before_rows),
        "mismatched_rows_at_or_before_cutoff": mismatches_before,
        "rows_after_cutoff": int(after_rows),
        "mismatched_rows_after_cutoff": mismatches_after,
        "features_at_or_before_cutoff_identical": mismatches_before == 0,
        "perturbation_changed_future_features": mismatches_after > 0,
    }
    result["passed"] = (
        result["features_at_or_before_cutoff_identical"]
        and result["perturbation_changed_future_features"]
    )
    if not result["passed"]:
        raise ValueError("Temporal leakage test failed; inspect feature differences.")

    with tempfile.TemporaryDirectory(dir=METRICS_DIR, prefix="madrid-leakage-out-") as out_dir:
        target = Path(out_dir) / OUTPUT_FILENAME
        target.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        target.replace(METRICS_DIR / OUTPUT_FILENAME)
    print(f"Temporal leakage test passed: {before_rows:,} rows x {len(columns)} columns identical")
    print(METRICS_DIR / OUTPUT_FILENAME)


if __name__ == "__main__":
    main()
