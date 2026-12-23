"""Описательные статистики автокорреляции и baseline-прогноз для отчёта.

Запуск: py scripts/build_madrid_baseline_stats.py. Читает
madrid_h3_8_hourly_features_2024Q2.csv и madrid_h3_8_hourly_2024Q2.csv,
сохраняет JSON с временной и пространственной корреляцией цели и метриками
наивных прогнозов по предыдущему часу и тому же часу предыдущей недели.
"""

import json
import math
from pathlib import Path
import tempfile

import h3
import numpy as np
import pandas as pd

from project_paths import METRICS_DIR, PROCESSED_DIR


FEATURES_FILENAME = "madrid_h3_8_hourly_features_2024Q2.csv"
GRID_FILENAME = "madrid_h3_8_hourly_2024Q2.csv"
OUTPUT_FILENAME = "madrid_baseline_autocorrelation_stats_2024Q2.json"
CUTOFF = "2024-06-13T00:00:00+02:00"
TARGET = "traffic_intensity_veh_h"


def temporal_stats():
    frame = pd.read_csv(
        PROCESSED_DIR / FEATURES_FILENAME,
        usecols=[
            "h3_cell", "hour_start_madrid", TARGET,
            "intensity_lag_1h", "intensity_lag_24h", "intensity_lag_168h",
        ],
        dtype={"h3_cell": "string", "hour_start_madrid": "string"},
    )
    hours = pd.to_datetime(frame["hour_start_madrid"], utc=True)
    y = pd.to_numeric(frame[TARGET], errors="coerce")
    lag1 = pd.to_numeric(frame["intensity_lag_1h"], errors="coerce")
    lag24 = pd.to_numeric(frame["intensity_lag_24h"], errors="coerce")
    lag168 = pd.to_numeric(frame["intensity_lag_168h"], errors="coerce")
    cutoff = pd.Timestamp(CUTOFF)
    measured_test = hours.ge(cutoff) & y.notna()
    y_test = y.loc[measured_test]
    rows = len(y_test)
    target_mean = float(y_test.mean())
    target_std = float(y_test.std(ddof=1))
    lag1_test = lag1.loc[measured_test]
    lag24_test = lag24.loc[measured_test]
    lag168_test = lag168.loc[measured_test]
    row = (
        rows,
        target_mean,
        target_std,
        float(y_test.corr(lag1_test)),
        int(lag1_test.notna().sum()),
        float(y_test.corr(lag24_test)),
        float(y_test.corr(lag168_test)),
    )
    train_mean = float(y.loc[hours.lt(cutoff)].mean())
    baselines = {}
    for name, predictor, definition in (
        ("persistence_lag_1h", "lag1",
         "previous hour, or the training target mean if the lag is missing"),
        ("seasonal_naive_lag_168h", "lag168",
         "same hour last week; fallback to yesterday, previous hour, then training target mean"),
    ):
        if predictor == "lag1":
            prediction = lag1_test.fillna(train_mean)
        else:
            prediction = (
                lag168_test.fillna(lag24_test).fillna(lag1_test).fillna(train_mean)
            )
        error = prediction - y_test
        n_rows = int(error.notna().sum())
        rmse = float(math.sqrt((error**2).mean()))
        mae = float(error.abs().mean())
        r2 = float(1.0 - (error**2).mean() / y_test.var(ddof=0))
        if not n_rows or n_rows != row[0]:
            raise ValueError(f"{name}: expected a prediction for every measured test row.")
        baselines[name] = {
            "rows": n_rows, "rmse_veh_h": rmse, "mae_veh_h": mae,
            "r2": r2, "definition": definition,
        }
    return {
        "scope": "chronological test, 2024-06-13..2024-06-30, measured targets",
        "rows": int(row[0]),
        "target_mean_veh_h": float(row[1]),
        "target_std_veh_h": float(row[2]),
        "corr_with_lag_1h": float(row[3]),
        "lag_1h_rows": int(row[4]),
        "corr_with_lag_24h": float(row[5]),
        "corr_with_lag_168h": float(row[6]),
        **baselines,
    }


def spatial_stats():
    grid = pd.read_csv(
        PROCESSED_DIR / GRID_FILENAME,
        usecols=["h3_cell", "hour_start_madrid", TARGET],
        dtype={"h3_cell": "string", "hour_start_madrid": "string"},
    )
    grid[TARGET] = pd.to_numeric(grid[TARGET], errors="coerce")
    cells = sorted(grid["h3_cell"].unique())
    cell_set = set(cells)
    edges = []
    for cell in cells:
        for neighbor in h3.grid_ring(cell, 1):
            if neighbor in cell_set:
                edges.append((cell, neighbor))
    wide = (
        grid.pivot(index="h3_cell", columns="hour_start_madrid", values=TARGET)
        .reindex(index=cells)
        .sort_index(axis=1)
    )
    values = wide.to_numpy(dtype=np.float64)
    present = ~np.isnan(values)
    zero_values = np.where(present, values, 0.0)
    cell_index = {cell: index for index, cell in enumerate(cells)}
    neighbor_of = {cell: [] for cell in cells}
    for cell, neighbor in edges:
        neighbor_of[cell].append(cell_index[neighbor])
    sums = np.zeros_like(values)
    counts = np.zeros_like(values)
    for cell in cells:
        neighbors = neighbor_of[cell]
        if not neighbors:
            continue
        index = cell_index[cell]
        sums[index] = zero_values[neighbors].sum(axis=0)
        counts[index] = present[neighbors].sum(axis=0)
    neighbor_mean = np.full_like(values, np.nan)
    valid_counts = counts > 0
    neighbor_mean[valid_counts] = sums[valid_counts] / counts[valid_counts]
    observed = present & valid_counts
    y_pairs = values[observed]
    neighbor_pairs = neighbor_mean[observed]
    corr = float(pd.Series(y_pairs).corr(pd.Series(neighbor_pairs)))
    return {
        "scope": "Q2 2024 cell-hours with a measured target and at least one measured ring-1 neighbor at the same hour",
        "directed_neighbor_edges": len(edges),
        "rows": int(observed.sum()),
        "corr_with_ring1_neighbor_mean_same_hour": corr,
    }


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "temporal": temporal_stats(),
        "spatial": spatial_stats(),
    }
    with tempfile.TemporaryDirectory(dir=METRICS_DIR, prefix="madrid-stats-out-") as out_dir:
        target = Path(out_dir) / OUTPUT_FILENAME
        target.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        target.replace(METRICS_DIR / OUTPUT_FILENAME)
    print(METRICS_DIR / OUTPUT_FILENAME)


if __name__ == "__main__":
    main()
