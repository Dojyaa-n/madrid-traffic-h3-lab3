"""Сравнение сценариев валидации базового почасового прогноза.

Запуск — py scripts/build_madrid_h3_stage3.py. Используются зависимости второго этапа,
scikit-learn 1.7.2 и Shapely 2.1.2.

Случайное разбиение — 80/20 по строкам с измеренной целью, seed 42. Все цели
тестовых строк скрыты из истории для обеих частей. Это ретроспективная проверка.

Хронологическое разбиение — обучение по 12 июня 23:00 включительно, тест с
13 июня 00:00 по времени Мадрида. Модель фиксируется до теста. Для каждого
тестового часа доступны измерения завершившихся часов, включая предшествующие
часы тестового периода.

Пространственное разбиение — тест на ячейках, целиком лежащих в Карабанчеле.
Пограничные ячейки образуют буфер и исключаются из обучения и теста. Цели
теста и буфера скрыты из истории всех ячеек, поэтому локальная история
отсутствует у тестовых ячеек в сценарии A (холодный старт).
В сценарии B (перенос с историей) состав выборок и обучающие признаки те же.
При прогнозе доступны завершившиеся часы тестовых ячеек. История буфера
скрыта в обоих сценариях. Обучение и тест относятся к одному кварталу.
"""

import csv
import json
import math
from pathlib import Path
import tempfile

import h3
import joblib
import numpy as np
import pandas as pd
from shapely.geometry import Polygon, shape
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import build_madrid_h3_stage2 as stage2

from project_paths import METRICS_DIR, MODELS_DIR, PROCESSED_DIR, REFERENCE_DIR


BOUNDARY_FILENAME = "madrid_carabanchel_boundary.geojson"
METRICS_FILENAME = "madrid_stage3_validation_metrics_2024Q2.csv"
MODELS_FILENAME = "madrid_stage3_ridge_models_2024Q2.joblib"
TARGET = "traffic_intensity_veh_h"
HISTORY = "history_intensity_veh_h"
RANDOM_SEED = 42
TEST_FRACTION = 0.20
CHRONOLOGICAL_CUTOFF = "2024-06-13T00:00:00+02:00"
RIDGE_ALPHA = 1.0
COLD_START = "spatial_carabanchel"
TRANSFER_WITH_HISTORY = "spatial_carabanchel_with_history"
SPATIAL_SPLITS = (COLD_START, TRANSFER_WITH_HISTORY)
SPLITS = ("random", "chronological", *SPATIAL_SPLITS)
# Выбраны на внутренней валидации соответствующего разбиения.
RIDGE_ALPHA_BY_SPLIT = {
    "random": 100.0,
    "chronological": 1000.0,
    COLD_START: 0.01,
}
RIDGE_ALPHA_BY_SPLIT[TRANSFER_WITH_HISTORY] = RIDGE_ALPHA_BY_SPLIT[COLD_START]
FEATURES = (
    "cell_latitude", "cell_longitude",
    "distance_to_puerta_del_sol_m", "distance_to_m30_junction_m",
    "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos", "month_sin", "month_cos",
    *(f"intensity_lag_{lag}h" for lag in stage2.LAG_HOURS),
    *(f"intensity_{stat}_prev_{hours}h" for hours in stage2.WINDOW_HOURS for stat in ("mean", "std")),
    "intensity_h3_ring1_lag_1h", "intensity_h3_ring2_lag_1h",
)
UINT64_MASK = np.uint64(0xFFFFFFFFFFFFFFFF)
HASH_MULTIPLIER = np.uint64(0xd6e8feb86659fd93)


def murmur_hash_32(values):
    """MurmurHash64 от 32-битного целого — совместимо с прежним разбиением rows."""
    x = np.asarray(values, dtype=np.uint64) & np.uint64(0xFFFFFFFF)
    with np.errstate(over="ignore"):
        x = x ^ (x >> np.uint64(32))
        x = (x * HASH_MULTIPLIER) & UINT64_MASK
        x = x ^ (x >> np.uint64(32))
        x = (x * HASH_MULTIPLIER) & UINT64_MASK
        x = x ^ (x >> np.uint64(32))
    return x


def hash_pair(values, seed):
    """Детерминированный 64-битный хеш пары (значение, seed)."""
    left = murmur_hash_32(values)
    with np.errstate(over="ignore"):
        left = left ^ (left >> np.uint64(32))
        left = (left * HASH_MULTIPLIER) & UINT64_MASK
        right = murmur_hash_32(np.asarray([seed], dtype=np.uint64))[0]
    return left ^ right


def hashed_selection(row_ids, seed, count):
    """Первые count row_id после сортировки по (hash(row_id, seed), row_id)."""
    row_ids = np.asarray(row_ids, dtype=np.int64)
    if count <= 0 or not len(row_ids):
        return np.array([], dtype=np.int64)
    hashes = hash_pair(row_ids, seed)
    order = pd.DataFrame({"row_id": row_ids, "hash": hashes}).sort_values(
        ["hash", "row_id"], kind="mergesort"
    )
    return order["row_id"].iloc[:count].to_numpy(dtype=np.int64)


def carabanchel_cells(state, path):
    features = json.loads(path.read_text(encoding="utf-8-sig"))["features"]
    district = [
        shape(feature["geometry"]) for feature in features
        if str(feature["properties"]["COD_DIS_TX"]) == "11"
        and feature["properties"]["NOMBRE"].casefold() == "carabanchel"
    ]
    if len(district) != 1 or not district[0].is_valid or district[0].is_empty:
        raise ValueError("Expected the valid official polygon of Carabanchel (district 11).")

    return district_cells(state, district[0])


def district_cells(state, district):
    test_cells, buffer_cells = [], []
    for cell in sorted(state.hourly["h3_cell"].unique()):
        hexagon = Polygon([(lon, lat) for lat, lon in h3.cell_to_boundary(cell)])
        if district.covers(hexagon):
            test_cells.append(cell)
        elif district.intersects(hexagon):
            buffer_cells.append(cell)
    if not test_cells:
        raise ValueError("No complete H3 cells are contained in the district.")
    return test_cells, buffer_cells


def assign_split(state, split, test_cells, buffer_cells):
    measured = state.hourly.loc[
        state.hourly[TARGET].notna(),
        ["h3_cell", "hour_start_madrid", "hour_utc"],
    ].copy()
    measured = (
        measured.sort_values(["h3_cell", "hour_utc"], kind="mergesort")
        .reset_index(drop=True)
    )
    measured["row_id"] = np.arange(1, len(measured) + 1, dtype=np.int64)
    measured["role"] = "train"

    if split == "random":
        test_size = math.ceil(len(measured) * TEST_FRACTION)
        selected = hashed_selection(measured["row_id"].to_numpy(), RANDOM_SEED, test_size)
        measured.loc[measured["row_id"].isin(selected), "role"] = "test"
    elif split == "chronological":
        cutoff = pd.Timestamp(CHRONOLOGICAL_CUTOFF)
        measured.loc[measured["hour_utc"].ge(cutoff), "role"] = "test"
    elif split in SPATIAL_SPLITS:
        measured.loc[measured["h3_cell"].isin(set(test_cells)), "role"] = "test"
        measured.loc[measured["h3_cell"].isin(set(buffer_cells)), "role"] = "buffer"
    else:
        raise ValueError(f"Unknown split: {split}")

    state.evaluation_rows = measured[[
        "h3_cell", "hour_start_madrid", "hour_utc", "row_id", "role"
    ]].copy()

    if split == "chronological":
        training = state.evaluation_rows.loc[
            state.evaluation_rows["role"].eq("train"), "hour_utc"
        ]
        testing = state.evaluation_rows.loc[
            state.evaluation_rows["role"].eq("test"), "hour_utc"
        ]
        strictly_ordered = (
            training.notna().any() and testing.notna().any()
            and training.max() < testing.min()
        )
        if not strictly_ordered:
            raise ValueError("Chronological train and test hours must be strictly ordered.")
    else:
        mask_held_out_history(state)


def _key_mask(frame, keys):
    frame_keys = pd.MultiIndex.from_frame(frame[["h3_cell", "hour_utc"]])
    held_keys = pd.MultiIndex.from_frame(keys[["h3_cell", "hour_utc"]])
    return frame_keys.isin(held_keys)


def mask_held_out_history(state):
    evaluation = state.evaluation_rows
    held_out = evaluation.loc[evaluation["role"].ne("train"), ["h3_cell", "hour_utc"]]
    mask = _key_mask(state.hourly, held_out)
    state.hourly.loc[mask, HISTORY] = np.nan
    exposed_labels = int(state.hourly.loc[mask, HISTORY].notna().sum())
    if exposed_labels:
        raise ValueError("Held-out targets remain in the feature history.")


def model_rows(state, role, start_hour=None, end_hour=None):
    selected = state.evaluation_rows.loc[
        state.evaluation_rows["role"].eq(role),
        ["h3_cell", "hour_start_madrid", "hour_utc", "row_id"],
    ].copy()
    if start_hour is not None:
        selected = selected.loc[selected["hour_utc"].ge(pd.Timestamp(start_hour))]
    if end_hour is not None:
        selected = selected.loc[selected["hour_utc"].lt(pd.Timestamp(end_hour))]
    merged = (
        state.features
        .merge(selected, on=["h3_cell", "hour_start_madrid"], how="inner")
        .sort_values("row_id", kind="mergesort")
        .reset_index(drop=True)
    )
    predictors = merged[list(FEATURES)].to_numpy(dtype=np.float64)
    target = merged[TARGET].to_numpy(dtype=np.float64)
    if not target.size or not np.isfinite(target).all():
        raise ValueError(f"{role}: expected a nonempty set of measured targets.")
    return predictors, target


def ridge_pipeline(alpha):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=alpha),
    )


def model_data(state, split):
    stage2.build_features(state)
    x_train, y_train = model_rows(state, "train")
    if split == TRANSFER_WITH_HISTORY:
        # Restore test measurements only after materializing the masked training data.
        evaluation = state.evaluation_rows
        test_rows = evaluation.loc[
            evaluation["role"].eq("test"), ["h3_cell", "hour_utc"]
        ]
        mask = _key_mask(state.hourly, test_rows)
        state.hourly.loc[mask, HISTORY] = state.hourly.loc[mask, TARGET]
        stage2.build_features(state)
    x_test, y_test = model_rows(state, "test")
    return x_train, y_train, x_test, y_test


def evaluate(state, split):
    x_train, y_train, x_test, y_test = model_data(state, split)
    model = ridge_pipeline(RIDGE_ALPHA_BY_SPLIT[split])
    model.fit(x_train, y_train)
    estimates = model.predict(x_test)

    metadata = {}
    evaluation = state.evaluation_rows
    for role, group in evaluation.groupby("role", sort=False):
        metadata[role] = {
            "rows": int(len(group)),
            "cells": int(group["h3_cell"].nunique()),
            "first_hour": group["hour_start_madrid"].min(),
            "last_hour": group["hour_start_madrid"].max(),
        }
    if len(y_train) != metadata["train"]["rows"] or len(y_test) != metadata["test"]["rows"]:
        raise ValueError(f"{split}: the split row counts changed during feature generation.")

    result = {
        "split": split,
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "train_cells": metadata["train"]["cells"],
        "test_cells": metadata["test"]["cells"],
        "buffer_cells": metadata.get("buffer", {}).get("cells", 0),
        "rmse_veh_h": float(root_mean_squared_error(y_test, estimates)),
        "mae_veh_h": float(mean_absolute_error(y_test, estimates)),
        "r2": float(r2_score(y_test, estimates, force_finite=False)),
        "test_target_mean_veh_h": float(y_test.mean()),
        "test_target_std_veh_h": float(y_test.std()),
        "test_lag_1h_available_pct": float(100 * np.isfinite(x_test[:, FEATURES.index("intensity_lag_1h")]).mean()),
        "train_first_hour": metadata["train"]["first_hour"],
        "train_last_hour": metadata["train"]["last_hour"],
        "test_first_hour": metadata["test"]["first_hour"],
        "test_last_hour": metadata["test"]["last_hour"],
    }
    return result, model


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    scores, models = [], {}
    for split in SPLITS:
        print(f"Evaluating {split}", flush=True)
        state = stage2.load_hourly_grid(PROCESSED_DIR / stage2.INPUT_FILENAME)
        if split in SPATIAL_SPLITS:
            test_cells, buffer_cells = carabanchel_cells(state, REFERENCE_DIR / BOUNDARY_FILENAME)
        else:
            test_cells, buffer_cells = [], []
        assign_split(state, split, test_cells, buffer_cells)
        result, model = evaluate(state, split)
        scores.append(result)
        models[split] = {
            "pipeline": model,
            "metrics": result,
            "test_cells": test_cells,
            "buffer_cells": buffer_cells,
        }
        print(json.dumps(result, ensure_ascii=False), flush=True)

    with tempfile.TemporaryDirectory(dir=METRICS_DIR, prefix="madrid-validation-") as output_dir:
        metrics_path = Path(output_dir) / METRICS_FILENAME
        models_path = Path(output_dir) / MODELS_FILENAME
        with metrics_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(scores[0]))
            writer.writeheader()
            writer.writerows(scores)
        joblib.dump({
            "features": FEATURES, "target": TARGET, "ridge_alpha_by_split": RIDGE_ALPHA_BY_SPLIT,
            "random_seed": RANDOM_SEED, "random_test_fraction": TEST_FRACTION,
            "chronological_cutoff": CHRONOLOGICAL_CUTOFF, "splits": models,
        }, models_path, compress=3)
        metrics_path.replace(METRICS_DIR / METRICS_FILENAME)
        models_path.replace(MODELS_DIR / MODELS_FILENAME)


if __name__ == "__main__":
    main()
