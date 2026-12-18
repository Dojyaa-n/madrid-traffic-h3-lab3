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
import os
from pathlib import Path
import tempfile

import duckdb
import h3
import joblib
import numpy as np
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


def carabanchel_cells(db, path):
    features = json.loads(path.read_text(encoding="utf-8-sig"))["features"]
    district = [
        shape(feature["geometry"]) for feature in features
        if str(feature["properties"]["COD_DIS_TX"]) == "11"
        and feature["properties"]["NOMBRE"].casefold() == "carabanchel"
    ]
    if len(district) != 1 or not district[0].is_valid or district[0].is_empty:
        raise ValueError("Expected the valid official polygon of Carabanchel (district 11).")

    return district_cells(db, district[0])


def district_cells(db, district):
    test_cells, buffer_cells = [], []
    for (cell,) in db.execute("SELECT DISTINCT h3_cell FROM hourly_grid ORDER BY h3_cell").fetchall():
        hexagon = Polygon([(lon, lat) for lat, lon in h3.cell_to_boundary(cell)])
        if district.covers(hexagon):
            test_cells.append(cell)
        elif district.intersects(hexagon):
            buffer_cells.append(cell)
    if not test_cells:
        raise ValueError("No complete H3 cells are contained in the district.")
    return test_cells, buffer_cells


def assign_split(db, split, test_cells, buffer_cells):
    db.execute("""
        CREATE TEMP TABLE evaluation_rows AS
        SELECT h3_cell, hour_start_madrid, hour_utc,
            row_number() OVER (ORDER BY h3_cell, hour_utc) AS row_id,
            'train'::VARCHAR AS role
        FROM hourly_grid
        WHERE traffic_intensity_veh_h IS NOT NULL
    """)
    if split == "random":
        rows = db.execute("SELECT count(*) FROM evaluation_rows").fetchone()[0]
        test_size = math.ceil(rows * TEST_FRACTION)
        db.execute("""
            UPDATE evaluation_rows SET role = 'test'
            WHERE row_id IN (
                SELECT row_id FROM evaluation_rows
                ORDER BY hash(row_id, ?::BIGINT), row_id LIMIT ?
            )
        """, [RANDOM_SEED, test_size])
    elif split == "chronological":
        db.execute("""
            UPDATE evaluation_rows SET role = 'test' WHERE hour_utc >= ?::TIMESTAMPTZ
        """, [CHRONOLOGICAL_CUTOFF])
    elif split in SPATIAL_SPLITS:
        db.execute("""
            UPDATE evaluation_rows SET role = 'test' WHERE h3_cell IN (SELECT unnest(?::VARCHAR[]))
        """, [test_cells])
        db.execute("""
            UPDATE evaluation_rows SET role = 'buffer' WHERE h3_cell IN (SELECT unnest(?::VARCHAR[]))
        """, [buffer_cells])
    else:
        raise ValueError(f"Unknown split: {split}")

    if split == "chronological":
        strictly_ordered = db.execute("""
            SELECT max(hour_utc) FILTER (WHERE role = 'train') <
                   min(hour_utc) FILTER (WHERE role = 'test')
            FROM evaluation_rows
        """).fetchone()[0]
        if not strictly_ordered:
            raise ValueError("Chronological train and test hours must be strictly ordered.")
    else:
        mask_held_out_history(db)


def mask_held_out_history(db):
    db.execute("""
        UPDATE hourly_grid g SET history_intensity_veh_h = NULL
        FROM evaluation_rows e
        WHERE g.h3_cell = e.h3_cell AND g.hour_utc = e.hour_utc AND e.role <> 'train'
    """)
    exposed_labels = db.execute("""
        SELECT count(*)
        FROM hourly_grid g JOIN evaluation_rows e USING (h3_cell, hour_utc)
        WHERE e.role <> 'train' AND g.history_intensity_veh_h IS NOT NULL
    """).fetchone()[0]
    if exposed_labels:
        raise ValueError("Held-out targets remain in the feature history.")


def model_rows(db, role, start_hour=None, end_hour=None):
    columns = ", ".join(f"f.{column}" for column in FEATURES)
    result = db.execute(f"""
        SELECT f.{TARGET}, {columns}
        FROM feature_grid f JOIN evaluation_rows e USING (h3_cell, hour_start_madrid)
        WHERE e.role = ?
            AND e.hour_utc >= coalesce(?::TIMESTAMPTZ, '-infinity'::TIMESTAMPTZ)
            AND e.hour_utc < coalesce(?::TIMESTAMPTZ, 'infinity'::TIMESTAMPTZ)
        ORDER BY e.row_id
    """, [role, start_hour, end_hour]).fetchnumpy()
    predictors = np.column_stack([
        np.ma.asarray(result[name], dtype=np.float64).filled(np.nan) for name in FEATURES
    ])
    target = np.asarray(result[TARGET], dtype=np.float64)
    if not target.size or not np.isfinite(target).all():
        raise ValueError(f"{role}: expected a nonempty set of measured targets.")
    return predictors, target


def ridge_pipeline(alpha):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=alpha),
    )


def model_data(db, split):
    stage2.build_features(db)
    x_train, y_train = model_rows(db, "train")
    if split == TRANSFER_WITH_HISTORY:
        # Restore test measurements only after materializing the masked training data.
        db.execute("""
            UPDATE hourly_grid g SET history_intensity_veh_h = g.traffic_intensity_veh_h
            FROM evaluation_rows e
            WHERE g.h3_cell = e.h3_cell AND g.hour_utc = e.hour_utc AND e.role = 'test'
        """)
        stage2.build_features(db)
    x_test, y_test = model_rows(db, "test")
    return x_train, y_train, x_test, y_test


def evaluate(db, split):
    x_train, y_train, x_test, y_test = model_data(db, split)
    model = ridge_pipeline(RIDGE_ALPHA_BY_SPLIT[split])
    model.fit(x_train, y_train)
    estimates = model.predict(x_test)

    metadata = {}
    for role, rows, cells, first, last in db.execute("""
        SELECT role, count(*), count(DISTINCT h3_cell),
            min(hour_start_madrid), max(hour_start_madrid)
        FROM evaluation_rows GROUP BY role
    """).fetchall():
        metadata[role] = dict(rows=rows, cells=cells, first_hour=first, last_hour=last)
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
    with tempfile.TemporaryDirectory(prefix="madrid-stage3-") as scratch:
        for split in SPLITS:
            print(f"Evaluating {split}", flush=True)
            with duckdb.connect(config={
                "threads": min(os.cpu_count() or 1, 6),
                "memory_limit": "2GB",
                "temp_directory": str(Path(scratch) / split),
            }) as db:
                stage2.load_hourly_grid(db, PROCESSED_DIR / stage2.INPUT_FILENAME)
                if split in SPATIAL_SPLITS:
                    test_cells, buffer_cells = carabanchel_cells(db, REFERENCE_DIR / BOUNDARY_FILENAME)
                else:
                    test_cells, buffer_cells = [], []
                assign_split(db, split, test_cells, buffer_cells)
                result, model = evaluate(db, split)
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
