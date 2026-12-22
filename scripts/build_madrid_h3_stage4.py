"""CatBoost, GWR, сравнение с Ridge и исследование ошибок в Мадриде.

Запуск — py scripts/build_madrid_h3_stage4.py. Помимо зависимостей третьего этапа,
нужен CatBoost 1.2.10. Карты CatBoost и GWR строятся скриптами
plot_madrid_stage4_errors.py и plot_madrid_gwr.py.

Пайплайн повторяет разбиения третьего этапа, включая маскирование истории.
Сохраненные модели Ridge проверяются на тех же тестовых строках. Внутри
каждого разбиения конфигурация CatBoost и ширина ядра GWR одинаковы для всех
наборов признаков. В каждом разбиении используются параметры его внутренней
валидации. Тестовые прогнозы используются для расчёта метрик и диагностики
ошибок.
"""

import csv
import json
import math
from pathlib import Path
import tempfile
import zipfile

from catboost import CatBoostRegressor, Pool
import duckdb
import h3
import joblib
import numpy as np
from shapely.geometry import Point, Polygon, shape
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

import build_madrid_h3_stage2 as s2
import build_madrid_h3_stage3 as s3
from gwr_model import DEFAULT_L2, fit_gwr

from project_paths import METRICS_DIR, MODELS_DIR, PROCESSED_DIR, REFERENCE_DIR


DISTRICTS_FILENAME = "madrid_district_boundaries.geojson"
METRICS_FILENAME = "madrid_stage4_model_metrics_2024Q2.csv"
IMPORTANCE_FILENAME = "madrid_stage4_catboost_importance_2024Q2.csv"
ERRORS_FILENAME = "madrid_stage4_errors_h3_8_2024Q2.csv"
MODELS_FILENAME = "madrid_stage4_catboost_models_2024Q2.zip"
GWR_MODELS_FILENAME = "madrid_stage4_gwr_models_2024Q2.joblib"
GWR_COEFFICIENTS_FILENAME = "madrid_gwr_local_coefficients_2024Q2.csv"
GWR_L2 = DEFAULT_L2
GWR_KERNEL = "gaussian_fixed"
SPATIAL_LAGS = ("intensity_h3_ring1_lag_1h", "intensity_h3_ring2_lag_1h")
TEMPORAL_LAGS = (
    *(f"intensity_lag_{lag}h" for lag in s2.LAG_HOURS),
    *(f"intensity_{stat}_prev_{hours}h" for hours in s2.WINDOW_HOURS for stat in ("mean", "std")),
)
VARIANTS = {
    "full": s3.FEATURES,
    "without_spatial_lags": tuple(feature for feature in s3.FEATURES if feature not in SPATIAL_LAGS),
    "without_all_lags": tuple(
        feature for feature in s3.FEATURES if feature not in SPATIAL_LAGS + TEMPORAL_LAGS
    ),
}
THREADS = 6
CATBOOST_PARAMS = {
    "iterations": 240,
    "depth": 6,
    "learning_rate": 0.12,
    "l2_leaf_reg": 3.0,
    "border_count": 64,
    "loss_function": "RMSE",
    "boosting_type": "Plain",
    "bootstrap_type": "Bernoulli",
    "subsample": 0.85,
    "task_type": "CPU",
    "thread_count": THREADS,
    "random_seed": s3.RANDOM_SEED,
    "use_best_model": False,
    "allow_writing_files": False,
    "verbose": False,
}
CATBOOST_PARAMS_BY_SPLIT = {
    "random": {**CATBOOST_PARAMS, "depth": 8},
    "chronological": {**CATBOOST_PARAMS, "depth": 8},
    s3.COLD_START: {**CATBOOST_PARAMS, "depth": 4},
}
CATBOOST_PARAMS_BY_SPLIT[s3.TRANSFER_WITH_HISTORY] = CATBOOST_PARAMS_BY_SPLIT[s3.COLD_START]
# Ширины ядра, выбранные по внутренней валидации
# tune_madrid_hyperparameters.py --split ... для каждой схемы.
GWR_BANDWIDTH_BY_SPLIT = {
    "random": 0.5,
    "chronological": 0.5,
    s3.COLD_START: 2.0,
}
GWR_BANDWIDTH_BY_SPLIT[s3.TRANSFER_WITH_HISTORY] = GWR_BANDWIDTH_BY_SPLIT[s3.COLD_START]


def load_districts(path):
    features = json.loads(path.read_text(encoding="utf-8-sig"))["features"]
    return {
        row["properties"]["COD_DIS_TX"]: (row["properties"]["NOMBRE"], shape(row["geometry"]))
        for row in features
    }


def district_for_cell(cell, districts):
    latitude, longitude = h3.cell_to_latlng(cell)
    point = Point(longitude, latitude)
    for code, (name, polygon) in districts.items():
        if polygon.covers(point):
            return code, name
    cell_polygon = Polygon([(lon, lat) for lat, lon in h3.cell_to_boundary(cell)])
    area, code, name = max(
        (polygon.intersection(cell_polygon).area, code, name)
        for code, (name, polygon) in districts.items()
    )
    return (code, name) if area > 0 else ("", "")


def metrics(split, model, variant, train_rows, target, prediction, features):
    return {
        "split": split, "model": model, "variant": variant,
        "train_rows": train_rows, "test_rows": len(target), "feature_count": len(features),
        "rmse_veh_h": float(root_mean_squared_error(target, prediction)),
        "mae_veh_h": float(mean_absolute_error(target, prediction)),
        "r2": float(r2_score(target, prediction, force_finite=False)),
    }


def train_catboost(x_train, y_train, x_test, features, parameters=None):
    indices = [s3.FEATURES.index(feature) for feature in features]
    train = np.asfortranarray(x_train[:, indices], dtype=np.float32)
    test = np.asfortranarray(x_test[:, indices], dtype=np.float32)
    pool = Pool(train, label=y_train, feature_names=list(features), thread_count=THREADS)
    model = CatBoostRegressor(**{**CATBOOST_PARAMS, **(parameters or {})})
    model.fit(pool)
    return model, model.predict(test, thread_count=THREADS)


def optional_error_stats(errors, selector):
    if not selector.any():
        return None, None
    selected_errors = errors[selector]
    return float(np.mean(np.abs(selected_errors))), float(np.mean(selected_errors))


def cell_errors(split, test_cells, target, ridge, catboost, gwr, lag_previous, districts):
    results = []
    for cell in np.unique(test_cells):
        indexes = test_cells == cell
        y = target[indexes]
        r = ridge[indexes] - y
        cb = catboost[indexes] - y
        gw = gwr[indexes] - y
        abs_cb = np.abs(cb)
        p90 = np.quantile(y, 0.90)
        peak = y >= p90
        peak_mae, peak_bias = optional_error_stats(cb, peak)
        rest_mae, _ = optional_error_stats(cb, ~peak)
        gwr_peak_mae, gwr_peak_bias = optional_error_stats(gw, peak)
        gwr_rest_mae, _ = optional_error_stats(gw, ~peak)

        lag = lag_previous[indexes]
        change = np.abs(y - lag)
        observed_change = np.isfinite(change)
        if observed_change.sum() >= 10:
            large_change = observed_change & (change >= np.quantile(change[observed_change], 0.90))
            change_mae, _ = optional_error_stats(cb, large_change)
            other_change_mae, _ = optional_error_stats(cb, observed_change & ~large_change)
        else:
            change_mae = other_change_mae = None

        code, name = district_for_cell(cell, districts)
        latitude, longitude = h3.cell_to_latlng(cell)
        results.append({
            "split": split,
            "h3_cell": cell,
            "district_code": code,
            "district": name,
            "center_latitude": round(latitude, 8),
            "center_longitude": round(longitude, 8),
            "test_hours": len(y),
            "mean_observed_veh_h": float(y.mean()),
            "std_observed_veh_h": float(y.std()),
            "ridge_mae_veh_h": float(np.mean(np.abs(r))),
            "ridge_rmse_veh_h": float(np.sqrt(np.mean(r**2))),
            "ridge_bias_veh_h": float(r.mean()),
            "catboost_mae_veh_h": float(abs_cb.mean()),
            "catboost_rmse_veh_h": float(np.sqrt(np.mean(cb**2))),
            "catboost_bias_veh_h": float(cb.mean()),
            "gwr_mae_veh_h": float(np.mean(np.abs(gw))),
            "gwr_rmse_veh_h": float(np.sqrt(np.mean(gw**2))),
            "gwr_bias_veh_h": float(gw.mean()),
            "catboost_p90_absolute_error_veh_h": float(np.quantile(abs_cb, 0.90)),
            "peak_observed_threshold_veh_h": float(p90),
            "peak_hours": int(peak.sum()),
            "catboost_mae_peak_hours_veh_h": peak_mae,
            "catboost_bias_peak_hours_veh_h": peak_bias,
            "catboost_mae_other_hours_veh_h": rest_mae,
            "gwr_mae_peak_hours_veh_h": gwr_peak_mae,
            "gwr_bias_peak_hours_veh_h": gwr_peak_bias,
            "gwr_mae_other_hours_veh_h": gwr_rest_mae,
            "catboost_mae_largest_changes_veh_h": change_mae,
            "catboost_mae_other_changes_veh_h": other_change_mae,
        })
    return results


def gwr_coefficient_rows(split, test_keys, x_test, model, features):
    locations, betas = model.coefficients_at(x_test)
    lookup = {
        tuple(coordinate): row
        for coordinate, row in zip(locations, betas)
    }
    latitude_index = s3.FEATURES.index("cell_latitude")
    longitude_index = s3.FEATURES.index("cell_longitude")
    rows = []
    seen = set()
    for cell, first_index in zip(*np.unique(test_keys, return_index=True)):
        if cell in seen:
            continue
        seen.add(cell)
        coordinate = (
            float(x_test[first_index, latitude_index]),
            float(x_test[first_index, longitude_index]),
        )
        coefficients = lookup[coordinate]
        row = {
            "split": split,
            "h3_cell": str(cell),
            "center_latitude": round(coordinate[0], 8),
            "center_longitude": round(coordinate[1], 8),
            "bandwidth_km": model.bandwidth_km,
            "l2_regularization": model.l2,
            "intercept": float(coefficients[0]),
        }
        for feature, coefficient in zip(features, coefficients[1:]):
            row[f"coef_{feature}"] = float(coefficient)
        rows.append(row)
    return rows


def evaluate_split(db, scratch, split, saved, districts):
    s2.load_hourly_grid(db, PROCESSED_DIR / s2.INPUT_FILENAME)
    test_cells, buffer_cells = (
        s3.carabanchel_cells(db, REFERENCE_DIR / s3.BOUNDARY_FILENAME)
        if split in s3.SPATIAL_SPLITS else ([], [])
    )
    if test_cells != saved["test_cells"] or buffer_cells != saved["buffer_cells"]:
        raise ValueError(f"{split}: test or buffer cells differ from stage 3.")
    s3.assign_split(db, split, test_cells, buffer_cells)
    x_train, y_train, x_test, y_test = s3.model_data(db, split)
    test_keys = np.array([cell for (cell,) in db.execute("""
        SELECT h3_cell FROM evaluation_rows WHERE role = 'test' ORDER BY row_id
    """).fetchall()])

    reference = saved["metrics"]
    if len(test_keys) != len(y_test) or (len(y_train), len(y_test)) != (
        reference["train_rows"], reference["test_rows"]
    ):
        raise ValueError(f"{split}: the number of train or test rows differs from stage 3.")
    ridge_prediction = saved["pipeline"].predict(x_test)
    ridge_metrics = metrics(split, "ridge", "full", len(y_train), y_test, ridge_prediction, s3.FEATURES)
    for name in ("rmse_veh_h", "mae_veh_h", "r2"):
        if not math.isclose(ridge_metrics[name], reference[name], rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"{split}: Ridge evaluation differs from stage 3 on {name}.")
    print(json.dumps(ridge_metrics), flush=True)

    measurements = [ridge_metrics]
    importance = []
    errors = []
    coefficients = []
    gwr_full_model = None
    model_path = scratch / f"catboost_{split}.cbm"
    for variant, features in VARIANTS.items():
        print(f"Training CatBoost / {split} / {variant}", flush=True)
        model, prediction = train_catboost(
            x_train, y_train, x_test, features, CATBOOST_PARAMS_BY_SPLIT[split]
        )
        result = metrics(split, "catboost", variant, len(y_train), y_test, prediction, features)
        print(json.dumps(result), flush=True)
        measurements.append(result)

        print(f"Training GWR / {split} / {variant} / "
              f"bandwidth {GWR_BANDWIDTH_BY_SPLIT[split]} km", flush=True)
        feature_indices = tuple(s3.FEATURES.index(feature) for feature in features)
        gwr_model = fit_gwr(
            x_train, y_train, feature_indices,
            bandwidth_km=GWR_BANDWIDTH_BY_SPLIT[split], l2=GWR_L2,
            latitude_index=s3.FEATURES.index("cell_latitude"),
            longitude_index=s3.FEATURES.index("cell_longitude"),
        )
        gwr_prediction = gwr_model.predict(x_test)
        gwr_result = metrics(split, "gwr", variant, len(y_train), y_test, gwr_prediction, features)
        print(json.dumps(gwr_result), flush=True)
        measurements.append(gwr_result)

        if variant == "full":
            model.save_model(str(model_path))
            weights = model.get_feature_importance(type="PredictionValuesChange")
            ranked = sorted(zip(features, weights), key=lambda item: (-item[1], item[0]))
            importance = [
                {"split": split, "rank": rank, "feature": feature, "importance_pct": float(weight)}
                for rank, (feature, weight) in enumerate(ranked, start=1)
            ]
            gwr_full_model = gwr_model
            coefficients = gwr_coefficient_rows(split, test_keys, x_test, gwr_model, features)
            errors = cell_errors(
                split, test_keys, y_test, ridge_prediction, prediction, gwr_prediction,
                x_test[:, s3.FEATURES.index("intensity_lag_1h")], districts
            )
    return measurements, importance, errors, coefficients, model_path, gwr_full_model


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    districts = load_districts(REFERENCE_DIR / DISTRICTS_FILENAME)
    ridge_bundle = joblib.load(MODELS_DIR / s3.MODELS_FILENAME)
    if (
        tuple(ridge_bundle["features"]) != s3.FEATURES
        or ridge_bundle["target"] != s3.TARGET
        or ridge_bundle["random_seed"] != s3.RANDOM_SEED
        or ridge_bundle["random_test_fraction"] != s3.TEST_FRACTION
        or ridge_bundle["chronological_cutoff"] != s3.CHRONOLOGICAL_CUTOFF
        or ridge_bundle.get("ridge_alpha_by_split") != s3.RIDGE_ALPHA_BY_SPLIT
    ):
        raise ValueError("The saved Ridge models use a different protocol. Rerun stage 3.")

    all_metrics, all_importance, all_errors, all_models = [], [], [], []
    all_coefficients = []
    gwr_models = {}
    with tempfile.TemporaryDirectory(prefix="madrid-stage4-") as workdir:
        scratch = Path(workdir)
        for split in s3.SPLITS:
            print(f"Preparing {split}", flush=True)
            with duckdb.connect(config={
                "threads": THREADS, "memory_limit": "2GB",
                "temp_directory": str(scratch / f"duckdb-{split}"),
            }) as db:
                (measurements, importance, errors, coefficients,
                 model_path, gwr_model) = evaluate_split(
                    db, scratch, split, ridge_bundle["splits"][split], districts
                )
            all_metrics.extend(measurements)
            all_importance.extend(importance)
            all_errors.extend(errors)
            all_coefficients.extend(coefficients)
            all_models.append(model_path)
            gwr_models[split] = gwr_model

        with tempfile.TemporaryDirectory(dir=METRICS_DIR, prefix="madrid-comparison-") as output_dir:
            out = Path(output_dir)
            write_rows(out / METRICS_FILENAME, all_metrics)
            write_rows(out / IMPORTANCE_FILENAME, all_importance)
            write_rows(out / ERRORS_FILENAME, all_errors)
            write_rows(out / GWR_COEFFICIENTS_FILENAME, all_coefficients)
            with zipfile.ZipFile(out / MODELS_FILENAME, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for model_path in all_models:
                    archive.write(model_path, arcname=model_path.name)
                archive.writestr("metadata.json", json.dumps({
                    "features": s3.FEATURES, "target": s3.TARGET,
                    "catboost_parameters_by_split": CATBOOST_PARAMS_BY_SPLIT,
                    "gwr_bandwidth_km_by_split": GWR_BANDWIDTH_BY_SPLIT,
                    "gwr_l2_regularization": GWR_L2, "gwr_kernel": GWR_KERNEL,
                    "splits": s3.SPLITS, "chronological_cutoff": s3.CHRONOLOGICAL_CUTOFF,
                    "random_seed": s3.RANDOM_SEED, "random_test_fraction": s3.TEST_FRACTION,
                    "spatial_test_cells": ridge_bundle["splits"][s3.COLD_START]["test_cells"],
                    "spatial_buffer_cells": ridge_bundle["splits"][s3.COLD_START]["buffer_cells"],
                }, ensure_ascii=False, indent=2))
            joblib.dump({
                "features": s3.FEATURES, "target": s3.TARGET,
                "bandwidth_km_by_split": GWR_BANDWIDTH_BY_SPLIT,
                "l2_regularization": GWR_L2, "kernel": GWR_KERNEL,
                "splits": gwr_models,
            }, out / GWR_MODELS_FILENAME, compress=3)
            destinations = (
                METRICS_DIR / METRICS_FILENAME,
                METRICS_DIR / IMPORTANCE_FILENAME,
                METRICS_DIR / ERRORS_FILENAME,
                METRICS_DIR / GWR_COEFFICIENTS_FILENAME,
                MODELS_DIR / MODELS_FILENAME,
                MODELS_DIR / GWR_MODELS_FILENAME,
            )
            for destination in destinations:
                (out / destination.name).replace(destination)
                print(destination, flush=True)


if __name__ == "__main__":
    main()
