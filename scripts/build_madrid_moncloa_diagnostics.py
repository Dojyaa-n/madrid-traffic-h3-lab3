"""Диагностика ячейки Монклоа-Аравака 88390cb1a9fffff для отчёта.

Запуск: py scripts/build_madrid_moncloa_diagnostics.py. Читает stage-1 сетку,
итоговые ошибки stage 4 и исходные архивы замеров, чтобы сохранить
воспроизводимый JSON с диагностикой режима датчиков и верхнего дециля.
"""

import csv
import json
from pathlib import Path
import tempfile
from datetime import datetime
import zipfile

import h3
import pandas as pd

from build_madrid_h3_stage1 import H3_RESOLUTION, sensor_coordinates_for_month

from project_paths import METRICS_DIR, PROCESSED_DIR, RAW_DIR


CELL = "88390cb1a9fffff"
OUTPUT_FILENAME = "madrid_stage4_moncloa_diagnostics_2024Q2.json"
CUTOFF = "2024-06-13T00:00:00+02:00"
PERIODS = (
    ("2024-04", datetime(2024, 4, 1), datetime(2024, 5, 1)),
    ("2024-05", datetime(2024, 5, 1), datetime(2024, 6, 1)),
    ("2024-06-01_2024-06-12", datetime(2024, 6, 1), datetime(2024, 6, 13)),
    ("2024-06-13_2024-06-30", datetime(2024, 6, 13), datetime(2024, 7, 1)),
)


def read_raw_month(sensor_ids, start, stop):
    archive_path = RAW_DIR / f"madrid_traffic_measurements_{start:%Y-%m}.zip"
    sensor_ids = set(sensor_ids)
    parts = []
    with zipfile.ZipFile(archive_path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{archive_path.name}: expected exactly one CSV")
        with archive.open(members[0]) as source:
            for chunk in pd.read_csv(
                source,
                sep=";",
                usecols=["id", "fecha", "tipo_elem", "intensidad", "error"],
                dtype={"id": "int32", "intensidad": "float64",
                       "tipo_elem": "string", "error": "string"},
                parse_dates=["fecha"],
                chunksize=1_000_000,
            ):
                mask = (
                    chunk["error"].eq("N")
                    & chunk["intensidad"].ge(0)
                    & chunk["id"].isin(sensor_ids)
                    & chunk["fecha"].ge(start)
                    & chunk["fecha"].lt(stop)
                )
                if mask.any():
                    parts.append(chunk.loc[mask, ["id", "fecha", "tipo_elem", "intensidad"]])
    if not parts:
        return []
    valid = (
        pd.concat(parts, ignore_index=True)
        .rename(columns={"id": "sensor_id"})
    )
    intervals = (
        valid.groupby(["sensor_id", "fecha"], sort=False, as_index=False)
        .agg(interval_rate=("intensidad", "mean"),
             source_rows=("intensidad", "size"),
             tipo_elem=("tipo_elem", "first"))
    )
    intervals["hour_start"] = intervals["fecha"].dt.floor("h")
    sensor_hours = (
        intervals.groupby(["sensor_id", "hour_start"], sort=False, as_index=False)
        .agg(sensor_rate=("interval_rate", "mean"),
             source_rows=("source_rows", "sum"))
    )
    tipo_by_sensor = (
        intervals.groupby("sensor_id", sort=False)["tipo_elem"].first()
    )
    positive = (
        intervals.loc[intervals["interval_rate"].gt(0)]
        .groupby("sensor_id")["fecha"].min()
    )
    rows = []
    for sensor_id, group in sensor_hours.groupby("sensor_id", sort=True):
        first_positive = positive.get(sensor_id)
        rows.append((
            int(sensor_id),
            tipo_by_sensor.get(sensor_id),
            int(group["source_rows"].sum()),
            int(len(group)),
            float(group["sensor_rate"].mean()),
            None if first_positive is None or pd.isna(first_positive)
            else first_positive.to_pydatetime(),
        ))
    return rows


def cell_grid_summary():
    train_values, test_values = [], []
    with (PROCESSED_DIR / "madrid_h3_8_hourly_2024Q2.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["h3_cell"] != CELL or row["traffic_intensity_veh_h"] == "":
                continue
            value = float(row["traffic_intensity_veh_h"])
            if row["hour_start_madrid"] < CUTOFF:
                train_values.append(value)
            else:
                test_values.append(value)
    return {
        "train_period": {
            "first_hour": "2024-04-01T00:00:00+02:00",
            "last_hour": "2024-06-12T23:00:00+02:00",
            "measured_hours": len(train_values),
            "mean_veh_h": sum(train_values) / len(train_values),
        },
        "test_period": {
            "first_hour": "2024-06-13T00:00:00+02:00",
            "last_hour": "2024-06-30T23:00:00+02:00",
            "measured_hours": len(test_values),
            "mean_veh_h": sum(test_values) / len(test_values),
        },
    }


def error_summary():
    with (METRICS_DIR / "madrid_stage4_errors_h3_8_2024Q2.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        row = next(
            row for row in csv.DictReader(file)
            if row["split"] == "chronological" and row["h3_cell"] == CELL
        )
    return {
        "split": "chronological",
        "district": row["district"],
        "test_hours": int(row["test_hours"]),
        "catboost_mae_veh_h": float(row["catboost_mae_veh_h"]),
        "ridge_mae_veh_h": float(row["ridge_mae_veh_h"]),
        "upper_decile_definition": (
            "per-cell upper decile of observed target over chronological test hours; "
            "bias = prediction minus observed"
        ),
        "upper_decile_threshold_veh_h": float(row["peak_observed_threshold_veh_h"]),
        "upper_decile_hours": int(row["peak_hours"]),
        "catboost_mae_upper_decile_veh_h": float(row["catboost_mae_peak_hours_veh_h"]),
        "catboost_bias_upper_decile_veh_h": float(row["catboost_bias_peak_hours_veh_h"]),
    }


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    sensor_rows = []
    for period, start, stop in PERIODS:
        coordinates, _ = sensor_coordinates_for_month(RAW_DIR, start.replace(day=1))
        sensor_ids = {
            sensor_id for sensor_id, point in coordinates.items()
            if h3.latlng_to_cell(*point, H3_RESOLUTION) == CELL
        }
        if not sensor_ids:
            continue
        month_rows = read_raw_month(sensor_ids, start, stop)
        for sensor_id, tipo_elem, valid_rows, hours, mean, first_positive in month_rows:
            sensor_rows.append({
                "period": period,
                "sensor_id": int(sensor_id),
                "tipo_elem": tipo_elem,
                "observed_hours": int(hours),
                "valid_rows": int(valid_rows),
                "mean_intensity_veh_h": float(mean),
                "first_positive_measurement_madrid": (
                    first_positive.isoformat() + "+02:00" if first_positive else None
                ),
            })
    result = {
        "h3_cell": CELL,
        **cell_grid_summary(),
        "errors": error_summary(),
        "sensor_period_means": sensor_rows,
    }
    with tempfile.TemporaryDirectory(dir=METRICS_DIR, prefix="madrid-moncloa-out-") as out_dir:
        target = Path(out_dir) / OUTPUT_FILENAME
        target.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        target.replace(METRICS_DIR / OUTPUT_FILENAME)
    print(METRICS_DIR / OUTPUT_FILENAME)


if __name__ == "__main__":
    main()
