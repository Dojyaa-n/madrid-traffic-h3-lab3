"""Диагностика ячейки Монклоа-Аравака 88390cb1a9fffff для отчёта.

Запуск: py scripts/build_madrid_moncloa_diagnostics.py. Читает stage-1 сетку,
итоговые ошибки stage 4 и исходные архивы замеров, чтобы сохранить
воспроизводимый JSON с диагностикой режима датчиков и верхнего дециля.
"""

import csv
import json
from pathlib import Path
import shutil
import tempfile
from datetime import datetime
import zipfile

import duckdb
import h3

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


def read_raw_month(db, scratch, sensor_ids, start, stop):
    archive_path = RAW_DIR / f"madrid_traffic_measurements_{start:%Y-%m}.zip"
    with zipfile.ZipFile(archive_path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{archive_path.name}: expected exactly one CSV")
        with archive.open(members[0]) as source, scratch.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
    placeholders = ", ".join("?" for _ in sensor_ids)
    rows = db.execute(f"""
        WITH sensor_intervals AS (
            SELECT id AS sensor_id, fecha, avg(intensidad) AS interval_rate,
                   count(*) AS source_rows, any_value(tipo_elem) AS tipo_elem
            FROM read_csv(?, delim = ';', header = true, auto_detect = false,
                columns = {{
                    'id': 'INTEGER', 'fecha': 'TIMESTAMP', 'tipo_elem': 'VARCHAR',
                    'intensidad': 'INTEGER', 'ocupacion': 'VARCHAR', 'carga': 'VARCHAR',
                    'vmed': 'VARCHAR', 'error': 'VARCHAR', 'periodo_integracion': 'VARCHAR'
                }}
            )
            WHERE error = 'N' AND intensidad >= 0
              AND id IN ({placeholders})
              AND fecha >= ? AND fecha < ?
            GROUP BY id, fecha
        ),
        sensor_hours AS (
            SELECT sensor_id, date_trunc('hour', fecha) AS hour_start,
                   avg(interval_rate) AS sensor_rate, sum(source_rows) AS source_rows,
                   any_value(tipo_elem) AS tipo_elem,
                   min(fecha) FILTER (WHERE interval_rate > 0) AS first_positive_measurement
            FROM sensor_intervals
            GROUP BY sensor_id, hour_start
        )
        SELECT sensor_id, any_value(tipo_elem) AS tipo_elem,
               sum(source_rows)::BIGINT AS valid_rows,
               count(*) AS observed_hours,
               avg(sensor_rate) AS mean_intensity_veh_h,
               min(first_positive_measurement) AS first_positive_measurement
        FROM sensor_hours
        GROUP BY sensor_id
        ORDER BY sensor_id
    """, [str(scratch), *sorted(sensor_ids), start, stop]).fetchall()
    scratch.unlink()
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
        "gwr_mae_veh_h": float(row["gwr_mae_veh_h"]),
        "upper_decile_definition": (
            "per-cell upper decile of observed target over chronological test hours; "
            "bias = prediction minus observed"
        ),
        "upper_decile_threshold_veh_h": float(row["peak_observed_threshold_veh_h"]),
        "upper_decile_hours": int(row["peak_hours"]),
        "catboost_mae_upper_decile_veh_h": float(row["catboost_mae_peak_hours_veh_h"]),
        "catboost_bias_upper_decile_veh_h": float(row["catboost_bias_peak_hours_veh_h"]),
        "gwr_mae_upper_decile_veh_h": float(row["gwr_mae_peak_hours_veh_h"]),
        "gwr_bias_upper_decile_veh_h": float(row["gwr_bias_peak_hours_veh_h"]),
    }


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    sensor_rows = []
    with tempfile.TemporaryDirectory(prefix="madrid-moncloa-") as workdir:
        scratch = Path(workdir) / "measurements.csv"
        with duckdb.connect(config={
            "threads": 6,
            "memory_limit": "2GB",
            "temp_directory": str(Path(workdir) / "duckdb"),
        }) as db:
            for period, start, stop in PERIODS:
                coordinates, _ = sensor_coordinates_for_month(RAW_DIR, start.replace(day=1))
                sensor_ids = {
                    sensor_id for sensor_id, point in coordinates.items()
                    if h3.latlng_to_cell(*point, H3_RESOLUTION) == CELL
                }
                if not sensor_ids:
                    continue
                month_rows = read_raw_month(db, scratch, sensor_ids, start, stop)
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
