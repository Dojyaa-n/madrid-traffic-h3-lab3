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

import duckdb

import build_madrid_h3_stage2 as stage2

from project_paths import METRICS_DIR, PROCESSED_DIR


OUTPUT_FILENAME = "madrid_temporal_leakage_test_2024Q2.json"
CUTOFF_LOCAL = "2024-06-13T00:00:00+02:00"
PERTURBATION_SQL = "100000.0 - coalesce({column}, 0.0)"


def snapshot_features(db, table_name, expected_rows):
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE {table_name} AS
        SELECT g.hour_utc, f.*
        FROM feature_grid f
        LEFT JOIN hourly_grid g ON g.h3_cell = f.h3_cell
            AND g.hour_start_madrid = f.hour_start_madrid
    """)
    rows, matched_rows, keys = db.execute(f"""
        SELECT count(*), count(hour_utc), count(DISTINCT (h3_cell, hour_utc))
        FROM {table_name}
    """).fetchone()
    if (rows, matched_rows, keys) != (expected_rows, expected_rows, expected_rows):
        raise ValueError(f"{table_name}: expected one feature row per grid cell and hour.")


def drop_feature_objects(db):
    db.execute("DROP VIEW feature_grid")
    db.execute("DROP TABLE temporal_features")
    db.execute("DROP TABLE neighbor_features")
    db.execute("DROP TABLE neighbor_edges")


def count_differences(db, columns, cutoff):
    before = ", ".join(f"b.{column}" for column in columns)
    after = ", ".join(f"a.{column}" for column in columns)
    mismatches_before, mismatches_after, missing_keys = db.execute(f"""
        SELECT count(*) FILTER (WHERE hour_utc <= ?::TIMESTAMPTZ),
               count(*) FILTER (WHERE hour_utc > ?::TIMESTAMPTZ),
               count(*) FILTER (WHERE b.h3_cell IS NULL OR a.h3_cell IS NULL)
        FROM features_before b FULL OUTER JOIN features_after a
        USING (h3_cell, hour_utc, hour_start_madrid)
        WHERE b.h3_cell IS NULL OR a.h3_cell IS NULL
           OR row({before}) IS DISTINCT FROM row({after})
    """, [cutoff, cutoff]).fetchone()
    if missing_keys:
        raise ValueError("The grid keys changed after the temporal perturbation.")
    return mismatches_before, mismatches_after


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="madrid-leakage-") as workdir:
        with duckdb.connect(config={
            "threads": 6,
            "memory_limit": "2GB",
            "temp_directory": str(Path(workdir) / "duckdb"),
        }) as db:
            rows, cells, hours = stage2.load_hourly_grid(db, PROCESSED_DIR / stage2.INPUT_FILENAME)
            stage2.build_features(db)
            snapshot_features(db, "features_before", rows)
            columns = [
                row[0] for row in db.execute(
                    "DESCRIBE features_before"
                ).fetchall()
                if row[0] not in ("h3_cell", "hour_start_madrid", "hour_utc", "traffic_intensity_veh_h")
            ]
            before_rows = db.execute(
                "SELECT count(*) FROM features_before WHERE hour_utc <= ?::TIMESTAMPTZ",
                [CUTOFF_LOCAL],
            ).fetchone()[0]
            after_rows = db.execute(
                "SELECT count(*) FROM features_before WHERE hour_utc > ?::TIMESTAMPTZ",
                [CUTOFF_LOCAL],
            ).fetchone()[0]
            if not before_rows or not after_rows:
                raise ValueError("Cutoff must split the feature grid into nonempty parts.")

            db.execute(f"""
                UPDATE hourly_grid SET
                    traffic_intensity_veh_h = CASE
                        WHEN hour_utc >= ?::TIMESTAMPTZ
                        THEN {PERTURBATION_SQL.format(column='traffic_intensity_veh_h')}
                        ELSE traffic_intensity_veh_h END,
                    history_intensity_veh_h = CASE
                        WHEN hour_utc >= ?::TIMESTAMPTZ
                        THEN {PERTURBATION_SQL.format(column='history_intensity_veh_h')}
                        ELSE history_intensity_veh_h END
            """, [CUTOFF_LOCAL, CUTOFF_LOCAL])
            drop_feature_objects(db)
            stage2.build_features(db)
            snapshot_features(db, "features_after", rows)

            mismatches_before, mismatches_after = count_differences(db, columns, CUTOFF_LOCAL)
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
