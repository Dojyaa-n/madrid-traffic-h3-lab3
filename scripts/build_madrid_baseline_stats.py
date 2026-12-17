"""Описательные статистики автокорреляции и baseline-прогноз для отчёта.

Запуск: py scripts/build_madrid_baseline_stats.py. Читает
madrid_h3_8_hourly_features_2024Q2.csv и madrid_h3_8_hourly_2024Q2.csv,
сохраняет JSON с временной и пространственной корреляцией цели и метриками
наивных прогнозов по предыдущему часу и тому же часу предыдущей недели.
"""

import json
from pathlib import Path
import tempfile

import duckdb
import h3

from project_paths import METRICS_DIR, PROCESSED_DIR


FEATURES_FILENAME = "madrid_h3_8_hourly_features_2024Q2.csv"
GRID_FILENAME = "madrid_h3_8_hourly_2024Q2.csv"
OUTPUT_FILENAME = "madrid_baseline_autocorrelation_stats_2024Q2.json"
CUTOFF = "2024-06-13T00:00:00+02:00"


def sql_path(path):
    return str(path).replace("\\", "/").replace("'", "''")


def temporal_stats(db):
    source = sql_path(PROCESSED_DIR / FEATURES_FILENAME)
    db.execute(f"""
        CREATE TEMP TABLE features AS
        SELECT h3_cell, hour_start_madrid,
               traffic_intensity_veh_h AS y,
               intensity_lag_1h AS lag1,
               intensity_lag_24h AS lag24,
               intensity_lag_168h AS lag168
        FROM read_csv('{source}', header = true, auto_detect = true)
    """)
    row = db.execute("""
        SELECT count(*) AS rows,
               avg(y) AS target_mean,
               stddev_samp(y) AS target_std,
               corr(y, lag1) AS corr_lag_1h,
               count(y) FILTER (WHERE lag1 IS NOT NULL) AS lag1_rows,
               corr(y, lag24) AS corr_lag_24h,
               corr(y, lag168) AS corr_lag_168h
        FROM features
        WHERE hour_start_madrid >= ?::TIMESTAMPTZ AND y IS NOT NULL
    """, [CUTOFF]).fetchone()
    baselines = {}
    for name, predictor, definition in (
        ("persistence_lag_1h", "coalesce(lag1, train_mean)",
         "previous hour, or the training target mean if the lag is missing"),
        ("seasonal_naive_lag_168h", "coalesce(lag168, lag24, lag1, train_mean)",
         "same hour last week; fallback to yesterday, previous hour, then training target mean"),
    ):
        n_rows, rmse, mae, r2 = db.execute(f"""
            WITH train AS (
                SELECT avg(y) AS train_mean FROM features
                WHERE hour_start_madrid < ?::TIMESTAMPTZ
            ), test AS (
                SELECT y, {predictor} - y AS error FROM features CROSS JOIN train
                WHERE hour_start_madrid >= ?::TIMESTAMPTZ AND y IS NOT NULL
            )
            SELECT count(error), sqrt(avg(error * error)), avg(abs(error)),
                   1.0 - avg(error * error) / var_pop(y)
            FROM test
        """, [CUTOFF, CUTOFF]).fetchone()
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


def spatial_stats(db):
    source = sql_path(PROCESSED_DIR / GRID_FILENAME)
    db.execute(f"""
        CREATE TEMP TABLE grid AS
        SELECT h3_cell, hour_start_madrid,
               TRY_CAST(traffic_intensity_veh_h AS DOUBLE) AS y
        FROM read_csv('{source}', header = true, auto_detect = true)
    """)
    cells = [row[0] for row in db.execute(
        "SELECT DISTINCT h3_cell FROM grid ORDER BY h3_cell"
    ).fetchall()]
    cell_set = set(cells)
    edges = []
    for cell in cells:
        for neighbor in h3.grid_ring(cell, 1):
            if neighbor in cell_set:
                edges.append((cell, neighbor))
    db.execute("CREATE TEMP TABLE edges (cell VARCHAR, neighbor VARCHAR)")
    db.executemany("INSERT INTO edges VALUES (?, ?)", edges)
    row = db.execute("""
        WITH neighbor_mean AS (
            SELECT e.cell, g.hour_start_madrid,
                   avg(g.y) AS neighbor_mean
            FROM edges e
            JOIN grid g ON g.h3_cell = e.neighbor
            WHERE g.y IS NOT NULL
            GROUP BY e.cell, g.hour_start_madrid
        )
        SELECT count(*) AS rows, corr(g.y, nb.neighbor_mean) AS corr_same_hour
        FROM grid g
        JOIN neighbor_mean nb
          ON nb.cell = g.h3_cell AND nb.hour_start_madrid = g.hour_start_madrid
        WHERE g.y IS NOT NULL
    """).fetchone()
    return {
        "scope": "Q2 2024 cell-hours with a measured target and at least one measured ring-1 neighbor at the same hour",
        "directed_neighbor_edges": len(edges),
        "rows": int(row[0]),
        "corr_with_ring1_neighbor_mean_same_hour": float(row[1]),
    }


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="madrid-stats-") as workdir:
        with duckdb.connect(config={
            "threads": 6,
            "memory_limit": "2GB",
            "temp_directory": str(Path(workdir) / "duckdb"),
        }) as db:
            result = {
                "temporal": temporal_stats(db),
                "spatial": spatial_stats(db),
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
