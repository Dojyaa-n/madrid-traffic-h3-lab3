"""Описательные статистики автокорреляции и baseline-прогноз для отчёта.

Запуск: py build_madrid_baseline_stats.py. Читает
madrid_h3_8_hourly_features_2024Q2.csv и madrid_h3_8_hourly_2024Q2.csv,
сохраняет JSON с временной и пространственной корреляцией цели и метриками
простого прогноза «значение предыдущего часа».
"""

import json
from pathlib import Path
import tempfile

import duckdb
import h3


FEATURES_FILENAME = "madrid_h3_8_hourly_features_2024Q2.csv"
GRID_FILENAME = "madrid_h3_8_hourly_2024Q2.csv"
OUTPUT_FILENAME = "madrid_baseline_autocorrelation_stats_2024Q2.json"
CUTOFF = "2024-06-13T00:00:00+02:00"


def sql_path(path):
    return str(path).replace("\\", "/").replace("'", "''")


def temporal_stats(db, root):
    source = sql_path(root / FEATURES_FILENAME)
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
    persistence = db.execute("""
        WITH test AS (
            SELECT y, lag1 FROM features
            WHERE hour_start_madrid >= ?::TIMESTAMPTZ
              AND y IS NOT NULL AND lag1 IS NOT NULL
        )
        SELECT count(*) AS rows,
               sqrt(avg((lag1 - y) * (lag1 - y))) AS rmse_veh_h,
               avg(abs(lag1 - y)) AS mae_veh_h,
               var_samp(y) AS target_variance,
               1.0 - avg((lag1 - y) * (lag1 - y)) / var_samp(y) AS r2
        FROM test
    """, [CUTOFF]).fetchone()
    return {
        "scope": "chronological test, 2024-06-13..2024-06-30, measured targets",
        "rows": int(row[0]),
        "target_mean_veh_h": float(row[1]),
        "target_std_veh_h": float(row[2]),
        "corr_with_lag_1h": float(row[3]),
        "lag_1h_rows": int(row[4]),
        "corr_with_lag_24h": float(row[5]),
        "corr_with_lag_168h": float(row[6]),
        "persistence_lag_1h": {
            "rows": int(persistence[0]),
            "rmse_veh_h": float(persistence[1]),
            "mae_veh_h": float(persistence[2]),
            "r2": float(persistence[4]),
            "definition": "prediction equals observed intensity of the previous hour",
        },
    }


def spatial_stats(db, root):
    source = sql_path(root / GRID_FILENAME)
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
        "scope": "all measured Q2 2024 cell-hours; mean of measured ring-1 H3 neighbors at the same hour",
        "directed_neighbor_edges": len(edges),
        "rows": int(row[0]),
        "corr_with_ring1_neighbor_mean_same_hour": float(row[1]),
    }


def main():
    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="madrid-stats-") as workdir:
        with duckdb.connect(config={
            "threads": 6,
            "memory_limit": "2GB",
            "temp_directory": str(Path(workdir) / "duckdb"),
        }) as db:
            result = {
                "temporal": temporal_stats(db, root),
                "spatial": spatial_stats(db, root),
            }
    with tempfile.TemporaryDirectory(dir=root, prefix="madrid-stats-out-") as out_dir:
        target = Path(out_dir) / OUTPUT_FILENAME
        target.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        target.replace(root / OUTPUT_FILENAME)
    print(root / OUTPUT_FILENAME)


if __name__ == "__main__":
    main()
