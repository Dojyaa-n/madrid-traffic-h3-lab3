"""Пространственно-временные признаки для почасового прогноза в Мадриде.

Запуск — py scripts/build_madrid_h3_stage2.py. Требуются duckdb 1.4.4 и h3 4.5.1.
Строка с временем t прогнозирует интенсивность часа [t, t+1). Измерения
до t считаются доступными к началу этого часа. Календарь в местном времени.
Лаги и соседи используют абсолютное время с часовым шагом.

Скользящее окно охватывает часы [t-w, t). Признак появляется после w часов
истории. Пропущенные измерения внутри окна не участвуют в среднем, выборочное
стандартное отклонение требует двух измерений. Для соседей берётся среднее
по ячейкам с наблюдением в t-1 отдельно на сеточном расстоянии 1 и 2.

traffic_intensity_veh_h — целевая переменная. Для пространственной валидации
можно скрыть history_intensity_veh_h в отложенных ячейках до build_features:
эта колонка служит единственным источником измерений для признаков.
"""

import os
from pathlib import Path
import tempfile

import duckdb
import h3

from project_paths import PROCESSED_DIR


INPUT_FILENAME = "madrid_h3_8_hourly_2024Q2.csv"
OUTPUT_FILENAME = "madrid_h3_8_hourly_features_2024Q2.csv"
LAG_HOURS = (1, 24, 168)
WINDOW_HOURS = (3, 24, 168)


def load_hourly_grid(db, path):
    db.execute(
        """
        CREATE TEMP TABLE hourly_grid AS
        SELECT h3_cell, hour_start_madrid,
            cast(hour_start_madrid AS TIMESTAMPTZ) AS hour_utc,
            cast(left(hour_start_madrid, 19) AS TIMESTAMP) AS local_time,
            traffic_intensity_veh_h,
            traffic_intensity_veh_h AS history_intensity_veh_h,
            cell_latitude, cell_longitude,
            distance_to_puerta_del_sol_m, distance_to_m30_junction_m,
            nearest_m30_junction_id
        FROM read_csv(?, header = true, types = {
            'h3_cell': 'VARCHAR', 'hour_start_madrid': 'VARCHAR',
            'traffic_intensity_veh_h': 'DOUBLE'
        })
        """,
        [str(path)],
    )
    rows, cells, hours, keys, span, invalid_hours = db.execute("""
        SELECT count(*), count(DISTINCT h3_cell), count(DISTINCT hour_utc),
            count(DISTINCT (h3_cell, hour_utc)),
            1 + (max(epoch(hour_utc)) - min(epoch(hour_utc))) / 3600,
            count(*) FILTER (WHERE hour_utc IS NULL OR epoch(hour_utc) % 3600 <> 0)
        FROM hourly_grid
    """).fetchone()
    if not rows or rows != keys or rows != cells * hours or hours != span or invalid_hours:
        raise ValueError("Stage 1 must contain exactly one row per H3 cell and consecutive hour.")
    return rows, cells, hours


def build_temporal_features(db):
    columns = [
        f"lag(history_intensity_veh_h, {lag}) OVER cell_time AS intensity_lag_{lag}h"
        for lag in LAG_HOURS
    ]
    order = "PARTITION BY h3_cell ORDER BY hour_utc"
    windows = [f"cell_time AS ({order})"]
    for hours in WINDOW_HOURS:
        window = f"history_{hours}h"
        windows.append(f"{window} AS ({order} ROWS BETWEEN {hours} PRECEDING AND 1 PRECEDING)")
        for statistic, function in (("mean", "avg"), ("std", "stddev_samp")):
            columns.append(
                f"CASE WHEN count(*) OVER {window} = {hours} THEN "
                f"round({function}(history_intensity_veh_h) OVER {window}, 8) END "
                f"AS intensity_{statistic}_prev_{hours}h"
            )
    history_columns = ",\n            ".join(columns)
    window_definitions = ",\n            ".join(windows)

    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE temporal_features AS
        WITH calendar AS (
            SELECT *, hour(local_time) AS hour_of_day,
                isodow(local_time) - 1 AS day_of_week, month(local_time) AS month
            FROM hourly_grid
        )
        SELECT h3_cell, hour_start_madrid, hour_utc, traffic_intensity_veh_h,
            cell_latitude, cell_longitude,
            distance_to_puerta_del_sol_m, distance_to_m30_junction_m,
            nearest_m30_junction_id,
            hour_of_day, day_of_week, month,
            round(sin(2 * pi() * hour_of_day / 24), 10) AS hour_sin,
            round(cos(2 * pi() * hour_of_day / 24), 10) AS hour_cos,
            round(sin(2 * pi() * day_of_week / 7), 10) AS day_of_week_sin,
            round(cos(2 * pi() * day_of_week / 7), 10) AS day_of_week_cos,
            round(sin(2 * pi() * (month - 1) / 12), 10) AS month_sin,
            round(cos(2 * pi() * (month - 1) / 12), 10) AS month_cos,
            {history_columns}
        FROM calendar
        WINDOW {window_definitions}
    """)


def build_neighbor_features(db):
    cells = {cell for (cell,) in db.execute("SELECT DISTINCT h3_cell FROM hourly_grid").fetchall()}
    if not all(h3.is_valid_cell(cell) and h3.get_resolution(cell) == 8 for cell in cells):
        raise ValueError("Expected spatial indexes at H3 resolution 8.")
    edges = [
        (cell, neighbor, ring)
        for cell in sorted(cells)
        for ring in (1, 2)
        for neighbor in sorted(cells.intersection(h3.grid_ring(cell, ring)))
    ]
    db.execute("""
        CREATE OR REPLACE TEMP TABLE neighbor_edges (
            h3_cell VARCHAR, neighbor_cell VARCHAR, ring INTEGER,
            PRIMARY KEY (h3_cell, neighbor_cell)
        )
    """)
    if edges:
        db.executemany("INSERT INTO neighbor_edges VALUES (?, ?, ?)", edges)

    # Stage 1 exports six decimal places. Sum at that precision before dividing.
    db.execute("""
        CREATE OR REPLACE TEMP TABLE neighbor_features AS
        SELECT e.h3_cell, h.hour_utc + INTERVAL 1 HOUR AS hour_utc,
            round(avg(h.history_intensity_veh_h::DECIMAL(18, 6)) FILTER (WHERE e.ring = 1), 8)
                AS intensity_h3_ring1_lag_1h,
            round(avg(h.history_intensity_veh_h::DECIMAL(18, 6)) FILTER (WHERE e.ring = 2), 8)
                AS intensity_h3_ring2_lag_1h
        FROM neighbor_edges e
        JOIN hourly_grid h ON h.h3_cell = e.neighbor_cell
        WHERE h.history_intensity_veh_h IS NOT NULL
        GROUP BY e.h3_cell, h.hour_utc
    """)


def build_features(db):
    build_temporal_features(db)
    build_neighbor_features(db)
    db.execute("""
        CREATE OR REPLACE TEMP VIEW feature_grid AS
        SELECT t.* EXCLUDE (hour_utc),
            n.intensity_h3_ring1_lag_1h, n.intensity_h3_ring2_lag_1h
        FROM temporal_features t
        LEFT JOIN neighbor_features n USING (h3_cell, hour_utc)
        ORDER BY t.h3_cell, t.hour_utc
    """)


def main():
    with tempfile.TemporaryDirectory(prefix="madrid-stage2-") as scratch:
        with duckdb.connect(config={
            "threads": min(os.cpu_count() or 1, 6),
            "memory_limit": "2GB",
            "temp_directory": str(Path(scratch) / "duckdb"),
        }) as db:
            rows, cells, hours = load_hourly_grid(db, PROCESSED_DIR / INPUT_FILENAME)
            build_features(db)
            with tempfile.TemporaryDirectory(dir=PROCESSED_DIR, prefix="madrid-features-") as output_dir:
                temporary_output = Path(output_dir) / OUTPUT_FILENAME
                db.table("feature_grid").write_csv(str(temporary_output), header=True)
                temporary_output.replace(PROCESSED_DIR / OUTPUT_FILENAME)
    print(f"{cells:,} H3 cells x {hours:,} hours = {rows:,} rows")
    print(PROCESSED_DIR / OUTPUT_FILENAME)


if __name__ == "__main__":
    main()
