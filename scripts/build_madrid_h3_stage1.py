"""Первый этап лабораторной по Мадриду. Python 3.13, duckdb 1.4.4 и h3 4.5.1.

Запуск: py scripts/build_madrid_h3_stage1.py
Входные архивы, координаты датчиков и опорные точки читаются рядом со скриптом.
Результат: одна строка на пару H3-8 × час, для ячеек с валидными замерами
хотя бы один раз за квартал. Время начала часа дано в Europe/Madrid (UTC+02:00
на всём интервале). Пустые значения интенсивности означают отсутствие замеров.

intensidad — интенсивность за 15-минутный интервал, уже в авто/ч.
Средние вычисляются сначала по замерам одного датчика в часе, затем по датчикам
в ячейке с равным весом. Используются записи с error=N и intensidad >= 0.
Если ID отсутствует в справочнике своего месяца, берутся последние известные
координаты этого датчика из более раннего месяца. Расстояния вычисляются
по формуле Хаверсина от центра ячейки до площади и ближайшей точки съезда M-30.
Источники: https://datos.madrid.es/dataset/208627-0-transporte-ptomedida-historico
и https://datos.madrid.es/dataset/202468-0-intensidad-trafico
"""

import csv
from datetime import datetime
import math
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import duckdb
import h3

from project_paths import PROCESSED_DIR, RAW_DIR, REFERENCE_DIR


MONTH_BOUNDARIES = tuple(datetime(2024, month, 1) for month in range(4, 8))
H3_RESOLUTION = 8
EARTH_RADIUS_M = 6_371_008.8
OUTPUT_FILENAME = "madrid_h3_8_hourly_2024Q2.csv"
POINTS_FILENAME = "madrid_distance_reference_points.csv"


def load_sensor_coordinates(path):
    sensors = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for record in csv.DictReader(file, delimiter=";"):
            sensor_id = int(record["id"])
            if sensor_id in sensors:
                raise ValueError(f"{path.name}: repeated sensor ID {sensor_id}")
            latitude = float(record["latitud"])
            longitude = float(record["longitud"])
            sensors[sensor_id] = (latitude, longitude)
    if not sensors:
        raise ValueError(f"{path.name}: no sensor locations")
    return sensors


def sensor_coordinates_for_month(raw_dir, start):
    coordinates = {}
    for month in MONTH_BOUNDARIES[:-1]:
        path = raw_dir / f"madrid_traffic_sensor_locations_{month:%Y-%m}.csv"
        current = load_sensor_coordinates(path)
        coordinates.update(current)
        if month == start:
            return coordinates, current.keys()
    raise ValueError(f"Unsupported measurement month {start:%Y-%m}")


def aggregate_month(db, raw_dir, scratch, start, stop):
    month = start.strftime("%Y-%m")
    sensors, current_sensors = sensor_coordinates_for_month(raw_dir, start)
    archive_path = raw_dir / f"madrid_traffic_measurements_{month}.zip"
    with zipfile.ZipFile(archive_path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{archive_path.name}: expected exactly one CSV")
        with archive.open(members[0]) as source, scratch.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)

    db.execute("""
        CREATE OR REPLACE TEMP TABLE sensor_locations (
            sensor_id INTEGER PRIMARY KEY,
            h3_cell VARCHAR NOT NULL,
            from_previous_month BOOLEAN NOT NULL
        )
    """)
    db.executemany(
        "INSERT INTO sensor_locations VALUES (?, ?, ?)",
        [
            (sensor_id, h3.latlng_to_cell(*point, H3_RESOLUTION), sensor_id not in current_sensors)
            for sensor_id, point in sensors.items()
        ],
    )
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE sensor_hours AS
        WITH sensor_intervals AS (
            SELECT id AS sensor_id, fecha, avg(intensidad) AS interval_rate,
                   count(*) AS source_rows
            FROM read_csv(?, delim = ';', header = true, auto_detect = false,
                columns = {
                    'id': 'INTEGER', 'fecha': 'TIMESTAMP', 'tipo_elem': 'VARCHAR',
                    'intensidad': 'INTEGER', 'ocupacion': 'VARCHAR', 'carga': 'VARCHAR',
                    'vmed': 'VARCHAR', 'error': 'VARCHAR', 'periodo_integracion': 'VARCHAR'
                }
            )
            WHERE error = 'N' AND intensidad >= 0
                AND fecha >= ? AND fecha < ?
            GROUP BY id, fecha
        )
        SELECT s.h3_cell, i.sensor_id, date_trunc('hour', i.fecha) AS hour_start,
               avg(i.interval_rate::DECIMAL(20, 12)) AS sensor_rate, count(*) AS interval_count,
               sum(i.source_rows) AS source_rows, s.from_previous_month
        FROM sensor_intervals i
        LEFT JOIN sensor_locations s USING (sensor_id)
        GROUP BY s.h3_cell, i.sensor_id, hour_start, s.from_previous_month
        """,
        [str(scratch), start, stop],
    )
    scratch.unlink()
    matched, carried, unmatched, duplicates, active = db.execute("""
        SELECT coalesce(sum(source_rows) FILTER (WHERE h3_cell IS NOT NULL), 0),
               coalesce(sum(source_rows) FILTER (WHERE from_previous_month), 0),
               coalesce(sum(source_rows) FILTER (WHERE h3_cell IS NULL), 0),
               coalesce(sum(source_rows - interval_count), 0),
               count(DISTINCT sensor_id) FILTER (WHERE h3_cell IS NOT NULL)
        FROM sensor_hours
    """).fetchone()
    if not matched:
        raise ValueError(f"{month}: no valid observations matched sensor coordinates")

    db.execute("""
        INSERT INTO cell_hours
        SELECT h3_cell, hour_start, avg(sensor_rate::DECIMAL(20, 12)), count(*), sum(interval_count)
        FROM sensor_hours
        WHERE h3_cell IS NOT NULL
        GROUP BY h3_cell, hour_start
    """)
    print(
        f"{month}: {active:,} sensors, {matched:,} matched valid rows, "
        f"{carried:,} used prior sensor coordinates, "
        f"{unmatched:,} without coordinates, {duplicates:,} repeated sensor timestamps",
        flush=True,
    )


def haversine_m(latitude, longitude, point):
    point_latitude, point_longitude = point
    lat1, lat2 = math.radians(latitude), math.radians(point_latitude)
    delta_lat = lat2 - lat1
    delta_lon = math.radians(point_longitude - longitude)
    a = math.sin(delta_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(min(1.0, a)))


def add_cell_distances(db, reference_path):
    with reference_path.open(encoding="utf-8-sig", newline="") as file:
        features = list(csv.DictReader(file))
    plaza = []
    junctions = []
    for feature in features:
        coordinates = float(feature["latitude"]), float(feature["longitude"])
        if feature["kind"] == "puerta_del_sol":
            plaza.append(coordinates)
        elif feature["kind"] == "m30_junction":
            junctions.append((feature["reference_id"], coordinates))
    if len(plaza) != 1 or not junctions:
        raise ValueError("Reference data must have one plaza and at least one M-30 junction.")

    db.execute("""
        CREATE TEMP TABLE cell_features (
            h3_cell VARCHAR PRIMARY KEY, cell_latitude DOUBLE, cell_longitude DOUBLE,
            distance_to_puerta_del_sol_m DOUBLE, distance_to_m30_junction_m DOUBLE,
            nearest_m30_junction_id VARCHAR
        )
    """)
    rows = []
    for (cell,) in db.execute("SELECT DISTINCT h3_cell FROM cell_hours ORDER BY h3_cell").fetchall():
        latitude, longitude = h3.cell_to_latlng(cell)
        nearest_distance, nearest_id = min(
            (haversine_m(latitude, longitude, point), point_id) for point_id, point in junctions
        )
        rows.append((
            cell, round(latitude, 8), round(longitude, 8),
            round(haversine_m(latitude, longitude, plaza[0]), 2),
            round(nearest_distance, 2), nearest_id,
        ))
    db.executemany("INSERT INTO cell_features VALUES (?, ?, ?, ?, ?, ?)", rows)


def export_grid(db, output_path, scratch_output):
    first_hour, period_end = MONTH_BOUNDARIES[0], MONTH_BOUNDARIES[-1]
    db.execute(
        """
        CREATE TEMP TABLE hourly_grid AS
        SELECT
            f.h3_cell,
            strftime(t.hour_start, '%Y-%m-%dT%H:%M:%S') || '+02:00' AS hour_start_madrid,
            round(h.traffic_intensity_veh_h, 6) AS traffic_intensity_veh_h,
            coalesce(h.sensor_count, 0) AS sensor_count,
            coalesce(h.interval_count, 0) AS interval_count,
            f.cell_latitude, f.cell_longitude,
            f.distance_to_puerta_del_sol_m, f.distance_to_m30_junction_m,
            f.nearest_m30_junction_id
        FROM cell_features f
        CROSS JOIN generate_series(?::TIMESTAMP, ?::TIMESTAMP - INTERVAL 1 HOUR, INTERVAL 1 HOUR)
            AS t(hour_start)
        LEFT JOIN cell_hours h USING (h3_cell, hour_start)
        ORDER BY f.h3_cell, t.hour_start
        """,
        [first_hour, period_end],
    )
    rows, cells, hours, missing = db.execute("""
        SELECT count(*), count(DISTINCT h3_cell), count(DISTINCT hour_start_madrid),
               count(*) FILTER (WHERE traffic_intensity_veh_h IS NULL)
        FROM hourly_grid
    """).fetchone()
    expected_hours = (period_end - first_hour).days * 24
    if not cells or hours != expected_hours or rows != cells * expected_hours:
        raise ValueError("The hourly grid is incomplete or contains duplicate keys.")
    db.table("hourly_grid").write_csv(str(scratch_output), header=True)
    scratch_output.replace(output_path)
    print(f"{cells:,} H3 cells x {hours:,} hours = {rows:,} rows, {missing:,} missing targets")
    print(output_path)


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="madrid-stage1-") as temp_dir:
        scratch = Path(temp_dir)
        with duckdb.connect(config={
            "threads": min(os.cpu_count() or 1, 6),
            "memory_limit": "2GB",
            "temp_directory": str(scratch / "duckdb"),
        }) as db:
            db.execute("""
                CREATE TEMP TABLE cell_hours (
                    h3_cell VARCHAR, hour_start TIMESTAMP, traffic_intensity_veh_h DOUBLE,
                    sensor_count INTEGER, interval_count INTEGER, PRIMARY KEY (h3_cell, hour_start)
                )
            """)
            for start, stop in zip(MONTH_BOUNDARIES, MONTH_BOUNDARIES[1:]):
                aggregate_month(db, RAW_DIR, scratch / "measurements.csv", start, stop)
            add_cell_distances(db, REFERENCE_DIR / POINTS_FILENAME)
            # Place the temporary export beside the result for an atomic replacement.
            with tempfile.TemporaryDirectory(dir=PROCESSED_DIR, prefix="madrid-grid-") as output_dir:
                export_grid(db, PROCESSED_DIR / OUTPUT_FILENAME, Path(output_dir) / OUTPUT_FILENAME)


if __name__ == "__main__":
    main()
