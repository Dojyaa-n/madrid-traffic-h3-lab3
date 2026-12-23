"""Первый этап лабораторной по Мадриду. Python 3.13, pandas 2.3.3 и h3 4.5.1.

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
from pathlib import Path
import tempfile
import zipfile

import h3
import numpy as np
import pandas as pd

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


def read_valid_measurements(raw_dir, start, stop):
    month = start.strftime("%Y-%m")
    archive_path = raw_dir / f"madrid_traffic_measurements_{month}.zip"
    with zipfile.ZipFile(archive_path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{archive_path.name}: expected exactly one CSV")
        with archive.open(members[0]) as source:
            frame = pd.read_csv(
                source,
                sep=";",
                usecols=["id", "fecha", "intensidad", "error"],
                dtype={"id": "int32", "intensidad": "float64", "error": "string"},
                parse_dates=["fecha"],
            )
    valid = frame.loc[
        frame["error"].eq("N")
        & frame["intensidad"].ge(0)
        & frame["fecha"].ge(start)
        & frame["fecha"].lt(stop),
        ["id", "fecha", "intensidad"],
    ].rename(columns={"id": "sensor_id"})
    return valid


def aggregate_month(raw_dir, start, stop):
    month = start.strftime("%Y-%m")
    sensors, current_sensors = sensor_coordinates_for_month(raw_dir, start)
    sensor_table = pd.DataFrame({
        "sensor_id": list(sensors),
        "h3_cell": [h3.latlng_to_cell(lat, lon, H3_RESOLUTION)
                    for lat, lon in sensors.values()],
        "from_previous_month": [sensor_id not in current_sensors for sensor_id in sensors],
    })

    valid = read_valid_measurements(raw_dir, start, stop)
    # Повторяющиеся метки одного датчика усредняются, затем считается час датчика.
    # Промежуточные значения квантуются до 12 знаков, как в прежней агрегации.
    intervals = (
        valid.groupby(["sensor_id", "fecha"], sort=False, as_index=False)
        .agg(interval_rate=("intensidad", "mean"),
             source_rows=("intensidad", "size"))
    )
    del valid
    intervals["hour_start"] = intervals["fecha"].dt.floor("h")
    intervals["interval_rate"] = round_half_away(intervals["interval_rate"], 12)
    sensor_hours = (
        intervals.groupby(["sensor_id", "hour_start"], sort=False, as_index=False)
        .agg(sensor_rate=("interval_rate", "mean"),
             interval_count=("interval_rate", "size"),
             source_rows=("source_rows", "sum"))
    )
    del intervals
    sensor_hours["sensor_rate"] = round_half_away(sensor_hours["sensor_rate"], 12)
    sensor_hours = sensor_hours.merge(sensor_table, on="sensor_id", how="left")
    matched_mask = sensor_hours["h3_cell"].notna()
    matched = int(sensor_hours.loc[matched_mask, "source_rows"].sum())
    carried = int(
        sensor_hours.loc[sensor_hours["from_previous_month"].fillna(False), "source_rows"].sum()
    )
    unmatched = int(sensor_hours.loc[~matched_mask, "source_rows"].sum())
    duplicates = int(
        (sensor_hours["source_rows"] - sensor_hours["interval_count"]).sum()
    )
    active = int(sensor_hours.loc[matched_mask, "sensor_id"].nunique())
    if not matched:
        raise ValueError(f"{month}: no valid observations matched sensor coordinates")

    cell_hours = (
        sensor_hours.loc[matched_mask]
        .groupby(["h3_cell", "hour_start"], sort=False, as_index=False)
        .agg(traffic_intensity_veh_h=("sensor_rate", "mean"),
             sensor_count=("sensor_id", "size"),
             interval_count=("interval_count", "sum"))
    )
    print(
        f"{month}: {active:,} sensors, {matched:,} matched valid rows, "
        f"{carried:,} used prior sensor coordinates, "
        f"{unmatched:,} without coordinates, {duplicates:,} repeated sensor timestamps",
        flush=True,
    )
    return cell_hours


def haversine_m(latitude, longitude, point):
    point_latitude, point_longitude = point
    lat1, lat2 = math.radians(latitude), math.radians(point_latitude)
    delta_lat = lat2 - lat1
    delta_lon = math.radians(point_longitude - longitude)
    a = math.sin(delta_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(min(1.0, a)))


def add_cell_distances(cell_hours, reference_path):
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

    rows = []
    for cell in sorted(cell_hours["h3_cell"].unique()):
        latitude, longitude = h3.cell_to_latlng(cell)
        nearest_distance, nearest_id = min(
            (haversine_m(latitude, longitude, point), point_id) for point_id, point in junctions
        )
        rows.append((
            cell, round(latitude, 8), round(longitude, 8),
            round(haversine_m(latitude, longitude, plaza[0]), 2),
            round(nearest_distance, 2), nearest_id,
        ))
    return pd.DataFrame(rows, columns=[
        "h3_cell", "cell_latitude", "cell_longitude",
        "distance_to_puerta_del_sol_m", "distance_to_m30_junction_m",
        "nearest_m30_junction_id",
    ])


def round_half_away(values, decimals):
    """Round half away from zero, matching decimal rounding semantics."""
    factor = 10.0 ** decimals
    array = np.asarray(values, dtype=np.float64)
    scaled = np.abs(array) * factor
    floored = np.floor(scaled + 0.5)
    rounded = np.sign(array) * floored / factor
    return rounded


def export_grid(cell_hours, cell_features, output_path, scratch_output):
    first_hour, period_end = MONTH_BOUNDARIES[0], MONTH_BOUNDARIES[-1]
    cell_list = cell_features["h3_cell"].tolist()
    hours = pd.date_range(first_hour, period_end, freq="h", inclusive="left")
    index = pd.MultiIndex.from_product(
        [cell_list, hours], names=["h3_cell", "hour_start"]
    ).to_frame(index=False)
    hourly_grid = (
        index
        .merge(cell_hours, on=["h3_cell", "hour_start"], how="left")
        .merge(cell_features, on="h3_cell", how="left")
    )
    hourly_grid["traffic_intensity_veh_h"] = round_half_away(
        hourly_grid["traffic_intensity_veh_h"], 6
    )
    hourly_grid["sensor_count"] = hourly_grid["sensor_count"].fillna(0).astype("int64")
    hourly_grid["interval_count"] = hourly_grid["interval_count"].fillna(0).astype("int64")
    hourly_grid["hour_start_madrid"] = (
        hourly_grid["hour_start"].dt.strftime("%Y-%m-%dT%H:%M:%S") + "+02:00"
    )
    hourly_grid = hourly_grid[[
        "h3_cell", "hour_start_madrid", "traffic_intensity_veh_h",
        "sensor_count", "interval_count", "cell_latitude", "cell_longitude",
        "distance_to_puerta_del_sol_m", "distance_to_m30_junction_m",
        "nearest_m30_junction_id",
    ]]

    rows, cells, distinct_hours = len(hourly_grid), hourly_grid["h3_cell"].nunique(), hourly_grid[
        "hour_start_madrid"
    ].nunique()
    missing = int(hourly_grid["traffic_intensity_veh_h"].isna().sum())
    expected_hours = (period_end - first_hour).days * 24
    if not cells or distinct_hours != expected_hours or rows != cells * expected_hours:
        raise ValueError("The hourly grid is incomplete or contains duplicate keys.")
    hourly_grid.to_csv(scratch_output, index=False, lineterminator="\n")
    scratch_output.replace(output_path)
    print(f"{cells:,} H3 cells x {distinct_hours:,} hours = {rows:,} rows, {missing:,} missing targets")
    print(output_path)


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    monthly_cells = [
        aggregate_month(RAW_DIR, start, stop)
        for start, stop in zip(MONTH_BOUNDARIES, MONTH_BOUNDARIES[1:])
    ]
    cell_hours = pd.concat(monthly_cells, ignore_index=True)
    cell_features = add_cell_distances(cell_hours, REFERENCE_DIR / POINTS_FILENAME)
    # Place the temporary export beside the result for an atomic replacement.
    with tempfile.TemporaryDirectory(dir=PROCESSED_DIR, prefix="madrid-grid-") as output_dir:
        export_grid(
            cell_hours, cell_features,
            PROCESSED_DIR / OUTPUT_FILENAME, Path(output_dir) / OUTPUT_FILENAME,
        )


if __name__ == "__main__":
    main()
