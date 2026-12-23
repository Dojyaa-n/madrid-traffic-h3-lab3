"""Подготовить сравнение H3 на майских данных и карту целевой переменной."""

import csv
from datetime import datetime
import json
import math
import tempfile
import zipfile
from pathlib import Path
from statistics import median

import h3
import matplotlib
import numpy as np
import pandas as pd
from shapely.geometry import shape

from build_madrid_h3_stage1 import sensor_coordinates_for_month
from plot_madrid_stage4_errors import (
    DISTRICTS_FILENAME, add_city_labels, draw_context, draw_scale, fit_bounds,
    hexagon_coordinates, project,
)

from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import PowerNorm

from project_paths import MAPS_DIR, METRICS_DIR, PROCESSED_DIR, RAW_DIR, REFERENCE_DIR


COMPARISON_FILENAME = "madrid_h3_resolution_comparison_may_2024.csv"
INTENSITY_FILENAME = "madrid_intensity_map_h3_8.png"
COMPARISON_START = datetime(2024, 5, 1)
COMPARISON_END = datetime(2024, 6, 1)
TARGET = "traffic_intensity_veh_h"


def compare_resolutions():
    archive_path = RAW_DIR / f"madrid_traffic_measurements_{COMPARISON_START:%Y-%m}.zip"
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open(f"{COMPARISON_START:%m-%Y}.csv") as source:
            frame = pd.read_csv(
                source, sep=";",
                usecols=["id", "fecha", "intensidad", "error"],
                dtype={"id": "int32", "intensidad": "float64", "error": "string"},
                parse_dates=["fecha"],
            )
    valid = frame.loc[
        frame["error"].eq("N")
        & frame["intensidad"].ge(0)
        & frame["fecha"].ge(COMPARISON_START)
        & frame["fecha"].lt(COMPARISON_END),
        ["id", "fecha"],
    ].copy()
    valid["hour_start"] = valid["fecha"].dt.floor("h")
    sensor_hours = (
        valid[["id", "hour_start"]]
        .drop_duplicates()
        .rename(columns={"id": "sensor_id"})
    )
    coordinates, _ = sensor_coordinates_for_month(RAW_DIR, COMPARISON_START)
    active = {int(sensor) for sensor in sensor_hours["sensor_id"].unique()}
    if not active <= coordinates.keys():
        raise ValueError("The comparison period has observations without matching sensor coordinates.")

    period_hours = (COMPARISON_END - COMPARISON_START).days * 24
    results = []
    for level in (7, 8, 9):
        mapping = {
            sensor: h3.latlng_to_cell(*coordinates[sensor], level)
            for sensor in sorted(active)
        }
        table = sensor_hours.assign(cell=sensor_hours["sensor_id"].map(mapping))
        grouped = table.groupby("cell").agg(
            sensor_count=("sensor_id", "nunique"),
            hour_count=("hour_start", "nunique"),
        )
        cells = set(grouped.index)
        both_rings = sum(
            all(cells.intersection(h3.grid_ring(cell, order)) for order in (1, 2))
            for cell in cells
        )
        results.append({
            "h3_resolution": level,
            "global_mean_hexagon_area_km2": round(h3.average_hexagon_area(level, unit="km^2"), 6),
            "active_sensors": len(active),
            "observed_cells": len(cells),
            "median_active_sensors_per_cell": median(
                int(count) for count in grouped["sensor_count"]
            ),
            "observed_cell_hours_pct": round(
                100 * int(grouped["hour_count"].sum()) / (len(cells) * period_hours), 4
            ),
            "cells_with_both_neighbor_rings_pct": round(100 * both_rings / len(cells), 4),
        })
    return results


def draw_intensity(output):
    raw = json.loads((REFERENCE_DIR / DISTRICTS_FILENAME).read_text(encoding="utf-8"))
    districts = {
        feature["properties"]["COD_DIS_TX"]: (feature["properties"]["NOMBRE"], shape(feature["geometry"]))
        for feature in raw["features"]
    }
    frame = pd.read_csv(
        PROCESSED_DIR / "madrid_h3_8_hourly_2024Q2.csv",
        usecols=["h3_cell", TARGET],
        dtype={"h3_cell": "string"},
    )
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    grouped = (
        frame.dropna(subset=[TARGET])
        .groupby("h3_cell", sort=True)[TARGET]
        .mean()
    )
    polygons = [project(hexagon_coordinates(cell)) for cell in grouped.index]
    values = grouped.to_numpy(dtype=float)
    vmax = 100 * math.ceil(values.max() / 100)

    fig, axis = plt.subplots(figsize=(11.2, 8.3), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.07, right=0.95, top=0.825, bottom=0.18)
    fig.text(0.08, 0.94, "Интенсивность движения в Мадриде",
             fontsize=25, color="#152c42", fontweight="semibold", va="center")
    fig.text(0.08, 0.895, "H3-8 · апрель–июнь 2024 · среднее по измеренным часам",
             fontsize=12, color="#526373", va="center")
    draw_context(axis, districts, fit_bounds(polygons, padding_km=1.45))
    colors = PolyCollection(
        polygons, array=values, cmap=matplotlib.colormaps["YlGnBu"],
        norm=PowerNorm(gamma=0.7, vmin=0.0, vmax=vmax),
        edgecolors="#ffffff", linewidths=0.36, zorder=3,
    )
    axis.add_collection(colors)
    add_city_labels(axis, districts)
    draw_scale(axis, 5)

    cax = fig.add_axes((0.23, 0.105, 0.54, 0.024))
    bar = fig.colorbar(colors, cax=cax, orientation="horizontal")
    bar.set_label("Средняя интенсивность, авто/ч на датчик", fontsize=11, color="#24364a")
    bar.ax.tick_params(axis="x", colors="#465868", labelsize=9, length=3)
    bar.outline.set_visible(False)
    fig.text(0.08, 0.037, "Границы районов и дорожные измерения · Ayuntamiento de Madrid",
             fontsize=9, color="#526373")
    fig.savefig(output, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    comparison = compare_resolutions()
    with tempfile.TemporaryDirectory(dir=METRICS_DIR, prefix="madrid-report-assets-") as output_dir:
        out = Path(output_dir)
        with (out / COMPARISON_FILENAME).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(comparison[0]))
            writer.writeheader()
            writer.writerows(comparison)
        draw_intensity(out / INTENSITY_FILENAME)
        for destination in (METRICS_DIR / COMPARISON_FILENAME, MAPS_DIR / INTENSITY_FILENAME):
            (out / destination.name).replace(destination)
    for row in comparison:
        print(row)


if __name__ == "__main__":
    main()
