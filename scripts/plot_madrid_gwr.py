"""Статические карты GWR: ошибки по ячейкам и локальный коэффициент лага 1 ч."""

import csv
import json
import math
from pathlib import Path
import tempfile

import h3
import matplotlib
import numpy as np
from shapely.geometry import Polygon, shape

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import PowerNorm, TwoSlopeNorm
from matplotlib.patches import Patch

from plot_madrid_stage4_errors import (
    add_city_labels, district_outlines, draw_context, draw_scale, fit_bounds,
    geometries, hexagon_coordinates, project,
)
from project_paths import MAPS_DIR, METRICS_DIR, REFERENCE_DIR


ERRORS_FILENAME = "madrid_stage4_errors_h3_8_2024Q2.csv"
COEFFICIENTS_FILENAME = "madrid_gwr_local_coefficients_2024Q2.csv"
ERROR_MAP_FILENAME = "madrid_gwr_error_map_h3_8.png"
COEFFICIENT_MAP_FILENAME = "madrid_gwr_lag1_coefficient_map_h3_8.png"
DISTRICTS_FILENAME = "madrid_district_boundaries.geojson"
COEFFICIENT_COLUMN = "coef_intensity_lag_1h"


def load_districts():
    raw = json.loads((REFERENCE_DIR / DISTRICTS_FILENAME).read_text(encoding="utf-8-sig"))
    return {
        item["properties"]["COD_DIS_TX"]: (item["properties"]["NOMBRE"], shape(item["geometry"]))
        for item in raw["features"]
    }


def read_rows(filename):
    with (METRICS_DIR / filename).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save_figure(fig, filename):
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MAPS_DIR, prefix="madrid-gwr-map-") as directory:
        temporary = Path(directory) / filename
        fig.savefig(temporary, dpi=220, facecolor=fig.get_facecolor())
        temporary.replace(MAPS_DIR / filename)
    plt.close(fig)
    print(MAPS_DIR / filename)


def draw_error_map():
    districts = load_districts()
    rows = read_rows(ERRORS_FILENAME)
    chronological = [row for row in rows if row["split"] == "chronological"]
    spatial = [row for row in rows if row["split"] == "spatial_carabanchel"]
    if not chronological or not spatial:
        raise ValueError("Both chronological and Carabanchel GWR errors are needed for the map.")
    city_cells = {row["h3_cell"] for row in chronological}
    spatial_cells = {row["h3_cell"] for row in spatial}
    polygons = {cell: project(hexagon_coordinates(cell)) for cell in city_cells | spatial_cells}
    carabanchel = districts["11"][1]
    buffer = [
        cell for cell in sorted(city_cells - spatial_cells)
        if carabanchel.intersects(Polygon(hexagon_coordinates(cell)))
    ]

    fig, (city_axis, spatial_axis) = plt.subplots(
        1, 2, figsize=(12.2, 7.3), dpi=220, gridspec_kw={"width_ratios": [1.05, 1]},
    )
    fig.patch.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.055, right=0.965, top=0.825, bottom=0.195, wspace=0.085)
    fig.text(0.055, 0.94, "Средняя абсолютная ошибка GWR",
             fontsize=25, color="#152c42", fontweight="semibold", va="center")
    fig.text(0.056, 0.895, "Мадрид · H3-8 · апрель–июнь 2024",
             fontsize=12, color="#526373", va="center")

    city_bounds = fit_bounds([polygons[cell] for cell in city_cells], padding_km=1.45)
    district_outline = [project(part.exterior.coords) for part in geometries(carabanchel)]
    spatial_bounds = fit_bounds(
        district_outline + [polygons[cell] for cell in spatial_cells | set(buffer)], padding_km=0.8,
    )
    draw_context(city_axis, districts, city_bounds)
    draw_context(spatial_axis, districts, spatial_bounds)
    city_axis.set_title("Хронологический тест · 13–30 июня", loc="left", pad=10,
                        color="#152c42", fontweight="medium", fontsize=14)
    spatial_axis.set_title("Пространственный тест · Карабанчель", loc="left", pad=10,
                           color="#152c42", fontweight="medium", fontsize=14)
    spatial_axis.add_collection(PolyCollection(
        [polygons[cell] for cell in buffer], facecolors="#e6eaee", edgecolors="#fafbfc",
        linewidths=0.5, zorder=2,
    ))
    spatial_axis.add_collection(LineCollection(
        district_outline, colors="#344b60", linewidths=1.1, zorder=5,
    ))

    vmax = 25 * math.ceil(max(float(row["gwr_mae_veh_h"])
                            for row in chronological + spatial) / 25)
    palette = matplotlib.colormaps["YlOrRd"]
    color_scale = PowerNorm(gamma=0.76, vmin=0.0, vmax=vmax)

    def plot_cells(axis, split_rows):
        values = np.array([float(row["gwr_mae_veh_h"]) for row in split_rows])
        colored = PolyCollection(
            [polygons[row["h3_cell"]] for row in split_rows],
            array=values, cmap=palette, norm=color_scale,
            edgecolors="#ffffff", linewidths=0.38, zorder=3,
        )
        axis.add_collection(colored)
        return colored

    bar_handle = plot_cells(city_axis, chronological)
    plot_cells(spatial_axis, spatial)
    add_city_labels(city_axis, districts)

    def label_peak(axis, row, position, label_district=True):
        polygon = polygons[row["h3_cell"]]
        center = polygon.mean(axis=0)
        axis.add_collection(PolyCollection(
            [polygon], facecolors="none", edgecolors="#182a3a", linewidths=1.6, zorder=6,
        ))
        rounded = f"{float(row['gwr_mae_veh_h']):.0f} авто/ч"
        text = f"{row['district']}\n{rounded}" if label_district and row["district"] else rounded
        axis.annotate(
            text, xy=center, xycoords="data", xytext=position, textcoords="axes fraction",
            ha="right" if position[0] > 0.5 else "left", va="center",
            color="#152c42", fontsize=9.4, fontweight="medium", linespacing=1.28,
            arrowprops={"arrowstyle": "-", "color": "#344a5f", "linewidth": 0.8, "shrinkA": 1.5},
            bbox={"facecolor": "#ffffff", "alpha": 0.95, "edgecolor": "none", "pad": 3.2},
            zorder=8,
        )

    worst_city = max(chronological, key=lambda row: float(row["gwr_mae_veh_h"]))
    worst_spatial = max(spatial, key=lambda row: float(row["gwr_mae_veh_h"]))
    label_peak(city_axis, worst_city, (0.04, 0.44))
    label_peak(spatial_axis, worst_spatial, (0.95, 0.88), label_district=False)
    draw_scale(city_axis, 5)
    draw_scale(spatial_axis, 2)
    spatial_axis.legend(
        handles=[Patch(facecolor="#e6eaee", edgecolor="none", label="Пограничные ячейки")],
        loc="lower right", fontsize=8.5, frameon=False,
    )
    cax = fig.add_axes((0.230, 0.105, 0.54, 0.023))
    colorbar = fig.colorbar(bar_handle, cax=cax, orientation="horizontal")
    colorbar.set_label("MAE, авто/ч", fontsize=10.4, color="#24364a")
    colorbar.ax.tick_params(axis="x", colors="#465868", labelsize=9, length=3)
    colorbar.outline.set_visible(False)
    fig.text(0.055, 0.037, "Границы районов · Ayuntamiento de Madrid", fontsize=9, color="#526373")
    save_figure(fig, ERROR_MAP_FILENAME)


def draw_coefficient_map():
    districts = load_districts()
    rows = [
        row for row in read_rows(COEFFICIENTS_FILENAME)
        if row["split"] == "chronological"
    ]
    if not rows or COEFFICIENT_COLUMN not in rows[0]:
        raise ValueError("Chronological GWR local coefficients are required for the map.")
    cells = {row["h3_cell"] for row in rows}
    polygons = {cell: project(hexagon_coordinates(cell)) for cell in cells}
    values = np.array([float(row[COEFFICIENT_COLUMN]) for row in rows])
    limit = max(abs(values.min()), abs(values.max()))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    palette = matplotlib.colormaps["RdBu_r"]

    fig, axis = plt.subplots(figsize=(10.4, 8.3), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.065, right=0.95, top=0.825, bottom=0.18)
    fig.text(0.07, 0.94, "Локальный коэффициент лага 1 ч · GWR",
             fontsize=24, color="#152c42", fontweight="semibold", va="center")
    bandwidth = float(rows[0]["bandwidth_km"])
    fig.text(0.071, 0.895,
             f"Хронологический тест · гауссово ядро, ширина {bandwidth:g} км",
             fontsize=12, color="#526373", va="center")
    bounds = fit_bounds([polygons[cell] for cell in cells], padding_km=1.45)
    draw_context(axis, districts, bounds)
    colored = PolyCollection(
        [polygons[row["h3_cell"]] for row in rows],
        array=values, cmap=palette, norm=norm,
        edgecolors="#ffffff", linewidths=0.38, zorder=3,
    )
    axis.add_collection(colored)
    add_city_labels(axis, districts)
    draw_scale(axis, 5)
    cax = fig.add_axes((0.23, 0.105, 0.54, 0.024))
    colorbar = fig.colorbar(colored, cax=cax, orientation="horizontal")
    colorbar.set_label("Стандартизированный коэффициент", fontsize=11, color="#24364a")
    colorbar.ax.tick_params(axis="x", colors="#465868", labelsize=9, length=3)
    colorbar.outline.set_visible(False)
    fig.text(0.07, 0.037,
             "Локальная регрессия по центрам ячеек H3-8 · знак и масштаб зависят от ядра",
             fontsize=9, color="#526373")
    save_figure(fig, COEFFICIENT_MAP_FILENAME)


def main():
    draw_error_map()
    draw_coefficient_map()


if __name__ == "__main__":
    main()
