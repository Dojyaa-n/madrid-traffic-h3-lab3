"""Карта средней абсолютной ошибки CatBoost по ячейкам H3-8."""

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
from matplotlib.colors import PowerNorm
from matplotlib.patches import Patch

from project_paths import MAPS_DIR, METRICS_DIR, REFERENCE_DIR


MAP_FILENAME = "madrid_stage4_error_map_h3_8.png"
ERRORS_FILENAME = "madrid_stage4_errors_h3_8_2024Q2.csv"
DISTRICTS_FILENAME = "madrid_district_boundaries.geojson"
LON_ORIGIN, LAT_ORIGIN = -3.70, 40.41
KM_PER_DEGREE_LAT = 111.195
KM_PER_DEGREE_LON = KM_PER_DEGREE_LAT * math.cos(math.radians(LAT_ORIGIN))


def project(coordinates):
    points = np.asarray(coordinates, dtype=float)
    return np.column_stack((
        (points[:, 0] - LON_ORIGIN) * KM_PER_DEGREE_LON,
        (points[:, 1] - LAT_ORIGIN) * KM_PER_DEGREE_LAT,
    ))


def hexagon_coordinates(cell):
    return [(longitude, latitude) for latitude, longitude in h3.cell_to_boundary(cell)]


def geometries(polygon):
    return (polygon,) if polygon.geom_type == "Polygon" else polygon.geoms


def district_outlines(districts):
    return [
        project(ring.coords)
        for _, polygon in districts.values()
        for part in geometries(polygon)
        for ring in (part.exterior, *part.interiors)
    ]


def fit_bounds(values, padding_km):
    points = np.concatenate(values)
    lower, upper = points.min(axis=0) - padding_km, points.max(axis=0) + padding_km
    return (lower[0], upper[0]), (lower[1], upper[1])


def draw_context(axis, districts, bounds):
    axis.set_aspect("equal")
    axis.set_xlim(bounds[0])
    axis.set_ylim(bounds[1])
    axis.set_facecolor("#f6f7f8")
    axis.set_xticks([])
    axis.set_yticks([])
    for boundary in axis.spines.values():
        boundary.set_color("#dce2e7")
    axis.add_collection(LineCollection(district_outlines(districts), colors="#7a8996",
                                      linewidths=0.65, alpha=0.62, zorder=4))


def plot_cells(axis, rows, polygons, color_scale, palette):
    values = np.array([float(row["catboost_mae_veh_h"]) for row in rows])
    colored = PolyCollection(
        [polygons[row["h3_cell"]] for row in rows],
        array=values, cmap=palette, norm=color_scale,
        edgecolors="#ffffff", linewidths=0.38, zorder=3,
    )
    axis.add_collection(colored)
    return colored


def draw_scale(axis, length):
    xlo, xhi = axis.get_xlim()
    ylo, yhi = axis.get_ylim()
    x = xlo + (xhi - xlo) * 0.045
    y = ylo + (yhi - ylo) * 0.073
    axis.plot([x, x + length], [y, y], color="#24364a", linewidth=1.6,
              solid_capstyle="butt", zorder=7)
    axis.text(x + length / 2, y + (yhi - ylo) * 0.015, f"{length:g} км",
              ha="center", va="bottom", color="#24364a", fontsize=9, zorder=7)


def label_peak(axis, row, polygons, position, label_district=True):
    polygon = polygons[row["h3_cell"]]
    center = polygon.mean(axis=0)
    axis.add_collection(PolyCollection([polygon], facecolors="none", edgecolors="#182a3a",
                                      linewidths=1.6, zorder=6))
    rounded = f"{float(row['catboost_mae_veh_h']):.0f} авто/ч"
    text = f"{row['district']}\n{rounded}" if label_district and row["district"] else rounded
    axis.annotate(
        text, xy=center, xycoords="data", xytext=position, textcoords="axes fraction",
        ha="right" if position[0] > 0.5 else "left", va="center",
        color="#152c42", fontsize=9.4, fontweight="medium", linespacing=1.28,
        arrowprops={"arrowstyle": "-", "color": "#344a5f", "linewidth": 0.8, "shrinkA": 1.5},
        bbox={"facecolor": "#ffffff", "alpha": 0.95, "edgecolor": "none", "pad": 3.2},
        zorder=8,
    )


def add_city_labels(axis, districts):
    labels = {
        "08": "Fuencarral–El Pardo", "11": "Carabanchel",
        "16": "Hortaleza", "17": "Villaverde", "20": "San Blas–Canillejas", "21": "Barajas",
    }
    x1, x2 = axis.get_xlim()
    y1, y2 = axis.get_ylim()
    for code, label in labels.items():
        point = districts[code][1].representative_point()
        x, y = project([(point.x, point.y)])[0]
        if x1 < x < x2 and y1 < y < y2:
            axis.text(x, y, label, ha="center", va="center", color="#465868", fontsize=8,
                      bbox={"facecolor": "#ffffff", "alpha": 0.7, "edgecolor": "none", "pad": 1.15},
                      zorder=5, clip_on=True)


def draw_map():
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.loads((REFERENCE_DIR / DISTRICTS_FILENAME).read_text(encoding="utf-8-sig"))
    districts = {
        item["properties"]["COD_DIS_TX"]: (item["properties"]["NOMBRE"], shape(item["geometry"]))
        for item in raw["features"]
    }
    with (METRICS_DIR / ERRORS_FILENAME).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    chronological = [row for row in rows if row["split"] == "chronological"]
    spatial = [row for row in rows if row["split"] == "spatial_carabanchel"]
    if not chronological or not spatial:
        raise ValueError("Both chronological and Carabanchel test errors are needed for the map.")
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
    fig.text(0.055, 0.94, "Средняя абсолютная ошибка CatBoost",
             fontsize=25, color="#152c42", fontweight="semibold", va="center")
    fig.text(0.056, 0.895, "Мадрид · H3-8 · апрель–июнь 2024",
             fontsize=12, color="#526373", va="center")

    city_bounds = fit_bounds([polygons[cell] for cell in city_cells], padding_km=1.45)
    district_outline = [project(part.exterior.coords) for part in geometries(carabanchel)]
    spatial_bounds = fit_bounds(
        district_outline + [polygons[cell] for cell in spatial_cells | set(buffer)], padding_km=0.8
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
    spatial_axis.add_collection(LineCollection(district_outline, colors="#344b60",
                                               linewidths=1.1, zorder=5))

    vmax = 25 * math.ceil(max(float(row["catboost_mae_veh_h"])
                            for row in chronological + spatial) / 25)
    palette = matplotlib.colormaps["YlOrRd"]
    color_scale = PowerNorm(gamma=0.76, vmin=0.0, vmax=vmax)
    bar_handle = plot_cells(city_axis, chronological, polygons, color_scale, palette)
    plot_cells(spatial_axis, spatial, polygons, color_scale, palette)
    add_city_labels(city_axis, districts)

    worst_city = max(chronological, key=lambda row: float(row["catboost_mae_veh_h"]))
    worst_spatial = max(spatial, key=lambda row: float(row["catboost_mae_veh_h"]))
    label_peak(city_axis, worst_city, polygons, (0.04, 0.44))
    label_peak(spatial_axis, worst_spatial, polygons, (0.95, 0.88), label_district=False)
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

    with tempfile.TemporaryDirectory(dir=MAPS_DIR, prefix="madrid-map-") as directory:
        temporary = Path(directory) / MAP_FILENAME
        fig.savefig(temporary, dpi=220, facecolor=fig.get_facecolor())
        temporary.replace(MAPS_DIR / MAP_FILENAME)
    plt.close(fig)
    print(MAPS_DIR / MAP_FILENAME)


if __name__ == "__main__":
    draw_map()
