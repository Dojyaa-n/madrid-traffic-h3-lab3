"""Интерактивные карты Мадрида на folium: интенсивность и ошибки CatBoost."""

import csv
import json
import math
from pathlib import Path
import tempfile

from branca.colormap import LinearColormap
import folium
import h3

from project_paths import MAPS_DIR, METRICS_DIR, PROCESSED_DIR, REFERENCE_DIR


INTENSITY_HTML = "madrid_intensity_map_h3_8.html"
ERROR_HTML = "madrid_stage4_error_map_h3_8.html"
GRID_FILENAME = "madrid_h3_8_hourly_2024Q2.csv"
ERRORS_FILENAME = "madrid_stage4_errors_h3_8_2024Q2.csv"
DISTRICTS_FILENAME = "madrid_district_boundaries.geojson"


def cell_polygon(cell):
    ring = [[longitude, latitude] for latitude, longitude in h3.cell_to_boundary(cell)]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    return {"type": "Polygon", "coordinates": [ring]}


def feature(cell, properties):
    return {"type": "Feature", "properties": properties, "geometry": cell_polygon(cell)}


def city_mean_intensity():
    sums, counts = {}, {}
    with (PROCESSED_DIR / GRID_FILENAME).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            value = row["traffic_intensity_veh_h"]
            if value == "":
                continue
            cell = row["h3_cell"]
            sums[cell] = sums.get(cell, 0.0) + float(value)
            counts[cell] = counts.get(cell, 0) + 1
    return {cell: sums[cell] / counts[cell] for cell in sorted(sums)}


def district_layer():
    districts = json.loads((REFERENCE_DIR / DISTRICTS_FILENAME).read_text(encoding="utf-8-sig"))
    return folium.GeoJson(
        districts,
        name="Границы районов",
        style_function=lambda _feature: {
            "fill": False,
            "interactive": False,
            "color": "#5f7183",
            "weight": 1.0,
            "opacity": 0.75,
        },
    )


def intensity_map():
    means = city_mean_intensity()
    vmax = 100.0 * math.ceil(max(means.values()) / 100.0)
    scale = LinearColormap(
        colors=["#ffffd9", "#c7e9b4", "#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#081d58"],
        vmin=0.0,
        vmax=vmax,
        caption="Средняя интенсивность, авто/ч на датчик",
    )
    map_ = folium.Map(
        location=[40.4168, -3.7035],
        zoom_start=11,
        tiles="OpenStreetMap",
        control_scale=True,
    )
    features = [
        feature(cell, {"h3_cell": cell, "mean_veh_h": round(value, 1)})
        for cell, value in means.items()
    ]

    def style(feature_):
        value = feature_["properties"]["mean_veh_h"]
        return {
            "fillColor": scale(value),
            "fillOpacity": 0.78,
            "color": "#ffffff",
            "weight": 0.4,
        }

    layer = folium.GeoJson(
        {"type": "FeatureCollection", "features": features},
        name="Средняя интенсивность H3-8",
        style_function=style,
        tooltip=folium.GeoJsonTooltip(
            fields=["h3_cell", "mean_veh_h"],
            aliases=["Ячейка H3", "Средняя интенсивность, авто/ч"],
            localize=True,
            sticky=True,
        ),
    )
    layer.add_to(map_)
    district_layer().add_to(map_)
    scale.add_to(map_)
    folium.LayerControl(collapsed=False).add_to(map_)
    map_.get_root().html.add_child(folium.Element(
        "<div style='position:fixed;top:12px;left:60px;z-index:9999;"
        "background:rgba(255,255,255,.92);padding:8px 12px;border-radius:6px;"
        "font-family:Segoe UI,Arial,sans-serif;color:#152c42'>"
        "<b>Средняя интенсивность движения, H3-8</b><br>"
        "апрель–июнь 2024 · среднее по измеренным часам</div>"
    ))
    return map_


def error_map():
    with (METRICS_DIR / ERRORS_FILENAME).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    chronological = [row for row in rows if row["split"] == "chronological"]
    spatial = [row for row in rows if row["split"] == "spatial_carabanchel"]
    if not chronological or not spatial:
        raise ValueError("Both chronological and Carabanchel error rows are required.")
    vmax = 25.0 * math.ceil(
        max(float(row["catboost_mae_veh_h"]) for row in chronological + spatial) / 25.0
    )
    scale = LinearColormap(
        colors=["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"],
        vmin=0.0,
        vmax=vmax,
        caption="MAE CatBoost, авто/ч",
    )
    map_ = folium.Map(
        location=[40.4168, -3.7035],
        zoom_start=11,
        tiles=None,
        control_scale=True,
    )
    folium.TileLayer("OpenStreetMap", control=False).add_to(map_)

    def make_layer(split_rows, name, show):
        features = [
            feature(row["h3_cell"], {
                "h3_cell": row["h3_cell"],
                "district": row["district"],
                "mae_veh_h": round(float(row["catboost_mae_veh_h"]), 1),
                "bias_veh_h": round(float(row["catboost_bias_veh_h"]), 1),
                "split": row["split"],
            })
            for row in split_rows
        ]

        def style(feature_):
            return {
                "fillColor": scale(feature_["properties"]["mae_veh_h"]),
                "fillOpacity": 0.80,
                "color": "#ffffff",
                "weight": 0.45,
            }

        return folium.GeoJson(
            {"type": "FeatureCollection", "features": features},
            name=name,
            overlay=False,
            show=show,
            style_function=style,
            tooltip=folium.GeoJsonTooltip(
                fields=["h3_cell", "district", "mae_veh_h", "bias_veh_h"],
                aliases=["Ячейка H3", "Район", "MAE, авто/ч", "Смещение, авто/ч"],
                localize=True,
                sticky=True,
            ),
        )

    make_layer(chronological, "Хронологический тест (полная модель)", True).add_to(map_)
    make_layer(spatial, "Карабанчель (пространственный тест, полная модель)", False).add_to(map_)
    district_layer().add_to(map_)
    scale.add_to(map_)
    folium.LayerControl(collapsed=False).add_to(map_)
    map_.get_root().html.add_child(folium.Element(
        "<div style='position:fixed;top:12px;left:60px;z-index:9999;"
        "background:rgba(255,255,255,.92);padding:8px 12px;border-radius:6px;"
        "font-family:Segoe UI,Arial,sans-serif;color:#152c42'>"
        "<b>MAE CatBoost по ячейкам H3-8</b><br>"
        "хронологический тест и тест Карабанчеля · апрель–июнь 2024</div>"
    ))
    return map_


def main():
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MAPS_DIR, prefix="madrid-html-") as out_dir:
        output = Path(out_dir)
        targets = {
            INTENSITY_HTML: intensity_map(),
            ERROR_HTML: error_map(),
        }
        for name, map_ in targets.items():
            map_.save(str(output / name))
        for name in targets:
            (output / name).replace(MAPS_DIR / name)
            print(MAPS_DIR / name)


if __name__ == "__main__":
    main()
