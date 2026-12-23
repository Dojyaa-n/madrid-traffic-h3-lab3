"""Пространственно-временные признаки для почасового прогноза в Мадриде.

Запуск — py scripts/build_madrid_h3_stage2.py. Требуются pandas 2.3.3 и h3 4.5.1.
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

from dataclasses import dataclass
from pathlib import Path
import tempfile

import h3
import numpy as np
import pandas as pd

from project_paths import PROCESSED_DIR


INPUT_FILENAME = "madrid_h3_8_hourly_2024Q2.csv"
OUTPUT_FILENAME = "madrid_h3_8_hourly_features_2024Q2.csv"
LAG_HOURS = (1, 24, 168)
WINDOW_HOURS = (3, 24, 168)
TARGET = "traffic_intensity_veh_h"
HISTORY = "history_intensity_veh_h"
GRID_COLUMNS = (
    "h3_cell", "hour_start_madrid", "traffic_intensity_veh_h",
    "cell_latitude", "cell_longitude",
    "distance_to_puerta_del_sol_m", "distance_to_m30_junction_m",
    "nearest_m30_junction_id",
)


@dataclass
class GridState:
    """Почасовая сетка и производные таблицы одного прогона этапов 2–4."""

    hourly: pd.DataFrame
    features: pd.DataFrame | None = None
    evaluation_rows: pd.DataFrame | None = None


def round_half_away(values, decimals):
    """Round half away from zero, matching decimal rounding semantics."""
    factor = 10.0 ** decimals
    array = np.asarray(values, dtype=np.float64)
    rounded = np.sign(array) * np.floor(np.abs(array) * factor + 0.5) / factor
    return rounded


def _rounded_series(series, decimals):
    return pd.Series(
        round_half_away(series.to_numpy(dtype=np.float64), decimals),
        index=series.index,
    )


def load_hourly_grid(path):
    path = Path(path)
    frame = pd.read_csv(
        path,
        usecols=list(GRID_COLUMNS),
        dtype={"h3_cell": "string", "hour_start_madrid": "string",
               "traffic_intensity_veh_h": "float64"},
    )
    hour_utc = pd.to_datetime(frame["hour_start_madrid"], utc=True, errors="coerce")
    local_time = pd.to_datetime(
        frame["hour_start_madrid"].str.slice(0, 19),
        format="%Y-%m-%dT%H:%M:%S", errors="coerce",
    )
    frame.insert(2, "hour_utc", hour_utc)
    frame.insert(3, "local_time", local_time)
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    frame[HISTORY] = frame[TARGET].copy()

    rows = len(frame)
    cells = int(frame["h3_cell"].nunique())
    hours = int(hour_utc.nunique())
    keys = int(len(frame.drop_duplicates(subset=["h3_cell", "hour_utc"])))
    valid_hours = hour_utc.dropna()
    span = (
        1 + (valid_hours.max() - valid_hours.min()).total_seconds() / 3600
        if len(valid_hours) else None
    )
    invalid_hours = int((
        hour_utc.isna()
        | hour_utc.dt.minute.ne(0)
        | hour_utc.dt.second.ne(0)
        | hour_utc.dt.microsecond.ne(0)
    ).sum())
    if not rows or rows != keys or rows != cells * hours or hours != span or invalid_hours:
        raise ValueError("Stage 1 must contain exactly one row per H3 cell and consecutive hour.")
    ordered = frame[[
        "h3_cell", "hour_start_madrid", "hour_utc", "local_time",
        TARGET, HISTORY, "cell_latitude", "cell_longitude",
        "distance_to_puerta_del_sol_m", "distance_to_m30_junction_m",
        "nearest_m30_junction_id",
    ]]
    return GridState(hourly=ordered.reset_index(drop=True))


def _build_features(hourly):
    grid = hourly.copy()
    grid["hour_local"] = pd.to_datetime(
        grid["hour_start_madrid"].str.slice(0, 19),
        format="%Y-%m-%dT%H:%M:%S",
    )
    grid = grid.sort_values(["h3_cell", "hour_local"], kind="mergesort").reset_index(drop=True)
    history = (
        grid[HISTORY].copy() if HISTORY in grid.columns
        else grid[TARGET].copy()
    )

    out = grid[[
        "h3_cell", "hour_start_madrid", TARGET,
        "cell_latitude", "cell_longitude",
        "distance_to_puerta_del_sol_m", "distance_to_m30_junction_m",
        "nearest_m30_junction_id", "hour_local",
    ]].copy()
    local = grid["hour_local"]
    out["hour_of_day"] = local.dt.hour.astype("int64")
    out["day_of_week"] = local.dt.dayofweek.astype("int64")
    out["month"] = local.dt.month.astype("int64")
    out["hour_sin"] = round_half_away(np.sin(2 * np.pi * out["hour_of_day"] / 24).to_numpy(), 10)
    out["hour_cos"] = round_half_away(np.cos(2 * np.pi * out["hour_of_day"] / 24).to_numpy(), 10)
    out["day_of_week_sin"] = round_half_away(np.sin(2 * np.pi * out["day_of_week"] / 7).to_numpy(), 10)
    out["day_of_week_cos"] = round_half_away(np.cos(2 * np.pi * out["day_of_week"] / 7).to_numpy(), 10)
    out["month_sin"] = round_half_away(np.sin(2 * np.pi * (out["month"] - 1) / 12).to_numpy(), 10)
    out["month_cos"] = round_half_away(np.cos(2 * np.pi * (out["month"] - 1) / 12).to_numpy(), 10)

    grouped = history.groupby(grid["h3_cell"], sort=False)
    position = grid.groupby("h3_cell", sort=False).cumcount()
    for lag in LAG_HOURS:
        out[f"intensity_lag_{lag}h"] = grouped.shift(lag)

    shifted = grouped.shift(1)
    grouped_shifted = shifted.groupby(grid["h3_cell"], sort=False)
    for hours in WINDOW_HOURS:
        mean = (
            grouped_shifted.rolling(hours, min_periods=1).mean()
            .reset_index(level=0, drop=True).sort_index()
        )
        std = (
            grouped_shifted.rolling(hours, min_periods=2).std()
            .reset_index(level=0, drop=True).sort_index()
        )
        enough = position.ge(hours)
        out[f"intensity_mean_prev_{hours}h"] = _rounded_series(mean, 8).where(enough)
        out[f"intensity_std_prev_{hours}h"] = _rounded_series(std, 8).where(enough)

    cells = sorted(grid["h3_cell"].unique())
    cell_set = set(cells)
    wide = (
        grid.assign(_history=history)
        .pivot(index="hour_local", columns="h3_cell", values="_history")
        .sort_index()
    )
    previous_hour = wide.shift(1)
    for ring in (1, 2):
        columns = {}
        for cell in cells:
            neighbors = sorted(cell_set.intersection(h3.grid_ring(cell, ring)))
            if neighbors:
                columns[cell] = _rounded_series(previous_hour[neighbors].mean(axis=1), 8)
            else:
                columns[cell] = pd.Series(np.nan, index=previous_hour.index)
        neighbor_wide = pd.DataFrame(columns)
        neighbor_long = (
            neighbor_wide.rename_axis(index="hour_local", columns="h3_cell")
            .reset_index()
            .melt(id_vars="hour_local", var_name="h3_cell",
                  value_name=f"intensity_h3_ring{ring}_lag_1h")
        )
        out = out.merge(neighbor_long, on=["h3_cell", "hour_local"], how="left")
    out = (
        out.drop(columns=["hour_local"])
        .sort_values(["h3_cell", "hour_start_madrid"], kind="mergesort")
        .reset_index(drop=True)
    )
    return out


def build_features(state):
    """Строит таблицу признаков; для GridState также сохраняет её в state.features."""
    if isinstance(state, GridState):
        state.features = _build_features(state.hourly)
        return state.features
    return _build_features(state)


def main():
    state = load_hourly_grid(PROCESSED_DIR / INPUT_FILENAME)
    features = build_features(state)
    rows, cells, hours = len(features), features["h3_cell"].nunique(), features[
        "hour_start_madrid"
    ].nunique()
    with tempfile.TemporaryDirectory(dir=PROCESSED_DIR, prefix="madrid-features-") as output_dir:
        temporary_output = Path(output_dir) / OUTPUT_FILENAME
        features.to_csv(temporary_output, index=False, lineterminator="\n")
        temporary_output.replace(PROCESSED_DIR / OUTPUT_FILENAME)
    print(f"{cells:,} H3 cells x {hours:,} hours = {rows:,} rows")
    print(PROCESSED_DIR / OUTPUT_FILENAME)


if __name__ == "__main__":
    main()
