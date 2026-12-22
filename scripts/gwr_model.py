"""Географически взвешенная регрессия (GWR) для почасового прогноза.

Реализация использует только numpy и scikit-learn. Локальные модели
взвешиваются гауссовым ядром по расстоянию между центрами ячеек H3-8.
Предобработка (медианное заполнение и стандартизация) обучается один раз
на обучающей выборке, после чего для каждой ячейки решается локальная
взвешенная задача Ridge. Чтобы не хранить матрицу весов для сотен тысяч
строк, нормальные уравнения сначала агрегируются по ячейкам обучения.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


EARTH_RADIUS_KM = 6_371.0088
DEFAULT_BANDWIDTH_KM = 4.0
DEFAULT_L2 = 1.0
# Кандидаты подбираются по средней ошибке внутренней валидации.
# Первым идёт исходная ширина из этапа 4 до подбора.
BANDWIDTH_CANDIDATES_KM = (DEFAULT_BANDWIDTH_KM, 0.5, 1.0, 2.0, 8.0, 16.0, 32.0)


def haversine_km(lat1, lon1, lat2, lon2):
    """Расстояние по большому кругу между массивами координат в километрах."""
    lat1 = np.radians(lat1)
    lat2 = np.radians(lat2)
    dlat = lat2 - lat1
    dlon = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.minimum(1.0, a)))


def unique_locations(x, latitude_index, longitude_index):
    coordinates = np.column_stack((
        np.asarray(x[:, latitude_index], dtype=np.float64),
        np.asarray(x[:, longitude_index], dtype=np.float64),
    ))
    locations, inverse = np.unique(coordinates, axis=0, return_inverse=True)
    return locations, inverse


@dataclass
class GWRModel:
    """Сохранённая локальная модель GWR для одной обучающей выборки."""

    feature_indices: tuple[int, ...]
    latitude_index: int
    longitude_index: int
    bandwidth_km: float
    l2: float
    imputer: SimpleImputer
    scaler: StandardScaler
    train_locations: np.ndarray
    cell_xtx: np.ndarray
    cell_xty: np.ndarray
    betas: np.ndarray

    def _design(self, x):
        selected = np.asarray(x, dtype=np.float64)[:, self.feature_indices]
        return self.scaler.transform(self.imputer.transform(selected))

    def _solve_locations(self, target_locations):
        if len(target_locations) == 0:
            return np.empty((0, self.cell_xty.shape[1]), dtype=np.float64)
        if len(self.train_locations) == 0:
            raise ValueError("GWR requires at least one training location.")
        weights = np.exp(
            -0.5 * (
                haversine_km(
                    target_locations[:, 0:1], target_locations[:, 1:2],
                    self.train_locations[None, :, 0], self.train_locations[None, :, 1],
                ) / self.bandwidth_km
            ) ** 2
        )
        n_parameters = self.cell_xty.shape[1]
        betas = np.empty((len(target_locations), n_parameters), dtype=np.float64)
        penalty = np.eye(n_parameters, dtype=np.float64)
        penalty[0, 0] = 0.0
        jitter = np.eye(n_parameters, dtype=np.float64) * 1e-10
        for index in range(len(target_locations)):
            local_xtx = np.tensordot(weights[index], self.cell_xtx, axes=(0, 0))
            local_xty = weights[index] @ self.cell_xty
            local_xtx = local_xtx + self.l2 * penalty + jitter
            betas[index] = np.linalg.solve(local_xtx, local_xty)
        return betas

    def coefficients_at(self, x):
        """Локальные коэффициенты (свободный член + признаки) для ячеек x.

        Возвращает координаты уникальных ячеек и матрицу коэффициентов.
        """
        locations, _ = unique_locations(x, self.latitude_index, self.longitude_index)
        return locations, self._solve_locations(locations)

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        scaled = self._design(x)
        locations, inverse = unique_locations(x, self.latitude_index, self.longitude_index)
        lookup = {
            tuple(coordinate): index
            for index, coordinate in enumerate(self.train_locations)
        }
        betas = np.empty((len(locations), self.betas.shape[1]), dtype=np.float64)
        unknown = []
        for index, coordinate in enumerate(locations):
            known = lookup.get(tuple(coordinate))
            if known is None:
                unknown.append(index)
            else:
                betas[index] = self.betas[known]
        if unknown:
            betas[unknown] = self._solve_locations(locations[unknown])
        design = np.column_stack((np.ones(len(x), dtype=np.float64), scaled))
        return np.einsum("ij,ij->i", design, betas[inverse])


def fit_gwr(x_train, y_train, feature_indices, bandwidth_km=DEFAULT_BANDWIDTH_KM,
            l2=DEFAULT_L2, latitude_index=0, longitude_index=1):
    """Обучить GWR на полном наборе признаков и вернуть модель."""
    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    if x_train.ndim != 2 or y_train.ndim != 1 or len(x_train) != len(y_train):
        raise ValueError("GWR expects a 2D feature matrix and a matching target vector.")
    if bandwidth_km <= 0:
        raise ValueError("GWR bandwidth must be positive.")
    feature_indices = tuple(int(index) for index in feature_indices)
    selected = x_train[:, feature_indices]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(selected)
    imputed = imputer.transform(selected)
    scaler = StandardScaler().fit(imputed)
    scaled = scaler.transform(imputed)

    locations, inverse = unique_locations(x_train, latitude_index, longitude_index)
    n_locations = len(locations)
    n_parameters = len(feature_indices) + 1
    cell_xtx = np.zeros((n_locations, n_parameters, n_parameters), dtype=np.float64)
    cell_xty = np.zeros((n_locations, n_parameters), dtype=np.float64)
    order = np.argsort(inverse, kind="stable")
    sorted_inverse = inverse[order]
    boundaries = np.searchsorted(sorted_inverse, np.arange(n_locations + 1))
    for cell_index in range(n_locations):
        rows = order[boundaries[cell_index]:boundaries[cell_index + 1]]
        design = np.column_stack((np.ones(len(rows), dtype=np.float64), scaled[rows]))
        cell_xtx[cell_index] = design.T @ design
        cell_xty[cell_index] = design.T @ y_train[rows]

    model = GWRModel(
        feature_indices=feature_indices,
        latitude_index=latitude_index,
        longitude_index=longitude_index,
        bandwidth_km=float(bandwidth_km),
        l2=float(l2),
        imputer=imputer,
        scaler=scaler,
        train_locations=locations,
        cell_xtx=cell_xtx,
        cell_xty=cell_xty,
        betas=np.empty((0, 0), dtype=np.float64),
    )
    model.betas = model._solve_locations(locations)
    return model
