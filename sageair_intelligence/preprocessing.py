from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd


def time_cluster(hour: int) -> int:
    if 0 <= hour <= 6 or hour >= 22:
        return 0
    if 7 <= hour <= 9:
        return 1
    if 10 <= hour <= 16:
        return 2
    return 3


def season(month: int) -> int:
    if month in {1, 2, 10, 11, 12}:
        return 0
    if 3 <= month <= 7:
        return 1
    return 2


def add_time_features(
    frame: pd.DataFrame,
    timestamp_column: str = "timestamp",
) -> pd.DataFrame:
    result = frame.copy()
    timestamps = pd.to_datetime(result[timestamp_column], errors="coerce")
    result[timestamp_column] = timestamps
    result["hour"] = timestamps.dt.hour
    result["timecluster"] = result["hour"].map(
        lambda value: time_cluster(int(value)) if pd.notna(value) else np.nan
    )
    result["month"] = timestamps.dt.month
    result["season"] = result["month"].map(
        lambda value: season(int(value)) if pd.notna(value) else np.nan
    )
    result["dayofweek"] = timestamps.dt.dayofweek
    return result


@dataclass
class TabularPreprocessor:
    feature_names: list[str]
    medians: np.ndarray | None = None
    means: np.ndarray | None = None
    scales: np.ndarray | None = None

    def fit(self, frame: pd.DataFrame) -> "TabularPreprocessor":
        values = self._to_numeric(frame)
        medians = np.nanmedian(values, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
        values = np.where(np.isnan(values), medians, values)
        means = values.mean(axis=0)
        scales = values.std(axis=0)
        scales = np.where(scales < 1e-8, 1.0, scales)
        self.medians = medians.astype(np.float32)
        self.means = means.astype(np.float32)
        self.scales = scales.astype(np.float32)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        self._require_fit()
        values = self._to_numeric(frame)
        values = np.where(np.isnan(values), self.medians, values)
        values = (values - self.means) / self.scales
        return values.astype(np.float32)

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.fit(frame).transform(frame)

    def state_dict(self) -> dict[str, Any]:
        self._require_fit()
        return {
            "feature_names": list(self.feature_names),
            "medians": self.medians.tolist(),
            "means": self.means.tolist(),
            "scales": self.scales.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "TabularPreprocessor":
        return cls(
            feature_names=list(state["feature_names"]),
            medians=np.asarray(state["medians"], dtype=np.float32),
            means=np.asarray(state["means"], dtype=np.float32),
            scales=np.asarray(state["scales"], dtype=np.float32),
        )

    def _to_numeric(self, frame: pd.DataFrame) -> np.ndarray:
        missing = [name for name in self.feature_names if name not in frame.columns]
        if missing:
            raise ValueError(f"Manifest is missing tabular feature columns: {missing}")
        numeric = frame[self.feature_names].apply(pd.to_numeric, errors="coerce")
        return numeric.to_numpy(dtype=np.float32)

    def _require_fit(self) -> None:
        if self.medians is None or self.means is None or self.scales is None:
            raise RuntimeError("TabularPreprocessor must be fit before transform.")
