from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

TransitionPolicy = Literal["drop", "healthy", "unhealthy"]


@dataclass(frozen=True)
class BinaryLabelPolicy:
    """Convert reference AQI information into Healthy (0) / Unhealthy (1)."""

    mode: str = "aqi_class"
    healthy_max: float = 2
    unhealthy_min: float = 4
    transition_policy: TransitionPolicy = "drop"

    def transform(self, values: pd.Series) -> pd.Series:
        numeric = pd.to_numeric(values, errors="coerce")
        labels = pd.Series(np.nan, index=values.index, dtype="float64")

        if self.mode == "binary":
            valid = numeric.isin([0, 1])
            labels.loc[valid] = numeric.loc[valid]
            return labels

        if self.mode not in {"aqi_class", "numeric_threshold"}:
            raise ValueError(
                f"Unsupported label mode '{self.mode}'. Use binary, aqi_class, or numeric_threshold."
            )

        labels.loc[numeric <= self.healthy_max] = 0
        labels.loc[numeric >= self.unhealthy_min] = 1
        transition = numeric.notna() & labels.isna()

        if self.transition_policy == "healthy":
            labels.loc[transition] = 0
        elif self.transition_policy == "unhealthy":
            labels.loc[transition] = 1
        elif self.transition_policy != "drop":
            raise ValueError(
                f"Unsupported transition policy '{self.transition_policy}'. "
                "Use drop, healthy, or unhealthy."
            )
        return labels
