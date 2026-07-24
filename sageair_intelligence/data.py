from __future__ import annotations

import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

from .labels import BinaryLabelPolicy
from .preprocessing import TabularPreprocessor, add_time_features


def load_manifest(config: dict, manifest_path: str | None = None) -> pd.DataFrame:
    data_cfg = config["data"]
    path = Path(manifest_path or data_cfg["manifest"]).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")

    frame = pd.read_csv(path)
    timestamp_column = data_cfg.get("timestamp_column", "timestamp")
    frame = add_time_features(frame, timestamp_column)

    label_column = data_cfg.get("label_column", "AQI")
    if label_column not in frame.columns:
        raise ValueError(f"Manifest is missing label column '{label_column}'.")

    policy = BinaryLabelPolicy(
        mode=data_cfg.get("label_mode", "aqi_class"),
        healthy_max=float(data_cfg.get("healthy_max", 2)),
        unhealthy_min=float(data_cfg.get("unhealthy_min", 4)),
        transition_policy=data_cfg.get("transition_policy", "drop"),
    )
    frame["binary_label"] = policy.transform(frame[label_column])
    before = len(frame)
    frame = frame.dropna(subset=["binary_label", timestamp_column]).copy()
    frame["binary_label"] = frame["binary_label"].astype(int)

    image_column = data_cfg.get("image_column", "image_path")
    model_type = config["model"].get("type", "fusion")
    if model_type != "tabular":
        if image_column not in frame.columns:
            raise ValueError(f"Manifest is missing image column '{image_column}'.")
        root = data_cfg.get("image_root")
        root_path = Path(root).expanduser().resolve() if root else path.parent
        frame[image_column] = frame[image_column].map(
            lambda item: str((root_path / str(item)).resolve())
            if not Path(str(item)).is_absolute()
            else str(Path(str(item)).resolve())
        )
        missing = ~frame[image_column].map(lambda item: Path(item).is_file())
        if missing.any():
            examples = frame.loc[missing, image_column].head(5).tolist()
            raise FileNotFoundError(
                f"{int(missing.sum())} manifest images do not exist. Examples: {examples}"
            )

    if len(frame) < before:
        warnings.warn(
            f"Dropped {before - len(frame)} rows with transition/invalid labels or timestamps.",
            stacklevel=2,
        )
    if frame["binary_label"].nunique() != 2:
        raise ValueError("The prepared manifest must contain both Healthy and Unhealthy labels.")
    return frame.reset_index(drop=True)


def split_manifest(
    frame: pd.DataFrame,
    group_column: str,
    test_size: float,
    val_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    if not 0 < test_size < 1 or not 0 < val_size < 1 or test_size + val_size >= 1:
        raise ValueError("test_size and val_size must be positive and sum to less than 1.")

    if group_column in frame.columns and frame[group_column].nunique() >= 3:
        try:
            train_val_idx, test_idx = next(
                GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(
                    frame, frame["binary_label"], groups=frame[group_column]
                )
            )
            train_val = frame.iloc[train_val_idx].copy()
            test = frame.iloc[test_idx].copy()
            relative_val = val_size / (1.0 - test_size)
            train_idx, val_idx = next(
                GroupShuffleSplit(
                    n_splits=1, test_size=relative_val, random_state=seed + 1
                ).split(
                    train_val,
                    train_val["binary_label"],
                    groups=train_val[group_column],
                )
            )
            train = train_val.iloc[train_idx].copy()
            val = train_val.iloc[val_idx].copy()
            if all(part["binary_label"].nunique() == 2 for part in (train, val, test)):
                return (
                    train.reset_index(drop=True),
                    val.reset_index(drop=True),
                    test.reset_index(drop=True),
                    "group",
                )
        except ValueError:
            pass

    warnings.warn(
        "Could not create a class-complete group split; falling back to stratified row split. "
        "For real evaluation, provide at least three camera/location groups containing both classes.",
        stacklevel=2,
    )
    train_val, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=seed,
        stratify=frame["binary_label"],
    )
    relative_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        random_state=seed + 1,
        stratify=train_val["binary_label"],
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
        "stratified_row",
    )


def build_image_transform(image_size: int, training: bool) -> transforms.Compose:
    operations: list = [transforms.Resize((image_size, image_size))]
    if training:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(p=0.2),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.1, contrast=0.1)], p=0.4
                ),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
            ),
        ]
    )
    return transforms.Compose(operations)


def build_sequence_indices(
    frame: pd.DataFrame,
    group_column: str,
    timestamp_column: str,
    window: int,
    max_gap_hours: float,
) -> list[list[int]]:
    if window < 1:
        raise ValueError("Temporal window must be at least 1.")
    sequences: list[list[int]] = []
    for _, group in frame.groupby(group_column, sort=False):
        group = group.sort_values(timestamp_column)
        indices = group.index.to_list()
        timestamps = pd.to_datetime(group[timestamp_column]).to_numpy()
        for start in range(0, len(indices) - window + 1):
            end = start + window
            window_times = timestamps[start:end]
            if len(window_times) > 1:
                gaps = np.diff(window_times).astype("timedelta64[s]").astype(float) / 3600.0
                if np.any(gaps > max_gap_hours):
                    continue
            sequences.append(indices[start:end])
    return sequences


class AirQualityDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        tabular_values: np.ndarray,
        model_type: str,
        image_column: str,
        image_size: int,
        training: bool,
        timestamp_column: str,
        group_column: str,
        temporal_window: int = 18,
        max_gap_hours: float = 2.0,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.tabular_values = np.asarray(tabular_values, dtype=np.float32)
        self.model_type = model_type
        self.image_column = image_column
        self.transform = build_image_transform(image_size, training)
        self.use_images = model_type != "tabular"
        self.temporal = model_type == "temporal_fusion"

        if len(self.frame) != len(self.tabular_values):
            raise ValueError("Frame and tabular feature matrix lengths differ.")

        if self.temporal:
            self.samples = build_sequence_indices(
                self.frame,
                group_column=group_column,
                timestamp_column=timestamp_column,
                window=temporal_window,
                max_gap_hours=max_gap_hours,
            )
            if not self.samples:
                raise ValueError(
                    "No valid temporal sequences were produced. Reduce temporal_window, "
                    "increase max_gap_hours, or provide denser observations."
                )
        else:
            self.samples = [[index] for index in range(len(self.frame))]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor | str]:
        indices = self.samples[item]
        last = indices[-1]
        tabular = torch.from_numpy(self.tabular_values[indices])
        label = torch.tensor(float(self.frame.iloc[last]["binary_label"]), dtype=torch.float32)

        result: dict[str, torch.Tensor | str] = {
            "tabular": tabular if self.temporal else tabular[0],
            "label": label,
            "timestamp": str(self.frame.iloc[last]["timestamp"]),
        }
        if self.use_images:
            images = [self._load_image(self.frame.iloc[index][self.image_column]) for index in indices]
            stacked = torch.stack(images)
            result["image"] = stacked if self.temporal else stacked[0]
        return result

    def _load_image(self, path: str) -> torch.Tensor:
        with Image.open(path) as image:
            return self.transform(image.convert("RGB"))


def make_datasets(
    config: dict,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[AirQualityDataset, AirQualityDataset, AirQualityDataset, TabularPreprocessor]:
    data_cfg = config["data"]
    model_cfg = config["model"]
    feature_names = list(data_cfg["tabular_features"])
    preprocessor = TabularPreprocessor(feature_names).fit(train)

    common = dict(
        model_type=model_cfg.get("type", "fusion"),
        image_column=data_cfg.get("image_column", "image_path"),
        image_size=int(model_cfg.get("image_size", 224)),
        timestamp_column=data_cfg.get("timestamp_column", "timestamp"),
        group_column=data_cfg.get("group_column", "camera_id"),
        temporal_window=int(model_cfg.get("temporal_window", 18)),
        max_gap_hours=float(model_cfg.get("max_gap_hours", 2.0)),
    )
    return (
        AirQualityDataset(train, preprocessor.transform(train), training=True, **common),
        AirQualityDataset(val, preprocessor.transform(val), training=False, **common),
        AirQualityDataset(test, preprocessor.transform(test), training=False, **common),
        preprocessor,
    )
