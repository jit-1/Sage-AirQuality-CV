from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from . import PRODUCT_NAME
from .data import AirQualityDataset
from .image_quality import assess_image_quality
from .models import build_model
from .preprocessing import TabularPreprocessor, add_time_features
from .training import apply_calibration


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[dict[str, Any], torch.nn.Module]:
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # Compatibility with older PyTorch releases.
        checkpoint = torch.load(path, map_location=device)
    preprocessor = TabularPreprocessor.from_state_dict(checkpoint["preprocessor"])
    model = build_model(len(preprocessor.feature_names), checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return checkpoint, model


def predict_manifest(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    output_path: str | Path,
    batch_size: int = 32,
    quality_gate: bool = True,
) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint, model = load_checkpoint(checkpoint_path, device)
    data_cfg = checkpoint["data_config"]
    model_cfg = checkpoint["model_config"]
    preprocessor = TabularPreprocessor.from_state_dict(checkpoint["preprocessor"])

    manifest_path = Path(manifest_path).expanduser().resolve()
    frame = pd.read_csv(manifest_path)
    timestamp_column = data_cfg.get("timestamp_column", "timestamp")
    frame = add_time_features(frame, timestamp_column)
    frame["binary_label"] = 0  # Dataset API placeholder; ignored during inference.

    image_column = data_cfg.get("image_column", "image_path")
    if model_cfg.get("type", "fusion") != "tabular":
        image_root = Path(data_cfg.get("image_root") or manifest_path.parent).expanduser().resolve()
        frame[image_column] = frame[image_column].map(
            lambda value: str((image_root / str(value)).resolve())
            if not Path(str(value)).is_absolute()
            else str(Path(str(value)).resolve())
        )

    tabular = preprocessor.transform(frame)
    dataset = AirQualityDataset(
        frame=frame,
        tabular_values=tabular,
        model_type=model_cfg.get("type", "fusion"),
        image_column=image_column,
        image_size=int(model_cfg.get("image_size", 224)),
        training=False,
        timestamp_column=timestamp_column,
        group_column=data_cfg.get("group_column", "camera_id"),
        temporal_window=int(model_cfg.get("temporal_window", 18)),
        max_gap_hours=float(model_cfg.get("max_gap_hours", 2.0)),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    logits_all: list[np.ndarray] = []
    timestamps: list[str] = []
    with torch.no_grad():
        for batch in loader:
            image = batch.get("image")
            if image is not None:
                image = image.to(device)
            features = batch["tabular"].to(device)
            logits = model(image=image, tabular=features)
            logits_all.append(logits.cpu().numpy())
            timestamps.extend(list(batch["timestamp"]))

    probabilities = apply_calibration(
        np.concatenate(logits_all), checkpoint.get("calibration")
    )
    threshold = float(checkpoint["threshold"])
    predictions = (probabilities >= threshold).astype(int)
    result = pd.DataFrame(
        {
            "product_name": checkpoint.get("product_name", PRODUCT_NAME),
            "timestamp": timestamps,
            "probability_unhealthy": probabilities,
            "prediction": predictions,
            "recommendation": np.where(
                predictions == 1,
                "Unhealthy - stay in or limit outdoor activity",
                "Healthy - suitable for normal outdoor activity",
            ),
        }
    )

    if quality_gate and model_cfg.get("type", "fusion") != "tabular" and model_cfg.get("type") != "temporal_fusion":
        accepted: list[bool] = []
        reasons: list[str] = []
        for path in frame[image_column]:
            with Image.open(path) as image:
                assessment = assess_image_quality(image.convert("RGB"))
            accepted.append(assessment.accepted)
            reasons.append(",".join(assessment.reasons))
        result["image_quality_accepted"] = accepted
        result["image_quality_reasons"] = reasons
        result.loc[~result["image_quality_accepted"], "recommendation"] = (
            "Insufficient image quality - use a reference monitor or retry"
        )

    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result
