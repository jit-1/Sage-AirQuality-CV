from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader

from . import PRODUCT_NAME, __version__
from .data import load_manifest, make_datasets, split_manifest
from .metrics import binary_metrics, select_operating_threshold, sigmoid
from .models import build_model
from .utils import save_json, set_seed


def _move_batch(batch: dict, device: torch.device) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    image = batch.get("image")
    if image is not None:
        image = image.to(device, non_blocking=True)
    tabular = batch["tabular"].to(device, non_blocking=True)
    labels = batch["label"].to(device, non_blocking=True)
    return image, tabular, labels


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, np.ndarray, np.ndarray, list[str]]:
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []
    logits_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    timestamps: list[str] = []

    for batch in loader:
        image, tabular, labels = _move_batch(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(image=image, tabular=tabular)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
        logits_all.append(logits.detach().cpu().numpy())
        labels_all.append(labels.detach().cpu().numpy())
        timestamps.extend(list(batch["timestamp"]))

    return (
        float(np.mean(losses)),
        np.concatenate(logits_all),
        np.concatenate(labels_all).astype(int),
        timestamps,
    )


def _fit_calibrator(logits: np.ndarray, labels: np.ndarray) -> dict[str, float] | None:
    if np.unique(labels).size < 2:
        return None
    calibrator = LogisticRegression(solver="lbfgs")
    calibrator.fit(logits.reshape(-1, 1), labels)
    return {
        "coefficient": float(calibrator.coef_[0, 0]),
        "intercept": float(calibrator.intercept_[0]),
    }


def apply_calibration(logits: np.ndarray, calibration: dict[str, float] | None) -> np.ndarray:
    if calibration is None:
        return sigmoid(logits)
    return sigmoid(calibration["coefficient"] * logits + calibration["intercept"])


def train_from_config(config: dict[str, Any]) -> dict[str, Any]:
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)

    output_dir = Path(train_cfg.get("output_dir", "outputs/model")).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_manifest(config)
    train_frame, val_frame, test_frame, split_mode = split_manifest(
        frame,
        group_column=data_cfg.get("group_column", "camera_id"),
        test_size=float(data_cfg.get("test_size", 0.2)),
        val_size=float(data_cfg.get("val_size", 0.2)),
        seed=seed,
    )
    train_frame.to_csv(output_dir / "train_split.csv", index=False)
    val_frame.to_csv(output_dir / "val_split.csv", index=False)
    test_frame.to_csv(output_dir / "test_split.csv", index=False)

    train_dataset, val_dataset, test_dataset, preprocessor = make_datasets(
        config, train_frame, val_frame, test_frame
    )
    batch_size = int(train_cfg.get("batch_size", 32))
    num_workers = int(train_cfg.get("num_workers", 0))
    loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(len(data_cfg["tabular_features"]), model_cfg).to(device)

    positives = float(train_frame["binary_label"].sum())
    negatives = float(len(train_frame) - positives)
    pos_weight = negatives / max(positives, 1.0)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    patience = int(train_cfg.get("early_stopping_patience", 5))
    remaining_patience = patience
    history: list[dict[str, float]] = []

    for epoch in range(1, int(train_cfg.get("epochs", 20)) + 1):
        train_loss, _, _, _ = _run_epoch(
            model, loaders["train"], device, criterion, optimizer
        )
        val_loss, val_logits, val_labels, _ = _run_epoch(
            model, loaders["val"], device, criterion, None
        )
        val_probs = sigmoid(val_logits)
        val_metrics = binary_metrics(val_labels, val_probs, 0.5)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_f1_unhealthy_at_0.5": val_metrics["f1_unhealthy"],
            "val_recall_unhealthy_at_0.5": val_metrics["recall_unhealthy"],
        }
        history.append(record)
        print(json.dumps(record))

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            remaining_patience = patience
        else:
            remaining_patience -= 1
            if remaining_patience <= 0:
                print(f"Early stopping after epoch {epoch}.")
                break

    model.load_state_dict(best_state)
    calibration: dict[str, float] | None = None
    outputs: dict[str, tuple[np.ndarray, np.ndarray, list[str], float]] = {}
    for split_name in ("val", "test"):
        loss, logits, labels, timestamps = _run_epoch(
            model, loaders[split_name], device, criterion, None
        )
        outputs[split_name] = (logits, labels, timestamps, loss)

    val_logits, val_labels, _, _ = outputs["val"]
    calibration = _fit_calibrator(val_logits, val_labels)
    val_probabilities = apply_calibration(val_logits, calibration)
    threshold, threshold_selection = select_operating_threshold(
        val_labels,
        val_probabilities,
        target_unhealthy_recall=float(train_cfg.get("target_unhealthy_recall", 0.90)),
    )

    metrics: dict[str, Any] = {
        "product_name": PRODUCT_NAME,
        "sageair_version": __version__,
        "device": str(device),
        "split_mode": split_mode,
        "rows": {
            "train": len(train_frame),
            "val": len(val_frame),
            "test": len(test_frame),
        },
        "sequence_samples": {
            "train": len(train_dataset),
            "val": len(val_dataset),
            "test": len(test_dataset),
        },
        "threshold_selection": threshold_selection,
    }

    for split_name in ("val", "test"):
        logits, labels, timestamps, loss = outputs[split_name]
        probabilities = apply_calibration(logits, calibration)
        split_metrics = binary_metrics(labels, probabilities, threshold)
        split_metrics["loss"] = loss
        metrics[split_name] = split_metrics
        pd.DataFrame(
            {
                "timestamp": timestamps,
                "label": labels,
                "probability_unhealthy": probabilities,
                "prediction": (probabilities >= threshold).astype(int),
            }
        ).to_csv(output_dir / f"{split_name}_predictions.csv", index=False)

    checkpoint = {
        "product_name": PRODUCT_NAME,
        "sageair_version": __version__,
        "checkpoint_schema_version": 1,
        "model_state": model.state_dict(),
        "model_config": model_cfg,
        "data_config": data_cfg,
        "preprocessor": preprocessor.state_dict(),
        "threshold": threshold,
        "calibration": calibration,
        "metrics": metrics,
    }
    torch.save(checkpoint, output_dir / "model.pt")
    save_json(history, output_dir / "history.json")
    save_json(metrics, output_dir / "metrics.json")
    save_json(config, output_dir / "resolved_config.json")
    return metrics
