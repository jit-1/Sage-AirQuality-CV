# SageAir Intelligence

**SageAir Intelligence** is a multimodal computer-vision system for binary outdoor air-quality classification:

> Given an outdoor image, synchronized meteorological measurements, location, and time, predict whether conditions are **Healthy for normal outdoor activity** or **Unhealthy—stay in or limit outdoor activity**.

The repository provides four directly comparable model modes:

- `tabular`: meteorological and temporal baseline.
- `image`: image-only classifier.
- `fusion`: single-image plus meteorological/time fusion model; recommended MVP.
- `temporal_fusion`: image and tabular sequences processed by an LSTM with temporal attention.

The model returns a calibrated probability of the **Unhealthy** class. The operating threshold is selected on validation data to prioritize Unhealthy-event recall and reduce false “Healthy” decisions.

## Interpretation and safety boundary

Images are proxy observations of haze, visibility, contrast, and atmospheric appearance. They are not direct pollutant measurements. Ground-truth labels must come from a synchronized AQMS, calibrated AQMD, or another trusted PM2.5/AQI source. SageAir Intelligence requires external validation before health-facing use.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Required manifest

Create one CSV row per synchronized image/measurement pair:

```csv
image_path,timestamp,camera_id,location_id,Temperature,Humidity,feels_like,temp_min,temp_max,pressure,wind_speed,wind_deg,rain,clouds_all,weather,AQI
images/cam1_20250101_0900.jpg,2025-01-01 09:00:00,cam1,site1,24.1,71,25.0,23.0,26.0,1008,1.8,220,0,75,2,4
```

By default, `AQI` is interpreted as the source framework’s ordinal AQI class:

- Healthy: classes 1–2.
- Transition: class 3, dropped by default.
- Unhealthy: classes 4–6.

The policy is configurable in YAML. For a regulatory numeric AQI threshold, use `label_mode: numeric_threshold` and set `healthy_max` and `unhealthy_min` to approved limits.

Relative image paths are resolved against `data.image_root`, or against the manifest directory when `image_root` is omitted.

## Synchronize images and sensor measurements

Create an image index containing at least `image_path`, `timestamp`, and preferably `camera_id`, then run:

```bash
python scripts/prepare_manifest.py \
  --image-index data/image_index.csv \
  --sensor-csv data/aqms_measurements.csv \
  --output data/manifest.csv \
  --tolerance 30min
```

The merge is nearest-in-time within each camera/group. Audit synchronization error and monitor-to-camera distance before training.

## Train the recommended SageAir fusion model

Edit `configs/sageair_fusion_resnet18.yaml`, then run:

```bash
python train_sageair.py --config configs/sageair_fusion_resnet18.yaml
```

Outputs are written to:

```text
outputs/sageair_fusion_resnet18/
├── model.pt
├── metrics.json
├── history.json
├── resolved_config.json
├── train_split.csv
├── val_split.csv
├── test_split.csv
├── val_predictions.csv
└── test_predictions.csv
```

The primary split is group-based by `camera_id` whenever possible. This reduces leakage from near-identical frames belonging to the same camera. When a valid group split is impossible, the code emits a warning and falls back to a stratified row split; that fallback should not be used as the main scientific result.

## Train the meteorological baseline

```bash
python train_sageair.py --config configs/sageair_tabular_baseline.yaml
```

Compare unseen-camera performance against the fusion model. Images should only be claimed as useful when they improve the tabular baseline, particularly Unhealthy recall, calibration, or false-healthy rate.

## Train the temporal-attention model

```bash
python train_sageair.py --config configs/sageair_temporal_fusion.yaml
```

The default window is 18 observations, following the temporal design inherited from the source research. Sequences never cross camera groups and are rejected when adjacent samples exceed `max_gap_hours`.

## Run inference

The inference manifest must contain the same tabular columns used during training. Image and fusion models also require `image_path`.

```bash
python infer_sageair.py \
  --checkpoint outputs/sageair_fusion_resnet18/model.pt \
  --manifest data/new_observations.csv \
  --output outputs/sageair_predictions.csv
```

Prediction CSVs include `product_name: SageAir Intelligence` alongside timestamp, calibrated Unhealthy probability, binary prediction, recommendation, and image-quality fields.

Single-frame inference applies a basic image-quality gate for darkness, overexposure, low contrast, and likely blur or obstruction. Failed images receive a fallback recommendation instead of a confident activity recommendation.

## Smoke test

The bundled synthetic generator verifies software execution only; it is not scientific training data.

```bash
python scripts/create_demo_data.py --output-dir data/demo
python -m unittest discover -s tests -v
python train_sageair.py --config configs/sageair_demo.yaml
python infer_sageair.py \
  --checkpoint outputs/sageair_demo/model.pt \
  --manifest data/demo/manifest.csv \
  --output outputs/sageair_demo/sageair_demo_predictions.csv
```

## Key evaluation fields

`metrics.json` reports:

- `recall_unhealthy`: primary safety-oriented metric.
- `false_healthy_rate`: unhealthy observations incorrectly classified as Healthy.
- `precision_unhealthy` and `f1_unhealthy`.
- `specificity_healthy`.
- `balanced_accuracy`, ROC-AUC, and PR-AUC.
- Confusion-matrix counts.

Report results separately by camera, season, day/night, rain/fog, monitor-camera distance, and synchronization error.

## Recommended ablation sequence

1. Tabular baseline.
2. Image-only model.
3. Single-frame fusion model.
4. Temporal fusion model.
5. Leave-one-camera/location-out and cross-city evaluation.

## Research lineage

SageAir Intelligence adapts ideas from Pramanik et al., *AQuaMoHo: Localized Low-Cost Outdoor Air Quality Sensing over a Thermo-Hygrometer*, ACM Transactions on Sensor Networks, 2023, DOI: 10.1145/3580279. The original paper and source repository retain their original names. See `SAGEAIR_LINEAGE.md` for the implementation mapping.
