# SageAir Intelligence — Complete Project Handover

## 1. Project objective

SageAir Intelligence is a computer-vision-assisted binary outdoor air-quality classifier:

> Given an outdoor image, synchronized meteorological measurements, location, and time, is the current outdoor air quality **Healthy for normal outdoor activity** or **Unhealthy—stay in or limit outdoor activity**?

Images are treated as proxy observations of haze, visibility, contrast, and atmospheric appearance—not as direct pollutant measurements. Training labels must come from a synchronized reference AQMS, calibrated AQMD, or another trusted PM2.5/AQI source.

## 2. Naming decision

All newly created project assets have been renamed to **SageAir Intelligence**, including:

- Repository root: `SageAir_Intelligence/`
- Python package: `sageair_intelligence`
- Training command: `train_sageair.py`
- Inference command: `infer_sageair.py`
- Configuration files: `configs/sageair_*.yaml`
- Output directories: `outputs/sageair_*`
- Handover: `SAGEAIR_INTELLIGENCE_HANDOVER.md`
- Research mapping: `SAGEAIR_LINEAGE.md`
- Downloadable archive: `SageAir_Intelligence.zip`

The original source paper and original source-code archive retain the AQuaMoHo name for correct attribution and reproducibility.

## 3. Source material and lineage

The source framework combines localized temperature and humidity with public meteorological, temporal, spatial, and geospatial context. It uses reference AQMS/AQMD observations and an attention-based temporal model. SageAir Intelligence retains:

- Meteorological and time-derived features.
- Camera/location-aware grouping.
- An 18-observation default temporal window.
- LSTM temporal encoding with learned attention.
- Reference-derived labels rather than visually assigned labels.

The production target changes from five AQI classes to a calibrated binary probability of the Unhealthy class and adds visual encoding and multimodal fusion.

## 4. Binary-label policy

Default mapping for ordinal AQI classes:

```text
AQI classes 1–2 -> Healthy = 0
AQI class 3     -> Transition band; dropped by default
AQI classes 4–6 -> Unhealthy = 1
```

The transition policy is configurable as `drop`, `healthy`, or `unhealthy`.

Numeric regulatory thresholds are supported with:

```yaml
label_mode: numeric_threshold
healthy_max: <approved threshold>
unhealthy_min: <approved threshold>
```

The authoritative jurisdictional threshold and averaging interval must be approved before deployment.

## 5. Model variants

| Model mode | Purpose |
|---|---|
| `tabular` | Meteorological and temporal baseline |
| `image` | Image-only ablation |
| `fusion` | Single-image plus tabular features; recommended MVP |
| `temporal_fusion` | Image/tabular sequences with LSTM and temporal attention |

Recommended MVP architecture:

```text
Outdoor image -> CNN/ResNet encoder --------┐
                                             ├-> Fusion MLP -> P(Unhealthy)
Meteorology/time -> tabular encoder --------┘
```

The tabular baseline is mandatory. The project should only claim that images add value when fusion improves unseen-camera performance, Unhealthy recall, calibration, or false-healthy rate.

## 6. Data leakage and split policy

The primary split is grouped by `camera_id` or another configured group column. Random row-level image splitting is not an acceptable primary evaluation because neighboring frames from one camera may be near-duplicates.

When group splitting is impossible, the code warns and falls back to stratified row splitting. This fallback is intended for development only.

## 7. Safety-oriented decision policy

Training performs:

1. Binary logit learning with class weighting.
2. Validation-logit calibration using one-dimensional logistic regression.
3. Threshold selection targeting high Unhealthy recall.

Default target:

```yaml
target_unhealthy_recall: 0.90
```

Primary operational metrics:

- Unhealthy recall.
- False-healthy rate.
- Unhealthy precision and F1.
- Healthy specificity.
- Balanced accuracy.
- ROC-AUC and PR-AUC.
- Probability calibration.

## 8. Required data manifest

One synchronized observation per row:

```csv
image_path,timestamp,camera_id,location_id,Temperature,Humidity,feels_like,temp_min,temp_max,pressure,wind_speed,wind_deg,rain,clouds_all,weather,AQI
images/cam1_20250101_0900.jpg,2025-01-01 09:00:00,cam1,site1,24.1,71,25.0,23.0,26.0,1008,1.8,220,0,75,2,4
```

Default tabular features:

```text
Temperature
Humidity
feels_like
temp_min
temp_max
pressure
wind_speed
wind_deg
rain
clouds_all
weather
hour
timecluster
month
season
dayofweek
```

Time features are generated from `timestamp`. Numerical missing values are median-imputed from training data and standardized with training-set statistics.

## 9. Image/sensor synchronization

```bash
python scripts/prepare_manifest.py \
  --image-index data/image_index.csv \
  --sensor-csv data/aqms_measurements.csv \
  --output data/manifest.csv \
  --tolerance 30min
```

Audit:

- Camera-to-monitor distance.
- Image-to-reference time difference.
- Missing and duplicate observations.
- Camera movement and orientation changes.
- Seasonal and day/night coverage.
- Healthy/Unhealthy balance.
- Rain, fog, clouds, glare, and lens contamination.

## 10. Repository structure

```text
SageAir_Intelligence/
├── README.md
├── SAGEAIR_INTELLIGENCE_HANDOVER.md
├── SAGEAIR_LINEAGE.md
├── requirements.txt
├── train_sageair.py
├── infer_sageair.py
├── configs/
│   ├── sageair_demo.yaml
│   ├── sageair_fusion_resnet18.yaml
│   ├── sageair_tabular_baseline.yaml
│   └── sageair_temporal_fusion.yaml
├── sageair_intelligence/
│   ├── data.py
│   ├── image_quality.py
│   ├── inference.py
│   ├── labels.py
│   ├── metrics.py
│   ├── models.py
│   ├── preprocessing.py
│   ├── training.py
│   └── utils.py
├── scripts/
│   ├── create_demo_data.py
│   └── prepare_manifest.py
├── tests/
│   └── test_core.py
├── data/demo/
└── outputs/
```

## 11. Implemented code behavior

### Labels

`sageair_intelligence/labels.py` converts ordinal or numeric AQI values to Healthy/Unhealthy labels and applies the configured transition policy.

### Image encoders

Supported backbones:

```text
tiny_cnn
resnet18
resnet50
```

`tiny_cnn` is for tests and smoke runs. ResNet-18 is the default primary fusion configuration.

### Fusion model

- Image encoder.
- Two-layer tabular encoder.
- Late concatenation of visual and tabular embeddings.
- Dense fusion head.
- One binary output logit.

### Temporal fusion

1. Encode each sequence image.
2. Encode each corresponding tabular vector.
3. Concatenate both embeddings at each time step.
4. Process with an LSTM.
5. Apply learned softmax temporal attention.
6. Emit one Unhealthy logit.

Sequences cannot cross camera groups and are rejected when adjacent observations exceed `max_gap_hours`.

### Training

Training uses:

- PyTorch.
- `BCEWithLogitsLoss`.
- Positive-class weighting from the training split.
- AdamW.
- Validation-loss early stopping.
- Validation-set probability calibration.
- Safety-oriented threshold selection.

Each run saves:

```text
outputs/<sageair_run_name>/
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

### Inference output

```text
product_name
timestamp
probability_unhealthy
prediction
recommendation
image_quality_accepted
image_quality_reasons
```

The current recommendation strings are:

```text
Healthy - suitable for normal outdoor activity
Unhealthy - stay in or limit outdoor activity
```

These strings require clinical/public-health review before public release.

## 12. Image-quality gate

Single-frame image and fusion inference checks:

- Mean brightness.
- Overexposure.
- Image contrast.
- Edge energy as a basic blur/obstruction proxy.

Rejected images receive:

```text
Insufficient image quality - use a reference monitor or retry
```

Current limitations:

- No reliable indoor-scene detection.
- No camera-relocation detection.
- No explicit water-droplet or lens-dirt detector.
- No independent per-frame quality decision in temporal sequences.

## 13. Execution instructions

### Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows activation:

```powershell
.venv\Scripts\activate
```

### Unit tests

```bash
python -m unittest discover -s tests -v
```

### Synthetic smoke test

```bash
python scripts/create_demo_data.py --output-dir data/demo
python train_sageair.py --config configs/sageair_demo.yaml
python infer_sageair.py \
  --checkpoint outputs/sageair_demo/model.pt \
  --manifest data/demo/manifest.csv \
  --output outputs/sageair_demo/sageair_demo_predictions.csv
```

### Meteorological baseline

```bash
python train_sageair.py --config configs/sageair_tabular_baseline.yaml
```

### Recommended fusion model

```bash
python train_sageair.py --config configs/sageair_fusion_resnet18.yaml
```

### Temporal model

```bash
python train_sageair.py --config configs/sageair_temporal_fusion.yaml
```

### New-data inference

```bash
python infer_sageair.py \
  --checkpoint outputs/sageair_fusion_resnet18/model.pt \
  --manifest data/new_observations.csv \
  --output outputs/sageair_predictions.csv
```

## 14. Verified project state

The renamed SageAir Intelligence project was executed after the package, scripts, configurations, outputs, and documentation were renamed.

All included tests passed:

```text
transition-class policy         passed
timestamp feature generation   passed
fusion forward pass            passed
temporal forward pass          passed
```

The bundled CPU smoke test also completed successfully:

```text
Training rows:    72
Validation rows:  24
Test rows:        48
Epochs:            3
Split mode:        grouped by camera
```

Synthetic test metrics were:

```text
Unhealthy recall:   1.00
False-healthy rate: 0.00
Balanced accuracy:  1.00
ROC-AUC:             1.00
PR-AUC:              1.00
```

These synthetic results verify software execution only and are not evidence of real-world air-quality accuracy.

## 15. Evaluation plan

Evaluate in this order:

1. Meteorology/time-only baseline.
2. Image-only model.
3. Single-frame fusion model.
4. Temporal fusion model.
5. Ensemble only after individual-model validation.

Report:

- Unhealthy recall.
- False-healthy rate.
- Unhealthy precision and F1.
- Healthy specificity.
- Balanced accuracy.
- PR-AUC.
- ROC-AUC.
- Brier score or calibration error.
- Confusion matrix.

Stratify by:

- Camera and location.
- Day versus night.
- Season.
- Rain, fog, and clouds.
- Monitor-camera distance.
- Synchronization error.
- Image-quality status.
- Seen versus unseen cameras.
- Seen versus unseen cities.

## 16. Known risks

- Fog can visually resemble pollution.
- Rain and clouds alter contrast and visibility.
- Camera auto-exposure can create false haze cues.
- Lens dirt or condensation can be mistaken for pollution.
- The model may learn camera or scene identity.
- A distant AQMS may not represent conditions at the camera.
- Seasonal correlations may not transfer across cities.
- Binary thresholds conceal uncertainty near the boundary.

The operational system must fall back to a trusted reference monitor whenever an image is unusable, inputs are missing, the scene is out of distribution, or confidence is inadequate.

## 17. Next steps

### Immediate

1. Approve the authoritative AQI or PM2.5 health threshold.
2. Define the averaging interval used for ground truth.
3. Decide how the transition band and sensitive populations are handled.
4. Build a synchronized real-data manifest.
5. Record camera-monitor distance and timestamp difference.

### First modeling milestone

1. Train the SageAir tabular baseline.
2. Train the image-only model.
3. Train the SageAir fusion model.
4. Evaluate using a grouped camera split.
5. Determine whether images add measurable value beyond meteorology.

### Validation milestone

1. Run leave-one-camera-out tests.
2. Run chronological future-period tests.
3. Test on an unseen location.
4. Test on an unseen city or camera network.
5. Evaluate night, fog, rain, and seasonal subgroups.
6. Reassess calibration and the decision threshold.

### Production-hardening milestone

Add:

- Sky and outdoor-scene validation.
- Indoor-image rejection.
- Camera-movement detection.
- Lens-obstruction monitoring.
- Temporal frame-level quality gates.
- Experiment tracking.
- Dataset versioning.
- Model and dataset cards.
- Data-drift monitoring.
- Periodic comparison with reference instruments.

## 18. MVP acceptance criteria

Do not progress to health-facing testing until SageAir Intelligence demonstrates:

- Better unseen-camera performance than the meteorological baseline.
- A predefined minimum Unhealthy recall.
- An acceptable false-healthy rate.
- Calibrated probabilities.
- Stable weather and lighting subgroup performance.
- Explicit fallback behavior for poor images and missing inputs.
- External validation against a trusted reference source.
