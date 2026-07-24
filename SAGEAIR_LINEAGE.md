# SageAir Intelligence research lineage

SageAir Intelligence is the new project name for the computer-vision-assisted Healthy/Unhealthy classifier developed from the concepts and code structure of the original AQuaMoHo work.

The source paper and original source archive retain the name **AQuaMoHo** for attribution and traceability. All newly created project code, package names, scripts, configurations, outputs, documentation, and downloadable artifacts use **SageAir Intelligence**.

| Source concept/component | SageAir Intelligence component |
|---|---|
| Five-class `AQI` target | `binary_label`: Healthy = 0, Unhealthy = 1 |
| Source feature list | `data.tabular_features` in SageAir YAML configuration |
| Timestamp processing | `sageair_intelligence.preprocessing.add_time_features` |
| Random train/test split | Camera/location group split with leakage warning |
| Random Forest baseline | `model.type: tabular` neural baseline |
| LSTM with attention | `model.type: temporal_fusion` |
| No visual input | CNN/ResNet image encoder |
| Multiclass softmax | Calibrated Unhealthy probability and safety-oriented threshold |
| Weighted multiclass metrics | Unhealthy recall, false-healthy rate, specificity, PR-AUC, ROC-AUC |

The original meteorological CSV schema can supply meteorological columns and an `AQI` class. Add synchronized `image_path`, `camera_id`, and optionally `location_id` fields to build a SageAir Intelligence manifest. `scripts/prepare_manifest.py` performs the nearest-time merge between an image index and sensor measurements.
