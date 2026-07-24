from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Synchronize an image index with AQMS/AQMD meteorological measurements. "
            "Both files must contain timestamps."
        )
    )
    parser.add_argument("--image-index", required=True, help="CSV containing image_path and timestamp")
    parser.add_argument("--sensor-csv", required=True, help="CSV containing AQI and meteorological columns")
    parser.add_argument("--output", required=True)
    parser.add_argument("--timestamp-column", default="timestamp")
    parser.add_argument("--group-column", default="camera_id")
    parser.add_argument("--default-group", default="camera_1")
    parser.add_argument("--tolerance", default="30min", help="Nearest-time merge tolerance")
    args = parser.parse_args()

    images_path = Path(args.image_index).expanduser().resolve()
    sensors_path = Path(args.sensor_csv).expanduser().resolve()
    images = pd.read_csv(images_path)
    sensors = pd.read_csv(sensors_path)

    for frame, name in ((images, "image index"), (sensors, "sensor CSV")):
        if args.timestamp_column not in frame.columns:
            raise ValueError(f"{name} lacks timestamp column '{args.timestamp_column}'.")
        frame[args.timestamp_column] = pd.to_datetime(
            frame[args.timestamp_column], errors="raise"
        )

    if "image_path" not in images.columns:
        raise ValueError("Image index must contain image_path.")
    if args.group_column not in images.columns:
        images[args.group_column] = args.default_group
    if args.group_column not in sensors.columns:
        sensors[args.group_column] = args.default_group

    merged_groups: list[pd.DataFrame] = []
    sensor_columns = [
        column for column in sensors.columns if column != args.group_column
    ]
    for group_value, image_group in images.groupby(args.group_column, sort=False):
        sensor_group = sensors.loc[sensors[args.group_column] == group_value, sensor_columns]
        if sensor_group.empty:
            continue
        image_group = image_group.sort_values(args.timestamp_column)
        sensor_group = sensor_group.sort_values(args.timestamp_column)
        group_merged = pd.merge_asof(
            image_group,
            sensor_group,
            on=args.timestamp_column,
            tolerance=pd.Timedelta(args.tolerance),
            direction="nearest",
            suffixes=("", "_sensor"),
        )
        merged_groups.append(group_merged)
    if not merged_groups:
        raise ValueError("No image groups matched any sensor groups.")
    merged = pd.concat(merged_groups, ignore_index=True)
    label_candidates = [column for column in ("AQI", "aqi", "binary_label") if column in merged.columns]
    if label_candidates:
        merged = merged.dropna(subset=[label_candidates[0]])
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output, index=False)
    print(f"Saved {len(merged)} synchronized rows to {output}")


if __name__ == "__main__":
    main()
