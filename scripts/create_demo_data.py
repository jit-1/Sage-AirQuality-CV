from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter


def make_scene(path: Path, unhealthy: bool, rng: np.random.Generator) -> None:
    width, height = 128, 96
    if unhealthy:
        sky = (175, 175, 170)
        ground = (145, 140, 132)
        skyline = (125, 123, 118)
    else:
        sky = (105, 175, 225)
        ground = (105, 135, 90)
        skyline = (45, 55, 65)
    image = Image.new("RGB", (width, height), sky)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 60, width, height), fill=ground)
    for index in range(8):
        x0 = index * 17 + int(rng.integers(-2, 3))
        building_height = int(rng.integers(16, 38))
        draw.rectangle((x0, 60 - building_height, x0 + 12, 60), fill=skyline)
    draw.line((0, 72, width, 72), fill=(70, 70, 70), width=2)
    noise = rng.normal(0, 5, size=(height, width, 3))
    array = np.clip(np.asarray(image, dtype=np.float32) + noise, 0, 255).astype(np.uint8)
    image = Image.fromarray(array)
    if unhealthy:
        image = image.filter(ImageFilter.GaussianBlur(radius=1.4))
        haze = Image.new("RGB", image.size, (205, 200, 190))
        image = Image.blend(image, haze, 0.38)
    image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a synthetic smoke-test dataset.")
    parser.add_argument("--output-dir", default="data/demo")
    parser.add_argument("--cameras", type=int, default=6)
    parser.add_argument("--samples-per-camera", type=int, default=24)
    args = parser.parse_args()

    root = Path(args.output_dir).expanduser().resolve()
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rows: list[dict] = []
    base_time = pd.Timestamp("2025-01-01 00:00:00")

    for camera in range(args.cameras):
        camera_id = f"camera_{camera + 1}"
        for step in range(args.samples_per_camera):
            unhealthy = bool((step + camera) % 4 in {2, 3})
            timestamp = base_time + pd.Timedelta(hours=step)
            aq_class = int(rng.choice([4, 5])) if unhealthy else int(rng.choice([1, 2]))
            filename = f"{camera_id}_{timestamp:%Y%m%d_%H%M}.png"
            make_scene(images_dir / filename, unhealthy, rng)
            temperature = rng.normal(21 if unhealthy else 29, 2.5)
            humidity = np.clip(rng.normal(77 if unhealthy else 44, 8), 10, 98)
            rows.append(
                {
                    "image_path": f"images/{filename}",
                    "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "camera_id": camera_id,
                    "location_id": camera_id,
                    "Temperature": temperature,
                    "Humidity": humidity,
                    "feels_like": temperature + rng.normal(1.5, 1.0),
                    "temp_min": temperature - rng.uniform(0.5, 2.0),
                    "temp_max": temperature + rng.uniform(0.5, 2.0),
                    "pressure": rng.normal(1008, 4),
                    "wind_speed": abs(rng.normal(2.2, 1.0)),
                    "wind_deg": rng.uniform(0, 360),
                    "rain": float(rng.random() < 0.08),
                    "clouds_all": np.clip(rng.normal(70 if unhealthy else 30, 15), 0, 100),
                    "weather": int(rng.integers(0, 4)),
                    "AQI": aq_class,
                }
            )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(root / "manifest.csv", index=False)
    print(f"Created {len(manifest)} rows at {root / 'manifest.csv'}")


if __name__ == "__main__":
    main()
