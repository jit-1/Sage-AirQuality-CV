from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from PIL import Image, ImageFilter, ImageStat


@dataclass(frozen=True)
class ImageQualityResult:
    accepted: bool
    mean_brightness: float
    contrast: float
    edge_energy: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        result = asdict(self)
        result["reasons"] = list(self.reasons)
        return result


def assess_image_quality(
    image: Image.Image,
    min_brightness: float = 18.0,
    max_brightness: float = 238.0,
    min_contrast: float = 8.0,
    min_edge_energy: float = 1.2,
) -> ImageQualityResult:
    gray = image.convert("L").resize((256, 256))
    array = np.asarray(gray, dtype=np.float32)
    brightness = float(array.mean())
    contrast = float(array.std())
    edges = np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    edge_energy = float(np.mean(np.abs(edges - edges.mean())))

    reasons: list[str] = []
    if brightness < min_brightness:
        reasons.append("too_dark")
    if brightness > max_brightness:
        reasons.append("overexposed")
    if contrast < min_contrast:
        reasons.append("low_contrast")
    if edge_energy < min_edge_energy:
        reasons.append("likely_blurred_or_obstructed")

    return ImageQualityResult(
        accepted=not reasons,
        mean_brightness=brightness,
        contrast=contrast,
        edge_energy=edge_energy,
        reasons=tuple(reasons),
    )
