"""Quantitative particle geometry, PSD percentiles, and table/CSV helpers."""

import csv
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from src.calibration import area_px_to_um2, pixels_to_microns, validate_pixels_per_micron


@dataclass
class ParticleMeasurement:
    """Geometric measurements for a single detected particle or object."""

    particle_id: int
    label: str
    confidence: Optional[float]
    area_px: float
    area_um2: Optional[float]
    perimeter_px: float
    perimeter_um: Optional[float]
    equivalent_diameter_px: float
    equivalent_diameter_um: Optional[float]
    major_axis_px: float
    minor_axis_px: float
    aspect_ratio: float
    circularity: float
    centroid_x_px: float
    centroid_y_px: float


def compute_equivalent_diameter(area_px: float) -> float:
    """Diameter of a circle with the same area: sqrt(4 * area / pi)."""
    if area_px <= 0:
        return 0.0
    return math.sqrt(4.0 * float(area_px) / math.pi)


def compute_aspect_ratio(contour: np.ndarray) -> tuple[float, float, float]:
    """Return (major_axis_px, minor_axis_px, aspect_ratio) via rotated minAreaRect."""
    if contour is None or len(contour) == 0:
        return 0.0, 0.0, 1.0
    _, (w, h), _ = cv2.minAreaRect(contour)
    major = float(max(w, h))
    minor = float(min(w, h))
    if major <= 0.0:
        return 0.0, 0.0, 1.0
    if minor <= 1e-6:
        return major, 0.0, major
    return major, minor, major / minor


def compute_circularity(area_px: float, perimeter_px: float) -> float:
    """Compute circularity = 4 * pi * area / perimeter^2, clamped to [0, 1]."""
    if area_px <= 0.0 or perimeter_px <= 1e-6:
        return 0.0
    raw = (4.0 * math.pi * float(area_px)) / (float(perimeter_px) ** 2)
    return float(min(max(raw, 0.0), 1.0))


def compute_particle_metrics(
    detections: Sequence[Any],
    pixels_per_micron: Optional[float] = None,
) -> List[ParticleMeasurement]:
    """Compute full geometric metrics for a sequence of ParticleDetection items."""
    ppm = validate_pixels_per_micron(pixels_per_micron)
    measurements: List[ParticleMeasurement] = []

    for det in detections:
        d_eq_px = compute_equivalent_diameter(det.area_px)
        major_px, minor_px, aspect_ratio = compute_aspect_ratio(det.contour)
        circularity = compute_circularity(det.area_px, det.perimeter_px)
        cx, cy = det.centroid

        measurements.append(
            ParticleMeasurement(
                particle_id=int(det.particle_id),
                label=str(getattr(det, "label", "particle")),
                confidence=getattr(det, "confidence", None),
                area_px=round(float(det.area_px), 2),
                area_um2=round(area_px_to_um2(det.area_px, ppm), 3) if ppm else None,
                perimeter_px=round(float(det.perimeter_px), 2),
                perimeter_um=round(pixels_to_microns(det.perimeter_px, ppm), 3) if ppm else None,
                equivalent_diameter_px=round(d_eq_px, 2),
                equivalent_diameter_um=round(pixels_to_microns(d_eq_px, ppm), 3) if ppm else None,
                major_axis_px=round(major_px, 2),
                minor_axis_px=round(minor_px, 2),
                aspect_ratio=round(aspect_ratio, 3),
                circularity=round(circularity, 3),
                centroid_x_px=round(float(cx), 2),
                centroid_y_px=round(float(cy), 2),
            )
        )

    return measurements


def compute_psd_summary(measurements: Sequence[ParticleMeasurement]) -> Dict[str, Optional[float]]:
    """Compute Particle Size Distribution summary stats (mean, median, D10, D50, D90)."""
    if not measurements:
        return {
            "count": 0,
            "mean_d_eq_px": None,
            "std_d_eq_px": None,
            "d10_px": None,
            "d50_px": None,
            "d90_px": None,
            "mean_d_eq_um": None,
            "d10_um": None,
            "d50_um": None,
            "d90_um": None,
        }

    diam_px = np.array([m.equivalent_diameter_px for m in measurements], dtype=np.float64)
    d10_px, d50_px, d90_px = np.percentile(diam_px, [10, 50, 90])

    summary: Dict[str, Optional[float]] = {
        "count": int(len(measurements)),
        "mean_d_eq_px": round(float(np.mean(diam_px)), 2),
        "std_d_eq_px": round(float(np.std(diam_px)), 2),
        "d10_px": round(float(d10_px), 2),
        "d50_px": round(float(d50_px), 2),
        "d90_px": round(float(d90_px), 2),
        "mean_d_eq_um": None,
        "d10_um": None,
        "d50_um": None,
        "d90_um": None,
    }

    if all(m.equivalent_diameter_um is not None for m in measurements):
        diam_um = np.array([m.equivalent_diameter_um for m in measurements], dtype=np.float64)
        d10_um, d50_um, d90_um = np.percentile(diam_um, [10, 50, 90])
        summary["mean_d_eq_um"] = round(float(np.mean(diam_um)), 3)
        summary["d10_um"] = round(float(d10_um), 3)
        summary["d50_um"] = round(float(d50_um), 3)
        summary["d90_um"] = round(float(d90_um), 3)

    return summary


def _measurement_columns() -> List[str]:
    return [f.name for f in fields(ParticleMeasurement)]


def measurements_to_dataframe(measurements: Sequence[ParticleMeasurement]):
    """Convert measurements to a pandas DataFrame (requires pandas)."""
    import pandas as pd

    rows = [asdict(m) for m in measurements]
    return pd.DataFrame(rows, columns=_measurement_columns())


def save_measurements_csv(
    measurements: Sequence[ParticleMeasurement],
    output_path: Path,
) -> Path:
    """Write particle measurements to a CSV file using the standard library."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_measurement_columns())
        writer.writeheader()
        for item in measurements:
            writer.writerow(asdict(item))

    return output_path


def format_summary_table(measurements: Sequence[ParticleMeasurement]) -> str:
    """Format a readable per-particle size table for terminal output."""
    if not measurements:
        return "No particles detected."

    calibrated = measurements[0].equivalent_diameter_um is not None
    if calibrated:
        header = (
            f"{'ID':>4}  {'Label':<10}  {'Area(px)':>10}  {'Area(um2)':>10}  "
            f"{'D_eq(px)':>8}  {'D_eq(um)':>8}  {'AR':>6}  {'Circ':>6}"
        )
    else:
        header = (
            f"{'ID':>4}  {'Label':<10}  {'Area(px)':>10}  "
            f"{'D_eq(px)':>8}  {'AR':>6}  {'Circ':>6}"
        )

    lines = [header, "-" * len(header)]
    for m in measurements:
        if calibrated:
            lines.append(
                f"{m.particle_id:>4}  {m.label[:10]:<10}  {m.area_px:>10.1f}  "
                f"{(m.area_um2 or 0.0):>10.2f}  {m.equivalent_diameter_px:>8.2f}  "
                f"{(m.equivalent_diameter_um or 0.0):>8.2f}  {m.aspect_ratio:>6.2f}  {m.circularity:>6.3f}"
            )
        else:
            lines.append(
                f"{m.particle_id:>4}  {m.label[:10]:<10}  {m.area_px:>10.1f}  "
                f"{m.equivalent_diameter_px:>8.2f}  {m.aspect_ratio:>6.2f}  {m.circularity:>6.3f}"
            )
    return "\n".join(lines)
