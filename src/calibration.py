"""Pixel-to-micron spatial calibration utilities."""

from typing import Optional


def validate_pixels_per_micron(pixels_per_micron: Optional[float]) -> Optional[float]:
    """Validate an optional pixels-per-micron calibration factor."""
    if pixels_per_micron is None:
        return None
    if pixels_per_micron <= 0:
        raise ValueError("pixels_per_micron must be greater than 0.")
    return float(pixels_per_micron)


def scale_from_reference(reference_px: float, reference_um: float) -> float:
    """Compute pixels_per_micron from a known reference bar measurement."""
    if reference_px <= 0 or reference_um <= 0:
        raise ValueError("Both reference_px and reference_um must be greater than 0.")
    return float(reference_px) / float(reference_um)


def pixels_to_microns(length_px: float, pixels_per_micron: float) -> float:
    """Convert a linear measurement from pixels to micrometers."""
    ppm = validate_pixels_per_micron(pixels_per_micron)
    assert ppm is not None
    return float(length_px) / ppm


def area_px_to_um2(area_px: float, pixels_per_micron: float) -> float:
    """Convert an area measurement from square pixels to square micrometers."""
    ppm = validate_pixels_per_micron(pixels_per_micron)
    assert ppm is not None
    return float(area_px) / (ppm ** 2)
