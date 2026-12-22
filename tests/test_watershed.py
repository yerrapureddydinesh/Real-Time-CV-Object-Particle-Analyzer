"""Unit tests for Watershed overlapping-particle segmentation."""

import cv2
import numpy as np
import pytest

from src.preprocess import PreprocessConfig
from src.segment_cv import analyze_image, detect_watershed
from src.synthetic import generate_overlapping_particles, generate_synthetic_particles


def test_watershed_splits_overlapping_particles() -> None:
    image, placed = generate_overlapping_particles(noise_std=0.0, seed=42)

    contour_dets, _, _ = analyze_image(image, mode="contours", min_area_px=100.0)
    watershed_dets, _, annotated = analyze_image(image, mode="watershed", min_area_px=100.0)

    # Touching pairs and the 3-particle cluster merge into 4 blobs under plain contours.
    assert len(contour_dets) < len(placed)
    assert len(watershed_dets) == len(placed)
    assert annotated.shape == image.shape


def test_watershed_handles_noisy_dark_on_light_overlap() -> None:
    image, placed = generate_overlapping_particles(
        dark_on_light=True, noise_std=6.0, seed=99
    )
    cfg = PreprocessConfig(invert=True, threshold_method="otsu", blur_kernel=5)

    detections, _, _ = analyze_image(
        image, preprocess_config=cfg, mode="watershed", min_area_px=100.0
    )

    assert len(detections) == len(placed)


def test_watershed_does_not_oversplit_isolated_particles() -> None:
    image, placed = generate_synthetic_particles(noise_std=0.0, seed=7)

    detections, _, _ = analyze_image(image, mode="watershed", min_area_px=50.0)

    assert len(detections) == len(placed)


def test_watershed_empty_mask_and_validation() -> None:
    assert detect_watershed(np.zeros((100, 100), dtype=np.uint8)) == []

    with pytest.raises(ValueError):
        detect_watershed(np.array([]))


def test_watershed_respects_border_and_area_filters() -> None:
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (5, 100), 18, 255, -1)    # clipped at border
    cv2.circle(mask, (100, 100), 12, 255, -1)  # small interior (~452 px)
    cv2.circle(mask, (150, 100), 26, 255, -1)  # larger interior (~2124 px)

    no_borders = detect_watershed(mask, min_area_px=100.0, exclude_borders=True)
    assert len(no_borders) == 2

    only_small = detect_watershed(
        mask, min_area_px=100.0, max_area_px=1000.0, exclude_borders=True
    )
    assert len(only_small) == 1
