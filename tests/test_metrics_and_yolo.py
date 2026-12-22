"""Unit tests for calibration, geometric metrics, PSD summary, and YOLOv8-seg wrapper."""

import csv
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.calibration import (
    area_px_to_um2,
    pixels_to_microns,
    scale_from_reference,
    validate_pixels_per_micron,
)
from src.metrics import (
    compute_aspect_ratio,
    compute_circularity,
    compute_equivalent_diameter,
    compute_particle_metrics,
    compute_psd_summary,
    format_summary_table,
    save_measurements_csv,
)
from src.segment_cv import detect_contours
from src.segment_yolo import YoloSegmenter


def test_calibration_conversions_and_validation() -> None:
    ppm = scale_from_reference(reference_px=200.0, reference_um=100.0)
    assert ppm == pytest.approx(2.0)
    assert pixels_to_microns(50.0, ppm) == pytest.approx(25.0)
    assert area_px_to_um2(400.0, ppm) == pytest.approx(100.0)
    assert validate_pixels_per_micron(None) is None

    with pytest.raises(ValueError):
        validate_pixels_per_micron(0.0)
    with pytest.raises(ValueError):
        scale_from_reference(-10.0, 50.0)


def test_circle_geometry_metrics_and_calibration() -> None:
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 30, 255, -1)

    detections = detect_contours(mask, min_area_px=50.0)
    measurements = compute_particle_metrics(detections, pixels_per_micron=2.0)

    assert len(measurements) == 1
    m = measurements[0]
    assert m.equivalent_diameter_px == pytest.approx(60.0, rel=0.06)
    assert m.equivalent_diameter_um == pytest.approx(30.0, rel=0.06)
    assert m.area_um2 == pytest.approx(m.area_px / 4.0, abs=0.02)
    assert m.aspect_ratio == pytest.approx(1.0, abs=0.05)
    assert m.circularity > 0.85


def test_rotated_elongated_particle_aspect_ratio() -> None:
    mask = np.zeros((220, 220), dtype=np.uint8)
    box = cv2.boxPoints(((110, 110), (80, 20), 45.0)).astype(np.int32)
    cv2.fillPoly(mask, [box], 255)

    detections = detect_contours(mask, min_area_px=50.0)
    assert len(detections) == 1

    major, minor, ar = compute_aspect_ratio(detections[0].contour)
    assert major == pytest.approx(80.0, rel=0.1)
    assert minor == pytest.approx(20.0, rel=0.1)
    assert ar == pytest.approx(4.0, rel=0.15)


def test_psd_summary_table_and_csv(tmp_path: Path) -> None:
    mask = np.zeros((240, 240), dtype=np.uint8)
    for idx, radius in enumerate((10, 18, 26)):
        cv2.circle(mask, (40 + idx * 70, 120), radius, 255, -1)

    detections = detect_contours(mask, min_area_px=50.0)
    measurements = compute_particle_metrics(detections, pixels_per_micron=2.0)
    psd = compute_psd_summary(measurements)

    assert psd["count"] == 3
    assert psd["d10_um"] is not None
    assert psd["d10_um"] <= psd["d50_um"] <= psd["d90_um"]

    table = format_summary_table(measurements)
    assert "D_eq(um)" in table

    csv_file = save_measurements_csv(measurements, tmp_path / "report.csv")
    with csv_file.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert float(rows[0]["equivalent_diameter_um"]) > 0.0

    empty_psd = compute_psd_summary([])
    assert empty_psd["count"] == 0
    assert empty_psd["d50_px"] is None


def test_helper_edge_cases() -> None:
    assert compute_equivalent_diameter(0.0) == 0.0
    assert compute_circularity(100.0, 0.0) == 0.0
    assert compute_equivalent_diameter(math.pi * 25.0) == pytest.approx(10.0)


class _FakeYoloModel:
    def __init__(self, results):
        self._results = results

    def predict(self, image, conf=0.25, imgsz=640, verbose=False):
        return self._results


def test_yolo_segmenter_extracts_and_filters_masks() -> None:
    poly_inside = np.array([[80, 80], [130, 80], [130, 130], [80, 130]], dtype=np.float32)
    poly_border = np.array([[0, 20], [30, 20], [30, 50], [0, 50]], dtype=np.float32)
    poly_tiny = np.array([[10, 10], [12, 10], [12, 12], [10, 12]], dtype=np.float32)

    fake_result = SimpleNamespace(
        masks=SimpleNamespace(xy=[poly_inside, poly_border, poly_tiny]),
        boxes=SimpleNamespace(cls=[0, 1, 0], conf=[0.92, 0.85, 0.70]),
        names={0: "crystal", 1: "bubble"},
    )

    segmenter = YoloSegmenter(model=_FakeYoloModel([fake_result]))
    image = np.zeros((200, 200, 3), dtype=np.uint8)

    dets = segmenter.detect(image, min_area_px=50.0, exclude_borders=True)
    assert len(dets) == 1
    assert dets[0].label == "crystal"
    assert dets[0].confidence == pytest.approx(0.92)
    assert dets[0].area_px == pytest.approx(2500.0)

    empty_segmenter = YoloSegmenter(model=_FakeYoloModel([SimpleNamespace(masks=None, boxes=None)]))
    assert empty_segmenter.detect(image) == []
