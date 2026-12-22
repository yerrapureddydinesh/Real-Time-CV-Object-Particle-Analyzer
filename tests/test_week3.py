"""Unit tests for Week 3 plotting, CSV bytes export, and video frame sampling."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.metrics import compute_particle_metrics
from src.plotting import (
    build_cumulative_psd_curve,
    build_psd_histogram,
    measurements_to_csv_bytes,
)
from src.segment_cv import detect_contours
from src.synthetic import generate_synthetic_particles
from src.video_utils import analyze_video_file


def _sample_measurements(pixels_per_micron: float = 2.0):
    mask = np.zeros((200, 200), dtype=np.uint8)
    for idx, radius in enumerate((12, 18, 24)):
        cv2.circle(mask, (40 + idx * 60, 100), radius, 255, -1)
    dets = detect_contours(mask, min_area_px=50.0)
    return compute_particle_metrics(dets, pixels_per_micron=pixels_per_micron)


def test_measurements_to_csv_bytes_handles_data_and_empty() -> None:
    empty_csv = measurements_to_csv_bytes([]).decode("utf-8")
    assert "equivalent_diameter_um" in empty_csv
    assert len(empty_csv.strip().splitlines()) == 1

    measurements = _sample_measurements()
    data_csv = measurements_to_csv_bytes(measurements).decode("utf-8")
    assert len(data_csv.strip().splitlines()) == 4


def test_plotly_psd_charts_build_traces() -> None:
    pytest.importorskip("plotly")
    measurements = _sample_measurements()

    hist_fig = build_psd_histogram(measurements, use_microns=True)
    cum_fig = build_cumulative_psd_curve(measurements, use_microns=True)
    empty_hist = build_psd_histogram([], use_microns=False)

    assert len(hist_fig.data) == 1
    assert len(cum_fig.data) == 1
    assert len(cum_fig.data[0].x) == 3
    assert len(empty_hist.data) == 0


def test_analyze_video_file_samples_frames(tmp_path: Path) -> None:
    video_path = tmp_path / "particles.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (640, 480),
    )
    assert writer.isOpened()

    frame, placed = generate_synthetic_particles(radii=(16, 22, 28), seed=5)
    for _ in range(6):
        writer.write(frame)
    writer.release()

    result = analyze_video_file(
        video_path,
        mode="watershed",
        min_area_px=50.0,
        pixels_per_micron=2.0,
        frame_stride=2,
        max_sampled_frames=10,
    )

    assert len(result["frames"]) == 3
    assert result["total_frames_read"] == 6
    assert result["avg_fps"] > 0.0
    assert len(result["all_measurements"]) == 3 * len(placed)


def test_analyze_video_file_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        analyze_video_file(tmp_path / "does_not_exist.mp4")


def test_streamlit_app_renders_cleanly() -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.metric) >= 5
    assert len(at.dataframe) == 1

