"""Video frame sampling and batch analysis helpers for Streamlit and CLI."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from src.metrics import ParticleMeasurement, compute_particle_metrics, compute_psd_summary
from src.preprocess import PreprocessConfig
from src.segment_cv import SegmentationMode, analyze_image


@dataclass
class FrameAnalysisResult:
    """Analysis output for a single sampled video frame."""

    frame_index: int
    original_bgr: np.ndarray
    annotated_bgr: np.ndarray
    mask: np.ndarray
    measurements: List[ParticleMeasurement]
    elapsed_ms: float


def analyze_video_file(
    video_path: Path,
    preprocess_config: Optional[PreprocessConfig] = None,
    mode: SegmentationMode = "watershed",
    min_area_px: float = 25.0,
    max_area_px: Optional[float] = None,
    exclude_borders: bool = False,
    pixels_per_micron: Optional[float] = None,
    frame_stride: int = 5,
    max_sampled_frames: int = 25,
    yolo_model_path: str = "yolov8n-seg.pt",
    yolo_conf: float = 0.25,
) -> Dict[str, object]:
    """Sample frames from a video file and run particle/object analysis on each."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    stride = max(int(frame_stride), 1)
    limit = max(int(max_sampled_frames), 1)

    frames: List[FrameAnalysisResult] = []
    all_measurements: List[ParticleMeasurement] = []
    frame_idx = 0

    try:
        while len(frames) < limit:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if frame_idx % stride == 0:
                t0 = time.perf_counter()
                detections, mask, annotated = analyze_image(
                    frame,
                    preprocess_config=preprocess_config,
                    min_area_px=min_area_px,
                    max_area_px=max_area_px,
                    exclude_borders=exclude_borders,
                    mode=mode,
                    yolo_model_path=yolo_model_path,
                    yolo_conf=yolo_conf,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                measurements = compute_particle_metrics(
                    detections, pixels_per_micron=pixels_per_micron
                )
                frames.append(
                    FrameAnalysisResult(
                        frame_index=frame_idx,
                        original_bgr=frame,
                        annotated_bgr=annotated,
                        mask=mask,
                        measurements=measurements,
                        elapsed_ms=round(elapsed_ms, 2),
                    )
                )
                all_measurements.extend(measurements)

            frame_idx += 1
    finally:
        cap.release()

    avg_ms = (
        sum(item.elapsed_ms for item in frames) / len(frames) if frames else 0.0
    )
    avg_fps = round(1000.0 / avg_ms, 1) if avg_ms > 0 else 0.0

    return {
        "frames": frames,
        "all_measurements": all_measurements,
        "psd_summary": compute_psd_summary(all_measurements),
        "avg_fps": avg_fps,
        "total_frames_read": frame_idx,
    }
