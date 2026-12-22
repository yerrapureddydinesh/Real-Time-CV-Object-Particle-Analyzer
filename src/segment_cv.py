"""OpenCV contour and Watershed object/particle detection."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Tuple

import cv2
import numpy as np

from src.metrics import (
    compute_particle_metrics,
    compute_psd_summary,
    format_summary_table,
    save_measurements_csv,
)
from src.preprocess import PreprocessConfig, preprocess_image
from src.synthetic import generate_overlapping_particles, generate_synthetic_particles


SegmentationMode = Literal["contours", "watershed", "yolo"]


@dataclass
class ParticleDetection:
    """Measurements for a single detected contour or segmented region."""

    particle_id: int
    area_px: float
    perimeter_px: float
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    contour: np.ndarray
    label: str = "particle"
    confidence: Optional[float] = None


def _touches_border(
    bbox: Tuple[int, int, int, int], width: int, height: int, margin: int = 0
) -> bool:
    x, y, w, h = bbox
    return (
        x <= margin
        or y <= margin
        or (x + w) >= (width - margin)
        or (y + h) >= (height - margin)
    )


def _compute_centroid(contour: np.ndarray, bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    moments = cv2.moments(contour)
    if moments["m00"] > 0:
        return moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
    x, y, w, h = bbox
    return x + w / 2.0, y + h / 2.0


def _contours_to_detections(
    contours: List[np.ndarray],
    width: int,
    height: int,
    min_area_px: float,
    max_area_px: Optional[float],
    exclude_borders: bool,
    border_margin: int = 0,
) -> List[ParticleDetection]:
    """Filter contours by area/border and assign deterministic IDs."""
    # Sort top-to-bottom, left-to-right so particle IDs stay deterministic.
    sorted_contours = sorted(
        contours, key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0])
    )

    detections: List[ParticleDetection] = []
    for cnt in sorted_contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_px:
            continue
        if max_area_px is not None and area > max_area_px:
            continue

        bbox = cv2.boundingRect(cnt)
        if exclude_borders and _touches_border(bbox, width, height, margin=border_margin):
            continue

        perimeter = float(cv2.arcLength(cnt, closed=True))
        cx, cy = _compute_centroid(cnt, bbox)

        detections.append(
            ParticleDetection(
                particle_id=len(detections) + 1,
                area_px=area,
                perimeter_px=perimeter,
                bbox=bbox,
                centroid=(cx, cy),
                contour=cnt,
            )
        )

    return detections


def detect_contours(
    mask: np.ndarray,
    min_area_px: float = 25.0,
    max_area_px: Optional[float] = None,
    exclude_borders: bool = False,
) -> List[ParticleDetection]:
    """Find external contours in a binary mask and return filtered detections."""
    if mask is None or mask.size == 0:
        raise ValueError("Binary mask is empty or None.")

    height, width = mask.shape[:2]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return _contours_to_detections(
        list(contours), width, height, min_area_px, max_area_px, exclude_borders
    )


def detect_watershed(
    mask: np.ndarray,
    min_area_px: float = 25.0,
    max_area_px: Optional[float] = None,
    exclude_borders: bool = False,
    peak_min_distance: int = 15,
    min_peak_dist: float = 2.0,
) -> List[ParticleDetection]:
    """Split touching/overlapping particles using distance transform + Watershed."""
    if mask is None or mask.size == 0:
        raise ValueError("Binary mask is empty or None.")

    if cv2.countNonZero(mask) == 0:
        return []

    height, width = mask.shape[:2]
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_bg = cv2.dilate(mask, morph_kernel, iterations=2)

    # Local peaks in the smoothed distance map seed each particle, even across mixed sizes.
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)
    peak_k = max(peak_min_distance, 3)
    if peak_k % 2 == 0:
        peak_k += 1
    peak_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (peak_k, peak_k))
    local_max = cv2.dilate(dist_smooth, peak_kernel)

    sure_fg = np.where(
        (dist_smooth >= min_peak_dist) & (dist_smooth == local_max) & (mask > 0),
        255,
        0,
    ).astype(np.uint8)

    if cv2.countNonZero(sure_fg) == 0:
        return detect_contours(
            mask,
            min_area_px=min_area_px,
            max_area_px=max_area_px,
            exclude_borders=exclude_borders,
        )

    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    # Flood the binary mask so seeds expand evenly inside blobs and stop at mask edges.
    landscape = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.watershed(landscape, markers)

    region_contours: List[np.ndarray] = []
    for label in range(2, int(markers.max()) + 1):
        region_mask = np.where(markers == label, 255, 0).astype(np.uint8)
        cnts, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            region_contours.append(max(cnts, key=cv2.contourArea))

    # cv2.watershed marks the 1px outer image frame as -1, so border regions sit at margin=1.
    return _contours_to_detections(
        region_contours,
        width,
        height,
        min_area_px,
        max_area_px,
        exclude_borders,
        border_margin=1,
    )


def draw_detections(
    image: np.ndarray,
    detections: List[ParticleDetection],
    draw_boxes: bool = True,
    draw_contours: bool = True,
    show_area: bool = True,
) -> np.ndarray:
    """Draw bounding boxes, contours, and pixel areas onto a copy of the image."""
    if image.ndim == 2:
        annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        annotated = image.copy()

    for det in detections:
        x, y, w, h = det.bbox
        if draw_contours:
            cv2.drawContours(annotated, [det.contour], -1, (0, 255, 0), 2)
        if draw_boxes:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 160, 0), 1)

        label = f"#{det.particle_id}"
        if det.label != "particle":
            label = f"{label} {det.label}"
        if show_area:
            label = f"{label}: {int(round(det.area_px))}px"
        text_y = max(y - 6, 15)
        cv2.putText(
            annotated,
            label,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        annotated,
        f"Count: {len(detections)}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return annotated


def analyze_image(
    image: np.ndarray,
    preprocess_config: Optional[PreprocessConfig] = None,
    min_area_px: float = 25.0,
    max_area_px: Optional[float] = None,
    exclude_borders: bool = False,
    mode: SegmentationMode = "contours",
    peak_min_distance: int = 15,
    yolo_model_path: str = "yolov8n-seg.pt",
    yolo_conf: float = 0.25,
) -> Tuple[List[ParticleDetection], np.ndarray, np.ndarray]:
    """Preprocess an image, segment particles, and render annotations."""
    if mode == "yolo":
        from src.segment_yolo import YoloSegmenter

        height, width = image.shape[:2]
        segmenter = YoloSegmenter(model_path=yolo_model_path)
        detections = segmenter.detect(
            image,
            conf=yolo_conf,
            min_area_px=min_area_px,
            max_area_px=max_area_px,
            exclude_borders=exclude_borders,
        )
        mask = np.zeros((height, width), dtype=np.uint8)
        if detections:
            cv2.drawContours(mask, [det.contour for det in detections], -1, 255, -1)
    elif mode in ("contours", "watershed"):
        _, mask = preprocess_image(image, preprocess_config)
        if mode == "watershed":
            detections = detect_watershed(
                mask,
                min_area_px=min_area_px,
                max_area_px=max_area_px,
                exclude_borders=exclude_borders,
                peak_min_distance=peak_min_distance,
            )
        else:
            detections = detect_contours(
                mask,
                min_area_px=min_area_px,
                max_area_px=max_area_px,
                exclude_borders=exclude_borders,
            )
    else:
        raise ValueError(f"Unsupported segmentation mode: {mode}")

    annotated = draw_detections(image, detections)
    return detections, mask, annotated


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenCV and YOLOv8-seg particle analyzer.")
    parser.add_argument("--image", type=Path, help="Path to an input image.")
    parser.add_argument("--demo", action="store_true", help="Run on a generated synthetic image.")
    parser.add_argument(
        "--overlapping",
        action="store_true",
        help="Use overlapping synthetic particles when running --demo.",
    )
    parser.add_argument(
        "--mode",
        choices=("contours", "watershed", "yolo"),
        default="contours",
        help="Segmentation mode.",
    )
    parser.add_argument(
        "--method",
        choices=("otsu", "adaptive"),
        default="otsu",
        help="Thresholding method.",
    )
    parser.add_argument("--invert", action="store_true", help="Set if particles are darker than background.")
    parser.add_argument("--min-area", type=float, default=25.0, help="Minimum contour area in pixels.")
    parser.add_argument("--exclude-borders", action="store_true", help="Ignore particles touching image borders.")
    parser.add_argument("--ppm", type=float, default=None, help="Calibration scale in pixels per micron.")
    parser.add_argument("--yolo-model", type=str, default="yolov8n-seg.pt", help="YOLOv8-seg weights path.")
    parser.add_argument("--yolo-conf", type=float, default=0.25, help="YOLOv8 confidence threshold.")
    parser.add_argument("--csv-out", type=Path, default=None, help="Optional path to export CSV table.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/annotated.png"),
        help="Path to save the annotated output image.",
    )
    args = parser.parse_args()

    if args.demo or args.image is None:
        if args.overlapping:
            image, _ = generate_overlapping_particles(dark_on_light=args.invert)
            source_label = "overlapping synthetic demo"
        else:
            image, _ = generate_synthetic_particles(dark_on_light=args.invert)
            source_label = "synthetic demo"
    else:
        image = cv2.imread(str(args.image))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        source_label = str(args.image)

    cfg = PreprocessConfig(threshold_method=args.method, invert=args.invert)
    detections, _, annotated = analyze_image(
        image,
        preprocess_config=cfg,
        min_area_px=args.min_area,
        exclude_borders=args.exclude_borders,
        mode=args.mode,
        yolo_model_path=args.yolo_model,
        yolo_conf=args.yolo_conf,
    )

    measurements = compute_particle_metrics(detections, pixels_per_micron=args.ppm)
    psd = compute_psd_summary(measurements)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), annotated)

    print(f"Analyzed {source_label} ({args.mode}) -> detected {len(measurements)} particle(s)")
    print(format_summary_table(measurements))
    if psd["count"]:
        if psd["d50_um"] is not None:
            print(
                f"PSD (um): D10={psd['d10_um']}, D50={psd['d50_um']}, D90={psd['d90_um']} "
                f"(mean={psd['mean_d_eq_um']})"
            )
        else:
            print(
                f"PSD (px): D10={psd['d10_px']}, D50={psd['d50_px']}, D90={psd['d90_px']} "
                f"(mean={psd['mean_d_eq_px']})"
            )

    if args.csv_out is not None:
        csv_path = save_measurements_csv(measurements, args.csv_out)
        print(f"Saved CSV report to: {csv_path}")

    print(f"Saved annotated image to: {args.output}")


if __name__ == "__main__":
    main()
