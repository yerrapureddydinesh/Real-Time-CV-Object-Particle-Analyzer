"""YOLOv8-seg instance segmentation wrapper for complex/overlapping objects."""

from typing import Any, List, Optional

import cv2
import numpy as np

from src.segment_cv import ParticleDetection, _compute_centroid, _touches_border


class YoloSegmenter:
    """Lazy wrapper around an Ultralytics YOLOv8-seg model."""

    def __init__(self, model_path: str = "yolov8n-seg.pt", model: Optional[Any] = None) -> None:
        self.model_path = model_path
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError(
                    "ultralytics is required for YOLOv8-seg mode. "
                    "Install it with: pip install ultralytics"
                ) from exc
            self._model = YOLO(self.model_path)
        return self._model

    def detect(
        self,
        image: np.ndarray,
        conf: float = 0.25,
        imgsz: int = 640,
        min_area_px: float = 25.0,
        max_area_px: Optional[float] = None,
        exclude_borders: bool = False,
    ) -> List[ParticleDetection]:
        """Run YOLOv8-seg inference and return ParticleDetection objects."""
        if image is None or image.size == 0:
            raise ValueError("Input image is empty or None.")

        if image.ndim == 2:
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        else:
            bgr = image

        height, width = bgr.shape[:2]
        model = self._get_model()
        results = model.predict(bgr, conf=conf, imgsz=imgsz, verbose=False)
        if not results:
            return []

        result = results[0]
        if result.masks is None or not result.masks.xy:
            return []

        names = getattr(result, "names", {}) or {}
        boxes = result.boxes

        raw_items = []
        for idx, poly in enumerate(result.masks.xy):
            if poly is None or len(poly) < 3:
                continue

            contour = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
            area = float(cv2.contourArea(contour))
            if area < min_area_px:
                continue
            if max_area_px is not None and area > max_area_px:
                continue

            bbox = cv2.boundingRect(contour)
            if exclude_borders and _touches_border(bbox, width, height):
                continue

            perimeter = float(cv2.arcLength(contour, closed=True))
            cx, cy = _compute_centroid(contour, bbox)

            label = "object"
            score: Optional[float] = None
            cls_seq = getattr(boxes, "cls", None) if boxes is not None else None
            conf_seq = getattr(boxes, "conf", None) if boxes is not None else None
            if cls_seq is not None and idx < len(cls_seq):
                cls_id = int(cls_seq[idx].item()) if hasattr(cls_seq[idx], "item") else int(cls_seq[idx])
                label = str(names.get(cls_id, cls_id))
            if conf_seq is not None and idx < len(conf_seq):
                score = float(conf_seq[idx].item()) if hasattr(conf_seq[idx], "item") else float(conf_seq[idx])

            raw_items.append((bbox, area, perimeter, (cx, cy), contour, label, score))

        # Sort deterministically top-to-bottom, left-to-right.
        raw_items.sort(key=lambda item: (item[0][1], item[0][0]))

        detections: List[ParticleDetection] = []
        for bbox, area, perimeter, centroid, contour, label, score in raw_items:
            detections.append(
                ParticleDetection(
                    particle_id=len(detections) + 1,
                    area_px=area,
                    perimeter_px=perimeter,
                    bbox=bbox,
                    centroid=centroid,
                    contour=contour,
                    label=label,
                    confidence=score,
                )
            )

        return detections
