"""OpenCV preprocessing utilities for particle and object segmentation."""

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import cv2
import numpy as np


ThresholdMethod = Literal["otsu", "adaptive"]


@dataclass
class PreprocessConfig:
    """Configuration options for image preprocessing."""

    blur_kernel: int = 5
    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_grid_size: Tuple[int, int] = (8, 8)
    threshold_method: ThresholdMethod = "otsu"
    adaptive_block_size: int = 65
    adaptive_c: int = 6
    invert: bool = False
    morph_kernel_size: int = 3
    open_iterations: int = 1
    close_iterations: int = 1


def _ensure_odd(value: int, minimum: int = 3) -> int:
    val = max(value, minimum)
    return val if val % 2 == 1 else val + 1


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR, BGRA, or grayscale image to single-channel uint8 grayscale."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Normalize uneven illumination using Contrast Limited Adaptive Histogram Equalization."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    return clahe.apply(gray)


def denoise_image(gray: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Smooth high-frequency noise with a Gaussian filter."""
    if kernel_size <= 1:
        return gray
    k = _ensure_odd(kernel_size, minimum=3)
    return cv2.GaussianBlur(gray, (k, k), 0)


def threshold_particles(
    gray: np.ndarray,
    method: ThresholdMethod = "otsu",
    invert: bool = False,
    adaptive_block_size: int = 21,
    adaptive_c: int = 4,
) -> np.ndarray:
    """Create a binary mask (255 = foreground particle, 0 = background)."""
    if method == "otsu":
        thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, 0, 255, thresh_type + cv2.THRESH_OTSU)
        return mask

    if method == "adaptive":
        block_size = _ensure_odd(adaptive_block_size, minimum=3)
        thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        # OpenCV compares src against (local_mean - C), so bright-on-dark needs -C.
        c_value = adaptive_c if invert else -adaptive_c
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresh_type,
            block_size,
            c_value,
        )

    raise ValueError(f"Unsupported threshold method: {method}")


def clean_binary_mask(
    mask: np.ndarray,
    kernel_size: int = 3,
    open_iterations: int = 1,
    close_iterations: int = 1,
) -> np.ndarray:
    """Remove small speckles (opening) and fill small interior holes (closing)."""
    k = _ensure_odd(kernel_size, minimum=3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cleaned = mask.copy()
    if open_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_OPEN, kernel, iterations=open_iterations
        )
    if close_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_CLOSE, kernel, iterations=close_iterations
        )
    return cleaned


def preprocess_image(
    image: np.ndarray,
    config: Optional[PreprocessConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run full preprocessing and return (processed_gray, binary_mask)."""
    cfg = config or PreprocessConfig()
    gray = to_grayscale(image)
    if cfg.use_clahe:
        gray = apply_clahe(gray, cfg.clahe_clip_limit, cfg.clahe_grid_size)
    blurred = denoise_image(gray, cfg.blur_kernel)
    mask = threshold_particles(
        blurred,
        method=cfg.threshold_method,
        invert=cfg.invert,
        adaptive_block_size=cfg.adaptive_block_size,
        adaptive_c=cfg.adaptive_c,
    )
    cleaned = clean_binary_mask(
        mask,
        kernel_size=cfg.morph_kernel_size,
        open_iterations=cfg.open_iterations,
        close_iterations=cfg.close_iterations,
    )
    return blurred, cleaned

