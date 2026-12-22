"""Synthetic particle image generator for reproducible testing and demos."""

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def _finalize_canvas(
    canvas: np.ndarray,
    rng: np.random.Generator,
    noise_std: float,
) -> np.ndarray:
    if noise_std > 0:
        noise = rng.normal(0.0, noise_std, size=canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def generate_synthetic_particles(
    width: int = 640,
    height: int = 480,
    radii: Tuple[int, ...] = (12, 18, 24, 30, 16, 22, 28, 14),
    dark_on_light: bool = False,
    noise_std: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
    """Create a synthetic grayscale image with non-overlapping circles.

    Returns:
        (image, placed_circles) where each circle is (cx, cy, radius).
    """
    rng = np.random.default_rng(seed)
    bg_val = 230 if dark_on_light else 20
    fg_val = 40 if dark_on_light else 230

    canvas = np.full((height, width), bg_val, dtype=np.uint8)
    placed: List[Tuple[int, int, int]] = []

    for r in radii:
        margin = r + 10
        for _ in range(200):
            cx = int(rng.integers(margin, width - margin))
            cy = int(rng.integers(margin, height - margin))
            # Keep circles well separated so Week 1 contour baseline counts each individually.
            if all((cx - px) ** 2 + (cy - py) ** 2 >= (r + pr + 12) ** 2 for px, py, pr in placed):
                cv2.circle(canvas, (cx, cy), r, int(fg_val), thickness=-1)
                placed.append((cx, cy, r))
                break

    return _finalize_canvas(canvas, rng, noise_std), placed


def generate_overlapping_particles(
    width: int = 640,
    height: int = 480,
    dark_on_light: bool = False,
    noise_std: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
    """Create a synthetic image containing touching and overlapping circle pairs/clusters."""
    rng = np.random.default_rng(seed)
    bg_val = 230 if dark_on_light else 20
    fg_val = 40 if dark_on_light else 230

    canvas = np.full((height, width), bg_val, dtype=np.uint8)

    # Deliberately place overlapping pairs (same-size and mixed-size) plus a 3-particle cluster.
    placed: List[Tuple[int, int, int]] = [
        (140, 140, 32),
        (195, 140, 32),   # overlaps with (140, 140, 32)
        (420, 130, 34),
        (466, 145, 18),   # smaller particle touching larger one
        (185, 345, 28),
        (235, 345, 28),
        (210, 300, 26),   # 3-particle touching cluster
        (480, 340, 26),   # isolated particle
    ]

    for cx, cy, r in placed:
        cv2.circle(canvas, (cx, cy), r, int(fg_val), thickness=-1)

    return _finalize_canvas(canvas, rng, noise_std), placed


def generate_uneven_lighting_particles(
    width: int = 640,
    height: int = 480,
    seed: int = 15,
) -> Tuple[np.ndarray, int]:
    """Create dark-on-light particles over a strong diagonal illumination gradient."""
    base_bgr, placed = generate_synthetic_particles(
        width=width,
        height=height,
        radii=(14, 18, 22, 26, 16, 20, 24),
        dark_on_light=True,
        noise_std=3.0,
        seed=seed,
    )
    gray = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Add strong illumination gradient across x and y so plain global Otsu struggles.
    xs = np.linspace(-55.0, 45.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(-30.0, 30.0, height, dtype=np.float32)[:, None]
    shaded = np.clip(gray + xs + ys, 0, 255).astype(np.uint8)
    return cv2.cvtColor(shaded, cv2.COLOR_GRAY2BGR), len(placed)


def generate_elongated_crystals(
    width: int = 640,
    height: int = 480,
    seed: int = 23,
) -> Tuple[np.ndarray, int]:
    """Create rotated rod/ellipse crystal particles on a bright noisy background."""
    rng = np.random.default_rng(seed)
    canvas = np.full((height, width), 228, dtype=np.uint8)
    crystals = [
        ((140, 120), (42, 10), 25),
        ((320, 130), (36, 9), -35),
        ((500, 140), (46, 11), 60),
        ((160, 320), (38, 10), -15),
        ((340, 330), (44, 12), 45),
        ((500, 350), (30, 10), 80),
    ]
    for center, axes, angle in crystals:
        cv2.ellipse(canvas, center, axes, angle, 0, 360, 42, -1)
    return _finalize_canvas(canvas, rng, noise_std=5.0), len(crystals)


def generate_dense_mixed_sample(
    width: int = 640,
    height: int = 480,
    seed: int = 31,
) -> Tuple[np.ndarray, int]:
    """Create mixed small/large overlapping particles plus 1 clipped border particle."""
    rng = np.random.default_rng(seed)
    canvas = np.full((height, width), 230, dtype=np.uint8)
    interior = [
        (130, 120, 28),
        (178, 125, 22),
        (360, 130, 32),
        (408, 135, 18),
        (230, 310, 26),
        (278, 310, 26),
        (490, 310, 20),
    ]
    for cx, cy, r in interior:
        cv2.circle(canvas, (cx, cy), r, 40, -1)
    # Border-clipped particle (should be excluded when exclude_borders=True)
    cv2.circle(canvas, (6, 240), 18, 40, -1)
    return _finalize_canvas(canvas, rng, noise_std=5.0), len(interior)


def create_diverse_sample_suite(samples_dir: Path) -> List[Dict[str, object]]:
    """Save 6 diverse test samples in samples_dir and return ground-truth metadata."""
    samples_dir.mkdir(parents=True, exist_ok=True)

    img_sep, placed_sep = generate_synthetic_particles(dark_on_light=True, noise_std=5.0, seed=10)
    img_ovl, placed_ovl = generate_overlapping_particles(dark_on_light=True, noise_std=5.0, seed=10)
    img_grad, count_grad = generate_uneven_lighting_particles(seed=15)
    img_noise, placed_noise = generate_synthetic_particles(
        radii=(16, 22, 28, 20, 26, 30), dark_on_light=True, noise_std=14.0, seed=19
    )
    img_cryst, count_cryst = generate_elongated_crystals(seed=23)
    img_dense, count_dense = generate_dense_mixed_sample(seed=31)

    suite = [
        {
            "filename": "sample_separated.png",
            "image": img_sep,
            "expected_count": len(placed_sep),
            "mode": "contours",
            "method": "otsu",
            "invert": True,
            "exclude_borders": False,
            "description": "Separated circular particles (brightfield)",
        },
        {
            "filename": "sample_overlapping.png",
            "image": img_ovl,
            "expected_count": len(placed_ovl),
            "mode": "watershed",
            "method": "otsu",
            "invert": True,
            "exclude_borders": False,
            "description": "Touching pairs and 3-particle cluster",
        },
        {
            "filename": "sample_uneven_lighting.png",
            "image": img_grad,
            "expected_count": count_grad,
            "mode": "contours",
            "method": "adaptive",
            "invert": True,
            "exclude_borders": False,
            "description": "Strong diagonal illumination gradient",
        },
        {
            "filename": "sample_high_noise.png",
            "image": img_noise,
            "expected_count": len(placed_noise),
            "mode": "contours",
            "method": "otsu",
            "invert": True,
            "exclude_borders": False,
            "description": "Heavy Gaussian sensor noise (std=14)",
        },
        {
            "filename": "sample_elongated_crystals.png",
            "image": img_cryst,
            "expected_count": count_cryst,
            "mode": "contours",
            "method": "otsu",
            "invert": True,
            "exclude_borders": False,
            "description": "Rotated rod/crystal particles (high aspect ratio)",
        },
        {
            "filename": "sample_dense_mixed.png",
            "image": img_dense,
            "expected_count": count_dense,
            "mode": "watershed",
            "method": "otsu",
            "invert": True,
            "exclude_borders": True,
            "description": "Mixed-size overlaps + clipped border particle",
        },
    ]

    for item in suite:
        cv2.imwrite(str(samples_dir / str(item["filename"])), item["image"])

    return suite


