"""Batch evaluation runner across diverse sample images."""

import time
from pathlib import Path
from typing import Dict, List

import cv2

from src.metrics import compute_particle_metrics, compute_psd_summary
from src.preprocess import PreprocessConfig
from src.segment_cv import analyze_image
from src.synthetic import create_diverse_sample_suite


def evaluate_sample_suite(samples_dir: Path = Path("samples")) -> List[Dict[str, object]]:
    """Run the analyzer across all 6 diverse sample images and collect accuracy/speed."""
    suite = create_diverse_sample_suite(samples_dir)
    results: List[Dict[str, object]] = []

    for item in suite:
        image_path = samples_dir / str(item["filename"])
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Missing sample image: {image_path}")

        cfg = PreprocessConfig(
            threshold_method=str(item["method"]),  # type: ignore[arg-type]
            invert=bool(item["invert"]),
            adaptive_block_size=75,
            adaptive_c=8,
        )

        t0 = time.perf_counter()
        detections, _, _ = analyze_image(
            image,
            preprocess_config=cfg,
            min_area_px=100.0,
            exclude_borders=bool(item["exclude_borders"]),
            mode=str(item["mode"]),  # type: ignore[arg-type]
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        measurements = compute_particle_metrics(detections, pixels_per_micron=2.5)
        psd = compute_psd_summary(measurements)
        mean_ar = (
            sum(m.aspect_ratio for m in measurements) / len(measurements)
            if measurements
            else 0.0
        )

        results.append(
            {
                "filename": item["filename"],
                "description": item["description"],
                "mode": f"{item['mode']}/{item['method']}",
                "expected": int(item["expected_count"]),  # type: ignore[arg-type]
                "detected": len(measurements),
                "d50_um": psd["d50_um"],
                "mean_ar": round(mean_ar, 2),
                "elapsed_ms": round(elapsed_ms, 1),
            }
        )

    return results


def main() -> None:
    rows = evaluate_sample_suite()
    header = (
        f"{'Sample':<30}  {'Pipeline':<18}  {'Exp':>3}  {'Det':>3}  "
        f"{'D50(um)':>7}  {'MeanAR':>6}  {'Time(ms)':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        d50 = f"{r['d50_um']:.2f}" if r["d50_um"] is not None else "-"
        print(
            f"{str(r['filename']):<30}  {str(r['mode']):<18}  "
            f"{r['expected']:>3}  {r['detected']:>3}  {d50:>7}  "
            f"{r['mean_ar']:>6.2f}  {r['elapsed_ms']:>8.1f}"
        )


if __name__ == "__main__":
    main()
