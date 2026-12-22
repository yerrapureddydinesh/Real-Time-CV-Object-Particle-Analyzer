"""Interactive Streamlit dashboard for Real-Time CV Object & Particle Size Analysis."""

import tempfile
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import streamlit as st

from src.calibration import scale_from_reference
from src.metrics import (
    ParticleMeasurement,
    compute_particle_metrics,
    compute_psd_summary,
    measurements_to_dataframe,
)
from src.plotting import (
    build_cumulative_psd_curve,
    build_psd_histogram,
    measurements_to_csv_bytes,
)
from src.preprocess import PreprocessConfig
from src.segment_cv import analyze_image
from src.synthetic import generate_overlapping_particles, generate_synthetic_particles
from src.video_utils import analyze_video_file


SAMPLES_DIR = Path("samples")


def _bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr.ndim == 2:
        return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _decode_uploaded_image(uploaded_file) -> np.ndarray:
    data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode the uploaded image file.")
    return image


def _render_kpis(
    measurements: List[ParticleMeasurement],
    use_microns: bool,
    fps_label: Optional[str] = None,
) -> None:
    psd = compute_psd_summary(measurements)
    unit = "µm" if (use_microns and psd["d50_um"] is not None) else "px"
    suffix = "um" if unit == "µm" else "px"

    mean_circ = (
        sum(m.circularity for m in measurements) / len(measurements)
        if measurements
        else 0.0
    )

    cols = st.columns(6 if fps_label else 5)
    cols[0].metric("Particle Count", psd["count"])
    cols[1].metric(
        f"D10 ({unit})",
        f"{psd[f'd10_{suffix}']:.2f}" if psd[f"d10_{suffix}"] is not None else "-",
    )
    cols[2].metric(
        f"D50 Median ({unit})",
        f"{psd[f'd50_{suffix}']:.2f}" if psd[f"d50_{suffix}"] is not None else "-",
    )
    cols[3].metric(
        f"D90 ({unit})",
        f"{psd[f'd90_{suffix}']:.2f}" if psd[f"d90_{suffix}"] is not None else "-",
    )
    cols[4].metric("Mean Circularity", f"{mean_circ:.3f}" if measurements else "-")
    if fps_label:
        cols[5].metric("Throughput", fps_label)


def _render_psd_and_table(
    measurements: List[ParticleMeasurement],
    use_microns: bool,
    csv_filename: str,
) -> None:
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(
            build_psd_histogram(measurements, use_microns=use_microns),
            width="stretch",
        )
    with chart_col2:
        st.plotly_chart(
            build_cumulative_psd_curve(measurements, use_microns=use_microns),
            width="stretch",
        )

    st.subheader("Per-Particle Measurements")
    df = measurements_to_dataframe(measurements)
    st.dataframe(df, width="stretch", hide_index=True)

    st.download_button(
        label="Download CSV Report",
        data=measurements_to_csv_bytes(measurements),
        file_name=csv_filename,
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(
        page_title="Real-Time CV Object & Particle Size Analyzer",
        layout="wide",
    )
    st.title("Real-Time CV Object & Particle Size Analyzer")
    st.caption(
        "Detect, separate, and measure objects/particles with OpenCV Contours, "
        "Watershed, or YOLOv8-seg."
    )

    with st.sidebar:
        st.header("1. Input Source")
        source_type = st.radio(
            "Choose input",
            ("Sample Image", "Upload Image", "Upload Video", "Synthetic Generator"),
        )

        uploaded_image = None
        uploaded_video = None
        sample_choice = None
        synth_overlapping = True
        synth_noise = 5.0

        if source_type == "Sample Image":
            available = sorted(SAMPLES_DIR.glob("*.png")) if SAMPLES_DIR.exists() else []
            if available:
                sample_choice = st.selectbox(
                    "Sample file", available, format_func=lambda p: p.name
                )
            else:
                st.warning("No sample PNGs found in samples/. Using synthetic image.")
        elif source_type == "Upload Image":
            uploaded_image = st.file_uploader(
                "Upload an image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
            )
        elif source_type == "Upload Video":
            uploaded_video = st.file_uploader(
                "Upload a video", type=["mp4", "avi", "mov", "mkv"]
            )
            frame_stride = st.slider("Sample every N frames", 1, 30, 5)
            max_frames = st.slider("Max frames to process", 5, 60, 20)
        else:
            synth_overlapping = st.checkbox("Include overlapping particles", value=True)
            synth_noise = st.slider("Gaussian noise", 0.0, 15.0, 5.0, 1.0)

        st.header("2. Segmentation")
        mode = st.selectbox("Mode", ("watershed", "contours", "yolo"))
        yolo_conf = 0.25
        yolo_model = "yolov8n-seg.pt"
        if mode == "yolo":
            yolo_model = st.text_input("YOLOv8-seg weights", value="yolov8n-seg.pt")
            yolo_conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)

        default_invert = source_type == "Sample Image"
        invert = st.checkbox(
            "Dark particles on light background (invert)", value=default_invert
        )
        thresh_method = st.selectbox("Threshold method", ("otsu", "adaptive"))
        adaptive_block_size = 65
        if thresh_method == "adaptive":
            adaptive_block_size = st.slider("Adaptive block size", 15, 151, 65, step=4)
        use_clahe = st.checkbox("Apply CLAHE lighting normalization", value=True)
        blur_kernel = st.slider("Blur kernel size", 1, 15, 5, step=2)
        min_area = st.slider("Minimum area (px)", 10, 1000, 50, step=10)
        max_area_enabled = st.checkbox("Enable max area filter", value=False)
        max_area = (
            float(st.slider("Maximum area (px)", 500, 50000, 10000, step=250))
            if max_area_enabled
            else None
        )
        exclude_borders = st.checkbox("Exclude border particles", value=False)

        st.header("3. Micron Calibration")
        use_microns = st.checkbox("Convert pixels to microns (µm)", value=True)
        ppm: Optional[float] = None
        if use_microns:
            cal_method = st.radio(
                "Calibration method", ("Direct (px / µm)", "Scale bar reference")
            )
            if cal_method == "Direct (px / µm)":
                ppm = st.number_input(
                    "Pixels per micron", min_value=0.01, value=2.5, step=0.1
                )
            else:
                ref_px = st.number_input(
                    "Scale bar length (px)", min_value=1.0, value=250.0, step=5.0
                )
                ref_um = st.number_input(
                    "Scale bar length (µm)", min_value=0.1, value=100.0, step=5.0
                )
                ppm = scale_from_reference(ref_px, ref_um)
                st.info(f"Computed scale: {ppm:.3f} px/µm")

    preprocess_cfg = PreprocessConfig(
        blur_kernel=blur_kernel,
        use_clahe=use_clahe,
        threshold_method=thresh_method,
        adaptive_block_size=adaptive_block_size,
        invert=invert,
    )

    if source_type == "Upload Video":
        if uploaded_video is None:
            st.info("Upload a video file in the sidebar to run frame-by-frame analysis.")
            return

        suffix = Path(uploaded_video.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_video.getvalue())
            tmp_path = Path(tmp.name)

        try:
            with st.spinner("Processing video frames..."):
                video_res = analyze_video_file(
                    tmp_path,
                    preprocess_config=preprocess_cfg,
                    mode=mode,
                    min_area_px=float(min_area),
                    max_area_px=max_area,
                    exclude_borders=exclude_borders,
                    pixels_per_micron=ppm,
                    frame_stride=frame_stride,
                    max_sampled_frames=max_frames,
                    yolo_model_path=yolo_model,
                    yolo_conf=yolo_conf,
                )
        except ImportError as exc:
            st.error(str(exc))
            return
        finally:
            tmp_path.unlink(missing_ok=True)

        frames = video_res["frames"]
        if not frames:
            st.warning("No frames could be read from the uploaded video.")
            return

        all_measurements = video_res["all_measurements"]
        _render_kpis(
            all_measurements,
            use_microns=use_microns,
            fps_label=f"{video_res['avg_fps']} FPS",
        )

        selected_idx = (
            st.slider("Inspect sampled frame", 0, len(frames) - 1, 0)
            if len(frames) > 1
            else 0
        )
        chosen = frames[selected_idx]
        col_a, col_b = st.columns(2)
        col_a.image(
            _bgr_to_rgb(chosen.original_bgr),
            caption=f"Original (Frame {chosen.frame_index})",
            width="stretch",
        )
        col_b.image(
            _bgr_to_rgb(chosen.annotated_bgr),
            caption=f"Segmented ({len(chosen.measurements)} detected, {chosen.elapsed_ms:.1f} ms)",
            width="stretch",
        )

        _render_psd_and_table(
            all_measurements,
            use_microns=use_microns,
            csv_filename="video_particle_report.csv",
        )
        return

    # Single-image pipeline
    if source_type == "Upload Image":
        if uploaded_image is None:
            st.info("Upload an image in the sidebar or pick Sample Image to begin.")
            return
        image_bgr = _decode_uploaded_image(uploaded_image)
    elif source_type == "Sample Image" and sample_choice is not None:
        image_bgr = cv2.imread(str(sample_choice))
    else:
        if synth_overlapping:
            image_bgr, _ = generate_overlapping_particles(
                dark_on_light=invert, noise_std=synth_noise
            )
        else:
            image_bgr, _ = generate_synthetic_particles(
                dark_on_light=invert, noise_std=synth_noise
            )

    t0 = time.perf_counter()
    try:
        detections, mask, annotated_bgr = analyze_image(
            image_bgr,
            preprocess_config=preprocess_cfg,
            min_area_px=float(min_area),
            max_area_px=max_area,
            exclude_borders=exclude_borders,
            mode=mode,
            yolo_model_path=yolo_model,
            yolo_conf=yolo_conf,
        )
    except ImportError as exc:
        st.error(str(exc))
        return

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    fps_est = 1000.0 / elapsed_ms if elapsed_ms > 0 else 0.0
    measurements = compute_particle_metrics(detections, pixels_per_micron=ppm)

    _render_kpis(
        measurements,
        use_microns=use_microns,
        fps_label=f"{fps_est:.1f} FPS ({elapsed_ms:.0f} ms)",
    )

    col_orig, col_seg = st.columns(2)
    with col_orig:
        st.image(_bgr_to_rgb(image_bgr), caption="Original Image", width="stretch")
    with col_seg:
        st.image(
            _bgr_to_rgb(annotated_bgr),
            caption=f"Segmented Overlay ({mode})",
            width="stretch",
        )

    with st.expander("View Binary Mask"):
        st.image(mask, caption="Preprocessed Binary Mask", width="stretch")

    _render_psd_and_table(
        measurements,
        use_microns=use_microns,
        csv_filename="particle_size_report.csv",
    )


if __name__ == "__main__":
    main()
