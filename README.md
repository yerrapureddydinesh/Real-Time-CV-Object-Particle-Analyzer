# Real-Time CV Object & Particle Size Analyzer

A Python computer vision pipeline and interactive Streamlit dashboard for detecting, separating, and measuring particles or objects in microscope images and video streams.

## Features
- Image preprocessing with grayscale conversion, CLAHE illumination normalization, Gaussian denoising, Otsu/adaptive thresholding, and morphological open/close cleanup.
- Contour detection for separated particles and distance-transform Watershed segmentation for touching or overlapping clusters.
- Optional YOLOv8-seg instance segmentation wrapper for general or complex optical scenes.
- Per-particle geometric metrics: pixel and micron area, equivalent circular diameter, rotated aspect ratio (via cv2.minAreaRect), circularity, and D10 / D50 / D90 Particle Size Distribution (PSD) percentiles.
- Interactive Streamlit web app with sample images, image/video upload, synthetic test generator, pixel-to-micron calibration, Plotly PSD histogram and cumulative curve, and CSV export.

## Project Structure
Real-Time-CV-Object-Particle-Analyzer/
- app.py (Streamlit web dashboard)
- src/preprocess.py (grayscale, CLAHE, denoising, Otsu/adaptive thresholding, morphology)
- src/segment_cv.py (OpenCV contours, Watershed segmentation, and CLI)
- src/segment_yolo.py (YOLOv8-seg wrapper)
- src/calibration.py (pixel-to-micron conversions)
- src/metrics.py (particle geometry, D10/D50/D90 PSD summary, table and CSV export)
- src/plotting.py (Plotly histogram, cumulative PSD curve, CSV bytes helper)
- src/video_utils.py (video frame sampling and FPS telemetry)
- src/synthetic.py (synthetic separated, overlapping, gradient, and crystal sample generators)
- src/evaluate.py (batch evaluation across 6 diverse test samples)
- samples/ (6 test images covering clean, overlapping, noisy, gradient, crystal, and mixed cases)
- tests/ (25 pytest unit and integration checks)
- packages.txt and .streamlit/config.toml (Streamlit Cloud setup)

## Quick Start (Local)

1. Create a virtual environment and install dependencies:
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt

2. Launch the Streamlit dashboard:
   streamlit run app.py

3. Or run from the command line:
   python -m src.segment_cv --image samples/sample_overlapping.png --mode watershed --invert --ppm 2.5 --csv-out outputs/report.csv

4. Run tests and the 6-sample evaluation benchmark:
   pytest -v
   python -m src.evaluate

## Evaluation Results Across 6 Diverse Samples (at 2.5 px/um)
- sample_separated.png (contours/otsu): 8 / 8 detected, D50 = 15.56 um, Mean AR = 1.00, 6.5 ms
- sample_overlapping.png (watershed/otsu): 8 / 8 detected, D50 = 20.95 um, Mean AR = 1.07, 27.7 ms
- sample_uneven_lighting.png (contours/adaptive): 7 / 7 detected, D50 = 15.76 um, Mean AR = 1.01, 7.4 ms
- sample_high_noise.png (contours/otsu): 6 / 6 detected, D50 = 18.81 um, Mean AR = 1.03, 3.1 ms
- sample_elongated_crystals.png (contours/otsu): 6 / 6 detected, D50 = 16.04 um, Mean AR = 3.70, 3.4 ms
- sample_dense_mixed.png (watershed/otsu, border excluded): 7 / 7 detected, D50 = 19.62 um, Mean AR = 1.06, 28.3 ms

## Known Limitations
- Heavily fused particles whose overlap center is thicker than individual particle lobes cannot be split by distance-transform peaks alone and need instance segmentation or shape priors.
- Severe uneven lighting causes global Otsu thresholding to fail unless CLAHE or adaptive thresholding (with a block size larger than particle diameter) is used.
- Default YOLOv8-seg weights (yolov8n-seg.pt) are trained on COCO everyday objects, so specialized microscope crystals require fine-tuning on domain data.
- Micron measurements depend on an accurate user-provided pixels-per-micron or scale-bar calibration value.
- Video processing analyzes sampled frames independently rather than tracking persistent particle IDs across frames.

## Deployment & Demo
- Live Streamlit App: Add your Streamlit Cloud URL here after deploying app.py from GitHub
- 2-Minute Demo Video: Add your demo recording link here
