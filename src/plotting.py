"""Plotly Particle Size Distribution (PSD) figures and CSV export helpers."""

import csv
import io
from dataclasses import asdict
from typing import Sequence

import numpy as np

from src.metrics import (
    ParticleMeasurement,
    _measurement_columns,
    compute_psd_summary,
)


def _extract_diameters(
    measurements: Sequence[ParticleMeasurement],
    use_microns: bool,
) -> tuple[np.ndarray, str]:
    if use_microns and all(m.equivalent_diameter_um is not None for m in measurements):
        values = np.array(
            [float(m.equivalent_diameter_um) for m in measurements], dtype=np.float64
        )
        return values, "um"
    values = np.array(
        [float(m.equivalent_diameter_px) for m in measurements], dtype=np.float64
    )
    return values, "px"


def build_psd_histogram(
    measurements: Sequence[ParticleMeasurement],
    use_microns: bool = False,
    nbins: int = 20,
):
    """Create an interactive Plotly histogram of particle equivalent diameters."""
    import plotly.graph_objects as go

    fig = go.Figure()
    if not measurements:
        fig.update_layout(
            title="Particle Size Distribution (Histogram)",
            xaxis_title="Equivalent Diameter",
            yaxis_title="Count",
            template="plotly_dark",
        )
        return fig

    values, unit = _extract_diameters(measurements, use_microns)
    psd = compute_psd_summary(measurements)

    fig.add_trace(
        go.Histogram(
            x=values,
            nbinsx=nbins,
            name="Particles",
            marker_color="#22c55e",
            opacity=0.85,
        )
    )

    for key, label, color in (
        (f"d10_{unit}", "D10", "#38bdf8"),
        (f"d50_{unit}", "D50", "#facc15"),
        (f"d90_{unit}", "D90", "#f97316"),
    ):
        val = psd.get(key)
        if val is not None:
            fig.add_vline(
                x=val,
                line_dash="dash",
                line_color=color,
                annotation_text=f"{label}: {val:.1f} {unit}",
                annotation_position="top",
            )

    fig.update_layout(
        title=f"Particle Size Distribution ({unit})",
        xaxis_title=f"Equivalent Diameter ({unit})",
        yaxis_title="Particle Count",
        bargap=0.08,
        template="plotly_dark",
    )
    return fig


def build_cumulative_psd_curve(
    measurements: Sequence[ParticleMeasurement],
    use_microns: bool = False,
):
    """Create an interactive Plotly cumulative PSD curve (0% to 100%)."""
    import plotly.graph_objects as go

    fig = go.Figure()
    if not measurements:
        fig.update_layout(
            title="Cumulative Particle Size Distribution",
            xaxis_title="Equivalent Diameter",
            yaxis_title="Cumulative %",
            template="plotly_dark",
        )
        return fig

    values, unit = _extract_diameters(measurements, use_microns)
    sorted_vals = np.sort(values)
    cum_pct = (np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)) * 100.0

    fig.add_trace(
        go.Scatter(
            x=sorted_vals,
            y=cum_pct,
            mode="lines+markers",
            name="Cumulative %",
            line=dict(color="#38bdf8", width=2.5),
            marker=dict(size=6),
        )
    )

    fig.update_layout(
        title=f"Cumulative Size Curve ({unit})",
        xaxis_title=f"Equivalent Diameter ({unit})",
        yaxis_title="Cumulative Percentage (%)",
        yaxis=dict(range=[0, 105]),
        template="plotly_dark",
    )
    return fig


def measurements_to_csv_bytes(measurements: Sequence[ParticleMeasurement]) -> bytes:
    """Serialize particle measurements to UTF-8 CSV bytes for download."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=_measurement_columns())
    writer.writeheader()
    for item in measurements:
        writer.writerow(asdict(item))
    return buffer.getvalue().encode("utf-8")
