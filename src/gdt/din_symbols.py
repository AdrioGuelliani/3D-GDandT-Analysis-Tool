"""German technical drawing symbols & geometry helpers (DIN EN ISO 128-24, 1101, 5459, 7083).

Provides standardized DIN / ISO GPS representations for:
- Geometric characteristic symbols (Form- und Lagetoleranzen nach DIN EN ISO 1101 / ISO 7083)
- Feature Control Frame (Toleranzrahmen) formatting with German decimal comma and ``⌀`` modifier
- Derived geometric feature representations (Mittellinien als Strichpunktlinie Typ 04.1 nach
  DIN ISO 128-24, Mittelpunktkreuze für Kugeln)
- Datum feature symbols (ausgefülltes Bezugsdreieck + Bezugslinie + quadratischer Bezugsrahmen
  nach DIN EN ISO 5459)
"""

from __future__ import annotations

import math

import numpy as np

from gdt.models import GeometricFeature, SurfaceType, ToleranceSpec, ToleranceType

# DIN EN ISO 1101 / ISO 7083 geometric characteristic symbols
TOLERANCE_DIN_SYMBOLS: dict[ToleranceType, str] = {
    ToleranceType.FLATNESS: "⏥",
    ToleranceType.CYLINDRICITY: "⌭",
    ToleranceType.PARALLELISM: "∥",
    ToleranceType.PERPENDICULARITY: "⊥",
    ToleranceType.ANGULARITY: "∠",
    ToleranceType.POSITION: "⌖",
    ToleranceType.COAXIALITY: "◎",
}

TOLERANCE_NAMES_DE: dict[ToleranceType, str] = {
    ToleranceType.FLATNESS: "Ebenheit",
    ToleranceType.CYLINDRICITY: "Zylindrizität",
    ToleranceType.PARALLELISM: "Parallelität",
    ToleranceType.PERPENDICULARITY: "Rechtwinkligkeit",
    ToleranceType.ANGULARITY: "Neigung",
    ToleranceType.POSITION: "Position",
    ToleranceType.COAXIALITY: "Koaxialität",
}


def uses_diameter_zone(tolerance_type: ToleranceType, surface_type: SurfaceType) -> bool:
    """Return True when DIN EN ISO 1101 requires the ``⌀`` cylindrical zone modifier."""
    if tolerance_type is ToleranceType.COAXIALITY:
        return True
    if surface_type is SurfaceType.CYLINDER and tolerance_type in {
        ToleranceType.POSITION,
        ToleranceType.PARALLELISM,
        ToleranceType.PERPENDICULARITY,
        ToleranceType.ANGULARITY,
    }:
        return True
    return False


def format_din_decimal(value_mm: float, decimals: int = 3) -> str:
    """Format a tolerance value in German DIN drawing notation (decimal comma)."""
    if not math.isfinite(value_mm):
        return "—"
    formatted = f"{value_mm:.{decimals}f}"
    # Keep at least 3 decimals; show 4th digit if non-zero (e.g. 0,0025)
    if decimals == 3 and abs(value_mm * 1000.0 - round(value_mm * 1000.0)) > 1e-4:
        formatted = f"{value_mm:.4f}"
    return formatted.replace(".", ",")


def format_datum_symbol(label: str) -> str:
    """Return compact DIN EN ISO 5459 textual datum symbol (filled triangle + box)."""
    return f"▲─[{label}]"


def format_fcf_cells(
    spec: ToleranceSpec,
    feature: GeometricFeature | None = None,
) -> list[str]:
    """Return ordered DIN EN ISO 1101 Feature Control Frame (Toleranzrahmen) cells."""
    sym = TOLERANCE_DIN_SYMBOLS[spec.tolerance_type]
    prefix = (
        "⌀"
        if feature is not None and uses_diameter_zone(spec.tolerance_type, feature.surface_type)
        else ""
    )
    val_cell = f"{prefix}{format_din_decimal(spec.value_mm)}"
    cells = [sym, val_cell]
    if spec.drf is not None:
        for datum in spec.drf.ordered_datums():
            cells.append(datum.label)
    return cells


def format_fcf_text(
    spec: ToleranceSpec,
    feature: GeometricFeature | None = None,
) -> str:
    """Format a tolerance as a DIN EN ISO 1101 Toleranzrahmen string."""
    return "[ " + " | ".join(format_fcf_cells(spec, feature)) + " ]"


def build_dash_dot_segments(
    p0: np.ndarray | tuple[float, float, float],
    p1: np.ndarray | tuple[float, float, float],
    *,
    dash_len: float = 8.0,
    gap_len: float = 2.0,
    dot_len: float = 1.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate 3D line segments for a DIN ISO 128-24 type 04.1 Strichpunktlinie (centerline).

    Pattern: long dash — gap — dot — gap — long dash (symmetrically adjusted so both ends
    terminate cleanly on a dash, matching German technical drawing conventions).
    """
    start = np.asarray(p0, dtype=np.float64)
    end = np.asarray(p1, dtype=np.float64)
    diff = end - start
    total_len = float(np.linalg.norm(diff))
    if total_len < 1e-6:
        return []
    direction = diff / total_len

    # If the span is too short for a full dash-gap-dot-gap-dash cycle, scale pattern down
    min_cycle = 2.0 * dash_len + 2.0 * gap_len + dot_len
    if total_len < min_cycle:
        scale = total_len / min_cycle
        dash_len *= scale
        gap_len *= scale
        dot_len *= scale

    cycle = dash_len + gap_len + dot_len + gap_len
    # Number of full (dash + gap + dot + gap) cycles plus one final closing dash
    n_cycles = max(1, int(round((total_len - dash_len) / cycle)))
    # Uniformly scale so n_cycles * cycle + dash_len == total_len
    fit_scale = total_len / (n_cycles * cycle + dash_len)
    d_len = dash_len * fit_scale
    g_len = gap_len * fit_scale
    t_len = dot_len * fit_scale

    segments: list[tuple[np.ndarray, np.ndarray]] = []
    s = 0.0
    for _ in range(n_cycles):
        # Long dash
        segments.append((start + s * direction, start + (s + d_len) * direction))
        s += d_len + g_len
        # Short dot
        segments.append((start + s * direction, start + (s + t_len) * direction))
        s += t_len + g_len
    # Final closing dash
    segments.append((start + s * direction, end))
    return segments


def build_center_cross_segments(
    center: np.ndarray | tuple[float, float, float],
    arm_length: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate 3 orthogonal DIN ISO 128-24 Strichpunktlinien forming a 3D center mark."""
    c = np.asarray(center, dtype=np.float64)
    r = max(1.0, float(arm_length))
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    for axis in (
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ):
        segments.extend(
            build_dash_dot_segments(
                c - r * axis,
                c + r * axis,
                dash_len=0.45 * r,
                gap_len=0.12 * r,
                dot_len=0.08 * r,
            )
        )
    return segments


def build_datum_triangle_geometry(
    anchor: np.ndarray | tuple[float, float, float],
    outward_dir: np.ndarray | tuple[float, float, float],
    *,
    triangle_height: float = 3.2,
    leader_length: float = 11.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 3D geometry for a DIN EN ISO 5459 filled datum triangle + leader line.

    The flat base of the equilateral triangle sits directly at ``anchor`` perpendicular to
    ``outward_dir``; its apex points outward along ``outward_dir`` where the thin leader
    connects to the square datum letter frame ``[A]``.

    Returns ``(triangle_vertices_3x3, leader_start, leader_end)``.
    """
    a = np.asarray(anchor, dtype=np.float64)
    n = np.asarray(outward_dir, dtype=np.float64)
    n_norm = float(np.linalg.norm(n))
    n = n / n_norm if n_norm > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(n, ref))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    tangent = np.cross(n, ref)
    tangent /= float(np.linalg.norm(tangent))

    # Equilateral triangle: base_width = 2 * h / sqrt(3)
    half_base = triangle_height / math.sqrt(3.0)
    v_left = a - half_base * tangent
    v_right = a + half_base * tangent
    v_tip = a + triangle_height * n

    leader_start = v_tip
    leader_end = a + (triangle_height + leader_length) * n
    return np.vstack([v_left, v_right, v_tip]), leader_start, leader_end
