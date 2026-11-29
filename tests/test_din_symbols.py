"""Unit tests for German technical drawing symbols and geometry helpers (DIN EN ISO)."""

from __future__ import annotations

import numpy as np

from gdt.din_symbols import (
    TOLERANCE_DIN_SYMBOLS,
    build_center_cross_segments,
    build_dash_dot_segments,
    build_datum_triangle_geometry,
    format_datum_symbol,
    format_din_decimal,
    format_fcf_cells,
    format_fcf_text,
    uses_diameter_zone,
)
from gdt.models import (
    Datum,
    DatumReferenceFrame,
    GeometricFeature,
    SurfaceType,
    ToleranceSpec,
    ToleranceType,
)


def _dummy_feature(stype: SurfaceType) -> GeometricFeature:
    return GeometricFeature(
        face_id="F001",
        name="Test",
        surface_type=stype,
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, 1.0),
        radius=6.0 if stype is SurfaceType.CYLINDER else None,
        length=20.0 if stype is SurfaceType.CYLINDER else None,
        area=100.0,
        bbox=(-6.0, -6.0, 0.0, 6.0, 6.0, 20.0),
    )


def test_all_tolerance_types_have_din_symbol() -> None:
    for ttype in ToleranceType:
        assert ttype in TOLERANCE_DIN_SYMBOLS
        assert len(TOLERANCE_DIN_SYMBOLS[ttype]) == 1


def test_fcf_formatting_german_comma_and_diameter_modifier() -> None:
    cyl = _dummy_feature(SurfaceType.CYLINDER)
    plane = _dummy_feature(SurfaceType.PLANE)
    drf = DatumReferenceFrame(primary=Datum("A", "F005"), secondary=Datum("B", "F003"))

    spec_pos = ToleranceSpec("T1", ToleranceType.POSITION, "F011", 0.010, drf)
    assert uses_diameter_zone(ToleranceType.POSITION, SurfaceType.CYLINDER)
    assert format_fcf_cells(spec_pos, cyl) == ["⌖", "⌀0,010", "A", "B"]
    assert format_fcf_text(spec_pos, cyl) == "[ ⌖ | ⌀0,010 | A | B ]"

    spec_flat = ToleranceSpec("T2", ToleranceType.FLATNESS, "F005", 0.004, None)
    assert not uses_diameter_zone(ToleranceType.FLATNESS, SurfaceType.PLANE)
    assert format_fcf_text(spec_flat, plane) == "[ ⏥ | 0,004 ]"
    assert format_din_decimal(0.0025) == "0,0025"
    assert format_datum_symbol("A") == "▲─[A]"


def test_dash_dot_centerline_pattern_din_128() -> None:
    segs = build_dash_dot_segments((0.0, 0.0, 0.0), (0.0, 0.0, 60.0))
    # Must contain alternating long dashes and short dots, starting and ending on a dash
    assert len(segs) >= 5
    assert len(segs) % 2 == 1
    lengths = [float(np.linalg.norm(b - a)) for a, b in segs]
    # Even indices = long dashes, odd indices = short dots
    assert lengths[0] > lengths[1] * 3.0
    assert lengths[-1] > lengths[1] * 3.0
    assert np.allclose(segs[0][0], [0.0, 0.0, 0.0])
    assert np.allclose(segs[-1][1], [0.0, 0.0, 60.0])


def test_center_cross_and_datum_triangle_geometry() -> None:
    cross = build_center_cross_segments((1.0, 2.0, 3.0), 10.0)
    assert len(cross) >= 9

    verts, lead_start, lead_end = build_datum_triangle_geometry(
        anchor=(10.0, 0.0, 25.0),
        outward_dir=(1.0, 0.0, 0.0),
        triangle_height=3.0,
        leader_length=10.0,
    )
    assert verts.shape == (3, 3)
    # Triangle base sits at x = 10.0, apex at x = 13.0, leader ends at x = 23.0
    assert np.isclose(verts[0, 0], 10.0)
    assert np.isclose(verts[1, 0], 10.0)
    assert np.isclose(verts[2, 0], 13.0)
    assert np.allclose(lead_start, verts[2])
    assert np.isclose(lead_end[0], 23.0)
