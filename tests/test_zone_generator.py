"""Unit tests for conditional 3D PyVista tolerance zone generation (src/gdt/zone_generator.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from cad.step_loader import load_step_file
from gdt.dof_validator import validate_tolerance
from gdt.models import Datum, DatumReferenceFrame, ToleranceSpec, ToleranceType
from gdt.zone_generator import generate_tolerance_zone

SAMPLE_STEP = Path(__file__).resolve().parents[1] / "data" / "sample_models" / "aufnahmestift.step"


def test_incomplete_tolerance_never_generates_zone() -> None:
    """Strict gatekeeper invariant: under-constrained tolerances MUST return None."""
    model = load_step_file(SAMPLE_STEP)
    features = {f.face_id: f for f in model.features}

    # Position of guide pin F011 with ONLY Plane A -> INCOMPLETE
    spec_inc = ToleranceSpec(
        "INC_1",
        ToleranceType.POSITION,
        "F011",
        0.010,
        drf=DatumReferenceFrame(primary=Datum("A", "F005")),
    )
    val = validate_tolerance(spec_inc, features)
    assert val.is_zone_allowed is False

    zone = generate_tolerance_zone(
        features["F011"],
        spec_inc,
        val,
        face_mesh=model.face_meshes["F011"],
        scale_factor=50.0,
    )
    assert zone is None


def test_valid_zones_match_expected_3d_extents() -> None:
    """Verify 3D mesh extents for plane, cylindricity, axis coaxiality, and cone zones."""
    model = load_step_file(SAMPLE_STEP)
    features = {f.face_id: f for f in model.features}
    scale = 100.0  # t = 0.01 mm -> scaled width = 1.0 mm (+-0.5 mm)

    # 1. Plane flatness on F005 (Z = 25.0) -> Z bounds [24.5, 25.5]
    spec_flat = ToleranceSpec("Z_FLAT", ToleranceType.FLATNESS, "F005", 0.010, drf=None)
    val_flat = validate_tolerance(spec_flat, features)
    z_flat = generate_tolerance_zone(
        features["F005"],
        spec_flat,
        val_flat,
        face_mesh=model.face_meshes["F005"],
        scale_factor=scale,
    )
    assert z_flat is not None
    assert z_flat.mesh.n_points > 0
    assert z_flat.mesh.bounds[4] == pytest.approx(24.5, abs=1e-3)
    assert z_flat.mesh.bounds[5] == pytest.approx(25.5, abs=1e-3)

    # 2. Cylindricity on F011 (R = 6.0) -> radial outer bound = 6.5 mm
    spec_cyl = ToleranceSpec("Z_CYL", ToleranceType.CYLINDRICITY, "F011", 0.010, drf=None)
    val_cyl = validate_tolerance(spec_cyl, features)
    z_cyl = generate_tolerance_zone(features["F011"], spec_cyl, val_cyl, scale_factor=scale)
    assert z_cyl is not None
    assert z_cyl.mesh.bounds[1] == pytest.approx(6.5, abs=0.05)

    # 3. Coaxiality of F011 to Shaft B (F003) -> cylindrical axis zone of radius 0.5 mm
    drf_b = DatumReferenceFrame(primary=Datum("B", "F003"))
    spec_coax = ToleranceSpec("Z_COAX", ToleranceType.COAXIALITY, "F011", 0.010, drf=drf_b)
    val_coax = validate_tolerance(spec_coax, features)
    z_coax = generate_tolerance_zone(features["F011"], spec_coax, val_coax, scale_factor=scale)
    assert z_coax is not None
    assert z_coax.mesh.bounds[1] == pytest.approx(0.5, abs=0.02)
    assert z_coax.mesh.bounds[4] == pytest.approx(42.0, abs=0.05)
    assert z_coax.mesh.bounds[5] == pytest.approx(60.0, abs=0.05)

    # 4. Cone position on F009 with A|B -> offset conical frustum pair
    drf_ab = DatumReferenceFrame(primary=Datum("A", "F005"), secondary=Datum("B", "F003"))
    spec_cone = ToleranceSpec("Z_CONE", ToleranceType.POSITION, "F009", 0.010, drf=drf_ab)
    val_cone = validate_tolerance(spec_cone, features)
    z_cone = generate_tolerance_zone(features["F009"], spec_cone, val_cone, scale_factor=scale)
    assert z_cone is not None
    # Radial offset = half_width / cos(45°) = 0.5 / 0.7071 = 0.7071 -> max radius ~ 14.707 mm
    assert z_cone.mesh.bounds[1] == pytest.approx(14.0 + 0.5 / (2.0**-0.5), abs=0.1)
