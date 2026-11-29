"""Comprehensive unit tests for ISO 5459 / TTRS DOF validation (src/gdt/dof_validator.py)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from cad.step_loader import load_step_file
from gdt.dof_validator import analyze_drf, validate_tolerance
from gdt.models import (
    Datum,
    DatumReferenceFrame,
    GeometricFeature,
    SurfaceType,
    ToleranceSpec,
    ToleranceStatus,
    ToleranceType,
)

SAMPLE_STEP = Path(__file__).resolve().parents[1] / "data" / "sample_models" / "aufnahmestift.step"


@pytest.fixture(scope="module")
def pin_features() -> dict[str, GeometricFeature]:
    model = load_step_file(SAMPLE_STEP)
    return {f.face_id: f for f in model.features}


# --- 1. TTRS / ISO 5459 DRF rank & locked-DOF tests ---


def test_ttrs_single_primitive_ranks(pin_features: dict[str, GeometricFeature]) -> None:
    """Plane=3, Cylinder=4, Cone=5, Sphere=3 locked DOFs."""
    # Plane F005 (Z=25, normal -Z) -> locks Tz, Rx, Ry (rank 3)
    plane_res = analyze_drf(DatumReferenceFrame(primary=Datum("A", "F005")), pin_features)
    assert plane_res.rank == 3
    assert plane_res.locked_global_dofs == frozenset({"Tz", "Rx", "Ry"})

    # Cylinder F003 (axis Z) -> locks Tx, Ty, Rx, Ry (rank 4)
    cyl_res = analyze_drf(DatumReferenceFrame(primary=Datum("B", "F003")), pin_features)
    assert cyl_res.rank == 4
    assert cyl_res.locked_global_dofs == frozenset({"Tx", "Ty", "Rx", "Ry"})

    # Cone F009 (axis Z, apex=(0,0,46)) -> locks Tx, Ty, Tz, Rx, Ry (rank 5)
    cone_res = analyze_drf(DatumReferenceFrame(primary=Datum("K", "F009")), pin_features)
    assert cone_res.rank == 5
    assert cone_res.locked_global_dofs == frozenset({"Tx", "Ty", "Tz", "Rx", "Ry"})

    # Synthetic Sphere at origin -> locks Tx, Ty, Tz (rank 3)
    sphere_feat = GeometricFeature(
        face_id="S001",
        name="S001 – Kugel",
        surface_type=SurfaceType.SPHERE,
        origin=(0.0, 0.0, 0.0),
        radius=5.0,
    )
    sph_res = analyze_drf(
        DatumReferenceFrame(primary=Datum("S", "S001")),
        {"S001": sphere_feat},
    )
    assert sph_res.rank == 3
    assert sph_res.locked_global_dofs == frozenset({"Tx", "Ty", "Tz"})


def test_drf_ab_locks_5_dofs_and_abc_locks_all_6(pin_features: dict[str, GeometricFeature]) -> None:
    """A=Shoulder Plane (F005), B=Shaft Cylinder (F003), C=Index Flat (F007)."""
    drf_ab = DatumReferenceFrame(primary=Datum("A", "F005"), secondary=Datum("B", "F003"))
    res_ab = analyze_drf(drf_ab, pin_features)
    assert res_ab.rank == 5
    assert res_ab.locked_global_dofs == frozenset({"Tx", "Ty", "Tz", "Rx", "Ry"})

    drf_abc = DatumReferenceFrame(
        primary=Datum("A", "F005"),
        secondary=Datum("B", "F003"),
        tertiary=Datum("C", "F007"),
    )
    res_abc = analyze_drf(drf_abc, pin_features)
    assert res_abc.rank == 6
    assert res_abc.locked_global_dofs == frozenset({"Tx", "Ty", "Tz", "Rx", "Ry", "Rz"})


def test_redundant_parallel_planes_do_not_add_dofs(
    pin_features: dict[str, GeometricFeature],
) -> None:
    """Two parallel planes (F005 at Z=25 and F008 at Z=32) remain rank 3 with warning."""
    drf_redundant = DatumReferenceFrame(primary=Datum("A", "F005"), secondary=Datum("B", "F008"))
    res = analyze_drf(drf_redundant, pin_features)
    assert res.rank == 3
    assert any("redundant" in w.lower() for w in res.warnings)


# --- 2. Form tolerances ---


def test_form_tolerances_valid_without_drf_and_invalid_with_drf(
    pin_features: dict[str, GeometricFeature],
) -> None:
    flat_ok = validate_tolerance(
        ToleranceSpec("T1", ToleranceType.FLATNESS, "F005", 0.005, drf=None),
        pin_features,
    )
    assert flat_ok.status is ToleranceStatus.VALID
    assert flat_ok.is_zone_allowed is True

    cyl_ok = validate_tolerance(
        ToleranceSpec("T2", ToleranceType.CYLINDRICITY, "F011", 0.004, drf=None),
        pin_features,
    )
    assert cyl_ok.status is ToleranceStatus.VALID
    assert cyl_ok.is_zone_allowed is True

    # ISO 1101: form tolerance with DRF is invalid
    flat_with_drf = validate_tolerance(
        ToleranceSpec(
            "T3",
            ToleranceType.FLATNESS,
            "F005",
            0.005,
            drf=DatumReferenceFrame(primary=Datum("A", "F001")),
        ),
        pin_features,
    )
    assert flat_with_drf.status is ToleranceStatus.INVALID
    assert flat_with_drf.is_zone_allowed is False

    # Wrong geometry type (Flatness on Cylinder)
    flat_on_cyl = validate_tolerance(
        ToleranceSpec("T4", ToleranceType.FLATNESS, "F011", 0.005, drf=None),
        pin_features,
    )
    assert flat_on_cyl.status is ToleranceStatus.INVALID
    assert flat_on_cyl.is_zone_allowed is False


# --- 3. Orientation tolerances ---


def test_orientation_tolerances_valid_and_incomplete(
    pin_features: dict[str, GeometricFeature],
) -> None:
    drf_a = DatumReferenceFrame(primary=Datum("A", "F005"))  # Plane Z=25 (locks Tz, Rx, Ry)
    drf_ac = DatumReferenceFrame(primary=Datum("A", "F005"), secondary=Datum("C", "F007"))

    # Parallelism: Collar top F008 || Shoulder F005 -> VALID
    par_ok = validate_tolerance(
        ToleranceSpec("T_PAR", ToleranceType.PARALLELISM, "F008", 0.008, drf=drf_a),
        pin_features,
    )
    assert par_ok.status is ToleranceStatus.VALID
    assert par_ok.is_zone_allowed is True

    # Perpendicularity: Guide pin axis F011 _|_ Shoulder plane F005 -> VALID
    perp_ok = validate_tolerance(
        ToleranceSpec("T_PERP", ToleranceType.PERPENDICULARITY, "F011", 0.006, drf=drf_a),
        pin_features,
    )
    assert perp_ok.status is ToleranceStatus.VALID
    assert perp_ok.is_zone_allowed is True

    # Angularity: Conical seat F009 (45° half-angle, axis Z) relative to A (locks Rx, Ry) -> VALID
    ang_cone_ok = validate_tolerance(
        ToleranceSpec("T_ANG", ToleranceType.ANGULARITY, "F009", 0.010, drf=drf_a),
        pin_features,
    )
    assert ang_cone_ok.status is ToleranceStatus.VALID
    assert ang_cone_ok.is_zone_allowed is True

    # Missing DRF on orientation tolerance -> INCOMPLETE (zone forbidden!)
    perp_no_drf = validate_tolerance(
        ToleranceSpec("T_NO_DRF", ToleranceType.PERPENDICULARITY, "F011", 0.006, drf=None),
        pin_features,
    )
    assert perp_no_drf.status is ToleranceStatus.INCOMPLETE
    assert perp_no_drf.is_zone_allowed is False

    # Index flat F007 (normal +X) perpendicular to ONLY A (normal -Z): Rz is free -> INCOMPLETE!
    perp_flat_incomplete = validate_tolerance(
        ToleranceSpec("T_FLAT_INC", ToleranceType.PERPENDICULARITY, "F007", 0.010, drf=drf_a),
        pin_features,
    )
    assert perp_flat_incomplete.status is ToleranceStatus.INCOMPLETE
    assert "Rz" in perp_flat_incomplete.missing_dofs
    assert perp_flat_incomplete.is_zone_allowed is False

    # TED mismatch: Parallelism on F007 (normal +X) to F005 (normal -Z) -> INVALID (90° != 0°)
    par_wrong_ted = validate_tolerance(
        ToleranceSpec("T_WRONG_TED", ToleranceType.PARALLELISM, "F007", 0.010, drf=drf_a),
        pin_features,
    )
    assert par_wrong_ted.status is ToleranceStatus.INVALID
    assert par_wrong_ted.is_zone_allowed is False

    # Self-reference F007 relative to A|C (where C is F007) -> INVALID
    self_ref = validate_tolerance(
        ToleranceSpec("T_SELF", ToleranceType.PERPENDICULARITY, "F007", 0.010, drf=drf_ac),
        pin_features,
    )
    assert self_ref.status is ToleranceStatus.INVALID
    assert self_ref.is_zone_allowed is False


# --- 4. Location tolerances (Position & Coaxiality) ---


def test_position_underconstrained_vs_fully_constrained(
    pin_features: dict[str, GeometricFeature],
) -> None:
    drf_a = DatumReferenceFrame(primary=Datum("A", "F005"))  # Plane Z=25 (no Tx, Ty!)
    drf_b = DatumReferenceFrame(primary=Datum("B", "F003"))  # Cylinder Z (no Tz!)
    drf_ab = DatumReferenceFrame(primary=Datum("A", "F005"), secondary=Datum("B", "F003"))

    # Position of guide pin F011 with ONLY Plane A -> missing Tx, Ty -> INCOMPLETE!
    pos_pin_inc = validate_tolerance(
        ToleranceSpec("P1", ToleranceType.POSITION, "F011", 0.010, drf=drf_a),
        pin_features,
    )
    assert pos_pin_inc.status is ToleranceStatus.INCOMPLETE
    assert {"Tx", "Ty"}.issubset(pos_pin_inc.missing_dofs)
    assert pos_pin_inc.is_zone_allowed is False

    # Position of coaxial guide pin F011 with A|B -> all 4 axis DOFs locked -> VALID!
    pos_pin_ok = validate_tolerance(
        ToleranceSpec("P2", ToleranceType.POSITION, "F011", 0.010, drf=drf_ab),
        pin_features,
    )
    assert pos_pin_ok.status is ToleranceStatus.VALID
    assert pos_pin_ok.is_zone_allowed is True

    # Position of conical seat F009 with ONLY Cylinder B -> missing Tz (axial height!) -> INCOMPLETE
    pos_cone_inc = validate_tolerance(
        ToleranceSpec("P3", ToleranceType.POSITION, "F009", 0.010, drf=drf_b),
        pin_features,
    )
    assert pos_cone_inc.status is ToleranceStatus.INCOMPLETE
    assert "Tz" in pos_cone_inc.missing_dofs
    assert pos_cone_inc.is_zone_allowed is False

    # Position of conical seat F009 with A|B -> locks Tx, Ty, Tz, Rx, Ry -> VALID!
    pos_cone_ok = validate_tolerance(
        ToleranceSpec("P4", ToleranceType.POSITION, "F009", 0.010, drf=drf_ab),
        pin_features,
    )
    assert pos_cone_ok.status is ToleranceStatus.VALID
    assert pos_cone_ok.is_zone_allowed is True

    # Position of top plane F013 with ONLY Cylinder B -> missing Tz -> INCOMPLETE
    pos_plane_inc = validate_tolerance(
        ToleranceSpec("P5", ToleranceType.POSITION, "F013", 0.020, drf=drf_b),
        pin_features,
    )
    assert pos_plane_inc.status is ToleranceStatus.INCOMPLETE
    assert "Tz" in pos_plane_inc.missing_dofs
    assert pos_plane_inc.is_zone_allowed is False

    # Position of top plane F013 with Plane A -> locks Tz, Rx, Ry -> VALID!
    pos_plane_ok = validate_tolerance(
        ToleranceSpec("P6", ToleranceType.POSITION, "F013", 0.020, drf=drf_a),
        pin_features,
    )
    assert pos_plane_ok.status is ToleranceStatus.VALID
    assert pos_plane_ok.is_zone_allowed is True


def test_off_axis_hole_position_requires_rz_lock(pin_features: dict[str, GeometricFeature]) -> None:
    """An off-axis bore at (12, 0, z) is INCOMPLETE under A|B (free Rz!) and VALID under A|B|C."""
    off_axis_hole = GeometricFeature(
        face_id="H001",
        name="H001 – Exzentrische Bohrung",
        surface_type=SurfaceType.CYLINDER,
        origin=(12.0, 0.0, 25.0),
        axis=(0.0, 0.0, 1.0),
        radius=2.0,
        length=7.0,
        is_internal=True,
        bbox=(10.0, -2.0, 25.0, 14.0, 2.0, 32.0),
    )
    feats = {**pin_features, "H001": off_axis_hole}

    drf_ab = DatumReferenceFrame(primary=Datum("A", "F005"), secondary=Datum("B", "F003"))
    res_ab = validate_tolerance(
        ToleranceSpec("PH1", ToleranceType.POSITION, "H001", 0.020, drf=drf_ab),
        feats,
    )
    assert res_ab.status is ToleranceStatus.INCOMPLETE
    assert res_ab.is_zone_allowed is False

    drf_abc = DatumReferenceFrame(
        primary=Datum("A", "F005"),
        secondary=Datum("B", "F003"),
        tertiary=Datum("C", "F007"),
    )
    res_abc = validate_tolerance(
        ToleranceSpec("PH2", ToleranceType.POSITION, "H001", 0.020, drf=drf_abc),
        feats,
    )
    assert res_abc.status is ToleranceStatus.VALID
    assert res_abc.is_zone_allowed is True


def test_coaxiality_validation(pin_features: dict[str, GeometricFeature]) -> None:
    """Coaxiality requires a nominally coaxial datum axis (Cylinder/Cone)."""
    drf_b = DatumReferenceFrame(primary=Datum("B", "F003"))
    drf_a = DatumReferenceFrame(primary=Datum("A", "F005"))

    # Guide pin F011 coaxial to Shaft F003 -> VALID
    coax_pin = validate_tolerance(
        ToleranceSpec("C1", ToleranceType.COAXIALITY, "F011", 0.008, drf=drf_b),
        pin_features,
    )
    assert coax_pin.status is ToleranceStatus.VALID
    assert coax_pin.is_zone_allowed is True

    # Cone F009 coaxial to Shaft F003 -> VALID
    coax_cone = validate_tolerance(
        ToleranceSpec("C2", ToleranceType.COAXIALITY, "F009", 0.008, drf=drf_b),
        pin_features,
    )
    assert coax_cone.status is ToleranceStatus.VALID
    assert coax_cone.is_zone_allowed is True

    # Coaxiality to a Plane only -> INCOMPLETE (no datum axis!)
    coax_plane = validate_tolerance(
        ToleranceSpec("C3", ToleranceType.COAXIALITY, "F011", 0.008, drf=drf_a),
        pin_features,
    )
    assert coax_plane.status is ToleranceStatus.INCOMPLETE
    assert coax_plane.is_zone_allowed is False


def test_locked_torus_rejected_as_target_and_as_datum(
    pin_features: dict[str, GeometricFeature],
) -> None:
    """Non-analytical locked surfaces (Torus Freistich) are rejected everywhere."""
    res_target = validate_tolerance(
        ToleranceSpec("L1", ToleranceType.FLATNESS, "F010", 0.010, drf=None),
        pin_features,
    )
    assert res_target.status is ToleranceStatus.INVALID
    assert res_target.is_zone_allowed is False

    res_datum = validate_tolerance(
        ToleranceSpec(
            "L2",
            ToleranceType.PERPENDICULARITY,
            "F011",
            0.010,
            drf=DatumReferenceFrame(primary=Datum("A", "F010")),
        ),
        pin_features,
    )
    assert res_datum.status is ToleranceStatus.INVALID
    assert res_datum.is_zone_allowed is False


def test_inclined_plane_angularity_needs_secondary_rotation_lock(
    pin_features: dict[str, GeometricFeature],
) -> None:
    """An inclined plane (30° tilt in XZ) is INCOMPLETE under A alone and VALID under A|C."""
    angle = math.radians(30.0)
    inclined = GeometricFeature(
        face_id="P_INC",
        name="P_INC – Schräge Ebene (30°)",
        surface_type=SurfaceType.PLANE,
        origin=(10.0, 0.0, 35.0),
        axis=(math.sin(angle), 0.0, math.cos(angle)),
        area=100.0,
        bbox=(5.0, -5.0, 30.0, 15.0, 5.0, 40.0),
    )
    feats = {**pin_features, "P_INC": inclined}

    drf_a = DatumReferenceFrame(primary=Datum("A", "F005"))
    res_a = validate_tolerance(
        ToleranceSpec("ANG1", ToleranceType.ANGULARITY, "P_INC", 0.015, drf=drf_a),
        feats,
    )
    assert res_a.status is ToleranceStatus.INCOMPLETE
    assert res_a.is_zone_allowed is False

    drf_ac = DatumReferenceFrame(primary=Datum("A", "F005"), secondary=Datum("C", "F007"))
    res_ac = validate_tolerance(
        ToleranceSpec("ANG2", ToleranceType.ANGULARITY, "P_INC", 0.015, drf=drf_ac),
        feats,
    )
    assert res_ac.status is ToleranceStatus.VALID
    assert res_ac.is_zone_allowed is True
