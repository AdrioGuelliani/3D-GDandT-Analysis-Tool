"""Unit tests for src/cad/step_loader.py (STEP import, classification, and triangulation)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from cad.step_loader import load_step_file
from gdt.models import SurfaceType

SAMPLE_STEP = Path(__file__).resolve().parents[1] / "data" / "sample_models" / "aufnahmestift.step"


def _write_shape_step(shape, path: Path) -> Path:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    status = writer.Write(str(path))
    assert status == IFSelect_RetDone
    return path


def test_load_aufnahmestift_analytical_parameters() -> None:
    """Verify exact analytical extraction and locked-face filtering on aufnahmestift.step."""
    model = load_step_file(SAMPLE_STEP)

    assert len(model.features) == 13
    assert len(model.selectable_features) == 11
    assert len(model.locked_features) == 2

    # Bottom plane F001
    f001 = model.get_feature("F001")
    assert f001 is not None
    assert f001.surface_type is SurfaceType.PLANE
    assert f001.is_selectable is True
    assert f001.origin == pytest.approx((0.0, 0.0, 0.0), abs=1e-4)
    assert f001.axis == pytest.approx((0.0, 0.0, -1.0), abs=1e-6)

    # Shaft cylinder F003 (ø20 mm, length 22.2 mm, external)
    f003 = model.get_feature("F003")
    assert f003 is not None
    assert f003.surface_type is SurfaceType.CYLINDER
    assert f003.radius == pytest.approx(10.0, abs=1e-4)
    assert f003.diameter == pytest.approx(20.0, abs=1e-4)
    assert f003.length == pytest.approx(22.2, abs=1e-3)
    assert f003.axis == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)
    assert f003.is_internal is False

    # Collar orienting flat F007 (x = 16.5 mm, outward normal +X)
    f007 = model.get_feature("F007")
    assert f007 is not None
    assert f007.surface_type is SurfaceType.PLANE
    assert f007.origin[0] == pytest.approx(16.5, abs=1e-4)
    assert f007.axis == pytest.approx((1.0, 0.0, 0.0), abs=1e-6)

    # Conical seating surface F009 (45° half-angle, ø28 -> ø12, apex at Z=46)
    f009 = model.get_feature("F009")
    assert f009 is not None
    assert f009.surface_type is SurfaceType.CONE
    assert f009.half_angle_rad == pytest.approx(math.radians(45.0), abs=1e-6)
    assert f009.radius == pytest.approx(14.0, abs=1e-3)
    assert f009.radius_end == pytest.approx(6.0, abs=1e-3)
    assert f009.length == pytest.approx(8.0, abs=1e-3)
    assert f009.apex == pytest.approx((0.0, 0.0, 46.0), abs=1e-3)
    assert f009.is_internal is False

    # Upper guide pin F011 (ø12 mm, length 18 mm, external)
    f011 = model.get_feature("F011")
    assert f011 is not None
    assert f011.surface_type is SurfaceType.CYLINDER
    assert f011.radius == pytest.approx(6.0, abs=1e-4)
    assert f011.length == pytest.approx(18.0, abs=1e-3)
    assert f011.is_internal is False

    # Torus undercuts F004 & F010 are strictly non-selectable
    for locked_id in ("F004", "F010"):
        locked = model.get_feature(locked_id)
        assert locked is not None
        assert locked.surface_type is SurfaceType.TORUS
        assert locked.is_selectable is False


def test_per_face_triangulation_integrity() -> None:
    """Every extracted face produces a non-empty, index-valid triangle mesh."""
    model = load_step_file(SAMPLE_STEP)
    for feat in model.features:
        mesh = model.face_meshes[feat.face_id]
        assert not mesh.is_empty
        assert mesh.vertices.ndim == 2 and mesh.vertices.shape[1] == 3
        assert mesh.triangles.ndim == 2 and mesh.triangles.shape[1] == 3
        assert int(mesh.triangles.min()) >= 0
        assert int(mesh.triangles.max()) < len(mesh.vertices)


def test_sphere_and_internal_bore_classification(tmp_path: Path) -> None:
    """Verify Sphere detection and internal-bore vs external orientation detection."""
    # Block with a cylindrical through-bore (internal cylinder)
    box = BRepPrimAPI_MakeBox(gp_Pnt(-15.0, -15.0, 0.0), gp_Pnt(15.0, 15.0, 20.0)).Shape()
    cyl_axis = gp_Ax2(gp_Pnt(0.0, 0.0, -5.0), gp_Dir(0.0, 0.0, 1.0))
    bore = BRepPrimAPI_MakeCylinder(cyl_axis, 5.0, 30.0).Shape()
    drilled_block = BRepAlgoAPI_Cut(box, bore).Shape()

    bore_step = _write_shape_step(drilled_block, tmp_path / "drilled_block.step")
    bore_model = load_step_file(bore_step)
    cylinders = [f for f in bore_model.features if f.surface_type is SurfaceType.CYLINDER]
    assert len(cylinders) == 1
    assert cylinders[0].radius == pytest.approx(5.0, abs=1e-4)
    assert cylinders[0].length == pytest.approx(20.0, abs=1e-3)
    assert cylinders[0].is_internal is True

    # External sphere
    sphere = BRepPrimAPI_MakeSphere(gp_Pnt(3.0, -2.0, 7.0), 8.5).Shape()
    sphere_step = _write_shape_step(sphere, tmp_path / "sphere.step")
    sphere_model = load_step_file(sphere_step)
    spheres = [f for f in sphere_model.features if f.surface_type is SurfaceType.SPHERE]
    assert len(spheres) == 1
    assert spheres[0].is_selectable is True
    assert spheres[0].origin == pytest.approx((3.0, -2.0, 7.0), abs=1e-4)
    assert spheres[0].radius == pytest.approx(8.5, abs=1e-4)
    assert spheres[0].is_internal is False


def test_invalid_step_inputs_raise_clean_errors(tmp_path: Path) -> None:
    """Missing, wrong-extension, or corrupted files raise explicit exceptions."""
    with pytest.raises(FileNotFoundError):
        load_step_file(tmp_path / "does_not_exist.step")

    bad_ext = tmp_path / "model.txt"
    bad_ext.write_text("not a step file")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        load_step_file(bad_ext)

    corrupt = tmp_path / "corrupt.step"
    corrupt.write_text("BROKEN STEP DATA")
    with pytest.raises(ValueError):
        load_step_file(corrupt)
