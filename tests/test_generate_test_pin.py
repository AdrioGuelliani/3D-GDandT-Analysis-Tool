"""Tests for Step 1/2: domain model invariants and parametric Aufnahmestift STEP generation."""

from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path

import pytest

from gdt.models import SurfaceType, ToleranceStatus, ValidationResult

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "generate_test_pin.py"


def _load_generator_module():
    spec = importlib.util.spec_from_file_location("generate_test_pin", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register in sys.modules so dataclasses can resolve string annotations under Python 3.12+
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_surface_selectability_invariants() -> None:
    """Only Plane, Cylinder, Cone, and Sphere may be selected for ISO GPS tolerancing."""
    assert SurfaceType.PLANE.is_selectable is True
    assert SurfaceType.CYLINDER.is_selectable is True
    assert SurfaceType.CONE.is_selectable is True
    assert SurfaceType.SPHERE.is_selectable is True

    assert SurfaceType.TORUS.is_selectable is False
    assert SurfaceType.BSPLINE.is_selectable is False
    assert SurfaceType.OTHER.is_selectable is False


def test_validation_result_strict_zone_gate() -> None:
    """3D tolerance zones are strictly prohibited unless status is VALID."""
    assert ValidationResult(status=ToleranceStatus.VALID).is_zone_allowed is True
    assert ValidationResult(status=ToleranceStatus.INCOMPLETE).is_zone_allowed is False
    assert ValidationResult(status=ToleranceStatus.INVALID).is_zone_allowed is False


def test_generate_default_test_pin_step(tmp_path: Path) -> None:
    """Default Aufnahmestift STEP has all expected analytical and locked Freistich faces."""
    gen = _load_generator_module()
    output = tmp_path / "aufnahmestift.step"
    written_path = gen.generate_test_pin(output_path=output)

    assert written_path.exists()
    assert written_path.stat().st_size > 1_000

    faces = gen.inspect_step_faces(written_path)
    counts = Counter(f["type"] for f in faces)

    assert len(faces) == 13
    assert counts["Plane"] == 5
    assert counts["Cylinder"] == 3
    assert counts["Cone"] == 3
    assert counts["Torus (Freistich)"] == 2
    assert sum(1 for f in faces if f["selectable"]) == 11
    assert sum(1 for f in faces if not f["selectable"]) == 2


def test_generate_axisymmetric_pin_without_index_flat(tmp_path: Path) -> None:
    """Purely axisymmetric pin omits the orienting flat (4 planes, 12 total faces)."""
    gen = _load_generator_module()
    dims = gen.PinDimensions(include_index_flat=False)
    output = tmp_path / "pin_axisymmetric.step"
    gen.generate_test_pin(output_path=output, dims=dims)

    faces = gen.inspect_step_faces(output)
    counts = Counter(f["type"] for f in faces)

    assert len(faces) == 12
    assert counts["Plane"] == 4
    assert counts["Cylinder"] == 3
    assert counts["Cone"] == 3
    assert counts["Torus (Freistich)"] == 2


def test_custom_cone_angle_and_invalid_dimensions(tmp_path: Path) -> None:
    """Custom cone half-angle updates geometry cleanly; inconsistent dimensions fail fast."""
    gen = _load_generator_module()
    dims_30 = gen.PinDimensions(cone_half_angle_deg=30.0)
    assert dims_30.cone_height == pytest.approx(8.0 / (3.0**-0.5), rel=1e-6)

    output = tmp_path / "pin_30deg.step"
    gen.generate_test_pin(output_path=output, dims=dims_30)
    faces = gen.inspect_step_faces(output)
    assert any("half_angle=30.0°" in str(f["details"]) for f in faces)

    with pytest.raises(ValueError):
        gen.PinDimensions(cone_bottom_radius=5.0, cone_top_radius=6.0).validate()
