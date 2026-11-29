"""Unit tests for Small Displacement Torsor (SDT) solver (src/solver/sdt_solver.py)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from cad.step_loader import load_step_file
from gdt.models import Datum, DatumReferenceFrame, ToleranceSpec, ToleranceType
from solver.sdt_solver import EvaluationConfig, SamplingMode, run_sdt_analysis

SAMPLE_STEP = Path(__file__).resolve().parents[1] / "data" / "sample_models" / "aufnahmestift.step"


@pytest.fixture(scope="module")
def loaded_pin():
    return load_step_file(SAMPLE_STEP)


def test_plane_flatness_centric_worst_case(loaded_pin) -> None:
    """Flatness t=0.010 mm on top plane F013 gives exact +-0.005 mm centric axial shift."""
    features = {f.face_id: f for f in loaded_pin.features}
    spec = ToleranceSpec("S1", ToleranceType.FLATNESS, "F013", 0.010, drf=None)
    cfg = EvaluationConfig(target_point=(0.0, 0.0, 61.0), eval_direction=(0.0, 0.0, 1.0))

    report = run_sdt_analysis([spec], features, cfg, face_meshes=loaded_pin.face_meshes)
    assert report.wc_linear_max_mm == pytest.approx(0.005, abs=1e-6)
    assert report.wc_linear_min_mm == pytest.approx(-0.005, abs=1e-6)
    assert report.mc_linear_min_mm >= report.wc_linear_min_mm - 1e-9
    assert report.mc_linear_max_mm <= report.wc_linear_max_mm + 1e-9


def test_cone_position_exact_axial_amplification(loaded_pin) -> None:
    """Position t=0.010 mm on 45° cone F009 yields exact +-t/(2*sin(45°)) axial shift."""
    features = {f.face_id: f for f in loaded_pin.features}
    drf_ab = DatumReferenceFrame(primary=Datum("A", "F005"), secondary=Datum("B", "F003"))
    spec = ToleranceSpec("C_POS", ToleranceType.POSITION, "F009", 0.010, drf=drf_ab)
    cfg = EvaluationConfig(
        target_point=(0.0, 0.0, 61.0),
        eval_direction=(0.0, 0.0, 1.0),
        n_samples=15_000,
        sampling_mode=SamplingMode.UNIFORM,
    )

    report = run_sdt_analysis([spec], features, cfg, face_meshes=loaded_pin.face_meshes)
    expected_axial = 0.005 / math.sin(math.radians(45.0))
    expected_tilt = 0.010 * math.cos(math.radians(45.0)) / 8.0

    assert report.wc_linear_max_mm == pytest.approx(expected_axial, rel=1e-4)
    assert report.wc_linear_min_mm == pytest.approx(-expected_axial, rel=1e-4)
    assert report.wc_tilt_max_rad == pytest.approx(expected_tilt, rel=1e-4)
    assert report.mc_linear_min_mm >= report.wc_linear_min_mm - 1e-9
    assert report.mc_linear_max_mm <= report.wc_linear_max_mm + 1e-9


def test_cone_coaxiality_contact_coupling(loaded_pin) -> None:
    """Coaxiality on 45° cone F009 induces +dr/tan(45°) axial lift when coupling is active."""
    features = {f.face_id: f for f in loaded_pin.features}
    drf_b = DatumReferenceFrame(primary=Datum("B", "F003"))
    spec = ToleranceSpec("C_COAX", ToleranceType.COAXIALITY, "F009", 0.010, drf=drf_b)

    cfg_coupled = EvaluationConfig(
        target_point=(0.0, 0.0, 61.0),
        eval_direction=(0.0, 0.0, 1.0),
        enable_cone_contact_coupling=True,
        n_samples=10_000,
    )
    rep_coupled = run_sdt_analysis([spec], features, cfg_coupled)
    assert rep_coupled.wc_linear_max_mm == pytest.approx(
        0.005 / math.tan(math.radians(45.0)), rel=1e-4
    )
    assert rep_coupled.mc_linear_mean_mm > 0.0  # One-sided axial lift on conical seat

    cfg_uncoupled = EvaluationConfig(
        target_point=(0.0, 0.0, 61.0),
        eval_direction=(0.0, 0.0, 1.0),
        enable_cone_contact_coupling=False,
        n_samples=10_000,
    )
    rep_uncoupled = run_sdt_analysis([spec], features, cfg_uncoupled)
    assert rep_uncoupled.wc_linear_max_mm == pytest.approx(0.0, abs=1e-9)


def test_guide_pin_perpendicularity_lever_arm_at_offcenter_probe(loaded_pin) -> None:
    """Perpendicularity t=0.009 mm over L=18 mm gives 0.5 mrad tilt and +-0.010 mm at R=20 mm."""
    features = {f.face_id: f for f in loaded_pin.features}
    drf_a = DatumReferenceFrame(primary=Datum("A", "F005"))
    spec = ToleranceSpec("PIN_PERP", ToleranceType.PERPENDICULARITY, "F011", 0.009, drf=drf_a)

    # Probe touching upper workpiece plane at radius R=20 mm from axis
    cfg = EvaluationConfig(target_point=(20.0, 0.0, 61.0), eval_direction=(0.0, 0.0, 1.0))
    report = run_sdt_analysis([spec], features, cfg)

    expected_tilt = 0.009 / 18.0  # 0.0005 rad (0.5 mrad)
    expected_axial = 20.0 * expected_tilt  # 0.010 mm
    assert report.wc_tilt_max_rad == pytest.approx(expected_tilt, rel=1e-4)
    assert report.wc_linear_max_mm == pytest.approx(expected_axial, rel=1e-4)
    assert report.wc_linear_min_mm == pytest.approx(-expected_axial, rel=1e-4)


def test_multitolerance_sensitivity_skipped_incomplete_and_golden_rule(loaded_pin) -> None:
    """Verify sensitivity ranking, exclusion of incomplete specs, and Golden Rule check."""
    features = {f.face_id: f for f in loaded_pin.features}
    drf_a = DatumReferenceFrame(primary=Datum("A", "F005"))
    drf_ab = DatumReferenceFrame(primary=Datum("A", "F005"), secondary=Datum("B", "F003"))

    specs = [
        # Dominant contributor: coarse cone position (0.020 mm)
        ToleranceSpec("CONE_POS", ToleranceType.POSITION, "F009", 0.020, drf=drf_ab),
        # Smaller contributor: tight shoulder flatness (0.003 mm)
        ToleranceSpec("SHLD_FLAT", ToleranceType.FLATNESS, "F005", 0.003, drf=None),
        # Smaller contributor: guide pin perpendicularity (0.004 mm)
        ToleranceSpec("PIN_PERP", ToleranceType.PERPENDICULARITY, "F011", 0.004, drf=drf_a),
        # Intentionally INCOMPLETE tolerance (Position F011 with Plane A only) -> skipped!
        ToleranceSpec("INCOMPLETE_POS", ToleranceType.POSITION, "F011", 0.500, drf=drf_a),
    ]

    cfg_tight_rule = EvaluationConfig(
        target_point=(12.0, 0.0, 61.0),
        eval_direction=(0.0, 0.0, 1.0),
        n_samples=20_000,
        workpiece_tolerance_mm=0.050,  # T/10 = 0.005 mm -> should FAIL with 0.020 cone tolerance
        gauge_uncertainty_mm=0.001,
    )
    report = run_sdt_analysis(specs, features, cfg_tight_rule, face_meshes=loaded_pin.face_meshes)

    assert report.skipped_spec_ids == ("INCOMPLETE_POS",)
    assert set(report.active_spec_ids) == {"CONE_POS", "SHLD_FLAT", "PIN_PERP"}
    assert len(report.contributors) == 3

    # Sensitivity shares sum to 100% and CONE_POS is #1 main contributor
    assert sum(c.variance_share_pct for c in report.contributors) == pytest.approx(100.0, abs=1e-6)
    assert report.contributors[0].spec_id == "CONE_POS"

    # Monte-Carlo stays strictly inside Worst-Case envelope
    assert report.mc_linear_min_mm >= report.wc_linear_min_mm - 1e-9
    assert report.mc_linear_max_mm <= report.wc_linear_max_mm + 1e-9

    # Golden rule check: T/10 = 0.005 mm exceeded by coarse cone tolerance
    assert report.golden_rule.limit_t_over_10_mm == pytest.approx(0.005)
    assert report.golden_rule.passes_worst_case is False

    # With wide workpiece tolerance T = 0.500 mm (T/10 = 0.050 mm), Golden Rule passes
    cfg_wide_rule = EvaluationConfig(
        target_point=(12.0, 0.0, 61.0),
        eval_direction=(0.0, 0.0, 1.0),
        n_samples=5_000,
        workpiece_tolerance_mm=0.500,
        gauge_uncertainty_mm=0.001,
    )
    rep_wide = run_sdt_analysis(specs, features, cfg_wide_rule, face_meshes=loaded_pin.face_meshes)
    assert rep_wide.golden_rule.passes_statistical is True
    assert rep_wide.golden_rule.passes_worst_case is True
