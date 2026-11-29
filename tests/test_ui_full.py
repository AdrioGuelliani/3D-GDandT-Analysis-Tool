"""End-to-end pytest-qt GUI tests covering Milestones 1, 2, and 3."""

from __future__ import annotations

from pathlib import Path

from gdt.models import ToleranceStatus
from ui.main_window import MainWindow

SAMPLE_STEP = Path(__file__).resolve().parents[1] / "data" / "sample_models" / "aufnahmestift.step"


def test_end_to_end_drf_zones_and_sdt_solver_ui(qtbot) -> None:
    """Verify DRF revalidation, strict conditional 3D zones, and SDT solver UI integration."""
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)

    # Load Aufnahmestift and apply full metrology preset (4 valid + 1 incomplete tolerance)
    window.load_step(SAMPLE_STEP)
    window.gdt_panel.apply_aufnahmestift_preset()

    validations = window.gdt_panel.validations_by_id
    assert len(validations) == 5
    valid_count = sum(1 for v in validations.values() if v.status is ToleranceStatus.VALID)
    incomplete_count = sum(
        1 for v in validations.values() if v.status is ToleranceStatus.INCOMPLETE
    )
    assert valid_count == 4
    assert incomplete_count == 1

    # Strictly 4 tolerance zone actors rendered (incomplete tolerance MUST NOT render!)
    assert window.viewport.zone_actor_count == 4

    # Removing Datum B dynamically invalidates Cone Position (A|B) and Guide Pin Coaxiality (B)
    window.gdt_panel.set_datum("B", None)
    assert window.viewport.zone_actor_count == 2

    # Restoring Datum B restores all 4 valid zones
    window.gdt_panel.set_datum("B", "F003")
    assert window.viewport.zone_actor_count == 4

    # Exaggeration slider updates zones cleanly
    window.gdt_panel.set_scale_factor(120)
    assert window.viewport.zone_actor_count == 4

    # Run SDT solver via SolverPanel
    report = window.solver_panel.run_analysis()
    assert report is not None
    assert len(report.active_spec_ids) == 4
    assert len(report.skipped_spec_ids) == 1
    assert report.wc_linear_max_mm > 0.0
    assert report.wc_tilt_max_rad > 0.0
    assert window.solver_panel.last_report is report

    window.close()
