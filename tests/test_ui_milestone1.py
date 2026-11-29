"""GUI integration tests for Milestone 1 (MainWindow, FeatureTree, Viewport3D, PropertiesPanel)."""

from __future__ import annotations

from pathlib import Path

from gdt.models import SurfaceType
from ui.main_window import MainWindow

SAMPLE_STEP = Path(__file__).resolve().parents[1] / "data" / "sample_models" / "aufnahmestift.step"


def test_main_window_load_select_and_locked_face_behavior(qtbot) -> None:
    """Load STEP model into MainWindow and verify bidirectional selection and locked-face guard."""
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)

    model = window.load_step(SAMPLE_STEP)
    assert model is not None
    assert window.loaded_model is model
    assert window.feature_tree.item_count == 13
    assert window.viewport.actor_count == 13

    # Select an analytical cone face (F009 Kegelauflage) via viewport
    window.viewport.select_face("F009", emit_signal=True)
    assert window.viewport.selected_face_id == "F009"
    assert window.properties_panel.current_feature is not None
    assert window.properties_panel.current_feature.face_id == "F009"
    assert window.properties_panel.current_feature.surface_type is SurfaceType.CONE

    # Click a locked Torus face (F010 Freistich) -> must NOT become active selectable target
    window.viewport.inspect_locked_face("F010", emit_signal=True)
    assert window.viewport.selected_face_id is None
    assert window.properties_panel.current_feature is not None
    assert window.properties_panel.current_feature.face_id == "F010"
    assert window.properties_panel.current_feature.is_selectable is False

    # Clear selection resets inspector cleanly
    window.viewport.clear_selection()
    window.viewport.selection_cleared.emit()
    assert window.viewport.selected_face_id is None
    assert window.properties_panel.current_feature is None

    window.close()


def test_viewport_raycast_pick_hits_rendered_face(qtbot) -> None:
    """Verify VTK cell picker resolves a Face-ID when clicking the center of the rendered pin."""
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)

    window.load_step(SAMPLE_STEP)
    qtbot.wait(100)

    w = window.viewport.plotter.interactor.width()
    h = window.viewport.plotter.interactor.height()
    picked_face_id = window.viewport.pick_at_screen_pos(w // 2, h // 2)

    assert picked_face_id is not None
    assert picked_face_id.startswith("F")
    assert window.properties_panel.current_feature is not None
    assert window.properties_panel.current_feature.face_id == picked_face_id

    window.close()
