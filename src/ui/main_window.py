"""PySide6 main window and application entry point for the 3D GD&T Tolerance Analyzer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QTabWidget,
    QToolBar,
)

from cad.step_loader import LoadedStepModel, load_step_file
from ui.feature_tree import FeatureTreeWidget
from ui.gdt_panel import GdtPanel
from ui.properties_panel import PropertiesPanel
from ui.solver_panel import SolverPanel
from ui.viewport_3d import Viewport3D

SAMPLE_STEP_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "sample_models" / "aufnahmestift.step"
)

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #161b22;
    color: #e6edf3;
    font-family: "Segoe UI", "Noto Sans", sans-serif;
    font-size: 13px;
}
QMenuBar {
    background-color: #1c2128;
    border-bottom: 1px solid #30363d;
}
QMenuBar::item:selected, QMenu::item:selected {
    background-color: #2d333b;
}
QMenu {
    background-color: #1c2128;
    border: 1px solid #30363d;
}
QToolBar {
    background-color: #1c2128;
    border-bottom: 1px solid #30363d;
    spacing: 6px;
    padding: 4px 8px;
}
QToolButton, QPushButton {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 5px;
    padding: 5px 10px;
    color: #e6edf3;
}
QToolButton:hover, QPushButton:hover {
    background-color: #30363d;
    border-color: #58a6ff;
}
QToolButton:checked {
    background-color: #1f6feb;
    border-color: #58a6ff;
}
QPushButton#primaryButton {
    background-color: #1f6feb;
    border: 1px solid #388bfd;
    color: #ffffff;
    font-weight: 600;
    padding: 6px 12px;
}
QPushButton#primaryButton:hover {
    background-color: #388bfd;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 5px;
    padding: 4px 7px;
    color: #e6edf3;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #58a6ff;
}
QComboBox QAbstractItemView {
    background-color: #1c2128;
    border: 1px solid #30363d;
    selection-background-color: #1f6feb;
}
QTreeWidget, QTableWidget {
    background-color: #0d1117;
    alternate-background-color: #131820;
    border: 1px solid #30363d;
    border-radius: 6px;
    gridline-color: #21262d;
    outline: none;
}
QTreeWidget::item, QTableWidget::item {
    padding: 3px 4px;
}
QTreeWidget::item:selected, QTableWidget::item:selected {
    background-color: #1f6feb;
    color: #ffffff;
}
QHeaderView::section {
    background-color: #1c2128;
    color: #8b949e;
    border: none;
    border-bottom: 1px solid #30363d;
    padding: 4px 6px;
    font-weight: 600;
    font-size: 12px;
}
QTabWidget::pane {
    border: 1px solid #30363d;
    border-radius: 6px;
    background-color: #161b22;
}
QTabBar::tab {
    background-color: #1c2128;
    color: #8b949e;
    padding: 7px 12px;
    border: 1px solid #30363d;
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #161b22;
    color: #e6edf3;
    font-weight: 600;
}
QSplitter::handle {
    background-color: #30363d;
    width: 2px;
}
QStatusBar {
    background-color: #1c2128;
    border-top: 1px solid #30363d;
    color: #adbac7;
}
QLabel#sectionTitle {
    font-size: 13px;
    font-weight: 700;
    color: #f0f6fc;
}
QLabel#mutedText {
    color: #8b949e;
    font-size: 12px;
}
QLabel#statusNeutral {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 5px;
    padding: 6px 8px;
    color: #adbac7;
    font-size: 12px;
}
QLabel#statusValid {
    background-color: #132f21;
    border: 1px solid #2ea043;
    border-radius: 5px;
    padding: 6px 8px;
    color: #56d364;
    font-weight: 600;
    font-size: 12px;
}
QLabel#statusLocked {
    background-color: #2d2417;
    border: 1px solid #9e6a03;
    border-radius: 5px;
    padding: 6px 8px;
    color: #e3b341;
    font-weight: 600;
    font-size: 12px;
}
QLabel#statusInvalid {
    background-color: #31171a;
    border: 1px solid #da3633;
    border-radius: 5px;
    padding: 6px 8px;
    color: #ff7b72;
    font-weight: 600;
    font-size: 12px;
}
QLabel#dofLocked {
    background-color: #132f21;
    border: 1px solid #2ea043;
    border-radius: 4px;
    color: #56d364;
    font-weight: 700;
    font-size: 11px;
}
QLabel#dofFree {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 4px;
    color: #6e7681;
    font-weight: 600;
    font-size: 11px;
}
QLabel#lockedNotice {
    background-color: #1c2128;
    border-left: 3px solid #9e6a03;
    padding: 8px;
    color: #c9d1d9;
    font-size: 12px;
}
QFrame#propsCard {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
}
QLabel#cardSubTitle {
    font-weight: 600;
    color: #8b949e;
    font-size: 12px;
}
QLabel#propKey {
    color: #8b949e;
    font-weight: 500;
    font-size: 12px;
}
QLabel#propValue {
    color: #f0f6fc;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 12px;
}
"""


class MainWindow(QMainWindow):
    """Main desktop window integrating STEP import, 3D viewer, GD&T engine, and SDT solver."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("3D GD&T Toleranzanalyse & Zonen-Visualisierung (ISO GPS)")
        self.resize(1440, 880)

        self._model: LoadedStepModel | None = None

        self.feature_tree = FeatureTreeWidget(self)
        self.viewport = Viewport3D(self)
        self.properties_panel = PropertiesPanel(self)
        self.gdt_panel = GdtPanel(self)
        self.solver_panel = SolverPanel(self)
        self.solver_panel.set_tolerance_provider(
            lambda: (self.gdt_panel.tolerance_specs, self.gdt_panel.validations_by_id)
        )

        self._build_layout()
        self._build_menus_and_toolbar()
        self._connect_signals()

        self.statusBar().showMessage(
            "Bereit – lade eine STEP-Datei über 'STEP öffnen' oder starte die Aufnahmestift-Demo."
        )

    def _build_layout(self) -> None:
        self.right_tabs = QTabWidget(self)
        self.right_tabs.addTab(self.properties_panel, "Eigenschaften")
        self.right_tabs.addTab(self.gdt_panel, "Bezüge / GD&&T")
        self.right_tabs.addTab(self.solver_panel, "Solver (SDT)")

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(self.feature_tree)
        splitter.addWidget(self.viewport)
        splitter.addWidget(self.right_tabs)
        splitter.setSizes([335, 655, 450])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        self.setCentralWidget(splitter)

    def _build_menus_and_toolbar(self) -> None:
        file_menu = self.menuBar().addMenu("&Datei")
        view_menu = self.menuBar().addMenu("&Ansicht")

        self._open_action = QAction("STEP öffnen...", self)
        self._open_action.setShortcut(QKeySequence.StandardKey.Open)
        self._open_action.triggered.connect(self._prompt_open_step)
        file_menu.addAction(self._open_action)

        self._sample_action = QAction("Aufnahmestift laden", self)
        self._sample_action.triggered.connect(self.load_sample_pin)
        file_menu.addAction(self._sample_action)

        self._demo_action = QAction("Demo: Stift + Zonen + SDT", self)
        self._demo_action.triggered.connect(self.load_demo_workflow)
        file_menu.addAction(self._demo_action)

        file_menu.addSeparator()
        exit_action = QAction("Beenden", self)
        exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        iso_action = QAction("Iso", self)
        iso_action.triggered.connect(self.viewport.set_view_iso)
        front_action = QAction("Front", self)
        front_action.triggered.connect(self.viewport.set_view_front)
        top_action = QAction("Oben", self)
        top_action.triggered.connect(self.viewport.set_view_top)
        bottom_action = QAction("Unten", self)
        bottom_action.triggered.connect(self.viewport.set_view_bottom)
        right_action = QAction("Rechts", self)
        right_action.triggered.connect(self.viewport.set_view_right)

        self._ortho_action = QAction("Orthografisch", self)
        self._ortho_action.setCheckable(True)
        self._ortho_action.setChecked(True)
        self._ortho_action.setToolTip("Parallelprojektion (Orthografisch) / Perspektive")
        self._ortho_action.toggled.connect(self.viewport.set_parallel_projection)
        self.viewport.set_parallel_projection(True)

        self._edges_action = QAction("Netz-Kanten", self)
        self._edges_action.setCheckable(True)
        self._edges_action.toggled.connect(self.viewport.set_show_edges)

        self._centerlines_action = QAction("Mittellinien", self)
        self._centerlines_action.setCheckable(True)
        self._centerlines_action.setChecked(True)
        self._centerlines_action.setToolTip(
            "Abgeleitete Mittellinien als Strichpunktlinie (DIN ISO 128-24) anzeigen"
        )
        self._centerlines_action.toggled.connect(self.viewport.set_show_centerlines)

        self._xray_action = QAction("Transparent", self)
        self._xray_action.setCheckable(True)
        self._xray_action.toggled.connect(self.viewport.set_part_translucent)

        reset_action = QAction("Kamera zurücksetzen", self)
        reset_action.triggered.connect(self.viewport.reset_view)

        for action in (iso_action, front_action, top_action, bottom_action, right_action):
            view_menu.addAction(action)
        view_menu.addSeparator()
        view_menu.addAction(self._ortho_action)
        view_menu.addAction(self._edges_action)
        view_menu.addAction(self._centerlines_action)
        view_menu.addAction(self._xray_action)
        view_menu.addAction(reset_action)

        toolbar = QToolBar("Werkzeuge", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        toolbar.addAction(self._open_action)
        toolbar.addAction(self._sample_action)
        toolbar.addAction(self._demo_action)
        toolbar.addSeparator()
        toolbar.addAction(iso_action)
        toolbar.addAction(front_action)
        toolbar.addAction(top_action)
        toolbar.addAction(bottom_action)
        toolbar.addAction(right_action)
        toolbar.addSeparator()
        toolbar.addAction(self._ortho_action)
        toolbar.addAction(self._edges_action)
        toolbar.addAction(self._centerlines_action)
        toolbar.addAction(self._xray_action)
        toolbar.addAction(reset_action)

    def _connect_signals(self) -> None:
        self.feature_tree.feature_clicked.connect(self._on_tree_feature_clicked)
        self.viewport.face_selected.connect(self._on_viewport_face_selected)
        self.viewport.locked_face_clicked.connect(self._on_viewport_locked_face_clicked)
        self.viewport.selection_cleared.connect(self._on_selection_cleared)

        self.gdt_panel.zones_updated.connect(self.viewport.set_tolerance_zones)
        self.gdt_panel.datums_changed.connect(self.viewport.set_datums)
        self.gdt_panel.datums_changed.connect(self.feature_tree.set_datums)
        self.gdt_panel.status_message.connect(self.statusBar().showMessage)
        self.solver_panel.probe_changed.connect(self.viewport.set_probe_point)
        self.solver_panel.status_message.connect(self.statusBar().showMessage)

    def _prompt_open_step(self) -> None:
        start_dir = str(SAMPLE_STEP_PATH.parent) if SAMPLE_STEP_PATH.parent.exists() else ""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "STEP-Modell importieren",
            start_dir,
            "STEP-Dateien (*.step *.stp);;Alle Dateien (*)",
        )
        if file_path:
            self.load_step(Path(file_path))

    def load_sample_pin(self) -> LoadedStepModel | None:
        """Load the bundled Aufnahmestift STEP reference model."""
        if not SAMPLE_STEP_PATH.exists():
            QMessageBox.warning(
                self,
                "Beispielmodell nicht gefunden",
                f"Datei nicht gefunden:\n{SAMPLE_STEP_PATH}\n\n"
                "Bitte zuerst 'python scripts/generate_test_pin.py' ausführen.",
            )
            return None
        return self.load_step(SAMPLE_STEP_PATH)

    def load_demo_workflow(self) -> None:
        """Load Aufnahmestift, apply DRF + tolerances (3D zones), and run SDT analysis."""
        model = self.load_sample_pin()
        if model is None:
            return
        self.gdt_panel.apply_aufnahmestift_preset()
        self.solver_panel.run_analysis()
        self.right_tabs.setCurrentIndex(1)

    def load_step(self, step_path: Path | str) -> LoadedStepModel | None:
        """Import a STEP file and update viewport, tree, properties, GD&T, and solver panels."""
        try:
            model = load_step_file(step_path)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "STEP-Import fehlgeschlagen",
                f"Die Datei konnte nicht geladen werden:\n{exc}",
            )
            return None

        self._model = model
        self.feature_tree.set_model(model)
        self.viewport.load_model(model)
        self.properties_panel.clear()
        self.gdt_panel.set_model(model)
        self.solver_panel.set_model(model)

        self.setWindowTitle(f"3D GD&T Toleranzanalyse – {model.file_path.name}")
        self.statusBar().showMessage(
            f"Geladen: {model.file_path.name} | "
            f"{len(model.features)} Flächen "
            f"({len(model.selectable_features)} analytisch auswählbar, "
            f"{len(model.locked_features)} gesperrt)"
        )
        return model

    def _on_tree_feature_clicked(self, face_id: str) -> None:
        if self._model is None:
            return
        feature = self._model.get_feature(face_id)
        if feature is None:
            return

        if feature.is_selectable:
            self.viewport.select_face(face_id, emit_signal=False)
            self.properties_panel.set_feature(feature)
            self.gdt_panel.set_selected_3d_face(face_id)
            self.solver_panel.set_selected_3d_face(face_id)
            self.statusBar().showMessage(f"Ausgewählt: {feature.name}")
        else:
            self.viewport.inspect_locked_face(face_id, emit_signal=False)
            self.properties_panel.set_feature(feature)
            self.gdt_panel.set_selected_3d_face(None)
            self.solver_panel.set_selected_3d_face(None)
            self.statusBar().showMessage(
                f"Gesperrte Fläche inspiziert: {feature.name} "
                "(nicht für ISO-GPS-Toleranzen auswählbar)"
            )

    def _on_viewport_face_selected(self, face_id: str) -> None:
        if self._model is None:
            return
        feature = self._model.get_feature(face_id)
        if feature is None:
            return
        self.feature_tree.select_feature(face_id)
        self.properties_panel.set_feature(feature)
        self.gdt_panel.set_selected_3d_face(face_id)
        self.solver_panel.set_selected_3d_face(face_id)
        self.statusBar().showMessage(f"Ausgewählt: {feature.name}")

    def _on_viewport_locked_face_clicked(self, face_id: str) -> None:
        if self._model is None:
            return
        feature = self._model.get_feature(face_id)
        if feature is None:
            return
        self.feature_tree.select_feature(face_id)
        self.properties_panel.set_feature(feature)
        self.gdt_panel.set_selected_3d_face(None)
        self.solver_panel.set_selected_3d_face(None)
        self.statusBar().showMessage(
            f"Gesperrt: {feature.face_id} ({feature.surface_type.display_name_de}) – "
            "keine analytische Grundfläche für ISO GPS."
        )

    def _on_selection_cleared(self) -> None:
        self.feature_tree.select_feature(None)
        self.properties_panel.clear()
        self.gdt_panel.set_selected_3d_face(None)
        self.solver_panel.set_selected_3d_face(None)
        self.statusBar().showMessage("Auswahl aufgehoben.")

    @property
    def loaded_model(self) -> LoadedStepModel | None:
        return self._model

    def closeEvent(self, event) -> None:
        self.viewport.shutdown()
        super().closeEvent(event)


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone 3D GD&T Tolerance Analyzer (ISO GPS)")
    parser.add_argument(
        "step_file",
        nargs="?",
        type=Path,
        help="Optional STEP file to load automatically on startup.",
    )
    parser.add_argument(
        "--load-sample",
        action="store_true",
        help="Automatically load data/sample_models/aufnahmestift.step on startup.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Load Aufnahmestift with full DRF, 3D tolerance zones, and SDT analysis.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Launch the Standalone 3D GD&T Tolerance Analyzer desktop GUI."""
    args = _parse_cli_args(argv)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLESHEET)

    window = MainWindow()
    window.show()

    if args.demo:
        window.load_demo_workflow()
    elif args.step_file is not None:
        window.load_step(args.step_file)
    elif args.load_sample:
        window.load_sample_pin()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
