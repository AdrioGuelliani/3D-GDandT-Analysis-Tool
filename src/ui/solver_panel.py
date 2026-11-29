"""SDT deviation solver panel: Worst-Case, Monte-Carlo, sensitivity table, and Golden Rule."""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cad.step_loader import LoadedStepModel
from gdt.models import GeometricFeature, ToleranceSpec, ValidationResult, Vec3
from solver.sdt_solver import (
    EvaluationConfig,
    SamplingMode,
    SolverReport,
    run_sdt_analysis,
)
from ui.gdt_panel import TOLERANCE_SHORT_DE


class SolverPanel(QWidget):
    """UI panel configuring and running SDT Worst-Case & Monte-Carlo deviation analyses."""

    probe_changed = Signal(object, object)  # (Vec3 | None, Vec3 | None)
    status_message = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._model: LoadedStepModel | None = None
        self._features: dict[str, GeometricFeature] = {}
        self._selected_3d_face_id: str | None = None
        self._specs_provider = lambda: ([], {})
        self._last_report: SolverReport | None = None
        self._build_ui()

    def set_tolerance_provider(
        self,
        provider,
    ) -> None:
        """Connect callback returning `(specs: list[ToleranceSpec], validations: dict)`."""
        self._specs_provider = provider

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)
        scroll.setWidget(container)

        # --- Card 1: Evaluation configuration ---
        cfg_card = QFrame()
        cfg_card.setObjectName("propsCard")
        cfg_layout = QVBoxLayout(cfg_card)
        cfg_layout.setContentsMargins(10, 10, 10, 10)
        cfg_layout.setSpacing(6)

        cfg_title = QLabel("SDT-Auswertepunkt & Messaufgabe")
        cfg_title.setObjectName("sectionTitle")
        cfg_layout.addWidget(cfg_title)

        pt_row = QHBoxLayout()
        self._x_spin = self._make_coord_spin(15.0)
        self._y_spin = self._make_coord_spin(0.0)
        self._z_spin = self._make_coord_spin(61.0)
        for lbl_txt, spin in [("X:", self._x_spin), ("Y:", self._y_spin), ("Z:", self._z_spin)]:
            lbl = QLabel(lbl_txt)
            lbl.setObjectName("propKey")
            pt_row.addWidget(lbl)
            pt_row.addWidget(spin, 1)
        cfg_layout.addLayout(pt_row)

        preset_row = QHBoxLayout()
        btn_center = QPushButton("Zentrisch (R=0)")
        btn_center.clicked.connect(lambda: self._apply_probe_preset(radius=0.0))
        btn_offset = QPushButton("Messuhr R=15 mm")
        btn_offset.clicked.connect(lambda: self._apply_probe_preset(radius=15.0))
        btn_face = QPushButton("← 3D-Fläche")
        btn_face.clicked.connect(self._apply_selected_face_point)
        preset_row.addWidget(btn_center)
        preset_row.addWidget(btn_offset)
        preset_row.addWidget(btn_face)
        cfg_layout.addLayout(preset_row)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(5)

        grid.addWidget(self._key_lbl("Auswerterichtung:"), 0, 0)
        self._dir_combo = QComboBox()
        self._dir_combo.addItem("Axial Z (0, 0, 1)", (0.0, 0.0, 1.0))
        self._dir_combo.addItem("Radial X (1, 0, 0)", (1.0, 0.0, 0.0))
        self._dir_combo.addItem("Radial Y (0, 1, 0)", (0.0, 1.0, 0.0))
        grid.addWidget(self._dir_combo, 0, 1)

        grid.addWidget(self._key_lbl("Verteilung (MC):"), 1, 0)
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("Normalverteilt (3σ = t/2)", SamplingMode.GAUSSIAN_3SIGMA)
        self._mode_combo.addItem("Gleichverteilt in Zone", SamplingMode.UNIFORM)
        grid.addWidget(self._mode_combo, 1, 1)

        grid.addWidget(self._key_lbl("Stichproben N:"), 2, 0)
        self._samples_spin = QSpinBox()
        self._samples_spin.setRange(500, 100_000)
        self._samples_spin.setSingleStep(5_000)
        self._samples_spin.setValue(20_000)
        grid.addWidget(self._samples_spin, 2, 1)

        grid.addWidget(self._key_lbl("Werkstück-Tol. T (mm):"), 3, 0)
        self._wp_tol_spin = QDoubleSpinBox()
        self._wp_tol_spin.setRange(0.002, 5.0)
        self._wp_tol_spin.setDecimals(4)
        self._wp_tol_spin.setSingleStep(0.010)
        self._wp_tol_spin.setValue(0.050)
        grid.addWidget(self._wp_tol_spin, 3, 1)

        grid.addWidget(self._key_lbl("Messuhr u (mm):"), 4, 0)
        self._gauge_spin = QDoubleSpinBox()
        self._gauge_spin.setRange(0.0, 0.100)
        self._gauge_spin.setDecimals(4)
        self._gauge_spin.setSingleStep(0.0005)
        self._gauge_spin.setValue(0.0010)
        grid.addWidget(self._gauge_spin, 4, 1)

        grid.setColumnStretch(1, 1)
        cfg_layout.addLayout(grid)

        self._cone_coupling_chk = QCheckBox("Kegelkontakt-Kopplung aktiv (Δz = Δr / tan α)")
        self._cone_coupling_chk.setChecked(True)
        cfg_layout.addWidget(self._cone_coupling_chk)

        self._run_btn = QPushButton("Abweichungsanalyse berechnen (SDT)")
        self._run_btn.setObjectName("primaryButton")
        self._run_btn.clicked.connect(self.run_analysis)
        cfg_layout.addWidget(self._run_btn)

        layout.addWidget(cfg_card)

        # --- Card 2: Summary KPIs & Golden Rule ---
        res_card = QFrame()
        res_card.setObjectName("propsCard")
        res_layout = QVBoxLayout(res_card)
        res_layout.setContentsMargins(10, 10, 10, 10)
        res_layout.setSpacing(6)

        res_title = QLabel("Ergebnis: Worst-Case & Monte-Carlo")
        res_title.setObjectName("sectionTitle")
        res_layout.addWidget(res_title)

        self._golden_badge = QLabel("Noch keine Berechnung durchgeführt.")
        self._golden_badge.setObjectName("statusNeutral")
        self._golden_badge.setWordWrap(True)
        res_layout.addWidget(self._golden_badge)

        self._kpi_grid = QGridLayout()
        self._kpi_grid.setHorizontalSpacing(10)
        self._kpi_grid.setVerticalSpacing(4)
        self._kpi_values: dict[str, QLabel] = {}
        kpi_rows = [
            ("wc_lin", "Worst-Case Δs:"),
            ("wc_tilt", "Worst-Case Kippung:"),
            ("mc_minmax", "MC Min / Max:"),
            ("mc_std", "MC σ / 6σ:"),
            ("mc_tilt", "MC Kippung max:"),
            ("skipped", "Übersprungene Tol.:"),
        ]
        for idx, (key, label_text) in enumerate(kpi_rows):
            self._kpi_grid.addWidget(self._key_lbl(label_text), idx, 0)
            val_lbl = QLabel("—")
            val_lbl.setObjectName("propValue")
            self._kpi_grid.addWidget(val_lbl, idx, 1)
            self._kpi_values[key] = val_lbl
        self._kpi_grid.setColumnStretch(1, 1)
        res_layout.addLayout(self._kpi_grid)

        layout.addWidget(res_card)

        # --- Card 3: Sensitivity table ---
        sens_card = QFrame()
        sens_card.setObjectName("propsCard")
        sens_layout = QVBoxLayout(sens_card)
        sens_layout.setContentsMargins(10, 10, 10, 10)
        sens_layout.setSpacing(6)

        sens_title = QLabel("Hauptverursacher (Sensitivität)")
        sens_title.setObjectName("sectionTitle")
        sens_layout.addWidget(sens_title)

        self._sens_table = QTableWidget(0, 6)
        self._sens_table.setHorizontalHeaderLabels(
            ["Tol.", "Typ", "WC µm", "θ mrad", "σ µm", "Anteil"]
        )
        self._sens_table.verticalHeader().setVisible(False)
        self._sens_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._sens_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._sens_table.setMinimumHeight(165)
        hdr = self._sens_table.horizontalHeader()
        hdr.setMinimumSectionSize(36)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (2, 3, 4, 5):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        sens_layout.addWidget(self._sens_table)

        layout.addWidget(sens_card)
        layout.addStretch(1)

    def _make_coord_spin(self, default: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(-1000.0, 1000.0)
        spin.setDecimals(2)
        spin.setSingleStep(1.0)
        spin.setValue(default)
        return spin

    def _key_lbl(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("propKey")
        return lbl

    # --- Model synchronization ---

    def set_model(self, model: LoadedStepModel) -> None:
        self._model = model
        self._features = {f.face_id: f for f in model.features}
        self._selected_3d_face_id = None
        self._last_report = None
        self._apply_probe_preset(radius=15.0)
        self._clear_results()

    def set_selected_3d_face(self, face_id: str | None) -> None:
        self._selected_3d_face_id = face_id if face_id in self._features else None

    def _apply_probe_preset(self, radius: float) -> None:
        z_top = self._model.bounds[5] if self._model is not None else 61.0
        self._x_spin.setValue(radius)
        self._y_spin.setValue(0.0)
        self._z_spin.setValue(z_top)

    def _apply_selected_face_point(self) -> None:
        if self._selected_3d_face_id is None:
            self.status_message.emit("Bitte zuerst eine Fläche im 3D-Viewer auswählen.")
            return
        feat = self._features[self._selected_3d_face_id]
        self._x_spin.setValue(feat.origin[0])
        self._y_spin.setValue(feat.origin[1])
        self._z_spin.setValue(feat.origin[2])

    def _clear_results(self) -> None:
        self._set_golden_badge(
            "Bereit – Toleranzen definieren und Analyse starten.", "statusNeutral"
        )
        for lbl in self._kpi_values.values():
            lbl.setText("—")
        self._sens_table.setRowCount(0)

    def _set_golden_badge(self, text: str, obj_name: str) -> None:
        self._golden_badge.setText(text)
        self._golden_badge.setObjectName(obj_name)
        self._golden_badge.style().unpolish(self._golden_badge)
        self._golden_badge.style().polish(self._golden_badge)

    # --- Solver execution ---

    def run_analysis(self) -> SolverReport | None:
        """Execute SDT Worst-Case & Monte-Carlo analysis on all validated tolerances."""
        if self._model is None:
            self.status_message.emit("Kein STEP-Modell geladen.")
            return None

        specs: list[ToleranceSpec]
        validations: dict[str, ValidationResult]
        specs, validations = self._specs_provider()

        target_pt: Vec3 = (
            float(self._x_spin.value()),
            float(self._y_spin.value()),
            float(self._z_spin.value()),
        )
        eval_dir: Vec3 = tuple(float(c) for c in self._dir_combo.currentData())  # type: ignore[assignment]
        config = EvaluationConfig(
            target_point=target_pt,
            eval_direction=eval_dir,
            n_samples=int(self._samples_spin.value()),
            sampling_mode=SamplingMode(self._mode_combo.currentData()),
            enable_cone_contact_coupling=self._cone_coupling_chk.isChecked(),
            workpiece_tolerance_mm=float(self._wp_tol_spin.value()),
            gauge_uncertainty_mm=float(self._gauge_spin.value()),
        )

        report = run_sdt_analysis(
            specs,
            self._features,
            config,
            face_meshes=self._model.face_meshes,
            validations=validations,
        )
        self._last_report = report
        self._render_report(report)
        self.probe_changed.emit(target_pt, eval_dir)
        self.status_message.emit(
            f"SDT-Analyse abgeschlossen: {len(report.active_spec_ids)} aktive Toleranzen "
            f"(N = {config.n_samples:,})."
        )
        return report

    def _render_report(self, report: SolverReport) -> None:
        if not report.active_spec_ids:
            self._set_golden_badge(
                "Keine vollständigen Toleranzen aktiv – bitte im Tab 'Bezüge / GD&T' definieren.",
                "statusLocked",
            )
            self._kpi_values["skipped"].setText(str(len(report.skipped_spec_ids)))
            self._sens_table.setRowCount(0)
            return

        # KPI values in µm and mrad / degrees
        self._kpi_values["wc_lin"].setText(
            f"[{report.wc_linear_min_mm * 1e3:+.2f}, {report.wc_linear_max_mm * 1e3:+.2f}] µm"
        )
        wc_deg = math.degrees(report.wc_tilt_max_rad)
        self._kpi_values["wc_tilt"].setText(
            f"{report.wc_tilt_max_rad * 1e3:.3f} mrad ({wc_deg:.4f}°)"
        )
        self._kpi_values["mc_minmax"].setText(
            f"[{report.mc_linear_min_mm * 1e3:+.2f}, {report.mc_linear_max_mm * 1e3:+.2f}] µm"
        )
        self._kpi_values["mc_std"].setText(
            f"σ = {report.mc_linear_std_mm * 1e3:.2f} µm  |  "
            f"6σ = {report.mc_linear_6sigma_mm * 1e3:.2f} µm"
        )
        self._kpi_values["mc_tilt"].setText(
            f"{report.mc_tilt_max_rad * 1e3:.3f} mrad (μ = {report.mc_tilt_mean_rad * 1e3:.3f})"
        )
        skipped_txt = (
            f"{len(report.skipped_spec_ids)} ({', '.join(report.skipped_spec_ids)})"
            if report.skipped_spec_ids
            else "0"
        )
        self._kpi_values["skipped"].setText(skipped_txt)

        # Golden Rule of Metrology (U <= T/10)
        gr = report.golden_rule
        limit_um = gr.limit_t_over_10_mm * 1e3
        u_stat_um = gr.expanded_uncertainty_stat_mm * 1e3
        u_wc_um = gr.expanded_uncertainty_wc_mm * 1e3
        if gr.passes_worst_case:
            self._set_golden_badge(
                f"✓ Goldene Regel (U ≤ T/10 = {limit_um:.2f} µm) erfüllt "
                f"(U_stat = {u_stat_um:.2f} µm, U_WC = {u_wc_um:.2f} µm)",
                "statusValid",
            )
        elif gr.passes_statistical:
            self._set_golden_badge(
                f"⚠ Statistisch OK (U_stat = {u_stat_um:.2f} µm ≤ {limit_um:.2f} µm), "
                f"aber Worst-Case überschritten (U_WC = {u_wc_um:.2f} µm)",
                "statusLocked",
            )
        else:
            self._set_golden_badge(
                f"✕ Goldene Regel überschritten (T/10 = {limit_um:.2f} µm): "
                f"U_stat = {u_stat_um:.2f} µm, U_WC = {u_wc_um:.2f} µm",
                "statusInvalid",
            )

        # Sensitivity table sorted by main contributor
        self._sens_table.setRowCount(len(report.contributors))
        for row, contrib in enumerate(report.contributors):
            wc_mag_um = max(abs(contrib.wc_linear_min_mm), abs(contrib.wc_linear_max_mm)) * 1e3
            values = [
                f"{contrib.spec_id}:{contrib.feature_id}",
                TOLERANCE_SHORT_DE[contrib.tolerance_type],
                f"{wc_mag_um:.2f}",
                f"{contrib.wc_tilt_max_rad * 1e3:.3f}",
                f"{contrib.mc_std_mm * 1e3:.2f}",
                f"{contrib.variance_share_pct:.1f}%",
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col >= 2:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                self._sens_table.setItem(row, col, item)

    @property
    def last_report(self) -> SolverReport | None:
        return self._last_report
