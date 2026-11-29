"""GD&T editor panel: Datum Reference Frame (DRF), live DOF validation, and 3D zone controls."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cad.step_loader import LoadedStepModel
from gdt.din_symbols import (
    format_datum_symbol,
    format_din_decimal,
    format_fcf_text,
    uses_diameter_zone,
)
from gdt.dof_validator import analyze_drf, validate_tolerance
from gdt.models import (
    ALL_DOFS,
    Datum,
    DatumReferenceFrame,
    DOFName,
    GeometricFeature,
    SurfaceType,
    ToleranceSpec,
    ToleranceStatus,
    ToleranceType,
    ValidationResult,
)
from gdt.zone_generator import ToleranceZoneVisual, generate_tolerance_zone

TOLERANCE_TYPE_LABELS: tuple[tuple[ToleranceType, str], ...] = (
    (ToleranceType.FLATNESS, "⏥  Ebenheit (Form)"),
    (ToleranceType.CYLINDRICITY, "⌭  Zylindrizität (Form)"),
    (ToleranceType.PARALLELISM, "∥  Parallelität (Richtung)"),
    (ToleranceType.PERPENDICULARITY, "⊥  Rechtwinkligkeit (Richtung)"),
    (ToleranceType.ANGULARITY, "∠  Neigung (Richtung)"),
    (ToleranceType.POSITION, "⌖  Position (Lage)"),
    (ToleranceType.COAXIALITY, "◎  Koaxialität (Lage)"),
)

TOLERANCE_SHORT_DE: dict[ToleranceType, str] = {
    ToleranceType.FLATNESS: "⏥ Ebenheit",
    ToleranceType.CYLINDRICITY: "⌭ Zylindriz.",
    ToleranceType.PARALLELISM: "∥ Parallel.",
    ToleranceType.PERPENDICULARITY: "⊥ Rechtw.",
    ToleranceType.ANGULARITY: "∠ Neigung",
    ToleranceType.POSITION: "⌖ Position",
    ToleranceType.COAXIALITY: "◎ Koaxial.",
}


@dataclass
class _ToleranceRowEntry:
    spec: ToleranceSpec
    drf_mode: str  # "NONE", "A", "B", "A|B", "A|B|C"
    validation: ValidationResult
    visible: bool


class GdtPanel(QWidget):
    """Panel for managing ISO 5459 datums, defining tolerances, and controlling 3D zones."""

    zones_updated = Signal(list)  # list[ToleranceZoneVisual]
    datums_changed = Signal(dict)  # dict[str, str | None]
    tolerances_changed = Signal()
    status_message = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._model: LoadedStepModel | None = None
        self._features: dict[str, GeometricFeature] = {}
        self._selected_3d_face_id: str | None = None
        self._entries: list[_ToleranceRowEntry] = []
        self._spec_counter = 0

        self._build_ui()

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

        # --- Card 1: Datum Reference Frame (DRF) ---
        drf_card = QFrame()
        drf_card.setObjectName("propsCard")
        drf_layout = QVBoxLayout(drf_card)
        drf_layout.setContentsMargins(10, 10, 10, 10)
        drf_layout.setSpacing(6)

        drf_hdr = QHBoxLayout()
        drf_title = QLabel("Bezugssystem (DRF – ISO 5459)")
        drf_title.setObjectName("sectionTitle")
        self._preset_btn = QPushButton("Stift-Preset")
        self._preset_btn.setToolTip(
            "Lädt typische Bezüge (A=Schulter, B=Schaft, C=Abflachung) "
            "und Beispiel-Toleranzen inkl. eines unvollständigen Demo-Falls."
        )
        self._preset_btn.clicked.connect(self.apply_aufnahmestift_preset)
        drf_hdr.addWidget(drf_title)
        drf_hdr.addStretch(1)
        drf_hdr.addWidget(self._preset_btn)
        drf_layout.addLayout(drf_hdr)

        drf_grid = QGridLayout()
        drf_grid.setHorizontalSpacing(6)
        drf_grid.setVerticalSpacing(5)
        self._datum_combos: dict[str, QComboBox] = {}
        for row_idx, (label, title) in enumerate(
            [
                ("A", f"Primär {format_datum_symbol('A')}:"),
                ("B", f"Sekundär {format_datum_symbol('B')}:"),
                ("C", f"Tertiär {format_datum_symbol('C')}:"),
            ]
        ):
            lbl = QLabel(title)
            lbl.setObjectName("propKey")
            combo = QComboBox()
            combo.currentIndexChanged.connect(self._on_drf_changed)
            pick_btn = QPushButton("← 3D")
            pick_btn.setFixedWidth(50)
            pick_btn.setToolTip(f"Aktuell gewählte 3D-Fläche als Bezug {label} übernehmen")
            pick_btn.clicked.connect(
                lambda _checked=False, d=label: self._assign_selected_to_datum(d)
            )
            drf_grid.addWidget(lbl, row_idx, 0)
            drf_grid.addWidget(combo, row_idx, 1)
            drf_grid.addWidget(pick_btn, row_idx, 2)
            self._datum_combos[label] = combo
        drf_grid.setColumnStretch(1, 1)
        drf_layout.addLayout(drf_grid)

        # Live 6-DOF pill strip
        dof_bar = QHBoxLayout()
        dof_bar.setSpacing(4)
        self._dof_pills: dict[DOFName, QLabel] = {}
        for dof in ALL_DOFS:
            pill = QLabel(dof)
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pill.setObjectName("dofFree")
            pill.setFixedHeight(22)
            dof_bar.addWidget(pill)
            self._dof_pills[dof] = pill
        self._rank_label = QLabel("0/6")
        self._rank_label.setObjectName("mutedText")
        self._rank_label.setFixedWidth(28)
        self._rank_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        dof_bar.addWidget(self._rank_label)
        drf_layout.addLayout(dof_bar)

        self._datum_form_hint = QLabel("")
        self._datum_form_hint.setObjectName("statusLocked")
        self._datum_form_hint.setWordWrap(True)
        self._datum_form_hint.setVisible(False)
        drf_layout.addWidget(self._datum_form_hint)

        layout.addWidget(drf_card)

        # --- Card 2: Define new tolerance ---
        tol_card = QFrame()
        tol_card.setObjectName("propsCard")
        tol_layout = QVBoxLayout(tol_card)
        tol_layout.setContentsMargins(10, 10, 10, 10)
        tol_layout.setSpacing(6)

        tol_title = QLabel("Neue Form-/Lagetoleranz (DIN EN ISO 1101)")
        tol_title.setObjectName("sectionTitle")
        tol_layout.addWidget(tol_title)

        form_grid = QGridLayout()
        form_grid.setHorizontalSpacing(6)
        form_grid.setVerticalSpacing(5)

        lbl_target = QLabel("Zielfläche:")
        lbl_target.setObjectName("propKey")
        self._target_combo = QComboBox()
        self._target_combo.currentIndexChanged.connect(self._on_target_changed)
        pick_target_btn = QPushButton("← 3D")
        pick_target_btn.setFixedWidth(50)
        pick_target_btn.setToolTip("Aktuell gewählte 3D-Fläche als Zielfläche übernehmen")
        pick_target_btn.clicked.connect(self._assign_selected_to_target)
        form_grid.addWidget(lbl_target, 0, 0)
        form_grid.addWidget(self._target_combo, 0, 1)
        form_grid.addWidget(pick_target_btn, 0, 2)

        lbl_type = QLabel("Toleranzart:")
        lbl_type.setObjectName("propKey")
        self._type_combo = QComboBox()
        for ttype, tlabel in TOLERANCE_TYPE_LABELS:
            self._type_combo.addItem(tlabel, ttype)
        self._type_combo.currentIndexChanged.connect(self._on_tolerance_type_changed)
        form_grid.addWidget(lbl_type, 1, 0)
        form_grid.addWidget(self._type_combo, 1, 1, 1, 2)

        lbl_val = QLabel("Wert t (mm):")
        lbl_val.setObjectName("propKey")
        self._value_spin = QDoubleSpinBox()
        self._value_spin.setRange(0.0005, 5.0)
        self._value_spin.setDecimals(4)
        self._value_spin.setSingleStep(0.002)
        self._value_spin.setValue(0.0100)
        self._value_spin.valueChanged.connect(self._update_preview_validation)
        form_grid.addWidget(lbl_val, 2, 0)
        form_grid.addWidget(self._value_spin, 2, 1, 1, 2)

        lbl_drf = QLabel("DRF-Bezug:")
        lbl_drf.setObjectName("propKey")
        self._drf_mode_combo = QComboBox()
        for label, mode in [
            ("Kein Bezug (Form)", "NONE"),
            ("Primär [A]", "A"),
            ("Sekundär [B]", "B"),
            ("Bezugssystem [A|B]", "A|B"),
            ("Bezugssystem [A|B|C]", "A|B|C"),
        ]:
            self._drf_mode_combo.addItem(label, mode)
        self._drf_mode_combo.currentIndexChanged.connect(self._update_preview_validation)
        form_grid.addWidget(lbl_drf, 3, 0)
        form_grid.addWidget(self._drf_mode_combo, 3, 1, 1, 2)
        form_grid.setColumnStretch(1, 1)
        tol_layout.addLayout(form_grid)

        self._fcf_preview = QLabel("[ ⏥ | 0,010 ]")
        self._fcf_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._fcf_preview.setStyleSheet(
            "font-family: monospace; font-size: 13px; font-weight: 700; "
            "border: 1px solid #8b949e; padding: 4px 8px; background: #0d1117; color: #f0f6fc;"
        )
        self._fcf_preview.setToolTip("Toleranzrahmen nach DIN EN ISO 1101")
        tol_layout.addWidget(self._fcf_preview)

        self._preview_badge = QLabel("Kein Modell geladen.")
        self._preview_badge.setObjectName("statusNeutral")
        self._preview_badge.setWordWrap(True)
        tol_layout.addWidget(self._preview_badge)

        self._add_btn = QPushButton("Toleranz hinzufügen")
        self._add_btn.setObjectName("primaryButton")
        self._add_btn.clicked.connect(self._add_tolerance_from_form)
        tol_layout.addWidget(self._add_btn)

        layout.addWidget(tol_card)

        # --- Card 3: Tolerance table & 3D Zone Exaggeration ---
        list_card = QFrame()
        list_card.setObjectName("propsCard")
        list_layout = QVBoxLayout(list_card)
        list_layout.setContentsMargins(10, 10, 10, 10)
        list_layout.setSpacing(6)

        list_title = QLabel("Definierte Toleranzen & 3D-Zonen")
        list_title.setObjectName("sectionTitle")
        list_layout.addWidget(list_title)

        scale_row = QHBoxLayout()
        scale_lbl = QLabel("Zonen-Überhöhung:")
        scale_lbl.setObjectName("propKey")
        self._scale_slider = QSlider(Qt.Orientation.Horizontal)
        self._scale_slider.setRange(1, 200)
        self._scale_slider.setValue(50)
        self._scale_slider.valueChanged.connect(self._on_scale_changed)
        self._scale_value_lbl = QLabel("50×")
        self._scale_value_lbl.setObjectName("propValue")
        self._scale_value_lbl.setFixedWidth(38)
        self._scale_value_lbl.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        scale_row.addWidget(scale_lbl)
        scale_row.addWidget(self._scale_slider, 1)
        scale_row.addWidget(self._scale_value_lbl)
        list_layout.addLayout(scale_row)

        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(["3D", "Fläche", "Typ", "t (mm)", "DRF", "Status"])
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        self._table.setMinimumHeight(165)
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self._table.itemChanged.connect(self._on_table_item_changed)
        self._table.itemSelectionChanged.connect(self._on_table_selection_changed)
        list_layout.addWidget(self._table)

        self._diag_label = QLabel("Wähle eine Toleranzzeile für Validierungsdetails.")
        self._diag_label.setObjectName("mutedText")
        self._diag_label.setWordWrap(True)
        list_layout.addWidget(self._diag_label)

        btn_row = QHBoxLayout()
        self._remove_btn = QPushButton("Entfernen")
        self._remove_btn.clicked.connect(self._remove_selected_tolerance)
        self._clear_btn = QPushButton("Alle löschen")
        self._clear_btn.clicked.connect(self.clear_tolerances)
        btn_row.addWidget(self._remove_btn)
        btn_row.addWidget(self._clear_btn)
        btn_row.addStretch(1)
        list_layout.addLayout(btn_row)

        layout.addWidget(list_card)
        layout.addStretch(1)

    # --- Public model & state synchronization ---

    def set_model(self, model: LoadedStepModel) -> None:
        """Populate selectable faces from a newly loaded STEP model and reset tolerances."""
        self._model = model
        self._features = {f.face_id: f for f in model.features}
        self._selected_3d_face_id = None
        self._entries.clear()
        self._spec_counter = 0

        for combo in self._datum_combos.values():
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("— nicht definiert —", None)
            for feat in model.selectable_features:
                combo.addItem(feat.name, feat.face_id)
            combo.blockSignals(False)

        self._target_combo.blockSignals(True)
        self._target_combo.clear()
        for feat in model.selectable_features:
            self._target_combo.addItem(feat.name, feat.face_id)
        self._target_combo.blockSignals(False)

        self._sync_tolerance_types_for_target()
        self._on_drf_changed()
        self._rebuild_table_and_zones()

    def set_selected_3d_face(self, face_id: str | None) -> None:
        """Remember the currently selected selectable face and auto-sync target combo."""
        if (
            face_id is not None
            and face_id in self._features
            and self._features[face_id].is_selectable
        ):
            self._selected_3d_face_id = face_id
            idx = self._target_combo.findData(face_id)
            if idx >= 0 and self._target_combo.currentIndex() != idx:
                self._target_combo.setCurrentIndex(idx)
        else:
            self._selected_3d_face_id = None

    def set_datum(self, label: str, face_id: str | None) -> None:
        """Programmatically assign a selectable face to Datum A, B, or C."""
        combo = self._datum_combos.get(label)
        if combo is None:
            return
        idx = combo.findData(face_id)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def add_tolerance(
        self,
        *,
        target_feature_id: str,
        tolerance_type: ToleranceType,
        value_mm: float,
        drf_mode: str = "NONE",
    ) -> ValidationResult:
        """Create, validate, and register a tolerance specification."""
        self._spec_counter += 1
        spec_id = f"T{self._spec_counter}"
        drf = self._build_drf_for_mode(drf_mode)
        spec = ToleranceSpec(
            spec_id=spec_id,
            tolerance_type=tolerance_type,
            target_feature_id=target_feature_id,
            value_mm=value_mm,
            drf=drf,
        )
        validation = validate_tolerance(spec, self._features)
        entry = _ToleranceRowEntry(
            spec=spec,
            drf_mode=drf_mode,
            validation=validation,
            visible=validation.is_zone_allowed,
        )
        self._entries.append(entry)
        self._rebuild_table_and_zones()
        self.tolerances_changed.emit()
        return validation

    def clear_tolerances(self) -> None:
        """Remove all defined tolerances and clear all rendered 3D zones."""
        self._entries.clear()
        self._spec_counter = 0
        self._diag_label.setText("Alle Toleranzen entfernt.")
        self._rebuild_table_and_zones()
        self.tolerances_changed.emit()

    def apply_aufnahmestift_preset(self) -> None:
        """Apply a realistic ISO GPS metrology setup on `aufnahmestift.step`."""
        if self._model is None:
            return
        required_ids = {"F003", "F005", "F007", "F009", "F011"}
        if not required_ids.issubset(self._features.keys()):
            self.status_message.emit(
                "Stift-Preset setzt das Referenzmodell 'aufnahmestift.step' voraus."
            )
            return

        self.clear_tolerances()
        self.set_datum("A", "F005")  # Schulter-Auflagefläche
        self.set_datum("B", "F003")  # Schaftzylinder
        self.set_datum("C", "F007")  # Indexierfläche

        # Valid tolerances for Bauteil 1 metrology stackup
        self.add_tolerance(
            target_feature_id="F005",
            tolerance_type=ToleranceType.FLATNESS,
            value_mm=0.004,
            drf_mode="NONE",
        )
        self.add_tolerance(
            target_feature_id="F009",
            tolerance_type=ToleranceType.POSITION,
            value_mm=0.010,
            drf_mode="A|B",
        )
        self.add_tolerance(
            target_feature_id="F011",
            tolerance_type=ToleranceType.COAXIALITY,
            value_mm=0.008,
            drf_mode="B",
        )
        self.add_tolerance(
            target_feature_id="F011",
            tolerance_type=ToleranceType.PERPENDICULARITY,
            value_mm=0.006,
            drf_mode="A",
        )
        # Intentionally under-constrained demo tolerance (Position of F011 with ONLY Plane A)
        self.add_tolerance(
            target_feature_id="F011",
            tolerance_type=ToleranceType.POSITION,
            value_mm=0.012,
            drf_mode="A",
        )
        self.status_message.emit(
            "Aufnahmestift-Preset geladen: 4 vollständige 3D-Zonen + 1 unvollständiger Demo-Fall."
        )

    @property
    def tolerance_specs(self) -> list[ToleranceSpec]:
        return [e.spec for e in self._entries]

    @property
    def validations_by_id(self) -> dict[str, ValidationResult]:
        return {e.spec.spec_id: e.validation for e in self._entries}

    @property
    def scale_factor(self) -> float:
        return float(self._scale_slider.value())

    def set_scale_factor(self, value: int) -> None:
        self._scale_slider.setValue(value)

    # --- Internal helpers & Qt slots ---

    def _assign_selected_to_datum(self, label: str) -> None:
        if self._selected_3d_face_id is None:
            self.status_message.emit("Bitte zuerst eine analytische Fläche im 3D-Viewer auswählen.")
            return
        self.set_datum(label, self._selected_3d_face_id)

    def _assign_selected_to_target(self) -> None:
        if self._selected_3d_face_id is None:
            self.status_message.emit("Bitte zuerst eine analytische Fläche im 3D-Viewer auswählen.")
            return
        idx = self._target_combo.findData(self._selected_3d_face_id)
        if idx >= 0:
            self._target_combo.setCurrentIndex(idx)

    def _build_drf_for_mode(self, mode: str) -> DatumReferenceFrame | None:
        if mode == "NONE":
            return None
        labels = mode.split("|")
        datums: list[Datum] = []
        for lbl in labels:
            fid = self._datum_combos[lbl].currentData()
            if fid is not None:
                datums.append(Datum(label=lbl, feature_id=str(fid)))
        if not datums:
            return None
        return DatumReferenceFrame(
            primary=datums[0],
            secondary=datums[1] if len(datums) > 1 else None,
            tertiary=datums[2] if len(datums) > 2 else None,
        )

    def _on_drf_changed(self) -> None:
        """Refresh live 6-DOF pills and re-validate every existing tolerance on DRF edits."""
        full_drf = self._build_drf_for_mode("A|B|C")
        analysis = analyze_drf(full_drf, self._features)
        self._rank_label.setText(f"{analysis.rank}/6")

        for dof, pill in self._dof_pills.items():
            obj_name = "dofLocked" if dof in analysis.locked_global_dofs else "dofFree"
            pill.setObjectName(obj_name)
            pill.style().unpolish(pill)
            pill.style().polish(pill)

        # Re-validate all tolerances against updated datum assignments
        for entry in self._entries:
            was_allowed = entry.validation.is_zone_allowed
            updated_drf = self._build_drf_for_mode(entry.drf_mode)
            entry.spec = ToleranceSpec(
                spec_id=entry.spec.spec_id,
                tolerance_type=entry.spec.tolerance_type,
                target_feature_id=entry.spec.target_feature_id,
                value_mm=entry.spec.value_mm,
                drf=updated_drf,
            )
            entry.validation = validate_tolerance(entry.spec, self._features)
            if not entry.validation.is_zone_allowed:
                entry.visible = False
            elif not was_allowed:
                entry.visible = True

        self._update_preview_validation()
        self._rebuild_table_and_zones()
        self._update_datum_form_hint()
        self.datums_changed.emit(
            {
                lbl: (
                    str(self._datum_combos[lbl].currentData())
                    if self._datum_combos[lbl].currentData() is not None
                    else None
                )
                for lbl in ("A", "B", "C")
            }
        )
        self.tolerances_changed.emit()

    def _on_target_changed(self) -> None:
        """Disable incompatible tolerance types for the selected target feature."""
        self._sync_tolerance_types_for_target()
        self._on_tolerance_type_changed()

    def _sync_tolerance_types_for_target(self) -> None:
        """Grey out and disable tolerance types not applicable to the chosen feature."""
        target_id = self._target_combo.currentData()
        feat = self._features.get(str(target_id)) if target_id is not None else None
        model = self._type_combo.model()
        if feat is None or not isinstance(model, QStandardItemModel):
            return

        if feat.surface_type is SurfaceType.PLANE:
            allowed = {
                ToleranceType.FLATNESS,
                ToleranceType.PARALLELISM,
                ToleranceType.PERPENDICULARITY,
                ToleranceType.ANGULARITY,
                ToleranceType.POSITION,
            }
        elif feat.surface_type is SurfaceType.CYLINDER:
            allowed = {
                ToleranceType.CYLINDRICITY,
                ToleranceType.PARALLELISM,
                ToleranceType.PERPENDICULARITY,
                ToleranceType.ANGULARITY,
                ToleranceType.POSITION,
                ToleranceType.COAXIALITY,
            }
        else:
            allowed = {ToleranceType.POSITION}

        first_valid_idx = -1
        cur_idx = self._type_combo.currentIndex()
        cur_valid = False
        for i in range(self._type_combo.count()):
            raw = self._type_combo.itemData(i)
            ok = raw is not None and ToleranceType(raw) in allowed
            item = model.item(i)
            if item is not None:
                item.setEnabled(ok)
            if ok and first_valid_idx < 0:
                first_valid_idx = i
            if i == cur_idx and ok:
                cur_valid = True

        if not cur_valid and first_valid_idx >= 0:
            self._type_combo.blockSignals(True)
            try:
                self._type_combo.setCurrentIndex(first_valid_idx)
            finally:
                self._type_combo.blockSignals(False)

    def _on_tolerance_type_changed(self) -> None:
        """Auto-switch DRF to NONE and disable combo for datum-free form tolerances."""
        tol_raw = self._type_combo.currentData()
        if tol_raw is None:
            return
        tol_type = ToleranceType(tol_raw)
        is_form = tol_type in {ToleranceType.FLATNESS, ToleranceType.CYLINDRICITY}
        self._drf_mode_combo.blockSignals(True)
        try:
            if is_form:
                idx = self._drf_mode_combo.findData("NONE")
                if idx >= 0:
                    self._drf_mode_combo.setCurrentIndex(idx)
                self._drf_mode_combo.setEnabled(False)
                self._drf_mode_combo.setToolTip(
                    "Formtoleranzen (DIN EN ISO 1101) sind bezugsfrei."
                )
            else:
                self._drf_mode_combo.setEnabled(True)
                self._drf_mode_combo.setToolTip("Bezugssystem (DRF) für Richtungs-/Lagetoleranz.")
                if (
                    self._drf_mode_combo.currentData() == "NONE"
                    and self._datum_combos["A"].currentData() is not None
                ):
                    idx_a = self._drf_mode_combo.findData("A")
                    if idx_a >= 0:
                        self._drf_mode_combo.setCurrentIndex(idx_a)
        finally:
            self._drf_mode_combo.blockSignals(False)
        self._update_preview_validation()

    def _update_datum_form_hint(self) -> None:
        """Warn if an active datum lacks its own form tolerance (e.g. Flatness on Plane A)."""
        warnings: list[str] = []
        for lbl in ("A", "B", "C"):
            fid = self._datum_combos[lbl].currentData()
            if fid is None:
                continue
            feat = self._features.get(str(fid))
            if feat is None:
                continue
            if feat.surface_type is SurfaceType.PLANE:
                has_form = any(
                    e.spec.target_feature_id == str(fid)
                    and e.validation.is_zone_allowed
                    and e.spec.tolerance_type
                    in {
                        ToleranceType.FLATNESS,
                        ToleranceType.PARALLELISM,
                        ToleranceType.POSITION,
                    }
                    for e in self._entries
                )
                if not has_form:
                    warnings.append(
                        f"⚠ Bezug {lbl} ({fid}) ohne ⏥ Ebenheit: Unebene Bezugsfläche "
                        "verfälscht abhängige Toleranzen."
                    )
            elif feat.surface_type is SurfaceType.CYLINDER:
                has_form = any(
                    e.spec.target_feature_id == str(fid)
                    and e.validation.is_zone_allowed
                    and e.spec.tolerance_type is ToleranceType.CYLINDRICITY
                    for e in self._entries
                )
                if not has_form:
                    warnings.append(
                        f"⚠ Bezug {lbl} ({fid}) ohne ⌭ Zylindrizität: Formfehler der Bezugsachse "
                        "unbegrenzt."
                    )
        if warnings:
            self._datum_form_hint.setText("\n".join(warnings))
            self._datum_form_hint.setVisible(True)
        else:
            self._datum_form_hint.setVisible(False)

    def _update_preview_validation(self) -> None:
        if not self._features:
            self._fcf_preview.setText("[ — ]")
            self._set_preview_badge("Kein STEP-Modell geladen.", "statusNeutral")
            return
        target_id = self._target_combo.currentData()
        tol_raw = self._type_combo.currentData()
        drf_mode = self._drf_mode_combo.currentData()
        if target_id is None or tol_raw is None or drf_mode is None:
            return
        # PySide6 wandelt StrEnum-Daten in plain str um -> zurueck in das Enum.
        tol_type = ToleranceType(tol_raw)

        spec = ToleranceSpec(
            spec_id="PREVIEW",
            tolerance_type=tol_type,
            target_feature_id=str(target_id),
            value_mm=float(self._value_spin.value()),
            drf=self._build_drf_for_mode(str(drf_mode)),
        )
        self._fcf_preview.setText(format_fcf_text(spec, self._features.get(str(target_id))))
        res = validate_tolerance(spec, self._features)
        summary = res.messages[-1] if res.messages else res.status.value
        if res.status is ToleranceStatus.VALID:
            self._set_preview_badge(f"✓ {summary}", "statusValid")
        elif res.status is ToleranceStatus.INCOMPLETE:
            self._set_preview_badge(f"⚠ {summary}", "statusLocked")
        else:
            self._set_preview_badge(f"✕ {summary}", "statusInvalid")

    def _set_preview_badge(self, text: str, obj_name: str) -> None:
        self._preview_badge.setText(text)
        self._preview_badge.setObjectName(obj_name)
        self._preview_badge.style().unpolish(self._preview_badge)
        self._preview_badge.style().polish(self._preview_badge)

    def _add_tolerance_from_form(self) -> None:
        if not self._features:
            return
        target_id = self._target_combo.currentData()
        tol_raw = self._type_combo.currentData()
        drf_mode = self._drf_mode_combo.currentData()
        if target_id is None or tol_raw is None:
            return
        tol_type = ToleranceType(tol_raw)

        val = self.add_tolerance(
            target_feature_id=str(target_id),
            tolerance_type=tol_type,
            value_mm=float(self._value_spin.value()),
            drf_mode=str(drf_mode),
        )
        if val.is_zone_allowed:
            self.status_message.emit(f"Toleranz auf {target_id} hinzugefügt (3D-Zone aktiv).")
        else:
            self.status_message.emit(
                f"Toleranz auf {target_id} als '{val.status.value}' eingetragen (keine 3D-Zone)."
            )

    def _on_scale_changed(self, value: int) -> None:
        self._scale_value_lbl.setText(f"{value}×")
        self._emit_active_zones()

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 0:
            return
        row = item.row()
        if 0 <= row < len(self._entries):
            entry = self._entries[row]
            if entry.validation.is_zone_allowed:
                entry.visible = item.checkState() == Qt.CheckState.Checked
                self._emit_active_zones()

    def _on_table_selection_changed(self) -> None:
        row = self._table.currentRow()
        if 0 <= row < len(self._entries):
            entry = self._entries[row]
            self._diag_label.setText("\n".join(entry.validation.messages))

    def _remove_selected_tolerance(self) -> None:
        row = self._table.currentRow()
        if 0 <= row < len(self._entries):
            self._entries.pop(row)
            self._rebuild_table_and_zones()
            self.tolerances_changed.emit()

    def _rebuild_table_and_zones(self) -> None:
        self._table.blockSignals(True)
        try:
            self._table.setRowCount(len(self._entries))
            for row, entry in enumerate(self._entries):
                # Column 0: Zone visibility checkbox (strictly disabled if not VALID!)
                chk = QTableWidgetItem()
                if entry.validation.is_zone_allowed:
                    chk.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                    chk.setCheckState(
                        Qt.CheckState.Checked if entry.visible else Qt.CheckState.Unchecked
                    )
                else:
                    chk.setFlags(Qt.ItemFlag.NoItemFlags)
                    chk.setCheckState(Qt.CheckState.Unchecked)
                self._table.setItem(row, 0, chk)

                feat = self._features.get(entry.spec.target_feature_id)
                prefix = (
                    "⌀"
                    if feat is not None
                    and uses_diameter_zone(entry.spec.tolerance_type, feat.surface_type)
                    else ""
                )
                self._table.setItem(row, 1, QTableWidgetItem(entry.spec.target_feature_id))
                self._table.setItem(
                    row, 2, QTableWidgetItem(TOLERANCE_SHORT_DE[entry.spec.tolerance_type])
                )
                self._table.setItem(
                    row, 3, QTableWidgetItem(f"{prefix}{format_din_decimal(entry.spec.value_mm)}")
                )

                drf_str = (
                    "|".join(d.label for d in entry.spec.drf.ordered_datums())
                    if entry.spec.drf is not None
                    else "—"
                )
                self._table.setItem(row, 4, QTableWidgetItem(drf_str))

                status_item = QTableWidgetItem(entry.validation.status.value)
                if entry.validation.status is ToleranceStatus.VALID:
                    status_item.setForeground(QBrush(QColor("#56d364")))
                elif entry.validation.status is ToleranceStatus.INCOMPLETE:
                    status_item.setForeground(QBrush(QColor("#e3b341")))
                else:
                    status_item.setForeground(QBrush(QColor("#f85149")))
                self._table.setItem(row, 5, status_item)
        finally:
            self._table.blockSignals(False)

        if self._entries:
            self._diag_label.setText("\n".join(self._entries[-1].validation.messages))
        self._update_datum_form_hint()
        self._emit_active_zones()

    def _emit_active_zones(self) -> None:
        """Build 3D PyVista meshes strictly for VALID + visible tolerances and notify Viewport3D."""
        zones: list[ToleranceZoneVisual] = []
        if self._model is not None:
            scale = self.scale_factor
            for entry in self._entries:
                if not entry.visible or not entry.validation.is_zone_allowed:
                    continue
                feat = self._features.get(entry.spec.target_feature_id)
                if feat is None:
                    continue
                zvis = generate_tolerance_zone(
                    feat,
                    entry.spec,
                    entry.validation,
                    face_mesh=self._model.face_meshes.get(feat.face_id),
                    scale_factor=scale,
                )
                if zvis is not None:
                    zones.append(zvis)
        self.zones_updated.emit(zones)
