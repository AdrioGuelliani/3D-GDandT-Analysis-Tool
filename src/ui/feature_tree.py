"""Feature browser widget separating selectable analytical primitives and locked faces."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QLabel,
    QLineEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cad.step_loader import LoadedStepModel
from gdt.din_symbols import format_datum_symbol
from gdt.models import GeometricFeature, SurfaceType

_TYPE_SWATCH: dict[SurfaceType, str] = {
    SurfaceType.PLANE: "#5fa8d3",
    SurfaceType.CYLINDER: "#4ea8be",
    SurfaceType.CONE: "#e99652",
    SurfaceType.SPHERE: "#9d8df1",
    SurfaceType.TORUS: "#7d8590",
    SurfaceType.BSPLINE: "#7d8590",
    SurfaceType.OTHER: "#7d8590",
}


class FeatureTreeWidget(QWidget):
    """Tree panel listing selectable analytical faces and locked non-analytical faces."""

    feature_clicked = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items_by_id: dict[str, QTreeWidgetItem] = {}
        self._base_names: dict[str, str] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QLabel("CAD-Flächen (B-Rep)")
        header.setObjectName("sectionTitle")
        layout.addWidget(header)

        self._summary_label = QLabel("Kein STEP-Modell geladen")
        self._summary_label.setObjectName("mutedText")
        layout.addWidget(self._summary_label)

        self._filter_input = QLineEdit()
        self._filter_input.setPlaceholderText("Fläche filtern (z. B. F009, Kegel, Zylinder)...")
        self._filter_input.setClearButtonEnabled(True)
        self._filter_input.textChanged.connect(self._apply_filter)
        layout.addWidget(self._filter_input)

        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Fläche", "Typ"])
        header_view = self._tree.header()
        header_view.setStretchLastSection(False)
        header_view.setSectionResizeMode(0, header_view.ResizeMode.Stretch)
        header_view.setSectionResizeMode(1, header_view.ResizeMode.ResizeToContents)
        self._tree.setRootIsDecorated(True)
        self._tree.setAlternatingRowColors(True)
        self._tree.setUniformRowHeights(True)
        self._tree.itemClicked.connect(self._on_item_clicked)
        layout.addWidget(self._tree)

    def set_model(self, model: LoadedStepModel) -> None:
        """Populate the tree from an imported STEP model."""
        self._tree.clear()
        self._items_by_id.clear()
        self._base_names.clear()

        selectable = model.selectable_features
        locked = model.locked_features
        self._summary_label.setText(
            f"{len(model.features)} Flächen gesamt · "
            f"{len(selectable)} analytisch · {len(locked)} gesperrt"
        )

        group_font = QFont()
        group_font.setBold(True)

        sel_root = QTreeWidgetItem([f"Analytische Grundkörper ({len(selectable)})", "Auswählbar"])
        sel_root.setFont(0, group_font)
        sel_root.setFlags(sel_root.flags() & ~Qt.ItemFlag.ItemIsSelectable)
        self._tree.addTopLevelItem(sel_root)

        for feat in selectable:
            item = self._make_feature_item(feat, locked=False)
            sel_root.addChild(item)
            self._items_by_id[feat.face_id] = item
            self._base_names[feat.face_id] = feat.name

        locked_root = QTreeWidgetItem([f"Gesperrte Flächen ({len(locked)})", "Nicht zulässig"])
        locked_root.setFont(0, group_font)
        locked_root.setForeground(0, QBrush(QColor("#8b949e")))
        locked_root.setForeground(1, QBrush(QColor("#8b949e")))
        locked_root.setFlags(locked_root.flags() & ~Qt.ItemFlag.ItemIsSelectable)
        self._tree.addTopLevelItem(locked_root)

        for feat in locked:
            item = self._make_feature_item(feat, locked=True)
            locked_root.addChild(item)
            self._items_by_id[feat.face_id] = item
            self._base_names[feat.face_id] = feat.name

        sel_root.setExpanded(True)
        locked_root.setExpanded(True)
        self._apply_filter(self._filter_input.text())

    def set_datums(self, datums: dict[str, str | None]) -> None:
        """Annotate tree rows with DIN EN ISO 5459 datum symbols (e.g. ▲─[A])."""
        labels_by_face: dict[str, list[str]] = {}
        for lbl in ("A", "B", "C"):
            fid = datums.get(lbl)
            if fid:
                labels_by_face.setdefault(fid, []).append(format_datum_symbol(lbl))

        for face_id, item in self._items_by_id.items():
            base = self._base_names.get(face_id, face_id)
            badges = labels_by_face.get(face_id)
            item.setText(0, f"{base}  {' '.join(badges)}" if badges else base)

    def _make_feature_item(self, feat: GeometricFeature, *, locked: bool) -> QTreeWidgetItem:
        type_text = feat.surface_type.display_name_de
        if locked:
            type_text = f"{type_text} (gesperrt)"

        item = QTreeWidgetItem([feat.name, type_text])
        item.setData(0, Qt.ItemDataRole.UserRole, feat.face_id)

        swatch = QColor(_TYPE_SWATCH.get(feat.surface_type, "#8b949e"))
        item.setForeground(1, QBrush(swatch))

        if locked:
            italic_font = QFont()
            italic_font.setItalic(True)
            item.setFont(0, italic_font)
            item.setForeground(0, QBrush(QColor("#8b949e")))

        return item

    def _on_item_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        face_id = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(face_id, str):
            self.feature_clicked.emit(face_id)

    def select_feature(self, face_id: str | None) -> None:
        """Synchronize tree selection when a face is picked in the 3D viewport."""
        self._tree.blockSignals(True)
        try:
            self._tree.clearSelection()
            if face_id is not None and face_id in self._items_by_id:
                item = self._items_by_id[face_id]
                item.setSelected(True)
                self._tree.setCurrentItem(item)
                self._tree.scrollToItem(item)
        finally:
            self._tree.blockSignals(False)

    def _apply_filter(self, query: str) -> None:
        needle = query.strip().lower()
        for face_id, item in self._items_by_id.items():
            visible = (
                not needle
                or needle in face_id.lower()
                or needle in item.text(0).lower()
                or needle in item.text(1).lower()
            )
            item.setHidden(not visible)

    @property
    def item_count(self) -> int:
        return len(self._items_by_id)
