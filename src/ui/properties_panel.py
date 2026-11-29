"""Properties inspector panel displaying analytical CAD parameters and ISO GPS eligibility."""

from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gdt.models import GeometricFeature, SurfaceType, Vec3


def _fmt_vec(v: Vec3) -> str:
    return f"({v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f})"


class PropertiesPanel(QWidget):
    """Displays extracted analytical parameters (TEDs) and selectability status of a face."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        root_layout.addWidget(scroll)

        self._container = QWidget()
        self._layout = QVBoxLayout(self._container)
        self._layout.setContentsMargins(10, 10, 10, 10)
        self._layout.setSpacing(10)
        scroll.setWidget(self._container)

        self._title_label = QLabel("Keine Fläche ausgewählt")
        self._title_label.setObjectName("sectionTitle")
        self._title_label.setWordWrap(True)
        self._layout.addWidget(self._title_label)

        self._status_badge = QLabel("Klicke eine analytische Fläche im 3D-Viewer oder Baum an.")
        self._status_badge.setObjectName("statusNeutral")
        self._status_badge.setWordWrap(True)
        self._layout.addWidget(self._status_badge)

        self._notice_box = QLabel()
        self._notice_box.setObjectName("lockedNotice")
        self._notice_box.setWordWrap(True)
        self._notice_box.hide()
        self._layout.addWidget(self._notice_box)

        self._grid_frame = QFrame()
        self._grid_frame.setObjectName("propsCard")
        self._grid = QGridLayout(self._grid_frame)
        self._grid.setContentsMargins(10, 10, 10, 10)
        self._grid.setHorizontalSpacing(10)
        self._grid.setVerticalSpacing(6)
        self._grid.setColumnStretch(0, 0)
        self._grid.setColumnStretch(1, 1)
        self._grid_frame.hide()
        self._layout.addWidget(self._grid_frame)

        self._ttrs_card = QFrame()
        self._ttrs_card.setObjectName("propsCard")
        ttrs_layout = QVBoxLayout(self._ttrs_card)
        ttrs_layout.setContentsMargins(10, 8, 10, 8)
        ttrs_title = QLabel("ISO 5459 / TTRS-Invarianz (Bezugs-Eignung)")
        ttrs_title.setObjectName("cardSubTitle")
        self._ttrs_value = QLabel("")
        self._ttrs_value.setWordWrap(True)
        ttrs_layout.addWidget(ttrs_title)
        ttrs_layout.addWidget(self._ttrs_value)
        self._ttrs_card.hide()
        self._layout.addWidget(self._ttrs_card)

        self._layout.addStretch(1)
        self._current_feature: GeometricFeature | None = None

    def clear(self) -> None:
        """Reset panel to empty placeholder state."""
        self._current_feature = None
        self._title_label.setText("Keine Fläche ausgewählt")
        self._set_badge(
            "Klicke eine analytische Fläche im 3D-Viewer oder Baum an.", "statusNeutral"
        )
        self._notice_box.hide()
        self._grid_frame.hide()
        self._ttrs_card.hide()

    def set_feature(self, feature: GeometricFeature) -> None:
        """Populate property rows for the inspected analytical or locked face."""
        self._current_feature = feature
        self._title_label.setText(feature.name)

        if feature.is_selectable:
            self._set_badge(
                f"Auswählbar · {feature.surface_type.display_name_de} (ISO GPS zulässig)",
                "statusValid",
            )
            self._notice_box.hide()
        else:
            self._set_badge(
                f"Gesperrt · {feature.surface_type.display_name_de} (nicht tolerierbar)",
                "statusLocked",
            )
            self._notice_box.setText(
                "Diese Fläche ist kein unterstützter analytischer Grundkörper "
                "(Ebene, Zylinder, Kegel, Kugel). Nach dem strikten ISO-GPS-Konzept "
                "bleibt sie für Bezüge und Form-/Lagetoleranzen gesperrt."
            )
            self._notice_box.show()

        rows: list[tuple[str, str]] = [
            ("Face-ID", feature.face_id),
            ("Geometrietyp", feature.surface_type.display_name_de),
            ("Flächeninhalt", f"{feature.area:.2f} mm²"),
        ]

        if feature.surface_type is SurfaceType.PLANE:
            rows.append(("Ursprung (mm)", _fmt_vec(feature.origin)))
            if feature.axis is not None:
                rows.append(("Normalenvektor", _fmt_vec(feature.axis)))

        elif feature.surface_type is SurfaceType.CYLINDER:
            rows.append(("Achsenpunkt (mm)", _fmt_vec(feature.origin)))
            if feature.axis is not None:
                rows.append(("Achsenrichtung", _fmt_vec(feature.axis)))
            if feature.radius is not None:
                rows.append(("Radius R", f"{feature.radius:.3f} mm"))
                rows.append(("Durchmesser ø", f"{2.0 * feature.radius:.3f} mm"))
            if feature.length is not None:
                rows.append(("Zylinderlänge L", f"{feature.length:.3f} mm"))
            if feature.is_internal is not None:
                rows.append(
                    ("Ausrichtung", "Innenbohrung" if feature.is_internal else "Außenzylinder")
                )

        elif feature.surface_type is SurfaceType.CONE:
            rows.append(("Referenzpunkt (mm)", _fmt_vec(feature.origin)))
            if feature.axis is not None:
                rows.append(("Kegelachse", _fmt_vec(feature.axis)))
            if feature.half_angle_rad is not None:
                half_deg = math.degrees(feature.half_angle_rad)
                rows.append(("Halber Öffnungswinkel α", f"{half_deg:.2f}°"))
                rows.append(("Kegelwinkel 2α", f"{2.0 * half_deg:.2f}°"))
            if feature.radius is not None:
                rows.append(
                    ("Referenzradius R₁", f"{feature.radius:.3f} mm (ø{2.0 * feature.radius:.3f})")
                )
            if feature.radius_end is not None:
                rows.append(
                    (
                        "Endradius R₂",
                        f"{feature.radius_end:.3f} mm (ø{2.0 * feature.radius_end:.3f})",
                    )
                )
            if feature.length is not None:
                rows.append(("Axiale Länge L", f"{feature.length:.3f} mm"))
            if feature.apex is not None:
                rows.append(("Kegelspitze (Apex)", _fmt_vec(feature.apex)))
            if feature.is_internal is not None:
                rows.append(("Ausrichtung", "Innenkegel" if feature.is_internal else "Außenkegel"))

        elif feature.surface_type is SurfaceType.SPHERE:
            rows.append(("Mittelpunkt (mm)", _fmt_vec(feature.origin)))
            if feature.radius is not None:
                rows.append(("Radius R", f"{feature.radius:.3f} mm"))
                rows.append(("Durchmesser ø", f"{2.0 * feature.radius:.3f} mm"))
            if feature.is_internal is not None:
                rows.append(("Ausrichtung", "Innenkugel" if feature.is_internal else "Außenkugel"))

        else:
            rows.append(("Schwerpunkt (mm)", _fmt_vec(feature.origin)))

        b = feature.bbox
        rows.append(("BBox X (mm)", f"[{b[0]:.2f}, {b[3]:.2f}]"))
        rows.append(("BBox Y (mm)", f"[{b[1]:.2f}, {b[4]:.2f}]"))
        rows.append(("BBox Z (mm)", f"[{b[2]:.2f}, {b[5]:.2f}]"))

        self._populate_grid(rows)
        self._grid_frame.show()

        self._ttrs_value.setText(feature.surface_type.ttrs_dof_summary)
        self._ttrs_card.show()

    def _populate_grid(self, rows: list[tuple[str, str]]) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        for row_idx, (key, value) in enumerate(rows):
            k_lbl = QLabel(key)
            k_lbl.setObjectName("propKey")
            v_lbl = QLabel(value)
            v_lbl.setObjectName("propValue")
            v_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            v_lbl.setWordWrap(True)
            self._grid.addWidget(k_lbl, row_idx, 0, Qt.AlignmentFlag.AlignTop)
            self._grid.addWidget(v_lbl, row_idx, 1, Qt.AlignmentFlag.AlignTop)

    def _set_badge(self, text: str, object_name: str) -> None:
        self._status_badge.setText(text)
        self._status_badge.setObjectName(object_name)
        self._status_badge.style().unpolish(self._status_badge)
        self._status_badge.style().polish(self._status_badge)

    @property
    def current_feature(self) -> GeometricFeature | None:
        return self._current_feature
