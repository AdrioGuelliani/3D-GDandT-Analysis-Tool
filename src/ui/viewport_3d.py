"""PyVistaQt 3D CAD viewport with per-face rendering, click picking, and geometry helpers."""

from __future__ import annotations

import math

import numpy as np
import pyvista as pv
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker

from cad.step_loader import FaceMesh, LoadedStepModel
from gdt.din_symbols import (
    build_center_cross_segments,
    build_dash_dot_segments,
    build_datum_triangle_geometry,
)
from gdt.models import GeometricFeature, SurfaceType, Vec3
from gdt.zone_generator import ToleranceZoneVisual

# Uniform neutral CAD material for selectable analytical faces; darker matte gray for locked faces
SURFACE_COLORS: dict[SurfaceType, str] = {
    SurfaceType.PLANE: "#8fa3b8",
    SurfaceType.CYLINDER: "#8fa3b8",
    SurfaceType.CONE: "#8fa3b8",
    SurfaceType.SPHERE: "#8fa3b8",
    SurfaceType.TORUS: "#525a64",
    SurfaceType.BSPLINE: "#525a64",
    SurfaceType.OTHER: "#525a64",
}

SELECTED_FACE_COLOR = "#ff9f1c"
LOCKED_INSPECT_COLOR = "#6e7681"
HELPER_ACCENT_COLOR = "#ff6b6b"
CENTERLINE_COLOR = "#ff7b72"  # DIN ISO 128-24 Strichpunktlinie (Typ 04.1)
DATUM_SYMBOL_COLOR = "#f0f6fc"  # DIN EN ISO 5459 Bezugsdreieck + Bezugslinie
PROBE_MARKER_COLOR = "#56d364"
BACKGROUND_TOP = "#1c2128"
BACKGROUND_BOTTOM = "#12161c"


def _segments_to_polydata(segments: list[tuple[np.ndarray, np.ndarray]]) -> pv.PolyData:
    """Convert a list of 3D line segments into a single PyVista PolyData line mesh."""
    if not segments:
        return pv.PolyData()
    pts = np.vstack([np.vstack([s0, s1]) for s0, s1 in segments]).astype(np.float64)
    n_seg = len(segments)
    lines = np.empty((n_seg, 3), dtype=np.int32)
    lines[:, 0] = 2
    lines[:, 1] = np.arange(0, 2 * n_seg, 2, dtype=np.int32)
    lines[:, 2] = np.arange(1, 2 * n_seg, 2, dtype=np.int32)
    return pv.PolyData(pts, lines=lines.ravel())


def face_mesh_to_polydata(face_mesh: FaceMesh) -> pv.PolyData:
    """Convert a `FaceMesh` into a PyVista `PolyData` mesh."""
    if face_mesh.is_empty:
        return pv.PolyData()
    nb_tris = face_mesh.triangles.shape[0]
    face_cells = np.hstack(
        [
            np.full((nb_tris, 1), 3, dtype=np.int32),
            face_mesh.triangles.astype(np.int32, copy=False),
        ]
    ).ravel()
    return pv.PolyData(face_mesh.vertices.astype(np.float64, copy=False), face_cells)


class Viewport3D(QWidget):
    """Interactive VTK/PyVista 3D CAD viewer embedded inside a Qt6 widget."""

    face_selected = Signal(str)
    locked_face_clicked = Signal(str)
    selection_cleared = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._model: LoadedStepModel | None = None
        self._face_actors: dict[str, object] = {}
        self._actor_to_face_id: dict[int, str] = {}
        self._helper_actors: list[object] = []
        self._centerline_actors: list[object] = []
        self._datum_actors: list[object] = []
        self._zone_actors: list[object] = []
        self._probe_actors: list[object] = []
        self._datums: dict[str, str | None] = {"A": None, "B": None, "C": None}
        self._selected_face_id: str | None = None
        self._inspected_locked_id: str | None = None
        self._show_edges: bool = False
        self._show_centerlines: bool = True
        self._part_translucent: bool = False
        self._press_pos: tuple[int, int] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plotter = QtInteractor(self)
        self.plotter.set_background(BACKGROUND_BOTTOM, top=BACKGROUND_TOP)
        self.plotter.add_axes(line_width=2, color="#dce3ec")
        layout.addWidget(self.plotter.interactor)

        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.002)
        self._install_pick_observers()

    def _install_pick_observers(self) -> None:
        """Install click-vs-drag VTK observers so camera orbit never conflicts with picking."""
        iren = self.plotter.iren
        if iren is None:
            return
        iren.add_observer("LeftButtonPressEvent", self._on_left_press)
        iren.add_observer("LeftButtonReleaseEvent", self._on_left_release)

    def _on_left_press(self, obj, _event) -> None:
        self._press_pos = obj.GetEventPosition()

    def _on_left_release(self, obj, _event) -> None:
        if self._press_pos is None or self._model is None:
            self._press_pos = None
            return
        x, y = obj.GetEventPosition()
        px, py = self._press_pos
        self._press_pos = None

        # Treat pointer movement >= 5 px as camera orbit/pan rather than face pick
        if math.hypot(x - px, y - py) >= 5.0:
            return
        self.pick_at_screen_pos(x, y)

    def pick_at_screen_pos(self, x: int, y: int) -> str | None:
        """Perform a VTK ray-cast pick at viewport pixel coordinates `(x, y)`."""
        if self._model is None:
            return None

        self._picker.Pick(x, y, 0, self.plotter.renderer)
        picked_actor = self._picker.GetActor()
        if picked_actor is None:
            self.clear_selection()
            self.selection_cleared.emit()
            return None

        face_id = self._actor_to_face_id.get(id(picked_actor))
        if face_id is None:
            return None

        feature = self._model.get_feature(face_id)
        if feature is None:
            return None

        if feature.is_selectable:
            self.select_face(face_id, emit_signal=True)
        else:
            self.inspect_locked_face(face_id, emit_signal=True)
        return face_id

    def load_model(self, model: LoadedStepModel) -> None:
        """Clear previous scene and render all faces of a loaded STEP model."""
        self.clear_scene()
        self._model = model

        for feature in model.features:
            fmesh = model.face_meshes.get(feature.face_id)
            if fmesh is None or fmesh.is_empty:
                continue

            poly = face_mesh_to_polydata(fmesh)
            color = SURFACE_COLORS.get(feature.surface_type, "#636b75")
            specular = 0.25 if feature.is_selectable else 0.05
            diffuse = 0.85 if feature.is_selectable else 0.65

            actor = self.plotter.add_mesh(
                poly,
                name=f"face_{feature.face_id}",
                color=color,
                smooth_shading=False,
                show_edges=self._show_edges,
                edge_color="#1b222c",
                specular=specular,
                diffuse=diffuse,
                pickable=True,
                reset_camera=False,
            )
            self._face_actors[feature.face_id] = actor
            self._actor_to_face_id[id(actor)] = feature.face_id

        if self._show_centerlines:
            self._rebuild_centerlines()
        self.set_view_iso()

    def clear_scene(self) -> None:
        """Remove all model actors, helpers, DIN overlays, probe markers, and tolerance zones."""
        self._clear_helpers()
        self._clear_centerlines()
        self._clear_datum_symbols()
        self.clear_tolerance_zones()
        self.clear_probe_marker()
        self.plotter.clear_actors()
        self._face_actors.clear()
        self._actor_to_face_id.clear()
        self._datums = {"A": None, "B": None, "C": None}
        self._selected_face_id = None
        self._inspected_locked_id = None
        self._model = None

    def _restore_face_appearance(self, face_id: str | None) -> None:
        if face_id is None or self._model is None:
            return
        actor = self._face_actors.get(face_id)
        feature = self._model.get_feature(face_id)
        if actor is None or feature is None:
            return
        color = pv.Color(SURFACE_COLORS.get(feature.surface_type, "#636b75")).float_rgb
        prop = actor.GetProperty()
        prop.SetColor(*color)
        prop.SetAmbient(0.1)

    def clear_selection(self) -> None:
        """Clear active face highlighting and analytical geometry overlay."""
        self._restore_face_appearance(self._selected_face_id)
        self._restore_face_appearance(self._inspected_locked_id)
        self._selected_face_id = None
        self._inspected_locked_id = None
        self._clear_helpers()
        self.plotter.render()

    def select_face(self, face_id: str, *, emit_signal: bool = False) -> None:
        """Highlight a selectable analytical face and draw its nominal axis/normal helper."""
        if self._model is None:
            return
        feature = self._model.get_feature(face_id)
        if feature is None:
            return
        if not feature.is_selectable:
            self.inspect_locked_face(face_id, emit_signal=emit_signal)
            return

        self._restore_face_appearance(self._selected_face_id)
        self._restore_face_appearance(self._inspected_locked_id)
        self._inspected_locked_id = None
        self._selected_face_id = face_id

        actor = self._face_actors.get(face_id)
        if actor is not None:
            prop = actor.GetProperty()
            prop.SetColor(*pv.Color(SELECTED_FACE_COLOR).float_rgb)
            prop.SetAmbient(0.28)

        self._draw_feature_helper(feature)
        self.plotter.render()
        if emit_signal:
            self.face_selected.emit(face_id)

    def inspect_locked_face(self, face_id: str, *, emit_signal: bool = False) -> None:
        """Acknowledge click on a locked non-analytical face without selecting it for GD&T."""
        if self._model is None:
            return
        self._restore_face_appearance(self._selected_face_id)
        self._restore_face_appearance(self._inspected_locked_id)
        self._selected_face_id = None
        self._inspected_locked_id = face_id
        self._clear_helpers()

        actor = self._face_actors.get(face_id)
        if actor is not None:
            prop = actor.GetProperty()
            prop.SetColor(*pv.Color(LOCKED_INSPECT_COLOR).float_rgb)
            prop.SetAmbient(0.2)

        self.plotter.render()
        if emit_signal:
            self.locked_face_clicked.emit(face_id)

    def _clear_helpers(self) -> None:
        for actor in self._helper_actors:
            self.plotter.remove_actor(actor, render=False)
        self._helper_actors.clear()

    def _draw_feature_helper(self, feature: GeometricFeature) -> None:
        """Render nominal normal arrow, symmetry axis, or center marker for the selected face."""
        self._clear_helpers()
        if self._model is None:
            return

        b = self._model.bounds
        diag = max(10.0, math.dist(b[:3], b[3:]))
        arrow_len = 0.14 * diag

        if feature.surface_type is SurfaceType.PLANE and feature.axis is not None:
            arrow = pv.Arrow(
                start=feature.origin,
                direction=feature.axis,
                scale=arrow_len,
                tip_radius=0.12,
                shaft_radius=0.04,
            )
            actor = self.plotter.add_mesh(
                arrow,
                name="helper_normal",
                color=HELPER_ACCENT_COLOR,
                pickable=False,
                reset_camera=False,
            )
            self._helper_actors.append(actor)

        elif feature.surface_type in {SurfaceType.CYLINDER, SurfaceType.CONE}:
            if feature.axis is not None and feature.length is not None:
                o = np.array(feature.origin, dtype=np.float64)
                a = np.array(feature.axis, dtype=np.float64)
                # Project model bounding-box corners onto axis so centerline clearly exits solid
                corners = np.array(
                    [(x, y, z) for x in (b[0], b[3]) for y in (b[1], b[4]) for z in (b[2], b[5])],
                    dtype=np.float64,
                )
                proj = (corners - o) @ a
                ext = 0.15 * diag
                s_min = min(0.0, float(proj.min())) - ext
                s_max = max(feature.length, float(proj.max())) + ext
                p0 = o + s_min * a
                p1 = o + s_max * a
                # DIN ISO 128-24 Typ 04.1: Strichpunktlinie (long dash - dot - long dash)
                segs = build_dash_dot_segments(
                    p0,
                    p1,
                    dash_len=0.11 * diag,
                    gap_len=0.028 * diag,
                    dot_len=0.014 * diag,
                )
                poly = _segments_to_polydata(segs)
                actor = self.plotter.add_mesh(
                    poly,
                    name="helper_axis",
                    color=HELPER_ACCENT_COLOR,
                    line_width=2.5,
                    pickable=False,
                    reset_camera=False,
                )
                self._helper_actors.append(actor)

        elif feature.surface_type is SurfaceType.SPHERE:
            # DIN ISO 128-24 Strichpunkt-Mittelpunktkreuz fuer abgeleiteten Kugelmittelpunkt
            arm = max(0.08 * diag, (feature.radius or 0.0) * 1.25)
            segs = build_center_cross_segments(feature.origin, arm)
            poly = _segments_to_polydata(segs)
            actor = self.plotter.add_mesh(
                poly,
                name="helper_center",
                color=HELPER_ACCENT_COLOR,
                line_width=2.2,
                pickable=False,
                reset_camera=False,
            )
            self._helper_actors.append(actor)

    # --- DIN ISO 128-24 derived centerlines & DIN EN ISO 5459 datum symbols ---

    def _clear_centerlines(self) -> None:
        for actor in self._centerline_actors:
            self.plotter.remove_actor(actor, render=False)
        self._centerline_actors.clear()

    def _rebuild_centerlines(self) -> None:
        """Render DIN ISO 128-24 Strichpunktlinien for all unique rotational axes in the model."""
        self._clear_centerlines()
        if self._model is None or not self._show_centerlines:
            return

        b = self._model.bounds
        diag = max(10.0, math.dist(b[:3], b[3:]))
        ext = 0.10 * diag

        # Group coaxial cylinders/cones into a single unified centerline per unique 3D axis
        axis_groups: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        for feat in self._model.selectable_features:
            if feat.surface_type not in {SurfaceType.CYLINDER, SurfaceType.CONE}:
                continue
            if feat.axis is None or feat.length is None:
                continue
            o = np.asarray(feat.origin, dtype=np.float64)
            a = np.asarray(feat.axis, dtype=np.float64)
            a_norm = float(np.linalg.norm(a))
            if a_norm < 1e-12:
                continue
            a = a / a_norm
            matched = False
            for idx, (go, ga, s_min, s_max) in enumerate(axis_groups):
                if abs(float(np.dot(a, ga))) > 0.9995:
                    dist = float(np.linalg.norm(np.cross(o - go, ga)))
                    if dist < 0.05:
                        p_a = float(np.dot(o - go, ga))
                        p_b = float(np.dot(o + feat.length * a - go, ga))
                        axis_groups[idx] = (
                            go,
                            ga,
                            min(s_min, p_a, p_b),
                            max(s_max, p_a, p_b),
                        )
                        matched = True
                        break
            if not matched:
                axis_groups.append((o, a, 0.0, float(feat.length)))

        all_segs: list[tuple[np.ndarray, np.ndarray]] = []
        for go, ga, s_min, s_max in axis_groups:
            p0 = go + (s_min - ext) * ga
            p1 = go + (s_max + ext) * ga
            all_segs.extend(
                build_dash_dot_segments(
                    p0,
                    p1,
                    dash_len=0.11 * diag,
                    gap_len=0.028 * diag,
                    dot_len=0.014 * diag,
                )
            )

        if all_segs:
            poly = _segments_to_polydata(all_segs)
            actor = self.plotter.add_mesh(
                poly,
                name="din_centerlines",
                color=CENTERLINE_COLOR,
                line_width=1.8,
                pickable=False,
                reset_camera=False,
            )
            self._centerline_actors.append(actor)

    def set_show_centerlines(self, show: bool) -> None:
        """Toggle DIN ISO 128-24 dash-dotted centerlines for derived cylinder/cone axes."""
        self._show_centerlines = show
        if show:
            self._rebuild_centerlines()
        else:
            self._clear_centerlines()
        self.plotter.render()

    def _clear_datum_symbols(self) -> None:
        for actor in self._datum_actors:
            self.plotter.remove_actor(actor, render=False)
        self._datum_actors.clear()

    def set_datums(self, datums: dict[str, str | None]) -> None:
        """Render DIN EN ISO 5459 datum symbols (filled triangle + leader + [A]/[B]/[C] box)."""
        self._datums = {k: datums.get(k) for k in ("A", "B", "C")}
        self._clear_datum_symbols()
        if self._model is None:
            self.plotter.render()
            return

        b = self._model.bounds
        diag = max(10.0, math.dist(b[:3], b[3:]))
        tri_h = 0.042 * diag
        leader_len = 0.14 * diag

        label_points: list[np.ndarray] = []
        label_texts: list[str] = []

        for idx, lbl in enumerate(("A", "B", "C")):
            fid = self._datums.get(lbl)
            if not fid:
                continue
            feat = self._model.get_feature(fid)
            if feat is None or not feat.is_selectable:
                continue

            anchor, outward = self._datum_anchor_and_dir(feat, idx)
            tri_verts, lead_start, lead_end = build_datum_triangle_geometry(
                anchor,
                outward,
                triangle_height=tri_h,
                leader_length=leader_len,
            )
            tri_mesh = pv.PolyData(tri_verts, np.array([3, 0, 1, 2], dtype=np.int32))
            t_actor = self.plotter.add_mesh(
                tri_mesh,
                name=f"datum_tri_{lbl}",
                color=DATUM_SYMBOL_COLOR,
                lighting=False,
                pickable=False,
                reset_camera=False,
            )
            self._datum_actors.append(t_actor)

            lead_actor = self.plotter.add_mesh(
                pv.Line(lead_start, lead_end),
                name=f"datum_leader_{lbl}",
                color=DATUM_SYMBOL_COLOR,
                line_width=2.0,
                pickable=False,
                reset_camera=False,
            )
            self._datum_actors.append(lead_actor)

            label_points.append(lead_end)
            label_texts.append(f" {lbl} ")

        if label_points:
            lbl_actor = self.plotter.add_point_labels(
                np.vstack(label_points),
                label_texts,
                name="datum_labels",
                font_size=14,
                bold=True,
                text_color="#0d1117",
                shape="rect",
                shape_color=DATUM_SYMBOL_COLOR,
                shape_opacity=1.0,
                fill_shape=True,
                margin=4,
                always_visible=True,
                show_points=False,
                render=False,
            )
            self._datum_actors.append(lbl_actor)

        self.plotter.render()

    def _datum_anchor_and_dir(
        self,
        feat: GeometricFeature,
        slot_idx: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute clean anchor point and outward leader vector for a DIN 5459 datum symbol."""
        bbox = feat.bbox
        angles = (0.35, -0.75, 2.4)
        phi = angles[slot_idx % len(angles)]
        radial = np.array([math.cos(phi), math.sin(phi), 0.0], dtype=np.float64)

        if feat.surface_type is SurfaceType.PLANE and feat.axis is not None:
            n = np.asarray(feat.axis, dtype=np.float64)
            n = n / max(1e-12, float(np.linalg.norm(n)))
            # If horizontal plane (normal ~ Z), anchor near outer rim pointing radially/normally
            if abs(float(n[2])) > 0.9:
                r_out = max(abs(bbox[0]), abs(bbox[3]), abs(bbox[1]), abs(bbox[4])) * 0.92
                anchor = np.array(
                    [r_out * radial[0], r_out * radial[1], float(feat.origin[2])],
                    dtype=np.float64,
                )
                return anchor, n
            anchor = np.asarray(feat.origin, dtype=np.float64)
            return anchor, n

        if feat.surface_type in {SurfaceType.CYLINDER, SurfaceType.CONE} and feat.axis is not None:
            o = np.asarray(feat.origin, dtype=np.float64)
            a = np.asarray(feat.axis, dtype=np.float64)
            a = a / max(1e-12, float(np.linalg.norm(a)))
            mid = o + 0.5 * float(feat.length or 0.0) * a
            r = float(feat.radius or 0.0)
            if feat.radius_end is not None:
                r = 0.5 * (r + float(feat.radius_end))
            # Perpendicular direction to axis for radial attachment
            perp = radial - float(np.dot(radial, a)) * a
            if float(np.linalg.norm(perp)) < 1e-6:
                perp = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            perp = perp / float(np.linalg.norm(perp))
            return mid + r * perp, perp

        return np.asarray(feat.origin, dtype=np.float64), radial

    # --- Milestone 2 & 3 overlays (tolerance zones and evaluation probe marker) ---

    def add_tolerance_zone_mesh(
        self,
        mesh: pv.PolyData,
        *,
        name: str,
        color: str = "#2ec4b6",
        opacity: float = 0.35,
    ) -> object:
        """Render a semi-transparent 3D tolerance zone overlay (non-pickable)."""
        actor = self.plotter.add_mesh(
            mesh,
            name=name,
            color=color,
            opacity=opacity,
            smooth_shading=True,
            pickable=False,
            reset_camera=False,
        )
        self._zone_actors.append(actor)
        self.plotter.render()
        return actor

    def set_tolerance_zones(self, zones: list[ToleranceZoneVisual]) -> None:
        """Atomically replace all rendered 3D tolerance zone meshes."""
        self.clear_tolerance_zones()
        for zone in zones:
            actor = self.plotter.add_mesh(
                zone.mesh,
                name=f"zone_{zone.spec_id}",
                color=zone.color,
                opacity=zone.opacity,
                smooth_shading=True,
                pickable=False,
                reset_camera=False,
            )
            self._zone_actors.append(actor)
        self._apply_part_opacity()
        self.plotter.render()

    def clear_tolerance_zones(self) -> None:
        """Remove all rendered tolerance zone overlays."""
        for actor in self._zone_actors:
            self.plotter.remove_actor(actor, render=False)
        self._zone_actors.clear()

    def _apply_part_opacity(self) -> None:
        """Use translucent CAD rendering when requested or when internal zones are displayed."""
        opacity = 0.34 if (self._part_translucent or bool(self._zone_actors)) else 1.0
        for actor in self._face_actors.values():
            actor.GetProperty().SetOpacity(opacity)

    def set_part_translucent(self, translucent: bool) -> None:
        """Manually toggle translucent (X-ray) CAD solid rendering."""
        self._part_translucent = translucent
        self._apply_part_opacity()
        self.plotter.render()

    def clear_probe_marker(self) -> None:
        """Remove rendered solver evaluation probe marker."""
        for actor in self._probe_actors:
            self.plotter.remove_actor(actor, render=False)
        self._probe_actors.clear()

    def set_probe_point(
        self,
        point: Vec3 | None,
        direction: Vec3 | None = None,
    ) -> None:
        """Render a 3D marker and direction arrow for the SDT target evaluation point."""
        self.clear_probe_marker()
        if point is None or self._model is None:
            self.plotter.render()
            return

        b = self._model.bounds
        diag = max(10.0, math.dist(b[:3], b[3:]))
        sphere = pv.Sphere(radius=0.018 * diag, center=point)
        s_actor = self.plotter.add_mesh(
            sphere,
            name="probe_point",
            color=PROBE_MARKER_COLOR,
            pickable=False,
            reset_camera=False,
        )
        self._probe_actors.append(s_actor)

        if direction is not None:
            arrow = pv.Arrow(
                start=point,
                direction=direction,
                scale=0.14 * diag,
                tip_radius=0.14,
                shaft_radius=0.05,
            )
            a_actor = self.plotter.add_mesh(
                arrow,
                name="probe_direction",
                color=PROBE_MARKER_COLOR,
                pickable=False,
                reset_camera=False,
            )
            self._probe_actors.append(a_actor)

        self.plotter.render()

    # --- Camera & display controls ---

    def set_show_edges(self, show: bool) -> None:
        """Toggle triangle wireframe edge overlay on CAD faces."""
        self._show_edges = show
        for actor in self._face_actors.values():
            actor.GetProperty().SetEdgeVisibility(show)
        self.plotter.render()

    def set_parallel_projection(self, enabled: bool) -> None:
        """Toggle orthographic (parallel) vs. perspective camera projection."""
        if enabled:
            self.plotter.enable_parallel_projection()
        else:
            self.plotter.disable_parallel_projection()
        self.plotter.render()

    def set_view_iso(self) -> None:
        self.plotter.view_isometric()
        self.plotter.reset_camera()
        self.plotter.render()

    def set_view_front(self) -> None:
        self.plotter.view_xz()
        self.plotter.reset_camera()
        self.plotter.render()

    def set_view_top(self) -> None:
        self.plotter.view_xy()
        self.plotter.reset_camera()
        self.plotter.render()

    def set_view_bottom(self) -> None:
        self.plotter.view_xy(negative=True)
        self.plotter.reset_camera()
        self.plotter.render()

    def set_view_right(self) -> None:
        self.plotter.view_yz()
        self.plotter.reset_camera()
        self.plotter.render()

    def reset_view(self) -> None:
        self.set_view_iso()

    @property
    def selected_face_id(self) -> str | None:
        return self._selected_face_id

    @property
    def actor_count(self) -> int:
        return len(self._face_actors)

    @property
    def zone_actor_count(self) -> int:
        return len(self._zone_actors)

    def shutdown(self) -> None:
        """Cleanly release VTK/OpenGL resources on widget close."""
        self.plotter.close()
