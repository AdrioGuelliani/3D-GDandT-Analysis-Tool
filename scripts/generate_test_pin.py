#!/usr/bin/env python3
"""Generate a parametric STEP reference model of Bauteil 1 (Aufnahmestift).

Creates a precision locating pin for the metrology setup described in the project
specification:
- Bottom end face + lead-in chamfer (Plane + Cone)
- Clamping shaft cylinder (Cylinder, ø20 mm)
- Shaft-to-collar grinding relief undercut / Freistich (Torus -> locked/non-selectable)
- Precision flange / collar with lower seating shoulder plane (Plane, Datum A candidate),
  outer cylinder (ø36 mm), optional orienting flat (Plane, Datum C candidate for full 6-DOF DRF),
  and upper annular plane (Plane)
- Conical seating surface / Kegelauflage (Cone, 45° half-angle / 90° included, ø28 -> ø12 mm)
- Cone-to-guide-pin grinding relief undercut / Freistich (Torus -> locked/non-selectable)
- Upper cylindrical guide pin / Führungszapfen (Cylinder, ø12 mm)
- Top lead-in chamfer (Cone) and top end face (Plane)

All dimensions are in millimeters (mm), axis aligned with +Z, bottom face at Z = 0.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeRevol
from OCP.GC import GC_MakeArcOfCircle
from OCP.GeomAbs import (
    GeomAbs_BSplineSurface,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCP.gp import gp, gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape

DEFAULT_OUTPUT_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "sample_models" / "aufnahmestift.step"
)

SURFACE_TYPE_LABELS: dict[int, tuple[str, bool]] = {
    GeomAbs_Plane: ("Plane", True),
    GeomAbs_Cylinder: ("Cylinder", True),
    GeomAbs_Cone: ("Cone", True),
    GeomAbs_Sphere: ("Sphere", True),
    GeomAbs_Torus: ("Torus (Freistich)", False),
    GeomAbs_BSplineSurface: ("B-Spline", False),
}


@dataclass(frozen=True)
class PinDimensions:
    """Parametric dimensions (in mm / degrees) for Bauteil 1 (Aufnahmestift)."""

    # Bottom clamping shaft (Schaftzylinder)
    shaft_radius: float = 10.0  # ø20.0 mm
    shaft_length: float = 25.0
    bottom_chamfer: float = 1.0  # 1.0 x 45°

    # Shaft-to-collar undercut (Freistich 1 -> Torus)
    shaft_undercut_height: float = 1.8
    shaft_undercut_depth: float = 0.6

    # Collar / flange (Auflagebund)
    collar_radius: float = 18.0  # ø36.0 mm
    collar_height: float = 7.0
    include_index_flat: bool = True
    index_flat_x: float = 16.5  # Flat on collar at x = +16.5 mm (for 6-DOF Datum C testing)

    # Conical seat (Kegelauflage)
    cone_bottom_radius: float = 14.0  # ø28.0 mm
    cone_top_radius: float = 6.0  # ø12.0 mm (matches guide pin)
    cone_half_angle_deg: float = 45.0  # 90° included angle

    # Cone-to-guide-pin undercut (Freistich 2 -> Torus)
    cone_undercut_height: float = 2.0
    cone_undercut_depth: float = 0.8

    # Upper cylindrical guide pin (oberer Führungszapfen)
    guide_pin_radius: float = 6.0  # ø12.0 mm
    guide_pin_length: float = 18.0
    top_chamfer: float = 1.0  # 1.0 x 45°

    def validate(self) -> None:
        """Ensure geometric consistency of all parameters."""
        if self.shaft_radius <= self.bottom_chamfer + self.shaft_undercut_depth:
            raise ValueError("shaft_radius must exceed bottom_chamfer + shaft_undercut_depth.")
        if self.shaft_length <= self.bottom_chamfer + self.shaft_undercut_height:
            raise ValueError("shaft_length must exceed bottom_chamfer + shaft_undercut_height.")
        if self.collar_radius <= self.shaft_radius:
            raise ValueError("collar_radius must exceed shaft_radius.")
        if self.collar_radius <= self.cone_bottom_radius:
            raise ValueError("collar_radius must exceed cone_bottom_radius.")
        if self.cone_bottom_radius <= self.cone_top_radius:
            raise ValueError("cone_bottom_radius must exceed cone_top_radius.")
        if not (5.0 <= self.cone_half_angle_deg <= 85.0):
            raise ValueError("cone_half_angle_deg must lie between 5° and 85°.")
        if self.guide_pin_radius != self.cone_top_radius:
            raise ValueError(
                "guide_pin_radius should match cone_top_radius for clean undercut transition."
            )
        if self.guide_pin_radius <= self.cone_undercut_depth + self.top_chamfer:
            raise ValueError("guide_pin_radius must exceed cone_undercut_depth + top_chamfer.")
        if self.include_index_flat and not (
            self.cone_bottom_radius < self.index_flat_x < self.collar_radius
        ):
            raise ValueError(
                "index_flat_x must lie strictly between cone_bottom_radius and collar_radius."
            )

    @property
    def cone_height(self) -> float:
        return (self.cone_bottom_radius - self.cone_top_radius) / math.tan(
            math.radians(self.cone_half_angle_deg)
        )

    @property
    def z_collar_bottom(self) -> float:
        return self.shaft_length

    @property
    def z_collar_top(self) -> float:
        return self.z_collar_bottom + self.collar_height

    @property
    def z_cone_top(self) -> float:
        return self.z_collar_top + self.cone_height

    @property
    def z_guide_start(self) -> float:
        return self.z_cone_top + self.cone_undercut_height

    @property
    def z_guide_end(self) -> float:
        return self.z_guide_start + self.guide_pin_length

    @property
    def total_height(self) -> float:
        return self.z_guide_end + self.top_chamfer


def _make_line_edge(p1: tuple[float, float], p2: tuple[float, float]):
    """Create a straight edge in the XZ plane (y = 0)."""
    return BRepBuilderAPI_MakeEdge(gp_Pnt(p1[0], 0.0, p1[1]), gp_Pnt(p2[0], 0.0, p2[1])).Edge()


def _make_arc_edge(
    p_start: tuple[float, float],
    p_mid: tuple[float, float],
    p_end: tuple[float, float],
):
    """Create a circular arc edge in the XZ plane through three points."""
    arc = GC_MakeArcOfCircle(
        gp_Pnt(p_start[0], 0.0, p_start[1]),
        gp_Pnt(p_mid[0], 0.0, p_mid[1]),
        gp_Pnt(p_end[0], 0.0, p_end[1]),
    )
    if not arc.IsDone():
        raise RuntimeError(f"Failed to construct circular arc through {p_start}, {p_mid}, {p_end}.")
    return BRepBuilderAPI_MakeEdge(arc.Value()).Edge()


def build_test_pin_shape(dims: PinDimensions = PinDimensions()) -> TopoDS_Shape:
    """Construct the B-Rep solid of Bauteil 1 (Aufnahmestift) using OpenCASCADE."""
    dims.validate()

    # Key Z coordinates along the revolution axis
    z0 = 0.0
    z_bot_chamfer = dims.bottom_chamfer
    z_shaft_uc_start = dims.z_collar_bottom - dims.shaft_undercut_height
    z_shaft_uc_mid = dims.z_collar_bottom - 0.5 * dims.shaft_undercut_height
    z_collar_bot = dims.z_collar_bottom
    z_collar_top = dims.z_collar_top
    z_cone_top = dims.z_cone_top
    z_cone_uc_mid = z_cone_top + 0.5 * dims.cone_undercut_height
    z_guide_start = dims.z_guide_start
    z_guide_end = dims.z_guide_end
    z_top = dims.total_height

    # Closed half-profile in XZ plane (y = 0, r >= 0)
    edges = [
        # Bottom end plane (r = 0 -> r_shaft - chamfer)
        _make_line_edge((0.0, z0), (dims.shaft_radius - dims.bottom_chamfer, z0)),
        # Bottom lead-in chamfer (Cone)
        _make_line_edge(
            (dims.shaft_radius - dims.bottom_chamfer, z0), (dims.shaft_radius, z_bot_chamfer)
        ),
        # Clamping shaft cylinder (Schaftzylinder)
        _make_line_edge((dims.shaft_radius, z_bot_chamfer), (dims.shaft_radius, z_shaft_uc_start)),
        # Shaft-to-collar relief undercut / Freistich (Circular arc -> Torus)
        _make_arc_edge(
            (dims.shaft_radius, z_shaft_uc_start),
            (dims.shaft_radius - dims.shaft_undercut_depth, z_shaft_uc_mid),
            (dims.shaft_radius, z_collar_bot),
        ),
        # Lower collar seating plane (Auflageplanfläche / Datum A candidate)
        _make_line_edge((dims.shaft_radius, z_collar_bot), (dims.collar_radius, z_collar_bot)),
        # Collar outer cylinder (Bund)
        _make_line_edge((dims.collar_radius, z_collar_bot), (dims.collar_radius, z_collar_top)),
        # Upper collar annular plane
        _make_line_edge(
            (dims.collar_radius, z_collar_top), (dims.cone_bottom_radius, z_collar_top)
        ),
        # Conical seating surface (Kegelauflage)
        _make_line_edge(
            (dims.cone_bottom_radius, z_collar_top), (dims.cone_top_radius, z_cone_top)
        ),
        # Cone-to-guide-pin relief undercut / Freistich (Circular arc -> Torus)
        _make_arc_edge(
            (dims.cone_top_radius, z_cone_top),
            (dims.cone_top_radius - dims.cone_undercut_depth, z_cone_uc_mid),
            (dims.guide_pin_radius, z_guide_start),
        ),
        # Upper cylindrical guide pin (oberer Führungszapfen)
        _make_line_edge(
            (dims.guide_pin_radius, z_guide_start), (dims.guide_pin_radius, z_guide_end)
        ),
        # Top lead-in chamfer (Cone)
        _make_line_edge(
            (dims.guide_pin_radius, z_guide_end), (dims.guide_pin_radius - dims.top_chamfer, z_top)
        ),
        # Top planar end face (obere Planfläche)
        _make_line_edge((dims.guide_pin_radius - dims.top_chamfer, z_top), (0.0, z_top)),
        # Axis closure segment (along Z-axis back to origin)
        _make_line_edge((0.0, z_top), (0.0, z0)),
    ]

    wire_builder = BRepBuilderAPI_MakeWire()
    for edge in edges:
        wire_builder.Add(edge)
    if not wire_builder.IsDone():
        raise RuntimeError("Failed to assemble closed revolution profile wire.")

    profile_face = BRepBuilderAPI_MakeFace(wire_builder.Wire(), True)
    if not profile_face.IsDone():
        raise RuntimeError("Failed to build planar profile face.")

    revolved = BRepPrimAPI_MakeRevol(profile_face.Face(), gp.OZ_s(), 2.0 * math.pi, True)
    if not revolved.IsDone():
        raise RuntimeError("Failed to revolve Aufnahmestift profile around Z-axis.")

    solid: TopoDS_Shape = revolved.Shape()

    # Optional orienting flat (Indexierfläche) on the collar for full 6-DOF DRF testing (A|B|C).
    # Placed at +X so it removes the revolution seam edge rather than splitting the cylinder.
    if dims.include_index_flat:
        margin = 2.0
        cut_box = BRepPrimAPI_MakeBox(
            gp_Pnt(dims.index_flat_x, -dims.collar_radius - margin, z_collar_bot - margin),
            gp_Pnt(dims.collar_radius + margin, dims.collar_radius + margin, z_collar_top + margin),
        ).Shape()
        cut_op = BRepAlgoAPI_Cut(solid, cut_box)
        if not cut_op.IsDone():
            raise RuntimeError("Failed to cut orienting flat on collar.")
        solid = cut_op.Shape()

    analyzer = BRepCheck_Analyzer(solid)
    if not analyzer.IsValid():
        raise RuntimeError("Generated Aufnahmestift B-Rep solid failed OpenCASCADE validity check.")

    return solid


def export_step(shape: TopoDS_Shape, output_path: Path) -> Path:
    """Write an OpenCASCADE shape to a STEP AP214 file in millimeters."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetCVal_s("write.step.schema", "AP214")
    Interface_Static.SetCVal_s("write.step.product.name", "Aufnahmestift_Bauteil1")

    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    status = writer.Write(str(output_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEP export failed with status code {status}.")

    return output_path


def inspect_step_faces(step_path: Path) -> list[dict[str, object]]:
    """Reload a STEP file and summarize every extracted B-Rep face."""
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read back STEP file {step_path} (status={status}).")

    reader.TransferRoots()
    shape = reader.OneShape()

    to_face = getattr(TopoDS, "Face_s", TopoDS.Face)
    unique_faces: list[TopoDS_Face] = []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = to_face(explorer.Current())
        if not any(face.IsSame(existing) for existing in unique_faces):
            unique_faces.append(face)
        explorer.Next()

    faces_info: list[dict[str, object]] = []
    for idx, face in enumerate(unique_faces, start=1):
        surf = BRepAdaptor_Surface(face, True)
        stype = surf.GetType()
        label, selectable = SURFACE_TYPE_LABELS.get(stype, (f"Other({int(stype)})", False))

        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        area = props.Mass()

        details = ""
        if stype == GeomAbs_Plane:
            pln = surf.Plane()
            loc = pln.Location()
            nrm = pln.Axis().Direction()
            sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
            nx, ny, nz = (
                0.0 if abs(val) < 1e-12 else val
                for val in (sign * nrm.X(), sign * nrm.Y(), sign * nrm.Z())
            )
            details = (
                f"origin=({loc.X():.2f}, {loc.Y():.2f}, {loc.Z():.2f}), "
                f"n=({nx:.2f}, {ny:.2f}, {nz:.2f})"
            )
        elif stype == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            details = f"R={cyl.Radius():.2f} mm (ø{2.0 * cyl.Radius():.2f} mm)"
        elif stype == GeomAbs_Cone:
            cone = surf.Cone()
            half_deg = math.degrees(abs(cone.SemiAngle()))
            details = f"half_angle={half_deg:.1f}°, R_ref={cone.RefRadius():.2f} mm"
        elif stype == GeomAbs_Torus:
            tor = surf.Torus()
            details = f"R_major={tor.MajorRadius():.2f} mm, R_minor={tor.MinorRadius():.2f} mm"

        faces_info.append(
            {
                "face_id": f"F{idx:03d}",
                "type": label,
                "selectable": selectable,
                "area_mm2": round(area, 2),
                "details": details,
            }
        )

    return faces_info


def generate_test_pin(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    dims: PinDimensions = PinDimensions(),
) -> Path:
    """Build and export Bauteil 1 (Aufnahmestift) to STEP."""
    shape = build_test_pin_shape(dims)
    return export_step(shape, output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate parametric STEP test geometry for Bauteil 1 (Aufnahmestift)."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output STEP file path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--cone-half-angle",
        type=float,
        default=45.0,
        help="Half opening angle of the conical seat in degrees (default: 45.0).",
    )
    parser.add_argument(
        "--no-index-flat",
        action="store_true",
        help="Omit the orienting flat on the collar (purely axisymmetric pin).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dims = PinDimensions(
        cone_half_angle_deg=args.cone_half_angle,
        include_index_flat=not args.no_index_flat,
    )
    step_path = generate_test_pin(output_path=args.output, dims=dims)
    faces = inspect_step_faces(step_path)

    counts = Counter(f["type"] for f in faces)
    selectable_count = sum(1 for f in faces if f["selectable"])

    print(f"Generated STEP model: {step_path}")
    print(
        f"Total height: {dims.total_height:.2f} mm | "
        f"Cone half-angle: {dims.cone_half_angle_deg:.1f}°"
    )
    locked_count = len(faces) - selectable_count
    print(
        f"Extracted {len(faces)} faces "
        f"({selectable_count} selectable analytical, {locked_count} locked):"
    )
    for surf_type, count in sorted(counts.items()):
        print(f"  - {surf_type}: {count}")
    print("\nFace table:")
    for f in faces:
        status = "SELECTABLE" if f["selectable"] else "LOCKED    "
        print(
            f"  {f['face_id']} | {status} | {f['type']:18s} | "
            f"area={f['area_mm2']:8.2f} mm² | {f['details']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
