"""STEP import, analytical B-Rep face decomposition, and per-face triangulation.

Uses OpenCASCADE (`cadquery-ocp` / `OCP`) to import `.step`/`.stp` files,
extract unique `TopoDS_Face` elements with deterministic Face-IDs, classify
surfaces into selectable analytical primitives (Plane, Cylinder, Cone, Sphere)
vs. locked non-analytical surfaces (Torus, B-Spline, etc.), and generate
outward-oriented triangle meshes for PyVista visualization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import (
    GeomAbs_BSplineSurface,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCP.gp import gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape

from gdt.models import BBox6, GeometricFeature, SurfaceType, Vec3

_TO_FACE = getattr(TopoDS, "Face_s", TopoDS.Face)

_GEOMABS_TO_SURFACE: dict[int, SurfaceType] = {
    GeomAbs_Plane: SurfaceType.PLANE,
    GeomAbs_Cylinder: SurfaceType.CYLINDER,
    GeomAbs_Cone: SurfaceType.CONE,
    GeomAbs_Sphere: SurfaceType.SPHERE,
    GeomAbs_Torus: SurfaceType.TORUS,
    GeomAbs_BSplineSurface: SurfaceType.BSPLINE,
}


@dataclass(frozen=True)
class FaceMesh:
    """Triangulated surface representation of a single B-Rep face."""

    face_id: str
    vertices: np.ndarray  # shape (N, 3), dtype float64
    triangles: np.ndarray  # shape (M, 3), dtype int32

    @property
    def is_empty(self) -> bool:
        return self.vertices.size == 0 or self.triangles.size == 0


@dataclass(frozen=True)
class LoadedStepModel:
    """Container holding all extracted features and triangulated meshes of a STEP file."""

    file_path: Path
    features: tuple[GeometricFeature, ...]
    face_meshes: dict[str, FaceMesh]
    bounds: BBox6

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_feature_by_id",
            {feat.face_id: feat for feat in self.features},
        )

    def get_feature(self, face_id: str) -> GeometricFeature | None:
        """Look up an extracted feature by its Face-ID."""
        return self._feature_by_id.get(face_id)  # type: ignore[attr-defined]

    @property
    def selectable_features(self) -> tuple[GeometricFeature, ...]:
        return tuple(f for f in self.features if f.is_selectable)

    @property
    def locked_features(self) -> tuple[GeometricFeature, ...]:
        return tuple(f for f in self.features if not f.is_selectable)


def _clean_float(val: float, eps: float = 1e-12) -> float:
    return 0.0 if abs(val) < eps else float(val)


def _clean_vec3(vec: np.ndarray | tuple[float, float, float]) -> Vec3:
    return (_clean_float(float(vec[0])), _clean_float(float(vec[1])), _clean_float(float(vec[2])))


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return vec / norm


def _canonicalize_axis(axis: np.ndarray) -> np.ndarray:
    """Orient an undirected axis vector deterministically (+Z preferred, then +Y, then +X)."""
    unit = _normalize(axis)
    for idx in (2, 1, 0):
        if abs(unit[idx]) > 1e-6:
            return unit if unit[idx] > 0.0 else -unit
    return unit


def _extract_unique_faces(shape: TopoDS_Shape) -> list[TopoDS_Face]:
    """Extract unique `TopoDS_Face` instances in deterministic topological order."""
    unique_faces: list[TopoDS_Face] = []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = _TO_FACE(explorer.Current())
        if not any(face.IsSame(existing) for existing in unique_faces):
            unique_faces.append(face)
        explorer.Next()
    return unique_faces


def _extract_face_mesh(face_id: str, face: TopoDS_Face) -> FaceMesh:
    """Read OpenCASCADE triangulation of a face with outward triangle winding."""
    loc = TopLoc_Location()
    triangulation = BRep_Tool.Triangulation_s(face, loc)
    if triangulation is None:
        return FaceMesh(
            face_id=face_id,
            vertices=np.empty((0, 3), dtype=np.float64),
            triangles=np.empty((0, 3), dtype=np.int32),
        )

    trsf = loc.Transformation()
    nb_nodes = triangulation.NbNodes()
    vertices = np.empty((nb_nodes, 3), dtype=np.float64)
    for i in range(1, nb_nodes + 1):
        pt = triangulation.Node(i).Transformed(trsf)
        vertices[i - 1, 0] = pt.X()
        vertices[i - 1, 1] = pt.Y()
        vertices[i - 1, 2] = pt.Z()

    nb_tris = triangulation.NbTriangles()
    triangles = np.empty((nb_tris, 3), dtype=np.int32)
    is_reversed = face.Orientation() == TopAbs_REVERSED
    for i in range(1, nb_tris + 1):
        n1, n2, n3 = triangulation.Triangle(i).Get()
        if is_reversed:
            triangles[i - 1] = (n1 - 1, n3 - 1, n2 - 1)
        else:
            triangles[i - 1] = (n1 - 1, n2 - 1, n3 - 1)

    return FaceMesh(face_id=face_id, vertices=vertices, triangles=triangles)


def _compute_face_bbox(face: TopoDS_Face, mesh: FaceMesh) -> BBox6:
    """Compute tight axis-aligned bounding box (xmin, ymin, zmin, xmax, ymax, zmax)."""
    if not mesh.is_empty:
        mins = mesh.vertices.min(axis=0)
        maxs = mesh.vertices.max(axis=0)
        return (
            _clean_float(float(mins[0])),
            _clean_float(float(mins[1])),
            _clean_float(float(mins[2])),
            _clean_float(float(maxs[0])),
            _clean_float(float(maxs[1])),
            _clean_float(float(maxs[2])),
        )

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(face, box, True, False)
    if box.IsVoid():
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return (
        _clean_float(xmin),
        _clean_float(ymin),
        _clean_float(zmin),
        _clean_float(xmax),
        _clean_float(ymax),
        _clean_float(zmax),
    )


def _detect_is_internal_revolved(
    face: TopoDS_Face,
    surf: BRepAdaptor_Surface,
    axis_origin: np.ndarray,
    axis_dir: np.ndarray,
) -> bool | None:
    """Determine whether a Cylinder or Cone is an internal (bore) or external (shaft) face."""
    u_mid = 0.5 * (surf.FirstUParameter() + surf.LastUParameter())
    v_mid = 0.5 * (surf.FirstVParameter() + surf.LastVParameter())
    slprops = BRepLProp_SLProps(surf, u_mid, v_mid, 1, 1e-6)
    if not slprops.IsNormalDefined():
        return None

    pt_occt = slprops.Value()
    nrm_occt = slprops.Normal()
    pt = np.array([pt_occt.X(), pt_occt.Y(), pt_occt.Z()], dtype=np.float64)
    nrm = np.array([nrm_occt.X(), nrm_occt.Y(), nrm_occt.Z()], dtype=np.float64)
    if face.Orientation() == TopAbs_REVERSED:
        nrm = -nrm

    rel = pt - axis_origin
    radial = rel - np.dot(rel, axis_dir) * axis_dir
    if float(np.linalg.norm(radial)) < 1e-9:
        return None
    return bool(np.dot(nrm, radial) < 0.0)


def _detect_is_internal_sphere(
    face: TopoDS_Face,
    surf: BRepAdaptor_Surface,
    center: np.ndarray,
) -> bool | None:
    """Determine whether a spherical face is concave (internal) or convex (external)."""
    u_mid = 0.5 * (surf.FirstUParameter() + surf.LastUParameter())
    v_mid = 0.5 * (surf.FirstVParameter() + surf.LastVParameter())
    slprops = BRepLProp_SLProps(surf, u_mid, v_mid, 1, 1e-6)
    if not slprops.IsNormalDefined():
        return None

    pt_occt = slprops.Value()
    nrm_occt = slprops.Normal()
    pt = np.array([pt_occt.X(), pt_occt.Y(), pt_occt.Z()], dtype=np.float64)
    nrm = np.array([nrm_occt.X(), nrm_occt.Y(), nrm_occt.Z()], dtype=np.float64)
    if face.Orientation() == TopAbs_REVERSED:
        nrm = -nrm

    radial = pt - center
    if float(np.linalg.norm(radial)) < 1e-9:
        return None
    return bool(np.dot(nrm, radial) < 0.0)


def _sample_points_for_bounds(
    face: TopoDS_Face, mesh: FaceMesh, surf: BRepAdaptor_Surface
) -> np.ndarray:
    """Return representative 3D points on the face for exact axial projection."""
    if not mesh.is_empty:
        return mesh.vertices

    u0, u1 = surf.FirstUParameter(), surf.LastUParameter()
    v0, v1 = surf.FirstVParameter(), surf.LastVParameter()
    pts = []
    for u in np.linspace(u0, u1, 5):
        for v in np.linspace(v0, v1, 5):
            p: gp_Pnt = surf.Value(float(u), float(v))
            pts.append((p.X(), p.Y(), p.Z()))
    return np.asarray(pts, dtype=np.float64)


def _build_feature_from_face(
    face_id: str,
    face: TopoDS_Face,
    mesh: FaceMesh,
) -> GeometricFeature:
    """Extract analytical surface parameters and metadata for a single B-Rep face."""
    surf = BRepAdaptor_Surface(face, True)
    occt_type = surf.GetType()
    surface_type = _GEOMABS_TO_SURFACE.get(occt_type, SurfaceType.OTHER)

    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    area = float(props.Mass())
    com_occt = props.CentreOfMass()
    centroid = np.array([com_occt.X(), com_occt.Y(), com_occt.Z()], dtype=np.float64)
    bbox = _compute_face_bbox(face, mesh)

    if surface_type is SurfaceType.PLANE:
        pln = surf.Plane()
        pln_loc = pln.Location()
        pln_origin = np.array([pln_loc.X(), pln_loc.Y(), pln_loc.Z()], dtype=np.float64)
        nrm_dir = pln.Axis().Direction()
        normal = _normalize(np.array([nrm_dir.X(), nrm_dir.Y(), nrm_dir.Z()], dtype=np.float64))
        if face.Orientation() == TopAbs_REVERSED:
            normal = -normal

        # Project centroid onto the exact analytical plane so origin lies inside the face
        origin_on_plane = centroid - np.dot(centroid - pln_origin, normal) * normal
        origin_vec = _clean_vec3(origin_on_plane)
        normal_vec = _clean_vec3(normal)

        # Readable descriptor showing dominant coordinate if axis-aligned
        if abs(normal_vec[2]) > 0.999:
            coord_hint = f"Z={origin_vec[2]:.1f}"
        elif abs(normal_vec[0]) > 0.999:
            coord_hint = f"X={origin_vec[0]:.1f}"
        elif abs(normal_vec[1]) > 0.999:
            coord_hint = f"Y={origin_vec[1]:.1f}"
        else:
            coord_hint = "geneigt"

        return GeometricFeature(
            face_id=face_id,
            name=f"{face_id} – Ebene ({coord_hint})",
            surface_type=SurfaceType.PLANE,
            origin=origin_vec,
            axis=normal_vec,
            area=area,
            bbox=bbox,
        )

    if surface_type is SurfaceType.CYLINDER:
        cyl = surf.Cylinder()
        loc = cyl.Location()
        raw_origin = np.array([loc.X(), loc.Y(), loc.Z()], dtype=np.float64)
        raw_dir = cyl.Axis().Direction()
        axis_dir = _canonicalize_axis(
            np.array([raw_dir.X(), raw_dir.Y(), raw_dir.Z()], dtype=np.float64)
        )
        radius = float(cyl.Radius())

        pts = _sample_points_for_bounds(face, mesh, surf)
        projections = (pts - raw_origin) @ axis_dir
        s_min = float(projections.min())
        s_max = float(projections.max())
        length = max(0.0, s_max - s_min)
        axis_start = raw_origin + s_min * axis_dir

        is_internal = _detect_is_internal_revolved(face, surf, raw_origin, axis_dir)
        kind_tag = "Innen" if is_internal else "Außen"

        return GeometricFeature(
            face_id=face_id,
            name=f"{face_id} – Zylinder (ø{2.0 * radius:.1f}, {kind_tag})",
            surface_type=SurfaceType.CYLINDER,
            origin=_clean_vec3(axis_start),
            axis=_clean_vec3(axis_dir),
            radius=radius,
            length=length,
            is_internal=is_internal,
            area=area,
            bbox=bbox,
        )

    if surface_type is SurfaceType.CONE:
        cone = surf.Cone()
        loc = cone.Location()
        raw_origin = np.array([loc.X(), loc.Y(), loc.Z()], dtype=np.float64)
        raw_dir = cone.Axis().Direction()
        raw_axis = _normalize(np.array([raw_dir.X(), raw_dir.Y(), raw_dir.Z()], dtype=np.float64))
        axis_dir = _canonicalize_axis(raw_axis)
        half_angle = abs(float(cone.SemiAngle()))
        apex_occt = cone.Apex()
        apex_pt = np.array([apex_occt.X(), apex_occt.Y(), apex_occt.Z()], dtype=np.float64)

        pts = _sample_points_for_bounds(face, mesh, surf)
        projections = (pts - raw_origin) @ axis_dir
        s_min = float(projections.min())
        s_max = float(projections.max())
        length = max(0.0, s_max - s_min)
        axis_start = raw_origin + s_min * axis_dir
        axis_end = raw_origin + s_max * axis_dir

        # Exact analytical radii at start and end via distance to theoretical apex
        dist_start = abs(float(np.dot(axis_start - apex_pt, axis_dir)))
        dist_end = abs(float(np.dot(axis_end - apex_pt, axis_dir)))
        r_start = dist_start * math.tan(half_angle)
        r_end = dist_end * math.tan(half_angle)

        is_internal = _detect_is_internal_revolved(face, surf, raw_origin, axis_dir)
        half_deg = math.degrees(half_angle)

        return GeometricFeature(
            face_id=face_id,
            name=f"{face_id} – Kegel ({half_deg:.1f}°, ø{2.0 * max(r_start, r_end):.1f})",
            surface_type=SurfaceType.CONE,
            origin=_clean_vec3(axis_start),
            axis=_clean_vec3(axis_dir),
            radius=r_start,
            radius_end=r_end,
            half_angle_rad=half_angle,
            apex=_clean_vec3(apex_pt),
            length=length,
            is_internal=is_internal,
            area=area,
            bbox=bbox,
        )

    if surface_type is SurfaceType.SPHERE:
        sph = surf.Sphere()
        loc = sph.Location()
        center = np.array([loc.X(), loc.Y(), loc.Z()], dtype=np.float64)
        radius = float(sph.Radius())
        is_internal = _detect_is_internal_sphere(face, surf, center)

        return GeometricFeature(
            face_id=face_id,
            name=f"{face_id} – Kugel (R{radius:.1f})",
            surface_type=SurfaceType.SPHERE,
            origin=_clean_vec3(center),
            radius=radius,
            is_internal=is_internal,
            area=area,
            bbox=bbox,
        )

    # Unsupported / non-analytical faces (Torus, B-Spline, etc.) -> locked for tolerancing
    return GeometricFeature(
        face_id=face_id,
        name=f"{face_id} – {surface_type.display_name_de} [gesperrt]",
        surface_type=surface_type,
        origin=_clean_vec3(centroid),
        area=area,
        bbox=bbox,
    )


def load_step_file(
    step_path: Path | str,
    *,
    linear_deflection: float = 0.05,
    angular_deflection: float = 0.2,
) -> LoadedStepModel:
    """Load a `.step` / `.stp` file, classify all faces, and triangulate each face.

    Parameters
    ----------
    step_path:
        Path to the STEP file to import.
    linear_deflection:
        Maximum linear chordal deflection in mm for BRepMesh tessellation.
    angular_deflection:
        Maximum angular deflection in radians for curved surface tessellation.

    Returns
    -------
    LoadedStepModel
        Extracted analytical & locked features together with per-face triangle meshes.
    """
    path = Path(step_path)
    if not path.exists():
        raise FileNotFoundError(f"STEP file not found: {path}")
    if path.suffix.lower() not in {".step", ".stp"}:
        raise ValueError(f"Unsupported file extension '{path.suffix}' (expected .step or .stp).")

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise ValueError(f"Failed to read STEP file '{path}' (OCCT status={status}).")

    nb_roots = reader.TransferRoots()
    if nb_roots == 0:
        raise ValueError(f"No transferable CAD roots found in STEP file '{path}'.")

    shape = reader.OneShape()
    if shape.IsNull():
        raise ValueError(f"Transferred shape is null for STEP file '{path}'.")

    # Tessellate the entire B-Rep solid once so adjacent faces share clean boundary edges
    mesh_algo = BRepMesh_IncrementalMesh(shape, linear_deflection, False, angular_deflection, True)
    mesh_algo.Perform()

    unique_faces = _extract_unique_faces(shape)
    if not unique_faces:
        raise ValueError(f"No B-Rep faces extracted from STEP file '{path}'.")

    features: list[GeometricFeature] = []
    face_meshes: dict[str, FaceMesh] = {}
    all_mins: list[np.ndarray] = []
    all_maxs: list[np.ndarray] = []

    for idx, face in enumerate(unique_faces, start=1):
        face_id = f"F{idx:03d}"
        face_mesh = _extract_face_mesh(face_id, face)
        feature = _build_feature_from_face(face_id, face, face_mesh)
        features.append(feature)
        face_meshes[face_id] = face_mesh
        all_mins.append(np.array(feature.bbox[:3], dtype=np.float64))
        all_maxs.append(np.array(feature.bbox[3:], dtype=np.float64))

    g_min = np.min(np.vstack(all_mins), axis=0)
    g_max = np.max(np.vstack(all_maxs), axis=0)
    bounds: BBox6 = (
        _clean_float(float(g_min[0])),
        _clean_float(float(g_min[1])),
        _clean_float(float(g_min[2])),
        _clean_float(float(g_max[0])),
        _clean_float(float(g_max[1])),
        _clean_float(float(g_max[2])),
    )

    return LoadedStepModel(
        file_path=path.resolve(),
        features=tuple(features),
        face_meshes=face_meshes,
        bounds=bounds,
    )
