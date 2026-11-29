"""Conditional 3D PyVista tolerance zone mesh generator (Milestone 2).

Enforces the strict ISO GPS gatekeeper rule: a 3D tolerance zone mesh is ONLY
generated when `ValidationResult.is_zone_allowed` is `True`. Any incomplete or
invalid tolerance returns `None`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pyvista as pv

from cad.step_loader import FaceMesh
from gdt.models import GeometricFeature, SurfaceType, ToleranceSpec, ToleranceType, ValidationResult

ZONE_COLORS: dict[ToleranceType, str] = {
    ToleranceType.FLATNESS: "#00f5a0",
    ToleranceType.CYLINDRICITY: "#00f5a0",
    ToleranceType.PARALLELISM: "#c77dff",
    ToleranceType.PERPENDICULARITY: "#c77dff",
    ToleranceType.ANGULARITY: "#c77dff",
    ToleranceType.POSITION: "#ff3b8d",
    ToleranceType.COAXIALITY: "#00e5ff",
}


@dataclass(frozen=True)
class ToleranceZoneVisual:
    """Generated 3D PyVista mesh and metadata for a validated tolerance zone."""

    spec_id: str
    mesh: pv.PolyData
    color: str
    opacity: float
    zone_kind: str
    scale_factor: float
    nominal_value_mm: float


def _unit(vec: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError("Zero-length vector cannot be normalized.")
    return arr / norm


def _orthonormal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = _unit(axis)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(a, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = _unit(np.cross(a, ref))
    e2 = _unit(np.cross(a, e1))
    return e1, e2


def _make_frustum_shell(
    origin: np.ndarray,
    axis: np.ndarray,
    length: float,
    r_start: float,
    r_end: float,
    resolution: int = 64,
) -> pv.PolyData:
    """Build an open conical/cylindrical frustum surface mesh in arbitrary 3D orientation."""
    a = _unit(axis)
    e1, e2 = _orthonormal_basis(a)
    r0 = max(1e-3, float(r_start))
    r1 = max(1e-3, float(r_end))

    angles = np.linspace(0.0, 2.0 * math.pi, resolution, endpoint=False)
    cos_a = np.cos(angles)[:, None]
    sin_a = np.sin(angles)[:, None]
    radial_dirs = cos_a * e1[None, :] + sin_a * e2[None, :]

    ring0 = origin[None, :] + r0 * radial_dirs
    ring1 = (origin + length * a)[None, :] + r1 * radial_dirs
    points = np.vstack([ring0, ring1])

    quads: list[int] = []
    for i in range(resolution):
        j = (i + 1) % resolution
        quads.extend([4, i, j, resolution + j, resolution + i])

    return pv.PolyData(points, np.asarray(quads, dtype=np.int32))


def _make_plane_zone_mesh(
    feature: GeometricFeature,
    half_width: float,
    face_mesh: FaceMesh | None,
) -> pv.PolyData:
    """Create two parallel offset planes at `+- half_width` along the plane normal."""
    if feature.axis is None:
        raise ValueError(f"Plane feature {feature.face_id} is missing normal vector.")
    normal = _unit(feature.axis)

    if face_mesh is not None and not face_mesh.is_empty:
        nb_tris = face_mesh.triangles.shape[0]
        cells = np.hstack(
            [
                np.full((nb_tris, 1), 3, dtype=np.int32),
                face_mesh.triangles.astype(np.int32, copy=False),
            ]
        ).ravel()
        upper = pv.PolyData(face_mesh.vertices + half_width * normal, cells.copy())
        lower = pv.PolyData(face_mesh.vertices - half_width * normal, cells.copy())
        return upper.merge(lower)

    # Fallback rectangle derived from bounding box projected onto plane tangent basis
    origin = np.asarray(feature.origin, dtype=np.float64)
    e1, e2 = _orthonormal_basis(normal)
    b = feature.bbox
    corners = np.array(
        [(x, y, z) for x in (b[0], b[3]) for y in (b[1], b[4]) for z in (b[2], b[5])],
        dtype=np.float64,
    )
    rel = corners - origin
    u_min, u_max = float((rel @ e1).min()), float((rel @ e1).max())
    v_min, v_max = float((rel @ e2).min()), float((rel @ e2).max())
    i_size = max(5.0, u_max - u_min)
    j_size = max(5.0, v_max - v_min)
    center_offset = 0.5 * (u_min + u_max) * e1 + 0.5 * (v_min + v_max) * e2

    upper = pv.Plane(
        center=origin + center_offset + half_width * normal,
        direction=normal,
        i_size=i_size,
        j_size=j_size,
    )
    lower = pv.Plane(
        center=origin + center_offset - half_width * normal,
        direction=normal,
        i_size=i_size,
        j_size=j_size,
    )
    return upper.merge(lower)


def _make_axis_cylinder_zone(
    feature: GeometricFeature,
    diameter: float,
) -> pv.PolyData:
    """Create a cylindrical tolerance zone of diameter `t * scale` around a nominal axis."""
    if feature.axis is None:
        raise ValueError(f"Feature {feature.face_id} has no axis for cylindrical zone.")
    axis = _unit(feature.axis)
    origin = np.asarray(feature.origin, dtype=np.float64)
    length = float(feature.length) if feature.length and feature.length > 0.0 else 10.0
    center = origin + 0.5 * length * axis
    radius = max(1e-3, 0.5 * diameter)
    return pv.Cylinder(
        center=center,
        direction=axis,
        radius=radius,
        height=length,
        resolution=48,
        capping=True,
    )


def _make_cylindricity_zone(
    feature: GeometricFeature,
    half_width: float,
) -> pv.PolyData:
    """Create two coaxial cylindrical shells at `R +- half_width`."""
    if feature.axis is None or feature.radius is None:
        raise ValueError(f"Cylinder {feature.face_id} lacks axis or radius.")
    axis = _unit(feature.axis)
    origin = np.asarray(feature.origin, dtype=np.float64)
    length = float(feature.length) if feature.length and feature.length > 0.0 else 10.0
    r_outer = feature.radius + half_width
    r_inner = max(0.05, feature.radius - half_width)
    outer_shell = _make_frustum_shell(origin, axis, length, r_outer, r_outer)
    inner_shell = _make_frustum_shell(origin, axis, length, r_inner, r_inner)
    return outer_shell.merge(inner_shell)


def _make_cone_surface_zone(
    feature: GeometricFeature,
    half_width: float,
) -> pv.PolyData:
    """Create two coaxial conical frustums offset by `+- half_width` normal to the cone surface."""
    if (
        feature.axis is None
        or feature.radius is None
        or feature.radius_end is None
        or feature.half_angle_rad is None
    ):
        raise ValueError(f"Cone {feature.face_id} lacks analytical frustum parameters.")

    axis = _unit(feature.axis)
    origin = np.asarray(feature.origin, dtype=np.float64)
    length = float(feature.length) if feature.length and feature.length > 0.0 else 10.0
    cos_alpha = max(0.1, math.cos(feature.half_angle_rad))
    radial_offset = half_width / cos_alpha

    outer = _make_frustum_shell(
        origin,
        axis,
        length,
        feature.radius + radial_offset,
        feature.radius_end + radial_offset,
    )
    inner = _make_frustum_shell(
        origin,
        axis,
        length,
        max(0.05, feature.radius - radial_offset),
        max(0.05, feature.radius_end - radial_offset),
    )
    return outer.merge(inner)


def generate_tolerance_zone(
    feature: GeometricFeature,
    spec: ToleranceSpec,
    validation: ValidationResult,
    *,
    face_mesh: FaceMesh | None = None,
    scale_factor: float = 50.0,
) -> ToleranceZoneVisual | None:
    """Generate a scaled 3D PyVista tolerance zone mesh if and only if `validation` allows it.

    Returns `None` whenever `validation.is_zone_allowed` is `False` (strict ISO GPS rule).
    """
    if not validation.is_zone_allowed:
        return None
    if scale_factor <= 0.0:
        raise ValueError("scale_factor must be positive.")

    scaled_t = spec.value_mm * scale_factor
    half_width = 0.5 * scaled_t
    color = ZONE_COLORS.get(spec.tolerance_type, "#2ec4b6")

    # 1. Planar tolerances -> two parallel offset planes (+- t/2)
    if feature.surface_type is SurfaceType.PLANE:
        mesh = _make_plane_zone_mesh(feature, half_width, face_mesh)
        return ToleranceZoneVisual(
            spec_id=spec.spec_id,
            mesh=mesh,
            color=color,
            opacity=0.38,
            zone_kind="Zwei parallele Ebenen (±t/2)",
            scale_factor=scale_factor,
            nominal_value_mm=spec.value_mm,
        )

    # 2. Cylindricity -> two coaxial cylindrical shells (R +- t/2)
    if spec.tolerance_type is ToleranceType.CYLINDRICITY:
        mesh = _make_cylindricity_zone(feature, half_width)
        return ToleranceZoneVisual(
            spec_id=spec.spec_id,
            mesh=mesh,
            color=color,
            opacity=0.32,
            zone_kind="Zwei koaxiale Zylinder (R ± t/2)",
            scale_factor=scale_factor,
            nominal_value_mm=spec.value_mm,
        )

    # 3. Cone surface orientation / position -> two coaxial offset cones (+- t/2 normal)
    if feature.surface_type is SurfaceType.CONE and spec.tolerance_type in {
        ToleranceType.ANGULARITY,
        ToleranceType.POSITION,
    }:
        mesh = _make_cone_surface_zone(feature, half_width)
        return ToleranceZoneVisual(
            spec_id=spec.spec_id,
            mesh=mesh,
            color=color,
            opacity=0.44,
            zone_kind="Zwei koaxiale Kegel-Hüllflächen (±t/2 normal)",
            scale_factor=scale_factor,
            nominal_value_mm=spec.value_mm,
        )

    # 4. Cylinder/Cone axis tolerances (Position, Coaxiality, Axis Orientation) -> cylinder øt
    if feature.surface_type in {SurfaceType.CYLINDER, SurfaceType.CONE}:
        mesh = _make_axis_cylinder_zone(feature, scaled_t)
        return ToleranceZoneVisual(
            spec_id=spec.spec_id,
            mesh=mesh,
            color=color,
            opacity=0.78,
            zone_kind="Zylindrische Achsenzone (øt)",
            scale_factor=scale_factor,
            nominal_value_mm=spec.value_mm,
        )

    # 5. Sphere position -> spherical zone of diameter t around center
    if feature.surface_type is SurfaceType.SPHERE:
        mesh = pv.Sphere(radius=max(1e-3, half_width), center=feature.origin)
        return ToleranceZoneVisual(
            spec_id=spec.spec_id,
            mesh=mesh,
            color=color,
            opacity=0.45,
            zone_kind="Kugelzone um Mittelpunkt (øt)",
            scale_factor=scale_factor,
            nominal_value_mm=spec.value_mm,
        )

    return None
