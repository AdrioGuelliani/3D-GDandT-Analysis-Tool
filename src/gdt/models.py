"""Core GD&T domain models (ISO GPS / ISO 1101 / ISO 5459).

Pure data models decoupled from GUI and CAD kernel internals so all validation
and solver logic can be tested headlessly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal


class SurfaceType(StrEnum):
    """Classification of extracted CAD B-Rep faces."""

    PLANE = "plane"
    CYLINDER = "cylinder"
    CONE = "cone"
    SPHERE = "sphere"
    TORUS = "torus"
    BSPLINE = "bspline"
    OTHER = "other"

    @property
    def is_selectable(self) -> bool:
        """Only the four analytical primitives are selectable for ISO GPS tolerancing."""
        return self in {
            SurfaceType.PLANE,
            SurfaceType.CYLINDER,
            SurfaceType.CONE,
            SurfaceType.SPHERE,
        }

    @property
    def display_name_de(self) -> str:
        """German display label for UI views."""
        labels = {
            SurfaceType.PLANE: "Ebene",
            SurfaceType.CYLINDER: "Zylinder",
            SurfaceType.CONE: "Kegel",
            SurfaceType.SPHERE: "Kugel",
            SurfaceType.TORUS: "Torus",
            SurfaceType.BSPLINE: "B-Spline",
            SurfaceType.OTHER: "Freiform",
        }
        return labels[self]

    @property
    def ttrs_dof_summary(self) -> str:
        """Summary of locked DOFs when used as a primary datum (ISO 5459 / TTRS)."""
        summaries = {
            SurfaceType.PLANE: "3 DOFs (Tz, Rx, Ry)",
            SurfaceType.CYLINDER: "4 DOFs (Tx, Ty, Rx, Ry)",
            SurfaceType.CONE: "5 DOFs (Tx, Ty, Tz, Rx, Ry)",
            SurfaceType.SPHERE: "3 DOFs (Tx, Ty, Tz)",
            SurfaceType.TORUS: "Gesperrt (keine analytische Regelfläche)",
            SurfaceType.BSPLINE: "Gesperrt (Freiformfläche)",
            SurfaceType.OTHER: "Gesperrt (nicht unterstützt)",
        }
        return summaries[self]


class ToleranceType(StrEnum):
    """MVP ISO GPS form, orientation, and location tolerance types."""

    # Form (no datum reference required)
    FLATNESS = "flatness"
    CYLINDRICITY = "cylindricity"

    # Orientation (requires datum locking relevant rotational DOFs)
    PARALLELISM = "parallelism"
    PERPENDICULARITY = "perpendicularity"
    ANGULARITY = "angularity"

    # Location (requires DRF locking relevant rotational + translational DOFs)
    POSITION = "position"
    COAXIALITY = "coaxiality"


class ToleranceStatus(StrEnum):
    """Strict ISO GPS uniqueness gatekeeper state."""

    VALID = "Vollständig"
    INCOMPLETE = "Unvollständig"
    INVALID = "Ungültig"


DOFName = Literal["Tx", "Ty", "Tz", "Rx", "Ry", "Rz"]
ALL_DOFS: tuple[DOFName, ...] = ("Tx", "Ty", "Tz", "Rx", "Ry", "Rz")
Vec3 = tuple[float, float, float]
BBox6 = tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class GeometricFeature:
    """Analytical or locked face extracted from a STEP model.

    Conventions by `surface_type`:
    - PLANE: `origin` is the face centroid projected onto the plane; `axis` is the outward
      unit normal vector.
    - CYLINDER: `origin` is the start point on the axis; `axis` is the unit direction vector
      pointing toward the end point `origin + length * axis`; `radius` is the cylinder radius;
      `length` is the axial extent.
    - CONE: `origin` is the reference point on the axis at the start of the frustum; `axis` is
      the unit direction vector along the frustum; `radius` is the radius at `origin`;
      `radius_end` is the radius at `origin + length * axis`; `half_angle_rad` is the positive
      half opening angle; `apex` is the theoretical cone apex.
    - SPHERE: `origin` is the sphere center; `radius` is the sphere radius.
    - TORUS / BSPLINE / OTHER: `origin` is the surface center of mass; `is_selectable` is False.
    """

    face_id: str
    name: str
    surface_type: SurfaceType
    origin: Vec3
    axis: Vec3 | None = None
    radius: float | None = None
    radius_end: float | None = None
    half_angle_rad: float | None = None
    apex: Vec3 | None = None
    length: float | None = None
    is_internal: bool | None = None
    area: float = 0.0
    bbox: BBox6 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    @property
    def is_selectable(self) -> bool:
        return self.surface_type.is_selectable

    @property
    def diameter(self) -> float | None:
        return None if self.radius is None else 2.0 * self.radius


@dataclass(frozen=True)
class Datum:
    """Datum feature (Primary A, Secondary B, Tertiary C, ...) referencing a selectable face."""

    label: str
    feature_id: str


@dataclass(frozen=True)
class DatumReferenceFrame:
    """Ordered ISO 5459 Datum Reference Frame (primary, optional secondary & tertiary)."""

    primary: Datum
    secondary: Datum | None = None
    tertiary: Datum | None = None

    def ordered_datums(self) -> tuple[Datum, ...]:
        """Return active datums in strict precedence order."""
        items = [self.primary]
        if self.secondary is not None:
            items.append(self.secondary)
        if self.tertiary is not None:
            items.append(self.tertiary)
        return tuple(items)


@dataclass(frozen=True)
class ToleranceSpec:
    """ISO GPS tolerance specification attached to a single analytical feature."""

    spec_id: str
    tolerance_type: ToleranceType
    target_feature_id: str
    value_mm: float
    drf: DatumReferenceFrame | None = None

    def __post_init__(self) -> None:
        # Qt (PySide6) liefert StrEnum-Daten als plain str zurueck -> normalisieren.
        if not isinstance(self.tolerance_type, ToleranceType):
            object.__setattr__(self, "tolerance_type", ToleranceType(self.tolerance_type))


@dataclass(frozen=True)
class ValidationResult:
    """Result of the DOF uniqueness validation controlling 3D zone generation."""

    status: ToleranceStatus
    locked_dofs: frozenset[DOFName] = field(default_factory=frozenset)
    required_dofs: frozenset[DOFName] = field(default_factory=frozenset)
    missing_dofs: frozenset[DOFName] = field(default_factory=frozenset)
    messages: tuple[str, ...] = ()

    @property
    def is_zone_allowed(self) -> bool:
        """Strict ISO GPS invariant: zones are ONLY rendered when fully & uniquely determined."""
        return self.status is ToleranceStatus.VALID
