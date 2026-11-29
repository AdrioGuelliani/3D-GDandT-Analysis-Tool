"""ISO 5459 / TTRS 6-DOF constraint validator and strict ISO GPS gatekeeper.

Computes locked rigid-body degrees of freedom (Tx, Ty, Tz, Rx, Ry, Rz) using
6D infinitesimal displacement (Plücker / screw) constraint subspaces so arbitrary
3D orientations, redundant datums, off-axis features, and CAD-derived TEDs
(Theoretically Exact Dimensions) are validated rigorously.

Strict ISO GPS invariant:
A tolerance receives `ToleranceStatus.VALID` (`is_zone_allowed == True`) ONLY when
all required degrees of freedom for its 3D tolerance zone are uniquely constrained
by the Datum Reference Frame (or when it is a datum-free form tolerance) and its
nominal CAD geometry is consistent with the requested tolerance type.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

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

# Numerical tolerances
_RANK_TOL = 1e-4
_SUBSPACE_TOL = 1e-3
_ANGLE_TOL_RAD = math.radians(0.5)  # 0.5° nominal CAD parallelism/orthogonality tolerance
_COAXIAL_DIST_TOL_MM = 1e-2  # 0.01 mm nominal axis distance tolerance for coaxiality

_FORM_TYPES = frozenset({ToleranceType.FLATNESS, ToleranceType.CYLINDRICITY})
_ORIENTATION_TYPES = frozenset(
    {
        ToleranceType.PARALLELISM,
        ToleranceType.PERPENDICULARITY,
        ToleranceType.ANGULARITY,
    }
)
_LOCATION_TYPES = frozenset({ToleranceType.POSITION, ToleranceType.COAXIALITY})


@dataclass(frozen=True)
class DrfAnalysis:
    """Detailed 6-DOF constraint analysis of a Datum Reference Frame."""

    constraint_matrix: np.ndarray  # shape (m, 6), dimensionless
    row_basis: np.ndarray  # orthonormal basis of row space, shape (6, rank)
    rank: int
    locked_global_dofs: frozenset[DOFName]
    datum_contributions: tuple[tuple[str, int], ...]
    warnings: tuple[str, ...]


def _unit(vec: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        raise ValueError("Zero-length direction vector cannot be normalized.")
    return arr / n


def _orthonormal_tangent_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return two mutually orthogonal unit vectors `(e1, e2)` perpendicular to `axis`."""
    a = _unit(axis)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(a, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = _unit(np.cross(a, ref))
    e2 = _unit(np.cross(a, e1))
    return e1, e2


def _translation_row(
    point: np.ndarray,
    direction: np.ndarray,
    ref_origin: np.ndarray,
    char_length: float,
) -> np.ndarray:
    """Build 6D infinitesimal constraint row enforcing zero motion of `point` along `direction`."""
    u = _unit(direction)
    r_scaled = (point - ref_origin) / char_length
    moment = np.cross(r_scaled, u)
    return np.concatenate([u, moment])


def _rotation_row(axis: np.ndarray) -> np.ndarray:
    """Build 6D infinitesimal constraint row enforcing zero rotation about `axis`."""
    v = _unit(axis)
    return np.concatenate([np.zeros(3, dtype=np.float64), v])


def _feature_constraint_rows(
    feature: GeometricFeature,
    ref_origin: np.ndarray,
    char_length: float,
) -> np.ndarray:
    """Return TTRS constraint rows (ISO 5459 invariance class) locked by `feature`.

    - Plane:    3 rows (T_n, R_e1, R_e2)
    - Cylinder: 4 rows (T_e1, T_e2, R_e1, R_e2)
    - Cone:     5 rows (T_e1, T_e2, T_a, R_e1, R_e2) about the cone apex
    - Sphere:   3 rows (T_x, T_y, T_z) about the sphere center
    """
    if not feature.is_selectable:
        return np.empty((0, 6), dtype=np.float64)

    origin = np.asarray(feature.origin, dtype=np.float64)

    if feature.surface_type is SurfaceType.PLANE:
        if feature.axis is None:
            return np.empty((0, 6), dtype=np.float64)
        n = _unit(feature.axis)
        e1, e2 = _orthonormal_tangent_basis(n)
        return np.vstack(
            [
                _translation_row(origin, n, ref_origin, char_length),
                _rotation_row(e1),
                _rotation_row(e2),
            ]
        )

    if feature.surface_type is SurfaceType.CYLINDER:
        if feature.axis is None:
            return np.empty((0, 6), dtype=np.float64)
        a = _unit(feature.axis)
        e1, e2 = _orthonormal_tangent_basis(a)
        return np.vstack(
            [
                _translation_row(origin, e1, ref_origin, char_length),
                _translation_row(origin, e2, ref_origin, char_length),
                _rotation_row(e1),
                _rotation_row(e2),
            ]
        )

    if feature.surface_type is SurfaceType.CONE:
        if feature.axis is None:
            return np.empty((0, 6), dtype=np.float64)
        a = _unit(feature.axis)
        e1, e2 = _orthonormal_tangent_basis(a)
        apex = np.asarray(feature.apex if feature.apex is not None else feature.origin, dtype=float)
        return np.vstack(
            [
                _translation_row(apex, e1, ref_origin, char_length),
                _translation_row(apex, e2, ref_origin, char_length),
                _translation_row(apex, a, ref_origin, char_length),
                _rotation_row(e1),
                _rotation_row(e2),
            ]
        )

    if feature.surface_type is SurfaceType.SPHERE:
        return np.vstack(
            [
                _translation_row(origin, np.array([1.0, 0.0, 0.0]), ref_origin, char_length),
                _translation_row(origin, np.array([0.0, 1.0, 0.0]), ref_origin, char_length),
                _translation_row(origin, np.array([0.0, 0.0, 1.0]), ref_origin, char_length),
            ]
        )

    return np.empty((0, 6), dtype=np.float64)


def _row_space_basis(matrix: np.ndarray) -> np.ndarray:
    """Compute orthonormal column basis `Q` (shape `(6, rank)`) of the row space of `matrix`."""
    if matrix.size == 0:
        return np.empty((6, 0), dtype=np.float64)
    _, s, vt = np.linalg.svd(matrix, full_matrices=False)
    if s.size == 0 or s[0] < _RANK_TOL:
        return np.empty((6, 0), dtype=np.float64)
    rank = int(np.sum(s > max(_RANK_TOL, 1e-6 * s[0])))
    return vt[:rank, :].T


def _is_row_locked(row: np.ndarray, basis_q: np.ndarray) -> bool:
    """Return True iff constraint vector `row` lies in the span of `basis_q`."""
    norm = float(np.linalg.norm(row))
    if norm < 1e-12:
        return True
    if basis_q.shape[1] == 0:
        return False
    proj = basis_q @ (basis_q.T @ row)
    residual = float(np.linalg.norm(row - proj))
    return residual <= _SUBSPACE_TOL * norm


def _dominant_dof_label(row: np.ndarray) -> DOFName:
    """Map a 6D constraint vector to its dominant canonical DOF name `(Tx..Rz)`."""
    idx = int(np.argmax(np.abs(row)))
    return ALL_DOFS[idx]


def _locked_canonical_dofs(basis_q: np.ndarray) -> frozenset[DOFName]:
    """Check which of the 6 canonical basis DOFs (Tx..Rz) at the reference origin are locked."""
    locked: set[DOFName] = set()
    eye6 = np.eye(6, dtype=np.float64)
    for idx, name in enumerate(ALL_DOFS):
        if _is_row_locked(eye6[idx], basis_q):
            locked.add(name)
    return frozenset(locked)


def _characteristic_length(features: dict[str, GeometricFeature]) -> float:
    """Compute a stable length scale (mm) to balance translation and rotation singular values."""
    if not features:
        return 50.0
    xs = [f.bbox[0] for f in features.values()] + [f.bbox[3] for f in features.values()]
    ys = [f.bbox[1] for f in features.values()] + [f.bbox[4] for f in features.values()]
    zs = [f.bbox[2] for f in features.values()] + [f.bbox[5] for f in features.values()]
    diag = math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)
    return max(10.0, diag)


def analyze_drf(
    drf: DatumReferenceFrame | None,
    features: dict[str, GeometricFeature],
    *,
    ref_origin: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
) -> DrfAnalysis:
    """Evaluate the cumulative 6-DOF constraint subspace locked by an ordered DRF."""
    if drf is None:
        return DrfAnalysis(
            constraint_matrix=np.empty((0, 6), dtype=np.float64),
            row_basis=np.empty((6, 0), dtype=np.float64),
            rank=0,
            locked_global_dofs=frozenset(),
            datum_contributions=(),
            warnings=(),
        )

    origin = np.asarray(ref_origin, dtype=np.float64)
    char_len = _characteristic_length(features)

    stacked = np.empty((0, 6), dtype=np.float64)
    prev_rank = 0
    contributions: list[tuple[str, int]] = []
    warnings: list[str] = []
    seen_feature_ids: set[str] = set()

    for datum in drf.ordered_datums():
        feat = features.get(datum.feature_id)
        if feat is None:
            warnings.append(
                f"Bezug {datum.label} verweist auf unbekannte Fläche '{datum.feature_id}'."
            )
            continue
        if not feat.is_selectable:
            warnings.append(
                f"Bezug {datum.label} ({feat.face_id}) ist eine gesperrte "
                f"{feat.surface_type.display_name_de}-Fläche."
            )
            continue
        if datum.feature_id in seen_feature_ids:
            warnings.append(
                f"Bezug {datum.label} ({datum.feature_id}) wird mehrfach im DRF verwendet."
            )
            continue
        seen_feature_ids.add(datum.feature_id)

        rows = _feature_constraint_rows(feat, origin, char_len)
        stacked = np.vstack([stacked, rows]) if stacked.size else rows
        basis = _row_space_basis(stacked)
        new_rank = basis.shape[1]
        added = new_rank - prev_rank
        contributions.append((datum.label, added))
        if added == 0:
            warnings.append(
                f"Bezug {datum.label} ({feat.face_id}) sperrt keine zusätzlichen "
                "Freiheitsgrade (redundant zum vorherigen Bezug)."
            )
        prev_rank = new_rank

    final_basis = _row_space_basis(stacked)
    return DrfAnalysis(
        constraint_matrix=stacked,
        row_basis=final_basis,
        rank=final_basis.shape[1],
        locked_global_dofs=_locked_canonical_dofs(final_basis),
        datum_contributions=tuple(contributions),
        warnings=tuple(warnings),
    )


def _point_to_line_distance(
    point: np.ndarray,
    line_origin: np.ndarray,
    line_dir: np.ndarray,
) -> float:
    """Euclidean distance from `point` to the infinite line `(line_origin, line_dir)`."""
    u = _unit(line_dir)
    diff = point - line_origin
    perp = diff - np.dot(diff, u) * u
    return float(np.linalg.norm(perp))


def _vectors_angle_rad(v1: np.ndarray, v2: np.ndarray) -> float:
    """Acute angle in `[0, pi/2]` between two undirected unit vectors."""
    dot = abs(float(np.clip(np.dot(_unit(v1), _unit(v2)), -1.0, 1.0)))
    return float(math.acos(dot))


def _check_orientation_ted(
    tol_type: ToleranceType,
    target: GeometricFeature,
    primary_feat: GeometricFeature,
) -> tuple[bool, str]:
    """Validate that CAD nominal geometry matches parallelism / perpendicularity / angularity."""
    if target.axis is None:
        return False, "Zielfläche besitzt keine gültige Richtungs-/Normalenachse."

    if primary_feat.axis is None:
        # Sphere datum has no orientation vector — cannot establish orientation alone
        return (
            False,
            f"Primärbezug ({primary_feat.surface_type.display_name_de}) definiert keine Richtung.",
        )

    angle_vec = _vectors_angle_rad(np.asarray(target.axis), np.asarray(primary_feat.axis))
    target_is_plane = target.surface_type is SurfaceType.PLANE
    primary_is_plane = primary_feat.surface_type is SurfaceType.PLANE
    mixed_plane_axis = target_is_plane != primary_is_plane

    # Physical angle between the two geometric elements (accounting for plane normal vs. plane)
    geom_angle = (0.5 * math.pi - angle_vec) if mixed_plane_axis else angle_vec
    geom_deg = math.degrees(geom_angle)

    if tol_type is ToleranceType.PARALLELISM:
        if geom_angle > _ANGLE_TOL_RAD:
            return (
                False,
                f"Nenngeometrie ist nicht parallel zum Primärbezug "
                f"(CAD-Winkel = {geom_deg:.2f}° statt 0°).",
            )
        return True, f"TED-Prüfung OK: Nennlage parallel zum Primärbezug ({geom_deg:.2f}°)."

    if tol_type is ToleranceType.PERPENDICULARITY:
        if abs(geom_angle - 0.5 * math.pi) > _ANGLE_TOL_RAD:
            return (
                False,
                f"Nenngeometrie ist nicht rechtwinklig zum Primärbezug "
                f"(CAD-Winkel = {geom_deg:.2f}° statt 90°).",
            )
        return True, f"TED-Prüfung OK: Nennlage rechtwinklig zum Primärbezug ({geom_deg:.2f}°)."

    # ANGULARITY
    if target.surface_type is SurfaceType.CONE and target.half_angle_rad is not None:
        half_deg = math.degrees(target.half_angle_rad)
        if geom_angle <= _ANGLE_TOL_RAD or abs(geom_angle - 0.5 * math.pi) <= _ANGLE_TOL_RAD:
            # Coaxial or perpendicular cone axis: generatrix has genuine TED half-angle alpha
            return (
                True,
                f"TED-Prüfung OK: Kegel-Mantellinie mit Nenn-Halbwinkel α = {half_deg:.2f}°.",
            )
        return (
            True,
            f"TED-Prüfung OK: Kegelachse geneigt unter {geom_deg:.2f}° (α = {half_deg:.2f}°).",
        )

    if geom_angle <= _ANGLE_TOL_RAD or abs(geom_angle - 0.5 * math.pi) <= _ANGLE_TOL_RAD:
        return (
            False,
            f"Nennwinkel beträgt {geom_deg:.2f}° (0° oder 90°) – für Neigung ist ein "
            "schräger Winkel erforderlich (sonst Parallelität/Rechtwinkligkeit).",
        )
    return True, f"TED-Prüfung OK: Nenn-Neigungswinkel = {geom_deg:.2f}°."


def _required_rows_for_tolerance(
    spec: ToleranceSpec,
    target: GeometricFeature,
    ref_origin: np.ndarray,
    char_length: float,
) -> list[tuple[DOFName, np.ndarray]]:
    """Return the exact 6D constraint rows that MUST be locked by the DRF for zone uniqueness."""
    tol_type = spec.tolerance_type

    if tol_type in _FORM_TYPES:
        return []

    if tol_type in _ORIENTATION_TYPES:
        if target.axis is None:
            return []
        a = _unit(target.axis)
        e1, e2 = _orthonormal_tangent_basis(a)
        r1 = _rotation_row(e1)
        r2 = _rotation_row(e2)
        return [(_dominant_dof_label(r1), r1), (_dominant_dof_label(r2), r2)]

    if tol_type is ToleranceType.COAXIALITY:
        if target.axis is None:
            return []
        a = _unit(target.axis)
        e1, e2 = _orthonormal_tangent_basis(a)
        origin = np.asarray(target.origin, dtype=np.float64)
        rows = [
            _translation_row(origin, e1, ref_origin, char_length),
            _translation_row(origin, e2, ref_origin, char_length),
            _rotation_row(e1),
            _rotation_row(e2),
        ]
        return [(_dominant_dof_label(row), row) for row in rows]

    # POSITION: all non-invariant DOFs of the target feature must be constrained by the DRF
    raw_rows = _feature_constraint_rows(target, ref_origin, char_length)
    return [(_dominant_dof_label(raw_rows[i]), raw_rows[i]) for i in range(raw_rows.shape[0])]


def _drf_contains_coaxial_axis(
    drf: DatumReferenceFrame,
    target: GeometricFeature,
    features: dict[str, GeometricFeature],
) -> tuple[bool, str]:
    """Check whether the DRF includes a Cylinder/Cone datum nominally coaxial with `target`."""
    if target.axis is None:
        return False, "Zielfläche besitzt keine Achse."
    t_origin = np.asarray(target.origin, dtype=np.float64)
    t_axis = _unit(target.axis)

    axis_datums: list[tuple[Datum, GeometricFeature]] = []
    for datum in drf.ordered_datums():
        feat = features.get(datum.feature_id)
        if feat is not None and feat.surface_type in {SurfaceType.CYLINDER, SurfaceType.CONE}:
            axis_datums.append((datum, feat))

    if not axis_datums:
        return (
            False,
            "Koaxialität erfordert eine zylindrische oder kegelige Bezugsachse im DRF.",
        )

    for datum, dfeat in axis_datums:
        if dfeat.axis is None:
            continue
        angle = _vectors_angle_rad(t_axis, np.asarray(dfeat.axis))
        dist = _point_to_line_distance(t_origin, np.asarray(dfeat.origin), np.asarray(dfeat.axis))
        if angle <= _ANGLE_TOL_RAD and dist <= _COAXIAL_DIST_TOL_MM:
            return (
                True,
                f"TED-Prüfung OK: Nennachse koaxial zu Bezug {datum.label} ({dfeat.face_id}).",
            )

    return (
        False,
        "Zielachse ist in der CAD-Nenngeometrie nicht koaxial zur gewählten Bezugsachse.",
    )


def validate_tolerance(
    spec: ToleranceSpec,
    features: dict[str, GeometricFeature],
) -> ValidationResult:
    """Validate an ISO GPS tolerance specification against strict 3D DOF uniqueness rules.

    Returns a `ValidationResult` whose `is_zone_allowed` property is strictly `True`
    if and only if `status is ToleranceStatus.VALID`.
    """
    messages: list[str] = []

    if spec.value_mm <= 0.0:
        return ValidationResult(
            status=ToleranceStatus.INVALID,
            messages=("Toleranzwert t muss strikt größer als 0 mm sein.",),
        )

    target = features.get(spec.target_feature_id)
    if target is None:
        return ValidationResult(
            status=ToleranceStatus.INVALID,
            messages=(f"Zielfläche '{spec.target_feature_id}' wurde im Modell nicht gefunden.",),
        )

    if not target.is_selectable:
        return ValidationResult(
            status=ToleranceStatus.INVALID,
            messages=(
                f"Zielfläche {target.face_id} ({target.surface_type.display_name_de}) ist "
                "für ISO-GPS-Toleranzen gesperrt.",
            ),
        )

    tol_type = spec.tolerance_type

    # 1. Compatibility check between tolerance type and target surface type
    allowed_surfaces: dict[ToleranceType, frozenset[SurfaceType]] = {
        ToleranceType.FLATNESS: frozenset({SurfaceType.PLANE}),
        ToleranceType.CYLINDRICITY: frozenset({SurfaceType.CYLINDER}),
        ToleranceType.PARALLELISM: frozenset(
            {SurfaceType.PLANE, SurfaceType.CYLINDER, SurfaceType.CONE}
        ),
        ToleranceType.PERPENDICULARITY: frozenset(
            {SurfaceType.PLANE, SurfaceType.CYLINDER, SurfaceType.CONE}
        ),
        ToleranceType.ANGULARITY: frozenset(
            {SurfaceType.PLANE, SurfaceType.CYLINDER, SurfaceType.CONE}
        ),
        ToleranceType.POSITION: frozenset(
            {SurfaceType.PLANE, SurfaceType.CYLINDER, SurfaceType.CONE, SurfaceType.SPHERE}
        ),
        ToleranceType.COAXIALITY: frozenset({SurfaceType.CYLINDER, SurfaceType.CONE}),
    }
    if target.surface_type not in allowed_surfaces[tol_type]:
        return ValidationResult(
            status=ToleranceStatus.INVALID,
            messages=(
                f"Toleranzart '{tol_type.value}' ist nicht anwendbar auf "
                f"{target.surface_type.display_name_de} ({target.face_id}).",
            ),
        )

    # 2. Form tolerances: no datum reference permitted; always uniquely floating
    if tol_type in _FORM_TYPES:
        if spec.drf is not None:
            return ValidationResult(
                status=ToleranceStatus.INVALID,
                messages=(
                    "Formtoleranzen (Ebenheit / Zylindrizität) dürfen gemäß ISO 1101 "
                    "kein Bezugssystem referenzieren.",
                ),
            )
        return ValidationResult(
            status=ToleranceStatus.VALID,
            locked_dofs=frozenset(),
            required_dofs=frozenset(),
            missing_dofs=frozenset(),
            messages=(
                f"Vollständig: Schwebende Formtoleranzzone (±{spec.value_mm / 2.0:.4f} mm) "
                "ohne Bezug erforderlich.",
            ),
        )

    # 3. Orientation & Location tolerances require a valid DRF
    char_len = _characteristic_length(features)
    ref_origin = np.asarray(target.origin, dtype=np.float64)
    req_pairs = _required_rows_for_tolerance(spec, target, ref_origin, char_len)
    required_dofs = frozenset(name for name, _ in req_pairs)

    if spec.drf is None:
        return ValidationResult(
            status=ToleranceStatus.INCOMPLETE,
            locked_dofs=frozenset(),
            required_dofs=required_dofs,
            missing_dofs=required_dofs,
            messages=(
                "Unvollständig: Richtungs- und Lagetoleranzen erfordern ein Bezugssystem (DRF). "
                "Es wird keine 3D-Toleranzzone erzeugt.",
            ),
        )

    # Check datum integrity & self-reference
    ordered = spec.drf.ordered_datums()
    for datum in ordered:
        dfeat = features.get(datum.feature_id)
        if dfeat is None:
            return ValidationResult(
                status=ToleranceStatus.INVALID,
                required_dofs=required_dofs,
                missing_dofs=required_dofs,
                messages=(
                    f"Bezug {datum.label} verweist auf unbekannte Fläche {datum.feature_id}.",
                ),
            )
        if not dfeat.is_selectable:
            return ValidationResult(
                status=ToleranceStatus.INVALID,
                required_dofs=required_dofs,
                missing_dofs=required_dofs,
                messages=(
                    f"Bezug {datum.label} ({dfeat.face_id}) ist eine gesperrte Fläche "
                    "und nicht als Bezug zulässig.",
                ),
            )
        if datum.feature_id == target.face_id:
            return ValidationResult(
                status=ToleranceStatus.INVALID,
                required_dofs=required_dofs,
                missing_dofs=required_dofs,
                messages=(
                    f"Zielfläche {target.face_id} kann nicht auf sich selbst "
                    f"(Bezug {datum.label}) toleriert werden.",
                ),
            )

    # Evaluate DRF constraint subspace about target.origin!
    # Evaluating at target.origin naturally captures lever-arm coupling (e.g., off-axis hole + Rz).
    drf_analysis = analyze_drf(spec.drf, features, ref_origin=ref_origin)
    messages.extend(drf_analysis.warnings)

    # 4. Geometric TED validation (orientation angle / coaxiality)
    if tol_type in _ORIENTATION_TYPES:
        primary_feat = features[spec.drf.primary.feature_id]
        ted_ok, ted_msg = _check_orientation_ted(tol_type, target, primary_feat)
        messages.append(ted_msg)
        if not ted_ok:
            return ValidationResult(
                status=ToleranceStatus.INVALID,
                locked_dofs=drf_analysis.locked_global_dofs,
                required_dofs=required_dofs,
                missing_dofs=frozenset(),
                messages=tuple(messages),
            )

    if tol_type is ToleranceType.COAXIALITY:
        coax_ok, coax_msg = _drf_contains_coaxial_axis(spec.drf, target, features)
        messages.append(coax_msg)
        if not coax_ok:
            # Missing datum axis means incomplete DRF if only a plane was given
            has_axis_datum = any(
                features[d.feature_id].surface_type in {SurfaceType.CYLINDER, SurfaceType.CONE}
                for d in ordered
            )
            status = ToleranceStatus.INVALID if has_axis_datum else ToleranceStatus.INCOMPLETE
            missing = frozenset(
                name for name, row in req_pairs if not _is_row_locked(row, drf_analysis.row_basis)
            )
            return ValidationResult(
                status=status,
                locked_dofs=drf_analysis.locked_global_dofs,
                required_dofs=required_dofs,
                missing_dofs=missing,
                messages=tuple(messages),
            )

    # 5. Strict 6-DOF uniqueness test: EVERY required constraint row must lie in DRF row space
    missing_dofs_set: set[DOFName] = set()
    for dof_name, row in req_pairs:
        if not _is_row_locked(row, drf_analysis.row_basis):
            missing_dofs_set.add(dof_name)

    if missing_dofs_set:
        missing_sorted = ", ".join(d for d in ALL_DOFS if d in missing_dofs_set)
        messages.append(
            f"Unvollständig: DRF sperrt nicht alle erforderlichen Freiheitsgrade "
            f"(es fehlen: {missing_sorted}). Keine 3D-Toleranzzone erlaubt."
        )
        return ValidationResult(
            status=ToleranceStatus.INCOMPLETE,
            locked_dofs=drf_analysis.locked_global_dofs,
            required_dofs=required_dofs,
            missing_dofs=frozenset(missing_dofs_set),
            messages=tuple(messages),
        )

    drf_str = "|".join(d.label for d in ordered)
    messages.append(
        f"Vollständig: Bezugssystem [{drf_str}] sperrt alle erforderlichen Freiheitsgrade "
        f"(Rang {drf_analysis.rank}/6). 3D-Toleranzzone freigegeben."
    )
    return ValidationResult(
        status=ToleranceStatus.VALID,
        locked_dofs=drf_analysis.locked_global_dofs,
        required_dofs=required_dofs,
        missing_dofs=frozenset(),
        messages=tuple(messages),
    )
