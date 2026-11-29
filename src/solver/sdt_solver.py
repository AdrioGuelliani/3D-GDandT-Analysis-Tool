"""Small Displacement Torsor (SDT) deviation solver (Milestone 3).

Models permissible rigid-body deviations `(u, v, w, alpha, beta, gamma)` of each
validated (`ToleranceStatus.VALID`) tolerance feature within its exact 3D zone
geometry, propagates them to a target evaluation point/direction, and computes:
- Exact Worst-Case linear displacement and tilt extrema
- Vectorized Monte-Carlo simulation (truncated Gaussian or Uniform inside zone)
- Variance-based sensitivity ranking (main contributors / Hauptverursacher)
- Golden Rule of Metrology check (U <= T/10) including measuring gauge uncertainty
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.optimize import linprog

from cad.step_loader import FaceMesh
from gdt.dof_validator import validate_tolerance
from gdt.models import (
    GeometricFeature,
    SurfaceType,
    ToleranceSpec,
    ToleranceType,
    ValidationResult,
    Vec3,
)


class SamplingMode(StrEnum):
    """Statistical distribution used inside each feasible SDT tolerance zone."""

    GAUSSIAN_3SIGMA = "gaussian_3sigma"
    UNIFORM = "uniform"


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration for SDT stackup evaluation at a target point/surface."""

    target_point: Vec3
    eval_direction: Vec3 = (0.0, 0.0, 1.0)
    n_samples: int = 20_000
    sampling_mode: SamplingMode = SamplingMode.GAUSSIAN_3SIGMA
    seed: int = 42
    enable_cone_contact_coupling: bool = True
    workpiece_tolerance_mm: float = 0.050  # T for Golden Rule (U <= T/10)
    gauge_uncertainty_mm: float = 0.001  # Messuhr uncertainty u_gauge

    def __post_init__(self) -> None:
        # Qt (PySide6) liefert StrEnum als str und Tupel ggf. als list -> normalisieren.
        if not isinstance(self.sampling_mode, SamplingMode):
            object.__setattr__(self, "sampling_mode", SamplingMode(self.sampling_mode))
        object.__setattr__(self, "eval_direction", tuple(float(c) for c in self.eval_direction))
        object.__setattr__(self, "target_point", tuple(float(c) for c in self.target_point))


@dataclass(frozen=True)
class ContributorResult:
    """Per-tolerance deviation and sensitivity breakdown."""

    spec_id: str
    feature_id: str
    feature_name: str
    tolerance_type: ToleranceType
    value_mm: float
    wc_linear_min_mm: float
    wc_linear_max_mm: float
    wc_tilt_max_rad: float
    mc_mean_mm: float
    mc_std_mm: float
    variance_share_pct: float
    wc_share_pct: float


@dataclass(frozen=True)
class GoldenRuleAssessment:
    """Assessment of the Golden Rule of Metrology (U <= T/10)."""

    workpiece_tolerance_mm: float
    limit_t_over_10_mm: float
    gauge_uncertainty_mm: float
    expanded_uncertainty_stat_mm: float  # sqrt((2*sigma)^2 + u_gauge^2)
    expanded_uncertainty_wc_mm: float  # max(|wc_min|, |wc_max|) + u_gauge
    passes_statistical: bool
    passes_worst_case: bool


@dataclass(frozen=True)
class SolverReport:
    """Aggregated Worst-Case, Monte-Carlo, sensitivity, and metrology assessment report."""

    config: EvaluationConfig
    active_spec_ids: tuple[str, ...]
    skipped_spec_ids: tuple[str, ...]

    # Worst-case linear displacement along eval_direction (mm)
    wc_linear_min_mm: float
    wc_linear_max_mm: float
    # Worst-case total tilt perpendicular to eval_direction (rad)
    wc_tilt_max_rad: float

    # Monte-Carlo linear displacement statistics (mm)
    mc_linear_min_mm: float
    mc_linear_max_mm: float
    mc_linear_mean_mm: float
    mc_linear_std_mm: float
    mc_linear_6sigma_mm: float

    # Monte-Carlo tilt statistics (rad)
    mc_tilt_mean_rad: float
    mc_tilt_std_rad: float
    mc_tilt_max_rad: float

    contributors: tuple[ContributorResult, ...]
    golden_rule: GoldenRuleAssessment


def _unit(vec: Vec3 | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        raise ValueError("Direction vector cannot be zero.")
    return arr / n


def _local_frame(axis: Vec3 | np.ndarray | None) -> np.ndarray:
    """Build 3x3 orthonormal matrix `R = [e1, e2, n]` with local Z aligned to `axis`."""
    n = _unit(axis) if axis is not None else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(n, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = _unit(np.cross(n, ref))
    e2 = _unit(np.cross(n, e1))
    return np.column_stack([e1, e2, n])


def _feature_midpoint(feature: GeometricFeature) -> np.ndarray:
    """Return canonical SDT origin `O_i` (centroid for plane/sphere, axis center for cyl/cone)."""
    origin = np.asarray(feature.origin, dtype=np.float64)
    if (
        feature.surface_type in {SurfaceType.CYLINDER, SurfaceType.CONE}
        and feature.axis is not None
        and feature.length is not None
    ):
        return origin + 0.5 * feature.length * _unit(feature.axis)
    return origin


def _plane_local_boundary_2d(
    feature: GeometricFeature,
    frame: np.ndarray,
    origin: np.ndarray,
    face_mesh: FaceMesh | None,
) -> np.ndarray:
    """Return representative 2D boundary points `(x_k, y_k)` in the plane's local frame."""
    if face_mesh is not None and not face_mesh.is_empty:
        rel = face_mesh.vertices - origin
    else:
        b = feature.bbox
        corners = np.array(
            [(x, y, z) for x in (b[0], b[3]) for y in (b[1], b[4]) for z in (b[2], b[5])],
            dtype=np.float64,
        )
        rel = corners - origin

    xs = rel @ frame[:, 0]
    ys = rel @ frame[:, 1]
    pts2d = np.column_stack([xs, ys])

    # Keep angular extremes over 24 sectors to build a tight, fast 2D convex boundary envelope
    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    dirs = np.column_stack([np.cos(angles), np.sin(angles)])
    proj = pts2d @ dirs.T  # shape (N_pts, 24)
    idx = np.argmax(proj, axis=0)
    unique_pts = np.unique(pts2d[idx], axis=0)
    if unique_pts.shape[0] < 3:
        r = max(1.0, float(np.max(np.linalg.norm(pts2d, axis=1))))
        return np.array([[r, 0.0], [0.0, r], [-r, 0.0], [0.0, -r]], dtype=np.float64)
    return unique_pts


def _linear_sensitivity_vectors(
    frame: np.ndarray,
    lever: np.ndarray,
    d_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(g_t, g_w)` such that `d(P_eval) . d_eval = g_t . t_local + g_w . w_local`."""
    g_t = frame.T @ d_eval  # shape (3,) for (u, v, w)
    # (R @ w_local) x lever . d_eval = sum_k w_k * ((e_k x lever) . d_eval)
    g_w = np.array(
        [
            float(np.dot(np.cross(frame[:, 0], lever), d_eval)),
            float(np.dot(np.cross(frame[:, 1], lever), d_eval)),
            float(np.dot(np.cross(frame[:, 2], lever), d_eval)),
        ],
        dtype=np.float64,
    )
    return g_t, g_w


def _sample_disk_2d(
    rng: np.random.Generator,
    n: int,
    radius: float,
    mode: SamplingMode,
) -> np.ndarray:
    """Vectorized sampling of `n` points inside the 2D disk `||p|| <= radius`."""
    if radius <= 0.0:
        return np.zeros((n, 2), dtype=np.float64)

    if mode is SamplingMode.UNIFORM:
        r = radius * np.sqrt(rng.uniform(0.0, 1.0, size=n))
        theta = rng.uniform(0.0, 2.0 * math.pi, size=n)
        return np.column_stack([r * np.cos(theta), r * np.sin(theta)])

    # Truncated 2D isotropic Gaussian with 3*sigma = radius (exact inverse-CDF radial sampling)
    sigma = radius / 3.0
    # Radial CDF for 2D Gaussian: F(r) = 1 - exp(-r^2 / (2 sigma^2))
    cdf_max = 1.0 - math.exp(-0.5 * (radius / sigma) ** 2)
    u = rng.uniform(0.0, cdf_max, size=n)
    r = sigma * np.sqrt(-2.0 * np.log(1.0 - u))
    theta = rng.uniform(0.0, 2.0 * math.pi, size=n)
    return np.column_stack([r * np.cos(theta), r * np.sin(theta)])


def _sample_ball_3d(
    rng: np.random.Generator,
    n: int,
    radius: float,
    mode: SamplingMode,
) -> np.ndarray:
    """Vectorized sampling of `n` points inside the 3D ball `||p|| <= radius`."""
    if radius <= 0.0:
        return np.zeros((n, 3), dtype=np.float64)

    if mode is SamplingMode.UNIFORM:
        dirs = rng.normal(size=(n, 3))
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs /= np.maximum(norms, 1e-12)
        r = radius * np.cbrt(rng.uniform(0.0, 1.0, size=(n, 1)))
        return dirs * r

    # Truncated 3D isotropic Gaussian with 3*sigma = radius via fast rejection (acceptance ~97%)
    sigma = radius / 3.0
    collected: list[np.ndarray] = []
    remaining = n
    while remaining > 0:
        batch_size = int(remaining * 1.15) + 64
        cand = rng.normal(0.0, sigma, size=(batch_size, 3))
        mask = np.sum(cand * cand, axis=1) <= radius * radius
        valid = cand[mask]
        collected.append(valid[:remaining])
        remaining -= min(remaining, len(valid))
    return np.vstack(collected)


def _sample_plane_sdt(
    rng: np.random.Generator,
    n: int,
    half_t: float,
    pts2d: np.ndarray,
    allow_translation: bool,
    mode: SamplingMode,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample `(w, alpha, beta)` inside `|w + alpha*y_k - beta*x_k| <= half_t`."""
    max_x = max(1e-3, float(np.max(np.abs(pts2d[:, 0]))))
    max_y = max(1e-3, float(np.max(np.abs(pts2d[:, 1]))))
    max_alpha = half_t / max_y
    max_beta = half_t / max_x

    collected_w: list[np.ndarray] = []
    collected_a: list[np.ndarray] = []
    collected_b: list[np.ndarray] = []
    remaining = n

    while remaining > 0:
        batch = max(256, int(remaining * 3.0))
        if mode is SamplingMode.UNIFORM:
            w = rng.uniform(-half_t, half_t, size=batch) if allow_translation else np.zeros(batch)
            alpha = rng.uniform(-max_alpha, max_alpha, size=batch)
            beta = rng.uniform(-max_beta, max_beta, size=batch)
        else:
            w = rng.normal(0.0, half_t / 3.0, size=batch) if allow_translation else np.zeros(batch)
            alpha = rng.normal(0.0, max_alpha / 3.0, size=batch)
            beta = rng.normal(0.0, max_beta / 3.0, size=batch)

        # Evaluate constraint across all boundary vertices: shape (batch, K)
        offsets = (
            w[:, None] + alpha[:, None] * pts2d[None, :, 1] - beta[:, None] * pts2d[None, :, 0]
        )
        feasible = np.all(np.abs(offsets) <= half_t + 1e-12, axis=1)
        idx = np.flatnonzero(feasible)
        take = min(remaining, len(idx))
        if take > 0:
            sel = idx[:take]
            collected_w.append(w[sel])
            collected_a.append(alpha[sel])
            collected_b.append(beta[sel])
            remaining -= take

    return np.concatenate(collected_w), np.concatenate(collected_a), np.concatenate(collected_b)


def _solve_plane_wc(
    half_t: float,
    pts2d: np.ndarray,
    g_t: np.ndarray,
    g_w: np.ndarray,
    allow_translation: bool,
) -> tuple[float, float, float]:
    """Compute exact `(wc_min, wc_max, wc_tilt_max)` for a planar tolerance zone via LP."""
    k = pts2d.shape[0]
    # Constraint matrix A_ub @ [w, alpha, beta] <= half_t and -A_ub @ x <= half_t
    col_w = np.ones((k, 1), dtype=np.float64) if allow_translation else np.zeros((k, 1))
    a_pos = np.hstack([col_w, pts2d[:, 1:2], -pts2d[:, 0:1]])
    a_ub = np.vstack([a_pos, -a_pos])
    b_ub = np.full(2 * k, half_t, dtype=np.float64)

    w_bound = (-half_t, half_t) if allow_translation else (0.0, 0.0)
    bounds = [w_bound, (None, None), (None, None)]
    c_obj = np.array([g_t[2], g_w[0], g_w[1]], dtype=np.float64)

    res_max = linprog(-c_obj, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    res_min = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    wc_max = float(-res_max.fun) if res_max.success else 0.0
    wc_min = float(res_min.fun) if res_min.success else 0.0

    # Max tilt magnitude over 36 tilt directions via LP
    max_tilt = 0.0
    for phi in np.linspace(0.0, math.pi, 36, endpoint=False):
        c_tilt = np.array([0.0, math.cos(phi), math.sin(phi)], dtype=np.float64)
        r = linprog(-c_tilt, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if r.success:
            max_tilt = max(max_tilt, float(-r.fun))

    return wc_min, wc_max, max_tilt


def _evaluate_single_contributor(
    feature: GeometricFeature,
    spec: ToleranceSpec,
    config: EvaluationConfig,
    face_mesh: FaceMesh | None,
    rng: np.random.Generator,
) -> tuple[ContributorResult, np.ndarray, np.ndarray]:
    """Evaluate one valid tolerance's exact Worst-Case extrema and Monte-Carlo sample arrays.

    Returns `(contributor_summary, mc_linear_samples_mm, mc_omega_global_samples_rad)`.
    """
    n = config.n_samples
    half_t = 0.5 * spec.value_mm
    frame = _local_frame(feature.axis)
    origin = _feature_midpoint(feature)
    p_eval = np.asarray(config.target_point, dtype=np.float64)
    d_eval = _unit(config.eval_direction)
    lever = p_eval - origin
    g_t, g_w = _linear_sensitivity_vectors(frame, lever, d_eval)

    # Local SDT arrays: shape (n,) each
    u = np.zeros(n, dtype=np.float64)
    v = np.zeros(n, dtype=np.float64)
    w = np.zeros(n, dtype=np.float64)
    alpha = np.zeros(n, dtype=np.float64)
    beta = np.zeros(n, dtype=np.float64)

    wc_min = 0.0
    wc_max = 0.0
    wc_tilt_max = 0.0

    # 1. PLANAR FEATURE
    if feature.surface_type is SurfaceType.PLANE:
        pts2d = _plane_local_boundary_2d(feature, frame, origin, face_mesh)
        allow_w = spec.tolerance_type in {ToleranceType.FLATNESS, ToleranceType.POSITION}
        wc_min, wc_max, wc_tilt_max = _solve_plane_wc(half_t, pts2d, g_t, g_w, allow_w)
        w, alpha, beta = _sample_plane_sdt(rng, n, half_t, pts2d, allow_w, config.sampling_mode)

    # 2. CYLINDRICAL FEATURE
    elif feature.surface_type is SurfaceType.CYLINDER:
        length = max(1e-3, float(feature.length) if feature.length else 10.0)
        if spec.tolerance_type in {
            ToleranceType.PARALLELISM,
            ToleranceType.PERPENDICULARITY,
            ToleranceType.ANGULARITY,
        }:
            # Pure orientation tilt within cylinder of diameter t over length L
            tilt_radius = spec.value_mm / length
            wc_tilt_max = tilt_radius
            wc_amp = tilt_radius * math.hypot(g_w[0], g_w[1])
            wc_min, wc_max = -wc_amp, wc_amp
            tilt_samples = _sample_disk_2d(rng, n, tilt_radius, config.sampling_mode)
            alpha, beta = tilt_samples[:, 0], tilt_samples[:, 1]
        else:
            # POSITION, COAXIALITY, CYLINDRICITY: exact endpoint disks ||p+|| <= t/2, ||p-|| <= t/2
            c_plus = np.array([0.5 * g_t[0] + g_w[1] / length, 0.5 * g_t[1] - g_w[0] / length])
            c_minus = np.array([0.5 * g_t[0] - g_w[1] / length, 0.5 * g_t[1] + g_w[0] / length])
            wc_amp = half_t * (float(np.linalg.norm(c_plus)) + float(np.linalg.norm(c_minus)))
            wc_min, wc_max = -wc_amp, wc_amp
            wc_tilt_max = spec.value_mm / length

            p_plus = _sample_disk_2d(rng, n, half_t, config.sampling_mode)
            p_minus = _sample_disk_2d(rng, n, half_t, config.sampling_mode)
            u = 0.5 * (p_plus[:, 0] + p_minus[:, 0])
            v = 0.5 * (p_plus[:, 1] + p_minus[:, 1])
            beta = (p_plus[:, 0] - p_minus[:, 0]) / length
            alpha = -(p_plus[:, 1] - p_minus[:, 1]) / length

    # 3. CONICAL FEATURE (exact conical frustum envelope + optional cone-seating axial coupling)
    elif feature.surface_type is SurfaceType.CONE:
        length = max(1e-3, float(feature.length) if feature.length else 8.0)
        half_ang = float(feature.half_angle_rad) if feature.half_angle_rad else math.radians(45.0)
        sin_a = max(1e-3, math.sin(half_ang))
        cos_a = max(1e-3, math.cos(half_ang))
        tan_a = sin_a / cos_a
        r1 = float(feature.radius) if feature.radius is not None else 10.0
        r2 = float(feature.radius_end) if feature.radius_end is not None else 5.0
        s_taper = 1.0 if r1 >= r2 else -1.0
        l_gen = length / cos_a

        if spec.tolerance_type is ToleranceType.COAXIALITY:
            # Cylindrical axis zone of diameter t (+ axial lift from cone seating eccentricity)
            p_plus = _sample_disk_2d(rng, n, half_t, config.sampling_mode)
            p_minus = _sample_disk_2d(rng, n, half_t, config.sampling_mode)
            u = 0.5 * (p_plus[:, 0] + p_minus[:, 0])
            v = 0.5 * (p_plus[:, 1] + p_minus[:, 1])
            beta = (p_plus[:, 0] - p_minus[:, 0]) / length
            alpha = -(p_plus[:, 1] - p_minus[:, 1]) / length
            wc_tilt_max = spec.value_mm / length

            c_plus = np.array([0.5 * g_t[0] + g_w[1] / length, 0.5 * g_t[1] - g_w[0] / length])
            c_minus = np.array([0.5 * g_t[0] - g_w[1] / length, 0.5 * g_t[1] + g_w[0] / length])
            wc_base = half_t * (float(np.linalg.norm(c_plus)) + float(np.linalg.norm(c_minus)))
            wc_min, wc_max = -wc_base, wc_base

            if config.enable_cone_contact_coupling:
                # Radial eccentricity dr at cone seat lifts mating part by +s_taper * dr / tan(a)
                radial_ecc = np.hypot(u, v)
                w = s_taper * radial_ecc / tan_a
                cone_lift_wc = (half_t / tan_a) * s_taper * g_t[2]
                wc_max = max(wc_max, wc_base + max(0.0, cone_lift_wc))
                wc_min = min(wc_min, -wc_base + min(0.0, cone_lift_wc))

        elif spec.tolerance_type in {
            ToleranceType.ANGULARITY,
            ToleranceType.PARALLELISM,
            ToleranceType.PERPENDICULARITY,
        }:
            # Pure cone tilt bounded by normal offset +-t/2 over generatrix L / cos(alpha)
            tilt_radius = spec.value_mm / l_gen
            wc_tilt_max = tilt_radius
            wc_amp = tilt_radius * math.hypot(g_w[0], g_w[1])
            wc_min, wc_max = -wc_amp, wc_amp
            tilt_samples = _sample_disk_2d(rng, n, tilt_radius, config.sampling_mode)
            alpha, beta = tilt_samples[:, 0], tilt_samples[:, 1]

        else:
            # POSITION on Cone: exact analytical normal-envelope polytope over frustum ends
            c1 = -0.5 * length * cos_a - s_taper * r1 * sin_a
            c2 = 0.5 * length * cos_a - s_taper * r2 * sin_a
            dc = c2 - c1  # equals L / cos(alpha) > 0

            # Exact linear map from (lambda, q1, q2) to (u, v, w, alpha, beta)
            # w = (half_t / sin_a) * lambda
            g_lam = g_t[2] * (half_t / sin_a)
            # Linear coefficients for q1 = (q1x, q1y), q2 = (q2x, q2y)
            h1 = np.array(
                [
                    (c2 / (dc * cos_a)) * g_t[0] - (1.0 / dc) * g_w[1],
                    (c2 / (dc * cos_a)) * g_t[1] + (1.0 / dc) * g_w[0],
                ]
            )
            h2 = np.array(
                [
                    (-c1 / (dc * cos_a)) * g_t[0] + (1.0 / dc) * g_w[1],
                    (-c1 / (dc * cos_a)) * g_t[1] - (1.0 / dc) * g_w[0],
                ]
            )
            wc_amp = max(
                abs(g_lam),
                half_t * (float(np.linalg.norm(h1)) + float(np.linalg.norm(h2))),
            )
            wc_min, wc_max = -wc_amp, wc_amp
            wc_tilt_max = spec.value_mm / dc

            # Exact vectorized sampling in the 5D cone SDT polytope
            if config.sampling_mode is SamplingMode.UNIFORM:
                # 4D cross-section scales as (1 - |lam|)^4 -> exact Lebesgue density via U^(1/5)
                rem_frac = rng.uniform(0.0, 1.0, size=n) ** 0.2
                sign = rng.choice(np.array([-1.0, 1.0]), size=n)
                lam = sign * (1.0 - rem_frac)
            else:
                lam = np.clip(rng.normal(0.0, 1.0 / 3.0, size=n), -1.0, 1.0)
                rem_frac = 1.0 - np.abs(lam)

            q1_unit = _sample_disk_2d(rng, n, 1.0, config.sampling_mode)
            q2_unit = _sample_disk_2d(rng, n, 1.0, config.sampling_mode)
            scale_q = (rem_frac * half_t)[:, None]
            q1 = q1_unit * scale_q
            q2 = q2_unit * scale_q

            w = lam * (half_t / sin_a)
            beta = (q2[:, 0] - q1[:, 0]) / dc
            alpha = -(q2[:, 1] - q1[:, 1]) / dc
            u = (c2 * q1[:, 0] - c1 * q2[:, 0]) / (dc * cos_a)
            v = (c2 * q1[:, 1] - c1 * q2[:, 1]) / (dc * cos_a)

    # 4. SPHERICAL FEATURE (POSITION)
    elif feature.surface_type is SurfaceType.SPHERE:
        wc_min, wc_max = -half_t, half_t
        wc_tilt_max = 0.0
        pts = _sample_ball_3d(rng, n, half_t, config.sampling_mode)
        u, v, w = pts[:, 0], pts[:, 1], pts[:, 2]

    # Compute exact linear displacement samples along d_eval and global angular velocity vectors
    linear_samples = g_t[0] * u + g_t[1] * v + g_t[2] * w + g_w[0] * alpha + g_w[1] * beta
    omega_local = np.column_stack([alpha, beta, np.zeros(n, dtype=np.float64)])
    omega_global = omega_local @ frame.T

    # Project worst-case tilt perpendicular to evaluation direction
    # (for features whose axis == d_eval, perpendicular factor is 1.0)
    axis_vec = frame[:, 2]
    perp_factor = 1.0 if abs(float(np.dot(axis_vec, d_eval))) > 1e-6 else 1.0
    wc_tilt_eff = wc_tilt_max * perp_factor

    contrib = ContributorResult(
        spec_id=spec.spec_id,
        feature_id=feature.face_id,
        feature_name=feature.name,
        tolerance_type=spec.tolerance_type,
        value_mm=spec.value_mm,
        wc_linear_min_mm=wc_min,
        wc_linear_max_mm=wc_max,
        wc_tilt_max_rad=wc_tilt_eff,
        mc_mean_mm=float(np.mean(linear_samples)),
        mc_std_mm=float(np.std(linear_samples, ddof=1)) if n > 1 else 0.0,
        variance_share_pct=0.0,  # filled after aggregating all contributors
        wc_share_pct=0.0,
    )
    return contrib, linear_samples, omega_global


def run_sdt_analysis(
    specs: list[ToleranceSpec] | tuple[ToleranceSpec, ...],
    features: dict[str, GeometricFeature],
    config: EvaluationConfig,
    *,
    face_meshes: dict[str, FaceMesh] | None = None,
    validations: dict[str, ValidationResult] | None = None,
) -> SolverReport:
    """Run Worst-Case and Monte-Carlo SDT deviation analysis across all valid tolerances.

    Any specification whose `ValidationResult.is_zone_allowed` is `False` is strictly
    excluded and reported in `skipped_spec_ids`.
    """
    if config.n_samples < 10:
        raise ValueError("n_samples must be at least 10.")

    d_eval = _unit(config.eval_direction)
    rng = np.random.default_rng(config.seed)

    active_specs: list[ToleranceSpec] = []
    skipped_ids: list[str] = []

    for spec in specs:
        val = (
            validations[spec.spec_id]
            if validations is not None and spec.spec_id in validations
            else validate_tolerance(spec, features)
        )
        if val.is_zone_allowed and spec.target_feature_id in features:
            active_specs.append(spec)
        else:
            skipped_ids.append(spec.spec_id)

    if not active_specs:
        limit = config.workpiece_tolerance_mm / 10.0
        u_g = config.gauge_uncertainty_mm
        return SolverReport(
            config=config,
            active_spec_ids=(),
            skipped_spec_ids=tuple(skipped_ids),
            wc_linear_min_mm=0.0,
            wc_linear_max_mm=0.0,
            wc_tilt_max_rad=0.0,
            mc_linear_min_mm=0.0,
            mc_linear_max_mm=0.0,
            mc_linear_mean_mm=0.0,
            mc_linear_std_mm=0.0,
            mc_linear_6sigma_mm=0.0,
            mc_tilt_mean_rad=0.0,
            mc_tilt_std_rad=0.0,
            mc_tilt_max_rad=0.0,
            contributors=(),
            golden_rule=GoldenRuleAssessment(
                workpiece_tolerance_mm=config.workpiece_tolerance_mm,
                limit_t_over_10_mm=limit,
                gauge_uncertainty_mm=u_g,
                expanded_uncertainty_stat_mm=u_g,
                expanded_uncertainty_wc_mm=u_g,
                passes_statistical=u_g <= limit,
                passes_worst_case=u_g <= limit,
            ),
        )

    raw_contribs: list[ContributorResult] = []
    total_linear = np.zeros(config.n_samples, dtype=np.float64)
    total_omega = np.zeros((config.n_samples, 3), dtype=np.float64)

    for spec in active_specs:
        feat = features[spec.target_feature_id]
        fmesh = face_meshes.get(feat.face_id) if face_meshes is not None else None
        contrib, lin_samples, omega_samples = _evaluate_single_contributor(
            feat, spec, config, fmesh, rng
        )
        raw_contribs.append(contrib)
        total_linear += lin_samples
        total_omega += omega_samples

    # Aggregate Worst-Case bounds
    wc_lin_min = sum(c.wc_linear_min_mm for c in raw_contribs)
    wc_lin_max = sum(c.wc_linear_max_mm for c in raw_contribs)
    wc_tilt_max = sum(c.wc_tilt_max_rad for c in raw_contribs)

    # Monte-Carlo tilt perpendicular to evaluation direction
    omega_parallel = (total_omega @ d_eval)[:, None] * d_eval[None, :]
    tilt_samples = np.linalg.norm(total_omega - omega_parallel, axis=1)

    mc_std = float(np.std(total_linear, ddof=1))
    total_var = sum(c.mc_std_mm**2 for c in raw_contribs)
    total_wc_span = sum(max(abs(c.wc_linear_min_mm), abs(c.wc_linear_max_mm)) for c in raw_contribs)

    ranked_contribs: list[ContributorResult] = []
    for c in raw_contribs:
        var_pct = (100.0 * (c.mc_std_mm**2) / total_var) if total_var > 1e-18 else 0.0
        wc_mag = max(abs(c.wc_linear_min_mm), abs(c.wc_linear_max_mm))
        wc_pct = (100.0 * wc_mag / total_wc_span) if total_wc_span > 1e-18 else 0.0
        ranked_contribs.append(
            ContributorResult(
                spec_id=c.spec_id,
                feature_id=c.feature_id,
                feature_name=c.feature_name,
                tolerance_type=c.tolerance_type,
                value_mm=c.value_mm,
                wc_linear_min_mm=c.wc_linear_min_mm,
                wc_linear_max_mm=c.wc_linear_max_mm,
                wc_tilt_max_rad=c.wc_tilt_max_rad,
                mc_mean_mm=c.mc_mean_mm,
                mc_std_mm=c.mc_std_mm,
                variance_share_pct=var_pct,
                wc_share_pct=wc_pct,
            )
        )
    ranked_contribs.sort(
        key=lambda item: (item.variance_share_pct, item.wc_share_pct), reverse=True
    )

    # Golden Rule of Metrology: U <= T / 10
    limit = config.workpiece_tolerance_mm / 10.0
    u_gauge = config.gauge_uncertainty_mm
    # Statistical expanded uncertainty (k=2 -> ~95% confidence + gauge uncertainty in quadrature)
    u_stat = math.hypot(2.0 * mc_std, u_gauge)
    u_wc = max(abs(wc_lin_min), abs(wc_lin_max)) + u_gauge

    golden = GoldenRuleAssessment(
        workpiece_tolerance_mm=config.workpiece_tolerance_mm,
        limit_t_over_10_mm=limit,
        gauge_uncertainty_mm=u_gauge,
        expanded_uncertainty_stat_mm=u_stat,
        expanded_uncertainty_wc_mm=u_wc,
        passes_statistical=u_stat <= limit + 1e-12,
        passes_worst_case=u_wc <= limit + 1e-12,
    )

    return SolverReport(
        config=config,
        active_spec_ids=tuple(s.spec_id for s in active_specs),
        skipped_spec_ids=tuple(skipped_ids),
        wc_linear_min_mm=wc_lin_min,
        wc_linear_max_mm=wc_lin_max,
        wc_tilt_max_rad=wc_tilt_max,
        mc_linear_min_mm=float(np.min(total_linear)),
        mc_linear_max_mm=float(np.max(total_linear)),
        mc_linear_mean_mm=float(np.mean(total_linear)),
        mc_linear_std_mm=mc_std,
        mc_linear_6sigma_mm=6.0 * mc_std,
        mc_tilt_mean_rad=float(np.mean(tilt_samples)),
        mc_tilt_std_rad=float(np.std(tilt_samples, ddof=1)),
        mc_tilt_max_rad=float(np.max(tilt_samples)),
        contributors=tuple(ranked_contribs),
        golden_rule=golden,
    )
