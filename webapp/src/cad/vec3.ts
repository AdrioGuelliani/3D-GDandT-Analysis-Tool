import type { Vec3 } from './types';

export function vAdd(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function vSub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vScale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function vDot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vCross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function vNorm(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function vUnit(a: Vec3): Vec3 {
  const n = Math.hypot(a[0], a[1], a[2]);
  return n < 1e-12 ? [0, 0, 1] : [a[0] / n, a[1] / n, a[2] / n];
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function orthoBasis(axis: Vec3): [Vec3, Vec3, Vec3] {
  const n = vUnit(axis);
  const ref: Vec3 = Math.abs(n[0]) > 0.9 ? [0, 1, 0] : [1, 0, 0];
  const e1 = vUnit(vCross(n, ref));
  const e2 = vUnit(vCross(n, e1));
  return [e1, e2, n];
}

/** Rotate vector `v` around unit axis `k` by angle `theta` (Rodrigues formula). */
export function rotateAroundAxis(v: Vec3, k: Vec3, theta: number): Vec3 {
  if (Math.abs(theta) < 1e-12) return [v[0], v[1], v[2]];
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const kxv = vCross(k, v);
  const kdv = vDot(k, v);
  return [
    v[0] * c + kxv[0] * s + k[0] * kdv * (1 - c),
    v[1] * c + kxv[1] * s + k[1] * kdv * (1 - c),
    v[2] * c + kxv[2] * s + k[2] * kdv * (1 - c),
  ];
}

/** Apply the exact shortest-arc 3D rotation mapping `fromUnit` onto `toUnit` to vector `w`. */
export function rotateVectorBetween(w: Vec3, fromUnit: Vec3, toUnit: Vec3): Vec3 {
  const a = vUnit(fromUnit);
  const b = vUnit(toUnit);
  const c = clamp(vDot(a, b), -1, 1);
  if (c > 1 - 1e-10) return [w[0], w[1], w[2]];
  const cross = vCross(a, b);
  const s = vNorm(cross);
  if (s < 1e-10) {
    const [e1] = orthoBasis(a);
    return rotateAroundAxis(w, e1, Math.PI);
  }
  const k: Vec3 = [cross[0] / s, cross[1] / s, cross[2] / s];
  const angle = Math.atan2(s, c);
  return rotateAroundAxis(w, k, angle);
}

/** Rotate 3D point `pt` around `pivot` by local small angles `(tx, ty)` about `(e1, e2)`. */
export function rotatePointInBasis(
  pt: Vec3,
  pivot: Vec3,
  e1: Vec3,
  e2: Vec3,
  tx: number,
  ty: number,
): Vec3 {
  if (Math.abs(tx) < 1e-10 && Math.abs(ty) < 1e-10) return pt;
  let rel = vSub(pt, pivot);
  if (Math.abs(tx) >= 1e-10) rel = rotateAroundAxis(rel, e2, tx);
  if (Math.abs(ty) >= 1e-10) rel = rotateAroundAxis(rel, e1, -ty);
  return vAdd(pivot, rel);
}

/**
 * Exact 3x3 real symmetric eigensolver via Jacobi rotations.
 * Returns eigenpairs sorted ascending by eigenvalue: [smallest, middle, largest].
 */
export function eigenSym3x3(
  m00: number,
  m01: number,
  m02: number,
  m11: number,
  m12: number,
  m22: number,
): Array<{ value: number; vector: Vec3 }> {
  const a = [
    [m00, m01, m02],
    [m01, m11, m12],
    [m02, m12, m22],
  ];
  const v = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let iter = 0; iter < 30; iter++) {
    // Pick largest off-diagonal element
    let p = 0;
    let q = 1;
    let maxOff = Math.abs(a[0][1]);
    if (Math.abs(a[0][2]) > maxOff) {
      p = 0;
      q = 2;
      maxOff = Math.abs(a[0][2]);
    }
    if (Math.abs(a[1][2]) > maxOff) {
      p = 1;
      q = 2;
      maxOff = Math.abs(a[1][2]);
    }
    if (maxOff < 1e-12) break;

    const app = a[p][p];
    const aqq = a[q][q];
    const apq = a[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t =
      tau >= 0
        ? 1 / (tau + Math.sqrt(1 + tau * tau))
        : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = 0;
    a[q][p] = 0;

    for (let r = 0; r < 3; r++) {
      if (r !== p && r !== q) {
        const arp = a[r][p];
        const arq = a[r][q];
        a[r][p] = a[p][r] = c * arp - s * arq;
        a[r][q] = a[q][r] = s * arp + c * arq;
      }
      const vrp = v[r][p];
      const vrq = v[r][q];
      v[r][p] = c * vrp - s * vrq;
      v[r][q] = s * vrp + c * vrq;
    }
  }
  const pairs: Array<{ value: number; vector: Vec3 }> = [0, 1, 2].map((i) => ({
    value: a[i][i],
    vector: vUnit([v[0][i], v[1][i], v[2][i]]),
  }));
  pairs.sort((x, y) => x.value - y.value);
  return pairs;
}

/** Solve a small N x N linear system A*x = b via partial-pivoting Gaussian elimination. */
export function solveLinearSystem(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const av = Math.abs(M[r][col]);
      if (av > maxVal) {
        maxVal = av;
        pivot = r;
      }
    }
    if (maxVal < 1e-11) return null;
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}

/** Canonicalize an axis direction so its first significant component is positive. */
export function canonicalAxis(a: Vec3): Vec3 {
  const u = vUnit(a);
  if (Math.abs(u[2]) > 0.5) return u[2] < 0 ? [-u[0], -u[1], -u[2]] : u;
  if (Math.abs(u[1]) > 0.5) return u[1] < 0 ? [-u[0], -u[1], -u[2]] : u;
  return u[0] < 0 ? [-u[0], -u[1], -u[2]] : u;
}
