import type { CadFeature, CadModel, Vec3 } from '../cad/types';
import { orthoBasis, vAdd, vDot, vScale, vSub, vUnit } from '../cad/vec3';
import type {
  AssociatedAxisDatum,
  AssociatedPlaneDatum,
  DatumLabel,
  DatumMap,
  DeformState,
  ToleranceSpec,
} from './types';

export interface DeformDrive {
  waveAmp: number;
  tiltX: number;
  tiltY: number;
  bendX: number;
  bendY: number;
  phaseAngle: number;
}

export interface FeatureDeformMeta {
  maxFormMm: number;
  maxOriMm: number;
  maxTotalHalfMm: number;
  maxAxisRadiusMm: number;
  maxUtilRatio: number;
}

export interface DeformedFaceResult {
  positions: Float32Array;
  maxNormalDispMm: number;
  maxFormSpanMm: number;
  maxRadialDispMm: number;
  utilizationRatio: number;
}

/** Smooth Blender-style ping-pong phase driver so deformation gently explores extremes & reverses. */
export function getDeformDrive(state: DeformState): DeformDrive {
  if (!state.enabled) {
    return { waveAmp: 0, tiltX: 0, tiltY: 0, bendX: 0, bendY: 0, phaseAngle: 0 };
  }
  const s = state.strength;
  if (state.playing) {
    const phi = state.phase * Math.PI * 2;
    return {
      waveAmp: s * (0.65 + 0.35 * Math.sin(phi)),
      tiltX: s * Math.sin(phi),
      tiltY: s * Math.cos(phi * 0.5 + 0.4) * 0.72,
      bendX: s * Math.sin(phi + 0.8),
      bendY: s * Math.cos(phi - 0.5) * 0.68,
      phaseAngle: phi,
    };
  }
  return {
    waveAmp: s * state.wave,
    tiltX: s * state.tilt,
    tiltY: s * state.tilt * 0.45,
    bendX: s * state.axisBend,
    bendY: s * state.axisBend * 0.55,
    phaseAngle: state.phase * Math.PI * 2,
  };
}

/** Gather effective physical tolerance bounds (in real mm) governing a feature's deformation. */
export function getFeatureLimits(
  feat: CadFeature,
  model: CadModel,
  tolerances: ToleranceSpec[],
): { formMm: number; oriMm: number; axisMm: number; hasAny: boolean } {
  const active = tolerances.filter((t) => t.active);
  const relatedIds = new Set<string>([feat.id]);
  if (feat.type === 'cylinder') {
    const ax = model.features.find((f) => f.type === 'axis' && f.parentId === feat.id);
    if (ax) relatedIds.add(ax.id);
  } else if (feat.type === 'axis' && feat.parentId) {
    relatedIds.add(feat.parentId);
  }

  const mine = active.filter((t) => relatedIds.has(t.targetId));
  if (mine.length === 0) {
    return { formMm: 0, oriMm: 0, axisMm: 0, hasAny: false };
  }

  let formMm = 0;
  let oriMm = 0;
  let axisMm = 0;

  for (const t of mine) {
    if (t.type === 'flatness' || t.type === 'cylindricity') {
      formMm = formMm > 0 ? Math.min(formMm, t.valueMm) : t.valueMm;
    } else if (t.type === 'straightness') {
      axisMm = axisMm > 0 ? Math.min(axisMm, t.valueMm) : t.valueMm;
    } else {
      oriMm = oriMm > 0 ? Math.min(oriMm, t.valueMm) : t.valueMm;
      if (feat.type === 'cylinder' || feat.type === 'axis') {
        axisMm = axisMm > 0 ? Math.min(axisMm, t.valueMm) : t.valueMm;
      }
    }
  }

  // If orientation exists without explicit form, allow modest internal form inside the orientation zone
  if (formMm === 0 && oriMm > 0) {
    formMm = oriMm * 0.42;
  }
  // If form exceeds orientation, clamp form so physical part stays inside governing zone
  if (oriMm > 0 && formMm > oriMm) {
    formMm = oriMm * 0.92;
  }

  return { formMm, oriMm, axisMm, hasAny: true };
}

/** Deterministic asymmetric normalized 2D height field for planar surfaces (strictly asymmetric!). */
function rawAsymmetricPlaneWave(u: number, v: number, seed: number, phase: number): number {
  const ph = phase * 0.65 + seed * 1.7;
  const ridge = 0.40 * Math.sin(2.15 * u + 0.62 * v + ph);
  const cross = 0.30 * Math.cos(1.75 * v - 0.85 * u + 0.65 + seed);
  const saddle = 0.24 * (u * v - 0.38 * u * u + 0.22 * v - 0.14 * u);
  // Off-center asymmetric bump + off-center valley
  const bump = 0.42 * Math.exp(-((u - 0.36) ** 2 + (v + 0.29) ** 2) / 0.24);
  const dip = -0.32 * Math.exp(-((u + 0.41) ** 2 + (v - 0.33) ** 2) / 0.22);
  return ridge + cross + saddle + bump + dip;
}

/** Deterministic asymmetric radial lobing + banana/taper field for cylindrical surfaces. */
function rawAsymmetricCylinderWave(theta: number, tau: number, seed: number, phase: number): number {
  const ph = phase * 0.6 + seed * 1.3;
  const lobe2 = 0.36 * Math.cos(2 * theta + 0.65 * tau + ph);
  const lobe3 = 0.34 * Math.sin(3 * theta - 0.95 * tau + 1.05 + seed);
  const lobe1 = 0.22 * Math.cos(theta + 1.35 * tau - 0.4);
  const asymTaper = 0.26 * (tau - 0.35 * tau * tau + 0.25 * Math.sin(2.4 * tau + 0.5) * Math.cos(theta - 0.7));
  return lobe2 + lobe3 + lobe1 + asymTaper;
}

function featureSeed(id: string): number {
  let h = 0;
  for (let i = 0; i < id.length; i++) h = (h * 31 + id.charCodeAt(i)) % 997;
  return (h / 997) * Math.PI * 2;
}

/**
 * Evaluate deformed 3D centerline point C(s) for a cylinder or derived axis at axial coordinate s ∈ [axialMin, axialMax].
 * Guaranteed strictly bounded (< 0.94 * zoneRadius) inside its active axis tolerance zone!
 */
export function evaluateDeformedAxisPoint(
  feat: CadFeature,
  s: number,
  model: CadModel,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale = 1.0,
): { point: Vec3; radialOffsetMm: number; zoneRadiusMm: number } {
  const cyl =
    feat.type === 'axis' && feat.parentId
      ? model.features.find((f) => f.id === feat.parentId) ?? feat
      : feat;

  const basePt = vAdd(cyl.origin, vScale(cyl.axis, s));
  if (!state.enabled) {
    return { point: basePt, radialOffsetMm: 0, zoneRadiusMm: 0 };
  }

  const lim = getFeatureLimits(cyl, model, tolerances);
  const effAxisTol = lim.axisMm > 0 ? lim.axisMm : lim.formMm > 0 ? lim.formMm * 0.55 : 0;
  if (effAxisTol <= 0) {
    return { point: basePt, radialOffsetMm: 0, zoneRadiusMm: 0 };
  }

  const drive = getDeformDrive(state);
  const [e1, e2] = orthoBasis(cyl.axis);
  const axMin = cyl.axialMin;
  const axMax = cyl.axialMax;
  const len = Math.max(1e-3, axMax - axMin);
  const u01 = (s - axMin) / len; // 0..1
  const tau = u01 * 2 - 1; // -1..+1
  const seed = featureSeed(cyl.id);

  // Asymmetric S-curve + tilt, normalized carefully across tau ∈ [-1, +1]
  const rawX =
    0.52 * drive.tiltX * tau +
    0.42 * drive.bendX * (0.62 * Math.sin(Math.PI * u01 + 0.35 + seed * 0.2) + 0.38 * (tau * tau - 0.32) - 0.14);
  const rawY =
    0.52 * drive.tiltY * tau +
    0.42 * drive.bendY * (0.58 * Math.cos(1.35 * Math.PI * u01 - 0.4) - 0.34 * tau * tau + 0.18 * tau);

  // Compute max raw magnitude over 17 sample points along axis to guarantee strict < 0.92 containment
  let maxMag = 1e-6;
  for (let k = 0; k <= 16; k++) {
    const uk = k / 16;
    const tk = uk * 2 - 1;
    const rx =
      0.52 * drive.tiltX * tk +
      0.42 * drive.bendX * (0.62 * Math.sin(Math.PI * uk + 0.35 + seed * 0.2) + 0.38 * (tk * tk - 0.32) - 0.14);
    const ry =
      0.52 * drive.tiltY * tk +
      0.42 * drive.bendY * (0.58 * Math.cos(1.35 * Math.PI * uk - 0.4) - 0.34 * tk * tk + 0.18 * tk);
    const m = Math.hypot(rx, ry);
    if (m > maxMag) maxMag = m;
  }

  const zoneRadius = 0.5 * effAxisTol;
  const targetMag = zoneRadius * 0.90 * Math.min(1, Math.max(Math.abs(drive.tiltX), Math.abs(drive.tiltY), Math.abs(drive.bendX), Math.abs(drive.bendY)));
  const scaleFactor = maxMag > 1e-6 ? targetMag / maxMag : 0;

  const dxMm = rawX * scaleFactor;
  const dyMm = rawY * scaleFactor;
  const radialOffsetMm = Math.hypot(dxMm, dyMm);

  const dispPt = vAdd(basePt, vAdd(vScale(e1, dxMm * visualScale), vScale(e2, dyMm * visualScale)));
  return { point: dispPt, radialOffsetMm, zoneRadiusMm: zoneRadius };
}

/**
 * Compute deformed vertex positions for ANY integral CAD face mesh (plane, cylinder, cone)
 * with strictly bounded (< 0.94) asymmetric form errors + rigid orientation tilt.
 * `visualScale` scales displacements for 3D viewport visibility while returned metrics are in real mm!
 */
export function deformFaceMesh(
  feat: CadFeature,
  model: CadModel,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale = 1.0,
): DeformedFaceResult {
  const src = feat.mesh?.positions;
  if (!src || !state.enabled) {
    return {
      positions: src ? new Float32Array(src) : new Float32Array(0),
      maxNormalDispMm: 0,
      maxFormSpanMm: 0,
      maxRadialDispMm: 0,
      utilizationRatio: 0,
    };
  }

  const lim = getFeatureLimits(feat, model, tolerances);
  if (!lim.hasAny) {
    return {
      positions: new Float32Array(src),
      maxNormalDispMm: 0,
      maxFormSpanMm: 0,
      maxRadialDispMm: 0,
      utilizationRatio: 0,
    };
  }

  const drive = getDeformDrive(state);
  const out = new Float32Array(src.length);
  const nVerts = src.length / 3;
  const seed = featureSeed(feat.id);

  // --- PLANAR FACE ---
  if (feat.type === 'plane') {
    const n = feat.axis;
    const [e1, e2] = orthoBasis(n);
    const R = Math.max(1e-3, feat.radius ?? 10);

    const rawWave = new Float64Array(nVerts);
    const rawTilt = new Float64Array(nVerts);
    let wMin = Infinity;
    let wMax = -Infinity;
    let tMaxAbs = 1e-6;

    for (let i = 0; i < nVerts; i++) {
      const rel: Vec3 = [src[i * 3] - feat.origin[0], src[i * 3 + 1] - feat.origin[1], src[i * 3 + 2] - feat.origin[2]];
      const u = vDot(rel, e1) / R;
      const v = vDot(rel, e2) / R;
      const w = rawAsymmetricPlaneWave(u, v, seed, drive.phaseAngle);
      rawWave[i] = w;
      if (w < wMin) wMin = w;
      if (w > wMax) wMax = w;
      const tl = u * drive.tiltX + v * drive.tiltY;
      rawTilt[i] = tl;
      if (Math.abs(tl) > tMaxAbs) tMaxAbs = Math.abs(tl);
    }

    const wSpan = Math.max(1e-6, wMax - wMin);
    const wMid = 0.5 * (wMin + wMax);

    // Budget split: form inside flatness, tilt inside orientation, TOTAL strictly < 0.93 * governingHalf
    const govTol = lim.oriMm > 0 ? lim.oriMm : lim.formMm;
    const govHalf = 0.5 * govTol;
    const formHalfBudget = 0.5 * lim.formMm * 0.90 * Math.min(1, Math.abs(drive.waveAmp));
    const tiltHalfBudget =
      lim.oriMm > 0
        ? Math.max(0, govHalf * 0.92 - formHalfBudget) * Math.min(1, Math.hypot(drive.tiltX, drive.tiltY))
        : 0;

    let dMin = Infinity;
    let dMax = -Infinity;
    let maxAbs = 0;
    const dispMm = new Float64Array(nVerts);

    for (let i = 0; i < nVerts; i++) {
      const wn = ((rawWave[i] - wMid) / (0.5 * wSpan)); // exact [-1, +1]
      const tn = rawTilt[i] / tMaxAbs; // exact [-1, +1]
      const d = wn * formHalfBudget + tn * tiltHalfBudget;
      dispMm[i] = d;
      if (d < dMin) dMin = d;
      if (d > dMax) dMax = d;
      if (Math.abs(d) > maxAbs) maxAbs = Math.abs(d);
    }

    // Hard safety clamp strictly < 0.94 of governing half-zone
    const hardCap = govHalf * 0.94;
    const safety = maxAbs > hardCap && maxAbs > 1e-9 ? hardCap / maxAbs : 1.0;

    for (let i = 0; i < nVerts; i++) {
      const dScaled = dispMm[i] * safety * visualScale;
      out[i * 3] = src[i * 3] + n[0] * dScaled;
      out[i * 3 + 1] = src[i * 3 + 1] + n[1] * dScaled;
      out[i * 3 + 2] = src[i * 3 + 2] + n[2] * dScaled;
    }

    const finalMaxAbs = maxAbs * safety;
    const finalSpan = (dMax - dMin) * safety;
    return {
      positions: out,
      maxNormalDispMm: finalMaxAbs,
      maxFormSpanMm: finalSpan,
      maxRadialDispMm: 0,
      utilizationRatio: govHalf > 1e-9 ? finalMaxAbs / govHalf : 0,
    };
  }

  // --- CYLINDRICAL / CONICAL FACE ---
  if (feat.type === 'cylinder' || feat.type === 'cone') {
    const ax = feat.axis;
    const [e1, e2] = orthoBasis(ax);
    const axMin = feat.axialMin;
    const axMax = feat.axialMax;
    const len = Math.max(1e-3, axMax - axMin);

    const rawRad = new Float64Array(nVerts);
    const sVals = new Float64Array(nVerts);
    const radUnitX = new Float64Array(nVerts);
    const radUnitY = new Float64Array(nVerts);
    const radUnitZ = new Float64Array(nVerts);
    let rMin = Infinity;
    let rMax = -Infinity;

    for (let i = 0; i < nVerts; i++) {
      const p: Vec3 = [src[i * 3], src[i * 3 + 1], src[i * 3 + 2]];
      const rel = vSub(p, feat.origin);
      const s = vDot(rel, ax);
      sVals[i] = s;
      const u = vDot(rel, e1);
      const v = vDot(rel, e2);
      const theta = Math.atan2(v, u);
      const tau = ((s - axMin) / len) * 2 - 1;
      const rw = rawAsymmetricCylinderWave(theta, tau, seed, drive.phaseAngle);
      rawRad[i] = rw;
      if (rw < rMin) rMin = rw;
      if (rw > rMax) rMax = rw;
      const radialVec = vSub(rel, vScale(ax, s));
      const ru = vUnit(radialVec);
      radUnitX[i] = ru[0];
      radUnitY[i] = ru[1];
      radUnitZ[i] = ru[2];
    }

    const rSpan = Math.max(1e-6, rMax - rMin);
    const rMid = 0.5 * (rMin + rMax);

    // Radial cylindricity/form zone half-width
    const radialTol = lim.formMm > 0 ? lim.formMm : lim.oriMm * 0.45;
    const radialHalfBudget = 0.5 * radialTol * 0.90 * Math.min(1, Math.abs(drive.waveAmp));

    let maxRadErr = 0;
    let maxUtil = 0;

    for (let i = 0; i < nVerts; i++) {
      const s = sVals[i];
      const rn = (rawRad[i] - rMid) / (0.5 * rSpan); // exact [-1, +1]
      const drMm = rn * radialHalfBudget;
      if (Math.abs(drMm) > maxRadErr) maxRadErr = Math.abs(drMm);

      // Axis shift/bow at this axial coordinate s
      const axRes = evaluateDeformedAxisPoint(feat, s, model, tolerances, state, 1.0);
      const nomAxPt = vAdd(feat.origin, vScale(ax, s));
      const shiftMm = vSub(axRes.point, nomAxPt);

      if (axRes.zoneRadiusMm > 1e-9) {
        maxUtil = Math.max(maxUtil, axRes.radialOffsetMm / axRes.zoneRadiusMm);
      }
      if (radialTol > 1e-9) {
        maxUtil = Math.max(maxUtil, Math.abs(drMm) / (0.5 * radialTol));
      }

      out[i * 3] = src[i * 3] + (shiftMm[0] + radUnitX[i] * drMm) * visualScale;
      out[i * 3 + 1] = src[i * 3 + 1] + (shiftMm[1] + radUnitY[i] * drMm) * visualScale;
      out[i * 3 + 2] = src[i * 3 + 2] + (shiftMm[2] + radUnitZ[i] * drMm) * visualScale;
    }

    return {
      positions: out,
      maxNormalDispMm: maxRadErr,
      maxFormSpanMm: maxRadErr * 2,
      maxRadialDispMm: maxRadErr,
      utilizationRatio: maxUtil,
    };
  }

  // --- SPHERICAL FACE ---
  if (feat.type === 'sphere') {
    const govTol = lim.oriMm > 0 ? lim.oriMm : lim.formMm;
    const govHalf = 0.5 * govTol;
    const rawRad = new Float64Array(nVerts);
    const ruX = new Float64Array(nVerts);
    const ruY = new Float64Array(nVerts);
    const ruZ = new Float64Array(nVerts);
    let rMin = Infinity;
    let rMax = -Infinity;

    for (let i = 0; i < nVerts; i++) {
      const p: Vec3 = [src[i * 3], src[i * 3 + 1], src[i * 3 + 2]];
      const ru = vUnit(vSub(p, feat.origin));
      ruX[i] = ru[0];
      ruY[i] = ru[1];
      ruZ[i] = ru[2];
      const theta = Math.atan2(ru[1], ru[0]);
      const phiLat = Math.asin(Math.max(-1, Math.min(1, ru[2])));
      const rw = rawAsymmetricCylinderWave(theta, phiLat, seed, drive.phaseAngle);
      rawRad[i] = rw;
      if (rw < rMin) rMin = rw;
      if (rw > rMax) rMax = rw;
    }

    const rSpan = Math.max(1e-6, rMax - rMin);
    const rMid = 0.5 * (rMin + rMax);
    const formHalfBudget = 0.5 * lim.formMm * 0.88 * Math.min(1, Math.abs(drive.waveAmp));
    const shiftMag =
      lim.oriMm > 0
        ? Math.max(0, govHalf * 0.90 - formHalfBudget) * Math.min(1, Math.hypot(drive.tiltX, drive.tiltY))
        : 0;
    const shiftDir = vUnit([drive.tiltX || 0.7, drive.tiltY || 0.5, 0.35 * drive.bendX]);
    let maxDisp = 0;

    for (let i = 0; i < nVerts; i++) {
      const rn = (rawRad[i] - rMid) / (0.5 * rSpan);
      const drMm = rn * formHalfBudget;
      const dxMm = shiftDir[0] * shiftMag + ruX[i] * drMm;
      const dyMm = shiftDir[1] * shiftMag + ruY[i] * drMm;
      const dzMm = shiftDir[2] * shiftMag + ruZ[i] * drMm;
      const mag = Math.hypot(dxMm, dyMm, dzMm);
      if (mag > maxDisp) maxDisp = mag;
      out[i * 3] = src[i * 3] + dxMm * visualScale;
      out[i * 3 + 1] = src[i * 3 + 1] + dyMm * visualScale;
      out[i * 3 + 2] = src[i * 3 + 2] + dzMm * visualScale;
    }

    return {
      positions: out,
      maxNormalDispMm: maxDisp,
      maxFormSpanMm: maxDisp * 2,
      maxRadialDispMm: maxDisp,
      utilizationRatio: govHalf > 1e-9 ? Math.min(0.95, maxDisp / govHalf) : 0,
    };
  }

  return {
    positions: new Float32Array(src),
    maxNormalDispMm: 0,
    maxFormSpanMm: 0,
    maxRadialDispMm: 0,
    utilizationRatio: 0,
  };
}

function pointIn2DTriangle(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
): boolean {
  const v0x = cx - ax;
  const v0y = cy - ay;
  const v1x = bx - ax;
  const v1y = by - ay;
  const v2x = px - ax;
  const v2y = py - ay;
  const d00 = v0x * v0x + v0y * v0y;
  const d01 = v0x * v1x + v0y * v1y;
  const d02 = v0x * v2x + v0y * v2y;
  const d11 = v1x * v1x + v1y * v1y;
  const d12 = v1x * v2x + v1y * v2y;
  const denom = d00 * d11 - d01 * d01;
  if (Math.abs(denom) < 1e-10) return false;
  const u = (d11 * d02 - d01 * d12) / denom;
  const v = (d00 * d12 - d01 * d02) / denom;
  return u >= -1e-4 && v >= -1e-4 && u + v <= 1 + 1e-4;
}

/** Andrew's monotone chain 2D convex hull returning indices into `pts` in CCW order. */
function convexHull2DIndices(pts: Array<{ u: number; v: number }>): number[] {
  const n = pts.length;
  if (n <= 2) return pts.map((_, i) => i);
  const idx = pts.map((_, i) => i).sort((a, b) => pts[a].u - pts[b].u || pts[a].v - pts[b].v);
  const cross = (o: number, a: number, b: number) =>
    (pts[a].u - pts[o].u) * (pts[b].v - pts[o].v) - (pts[a].v - pts[o].v) * (pts[b].u - pts[o].u);
  const lower: number[] = [];
  for (const i of idx) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], i) <= 1e-10) {
      lower.pop();
    }
    lower.push(i);
  }
  const upper: number[] = [];
  for (let k = idx.length - 1; k >= 0; k--) {
    const i = idx[k];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], i) <= 1e-10) {
      upper.pop();
    }
    upper.push(i);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

/**
 * DIN EN ISO 5459 Associated Datum Plane (Bezugs-Ersatzebene / Prüfplatte):
 * Finds the exact exterior 3-point tangent support plane touching the deformed datum plane
 * from the outside (`+normal`), with ZERO material penetration and physically stable tripod contact!
 */
export function computeAssociatedPlaneDatum(
  label: DatumLabel,
  feat: CadFeature,
  model: CadModel,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale = 1.0,
): AssociatedPlaneDatum | null {
  if (feat.type !== 'plane' || !feat.mesh) return null;

  const def = deformFaceMesh(feat, model, tolerances, state, visualScale);
  const pos = def.positions;
  const nVerts = pos.length / 3;
  const n0 = feat.axis;
  const [e1, e2] = orthoBasis(n0);
  const R = Math.max(1, feat.radius ?? 10);

  // Project deformed vertices into local (u, v, h) coordinates
  const pts: Array<{ u: number; v: number; h: number; p: Vec3 }> = [];
  let maxH = -Infinity;
  let minH = Infinity;
  for (let i = 0; i < nVerts; i++) {
    const p: Vec3 = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
    const rel = vSub(p, feat.origin);
    const u = vDot(rel, e1);
    const v = vDot(rel, e2);
    const h = vDot(rel, n0);
    if (h > maxH) maxH = h;
    if (h < minH) minH = h;
    pts.push({ u, v, h, p });
  }

  // If undeformed / completely flat, return clean ideal plane with 3 tripod contact marks
  if (maxH - minH < 1e-7) {
    const contactPoints: Vec3[] = [0, 1, 2].map((k) => {
      const ang = (k / 3) * Math.PI * 2 + 0.4;
      const rr = R * 0.72;
      return vAdd(
        vAdd(feat.origin, vScale(n0, maxH)),
        vAdd(vScale(e1, rr * Math.cos(ang)), vScale(e2, rr * Math.sin(ang))),
      );
    });
    return {
      label,
      featId: feat.id,
      origin: vAdd(feat.origin, vScale(n0, maxH)),
      normal: [...n0],
      e1,
      e2,
      radius: R,
      contactPoints,
      maxGapMm: 0,
      tiltDeg: 0,
    };
  }

  // Deduplicate coinciding (u, v) points keeping highest outward height h
  const quantScale = Math.max(100, 10000 / R);
  const uvMap = new Map<string, { u: number; v: number; h: number; p: Vec3 }>();
  for (const pt of pts) {
    const key = `${Math.round(pt.u * quantScale)},${Math.round(pt.v * quantScale)}`;
    const prev = uvMap.get(key);
    if (!prev || pt.h > prev.h) uvMap.set(key, pt);
  }
  const uniq = [...uvMap.values()];

  const fitPlane3 = (
    p1: { u: number; v: number; h: number },
    p2: { u: number; v: number; h: number },
    p3: { u: number; v: number; h: number },
  ): { a: number; b: number; c0: number; area2: number } | null => {
    const det = p1.u * (p2.v - p3.v) - p1.v * (p2.u - p3.u) + (p2.u * p3.v - p3.u * p2.v);
    if (Math.abs(det) < 1e-9) return null;
    const a = (p1.h * (p2.v - p3.v) + p2.h * (p3.v - p1.v) + p3.h * (p1.v - p2.v)) / det;
    const b = (p1.u * (p2.h - p3.h) + p2.u * (p3.h - p1.h) + p3.u * (p1.h - p2.h)) / det;
    const c0 = p1.h - a * p1.u - b * p1.v;
    return { a, b, c0, area2: Math.abs(det) };
  };

  const evalMaxViol = (pl: { a: number; b: number; c0: number }): { idx: number; viol: number } => {
    let worstIdx = -1;
    let maxViol = 0;
    for (let i = 0; i < uniq.length; i++) {
      const pt = uniq[i];
      const viol = pt.h - (pl.c0 + pl.a * pt.u + pl.b * pt.v);
      if (viol > maxViol) {
        maxViol = viol;
        worstIdx = i;
      }
    }
    return { idx: worstIdx, viol: maxViol };
  };

  // Compute 2D convex hull to obtain a guaranteed strictly-interior reference point (uRef, vRef)
  const hull = convexHull2DIndices(uniq);
  let bestTripod: [number, number, number] | null = null;
  let bestPlane: { a: number; b: number; c0: number; area2: number } | null = null;
  let bestViol = Infinity;

  if (hull.length >= 3) {
    let uMean = 0;
    let vMean = 0;
    for (const hi of hull) {
      uMean += uniq[hi].u;
      vMean += uniq[hi].v;
    }
    uMean /= hull.length;
    vMean /= hull.length;

    const runDualSimplex = (uRef: number, vRef: number): boolean => {
      // Fan-triangulate the convex hull from hull[0]: guaranteed to contain interior (uRef, vRef)
      let tripod: [number, number, number] | null = null;
      let plane: { a: number; b: number; c0: number; area2: number } | null = null;
      for (let k = 1; k < hull.length - 1; k++) {
        const i0 = hull[0];
        const i1 = hull[k];
        const i2 = hull[k + 1];
        if (pointIn2DTriangle(uRef, vRef, uniq[i0].u, uniq[i0].v, uniq[i1].u, uniq[i1].v, uniq[i2].u, uniq[i2].v)) {
          const fp = fitPlane3(uniq[i0], uniq[i1], uniq[i2]);
          if (fp) {
            tripod = [i0, i1, i2];
            plane = fp;
            break;
          }
        }
      }
      if (!tripod || !plane) return false;

      const visited = new Set<string>();
      const tripodKey = (t: [number, number, number]) => [...t].sort((x, y) => x - y).join(',');
      visited.add(tripodKey(tripod));

      for (let iter = 0; iter < 160; iter++) {
        const { idx: worstIdx, viol: maxViol } = evalMaxViol(plane);
        if (maxViol < bestViol) {
          bestViol = maxViol;
          bestTripod = tripod;
          bestPlane = plane;
        }
        if (worstIdx < 0 || maxViol <= 1e-6) {
          return true; // Exact 3-point exterior support plane found!
        }

        const curVal = plane.c0 + plane.a * uRef + plane.b * vRef;
        let nextTripod: [number, number, number] | null = null;
        let nextPlane: { a: number; b: number; c0: number; area2: number } | null = null;
        let nextVal = -Infinity;

        for (let slot = 0; slot < 3; slot++) {
          const cand: [number, number, number] = [tripod[0], tripod[1], tripod[2]];
          cand[slot] = worstIdx;
          if (cand[0] === cand[1] || cand[1] === cand[2] || cand[0] === cand[2]) continue;
          const key = tripodKey(cand);
          if (visited.has(key)) continue;
          const q1 = uniq[cand[0]];
          const q2 = uniq[cand[1]];
          const q3 = uniq[cand[2]];
          if (!pointIn2DTriangle(uRef, vRef, q1.u, q1.v, q2.u, q2.v, q3.u, q3.v)) continue;
          const fp = fitPlane3(q1, q2, q3);
          if (!fp) continue;
          const val = fp.c0 + fp.a * uRef + fp.b * vRef;
          if (val >= curVal - 1e-7 && val > nextVal) {
            nextVal = val;
            nextTripod = cand;
            nextPlane = fp;
          }
        }

        if (!nextTripod || !nextPlane) break;
        visited.add(tripodKey(nextTripod));
        tripod = nextTripod;
        plane = nextPlane;
      }

      const finalCheck = evalMaxViol(plane);
      if (finalCheck.viol < bestViol) {
        bestViol = finalCheck.viol;
        bestTripod = tripod;
        bestPlane = plane;
      }
      return finalCheck.viol <= 1e-5;
    };

    // Try exact interior reference + deterministic tiny perturbations to break collinear edge degeneracies
    const offsets: Array<[number, number]> = [
      [0, 0],
      [1e-3 * R, 1.3e-3 * R],
      [-1.1e-3 * R, 0.9e-3 * R],
      [0.7e-3 * R, -1.4e-3 * R],
    ];
    for (const [du, dv] of offsets) {
      if (runDualSimplex(uMean + du, vMean + dv)) break;
    }

    // Active-set fallback if numerical degeneracy left any residual violation > 1e-4
    if (bestViol > 1e-4 && uniq.length >= 3) {
      const candSet = new Set<number>(hull);
      const byH = uniq.map((_, i) => i).sort((a, b) => uniq[b].h - uniq[a].h);
      for (const idx of byH.slice(0, 18)) candSet.add(idx);
      const cands = [...candSet].slice(0, 26);
      let bestRefVal = Infinity;
      for (let i = 0; i < cands.length; i++) {
        for (let j = i + 1; j < cands.length; j++) {
          for (let k = j + 1; k < cands.length; k++) {
            const aI = cands[i], bI = cands[j], cI = cands[k];
            const q1 = uniq[aI], q2 = uniq[bI], q3 = uniq[cI];
            if (!pointIn2DTriangle(uMean, vMean, q1.u, q1.v, q2.u, q2.v, q3.u, q3.v)) continue;
            const fp = fitPlane3(q1, q2, q3);
            if (!fp) continue;
            const refVal = fp.c0 + fp.a * uMean + fp.b * vMean;
            if (refVal >= bestRefVal) continue;
            const { viol } = evalMaxViol(fp);
            if (viol <= 1e-4) {
              bestRefVal = refVal;
              bestViol = viol;
              bestTripod = [aI, bI, cI];
              bestPlane = fp;
            }
          }
        }
      }
    }
  }

  let a = 0;
  let b = 0;
  let c0 = maxH;
  let contactPoints: Vec3[] = [];

  if (bestPlane && bestTripod) {
    a = bestPlane.a;
    b = bestPlane.b;
    c0 = bestPlane.c0;
    // Guarantee zero numerical penetration across all original vertices
    let maxViol = 0;
    for (const pt of pts) {
      const viol = pt.h - (c0 + a * pt.u + b * pt.v);
      if (viol > maxViol) maxViol = viol;
    }
    if (maxViol > 0) c0 += maxViol;
    contactPoints = [uniq[bestTripod[0]].p, uniq[bestTripod[1]].p, uniq[bestTripod[2]].p];
  } else {
    // Degenerate collinear fallback: flat horizontal support plane at maxH
    const sortedByH = [...pts].sort((x, y) => y.h - x.h);
    const pTop = sortedByH[0]?.p ?? vAdd(feat.origin, vScale(n0, maxH));
    contactPoints = [pTop, pTop, pTop];
  }

  let maxGap = 0;
  for (const pt of pts) {
    const g = c0 + a * pt.u + b * pt.v - pt.h;
    if (g > maxGap) maxGap = g;
  }

  // Plane equation in world space: h = c0 + a*u + b*v  => normal proportional to n0 - a*e1 - b*e2
  const assocNormal = vUnit(vSub(n0, vAdd(vScale(e1, a), vScale(e2, b))));
  const [ae1, ae2] = orthoBasis(assocNormal);
  const assocOrigin = vAdd(feat.origin, vScale(n0, c0));
  const realTiltRad = Math.atan(Math.hypot(a, b) / Math.max(1e-6, visualScale));

  return {
    label,
    featId: feat.id,
    origin: assocOrigin,
    normal: assocNormal,
    e1: ae1,
    e2: ae2,
    radius: R,
    contactPoints,
    maxGapMm: maxGap / Math.max(1e-6, visualScale),
    tiltDeg: (realTiltRad * 180) / Math.PI,
  };
}

/**
 * DIN EN ISO 5459 Associated Axis/Cylinder Datum (Hüllzylinder / Pferchzylinder + ideale Bezugsachse).
 */
export function computeAssociatedAxisDatum(
  label: DatumLabel,
  feat: CadFeature,
  model: CadModel,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale = 1.0,
): AssociatedAxisDatum | null {
  const cyl =
    feat.type === 'axis' && feat.parentId
      ? model.features.find((f) => f.id === feat.parentId) ?? feat
      : feat;
  if (cyl.type !== 'cylinder') return null;

  const axMin = cyl.axialMin;
  const axMax = cyl.axialMax;
  // Fit straight line through deformed centerline samples
  const samples: Array<{ s: number; p: Vec3 }> = [];
  for (let k = 0; k <= 10; k++) {
    const s = axMin + (k / 10) * (axMax - axMin);
    const res = evaluateDeformedAxisPoint(cyl, s, model, tolerances, state, visualScale);
    samples.push({ s, p: res.point });
  }
  const n = samples.length;
  let meanS = 0;
  let mx = 0;
  let my = 0;
  let mz = 0;
  for (const sp of samples) {
    meanS += sp.s;
    mx += sp.p[0];
    my += sp.p[1];
    mz += sp.p[2];
  }
  meanS /= n;
  const meanP: Vec3 = [mx / n, my / n, mz / n];
  let denom = 0;
  let dx = 0;
  let dy = 0;
  let dz = 0;
  for (const sp of samples) {
    const ds = sp.s - meanS;
    denom += ds * ds;
    dx += ds * (sp.p[0] - meanP[0]);
    dy += ds * (sp.p[1] - meanP[1]);
    dz += ds * (sp.p[2] - meanP[2]);
  }
  const assocAxis = denom > 1e-8 ? vUnit([dx / denom, dy / denom, dz / denom]) : [...cyl.axis] as Vec3;

  // Compute circumscribed (shaft) or inscribed (bore) radius over deformed vertices
  const def = deformFaceMesh(cyl, model, tolerances, state, visualScale);
  const pos = def.positions;
  const nVerts = pos.length / 3;
  let extR = cyl.isInternal ? Infinity : 0;
  let maxDevVisual = 0;
  const nomR = cyl.radius ?? 10;

  for (let i = 0; i < nVerts; i++) {
    const p: Vec3 = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
    const rel = vSub(p, meanP);
    const along = vDot(rel, assocAxis);
    const perp = vSub(rel, vScale(assocAxis, along));
    const r = Math.hypot(perp[0], perp[1], perp[2]);
    if (cyl.isInternal) {
      if (r < extR) extR = r;
    } else {
      if (r > extR) extR = r;
    }
    const dev = Math.abs(r - nomR);
    if (dev > maxDevVisual) maxDevVisual = dev;
  }

  if (!Number.isFinite(extR) || extR <= 0) extR = nomR;
  const cosTilt = Math.min(1, Math.max(-1, Math.abs(vDot(assocAxis, cyl.axis))));
  const tiltDeg = ((Math.acos(cosTilt) / Math.max(1, visualScale)) * 180) / Math.PI;

  return {
    label,
    featId: feat.id,
    origin: meanP,
    axis: assocAxis,
    radius: extR,
    axialMin: axMin,
    axialMax: axMax,
    isInternal: cyl.isInternal,
    maxDeviationMm: maxDevVisual / Math.max(1e-6, visualScale),
    tiltDeg,
  };
}

/** Collect all currently assigned Associated Datums (Planes & Axes) per DIN EN ISO 5459. */
export function computeAllAssociatedDatums(
  model: CadModel,
  datums: DatumMap,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale = 1.0,
): { planes: AssociatedPlaneDatum[]; axes: AssociatedAxisDatum[] } {
  const planes: AssociatedPlaneDatum[] = [];
  const axes: AssociatedAxisDatum[] = [];

  for (const lbl of ['A', 'B', 'C'] as DatumLabel[]) {
    const fid = datums[lbl];
    if (!fid) continue;
    const feat = model.features.find((f) => f.id === fid);
    if (!feat) continue;
    if (feat.type === 'plane') {
      const ap = computeAssociatedPlaneDatum(lbl, feat, model, tolerances, state, visualScale);
      if (ap) planes.push(ap);
    } else if (feat.type === 'cylinder' || feat.type === 'axis') {
      const aa = computeAssociatedAxisDatum(lbl, feat, model, tolerances, state, visualScale);
      if (aa) axes.push(aa);
    }
  }
  return { planes, axes };
}
