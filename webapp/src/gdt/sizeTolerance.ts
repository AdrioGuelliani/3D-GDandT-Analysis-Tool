import type { CadFeature, CadModel, Vec3 } from '../cad/types';
import {
  clamp,
  orthoBasis,
  rotateVectorBetween,
  vAdd,
  vCross,
  vDot,
  vNorm,
  vScale,
  vSub,
  vUnit,
} from '../cad/vec3';
import { formatDinDecimal, formatUm } from './dinSymbols';
import type {
  SizeFeatureKind,
  SizeMeasurementResult,
  SizeOperator,
  SizeToleranceSpec,
  TwoPointSample,
} from './types';

export interface SizeOperatorMeta {
  code: SizeOperator;
  symbol: string;
  nameDe: string;
  dinRef: string;
  description: string;
}

export const SIZE_OPERATOR_META: Record<SizeOperator, SizeOperatorMeta> = {
  LP: {
    code: 'LP',
    symbol: '(LP)',
    nameDe: 'Lokales Zweipunktmaß',
    dinRef: 'DIN EN ISO 14405-1 §3.6.1.1',
    description:
      'Abstand zweier gegenüberliegender Oberflächenpunkte in Querschnitten senkrecht zur Ausgleichsachse bzw. Mittelebene (ISO-Standard für Größenmaße).',
  },
};

export interface SizeDeviationPreset {
  label: string;
  upperMm: number;
  lowerMm: number;
  hint: string;
}

export const SIZE_DEVIATION_PRESETS: SizeDeviationPreset[] = [
  { label: '±0,010', upperMm: 0.01, lowerMm: -0.01, hint: 'Fein (±10 µm)' },
  { label: '±0,025', upperMm: 0.025, lowerMm: -0.025, hint: 'Mittel (±25 µm)' },
  { label: '±0,050', upperMm: 0.05, lowerMm: -0.05, hint: 'Standard (±50 µm)' },
  { label: '±0,100', upperMm: 0.1, lowerMm: -0.1, hint: 'Grob (±100 µm)' },
  { label: 'H7 (+21/0)', upperMm: 0.021, lowerMm: 0, hint: 'Bohrungspassung H7 (18–30 mm)' },
  { label: 'g6 (−7/−20)', upperMm: -0.007, lowerMm: -0.02, hint: 'Wellenpassung g6 (18–30 mm)' },
];

export interface OppositePlaneCandidate {
  partnerId: string;
  partnerName: string;
  nominalMm: number;
  isInternal: boolean;
}

export interface SizeFeatureCandidate {
  eligible: boolean;
  reason: string;
  targetId: string;
  targetName: string;
  kind?: SizeFeatureKind;
  nominalMm?: number;
  isInternal?: boolean;
  /** Available opposite parallel planes when `kind === 'parallel_planes'`. */
  oppositePlanes?: OppositePlaneCandidate[];
}

/**
 * Find all opposite parallel planar features on the same part that form a valid linear Feature of Size
 * (pair of opposite parallel planes with overlapping 2D footprint per DIN EN ISO 17450-1 / ISO 14405-1).
 */
export function findOppositeParallelPlanes(
  feat: CadFeature,
  model: CadModel,
): OppositePlaneCandidate[] {
  if (feat.type !== 'plane' || !feat.selectable) return [];
  const n1 = vUnit(feat.axis);
  const [e1, e2] = orthoBasis(n1);

  const projectBounds = (f: CadFeature): { uMin: number; uMax: number; vMin: number; vMax: number } => {
    if (f.mesh && f.mesh.positions.length >= 9) {
      const p = f.mesh.positions;
      let uMin = Infinity,
        uMax = -Infinity,
        vMin = Infinity,
        vMax = -Infinity;
      for (let i = 0; i < p.length; i += 3) {
        const rx = p[i] - feat.origin[0];
        const ry = p[i + 1] - feat.origin[1];
        const rz = p[i + 2] - feat.origin[2];
        const u = rx * e1[0] + ry * e1[1] + rz * e1[2];
        const v = rx * e2[0] + ry * e2[1] + rz * e2[2];
        if (u < uMin) uMin = u;
        if (u > uMax) uMax = u;
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
      }
      return { uMin, uMax, vMin, vMax };
    }
    const r = f.radius ?? 10;
    const rel = vSub(f.origin, feat.origin);
    const cu = vDot(rel, e1);
    const cv = vDot(rel, e2);
    return { uMin: cu - r, uMax: cu + r, vMin: cv - r, vMax: cv + r };
  };

  const b1 = projectBounds(feat);
  const out: OppositePlaneCandidate[] = [];

  for (const other of model.features) {
    if (other.id === feat.id || other.type !== 'plane' || !other.selectable || other.derived) continue;
    if (other.partName !== feat.partName) continue;
    const n2 = vUnit(other.axis);
    // Must have opposite outward normals (dot < -0.985)
    if (vDot(n1, n2) > -0.985) continue;

    const signedDist = vDot(vSub(feat.origin, other.origin), n1);
    const dist = Math.abs(signedDist);
    if (dist < 0.2) continue;

    const b2 = projectBounds(other);
    const overlapU = Math.min(b1.uMax, b2.uMax) - Math.max(b1.uMin, b2.uMin);
    const overlapV = Math.min(b1.vMax, b2.vMax) - Math.max(b1.vMin, b2.vMin);
    if (overlapU <= 0.1 || overlapV <= 0.1) continue;

    out.push({
      partnerId: other.id,
      partnerName: other.name,
      nominalMm: dist,
      // signedDist > 0 means (feat - other) points along feat's outward normal -> external thickness/height;
      // signedDist < 0 means outward normals point toward each other -> internal slot/groove width!
      isInternal: signedDist < 0,
    });
  }

  // Sort closest opposite partner first
  out.sort((a, b) => a.nominalMm - b.nominalMm);
  return out;
}

/**
 * Inspect a selected CAD feature and determine whether it (or its parent cylinder) forms a valid
 * DIN EN ISO 14405-1 linear Feature of Size (`cylinder_diameter`, `sphere_diameter`, or `parallel_planes`).
 */
export function detectSizeFeatureCandidate(
  featId: string | null,
  model: CadModel,
): SizeFeatureCandidate {
  if (!featId) {
    return {
      eligible: false,
      reason: 'Kein Geometrieelement ausgewählt.',
      targetId: '',
      targetName: '—',
    };
  }
  const raw = model.features.find((f) => f.id === featId);
  if (!raw || !raw.selectable) {
    return {
      eligible: false,
      reason: 'Ausgewähltes Element ist kein Größenelement.',
      targetId: featId,
      targetName: raw?.name ?? featId,
    };
  }

  // If user selected a cylinder's derived centerline (e.g. A001), map seamlessly to its parent cylinder!
  const feat =
    raw.type === 'axis' && raw.parentId
      ? model.features.find((f) => f.id === raw.parentId) ?? raw
      : raw;

  if (feat.type === 'cylinder' && feat.radius && feat.radius > 0) {
    return {
      eligible: true,
      reason: feat.isInternal
        ? 'Innenzylinder (Bohrung): lineares Größenelement (⌀) nach ISO 14405-1.'
        : 'Außenzylinder (Welle/Zapfen): lineares Größenelement (⌀) nach ISO 14405-1.',
      targetId: feat.id,
      targetName: feat.name,
      kind: 'cylinder_diameter',
      nominalMm: feat.radius * 2,
      isInternal: feat.isInternal,
    };
  }

  if (feat.type === 'sphere' && feat.radius && feat.radius > 0) {
    return {
      eligible: true,
      reason: 'Kugel: lineares Größenelement (S⌀) nach ISO 14405-1.',
      targetId: feat.id,
      targetName: feat.name,
      kind: 'sphere_diameter',
      nominalMm: feat.radius * 2,
      isInternal: feat.isInternal,
    };
  }

  if (feat.type === 'plane') {
    const partners = findOppositeParallelPlanes(feat, model);
    if (partners.length > 0) {
      return {
        eligible: true,
        reason: 'Zwei gegenüberliegende parallele Ebenen: lineares Größenelement nach ISO 14405-1.',
        targetId: feat.id,
        targetName: feat.name,
        kind: 'parallel_planes',
        nominalMm: partners[0].nominalMm,
        isInternal: partners[0].isInternal,
        oppositePlanes: partners,
      };
    }
    return {
      eligible: false,
      reason:
        'Keine gegenüberliegende parallele Ebene im selben Bauteil gefunden – Einzelebene ist kein Größenelement nach ISO 14405-1.',
      targetId: feat.id,
      targetName: feat.name,
    };
  }

  if (feat.type === 'cone') {
    return {
      eligible: false,
      reason:
        'Ein Kegel ist nach ISO 14405-1 kein lineares Größenelement (Winkelmaß / Profilform verwenden).',
      targetId: feat.id,
      targetName: feat.name,
    };
  }

  return {
    eligible: false,
    reason: 'Element ist kein lineares Größenelement nach ISO 14405-1.',
    targetId: feat.id,
    targetName: feat.name,
  };
}

/** Format a DIN EN ISO 14405-1 linear size specification string (e.g. `⌀20,000 ±0,050 (LP)`). */
export function formatSizeSpecLabel(spec: SizeToleranceSpec): string {
  const prefix =
    spec.kind === 'cylinder_diameter'
      ? '⌀'
      : spec.kind === 'sphere_diameter'
        ? 'S⌀'
        : '';
  const nom = formatDinDecimal(spec.nominalMm, 2);
  const sym = Math.abs(spec.upperDevMm + spec.lowerDevMm) < 1e-6 && spec.upperDevMm > 0;
  const devStr = sym
    ? `±${formatDinDecimal(spec.upperDevMm, 3)}`
    : `${spec.upperDevMm >= 0 ? '+' : '−'}${formatDinDecimal(Math.abs(spec.upperDevMm), 3)} / ${spec.lowerDevMm >= 0 ? '+' : '−'}${formatDinDecimal(Math.abs(spec.lowerDevMm), 3)}`;
  return `${prefix}${nom} ${devStr} (${spec.operator})`;
}

/** Compact HTML representation of a DIN EN ISO 14405-1 size tolerance callout with live (LP) min/max readout. */
export function htmlSizeSpecFrame(
  spec: SizeToleranceSpec,
  meas?: SizeMeasurementResult | null,
): string {
  const prefix =
    spec.kind === 'cylinder_diameter'
      ? '⌀'
      : spec.kind === 'sphere_diameter'
        ? 'S⌀'
        : '';
  const nom = formatDinDecimal(spec.nominalMm, 2);
  const sym = Math.abs(spec.upperDevMm + spec.lowerDevMm) < 1e-6 && spec.upperDevMm > 0;
  const devHtml = sym
    ? `<span class="size-dev-sym">±${formatDinDecimal(spec.upperDevMm, 3)}</span>`
    : `<span class="size-dev-stack"><span>${spec.upperDevMm >= 0 ? '+' : '−'}${formatDinDecimal(Math.abs(spec.upperDevMm), 3)}</span><span>${spec.lowerDevMm >= 0 ? '+' : '−'}${formatDinDecimal(Math.abs(spec.lowerDevMm), 3)}</span></span>`;

  const liveLine = meas
    ? `<div class="size-live-readout ${meas.inTolerance ? 'ok' : 'fail'}" title="Zulässiges Grenzmaß: ${formatDinDecimal(meas.lowerLimitMm, 3)} … ${formatDinDecimal(meas.upperLimitMm, 3)} mm">`
      + `LP: ${formatDinDecimal(meas.minSizeMm, 3)} … ${formatDinDecimal(meas.maxSizeMm, 3)} mm `
      + `${meas.inTolerance ? '✓' : '✗'}`
      + `</div>`
    : `<div class="size-live-readout">Toleranzfeld: ${formatUm(spec.upperDevMm - spec.lowerDevMm)}</div>`;

  return `<div class="size-spec-callout" data-size-id="${spec.id}">`
    + `<div class="size-din-frame">`
    + `<span class="size-nom">${prefix}${nom}</span>`
    + devHtml
    + `<span class="size-op-badge" title="${SIZE_OPERATOR_META[spec.operator].nameDe} (${SIZE_OPERATOR_META[spec.operator].dinRef})">(${spec.operator})</span>`
    + `</div>`
    + liveLine
    + `</div>`;
}

/**
 * Möller–Trumbore double-sided ray-triangle intersection against a triangle mesh.
 * Returns the closest positive hit distance `t > 1e-6` and intersection point.
 */
function raycastMesh(
  origin: Vec3,
  dir: Vec3,
  positions: Float32Array,
  indices: Uint32Array,
): { t: number; point: Vec3 } | null {
  const ox = origin[0],
    oy = origin[1],
    oz = origin[2];
  const dx = dir[0],
    dy = dir[1],
    dz = dir[2];
  let bestT = Infinity;

  for (let i = 0; i + 2 < indices.length; i += 3) {
    const a = indices[i] * 3;
    const b = indices[i + 1] * 3;
    const c = indices[i + 2] * 3;

    const v0x = positions[a],
      v0y = positions[a + 1],
      v0z = positions[a + 2];
    const e1x = positions[b] - v0x,
      e1y = positions[b + 1] - v0y,
      e1z = positions[b + 2] - v0z;
    const e2x = positions[c] - v0x,
      e2y = positions[c + 1] - v0y,
      e2z = positions[c + 2] - v0z;

    const hx = dy * e2z - dz * e2y;
    const hy = dz * e2x - dx * e2z;
    const hz = dx * e2y - dy * e2x;
    const det = e1x * hx + e1y * hy + e1z * hz;
    if (Math.abs(det) < 1e-10) continue;

    const invDet = 1 / det;
    const sx = ox - v0x,
      sy = oy - v0y,
      sz = oz - v0z;
    const u = invDet * (sx * hx + sy * hy + sz * hz);
    if (u < -1e-5 || u > 1 + 1e-5) continue;

    const qx = sy * e1z - sz * e1y;
    const qy = sz * e1x - sx * e1z;
    const qz = sx * e1y - sy * e1x;
    const v = invDet * (dx * qx + dy * qy + dz * qz);
    if (v < -1e-5 || u + v > 1 + 1e-5) continue;

    const t = invDet * (e2x * qx + e2y * qy + e2z * qz);
    if (t > 1e-5 && t < bestT) {
      bestT = t;
    }
  }

  if (!Number.isFinite(bestT)) return null;
  return {
    t: bestT,
    point: [ox + dx * bestT, oy + dy * bestT, oz + dz * bestT],
  };
}

/** Two-sided raycast returning closest hit in either `+dir` or `-dir` (for planar surface probing). */
function raycastMeshBidirectional(
  origin: Vec3,
  dir: Vec3,
  positions: Float32Array,
  indices: Uint32Array,
): { signedT: number; point: Vec3 } | null {
  const hPos = raycastMesh(origin, dir, positions, indices);
  const negDir: Vec3 = [-dir[0], -dir[1], -dir[2]];
  const hNeg = raycastMesh(origin, negDir, positions, indices);
  if (hPos && hNeg) {
    return hPos.t <= hNeg.t
      ? { signedT: hPos.t, point: hPos.point }
      : { signedT: -hNeg.t, point: hNeg.point };
  }
  if (hPos) return { signedT: hPos.t, point: hPos.point };
  if (hNeg) return { signedT: -hNeg.t, point: hNeg.point };
  // Also check if origin already lies right on a triangle (t ~ 0) by nudging slightly along -dir
  const nudged: Vec3 = [origin[0] - dir[0] * 0.5, origin[1] - dir[1] * 0.5, origin[2] - dir[2] * 0.5];
  const hNudge = raycastMesh(nudged, dir, positions, indices);
  if (hNudge) {
    return { signedT: hNudge.t - 0.5, point: hNudge.point };
  }
  return null;
}

/**
 * Evaluate exact DIN EN ISO 14405-1 Local Two-Point Sizes `(LP)` on deformed 3D CAD face meshes
 * using differential ray-triangle probing (zero polygon-chord bias, works on ANY STEP triangulation,
 * 100% invariant to visual `ampScale`!).
 */
export function measureTwoPointSize(
  spec: SizeToleranceSpec,
  model: CadModel,
  deformedPositions: Map<string, Float32Array>,
  effectiveVisScales: Map<string, number>,
  fallbackVisualScale = 1.0,
): SizeMeasurementResult | null {
  const feat = model.features.find((f) => f.id === spec.targetId);
  if (!feat || !feat.mesh) return null;

  const lowerLimitMm = spec.nominalMm + spec.lowerDevMm;
  const upperLimitMm = spec.nominalMm + spec.upperDevMm;
  const tolBand = Math.max(1e-6, spec.upperDevMm - spec.lowerDevMm);
  const midDevMm = 0.5 * (spec.lowerDevMm + spec.upperDevMm);
  const eps = 1e-4;

  const samples: TwoPointSample[] = [];

  // --- 1. CYLINDER DIAMETER (LP) ---
  if (spec.kind === 'cylinder_diameter' && feat.type === 'cylinder') {
    const nomPos = feat.mesh.positions;
    const defPos = deformedPositions.get(feat.id) ?? nomPos;
    const idx = feat.mesh.indices;
    const effScale = Math.max(1e-6, effectiveVisScales.get(feat.id) ?? fallbackVisualScale);

    const axNom = vUnit(feat.axis);
    const len = Math.max(1e-3, feat.axialMax - feat.axialMin);
    const midS = 0.5 * (feat.axialMin + feat.axialMax);
    const nomMid = vAdd(feat.origin, vScale(axNom, midS));
    const nVerts = nomPos.length / 3;

    // Fit overall deformed axis via slice centroids so tilted/coupled cylinders probe strictly perpendicular to axis
    const nSlices = 7;
    const sliceU: number[] = [];
    const nomCenters: Vec3[] = [];
    const defCenters: Vec3[] = [];

    for (let k = 0; k < nSlices; k++) {
      const u = 0.08 + (k / (nSlices - 1)) * 0.84;
      sliceU.push(u);
      const sTarget = feat.axialMin + u * len;
      const band = Math.max(0.08 * len, 0.25);
      let nx = 0,
        ny = 0,
        nz = 0;
      let dx = 0,
        dy = 0,
        dz = 0;
      let cnt = 0;
      for (let i = 0; i < nVerts; i++) {
        const px = nomPos[i * 3] - feat.origin[0];
        const py = nomPos[i * 3 + 1] - feat.origin[1];
        const pz = nomPos[i * 3 + 2] - feat.origin[2];
        const s = px * axNom[0] + py * axNom[1] + pz * axNom[2];
        if (Math.abs(s - sTarget) <= band) {
          nx += nomPos[i * 3];
          ny += nomPos[i * 3 + 1];
          nz += nomPos[i * 3 + 2];
          dx += defPos[i * 3];
          dy += defPos[i * 3 + 1];
          dz += defPos[i * 3 + 2];
          cnt++;
        }
      }
      if (cnt > 0) {
        nomCenters.push([nx / cnt, ny / cnt, nz / cnt]);
        defCenters.push([dx / cnt, dy / cnt, dz / cnt]);
      } else {
        const fallbackNom = vAdd(feat.origin, vScale(axNom, sTarget));
        nomCenters.push(fallbackNom);
        defCenters.push(fallbackNom);
      }
    }

    const overallDefAxis =
      vNorm(vSub(defCenters[nSlices - 1], defCenters[0])) > 1e-4
        ? vUnit(vSub(defCenters[nSlices - 1], defCenters[0]))
        : axNom;
    const [e1Nom, e2Nom] = orthoBasis(axNom);
    const e1Def = vUnit(rotateVectorBetween(e1Nom, axNom, overallDefAxis));
    const e2Def = vUnit(vCross(overallDefAxis, e1Def));

    const nTheta = 18;
    for (let k = 0; k < nSlices; k++) {
      const sTarget = feat.axialMin + sliceU[k] * len;
      const cNom = vAdd(nomMid, vScale(axNom, sTarget - midS));
      const cDef = defCenters[k];
      for (let m = 0; m < nTheta; m++) {
        const th = (m / nTheta) * Math.PI;
        const ct = Math.cos(th);
        const st = Math.sin(th);
        const dNom: Vec3 = [
          ct * e1Nom[0] + st * e2Nom[0],
          ct * e1Nom[1] + st * e2Nom[1],
          ct * e1Nom[2] + st * e2Nom[2],
        ];
        const dDef: Vec3 = [
          ct * e1Def[0] + st * e2Def[0],
          ct * e1Def[1] + st * e2Def[1],
          ct * e1Def[2] + st * e2Def[2],
        ];

        const hDef1 = raycastMesh(cDef, dDef, defPos, idx);
        const hDef2 = raycastMesh(cDef, [-dDef[0], -dDef[1], -dDef[2]], defPos, idx);
        if (!hDef1 || !hDef2) continue;

        const hNom1 = raycastMesh(cNom, dNom, nomPos, idx);
        const hNom2 = raycastMesh(cNom, [-dNom[0], -dNom[1], -dNom[2]], nomPos, idx);
        const nomSpan = hNom1 && hNom2 ? vNorm(vSub(hNom1.point, hNom2.point)) : spec.nominalMm;
        const defSpan = vNorm(vSub(hDef1.point, hDef2.point));

        const sizeMm = spec.nominalMm + (defSpan - nomSpan) / effScale;
        const devMm = sizeMm - spec.nominalMm;
        samples.push({
          p1: hDef1.point,
          p2: hDef2.point,
          sizeMm,
          devMm,
          inTol: sizeMm >= lowerLimitMm - eps && sizeMm <= upperLimitMm + eps,
        });
      }
    }
  } else if (spec.kind === 'sphere_diameter' && feat.type === 'sphere') {
    // --- 2. SPHERE DIAMETER (LP) ---
    const nomPos = feat.mesh.positions;
    const defPos = deformedPositions.get(feat.id) ?? nomPos;
    const idx = feat.mesh.indices;
    const effScale = Math.max(1e-6, effectiveVisScales.get(feat.id) ?? fallbackVisualScale);

    // Estimate deformed sphere center via vertex centroid shift
    const nVerts = nomPos.length / 3;
    let dx = 0,
      dy = 0,
      dz = 0;
    for (let i = 0; i < nVerts; i++) {
      dx += defPos[i * 3] - nomPos[i * 3];
      dy += defPos[i * 3 + 1] - nomPos[i * 3 + 1];
      dz += defPos[i * 3 + 2] - nomPos[i * 3 + 2];
    }
    const cNom = feat.origin;
    const cDef: Vec3 = [
      cNom[0] + (nVerts > 0 ? dx / nVerts : 0),
      cNom[1] + (nVerts > 0 ? dy / nVerts : 0),
      cNom[2] + (nVerts > 0 ? dz / nVerts : 0),
    ];

    // 26 uniform Fibonacci hemisphere directions for antipodal two-point diameters
    const nDirs = 26;
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    for (let k = 0; k < nDirs; k++) {
      const z = (k + 0.5) / nDirs; // hemisphere z ∈ (0, 1)
      const r = Math.sqrt(Math.max(0, 1 - z * z));
      const phi = k * goldenAngle;
      const d: Vec3 = [r * Math.cos(phi), r * Math.sin(phi), z];
      const hDef1 = raycastMesh(cDef, d, defPos, idx);
      const hDef2 = raycastMesh(cDef, [-d[0], -d[1], -d[2]], defPos, idx);
      if (!hDef1 || !hDef2) continue;

      const hNom1 = raycastMesh(cNom, d, nomPos, idx);
      const hNom2 = raycastMesh(cNom, [-d[0], -d[1], -d[2]], nomPos, idx);
      const nomSpan = hNom1 && hNom2 ? vNorm(vSub(hNom1.point, hNom2.point)) : spec.nominalMm;
      const defSpan = vNorm(vSub(hDef1.point, hDef2.point));

      const sizeMm = spec.nominalMm + (defSpan - nomSpan) / effScale;
      samples.push({
        p1: hDef1.point,
        p2: hDef2.point,
        sizeMm,
        devMm: sizeMm - spec.nominalMm,
        inTol: sizeMm >= lowerLimitMm - eps && sizeMm <= upperLimitMm + eps,
      });
    }
  } else if (spec.kind === 'parallel_planes' && feat.type === 'plane' && spec.secondaryTargetId) {
    // --- 3. PAIR OF OPPOSITE PARALLEL PLANES (LP) ---
    const feat2 = model.features.find((f) => f.id === spec.secondaryTargetId);
    if (!feat2 || !feat2.mesh) return null;

    const nomPos1 = feat.mesh.positions;
    const defPos1 = deformedPositions.get(feat.id) ?? nomPos1;
    const idx1 = feat.mesh.indices;

    const nomPos2 = feat2.mesh.positions;
    const defPos2 = deformedPositions.get(feat2.id) ?? nomPos2;
    const idx2 = feat2.mesh.indices;

    const effScale = Math.max(
      1e-6,
      effectiveVisScales.get(feat.id) ?? effectiveVisScales.get(feat2.id) ?? fallbackVisualScale,
    );

    const nNom = vUnit(feat.axis);
    const [e1, e2] = orthoBasis(nNom);
    const signedSep = vDot(vSub(feat.origin, feat2.origin), nNom);
    const sepDir: Vec3 = signedSep >= 0 ? nNom : [-nNom[0], -nNom[1], -nNom[2]];

    // Compute overlapping 2D footprint in (e1, e2) plane around midpoint
    const midOrigin: Vec3 = [
      0.5 * (feat.origin[0] + feat2.origin[0]),
      0.5 * (feat.origin[1] + feat2.origin[1]),
      0.5 * (feat.origin[2] + feat2.origin[2]),
    ];

    const bounds2D = (pos: Float32Array) => {
      let uMin = Infinity,
        uMax = -Infinity,
        vMin = Infinity,
        vMax = -Infinity;
      for (let i = 0; i < pos.length; i += 3) {
        const rx = pos[i] - midOrigin[0];
        const ry = pos[i + 1] - midOrigin[1];
        const rz = pos[i + 2] - midOrigin[2];
        const u = rx * e1[0] + ry * e1[1] + rz * e1[2];
        const v = rx * e2[0] + ry * e2[1] + rz * e2[2];
        if (u < uMin) uMin = u;
        if (u > uMax) uMax = u;
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
      }
      return { uMin, uMax, vMin, vMax };
    };

    const b1 = bounds2D(nomPos1);
    const b2 = bounds2D(nomPos2);
    const u0 = Math.max(b1.uMin, b2.uMin);
    const u1 = Math.min(b1.uMax, b2.uMax);
    const v0 = Math.max(b1.vMin, b2.vMin);
    const v1 = Math.min(b1.vMax, b2.vMax);
    if (u1 - u0 < 1e-3 || v1 - v0 < 1e-3) return null;

    // 7x7 probe grid across overlapping footprint
    const gridN = 7;
    const inset = 0.04;
    for (let iu = 0; iu < gridN; iu++) {
      const fu = inset + (iu / (gridN - 1)) * (1 - 2 * inset);
      const u = u0 + fu * (u1 - u0);
      for (let iv = 0; iv < gridN; iv++) {
        const fv = inset + (iv / (gridN - 1)) * (1 - 2 * inset);
        const v = v0 + fv * (v1 - v0);
        const probeMid = vAdd(midOrigin, vAdd(vScale(e1, u), vScale(e2, v)));
        const h1 = raycastMeshBidirectional(probeMid, sepDir, defPos1, idx1);
        const h2 = raycastMeshBidirectional(probeMid, sepDir, defPos2, idx2);
        if (!h1 || !h2) continue;

        const hn1 = raycastMeshBidirectional(probeMid, sepDir, nomPos1, idx1);
        const hn2 = raycastMeshBidirectional(probeMid, sepDir, nomPos2, idx2);
        const nomSpan = hn1 && hn2 ? Math.abs(hn1.signedT - hn2.signedT) : spec.nominalMm;
        const defSpan = Math.abs(h1.signedT - h2.signedT);

        const sizeMm = spec.nominalMm + (defSpan - nomSpan) / effScale;
        samples.push({
          p1: h1.point,
          p2: h2.point,
          sizeMm,
          devMm: sizeMm - spec.nominalMm,
          inTol: sizeMm >= lowerLimitMm - eps && sizeMm <= upperLimitMm + eps,
        });
      }
    }
  }

  if (samples.length === 0) return null;

  let minSample = samples[0];
  let maxSample = samples[0];
  for (const s of samples) {
    if (s.sizeMm < minSample.sizeMm) minSample = s;
    if (s.sizeMm > maxSample.sizeMm) maxSample = s;
  }

  const maxHalfDev = Math.max(
    Math.abs(minSample.devMm - midDevMm),
    Math.abs(maxSample.devMm - midDevMm),
  );
  const utilizationRatio = clamp(maxHalfDev / (0.5 * tolBand), 0, 2);
  const inTolerance =
    minSample.sizeMm >= lowerLimitMm - eps && maxSample.sizeMm <= upperLimitMm + eps;

  // Pick up to 6 nicely distributed representative chords for subtle 3D visualization
  const step = Math.max(1, Math.floor(samples.length / 6));
  const repSamples: TwoPointSample[] = [];
  for (let i = 0; i < samples.length && repSamples.length < 6; i += step) {
    repSamples.push(samples[i]);
  }

  return {
    specId: spec.id,
    targetId: spec.targetId,
    secondaryTargetId: spec.secondaryTargetId ?? null,
    kind: spec.kind,
    operator: spec.operator,
    nominalMm: spec.nominalMm,
    lowerLimitMm,
    upperLimitMm,
    minSizeMm: minSample.sizeMm,
    maxSizeMm: maxSample.sizeMm,
    minSample,
    maxSample,
    samples: repSamples,
    utilizationRatio,
    inTolerance,
  };
}
