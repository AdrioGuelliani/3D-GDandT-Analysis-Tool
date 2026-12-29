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
  SizeAssociatedGeometry,
  SizeFeatureKind,
  SizeMeasurementResult,
  SizeOperator,
  SizeToleranceSpec,
  TwoPointSample,
} from './types';

export interface SizeOperatorMeta {
  code: SizeOperator;
  /** Short DIN symbol rendered in text/canvas (e.g. `(LP)`, `(GG)`, `Ⓔ`). */
  symbol: string;
  /** Compact pill badge label. */
  shortLabel: string;
  nameDe: string;
  dinRef: string;
  color: string;
  colorHex: number;
  description: string;
}

export const SIZE_OPERATOR_ORDER: SizeOperator[] = ['LP', 'GG', 'GX', 'GN', 'GC', 'E'];

export const SIZE_OPERATOR_META: Record<SizeOperator, SizeOperatorMeta> = {
  LP: {
    code: 'LP',
    symbol: '(LP)',
    shortLabel: '(LP)',
    nameDe: 'Lokales Zweipunktmaß',
    dinRef: 'DIN EN ISO 14405-1 §3.6.1.1',
    color: '#c026d3',
    colorHex: 0xc026d3,
    description:
      'Abstand zweier gegenüberliegender Oberflächenpunkte (ISO-Standard). Begrenzt nach dem Unabhängigkeitsprinzip (ISO 8015) keine Form- oder Geradheitsabweichung.',
  },
  GG: {
    code: 'GG',
    symbol: '(GG)',
    shortLabel: '(GG)',
    nameDe: 'Gauß-Größenmaß (Ausgleich)',
    dinRef: 'DIN EN ISO 14405-1 §3.6.2.1',
    color: '#06b6d4',
    colorHex: 0x06b6d4,
    description:
      'Globales Größenmaß des nach kleinsten Fehlerquadraten (L₂ / Gauß) eingepassten idealen Zylinders, der Kugel oder des parallelen Ebenenpaars.',
  },
  GX: {
    code: 'GX',
    symbol: '(GX)',
    shortLabel: '(GX)',
    nameDe: 'Pferchmaß (max. einbeschrieben)',
    dinRef: 'DIN EN ISO 14405-1 §3.6.2.2',
    color: '#10b981',
    colorHex: 0x10b981,
    description:
      'Größtes idealgeometrisches Element, das vollständig innerhalb des Geometrieelements liegt (Paarungsmaß / Gut-Lehrdorn für Bohrungen & Nuten).',
  },
  GN: {
    code: 'GN',
    symbol: '(GN)',
    shortLabel: '(GN)',
    nameDe: 'Hüllmaß (min. umschrieben)',
    dinRef: 'DIN EN ISO 14405-1 §3.6.2.3',
    color: '#f97316',
    colorHex: 0xf97316,
    description:
      'Kleinstes idealgeometrisches Element, das das Geometrieelement vollständig umschließt (Paarungsmaß / Gut-Lehrring für Wellen & Außenmaße).',
  },
  GC: {
    code: 'GC',
    symbol: '(GC)',
    shortLabel: '(GC)',
    nameDe: 'Minimax- / Tschebyscheff-Maß',
    dinRef: 'DIN EN ISO 14405-1 §3.6.2.4',
    color: '#8b5cf6',
    colorHex: 0x8b5cf6,
    description:
      'Globales Größenmaß des nach dem Minimax-Kriterium (Tschebyscheff / Minimum-Zone) eingepassten idealen Elements.',
  },
  E: {
    code: 'E',
    symbol: 'Ⓔ',
    shortLabel: 'Ⓔ',
    nameDe: 'Hüllbedingung (Taylor-Prinzip)',
    dinRef: 'DIN EN ISO 14405-1 §3.7 / §5.4',
    color: '#eab308',
    colorHex: 0xeab308,
    description:
      'Maximum-Material-Grenze durch ideale Hülle (GN außen / GX innen – Formabweichung = 0 bei MMS) und Minimum-Material-Grenze durch lokale Zweipunktmaße (LP).',
  },
};

export function isValidSizeOperator(raw: unknown): raw is SizeOperator {
  return (
    raw === 'LP'
    || raw === 'GG'
    || raw === 'GX'
    || raw === 'GN'
    || raw === 'GC'
    || raw === 'E'
  );
}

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
      isInternal: signedDist < 0,
    });
  }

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

/** Format a DIN EN ISO 14405-1 linear size specification string (e.g. `⌀20,00 ±0,050 (LP)` or `⌀20,00 ±0,050 Ⓔ`). */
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
  const opSym = SIZE_OPERATOR_META[spec.operator]?.symbol ?? `(${spec.operator})`;
  return `${prefix}${nom} ${devStr} ${opSym}`;
}

/** Compact live measurement summary string for UI lists and 2D HUD callouts. */
export function formatSizeLiveSummary(meas: SizeMeasurementResult, compact = false): string {
  const tick = meas.inTolerance ? '✓' : '✗';
  if (meas.operator === 'LP') {
    const sep = compact ? '…' : ' … ';
    return `LP: ${formatDinDecimal(meas.minSizeMm, 3)}${sep}${formatDinDecimal(meas.maxSizeMm, 3)}${compact ? '' : ' mm'} ${tick}`;
  }
  if (meas.operator === 'E') {
    const envOp = meas.envelopeOperator ?? (meas.isInternal ? 'GX' : 'GN');
    const envVal = meas.envelopeSizeMm ?? meas.evaluatedSizeMm ?? meas.nominalMm;
    const lmsVal = meas.isInternal ? meas.maxSizeMm : meas.minSizeMm;
    const lmsLbl = meas.isInternal ? 'LPmax' : 'LPmin';
    if (compact) {
      return `${envOp}:${formatDinDecimal(envVal, 3)} · LP:${formatDinDecimal(lmsVal, 3)} ${tick}`;
    }
    return `${envOp}: ${formatDinDecimal(envVal, 3)} · ${lmsLbl}: ${formatDinDecimal(lmsVal, 3)} mm ${tick}`;
  }
  const val = meas.evaluatedSizeMm ?? meas.nominalMm;
  return `${meas.operator}: ${formatDinDecimal(val, 3)}${compact ? '' : ' mm'} ${tick}`;
}

/** Detailed tooltip text for a live ISO 14405-1 measurement readout. */
export function formatSizeLiveTooltip(meas: SizeMeasurementResult): string {
  const limStr = `Grenzmaß: ${formatDinDecimal(meas.lowerLimitMm, 3)} … ${formatDinDecimal(meas.upperLimitMm, 3)} mm`;
  const lpStr = `Zweipunkt-Spanne (LP): ${formatDinDecimal(meas.minSizeMm, 3)} … ${formatDinDecimal(meas.maxSizeMm, 3)} mm`;
  if (meas.operator === 'E') {
    const envOp = meas.envelopeOperator ?? (meas.isInternal ? 'GX' : 'GN');
    const mmsLim = meas.isInternal
      ? `${envOp} ≥ ${formatDinDecimal(meas.lowerLimitMm, 3)}`
      : `${envOp} ≤ ${formatDinDecimal(meas.upperLimitMm, 3)}`;
    const lmsLim = meas.isInternal
      ? `LP_max ≤ ${formatDinDecimal(meas.upperLimitMm, 3)}`
      : `LP_min ≥ ${formatDinDecimal(meas.lowerLimitMm, 3)}`;
    return `${limStr} · Hüllbedingung Ⓔ (${mmsLim} ${meas.envelopeOk ? '✓' : '✗'}, ${lmsLim} ${meas.lmsOk ? '✓' : '✗'}) · ${lpStr}`;
  }
  return `${limStr} · ${lpStr}`;
}

/** Compact HTML representation of a DIN EN ISO 14405-1 size tolerance callout with live operator readout. */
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

  const meta = SIZE_OPERATOR_META[spec.operator] ?? SIZE_OPERATOR_META.LP;
  const liveLine = meas
    ? `<div class="size-live-readout ${meas.inTolerance ? 'ok' : 'fail'}" title="${formatSizeLiveTooltip(meas)}">`
      + formatSizeLiveSummary(meas, false)
      + `</div>`
    : `<div class="size-live-readout">Toleranzfeld: ${formatUm(spec.upperDevMm - spec.lowerDevMm)}</div>`;

  return `<div class="size-spec-callout" data-size-id="${spec.id}">`
    + `<div class="size-din-frame op-${spec.operator}" style="--size-op-color:${meta.color}">`
    + `<span class="size-nom">${prefix}${nom}</span>`
    + devHtml
    + `<span class="size-op-badge op-${spec.operator}" title="${meta.nameDe} (${meta.dinRef})">${meta.symbol}</span>`
    + `</div>`
    + liveLine
    + `</div>`;
}

/* ==================== RAY-TRIANGLE INTERSECTION FOR LOCAL (LP) ==================== */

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
  const nudged: Vec3 = [origin[0] - dir[0] * 0.5, origin[1] - dir[1] * 0.5, origin[2] - dir[2] * 0.5];
  const hNudge = raycastMesh(nudged, dir, positions, indices);
  if (hNudge) {
    return { signedT: hNudge.t - 0.5, point: hNudge.point };
  }
  return null;
}

/* ==================== COMPACT NELDER-MEAD & LINEAR ALGEBRA HELPERS ==================== */

function nelderMeadMinimize(
  fn: (x: number[]) => number,
  x0: number[],
  steps: number[],
  maxIter = 90,
): { x: number[]; val: number } {
  const n = x0.length;
  const simplex: Array<{ x: number[]; val: number }> = [{ x: [...x0], val: fn(x0) }];
  for (let i = 0; i < n; i++) {
    const xi = [...x0];
    xi[i] += steps[i] || 1e-4;
    simplex.push({ x: xi, val: fn(xi) });
  }

  const centroid = new Array<number>(n).fill(0);
  const xr = new Array<number>(n).fill(0);
  const xe = new Array<number>(n).fill(0);
  const xc = new Array<number>(n).fill(0);

  for (let iter = 0; iter < maxIter; iter++) {
    simplex.sort((a, b) => a.val - b.val);
    if (simplex[n].val - simplex[0].val < 1e-11) break;

    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += simplex[i].x[j];
      centroid[j] = s / n;
    }

    const worst = simplex[n];
    for (let j = 0; j < n; j++) xr[j] = centroid[j] + (centroid[j] - worst.x[j]);
    const fr = fn(xr);

    if (fr < simplex[0].val) {
      for (let j = 0; j < n; j++) xe[j] = centroid[j] + 2 * (xr[j] - centroid[j]);
      const fe = fn(xe);
      simplex[n] = fe < fr ? { x: [...xe], val: fe } : { x: [...xr], val: fr };
    } else if (fr < simplex[n - 1].val) {
      simplex[n] = { x: [...xr], val: fr };
    } else {
      const outside = fr < worst.val;
      for (let j = 0; j < n; j++) {
        xc[j] = outside
          ? centroid[j] + 0.5 * (xr[j] - centroid[j])
          : centroid[j] + 0.5 * (worst.x[j] - centroid[j]);
      }
      const fc = fn(xc);
      if (fc < (outside ? fr : worst.val)) {
        simplex[n] = { x: [...xc], val: fc };
      } else {
        const best = simplex[0].x;
        for (let i = 1; i <= n; i++) {
          for (let j = 0; j < n; j++) {
            simplex[i].x[j] = best[j] + 0.5 * (simplex[i].x[j] - best[j]);
          }
          simplex[i].val = fn(simplex[i].x);
        }
      }
    }
  }

  simplex.sort((a, b) => a.val - b.val);
  return simplex[0];
}

function solveLinearSystem(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (Math.abs(M[piv][col]) < 1e-13) return null;
    if (piv !== col) {
      const tmp = M[col];
      M[col] = M[piv];
      M[piv] = tmp;
    }
    const diag = M[col][col];
    for (let r = col + 1; r < n; r++) {
      const f = M[r][col] / diag;
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = M[i][n];
    for (let j = i + 1; j < n; j++) s -= M[i][j] * x[j];
    x[i] = s / M[i][i];
  }
  return x;
}

/** Smallest eigenvector of a symmetric 3x3 matrix via Jacobi eigenvalue rotations. */
function smallestEigenvector3x3(mat: number[][]): Vec3 {
  const A = [
    [mat[0][0], mat[0][1], mat[0][2]],
    [mat[1][0], mat[1][1], mat[1][2]],
    [mat[2][0], mat[2][1], mat[2][2]],
  ];
  const V = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];

  for (let iter = 0; iter < 24; iter++) {
    let p = 0,
      q = 1;
    let maxOff = Math.abs(A[0][1]);
    if (Math.abs(A[0][2]) > maxOff) {
      p = 0;
      q = 2;
      maxOff = Math.abs(A[0][2]);
    }
    if (Math.abs(A[1][2]) > maxOff) {
      p = 1;
      q = 2;
      maxOff = Math.abs(A[1][2]);
    }
    if (maxOff < 1e-13) break;

    const app = A[p][p];
    const aqq = A[q][q];
    const apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.hypot(1, tau)) : -1 / (-tau + Math.hypot(1, tau));
    const c = 1 / Math.hypot(1, t);
    const s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = 0;
    A[q][p] = 0;

    for (let r = 0; r < 3; r++) {
      if (r !== p && r !== q) {
        const arp = A[r][p];
        const arq = A[r][q];
        A[r][p] = c * arp - s * arq;
        A[p][r] = A[r][p];
        A[r][q] = s * arp + c * arq;
        A[q][r] = A[r][q];
      }
      const vrp = V[r][p];
      const vrq = V[r][q];
      V[r][p] = c * vrp - s * vrq;
      V[r][q] = s * vrp + c * vrq;
    }
  }

  let minCol = 0;
  if (A[1][1] < A[minCol][minCol]) minCol = 1;
  if (A[2][2] < A[minCol][minCol]) minCol = 2;
  return vUnit([V[0][minCol], V[1][minCol], V[2][minCol]]);
}

function subsamplePositions(pos: Float32Array, maxPts = 320): Float32Array {
  const n = pos.length / 3;
  if (n <= maxPts) return pos;
  const stride = Math.ceil(n / maxPts);
  const count = Math.ceil(n / stride);
  const out = new Float32Array(count * 3);
  let k = 0;
  for (let i = 0; i < n; i += stride) {
    out[k * 3] = pos[i * 3];
    out[k * 3 + 1] = pos[i * 3 + 1];
    out[k * 3 + 2] = pos[i * 3 + 2];
    k++;
  }
  return out;
}

/** Collect up to `maxContacts` spatially distinct vertices touching a boundary tolerance band. */
function collectDistinctContacts(
  allPts: Float32Array,
  scores: Float64Array,
  targetScore: number,
  tol: number,
  minSep: number,
  maxContacts = 6,
): Vec3[] {
  const n = scores.length;
  const cands: Array<{ idx: number; diff: number }> = [];
  for (let i = 0; i < n; i++) {
    const diff = Math.abs(scores[i] - targetScore);
    if (diff <= tol) cands.push({ idx: i, diff });
  }
  cands.sort((a, b) => a.diff - b.diff);
  const out: Vec3[] = [];
  for (const c of cands) {
    const p: Vec3 = [allPts[c.idx * 3], allPts[c.idx * 3 + 1], allPts[c.idx * 3 + 2]];
    if (out.every((q) => vNorm(vSub(p, q)) >= minSep)) {
      out.push(p);
      if (out.length >= maxContacts) break;
    }
  }
  return out;
}

/* ==================== GLOBAL OPERATORS: CYLINDER (GG / GX / GN / GC) ==================== */

type GlobalSizeOp = 'GG' | 'GX' | 'GN' | 'GC';

interface CylinderFit {
  origin: Vec3;
  axis: Vec3;
  radius: number;
  formSpan: number;
  contactPoints: Vec3[];
}

function fitCylinderToPoints(
  op: GlobalSizeOp,
  allPts: Float32Array,
  initOrigin: Vec3,
  initAxis: Vec3,
  initRadius: number,
  axialLen: number,
  wantContacts: boolean,
): CylinderFit {
  const pts = subsamplePositions(allPts, 320);
  const nSub = pts.length / 3;
  const nAll = allPts.length / 3;
  const [e1Base, e2Base, axBase] = orthoBasis(initAxis);
  const invLen = 1 / Math.max(1e-3, axialLen);

  // Step 1: Fast Gauss-Newton L2 (Gaussian) cylinder fit for GG and as warm-start for GX/GN/GC
  let cx = 0,
    cy = 0,
    ax = 0,
    ay = 0,
    R = initRadius;

  const evalAxisFromParams = (px: number, py: number, tx: number, ty: number): { o: Vec3; a: Vec3 } => {
    const o: Vec3 = [
      initOrigin[0] + px * e1Base[0] + py * e2Base[0],
      initOrigin[1] + px * e1Base[1] + py * e2Base[1],
      initOrigin[2] + px * e1Base[2] + py * e2Base[2],
    ];
    const a = vUnit([
      axBase[0] + tx * e1Base[0] + ty * e2Base[0],
      axBase[1] + tx * e1Base[1] + ty * e2Base[1],
      axBase[2] + tx * e1Base[2] + ty * e2Base[2],
    ]);
    return { o, a };
  };

  for (let iter = 0; iter < 7; iter++) {
    const { o, a } = evalAxisFromParams(cx, cy, ax, ay);
    const [u1, u2] = orthoBasis(a);
    const H = Array.from({ length: 5 }, () => new Array<number>(5).fill(0));
    const g = new Array<number>(5).fill(0);

    for (let i = 0; i < nSub; i++) {
      const rx = pts[i * 3] - o[0];
      const ry = pts[i * 3 + 1] - o[1];
      const rz = pts[i * 3 + 2] - o[2];
      const s = rx * a[0] + ry * a[1] + rz * a[2];
      const px = rx - s * a[0];
      const py = ry - s * a[1];
      const pz = rz - s * a[2];
      const r = Math.hypot(px, py, pz);
      if (r < 1e-8) continue;
      const nx = px / r;
      const ny = py / r;
      const nz = pz / r;
      const res = r - R;

      // Jacobian of (r - R) wrt [dcx, dcy, dax, day, dR] in local (u1, u2) basis
      const j0 = -(nx * u1[0] + ny * u1[1] + nz * u1[2]);
      const j1 = -(nx * u2[0] + ny * u2[1] + nz * u2[2]);
      const j2 = s * j0;
      const j3 = s * j1;
      const j4 = -1;
      const J = [j0, j1, j2, j3, j4];
      for (let p = 0; p < 5; p++) {
        g[p] -= J[p] * res;
        for (let q = p; q < 5; q++) H[p][q] += J[p] * J[q];
      }
    }
    for (let p = 0; p < 5; p++) {
      H[p][p] += 1e-9;
      for (let q = 0; q < p; q++) H[p][q] = H[q][p];
    }
    const delta = solveLinearSystem(H, g);
    if (!delta) break;

    // Map local (u1, u2) update back into fixed (e1Base, e2Base) frame
    const { o: oCur, a: aCur } = evalAxisFromParams(cx, cy, ax, ay);
    const [u1c, u2c] = orthoBasis(aCur);
    const oNew = vAdd(oCur, vAdd(vScale(u1c, delta[0]), vScale(u2c, delta[1])));
    const aNew = vUnit(vAdd(aCur, vAdd(vScale(u1c, delta[2]), vScale(u2c, delta[3]))));
    const relO = vSub(oNew, initOrigin);
    cx = vDot(relO, e1Base);
    cy = vDot(relO, e2Base);
    const aDot = Math.max(0.2, vDot(aNew, axBase));
    ax = vDot(aNew, e1Base) / aDot;
    ay = vDot(aNew, e2Base) / aDot;
    R += delta[4];
    if (Math.hypot(delta[0], delta[1], delta[2] * axialLen, delta[3] * axialLen, delta[4]) < 1e-8) {
      break;
    }
  }

  let bestParams = [cx, cy, ax, ay];

  if (op !== 'GG') {
    const evalRadialExtrema = (arr: Float32Array, count: number, params: number[]) => {
      const { o, a } = evalAxisFromParams(params[0], params[1], params[2], params[3]);
      let rMin = Infinity;
      let rMax = -Infinity;
      for (let i = 0; i < count; i++) {
        const rx = arr[i * 3] - o[0];
        const ry = arr[i * 3 + 1] - o[1];
        const rz = arr[i * 3 + 2] - o[2];
        const s = rx * a[0] + ry * a[1] + rz * a[2];
        const dx = rx - s * a[0];
        const dy = ry - s * a[1];
        const dz = rz - s * a[2];
        const r = Math.hypot(dx, dy, dz);
        if (r < rMin) rMin = r;
        if (r > rMax) rMax = r;
      }
      return { rMin, rMax };
    };

    const ggExt = evalRadialExtrema(pts, nSub, bestParams);
    const spread = Math.max(1e-4, ggExt.rMax - ggExt.rMin);
    const obj = (p: number[]): number => {
      const { rMin, rMax } = evalRadialExtrema(pts, nSub, p);
      if (op === 'GX') return -rMin;
      if (op === 'GN') return rMax;
      return rMax - rMin; // GC minimax
    };

    const stepPos = Math.max(1e-4, spread * 1.1);
    const stepAng = Math.max(1e-5, spread * 2.4 * invLen);
    const s1 = nelderMeadMinimize(obj, bestParams, [stepPos, stepPos, stepAng, stepAng], 85);
    const s2 = nelderMeadMinimize(
      obj,
      s1.x,
      [stepPos * 0.14, stepPos * 0.14, stepAng * 0.14, stepAng * 0.14],
      65,
    );
    bestParams = s2.val <= s1.val ? s2.x : s1.x;
  }

  // Exact evaluation over ALL vertices
  const { o: finalO, a: finalA } = evalAxisFromParams(
    bestParams[0],
    bestParams[1],
    bestParams[2],
    bestParams[3],
  );
  const radii = new Float64Array(nAll);
  let rMin = Infinity,
    rMax = -Infinity,
    rSum = 0;
  for (let i = 0; i < nAll; i++) {
    const rx = allPts[i * 3] - finalO[0];
    const ry = allPts[i * 3 + 1] - finalO[1];
    const rz = allPts[i * 3 + 2] - finalO[2];
    const s = rx * finalA[0] + ry * finalA[1] + rz * finalA[2];
    const dx = rx - s * finalA[0];
    const dy = ry - s * finalA[1];
    const dz = rz - s * finalA[2];
    const r = Math.hypot(dx, dy, dz);
    radii[i] = r;
    rSum += r;
    if (r < rMin) rMin = r;
    if (r > rMax) rMax = r;
  }

  const finalR =
    op === 'GG'
      ? rSum / Math.max(1, nAll)
      : op === 'GX'
        ? rMin
        : op === 'GN'
          ? rMax
          : 0.5 * (rMin + rMax);

  let contactPoints: Vec3[] = [];
  if (wantContacts && op !== 'GG') {
    const band = Math.max(1e-4, (rMax - rMin) * 0.045);
    const minSep = Math.max(0.4, initRadius * 0.35);
    if (op === 'GX') {
      contactPoints = collectDistinctContacts(allPts, radii, rMin, band, minSep, 5);
    } else if (op === 'GN') {
      contactPoints = collectDistinctContacts(allPts, radii, rMax, band, minSep, 5);
    } else {
      const cIn = collectDistinctContacts(allPts, radii, rMin, band, minSep, 3);
      const cOut = collectDistinctContacts(allPts, radii, rMax, band, minSep, 3);
      contactPoints = [...cOut, ...cIn];
    }
  }

  return {
    origin: finalO,
    axis: finalA,
    radius: finalR,
    formSpan: Math.max(0, rMax - rMin),
    contactPoints,
  };
}

/**
 * Compute exact ampScale-invariant real-mm global size (`GG`/`GX`/`GN`/`GC`) AND matching visual 3D shell
 * for a cylinder via rigid Procrustes alignment back to nominal + exact 1:1 mm un-amplification.
 */
function solveCylinderGlobalSize(
  op: GlobalSizeOp,
  feat: CadFeature,
  nomPos: Float32Array,
  defPos: Float32Array,
  effScale: number,
  nominalMm: number,
): { sizeMm: number; formSpanMm: number; visualGeom: SizeAssociatedGeometry } {
  const ax0 = vUnit(feat.axis);
  const [e1_0, e2_0] = orthoBasis(ax0);
  const len = Math.max(1e-3, feat.axialMax - feat.axialMin);
  const midS = 0.5 * (feat.axialMin + feat.axialMax);
  const nomMid = vAdd(feat.origin, vScale(ax0, midS));
  const nomR = 0.5 * nominalMm;
  const nVerts = nomPos.length / 3;

  // 1. Visual GG fit -> removes any rigid Datum A/B/C rotation/translation cleanly!
  const visGG = fitCylinderToPoints('GG', defPos, nomMid, ax0, nomR, len, false);
  const visOp =
    op === 'GG'
      ? visGG
      : fitCylinderToPoints(op, defPos, visGG.origin, visGG.axis, visGG.radius, len, true);

  // 2. Align deformed mesh rigidly back onto nominal frame (shortest-arc + 1-angle twist removal)
  const unrot = new Float64Array(nVerts * 3);
  let sinSum = 0;
  let cosSum = 0;
  for (let i = 0; i < nVerts; i++) {
    const relVis: Vec3 = [
      defPos[i * 3] - visGG.origin[0],
      defPos[i * 3 + 1] - visGG.origin[1],
      defPos[i * 3 + 2] - visGG.origin[2],
    ];
    const u = rotateVectorBetween(relVis, visGG.axis, ax0);
    unrot[i * 3] = u[0];
    unrot[i * 3 + 1] = u[1];
    unrot[i * 3 + 2] = u[2];

    const r0x = nomPos[i * 3] - nomMid[0];
    const r0y = nomPos[i * 3 + 1] - nomMid[1];
    const r0z = nomPos[i * 3 + 2] - nomMid[2];
    const x0 = r0x * e1_0[0] + r0y * e1_0[1] + r0z * e1_0[2];
    const y0 = r0x * e2_0[0] + r0y * e2_0[1] + r0z * e2_0[2];
    const ux = u[0] * e1_0[0] + u[1] * e1_0[1] + u[2] * e1_0[2];
    const uy = u[0] * e2_0[0] + u[1] * e2_0[1] + u[2] * e2_0[2];
    cosSum += ux * x0 + uy * y0;
    sinSum += ux * y0 - uy * x0;
  }
  const dPhi = Math.atan2(sinSum, cosSum);
  const cP = Math.cos(dPhi);
  const sP = Math.sin(dPhi);

  // 3. Construct exact 1:1 real-mm surface points q_i (zero polygon chord bias, exact ampScale invariance!)
  const realPts = new Float32Array(nVerts * 3);
  const invScale = 1 / Math.max(1e-6, effScale);
  let nomRSum = 0;
  for (let i = 0; i < nVerts; i++) {
    const ux = unrot[i * 3];
    const uy = unrot[i * 3 + 1];
    const uz = unrot[i * 3 + 2];
    const sComp = ux * ax0[0] + uy * ax0[1] + uz * ax0[2];
    const a1 = ux * e1_0[0] + uy * e1_0[1] + uz * e1_0[2];
    const a2 = ux * e2_0[0] + uy * e2_0[1] + uz * e2_0[2];
    const r1 = cP * a1 - sP * a2;
    const r2 = sP * a1 + cP * a2;

    const alX = nomMid[0] + sComp * ax0[0] + r1 * e1_0[0] + r2 * e2_0[0];
    const alY = nomMid[1] + sComp * ax0[1] + r1 * e1_0[1] + r2 * e2_0[1];
    const alZ = nomMid[2] + sComp * ax0[2] + r1 * e1_0[2] + r2 * e2_0[2];

    const nX = nomPos[i * 3];
    const nY = nomPos[i * 3 + 1];
    const nZ = nomPos[i * 3 + 2];
    realPts[i * 3] = nX + (alX - nX) * invScale;
    realPts[i * 3 + 1] = nY + (alY - nY) * invScale;
    realPts[i * 3 + 2] = nZ + (alZ - nZ) * invScale;

    const dnx = nX - nomMid[0];
    const dny = nY - nomMid[1];
    const dnz = nZ - nomMid[2];
    const ns = dnx * ax0[0] + dny * ax0[1] + dnz * ax0[2];
    nomRSum += Math.hypot(dnx - ns * ax0[0], dny - ns * ax0[1], dnz - ns * ax0[2]);
  }
  const exactNomR = nVerts > 0 ? nomRSum / nVerts : nomR;

  const realFit = fitCylinderToPoints(op, realPts, nomMid, ax0, exactNomR, len, false);
  const sizeMm = nominalMm + 2 * (realFit.radius - exactNomR);

  // Project visual origin to exact axial midpoint of visual deformed mesh
  let sMinVis = Infinity,
    sMaxVis = -Infinity;
  for (let i = 0; i < nVerts; i++) {
    const s =
      (defPos[i * 3] - visOp.origin[0]) * visOp.axis[0]
      + (defPos[i * 3 + 1] - visOp.origin[1]) * visOp.axis[1]
      + (defPos[i * 3 + 2] - visOp.origin[2]) * visOp.axis[2];
    if (s < sMinVis) sMinVis = s;
    if (s > sMaxVis) sMaxVis = s;
  }
  const visMid = vAdd(visOp.origin, vScale(visOp.axis, 0.5 * (sMinVis + sMaxVis)));

  return {
    sizeMm,
    formSpanMm: realFit.formSpan,
    visualGeom: {
      kind: 'cylinder',
      origin: visMid,
      axis: visOp.axis,
      radius: Math.max(0.25, visOp.radius),
      length: Math.max(1, sMaxVis - sMinVis),
      contactPoints: visOp.contactPoints,
    },
  };
}

/* ==================== GLOBAL OPERATORS: SPHERE (GG / GX / GN / GC) ==================== */

interface SphereFit {
  center: Vec3;
  radius: number;
  formSpan: number;
  contactPoints: Vec3[];
}

function fitSphereToPoints(
  op: GlobalSizeOp,
  allPts: Float32Array,
  initCenter: Vec3,
  initRadius: number,
  wantContacts: boolean,
): SphereFit {
  const pts = subsamplePositions(allPts, 320);
  const nSub = pts.length / 3;
  const nAll = allPts.length / 3;

  // Step 1: Gauss-Newton L2 sphere fit
  let cx = initCenter[0],
    cy = initCenter[1],
    cz = initCenter[2],
    R = initRadius;

  for (let iter = 0; iter < 8; iter++) {
    const H = Array.from({ length: 4 }, () => new Array<number>(4).fill(0));
    const g = new Array<number>(4).fill(0);
    for (let i = 0; i < nSub; i++) {
      const dx = pts[i * 3] - cx;
      const dy = pts[i * 3 + 1] - cy;
      const dz = pts[i * 3 + 2] - cz;
      const r = Math.hypot(dx, dy, dz);
      if (r < 1e-8) continue;
      const res = r - R;
      const J = [-dx / r, -dy / r, -dz / r, -1];
      for (let p = 0; p < 4; p++) {
        g[p] -= J[p] * res;
        for (let q = p; q < 4; q++) H[p][q] += J[p] * J[q];
      }
    }
    for (let p = 0; p < 4; p++) {
      H[p][p] += 1e-9;
      for (let q = 0; q < p; q++) H[p][q] = H[q][p];
    }
    const d = solveLinearSystem(H, g);
    if (!d) break;
    cx += d[0];
    cy += d[1];
    cz += d[2];
    R += d[3];
    if (Math.hypot(d[0], d[1], d[2], d[3]) < 1e-8) break;
  }

  let bestC: Vec3 = [cx, cy, cz];
  if (op !== 'GG') {
    const evalExt = (c: number[]) => {
      let rMin = Infinity,
        rMax = -Infinity;
      for (let i = 0; i < nSub; i++) {
        const r = Math.hypot(pts[i * 3] - c[0], pts[i * 3 + 1] - c[1], pts[i * 3 + 2] - c[2]);
        if (r < rMin) rMin = r;
        if (r > rMax) rMax = r;
      }
      return { rMin, rMax };
    };
    const e0 = evalExt(bestC);
    const spread = Math.max(1e-4, e0.rMax - e0.rMin);
    const obj = (c: number[]) => {
      const { rMin, rMax } = evalExt(c);
      if (op === 'GX') return -rMin;
      if (op === 'GN') return rMax;
      return rMax - rMin;
    };
    const s = Math.max(1e-4, spread * 1.1);
    const r1 = nelderMeadMinimize(obj, bestC, [s, s, s], 75);
    const r2 = nelderMeadMinimize(obj, r1.x, [s * 0.14, s * 0.14, s * 0.14], 55);
    const opt = r2.val <= r1.val ? r2.x : r1.x;
    bestC = [opt[0], opt[1], opt[2]];
  }

  const radii = new Float64Array(nAll);
  let rMin = Infinity,
    rMax = -Infinity,
    rSum = 0;
  for (let i = 0; i < nAll; i++) {
    const r = Math.hypot(
      allPts[i * 3] - bestC[0],
      allPts[i * 3 + 1] - bestC[1],
      allPts[i * 3 + 2] - bestC[2],
    );
    radii[i] = r;
    rSum += r;
    if (r < rMin) rMin = r;
    if (r > rMax) rMax = r;
  }

  const finalR =
    op === 'GG'
      ? rSum / Math.max(1, nAll)
      : op === 'GX'
        ? rMin
        : op === 'GN'
          ? rMax
          : 0.5 * (rMin + rMax);

  let contactPoints: Vec3[] = [];
  if (wantContacts && op !== 'GG') {
    const band = Math.max(1e-4, (rMax - rMin) * 0.045);
    const minSep = Math.max(0.4, initRadius * 0.35);
    if (op === 'GX') {
      contactPoints = collectDistinctContacts(allPts, radii, rMin, band, minSep, 5);
    } else if (op === 'GN') {
      contactPoints = collectDistinctContacts(allPts, radii, rMax, band, minSep, 5);
    } else {
      contactPoints = [
        ...collectDistinctContacts(allPts, radii, rMax, band, minSep, 3),
        ...collectDistinctContacts(allPts, radii, rMin, band, minSep, 3),
      ];
    }
  }

  return {
    center: bestC,
    radius: finalR,
    formSpan: Math.max(0, rMax - rMin),
    contactPoints,
  };
}

function solveSphereGlobalSize(
  op: GlobalSizeOp,
  feat: CadFeature,
  nomPos: Float32Array,
  defPos: Float32Array,
  effScale: number,
  nominalMm: number,
): { sizeMm: number; formSpanMm: number; visualGeom: SizeAssociatedGeometry } {
  const nomR = 0.5 * nominalMm;
  const nVerts = nomPos.length / 3;
  const visGG = fitSphereToPoints('GG', defPos, feat.origin, nomR, false);
  const visOp =
    op === 'GG' ? visGG : fitSphereToPoints(op, defPos, visGG.center, visGG.radius, true);

  const shift = vSub(visGG.center, feat.origin);
  const invScale = 1 / Math.max(1e-6, effScale);
  const realPts = new Float32Array(nVerts * 3);
  let nomRSum = 0;
  for (let i = 0; i < nVerts; i++) {
    const nX = nomPos[i * 3];
    const nY = nomPos[i * 3 + 1];
    const nZ = nomPos[i * 3 + 2];
    const alX = defPos[i * 3] - shift[0];
    const alY = defPos[i * 3 + 1] - shift[1];
    const alZ = defPos[i * 3 + 2] - shift[2];
    realPts[i * 3] = nX + (alX - nX) * invScale;
    realPts[i * 3 + 1] = nY + (alY - nY) * invScale;
    realPts[i * 3 + 2] = nZ + (alZ - nZ) * invScale;
    nomRSum += Math.hypot(nX - feat.origin[0], nY - feat.origin[1], nZ - feat.origin[2]);
  }
  const exactNomR = nVerts > 0 ? nomRSum / nVerts : nomR;
  const realFit = fitSphereToPoints(op, realPts, feat.origin, exactNomR, false);
  const sizeMm = nominalMm + 2 * (realFit.radius - exactNomR);

  return {
    sizeMm,
    formSpanMm: realFit.formSpan,
    visualGeom: {
      kind: 'sphere',
      center: visOp.center,
      radius: Math.max(0.25, visOp.radius),
      contactPoints: visOp.contactPoints,
    },
  };
}

/* ==================== GLOBAL OPERATORS: PARALLEL PLANES (GG / GX / GN / GC) ==================== */

interface ParallelPlanesFit {
  normal: Vec3;
  c1: number;
  c2: number;
  separation: number;
  formSpan: number;
  contactPoints: Vec3[];
}

function fitParallelPlanesToPoints(
  op: GlobalSizeOp,
  all1: Float32Array,
  all2: Float32Array,
  initSepDir: Vec3,
  wantContacts: boolean,
): ParallelPlanesFit {
  const p1 = subsamplePositions(all1, 240);
  const p2 = subsamplePositions(all2, 240);
  const n1 = p1.length / 3;
  const n2 = p2.length / 3;
  const nAll1 = all1.length / 3;
  const nAll2 = all2.length / 3;

  // Step 1: Analytical pooled-covariance L2 normal (exact global GG optimum!)
  let m1x = 0, m1y = 0, m1z = 0;
  for (let i = 0; i < nAll1; i++) {
    m1x += all1[i * 3];
    m1y += all1[i * 3 + 1];
    m1z += all1[i * 3 + 2];
  }
  if (nAll1 > 0) {
    m1x /= nAll1;
    m1y /= nAll1;
    m1z /= nAll1;
  }

  let m2x = 0, m2y = 0, m2z = 0;
  for (let i = 0; i < nAll2; i++) {
    m2x += all2[i * 3];
    m2y += all2[i * 3 + 1];
    m2z += all2[i * 3 + 2];
  }
  if (nAll2 > 0) {
    m2x /= nAll2;
    m2y /= nAll2;
    m2z /= nAll2;
  }

  const cov = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  const accumCov = (arr: Float32Array, cnt: number, mx: number, my: number, mz: number) => {
    for (let i = 0; i < cnt; i++) {
      const dx = arr[i * 3] - mx;
      const dy = arr[i * 3 + 1] - my;
      const dz = arr[i * 3 + 2] - mz;
      cov[0][0] += dx * dx;
      cov[0][1] += dx * dy;
      cov[0][2] += dx * dz;
      cov[1][1] += dy * dy;
      cov[1][2] += dy * dz;
      cov[2][2] += dz * dz;
    }
  };
  accumCov(all1, nAll1, m1x, m1y, m1z);
  accumCov(all2, nAll2, m2x, m2y, m2z);
  cov[1][0] = cov[0][1];
  cov[2][0] = cov[0][2];
  cov[2][1] = cov[1][2];

  let ggN = smallestEigenvector3x3(cov);
  if (vDot(ggN, initSepDir) < 0) ggN = [-ggN[0], -ggN[1], -ggN[2]];

  let optN: Vec3 = ggN;
  if (op !== 'GG') {
    const [e1, e2] = orthoBasis(ggN);
    const evalSpan = (a: number, b: number) => {
      const n = vUnit([
        ggN[0] + a * e1[0] + b * e2[0],
        ggN[1] + a * e1[1] + b * e2[1],
        ggN[2] + a * e1[2] + b * e2[2],
      ]);
      let s1Min = Infinity, s1Max = -Infinity;
      for (let i = 0; i < n1; i++) {
        const s = p1[i * 3] * n[0] + p1[i * 3 + 1] * n[1] + p1[i * 3 + 2] * n[2];
        if (s < s1Min) s1Min = s;
        if (s > s1Max) s1Max = s;
      }
      let s2Min = Infinity, s2Max = -Infinity;
      for (let i = 0; i < n2; i++) {
        const s = p2[i * 3] * n[0] + p2[i * 3 + 1] * n[1] + p2[i * 3 + 2] * n[2];
        if (s < s2Min) s2Min = s;
        if (s > s2Max) s2Max = s;
      }
      return { n, s1Min, s1Max, s2Min, s2Max };
    };

    // Estimate planar radius to scale angular simplex step cleanly
    let maxR = 1;
    for (let i = 0; i < n1; i++) {
      const r = Math.hypot(p1[i * 3] - m1x, p1[i * 3 + 1] - m1y, p1[i * 3 + 2] - m1z);
      if (r > maxR) maxR = r;
    }
    const base = evalSpan(0, 0);
    const spread = Math.max(1e-4, base.s1Max - base.s1Min, base.s2Max - base.s2Min);
    const angStep = Math.max(1e-5, Math.min(0.18, (spread * 2.4) / maxR));

    const obj = (ab: number[]) => {
      const { s1Min, s1Max, s2Min, s2Max } = evalSpan(ab[0], ab[1]);
      if (op === 'GX') return -(s1Min - s2Max); // maximize inscribed distance
      if (op === 'GN') return s1Max - s2Min; // minimize circumscribed distance
      return Math.max(s1Max - s1Min, s2Max - s2Min); // GC minimax simultaneous flatness
    };

    const r1 = nelderMeadMinimize(obj, [0, 0], [angStep, angStep], 70);
    const r2 = nelderMeadMinimize(obj, r1.x, [angStep * 0.14, angStep * 0.14], 55);
    const bestAB = r2.val <= r1.val ? r2.x : r1.x;
    optN = evalSpan(bestAB[0], bestAB[1]).n;
  }

  // Exact evaluation over ALL vertices of both opposing planes
  const s1Arr = new Float64Array(nAll1);
  let s1Min = Infinity, s1Max = -Infinity, s1Sum = 0;
  for (let i = 0; i < nAll1; i++) {
    const s = all1[i * 3] * optN[0] + all1[i * 3 + 1] * optN[1] + all1[i * 3 + 2] * optN[2];
    s1Arr[i] = s;
    s1Sum += s;
    if (s < s1Min) s1Min = s;
    if (s > s1Max) s1Max = s;
  }
  const s2Arr = new Float64Array(nAll2);
  let s2Min = Infinity, s2Max = -Infinity, s2Sum = 0;
  for (let i = 0; i < nAll2; i++) {
    const s = all2[i * 3] * optN[0] + all2[i * 3 + 1] * optN[1] + all2[i * 3 + 2] * optN[2];
    s2Arr[i] = s;
    s2Sum += s;
    if (s < s2Min) s2Min = s;
    if (s > s2Max) s2Max = s;
  }

  const c1 =
    op === 'GG'
      ? s1Sum / Math.max(1, nAll1)
      : op === 'GX'
        ? s1Min
        : op === 'GN'
          ? s1Max
          : 0.5 * (s1Min + s1Max);
  const c2 =
    op === 'GG'
      ? s2Sum / Math.max(1, nAll2)
      : op === 'GX'
        ? s2Max
        : op === 'GN'
          ? s2Min
          : 0.5 * (s2Min + s2Max);

  const formSpan = Math.max(s1Max - s1Min, s2Max - s2Min);

  let contactPoints: Vec3[] = [];
  if (wantContacts && op !== 'GG') {
    const band = Math.max(1e-4, formSpan * 0.05);
    const minSep = 0.8;
    if (op === 'GX') {
      contactPoints = [
        ...collectDistinctContacts(all1, s1Arr, s1Min, band, minSep, 3),
        ...collectDistinctContacts(all2, s2Arr, s2Max, band, minSep, 3),
      ];
    } else if (op === 'GN') {
      contactPoints = [
        ...collectDistinctContacts(all1, s1Arr, s1Max, band, minSep, 3),
        ...collectDistinctContacts(all2, s2Arr, s2Min, band, minSep, 3),
      ];
    } else {
      contactPoints = [
        ...collectDistinctContacts(all1, s1Arr, s1Max, band, minSep, 2),
        ...collectDistinctContacts(all1, s1Arr, s1Min, band, minSep, 2),
        ...collectDistinctContacts(all2, s2Arr, s2Max, band, minSep, 2),
        ...collectDistinctContacts(all2, s2Arr, s2Min, band, minSep, 2),
      ];
    }
  }

  return {
    normal: optN,
    c1,
    c2,
    separation: c1 - c2,
    formSpan,
    contactPoints,
  };
}

function solveParallelPlanesGlobalSize(
  op: GlobalSizeOp,
  feat1: CadFeature,
  feat2: CadFeature,
  nomPos1: Float32Array,
  defPos1: Float32Array,
  nomPos2: Float32Array,
  defPos2: Float32Array,
  effScale: number,
  nominalMm: number,
): { sizeMm: number; formSpanMm: number; visualGeom: SizeAssociatedGeometry } {
  const nNom = vUnit(feat1.axis);
  const signedSep = vDot(vSub(feat1.origin, feat2.origin), nNom);
  const sepDir: Vec3 = signedSep >= 0 ? nNom : [-nNom[0], -nNom[1], -nNom[2]];
  const [e1_0, e2_0] = orthoBasis(sepDir);

  const visGG = fitParallelPlanesToPoints('GG', defPos1, defPos2, sepDir, false);
  const visOp =
    op === 'GG' ? visGG : fitParallelPlanesToPoints(op, defPos1, defPos2, visGG.normal, true);

  // Align deformed pair rigidly back onto nominal sepDir + remove in-plane twist before un-scaling
  const nomMid: Vec3 = [
    0.5 * (feat1.origin[0] + feat2.origin[0]),
    0.5 * (feat1.origin[1] + feat2.origin[1]),
    0.5 * (feat1.origin[2] + feat2.origin[2]),
  ];
  const avgPt = (arr: Float32Array): Vec3 => {
    const n = arr.length / 3;
    let x = 0, y = 0, z = 0;
    for (let i = 0; i < n; i++) {
      x += arr[i * 3];
      y += arr[i * 3 + 1];
      z += arr[i * 3 + 2];
    }
    return n > 0 ? [x / n, y / n, z / n] : [0, 0, 0];
  };
  const m1Vis = avgPt(defPos1);
  const m2Vis = avgPt(defPos2);
  const visMid: Vec3 = [
    0.5 * (m1Vis[0] + m2Vis[0]),
    0.5 * (m1Vis[1] + m2Vis[1]),
    0.5 * (m1Vis[2] + m2Vis[2]),
  ];

  // Compute ONE shared rigid-body in-plane twist angle across both faces
  const unrotFace = (def: Float32Array): Float64Array => {
    const n = def.length / 3;
    const uArr = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) {
      const rel: Vec3 = [
        def[i * 3] - visMid[0],
        def[i * 3 + 1] - visMid[1],
        def[i * 3 + 2] - visMid[2],
      ];
      const u = rotateVectorBetween(rel, visGG.normal, sepDir);
      uArr[i * 3] = u[0];
      uArr[i * 3 + 1] = u[1];
      uArr[i * 3 + 2] = u[2];
    }
    return uArr;
  };
  const unrot1 = unrotFace(defPos1);
  const unrot2 = unrotFace(defPos2);
  let cosS = 0;
  let sinS = 0;
  const accumTwist = (nom: Float32Array, unrot: Float64Array) => {
    const n = nom.length / 3;
    for (let i = 0; i < n; i++) {
      const r0x = nom[i * 3] - nomMid[0];
      const r0y = nom[i * 3 + 1] - nomMid[1];
      const r0z = nom[i * 3 + 2] - nomMid[2];
      const x0 = r0x * e1_0[0] + r0y * e1_0[1] + r0z * e1_0[2];
      const y0 = r0x * e2_0[0] + r0y * e2_0[1] + r0z * e2_0[2];
      const ux = unrot[i * 3] * e1_0[0] + unrot[i * 3 + 1] * e1_0[1] + unrot[i * 3 + 2] * e1_0[2];
      const uy = unrot[i * 3] * e2_0[0] + unrot[i * 3 + 1] * e2_0[1] + unrot[i * 3 + 2] * e2_0[2];
      cosS += ux * x0 + uy * y0;
      sinS += ux * y0 - uy * x0;
    }
  };
  accumTwist(nomPos1, unrot1);
  accumTwist(nomPos2, unrot2);
  const dPhi = Math.atan2(sinS, cosS);
  const cP = Math.cos(dPhi);
  const sP = Math.sin(dPhi);
  const invS = 1 / Math.max(1e-6, effScale);

  const unscaleFace = (nom: Float32Array, unrot: Float64Array): Float32Array => {
    const n = nom.length / 3;
    const out = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const ux = unrot[i * 3], uy = unrot[i * 3 + 1], uz = unrot[i * 3 + 2];
      const sComp = ux * sepDir[0] + uy * sepDir[1] + uz * sepDir[2];
      const a1 = ux * e1_0[0] + uy * e1_0[1] + uz * e1_0[2];
      const a2 = ux * e2_0[0] + uy * e2_0[1] + uz * e2_0[2];
      const r1 = cP * a1 - sP * a2;
      const r2 = sP * a1 + cP * a2;
      const alX = nomMid[0] + sComp * sepDir[0] + r1 * e1_0[0] + r2 * e2_0[0];
      const alY = nomMid[1] + sComp * sepDir[1] + r1 * e1_0[1] + r2 * e2_0[1];
      const alZ = nomMid[2] + sComp * sepDir[2] + r1 * e1_0[2] + r2 * e2_0[2];
      out[i * 3] = nom[i * 3] + (alX - nom[i * 3]) * invS;
      out[i * 3 + 1] = nom[i * 3 + 1] + (alY - nom[i * 3 + 1]) * invS;
      out[i * 3 + 2] = nom[i * 3 + 2] + (alZ - nom[i * 3 + 2]) * invS;
    }
    return out;
  };

  const real1 = unscaleFace(nomPos1, unrot1);
  const real2 = unscaleFace(nomPos2, unrot2);
  const realFit = fitParallelPlanesToPoints(op, real1, real2, sepDir, false);
  const nomSep = Math.abs(vDot(vSub(feat1.origin, feat2.origin), sepDir));
  const sizeMm = nominalMm + (realFit.separation - nomSep);

  // Project visual face centroids onto associated planes 1 and 2 for clean 3D plate anchoring
  const projOntoPlane = (pt: Vec3, n: Vec3, c: number): Vec3 => {
    const cur = vDot(pt, n);
    return vAdd(pt, vScale(n, c - cur));
  };
  const origin1 = projOntoPlane(m1Vis, visOp.normal, visOp.c1);
  const origin2 = projOntoPlane(m2Vis, visOp.normal, visOp.c2);

  return {
    sizeMm,
    formSpanMm: realFit.formSpan,
    visualGeom: {
      kind: 'parallel_planes',
      normal: visOp.normal,
      origin1,
      origin2,
      contactPoints: visOp.contactPoints,
    },
  };
}

/* ==================== UNIFIED ISO 14405-1 MEASUREMENT ENTRY POINT ==================== */

/**
 * Evaluate DIN EN ISO 14405-1 linear size specifications for ANY supported operator:
 * - `(LP)` Local Two-Point Size (differential ray-triangle probing, zero chord bias)
 * - `(GG)` Gaussian Least-Squares Global Size
 * - `(GX)` Maximum Inscribed Global Size
 * - `(GN)` Minimum Circumscribed Global Size
 * - `(GC)` Minimax / Chebyshev Global Size
 * - `Ⓔ` Envelope Requirement (Taylor Principle: MMS mating envelope + LMS two-point)
 */
export function measureSizeTolerance(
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
  const eps = 1.5e-4;

  // Determine whether this Feature of Size is internal (bore / slot) or external (shaft / thickness)
  let isInternal = feat.isInternal;
  let feat2: CadFeature | undefined;
  if (spec.kind === 'parallel_planes' && spec.secondaryTargetId) {
    feat2 = model.features.find((f) => f.id === spec.secondaryTargetId);
    if (!feat2 || !feat2.mesh) return null;
    const n1 = vUnit(feat.axis);
    isInternal = vDot(vSub(feat.origin, feat2.origin), n1) < 0;
  }

  // --- STEP 1: Compute Local Two-Point (LP) samples (always evaluated for LP, E, and diagnostics!) ---
  const samples: TwoPointSample[] = [];
  const effScale = Math.max(
    1e-6,
    effectiveVisScales.get(feat.id)
      ?? (feat2 ? effectiveVisScales.get(feat2.id) : undefined)
      ?? fallbackVisualScale,
  );

  if (spec.kind === 'cylinder_diameter' && feat.type === 'cylinder') {
    const nomPos = feat.mesh.positions;
    const defPos = deformedPositions.get(feat.id) ?? nomPos;
    const idx = feat.mesh.indices;

    const axNom = vUnit(feat.axis);
    const len = Math.max(1e-3, feat.axialMax - feat.axialMin);
    const midS = 0.5 * (feat.axialMin + feat.axialMax);
    const nomMid = vAdd(feat.origin, vScale(axNom, midS));
    const nVerts = nomPos.length / 3;

    const nSlices = 7;
    const sliceU: number[] = [];
    const defCenters: Vec3[] = [];

    for (let k = 0; k < nSlices; k++) {
      const u = 0.08 + (k / (nSlices - 1)) * 0.84;
      sliceU.push(u);
      const sTarget = feat.axialMin + u * len;
      const band = Math.max(0.08 * len, 0.25);
      let dx = 0, dy = 0, dz = 0, cnt = 0;
      for (let i = 0; i < nVerts; i++) {
        const px = nomPos[i * 3] - feat.origin[0];
        const py = nomPos[i * 3 + 1] - feat.origin[1];
        const pz = nomPos[i * 3 + 2] - feat.origin[2];
        const s = px * axNom[0] + py * axNom[1] + pz * axNom[2];
        if (Math.abs(s - sTarget) <= band) {
          dx += defPos[i * 3];
          dy += defPos[i * 3 + 1];
          dz += defPos[i * 3 + 2];
          cnt++;
        }
      }
      if (cnt > 0) defCenters.push([dx / cnt, dy / cnt, dz / cnt]);
      else defCenters.push(vAdd(feat.origin, vScale(axNom, sTarget)));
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
        samples.push({
          p1: hDef1.point,
          p2: hDef2.point,
          sizeMm,
          devMm: sizeMm - spec.nominalMm,
          inTol: sizeMm >= lowerLimitMm - eps && sizeMm <= upperLimitMm + eps,
        });
      }
    }
  } else if (spec.kind === 'sphere_diameter' && feat.type === 'sphere') {
    const nomPos = feat.mesh.positions;
    const defPos = deformedPositions.get(feat.id) ?? nomPos;
    const idx = feat.mesh.indices;

    const nVerts = nomPos.length / 3;
    let dx = 0, dy = 0, dz = 0;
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

    const nDirs = 26;
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    for (let k = 0; k < nDirs; k++) {
      const z = (k + 0.5) / nDirs;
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
  } else if (spec.kind === 'parallel_planes' && feat.type === 'plane' && feat2 && feat2.mesh) {
    const nomPos1 = feat.mesh.positions;
    const defPos1 = deformedPositions.get(feat.id) ?? nomPos1;
    const idx1 = feat.mesh.indices;

    const nomPos2 = feat2.mesh.positions;
    const defPos2 = deformedPositions.get(feat2.id) ?? nomPos2;
    const idx2 = feat2.mesh.indices;

    const nNom = vUnit(feat.axis);
    const [e1, e2] = orthoBasis(nNom);
    const signedSep = vDot(vSub(feat.origin, feat2.origin), nNom);
    const sepDir: Vec3 = signedSep >= 0 ? nNom : [-nNom[0], -nNom[1], -nNom[2]];

    const midOrigin: Vec3 = [
      0.5 * (feat.origin[0] + feat2.origin[0]),
      0.5 * (feat.origin[1] + feat2.origin[1]),
      0.5 * (feat.origin[2] + feat2.origin[2]),
    ];

    const bounds2D = (pos: Float32Array) => {
      let uMin = Infinity, uMax = -Infinity, vMin = Infinity, vMax = -Infinity;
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

  const step = Math.max(1, Math.floor(samples.length / 6));
  const repSamples: TwoPointSample[] = [];
  for (let i = 0; i < samples.length && repSamples.length < 6; i += step) {
    repSamples.push(samples[i]);
  }

  // --- STEP 2: Operator-specific evaluation (LP vs GG/GX/GN/GC vs Envelope E) ---
  if (spec.operator === 'LP') {
    const maxHalfDev = Math.max(
      Math.abs(minSample.devMm - midDevMm),
      Math.abs(maxSample.devMm - midDevMm),
    );
    const utilizationRatio = clamp(maxHalfDev / (0.5 * tolBand), 0, 2);
    const inTolerance =
      minSample.sizeMm >= lowerLimitMm - eps && maxSample.sizeMm <= upperLimitMm + eps;

    return {
      specId: spec.id,
      targetId: spec.targetId,
      secondaryTargetId: spec.secondaryTargetId ?? null,
      kind: spec.kind,
      operator: 'LP',
      isInternal,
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

  // Global associated element solver for GG, GX, GN, GC, or E's MMS mating envelope!
  const globalOp: GlobalSizeOp =
    spec.operator === 'E' ? (isInternal ? 'GX' : 'GN') : spec.operator;

  let globalRes: { sizeMm: number; formSpanMm: number; visualGeom: SizeAssociatedGeometry } | null = null;
  if (spec.kind === 'cylinder_diameter' && feat.type === 'cylinder') {
    const nomPos = feat.mesh.positions;
    const defPos = deformedPositions.get(feat.id) ?? nomPos;
    globalRes = solveCylinderGlobalSize(globalOp, feat, nomPos, defPos, effScale, spec.nominalMm);
  } else if (spec.kind === 'sphere_diameter' && feat.type === 'sphere') {
    const nomPos = feat.mesh.positions;
    const defPos = deformedPositions.get(feat.id) ?? nomPos;
    globalRes = solveSphereGlobalSize(globalOp, feat, nomPos, defPos, effScale, spec.nominalMm);
  } else if (spec.kind === 'parallel_planes' && feat.type === 'plane' && feat2 && feat2.mesh) {
    const nomPos1 = feat.mesh.positions;
    const defPos1 = deformedPositions.get(feat.id) ?? nomPos1;
    const nomPos2 = feat2.mesh.positions;
    const defPos2 = deformedPositions.get(feat2.id) ?? nomPos2;
    globalRes = solveParallelPlanesGlobalSize(
      globalOp,
      feat,
      feat2,
      nomPos1,
      defPos1,
      nomPos2,
      defPos2,
      effScale,
      spec.nominalMm,
    );
  }

  if (!globalRes) return null;

  if (spec.operator === 'E') {
    // Taylor Principle (DIN EN ISO 14405-1 §3.7):
    // External (shaft/plate): GN <= upperLimitMm (MMS envelope) AND LP_min >= lowerLimitMm (LMS)
    // Internal (bore/slot):   GX >= lowerLimitMm (MMS envelope) AND LP_max <= upperLimitMm (LMS)
    const envSize = globalRes.sizeMm;
    const envelopeOk = isInternal
      ? envSize >= lowerLimitMm - eps
      : envSize <= upperLimitMm + eps;
    const lmsOk = isInternal
      ? maxSample.sizeMm <= upperLimitMm + eps
      : minSample.sizeMm >= lowerLimitMm - eps;
    const inTolerance = envelopeOk && lmsOk;

    const spanFromLower = isInternal
      ? Math.max(0, maxSample.sizeMm - envSize)
      : Math.max(0, envSize - minSample.sizeMm);
    const maxBoundUtil = Math.max(
      Math.abs(envSize - spec.nominalMm - midDevMm) / (0.5 * tolBand),
      Math.abs((isInternal ? maxSample.devMm : minSample.devMm) - midDevMm) / (0.5 * tolBand),
      spanFromLower / tolBand,
    );

    return {
      specId: spec.id,
      targetId: spec.targetId,
      secondaryTargetId: spec.secondaryTargetId ?? null,
      kind: spec.kind,
      operator: 'E',
      isInternal,
      nominalMm: spec.nominalMm,
      lowerLimitMm,
      upperLimitMm,
      minSizeMm: minSample.sizeMm,
      maxSizeMm: maxSample.sizeMm,
      minSample,
      maxSample,
      samples: repSamples,
      evaluatedSizeMm: envSize,
      envelopeSizeMm: envSize,
      envelopeOperator: isInternal ? 'GX' : 'GN',
      envelopeOk,
      lmsOk,
      formSpanMm: globalRes.formSpanMm,
      associatedGeom: globalRes.visualGeom,
      utilizationRatio: clamp(maxBoundUtil, 0, 2),
      inTolerance,
    };
  }

  // Global direct size operators: GG, GX, GN, GC
  const evalSize = globalRes.sizeMm;
  const evalDev = evalSize - spec.nominalMm;
  const inTolerance = evalSize >= lowerLimitMm - eps && evalSize <= upperLimitMm + eps;
  const utilizationRatio = clamp(Math.abs(evalDev - midDevMm) / (0.5 * tolBand), 0, 2);

  return {
    specId: spec.id,
    targetId: spec.targetId,
    secondaryTargetId: spec.secondaryTargetId ?? null,
    kind: spec.kind,
    operator: spec.operator,
    isInternal,
    nominalMm: spec.nominalMm,
    lowerLimitMm,
    upperLimitMm,
    minSizeMm: minSample.sizeMm,
    maxSizeMm: maxSample.sizeMm,
    minSample,
    maxSample,
    samples: repSamples,
    evaluatedSizeMm: evalSize,
    formSpanMm: globalRes.formSpanMm,
    associatedGeom: globalRes.visualGeom,
    utilizationRatio,
    inTolerance,
  };
}

/** Backwards-compatible alias for `measureSizeTolerance` (supports LP and all ISO 14405-1 operators). */
export const measureTwoPointSize = measureSizeTolerance;
