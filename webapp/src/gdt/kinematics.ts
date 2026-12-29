import type { CadFeature, CadModel, Vec3 } from '../cad/types';
import {
  clamp,
  orthoBasis,
  rotateAroundAxis,
  rotateVectorBetween,
  vAdd,
  vCross,
  vDot,
  vNorm,
  vScale,
  vSub,
  vUnit,
} from '../cad/vec3';
import { usesDiameterZone } from './dinSymbols';
import {
  DEFAULT_DATUM_ASSOCIATION,
  type AssociatedAxisDatum,
  type AssociatedPlaneDatum,
  type AssocDrfContext,
  type DatumAssociationMap,
  type DatumAssociationType,
  type DatumLabel,
  type DatumMap,
  type DeformState,
  type SizeOperator,
  type SizeToleranceSpec,
  type ToleranceSpec,
  type ToleranceType,
  type ToleranceZoneFrame,
} from './types';

/** Default general geometric deviation (ISO 2768-mK / ISO 22081 Allgemeinabweichung) in mm. */
export const DEFAULT_GENERAL_DEV_MM = 0.06;

/** Target peak utilization at 100% strength: touches both tolerance bounds cleanly while staying strictly < 1.0 inside the zone. */
const FULL_ZONE_UTIL = 0.996;
const FULL_AXIS_UTIL = 0.995;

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

export interface FeatureLimits {
  formMm: number;
  oriMm: number;
  axisMm: number;
  locMm: number;
  freeMm: number;
  hasExplicitTol: boolean;
  hasFormTol: boolean;
  hasOriTol: boolean;
  hasLocTol: boolean;
  hasAny: boolean;
  isPrimaryDatum: boolean;
  governingKind: 'location' | 'orientation' | 'form' | 'free';
  governingRefDatums: DatumLabel[];
}

export interface DeformedFaceResult {
  positions: Float32Array;
  maxNormalDispMm: number;
  maxFormSpanMm: number;
  maxRadialDispMm: number;
  utilizationRatio: number;
  isFreeDeform?: boolean;
  /** Floating mean origin/axis of the deformed feature (used to float form-only zones & track DRF). */
  floatingOrigin?: Vec3;
  floatingAxis?: Vec3;
  /** Actual visual displacement scale applied (equals visualScale for toleranced faces; safely capped for free faces at extreme ampScale). */
  effectiveVisualScale?: number;
  /** Mean radial shift in mm induced by an active ISO 14405-1 cylinder/sphere size tolerance (LP). */
  meanRadiusShiftMm?: number;
  /** Mean normal shift in mm induced by an active ISO 14405-1 parallel-plane size tolerance (LP). */
  meanNormalShiftMm?: number;
}

/** Exact analytical cone taper geometry derived from nominal mesh vertices via linear least-squares regression. */
export interface ConeTaperGeometry {
  ax0: Vec3;
  midS: number;
  len: number;
  nomMid: Vec3;
  rMid: number;
  /** Exact linear taper rate dr/ds along +ax0. */
  slopeR: number;
  /** Exact nominal radius at s = axialMin. */
  rBot: number;
  /** Exact nominal radius at s = axialMax. */
  rTop: number;
  /** Exact cos(halfAngle) = 1 / sqrt(1 + slopeR^2). */
  cosA: number;
  /** Exact |sin(halfAngle)| = |slopeR| * cosA. */
  sinA: number;
}

export interface ConeShellSegment {
  rBot: number;
  rTop: number;
  /** Axial bounds relative to cone midpoint `midS`. */
  sMin: number;
  sMax: number;
}

export interface ConeZoneShells {
  taper: ConeTaperGeometry;
  effVisScale: number;
  halfPerpVisual: number;
  radOffVisual: number;
  outer: ConeShellSegment;
  inner: ConeShellSegment | null;
}

/**
 * Compute exact nominal cone taper r_nom(ds) = rMid + slopeR * ds from mesh vertices.
 * Single source of truth shared by cone deformation, conical tolerance zone rendering,
 * combined envelopes, and ISO 5459 associated cone datums.
 */
export function computeConeTaper(feat: CadFeature): ConeTaperGeometry {
  const ax0 = vUnit(feat.axis);
  const axMin = feat.axialMin;
  const axMax = feat.axialMax;
  const midS = 0.5 * (axMin + axMax);
  const len = Math.max(1e-3, axMax - axMin);
  const nomMid = vAdd(feat.origin, vScale(ax0, midS));

  let rMid = feat.radius ?? 10;
  let slopeR = 0;

  if (feat.mesh && feat.mesh.positions.length >= 9) {
    const src = feat.mesh.positions;
    const ns = src.length / 3;
    const dsArr = new Float64Array(ns);
    const rArr = new Float64Array(ns);
    let sSum = 0;
    let rSum = 0;
    for (let i = 0; i < ns; i++) {
      const rx = src[i * 3] - feat.origin[0];
      const ry = src[i * 3 + 1] - feat.origin[1];
      const rz = src[i * 3 + 2] - feat.origin[2];
      const s = rx * ax0[0] + ry * ax0[1] + rz * ax0[2];
      const px = rx - s * ax0[0];
      const py = ry - s * ax0[1];
      const pz = rz - s * ax0[2];
      const ds = s - midS;
      const r = Math.hypot(px, py, pz);
      dsArr[i] = ds;
      rArr[i] = r;
      sSum += ds;
      rSum += r;
    }
    const sBar = sSum / ns;
    const rBar = rSum / ns;
    let ss = 0;
    let sr = 0;
    for (let i = 0; i < ns; i++) {
      const d = dsArr[i] - sBar;
      ss += d * d;
      sr += d * (rArr[i] - rBar);
    }
    if (ss > 1e-10) {
      slopeR = sr / ss;
      rMid = rBar - slopeR * sBar;
    } else {
      rMid = rBar;
    }
  } else {
    const tanA = Math.tan(((feat.halfAngleDeg ?? 30) * Math.PI) / 180);
    slopeR = -tanA;
    rMid = Math.max(0.5, (feat.radius ?? 10) - 0.5 * len * tanA);
  }

  const halfLen = 0.5 * len;
  const rBot = Math.max(0, rMid - slopeR * halfLen);
  const rTop = Math.max(0, rMid + slopeR * halfLen);
  const cosA = 1 / Math.hypot(1, slopeR);
  const sinA = Math.abs(slopeR) * cosA;

  return { ax0, midS, len, nomMid, rMid, slopeR, rBot, rTop, cosA, sinA };
}

/**
 * Compute coaxial outer & inner conical tolerance shell geometry for perpendicular half-width `halfTolMm`
 * at `visualScale`. Clips the inner shell cleanly at its true apex `r_in(s) = 0` so pointed cones
 * maintain exact parallel half-angles, and returns the exact effective visual scale shared with `deformFaceMesh`.
 */
export function computeConeZoneShells(
  feat: CadFeature,
  halfTolMm: number,
  visualScale: number,
  maxRadFrac = 0.65,
): ConeZoneShells {
  const taper = computeConeTaper(feat);
  const maxR = Math.max(taper.rBot, taper.rTop, 0.5);
  const cosSafe = Math.max(0.15, taper.cosA);
  const maxRadOff = maxR * maxRadFrac;
  const rawRadOff = (halfTolMm * visualScale) / cosSafe;

  let effVisScale = visualScale;
  if (rawRadOff > maxRadOff && rawRadOff > 1e-9 && halfTolMm > 1e-9) {
    effVisScale = (maxRadOff * cosSafe) / halfTolMm;
  }

  const halfPerpVisual = halfTolMm * effVisScale;
  const radOffVisual = halfPerpVisual / cosSafe;
  const halfLen = 0.5 * taper.len;
  const sMinNom = -halfLen;
  const sMaxNom = halfLen;

  const outer: ConeShellSegment = {
    rBot: taper.rBot + radOffVisual,
    rTop: taper.rTop + radOffVisual,
    sMin: sMinNom,
    sMax: sMaxNom,
  };

  const rInBotRaw = taper.rBot - radOffVisual;
  const rInTopRaw = taper.rTop - radOffVisual;
  let inner: ConeShellSegment | null = null;

  if (rInBotRaw >= 0 && rInTopRaw >= 0) {
    inner = { rBot: rInBotRaw, rTop: rInTopRaw, sMin: sMinNom, sMax: sMaxNom };
  } else if ((rInBotRaw > 0 || rInTopRaw > 0) && Math.abs(taper.slopeR) > 1e-8) {
    const sZero = (radOffVisual - taper.rMid) / taper.slopeR;
    const sInMin = rInBotRaw <= 0 ? clamp(sZero, sMinNom, sMaxNom) : sMinNom;
    const sInMax = rInTopRaw <= 0 ? clamp(sZero, sMinNom, sMaxNom) : sMaxNom;
    if (sInMax - sInMin > 1e-3) {
      inner = {
        rBot: Math.max(0, taper.rMid - radOffVisual + taper.slopeR * sInMin),
        rTop: Math.max(0, taper.rMid - radOffVisual + taper.slopeR * sInMax),
        sMin: sInMin,
        sMax: sInMax,
      };
    }
  }

  return { taper, effVisScale, halfPerpVisual, radOffVisual, outer, inner };
}

/** Smooth Blender-style ping-pong phase driver that keeps tolerance zones continuously utilized while sweeping all directions. */
export function getDeformDrive(state: DeformState): DeformDrive {
  if (!state.enabled) {
    return { waveAmp: 0, tiltX: 0, tiltY: 0, bendX: 0, bendY: 0, phaseAngle: 0 };
  }
  const s = clamp(state.strength, 0, 1);
  if (state.playing) {
    const phi = state.phase * Math.PI * 2;
    return {
      waveAmp: s * (0.85 + 0.15 * Math.sin(phi)),
      tiltX: s * Math.cos(phi * 0.5),
      tiltY: s * Math.sin(phi * 0.5 + 0.35),
      bendX: s * Math.cos(phi + 0.4),
      bendY: s * Math.sin(phi - 0.35),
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

const SIZE_OPERATOR_PRIORITY: Record<SizeOperator, number> = {
  E: 6,
  GN: 5,
  GX: 5,
  LP: 4,
  GC: 3,
  GG: 2,
};

/** Find the governing active ISO 14405-1 linear size specification for a given feature (if any). */
export function findActiveSizeSpecForFeature(
  feat: CadFeature,
  sizeTolerances?: SizeToleranceSpec[],
): SizeToleranceSpec | null {
  if (!sizeTolerances || sizeTolerances.length === 0) return null;
  let best: SizeToleranceSpec | null = null;
  let bestPrio = -1;
  let bestBand = Infinity;

  for (const s of sizeTolerances) {
    if (!s.active) continue;
    const matches =
      (s.kind === 'cylinder_diameter' && feat.type === 'cylinder' && s.targetId === feat.id)
      || (s.kind === 'sphere_diameter' && feat.type === 'sphere' && s.targetId === feat.id)
      || (s.kind === 'parallel_planes'
        && feat.type === 'plane'
        && (s.targetId === feat.id || s.secondaryTargetId === feat.id));
    if (!matches) continue;

    const prio = SIZE_OPERATOR_PRIORITY[s.operator] ?? 1;
    const band = Math.max(0, s.upperDevMm - s.lowerDevMm);
    if (prio > bestPrio || (prio === bestPrio && band < bestBand)) {
      best = s;
      bestPrio = prio;
      bestBand = band;
    }
  }
  return best;
}

/** Shared deterministic visual scale cap for cylinder size tolerances (keeps surface & centerline 1:1 aligned). */
function computeCylinderSizeVisScale(
  cyl: CadFeature,
  sizeSpec: SizeToleranceSpec,
  visualScale: number,
): number {
  const cylR = Math.max(1, cyl.radius ?? 8);
  const maxRadMm = Math.max(
    0.5 * Math.abs(sizeSpec.upperDevMm),
    0.5 * Math.abs(sizeSpec.lowerDevMm),
    0.5 * (sizeSpec.upperDevMm - sizeSpec.lowerDevMm),
    1e-6,
  );
  const maxSizeRadVis = Math.max(0.25, cylR * 0.42);
  return maxRadMm * visualScale > maxSizeRadVis ? maxSizeRadVis / maxRadMm : visualScale;
}

interface TaylorEnvelopeBudget {
  /** Mean size deviation from nominal (diameter for cyl/sphere, separation for planes) in real mm. */
  meanSizeDevMm: number;
  /** Remaining radial (or half-separation) clearance to the ideal MMS envelope in real mm. */
  clearMmsHalfMm: number;
  /** Remaining radial (or half-separation) clearance to the LMS two-point boundary in real mm. */
  clearLmsHalfMm: number;
  /** Form half-amplitude (radius for cyl/sphere, half-flatness for planes) in real mm. */
  formHalfMm: number;
  /** Centerline bend radial budget (only for cylinders) in real mm — tightens smoothly to 0 at MMS! */
  bendRadMm: number;
}

/**
 * Compute synchronized ISO 14405-1 Ⓔ (Hüllbedingung / Taylor Principle) budgets:
 * - As actual size approaches MMS (d_max external / d_min internal), form + centerline bend tighten smoothly to 0!
 * - As actual size moves toward LMS, form & bend open up strictly inside the remaining MMS envelope clearance
 *   while all local two-point sizes stay strictly inside the LMS boundary.
 */
function computeTaylorBudget(
  sizeSpec: SizeToleranceSpec,
  isInternal: boolean,
  sStrength: number,
  drive: DeformDrive,
  seed: number,
  hasAxisBend: boolean,
  explicitFormHalfCapMm?: number,
): TaylorEnvelopeBudget {
  const midDevMm = 0.5 * (sizeSpec.lowerDevMm + sizeSpec.upperDevMm);
  const halfBandMm = 0.5 * (sizeSpec.upperDevMm - sizeSpec.lowerDevMm);
  const halfUnit = 0.5 * halfBandMm * sStrength; // radius half-band for diameters; half of halfBand for planes uses factor 2 below
  const lambda = 0.5 * (1 + Math.sin(drive.phaseAngle + seed * 0.4 + 0.35)); // 0 = LMS side, 1 = MMS side
  // Sweep u ∈ [-0.35, +0.97]: at u=+0.97 reaches ~98.5% MMS (perfect form!); at u=-0.35 shows rich bend+lobing touching LMS!
  const u = -0.35 + 1.32 * lambda;

  const meanSizeDevMm = (midDevMm + (isInternal ? -u : u) * halfBandMm) * sStrength;
  const clearMmsHalfMm = Math.max(0, (1 - u) * halfUnit);
  const clearLmsHalfMm = Math.max(0, (1 + u) * halfUnit);

  let formHalfMm = hasAxisBend
    ? Math.min(0.92 * clearLmsHalfMm, 0.52 * clearMmsHalfMm)
    : Math.min(0.92 * clearLmsHalfMm, 0.92 * clearMmsHalfMm);
  if (explicitFormHalfCapMm !== undefined && explicitFormHalfCapMm > 0) {
    formHalfMm = Math.min(formHalfMm, explicitFormHalfCapMm);
  }
  const bendRadMm = hasAxisBend ? Math.max(0, 0.90 * clearMmsHalfMm - formHalfMm) : 0;

  return {
    meanSizeDevMm,
    clearMmsHalfMm,
    clearLmsHalfMm,
    formHalfMm,
    bendRadMm,
  };
}

/** Gather effective physical tolerance bounds (in real mm) governing a feature's deformation. */
export function getFeatureLimits(
  feat: CadFeature,
  model: CadModel,
  tolerances: ToleranceSpec[],
  state?: DeformState,
  datums?: DatumMap,
  sizeTolerances?: SizeToleranceSpec[],
): FeatureLimits {
  const freeMm = Math.max(0, state?.generalDevMm ?? DEFAULT_GENERAL_DEV_MM);
  const active = tolerances.filter((t) => t.active);
  const relatedIds = new Set<string>([feat.id]);
  if (feat.type === 'cylinder' || feat.type === 'cone') {
    const ax = model.features.find((f) => f.type === 'axis' && f.parentId === feat.id);
    if (ax) relatedIds.add(ax.id);
  } else if (feat.type === 'axis' && feat.parentId) {
    relatedIds.add(feat.parentId);
  }

  const isPrimaryDatum = !!(datums?.A && relatedIds.has(datums.A));
  const mine = active.filter((t) => relatedIds.has(t.targetId));
  const sizeSpec = findActiveSizeSpecForFeature(feat, sizeTolerances);

  let formExplicit = 0;
  let straightnessExplicit = 0;
  let oriExplicit = 0;
  let oriRefDatums: DatumLabel[] = [];
  let locExplicit = 0;
  let locRefDatums: DatumLabel[] = [];

  for (const t of mine) {
    if (t.type === 'flatness' || t.type === 'cylindricity') {
      formExplicit = formExplicit > 0 ? Math.min(formExplicit, t.valueMm) : t.valueMm;
    } else if (t.type === 'straightness') {
      straightnessExplicit =
        straightnessExplicit > 0 ? Math.min(straightnessExplicit, t.valueMm) : t.valueMm;
    } else if (t.type === 'parallelism' || t.type === 'perpendicularity' || t.type === 'angularity') {
      if (oriExplicit === 0 || t.valueMm < oriExplicit) {
        oriExplicit = t.valueMm;
        oriRefDatums = [...t.datums];
      }
    } else if (t.type === 'position' || t.type === 'coaxiality') {
      if (locExplicit === 0 || t.valueMm < locExplicit) {
        locExplicit = t.valueMm;
        locRefDatums = [...t.datums];
      }
    }
  }

  const hasFormTol = formExplicit > 0 || straightnessExplicit > 0;
  const hasOriTol = oriExplicit > 0;
  const hasLocTol = locExplicit > 0;
  const hasExplicitTol = hasFormTol || hasOriTol || hasLocTol;

  // 1. Untoleranced GD&T feature: moves freely within general manufacturing deviation (or size tolerance LP if present!)
  if (!hasExplicitTol) {
    const hasSize = !!sizeSpec && sizeSpec.upperDevMm > sizeSpec.lowerDevMm;
    const hasAny = feat.selectable && (freeMm > 1e-6 || hasSize);
    return {
      formMm: freeMm > 1e-6 ? freeMm * 0.55 : 0,
      oriMm: freeMm > 1e-6 ? freeMm : 0,
      axisMm: freeMm > 1e-6 ? freeMm * 0.9 : 0,
      locMm: freeMm > 1e-6 ? freeMm * 0.6 : 0,
      freeMm,
      hasExplicitTol: false,
      hasFormTol: false,
      hasOriTol: false,
      hasLocTol: false,
      hasAny,
      isPrimaryDatum,
      governingKind: 'free',
      governingRefDatums: [],
    };
  }

  // 2. Location tolerance (Position / Coaxiality) constrains position + orientation + enclosed form
  if (hasLocTol) {
    const oriMm = hasOriTol ? Math.min(oriExplicit, locExplicit) : locExplicit;
    const formMm = formExplicit > 0 ? Math.min(formExplicit, oriMm * 0.92) : oriMm * 0.35;
    const axisMm =
      feat.type === 'cylinder' || feat.type === 'cone' || feat.type === 'axis'
        ? straightnessExplicit > 0
          ? Math.min(straightnessExplicit, locExplicit)
          : locExplicit
        : 0;
    return {
      formMm,
      oriMm,
      axisMm,
      locMm: locExplicit,
      freeMm,
      hasExplicitTol: true,
      hasFormTol,
      hasOriTol,
      hasLocTol: true,
      hasAny: true,
      isPrimaryDatum,
      governingKind: 'location',
      governingRefDatums: locRefDatums,
    };
  }

  // 3. Orientation tolerance (Parallelism / Perpendicularity / Angularity) constrains tilt + enclosed form
  if (hasOriTol) {
    const formMm = formExplicit > 0 ? Math.min(formExplicit, oriExplicit * 0.92) : oriExplicit * 0.42;
    const axisMm =
      feat.type === 'cylinder' || feat.type === 'cone' || feat.type === 'axis'
        ? straightnessExplicit > 0
          ? Math.min(straightnessExplicit, oriExplicit)
          : oriExplicit
        : 0;
    return {
      formMm,
      oriMm: oriExplicit,
      axisMm,
      locMm: 0,
      freeMm,
      hasExplicitTol: true,
      hasFormTol,
      hasOriTol: true,
      hasLocTol: false,
      hasAny: true,
      isPrimaryDatum,
      governingKind: 'orientation',
      governingRefDatums: oriRefDatums,
    };
  }

  // 4. Form-only tolerance (Flatness / Cylindricity / Straightness) — ISO 8015 Independence Principle!
  const formMm = formExplicit > 0 ? formExplicit : straightnessExplicit * 0.65;
  const axisMm =
    feat.type === 'cylinder' || feat.type === 'cone' || feat.type === 'axis'
      ? straightnessExplicit > 0
        ? straightnessExplicit
        : formExplicit * 0.55
      : 0;
  // Primary Datum A with controlled form stabilizes cleanly (only real 3-point wave rocking remains).
  // Non-datum features with form-only can still tilt gently while carrying their floating form zone!
  const freeOriTilt = isPrimaryDatum ? 0 : freeMm * 0.42;
  return {
    formMm,
    oriMm: freeOriTilt,
    axisMm,
    locMm: 0,
    freeMm,
    hasExplicitTol: true,
    hasFormTol: true,
    hasOriTol: false,
    hasLocTol: false,
    hasAny: true,
    isPrimaryDatum,
    governingKind: 'form',
    governingRefDatums: [],
  };
}

/** Deterministic asymmetric normalized 2D height field for planar surfaces (strictly asymmetric!). */
function rawAsymmetricPlaneWave(u: number, v: number, seed: number, phase: number): number {
  const ph = phase * 0.65 + seed * 1.7;
  const ridge = 0.4 * Math.sin(2.15 * u + 0.62 * v + ph);
  const cross = 0.3 * Math.cos(1.75 * v - 0.85 * u + 0.65 + seed);
  const saddle = 0.24 * (u * v - 0.38 * u * u + 0.22 * v - 0.14 * u);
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
  const asymTaper =
    0.26 * (tau - 0.35 * tau * tau + 0.25 * Math.sin(2.4 * tau + 0.5) * Math.cos(theta - 0.7));
  return lobe2 + lobe3 + lobe1 + asymTaper;
}

/** Even-harmonic + axisymmetric cylinder wave (invariant under θ → θ+π -> directly drives 2-point size LP!). */
function rawEvenCylinderSizeWave(theta: number, tau: number, seed: number, phase: number): number {
  const ph = phase * 0.6 + seed * 1.3;
  const ovality = 0.46 * Math.cos(2 * theta + 0.65 * tau + ph);
  const taperBarrel = 0.38 * (tau - 0.34 * (tau * tau - 0.33) + 0.22 * Math.sin(2.3 * tau + 0.4) * Math.cos(2 * theta - 0.6));
  return ovality + taperBarrel;
}

/** Odd-harmonic cylinder wave (negates under θ → θ+π -> cancels out in 2-point size LP, showing Gleichdick / ISO 8015!). */
function rawOddCylinderFormWave(theta: number, tau: number, seed: number, phase: number): number {
  const ph = phase * 0.55 + seed * 1.1;
  const lobe3 = 0.62 * Math.sin(3 * theta - 0.95 * tau + 1.05 + ph);
  const lobe1 = 0.38 * Math.cos(theta + 1.35 * tau - 0.4);
  return lobe3 + lobe1;
}

/**
 * Non-negative 3-fold balanced cylinder wave (values ∈ [0, ~1.4], hitting 0 at 3 azimuths 120° apart at both ends).
 * Guarantees that GX (inscribed) and GN (circumscribed) cylinder axes lock cleanly without drift!
 */
function rawBalancedCylinderPositiveWave(theta: number, tau: number, seed: number, phase: number): number {
  const ph = phase * 0.5 + seed * 1.1;
  const tri = 0.5 * (1 - Math.cos(3 * theta + ph)); // hits 0 at 3 azimuths 120° apart
  const midBulge = 0.42 * (1 - Math.min(1, tau * tau)) * (0.55 + 0.45 * Math.cos(2 * theta - 0.7 * ph));
  return tri + midBulge;
}

/**
 * Symmetric 3-fold balanced cylinder wave (hits +1 and -1 at opposing 120°-spaced azimuths along both ends).
 * Keeps Chebyshev minimax (GC) cylinder centered cleanly with balanced outer & inner contact points.
 */
function rawBalancedCylinderSymmetricWave(theta: number, tau: number, seed: number, phase: number): number {
  const ph = phase * 0.5 + seed * 1.1;
  return Math.cos(3 * theta + ph) * (0.72 + 0.28 * Math.cos(Math.PI * tau));
}

/**
 * Non-negative 6-pole balanced spherical wave (values ∈ [0, 1], hitting 0 at 6 rotated axis poles ±e1, ±e2, ±e3).
 * Prevents center-shift drift for GX / GN / GC spheres while producing rich 3D contact geometry.
 */
function rawBalancedSpherePositiveWave(ru: Vec3, seed: number, phase: number): number {
  const a = phase * 0.45 + seed * 0.9;
  const ca = Math.cos(a);
  const sa = Math.sin(a);
  const x = ca * ru[0] - sa * ru[1];
  const y = sa * ru[0] + ca * ru[1];
  const z = ru[2];
  return Math.max(0, 1 - (x * x * x * x + y * y * y * y + z * z * z * z));
}

function featureSeed(id: string): number {
  let h = 0;
  for (let i = 0; i < id.length; i++) h = (h * 31 + id.charCodeAt(i)) % 997;
  return (h / 997) * Math.PI * 2;
}

function alignSign(vec: Vec3, ref: Vec3): Vec3 {
  return vDot(vec, ref) < 0 ? [-vec[0], -vec[1], -vec[2]] : [vec[0], vec[1], vec[2]];
}

/**
 * Build the exact live rigid 3D frame transform (rotation + translation) defined by a sequence of
 * associated ISO 5459 datums (e.g. `['A']`, `['B']`, `['A','B']`, `['B','A']`, `['A','B','C']`) in `assocCtx`.
 * Automatically resolves the specification-specific DRF from `assocCtx.bySequence[datumLabels.join('|')]`!
 */
export function buildDrfRigidTransform(
  datumLabels: DatumLabel[],
  model: CadModel,
  assocCtx?: AssocDrfContext | null,
): {
  coupled: boolean;
  usedDatums: DatumLabel[];
  rotateDir: (v: Vec3) => Vec3;
  mapPoint: (p: Vec3) => Vec3;
} {
  const identity = {
    coupled: false,
    usedDatums: [] as DatumLabel[],
    rotateDir: (v: Vec3): Vec3 => [v[0], v[1], v[2]],
    mapPoint: (p: Vec3): Vec3 => [p[0], p[1], p[2]],
  };
  if (!assocCtx || datumLabels.length === 0) return identity;

  // ISO 5459: every tolerance builds its own DRF in its specified datum order!
  const seqKey = datumLabels.join('|');
  const specCtx = assocCtx.bySequence?.[seqKey] ?? assocCtx;

  interface ResolvedDatumEntry {
    label: DatumLabel;
    kind: 'plane' | 'axis';
    nomOrigin: Vec3;
    nomDir: Vec3;
    assocOrigin: Vec3;
    assocDir: Vec3;
  }

  const entries: ResolvedDatumEntry[] = [];
  for (const lbl of datumLabels) {
    const ap = specCtx.planesByLabel[lbl];
    if (ap) {
      const df = model.features.find((f) => f.id === ap.featId);
      if (df) {
        entries.push({
          label: lbl,
          kind: 'plane',
          nomOrigin: df.origin,
          nomDir: vUnit(df.axis),
          assocOrigin: ap.origin,
          assocDir: vUnit(alignSign(ap.normal, df.axis)),
        });
        continue;
      }
    }
    const aa = specCtx.axesByLabel[lbl];
    if (aa) {
      const df = model.features.find((f) => f.id === aa.featId);
      const cyl =
        df && df.type === 'axis' && df.parentId
          ? model.features.find((f) => f.id === df.parentId) ?? df
          : df;
      if (cyl) {
        const midS = 0.5 * (cyl.axialMin + cyl.axialMax);
        const nomMid = vAdd(cyl.origin, vScale(cyl.axis, midS));
        const assocDir = vUnit(alignSign(aa.axis, cyl.axis));
        const assocMid = vAdd(aa.origin, vScale(assocDir, midS));
        entries.push({
          label: lbl,
          kind: 'axis',
          nomOrigin: nomMid,
          nomDir: vUnit(cyl.axis),
          assocOrigin: assocMid,
          assocDir,
        });
      }
    }
  }

  if (entries.length === 0) return identity;

  // 1. Exact 3D rotation R_DRF:
  //    Primary datum aligns nomDir_0 -> assocDir_0.
  //    Secondary (or tertiary) non-parallel datum locks in-plane twist around assocDir_0.
  const primary = entries[0];
  const rPrimary = (v: Vec3): Vec3 => rotateVectorBetween(v, primary.nomDir, primary.assocDir);

  let twistAxis: Vec3 = primary.assocDir;
  let twistAngle = 0;
  for (let i = 1; i < entries.length; i++) {
    const sec = entries[i];
    const s0Rot = rPrimary(sec.nomDir);
    const s1 = alignSign(sec.assocDir, s0Rot);
    const p0Raw = vSub(s0Rot, vScale(twistAxis, vDot(s0Rot, twistAxis)));
    const p1Raw = vSub(s1, vScale(twistAxis, vDot(s1, twistAxis)));
    if (vNorm(p0Raw) > 0.2 && vNorm(p1Raw) > 0.2) {
      const p0 = vUnit(p0Raw);
      const p1 = vUnit(p1Raw);
      twistAngle = Math.atan2(vDot(twistAxis, vCross(p0, p1)), clamp(vDot(p0, p1), -1, 1));
      break;
    }
  }

  const rotateDir = (v: Vec3): Vec3 => {
    const rv = rPrimary(v);
    return Math.abs(twistAngle) > 1e-10 ? rotateAroundAxis(rv, twistAxis, twistAngle) : rv;
  };

  // 2. Exact translation t_DRF solving each datum's constrained normal/radial equations
  //    via Gram-Schmidt orthonormalization (zero singularity for 1, 2, or 3 datums!).
  const lockedDirs: Vec3[] = [];
  let trans: Vec3 = [0, 0, 0];

  const addTranslationConstraint = (dirRaw: Vec3, pNom: Vec3, pAssoc: Vec3) => {
    let u = vUnit(dirRaw);
    for (const prev of lockedDirs) {
      u = vSub(u, vScale(prev, vDot(u, prev)));
    }
    if (vNorm(u) < 0.22) return;
    u = vUnit(u);
    const mapped = vAdd(rotateDir(pNom), trans);
    const err = vDot(vSub(pAssoc, mapped), u);
    trans = vAdd(trans, vScale(u, err));
    lockedDirs.push(u);
  };

  for (const e of entries) {
    if (e.kind === 'plane') {
      addTranslationConstraint(e.assocDir, e.nomOrigin, e.assocOrigin);
    } else {
      const [e1, e2] = orthoBasis(e.assocDir);
      addTranslationConstraint(e1, e.nomOrigin, e.assocOrigin);
      addTranslationConstraint(e2, e.nomOrigin, e.assocOrigin);
    }
  }

  // Keep unconstrained translation directions anchored at nominal zero drift
  const mapPoint = (p: Vec3): Vec3 => vAdd(rotateDir(p), trans);

  return {
    coupled: true,
    usedDatums: entries.map((e) => e.label),
    rotateDir,
    mapPoint,
  };
}

/**
 * Resolve the live 3D orientation & anchor frame for a tolerance zone (or target feature).
 * - Form tolerances (`flatness`, `cylindricity`, `straightness`): float with the feature's mean frame.
 * - Orientation tolerances (`parallelism`, `perpendicularity`, `angularity`): rotate strictly with `R_DRF`
 *   (e.g. a parallel zone `⫽ A` tilts 1:1 with the moving Prüfplatte `A`!).
 * - Location tolerances (`position`, `coaxiality`): move & rotate rigidly via full `T_DRF`
 *   (e.g. `◎ B` tracks the shifted/tilted axis `B`, `⌖ A|B|C` tracks the 3-2-1 datum frame!).
 */
export function resolveToleranceZoneFrame(
  tolType: ToleranceType | 'location' | 'orientation' | 'form' | 'free',
  datumLabels: DatumLabel[],
  feat: CadFeature,
  model: CadModel,
  assocCtx?: AssocDrfContext | null,
  floatingMean?: { origin?: Vec3; axis?: Vec3 } | null,
): ToleranceZoneFrame {
  const geomFeat =
    feat.type === 'axis' && feat.parentId
      ? model.features.find((f) => f.id === feat.parentId) ?? feat
      : feat;
  const isAxial = geomFeat.type === 'cylinder' || geomFeat.type === 'cone' || geomFeat.type === 'axis';
  const midS = isAxial ? 0.5 * (geomFeat.axialMin + geomFeat.axialMax) : 0;
  const nomCenter = isAxial ? vAdd(geomFeat.origin, vScale(geomFeat.axis, midS)) : geomFeat.origin;
  const nomAxis = vUnit(geomFeat.axis);

  const isForm =
    tolType === 'flatness'
    || tolType === 'cylindricity'
    || tolType === 'straightness'
    || tolType === 'form'
    || tolType === 'free';
  const isLocation = tolType === 'position' || tolType === 'coaxiality' || tolType === 'location';

  if (isForm || !assocCtx || datumLabels.length === 0) {
    const fOrigin = floatingMean?.origin ? ([...floatingMean.origin] as Vec3) : ([...nomCenter] as Vec3);
    const fAxis = floatingMean?.axis ? vUnit(floatingMean.axis) : nomAxis;
    const rot = (v: Vec3): Vec3 => rotateVectorBetween(v, nomAxis, fAxis);
    return {
      origin: fOrigin,
      axis: fAxis,
      coupledToDatum: false,
      usedDatums: [],
      rotateDir: rot,
      mapPoint: (p: Vec3) => vAdd(fOrigin, rot(vSub(p, nomCenter))),
    };
  }

  const drfTf = buildDrfRigidTransform(datumLabels, model, assocCtx);
  if (!drfTf.coupled) {
    return {
      origin: [...nomCenter],
      axis: nomAxis,
      coupledToDatum: false,
      usedDatums: [],
      rotateDir: (v) => [v[0], v[1], v[2]],
      mapPoint: (p) => [p[0], p[1], p[2]],
    };
  }

  const coupledAxis = vUnit(drfTf.rotateDir(nomAxis));

  if (isLocation) {
    // Full rigid 3D frame: both position AND orientation follow the moving DRF (A | B | C)!
    const coupledOrigin = drfTf.mapPoint(nomCenter);
    return {
      origin: coupledOrigin,
      axis: coupledAxis,
      coupledToDatum: true,
      usedDatums: drfTf.usedDatums,
      rotateDir: drfTf.rotateDir,
      mapPoint: drfTf.mapPoint,
    };
  }

  // Pure orientation (⫽ / ⊥ / ∠): direction follows R_DRF strictly; center stays anchored on nominal feature center
  // (per ISO 1101, orientation locks rotation/tilt relative to DRF, NOT linear distance).
  return {
    origin: [...nomCenter],
    axis: coupledAxis,
    coupledToDatum: true,
    usedDatums: drfTf.usedDatums,
    rotateDir: drfTf.rotateDir,
    mapPoint: (p: Vec3) => vAdd(nomCenter, drfTf.rotateDir(vSub(p, nomCenter))),
  };
}

interface PreparedAxisProfile {
  cyl: CadFeature;
  midS: number;
  len: number;
  seed: number;
  frameOrigin: Vec3;
  frameAxis: Vec3;
  e1: Vec3;
  e2: Vec3;
  drive: DeformDrive;
  shiftBiasX: number;
  shiftBiasY: number;
  zoneRadiusMm: number;
  scaleFactorMm: number;
  bendScale: number;
  visualDispScale: number;
  hasExplicitTol: boolean;
  isActive: boolean;
}

function prepareAxisProfile(
  feat: CadFeature,
  model: CadModel,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale: number,
  assocCtx?: AssocDrfContext | null,
  datums?: DatumMap,
  sizeTolerances?: SizeToleranceSpec[],
): PreparedAxisProfile {
  const cyl =
    feat.type === 'axis' && feat.parentId
      ? model.features.find((f) => f.id === feat.parentId) ?? feat
      : feat;
  const axMin = cyl.axialMin;
  const axMax = cyl.axialMax;
  const midS = 0.5 * (axMin + axMax);
  const len = Math.max(1e-3, axMax - axMin);
  const seed = featureSeed(cyl.id);
  const nomMid = vAdd(cyl.origin, vScale(cyl.axis, midS));
  const nomAxis = vUnit(cyl.axis);
  const drive = getDeformDrive(state);

  if (!state.enabled) {
    const [e1, e2] = orthoBasis(nomAxis);
    return {
      cyl,
      midS,
      len,
      seed,
      frameOrigin: nomMid,
      frameAxis: nomAxis,
      e1,
      e2,
      drive,
      shiftBiasX: 0,
      shiftBiasY: 0,
      zoneRadiusMm: 0,
      scaleFactorMm: 0,
      bendScale: 1,
      visualDispScale: visualScale,
      hasExplicitTol: false,
      isActive: false,
    };
  }

  const lim = getFeatureLimits(cyl, model, tolerances, state, datums, sizeTolerances);
  const rawSizeSpec = cyl.type === 'cylinder' ? findActiveSizeSpecForFeature(cyl, sizeTolerances) : null;
  const cylSizeSpec =
    rawSizeSpec?.kind === 'cylinder_diameter' && rawSizeSpec.upperDevMm > rawSizeSpec.lowerDevMm
      ? rawSizeSpec
      : null;

  const sStrength = clamp(state.strength, 0, 1);
  let taylorBendRadMm: number | null = null;
  if (cylSizeSpec?.operator === 'E') {
    const active = tolerances.filter((t) => t.active);
    const cylTols = active.filter((t) => t.targetId === cyl.id && t.type === 'cylindricity');
    const explicitCylTol = cylTols.length > 0 ? Math.min(...cylTols.map((t) => t.valueMm)) : 0;
    const explicitFormCap = explicitCylTol > 0 ? 0.5 * explicitCylTol * FULL_AXIS_UTIL * sStrength : undefined;
    const taylor = computeTaylorBudget(cylSizeSpec, !!cyl.isInternal, sStrength, drive, seed, true, explicitFormCap);
    taylorBendRadMm = taylor.bendRadMm;
  }

  let effAxisTol = lim.axisMm > 0 ? lim.axisMm : lim.formMm > 0 ? lim.formMm * 0.55 : 0;
  if (effAxisTol <= 1e-9 && taylorBendRadMm !== null && taylorBendRadMm > 1e-9) {
    effAxisTol = 2 * taylorBendRadMm;
  }

  const zoneFrame =
    lim.governingRefDatums.length > 0 && assocCtx
      ? resolveToleranceZoneFrame(lim.governingKind, lim.governingRefDatums, cyl, model, assocCtx)
      : null;

  const frameOrigin = zoneFrame ? zoneFrame.origin : nomMid;
  const frameAxis = zoneFrame ? zoneFrame.axis : nomAxis;
  const [e1, e2] = orthoBasis(frameAxis);

  if (effAxisTol <= 1e-9) {
    return {
      cyl,
      midS,
      len,
      seed,
      frameOrigin,
      frameAxis,
      e1,
      e2,
      drive,
      shiftBiasX: 0,
      shiftBiasY: 0,
      zoneRadiusMm: 0,
      scaleFactorMm: 0,
      bendScale: 1,
      visualDispScale: cylSizeSpec ? computeCylinderSizeVisScale(cyl, cylSizeSpec, visualScale) : visualScale,
      hasExplicitTol: lim.hasExplicitTol,
      isActive: !!zoneFrame?.coupledToDatum,
    };
  }

  // Compute exact max raw magnitude over 33 sample points along axis so peak hits 0.995 * zoneRadius
  // while remaining strictly < 1.0 everywhere along [axialMin, axialMax].
  const allowShift = lim.governingKind === 'free' || lim.governingKind === 'location';
  const shiftBiasX = allowShift ? 0.28 * drive.tiltY : 0;
  const shiftBiasY = allowShift ? -0.24 * drive.tiltX : 0;
  let bendScale = 1.0;

  const zoneRadius = 0.5 * effAxisTol;
  const rawActivity = Math.max(
    Math.abs(drive.tiltX),
    Math.abs(drive.tiltY),
    Math.abs(drive.bendX),
    Math.abs(drive.bendY),
  );
  // Smooth fade only when manual tilt & axisBend are both dialed near 0; full utilization otherwise
  const manualFactor = state.playing
    ? rawActivity > 1e-6 ? 1 : 0
    : Math.min(1, Math.max(Math.abs(state.tilt), Math.abs(state.axisBend)) / 0.35);
  let targetMagMm = rawActivity > 1e-6 ? zoneRadius * FULL_AXIS_UTIL * sStrength * manualFactor : 0;

  // ISO 14405-1 global & envelope operator coupling on cylinder centerline:
  // - E (Hüllbedingung / Taylor Principle): centerline banana bend MUST fit inside remaining MMS envelope clearance!
  // - GX / GN: curved centerline bend consumes mating diameter; keep curved bend bounded while preserving rigid tilt!
  // - GG / GC: keep free bend moderate so 2nd-order B^2/(2R) stays negligible.
  if (cylSizeSpec && targetMagMm > 1e-9) {
    const halfBandMm = 0.5 * (cylSizeSpec.upperDevMm - cylSizeSpec.lowerDevMm);
    const op = cylSizeSpec.operator;
    if (op === 'E' && taylorBendRadMm !== null) {
      if (!lim.hasExplicitTol) {
        // Pure Ⓔ (no explicit orientation/location DRF): keep entire axis profile inside remaining Taylor bend budget!
        targetMagMm = Math.min(targetMagMm, taylorBendRadMm);
      } else {
        // Ⓔ combined with explicit GD&T (e.g. ⊥ A): linear tilt stays inside ⊥ A, curved bend fits strictly in Taylor clearance!
        bendScale = Math.min(1, taylorBendRadMm / Math.max(1e-6, targetMagMm * 0.45));
      }
    } else if (op === 'GX' || op === 'GN') {
      const gxGnBendCap = 0.035 * halfBandMm * sStrength;
      if (!lim.hasExplicitTol) {
        targetMagMm = Math.min(targetMagMm, gxGnBendCap);
      } else {
        bendScale = Math.min(1, gxGnBendCap / Math.max(1e-6, targetMagMm * 0.45));
      }
    } else if ((op === 'GG' || op === 'GC') && !lim.hasExplicitTol) {
      targetMagMm = Math.min(targetMagMm, 0.22 * halfBandMm * sStrength);
    }
  }

  let maxMag = 1e-6;
  for (let k = 0; k <= 32; k++) {
    const uk = k / 32;
    const tk = uk * 2 - 1;
    const rx =
      shiftBiasX +
      0.52 * drive.tiltX * tk +
      0.42 * bendScale * drive.bendX * (0.62 * Math.sin(Math.PI * uk + 0.35 + seed * 0.2) + 0.38 * (tk * tk - 0.32) - 0.14);
    const ry =
      shiftBiasY +
      0.52 * drive.tiltY * tk +
      0.42 * bendScale * drive.bendY * (0.58 * Math.cos(1.35 * Math.PI * uk - 0.4) - 0.34 * tk * tk + 0.18 * tk);
    const m = Math.hypot(rx, ry);
    if (m > maxMag) maxMag = m;
  }

  const scaleFactorMm = maxMag > 1e-6 ? targetMagMm / maxMag : 0;

  // Keep untoleranced free visual deflection bounded relative to part size so thin walls/bushings never tear apart
  // and oblique cross-section 1/cos(θ_vis) never distorts tight fits like g6 under (LP)/(GG)/(GC).
  const isAxisCoupledSizeOp =
    !!cylSizeSpec && (cylSizeSpec.operator === 'E' || cylSizeSpec.operator === 'GX' || cylSizeSpec.operator === 'GN');
  let visualDispScale = visualScale;
  if (isAxisCoupledSizeOp && cylSizeSpec) {
    visualDispScale = computeCylinderSizeVisScale(cyl, cylSizeSpec, visualScale);
    if (lim.hasExplicitTol && zoneRadius > 1e-9) {
      const maxZoneVis = Math.max(0.25, (cyl.radius ?? 10) * 0.85);
      if (zoneRadius * visualDispScale > maxZoneVis) {
        visualDispScale = maxZoneVis / zoneRadius;
      }
    }
  } else if (!lim.hasExplicitTol && targetMagMm > 1e-9) {
    const cylR = Math.max(2, cyl.radius ?? 8);
    const maxVis = Math.min(cylR * 0.14, len * 0.06, model.diag * 0.024);
    if (targetMagMm * visualScale > maxVis) {
      visualDispScale = maxVis / targetMagMm;
    }
  } else if (lim.hasExplicitTol && zoneRadius > 1e-9) {
    // Match zone radius clamp in ThreeViewport so axis never exceeds drawn zone cylinder
    const maxZoneVis = Math.max(0.25, (cyl.radius ?? 10) * 0.85);
    if (zoneRadius * visualScale > maxZoneVis) {
      visualDispScale = maxZoneVis / zoneRadius;
    }
  }

  return {
    cyl,
    midS,
    len,
    seed,
    frameOrigin,
    frameAxis,
    e1,
    e2,
    drive,
    shiftBiasX,
    shiftBiasY,
    zoneRadiusMm: zoneRadius,
    scaleFactorMm,
    bendScale,
    visualDispScale,
    hasExplicitTol: lim.hasExplicitTol,
    isActive: true,
  };
}

function evalPreparedAxis(
  prof: PreparedAxisProfile,
  s: number,
  overrideVisualScale?: number,
): { point: Vec3; radialOffsetMm: number; zoneRadiusMm: number } {
  const basePt = vAdd(prof.frameOrigin, vScale(prof.frameAxis, s - prof.midS));
  if (!prof.isActive || prof.scaleFactorMm <= 0) {
    return { point: basePt, radialOffsetMm: 0, zoneRadiusMm: prof.zoneRadiusMm };
  }

  const u01 = (s - prof.cyl.axialMin) / prof.len;
  const tau = u01 * 2 - 1;

  const rawX =
    prof.shiftBiasX +
    0.52 * prof.drive.tiltX * tau +
    0.42 *
      prof.bendScale *
      prof.drive.bendX *
      (0.62 * Math.sin(Math.PI * u01 + 0.35 + prof.seed * 0.2) + 0.38 * (tau * tau - 0.32) - 0.14);
  const rawY =
    prof.shiftBiasY +
    0.52 * prof.drive.tiltY * tau +
    0.42 *
      prof.bendScale *
      prof.drive.bendY *
      (0.58 * Math.cos(1.35 * Math.PI * u01 - 0.4) - 0.34 * tau * tau + 0.18 * tau);

  let dxMm = rawX * prof.scaleFactorMm;
  let dyMm = rawY * prof.scaleFactorMm;
  let radialOffsetMm = Math.hypot(dxMm, dyMm);
  const hardCapMm = prof.zoneRadiusMm * 0.998;
  if (prof.hasExplicitTol && hardCapMm > 1e-9 && radialOffsetMm > hardCapMm) {
    const sc = hardCapMm / radialOffsetMm;
    dxMm *= sc;
    dyMm *= sc;
    radialOffsetMm = hardCapMm;
  }
  const vScaleUse = overrideVisualScale ?? prof.visualDispScale;

  const dispPt = vAdd(
    basePt,
    vAdd(vScale(prof.e1, dxMm * vScaleUse), vScale(prof.e2, dyMm * vScaleUse)),
  );
  return { point: dispPt, radialOffsetMm, zoneRadiusMm: prof.zoneRadiusMm };
}

/**
 * Evaluate deformed 3D centerline point C(s) for a cylinder, cone, or derived axis at axial coordinate s ∈ [axialMin, axialMax].
 * Coupled to the live associated DRF (`assocCtx`) and reaches full ~99.5% utilization while remaining strictly inside its active axis tolerance zone!
 */
export function evaluateDeformedAxisPoint(
  feat: CadFeature,
  s: number,
  model: CadModel,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale = 1.0,
  assocCtx?: AssocDrfContext | null,
  datums?: DatumMap,
  sizeTolerances?: SizeToleranceSpec[],
): { point: Vec3; radialOffsetMm: number; zoneRadiusMm: number } {
  const prof = prepareAxisProfile(
    feat,
    model,
    tolerances,
    state,
    visualScale,
    assocCtx,
    datums,
    sizeTolerances,
  );
  return evalPreparedAxis(prof, s);
}

/**
 * Compute deformed vertex positions for ANY integral CAD face mesh (plane, cylinder, cone, sphere)
 * with free general deviations for untoleranced features, full (~99.5%) strictly contained asymmetric
 * form/orientation/location deviations for toleranced features, and live ISO 5459 DRF coupling (`assocCtx`).
 */
export function deformFaceMesh(
  feat: CadFeature,
  model: CadModel,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale = 1.0,
  assocCtx?: AssocDrfContext | null,
  datums?: DatumMap,
  sizeTolerances?: SizeToleranceSpec[],
): DeformedFaceResult {
  const src = feat.mesh?.positions;
  if (!src || !state.enabled) {
    return {
      positions: src ? new Float32Array(src) : new Float32Array(0),
      maxNormalDispMm: 0,
      maxFormSpanMm: 0,
      maxRadialDispMm: 0,
      utilizationRatio: 0,
      isFreeDeform: false,
    };
  }

  const lim = getFeatureLimits(feat, model, tolerances, state, datums, sizeTolerances);
  const sizeSpec = findActiveSizeSpecForFeature(feat, sizeTolerances);
  if (!lim.hasAny) {
    return {
      positions: new Float32Array(src),
      maxNormalDispMm: 0,
      maxFormSpanMm: 0,
      maxRadialDispMm: 0,
      utilizationRatio: 0,
      isFreeDeform: false,
    };
  }

  const drive = getDeformDrive(state);
  const sStrength = clamp(state.strength, 0, 1);
  const out = new Float32Array(src.length);
  const nVerts = src.length / 3;
  const seed = featureSeed(feat.id);

  // --- PLANAR FACE ---
  if (feat.type === 'plane') {
    const n0 = vUnit(feat.axis);
    const [e1_0, e2_0] = orthoBasis(n0);
    const R = Math.max(1e-3, feat.radius ?? 10);

    // Resolve live coupled datum frame if this plane references A/B/C via orientation/location tolerance
    const zoneFrame =
      lim.governingRefDatums.length > 0 && assocCtx
        ? resolveToleranceZoneFrame(lim.governingKind, lim.governingRefDatums, feat, model, assocCtx)
        : null;

    let frameOrigin: Vec3 = zoneFrame ? zoneFrame.origin : feat.origin;
    let frameNormal: Vec3 = zoneFrame ? zoneFrame.axis : n0;
    let rotateFn: (v: Vec3) => Vec3 = zoneFrame
      ? zoneFrame.rotateDir
      : (v: Vec3) => [v[0], v[1], v[2]];

    // Compute normalized local coordinates (u, v) and wave/tilt patterns in nominal plane basis
    const rawWave = new Float64Array(nVerts);
    const rawTilt = new Float64Array(nVerts);
    const relXs = new Float64Array(nVerts);
    const relYs = new Float64Array(nVerts);
    const relZs = new Float64Array(nVerts);
    let wMin = Infinity;
    let wMax = -Infinity;
    let tMin = Infinity;
    let tMax = -Infinity;

    for (let i = 0; i < nVerts; i++) {
      const rx = src[i * 3] - feat.origin[0];
      const ry = src[i * 3 + 1] - feat.origin[1];
      const rz = src[i * 3 + 2] - feat.origin[2];
      relXs[i] = rx;
      relYs[i] = ry;
      relZs[i] = rz;
      const u = (rx * e1_0[0] + ry * e1_0[1] + rz * e1_0[2]) / R;
      const v = (rx * e2_0[0] + ry * e2_0[1] + rz * e2_0[2]) / R;
      const w = rawAsymmetricPlaneWave(u, v, seed, drive.phaseAngle);
      rawWave[i] = w;
      if (w < wMin) wMin = w;
      if (w > wMax) wMax = w;
      // Add deterministic per-feature tilt phase diversity so adjacent untoleranced faces tilt independently
      const tl =
        u * (drive.tiltX * Math.cos(seed * 0.35) - drive.tiltY * Math.sin(seed * 0.35)) +
        v * (drive.tiltY * Math.cos(seed * 0.35) + drive.tiltX * Math.sin(seed * 0.35));
      rawTilt[i] = tl;
      if (tl < tMin) tMin = tl;
      if (tl > tMax) tMax = tl;
    }

    const wSpan = Math.max(1e-6, wMax - wMin);
    const wMid = 0.5 * (wMin + wMax);
    const tSpan = Math.max(1e-6, tMax - tMin);
    const tMid = 0.5 * (tMin + tMax);

    // Optional ISO 14405-1 opposite parallel-plane size tolerance coupling (LP / GG / GX / GN / GC / E)
    const planeSizeSpec = sizeSpec?.kind === 'parallel_planes' ? sizeSpec : null;
    let meanNormalShiftMm = 0;
    let sizeOverrideGovTol: number | null = null;
    let sizeHardHalfCap: number | null = null;
    let sizeUtil = 0;
    let suppressPlaneTiltForSize = false;
    let enforceZeroMeanForGG = false;

    if (planeSizeSpec && planeSizeSpec.upperDevMm > planeSizeSpec.lowerDevMm) {
      const partnerId =
        planeSizeSpec.targetId === feat.id ? planeSizeSpec.secondaryTargetId : planeSizeSpec.targetId;
      const partner = partnerId ? model.features.find((f) => f.id === partnerId) : undefined;
      const signedSep = partner ? vDot(vSub(feat.origin, partner.origin), n0) : 1;
      const dirSign = signedSep >= 0 ? 1 : -1;
      const isInternalPair = signedSep < 0;
      const midDevMm = 0.5 * (planeSizeSpec.lowerDevMm + planeSizeSpec.upperDevMm);
      const halfBandMm = 0.5 * (planeSizeSpec.upperDevMm - planeSizeSpec.lowerDevMm);
      const op = planeSizeSpec.operator;

      const selfIsDatum = !!(
        datums && (datums.A === feat.id || datums.B === feat.id || datums.C === feat.id)
      );
      const partnerIsDatum = !!(
        partner && datums && (datums.A === partner.id || datums.B === partner.id || datums.C === partner.id)
      );
      const isAnchorPlane =
        (selfIsDatum && !partnerIsDatum)
        || (selfIsDatum === partnerIsDatum && feat.id === planeSizeSpec.secondaryTargetId);

      const partnerLim = partner ? getFeatureLimits(partner, model, tolerances, state, datums) : null;
      const getExplicitHalf = (l: FeatureLimits | null): number | null => {
        if (!l?.hasExplicitTol) return null;
        const tol = l.governingKind === 'form' ? l.formMm : l.oriMm > 0 ? l.oriMm : l.formMm;
        return 0.5 * tol * FULL_ZONE_UTIL * sStrength;
      };
      const selfExpHalf = getExplicitHalf(lim);
      const partnerExpHalf = getExplicitHalf(partnerLim);

      if (op === 'LP') {
        if (isAnchorPlane) {
          meanNormalShiftMm = 0;
          if (!lim.hasExplicitTol) {
            sizeOverrideGovTol = 2 * 0.22 * halfBandMm;
          } else if (selfExpHalf !== null && selfExpHalf > 0.8 * halfBandMm * FULL_AXIS_UTIL * sStrength) {
            sizeHardHalfCap = 0.8 * halfBandMm * FULL_AXIS_UTIL * sStrength;
          }
        } else {
          let anchorHalfMm = 0.22 * halfBandMm * FULL_AXIS_UTIL * sStrength;
          if (partnerExpHalf !== null) {
            anchorHalfMm = Math.min(0.8 * halfBandMm * FULL_AXIS_UTIL * sStrength, partnerExpHalf);
          }
          const remHalfMm = Math.max(0, halfBandMm * FULL_AXIS_UTIL * sStrength - anchorHalfMm);

          if (!lim.hasExplicitTol) {
            meanNormalShiftMm = dirSign * midDevMm * sStrength;
            sizeOverrideGovTol = sStrength > 1e-6 ? (2 * remHalfMm) / (FULL_ZONE_UTIL * sStrength) : 0;
            sizeUtil = halfBandMm > 1e-9 ? (remHalfMm + anchorHalfMm) / halfBandMm : 0;
          } else {
            const curHalf = selfExpHalf ?? 0;
            if (curHalf > remHalfMm) {
              sizeHardHalfCap = remHalfMm;
              meanNormalShiftMm = dirSign * midDevMm * sStrength;
            } else {
              const breathHalf = Math.max(0, remHalfMm - curHalf);
              meanNormalShiftMm = dirSign * (midDevMm * sStrength + Math.sin(drive.phaseAngle + 0.6) * breathHalf);
            }
            sizeUtil =
              halfBandMm > 1e-9
                ? Math.min(0.995, (Math.abs(meanNormalShiftMm - dirSign * midDevMm * sStrength) + curHalf + anchorHalfMm) / halfBandMm)
                : 0;
          }
        }
      } else if (op === 'GG') {
        // Gauß-Größenmaß (L2): mean plane separation breathes strictly inside [L_min, L_max],
        // while zero-mean local flatness/form waves visibly poke above & below the L2 planes.
        enforceZeroMeanForGG = true;
        const targetShift = (midDevMm + Math.sin(drive.phaseAngle + 0.55) * 0.88 * halfBandMm) * sStrength;
        if (isAnchorPlane) {
          meanNormalShiftMm = 0;
          if (!lim.hasExplicitTol) sizeOverrideGovTol = 2 * 0.26 * halfBandMm;
        } else {
          meanNormalShiftMm = dirSign * targetShift;
          if (!lim.hasExplicitTol) sizeOverrideGovTol = 2 * 0.36 * halfBandMm;
        }
        sizeUtil =
          halfBandMm > 1e-9
            ? Math.min(0.96, Math.abs(targetShift - midDevMm * sStrength) / halfBandMm)
            : 0;
      } else if (op === 'GX' || op === 'GN') {
        // Pferchmaß (GX: max inscribed) / Hüllmaß (GN: min circumscribed):
        // Suppress free linear tilt so 3-point surface wave locks plane angle & exhibits crisp gold contacts!
        suppressPlaneTiltForSize = !lim.hasExplicitTol;
        const anchorHalfNom = 0.16 * halfBandMm * FULL_ZONE_UTIL * sStrength;
        const anchorHalf = partnerExpHalf !== null ? Math.min(anchorHalfNom, partnerExpHalf) : anchorHalfNom;
        const movHalfNom = 0.22 * halfBandMm * FULL_ZONE_UTIL * sStrength;
        const movHalf = selfExpHalf !== null ? Math.min(movHalfNom, selfExpHalf) : movHalfNom;
        const targetExtDev = (midDevMm + Math.sin(drive.phaseAngle + 0.5) * 0.72 * halfBandMm) * sStrength;

        if (isAnchorPlane) {
          meanNormalShiftMm = 0;
          if (!lim.hasExplicitTol) {
            sizeOverrideGovTol = 2 * 0.16 * halfBandMm;
          } else if (selfExpHalf !== null && selfExpHalf > anchorHalfNom) {
            sizeHardHalfCap = anchorHalfNom;
          }
        } else {
          // Shift moving plane outward (+(movHalf+anchorHalf)) for GX so inscribed gap hits targetExtDev,
          // or inward (-(movHalf+anchorHalf)) for GN so circumscribed envelope hits targetExtDev!
          const offsetMag = movHalf + anchorHalf;
          const totalShift = op === 'GX' ? targetExtDev + offsetMag : targetExtDev - offsetMag;
          meanNormalShiftMm = dirSign * totalShift;
          if (!lim.hasExplicitTol) {
            sizeOverrideGovTol = 2 * 0.22 * halfBandMm;
          } else if (selfExpHalf !== null && selfExpHalf > movHalfNom) {
            sizeHardHalfCap = movHalfNom;
          }
        }
        sizeUtil =
          halfBandMm > 1e-9
            ? Math.min(0.95, Math.abs(targetExtDev - midDevMm * sStrength) / halfBandMm)
            : 0;
      } else if (op === 'GC') {
        // Minimax / Tschebyscheff (GC): symmetrically centered flatness waves -> mid-plane separation = targetGcDev!
        const targetGcDev = (midDevMm + Math.sin(drive.phaseAngle + 0.5) * 0.84 * halfBandMm) * sStrength;
        if (isAnchorPlane) {
          meanNormalShiftMm = 0;
          if (!lim.hasExplicitTol) sizeOverrideGovTol = 2 * 0.24 * halfBandMm;
        } else {
          meanNormalShiftMm = dirSign * targetGcDev;
          if (!lim.hasExplicitTol) sizeOverrideGovTol = 2 * 0.30 * halfBandMm;
        }
        sizeUtil =
          halfBandMm > 1e-9
            ? Math.min(0.96, Math.abs(targetGcDev - midDevMm * sStrength) / halfBandMm)
            : 0;
      } else if (op === 'E') {
        // Hüllbedingung (Taylor Principle):
        // External plate: GN <= L_max (ideal envelope -> zero flatness at MMS!) & LP_min >= L_min!
        // Internal slot:  GX >= L_min (ideal gauge block -> zero flatness at MMS!) & LP_max <= L_max!
        const pairSeed = featureSeed(`${planeSizeSpec.targetId}:${planeSizeSpec.secondaryTargetId ?? ''}`);
        const lambda = 0.5 * (1 + Math.sin(drive.phaseAngle + pairSeed * 0.4 + 0.35));
        const u = -0.35 + 1.32 * lambda; // +0.97 near MMS (flat!), -0.35 near LMS (wavy!)
        const meanSepDev = (midDevMm + (isInternalPair ? -u : u) * halfBandMm) * sStrength;
        const clearMms = Math.max(0, (1 - u) * halfBandMm * sStrength);
        const clearLms = Math.max(0, (1 + u) * halfBandMm * sStrength);
        const totalHalf = Math.min(0.88 * clearMms, 0.88 * clearLms);

        const rawAnchorHalf = 0.32 * totalHalf;
        const anchorHalf =
          isAnchorPlane
            ? selfExpHalf !== null ? Math.min(rawAnchorHalf, selfExpHalf) : rawAnchorHalf
            : partnerExpHalf !== null ? Math.min(rawAnchorHalf, partnerExpHalf) : rawAnchorHalf;
        const movHalf = Math.max(0, totalHalf - anchorHalf);

        if (isAnchorPlane) {
          meanNormalShiftMm = 0;
          if (!lim.hasExplicitTol) {
            sizeOverrideGovTol = sStrength > 1e-6 ? (2 * anchorHalf) / (FULL_ZONE_UTIL * sStrength) : 0;
          } else {
            sizeHardHalfCap = anchorHalf;
          }
        } else {
          meanNormalShiftMm = dirSign * meanSepDev;
          if (!lim.hasExplicitTol) {
            sizeOverrideGovTol = sStrength > 1e-6 ? (2 * movHalf) / (FULL_ZONE_UTIL * sStrength) : 0;
          } else {
            sizeHardHalfCap = movHalf;
          }
        }
        sizeUtil =
          halfBandMm > 1e-9
            ? Math.min(0.99, (Math.abs(meanSepDev - midDevMm * sStrength) + totalHalf) / halfBandMm)
            : 0;
      }
    }

    // Special ISO 8015 case: Form-only (Flatness) on a non-datum plane (disabled when coupled to parallel_planes size so distance stays bounded!)
    if (lim.governingKind === 'form' && !lim.isPrimaryDatum && !planeSizeSpec && lim.oriMm > 1e-6) {
      const tiltMag = Math.min(1, Math.hypot(drive.tiltX, drive.tiltY));
      const maxFormOnlyTiltVis = Math.min(R * 0.08, model.diag * 0.022);
      const freeTiltHalfVis = Math.min(0.5 * lim.oriMm * 0.9 * tiltMag * visualScale, maxFormOnlyTiltVis);
      if (freeTiltHalfVis > 1e-6) {
        const tx = (drive.tiltX * Math.cos(seed * 0.35) - drive.tiltY * Math.sin(seed * 0.35)) / Math.max(1e-6, Math.hypot(drive.tiltX, drive.tiltY));
        const ty = (drive.tiltY * Math.cos(seed * 0.35) + drive.tiltX * Math.sin(seed * 0.35)) / Math.max(1e-6, Math.hypot(drive.tiltX, drive.tiltY));
        const slope = freeTiltHalfVis / R;
        const tiltedN = vUnit(
          vSub(n0, vAdd(vScale(e1_0, slope * tx), vScale(e2_0, slope * ty))),
        );
        frameNormal = tiltedN;
        rotateFn = (v: Vec3) => rotateVectorBetween(v, n0, tiltedN);
      }
    }

    // Physical budgets in real mm — symmetrically centered to touch BOTH ±t/2 planes at 100% strength!
    const isFormOnly = lim.governingKind === 'form';
    const govTol =
      sizeOverrideGovTol !== null
        ? sizeOverrideGovTol
        : isFormOnly
          ? lim.formMm
          : lim.oriMm > 0
            ? lim.oriMm
            : lim.formMm;
    const govHalf = 0.5 * govTol;
    let targetHalf = govHalf * FULL_ZONE_UTIL * sStrength;
    if (sizeHardHalfCap !== null && targetHalf > sizeHardHalfCap) {
      targetHalf = sizeHardHalfCap;
    }

    const waveSign = drive.waveAmp < 0 ? -1 : 1;
    const wWeight = Math.abs(state.playing ? drive.waveAmp : state.wave);
    const tWeight = !isFormOnly && !suppressPlaneTiltForSize && (lim.oriMm > 0 || sizeOverrideGovTol !== null)
      ? (state.playing ? Math.hypot(drive.tiltX, drive.tiltY) : Math.abs(state.tilt))
      : 0;

    const dispMm = new Float64Array(nVerts);
    const wnArr = new Float64Array(nVerts);
    const tnArr = new Float64Array(nVerts);
    for (let i = 0; i < nVerts; i++) {
      wnArr[i] = waveSign * ((rawWave[i] - wMid) / (0.5 * wSpan)); // exact [-1, +1]
      tnArr[i] = tMax - tMin > 1e-9 ? (rawTilt[i] - tMid) / (0.5 * tSpan) : 0; // exact [-1, +1]
    }

    if (targetHalf > 1e-9 && (wWeight > 1e-6 || tWeight > 1e-6)) {
      if (isFormOnly || tWeight <= 1e-6) {
        // Pure form wave (or user zeroed tilt): touches both +targetHalf and -targetHalf!
        const manualWaveFactor = state.playing ? 1 : Math.min(1, wWeight / 0.5);
        const effHalf = isFormOnly
          ? targetHalf * manualWaveFactor
          : (lim.hasFormTol ? Math.min(targetHalf, 0.5 * lim.formMm * FULL_ZONE_UTIL * sStrength) : targetHalf) * manualWaveFactor;
        for (let i = 0; i < nVerts; i++) {
          dispMm[i] = wnArr[i] * effHalf;
        }
      } else if (lim.hasFormTol && lim.formMm < govTol - 1e-9) {
        // Orientation/Location plane WITH explicit tighter Flatness refinement:
        // Bound wave strictly to explicit flatness, then solve exact tilt amplitude so combined span touches ±targetHalf!
        const formHalfCap = Math.min(
          targetHalf,
          0.5 * lim.formMm * FULL_ZONE_UTIL * sStrength * (state.playing ? 1 : Math.min(1, wWeight / 0.5)),
        );
        const evalHalfSpan = (alpha: number): { half: number; mid: number } => {
          let lo = Infinity;
          let hi = -Infinity;
          for (let i = 0; i < nVerts; i++) {
            const val = wnArr[i] * formHalfCap + tnArr[i] * alpha;
            if (val < lo) lo = val;
            if (val > hi) hi = val;
          }
          return { half: 0.5 * (hi - lo), mid: 0.5 * (hi + lo) };
        };
        let aLo = 0;
        let aHi = targetHalf * 2.5;
        for (let iter = 0; iter < 18; iter++) {
          const aMid = 0.5 * (aLo + aHi);
          if (evalHalfSpan(aMid).half < targetHalf) aLo = aMid;
          else aHi = aMid;
        }
        const alpha = 0.5 * (aLo + aHi);
        const { mid } = evalHalfSpan(alpha);
        for (let i = 0; i < nVerts; i++) {
          dispMm[i] = wnArr[i] * formHalfCap + tnArr[i] * alpha - mid;
        }
      } else {
        // Combined wave + tilt normalized symmetrically to exact [-targetHalf, +targetHalf]!
        let lo = Infinity;
        let hi = -Infinity;
        for (let i = 0; i < nVerts; i++) {
          const val = wnArr[i] * (0.42 * wWeight) + tnArr[i] * (0.72 * tWeight);
          dispMm[i] = val;
          if (val < lo) lo = val;
          if (val > hi) hi = val;
        }
        const halfRaw = 0.5 * (hi - lo);
        const midRaw = 0.5 * (hi + lo);
        const scale = halfRaw > 1e-9 ? targetHalf / halfRaw : 0;
        for (let i = 0; i < nVerts; i++) {
          dispMm[i] = (dispMm[i] - midRaw) * scale;
        }
      }
    }

    // For GG parallel planes, subtract exact vertex mean so L2 mean plane stays strictly at meanNormalShiftMm
    if (enforceZeroMeanForGG && nVerts > 0) {
      let sumD = 0;
      for (let i = 0; i < nVerts; i++) sumD += dispMm[i];
      const meanD = sumD / nVerts;
      for (let i = 0; i < nVerts; i++) dispMm[i] -= meanD;
    }

    let dMin = Infinity;
    let dMax = -Infinity;
    let maxAbs = 0;
    for (let i = 0; i < nVerts; i++) {
      const d = dispMm[i];
      if (d < dMin) dMin = d;
      if (d > dMax) dMax = d;
      if (Math.abs(d) > maxAbs) maxAbs = Math.abs(d);
    }
    if (!Number.isFinite(dMin)) {
      dMin = 0;
      dMax = 0;
    }

    // Hard safety guard strictly < 1.0 of governing half-zone (skipped for GG zero-mean unconstrained wave)
    const hardCap = govHalf * 0.998;
    const safety =
      !enforceZeroMeanForGG && maxAbs > hardCap && maxAbs > 1e-9 ? hardCap / maxAbs : 1.0;

    // Shared visual scale: for parallel_planes size specs, both faces share an identical visual cap so measurement is exact!
    let effVisScale = visualScale;
    if (planeSizeSpec) {
      const maxSizeMag = Math.max(Math.abs(planeSizeSpec.upperDevMm), Math.abs(planeSizeSpec.lowerDevMm), 1e-6);
      const maxVisSpan = Math.max(0.5, 0.35 * planeSizeSpec.nominalMm);
      if (maxSizeMag * visualScale > maxVisSpan) {
        effVisScale = maxVisSpan / maxSizeMag;
      }
    } else if (!lim.hasExplicitTol && maxAbs * safety > 1e-9) {
      const maxFreeVis = Math.min(R * 0.13, model.diag * 0.032);
      if (maxAbs * safety * visualScale > maxFreeVis) {
        effVisScale = maxFreeVis / (maxAbs * safety);
      }
    }

    if (Math.abs(meanNormalShiftMm) > 1e-9) {
      frameOrigin = vAdd(frameOrigin, vScale(frameNormal, meanNormalShiftMm * effVisScale));
    }

    const needRotate = frameNormal[0] !== n0[0] || frameNormal[1] !== n0[1] || frameNormal[2] !== n0[2];
    const originMoved =
      frameOrigin[0] !== feat.origin[0]
      || frameOrigin[1] !== feat.origin[1]
      || frameOrigin[2] !== feat.origin[2];

    for (let i = 0; i < nVerts; i++) {
      const dScaled = dispMm[i] * safety * effVisScale;
      if (needRotate || originMoved) {
        const rotRel = rotateFn([relXs[i], relYs[i], relZs[i]]);
        out[i * 3] = frameOrigin[0] + rotRel[0] + frameNormal[0] * dScaled;
        out[i * 3 + 1] = frameOrigin[1] + rotRel[1] + frameNormal[1] * dScaled;
        out[i * 3 + 2] = frameOrigin[2] + rotRel[2] + frameNormal[2] * dScaled;
      } else {
        out[i * 3] = src[i * 3] + frameNormal[0] * dScaled;
        out[i * 3 + 1] = src[i * 3 + 1] + frameNormal[1] * dScaled;
        out[i * 3 + 2] = src[i * 3 + 2] + frameNormal[2] * dScaled;
      }
    }

    const finalMaxAbs = maxAbs * safety;
    const finalSpan = (dMax - dMin) * safety;
    const gdtUtil = lim.hasExplicitTol && govHalf > 1e-9 ? finalMaxAbs / govHalf : 0;
    return {
      positions: out,
      maxNormalDispMm: finalMaxAbs,
      maxFormSpanMm: finalSpan,
      maxRadialDispMm: 0,
      utilizationRatio: Math.max(gdtUtil, sizeUtil),
      isFreeDeform: !lim.hasExplicitTol && !planeSizeSpec,
      floatingOrigin: [...frameOrigin],
      floatingAxis: [...frameNormal],
      effectiveVisualScale: effVisScale,
      meanNormalShiftMm,
    };
  }

  // --- CONICAL FACE (DEDICATED EXACT PERPENDICULAR CONTAINMENT!) ---
  if (feat.type === 'cone') {
    const taper = computeConeTaper(feat);
    const ax0 = taper.ax0;
    const [e1_0, e2_0] = orthoBasis(ax0);
    const active = tolerances.filter((t) => t.active);
    const coneAxis = model.features.find((f) => f.type === 'axis' && f.parentId === feat.id);

    // Distinguish conical surface-zone tolerances (∠ / ⎯ / ⌖ on cone face) from cylindrical axis-zone tolerances (◎ / A00x)
    const surfTols = active.filter((t) => t.targetId === feat.id && !usesDiameterZone(t.type, 'cone'));
    const axisTols = active.filter(
      (t) =>
        (coneAxis && t.targetId === coneAxis.id)
        || (t.targetId === feat.id && usesDiameterZone(t.type, 'cone')),
    );

    const hasConeSurfaceTol = surfTols.length > 0;
    const hasConeAxisTol = axisTols.length > 0;

    // SUB-CASE A: Cone governed by a conical surface tolerance (∠, ⎯, ⌖ on cone face) or untoleranced free cone!
    if (hasConeSurfaceTol || !lim.hasExplicitTol) {
      let surfTolMm = lim.oriMm > 0 ? lim.oriMm : lim.freeMm;
      let surfKind: 'location' | 'orientation' | 'form' | 'free' = 'free';
      let surfRefDatums: DatumLabel[] = [];

      if (hasConeSurfaceTol) {
        const pickMin = (list: ToleranceSpec[]): ToleranceSpec | null =>
          list.length > 0 ? list.reduce((a, b) => (a.valueMm <= b.valueMm ? a : b)) : null;
        const loc = pickMin(surfTols.filter((t) => t.type === 'position' || t.type === 'coaxiality'));
        const ori = pickMin(
          surfTols.filter((t) => t.type === 'angularity' || t.type === 'perpendicularity' || t.type === 'parallelism'),
        );
        const frm = pickMin(surfTols.filter((t) => t.type === 'straightness' || t.type === 'flatness' || t.type === 'cylindricity'));
        if (loc) {
          surfTolMm = loc.valueMm;
          surfKind = 'location';
          surfRefDatums = [...loc.datums];
        } else if (ori) {
          surfTolMm = ori.valueMm;
          surfKind = 'orientation';
          surfRefDatums = [...ori.datums];
        } else if (frm) {
          surfTolMm = frm.valueMm;
          surfKind = 'form';
          surfRefDatums = [];
        }
      }

      const zoneFrame =
        surfRefDatums.length > 0 && assocCtx
          ? resolveToleranceZoneFrame(surfKind, surfRefDatums, feat, model, assocCtx)
          : null;
      const frameOrigin = zoneFrame ? zoneFrame.origin : taper.nomMid;
      const frameAxis = zoneFrame ? zoneFrame.axis : ax0;
      const rotFn: (v: Vec3) => Vec3 = zoneFrame ? zoneFrame.rotateDir : (v: Vec3): Vec3 => [v[0], v[1], v[2]];

      const halfTolMm = 0.5 * surfTolMm;
      const shells = computeConeZoneShells(feat, halfTolMm, visualScale);
      let effVisScale = shells.effVisScale;
      if (!lim.hasExplicitTol && halfTolMm > 1e-9) {
        const maxR = Math.max(taper.rBot, taper.rTop, 1.5);
        const maxFreeRadOff = Math.min(maxR * 0.14, model.diag * 0.026);
        const rawFreeRadOff = (halfTolMm * effVisScale) / Math.max(0.15, taper.cosA);
        if (rawFreeRadOff > maxFreeRadOff) {
          effVisScale = (maxFreeRadOff * Math.max(0.15, taper.cosA)) / halfTolMm;
        }
      }

      const waveSign = drive.waveAmp < 0 ? -1 : 1;
      const wWeight = Math.abs(state.playing ? drive.waveAmp : state.wave);
      const tWeight = state.playing ? Math.hypot(drive.tiltX, drive.tiltY) : Math.abs(state.tilt);
      const isFormOnlyCone = surfKind === 'form';
      const driveActive = isFormOnlyCone ? wWeight > 1e-6 : wWeight > 1e-6 || tWeight > 1e-6;

      const rawPerp = new Float64Array(nVerts);
      const rNomArr = new Float64Array(nVerts);
      const radUnitX = new Float64Array(nVerts);
      const radUnitY = new Float64Array(nVerts);
      const radUnitZ = new Float64Array(nVerts);
      const baseXs = new Float64Array(nVerts);
      const baseYs = new Float64Array(nVerts);
      const baseZs = new Float64Array(nVerts);

      let pMin = Infinity;
      let pMax = -Infinity;

      for (let i = 0; i < nVerts; i++) {
        const p: Vec3 = [src[i * 3], src[i * 3 + 1], src[i * 3 + 2]];
        const rel0 = vSub(p, feat.origin);
        const s = vDot(rel0, ax0);
        const u = vDot(rel0, e1_0);
        const v = vDot(rel0, e2_0);
        const theta = Math.atan2(v, u);
        const tau = ((s - feat.axialMin) / taper.len) * 2 - 1;

        const relMid = vSub(p, taper.nomMid);
        const rotRel = zoneFrame ? rotFn(relMid) : relMid;
        baseXs[i] = frameOrigin[0] + rotRel[0];
        baseYs[i] = frameOrigin[1] + rotRel[1];
        baseZs[i] = frameOrigin[2] + rotRel[2];

        const radialNom = vSub(rel0, vScale(ax0, s));
        const rNom = Math.hypot(radialNom[0], radialNom[1], radialNom[2]);
        rNomArr[i] = rNom;
        const ru: Vec3 = rNom > 1e-5 ? vUnit(zoneFrame ? rotFn(radialNom) : radialNom) : [0, 0, 0];
        radUnitX[i] = ru[0];
        radUnitY[i] = ru[1];
        radUnitZ[i] = ru[2];

        const waveMode = waveSign * (0.45 + 0.55 * wWeight) * rawAsymmetricCylinderWave(theta, tau, seed, drive.phaseAngle);
        let val = waveMode;
        if (!isFormOnlyCone) {
          // Textbook ISO 1101 cone angularity/location error: half-angle taper error + directional lean + asymmetric lobing
          const taperMode = (drive.tiltX * 0.72 + 0.28 * Math.sin(drive.phaseAngle + seed)) * tau;
          const leanMode =
            (drive.tiltX * Math.cos(theta + seed * 0.4) + drive.tiltY * Math.sin(theta + seed * 0.4)) *
            (0.6 * tau + 0.25);
          val = (tWeight > 1e-6 ? 0.55 * taperMode + 0.55 * leanMode : 0) + 0.48 * wWeight * waveMode;
        }
        rawPerp[i] = val;
        // Exclude degenerate exact-apex vertices (rNom ~ 0) from min/max normalization
        if (rNom > 1e-4) {
          if (val < pMin) pMin = val;
          if (val > pMax) pMax = val;
        }
      }

      const pSpan = Number.isFinite(pMin) ? Math.max(1e-6, pMax - pMin) : 1;
      const pMid = Number.isFinite(pMin) ? 0.5 * (pMin + pMax) : 0;
      const manualFactor = state.playing
        ? 1
        : Math.min(1, Math.max(wWeight, isFormOnlyCone ? 0 : tWeight) / 0.35);
      const targetHalfPerpMm = driveActive ? halfTolMm * FULL_AXIS_UTIL * sStrength * manualFactor : 0;
      const cosSafe = Math.max(0.15, taper.cosA);

      let maxPerpErrMm = 0;
      let maxRadErrMm = 0;

      for (let i = 0; i < nVerts; i++) {
        const rNom = rNomArr[i];
        let drVis = 0;
        if (rNom > 1e-4 && targetHalfPerpMm > 1e-9) {
          const pn = (rawPerp[i] - pMid) / (0.5 * pSpan); // exact [-1, +1]
          const dPerpMm = pn * targetHalfPerpMm;
          drVis = (dPerpMm / cosSafe) * effVisScale;
          // Never push a vertex across the cone axis (r < 0); clamping strictly reduces |d_perp|!
          if (rNom + drVis < 0) drVis = -rNom;
          const actualRadMm = Math.abs(drVis) / Math.max(1e-9, effVisScale);
          const actualPerpMm = actualRadMm * taper.cosA;
          if (actualPerpMm > maxPerpErrMm) maxPerpErrMm = actualPerpMm;
          if (actualRadMm > maxRadErrMm) maxRadErrMm = actualRadMm;
        }
        out[i * 3] = baseXs[i] + radUnitX[i] * drVis;
        out[i * 3 + 1] = baseYs[i] + radUnitY[i] * drVis;
        out[i * 3 + 2] = baseZs[i] + radUnitZ[i] * drVis;
      }

      return {
        positions: out,
        maxNormalDispMm: maxPerpErrMm,
        maxFormSpanMm: maxPerpErrMm * 2,
        maxRadialDispMm: maxRadErrMm,
        utilizationRatio: lim.hasExplicitTol && halfTolMm > 1e-9 ? Math.min(0.999, maxPerpErrMm / halfTolMm) : 0,
        isFreeDeform: !lim.hasExplicitTol,
        floatingOrigin: [...frameOrigin],
        floatingAxis: [...frameAxis],
        effectiveVisualScale: effVisScale,
      };
    }

    // SUB-CASE B: Cone governed ONLY by an axis tolerance (◎ on cone, or ⎯/⊥/∥/∠/⌖/◎ on cone centerline A00x)
    const axisProf = prepareAxisProfile(feat, model, tolerances, state, visualScale, assocCtx, datums);
    const zoneFrame =
      lim.governingRefDatums.length > 0 && assocCtx
        ? resolveToleranceZoneFrame(lim.governingKind, lim.governingRefDatums, feat, model, assocCtx)
        : null;
    const frameOrigin = zoneFrame ? zoneFrame.origin : taper.nomMid;
    const frameAxis = zoneFrame ? zoneFrame.axis : ax0;
    const rotFn: (v: Vec3) => Vec3 = zoneFrame ? zoneFrame.rotateDir : (v: Vec3): Vec3 => [v[0], v[1], v[2]];

    const rawRad = new Float64Array(nVerts);
    const sVals = new Float64Array(nVerts);
    const rNomArr = new Float64Array(nVerts);
    const radUnitX = new Float64Array(nVerts);
    const radUnitY = new Float64Array(nVerts);
    const radUnitZ = new Float64Array(nVerts);
    const baseXs = new Float64Array(nVerts);
    const baseYs = new Float64Array(nVerts);
    const baseZs = new Float64Array(nVerts);
    let rMin = Infinity;
    let rMax = -Infinity;

    for (let i = 0; i < nVerts; i++) {
      const p: Vec3 = [src[i * 3], src[i * 3 + 1], src[i * 3 + 2]];
      const rel0 = vSub(p, feat.origin);
      const s = vDot(rel0, ax0);
      sVals[i] = s;
      const u = vDot(rel0, e1_0);
      const v = vDot(rel0, e2_0);
      const theta = Math.atan2(v, u);
      const tau = ((s - feat.axialMin) / taper.len) * 2 - 1;
      const rw = rawAsymmetricCylinderWave(theta, tau, seed, drive.phaseAngle);
      rawRad[i] = rw;
      if (rw < rMin) rMin = rw;
      if (rw > rMax) rMax = rw;

      const relMid = vSub(p, taper.nomMid);
      const rotRel = zoneFrame ? rotFn(relMid) : relMid;
      baseXs[i] = frameOrigin[0] + rotRel[0];
      baseYs[i] = frameOrigin[1] + rotRel[1];
      baseZs[i] = frameOrigin[2] + rotRel[2];

      const radialNom = vSub(rel0, vScale(ax0, s));
      const rNom = Math.hypot(radialNom[0], radialNom[1], radialNom[2]);
      rNomArr[i] = rNom;
      const ru: Vec3 = rNom > 1e-5 ? vUnit(zoneFrame ? rotFn(radialNom) : radialNom) : [0, 0, 0];
      radUnitX[i] = ru[0];
      radUnitY[i] = ru[1];
      radUnitZ[i] = ru[2];
    }

    const rSpan = Math.max(1e-6, rMax - rMin);
    const rMid = 0.5 * (rMin + rMax);
    const axisTolMm = lim.axisMm > 0 ? lim.axisMm : lim.formMm;
    const subtleFormHalfMm = 0.5 * axisTolMm * 0.2 * sStrength * Math.min(1, Math.abs(drive.waveAmp));
    const waveSign = drive.waveAmp < 0 ? -1 : 1;
    const radVisScale = axisProf.visualDispScale;

    let maxRadErr = 0;
    let maxUtil = 0;

    for (let i = 0; i < nVerts; i++) {
      const s = sVals[i];
      const rn = waveSign * ((rawRad[i] - rMid) / (0.5 * rSpan));
      let drVis = rNomArr[i] > 1e-4 ? rn * subtleFormHalfMm * radVisScale : 0;
      if (rNomArr[i] + drVis < 0) drVis = -rNomArr[i];
      const drMm = Math.abs(drVis) / Math.max(1e-9, radVisScale);
      if (drMm > maxRadErr) maxRadErr = drMm;

      const axRes = evalPreparedAxis(axisProf, s);
      const frameAxPt = vAdd(frameOrigin, vScale(frameAxis, s - taper.midS));
      const shiftVis = vSub(axRes.point, frameAxPt);

      if (hasConeAxisTol && axRes.zoneRadiusMm > 1e-9) {
        maxUtil = Math.max(maxUtil, axRes.radialOffsetMm / axRes.zoneRadiusMm);
      }

      out[i * 3] = baseXs[i] + shiftVis[0] + radUnitX[i] * drVis;
      out[i * 3 + 1] = baseYs[i] + shiftVis[1] + radUnitY[i] * drVis;
      out[i * 3 + 2] = baseZs[i] + shiftVis[2] + radUnitZ[i] * drVis;
    }

    const pStart = evalPreparedAxis(axisProf, feat.axialMin).point;
    const pEnd = evalPreparedAxis(axisProf, feat.axialMax).point;
    const floatAxis = vUnit(vSub(pEnd, pStart));
    const floatMid: Vec3 = [
      0.5 * (pStart[0] + pEnd[0]),
      0.5 * (pStart[1] + pEnd[1]),
      0.5 * (pStart[2] + pEnd[2]),
    ];

    return {
      positions: out,
      maxNormalDispMm: maxRadErr,
      maxFormSpanMm: maxRadErr * 2,
      maxRadialDispMm: maxRadErr,
      utilizationRatio: hasConeAxisTol ? Math.min(0.999, maxUtil) : 0,
      isFreeDeform: false,
      floatingOrigin: floatMid,
      floatingAxis: floatAxis,
      effectiveVisualScale: radVisScale,
    };
  }

  // --- CYLINDRICAL FACE ---
  if (feat.type === 'cylinder') {
    const ax0 = vUnit(feat.axis);
    const [e1_0, e2_0] = orthoBasis(ax0);
    const axMin = feat.axialMin;
    const axMax = feat.axialMax;
    const midS = 0.5 * (axMin + axMax);
    const len = Math.max(1e-3, axMax - axMin);
    const nomMid = vAdd(feat.origin, vScale(ax0, midS));

    const active = tolerances.filter((t) => t.active);
    const cylTols = active.filter((t) => t.targetId === feat.id && t.type === 'cylindricity');
    const explicitCylTol =
      cylTols.length > 0 ? Math.min(...cylTols.map((t) => t.valueMm)) : 0;
    const hasStraightnessOrAxisTol = active.some(
      (t) =>
        (t.targetId === feat.id && t.type !== 'cylindricity')
        || (model.features.some((f) => f.type === 'axis' && f.parentId === feat.id && f.id === t.targetId)),
    );
    const isPureCylindricity = lim.governingKind === 'form' && explicitCylTol > 0 && !hasStraightnessOrAxisTol;
    const cylSizeSpec =
      sizeSpec?.kind === 'cylinder_diameter' && sizeSpec.upperDevMm > sizeSpec.lowerDevMm
        ? sizeSpec
        : null;

    // Prepare axis deformation profile ONCE (coupled to DRF & ISO 14405-1 size operators!)
    const axisProf = prepareAxisProfile(
      feat,
      model,
      tolerances,
      state,
      visualScale,
      assocCtx,
      datums,
      sizeTolerances,
    );
    const zoneFrame =
      lim.governingRefDatums.length > 0 && assocCtx
        ? resolveToleranceZoneFrame(lim.governingKind, lim.governingRefDatums, feat, model, assocCtx)
        : null;
    const frameOrigin = zoneFrame ? zoneFrame.origin : nomMid;
    const frameAxis = zoneFrame ? zoneFrame.axis : ax0;
    const rotFn: (v: Vec3) => Vec3 = zoneFrame ? zoneFrame.rotateDir : (v: Vec3): Vec3 => [v[0], v[1], v[2]];

    const rawRad = new Float64Array(nVerts);
    const rawEven = new Float64Array(nVerts);
    const rawOdd = new Float64Array(nVerts);
    const rawBalPos = new Float64Array(nVerts);
    const rawBalSym = new Float64Array(nVerts);
    const sVals = new Float64Array(nVerts);
    const radUnitX = new Float64Array(nVerts);
    const radUnitY = new Float64Array(nVerts);
    const radUnitZ = new Float64Array(nVerts);
    const baseXs = new Float64Array(nVerts);
    const baseYs = new Float64Array(nVerts);
    const baseZs = new Float64Array(nVerts);
    let rMin = Infinity;
    let rMax = -Infinity;
    let eMin = Infinity;
    let eMax = -Infinity;
    let oMin = Infinity;
    let oMax = -Infinity;
    let bpMin = Infinity;
    let bpMax = -Infinity;
    let bsMin = Infinity;
    let bsMax = -Infinity;

    for (let i = 0; i < nVerts; i++) {
      const p: Vec3 = [src[i * 3], src[i * 3 + 1], src[i * 3 + 2]];
      const rel0 = vSub(p, feat.origin);
      const s = vDot(rel0, ax0);
      sVals[i] = s;
      const u = vDot(rel0, e1_0);
      const v = vDot(rel0, e2_0);
      const theta = Math.atan2(v, u);
      const tau = ((s - axMin) / len) * 2 - 1;

      if (cylSizeSpec) {
        const op = cylSizeSpec.operator;
        if (op === 'GX' || op === 'GN') {
          const bp = rawBalancedCylinderPositiveWave(theta, tau, seed, drive.phaseAngle);
          rawBalPos[i] = bp;
          if (bp < bpMin) bpMin = bp;
          if (bp > bpMax) bpMax = bp;
        } else if (op === 'GC') {
          const bs = rawBalancedCylinderSymmetricWave(theta, tau, seed, drive.phaseAngle);
          rawBalSym[i] = bs;
          if (bs < bsMin) bsMin = bs;
          if (bs > bsMax) bsMax = bs;
        } else {
          const ev = rawEvenCylinderSizeWave(theta, tau, seed, drive.phaseAngle);
          const od = rawOddCylinderFormWave(theta, tau, seed, drive.phaseAngle);
          rawEven[i] = ev;
          rawOdd[i] = od;
          if (ev < eMin) eMin = ev;
          if (ev > eMax) eMax = ev;
          if (od < oMin) oMin = od;
          if (od > oMax) oMax = od;
        }
      } else {
        const rw = rawAsymmetricCylinderWave(theta, tau, seed, drive.phaseAngle);
        rawRad[i] = rw;
        if (rw < rMin) rMin = rw;
        if (rw > rMax) rMax = rw;
      }

      const relMid = vSub(p, nomMid);
      const rotRel = zoneFrame ? rotFn(relMid) : relMid;
      baseXs[i] = frameOrigin[0] + rotRel[0];
      baseYs[i] = frameOrigin[1] + rotRel[1];
      baseZs[i] = frameOrigin[2] + rotRel[2];

      const radialNom = vSub(rel0, vScale(ax0, s));
      const ru = vUnit(zoneFrame ? rotFn(radialNom) : radialNom);
      radUnitX[i] = ru[0];
      radUnitY[i] = ru[1];
      radUnitZ[i] = ru[2];
    }

    const rSpan = Math.max(1e-6, rMax - rMin);
    const rMid = 0.5 * (rMin + rMax);
    const eSpan = Math.max(1e-6, eMax - eMin);
    const eMid = 0.5 * (eMin + eMax);
    const oSpan = Math.max(1e-6, oMax - oMin);
    const oMid = 0.5 * (oMin + oMax);
    const bpSpan = Math.max(1e-6, bpMax - bpMin);
    const bsSpan = Math.max(1e-6, bsMax - bsMin);
    const bsMid = 0.5 * (bsMin + bsMax);

    const waveSign = drive.waveAmp < 0 ? -1 : 1;
    const wWeight = Math.abs(state.playing ? drive.waveAmp : state.wave);
    const manualWaveFactor = state.playing ? 1 : Math.min(1, wWeight / 0.5);
    const radialTol = explicitCylTol > 0 ? explicitCylTol : lim.formMm > 0 ? lim.formMm : lim.oriMm * 0.45;
    const cylR = Math.max(1, feat.radius ?? 8);

    const drMmArr = new Float64Array(nVerts);
    let meanRadiusShiftMm = 0;
    let maxRadErr = 0;
    let maxFormDevFromMean = 0;
    let sizeUtil = 0;

    if (cylSizeSpec) {
      const op = cylSizeSpec.operator;
      const midDevMm = 0.5 * (cylSizeSpec.lowerDevMm + cylSizeSpec.upperDevMm);
      const halfBandMm = 0.5 * (cylSizeSpec.upperDevMm - cylSizeSpec.lowerDevMm);
      const lpDrive = state.playing ? 1 : Math.min(1, Math.max(wWeight, 0.5) / 0.5);

      if (op === 'LP') {
        // ISO 14405-1 (LP) Local Two-Point Diameter:
        // Even harmonics directly drive d_LP(s,θ) = d_nom + 2*meanRad + 2*dr_even(s,θ) across [d_min, d_max],
        // while odd harmonics (3-lobe Gleichdick) cancel in two-point measurement (ISO 8015 Independence!).
        const lpHalfRadTarget = 0.5 * halfBandMm * FULL_AXIS_UTIL * sStrength * lpDrive;

        if (explicitCylTol > 0) {
          const cylHalf = 0.5 * explicitCylTol * FULL_AXIS_UTIL * sStrength * manualWaveFactor;
          const evenAmp = Math.min(lpHalfRadTarget, cylHalf * 0.72);
          const rawForm = new Float64Array(nVerts);
          let fMin = Infinity;
          let fMax = -Infinity;
          for (let i = 0; i < nVerts; i++) {
            const en = waveSign * ((rawEven[i] - eMid) / (0.5 * eSpan));
            const on = waveSign * ((rawOdd[i] - oMid) / (0.5 * oSpan));
            const v = en * evenAmp + on * (cylHalf * 0.45);
            rawForm[i] = v;
            if (v < fMin) fMin = v;
            if (v > fMax) fMax = v;
          }
          const fHalf = Math.max(1e-9, 0.5 * (fMax - fMin));
          const fMid = 0.5 * (fMax + fMin);
          const fScale = fHalf > cylHalf ? cylHalf / fHalf : 1.0;

          const actualEvenHalfDiam = 2 * evenAmp * fScale;
          const breathHalfDiam = Math.max(0, halfBandMm * FULL_AXIS_UTIL * sStrength - actualEvenHalfDiam);
          meanRadiusShiftMm = 0.5 * (midDevMm * sStrength + Math.sin(drive.phaseAngle + seed * 0.5) * breathHalfDiam);

          for (let i = 0; i < nVerts; i++) {
            const fDev = (rawForm[i] - fMid) * fScale;
            const dr = meanRadiusShiftMm + fDev;
            drMmArr[i] = dr;
            if (Math.abs(dr) > maxRadErr) maxRadErr = Math.abs(dr);
            if (Math.abs(fDev) > maxFormDevFromMean) maxFormDevFromMean = Math.abs(fDev);
          }
          sizeUtil =
            halfBandMm > 1e-9
              ? Math.min(0.996, (Math.abs(2 * meanRadiusShiftMm - midDevMm * sStrength) + actualEvenHalfDiam) / halfBandMm)
              : 0;
        } else {
          meanRadiusShiftMm = 0.5 * midDevMm * sStrength;
          const oddAmp = 0.14 * halfBandMm * sStrength * manualWaveFactor;
          for (let i = 0; i < nVerts; i++) {
            const en = waveSign * ((rawEven[i] - eMid) / (0.5 * eSpan));
            const on = waveSign * ((rawOdd[i] - oMid) / (0.5 * oSpan));
            const dr = meanRadiusShiftMm + en * lpHalfRadTarget + on * oddAmp;
            drMmArr[i] = dr;
            if (Math.abs(dr) > maxRadErr) maxRadErr = Math.abs(dr);
            if (Math.abs(dr - meanRadiusShiftMm) > maxFormDevFromMean) {
              maxFormDevFromMean = Math.abs(dr - meanRadiusShiftMm);
            }
          }
          sizeUtil = halfBandMm > 1e-9 ? Math.min(0.996, (2 * lpHalfRadTarget) / halfBandMm) : 0;
        }
      } else if (op === 'GG') {
        // ISO 14405-1 (GG) Gauß-Größenmaß (L2):
        // Mean diameter d_GG breathes strictly across [d_min, d_max] while zero-mean lobing oscillates around it!
        const ggDiamDev = (midDevMm + Math.sin(drive.phaseAngle + seed * 0.4) * 0.88 * halfBandMm) * sStrength;
        meanRadiusShiftMm = 0.5 * ggDiamDev;
        const formAmp =
          (explicitCylTol > 0
            ? 0.5 * explicitCylTol * FULL_AXIS_UTIL
            : 0.42 * halfBandMm) * sStrength * manualWaveFactor;
        const rawForm = new Float64Array(nVerts);
        let fMin = Infinity,
          fMax = -Infinity,
          fSum = 0;
        for (let i = 0; i < nVerts; i++) {
          const en = waveSign * ((rawEven[i] - eMid) / (0.5 * eSpan));
          const on = waveSign * ((rawOdd[i] - oMid) / (0.5 * oSpan));
          const v = 0.62 * en + 0.38 * on;
          rawForm[i] = v;
          fSum += v;
          if (v < fMin) fMin = v;
          if (v > fMax) fMax = v;
        }
        const fMean = nVerts > 0 ? fSum / nVerts : 0;
        const fMaxDev = Math.max(1e-9, Math.abs(fMax - fMean), Math.abs(fMin - fMean));
        const fScale = formAmp / fMaxDev;
        for (let i = 0; i < nVerts; i++) {
          const fDev = (rawForm[i] - fMean) * fScale;
          const dr = meanRadiusShiftMm + fDev;
          drMmArr[i] = dr;
          if (Math.abs(dr) > maxRadErr) maxRadErr = Math.abs(dr);
          if (Math.abs(fDev) > maxFormDevFromMean) maxFormDevFromMean = Math.abs(fDev);
        }
        sizeUtil =
          halfBandMm > 1e-9
            ? Math.min(0.96, Math.abs(ggDiamDev - midDevMm * sStrength) / halfBandMm)
            : 0;
      } else if (op === 'GX' || op === 'GN') {
        // ISO 14405-1 (GX) Pferchmaß / (GN) Hüllmaß:
        // 3-fold balanced non-negative wave locks fitted axis cleanly with 3–5 crisp gold contact points!
        const extDiamDev = (midDevMm + Math.sin(drive.phaseAngle + seed * 0.4) * 0.82 * halfBandMm) * sStrength;
        const extRad = 0.5 * extDiamDev;
        const maxFormSpanRad =
          (explicitCylTol > 0
            ? Math.min(explicitCylTol * FULL_AXIS_UTIL, 0.48 * halfBandMm)
            : 0.38 * halfBandMm) * sStrength * manualWaveFactor;
        meanRadiusShiftMm = op === 'GX' ? extRad + 0.5 * maxFormSpanRad : extRad - 0.5 * maxFormSpanRad;

        for (let i = 0; i < nVerts; i++) {
          const pn = (rawBalPos[i] - bpMin) / bpSpan; // exact [0, 1], hits 0 at 3 balanced azimuths
          const dr = op === 'GX' ? extRad + pn * maxFormSpanRad : extRad - pn * maxFormSpanRad;
          drMmArr[i] = dr;
          if (Math.abs(dr) > maxRadErr) maxRadErr = Math.abs(dr);
          const fDev = Math.abs(dr - meanRadiusShiftMm);
          if (fDev > maxFormDevFromMean) maxFormDevFromMean = fDev;
        }
        sizeUtil =
          halfBandMm > 1e-9
            ? Math.min(0.95, Math.abs(extDiamDev - midDevMm * sStrength) / halfBandMm)
            : 0;
      } else if (op === 'GC') {
        // ISO 14405-1 (GC) Minimax / Tschebyscheff-Maß:
        // Symmetric 3-fold wave keeps Chebyshev center locked so d_GC = d_nom + gcDiamDev with outer & inner contacts!
        const gcDiamDev = (midDevMm + Math.sin(drive.phaseAngle + seed * 0.4) * 0.86 * halfBandMm) * sStrength;
        meanRadiusShiftMm = 0.5 * gcDiamDev;
        const formHalf =
          (explicitCylTol > 0
            ? Math.min(0.5 * explicitCylTol * FULL_AXIS_UTIL, 0.38 * halfBandMm)
            : 0.30 * halfBandMm) * sStrength * manualWaveFactor;
        for (let i = 0; i < nVerts; i++) {
          const sn = waveSign * ((rawBalSym[i] - bsMid) / (0.5 * bsSpan)); // exact [-1, +1]
          const fDev = sn * formHalf;
          const dr = meanRadiusShiftMm + fDev;
          drMmArr[i] = dr;
          if (Math.abs(dr) > maxRadErr) maxRadErr = Math.abs(dr);
          if (Math.abs(fDev) > maxFormDevFromMean) maxFormDevFromMean = Math.abs(fDev);
        }
        sizeUtil =
          halfBandMm > 1e-9
            ? Math.min(0.96, Math.abs(gcDiamDev - midDevMm * sStrength) / halfBandMm)
            : 0;
      } else if (op === 'E') {
        // ISO 14405-1 Ⓔ Hüllbedingung (Taylor Principle):
        // Form + centerline bend smoothly vanish as actual size approaches MMS (d_max external / d_min internal),
        // and open cleanly inside remaining Taylor clearance toward LMS while respecting LP_min / LP_max!
        const explicitFormCap = explicitCylTol > 0 ? 0.5 * explicitCylTol * FULL_AXIS_UTIL * sStrength : undefined;
        const taylor = computeTaylorBudget(
          cylSizeSpec,
          !!feat.isInternal,
          sStrength,
          drive,
          seed,
          true,
          explicitFormCap,
        );
        meanRadiusShiftMm = 0.5 * taylor.meanSizeDevMm;
        const formHalf = taylor.formHalfMm * (state.playing ? 1 : Math.min(1, Math.max(wWeight, 0.5) / 0.5));
        const rawForm = new Float64Array(nVerts);
        let fMin = Infinity,
          fMax = -Infinity;
        for (let i = 0; i < nVerts; i++) {
          const en = waveSign * ((rawEven[i] - eMid) / (0.5 * eSpan));
          const on = waveSign * ((rawOdd[i] - oMid) / (0.5 * oSpan));
          const v = 0.72 * en + 0.28 * on;
          rawForm[i] = v;
          if (v < fMin) fMin = v;
          if (v > fMax) fMax = v;
        }
        const fHalf = Math.max(1e-9, 0.5 * (fMax - fMin));
        const fMid = 0.5 * (fMax + fMin);
        for (let i = 0; i < nVerts; i++) {
          const fDev = ((rawForm[i] - fMid) / fHalf) * formHalf;
          const dr = meanRadiusShiftMm + fDev;
          drMmArr[i] = dr;
          if (Math.abs(dr) > maxRadErr) maxRadErr = Math.abs(dr);
          if (Math.abs(fDev) > maxFormDevFromMean) maxFormDevFromMean = Math.abs(fDev);
        }
        sizeUtil =
          halfBandMm > 1e-9
            ? Math.min(
                0.99,
                (Math.abs(taylor.meanSizeDevMm - midDevMm * sStrength) + 2 * (formHalf + taylor.bendRadMm))
                  / halfBandMm,
              )
            : 0;
      }
    } else {
      const radialHalfBudget =
        wWeight > 1e-6
          ? 0.5 * radialTol * (explicitCylTol > 0 ? FULL_AXIS_UTIL : 0.85) * sStrength * manualWaveFactor
          : 0;
      for (let i = 0; i < nVerts; i++) {
        const rn = waveSign * ((rawRad[i] - rMid) / (0.5 * rSpan)); // exact [-1, +1]
        const dr = rn * radialHalfBudget;
        drMmArr[i] = dr;
        if (Math.abs(dr) > maxRadErr) maxRadErr = Math.abs(dr);
        if (Math.abs(dr) > maxFormDevFromMean) maxFormDevFromMean = Math.abs(dr);
      }
    }

    // Visual scale guard: keep surface & centerline 1:1 synchronized for axis-coupled size ops (E / GX / GN),
    // while keeping LP / GG / GC radial scale decoupled from untoleranced free axis visual clamping.
    const isAxisCoupledSizeOp =
      !!cylSizeSpec && (cylSizeSpec.operator === 'E' || cylSizeSpec.operator === 'GX' || cylSizeSpec.operator === 'GN');
    let radVisScale = visualScale;
    if (isAxisCoupledSizeOp) {
      radVisScale = axisProf.visualDispScale;
      if (maxRadErr > 1e-9) {
        const maxSizeRadVis = Math.max(0.25, cylR * 0.45);
        if (maxRadErr * radVisScale > maxSizeRadVis) {
          radVisScale = maxSizeRadVis / maxRadErr;
        }
      }
    } else if (cylSizeSpec && maxRadErr > 1e-9) {
      const maxSizeRadVis = Math.max(0.25, cylR * 0.45);
      if (maxRadErr * visualScale > maxSizeRadVis) {
        radVisScale = maxSizeRadVis / maxRadErr;
      }
    } else if (!lim.hasExplicitTol && maxRadErr > 1e-9) {
      const maxRadVis = Math.min(cylR * 0.065, model.diag * 0.018);
      if (maxRadErr * visualScale > maxRadVis) {
        radVisScale = maxRadVis / maxRadErr;
      }
    } else if (explicitCylTol > 0 && maxRadErr > 1e-9) {
      const maxCylRadVis = Math.max(0.2, cylR - 0.42);
      if (maxRadErr * visualScale > maxCylRadVis) {
        radVisScale = maxCylRadVis / maxRadErr;
      }
    }

    let maxUtil = sizeUtil;
    for (let i = 0; i < nVerts; i++) {
      const s = sVals[i];
      const drMm = drMmArr[i];

      // For pure cylindricity (⌭), keep centerline fixed to floating axis so every vertex stays strictly
      // inside [R - t/2, R + t/2] and touches BOTH coaxial cylindricity shells!
      let shiftVis: Vec3 = [0, 0, 0];
      if (!isPureCylindricity) {
        const axRes = evalPreparedAxis(axisProf, s, isAxisCoupledSizeOp ? radVisScale : undefined);
        const frameAxPt = vAdd(frameOrigin, vScale(frameAxis, s - midS));
        shiftVis = vSub(axRes.point, frameAxPt);
        if (lim.hasExplicitTol && axRes.zoneRadiusMm > 1e-9) {
          maxUtil = Math.max(maxUtil, axRes.radialOffsetMm / axRes.zoneRadiusMm);
        }
      }

      if (lim.hasExplicitTol && explicitCylTol > 0) {
        maxUtil = Math.max(maxUtil, Math.abs(drMm - meanRadiusShiftMm) / (0.5 * explicitCylTol));
      } else if (lim.hasExplicitTol && !hasStraightnessOrAxisTol && !cylSizeSpec && radialTol > 1e-9) {
        maxUtil = Math.max(maxUtil, Math.abs(drMm) / (0.5 * radialTol));
      }

      out[i * 3] = baseXs[i] + shiftVis[0] + radUnitX[i] * drMm * radVisScale;
      out[i * 3 + 1] = baseYs[i] + shiftVis[1] + radUnitY[i] * drMm * radVisScale;
      out[i * 3 + 2] = baseZs[i] + shiftVis[2] + radUnitZ[i] * drMm * radVisScale;
    }

    let floatAxis: Vec3 = [...frameAxis];
    let floatMid: Vec3 = [...frameOrigin];
    if (!isPureCylindricity) {
      const pStart = evalPreparedAxis(axisProf, axMin, isAxisCoupledSizeOp ? radVisScale : undefined).point;
      const pEnd = evalPreparedAxis(axisProf, axMax, isAxisCoupledSizeOp ? radVisScale : undefined).point;
      floatAxis = vUnit(vSub(pEnd, pStart));
      floatMid = [
        0.5 * (pStart[0] + pEnd[0]),
        0.5 * (pStart[1] + pEnd[1]),
        0.5 * (pStart[2] + pEnd[2]),
      ];
    }

    return {
      positions: out,
      maxNormalDispMm: maxFormDevFromMean,
      maxFormSpanMm: maxFormDevFromMean * 2,
      maxRadialDispMm: maxRadErr,
      utilizationRatio: lim.hasExplicitTol || cylSizeSpec ? Math.min(0.999, maxUtil) : 0,
      isFreeDeform: !lim.hasExplicitTol && !cylSizeSpec,
      floatingOrigin: floatMid,
      floatingAxis: floatAxis,
      effectiveVisualScale: cylSizeSpec || isPureCylindricity ? radVisScale : axisProf.visualDispScale,
      meanRadiusShiftMm,
    };
  }

  // --- SPHERICAL FACE ---
  if (feat.type === 'sphere') {
    const zoneFrame =
      lim.governingRefDatums.length > 0 && assocCtx
        ? resolveToleranceZoneFrame(lim.governingKind, lim.governingRefDatums, feat, model, assocCtx)
        : null;
    const frameOrigin = zoneFrame ? zoneFrame.origin : feat.origin;
    const sphSizeSpec =
      sizeSpec?.kind === 'sphere_diameter' && sizeSpec.upperDevMm > sizeSpec.lowerDevMm
        ? sizeSpec
        : null;

    const govTol = lim.locMm > 0 ? lim.locMm : lim.oriMm > 0 ? lim.oriMm : lim.formMm;
    const govHalf = 0.5 * govTol;
    const rawRad = new Float64Array(nVerts);
    const rawBalPos = new Float64Array(nVerts);
    const ruX = new Float64Array(nVerts);
    const ruY = new Float64Array(nVerts);
    const ruZ = new Float64Array(nVerts);
    let rMin = Infinity;
    let rMax = -Infinity;
    let bpMin = Infinity;
    let bpMax = -Infinity;

    for (let i = 0; i < nVerts; i++) {
      const p: Vec3 = [src[i * 3], src[i * 3 + 1], src[i * 3 + 2]];
      const ru = vUnit(vSub(p, feat.origin));
      ruX[i] = ru[0];
      ruY[i] = ru[1];
      ruZ[i] = ru[2];
      const theta = Math.atan2(ru[1], ru[0]);
      const phiLat = Math.asin(Math.max(-1, Math.min(1, ru[2])));
      // Antipodally symmetric wave when LP / GG / E sphere size is active so d_LP(u) = d_nom + 2*dr(u)
      const rw = sphSizeSpec
        ? 0.5 *
          (rawAsymmetricCylinderWave(theta, phiLat, seed, drive.phaseAngle) +
            rawAsymmetricCylinderWave(theta + Math.PI, -phiLat, seed, drive.phaseAngle))
        : rawAsymmetricCylinderWave(theta, phiLat, seed, drive.phaseAngle);
      rawRad[i] = rw;
      if (rw < rMin) rMin = rw;
      if (rw > rMax) rMax = rw;

      if (sphSizeSpec && (sphSizeSpec.operator === 'GX' || sphSizeSpec.operator === 'GN' || sphSizeSpec.operator === 'GC')) {
        const bp = rawBalancedSpherePositiveWave(ru, seed, drive.phaseAngle);
        rawBalPos[i] = bp;
        if (bp < bpMin) bpMin = bp;
        if (bp > bpMax) bpMax = bp;
      }
    }

    const rSpan = Math.max(1e-6, rMax - rMin);
    const rMid = 0.5 * (rMin + rMax);
    const bpSpan = Math.max(1e-6, bpMax - bpMin);
    const waveSign = drive.waveAmp < 0 ? -1 : 1;
    const wWeight = Math.abs(state.playing ? drive.waveAmp : state.wave);
    const manualWaveFactor = state.playing ? 1 : Math.min(1, wWeight / 0.5);
    const tWeight = lim.oriMm > 0 || lim.locMm > 0
      ? (state.playing ? Math.hypot(drive.tiltX, drive.tiltY) : Math.abs(state.tilt))
      : 0;
    const shiftDir = vUnit([drive.tiltX || 0.7, drive.tiltY || 0.5, 0.35 * drive.bendX]);

    let effVisScale = visualScale;
    let maxDisp = 0;
    let meanRadiusShiftMm = 0;
    let sphUtil = 0;
    const originShift = vSub(frameOrigin, feat.origin);

    if (sphSizeSpec) {
      const op = sphSizeSpec.operator;
      const midDevMm = 0.5 * (sphSizeSpec.lowerDevMm + sphSizeSpec.upperDevMm);
      const halfBandMm = 0.5 * (sphSizeSpec.upperDevMm - sphSizeSpec.lowerDevMm);
      const posShiftMm = lim.hasExplicitTol && govHalf > 1e-9 ? govHalf * FULL_AXIS_UTIL * sStrength : 0;

      const drMmArr = new Float64Array(nVerts);
      let maxRadAbs = 0;

      if (op === 'LP') {
        meanRadiusShiftMm = 0.5 * midDevMm * sStrength;
        const evenRadAmp = 0.5 * halfBandMm * FULL_AXIS_UTIL * sStrength;
        for (let i = 0; i < nVerts; i++) {
          const en = waveSign * ((rawRad[i] - rMid) / (0.5 * rSpan));
          const dr = meanRadiusShiftMm + en * evenRadAmp;
          drMmArr[i] = dr;
          if (Math.abs(dr) > maxRadAbs) maxRadAbs = Math.abs(dr);
        }
        sphUtil = halfBandMm > 1e-9 ? Math.min(0.996, (2 * evenRadAmp) / halfBandMm) : 0;
      } else if (op === 'GG') {
        const ggDiamDev = (midDevMm + Math.sin(drive.phaseAngle + seed * 0.4) * 0.88 * halfBandMm) * sStrength;
        meanRadiusShiftMm = 0.5 * ggDiamDev;
        const formAmp = 0.36 * halfBandMm * sStrength * manualWaveFactor;
        let rSum = 0;
        for (let i = 0; i < nVerts; i++) rSum += rawRad[i];
        const rMean = nVerts > 0 ? rSum / nVerts : rMid;
        const rMaxDev = Math.max(1e-9, Math.abs(rMax - rMean), Math.abs(rMin - rMean));
        for (let i = 0; i < nVerts; i++) {
          const dr = meanRadiusShiftMm + waveSign * ((rawRad[i] - rMean) / rMaxDev) * formAmp;
          drMmArr[i] = dr;
          if (Math.abs(dr) > maxRadAbs) maxRadAbs = Math.abs(dr);
        }
        sphUtil = halfBandMm > 1e-9 ? Math.min(0.96, Math.abs(ggDiamDev - midDevMm * sStrength) / halfBandMm) : 0;
      } else if (op === 'GX' || op === 'GN') {
        const extDiamDev = (midDevMm + Math.sin(drive.phaseAngle + seed * 0.4) * 0.84 * halfBandMm) * sStrength;
        const extRad = 0.5 * extDiamDev;
        const formSpanRad = 0.34 * halfBandMm * sStrength * manualWaveFactor;
        meanRadiusShiftMm = op === 'GX' ? extRad + 0.5 * formSpanRad : extRad - 0.5 * formSpanRad;
        for (let i = 0; i < nVerts; i++) {
          const pn = (rawBalPos[i] - bpMin) / bpSpan;
          const dr = op === 'GX' ? extRad + pn * formSpanRad : extRad - pn * formSpanRad;
          drMmArr[i] = dr;
          if (Math.abs(dr) > maxRadAbs) maxRadAbs = Math.abs(dr);
        }
        sphUtil = halfBandMm > 1e-9 ? Math.min(0.95, Math.abs(extDiamDev - midDevMm * sStrength) / halfBandMm) : 0;
      } else if (op === 'GC') {
        const gcDiamDev = (midDevMm + Math.sin(drive.phaseAngle + seed * 0.4) * 0.86 * halfBandMm) * sStrength;
        meanRadiusShiftMm = 0.5 * gcDiamDev;
        const formHalf = 0.28 * halfBandMm * sStrength * manualWaveFactor;
        for (let i = 0; i < nVerts; i++) {
          const pn = (rawBalPos[i] - bpMin) / bpSpan;
          const dr = meanRadiusShiftMm + (2 * pn - 1) * formHalf;
          drMmArr[i] = dr;
          if (Math.abs(dr) > maxRadAbs) maxRadAbs = Math.abs(dr);
        }
        sphUtil = halfBandMm > 1e-9 ? Math.min(0.96, Math.abs(gcDiamDev - midDevMm * sStrength) / halfBandMm) : 0;
      } else if (op === 'E') {
        const taylor = computeTaylorBudget(sphSizeSpec, !!feat.isInternal, sStrength, drive, seed, false);
        meanRadiusShiftMm = 0.5 * taylor.meanSizeDevMm;
        const formHalf = taylor.formHalfMm * (state.playing ? 1 : Math.min(1, Math.max(wWeight, 0.5) / 0.5));
        for (let i = 0; i < nVerts; i++) {
          const en = waveSign * ((rawRad[i] - rMid) / (0.5 * rSpan));
          const dr = meanRadiusShiftMm + en * formHalf;
          drMmArr[i] = dr;
          if (Math.abs(dr) > maxRadAbs) maxRadAbs = Math.abs(dr);
        }
        sphUtil =
          halfBandMm > 1e-9
            ? Math.min(0.99, (Math.abs(taylor.meanSizeDevMm - midDevMm * sStrength) + 2 * formHalf) / halfBandMm)
            : 0;
      }

      const maxSphRadVis = Math.max(0.25, (feat.radius ?? 6) * 0.45);
      if (maxRadAbs * visualScale > maxSphRadVis && maxRadAbs > 1e-9) {
        effVisScale = maxSphRadVis / maxRadAbs;
      }

      for (let i = 0; i < nVerts; i++) {
        const drMm = drMmArr[i];
        const dxMm = shiftDir[0] * posShiftMm + ruX[i] * drMm;
        const dyMm = shiftDir[1] * posShiftMm + ruY[i] * drMm;
        const dzMm = shiftDir[2] * posShiftMm + ruZ[i] * drMm;
        const mag = Math.hypot(dxMm, dyMm, dzMm);
        if (mag > maxDisp) maxDisp = mag;
        out[i * 3] = src[i * 3] + originShift[0] + dxMm * effVisScale;
        out[i * 3 + 1] = src[i * 3 + 1] + originShift[1] + dyMm * effVisScale;
        out[i * 3 + 2] = src[i * 3 + 2] + originShift[2] + dzMm * effVisScale;
      }
    } else {
      const rawDx = new Float64Array(nVerts);
      const rawDy = new Float64Array(nVerts);
      const rawDz = new Float64Array(nVerts);
      let rawMaxDisp = 0;

      for (let i = 0; i < nVerts; i++) {
        const rn = waveSign * ((rawRad[i] - rMid) / (0.5 * rSpan));
        const formWeight = 0.38 * wWeight;
        const shiftWeight = 0.72 * tWeight;
        const dx = shiftDir[0] * shiftWeight + ruX[i] * rn * formWeight;
        const dy = shiftDir[1] * shiftWeight + ruY[i] * rn * formWeight;
        const dz = shiftDir[2] * shiftWeight + ruZ[i] * rn * formWeight;
        rawDx[i] = dx;
        rawDy[i] = dy;
        rawDz[i] = dz;
        const mag = Math.hypot(dx, dy, dz);
        if (mag > rawMaxDisp) rawMaxDisp = mag;
      }

      const manualFactor = state.playing ? 1 : Math.min(1, Math.max(wWeight, tWeight) / 0.35);
      const targetDispMm = rawMaxDisp > 1e-6 ? govHalf * FULL_AXIS_UTIL * sStrength * manualFactor : 0;
      const dispScaleMm = rawMaxDisp > 1e-6 ? targetDispMm / rawMaxDisp : 0;

      if (!lim.hasExplicitTol && govHalf > 1e-9) {
        const maxSphVis = Math.max(1, (feat.radius ?? 6) * 0.14);
        if (govHalf * visualScale > maxSphVis) effVisScale = maxSphVis / govHalf;
      } else if (lim.hasExplicitTol && govHalf > 1e-9) {
        // Match ThreeViewport's sphere zone radius clamp `(feat.radius ?? 8) * 0.85`
        const maxSphZoneVis = Math.max(0.25, (feat.radius ?? 8) * 0.85);
        if (govHalf * visualScale > maxSphZoneVis) effVisScale = maxSphZoneVis / govHalf;
      }

      for (let i = 0; i < nVerts; i++) {
        const dxMm = rawDx[i] * dispScaleMm;
        const dyMm = rawDy[i] * dispScaleMm;
        const dzMm = rawDz[i] * dispScaleMm;
        const mag = Math.hypot(dxMm, dyMm, dzMm);
        if (mag > maxDisp) maxDisp = mag;
        out[i * 3] = src[i * 3] + originShift[0] + dxMm * effVisScale;
        out[i * 3 + 1] = src[i * 3 + 1] + originShift[1] + dyMm * effVisScale;
        out[i * 3 + 2] = src[i * 3 + 2] + originShift[2] + dzMm * effVisScale;
      }
      sphUtil = lim.hasExplicitTol && govHalf > 1e-9 ? Math.min(0.999, maxDisp / govHalf) : 0;
    }

    return {
      positions: out,
      maxNormalDispMm: maxDisp,
      maxFormSpanMm: maxDisp * 2,
      maxRadialDispMm: maxDisp,
      utilizationRatio: sphUtil,
      isFreeDeform: !lim.hasExplicitTol && !sphSizeSpec,
      floatingOrigin: [...frameOrigin],
      floatingAxis: [...feat.axis],
      effectiveVisualScale: effVisScale,
      meanRadiusShiftMm,
    };
  }

  return {
    positions: new Float32Array(src),
    maxNormalDispMm: 0,
    maxFormSpanMm: 0,
    maxRadialDispMm: 0,
    utilizationRatio: 0,
    isFreeDeform: false,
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

/** Solve a small symmetric positive-definite linear system A*x = b (1x1, 2x2, or 3x3). */
function solveSmallSPD(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  if (n === 1) {
    if (Math.abs(A[0][0]) < 1e-15) return null;
    return [b[0] / A[0][0]];
  }
  if (n === 2) {
    const det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
    if (Math.abs(det) < 1e-15) return null;
    return [
      (A[1][1] * b[0] - A[0][1] * b[1]) / det,
      (-A[1][0] * b[0] + A[0][0] * b[1]) / det,
    ];
  }
  // 3x3 Gaussian elimination with partial pivoting
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (Math.abs(M[piv][col]) < 1e-15) return null;
    if (piv !== col) {
      const tmp = M[col];
      M[col] = M[piv];
      M[piv] = tmp;
    }
    const diag = M[col][col];
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / diag;
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c];
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let sum = M[r][n];
    for (let c = r + 1; c < n; c++) sum -= M[r][c] * x[c];
    x[r] = sum / M[r][r];
  }
  return x;
}

/**
 * Compute continuous-surface area weights per mesh vertex in local 2D plane coordinates (u, v),
 * ensuring ISO 5459 Gaussian integrals [GE] / [GM] are invariant to local triangulation density.
 */
function computePlaneVertexAreaWeights(
  indices: Uint32Array | undefined,
  nVerts: number,
  pts: Array<{ u: number; v: number }>,
): Float64Array {
  const weights = new Float64Array(nVerts);
  let totalArea = 0;
  if (indices && indices.length >= 3) {
    for (let t = 0; t + 2 < indices.length; t += 3) {
      const i0 = indices[t];
      const i1 = indices[t + 1];
      const i2 = indices[t + 2];
      if (i0 >= nVerts || i1 >= nVerts || i2 >= nVerts) continue;
      const p0 = pts[i0];
      const p1 = pts[i1];
      const p2 = pts[i2];
      const area = 0.5 * Math.abs((p1.u - p0.u) * (p2.v - p0.v) - (p2.u - p0.u) * (p1.v - p0.v));
      if (area > 0) {
        const share = area / 3;
        weights[i0] += share;
        weights[i1] += share;
        weights[i2] += share;
        totalArea += area;
      }
    }
  }
  if (totalArea <= 1e-12) {
    weights.fill(1);
  }
  return weights;
}

/**
 * Exact 2-variable Primal Active-Set QP solver for ISO 5459:2024 [GE] on a secondary perpendicular plane:
 *   min_{c0, slope} 0.5 * sum_i w_i * (c0 + slope * t_i - h_i)^2   s.t.  c0 + slope * t_i >= h_i  forall i.
 * Returns exact global optimum and 1 or 2 active contact points.
 */
function solveGaussianExteriorLineQP(
  pts: Array<{ t: number; h: number; w: number; p: Vec3 }>,
  hRange: number,
): { slope: number; c0: number; contactPoints: Vec3[] } {
  const n = pts.length;
  if (n === 0) return { slope: 0, c0: 0, contactPoints: [] };

  let wSum = 0;
  for (const pt of pts) wSum += pt.w;
  const invW = wSum > 1e-15 ? 1 / wSum : 1 / n;

  let tBar = 0;
  let hBar = 0;
  for (const pt of pts) {
    const wi = wSum > 1e-15 ? pt.w * invW : invW;
    tBar += wi * pt.t;
    hBar += wi * pt.h;
  }

  let stt = 0;
  let sth = 0;
  const x = new Float64Array(n);
  const z = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const wi = wSum > 1e-15 ? pts[i].w * invW : invW;
    const xi = pts[i].t - tBar;
    const zi = pts[i].h - hBar;
    x[i] = xi;
    z[i] = zi;
    stt += wi * xi * xi;
    sth += wi * xi * zi;
  }

  if (stt <= 1e-12) {
    let bestI = 0;
    for (let i = 1; i < n; i++) if (pts[i].h > pts[bestI].h) bestI = i;
    return { slope: 0, c0: pts[bestI].h, contactPoints: [pts[bestI].p] };
  }

  const sG = sth / stt;
  const invStt = 1 / stt;

  // Initial strictly feasible point: shifted free Gaussian line
  let k0 = 0;
  let d0 = -Infinity;
  for (let i = 0; i < n; i++) {
    const req = z[i] - sG * x[i];
    if (req > d0) {
      d0 = req;
      k0 = i;
    }
  }
  let q: [number, number] = [d0, sG];
  let W: number[] = [k0];
  let lastLam: number[] = [Math.max(1, d0)];
  const eps = Math.max(1e-9, hRange * 1e-6);
  const visitedW = new Set<string>();

  for (let iter = 0; iter < 50; iter++) {
    const m = W.length;
    if (m === 0) break;
    const G: number[][] = Array.from({ length: m }, () => new Array<number>(m).fill(0));
    const rhs = new Array<number>(m).fill(0);
    for (let r = 0; r < m; r++) {
      const ir = W[r];
      rhs[r] = z[ir] - sG * x[ir];
      for (let c = 0; c < m; c++) {
        const ic = W[c];
        G[r][c] = 1 + x[ir] * x[ic] * invStt;
      }
    }
    const lam = solveSmallSPD(G, rhs);
    if (!lam) break;
    lastLam = lam;

    let qd = 0;
    let qs = sG;
    for (let r = 0; r < m; r++) {
      const ir = W[r];
      qd += lam[r];
      qs += lam[r] * x[ir] * invStt;
    }
    const qSub: [number, number] = [qd, qs];

    let maxViol = 0;
    for (let i = 0; i < n; i++) {
      const viol = z[i] - (qSub[0] + qSub[1] * x[i]);
      if (viol > maxViol) maxViol = viol;
    }

    if (maxViol <= eps) {
      q = qSub;
      let minLam = Infinity;
      let dropPos = -1;
      for (let r = 0; r < m; r++) {
        if (lam[r] < minLam) {
          minLam = lam[r];
          dropPos = r;
        }
      }
      if (minLam >= -1e-10 * (1 + Math.abs(d0))) break;
      if (dropPos >= 0 && m > 1) {
        const nextW = W.filter((_, idx) => idx !== dropPos);
        const key = [...nextW].sort((a, b) => a - b).join(',');
        if (visitedW.has(key)) break;
        visitedW.add(key);
        W = nextW;
      } else {
        break;
      }
    } else {
      const pd = qSub[0] - q[0];
      const ps = qSub[1] - q[1];
      let alpha = 1;
      let blockIdx = -1;
      for (let i = 0; i < n; i++) {
        if (W.includes(i)) continue;
        const denom = pd + ps * x[i];
        if (denom < -1e-12) {
          const slack = Math.max(0, q[0] + q[1] * x[i] - z[i]);
          const step = slack / -denom;
          if (step < alpha) {
            alpha = step;
            blockIdx = i;
          }
        }
      }
      if (blockIdx < 0) {
        q = qSub;
        break;
      }
      q = [q[0] + alpha * pd, q[1] + alpha * ps];
      if (W.length < 2) {
        W = [...W, blockIdx];
      } else {
        break;
      }
    }
  }

  const slope = q[1];
  const c0 = hBar + q[0] - slope * tBar;
  const maxLam = lastLam.reduce((a, b) => Math.max(a, b), 0);
  const contactPoints: Vec3[] = [];
  for (let r = 0; r < W.length; r++) {
    if (lastLam[r] === undefined || lastLam[r] > 1e-8 * Math.max(1e-12, maxLam)) {
      contactPoints.push(pts[W[r]].p);
    }
  }
  if (contactPoints.length === 0 && W.length > 0) contactPoints.push(pts[W[0]].p);
  return { slope, c0, contactPoints };
}

/**
 * Exact 3-variable Primal Active-Set QP solver for ISO 5459:2024 [GE] on a primary datum plane:
 *   min_{c0, a, b} 0.5 * sum_i w_i * (c0 + a*u_i + b*v_i - h_i)^2
 *   subject to     c0 + a*u_i + b*v_i >= h_i  forall i.
 *
 * Returns the exact KKT global optimum and its 1, 2, or 3 active contact points.
 */
function solveGaussianExteriorPlaneQP(
  pts: Array<{ u: number; v: number; h: number; w: number; p: Vec3 }>,
  R: number,
  hRange: number,
): { a: number; b: number; c0: number; contactPoints: Vec3[] } {
  const n = pts.length;
  if (n === 0) return { a: 0, b: 0, c0: 0, contactPoints: [] };

  let wSum = 0;
  for (const pt of pts) wSum += pt.w;
  const invW = wSum > 1e-15 ? 1 / wSum : 1 / n;

  let uBar = 0;
  let vBar = 0;
  let hBar = 0;
  for (const pt of pts) {
    const wi = wSum > 1e-15 ? pt.w * invW : invW;
    uBar += wi * pt.u;
    vBar += wi * pt.v;
    hBar += wi * pt.h;
  }

  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  let sxz = 0;
  let syz = 0;
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  const z = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const wi = wSum > 1e-15 ? pts[i].w * invW : invW;
    const xi = pts[i].u - uBar;
    const yi = pts[i].v - vBar;
    const zi = pts[i].h - hBar;
    x[i] = xi;
    y[i] = yi;
    z[i] = zi;
    sxx += wi * xi * xi;
    sxy += wi * xi * yi;
    syy += wi * yi * yi;
    sxz += wi * xi * zi;
    syz += wi * yi * zi;
  }

  const detS = sxx * syy - sxy * sxy;
  if (detS <= 1e-12 * Math.max(1, R * R * R * R)) {
    let bestI = 0;
    for (let i = 1; i < n; i++) if (pts[i].h > pts[bestI].h) bestI = i;
    return { a: 0, b: 0, c0: pts[bestI].h, contactPoints: [pts[bestI].p] };
  }

  const aG = (syy * sxz - sxy * syz) / detS;
  const bG = (sxx * syz - sxy * sxz) / detS;

  // Inverse of 2x2 slope covariance matrix S
  const ixx = syy / detS;
  const ixy = -sxy / detS;
  const iyy = sxx / detS;

  // Initial strictly feasible point: free Gaussian plane shifted outward to outermost point
  let k0 = 0;
  let d0 = -Infinity;
  for (let i = 0; i < n; i++) {
    const req = z[i] - aG * x[i] - bG * y[i];
    if (req > d0) {
      d0 = req;
      k0 = i;
    }
  }
  let q: [number, number, number] = [d0, aG, bG];
  let W: number[] = [k0];
  let lastLam: number[] = [Math.max(1, d0)];
  const eps = Math.max(1e-9, hRange * 1e-6);
  const visitedW = new Set<string>();

  for (let iter = 0; iter < 80; iter++) {
    const m = W.length;
    if (m === 0) break;

    const G: number[][] = Array.from({ length: m }, () => new Array<number>(m).fill(0));
    const rhs = new Array<number>(m).fill(0);
    // H^-1 * c_r = [1, ixx*x_r + ixy*y_r, ixy*x_r + iyy*y_r]
    const hinvC: Array<[number, number, number]> = [];
    for (let r = 0; r < m; r++) {
      const ir = W[r];
      const hx = ixx * x[ir] + ixy * y[ir];
      const hy = ixy * x[ir] + iyy * y[ir];
      hinvC.push([1, hx, hy]);
      rhs[r] = z[ir] - (aG * x[ir] + bG * y[ir]);
    }
    for (let r = 0; r < m; r++) {
      for (let c = 0; c < m; c++) {
        const ic = W[c];
        G[r][c] = hinvC[r][0] + hinvC[r][1] * x[ic] + hinvC[r][2] * y[ic];
      }
    }

    const lam = solveSmallSPD(G, rhs);
    if (!lam) break;
    lastLam = lam;

    let qd = 0;
    let qa = aG;
    let qb = bG;
    for (let r = 0; r < m; r++) {
      qd += lam[r] * hinvC[r][0];
      qa += lam[r] * hinvC[r][1];
      qb += lam[r] * hinvC[r][2];
    }
    const qSub: [number, number, number] = [qd, qa, qb];

    let maxViol = 0;
    for (let i = 0; i < n; i++) {
      const viol = z[i] - (qSub[0] + qSub[1] * x[i] + qSub[2] * y[i]);
      if (viol > maxViol) maxViol = viol;
    }

    if (maxViol <= eps) {
      q = qSub;
      let minLam = Infinity;
      let dropPos = -1;
      for (let r = 0; r < m; r++) {
        if (lam[r] < minLam) {
          minLam = lam[r];
          dropPos = r;
        }
      }
      if (minLam >= -1e-10 * (1 + Math.abs(d0))) break;
      if (dropPos >= 0 && m > 1) {
        const nextW = W.filter((_, idx) => idx !== dropPos);
        const key = [...nextW].sort((a, b) => a - b).join(',');
        if (visitedW.has(key)) break;
        visitedW.add(key);
        W = nextW;
      } else {
        break;
      }
    } else {
      const pd = qSub[0] - q[0];
      const pa = qSub[1] - q[1];
      const pb = qSub[2] - q[2];
      let alpha = 1;
      let blockIdx = -1;
      for (let i = 0; i < n; i++) {
        if (W.includes(i)) continue;
        const denom = pd + pa * x[i] + pb * y[i];
        if (denom < -1e-12 * (1 + R)) {
          const slack = Math.max(0, q[0] + q[1] * x[i] + q[2] * y[i] - z[i]);
          const step = slack / -denom;
          if (step < alpha) {
            alpha = step;
            blockIdx = i;
          }
        }
      }
      if (blockIdx < 0) {
        q = qSub;
        break;
      }
      q = [q[0] + alpha * pd, q[1] + alpha * pa, q[2] + alpha * pb];
      if (W.length < 3) {
        W = [...W, blockIdx];
      } else {
        break;
      }
    }
  }

  const a = q[1];
  const b = q[2];
  const c0 = hBar + q[0] - a * uBar - b * vBar;
  const maxLam = lastLam.reduce((acc, v) => Math.max(acc, v), 0);
  const contactPoints: Vec3[] = [];
  for (let r = 0; r < W.length; r++) {
    if (lastLam[r] === undefined || lastLam[r] > 1e-8 * Math.max(1e-12, maxLam)) {
      contactPoints.push(pts[W[r]].p);
    }
  }
  if (contactPoints.length === 0 && W.length > 0) contactPoints.push(pts[W[0]].p);
  return { a, b, c0, contactPoints };
}

/** Compact deterministic Nelder-Mead simplex minimizer (2D or 4D) for cylinder datum association. */
function nelderMeadMinimize(
  x0: number[],
  stepSizes: number[],
  evalFn: (x: number[]) => number,
  maxIter = 45,
): number[] {
  const dim = x0.length;
  const simplex: Array<{ x: number[]; f: number }> = [{ x: [...x0], f: evalFn(x0) }];
  for (let d = 0; d < dim; d++) {
    const pt = [...x0];
    pt[d] += stepSizes[d];
    simplex.push({ x: pt, f: evalFn(pt) });
  }

  for (let iter = 0; iter < maxIter; iter++) {
    simplex.sort((a, b) => a.f - b.f);
    if (simplex[dim].f - simplex[0].f <= 1e-12 * (1 + Math.abs(simplex[0].f))) break;

    const centroid = new Array<number>(dim).fill(0);
    for (let i = 0; i < dim; i++) {
      for (let d = 0; d < dim; d++) centroid[d] += simplex[i].x[d] / dim;
    }
    const worst = simplex[dim];

    // Reflection
    const xr = centroid.map((c, d) => c + (c - worst.x[d]));
    const fr = evalFn(xr);
    if (fr < simplex[0].f) {
      // Expansion
      const xe = centroid.map((c, d) => c + 2 * (xr[d] - c));
      const fe = evalFn(xe);
      simplex[dim] = fe < fr ? { x: xe, f: fe } : { x: xr, f: fr };
    } else if (fr < simplex[dim - 1].f) {
      simplex[dim] = { x: xr, f: fr };
    } else {
      // Contraction
      const xc =
        fr < worst.f
          ? centroid.map((c, d) => c + 0.5 * (xr[d] - c))
          : centroid.map((c, d) => c + 0.5 * (worst.x[d] - c));
      const fc = evalFn(xc);
      if (fc < Math.min(fr, worst.f)) {
        simplex[dim] = { x: xc, f: fc };
      } else {
        // Shrink toward best
        const best = simplex[0].x;
        for (let i = 1; i <= dim; i++) {
          const xs = best.map((b, d) => b + 0.5 * (simplex[i].x[d] - b));
          simplex[i] = { x: xs, f: evalFn(xs) };
        }
      }
    }
  }
  simplex.sort((a, b) => a.f - b.f);
  return simplex[0].x;
}

/**
 * DIN EN ISO 5459 Associated Datum Plane (Bezugs-Ersatzebene):
 * - `[CE]` (ISO 5459:2011): exterior Minimax support plane (Prüfplatte, 3/2/1 high points, zero penetration).
 * - `[GE]` (ISO 5459:2024): exterior Gaussian plane (least squares outside material, 1–3 active contact points).
 * - `[GM]` (ISO 5459 KMG): unconstrained Gaussian mean plane (cuts through real surface, 0 contact points).
 */
export function computeAssociatedPlaneDatum(
  label: DatumLabel,
  feat: CadFeature,
  model: CadModel,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale = 1.0,
  assocCtx?: AssocDrfContext | null,
  datums?: DatumMap,
  constraint?:
    | { kind: 'secondary_perp'; primaryNormal: Vec3 }
    | { kind: 'tertiary_fixed'; fixedNormal: Vec3 },
  association: DatumAssociationType = DEFAULT_DATUM_ASSOCIATION,
  sizeTolerances?: SizeToleranceSpec[],
): AssociatedPlaneDatum | null {
  if (feat.type !== 'plane' || !feat.mesh) return null;

  const def = deformFaceMesh(feat, model, tolerances, state, visualScale, assocCtx, datums, sizeTolerances);
  const physScale = Math.max(1e-6, def.effectiveVisualScale ?? visualScale);
  const pos = def.positions;
  const nVerts = pos.length / 3;
  const n0 = vUnit(feat.axis);
  const R = Math.max(1, feat.radius ?? 10);
  const [e1Base, e2Base] = orthoBasis(n0);

  // Precompute local (u, v) and continuous-surface area weights for mesh-density-invariant [GE]/[GM]
  const rawUv: Array<{ u: number; v: number }> = new Array(nVerts);
  for (let i = 0; i < nVerts; i++) {
    const p: Vec3 = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
    const rel = vSub(p, feat.origin);
    rawUv[i] = { u: vDot(rel, e1Base), v: vDot(rel, e2Base) };
  }
  const areaWeights = computePlaneVertexAreaWeights(feat.mesh.indices, nVerts, rawUv);

  // --- ISO 5459 TERTIARY PLANE (fixed orientation: 1-point exterior contact for CE/GE, mean plane for GM) ---
  if (constraint?.kind === 'tertiary_fixed') {
    const nFix = vUnit(alignSign(constraint.fixedNormal, n0));
    const [ae1, ae2] = orthoBasis(nFix);
    let maxH = -Infinity;
    let minH = Infinity;
    let wSum = 0;
    let whSum = 0;
    let bestPt: Vec3 = [...feat.origin];
    for (let i = 0; i < nVerts; i++) {
      const p: Vec3 = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
      const h = vDot(vSub(p, feat.origin), nFix);
      const w = areaWeights[i];
      wSum += w;
      whSum += w * h;
      if (h > maxH) {
        maxH = h;
        bestPt = p;
      }
      if (h < minH) minH = h;
    }
    const c0 = association === 'GM' ? (wSum > 1e-15 ? whSum / wSum : 0.5 * (maxH + minH)) : maxH;
    const maxGap = Math.max(0, c0 - minH);
    const maxPen = Math.max(0, maxH - c0);
    const cosTilt = clamp(Math.abs(vDot(nFix, n0)), 0, 1);
    const sinTilt = Math.sqrt(Math.max(0, 1 - cosTilt * cosTilt));
    const tiltDeg = (Math.atan(sinTilt / Math.max(1e-9, cosTilt * physScale)) * 180) / Math.PI;
    return {
      label,
      featId: feat.id,
      association,
      origin: vAdd(feat.origin, vScale(nFix, c0)),
      normal: nFix,
      e1: ae1,
      e2: ae2,
      radius: R,
      contactPoints: association === 'GM' ? [] : [bestPt],
      maxGapMm: maxGap / physScale,
      maxPenetrationMm: maxPen / physScale,
      tiltDeg,
    };
  }

  // --- ISO 5459 SECONDARY PERPENDICULAR PLANE (strictly ⊥ primaryNormal) ---
  if (constraint?.kind === 'secondary_perp') {
    const pNorm = vUnit(constraint.primaryNormal);
    const nProj = vSub(n0, vScale(pNorm, vDot(n0, pNorm)));
    if (vNorm(nProj) > 0.25) {
      const nRef = vUnit(nProj);
      const tAxis = vUnit(vCross(pNorm, nRef));
      const pts1D: Array<{ t: number; h: number; w: number; p: Vec3 }> = [];
      let tMin = Infinity;
      let tMax = -Infinity;
      let hMin = Infinity;
      let hMax = -Infinity;
      for (let i = 0; i < nVerts; i++) {
        const p: Vec3 = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
        const rel = vSub(p, feat.origin);
        const t = vDot(rel, tAxis);
        const h = vDot(rel, nRef);
        if (t < tMin) tMin = t;
        if (t > tMax) tMax = t;
        if (h < hMin) hMin = h;
        if (h > hMax) hMax = h;
        pts1D.push({ t, h, w: areaWeights[i], p });
      }

      let slope = 0;
      let c0 = hMax;
      let contacts: Vec3[] = [];

      if (association === 'GM') {
        let wSum = 0;
        let tBar = 0;
        let hBar = 0;
        for (const pt of pts1D) {
          wSum += pt.w;
          tBar += pt.w * pt.t;
          hBar += pt.w * pt.h;
        }
        if (wSum > 1e-15) {
          tBar /= wSum;
          hBar /= wSum;
          let stt = 0;
          let sth = 0;
          for (const pt of pts1D) {
            const dt = pt.t - tBar;
            stt += pt.w * dt * dt;
            sth += pt.w * dt * (pt.h - hBar);
          }
          slope = stt > 1e-12 ? sth / stt : 0;
          c0 = hBar - slope * tBar;
        } else {
          c0 = 0.5 * (hMin + hMax);
        }
        contacts = [];
      } else if (association === 'GE') {
        const qp = solveGaussianExteriorLineQP(pts1D, Math.max(1e-7, hMax - hMin));
        slope = qp.slope;
        c0 = qp.c0;
        contacts = qp.contactPoints;
        // Guarantee zero numerical penetration
        let maxViol = 0;
        for (const pt of pts1D) {
          const viol = pt.h - (c0 + slope * pt.t);
          if (viol > maxViol) maxViol = viol;
        }
        if (maxViol > 0) c0 += maxViol;
      } else {
        // [CE]: Upper convex hull 2-point exterior support line
        const tMid = 0.5 * (tMin + tMax);
        const sorted1D = [...pts1D].sort((a, b) => a.t - b.t || b.h - a.h);
        const upper: Array<{ t: number; h: number; p: Vec3 }> = [];
        for (const pt of sorted1D) {
          if (upper.length > 0 && Math.abs(pt.t - upper[upper.length - 1].t) < 1e-6) {
            continue;
          }
          while (upper.length >= 2) {
            const o = upper[upper.length - 2];
            const a = upper[upper.length - 1];
            const cross = (a.t - o.t) * (pt.h - o.h) - (a.h - o.h) * (pt.t - o.t);
            if (cross >= -1e-10) upper.pop();
            else break;
          }
          upper.push(pt);
        }
        c0 = upper[0]?.h ?? 0;
        contacts = upper[0] ? [upper[0].p] : [[...feat.origin]];
        if (upper.length >= 2) {
          let segIdx = 0;
          for (let i = 0; i < upper.length - 1; i++) {
            if (upper[i].t <= tMid + 1e-6 && upper[i + 1].t >= tMid - 1e-6) {
              segIdx = i;
              break;
            }
            if (upper[i + 1].t < tMid) segIdx = i;
          }
          const q1 = upper[segIdx];
          const q2 = upper[segIdx + 1];
          const dt = q2.t - q1.t;
          if (Math.abs(dt) > 1e-7) {
            slope = (q2.h - q1.h) / dt;
            c0 = q1.h - slope * q1.t;
            contacts = [q1.p, q2.p];
          }
        }
        // Guarantee zero numerical penetration
        let maxViol = 0;
        for (const pt of pts1D) {
          const viol = pt.h - (c0 + slope * pt.t);
          if (viol > maxViol) maxViol = viol;
        }
        if (maxViol > 0) c0 += maxViol;
      }

      let maxGap = 0;
      let maxPen = 0;
      for (const pt of pts1D) {
        const diff = c0 + slope * pt.t - pt.h;
        if (diff > maxGap) maxGap = diff;
        if (-diff > maxPen) maxPen = -diff;
      }

      // Exact normal strictly perpendicular to pNorm: nRef - slope * tAxis
      const assocNormal = vUnit(vSub(nRef, vScale(tAxis, slope)));
      const [ae1, ae2] = orthoBasis(assocNormal);
      const assocOrigin = vAdd(feat.origin, vScale(nRef, c0));
      const cosTilt = clamp(Math.abs(vDot(assocNormal, n0)), 0, 1);
      const sinTilt = Math.sqrt(Math.max(0, 1 - cosTilt * cosTilt));
      const tiltDeg = (Math.atan(sinTilt / Math.max(1e-9, cosTilt * physScale)) * 180) / Math.PI;

      return {
        label,
        featId: feat.id,
        association,
        origin: assocOrigin,
        normal: assocNormal,
        e1: ae1,
        e2: ae2,
        radius: R,
        contactPoints: contacts,
        maxGapMm: maxGap / physScale,
        maxPenetrationMm: maxPen / physScale,
        tiltDeg,
      };
    }
  }

  // --- ISO 5459 PRIMARY PLANE ---
  const e1 = e1Base;
  const e2 = e2Base;

  // Project deformed vertices into local (u, v, h) coordinates with area weights
  const pts: Array<{ u: number; v: number; h: number; w: number; p: Vec3 }> = [];
  let maxH = -Infinity;
  let minH = Infinity;
  for (let i = 0; i < nVerts; i++) {
    const p: Vec3 = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
    const h = vDot(vSub(p, feat.origin), n0);
    if (h > maxH) maxH = h;
    if (h < minH) minH = h;
    pts.push({ u: rawUv[i].u, v: rawUv[i].v, h, w: areaWeights[i], p });
  }

  // If undeformed / completely flat, return clean ideal plane
  if (maxH - minH < 1e-7) {
    const contactPoints: Vec3[] =
      association === 'GM'
        ? []
        : [0, 1, 2].map((k) => {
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
      association,
      origin: vAdd(feat.origin, vScale(n0, maxH)),
      normal: [...n0],
      e1,
      e2,
      radius: R,
      contactPoints,
      maxGapMm: 0,
      maxPenetrationMm: 0,
      tiltDeg: 0,
    };
  }

  // Deduplicate coinciding (u, v) points while summing area weights and keeping highest outward h
  const quantScale = Math.max(100, 10000 / R);
  const uvMap = new Map<string, { u: number; v: number; h: number; w: number; p: Vec3 }>();
  for (const pt of pts) {
    const key = `${Math.round(pt.u * quantScale)},${Math.round(pt.v * quantScale)}`;
    const prev = uvMap.get(key);
    if (!prev) {
      uvMap.set(key, { ...pt });
    } else {
      prev.w += pt.w;
      if (pt.h > prev.h) {
        prev.h = pt.h;
        prev.u = pt.u;
        prev.v = pt.v;
        prev.p = pt.p;
      }
    }
  }
  const uniq = [...uvMap.values()];

  let a = 0;
  let b = 0;
  let c0 = maxH;
  let contactPoints: Vec3[] = [];

  if (association === 'GM') {
    // [GM] Unconstrained area-weighted Gaussian least-squares mean plane (KMG standard)
    let wSum = 0;
    let uBar = 0;
    let vBar = 0;
    let hBar = 0;
    for (const pt of uniq) {
      wSum += pt.w;
      uBar += pt.w * pt.u;
      vBar += pt.w * pt.v;
      hBar += pt.w * pt.h;
    }
    if (wSum > 1e-15) {
      uBar /= wSum;
      vBar /= wSum;
      hBar /= wSum;
      let suu = 0;
      let suv = 0;
      let svv = 0;
      let suh = 0;
      let svh = 0;
      for (const pt of uniq) {
        const du = pt.u - uBar;
        const dv = pt.v - vBar;
        const dh = pt.h - hBar;
        suu += pt.w * du * du;
        suv += pt.w * du * dv;
        svv += pt.w * dv * dv;
        suh += pt.w * du * dh;
        svh += pt.w * dv * dh;
      }
      const det = suu * svv - suv * suv;
      if (det > 1e-12 * Math.max(1, R * R * R * R)) {
        a = (svv * suh - suv * svh) / det;
        b = (suu * svh - suv * suh) / det;
      }
      c0 = hBar - a * uBar - b * vBar;
    } else {
      c0 = 0.5 * (minH + maxH);
    }
    contactPoints = [];
  } else if (association === 'GE') {
    // [GE] ISO 5459:2024 exact exterior Gaussian QP (1, 2, or 3 active contact points)
    const qp = solveGaussianExteriorPlaneQP(uniq, R, maxH - minH);
    a = qp.a;
    b = qp.b;
    c0 = qp.c0;
    let maxViol = 0;
    for (const pt of pts) {
      const viol = pt.h - (c0 + a * pt.u + b * pt.v);
      if (viol > maxViol) maxViol = viol;
    }
    if (maxViol > 0) c0 += maxViol;
    contactPoints = qp.contactPoints;
  } else {
    // [CE] ISO 5459:2011 exact exterior 3-point tangent tripod support plane (Prüfplatte)
    const fitPlane3 = (
      p1: { u: number; v: number; h: number },
      p2: { u: number; v: number; h: number },
      p3: { u: number; v: number; h: number },
    ): { a: number; b: number; c0: number; area2: number } | null => {
      const det = p1.u * (p2.v - p3.v) - p1.v * (p2.u - p3.u) + (p2.u * p3.v - p3.u * p2.v);
      if (Math.abs(det) < 1e-9) return null;
      const aa = (p1.h * (p2.v - p3.v) + p2.h * (p3.v - p1.v) + p3.h * (p1.v - p2.v)) / det;
      const bb = (p1.u * (p2.h - p3.h) + p2.u * (p3.h - p1.h) + p3.u * (p1.h - p2.h)) / det;
      const cc = p1.h - aa * p1.u - bb * p1.v;
      return { a: aa, b: bb, c0: cc, area2: Math.abs(det) };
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
        let tripod: [number, number, number] | null = null;
        let plane: { a: number; b: number; c0: number; area2: number } | null = null;
        for (let k = 1; k < hull.length - 1; k++) {
          const i0 = hull[0];
          const i1 = hull[k];
          const i2 = hull[k + 1];
          if (
            pointIn2DTriangle(
              uRef,
              vRef,
              uniq[i0].u,
              uniq[i0].v,
              uniq[i1].u,
              uniq[i1].v,
              uniq[i2].u,
              uniq[i2].v,
            )
          ) {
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
            return true;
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

      const offsets: Array<[number, number]> = [
        [0, 0],
        [1e-3 * R, 1.3e-3 * R],
        [-1.1e-3 * R, 0.9e-3 * R],
        [0.7e-3 * R, -1.4e-3 * R],
      ];
      for (const [du, dv] of offsets) {
        if (runDualSimplex(uMean + du, vMean + dv)) break;
      }

      if (bestViol > 1e-4 && uniq.length >= 3) {
        const candSet = new Set<number>(hull);
        const byH = uniq.map((_, i) => i).sort((x, y) => uniq[y].h - uniq[x].h);
        for (const idx of byH.slice(0, 18)) candSet.add(idx);
        const cands = [...candSet].slice(0, 26);
        let bestRefVal = Infinity;
        for (let i = 0; i < cands.length; i++) {
          for (let j = i + 1; j < cands.length; j++) {
            for (let k = j + 1; k < cands.length; k++) {
              const aI = cands[i],
                bI = cands[j],
                cI = cands[k];
              const q1 = uniq[aI],
                q2 = uniq[bI],
                q3 = uniq[cI];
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

    if (bestPlane && bestTripod) {
      a = bestPlane.a;
      b = bestPlane.b;
      c0 = bestPlane.c0;
      let maxViol = 0;
      for (const pt of pts) {
        const viol = pt.h - (c0 + a * pt.u + b * pt.v);
        if (viol > maxViol) maxViol = viol;
      }
      if (maxViol > 0) c0 += maxViol;
      contactPoints = [uniq[bestTripod[0]].p, uniq[bestTripod[1]].p, uniq[bestTripod[2]].p];
    } else {
      const sortedByH = [...pts].sort((x, y) => y.h - x.h);
      const pTop = sortedByH[0]?.p ?? vAdd(feat.origin, vScale(n0, maxH));
      contactPoints = [pTop, pTop, pTop];
    }
  }

  let maxGap = 0;
  let maxPen = 0;
  for (const pt of pts) {
    const diff = c0 + a * pt.u + b * pt.v - pt.h;
    if (diff > maxGap) maxGap = diff;
    if (-diff > maxPen) maxPen = -diff;
  }

  // Plane equation in world space: h = c0 + a*u + b*v  => normal proportional to n0 - a*e1 - b*e2
  const assocNormal = vUnit(vSub(n0, vAdd(vScale(e1, a), vScale(e2, b))));
  const [ae1, ae2] = orthoBasis(assocNormal);
  const assocOrigin = vAdd(feat.origin, vScale(n0, c0));
  const realTiltRad = Math.atan(Math.hypot(a, b) / physScale);

  return {
    label,
    featId: feat.id,
    association,
    origin: assocOrigin,
    normal: assocNormal,
    e1: ae1,
    e2: ae2,
    radius: R,
    contactPoints,
    maxGapMm: maxGap / physScale,
    maxPenetrationMm: maxPen / physScale,
    tiltDeg: (realTiltRad * 180) / Math.PI,
  };
}

/**
 * DIN EN ISO 5459 Associated Axis/Cylinder Datum:
 * - `[CE]`: Minimum Circumscribed (shaft) / Maximum Inscribed (bore) cylinder (Hüll-/Pferchzylinder).
 * - `[GE]`: Gaussian outside-material cylinder (min squared radial gaps subject to exterior containment).
 * - `[GM]`: Unconstrained KMG Gaussian least-squares cylinder (mean axis + mean radius).
 * If `fixedAxisDir` is given (e.g. secondary datum axis constrained strictly ⊥ primary datum plane A),
 * locks orientation to `fixedAxisDir` while optimizing the cylinder centerline position.
 */
export function computeAssociatedAxisDatum(
  label: DatumLabel,
  feat: CadFeature,
  model: CadModel,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale = 1.0,
  assocCtx?: AssocDrfContext | null,
  datums?: DatumMap,
  fixedAxisDir?: Vec3,
  association: DatumAssociationType = DEFAULT_DATUM_ASSOCIATION,
  sizeTolerances?: SizeToleranceSpec[],
): AssociatedAxisDatum | null {
  const cyl =
    feat.type === 'axis' && feat.parentId
      ? model.features.find((f) => f.id === feat.parentId) ?? feat
      : feat;
  if (cyl.type !== 'cylinder' && cyl.type !== 'cone') return null;

  const isCone = cyl.type === 'cone';
  const axMin = cyl.axialMin;
  const axMax = cyl.axialMax;
  const midS = 0.5 * (axMin + axMax);
  const cylLen = Math.max(1e-3, axMax - axMin);
  const prof = prepareAxisProfile(
    cyl,
    model,
    tolerances,
    state,
    visualScale,
    assocCtx,
    datums,
    sizeTolerances,
  );

  // Baseline OLS centerline fit through deformed centerline samples
  const samples: Array<{ s: number; p: Vec3 }> = [];
  for (let k = 0; k <= 10; k++) {
    const s = axMin + (k / 10) * (axMax - axMin);
    const res = evalPreparedAxis(prof, s);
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

  let initAxis: Vec3;
  if (fixedAxisDir) {
    initAxis = vUnit(alignSign(fixedAxisDir, cyl.axis));
  } else {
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
    initAxis =
      denom > 1e-8
        ? vUnit(alignSign([dx / denom, dy / denom, dz / denom], cyl.axis))
        : vUnit(cyl.axis);
  }

  const def = deformFaceMesh(cyl, model, tolerances, state, visualScale, assocCtx, datums, sizeTolerances);
  const physScale = Math.max(1e-6, def.effectiveVisualScale ?? visualScale);
  const pos = def.positions;
  const nVerts = pos.length / 3;
  const nomR = cyl.radius ?? 10;

  // For cones, reuse exact nominal linear taper r_nom(dz) = rMidNom + slopeR * dz
  let rMidNom = nomR;
  let slopeR = 0;
  if (isCone) {
    const taper = computeConeTaper(cyl);
    rMidNom = taper.rMid;
    slopeR = taper.slopeR;
  }

  // Express deformed cylinder/cone vertices in local (x, y, dz) frame around (cyl.origin, aRef)
  const aRef = fixedAxisDir ? vUnit(alignSign(fixedAxisDir, cyl.axis)) : vUnit(cyl.axis);
  const [e1, e2] = orthoBasis(aRef);
  const relMid = vSub(meanP, cyl.origin);
  const zRef = vDot(relMid, aRef);
  const cx0 = vDot(relMid, e1);
  const cy0 = vDot(relMid, e2);
  const aDot = Math.max(0.25, vDot(initAxis, aRef));
  const sx0 = fixedAxisDir ? 0 : vDot(initAxis, e1) / aDot;
  const sy0 = fixedAxisDir ? 0 : vDot(initAxis, e2) / aDot;

  // Subsample stride only during optimization if face has very dense STEP triangulation
  const stride = nVerts > 360 ? Math.floor(nVerts / 320) : 1;
  const optX: number[] = [];
  const optY: number[] = [];
  const optDz: number[] = [];
  let dMin0 = Infinity;
  let dMax0 = -Infinity;
  for (let i = 0; i < nVerts; i += stride) {
    const p: Vec3 = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
    const rel = vSub(p, cyl.origin);
    const dz = vDot(rel, aRef) - zRef;
    const vx = vDot(rel, e1);
    const vy = vDot(rel, e2);
    optX.push(vx);
    optY.push(vy);
    optDz.push(dz);
    const r0 = Math.hypot(vx - (cx0 + sx0 * dz), vy - (cy0 + sy0 * dz));
    const delta0 = isCone ? r0 - (rMidNom + slopeR * dz) : r0;
    if (delta0 < dMin0) dMin0 = delta0;
    if (delta0 > dMax0) dMax0 = delta0;
  }

  let bestCx = cx0;
  let bestCy = cy0;
  let bestSx = sx0;
  let bestSy = sy0;
  const devSpan = Math.max(0, dMax0 - dMin0);

  if (optX.length >= 6 && devSpan > 1e-6) {
    const nOpt = optX.length;
    const evalCyl = (params: number[]): number => {
      const cx = params[0];
      const cy = params[1];
      const sx = fixedAxisDir ? 0 : params[2];
      const sy = fixedAxisDir ? 0 : params[3];
      let dMin = Infinity;
      let dMax = -Infinity;
      let dSum = 0;
      let dSqSum = 0;
      for (let i = 0; i < nOpt; i++) {
        const dz = optDz[i];
        const dx = optX[i] - (cx + sx * dz);
        const dy = optY[i] - (cy + sy * dz);
        const r = Math.hypot(dx, dy);
        const delta = isCone ? r - (rMidNom + slopeR * dz) : r;
        if (delta < dMin) dMin = delta;
        if (delta > dMax) dMax = delta;
        dSum += delta;
        dSqSum += delta * delta;
      }
      if (association === 'CE') {
        return cyl.isInternal ? -dMin : dMax;
      }
      const dMean = dSum / nOpt;
      const variance = Math.max(0, dSqSum / nOpt - dMean * dMean);
      if (association === 'GM') {
        return variance;
      }
      // [GE]: mean squared radial gap to bounding surface = variance + (bound - dMean)^2
      const bound = cyl.isInternal ? dMin : dMax;
      const shift = bound - dMean;
      return variance + shift * shift;
    };

    const stepPos = Math.max(1e-4, devSpan * 0.45);
    const stepSlope = Math.max(1e-5, (devSpan / Math.max(1, cylLen)) * 0.6);
    const solved = fixedAxisDir
      ? nelderMeadMinimize([cx0, cy0], [stepPos, stepPos], evalCyl, 40)
      : nelderMeadMinimize([cx0, cy0, sx0, sy0], [stepPos, stepPos, stepSlope, stepSlope], evalCyl, 55);
    bestCx = solved[0];
    bestCy = solved[1];
    if (!fixedAxisDir) {
      bestSx = solved[2];
      bestSy = solved[3];
    }
  }

  const assocAxis = fixedAxisDir
    ? aRef
    : vUnit(alignSign(vAdd(aRef, vAdd(vScale(e1, bestSx), vScale(e2, bestSy))), cyl.axis));
  const axisMidPt = vAdd(
    cyl.origin,
    vAdd(vScale(aRef, zRef), vAdd(vScale(e1, bestCx), vScale(e2, bestCy))),
  );
  // Reference origin at s = 0 so `origin + axis * axialMin/Max` land exactly on the two end faces
  const assocOrigin = vSub(axisMidPt, vScale(assocAxis, midS));

  // Evaluate final exact radius (or cone radial offset) & max deviation across ALL vertices
  let extDelta = cyl.isInternal ? Infinity : -Infinity;
  let sumDelta = 0;
  const deltas = new Float64Array(nVerts);
  for (let i = 0; i < nVerts; i++) {
    const p: Vec3 = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
    const rel = vSub(p, axisMidPt);
    const along = vDot(rel, assocAxis);
    const perp = vSub(rel, vScale(assocAxis, along));
    const r = Math.hypot(perp[0], perp[1], perp[2]);
    const delta = isCone ? r - (rMidNom + slopeR * along) : r;
    deltas[i] = delta;
    sumDelta += delta;
    if (cyl.isInternal) {
      if (delta < extDelta) extDelta = delta;
    } else {
      if (delta > extDelta) extDelta = delta;
    }
  }

  const meanDelta = nVerts > 0 ? sumDelta / nVerts : isCone ? 0 : nomR;
  const refDelta = association === 'GM' ? meanDelta : Number.isFinite(extDelta) ? extDelta : meanDelta;

  let finalR = isCone ? Math.max(0.2, rMidNom + refDelta) : refDelta;
  if (!Number.isFinite(finalR) || finalR <= 0) finalR = nomR;

  let radiusMin: number | undefined;
  let radiusMax: number | undefined;
  if (isCone) {
    radiusMin = Math.max(0.2, rMidNom + slopeR * (axMin - midS) + refDelta);
    radiusMax = Math.max(0.2, rMidNom + slopeR * (axMax - midS) + refDelta);
  }

  let maxDevVisual = 0;
  for (let i = 0; i < nVerts; i++) {
    const dev = Math.abs(deltas[i] - refDelta);
    if (dev > maxDevVisual) maxDevVisual = dev;
  }

  const cosTilt = clamp(Math.abs(vDot(assocAxis, cyl.axis)), 0, 1);
  const sinTilt = Math.sqrt(Math.max(0, 1 - cosTilt * cosTilt));
  const tiltDeg = (Math.atan(sinTilt / Math.max(1e-9, cosTilt * physScale)) * 180) / Math.PI;

  return {
    label,
    featId: feat.id,
    association,
    origin: assocOrigin,
    axis: assocAxis,
    radius: finalR,
    radiusMin,
    radiusMax,
    axialMin: axMin,
    axialMax: axMax,
    isInternal: cyl.isInternal,
    maxDeviationMm: maxDevVisual / physScale,
    tiltDeg,
  };
}

/**
 * Compute an associated DIN EN ISO 5459 Datum Reference Frame for an ARBITRARY specification datum sequence
 * (e.g. `['B']`, `['A', 'B']`, `['B', 'A']`, `['A', 'B', 'C']`, `['C', 'B', 'A']`).
 * The first label in `sequence` is always associated as Primary (unconstrained orientation),
 * the second as Secondary (constrained strictly relative to Primary), and the third as Tertiary!
 */
export function computeAssociatedDrfForSequence(
  sequence: DatumLabel[],
  model: CadModel,
  datums: DatumMap,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale = 1.0,
  datumAssociations?: Partial<DatumAssociationMap>,
  physicalBaseCtx?: AssocDrfContext | null,
  sizeTolerances?: SizeToleranceSpec[],
): AssocDrfContext {
  const ctx: AssocDrfContext = {
    planes: [],
    axes: [],
    planesByLabel: {},
    axesByLabel: {},
    datums: { ...datums },
    datumAssociations: datumAssociations ? { ...datumAssociations } : undefined,
    sequence: [...sequence],
  };

  const higherLabels: DatumLabel[] = [];

  for (const lbl of sequence) {
    const fid = datums[lbl];
    if (!fid) continue;
    const feat = model.features.find((f) => f.id === fid);
    if (!feat) continue;
    const assocCriterion = datumAssociations?.[lbl] ?? DEFAULT_DATUM_ASSOCIATION;
    // Use the workpiece's physical base context (if provided) so every specification inspects the EXACT SAME physical deformed part!
    const deformCtx = physicalBaseCtx ?? ctx;

    if (feat.type === 'plane') {
      let constraint:
        | { kind: 'secondary_perp'; primaryNormal: Vec3 }
        | { kind: 'tertiary_fixed'; fixedNormal: Vec3 }
        | undefined;

      if (higherLabels.length >= 2) {
        const tf = buildDrfRigidTransform(higherLabels, model, ctx);
        if (tf.coupled) {
          constraint = { kind: 'tertiary_fixed', fixedNormal: tf.rotateDir(feat.axis) };
        }
      } else if (higherLabels.length === 1) {
        const pLbl = higherLabels[0];
        const primPlane = ctx.planesByLabel[pLbl];
        const primAxis = ctx.axesByLabel[pLbl];
        if (primPlane) {
          const featP = model.features.find((f) => f.id === primPlane.featId);
          if (featP) {
            const dot = Math.abs(vDot(vUnit(feat.axis), vUnit(featP.axis)));
            if (dot < 0.25) {
              constraint = { kind: 'secondary_perp', primaryNormal: primPlane.normal };
            } else if (dot > 0.85) {
              constraint = { kind: 'tertiary_fixed', fixedNormal: alignSign(primPlane.normal, feat.axis) };
            }
          }
        } else if (primAxis) {
          const featP = model.features.find((f) => f.id === primAxis.featId);
          if (featP) {
            const dot = Math.abs(vDot(vUnit(feat.axis), vUnit(featP.axis)));
            if (dot > 0.85) {
              // End face nominally perpendicular to primary cylinder/cone axis -> normal locked parallel to primary axis (1 contact!)
              constraint = { kind: 'tertiary_fixed', fixedNormal: alignSign(primAxis.axis, feat.axis) };
            } else if (dot < 0.25) {
              // Side plane nominally parallel to primary axis -> constrains rotation around primary axis (2 contacts!)
              constraint = { kind: 'secondary_perp', primaryNormal: primAxis.axis };
            }
          }
        }
      }

      const ap = computeAssociatedPlaneDatum(
        lbl,
        feat,
        model,
        tolerances,
        state,
        visualScale,
        deformCtx,
        datums,
        constraint,
        assocCriterion,
        sizeTolerances,
      );
      if (ap) {
        ctx.planes.push(ap);
        ctx.planesByLabel[lbl] = ap;
        higherLabels.push(lbl);
      }
    } else if (feat.type === 'cylinder' || feat.type === 'cone' || feat.type === 'axis') {
      const cyl =
        feat.type === 'axis' && feat.parentId
          ? model.features.find((f) => f.id === feat.parentId) ?? feat
          : feat;
      let fixedAxisDir: Vec3 | undefined;

      if (higherLabels.length >= 2) {
        const tf = buildDrfRigidTransform(higherLabels, model, ctx);
        if (tf.coupled) {
          fixedAxisDir = tf.rotateDir(cyl.axis);
        }
      } else if (higherLabels.length === 1) {
        const pLbl = higherLabels[0];
        const primPlane = ctx.planesByLabel[pLbl];
        const primAxis = ctx.axesByLabel[pLbl];
        if (primPlane) {
          const featP = model.features.find((f) => f.id === primPlane.featId);
          // ISO 5459: secondary/tertiary cylinder or cone datum nominally perpendicular to primary plane
          // has its associated axis strictly perpendicular to the primary associated plane normal!
          if (featP && Math.abs(vDot(vUnit(cyl.axis), vUnit(featP.axis))) > 0.85) {
            fixedAxisDir = primPlane.normal;
          }
        } else if (primAxis) {
          const featP = model.features.find((f) => f.id === primAxis.featId);
          if (featP && Math.abs(vDot(vUnit(cyl.axis), vUnit(featP.axis))) > 0.85) {
            fixedAxisDir = primAxis.axis;
          }
        }
      }

      const aa = computeAssociatedAxisDatum(
        lbl,
        feat,
        model,
        tolerances,
        state,
        visualScale,
        deformCtx,
        datums,
        fixedAxisDir,
        assocCriterion,
        sizeTolerances,
      );
      if (aa) {
        ctx.axes.push(aa);
        ctx.axesByLabel[lbl] = aa;
        higherLabels.push(lbl);
      }
    }
  }

  return ctx;
}

/**
 * Compute all DIN EN ISO 5459 Associated Datum Systems:
 * - Builds the global overview hierarchy (`A -> B -> C`) for the physical workpiece AND
 * - Solves an independent, specification-specific DRF (`ctx.bySequence[seq.join('|')]`) for EVERY
 *   unique datum sequence referenced by active tolerances (e.g. `[A]`, `[B]`, `[A|B]`, `[B|A]`, `[A|B|C]`),
 *   so the SAME datum letter `B` genuinely becomes primary in `[B]` / `[B|A]` and secondary in `[A|B]`!
 */
export function computeAllAssociatedDatums(
  model: CadModel,
  datums: DatumMap,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale = 1.0,
  datumAssociations?: Partial<DatumAssociationMap>,
  sizeTolerances?: SizeToleranceSpec[],
): AssocDrfContext {
  const defaultSeq: DatumLabel[] = (['A', 'B', 'C'] as DatumLabel[]).filter((l) => !!datums[l]);

  // Pass 1: Solve canonical physical base DRF (A -> B -> C) so every datum's physical deformed surface is established once
  const baseCtx = computeAssociatedDrfForSequence(
    defaultSeq,
    model,
    datums,
    tolerances,
    state,
    visualScale,
    datumAssociations,
    null,
    sizeTolerances,
  );

  const bySequence: Record<string, AssocDrfContext> = {};
  const defaultKey = defaultSeq.join('|');
  if (defaultKey) {
    bySequence[defaultKey] = baseCtx;
  }

  // Pass 2: Collect every distinct datum sequence referenced by active tolerances (preserving exact order!)
  const uniqueSeqs = new Map<string, DatumLabel[]>();
  for (const tol of tolerances) {
    if (!tol.active || tol.datums.length === 0) continue;
    const validSeq = tol.datums.filter((lbl) => !!datums[lbl]);
    if (validSeq.length === 0) continue;
    const key = validSeq.join('|');
    if (!bySequence[key] && !uniqueSeqs.has(key)) {
      uniqueSeqs.set(key, validSeq);
    }
  }

  for (const [key, seq] of uniqueSeqs) {
    bySequence[key] = computeAssociatedDrfForSequence(
      seq,
      model,
      datums,
      tolerances,
      state,
      visualScale,
      datumAssociations,
      baseCtx,
      sizeTolerances,
    );
  }

  baseCtx.bySequence = bySequence;
  return baseCtx;
}
