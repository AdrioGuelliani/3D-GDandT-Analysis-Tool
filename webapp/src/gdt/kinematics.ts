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
import type {
  AssociatedAxisDatum,
  AssociatedPlaneDatum,
  AssocDrfContext,
  DatumLabel,
  DatumMap,
  DeformState,
  ToleranceSpec,
  ToleranceType,
  ToleranceZoneFrame,
} from './types';

/** Default general geometric deviation (ISO 2768-mK / ISO 22081 Allgemeinabweichung) in mm. */
export const DEFAULT_GENERAL_DEV_MM = 0.06;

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
  state?: DeformState,
  datums?: DatumMap,
): FeatureLimits {
  const freeMm = Math.max(0, state?.generalDevMm ?? DEFAULT_GENERAL_DEV_MM);
  const active = tolerances.filter((t) => t.active);
  const relatedIds = new Set<string>([feat.id]);
  if (feat.type === 'cylinder') {
    const ax = model.features.find((f) => f.type === 'axis' && f.parentId === feat.id);
    if (ax) relatedIds.add(ax.id);
  } else if (feat.type === 'axis' && feat.parentId) {
    relatedIds.add(feat.parentId);
  }

  const isPrimaryDatum = !!(datums?.A && relatedIds.has(datums.A));
  const mine = active.filter((t) => relatedIds.has(t.targetId));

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

  // 1. Untoleranced feature: moves freely within general manufacturing deviation (Allgemeinabweichung)
  if (!hasExplicitTol) {
    const hasAny = feat.selectable && freeMm > 1e-6;
    return {
      formMm: hasAny ? freeMm * 0.55 : 0,
      oriMm: hasAny ? freeMm : 0,
      axisMm: hasAny ? freeMm * 0.9 : 0,
      locMm: hasAny ? freeMm * 0.6 : 0,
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
      feat.type === 'cylinder' || feat.type === 'axis'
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
      feat.type === 'cylinder' || feat.type === 'axis'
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
    feat.type === 'cylinder' || feat.type === 'axis'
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
 * associated ISO 5459 datums (`A`, `B`, `C`) in `assocCtx`.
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
    const ap = assocCtx.planesByLabel[lbl];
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
    const aa = assocCtx.axesByLabel[lbl];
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
  zoneRadiusMm: number;
  scaleFactorMm: number;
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
      zoneRadiusMm: 0,
      scaleFactorMm: 0,
      visualDispScale: visualScale,
      hasExplicitTol: false,
      isActive: false,
    };
  }

  const lim = getFeatureLimits(cyl, model, tolerances, state, datums);
  const effAxisTol = lim.axisMm > 0 ? lim.axisMm : lim.formMm > 0 ? lim.formMm * 0.55 : 0;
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
      zoneRadiusMm: 0,
      scaleFactorMm: 0,
      visualDispScale: visualScale,
      hasExplicitTol: lim.hasExplicitTol,
      isActive: !!zoneFrame?.coupledToDatum,
    };
  }

  // Compute max raw magnitude over 17 sample points along axis to guarantee strict < 0.92 containment
  const shiftBiasX = lim.governingKind === 'free' || lim.governingKind === 'location' ? 0.28 * drive.tiltY : 0;
  const shiftBiasY = lim.governingKind === 'free' || lim.governingKind === 'location' ? -0.24 * drive.tiltX : 0;
  let maxMag = 1e-6;
  for (let k = 0; k <= 16; k++) {
    const uk = k / 16;
    const tk = uk * 2 - 1;
    const rx =
      shiftBiasX +
      0.52 * drive.tiltX * tk +
      0.42 * drive.bendX * (0.62 * Math.sin(Math.PI * uk + 0.35 + seed * 0.2) + 0.38 * (tk * tk - 0.32) - 0.14);
    const ry =
      shiftBiasY +
      0.52 * drive.tiltY * tk +
      0.42 * drive.bendY * (0.58 * Math.cos(1.35 * Math.PI * uk - 0.4) - 0.34 * tk * tk + 0.18 * tk);
    const m = Math.hypot(rx, ry);
    if (m > maxMag) maxMag = m;
  }

  const zoneRadius = 0.5 * effAxisTol;
  const driveAmp = Math.min(
    1,
    Math.max(Math.abs(drive.tiltX), Math.abs(drive.tiltY), Math.abs(drive.bendX), Math.abs(drive.bendY)),
  );
  const targetMagMm = zoneRadius * 0.9 * driveAmp;
  const scaleFactorMm = maxMag > 1e-6 ? targetMagMm / maxMag : 0;

  // Keep untoleranced free visual deflection bounded relative to part size so thin walls/bushings never tear apart
  let visualDispScale = visualScale;
  if (!lim.hasExplicitTol && targetMagMm > 1e-9) {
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
    zoneRadiusMm: zoneRadius,
    scaleFactorMm,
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
  const limShift = prof.hasExplicitTol ? 0 : 1;
  const shiftBiasX = limShift ? 0.28 * prof.drive.tiltY : 0;
  const shiftBiasY = limShift ? -0.24 * prof.drive.tiltX : 0;

  const rawX =
    shiftBiasX +
    0.52 * prof.drive.tiltX * tau +
    0.42 *
      prof.drive.bendX *
      (0.62 * Math.sin(Math.PI * u01 + 0.35 + prof.seed * 0.2) + 0.38 * (tau * tau - 0.32) - 0.14);
  const rawY =
    shiftBiasY +
    0.52 * prof.drive.tiltY * tau +
    0.42 *
      prof.drive.bendY *
      (0.58 * Math.cos(1.35 * Math.PI * u01 - 0.4) - 0.34 * tau * tau + 0.18 * tau);

  const dxMm = rawX * prof.scaleFactorMm;
  const dyMm = rawY * prof.scaleFactorMm;
  const radialOffsetMm = Math.hypot(dxMm, dyMm);
  const vScaleUse = overrideVisualScale ?? prof.visualDispScale;

  const dispPt = vAdd(
    basePt,
    vAdd(vScale(prof.e1, dxMm * vScaleUse), vScale(prof.e2, dyMm * vScaleUse)),
  );
  return { point: dispPt, radialOffsetMm, zoneRadiusMm: prof.zoneRadiusMm };
}

/**
 * Evaluate deformed 3D centerline point C(s) for a cylinder or derived axis at axial coordinate s ∈ [axialMin, axialMax].
 * Coupled to the live associated DRF (`assocCtx`) and guaranteed strictly bounded (< 0.94 * zoneRadius) inside its active axis tolerance zone!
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
): { point: Vec3; radialOffsetMm: number; zoneRadiusMm: number } {
  const prof = prepareAxisProfile(feat, model, tolerances, state, visualScale, assocCtx, datums);
  return evalPreparedAxis(prof, s);
}

/**
 * Compute deformed vertex positions for ANY integral CAD face mesh (plane, cylinder, cone, sphere)
 * with free general deviations for untoleranced features, strictly bounded (< 0.94) asymmetric form/orientation
 * errors for toleranced features, and full kinematic coupling to live ISO 5459 associated datums (`assocCtx`).
 */
export function deformFaceMesh(
  feat: CadFeature,
  model: CadModel,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale = 1.0,
  assocCtx?: AssocDrfContext | null,
  datums?: DatumMap,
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

  const lim = getFeatureLimits(feat, model, tolerances, state, datums);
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
    let tMaxAbs = 1e-6;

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
      if (Math.abs(tl) > tMaxAbs) tMaxAbs = Math.abs(tl);
    }

    const wSpan = Math.max(1e-6, wMax - wMin);
    const wMid = 0.5 * (wMin + wMax);

    // Special ISO 8015 case: Form-only (Flatness) on a non-datum plane!
    // The flat surface may still tilt freely as a rigid flat plane, while its waviness is clamped to `formMm`
    // and its floating flatness zone tilts synchronously with `frameNormal`!
    if (lim.governingKind === 'form' && !lim.isPrimaryDatum && lim.oriMm > 1e-6) {
      const tiltMag = Math.min(1, Math.hypot(drive.tiltX, drive.tiltY));
      const maxFormOnlyTiltVis = Math.min(R * 0.08, model.diag * 0.022);
      const freeTiltHalfVis = Math.min(0.5 * lim.oriMm * 0.85 * tiltMag * visualScale, maxFormOnlyTiltVis);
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

    // Physical budgets in real mm
    const isFormOnly = lim.governingKind === 'form';
    const govTol = isFormOnly ? lim.formMm : lim.oriMm > 0 ? lim.oriMm : lim.formMm;
    const govHalf = 0.5 * govTol;
    const formHalfBudget = 0.5 * lim.formMm * 0.9 * Math.min(1, Math.abs(drive.waveAmp));
    const tiltHalfBudget =
      !isFormOnly && lim.oriMm > 0
        ? Math.max(0, govHalf * 0.92 - formHalfBudget) * Math.min(1, Math.hypot(drive.tiltX, drive.tiltY))
        : 0;

    let dMin = Infinity;
    let dMax = -Infinity;
    let maxAbs = 0;
    const dispMm = new Float64Array(nVerts);

    for (let i = 0; i < nVerts; i++) {
      const wn = (rawWave[i] - wMid) / (0.5 * wSpan); // exact [-1, +1]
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

    // For untoleranced free faces only, cap visual displacement relative to face size & model diag
    // so thin plates/bushings stay coherent while still visibly waving & tilting (~3x tighter GD&T!)
    let effVisScale = visualScale;
    if (!lim.hasExplicitTol && maxAbs * safety > 1e-9) {
      const maxFreeVis = Math.min(R * 0.13, model.diag * 0.032);
      if (maxAbs * safety * visualScale > maxFreeVis) {
        effVisScale = maxFreeVis / (maxAbs * safety);
      }
    }

    const needRotate = frameNormal[0] !== n0[0] || frameNormal[1] !== n0[1] || frameNormal[2] !== n0[2];
    for (let i = 0; i < nVerts; i++) {
      const dScaled = dispMm[i] * safety * effVisScale;
      if (needRotate || frameOrigin !== feat.origin) {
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
    return {
      positions: out,
      maxNormalDispMm: finalMaxAbs,
      maxFormSpanMm: finalSpan,
      maxRadialDispMm: 0,
      utilizationRatio: lim.hasExplicitTol && govHalf > 1e-9 ? finalMaxAbs / govHalf : 0,
      isFreeDeform: !lim.hasExplicitTol,
      floatingOrigin: [...frameOrigin],
      floatingAxis: [...frameNormal],
      effectiveVisualScale: effVisScale,
    };
  }

  // --- CYLINDRICAL / CONICAL FACE ---
  if (feat.type === 'cylinder' || feat.type === 'cone') {
    const ax0 = vUnit(feat.axis);
    const [e1_0, e2_0] = orthoBasis(ax0);
    const axMin = feat.axialMin;
    const axMax = feat.axialMax;
    const midS = 0.5 * (axMin + axMax);
    const len = Math.max(1e-3, axMax - axMin);
    const nomMid = vAdd(feat.origin, vScale(ax0, midS));

    // Prepare axis deformation profile ONCE (coupled to DRF if orientation/location tolerance active!)
    const axisProf = prepareAxisProfile(feat, model, tolerances, state, visualScale, assocCtx, datums);
    const zoneFrame =
      lim.governingRefDatums.length > 0 && assocCtx
        ? resolveToleranceZoneFrame(lim.governingKind, lim.governingRefDatums, feat, model, assocCtx)
        : null;
    const frameOrigin = zoneFrame ? zoneFrame.origin : nomMid;
    const frameAxis = zoneFrame ? zoneFrame.axis : ax0;
    const rotFn: (v: Vec3) => Vec3 = zoneFrame ? zoneFrame.rotateDir : (v: Vec3): Vec3 => [v[0], v[1], v[2]];

    const rawRad = new Float64Array(nVerts);
    const sVals = new Float64Array(nVerts);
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
      const tau = ((s - axMin) / len) * 2 - 1;
      const rw = rawAsymmetricCylinderWave(theta, tau, seed, drive.phaseAngle);
      rawRad[i] = rw;
      if (rw < rMin) rMin = rw;
      if (rw > rMax) rMax = rw;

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

    // Radial cylindricity/form zone half-width
    const radialTol = lim.formMm > 0 ? lim.formMm : lim.oriMm * 0.45;
    const radialHalfBudget = 0.5 * radialTol * 0.9 * Math.min(1, Math.abs(drive.waveAmp));

    // Cap free visual radial lobing for untoleranced cylinders so high ampScale stays realistic
    let radVisScale = visualScale;
    if (!lim.hasExplicitTol && radialHalfBudget > 1e-9) {
      const cylR = Math.max(2, feat.radius ?? 8);
      const maxRadVis = Math.min(cylR * 0.065, model.diag * 0.018);
      if (radialHalfBudget * visualScale > maxRadVis) {
        radVisScale = maxRadVis / radialHalfBudget;
      }
    }

    let maxRadErr = 0;
    let maxUtil = 0;

    for (let i = 0; i < nVerts; i++) {
      const s = sVals[i];
      const rn = (rawRad[i] - rMid) / (0.5 * rSpan); // exact [-1, +1]
      const drMm = rn * radialHalfBudget;
      if (Math.abs(drMm) > maxRadErr) maxRadErr = Math.abs(drMm);

      // Axis shift/bow at this axial coordinate s (already in coupled frame!)
      const axRes = evalPreparedAxis(axisProf, s);
      const frameAxPt = vAdd(frameOrigin, vScale(frameAxis, s - midS));
      const shiftVis = vSub(axRes.point, frameAxPt);

      if (lim.hasExplicitTol) {
        if (axRes.zoneRadiusMm > 1e-9) {
          maxUtil = Math.max(maxUtil, axRes.radialOffsetMm / axRes.zoneRadiusMm);
        }
        if (radialTol > 1e-9) {
          maxUtil = Math.max(maxUtil, Math.abs(drMm) / (0.5 * radialTol));
        }
      }

      out[i * 3] = baseXs[i] + shiftVis[0] + radUnitX[i] * drMm * radVisScale;
      out[i * 3 + 1] = baseYs[i] + shiftVis[1] + radUnitY[i] * drMm * radVisScale;
      out[i * 3 + 2] = baseZs[i] + shiftVis[2] + radUnitZ[i] * drMm * radVisScale;
    }

    // Compute floating mean axis (from the deformed centerline endpoints) for form-only cylindricity/straightness zones
    const pStart = evalPreparedAxis(axisProf, axMin).point;
    const pEnd = evalPreparedAxis(axisProf, axMax).point;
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
      utilizationRatio: lim.hasExplicitTol ? Math.min(0.95, maxUtil) : 0,
      isFreeDeform: !lim.hasExplicitTol,
      floatingOrigin: floatMid,
      floatingAxis: floatAxis,
    };
  }

  // --- SPHERICAL FACE ---
  if (feat.type === 'sphere') {
    const zoneFrame =
      lim.governingRefDatums.length > 0 && assocCtx
        ? resolveToleranceZoneFrame(lim.governingKind, lim.governingRefDatums, feat, model, assocCtx)
        : null;
    const frameOrigin = zoneFrame ? zoneFrame.origin : feat.origin;

    const govTol = lim.locMm > 0 ? lim.locMm : lim.oriMm > 0 ? lim.oriMm : lim.formMm;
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
        ? Math.max(0, govHalf * 0.9 - formHalfBudget) * Math.min(1, Math.hypot(drive.tiltX, drive.tiltY))
        : 0;
    const shiftDir = vUnit([drive.tiltX || 0.7, drive.tiltY || 0.5, 0.35 * drive.bendX]);
    let effVisScale = visualScale;
    if (!lim.hasExplicitTol && govHalf > 1e-9) {
      const maxSphVis = Math.max(1, (feat.radius ?? 6) * 0.14);
      if (govHalf * visualScale > maxSphVis) effVisScale = maxSphVis / govHalf;
    }

    let maxDisp = 0;
    const originShift = vSub(frameOrigin, feat.origin);
    for (let i = 0; i < nVerts; i++) {
      const rn = (rawRad[i] - rMid) / (0.5 * rSpan);
      const drMm = rn * formHalfBudget;
      const dxMm = shiftDir[0] * shiftMag + ruX[i] * drMm;
      const dyMm = shiftDir[1] * shiftMag + ruY[i] * drMm;
      const dzMm = shiftDir[2] * shiftMag + ruZ[i] * drMm;
      const mag = Math.hypot(dxMm, dyMm, dzMm);
      if (mag > maxDisp) maxDisp = mag;
      out[i * 3] = src[i * 3] + originShift[0] + dxMm * effVisScale;
      out[i * 3 + 1] = src[i * 3 + 1] + originShift[1] + dyMm * effVisScale;
      out[i * 3 + 2] = src[i * 3 + 2] + originShift[2] + dzMm * effVisScale;
    }

    return {
      positions: out,
      maxNormalDispMm: maxDisp,
      maxFormSpanMm: maxDisp * 2,
      maxRadialDispMm: maxDisp,
      utilizationRatio: lim.hasExplicitTol && govHalf > 1e-9 ? Math.min(0.95, maxDisp / govHalf) : 0,
      isFreeDeform: !lim.hasExplicitTol,
      floatingOrigin: [...frameOrigin],
      floatingAxis: [...feat.axis],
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

/**
 * DIN EN ISO 5459 Associated Datum Plane (Bezugs-Ersatzebene / Prüfplatte):
 * - Primary: exact exterior 3-point tangent support plane (ZERO material penetration, stable tripod contact).
 * - Secondary perpendicular to primary (`secondary_perp`): exact 2-point exterior support plane strictly ⊥ primaryNormal.
 * - Tertiary (`tertiary_fixed`): exact 1-point exterior support plane with fixed orientation.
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
): AssociatedPlaneDatum | null {
  if (feat.type !== 'plane' || !feat.mesh) return null;

  const def = deformFaceMesh(feat, model, tolerances, state, visualScale, assocCtx, datums);
  const physScale = Math.max(1e-6, def.effectiveVisualScale ?? visualScale);
  const pos = def.positions;
  const nVerts = pos.length / 3;
  const n0 = vUnit(feat.axis);
  const R = Math.max(1, feat.radius ?? 10);

  // --- ISO 5459 TERTIARY PLANE (1-point exterior contact, fixed orientation) ---
  if (constraint?.kind === 'tertiary_fixed') {
    const nFix = vUnit(alignSign(constraint.fixedNormal, n0));
    const [ae1, ae2] = orthoBasis(nFix);
    let maxH = -Infinity;
    let minH = Infinity;
    let bestPt: Vec3 = [...feat.origin];
    for (let i = 0; i < nVerts; i++) {
      const p: Vec3 = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
      const h = vDot(vSub(p, feat.origin), nFix);
      if (h > maxH) {
        maxH = h;
        bestPt = p;
      }
      if (h < minH) minH = h;
    }
    const maxGap = Math.max(0, maxH - minH);
    const cosTilt = clamp(Math.abs(vDot(nFix, n0)), 0, 1);
    const tiltDeg = ((Math.acos(cosTilt) / Math.max(1, visualScale)) * 180) / Math.PI;
    return {
      label,
      featId: feat.id,
      origin: vAdd(feat.origin, vScale(nFix, maxH)),
      normal: nFix,
      e1: ae1,
      e2: ae2,
      radius: R,
      contactPoints: [bestPt],
      maxGapMm: maxGap / physScale,
      tiltDeg,
    };
  }

  // --- ISO 5459 SECONDARY PERPENDICULAR PLANE (2-point exterior contact, strictly ⊥ primaryNormal) ---
  if (constraint?.kind === 'secondary_perp') {
    const pNorm = vUnit(constraint.primaryNormal);
    const nProj = vSub(n0, vScale(pNorm, vDot(n0, pNorm)));
    if (vNorm(nProj) > 0.25) {
      const nRef = vUnit(nProj);
      const tAxis = vUnit(vCross(pNorm, nRef));
      const pts1D: Array<{ t: number; h: number; p: Vec3 }> = [];
      let tMin = Infinity;
      let tMax = -Infinity;
      for (let i = 0; i < nVerts; i++) {
        const p: Vec3 = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
        const rel = vSub(p, feat.origin);
        const t = vDot(rel, tAxis);
        const h = vDot(rel, nRef);
        if (t < tMin) tMin = t;
        if (t > tMax) tMax = t;
        pts1D.push({ t, h, p });
      }
      const tMid = 0.5 * (tMin + tMax);

      // Build upper convex hull in (t, h) and find the unique support edge straddling tMid
      pts1D.sort((a, b) => a.t - b.t || b.h - a.h);
      const upper: Array<{ t: number; h: number; p: Vec3 }> = [];
      for (const pt of pts1D) {
        if (upper.length > 0 && Math.abs(pt.t - upper[upper.length - 1].t) < 1e-6) {
          continue; // keep highest h for coinciding t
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

      let slope = 0;
      let c0 = upper[0]?.h ?? 0;
      let contacts: Vec3[] = upper[0] ? [upper[0].p] : [[...feat.origin]];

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

      let maxGap = 0;
      for (const pt of pts1D) {
        const g = c0 + slope * pt.t - pt.h;
        if (g > maxGap) maxGap = g;
      }

      // Exact normal strictly perpendicular to pNorm: nRef - slope * tAxis
      const assocNormal = vUnit(vSub(nRef, vScale(tAxis, slope)));
      const [ae1, ae2] = orthoBasis(assocNormal);
      const assocOrigin = vAdd(feat.origin, vScale(nRef, c0));
      const cosTilt = clamp(Math.abs(vDot(assocNormal, n0)), 0, 1);
      const tiltDeg = ((Math.acos(cosTilt) / Math.max(1, visualScale)) * 180) / Math.PI;

      return {
        label,
        featId: feat.id,
        origin: assocOrigin,
        normal: assocNormal,
        e1: ae1,
        e2: ae2,
        radius: R,
        contactPoints: contacts,
        maxGapMm: maxGap / physScale,
        tiltDeg,
      };
    }
  }

  // --- ISO 5459 PRIMARY PLANE (3-point exterior tangent tripod support plane) ---
  const [e1, e2] = orthoBasis(n0);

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
      const byH = uniq.map((_, i) => i).sort((a, b) => uniq[b].h - uniq[a].h);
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

  let a = 0;
  let b = 0;
  let c0 = maxH;
  let contactPoints: Vec3[] = [];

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

  let maxGap = 0;
  for (const pt of pts) {
    const g = c0 + a * pt.u + b * pt.v - pt.h;
    if (g > maxGap) maxGap = g;
  }

  // Plane equation in world space: h = c0 + a*u + b*v  => normal proportional to n0 - a*e1 - b*e2
  const assocNormal = vUnit(vSub(n0, vAdd(vScale(e1, a), vScale(e2, b))));
  const [ae1, ae2] = orthoBasis(assocNormal);
  const assocOrigin = vAdd(feat.origin, vScale(n0, c0));
  const realTiltRad = Math.atan(Math.hypot(a, b) / physScale);

  return {
    label,
    featId: feat.id,
    origin: assocOrigin,
    normal: assocNormal,
    e1: ae1,
    e2: ae2,
    radius: R,
    contactPoints,
    maxGapMm: maxGap / physScale,
    tiltDeg: (realTiltRad * 180) / Math.PI,
  };
}

/**
 * DIN EN ISO 5459 Associated Axis/Cylinder Datum (Hüllzylinder / Pferchzylinder + ideale Bezugsachse).
 * If `fixedAxisDir` is given (e.g. secondary datum axis constrained strictly ⊥ primary datum plane A),
 * locks orientation to `fixedAxisDir` while fitting the cylinder's real shifted centerline position.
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
): AssociatedAxisDatum | null {
  const cyl =
    feat.type === 'axis' && feat.parentId
      ? model.features.find((f) => f.id === feat.parentId) ?? feat
      : feat;
  if (cyl.type !== 'cylinder') return null;

  const axMin = cyl.axialMin;
  const axMax = cyl.axialMax;
  const prof = prepareAxisProfile(cyl, model, tolerances, state, visualScale, assocCtx, datums);

  // Fit straight line through deformed centerline samples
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

  let assocAxis: Vec3;
  if (fixedAxisDir) {
    assocAxis = vUnit(alignSign(fixedAxisDir, cyl.axis));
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
    assocAxis =
      denom > 1e-8
        ? vUnit(alignSign([dx / denom, dy / denom, dz / denom], cyl.axis))
        : vUnit(cyl.axis);
  }

  // Reference origin at s = 0 so `origin + axis * axialMin/Max` land exactly on the two cylinder end faces
  const assocOrigin = vSub(meanP, vScale(assocAxis, meanS));

  // Compute circumscribed (shaft) or inscribed (bore) radius over deformed vertices
  const def = deformFaceMesh(cyl, model, tolerances, state, visualScale, assocCtx, datums);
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
  const cosTilt = clamp(Math.abs(vDot(assocAxis, cyl.axis)), 0, 1);
  const tiltDeg = ((Math.acos(cosTilt) / Math.max(1, visualScale)) * 180) / Math.PI;

  return {
    label,
    featId: feat.id,
    origin: assocOrigin,
    axis: assocAxis,
    radius: extR,
    axialMin: axMin,
    axialMax: axMax,
    isInternal: cyl.isInternal,
    maxDeviationMm: maxDevVisual / Math.max(1e-6, visualScale),
    tiltDeg,
  };
}

/**
 * Hierarchically compute all assigned Associated Datums (A -> B -> C) per DIN EN ISO 5459.
 * Secondary & tertiary datums automatically obey orientation precedence from higher-ranking datums
 * (e.g. secondary plane B ⊥ A with 2-point contact, secondary axis B ⊥ A, tertiary plane C ⊥ A,B with 1-point contact).
 */
export function computeAllAssociatedDatums(
  model: CadModel,
  datums: DatumMap,
  tolerances: ToleranceSpec[],
  state: DeformState,
  visualScale = 1.0,
): AssocDrfContext {
  const ctx: AssocDrfContext = {
    planes: [],
    axes: [],
    planesByLabel: {},
    axesByLabel: {},
    datums: { ...datums },
  };

  for (const lbl of ['A', 'B', 'C'] as DatumLabel[]) {
    const fid = datums[lbl];
    if (!fid) continue;
    const feat = model.features.find((f) => f.id === fid);
    if (!feat) continue;

    if (feat.type === 'plane') {
      let constraint:
        | { kind: 'secondary_perp'; primaryNormal: Vec3 }
        | { kind: 'tertiary_fixed'; fixedNormal: Vec3 }
        | undefined;

      const primPlane = lbl !== 'A' ? ctx.planesByLabel.A : undefined;
      if (lbl === 'B' && primPlane) {
        const featA = model.features.find((f) => f.id === primPlane.featId);
        if (featA && Math.abs(vDot(vUnit(feat.axis), vUnit(featA.axis))) < 0.25) {
          constraint = { kind: 'secondary_perp', primaryNormal: primPlane.normal };
        }
      } else if (lbl === 'C') {
        const activeHigher: DatumLabel[] = [];
        if (ctx.planesByLabel.A || ctx.axesByLabel.A) activeHigher.push('A');
        if (ctx.planesByLabel.B || ctx.axesByLabel.B) activeHigher.push('B');
        if (activeHigher.length >= 2) {
          const tf = buildDrfRigidTransform(activeHigher, model, ctx);
          if (tf.coupled) {
            constraint = { kind: 'tertiary_fixed', fixedNormal: tf.rotateDir(feat.axis) };
          }
        } else if (primPlane) {
          const featA = model.features.find((f) => f.id === primPlane.featId);
          if (featA && Math.abs(vDot(vUnit(feat.axis), vUnit(featA.axis))) < 0.25) {
            constraint = { kind: 'secondary_perp', primaryNormal: primPlane.normal };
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
        ctx,
        datums,
        constraint,
      );
      if (ap) {
        ctx.planes.push(ap);
        ctx.planesByLabel[lbl] = ap;
      }
    } else if (feat.type === 'cylinder' || feat.type === 'axis') {
      const cyl =
        feat.type === 'axis' && feat.parentId
          ? model.features.find((f) => f.id === feat.parentId) ?? feat
          : feat;
      let fixedAxisDir: Vec3 | undefined;
      const primPlane = lbl !== 'A' ? ctx.planesByLabel.A : undefined;
      if (primPlane) {
        const featA = model.features.find((f) => f.id === primPlane.featId);
        // ISO 5459: secondary/tertiary cylinder datum nominally perpendicular to primary plane A
        // has its associated axis strictly perpendicular to A's associated plane normal!
        if (featA && Math.abs(vDot(vUnit(cyl.axis), vUnit(featA.axis))) > 0.85) {
          fixedAxisDir = primPlane.normal;
        }
      }
      const aa = computeAssociatedAxisDatum(
        lbl,
        feat,
        model,
        tolerances,
        state,
        visualScale,
        ctx,
        datums,
        fixedAxisDir,
      );
      if (aa) {
        ctx.axes.push(aa);
        ctx.axesByLabel[lbl] = aa;
      }
    }
  }

  return ctx;
}
