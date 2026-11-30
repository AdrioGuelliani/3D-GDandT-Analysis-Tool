import type { CadFeature, CadModel, Vec3 } from '../cad/types';
import { orthoBasis, vAdd, vCross, vDot, vNorm, vScale, vSub, vUnit } from '../cad/vec3';
import { TOL_META } from './dinSymbols';
import { axisToAxisDistance } from './dofValidator';
import type {
  AssemblyChainContributor,
  AssemblyChainReport,
  AssemblyClosingSpec,
  AssemblyMate,
  ClosingDirection,
  SdtHistogramBin,
  ToleranceSpec,
} from './types';

/** Curated, muted engineering CAD part palettes (distinct from orange selection, cyan hover, green datum, red axes). */
export const ASSEMBLY_PALETTE_DARK = [
  0x7ea6cc, // Steel Blue
  0xc4b08e, // Warm Brass-Pewter
  0x7eb598, // Sage Aluminum
  0xa496c9, // Slate Lavender
  0xc99679, // Copper Bronze
  0x6fafb8, // Teal Steel
  0xc08ca4, // Dusty Rose Alloy
  0xa3b37a, // Olive Titanium
  0x89b6d4, // Sky Alloy
  0xc8b57e, // Sand Gold
  0x94a3b8, // Cool Slate
  0x8bc2b0, // Mint Chrome
];

export const ASSEMBLY_PALETTE_LIGHT = [
  0x6692bd,
  0xb39b73,
  0x659e81,
  0x8c7db8,
  0xb88162,
  0x579aa3,
  0xad748e,
  0x8c9e62,
  0x6f9fc0,
  0xb5a064,
  0x7b8da3,
  0x6fa896,
];

export const UNIFORM_PART_COLOR_DARK = 0x9aa9bc;
export const UNIFORM_PART_COLOR_LIGHT = 0x8b9eb2;

export const ISO_FIT_PRESETS: Array<{ label: string; clearanceMm: number }> = [
  { label: 'Spielfrei (0,000)', clearanceMm: 0 },
  { label: 'H7/h6 (0,012)', clearanceMm: 0.012 },
  { label: 'H7/g6 (0,025)', clearanceMm: 0.025 },
  { label: 'H7/f7 (0,045)', clearanceMm: 0.045 },
  { label: 'Schraube (0,200)', clearanceMm: 0.2 },
];

export function getPartColorNum(
  partIdx: number,
  light: boolean,
  colorByPart: boolean,
  stepColor?: number,
): number {
  if (!colorByPart) {
    return light ? UNIFORM_PART_COLOR_LIGHT : UNIFORM_PART_COLOR_DARK;
  }
  if (typeof stepColor === 'number' && Number.isFinite(stepColor)) {
    return stepColor;
  }
  const pal = light ? ASSEMBLY_PALETTE_LIGHT : ASSEMBLY_PALETTE_DARK;
  return pal[Math.abs(partIdx) % pal.length];
}

export function hexNumToCss(hex: number): string {
  return `#${(hex & 0xffffff).toString(16).padStart(6, '0')}`;
}

/** Compute per-part 3D explosion translation vectors away from the assembly center. */
export function computePartExplodeOffsets(model: CadModel, explodeFactor: number): Map<string, Vec3> {
  const out = new Map<string, Vec3>();
  const f = Math.max(0, Math.min(1, explodeFactor));
  if (f <= 1e-4 || model.partNames.length <= 1) {
    for (const p of model.partNames) out.set(p, [0, 0, 0]);
    return out;
  }

  const diag = Math.max(10, model.diag);
  const asmCenter = model.center;

  // Compute each part's bounding-box center
  const partCenters = new Map<string, Vec3>();
  for (const partName of model.partNames) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (const feat of model.features) {
      if (feat.derived || feat.partName !== partName) continue;
      if (feat.bbox[0] < minX) minX = feat.bbox[0];
      if (feat.bbox[1] < minY) minY = feat.bbox[1];
      if (feat.bbox[2] < minZ) minZ = feat.bbox[2];
      if (feat.bbox[3] > maxX) maxX = feat.bbox[3];
      if (feat.bbox[4] > maxY) maxY = feat.bbox[4];
      if (feat.bbox[5] > maxZ) maxZ = feat.bbox[5];
    }
    if (Number.isFinite(minX)) {
      partCenters.set(partName, [
        0.5 * (minX + maxX),
        0.5 * (minY + maxY),
        0.5 * (minZ + maxZ),
      ]);
    } else {
      partCenters.set(partName, [...asmCenter]);
    }
  }

  model.partNames.forEach((partName, idx) => {
    const c = partCenters.get(partName) ?? asmCenter;
    const rel = vSub(c, asmCenter);
    const dist = vNorm(rel);
    if (dist > diag * 0.02) {
      const dir = vScale(rel, 1 / dist);
      const mag = f * (dist * 0.68 + diag * 0.14);
      out.set(partName, vScale(dir, mag));
    } else {
      // Concentric part sharing assembly center -> spread deterministically along Z / XY
      const sign = idx % 2 === 0 ? -1 : 1;
      const tier = Math.floor(idx / 2);
      const dir: Vec3 = tier === 0
        ? [0, 0, sign]
        : vUnit([Math.cos(tier * 2.1), Math.sin(tier * 2.1), sign * 0.5]);
      out.set(partName, vScale(dir, f * diag * 0.24));
    }
  });

  return out;
}

function bboxesOverlap(a: CadFeature['bbox'], b: CadFeature['bbox'], pad: number): boolean {
  return (
    a[0] - pad <= b[3] + pad && a[3] + pad >= b[0] - pad
    && a[1] - pad <= b[4] + pad && a[4] + pad >= b[1] - pad
    && a[2] - pad <= b[5] + pad && a[5] + pad >= b[2] - pad
  );
}

/**
 * Automatically detect realistic 3D mating contacts (planar seats & coaxial fits)
 * between distinct parts of a multi-part CAD assembly.
 */
export function detectAssemblyMates(model: CadModel): AssemblyMate[] {
  if (model.partNames.length < 2) return [];

  const diag = Math.max(10, model.diag);
  const planeGapTol = Math.max(0.35, diag * 0.004);
  const bboxPad = Math.max(0.6, diag * 0.006);
  const axisDistTol = Math.max(0.35, diag * 0.005);

  const planes = model.features.filter((f) => f.selectable && f.type === 'plane');
  const axes = model.features.filter((f) => f.selectable && f.derived && f.type === 'axis');

  type Candidate = {
    pairKey: string;
    partA: string;
    partB: string;
    type: 'planar' | 'coaxial';
    featAId: string;
    featBId: string;
    clearanceMm: number;
    score: number;
    note: string;
  };

  const bestPlanar = new Map<string, Candidate>();
  const bestCoaxial = new Map<string, Candidate>();

  const makeKey = (p1: string, p2: string) => (p1 < p2 ? `${p1}|||${p2}` : `${p2}|||${p1}`);

  // 1. Planar mating contacts (touching parallel/anti-parallel planes on different parts)
  for (let i = 0; i < planes.length; i++) {
    const a = planes[i];
    for (let j = i + 1; j < planes.length; j++) {
      const b = planes[j];
      if (a.partName === b.partName) continue;
      const dot = vDot(a.axis, b.axis);
      if (Math.abs(dot) < 0.985) continue;

      const planeDist = Math.abs(vDot(vSub(b.origin, a.origin), a.axis));
      if (planeDist > planeGapTol) continue;
      if (!bboxesOverlap(a.bbox, b.bbox, bboxPad)) continue;

      const pairKey = makeKey(a.partName, b.partName);
      // Prefer anti-parallel mating faces (opposing outward normals) and larger contact area
      const opposeBonus = dot < -0.95 ? 1.25 : 0.9;
      const score = Math.min(a.area, b.area) * opposeBonus / (1 + planeDist * 5);
      const prev = bestPlanar.get(pairKey);
      if (!prev || score > prev.score) {
        bestPlanar.set(pairKey, {
          pairKey,
          partA: a.partName,
          partB: b.partName,
          type: 'planar',
          featAId: a.id,
          featBId: b.id,
          clearanceMm: 0,
          score,
          note: `Plananlage (Abstand ${planeDist.toFixed(2)} mm)`,
        });
      }
    }
  }

  // 2. Coaxial cylindrical fits (bore-shaft or aligned bolt/bushing axes on different parts)
  const parentById = new Map<string, CadFeature>();
  for (const f of model.features) {
    if (!f.derived) parentById.set(f.id, f);
  }

  for (let i = 0; i < axes.length; i++) {
    const a = axes[i];
    const cylA = a.parentId ? parentById.get(a.parentId) : undefined;
    for (let j = i + 1; j < axes.length; j++) {
      const b = axes[j];
      if (a.partName === b.partName) continue;
      const dot = Math.abs(vDot(a.axis, b.axis));
      if (dot < 0.992) continue;

      const radialDist = axisToAxisDistance(a.origin, a.axis, b.origin, b.axis);
      if (radialDist > axisDistTol) continue;

      const cylB = b.parentId ? parentById.get(b.parentId) : undefined;
      const rA = cylA?.radius ?? a.radius ?? 5;
      const rB = cylB?.radius ?? b.radius ?? 5;
      const rMax = Math.max(rA, rB, 1);
      const rDiff = Math.abs(rA - rB);
      if (rDiff > Math.max(1.2, rMax * 0.18)) continue;

      // Project axial spans of both cylinders onto a.axis
      const sA0 = a.axialMin;
      const sA1 = a.axialMax;
      const bRel = vDot(vSub(b.origin, a.origin), a.axis);
      const sB0 = bRel + (vDot(a.axis, b.axis) >= 0 ? b.axialMin : -b.axialMax);
      const sB1 = bRel + (vDot(a.axis, b.axis) >= 0 ? b.axialMax : -b.axialMin);
      const overlap = Math.min(sA1, sB1) - Math.max(sA0, sB0);
      const axialGap = overlap >= 0 ? 0 : -overlap;
      if (axialGap > Math.max(10.0, diag * 0.16)) continue;

      const isBoreShaft = Boolean(cylA && cylB && cylA.isInternal !== cylB.isInternal);
      let clearanceMm = 0.025; // Realistic ISO H7/g6 default when CAD is modeled line-to-line
      if (isBoreShaft && cylA && cylB) {
        const rBore = cylA.isInternal ? rA : rB;
        const rShaft = cylA.isInternal ? rB : rA;
        const nomClear = 2 * (rBore - rShaft);
        if (nomClear >= 0.002 && nomClear <= 1.2) {
          clearanceMm = Math.round(nomClear * 1000) / 1000;
        }
      }

      const pairKey = makeKey(a.partName, b.partName);
      const score =
        (isBoreShaft ? 1000 : 400)
        + (overlap > 0 ? 500 + overlap * 4 : Math.max(0, 200 - axialGap * 18))
        + Math.min(rA, rB) * 2
        - rDiff * 20;

      const prev = bestCoaxial.get(pairKey);
      if (!prev || score > prev.score) {
        bestCoaxial.set(pairKey, {
          pairKey,
          partA: a.partName,
          partB: b.partName,
          type: 'coaxial',
          featAId: a.id,
          featBId: b.id,
          clearanceMm,
          score,
          note: isBoreShaft
            ? `Zylinderpassung ⌀${(2 * Math.min(rA, rB)).toFixed(1).replace('.', ',')}`
            : `Koaxiale Führung ⌀${(2 * Math.min(rA, rB)).toFixed(1).replace('.', ',')}`,
        });
      }
    }
  }

  // Merge candidates: prioritize pairs touching the primary/largest part & spanning connectivity
  const allPairs = new Set<string>([...bestPlanar.keys(), ...bestCoaxial.keys()]);
  const pairEntries = [...allPairs].map((pk) => {
    const pl = bestPlanar.get(pk);
    const cx = bestCoaxial.get(pk);
    return {
      pk,
      pl,
      cx,
      combinedScore: (pl ? pl.score + 500 : 0) + (cx ? cx.score : 0),
    };
  });
  pairEntries.sort((a, b) => b.combinedScore - a.combinedScore);

  // Build a clean mate set (max 14 mates across spanning connections so large assemblies stay legible)
  const mates: AssemblyMate[] = [];
  let idx = 1;
  const maxPairs = Math.min(pairEntries.length, 8);
  for (let i = 0; i < maxPairs; i++) {
    const { pl, cx } = pairEntries[i];
    if (pl) {
      mates.push({
        id: `M${idx++}`,
        type: 'planar',
        featAId: pl.featAId,
        featBId: pl.featBId,
        clearanceMm: pl.clearanceMm,
        active: true,
        autoDetected: true,
        note: pl.note,
      });
    }
    if (cx) {
      mates.push({
        id: `M${idx++}`,
        type: 'coaxial',
        featAId: cx.featAId,
        featBId: cx.featBId,
        clearanceMm: cx.clearanceMm,
        active: true,
        autoDetected: true,
        note: cx.note,
      });
    }
  }

  return mates;
}

/** Pick an intuitive default closing dimension across connected assembly parts. */
export function pickDefaultAssemblyClosing(
  model: CadModel,
  mates: AssemblyMate[],
  functionalLimitMm = 0.1,
): AssemblyClosingSpec | null {
  if (model.partNames.length < 2) return null;

  const byId = new Map(model.features.map((f) => [f.id, f]));
  const activeMates = mates.filter((m) => m.active);

  let startPart = model.partNames[0];
  let endPart = model.partNames[model.partNames.length - 1];

  if (activeMates.length > 0) {
    // Pick base part with highest mate degree / largest plane area
    const adj = new Map<string, Set<string>>();
    for (const m of activeMates) {
      const fA = byId.get(m.featAId);
      const fB = byId.get(m.featBId);
      if (!fA || !fB || fA.partName === fB.partName) continue;
      if (!adj.has(fA.partName)) adj.set(fA.partName, new Set());
      if (!adj.has(fB.partName)) adj.set(fB.partName, new Set());
      adj.get(fA.partName)!.add(fB.partName);
      adj.get(fB.partName)!.add(fA.partName);
    }

    if (adj.size >= 2) {
      const partArea = new Map<string, number>();
      for (const f of model.features) {
        if (!f.derived) partArea.set(f.partName, (partArea.get(f.partName) ?? 0) + f.area);
      }
      startPart = [...adj.keys()].sort((a, b) => {
        const dDiff = (adj.get(b)?.size ?? 0) - (adj.get(a)?.size ?? 0);
        if (dDiff !== 0) return dDiff;
        return (partArea.get(b) ?? 0) - (partArea.get(a) ?? 0);
      })[0];

      // BFS to pick the farthest connected part from startPart (preferring multi-hop chains!)
      const visited = new Set<string>([startPart]);
      const queue: Array<{ p: string; d: number }> = [{ p: startPart, d: 0 }];
      let farthest = startPart;
      let maxD = -1;
      while (queue.length > 0) {
        const cur = queue.shift()!;
        if (cur.d > maxD && cur.p !== startPart) {
          maxD = cur.d;
          farthest = cur.p;
        }
        for (const nb of adj.get(cur.p) ?? []) {
          if (!visited.has(nb)) {
            visited.add(nb);
            queue.push({ p: nb, d: cur.d + 1 });
          }
        }
      }
      endPart = farthest;
    }
  }

  const startFeats = model.features.filter((f) => f.selectable && f.partName === startPart);
  const endFeats = model.features.filter((f) => f.selectable && f.partName === endPart);
  if (startFeats.length === 0 || endFeats.length === 0) return null;

  // Prefer largest plane on start part (typical mounting base)
  const startPlane = startFeats
    .filter((f) => f.type === 'plane')
    .sort((a, b) => b.area - a.area)[0];
  const refFeat = startPlane ?? startFeats[0];

  // Prefer internal bore axis on end part (classic functional guide bore), else last axis, else largest plane
  const endAxes = endFeats.filter((f) => f.derived && f.type === 'axis');
  const endBoreAxis = [...endAxes].reverse().find((a) => {
    const par = a.parentId ? byId.get(a.parentId) : null;
    return par?.isInternal;
  });
  const endPlane = endFeats
    .filter((f) => f.type === 'plane')
    .sort((a, b) => b.area - a.area)[0];
  const targetFeat = endBoreAxis ?? endAxes[endAxes.length - 1] ?? endPlane ?? endFeats[0];

  return {
    refFeatureId: refFeat.id,
    targetFeatureId: targetFeat.id,
    direction: 'auto',
    functionalLimitMm,
  };
}

/** Mulberry32 deterministic PRNG for reproducible Monte-Carlo runs. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller truncated normal in [-1, +1] simulating 3-sigma manufacturing process (Cp = 1.0). */
function randTruncNormal(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return Math.max(-1, Math.min(1, z / 3.0));
}

/** 2D uniform circular disk sample projected onto measurement axis in [-1, +1] (clearance float!). */
function randDiskProjected(rng: () => number): number {
  const r = Math.sqrt(rng());
  const ang = rng() * Math.PI * 2;
  return r * Math.cos(ang);
}

/** 2D truncated-normal disk sample projected onto measurement axis in [-1, +1]. */
function randNormalDiskProjected(rng: () => number): number {
  const x = randTruncNormal(rng);
  const y = randTruncNormal(rng);
  const r = Math.min(1, Math.hypot(x, y));
  const ang = Math.atan2(y, x);
  return r * Math.cos(ang);
}

/** Exact 3D Abbe lever arm for tilt around any axis perpendicular to `tiltNormal`. */
function abbeLeverArm(probePt: Vec3, pivotPt: Vec3, tiltNormal: Vec3, measureDir: Vec3): number {
  const r = vSub(probePt, pivotPt);
  const w = vCross(r, measureDir);
  const along = vDot(w, tiltNormal);
  const perp = vSub(w, vScale(tiltNormal, along));
  return vNorm(perp);
}

/** Gather active tolerances on a feature AND its paired cylinder/axis sibling (deduplicated). */
function getRelatedTolerances(
  feat: CadFeature,
  model: CadModel,
  tolerances: ToleranceSpec[],
  visitedTolIds: Set<string>,
): ToleranceSpec[] {
  const relatedIds = new Set<string>([feat.id]);
  if (feat.parentId) relatedIds.add(feat.parentId);
  for (const f of model.features) {
    if (f.parentId === feat.id) relatedIds.add(f.id);
  }
  const res: ToleranceSpec[] = [];
  for (const tol of tolerances) {
    if (!tol.active) continue;
    if (!relatedIds.has(tol.targetId)) continue;
    if (visitedTolIds.has(tol.id)) continue;
    visitedTolIds.add(tol.id);
    res.push(tol);
  }
  return res;
}

function resolveMeasurementVector(
  target: CadFeature,
  direction: ClosingDirection,
): { dir: Vec3; isRadial: boolean; label: string } {
  if (direction === 'x') return { dir: [1, 0, 0], isRadial: false, label: 'X-Richtung' };
  if (direction === 'y') return { dir: [0, 1, 0], isRadial: false, label: 'Y-Richtung' };
  if (direction === 'z') return { dir: [0, 0, 1], isRadial: false, label: 'Z-Richtung' };
  if (direction === 'axial') {
    return { dir: vUnit(target.axis), isRadial: false, label: 'Axial (Normalen-/Achsrichtung)' };
  }
  if (direction === 'radial' || (direction === 'auto' && (target.type === 'axis' || target.type === 'cylinder'))) {
    const [e1] = orthoBasis(target.axis);
    return { dir: e1, isRadial: true, label: 'Radial (⌀-Abweichung quer zur Achse)' };
  }
  return { dir: vUnit(target.axis), isRadial: false, label: 'Axial (Ebenennormale)' };
}

function computeFeatureProbePoint(target: CadFeature, refPt: Vec3, isRadial: boolean): Vec3 {
  if (target.type === 'axis' || target.type === 'cylinder' || target.type === 'cone') {
    const pMin = vAdd(target.origin, vScale(target.axis, target.axialMin));
    const pMax = vAdd(target.origin, vScale(target.axis, target.axialMax));
    // Choose the end farthest from the mating base (worst-case Abbe lever arm!)
    return vNorm(vSub(pMax, refPt)) >= vNorm(vSub(pMin, refPt)) ? pMax : pMin;
  }
  if (target.type === 'plane' && !isRadial) {
    const [e1] = orthoBasis(target.axis);
    const r = target.radius ?? 8;
    return vAdd(target.origin, vScale(e1, r * 0.72));
  }
  return [...target.origin];
}

function emptyInvalidReport(
  closing: AssemblyClosingSpec,
  refName: string,
  targetName: string,
  errorMessage: string,
): AssemblyChainReport {
  return {
    valid: false,
    errorMessage,
    refFeatureId: closing.refFeatureId,
    targetFeatureId: closing.targetFeatureId,
    refName,
    targetName,
    pathParts: [],
    usedMateIds: [],
    measureDir: [0, 0, 1],
    measureLabel: '—',
    isRadial: false,
    probeOrigin: [0, 0, 0],
    probeDir: [0, 0, 1],
    chainPoints: [],
    worstCaseMm: 0,
    rssMm: 0,
    meanMm: 0,
    stdMm: 0,
    p997Mm: 0,
    maxSampleMm: 0,
    cp: 0,
    ppmReject: 0,
    samplesCount: 0,
    functionalLimitMm: closing.functionalLimitMm,
    goldenRatio: 0,
    goldenOk: true,
    bins: [],
    contributors: [],
    warnings: [],
  };
}

/**
 * Run a full 3D Small-Displacement-Torsor (SDT) Multi-Part Assembly Tolerance Chain Simulation.
 * Propagates form/orientation/location tolerances, Abbe lever-arm rocking tilts across planar seats,
 * and diametral fit clearances across coaxial joints from Start Part → Mates → Closing Target.
 */
export function runAssemblyChainSimulation(
  model: CadModel,
  tolerances: ToleranceSpec[],
  mates: AssemblyMate[],
  closing: AssemblyClosingSpec,
  numSamples = 4000,
): AssemblyChainReport {
  const byId = new Map(model.features.map((f) => [f.id, f]));
  const refFeat = byId.get(closing.refFeatureId);
  const targetFeat = byId.get(closing.targetFeatureId);

  if (!refFeat || !targetFeat) {
    return emptyInvalidReport(
      closing,
      refFeat?.name ?? closing.refFeatureId,
      targetFeat?.name ?? closing.targetFeatureId,
      'Bitte Start- und Zielelement der Baugruppen-Toleranzkette auswählen.',
    );
  }

  if (refFeat.partName === targetFeat.partName) {
    return emptyInvalidReport(
      closing,
      refFeat.name,
      targetFeat.name,
      `Start (${refFeat.id}) und Ziel (${targetFeat.id}) liegen auf demselben Bauteil („${refFeat.partName}“). Bitte ein Zielelement auf einem anderen Bauteil wählen.`,
    );
  }

  // Build undirected part-connectivity graph from active mates
  const activeMates = mates.filter((m) => m.active);
  const edgeMates = new Map<string, AssemblyMate[]>();
  const adj = new Map<string, Set<string>>();
  const edgeKey = (a: string, b: string) => (a < b ? `${a}|||${b}` : `${b}|||${a}`);

  for (const m of activeMates) {
    const fA = byId.get(m.featAId);
    const fB = byId.get(m.featBId);
    if (!fA || !fB || fA.partName === fB.partName) continue;
    const ek = edgeKey(fA.partName, fB.partName);
    const arr = edgeMates.get(ek) ?? [];
    arr.push(m);
    edgeMates.set(ek, arr);
    if (!adj.has(fA.partName)) adj.set(fA.partName, new Set());
    if (!adj.has(fB.partName)) adj.set(fB.partName, new Set());
    adj.get(fA.partName)!.add(fB.partName);
    adj.get(fB.partName)!.add(fA.partName);
  }

  // Shortest kinematic path from refFeat.partName to targetFeat.partName via BFS
  const parentPart = new Map<string, string | null>([[refFeat.partName, null]]);
  const queue: string[] = [refFeat.partName];
  while (queue.length > 0 && !parentPart.has(targetFeat.partName)) {
    const cur = queue.shift()!;
    for (const nb of adj.get(cur) ?? []) {
      if (!parentPart.has(nb)) {
        parentPart.set(nb, cur);
        queue.push(nb);
      }
    }
  }

  if (!parentPart.has(targetFeat.partName)) {
    return emptyInvalidReport(
      closing,
      refFeat.name,
      targetFeat.name,
      `Kein durchgehender Fügekontakt-Pfad zwischen „${refFeat.partName}“ und „${targetFeat.partName}“. Bitte Fügekontakt hinzufügen oder „⚡ Auto“ ausführen.`,
    );
  }

  const pathParts: string[] = [];
  for (let p: string | null | undefined = targetFeat.partName; p; p = parentPart.get(p)) {
    pathParts.push(p);
  }
  pathParts.reverse();

  const { dir: measureDir, isRadial, label: measureLabel } = resolveMeasurementVector(
    targetFeat,
    closing.direction,
  );
  const probeOrigin = computeFeatureProbePoint(targetFeat, refFeat.origin, isRadial);
  const chainPoints: Vec3[] = [[...refFeat.origin]];

  type InternalContrib = {
    partName: string;
    kind: 'tolerance' | 'clearance' | 'tilt_abbe';
    dist: 'normal' | 'normal_disk' | 'disk' | 'uniform';
    label: string;
    symbol: string;
    wcMm: number;
    leverArmMm?: number;
    note: string;
  };

  const contribs: InternalContrib[] = [];
  const warnings: string[] = [];
  const usedMateIds: string[] = [];
  const visitedTolIds = new Set<string>();

  // 1. Start feature tolerances on Base Part
  const refTols = getRelatedTolerances(refFeat, model, tolerances, visitedTolIds);
  for (const tol of refTols) {
    const meta = TOL_META[tol.type];
    if (refFeat.type === 'plane') {
      const cAx = Math.abs(vDot(refFeat.axis, measureDir));
      const dC = Math.max(4, 2 * (refFeat.radius ?? 10));
      const lever = abbeLeverArm(probeOrigin, refFeat.origin, refFeat.axis, measureDir);
      const axPart = cAx * tol.valueMm;
      const tiltPart = lever > 0.5 ? (tol.valueMm / dC) * lever : 0;
      if (axPart > 1e-6) {
        contribs.push({
          partName: refFeat.partName,
          kind: 'tolerance',
          dist: 'normal',
          label: `${refFeat.id} (${meta.shortDe})`,
          symbol: meta.symbol,
          wcMm: axPart,
          note: `Start-Auflage auf ${refFeat.partName}`,
        });
      }
      if (tiltPart > 1e-6) {
        contribs.push({
          partName: refFeat.partName,
          kind: 'tilt_abbe',
          dist: 'normal',
          label: `${refFeat.id} Kippung (Abbe)`,
          symbol: '∠',
          wcMm: tiltPart,
          leverArmMm: lever,
          note: `${meta.shortDe} ${(tol.valueMm * 1000).toFixed(0)} µm / ⌀${dC.toFixed(1)} × L=${lever.toFixed(1)} mm`,
        });
      }
    } else {
      const cRad = Math.sqrt(Math.max(0, 1 - vDot(refFeat.axis, measureDir) ** 2));
      const val = cRad * tol.valueMm;
      if (val > 1e-6) {
        contribs.push({
          partName: refFeat.partName,
          kind: 'tolerance',
          dist: isRadial ? 'normal_disk' : 'normal',
          label: `${refFeat.id} (${meta.shortDe})`,
          symbol: meta.symbol,
          wcMm: val,
          note: `Start-Element auf ${refFeat.partName}`,
        });
      }
    }
  }

  // 2. Propagate each kinematic joint along pathParts[k] -> pathParts[k+1]
  for (let step = 0; step + 1 < pathParts.length; step++) {
    const pFrom = pathParts[step];
    const pTo = pathParts[step + 1];
    const jointMates = edgeMates.get(edgeKey(pFrom, pTo)) ?? [];
    const hasPlanarSeat = jointMates.some((m) => m.type === 'planar');

    // Compute representative 3D joint center for visualization polyline
    let jx = 0, jy = 0, jz = 0, jCnt = 0;
    for (const m of jointMates) {
      usedMateIds.push(m.id);
      const fA = byId.get(m.featAId);
      const fB = byId.get(m.featBId);
      if (fA && fB) {
        jx += 0.5 * (fA.origin[0] + fB.origin[0]);
        jy += 0.5 * (fA.origin[1] + fB.origin[1]);
        jz += 0.5 * (fA.origin[2] + fB.origin[2]);
        jCnt++;
      }
    }
    if (jCnt > 0) chainPoints.push([jx / jCnt, jy / jCnt, jz / jCnt]);

    for (const m of jointMates) {
      const fA = byId.get(m.featAId)!;
      const fB = byId.get(m.featBId)!;
      const pivot: Vec3 = [
        0.5 * (fA.origin[0] + fB.origin[0]),
        0.5 * (fA.origin[1] + fB.origin[1]),
        0.5 * (fA.origin[2] + fB.origin[2]),
      ];

      if (m.type === 'planar') {
        const n = vUnit(fA.axis);
        const cAx = Math.abs(vDot(n, measureDir));
        const dC = Math.max(4, 2 * Math.min(fA.radius ?? 10, fB.radius ?? 10));
        const lever = abbeLeverArm(probeOrigin, pivot, n, measureDir);

        // Optional axial contact gap / gasket tolerance
        if (m.clearanceMm > 1e-6 && cAx > 1e-3) {
          contribs.push({
            partName: `${pFrom} ↔ ${pTo}`,
            kind: 'clearance',
            dist: 'uniform',
            label: `Fügespalt ${fA.id}↔${fB.id}`,
            symbol: '◫',
            wcMm: cAx * m.clearanceMm,
            note: `Plananlage Spiel/Dichtung (${(m.clearanceMm * 1000).toFixed(0)} µm)`,
          });
        }

        // Active tolerances on both mating faces (axial transfer + Abbe tilt rocking!)
        let mateTolFound = false;
        for (const mf of [fA, fB]) {
          const mTols = getRelatedTolerances(mf, model, tolerances, visitedTolIds);
          for (const tol of mTols) {
            mateTolFound = true;
            const meta = TOL_META[tol.type];
            const axPart = cAx * tol.valueMm;
            const tiltPart = lever > 0.5 ? (tol.valueMm / dC) * lever : 0;
            if (axPart > 1e-6) {
              contribs.push({
                partName: mf.partName,
                kind: 'tolerance',
                dist: 'normal',
                label: `${mf.id} (${meta.shortDe})`,
                symbol: meta.symbol,
                wcMm: axPart,
                note: `Kontaktfläche ${mf.partName}`,
              });
            }
            if (tiltPart > 1e-6) {
              contribs.push({
                partName: mf.partName,
                kind: 'tilt_abbe',
                dist: 'normal',
                label: `${mf.id} Kippung (Abbe)`,
                symbol: '∠',
                wcMm: tiltPart,
                leverArmMm: lever,
                note: `${meta.shortDe} ${(tol.valueMm * 1000).toFixed(0)} µm / ⌀${dC.toFixed(1)} × L=${lever.toFixed(1)} mm`,
              });
            }
          }
        }
        if (!mateTolFound && m.clearanceMm <= 1e-6) {
          warnings.push(`Plananlage ${fA.id}↔${fB.id} hat noch keine Ebenheits-/Parallelitätstoleranz.`);
        }
      } else if (m.type === 'coaxial') {
        const ax = vUnit(fA.axis);
        const cRad = Math.sqrt(Math.max(0, 1 - vDot(ax, measureDir) ** 2));
        const lenA = fA.length ?? Math.max(4, fA.axialMax - fA.axialMin);
        const lenB = fB.length ?? Math.max(4, fB.axialMax - fB.axialMin);
        const lEngage = Math.max(3, Math.min(lenA, lenB));
        const lever = abbeLeverArm(probeOrigin, pivot, ax, measureDir);

        // 2a. Diametral fit clearance (radial float ±clearance/2 + rocking play if no planar seat!)
        if (m.clearanceMm > 1e-6) {
          if (cRad > 1e-3) {
            contribs.push({
              partName: `${pFrom} ↔ ${pTo}`,
              kind: 'clearance',
              dist: 'disk',
              label: `Passungsspiel ${fA.id}↔${fB.id}`,
              symbol: '◎',
              wcMm: cRad * m.clearanceMm,
              note: `Radiales Fügespiel ⌀${(m.clearanceMm * 1000).toFixed(0)} µm (2D-Scheibe)`,
            });
          }
          if (!hasPlanarSeat && lever > 0.5) {
            const rockMm = (m.clearanceMm / lEngage) * lever;
            contribs.push({
              partName: `${pFrom} ↔ ${pTo}`,
              kind: 'tilt_abbe',
              dist: 'disk',
              label: `Kippspiel ${fA.id}↔${fB.id}`,
              symbol: '∠',
              wcMm: rockMm,
              leverArmMm: lever,
              note: `Ungeführte Kippung (${(m.clearanceMm * 1000).toFixed(0)} µm / L_Füge=${lEngage.toFixed(1)} × L=${lever.toFixed(1)} mm)`,
            });
          }
        }

        // 2b. Active tolerances on mating bore/shaft axes
        for (const mf of [fA, fB]) {
          const mTols = getRelatedTolerances(mf, model, tolerances, visitedTolIds);
          for (const tol of mTols) {
            const meta = TOL_META[tol.type];
            const radVal = cRad * tol.valueMm;
            if (radVal > 1e-6) {
              contribs.push({
                partName: mf.partName,
                kind: 'tolerance',
                dist: isRadial ? 'normal_disk' : 'normal',
                label: `${mf.id} (${meta.shortDe})`,
                symbol: meta.symbol,
                wcMm: radVal,
                note: `Passungselement ${mf.partName}`,
              });
            }
            if (
              !hasPlanarSeat
              && lever > 0.5
              && (tol.type === 'perpendicularity' || tol.type === 'angularity')
            ) {
              const tiltVal = (tol.valueMm / lEngage) * lever;
              contribs.push({
                partName: mf.partName,
                kind: 'tilt_abbe',
                dist: 'normal',
                label: `${mf.id} Schiefstand (Abbe)`,
                symbol: '∠',
                wcMm: tiltVal,
                leverArmMm: lever,
                note: `${meta.shortDe} über Hebelarm L=${lever.toFixed(1)} mm`,
              });
            }
          }
        }
      } else {
        // Distance / axial stop mate
        const diff = vSub(fB.origin, fA.origin);
        const ax = vNorm(diff) > 1e-4 ? vUnit(diff) : vUnit(fA.axis);
        const cAx = Math.abs(vDot(ax, measureDir));
        if (m.clearanceMm > 1e-6 && cAx > 1e-3) {
          contribs.push({
            partName: `${pFrom} ↔ ${pTo}`,
            kind: 'clearance',
            dist: 'uniform',
            label: `Distanzspiel ${fA.id}↔${fB.id}`,
            symbol: '↔',
            wcMm: cAx * m.clearanceMm,
            note: `Axialspiel / Beilage (${(m.clearanceMm * 1000).toFixed(0)} µm)`,
          });
        }
        for (const mf of [fA, fB]) {
          const mTols = getRelatedTolerances(mf, model, tolerances, visitedTolIds);
          for (const tol of mTols) {
            const meta = TOL_META[tol.type];
            const val = cAx * tol.valueMm;
            if (val > 1e-6) {
              contribs.push({
                partName: mf.partName,
                kind: 'tolerance',
                dist: 'normal',
                label: `${mf.id} (${meta.shortDe})`,
                symbol: meta.symbol,
                wcMm: val,
                note: `Anschlagfläche ${mf.partName}`,
              });
            }
          }
        }
      }
    }
  }

  // 3. Target feature tolerances on End Part
  const targetTols = getRelatedTolerances(targetFeat, model, tolerances, visitedTolIds);
  for (const tol of targetTols) {
    const meta = TOL_META[tol.type];
    const proj =
      targetFeat.type === 'plane'
        ? Math.abs(vDot(targetFeat.axis, measureDir))
        : Math.sqrt(Math.max(0, 1 - vDot(targetFeat.axis, measureDir) ** 2));
    const val = (proj > 0.05 ? proj : 1) * tol.valueMm;
    if (val > 1e-6) {
      contribs.push({
        partName: targetFeat.partName,
        kind: 'tolerance',
        dist: isRadial ? 'normal_disk' : 'normal',
        label: `${targetFeat.id} (${meta.shortDe})`,
        symbol: meta.symbol,
        wcMm: val,
        note: `Schließmaß-Ziel (${targetFeat.partName})`,
      });
    }
  }

  chainPoints.push([...probeOrigin]);

  const worstCaseMm = contribs.reduce((acc, c) => acc + c.wcMm, 0);
  const rssMm = Math.sqrt(contribs.reduce((acc, c) => acc + c.wcMm * c.wcMm, 0));

  if (contribs.length === 0 || worstCaseMm <= 1e-9) {
    warnings.push(
      'Kette verbunden, aber alle Glieder haben aktuell 0 µm Beitrag — bitte Toleranzen zuweisen oder Passungsspiel eintragen.',
    );
  }

  // 4. Deterministic 4000-sample 3D SDT Monte-Carlo simulation
  const seed = 20261130 + contribs.length * 131 + pathParts.length * 37 + Math.round(worstCaseMm * 1e5);
  const rng = mulberry32(seed);
  const samples = new Float64Array(numSamples);
  const limitHalf = 0.5 * Math.max(1e-6, closing.functionalLimitMm);
  let sum = 0;
  let maxAbs = 0;
  let outOfSpecCount = 0;

  for (let s = 0; s < numSamples; s++) {
    let val = 0;
    for (const c of contribs) {
      const half = 0.5 * c.wcMm;
      if (c.dist === 'disk') {
        val += half * randDiskProjected(rng);
      } else if (c.dist === 'uniform') {
        val += half * (rng() * 2 - 1);
      } else if (c.dist === 'normal_disk') {
        val += half * randNormalDiskProjected(rng);
      } else {
        val += half * randTruncNormal(rng);
      }
    }
    samples[s] = val;
    sum += val;
    const absV = Math.abs(val);
    if (absV > maxAbs) maxAbs = absV;
    if (absV > limitHalf) outOfSpecCount++;
  }

  const meanMm = sum / numSamples;
  let varSum = 0;
  const absSorted = new Float64Array(numSamples);
  for (let s = 0; s < numSamples; s++) {
    const d = samples[s] - meanMm;
    varSum += d * d;
    absSorted[s] = Math.abs(samples[s]);
  }
  const stdMm = Math.sqrt(varSum / Math.max(1, numSamples - 1));
  absSorted.sort();
  const p997Mm = absSorted[Math.min(numSamples - 1, Math.floor(numSamples * 0.997))] * 2;
  const cp = stdMm > 1e-9 ? closing.functionalLimitMm / (6 * stdMm) : 9.99;
  const ppmReject = Math.round((outOfSpecCount / numSamples) * 1e6);

  // Build 21 symmetric histogram bins around [-wcHalf, +wcHalf]
  const wcHalf = Math.max(1e-4, 0.5 * worstCaseMm);
  const binCount = 21;
  const binWidth = (2 * wcHalf) / binCount;
  const bins: SdtHistogramBin[] = Array.from({ length: binCount }, (_, i) => ({
    x0: -wcHalf + i * binWidth,
    x1: -wcHalf + (i + 1) * binWidth,
    count: 0,
  }));
  for (let s = 0; s < numSamples; s++) {
    const idx = Math.floor((samples[s] + wcHalf) / binWidth);
    bins[Math.max(0, Math.min(binCount - 1, idx))].count++;
  }

  // Variance shares (RSS % sensitivity ranking, sorted descending!)
  const totalSq = contribs.reduce((acc, c) => acc + c.wcMm * c.wcMm, 0) || 1;
  const contributors: AssemblyChainContributor[] = contribs
    .map((c, i) => ({
      id: `ac_${i}`,
      partName: c.partName,
      kind: c.kind,
      label: c.label,
      symbol: c.symbol,
      wcMm: c.wcMm,
      rssSharePct: ((c.wcMm * c.wcMm) / totalSq) * 100,
      leverArmMm: c.leverArmMm,
      note: c.note,
    }))
    .sort((a, b) => b.rssSharePct - a.rssSharePct);

  const goldenRatio = closing.functionalLimitMm > 1e-9 ? worstCaseMm / closing.functionalLimitMm : 0;
  const goldenOk = worstCaseMm <= closing.functionalLimitMm + 1e-9;

  return {
    valid: true,
    refFeatureId: refFeat.id,
    targetFeatureId: targetFeat.id,
    refName: refFeat.name,
    targetName: targetFeat.name,
    pathParts,
    usedMateIds,
    measureDir,
    measureLabel,
    isRadial,
    probeOrigin,
    probeDir: measureDir,
    chainPoints,
    worstCaseMm,
    rssMm,
    meanMm,
    stdMm,
    p997Mm,
    maxSampleMm: maxAbs * 2,
    cp,
    ppmReject,
    samplesCount: numSamples,
    functionalLimitMm: closing.functionalLimitMm,
    goldenRatio,
    goldenOk,
    bins,
    contributors,
    warnings,
  };
}
