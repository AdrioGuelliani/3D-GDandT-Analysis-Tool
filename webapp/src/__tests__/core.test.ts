import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  buildDerivedAxes,
  classifyBrepFace,
  mergeSplitCylindersAndFilterFillets,
  subdivideFeatureMesh,
} from '../cad/featureClassifier';
import {
  createAufnahmestiftModel,
  createFlangeAssemblyModel,
  createSimpleCylinderModel,
} from '../cad/sampleModels';
import { loadStepBuffer, parseStepAsciiFallback } from '../cad/stepLoader';
import type { CadFeature, CadModel, FaceMeshData } from '../cad/types';
import { orthoBasis, vAdd, vDot, vNorm, vScale, vSub, vUnit } from '../cad/vec3';
import {
  computePartExplodeOffsets,
  detectAssemblyMates,
  getPartColorHierarchy,
  pickDefaultAssemblyClosing,
  runAssemblyChainSimulation,
} from '../gdt/assemblyChain';
import { computeCombinedEnvelope } from '../gdt/combinedEnvelope';
import { formatDatumRef, htmlEditableFcfFrame } from '../gdt/dinSymbols';
import {
  analyzeDrf,
  getDatumFormIssues,
  getToleranceCompatibility,
  pickBestDrfFor,
  validateTolerance,
} from '../gdt/dofValidator';
import {
  computeAllAssociatedDatums,
  computeAssociatedAxisDatum,
  computeAssociatedPlaneDatum,
  computeConeTaper,
  computeConeZoneShells,
  deformFaceMesh,
  evaluateDeformedAxisPoint,
  resolveToleranceZoneFrame,
} from '../gdt/kinematics';
import { runSdtSimulation } from '../gdt/sdtSolver';
import {
  detectSizeFeatureCandidate,
  findOppositeParallelPlanes,
  formatSizeLiveSummary,
  formatSizeSpecLabel,
  measureSizeTolerance,
  measureTwoPointSize,
  SIZE_OPERATOR_ORDER,
} from '../gdt/sizeTolerance';
import type {
  AssemblyMate,
  DatumAssociationMap,
  DatumMap,
  DeformState,
  SizeOperator,
  SizeToleranceSpec,
  ToleranceSpec,
} from '../gdt/types';
import {
  cloneProjectRecord,
  createProjectId,
  deserializeProjectFromJson,
  type SavedProject,
  serializeProjectToJson,
} from '../storage/projectStore';

const SAMPLE_DIR = resolve(__dirname, '../../../data/sample_models');

const DEFAULT_DEFORM: DeformState = {
  enabled: true,
  playing: false,
  phase: 0.25,
  speed: 0.4,
  strength: 1.0,
  ampScale: 80,
  wave: 1.0,
  tilt: 1.0,
  axisBend: 1.0,
  showZones: true,
  showCombinedZone: true,
  showAssocDatums: true,
  showCenterlines: true,
  showFcfLabels: true,
  showProbe: true,
};

describe('CAD STEP Import & B-Rep Classification', () => {
  it('loads real einfacher_zylinder.step via OpenCascade-WASM and classifies 2 planes + 1 cylinder + A001', async () => {
    const buf = new Uint8Array(readFileSync(resolve(SAMPLE_DIR, 'einfacher_zylinder.step')));
    const model = await loadStepBuffer(buf, 'einfacher_zylinder.step');

    expect(model.source).toBe('step-wasm');
    const planes = model.features.filter((f) => f.type === 'plane');
    const cyls = model.features.filter((f) => f.type === 'cylinder');
    const axes = model.features.filter((f) => f.type === 'axis' && f.derived);

    expect(planes.length).toBe(2);
    expect(cyls.length).toBe(1);
    expect(axes.length).toBe(1);
    expect(cyls[0].radius).toBeCloseTo(10, 1);
    expect(cyls[0].length).toBeCloseTo(40, 1);
  });

  it('loads real aufnahmestift.step via OpenCascade-WASM with multiple coaxial cylinders, planes, and cone', async () => {
    const buf = new Uint8Array(readFileSync(resolve(SAMPLE_DIR, 'aufnahmestift.step')));
    const model = await loadStepBuffer(buf, 'aufnahmestift.step');

    expect(model.source).toBe('step-wasm');
    const cyls = model.features.filter((f) => f.type === 'cylinder');
    const cones = model.features.filter((f) => f.type === 'cone');
    const planes = model.features.filter((f) => f.type === 'plane');
    const axes = model.features.filter((f) => f.type === 'axis' && f.derived);

    expect(cyls.length).toBeGreaterThanOrEqual(3);
    expect(cones.length).toBeGreaterThanOrEqual(1);
    expect(planes.length).toBeGreaterThanOrEqual(3);
    expect(axes.length).toBe(cyls.length + cones.length);
  });

  it('parses einfacher_zylinder.step and aufnahmestift.step via pure-TypeScript STEP ASCII fallback', () => {
    const text = readFileSync(resolve(SAMPLE_DIR, 'einfacher_zylinder.step'), 'utf-8');
    const model = parseStepAsciiFallback(text, 'einfacher_zylinder.step');

    expect(model.source).toBe('step-ascii');
    expect(model.features.filter((f) => f.type === 'plane').length).toBe(2);
    expect(model.features.filter((f) => f.type === 'cylinder').length).toBe(1);
    expect(model.features.filter((f) => f.type === 'axis').length).toBe(1);

    const stiftTxt = readFileSync(resolve(SAMPLE_DIR, 'aufnahmestift.step'), 'utf-8');
    const stift = parseStepAsciiFallback(stiftTxt, 'aufnahmestift.step');
    expect(stift.features.filter((f) => f.type === 'cylinder').length).toBe(3);
    expect(stift.features.filter((f) => f.type === 'cone').length).toBeGreaterThanOrEqual(1);
    expect(stift.features.filter((f) => f.type === 'plane').length).toBeGreaterThanOrEqual(4);
  });
});

describe('Context-Sensitive GD&T Compatibility & 6-DOF Validation', () => {
  it('enables only valid tolerance types on simple cylinder plane & derived axis', () => {
    const cyl = createSimpleCylinderModel();

    // Top plane F002
    expect(getToleranceCompatibility('flatness', 'F002', cyl).allowed).toBe(true);
    expect(getToleranceCompatibility('parallelism', 'F002', cyl).allowed).toBe(true);
    expect(getToleranceCompatibility('perpendicularity', 'F002', cyl).allowed).toBe(true);
    expect(getToleranceCompatibility('cylindricity', 'F002', cyl).allowed).toBe(false);
    expect(getToleranceCompatibility('coaxiality', 'F002', cyl).allowed).toBe(false);
    expect(getToleranceCompatibility('angularity', 'F002', cyl).allowed).toBe(false);

    // Derived centerline A001
    expect(getToleranceCompatibility('straightness', 'A001', cyl).allowed).toBe(true);
    expect(getToleranceCompatibility('perpendicularity', 'A001', cyl).allowed).toBe(true);
    expect(getToleranceCompatibility('flatness', 'A001', cyl).allowed).toBe(false);
    expect(getToleranceCompatibility('cylindricity', 'A001', cyl).allowed).toBe(false);
    expect(getToleranceCompatibility('coaxiality', 'A001', cyl).allowed).toBe(false);
  });

  it('dynamically enables coaxiality & angularity on Aufnahmestift and multi-part assembly', () => {
    const stift = createAufnahmestiftModel();
    expect(getToleranceCompatibility('coaxiality', 'A003', stift).allowed).toBe(true);
    expect(getToleranceCompatibility('angularity', 'F005', stift).allowed).toBe(true);

    const asm = createFlangeAssemblyModel();
    expect(asm.partNames.length).toBe(2);
    expect(getToleranceCompatibility('coaxiality', 'A005', asm).allowed).toBe(true);
  });

  it('computes exact 6-DOF locks and detects missing datum form tolerances', () => {
    const stift = createAufnahmestiftModel();
    const drf1 = analyzeDrf(stift, { A: 'F001', B: null, C: null });
    expect(drf1.rank).toBe(3);

    const drf2 = analyzeDrf(stift, { A: 'F001', B: 'A002', C: null });
    expect(drf2.rank).toBe(5);

    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F003', type: 'parallelism', valueMm: 0.02, datums: ['A'], active: true },
    ];
    const formIssues = getDatumFormIssues(stift, { A: 'F001', B: null, C: null }, tols);
    expect(formIssues.length).toBe(1);
    expect(formIssues[0].label).toBe('A');

    const badForm: ToleranceSpec = {
      id: 'T2',
      targetId: 'F001',
      type: 'flatness',
      valueMm: 0.01,
      datums: ['A'],
      active: true,
    };
    const errs = validateTolerance(badForm, stift, { A: 'F001', B: null, C: null }, [badForm]);
    expect(errs.some((e) => e.severity === 'error')).toBe(true);
  });
});

describe('Combined 3D Tolerance Envelope & SDT Solver', () => {
  it('stacks datum flatness onto plane parallelism and creates conical frustum flare on axis perpendicularity', () => {
    const model = createSimpleCylinderModel();
    const datums: DatumMap = { A: 'F003', B: null, C: null };
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F003', type: 'flatness', valueMm: 0.015, datums: [], active: true },
      { id: 'T2', targetId: 'F002', type: 'parallelism', valueMm: 0.03, datums: ['A'], active: true },
      { id: 'T3', targetId: 'A001', type: 'perpendicularity', valueMm: 0.025, datums: ['A'], active: true },
    ];

    const planeEnv = computeCombinedEnvelope(model, datums, tols, 'F002', null);
    expect(planeEnv).not.toBeNull();
    expect(planeEnv!.worstCaseMm).toBeCloseTo(0.045, 4);
    expect(planeEnv!.rssMm).toBeCloseTo(Math.hypot(0.03, 0.015), 4);

    const axisEnv = computeCombinedEnvelope(model, datums, tols, 'A001', null);
    expect(axisEnv).not.toBeNull();
    expect(axisEnv!.isAxisEnvelope).toBe(true);
    // Datum A is at Z=0 (bottom), so top of cylinder (Z=40) must flare wider than bottom!
    expect(axisEnv!.topHalfWidthMm).toBeGreaterThan(axisEnv!.baseHalfWidthMm);

    const sdt = runSdtSimulation(model, datums, tols, 'F002', null, 0.1, 4000);
    expect(sdt).not.toBeNull();
    expect(sdt!.p997Mm).toBeLessThanOrEqual(sdt!.worstCaseMm + 1e-6);
    expect(sdt!.bins.reduce((acc, b) => acc + b.count, 0)).toBe(4000);
  });
});

describe('Asymmetric Deformation Containment & DIN EN ISO 5459 Associated Datum Plane', () => {
  it('keeps deformed planes, cylinders, and axes strictly < 1.0 inside tolerance zones across all phases', () => {
    const model = createSimpleCylinderModel();
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F003', type: 'flatness', valueMm: 0.015, datums: [], active: true },
      { id: 'T2', targetId: 'F002', type: 'parallelism', valueMm: 0.03, datums: ['A'], active: true },
      { id: 'T3', targetId: 'F001', type: 'cylindricity', valueMm: 0.02, datums: [], active: true },
      { id: 'T4', targetId: 'A001', type: 'straightness', valueMm: 0.012, datums: [], active: true },
    ];

    const fTop = model.features.find((f) => f.id === 'F002')!;
    const fCyl = model.features.find((f) => f.id === 'F001')!;
    const fAxis = model.features.find((f) => f.id === 'A001')!;

    for (const phase of [0, 0.2, 0.5, 0.75]) {
      const st: DeformState = { ...DEFAULT_DEFORM, playing: true, phase };
      const resTop = deformFaceMesh(fTop, model, tols, st, 1.0);
      expect(resTop.utilizationRatio).toBeLessThan(1.0);
      expect(resTop.utilizationRatio).toBeGreaterThan(0.1);

      const resCyl = deformFaceMesh(fCyl, model, tols, st, 1.0);
      expect(resCyl.utilizationRatio).toBeLessThan(1.0);

      for (const s of [-20, -10, 0, 10, 20]) {
        const axRes = evaluateDeformedAxisPoint(fAxis, s, model, tols, st, 1.0);
        expect(axRes.radialOffsetMm).toBeLessThan(axRes.zoneRadiusMm);
      }
    }
  });

  it('produces genuinely asymmetric planar deformation and zero-penetration ISO 5459 tangent plate', () => {
    const model = createSimpleCylinderModel();
    const fBot = model.features.find((f) => f.id === 'F003')!;
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F003', type: 'flatness', valueMm: 0.02, datums: [], active: true },
    ];

    const def = deformFaceMesh(fBot, model, tols, DEFAULT_DEFORM, 80);
    // Check asymmetry: opposite edge points (u, 0) vs (-u, 0) should NOT have identical Z
    const pos = def.positions;
    const zPosX: number[] = [];
    const zNegX: number[] = [];
    for (let i = 0; i < pos.length; i += 3) {
      if (pos[i] > 8.5 && Math.abs(pos[i + 1]) < 1.5) zPosX.push(pos[i + 2]);
      if (pos[i] < -8.5 && Math.abs(pos[i + 1]) < 1.5) zNegX.push(pos[i + 2]);
    }
    expect(zPosX.length).toBeGreaterThan(0);
    expect(zNegX.length).toBeGreaterThan(0);
    const meanPos = zPosX.reduce((a, b) => a + b, 0) / zPosX.length;
    const meanNeg = zNegX.reduce((a, b) => a + b, 0) / zNegX.length;
    expect(Math.abs(meanPos - meanNeg)).toBeGreaterThan(0.05);

    // ISO 5459 Associated Datum Plane: exterior tangent plane with ZERO material penetration
    const assoc = computeAssociatedPlaneDatum('A', fBot, model, tols, DEFAULT_DEFORM, 80);
    expect(assoc).not.toBeNull();
    expect(assoc!.contactPoints.length).toBe(3);

    // Every single deformed vertex must lie on or behind the exterior tangent plate (dot <= +1e-4)
    for (let i = 0; i < pos.length; i += 3) {
      const p: [number, number, number] = [pos[i], pos[i + 1], pos[i + 2]];
      const signedOut = vDot(vSub(p, assoc!.origin), assoc!.normal);
      expect(signedOut).toBeLessThanOrEqual(1e-3);
    }
  });

  it('computes exact zero-penetration and zero-floating-contact ISO 5459 plate on concave L-shaped face', () => {
    // Concave L-shaped planar mesh at Z=0 where area centroid lies close to the re-entrant corner
    const verts2D: Array<[number, number]> = [
      [0, 0], [80, 0], [80, 18], [20, 18], [20, 90], [0, 90],
      [40, 9], [10, 50], [10, 10],
    ];
    const tris = [
      0, 1, 6, 1, 2, 6, 2, 3, 6, 3, 8, 6, 0, 6, 8,
      0, 8, 5, 8, 3, 7, 3, 4, 7, 4, 5, 7, 8, 7, 5,
    ];
    const positions = new Float32Array(verts2D.flatMap(([x, y]) => [x, y, 0]));
    const normals = new Float32Array(verts2D.flatMap(() => [0, 0, 1]));
    const indices = new Uint32Array(tris);

    const feat = classifyBrepFace('F001', 'L-Bracket', { positions, normals, indices });
    expect(feat.type).toBe('plane');
    const model: CadModel = {
      id: 'l_test',
      name: 'L-Bracket',
      source: 'builtin',
      partNames: ['L-Bracket'],
      features: [feat],
      bbox: feat.bbox,
      center: [40, 45, 0],
      diag: 120,
    };
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F001', type: 'flatness', valueMm: 0.025, datums: [], active: true },
    ];
    const def = deformFaceMesh(feat, model, tols, DEFAULT_DEFORM, 80);
    const assoc = computeAssociatedPlaneDatum('A', feat, model, tols, DEFAULT_DEFORM, 80);
    expect(assoc).not.toBeNull();
    expect(assoc!.contactPoints.length).toBe(3);

    // Zero penetration on all vertices
    for (let i = 0; i < def.positions.length; i += 3) {
      const p: [number, number, number] = [def.positions[i], def.positions[i + 1], def.positions[i + 2]];
      const signed = vDot(vSub(p, assoc!.origin), assoc!.normal);
      expect(signed).toBeLessThanOrEqual(1e-3);
    }
    // Zero floating contact points: all 3 tripod peaks must touch the Prüfplatte
    for (const cp of assoc!.contactPoints) {
      const gap = Math.abs(vDot(vSub(cp, assoc!.origin), assoc!.normal));
      expect(gap).toBeLessThan(1e-3);
    }
  });
});

function buildCylArcMesh(
  radius: number,
  z0: number,
  z1: number,
  angStart: number,
  angEnd: number,
  segs = 18,
  isInternal = false,
): FaceMeshData {
  const pos: number[] = [];
  const nrm: number[] = [];
  const idx: number[] = [];
  const sign = isInternal ? -1 : 1;
  for (let i = 0; i <= segs; i++) {
    const a = angStart + (i / segs) * (angEnd - angStart);
    const ca = Math.cos(a);
    const sa = Math.sin(a);
    pos.push(radius * ca, radius * sa, z0);
    nrm.push(sign * ca, sign * sa, 0);
    pos.push(radius * ca, radius * sa, z1);
    nrm.push(sign * ca, sign * sa, 0);
  }
  for (let i = 0; i < segs; i++) {
    const b = i * 2;
    idx.push(b, b + 2, b + 1, b + 1, b + 2, b + 3);
  }
  return {
    positions: new Float32Array(pos),
    normals: new Float32Array(nrm),
    indices: new Uint32Array(idx),
  };
}

describe('Real-World STEP Regression Tests (Fillets, Split Cylinders, 3D TTRS 6-DOF, ISO 1101)', () => {
  it('demotes 90° edge fillets to non-selectable freeform and merges split 180° half-cylinders into one 360° bore', () => {
    // 90° corner fillet (R=3.1mm, L=120mm) must NOT become a functional cylinder
    const filletMesh = buildCylArcMesh(3.1, 0, 120, 0, Math.PI / 2, 12, false);
    const standalone = classifyBrepFace('F001', 'Block', filletMesh);
    expect(standalone.type).toBe('freeform');
    expect(standalone.selectable).toBe(false);

    // Two 180° split half-cylinders of the same bore must merge into ONE cylinder + ONE centerline
    const half1 = classifyBrepFace('TMP1', 'Block', buildCylArcMesh(8, 0, 30, 0, Math.PI, 16, true), { allowSubArcs: true });
    const half2 = classifyBrepFace('TMP2', 'Block', buildCylArcMesh(8, 0, 30, Math.PI, Math.PI * 2, 16, true), { allowSubArcs: true });
    // Separate stepped bore at Z=[40..60] must stay distinct
    const stepped = classifyBrepFace('TMP3', 'Block', buildCylArcMesh(8, 40, 60, 0, Math.PI * 2, 24, true), { allowSubArcs: true });
    const filletSub = classifyBrepFace('TMP4', 'Block', filletMesh, { allowSubArcs: true });

    const unified = mergeSplitCylindersAndFilterFillets([half1, half2, stepped, filletSub]);
    const cyls = unified.filter((f) => f.type === 'cylinder');
    const freeforms = unified.filter((f) => f.type === 'freeform');
    expect(cyls.length).toBe(2);
    expect(freeforms.length).toBe(1);

    const axes = buildDerivedAxes(unified);
    expect(axes.length).toBe(2);
  });

  it('locks all 6 DOFs for Plane + Primary Bore + Offset Parallel Bore, while keeping coaxial bore redundant', () => {
    const mkFeat = (partial: Partial<CadFeature> & Pick<CadFeature, 'id' | 'type' | 'origin' | 'axis'>): CadFeature => ({
      name: partial.id,
      partName: 'Part',
      derived: partial.type === 'axis',
      parentId: null,
      selectable: true,
      radius: 8,
      length: 30,
      halfAngleDeg: null,
      isInternal: true,
      area: 500,
      bbox: [0, 0, 0, 100, 100, 30],
      axialMin: -15,
      axialMax: 15,
      mesh: null,
      ...partial,
    });

    const planeA = mkFeat({ id: 'F001', type: 'plane', origin: [0, 0, 0], axis: [0, 0, 1] });
    // Include realistic 0.08° OCCT mesh-fit tilt noise on boreB
    const boreB = mkFeat({ id: 'A001', type: 'axis', origin: [0, 0, 15], axis: [0.0014, 0, 0.999999] });
    const boreOffsetC = mkFeat({ id: 'A002', type: 'axis', origin: [50, 0, 15], axis: [0, 0, 1] });
    const boreCoaxNoise = mkFeat({ id: 'A003', type: 'axis', origin: [0.02, -0.01, 45], axis: [0, 0, 1] });
    const boreTarget = mkFeat({ id: 'A004', type: 'axis', origin: [25, 35, 15], axis: [0, 0, 1] });

    const model: CadModel = {
      id: 'plate_holes',
      name: 'PlateWithHoles',
      source: 'builtin',
      partNames: ['Part'],
      features: [planeA, boreB, boreOffsetC, boreCoaxNoise, boreTarget],
      bbox: [-20, -20, 0, 80, 60, 60],
      center: [30, 20, 30],
      diag: 140,
    };

    // Plane A + single perpendicular Bore B (even with 0.08° tessellation wobble) => 5/6 DOF (Rz free!)
    const drfAB = analyzeDrf(model, { A: 'F001', B: 'A001', C: null });
    expect(drfAB.rank).toBe(5);
    expect(drfAB.freeDofs).toContain('Rz');
    expect(drfAB.warnings.length).toBe(0);

    // Plane A + Bore B + Offset Parallel Bore C => full 6/6 DOF with zero warnings!
    const drfFull = analyzeDrf(model, { A: 'F001', B: 'A001', C: 'A002' });
    expect(drfFull.rank).toBe(6);
    expect(drfFull.lockedDofs.sort()).toEqual(['Rx', 'Ry', 'Rz', 'Tx', 'Ty', 'Tz']);
    expect(drfFull.warnings.length).toBe(0);

    // pickBestDrfFor('position') picks full 3-datum DRF A|B|C
    expect(pickBestDrfFor('position', 'A004', { A: 'F001', B: 'A001', C: 'A002' }, model)).toEqual(['A', 'B', 'C']);

    // Plane A + Bore B + Coaxial Bore (with 0.02mm noise) => 5/6 DOF (Rz still free) + redundancy warning!
    const drfCoax = analyzeDrf(model, { A: 'F001', B: 'A001', C: 'A003' });
    expect(drfCoax.rank).toBe(5);
    expect(drfCoax.freeDofs).toContain('Rz');
    expect(drfCoax.warnings.length).toBeGreaterThan(0);
  });

  it('validates multi-datum coaxiality (A|B) and detects geometric parallelism/perpendicularity mismatches', () => {
    const stift = createAufnahmestiftModel();
    const datums: DatumMap = { A: 'F001', B: 'A002', C: null };

    // Multi-datum coaxiality: A003 coaxial to B (A002) with primary perpendicular plane A (F001) => VALID!
    const coaxAB: ToleranceSpec = {
      id: 'T1',
      targetId: 'A003',
      type: 'coaxiality',
      valueMm: 0.025,
      datums: ['A', 'B'],
      active: true,
    };
    const coaxIssues = validateTolerance(coaxAB, stift, datums, [coaxAB]);
    expect(coaxIssues.filter((i) => i.severity === 'error').length).toBe(0);

    // Parallelism of Z-plane F003 relative to Z-axis B (A002) is 90°, NOT parallel => ERROR!
    const badPar: ToleranceSpec = {
      id: 'T2',
      targetId: 'F003',
      type: 'parallelism',
      valueMm: 0.02,
      datums: ['B'],
      active: true,
    };
    expect(validateTolerance(badPar, stift, datums, [badPar]).some((i) => i.severity === 'error')).toBe(true);

    // Perpendicularity of Z-plane F003 relative to parallel Z-plane A (F001) => ERROR!
    const badPerp: ToleranceSpec = {
      id: 'T3',
      targetId: 'F003',
      type: 'perpendicularity',
      valueMm: 0.02,
      datums: ['A'],
      active: true,
    };
    expect(validateTolerance(badPerp, stift, datums, [badPerp]).some((i) => i.severity === 'error')).toBe(true);
  });

  it('rejects corrupt/invalid STEP data with a clear German error message', async () => {
    const garbage = new TextEncoder().encode('NOT A VALID STEP FILE');
    await expect(loadStepBuffer(garbage, 'kaputt.step')).rejects.toThrow(/kaputt\.step/);
  });
});

describe('Assembly Explosion, Automatic Mate Detection & Multi-Part Tolerance Chains', () => {
  it('computes clean opposite explosion vectors along assembly axis for multi-part assemblies', () => {
    const asm = createFlangeAssemblyModel();
    const zero = computePartExplodeOffsets(asm, 0);
    expect(zero.get(asm.partNames[0])).toEqual([0, 0, 0]);
    expect(zero.get(asm.partNames[1])).toEqual([0, 0, 0]);

    const full = computePartExplodeOffsets(asm, 1);
    const offFlange = full.get(asm.partNames[0])!;
    const offBushing = full.get(asm.partNames[1])!;
    // Base flange sits below assembly center -> moves -Z; bushing sits above -> moves +Z
    expect(offFlange[2]).toBeLessThan(-5);
    expect(offBushing[2]).toBeGreaterThan(5);
  });

  it('auto-detects planar seat & coaxial fit on Flange+Bushing and propagates Abbe tilt + clearance in 3D SDT chain', () => {
    const asm = createFlangeAssemblyModel();
    const mates = detectAssemblyMates(asm);
    expect(mates.some((m) => m.type === 'planar' && ((m.featAId === 'F003' && m.featBId === 'F005') || (m.featAId === 'F005' && m.featBId === 'F003')))).toBe(true);
    expect(mates.some((m) => m.type === 'coaxial')).toBe(true);

    const defClosing = pickDefaultAssemblyClosing(asm, mates, 0.12);
    expect(defClosing).not.toBeNull();

    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F001', type: 'flatness', valueMm: 0.015, datums: [], active: true },
      { id: 'T2', targetId: 'F003', type: 'parallelism', valueMm: 0.02, datums: ['A'], active: true },
      { id: 'T3', targetId: 'A005', type: 'coaxiality', valueMm: 0.03, datums: ['B'], active: true },
    ];

    const rep = runAssemblyChainSimulation(
      asm,
      tols,
      mates,
      { refFeatureId: 'F001', targetFeatureId: 'A005', direction: 'radial', functionalLimitMm: 0.12 },
      4000,
    );
    expect(rep.valid).toBe(true);
    expect(rep.pathParts.length).toBe(2);
    expect(rep.contributors.some((c) => c.kind === 'tilt_abbe')).toBe(true);
    expect(rep.contributors.some((c) => c.kind === 'clearance')).toBe(true);
    expect(rep.worstCaseMm).toBeGreaterThan(rep.rssMm);
    expect(rep.p997Mm).toBeLessThanOrEqual(rep.worstCaseMm + 1e-6);
    expect(rep.bins.reduce((acc, b) => acc + b.count, 0)).toBe(4000);
    expect(rep.cp).toBeGreaterThan(0);

    // Increasing coaxial fit clearance must strictly increase Worst-Case and Monte-Carlo spread
    const looseMates = mates.map((m) => (m.type === 'coaxial' ? { ...m, clearanceMm: 0.08 } : m));
    const repLoose = runAssemblyChainSimulation(
      asm,
      tols,
      looseMates,
      { refFeatureId: 'F001', targetFeatureId: 'A005', direction: 'radial', functionalLimitMm: 0.12 },
      4000,
    );
    expect(repLoose.worstCaseMm).toBeGreaterThan(rep.worstCaseMm + 0.04);
    expect(repLoose.p997Mm).toBeGreaterThan(rep.p997Mm);

    // Removing planar seat leaves unguided coaxial rocking play (Kippspiel)
    const coaxOnly = mates.filter((m) => m.type === 'coaxial');
    const repNoSeat = runAssemblyChainSimulation(
      asm,
      tols,
      coaxOnly,
      { refFeatureId: 'F001', targetFeatureId: 'A005', direction: 'radial', functionalLimitMm: 0.12 },
      4000,
    );
    expect(repNoSeat.valid).toBe(true);
    expect(repNoSeat.contributors.some((c) => c.label.includes('Kippspiel'))).toBe(true);

    // Disconnected assembly returns valid: false with clear German message
    const repBroken = runAssemblyChainSimulation(
      asm,
      tols,
      [],
      { refFeatureId: 'F001', targetFeatureId: 'A005', direction: 'radial', functionalLimitMm: 0.12 },
    );
    expect(repBroken.valid).toBe(false);
    expect(repBroken.errorMessage).toMatch(/Fügekontakt-Pfad/);
  });

  it('solves 3-part multi-hop tolerance chains via BFS across planar and coaxial joints', () => {
    const mk = (partial: Partial<CadFeature> & Pick<CadFeature, 'id' | 'partName' | 'type' | 'origin' | 'axis'>): CadFeature => ({
      name: partial.id,
      derived: partial.type === 'axis',
      parentId: null,
      selectable: true,
      radius: 10,
      length: 20,
      halfAngleDeg: null,
      isInternal: false,
      area: 400,
      bbox: [0, 0, 0, 20, 20, 20],
      axialMin: -10,
      axialMax: 10,
      mesh: null,
      ...partial,
    });
    const model: CadModel = {
      id: 'three_part',
      name: 'ThreePartAsm',
      source: 'builtin',
      partNames: ['Base', 'Bracket', 'Pin'],
      features: [
        mk({ id: 'F1', partName: 'Base', type: 'plane', origin: [0, 0, 0], axis: [0, 0, 1] }),
        mk({ id: 'F2', partName: 'Base', type: 'plane', origin: [0, 0, 10], axis: [0, 0, 1] }),
        mk({ id: 'F3', partName: 'Bracket', type: 'plane', origin: [0, 0, 10], axis: [0, 0, -1] }),
        mk({ id: 'A1', partName: 'Bracket', type: 'axis', origin: [0, 0, 20], axis: [0, 0, 1], isInternal: true }),
        mk({ id: 'A2', partName: 'Pin', type: 'axis', origin: [0, 0, 20], axis: [0, 0, 1], isInternal: false }),
        mk({ id: 'A3', partName: 'Pin', type: 'axis', origin: [0, 0, 45], axis: [0, 0, 1], axialMin: -5, axialMax: 15 }),
      ],
      bbox: [-10, -10, 0, 10, 10, 60],
      center: [0, 0, 30],
      diag: 70,
    };
    const mates: AssemblyMate[] = [
      { id: 'M1', type: 'planar', featAId: 'F2', featBId: 'F3', clearanceMm: 0.01, active: true },
      { id: 'M2', type: 'coaxial', featAId: 'A1', featBId: 'A2', clearanceMm: 0.03, active: true },
    ];
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F2', type: 'flatness', valueMm: 0.015, datums: [], active: true },
      { id: 'T2', targetId: 'A3', type: 'coaxiality', valueMm: 0.02, datums: ['A'], active: true },
    ];
    const rep = runAssemblyChainSimulation(
      model,
      tols,
      mates,
      { refFeatureId: 'F1', targetFeatureId: 'A3', direction: 'radial', functionalLimitMm: 0.15 },
      2000,
    );
    expect(rep.valid).toBe(true);
    expect(rep.pathParts).toEqual(['Base', 'Bracket', 'Pin']);
    expect(rep.usedMateIds).toEqual(['M1', 'M2']);
    expect(rep.worstCaseMm).toBeGreaterThan(0.05);
  });
});

describe('STEP Mesh Subdivision, Sphere Deformation, Color Hierarchy & Project Persistence', () => {
  it('subdivides coarse 4-vertex STEP planes and 2-ring STEP cylinders for smooth 3D deformation', async () => {
    // 1. Coarse 4-vertex flat rectangle (2 triangles, as OpenCascade emits for flat CAD planes)
    const rectMesh: FaceMeshData = {
      positions: new Float32Array([0, 0, 10, 100, 0, 10, 100, 60, 10, 0, 60, 10]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
      indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
    const planeFeat = classifyBrepFace('F001', 'Plate', rectMesh);
    expect(planeFeat.type).toBe('plane');
    expect(planeFeat.mesh!.positions.length / 3).toBe(4);
    subdivideFeatureMesh(planeFeat);
    const nVerts = planeFeat.mesh!.positions.length / 3;
    expect(nVerts).toBeGreaterThanOrEqual(35);
    // Every subdivided vertex stays strictly coplanar at Z = 10
    for (let i = 0; i < nVerts; i++) {
      expect(planeFeat.mesh!.positions[i * 3 + 2]).toBeCloseTo(10, 4);
    }

    // 2. Real STEP cylinder loaded via OpenCascade-WASM gets intermediate axial vertices along Z in (5, 35)
    const buf = new Uint8Array(readFileSync(resolve(SAMPLE_DIR, 'einfacher_zylinder.step')));
    const stepModel = await loadStepBuffer(buf, 'einfacher_zylinder.step');
    const cyl = stepModel.features.find((f) => f.type === 'cylinder')!;
    const pos = cyl.mesh!.positions;
    let midAxialVerts = 0;
    for (let i = 0; i < pos.length; i += 3) {
      const z = pos[i + 2];
      if (z > 4 && z < 36) midAxialVerts++;
    }
    expect(midAxialVerts).toBeGreaterThan(20);

    // Deform both plane and cylinder with tolerances -> strictly bounded and visibly deformed
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: cyl.id, type: 'cylindricity', valueMm: 0.02, datums: [], active: true },
    ];
    const defCyl = deformFaceMesh(cyl, stepModel, tols, DEFAULT_DEFORM, 80);
    expect(defCyl.utilizationRatio).toBeGreaterThan(0.1);
    expect(defCyl.utilizationRatio).toBeLessThan(1.0);
  });

  it('deforms spherical B-Rep faces smoothly inside their tolerance zone', () => {
    const pos: number[] = [];
    const nrm: number[] = [];
    const idx: number[] = [];
    const R = 10;
    const rings = 8;
    const segs = 12;
    for (let r = 0; r <= rings; r++) {
      const phi = (r / rings) * Math.PI;
      for (let s = 0; s < segs; s++) {
        const th = (s / segs) * Math.PI * 2;
        const nx = Math.sin(phi) * Math.cos(th);
        const ny = Math.sin(phi) * Math.sin(th);
        const nz = Math.cos(phi);
        pos.push(nx * R, ny * R, nz * R);
        nrm.push(nx, ny, nz);
      }
    }
    for (let r = 0; r < rings; r++) {
      for (let s = 0; s < segs; s++) {
        const sn = (s + 1) % segs;
        const a = r * segs + s;
        const b = (r + 1) * segs + s;
        const c = (r + 1) * segs + sn;
        const d = r * segs + sn;
        idx.push(a, b, c, a, c, d);
      }
    }
    const sphFeat: CadFeature = {
      id: 'F001',
      name: 'Kugel',
      partName: 'Part',
      type: 'sphere',
      derived: false,
      parentId: null,
      selectable: true,
      origin: [0, 0, 0],
      axis: [0, 0, 1],
      radius: R,
      length: null,
      halfAngleDeg: null,
      isInternal: false,
      area: 4 * Math.PI * R * R,
      bbox: [-R, -R, -R, R, R, R],
      axialMin: -R,
      axialMax: R,
      mesh: { positions: new Float32Array(pos), normals: new Float32Array(nrm), indices: new Uint32Array(idx) },
    };
    const model: CadModel = {
      id: 'sph',
      name: 'Sphere',
      source: 'builtin',
      partNames: ['Part'],
      features: [sphFeat],
      bbox: [-R, -R, -R, R, R, R],
      center: [0, 0, 0],
      diag: R * 3.5,
    };
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F001', type: 'position', valueMm: 0.03, datums: ['A'], active: true },
    ];
    const def = deformFaceMesh(sphFeat, model, tols, DEFAULT_DEFORM, 80);
    expect(def.utilizationRatio).toBeGreaterThan(0.1);
    expect(def.utilizationRatio).toBeLessThan(1.0);
  });

  it('derives distinct graduated primary-color shades per assembly part (body / derived / zone)', () => {
    const p0 = getPartColorHierarchy(0, false);
    const p1 = getPartColorHierarchy(1, false);
    expect(p0.primary).not.toBe(p1.primary);
    expect(p0.body).not.toBe(p0.derived);
    expect(p0.body).not.toBe(p0.zone);
    // Primary part colors must never collide with emerald datum green (#10b981)
    expect(p0.primary).not.toBe(0x10b981);
    expect(p1.primary).not.toBe(0x10b981);
    const pGreenOverride = getPartColorHierarchy(2, false, 0x00ff00);
    expect(pGreenOverride.primary).not.toBe(0x00ff00);
  });

  it('round-trips complete projects with binary meshes via .gdt3d.json and clones cleanly', () => {
    const asm = createFlangeAssemblyModel();
    const mates = detectAssemblyMates(asm);
    const proj: SavedProject = {
      id: createProjectId(),
      name: 'Mein Flansch-Projekt',
      sourceFileName: 'flansch.step',
      createdAt: 1700000000000,
      updatedAt: 1700000005000,
      model: asm,
      datums: { A: 'F001', B: 'A002', C: null },
      tolerances: [
        { id: 'T1', targetId: 'F001', type: 'flatness', valueMm: 0.015, datums: [], active: true },
        { id: 'T2', targetId: 'A005', type: 'coaxiality', valueMm: 0.03, datums: ['B'], active: true },
      ],
      assemblyMates: mates,
      assemblyClosing: { refFeatureId: 'F001', targetFeatureId: 'A005', direction: 'radial', functionalLimitMm: 0.1 },
      assemblyView: { partModes: {}, colorByPart: true, explodeFactor: 0.4, showMates: true },
      functionalLimitMm: 0.1,
      deform: { ampScale: 120, contactPointScale: 0.8 },
    };

    const json = serializeProjectToJson(proj);
    const restored = deserializeProjectFromJson(json);
    expect(restored.name).toBe('Mein Flansch-Projekt');
    expect(restored.datums).toEqual(proj.datums);
    expect(restored.tolerances.length).toBe(2);
    expect(restored.assemblyMates.length).toBe(mates.length);
    expect(restored.model.features.length).toBe(asm.features.length);
    // Verify binary Float32Array mesh round-trip is exact
    const origPos = asm.features[0].mesh!.positions;
    const restPos = restored.model.features[0].mesh!.positions;
    expect(restPos.length).toBe(origPos.length);
    for (let i = 0; i < Math.min(30, origPos.length); i++) {
      expect(restPos[i]).toBeCloseTo(origPos[i], 6);
    }

    const copy = cloneProjectRecord(restored, 'Mein Flansch-Projekt (Kopie)');
    expect(copy.id).not.toBe(restored.id);
    expect(copy.name).toBe('Mein Flansch-Projekt (Kopie)');
    expect(() => deserializeProjectFromJson('{"broken":true}')).toThrow(/Unbekanntes Dateiformat/);
  });
});

describe('Coupled ISO 1101 / ISO 5459 Kinematics & 5 Reference Scenarios', () => {
  const VIS = 85;
  const FREE_STATE: DeformState = {
    ...DEFAULT_DEFORM,
    ampScale: VIS,
    generalDevMm: 0.12,
  };

  it('Scenario 1: Untoleranced features deform freely with Allgemeinabweichung and tighten immediately when Flatness is applied', () => {
    const model = createSimpleCylinderModel();
    const fBot = model.features.find((f) => f.id === 'F003')!;
    const fTop = model.features.find((f) => f.id === 'F002')!;
    const fCyl = model.features.find((f) => f.id === 'F001')!;

    // 0 tolerances -> ALL selectable faces deform visibly (isFreeDeform=true, util=0)
    const botFree = deformFaceMesh(fBot, model, [], FREE_STATE, VIS);
    const topFree = deformFaceMesh(fTop, model, [], FREE_STATE, VIS);
    const cylFree = deformFaceMesh(fCyl, model, [], FREE_STATE, VIS);
    expect(botFree.isFreeDeform).toBe(true);
    expect(botFree.utilizationRatio).toBe(0);
    expect(botFree.maxFormSpanMm).toBeGreaterThan(0.03);
    expect(topFree.maxFormSpanMm).toBeGreaterThan(0.03);
    expect(cylFree.maxRadialDispMm).toBeGreaterThan(0.01);

    // Setting generalDevMm = 0 makes untoleranced faces strictly rigid
    const botRigid = deformFaceMesh(fBot, model, [], { ...FREE_STATE, generalDevMm: 0 }, VIS);
    expect(botRigid.maxNormalDispMm).toBe(0);

    // Assigning ⏥ 0.015 ONLY to F003 immediately calms F003's form while F002 remains wild
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F003', type: 'flatness', valueMm: 0.015, datums: [], active: true },
    ];
    const botTol = deformFaceMesh(fBot, model, tols, FREE_STATE, VIS);
    const topStillFree = deformFaceMesh(fTop, model, tols, FREE_STATE, VIS);
    expect(botTol.isFreeDeform).toBe(false);
    expect(botTol.maxFormSpanMm).toBeLessThanOrEqual(0.015 + 1e-6);
    expect(botTol.maxFormSpanMm).toBeLessThan(botFree.maxFormSpanMm * 0.45);
    expect(topStillFree.isFreeDeform).toBe(true);
    expect(topStillFree.maxFormSpanMm).toBeGreaterThan(0.03);
  });

  it('Scenario 2: Parallelism zone ⫽ 0.020 A tilts 1:1 with moving Prüfplatte A and strictly contains deformed F002', () => {
    const model = createSimpleCylinderModel();
    const fTop = model.features.find((f) => f.id === 'F002')!;
    const datums: DatumMap = { A: 'F003', B: null, C: null };

    // First: Datum A WITHOUT flatness -> Prüfplatte A tilts dramatically!
    const tolsNoFlatA: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F002', type: 'parallelism', valueMm: 0.02, datums: ['A'], active: true },
    ];
    const assocWild = computeAllAssociatedDatums(model, datums, tolsNoFlatA, FREE_STATE, VIS);
    const apWild = assocWild.planesByLabel.A!;
    expect(apWild).toBeDefined();
    expect(apWild.tiltDeg).toBeGreaterThan(0.02);

    const zfPar = resolveToleranceZoneFrame('parallelism', ['A'], fTop, model, assocWild);
    expect(zfPar.coupledToDatum).toBe(true);
    // Parallelism zone normal MUST match the live tilted Prüfplatte A normal to 1e-6!
    expect(Math.abs(vDot(zfPar.axis, apWild.normal))).toBeCloseTo(1.0, 6);
    // Confirm the zone ACTUALLY tilted away from frozen nominal Z=[0,0,1]
    expect(Math.abs(vDot(zfPar.axis, fTop.axis))).toBeLessThan(0.999);

    // Deformed F002 MUST stay 100% strictly inside the tilted parallel zone ±0.010 * VIS!
    const defTop = deformFaceMesh(fTop, model, tolsNoFlatA, FREE_STATE, VIS, assocWild, datums);
    const halfZoneVis = 0.5 * 0.02 * VIS;
    let maxDistFromZoneMid = 0;
    for (let i = 0; i < defTop.positions.length; i += 3) {
      const pt: [number, number, number] = [
        defTop.positions[i],
        defTop.positions[i + 1],
        defTop.positions[i + 2],
      ];
      const d = Math.abs(vDot(vSub(pt, zfPar.origin), zfPar.axis));
      if (d > maxDistFromZoneMid) maxDistFromZoneMid = d;
    }
    expect(maxDistFromZoneMid).toBeLessThan(halfZoneVis);
    expect(defTop.utilizationRatio).toBeGreaterThan(0.95);
    expect(defTop.utilizationRatio).toBeLessThan(1.0);

    // Second: Add ⏥ 0.010 on Datum A -> Prüfplatte A stabilizes dramatically, and ⫽ A stays parallel to stabilized A!
    const tolsWithFlatA: ToleranceSpec[] = [
      { id: 'T0', targetId: 'F003', type: 'flatness', valueMm: 0.01, datums: [], active: true },
      ...tolsNoFlatA,
    ];
    const assocCalm = computeAllAssociatedDatums(model, datums, tolsWithFlatA, FREE_STATE, VIS);
    const apCalm = assocCalm.planesByLabel.A!;
    expect(apCalm.maxGapMm).toBeLessThan(apWild.maxGapMm * 0.45);
    expect(apCalm.tiltDeg).toBeLessThan(apWild.tiltDeg * 0.45);
    const zfCalm = resolveToleranceZoneFrame('parallelism', ['A'], fTop, model, assocCalm);
    expect(Math.abs(vDot(zfCalm.axis, apCalm.normal))).toBeCloseTo(1.0, 6);
  });

  it('Scenario 3: Perpendicularity zone ⊥ ⌀0.025 A tilts strictly perpendicular to moving Prüfplatte A and contains centerline A001', () => {
    const model = createSimpleCylinderModel();
    const fAxis = model.features.find((f) => f.id === 'A001')!;
    const datums: DatumMap = { A: 'F003', B: null, C: null };
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'A001', type: 'perpendicularity', valueMm: 0.025, datums: ['A'], active: true },
    ];

    const assoc = computeAllAssociatedDatums(model, datums, tols, FREE_STATE, VIS);
    const apA = assoc.planesByLabel.A!;
    const zfPerp = resolveToleranceZoneFrame('perpendicularity', ['A'], fAxis, model, assoc);
    expect(zfPerp.coupledToDatum).toBe(true);
    // Axis zone direction MUST align 1:1 with Prüfplatte A normal (i.e. strictly perpendicular to plane A!)
    expect(Math.abs(vDot(zfPerp.axis, apA.normal))).toBeCloseTo(1.0, 6);

    const zRadVis = 0.5 * 0.025 * VIS;
    for (let k = 0; k <= 16; k++) {
      const s = fAxis.axialMin + (k / 16) * (fAxis.axialMax - fAxis.axialMin);
      const pt = evaluateDeformedAxisPoint(fAxis, s, model, tols, FREE_STATE, VIS, assoc, datums).point;
      const rel = vSub(pt, zfPerp.origin);
      const along = vDot(rel, zfPerp.axis);
      const perp = vSub(rel, vScale(zfPerp.axis, along));
      expect(vNorm(perp)).toBeLessThan(zRadVis);
    }
  });

  it('Scenario 4: Coaxiality zone ◎ ⌀0.030 B uses independent primary axis B, while ◎ ⌀0.030 A|B constrains B ⊥ A', () => {
    const model = createFlangeAssemblyModel();
    const aB = model.features.find((f) => f.id === 'A002')!;
    const aTarget = model.features.find((f) => f.id === 'A005')!;
    const datums: DatumMap = { A: 'F001', B: 'A002', C: null };
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'A005', type: 'coaxiality', valueMm: 0.03, datums: ['B'], active: true },
    ];

    const assoc = computeAllAssociatedDatums(model, datums, tols, FREE_STATE, VIS);
    const apA = assoc.planesByLabel.A!;
    const aaBGlobal = assoc.axesByLabel.B!;
    const aaBPrimary = assoc.bySequence?.['B']?.axesByLabel.B!;
    expect(aaBGlobal).toBeDefined();
    expect(aaBPrimary).toBeDefined();
    // In global hierarchy [A|B], secondary axis B is strictly perpendicular to primary plane A
    expect(Math.abs(vDot(aaBGlobal.axis, apA.normal))).toBeCloseTo(1.0, 6);
    // Verify aaBPrimary.origin is the s=0 anchor so aaBPrimary.origin + aaBPrimary.axis*midS lands right at deformed B's midpoint
    const midSB = 0.5 * (aB.axialMin + aB.axialMax);
    const midPtB = vAdd(aaBPrimary.origin, vScale(aaBPrimary.axis, midSB));
    expect(Math.abs(midPtB[2] - (aB.origin[2] + midSB))).toBeLessThan(2.0);

    // 1) ◎ ⌀0.030 | B builds its OWN DRF [B] where B is PRIMARY (independent of Datum A!)
    const zfCoaxB = resolveToleranceZoneFrame('coaxiality', ['B'], aTarget, model, assoc);
    expect(zfCoaxB.coupledToDatum).toBe(true);
    expect(Math.abs(vDot(zfCoaxB.axis, aaBPrimary.axis))).toBeCloseTo(1.0, 6);
    const relB = vSub(zfCoaxB.origin, aaBPrimary.origin);
    const perpToB = vSub(relB, vScale(aaBPrimary.axis, vDot(relB, aaBPrimary.axis)));
    expect(vNorm(perpToB)).toBeLessThan(1e-5);

    // Deformed target axis A005 stays strictly within ⌀0.030 around primary axis B
    const zRadVis = 0.5 * 0.03 * VIS;
    for (let k = 0; k <= 12; k++) {
      const s = aTarget.axialMin + (k / 12) * (aTarget.axialMax - aTarget.axialMin);
      const pt = evaluateDeformedAxisPoint(aTarget, s, model, tols, FREE_STATE, VIS, assoc, datums).point;
      const rel = vSub(pt, zfCoaxB.origin);
      const perp = vSub(rel, vScale(zfCoaxB.axis, vDot(rel, zfCoaxB.axis)));
      expect(vNorm(perp)).toBeLessThan(zRadVis);
    }

    // 2) ◎ ⌀0.030 | A | B constrains B as SECONDARY strictly perpendicular to primary plane A!
    const zfCoaxAB = resolveToleranceZoneFrame('coaxiality', ['A', 'B'], aTarget, model, assoc);
    expect(zfCoaxAB.coupledToDatum).toBe(true);
    expect(Math.abs(vDot(zfCoaxAB.axis, aaBGlobal.axis))).toBeCloseTo(1.0, 6);
    expect(Math.abs(vDot(zfCoaxAB.axis, apA.normal))).toBeCloseTo(1.0, 6);
  });

  it('Scenario 5: Hierarchical ISO 5459 3-2-1 DRF (A|B|C) produces 3/2/1 orthogonal contacts and drives moving Position zone ⌖ ⌀0.050 A|B|C', () => {
    // Construct a clean rectangular block (80x60x20 mm) with 3 orthogonal datum planes + an off-center hole at (20, 12)
    const makeQuadPlane = (
      id: string,
      origin: [number, number, number],
      normal: [number, number, number],
      e1: [number, number, number],
      e2: [number, number, number],
      hx: number,
      hy: number,
    ): CadFeature => {
      const corners = [
        vAdd(origin, vAdd(vScale(e1, -hx), vScale(e2, -hy))),
        vAdd(origin, vAdd(vScale(e1, hx), vScale(e2, -hy))),
        vAdd(origin, vAdd(vScale(e1, hx), vScale(e2, hy))),
        vAdd(origin, vAdd(vScale(e1, -hx), vScale(e2, hy))),
      ];
      const xs = corners.map((c) => c[0]);
      const ys = corners.map((c) => c[1]);
      const zs = corners.map((c) => c[2]);
      const f: CadFeature = {
        id,
        name: id,
        partName: 'Platte',
        type: 'plane',
        derived: false,
        selectable: true,
        origin,
        axis: normal,
        radius: Math.hypot(hx, hy),
        axialMin: 0,
        axialMax: 0,
        area: 4 * hx * hy,
        isInternal: false,
        bbox: [Math.min(...xs), Math.min(...ys), Math.min(...zs), Math.max(...xs), Math.max(...ys), Math.max(...zs)],
        mesh: {
          positions: new Float32Array([...corners[0], ...corners[1], ...corners[2], ...corners[3]]),
          normals: new Float32Array([...normal, ...normal, ...normal, ...normal]),
          indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        },
      };
      subdivideFeatureMesh(f);
      return f;
    };

    const pA = makeQuadPlane('F001', [0, 0, 0], [0, 0, -1], [1, 0, 0], [0, 1, 0], 40, 30);
    const pB = makeQuadPlane('F002', [0, -30, 10], [0, -1, 0], [1, 0, 0], [0, 0, 1], 40, 10);
    const pC = makeQuadPlane('F003', [-40, 0, 10], [-1, 0, 0], [0, 1, 0], [0, 0, 1], 30, 10);
    const holeAxis: CadFeature = {
      id: 'A001',
      name: 'Bohrungsachse',
      partName: 'Platte',
      type: 'axis',
      derived: true,
      selectable: true,
      origin: [20, 12, 0],
      axis: [0, 0, 1],
      radius: 4,
      axialMin: 0,
      axialMax: 20,
      area: 0,
      isInternal: true,
    };

    const model: CadModel = {
      name: 'Platte 3-2-1',
      source: 'builtin',
      partNames: ['Platte'],
      features: [pA, pB, pC, holeAxis],
      bboxMin: [-40, -30, 0],
      bboxMax: [40, 30, 20],
      center: [0, 0, 10],
      diag: 102,
    };
    const datums: DatumMap = { A: 'F001', B: 'F002', C: 'F003' };
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'A001', type: 'position', valueMm: 0.05, datums: ['A', 'B', 'C'], active: true },
    ];

    const assoc = computeAllAssociatedDatums(model, datums, tols, FREE_STATE, VIS);
    const apA = assoc.planesByLabel.A!;
    const apB = assoc.planesByLabel.B!;
    const apC = assoc.planesByLabel.C!;

    // Exact ISO 5459 3-2-1 contact point hierarchy & mutual orthogonality!
    expect(apA.contactPoints.length).toBe(3);
    expect(apB.contactPoints.length).toBe(2);
    expect(apC.contactPoints.length).toBe(1);
    expect(Math.abs(vDot(apA.normal, apB.normal))).toBeLessThan(1e-6);
    expect(Math.abs(vDot(apA.normal, apC.normal))).toBeLessThan(1e-6);
    expect(Math.abs(vDot(apB.normal, apC.normal))).toBeLessThan(1e-6);

    // Position zone ⌖ ⌀0.050 A|B|C must preserve exact nominal TED distances from moving planes A, B, C!
    const zfPos = resolveToleranceZoneFrame('position', ['A', 'B', 'C'], holeAxis, model, assoc);
    expect(zfPos.coupledToDatum).toBe(true);
    expect(zfPos.usedDatums).toEqual(['A', 'B', 'C']);
    expect(Math.abs(vDot(zfPos.axis, apA.normal))).toBeCloseTo(1.0, 6);

    // Check TED distances from moving associated planes A (Z=10), B (Y=42 from Y=-30), C (X=60 from X=-40):
    const distFromA = Math.abs(vDot(vSub(zfPos.origin, apA.origin), apA.normal));
    const distFromB = Math.abs(vDot(vSub(zfPos.origin, apB.origin), apB.normal));
    const distFromC = Math.abs(vDot(vSub(zfPos.origin, apC.origin), apC.normal));
    expect(distFromA).toBeCloseTo(10, 4);
    expect(distFromB).toBeCloseTo(42, 4);
    expect(distFromC).toBeCloseTo(60, 4);

    // Deformed hole axis stays strictly inside the moving ⌀0.050 cylinder!
    const zRadVis = 0.5 * 0.05 * VIS;
    for (let k = 0; k <= 12; k++) {
      const s = (k / 12) * 20;
      const pt = evaluateDeformedAxisPoint(holeAxis, s, model, tols, FREE_STATE, VIS, assoc, datums).point;
      const rel = vSub(pt, zfPos.origin);
      const perp = vSub(rel, vScale(zfPos.axis, vDot(rel, zfPos.axis)));
      expect(vNorm(perp)).toBeLessThan(zRadVis);
    }
  });
});

describe('ISO 5459 Datum Association Criteria ([CE], [GE], [GM])', () => {
  const ASSOC_STATE: DeformState = {
    ...DEFAULT_DEFORM,
    phase: 0.22,
    strength: 0.95,
    ampScale: 85,
    wave: 0.95,
    tilt: 0.8,
    axisBend: 0.85,
    generalDevMm: 0.06,
  };

  it('Primary plane [CE], [GE], and [GM] obey exact ISO 5459 material constraints, optimality, and ampScale invariance', () => {
    const model = createSimpleCylinderModel();
    const fBot = model.features.find((f) => f.id === 'F003')!;
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F003', type: 'flatness', valueMm: 0.025, datums: [], active: true },
    ];
    const VIS = 85;
    const def = deformFaceMesh(fBot, model, tols, ASSOC_STATE, VIS);
    const pos = def.positions;

    const apCE = computeAssociatedPlaneDatum('A', fBot, model, tols, ASSOC_STATE, VIS, null, undefined, undefined, 'CE')!;
    const apGE = computeAssociatedPlaneDatum('A', fBot, model, tols, ASSOC_STATE, VIS, null, undefined, undefined, 'GE')!;
    const apGM = computeAssociatedPlaneDatum('A', fBot, model, tols, ASSOC_STATE, VIS, null, undefined, undefined, 'GM')!;

    expect(apCE.association).toBe('CE');
    expect(apGE.association).toBe('GE');
    expect(apGM.association).toBe('GM');

    // Contact points: CE has 3 exterior peaks, GE has 1-3 active KKT peaks, GM has 0 contacts
    expect(apCE.contactPoints.length).toBe(3);
    expect(apGE.contactPoints.length).toBeGreaterThanOrEqual(1);
    expect(apGE.contactPoints.length).toBeLessThanOrEqual(3);
    expect(apGM.contactPoints.length).toBe(0);

    // Zero material penetration for both CE and GE; GM must strictly cut through the surface (both gap > 0 and pen > 0)!
    expect(apCE.maxPenetrationMm).toBeLessThan(1e-4);
    expect(apGE.maxPenetrationMm).toBeLessThan(1e-4);
    expect(apGM.maxGapMm).toBeGreaterThan(0.001);
    expect(apGM.maxPenetrationMm).toBeGreaterThan(0.001);

    // Every deformed vertex lies behind CE and GE planes
    let gmAbove = 0;
    let gmBelow = 0;
    for (let i = 0; i < pos.length; i += 3) {
      const p: [number, number, number] = [pos[i], pos[i + 1], pos[i + 2]];
      expect(vDot(vSub(p, apCE.origin), apCE.normal)).toBeLessThanOrEqual(1e-3);
      expect(vDot(vSub(p, apGE.origin), apGE.normal)).toBeLessThanOrEqual(1e-3);
      const sdGm = vDot(vSub(p, apGM.origin), apGM.normal);
      if (sdGm > 1e-4) gmAbove++;
      if (sdGm < -1e-4) gmBelow++;
    }
    expect(gmAbove).toBeGreaterThan(5);
    expect(gmBelow).toBeGreaterThan(5);

    // Every GE active contact point sits strictly on the GE plane (zero floating contacts)
    for (const cp of apGE.contactPoints) {
      expect(Math.abs(vDot(vSub(cp, apGE.origin), apGE.normal))).toBeLessThan(1e-3);
    }

    // Verify Gaussian optimality hierarchy: MSE(GM) < MSE(GE) <= MSE(CE)
    const mseFor = (ap: typeof apCE): number => {
      let s = 0;
      const nv = pos.length / 3;
      for (let i = 0; i < pos.length; i += 3) {
        const p: [number, number, number] = [pos[i], pos[i + 1], pos[i + 2]];
        const d = vDot(vSub(p, ap.origin), ap.normal);
        s += d * d;
      }
      return s / nv;
    };
    const mseGM = mseFor(apGM);
    const mseGE = mseFor(apGE);
    const mseCE = mseFor(apCE);
    expect(mseGM).toBeLessThan(mseGE);
    expect(mseGE).toBeLessThanOrEqual(mseCE + 1e-6);

    // Physical scale invariance: tiltDeg and maxGapMm remain invariant between visScale=50 and visScale=200
    const dm: DatumMap = { A: 'F003', B: null, C: null };
    for (const mode of ['CE', 'GE', 'GM'] as const) {
      const a50 = computeAssociatedPlaneDatum('A', fBot, model, tols, ASSOC_STATE, 50, null, dm, undefined, mode)!;
      const a200 = computeAssociatedPlaneDatum('A', fBot, model, tols, ASSOC_STATE, 200, null, dm, undefined, mode)!;
      expect(a50.tiltDeg).toBeCloseTo(a200.tiltDeg, 3);
      expect(a50.maxGapMm).toBeCloseTo(a200.maxGapMm, 4);
      expect(a50.maxPenetrationMm).toBeCloseTo(a200.maxPenetrationMm, 4);
    }
  });

  it('Switching Datum A between [CE], [GE], and [GM] updates coupled ⫽ parallelism zone live', () => {
    const model = createSimpleCylinderModel();
    const fTop = model.features.find((f) => f.id === 'F002')!;
    const datums: DatumMap = { A: 'F003', B: null, C: null };
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F002', type: 'parallelism', valueMm: 0.03, datums: ['A'], active: true },
    ];

    const assocCE = computeAllAssociatedDatums(model, datums, tols, ASSOC_STATE, 85, { A: 'CE' });
    const assocGE = computeAllAssociatedDatums(model, datums, tols, ASSOC_STATE, 85, { A: 'GE' });
    const assocGM = computeAllAssociatedDatums(model, datums, tols, ASSOC_STATE, 85, { A: 'GM' });

    const zfCE = resolveToleranceZoneFrame('parallelism', ['A'], fTop, model, assocCE);
    const zfGE = resolveToleranceZoneFrame('parallelism', ['A'], fTop, model, assocGE);
    const zfGM = resolveToleranceZoneFrame('parallelism', ['A'], fTop, model, assocGM);

    // Zone axis must strictly lock onto each criterion's live associated datum plane normal
    expect(Math.abs(vDot(zfCE.axis, assocCE.planesByLabel.A!.normal))).toBeCloseTo(1.0, 6);
    expect(Math.abs(vDot(zfGE.axis, assocGE.planesByLabel.A!.normal))).toBeCloseTo(1.0, 6);
    expect(Math.abs(vDot(zfGM.axis, assocGM.planesByLabel.A!.normal))).toBeCloseTo(1.0, 6);

    // GM plane origin shifts inward into the deformed material compared to exterior CE plane!
    const ceShiftZ = assocCE.planesByLabel.A!.origin[2];
    const gmShiftZ = assocGM.planesByLabel.A!.origin[2];
    // For bottom plane F003 (normal -Z), exterior CE lies at more negative Z than mean GM
    expect(ceShiftZ).toBeLessThan(gmShiftZ - 0.1);
  });

  it('Mixed hierarchical 3-2-1 DRF (A[GM] | B[GE] | C[GM]) preserves strict mutual orthogonality', () => {
    const makeQuadPlane = (
      id: string,
      origin: [number, number, number],
      normal: [number, number, number],
      e1: [number, number, number],
      e2: [number, number, number],
      hx: number,
      hy: number,
    ): CadFeature => {
      const segs = 12;
      const pos: number[] = [];
      const nrm: number[] = [];
      const idx: number[] = [];
      for (let iy = 0; iy <= segs; iy++) {
        const ty = -1 + (2 * iy) / segs;
        for (let ix = 0; ix <= segs; ix++) {
          const tx = -1 + (2 * ix) / segs;
          const p = vAdd(origin, vAdd(vScale(e1, tx * hx), vScale(e2, ty * hy)));
          pos.push(p[0], p[1], p[2]);
          nrm.push(normal[0], normal[1], normal[2]);
        }
      }
      const stride = segs + 1;
      for (let iy = 0; iy < segs; iy++) {
        for (let ix = 0; ix < segs; ix++) {
          const a = iy * stride + ix;
          const b = a + 1;
          const c = a + stride;
          const d = c + 1;
          idx.push(a, b, d, a, d, c);
        }
      }
      return {
        id,
        name: id,
        partName: 'Block',
        type: 'plane',
        selectable: true,
        derived: false,
        origin,
        axis: normal,
        radius: Math.hypot(hx, hy),
        axialMin: 0,
        axialMax: 0,
        area: 4 * hx * hy,
        isInternal: false,
        bbox: [origin[0] - hx, origin[1] - hy, origin[2], origin[0] + hx, origin[1] + hy, origin[2]],
        mesh: {
          positions: new Float32Array(pos),
          normals: new Float32Array(nrm),
          indices: new Uint32Array(idx),
        },
      };
    };

    const pA = makeQuadPlane('F001', [0, 0, 0], [0, 0, -1], [1, 0, 0], [0, -1, 0], 40, 30);
    const pB = makeQuadPlane('F002', [0, -30, 10], [0, -1, 0], [1, 0, 0], [0, 0, 1], 40, 10);
    const pC = makeQuadPlane('F003', [-40, 0, 10], [-1, 0, 0], [0, 1, 0], [0, 0, 1], 30, 10);
    const model: CadModel = {
      id: 'mixed_drf',
      name: 'Mixed DRF Block',
      source: 'builtin',
      partNames: ['Block'],
      features: [pA, pB, pC],
      bbox: [-40, -30, 0, 40, 30, 20],
      center: [0, 0, 10],
      diag: 102,
    };
    const datums: DatumMap = { A: 'F001', B: 'F002', C: 'F003' };
    const assocs: DatumAssociationMap = { A: 'GM', B: 'GE', C: 'GM' };
    const ctx = computeAllAssociatedDatums(model, datums, [], ASSOC_STATE, 80, assocs);

    const apA = ctx.planesByLabel.A!;
    const apB = ctx.planesByLabel.B!;
    const apC = ctx.planesByLabel.C!;

    expect(apA.contactPoints.length).toBe(0);
    expect(apB.contactPoints.length).toBeGreaterThanOrEqual(1);
    expect(apB.contactPoints.length).toBeLessThanOrEqual(2);
    expect(apB.maxPenetrationMm).toBeLessThan(1e-4);
    expect(apC.contactPoints.length).toBe(0);

    // Strict mutual orthogonality across A -> B -> C regardless of association criteria
    expect(Math.abs(vDot(apA.normal, apB.normal))).toBeLessThan(1e-6);
    expect(Math.abs(vDot(apA.normal, apC.normal))).toBeLessThan(1e-6);
    expect(Math.abs(vDot(apB.normal, apC.normal))).toBeLessThan(1e-6);
  });

  it('Cylinder/axis datum distinguishes [CE] Hüll-/Pferchzylinder, [GE] Gauß außen, and [GM] KMG-Gauß-Zylinder', () => {
    // External shaft cylinder on simple cylinder model
    const cylModel = createSimpleCylinderModel();
    const aShaft = cylModel.features.find((f) => f.id === 'A001')!;
    const aaShaftCE = computeAssociatedAxisDatum('A', aShaft, cylModel, [], ASSOC_STATE, 85, null, undefined, undefined, 'CE')!;
    const aaShaftGE = computeAssociatedAxisDatum('A', aShaft, cylModel, [], ASSOC_STATE, 85, null, undefined, undefined, 'GE')!;
    const aaShaftGM = computeAssociatedAxisDatum('A', aShaft, cylModel, [], ASSOC_STATE, 85, null, undefined, undefined, 'GM')!;

    expect(aaShaftCE.association).toBe('CE');
    expect(aaShaftGE.association).toBe('GE');
    expect(aaShaftGM.association).toBe('GM');
    // For an external shaft, GM mean radius must be strictly smaller than exterior circumscribed CE/GE radii
    expect(aaShaftGM.radius).toBeLessThan(aaShaftCE.radius);
    expect(aaShaftGM.radius).toBeLessThan(aaShaftGE.radius);
    // CE (Minimum Circumscribed Cylinder) must have radius <= GE's exterior radius (within numerical tolerance)
    expect(aaShaftCE.radius).toBeLessThanOrEqual(aaShaftGE.radius + 1e-3);

    // Internal bore cylinder on flange assembly model
    const flange = createFlangeAssemblyModel();
    const aBore = flange.features.find((f) => f.id === 'A002')!;
    const aaBoreCE = computeAssociatedAxisDatum('B', aBore, flange, [], ASSOC_STATE, 85, null, undefined, undefined, 'CE')!;
    const aaBoreGM = computeAssociatedAxisDatum('B', aBore, flange, [], ASSOC_STATE, 85, null, undefined, undefined, 'GM')!;
    // For an internal bore, GM mean radius must be strictly larger than inscribed Pferchzylinder radius CE
    expect(aaBoreGM.radius).toBeGreaterThan(aaBoreCE.radius);
  });

  it('Formats DIN EN ISO 5459 FCF modifiers (A, A[GE], A[GM]) and round-trips datumAssociations in projectStore', () => {
    const assocs: DatumAssociationMap = { A: 'GM', B: 'GE', C: 'CE' };
    expect(formatDatumRef('A', assocs)).toBe('A[GM]');
    expect(formatDatumRef('B', assocs)).toBe('B[GE]');
    expect(formatDatumRef('C', assocs)).toBe('C');

    const model = createSimpleCylinderModel();
    const tol: ToleranceSpec = {
      id: 'T1',
      targetId: 'F002',
      type: 'parallelism',
      valueMm: 0.03,
      datums: ['A', 'B', 'C'],
      active: true,
    };
    const fcfHtml = htmlEditableFcfFrame(tol, model, assocs);
    expect(fcfHtml).toContain('>A[GM]</button>');
    expect(fcfHtml).toContain('>B[GE]</button>');
    expect(fcfHtml).toContain('fcf-datum-gm');
    expect(fcfHtml).toContain('>C</button>');

    // Round-trip persistence + clone + legacy backwards compatibility
    const proj: SavedProject = {
      id: createProjectId(),
      name: 'ISO 5459 Test',
      sourceFileName: 'test.step',
      createdAt: 1000,
      updatedAt: 2000,
      model,
      datums: { A: 'F003', B: null, C: null },
      datumAssociations: assocs,
      tolerances: [tol],
      assemblyMates: [],
      assemblyClosing: null,
      assemblyView: { partModes: {}, colorByPart: true, explodeFactor: 0, showMates: true },
      functionalLimitMm: 0.1,
      deform: {},
    };
    const cloned = cloneProjectRecord(proj, 'ISO 5459 Copy');
    expect(cloned.datumAssociations).toEqual(assocs);

    const restored = deserializeProjectFromJson(serializeProjectToJson(proj));
    expect(restored.datumAssociations).toEqual(assocs);

    // Legacy JSON without datumAssociations defaults safely to CE/CE/CE
    const legacyObj = JSON.parse(serializeProjectToJson(proj));
    delete legacyObj.project.datumAssociations;
    const restoredLegacy = deserializeProjectFromJson(JSON.stringify(legacyObj));
    expect(restoredLegacy.datumAssociations).toEqual({ A: 'CE', B: 'CE', C: 'CE' });
  });
});

describe('Cone Centerlines, Split-Cone Merging, Cone Datums & Transparency Persistence', () => {
  const buildConeArcMesh = (
    cx: number,
    cy: number,
    r0: number,
    z0: number,
    r1: number,
    z1: number,
    angStart: number,
    angEnd: number,
    internal = false,
  ): FaceMeshData => {
    const segs = 24;
    const rings = 6;
    const pos: number[] = [];
    const nrm: number[] = [];
    const idx: number[] = [];
    const dz = z1 - z0;
    const dr = r1 - r0;
    const hyp = Math.hypot(dz, dr);
    const nRad = dz / hyp;
    const nZ = -dr / hyp;
    const sign = internal ? -1 : 1;

    for (let j = 0; j <= rings; j++) {
      const f = j / rings;
      const r = r0 + f * (r1 - r0);
      const z = z0 + f * (z1 - z0);
      for (let i = 0; i <= segs; i++) {
        const th = angStart + (i / segs) * (angEnd - angStart);
        const ct = Math.cos(th);
        const st = Math.sin(th);
        pos.push(cx + r * ct, cy + r * st, z);
        nrm.push(sign * nRad * ct, sign * nRad * st, sign * nZ);
      }
    }
    const stride = segs + 1;
    for (let j = 0; j < rings; j++) {
      for (let i = 0; i < segs; i++) {
        const a = j * stride + i;
        const b = a + 1;
        const c = a + stride;
        const d = c + 1;
        idx.push(a, b, d, a, d, c);
      }
    }
    return {
      positions: new Float32Array(pos),
      normals: new Float32Array(nrm),
      indices: new Uint32Array(idx),
    };
  };

  it('Generates derived centerline A005 for cone F005 on Aufnahmestift while preserving cylinder axis IDs A001..A004', () => {
    const stift = createAufnahmestiftModel();
    const cone = stift.features.find((f) => f.id === 'F005')!;
    expect(cone.type).toBe('cone');

    const coneAxis = stift.features.find((f) => f.derived && f.type === 'axis' && f.parentId === 'F005');
    expect(coneAxis).toBeDefined();
    expect(coneAxis!.id).toBe('A005');
    expect(coneAxis!.halfAngleDeg).toBeCloseTo(45, 1);

    // Existing cylinder axes remain untouched
    expect(stift.features.find((f) => f.id === 'A002')?.parentId).toBe('F004');
    expect(stift.features.find((f) => f.id === 'A003')?.parentId).toBe('F006');
  });

  it('Recovers exact geometric cone axis center on 180° split half-cones and merges them into one cone with one centerline', () => {
    // Two 180° split half-cones centered at (12, -7) with R0=16 (Z=0) tapering to R1=8 (Z=24)
    const half1 = classifyBrepFace('F001', 'Kegelteil', buildConeArcMesh(12, -7, 16, 0, 8, 24, 0, Math.PI, false));
    const half2 = classifyBrepFace('F002', 'Kegelteil', buildConeArcMesh(12, -7, 16, 0, 8, 24, Math.PI, Math.PI * 2, false));

    expect(half1.type).toBe('cone');
    expect(half2.type).toBe('cone');
    // Meridian-plane solver recovers exact center (12, -7) even on a 180° half-cone (zero centroid bias!)
    expect(half1.origin[0]).toBeCloseTo(12, 2);
    expect(half1.origin[1]).toBeCloseTo(-7, 2);
    expect(half2.origin[0]).toBeCloseTo(12, 2);
    expect(half2.origin[1]).toBeCloseTo(-7, 2);

    const unified = mergeSplitCylindersAndFilterFillets([half1, half2]);
    const cones = unified.filter((f) => f.type === 'cone');
    expect(cones.length).toBe(1);
    const axes = buildDerivedAxes(unified);
    expect(axes.length).toBe(1);
    expect(axes[0].id).toBe('A001');
    expect(axes[0].parentId).toBe(cones[0].id);
    expect(axes[0].origin[0]).toBeCloseTo(12, 2);
    expect(axes[0].origin[1]).toBeCloseTo(-7, 2);

    // Internal tapered bore detection
    const innerCone = classifyBrepFace('F003', 'Kegelteil', buildConeArcMesh(0, 0, 12, 0, 6, 18, 0, Math.PI * 2, true));
    expect(innerCone.type).toBe('cone');
    expect(innerCone.isInternal).toBe(true);
  });

  it('Computes ISO 5459 [CE]/[GE]/[GM] associated cone datum with tapered end radii and persists transparentPart', () => {
    const stift = createAufnahmestiftModel();
    const datums: DatumMap = { A: 'F001', B: 'A005', C: null };
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'A005', type: 'straightness', valueMm: 0.02, datums: [], active: true },
    ];
    const state: DeformState = {
      ...DEFAULT_DEFORM,
      transparentPart: true,
      partOpacity: 0.25,
    };

    const ctxCE = computeAllAssociatedDatums(stift, datums, tols, state, 85, { A: 'CE', B: 'CE' });
    const ctxGM = computeAllAssociatedDatums(stift, datums, tols, state, 85, { A: 'CE', B: 'GM' });

    const coneB_CE = ctxCE.axesByLabel.B;
    const coneB_GM = ctxGM.axesByLabel.B;
    expect(coneB_CE).toBeDefined();
    expect(coneB_GM).toBeDefined();
    // Cone datum has tapered distinct radii at axialMin (R=10) vs axialMax (R=7)
    expect(coneB_CE!.radiusMin).toBeDefined();
    expect(coneB_CE!.radiusMax).toBeDefined();
    expect(Math.abs(coneB_CE!.radiusMin! - coneB_CE!.radiusMax!)).toBeGreaterThan(2.0);
    // Exterior [CE] radius exceeds unconstrained [GM] mean radius on external cone
    expect(coneB_GM!.radius).toBeLessThan(coneB_CE!.radius);

    // Persistence round-trip for transparentPart & partOpacity
    const proj: SavedProject = {
      id: createProjectId(),
      name: 'Kegel Transparent Test',
      sourceFileName: 'aufnahmestift.step',
      createdAt: 1000,
      updatedAt: 2000,
      model: stift,
      datums,
      tolerances: tols,
      assemblyMates: [],
      assemblyClosing: null,
      assemblyView: { partModes: {}, colorByPart: true, explodeFactor: 0, showMates: true },
      functionalLimitMm: 0.1,
      deform: { transparentPart: true, partOpacity: 0.25 },
    };
    const restored = deserializeProjectFromJson(serializeProjectToJson(proj));
    expect(restored.deform.transparentPart).toBe(true);
    expect(restored.deform.partOpacity).toBeCloseTo(0.25, 4);
  });
});

describe('Full Tolerance Zone Utilization (~100%) & Exact Cone Zone Containment', () => {
  const buildFullConeFeature = (
    id: string,
    origin: [number, number, number],
    axisRaw: [number, number, number],
    rBot: number,
    rTop: number,
    sMin: number,
    sMax: number,
    rings = 10,
    segs = 36,
    isInternal = false,
  ): CadFeature => {
    const axis = vUnit(axisRaw);
    const [e1, e2] = orthoBasis(axis);
    const len = sMax - sMin;
    const pos: number[] = [];
    const nrm: number[] = [];
    const idx: number[] = [];
    const slopeR = (rTop - rBot) / len;
    const cosA = 1 / Math.hypot(1, slopeR);
    const sinSign = -slopeR * cosA;
    const sgn = isInternal ? -1 : 1;

    for (let j = 0; j <= rings; j++) {
      const f = j / rings;
      const s = sMin + f * len;
      const r = rBot + f * (rTop - rBot);
      const axPt = vAdd(origin, vScale(axis, s));
      for (let i = 0; i < segs; i++) {
        const th = (i / segs) * Math.PI * 2;
        const ct = Math.cos(th);
        const st = Math.sin(th);
        const radDir = vAdd(vScale(e1, ct), vScale(e2, st));
        const p = vAdd(axPt, vScale(radDir, r));
        const n = vUnit(vScale(vAdd(vScale(radDir, cosA), vScale(axis, sinSign)), sgn));
        pos.push(p[0], p[1], p[2]);
        nrm.push(n[0], n[1], n[2]);
      }
    }
    for (let j = 0; j < rings; j++) {
      for (let i = 0; i < segs; i++) {
        const iNext = (i + 1) % segs;
        const a = j * segs + i;
        const b = j * segs + iNext;
        const c = (j + 1) * segs + i;
        const d = (j + 1) * segs + iNext;
        idx.push(a, b, d, a, d, c);
      }
    }
    const maxR = Math.max(rBot, rTop);
    const halfAngleDeg = (Math.atan(Math.abs(slopeR)) * 180) / Math.PI;
    return {
      id,
      name: `${id} – Kegel`,
      partName: 'Kegelteil',
      type: 'cone',
      derived: false,
      parentId: null,
      selectable: true,
      origin,
      axis,
      radius: maxR,
      length: len,
      halfAngleDeg,
      isInternal,
      area: Math.PI * (rBot + rTop) * Math.hypot(rBot - rTop, len),
      bbox: [origin[0] - maxR, origin[1] - maxR, origin[2] - len, origin[0] + maxR, origin[1] + maxR, origin[2] + len],
      axialMin: sMin,
      axialMax: sMax,
      mesh: {
        positions: new Float32Array(pos),
        normals: new Float32Array(nrm),
        indices: new Uint32Array(idx),
      },
    };
  };

  /** Verify EVERY vertex of a deformed cone stays strictly inside its coaxial conical tolerance shells AND utilizes both bounds. */
  const assertConeStrictlyInZone = (
    cone: CadFeature,
    model: CadModel,
    tols: ToleranceSpec[],
    tolMm: number,
    tolType: ToleranceSpec['type'],
    tolDatums: ToleranceSpec['datums'],
    state: DeformState,
    visScale: number,
    datums?: DatumMap,
    assoc?: ReturnType<typeof computeAllAssociatedDatums> | null,
    requireInnerTouch = true,
  ) => {
    const def = deformFaceMesh(cone, model, tols, state, visScale, assoc, datums);
    const zf = resolveToleranceZoneFrame(
      tolType,
      tolDatums,
      cone,
      model,
      assoc,
      { origin: def.floatingOrigin, axis: def.floatingAxis },
    );
    const shells = computeConeZoneShells(cone, 0.5 * tolMm, visScale);
    const { taper } = shells;
    let minSignedPerp = Infinity;
    let maxSignedPerp = -Infinity;
    const pos = def.positions;

    for (let i = 0; i < pos.length; i += 3) {
      const p: [number, number, number] = [pos[i], pos[i + 1], pos[i + 2]];
      const rel = vSub(p, zf.origin);
      const ds = vDot(rel, zf.axis);
      const perpVec = vSub(rel, vScale(zf.axis, ds));
      const rActual = vNorm(perpVec);
      const rNomAtDs = taper.rMid + taper.slopeR * ds;
      const signedPerpVis = (rActual - rNomAtDs) * taper.cosA;
      if (signedPerpVis < minSignedPerp) minSignedPerp = signedPerpVis;
      if (signedPerpVis > maxSignedPerp) maxSignedPerp = signedPerpVis;
      // Strictly inside outer and inner conical shells!
      expect(Math.abs(signedPerpVis)).toBeLessThan(shells.halfPerpVisual + 1e-4);
    }

    // Must touch the outer shell (~99.5% of halfPerpVisual) at strength=1.0
    expect(maxSignedPerp).toBeGreaterThan(shells.halfPerpVisual * 0.96);
    if (requireInnerTouch) {
      // Must also touch the inner shell (~-99.5% of halfPerpVisual) when not apex-clipped
      expect(minSignedPerp).toBeLessThan(-shells.halfPerpVisual * 0.96);
    }
    expect(def.utilizationRatio).toBeGreaterThan(0.96);
    expect(def.utilizationRatio).toBeLessThan(1.0);
  };

  it('Achieves ~99.5% full tolerance zone utilization (touching both bounds) across planes, cylinders, axes, cones, and spheres', () => {
    const VIS = 85;
    const FULL: DeformState = {
      ...DEFAULT_DEFORM,
      strength: 1.0,
      wave: 0.9,
      tilt: 0.75,
      axisBend: 0.8,
      ampScale: VIS,
    };

    // 1. Plane: Flatness + Parallelism + combined (Parallelism 0.040 + tighter Flatness 0.010)
    const cylModel = createSimpleCylinderModel();
    const fBot = cylModel.features.find((f) => f.id === 'F003')!;
    const fTop = cylModel.features.find((f) => f.id === 'F002')!;
    const fCyl = cylModel.features.find((f) => f.id === 'F001')!;
    const aCyl = cylModel.features.find((f) => f.id === 'A001')!;
    const dm: DatumMap = { A: 'F003', B: null, C: null };

    const flatTols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F003', type: 'flatness', valueMm: 0.015, datums: [], active: true },
      { id: 'T2', targetId: 'F002', type: 'parallelism', valueMm: 0.03, datums: ['A'], active: true },
      { id: 'T3', targetId: 'A001', type: 'perpendicularity', valueMm: 0.025, datums: ['A'], active: true },
    ];
    const assoc = computeAllAssociatedDatums(cylModel, dm, flatTols, FULL, VIS);
    const defBot = deformFaceMesh(fBot, cylModel, flatTols, FULL, VIS, assoc, dm);
    expect(defBot.utilizationRatio).toBeGreaterThan(0.98);
    expect(defBot.utilizationRatio).toBeLessThan(1.0);
    expect(defBot.maxFormSpanMm).toBeGreaterThan(0.015 * 0.98);
    expect(defBot.maxFormSpanMm).toBeLessThan(0.015);

    const defTop = deformFaceMesh(fTop, cylModel, flatTols, FULL, VIS, assoc, dm);
    expect(defTop.utilizationRatio).toBeGreaterThan(0.98);
    expect(defTop.utilizationRatio).toBeLessThan(1.0);
    expect(defTop.maxFormSpanMm).toBeGreaterThan(0.03 * 0.98); // touches BOTH upper & lower planes!

    // Combined Parallelism 0.040 + tighter Flatness 0.010 still fills 99.6% of 0.040 zone!
    const refinedTols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F003', type: 'flatness', valueMm: 0.015, datums: [], active: true },
      { id: 'T2', targetId: 'F002', type: 'parallelism', valueMm: 0.04, datums: ['A'], active: true },
      { id: 'T3', targetId: 'F002', type: 'flatness', valueMm: 0.01, datums: [], active: true },
    ];
    const defRefined = deformFaceMesh(fTop, cylModel, refinedTols, FULL, VIS, assoc, dm);
    expect(defRefined.utilizationRatio).toBeGreaterThan(0.98);
    expect(defRefined.utilizationRatio).toBeLessThan(1.0);

    // 2. Axis: Perpendicularity ⌀0.025 A touches ~99.5% of cylinder radius wall
    let maxAxisRatio = 0;
    for (let k = 0; k <= 32; k++) {
      const s = aCyl.axialMin + (k / 32) * (aCyl.axialMax - aCyl.axialMin);
      const r = evaluateDeformedAxisPoint(aCyl, s, cylModel, flatTols, FULL, VIS, assoc, dm);
      const ratio = r.radialOffsetMm / r.zoneRadiusMm;
      expect(ratio).toBeLessThan(1.0);
      if (ratio > maxAxisRatio) maxAxisRatio = ratio;
    }
    expect(maxAxisRatio).toBeGreaterThan(0.98);

    // 3. Cylinder: Pure Cylindricity ⌭ 0.025 touches BOTH R-t/2 and R+t/2 with zero escape!
    const cylFormTols: ToleranceSpec[] = [
      { id: 'TC', targetId: 'F001', type: 'cylindricity', valueMm: 0.025, datums: [], active: true },
    ];
    const defCyl = deformFaceMesh(fCyl, cylModel, cylFormTols, FULL, VIS);
    expect(defCyl.utilizationRatio).toBeGreaterThan(0.98);
    expect(defCyl.utilizationRatio).toBeLessThan(1.0);
    const halfCylVis = 0.5 * 0.025 * VIS;
    let minDr = Infinity;
    let maxDr = -Infinity;
    for (let i = 0; i < defCyl.positions.length; i += 3) {
      const r = Math.hypot(defCyl.positions[i], defCyl.positions[i + 1]);
      const dr = r - 10;
      if (dr < minDr) minDr = dr;
      if (dr > maxDr) maxDr = dr;
      expect(Math.abs(dr)).toBeLessThan(halfCylVis);
    }
    expect(maxDr).toBeGreaterThan(halfCylVis * 0.98);
    expect(minDr).toBeLessThan(-halfCylVis * 0.98);

    // 4. Strength scaling: 50% strength -> ~50% utilization; 0% -> 0%
    const halfDef = deformFaceMesh(fTop, cylModel, flatTols, { ...FULL, strength: 0.5 }, VIS, assoc, dm);
    expect(halfDef.utilizationRatio).toBeGreaterThan(0.48);
    expect(halfDef.utilizationRatio).toBeLessThan(0.51);
    const zeroDef = deformFaceMesh(fTop, cylModel, flatTols, { ...FULL, strength: 0 }, VIS, assoc, dm);
    expect(zeroDef.utilizationRatio).toBe(0);

    // 5. Play mode keeps high continuous utilization across the entire animation cycle
    for (const ph of [0.0, 0.25, 0.5, 0.75, 1.0]) {
      const playState: DeformState = { ...FULL, playing: true, phase: ph };
      const dp = deformFaceMesh(fTop, cylModel, flatTols, playState, VIS, assoc, dm);
      expect(dp.utilizationRatio).toBeGreaterThan(0.97);
      expect(dp.utilizationRatio).toBeLessThan(1.0);
    }
  });

  it('Recovers exact cone taper and keeps deformed cones strictly inside coaxial conical shells across all cone geometries & extreme ampScale', () => {
    const FULL: DeformState = { ...DEFAULT_DEFORM, strength: 1.0, wave: 0.9, tilt: 0.75, axisBend: 0.8 };

    // A. Built-in Aufnahmestift F005 (45° chamfer cone, ∠ 0.040 A coupled to tilted Datum A)
    const stift = createAufnahmestiftModel();
    const fCone = stift.features.find((f) => f.id === 'F005')!;
    const taperStift = computeConeTaper(fCone);
    expect(taperStift.rBot).toBeCloseTo(10, 4);
    expect(taperStift.rTop).toBeCloseTo(7, 4);
    expect(taperStift.cosA).toBeCloseTo(Math.SQRT1_2, 4);

    const dmStift: DatumMap = { A: 'F001', B: 'A002', C: null };
    const tolsStift: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F001', type: 'flatness', valueMm: 0.012, datums: [], active: true },
      { id: 'T2', targetId: 'F005', type: 'angularity', valueMm: 0.04, datums: ['A'], active: true },
    ];
    for (const vis of [85, 500]) {
      const assoc = computeAllAssociatedDatums(stift, dmStift, tolsStift, FULL, vis);
      for (const ph of [0.0, 0.22, 0.5, 0.78]) {
        assertConeStrictlyInZone(
          fCone,
          stift,
          tolsStift,
          0.04,
          'angularity',
          ['A'],
          { ...FULL, phase: ph, ampScale: vis },
          vis,
          dmStift,
          assoc,
          vis === 85,
        );
      }
    }

    // Combined envelope for cone surface angularity (∠) must be conical surface shell (isAxisEnvelope=false)
    // whether F005 OR its centerline A005 is selected!
    const envF005 = computeCombinedEnvelope(stift, dmStift, tolsStift, null, 'F005')!;
    const envA005 = computeCombinedEnvelope(stift, dmStift, tolsStift, null, 'A005')!;
    expect(envF005.isAxisEnvelope).toBe(false);
    expect(envA005.isAxisEnvelope).toBe(false);

    // B. Tall 21° frustum (R=20 -> 6, L=35), Shallow 10° taper (R=15 -> 10, L=28), Inverted cone (R=6 -> 18),
    //    Pointed cone (R=16 -> 0, L=25), AND arbitrary 3D-tilted cone at offset origin!
    const cases: Array<{
      label: string;
      origin: [number, number, number];
      axis: [number, number, number];
      rBot: number;
      rTop: number;
      sMin: number;
      sMax: number;
      pointed?: boolean;
    }> = [
      { label: 'Tall frustum', origin: [0, 0, 17.5], axis: [0, 0, 1], rBot: 20, rTop: 6, sMin: -17.5, sMax: 17.5 },
      { label: 'Shallow 10° taper', origin: [0, 0, 14], axis: [0, 0, 1], rBot: 15, rTop: 10, sMin: -14, sMax: 14 },
      { label: 'Inverted frustum', origin: [0, 0, 15], axis: [0, 0, 1], rBot: 6, rTop: 18, sMin: -15, sMax: 15 },
      { label: 'Pointed cone', origin: [0, 0, 12.5], axis: [0, 0, 1], rBot: 16, rTop: 0, sMin: -12.5, sMax: 12.5, pointed: true },
      { label: 'Arbitrary 3D cone', origin: [25, -14, 18], axis: [1, 2, -1], rBot: 18, rTop: 5, sMin: -5, sMax: 35 },
    ];

    for (const c of cases) {
      const cone = buildFullConeFeature('F001', c.origin, c.axis, c.rBot, c.rTop, c.sMin, c.sMax);
      const t = computeConeTaper(cone);
      expect(t.rBot).toBeCloseTo(c.rBot, 3);
      expect(t.rTop).toBeCloseTo(c.rTop, 3);

      // Verify exact inner shell apex clipping on pointed cone (parallel slope, no 0.2 distortion!)
      const shells = computeConeZoneShells(cone, 0.02, 85);
      if (c.pointed) {
        expect(shells.inner).not.toBeNull();
        expect(shells.inner!.rTop).toBeCloseTo(0, 4);
        expect(shells.inner!.sMax).toBeLessThan(0.5 * t.len);
        const inSlope = (shells.inner!.rTop - shells.inner!.rBot) / (shells.inner!.sMax - shells.inner!.sMin);
        expect(inSlope).toBeCloseTo(t.slopeR, 4);
      }

      const axes = buildDerivedAxes([cone]);
      const model: CadModel = {
        id: c.label,
        name: c.label,
        source: 'builtin',
        partNames: ['Kegelteil'],
        features: [cone, ...axes],
        bbox: cone.bbox,
        center: c.origin,
        diag: 60,
      };
      const tols: ToleranceSpec[] = [
        { id: 'T1', targetId: 'F001', type: 'straightness', valueMm: 0.03, datums: [], active: true },
      ];
      assertConeStrictlyInZone(cone, model, tols, 0.03, 'straightness', [], FULL, 85, undefined, null, !c.pointed);
    }

    // C. Axis tolerance placed directly on cone centerline A005 couples to cone F005 and fills ⌀0.020!
    const axisOnlyTols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'A005', type: 'perpendicularity', valueMm: 0.02, datums: ['A'], active: true },
    ];
    const assocAx = computeAllAssociatedDatums(stift, dmStift, axisOnlyTols, FULL, 85);
    const defConeAx = deformFaceMesh(fCone, stift, axisOnlyTols, FULL, 85, assocAx, dmStift);
    expect(defConeAx.isFreeDeform).toBe(false);
    expect(defConeAx.utilizationRatio).toBeGreaterThan(0.96);
    expect(defConeAx.utilizationRatio).toBeLessThan(1.0);
    const envConeAx = computeCombinedEnvelope(stift, dmStift, axisOnlyTols, null, 'A005')!;
    expect(envConeAx.isAxisEnvelope).toBe(true);
  });

  it('Keeps EVERY real OpenCascade-WASM cone in aufnahmestift.step strictly inside its conical tolerance zone at 100% strength', async () => {
    const buf = new Uint8Array(readFileSync(resolve(SAMPLE_DIR, 'aufnahmestift.step')));
    const model = await loadStepBuffer(buf, 'aufnahmestift.step');
    const cones = model.features.filter((f) => f.type === 'cone');
    const plane = model.features.find((f) => f.type === 'plane')!;
    expect(cones.length).toBeGreaterThanOrEqual(1);

    const FULL: DeformState = { ...DEFAULT_DEFORM, strength: 1.0, wave: 0.9, tilt: 0.75, axisBend: 0.8 };
    const dm: DatumMap = { A: plane.id, B: null, C: null };

    for (const cone of cones) {
      const tols: ToleranceSpec[] = [
        { id: 'T1', targetId: cone.id, type: 'angularity', valueMm: 0.04, datums: ['A'], active: true },
      ];
      const assoc = computeAllAssociatedDatums(model, dm, tols, FULL, 85);
      assertConeStrictlyInZone(cone, model, tols, 0.04, 'angularity', ['A'], FULL, 85, dm, assoc, true);
    }
  });
});

describe('DIN EN ISO 5459 Per-Specification Datum Reference Frames (Independent DRF per Tolerance)', () => {
  const VIS = 120;
  const FREE_STATE: DeformState = {
    ...DEFAULT_DEFORM,
    enabled: true,
    strength: 1.0,
    ampScale: VIS,
    generalDevMm: 0.08,
    wave: 0.9,
    tilt: 0.8,
    axisBend: 0.85,
  };

  it('Solves independent [B] (primary) vs [A|B] (secondary B ⊥ A) vs [B|A] (axis primary, A ⊥ B) on Aufnahmestift', () => {
    const model = createAufnahmestiftModel();
    const datums: DatumMap = { A: 'F001', B: 'A002', C: null };
    const aTarget = model.features.find((f) => f.id === 'A003')!;
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F004', type: 'perpendicularity', valueMm: 0.02, datums: ['A'], active: true },
      { id: 'T2', targetId: 'A003', type: 'coaxiality', valueMm: 0.025, datums: ['B'], active: true },
      { id: 'T3', targetId: 'A003', type: 'position', valueMm: 0.03, datums: ['A', 'B'], active: true },
      { id: 'T4', targetId: 'F005', type: 'angularity', valueMm: 0.04, datums: ['B', 'A'], active: true },
    ];

    const assoc = computeAllAssociatedDatums(model, datums, tols, FREE_STATE, VIS);
    const drfAB = assoc.bySequence?.['A|B'];
    const drfB = assoc.bySequence?.['B'];
    const drfBA = assoc.bySequence?.['B|A'];
    expect(drfAB).toBeDefined();
    expect(drfB).toBeDefined();
    expect(drfBA).toBeDefined();

    // 1. In [A|B], B is SECONDARY strictly perpendicular to primary plane A
    const apA_in_AB = drfAB!.planesByLabel.A!;
    const aaB_in_AB = drfAB!.axesByLabel.B!;
    expect(Math.abs(vDot(aaB_in_AB.axis, apA_in_AB.normal))).toBeCloseTo(1.0, 6);

    // 2. In [B], B is PRIMARY — unconstrained by A, so its axis differs genuinely from B ⊥ A!
    const aaB_in_B = drfB!.axesByLabel.B!;
    expect(drfB!.planes.length).toBe(0);
    expect(Math.abs(vDot(aaB_in_B.axis, aaB_in_AB.axis))).toBeLessThan(0.9999);

    // 3. resolveToleranceZoneFrame routes ['B'] -> primary B and ['A','B'] -> secondary B ⊥ A!
    const zfB = resolveToleranceZoneFrame('coaxiality', ['B'], aTarget, model, assoc);
    const zfAB = resolveToleranceZoneFrame('position', ['A', 'B'], aTarget, model, assoc);
    expect(Math.abs(vDot(zfB.axis, aaB_in_B.axis))).toBeCloseTo(1.0, 6);
    expect(Math.abs(vDot(zfAB.axis, aaB_in_AB.axis))).toBeCloseTo(1.0, 6);
    expect(Math.abs(vDot(zfB.axis, zfAB.axis))).toBeLessThan(0.9999);

    // 4. In reversed [B|A], B is PRIMARY axis and A (perpendicular end-face) has 1 contact strictly ⊥ B!
    const aaB_in_BA = drfBA!.axesByLabel.B!;
    const apA_in_BA = drfBA!.planesByLabel.A!;
    expect(aaB_in_BA).toBeDefined();
    expect(apA_in_BA).toBeDefined();
    expect(Math.abs(vDot(aaB_in_BA.axis, aaB_in_B.axis))).toBeCloseTo(1.0, 6);
    expect(Math.abs(vDot(apA_in_BA.normal, aaB_in_BA.axis))).toBeCloseTo(1.0, 6);
    expect(apA_in_BA.contactPoints.length).toBe(1);
  });

  it('Swaps 3-2-1 datum contact hierarchy cleanly between [A|B|C], [B|A|C], and [C] on the exact same physical block', () => {
    const makeQuadPlane = (
      id: string,
      origin: [number, number, number],
      normal: [number, number, number],
      e1: [number, number, number],
      e2: [number, number, number],
      hx: number,
      hy: number,
    ): CadFeature => {
      const corners = [
        vAdd(origin, vAdd(vScale(e1, -hx), vScale(e2, -hy))),
        vAdd(origin, vAdd(vScale(e1, hx), vScale(e2, -hy))),
        vAdd(origin, vAdd(vScale(e1, hx), vScale(e2, hy))),
        vAdd(origin, vAdd(vScale(e1, -hx), vScale(e2, hy))),
      ];
      const xs = corners.map((c) => c[0]);
      const ys = corners.map((c) => c[1]);
      const zs = corners.map((c) => c[2]);
      const raw: CadFeature = {
        id,
        name: `${id} – Ebene`,
        partName: 'Block',
        type: 'plane',
        derived: false,
        parentId: null,
        selectable: true,
        origin,
        axis: normal,
        radius: Math.hypot(hx, hy),
        length: 0,
        halfAngleDeg: null,
        isInternal: false,
        area: 4 * hx * hy,
        bbox: [Math.min(...xs), Math.min(...ys), Math.min(...zs), Math.max(...xs), Math.max(...ys), Math.max(...zs)],
        axialMin: 0,
        axialMax: 0,
        mesh: {
          positions: new Float32Array([...corners[0], ...corners[1], ...corners[2], ...corners[3]]),
          normals: new Float32Array([...normal, ...normal, ...normal, ...normal]),
          indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        },
      };
      subdivideFeatureMesh(raw);
      return raw;
    };

    const pA = makeQuadPlane('F001', [0, 0, 0], [0, 0, -1], [1, 0, 0], [0, 1, 0], 40, 30);
    const pB = makeQuadPlane('F002', [0, -30, 10], [0, -1, 0], [1, 0, 0], [0, 0, 1], 40, 10);
    const pC = makeQuadPlane('F003', [-40, 0, 10], [-1, 0, 0], [0, 1, 0], [0, 0, 1], 30, 10);
    const pTop = makeQuadPlane('F004', [0, 0, 20], [0, 0, 1], [1, 0, 0], [0, 1, 0], 40, 30);
    const block: CadModel = {
      id: 'block_perspec_321',
      name: 'Block 3-2-1 Per-Spec',
      source: 'builtin',
      partNames: ['Block'],
      features: [pA, pB, pC, pTop],
      bbox: [-40, -30, 0, 40, 30, 20],
      center: [0, 0, 10],
      diag: 102,
    };

    const datums: DatumMap = { A: 'F001', B: 'F002', C: 'F003' };
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F004', type: 'position', valueMm: 0.05, datums: ['A', 'B', 'C'], active: true },
      { id: 'T2', targetId: 'F004', type: 'position', valueMm: 0.05, datums: ['B', 'A', 'C'], active: true },
      { id: 'T3', targetId: 'F004', type: 'perpendicularity', valueMm: 0.04, datums: ['C'], active: true },
    ];

    const assoc = computeAllAssociatedDatums(block, datums, tols, FREE_STATE, VIS);
    const drfABC = assoc.bySequence?.['A|B|C']!;
    const drfBAC = assoc.bySequence?.['B|A|C']!;
    const drfC = assoc.bySequence?.['C']!;

    // [A|B|C] -> A=3, B=2, C=1
    expect(drfABC.planesByLabel.A!.contactPoints.length).toBe(3);
    expect(drfABC.planesByLabel.B!.contactPoints.length).toBe(2);
    expect(drfABC.planesByLabel.C!.contactPoints.length).toBe(1);
    expect(Math.abs(vDot(drfABC.planesByLabel.A!.normal, drfABC.planesByLabel.B!.normal))).toBeLessThan(1e-6);
    expect(Math.abs(vDot(drfABC.planesByLabel.A!.normal, drfABC.planesByLabel.C!.normal))).toBeLessThan(1e-6);
    expect(Math.abs(vDot(drfABC.planesByLabel.B!.normal, drfABC.planesByLabel.C!.normal))).toBeLessThan(1e-6);

    // [B|A|C] -> B=3 (primary!), A=2 (secondary ⊥ B!), C=1 (tertiary ⊥ B & A!)
    expect(drfBAC.planesByLabel.B!.contactPoints.length).toBe(3);
    expect(drfBAC.planesByLabel.A!.contactPoints.length).toBe(2);
    expect(drfBAC.planesByLabel.C!.contactPoints.length).toBe(1);
    expect(Math.abs(vDot(drfBAC.planesByLabel.B!.normal, drfBAC.planesByLabel.A!.normal))).toBeLessThan(1e-6);
    expect(Math.abs(vDot(drfBAC.planesByLabel.B!.normal, drfBAC.planesByLabel.C!.normal))).toBeLessThan(1e-6);
    expect(Math.abs(vDot(drfBAC.planesByLabel.A!.normal, drfBAC.planesByLabel.C!.normal))).toBeLessThan(1e-6);
    // Reversed primary plane changes orientation genuinely!
    expect(vNorm(vSub(drfABC.planesByLabel.A!.normal, drfBAC.planesByLabel.A!.normal))).toBeGreaterThan(1e-4);

    // [C] alone -> C=3 (primary!), A and B not part of this DRF!
    expect(drfC.planes.length).toBe(1);
    expect(drfC.planesByLabel.C!.contactPoints.length).toBe(3);
    expect(drfC.planesByLabel.A).toBeUndefined();
  });
});

const buildSphereFeature = (id: string, radius: number): CadFeature => {
  const rings = 14;
  const segs = 28;
  const pos: number[] = [];
  const nrm: number[] = [];
  const idx: number[] = [];
  for (let j = 0; j <= rings; j++) {
    const phi = -Math.PI / 2 + (j / rings) * Math.PI;
    const cp = Math.cos(phi);
    const sp = Math.sin(phi);
    for (let i = 0; i < segs; i++) {
      const th = (i / segs) * Math.PI * 2;
      const nx = cp * Math.cos(th);
      const ny = cp * Math.sin(th);
      const nz = sp;
      pos.push(radius * nx, radius * ny, radius * nz);
      nrm.push(nx, ny, nz);
    }
  }
  for (let j = 0; j < rings; j++) {
    for (let i = 0; i < segs; i++) {
      const iNext = (i + 1) % segs;
      const a = j * segs + i;
      const b = j * segs + iNext;
      const c = (j + 1) * segs + i;
      const d = (j + 1) * segs + iNext;
      idx.push(a, b, d, a, d, c);
    }
  }
  return {
    id,
    name: `${id} – Kugel (S⌀${radius * 2})`,
    partName: 'Kugelteil',
    type: 'sphere',
    derived: false,
    parentId: null,
    selectable: true,
    origin: [0, 0, 0],
    axis: [0, 0, 1],
    radius,
    length: 0,
    halfAngleDeg: null,
    isInternal: false,
    area: 4 * Math.PI * radius * radius,
    bbox: [-radius, -radius, -radius, radius, radius, radius],
    axialMin: -radius,
    axialMax: radius,
    mesh: {
      positions: new Float32Array(pos),
      normals: new Float32Array(nrm),
      indices: new Uint32Array(idx),
    },
  };
};

describe('DIN EN ISO 14405-1 Linear Size Tolerances — Local Two-Point Size (LP)', () => {

  it('Detects eligible ISO 14405-1 Features of Size (cylinder, axis->cylinder, sphere, opposite parallel planes) and rejects cones', () => {
    const cylModel = createSimpleCylinderModel();
    const candCyl = detectSizeFeatureCandidate('F001', cylModel);
    expect(candCyl.eligible).toBe(true);
    expect(candCyl.kind).toBe('cylinder_diameter');
    expect(candCyl.nominalMm).toBeCloseTo(20, 2);

    // Selecting derived centerline A001 maps seamlessly to parent cylinder F001
    const candAxis = detectSizeFeatureCandidate('A001', cylModel);
    expect(candAxis.eligible).toBe(true);
    expect(candAxis.targetId).toBe('F001');
    expect(candAxis.kind).toBe('cylinder_diameter');

    // Opposite parallel planes F002 <-> F003 (40 mm height)
    const partners = findOppositeParallelPlanes(cylModel.features.find((f) => f.id === 'F002')!, cylModel);
    expect(partners.length).toBe(1);
    expect(partners[0].partnerId).toBe('F003');
    expect(partners[0].nominalMm).toBeCloseTo(40, 2);
    expect(partners[0].isInternal).toBe(false);

    // Cone is NOT a linear Feature of Size per ISO 14405-1
    const stift = createAufnahmestiftModel();
    const candCone = detectSizeFeatureCandidate('F005', stift);
    expect(candCone.eligible).toBe(false);
    expect(candCone.reason).toMatch(/Kegel/i);
  });

  it('Measures cylinder diameter (LP) strictly inside symmetric & asymmetric fits (H7 / g6) with full utilization and ampScale invariance', () => {
    const model = createSimpleCylinderModel();
    const cyl = model.features.find((f) => f.id === 'F001')!;
    const specs: SizeToleranceSpec[] = [
      { id: 'S1', targetId: 'F001', kind: 'cylinder_diameter', operator: 'LP', nominalMm: 20, upperDevMm: 0.05, lowerDevMm: -0.05, active: true },
      { id: 'S2', targetId: 'F001', kind: 'cylinder_diameter', operator: 'LP', nominalMm: 20, upperDevMm: 0.021, lowerDevMm: 0, active: true },
      { id: 'S3', targetId: 'F001', kind: 'cylinder_diameter', operator: 'LP', nominalMm: 20, upperDevMm: -0.007, lowerDevMm: -0.02, active: true },
    ];

    expect(formatSizeSpecLabel(specs[0])).toBe('⌀20,00 ±0,050 (LP)');
    expect(formatSizeSpecLabel(specs[1])).toContain('⌀20,00');
    expect(formatSizeSpecLabel(specs[1])).toContain('(LP)');

    for (const spec of specs) {
      for (const phase of [0.05, 0.22, 0.5, 0.78, 0.95]) {
        const st: DeformState = { ...DEFAULT_DEFORM, enabled: true, playing: true, phase, strength: 1.0 };
        const def50 = deformFaceMesh(cyl, model, [], st, 50, null, undefined, [spec]);
        const def85 = deformFaceMesh(cyl, model, [], st, 85, null, undefined, [spec]);
        const def180 = deformFaceMesh(cyl, model, [], st, 180, null, undefined, [spec]);

        const m50 = measureTwoPointSize(
          spec,
          model,
          new Map([[cyl.id, def50.positions]]),
          new Map([[cyl.id, def50.effectiveVisualScale ?? 50]]),
          50,
        )!;
        const m85 = measureTwoPointSize(
          spec,
          model,
          new Map([[cyl.id, def85.positions]]),
          new Map([[cyl.id, def85.effectiveVisualScale ?? 85]]),
          85,
        )!;
        const m180 = measureTwoPointSize(
          spec,
          model,
          new Map([[cyl.id, def180.positions]]),
          new Map([[cyl.id, def180.effectiveVisualScale ?? 180]]),
          180,
        )!;

        expect(m50).not.toBeNull();
        expect(m50.inTolerance).toBe(true);
        expect(m85.inTolerance).toBe(true);
        expect(m180.inTolerance).toBe(true);
        expect(m50.minSizeMm).toBeGreaterThanOrEqual(spec.nominalMm + spec.lowerDevMm - 2e-4);
        expect(m50.maxSizeMm).toBeLessThanOrEqual(spec.nominalMm + spec.upperDevMm + 2e-4);
        // Full utilization across the two-point size band!
        expect(m50.utilizationRatio).toBeGreaterThan(0.85);
        // Differential LP formula stays invariant to visual ampScale (< 0.5 µm across 50x..85x, < 1.5 µm even at extreme 180x)!
        expect(Math.abs(m50.minSizeMm - m85.minSizeMm)).toBeLessThan(6e-4);
        expect(Math.abs(m50.maxSizeMm - m85.maxSizeMm)).toBeLessThan(6e-4);
        expect(Math.abs(m50.minSizeMm - m180.minSizeMm)).toBeLessThan(1.5e-3);
        expect(Math.abs(m50.maxSizeMm - m180.maxSizeMm)).toBeLessThan(1.5e-3);
      }
    }
  });

  it('Satisfies combined Cylindricity (⌭ 0.020) + Cylinder LP Size (⌀20 ±0.050) simultaneously', () => {
    const model = createSimpleCylinderModel();
    const cyl = model.features.find((f) => f.id === 'F001')!;
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F001', type: 'cylindricity', valueMm: 0.02, datums: [], active: true },
    ];
    const sizeSpec: SizeToleranceSpec = {
      id: 'S1',
      targetId: 'F001',
      kind: 'cylinder_diameter',
      operator: 'LP',
      nominalMm: 20,
      upperDevMm: 0.05,
      lowerDevMm: -0.05,
      active: true,
    };

    for (const phase of [0.1, 0.35, 0.65, 0.9]) {
      const st: DeformState = { ...DEFAULT_DEFORM, enabled: true, playing: true, phase, strength: 1.0 };
      const def = deformFaceMesh(cyl, model, tols, st, 85, null, undefined, [sizeSpec]);
      // Form variation around floating mean radius stays strictly inside ⌭ 0.020 (half-zone 0.010)
      expect(def.maxNormalDispMm).toBeLessThan(0.01 + 1e-4);
      // Local two-point size stays strictly inside [19.950, 20.050]
      const meas = measureTwoPointSize(
        sizeSpec,
        model,
        new Map([[cyl.id, def.positions]]),
        new Map([[cyl.id, def.effectiveVisualScale ?? 85]]),
        85,
      )!;
      expect(meas.inTolerance).toBe(true);
      expect(meas.minSizeMm).toBeGreaterThanOrEqual(19.95 - 2e-4);
      expect(meas.maxSizeMm).toBeLessThanOrEqual(20.05 + 2e-4);
    }
  });

  it('Measures opposite parallel planes (40 ±0.050 LP) standalone AND combined with Flatness + Parallelism strictly in tolerance', () => {
    const model = createSimpleCylinderModel();
    const fTop = model.features.find((f) => f.id === 'F002')!;
    const fBot = model.features.find((f) => f.id === 'F003')!;
    const sizeSpec: SizeToleranceSpec = {
      id: 'S1',
      targetId: 'F002',
      secondaryTargetId: 'F003',
      kind: 'parallel_planes',
      operator: 'LP',
      nominalMm: 40,
      upperDevMm: 0.05,
      lowerDevMm: -0.05,
      active: true,
    };

    // Case A: Standalone opposite parallel planes LP
    for (const phase of [0.08, 0.32, 0.62, 0.88]) {
      const st: DeformState = { ...DEFAULT_DEFORM, enabled: true, playing: true, phase, strength: 1.0 };
      const dTop = deformFaceMesh(fTop, model, [], st, 85, null, undefined, [sizeSpec]);
      const dBot = deformFaceMesh(fBot, model, [], st, 85, null, undefined, [sizeSpec]);
      const meas = measureTwoPointSize(
        sizeSpec,
        model,
        new Map([
          [fTop.id, dTop.positions],
          [fBot.id, dBot.positions],
        ]),
        new Map([
          [fTop.id, dTop.effectiveVisualScale ?? 85],
          [fBot.id, dBot.effectiveVisualScale ?? 85],
        ]),
        85,
      )!;
      expect(meas.inTolerance).toBe(true);
      expect(meas.minSizeMm).toBeGreaterThanOrEqual(39.95 - 2e-4);
      expect(meas.maxSizeMm).toBeLessThanOrEqual(40.05 + 2e-4);
      expect(meas.utilizationRatio).toBeGreaterThan(0.7);
    }

    // Case B: Combined with F003 (Datum A, Flatness 0.015) + F002 (Parallelism 0.030 A)
    const datums: DatumMap = { A: 'F003', B: null, C: null };
    const tols: ToleranceSpec[] = [
      { id: 'T1', targetId: 'F003', type: 'flatness', valueMm: 0.015, datums: [], active: true },
      { id: 'T2', targetId: 'F002', type: 'parallelism', valueMm: 0.03, datums: ['A'], active: true },
    ];
    for (const phase of [0.1, 0.35, 0.65, 0.9]) {
      const st: DeformState = { ...DEFAULT_DEFORM, enabled: true, playing: true, phase, strength: 1.0 };
      const assoc = computeAllAssociatedDatums(model, datums, tols, st, 85, undefined, [sizeSpec]);
      const dTop = deformFaceMesh(fTop, model, tols, st, 85, assoc, datums, [sizeSpec]);
      const dBot = deformFaceMesh(fBot, model, tols, st, 85, assoc, datums, [sizeSpec]);
      const meas = measureTwoPointSize(
        sizeSpec,
        model,
        new Map([
          [fTop.id, dTop.positions],
          [fBot.id, dBot.positions],
        ]),
        new Map([
          [fTop.id, dTop.effectiveVisualScale ?? 85],
          [fBot.id, dBot.effectiveVisualScale ?? 85],
        ]),
        85,
      )!;
      expect(meas.inTolerance).toBe(true);
      expect(meas.minSizeMm).toBeGreaterThanOrEqual(39.95 - 3e-4);
      expect(meas.maxSizeMm).toBeLessThanOrEqual(40.05 + 3e-4);
    }
  });

  it('Measures sphere diameter (S⌀16 ±0.030 LP) strictly inside limits and round-trips sizeTolerances in projectStore', () => {
    const sph = buildSphereFeature('F001', 8);
    const sphModel: CadModel = {
      id: 'sph_lp_test',
      name: 'Kugel LP',
      source: 'builtin',
      partNames: ['Kugelteil'],
      features: [sph],
      bbox: [-8, -8, -8, 8, 8, 8],
      center: [0, 0, 0],
      diag: 28,
    };
    const cand = detectSizeFeatureCandidate('F001', sphModel);
    expect(cand.eligible).toBe(true);
    expect(cand.kind).toBe('sphere_diameter');
    expect(cand.nominalMm).toBeCloseTo(16, 2);

    const spec: SizeToleranceSpec = {
      id: 'S1',
      targetId: 'F001',
      kind: 'sphere_diameter',
      operator: 'LP',
      nominalMm: 16,
      upperDevMm: 0.03,
      lowerDevMm: -0.03,
      active: true,
    };
    const st: DeformState = { ...DEFAULT_DEFORM, enabled: true, playing: true, phase: 0.42, strength: 1.0 };
    const def = deformFaceMesh(sph, sphModel, [], st, 85, null, undefined, [spec]);
    const meas = measureTwoPointSize(
      spec,
      sphModel,
      new Map([[sph.id, def.positions]]),
      new Map([[sph.id, def.effectiveVisualScale ?? 85]]),
      85,
    )!;
    expect(meas.inTolerance).toBe(true);
    expect(meas.minSizeMm).toBeGreaterThanOrEqual(15.97 - 2e-4);
    expect(meas.maxSizeMm).toBeLessThanOrEqual(16.03 + 2e-4);
    expect(meas.utilizationRatio).toBeGreaterThan(0.85);

    // Project persistence round-trip + legacy backwards compatibility
    const proj: SavedProject = {
      id: createProjectId(),
      name: 'LP Persistenz Test',
      sourceFileName: 'kugel.step',
      createdAt: 1000,
      updatedAt: 2000,
      model: sphModel,
      datums: { A: null, B: null, C: null },
      tolerances: [],
      sizeTolerances: [spec],
      assemblyMates: [],
      assemblyClosing: null,
      assemblyView: { partModes: {}, colorByPart: true, explodeFactor: 0, showMates: true },
      functionalLimitMm: 0.1,
      deform: { ampScale: 85 },
    };
    const cloned = cloneProjectRecord(proj, 'Kopie');
    expect(cloned.sizeTolerances).toHaveLength(1);
    expect(cloned.sizeTolerances![0].operator).toBe('LP');
    const restored = deserializeProjectFromJson(serializeProjectToJson(proj));
    expect(restored.sizeTolerances).toHaveLength(1);
    expect(restored.sizeTolerances![0].upperDevMm).toBeCloseTo(0.03, 5);

    // Legacy project JSON without `sizeTolerances` deserializes cleanly to []
    const legacyObj = JSON.parse(serializeProjectToJson(proj));
    delete legacyObj.project.sizeTolerances;
    const restoredLegacy = deserializeProjectFromJson(JSON.stringify(legacyObj));
    expect(restoredLegacy.sizeTolerances).toEqual([]);
  });

  it('Measures cylinder and parallel-plane (LP) accurately on real OpenCascade-WASM einfacher_zylinder.step with zero chord bias', async () => {
    const buf = new Uint8Array(readFileSync(resolve(SAMPLE_DIR, 'einfacher_zylinder.step')));
    const model = await loadStepBuffer(buf, 'einfacher_zylinder.step');
    const cyl = model.features.find((f) => f.type === 'cylinder')!;
    const planes = model.features.filter((f) => f.type === 'plane');
    expect(cyl).toBeDefined();
    expect(planes.length).toBeGreaterThanOrEqual(2);

    const cylSpec: SizeToleranceSpec = {
      id: 'S1',
      targetId: cyl.id,
      kind: 'cylinder_diameter',
      operator: 'LP',
      nominalMm: (cyl.radius ?? 10) * 2,
      upperDevMm: 0.04,
      lowerDevMm: -0.04,
      active: true,
    };
    const st: DeformState = { ...DEFAULT_DEFORM, enabled: true, playing: true, phase: 0.35, strength: 1.0 };
    const defCyl = deformFaceMesh(cyl, model, [], st, 85, null, undefined, [cylSpec]);
    const measCyl = measureTwoPointSize(
      cylSpec,
      model,
      new Map([[cyl.id, defCyl.positions]]),
      new Map([[cyl.id, defCyl.effectiveVisualScale ?? 85]]),
      85,
    )!;
    expect(measCyl).not.toBeNull();
    expect(measCyl.inTolerance).toBe(true);
    expect(measCyl.utilizationRatio).toBeGreaterThan(0.85);

    // Opposite parallel planes on real STEP
    const partners = findOppositeParallelPlanes(planes[0], model);
    expect(partners.length).toBeGreaterThanOrEqual(1);
    const p2 = model.features.find((f) => f.id === partners[0].partnerId)!;
    const plSpec: SizeToleranceSpec = {
      id: 'S2',
      targetId: planes[0].id,
      secondaryTargetId: p2.id,
      kind: 'parallel_planes',
      operator: 'LP',
      nominalMm: partners[0].nominalMm,
      upperDevMm: 0.05,
      lowerDevMm: -0.05,
      active: true,
    };
    const d1 = deformFaceMesh(planes[0], model, [], st, 85, null, undefined, [plSpec]);
    const d2 = deformFaceMesh(p2, model, [], st, 85, null, undefined, [plSpec]);
    const measPl = measureTwoPointSize(
      plSpec,
      model,
      new Map([
        [planes[0].id, d1.positions],
        [p2.id, d2.positions],
      ]),
      new Map([
        [planes[0].id, d1.effectiveVisualScale ?? 85],
        [p2.id, d2.effectiveVisualScale ?? 85],
      ]),
      85,
    )!;
    expect(measPl).not.toBeNull();
    expect(measPl.inTolerance).toBe(true);
  });
});

describe('DIN EN ISO 14405-1 Size Specification Operators (GG, GX, GN, GC, Ⓔ)', () => {
  it('Evaluates all 6 operators on cylinders strictly in tolerance, ampScale-invariant, and obeys GX <= GG/GC <= GN', () => {
    const model = createSimpleCylinderModel();
    const cyl = model.features.find((f) => f.id === 'F001')!;
    const phases = [0.06, 0.25, 0.48, 0.72, 0.91];

    for (const op of SIZE_OPERATOR_ORDER) {
      const spec: SizeToleranceSpec = {
        id: `S_${op}`,
        targetId: cyl.id,
        kind: 'cylinder_diameter',
        operator: op,
        nominalMm: 20,
        upperDevMm: 0.05,
        lowerDevMm: -0.05,
        active: true,
      };
      for (const phase of phases) {
        const st50: DeformState = { ...DEFAULT_DEFORM, enabled: true, playing: true, phase, strength: 1.0, ampScale: 50 };
        const st140: DeformState = { ...st50, ampScale: 140 };
        const d50 = deformFaceMesh(cyl, model, [], st50, 50, null, undefined, [spec]);
        const d140 = deformFaceMesh(cyl, model, [], st140, 140, null, undefined, [spec]);

        const m50 = measureSizeTolerance(
          spec,
          model,
          new Map([[cyl.id, d50.positions]]),
          new Map([[cyl.id, d50.effectiveVisualScale ?? 50]]),
          50,
        )!;
        const m140 = measureSizeTolerance(
          spec,
          model,
          new Map([[cyl.id, d140.positions]]),
          new Map([[cyl.id, d140.effectiveVisualScale ?? 140]]),
          140,
        )!;

        expect(m50).not.toBeNull();
        expect(m50.inTolerance).toBe(true);
        expect(m140.inTolerance).toBe(true);
        if (op !== 'LP') {
          expect(m50.associatedGeom?.kind).toBe('cylinder');
          expect(Math.abs((m50.evaluatedSizeMm ?? 0) - (m140.evaluatedSizeMm ?? 0))).toBeLessThan(1.5e-3);
        }
        if (op === 'GX' || op === 'GN' || op === 'GC' || op === 'E') {
          expect((m50.associatedGeom?.contactPoints.length ?? 0)).toBeGreaterThanOrEqual(2);
        }
      }
    }

    // Mathematical ordering theorem on ONE identical deformed surface: GX <= GG <= GN and GX <= GC <= GN
    const ggSpec: SizeToleranceSpec = {
      id: 'S_GG_ORD',
      targetId: cyl.id,
      kind: 'cylinder_diameter',
      operator: 'GG',
      nominalMm: 20,
      upperDevMm: 0.05,
      lowerDevMm: -0.05,
      active: true,
    };
    const stOrd: DeformState = { ...DEFAULT_DEFORM, enabled: true, playing: true, phase: 0.35, strength: 1.0 };
    const defOrd = deformFaceMesh(cyl, model, [], stOrd, 85, null, undefined, [ggSpec]);
    const posMap = new Map([[cyl.id, defOrd.positions]]);
    const scaleMap = new Map([[cyl.id, defOrd.effectiveVisualScale ?? 85]]);

    const evalOp = (op: SizeOperator) =>
      measureSizeTolerance({ ...ggSpec, id: `O_${op}`, operator: op }, model, posMap, scaleMap, 85)!;
    const mGX = evalOp('GX');
    const mGG = evalOp('GG');
    const mGC = evalOp('GC');
    const mGN = evalOp('GN');

    expect(mGX.evaluatedSizeMm!).toBeLessThanOrEqual(mGG.evaluatedSizeMm! + 1e-4);
    expect(mGG.evaluatedSizeMm!).toBeLessThanOrEqual(mGN.evaluatedSizeMm! + 1e-4);
    expect(mGX.evaluatedSizeMm!).toBeLessThanOrEqual(mGC.evaluatedSizeMm! + 1e-4);
    expect(mGC.evaluatedSizeMm!).toBeLessThanOrEqual(mGN.evaluatedSizeMm! + 1e-4);
    expect(mGN.evaluatedSizeMm! - mGX.evaluatedSizeMm!).toBeGreaterThan(0.01);
  });

  it('Enforces Taylor Principle Ⓔ (Hüllbedingung) on both external shafts (GN + LP_min) and internal bores (GX + LP_max)', () => {
    // 1. External shaft: MMS = d_max (GN <= d_max), LMS = d_min (LP_min >= d_min), form tightens smoothly near MMS!
    const cylModel = createSimpleCylinderModel();
    const shaft = cylModel.features.find((f) => f.id === 'F001')!;
    const extSpec: SizeToleranceSpec = {
      id: 'S_E_EXT',
      targetId: shaft.id,
      kind: 'cylinder_diameter',
      operator: 'E',
      nominalMm: 20,
      upperDevMm: 0.05,
      lowerDevMm: -0.05,
      active: true,
    };

    let minFormNearMms = Infinity;
    let maxFormNearLms = 0;
    for (let k = 0; k < 12; k++) {
      const phase = k / 12;
      const st: DeformState = { ...DEFAULT_DEFORM, enabled: true, playing: true, phase, strength: 1.0 };
      const def = deformFaceMesh(shaft, cylModel, [], st, 85, null, undefined, [extSpec]);
      const meas = measureSizeTolerance(
        extSpec,
        cylModel,
        new Map([[shaft.id, def.positions]]),
        new Map([[shaft.id, def.effectiveVisualScale ?? 85]]),
        85,
      )!;
      expect(meas.isInternal).toBe(false);
      expect(meas.envelopeOperator).toBe('GN');
      expect(meas.envelopeOk).toBe(true);
      expect(meas.lmsOk).toBe(true);
      expect(meas.inTolerance).toBe(true);
      expect(meas.envelopeSizeMm!).toBeLessThanOrEqual(20.05 + 3e-4);
      expect(meas.minSizeMm).toBeGreaterThanOrEqual(19.95 - 3e-4);
      const span = meas.formSpanMm ?? 0;
      if (span < minFormNearMms) minFormNearMms = span;
      if (span > maxFormNearLms) maxFormNearLms = span;
    }
    // Taylor Principle signature: near MMS, radial form tightens sharply compared to near LMS!
    expect(minFormNearMms).toBeLessThan(maxFormNearLms * 0.25);

    // 2. Internal bore (Flange central bore in Flange+Bushing assembly): MMS = d_min (GX >= d_min), LMS = d_max (LP_max <= d_max)
    const asmModel = createFlangeAssemblyModel();
    const bore = asmModel.features.find((f) => f.type === 'cylinder' && f.isInternal)!;
    expect(bore).toBeDefined();
    const nomD = (bore.radius ?? 10) * 2;
    const intSpec: SizeToleranceSpec = {
      id: 'S_E_INT',
      targetId: bore.id,
      kind: 'cylinder_diameter',
      operator: 'E',
      nominalMm: nomD,
      upperDevMm: 0.04,
      lowerDevMm: 0.0,
      active: true,
    };

    for (const phase of [0.1, 0.35, 0.65, 0.9]) {
      const st: DeformState = { ...DEFAULT_DEFORM, enabled: true, playing: true, phase, strength: 1.0 };
      const def = deformFaceMesh(bore, asmModel, [], st, 85, null, undefined, [intSpec]);
      const meas = measureSizeTolerance(
        intSpec,
        asmModel,
        new Map([[bore.id, def.positions]]),
        new Map([[bore.id, def.effectiveVisualScale ?? 85]]),
        85,
      )!;
      expect(meas.isInternal).toBe(true);
      expect(meas.envelopeOperator).toBe('GX');
      expect(meas.envelopeOk).toBe(true);
      expect(meas.lmsOk).toBe(true);
      expect(meas.inTolerance).toBe(true);
      expect(meas.envelopeSizeMm!).toBeGreaterThanOrEqual(nomD - 3e-4);
      expect(meas.maxSizeMm).toBeLessThanOrEqual(nomD + 0.04 + 3e-4);
    }
  });

  it('Evaluates all 6 operators on spheres (S⌀16 ±0.040) and opposite parallel planes (40 ±0.050) strictly in tolerance', () => {
    // A. Sphere
    const sph = buildSphereFeature('F001', 8);
    const sphModel: CadModel = {
      id: 'sph_ops_test',
      name: 'Kugel Operatoren',
      source: 'builtin',
      partNames: ['Kugelteil'],
      features: [sph],
      bbox: [-8, -8, -8, 8, 8, 8],
      center: [0, 0, 0],
      diag: 28,
    };

    for (const op of SIZE_OPERATOR_ORDER) {
      const spec: SizeToleranceSpec = {
        id: `SPH_${op}`,
        targetId: 'F001',
        kind: 'sphere_diameter',
        operator: op,
        nominalMm: 16,
        upperDevMm: 0.04,
        lowerDevMm: -0.04,
        active: true,
      };
      for (const phase of [0.15, 0.55, 0.85]) {
        const st: DeformState = { ...DEFAULT_DEFORM, enabled: true, playing: true, phase, strength: 1.0 };
        const def = deformFaceMesh(sph, sphModel, [], st, 85, null, undefined, [spec]);
        const meas = measureSizeTolerance(
          spec,
          sphModel,
          new Map([[sph.id, def.positions]]),
          new Map([[sph.id, def.effectiveVisualScale ?? 85]]),
          85,
        )!;
        expect(meas.inTolerance).toBe(true);
        if (op !== 'LP') expect(meas.associatedGeom?.kind).toBe('sphere');
      }
    }

    // B. Opposite parallel planes
    const cylModel = createSimpleCylinderModel();
    const fTop = cylModel.features.find((f) => f.id === 'F002')!;
    const fBot = cylModel.features.find((f) => f.id === 'F003')!;

    for (const op of SIZE_OPERATOR_ORDER) {
      const spec: SizeToleranceSpec = {
        id: `PL_${op}`,
        targetId: fTop.id,
        secondaryTargetId: fBot.id,
        kind: 'parallel_planes',
        operator: op,
        nominalMm: 40,
        upperDevMm: 0.05,
        lowerDevMm: -0.05,
        active: true,
      };
      for (const phase of [0.12, 0.45, 0.78]) {
        const st: DeformState = { ...DEFAULT_DEFORM, enabled: true, playing: true, phase, strength: 1.0 };
        const dTop = deformFaceMesh(fTop, cylModel, [], st, 85, null, undefined, [spec]);
        const dBot = deformFaceMesh(fBot, cylModel, [], st, 85, null, undefined, [spec]);
        const meas = measureSizeTolerance(
          spec,
          cylModel,
          new Map([
            [fTop.id, dTop.positions],
            [fBot.id, dBot.positions],
          ]),
          new Map([
            [fTop.id, dTop.effectiveVisualScale ?? 85],
            [fBot.id, dBot.effectiveVisualScale ?? 85],
          ]),
          85,
        )!;
        expect(meas.inTolerance).toBe(true);
        if (op !== 'LP') expect(meas.associatedGeom?.kind).toBe('parallel_planes');
        if (op === 'GX' || op === 'GN' || op === 'GC' || op === 'E') {
          expect(meas.associatedGeom?.contactPoints.length ?? 0).toBeGreaterThanOrEqual(2);
        }
      }
    }
  });

  it('Evaluates all 6 operators on real OpenCascade-WASM einfacher_zylinder.step, formats labels, and round-trips operators in projectStore', async () => {
    const buf = new Uint8Array(readFileSync(resolve(SAMPLE_DIR, 'einfacher_zylinder.step')));
    const model = await loadStepBuffer(buf, 'einfacher_zylinder.step');
    const cyl = model.features.find((f) => f.type === 'cylinder')!;
    const nomD = (cyl.radius ?? 10) * 2;
    const st: DeformState = { ...DEFAULT_DEFORM, enabled: true, playing: true, phase: 0.35, strength: 1.0 };

    const allSpecs: SizeToleranceSpec[] = SIZE_OPERATOR_ORDER.map((op, i) => ({
      id: `S${i + 1}`,
      targetId: cyl.id,
      kind: 'cylinder_diameter',
      operator: op,
      nominalMm: nomD,
      upperDevMm: 0.05,
      lowerDevMm: -0.05,
      active: true,
    }));

    for (const spec of allSpecs) {
      const def = deformFaceMesh(cyl, model, [], st, 85, null, undefined, [spec]);
      const meas = measureSizeTolerance(
        spec,
        model,
        new Map([[cyl.id, def.positions]]),
        new Map([[cyl.id, def.effectiveVisualScale ?? 85]]),
        85,
      )!;
      expect(meas.inTolerance).toBe(true);
      expect(formatSizeLiveSummary(meas, false)).toContain('✓');
    }

    expect(formatSizeSpecLabel(allSpecs[0])).toContain('(LP)');
    expect(formatSizeSpecLabel(allSpecs[1])).toContain('(GG)');
    expect(formatSizeSpecLabel(allSpecs[2])).toContain('(GX)');
    expect(formatSizeSpecLabel(allSpecs[3])).toContain('(GN)');
    expect(formatSizeSpecLabel(allSpecs[4])).toContain('(GC)');
    expect(formatSizeSpecLabel(allSpecs[5])).toContain('Ⓔ');

    // Persistence round-trip for all 6 operators + fallback sanitization for unknown operator
    const proj: SavedProject = {
      id: createProjectId(),
      name: 'ISO 14405-1 Alle Operatoren',
      sourceFileName: 'einfacher_zylinder.step',
      createdAt: 1000,
      updatedAt: 2000,
      model,
      datums: { A: null, B: null, C: null },
      tolerances: [],
      sizeTolerances: allSpecs,
      assemblyMates: [],
      assemblyClosing: null,
      assemblyView: { partModes: {}, colorByPart: true, explodeFactor: 0, showMates: true },
      functionalLimitMm: 0.1,
      deform: { ampScale: 85 },
    };
    const json = serializeProjectToJson(proj);
    const restored = deserializeProjectFromJson(json);
    expect(restored.sizeTolerances?.map((s) => s.operator)).toEqual(SIZE_OPERATOR_ORDER);

    const corruptObj = JSON.parse(json);
    corruptObj.project.sizeTolerances[2].operator = 'UNKNOWN_OP';
    const sanitized = deserializeProjectFromJson(JSON.stringify(corruptObj));
    expect(sanitized.sizeTolerances?.[2].operator).toBe('LP');
  });
});






