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
import { vDot, vSub } from '../cad/vec3';
import {
  computePartExplodeOffsets,
  detectAssemblyMates,
  getPartColorHierarchy,
  pickDefaultAssemblyClosing,
  runAssemblyChainSimulation,
} from '../gdt/assemblyChain';
import { computeCombinedEnvelope } from '../gdt/combinedEnvelope';
import {
  analyzeDrf,
  getDatumFormIssues,
  getToleranceCompatibility,
  pickBestDrfFor,
  validateTolerance,
} from '../gdt/dofValidator';
import {
  computeAssociatedPlaneDatum,
  deformFaceMesh,
  evaluateDeformedAxisPoint,
} from '../gdt/kinematics';
import { runSdtSimulation } from '../gdt/sdtSolver';
import type { AssemblyMate, DatumMap, DeformState, ToleranceSpec } from '../gdt/types';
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
    const planes = model.features.filter((f) => f.type === 'plane');
    const axes = model.features.filter((f) => f.type === 'axis' && f.derived);

    expect(cyls.length).toBeGreaterThanOrEqual(3);
    expect(planes.length).toBeGreaterThanOrEqual(3);
    expect(axes.length).toBe(cyls.length);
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



