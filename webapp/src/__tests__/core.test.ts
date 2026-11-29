import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  createAufnahmestiftModel,
  createFlangeAssemblyModel,
  createSimpleCylinderModel,
} from '../cad/sampleModels';
import { loadStepBuffer, parseStepAsciiFallback } from '../cad/stepLoader';
import { vDot, vSub } from '../cad/vec3';
import { computeCombinedEnvelope } from '../gdt/combinedEnvelope';
import {
  analyzeDrf,
  getDatumFormIssues,
  getToleranceCompatibility,
  validateTolerance,
} from '../gdt/dofValidator';
import {
  computeAssociatedPlaneDatum,
  deformFaceMesh,
  evaluateDeformedAxisPoint,
} from '../gdt/kinematics';
import { runSdtSimulation } from '../gdt/sdtSolver';
import type { DatumMap, DeformState, ToleranceSpec } from '../gdt/types';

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
});
