import type { CadFeature, CadModel, FaceMeshData, Vec3 } from './types';
import { buildDerivedAxes, computeModelBounds } from './featureClassifier';
import { vCross, vSub, vUnit } from './vec3';

function buildMeshFromTris(
  tris: Array<[Vec3, Vec3, Vec3]>,
  normalFn?: (p: Vec3, triN: Vec3) => Vec3,
): FaceMeshData {
  const pos: number[] = [];
  const nrm: number[] = [];
  const idx: number[] = [];
  const vMap = new Map<string, number>();

  for (const [a, b, c] of tris) {
    const triN = vUnit(vCross(vSub(b, a), vSub(c, a)));
    for (const p of [a, b, c]) {
      const n = normalFn ? vUnit(normalFn(p, triN)) : triN;
      const key = `${p[0].toFixed(4)},${p[1].toFixed(4)},${p[2].toFixed(4)}|${n[0].toFixed(3)},${n[1].toFixed(3)},${n[2].toFixed(3)}`;
      let vi = vMap.get(key);
      if (vi === undefined) {
        vi = pos.length / 3;
        vMap.set(key, vi);
        pos.push(p[0], p[1], p[2]);
        nrm.push(n[0], n[1], n[2]);
      }
      idx.push(vi);
    }
  }
  return {
    positions: new Float32Array(pos),
    normals: new Float32Array(nrm),
    indices: new Uint32Array(idx),
  };
}

function ringXY(cx: number, cy: number, r: number, z: number, segs: number): Vec3[] {
  const pts: Vec3[] = [];
  for (let i = 0; i < segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a), z]);
  }
  return pts;
}

function quadStrip(a: Vec3[], b: Vec3[], flip = false): Array<[Vec3, Vec3, Vec3]> {
  const tris: Array<[Vec3, Vec3, Vec3]> = [];
  const n = a.length;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    if (!flip) {
      tris.push([a[i], a[j], b[j]], [a[i], b[j], b[i]]);
    } else {
      tris.push([a[i], b[j], a[j]], [a[i], b[i], b[j]]);
    }
  }
  return tris;
}

function makeSubdividedDiskMesh(
  cx: number,
  cy: number,
  rIn: number,
  rOut: number,
  z: number,
  flip = false,
  segs = 40,
  radRings = 5,
): FaceMeshData {
  const tris: Array<[Vec3, Vec3, Vec3]> = [];
  const rings: Vec3[][] = [];
  if (rIn <= 1e-4) {
    const c: Vec3 = [cx, cy, z];
    for (let k = 1; k <= radRings; k++) rings.push(ringXY(cx, cy, (k / radRings) * rOut, z, segs));
    for (let i = 0; i < segs; i++) {
      const j = (i + 1) % segs;
      tris.push(flip ? [c, rings[0][j], rings[0][i]] : [c, rings[0][i], rings[0][j]]);
    }
    for (let k = 0; k < radRings - 1; k++) {
      tris.push(...quadStrip(rings[k], rings[k + 1], !flip));
    }
  } else {
    for (let k = 0; k <= radRings; k++) {
      const r = rIn + (k / radRings) * (rOut - rIn);
      rings.push(ringXY(cx, cy, r, z, segs));
    }
    for (let k = 0; k < radRings; k++) {
      tris.push(...quadStrip(rings[k], rings[k + 1], !flip));
    }
  }
  const n: Vec3 = flip ? [0, 0, -1] : [0, 0, 1];
  return buildMeshFromTris(tris, () => n);
}

function makeSubdividedCylinderMesh(
  cx: number,
  cy: number,
  r: number,
  z0: number,
  z1: number,
  internal = false,
  segs = 40,
  zRings = 10,
): FaceMeshData {
  const tris: Array<[Vec3, Vec3, Vec3]> = [];
  const rings: Vec3[][] = [];
  for (let k = 0; k <= zRings; k++) {
    rings.push(ringXY(cx, cy, r, z0 + (k / zRings) * (z1 - z0), segs));
  }
  for (let k = 0; k < zRings; k++) {
    tris.push(...quadStrip(rings[k], rings[k + 1], internal));
  }
  const sgn = internal ? -1 : 1;
  return buildMeshFromTris(tris, (p) => vUnit([sgn * (p[0] - cx), sgn * (p[1] - cy), 0]));
}

function makeSubdividedConeMesh(
  cx: number,
  cy: number,
  r0: number,
  z0: number,
  r1: number,
  z1: number,
  segs = 40,
  zRings = 6,
): FaceMeshData {
  const tris: Array<[Vec3, Vec3, Vec3]> = [];
  const rings: Vec3[][] = [];
  for (let k = 0; k <= zRings; k++) {
    const t = k / zRings;
    rings.push(ringXY(cx, cy, r0 + t * (r1 - r0), z0 + t * (z1 - z0), segs));
  }
  for (let k = 0; k < zRings; k++) {
    tris.push(...quadStrip(rings[k], rings[k + 1], false));
  }
  const dz = z1 - z0;
  const dr = r0 - r1;
  return buildMeshFromTris(tris, (p) => {
    const rx = p[0] - cx;
    const ry = p[1] - cy;
    const rl = Math.hypot(rx, ry) || 1;
    return vUnit([(rx / rl) * dz, (ry / rl) * dz, dr]);
  });
}

function makeCylinderFeature(
  id: string,
  name: string,
  partName: string,
  cx: number,
  cy: number,
  r: number,
  z0: number,
  z1: number,
  isInternal = false,
): CadFeature {
  const len = z1 - z0;
  const zMid = 0.5 * (z0 + z1);
  return {
    id,
    name,
    partName,
    type: 'cylinder',
    derived: false,
    parentId: null,
    selectable: true,
    origin: [cx, cy, zMid],
    axis: [0, 0, 1],
    radius: r,
    length: len,
    halfAngleDeg: null,
    isInternal,
    area: 2 * Math.PI * r * len,
    bbox: [cx - r, cy - r, z0, cx + r, cy + r, z1],
    axialMin: -0.5 * len,
    axialMax: 0.5 * len,
    mesh: makeSubdividedCylinderMesh(cx, cy, r, z0, z1, isInternal),
  };
}

function makePlaneDiskFeature(
  id: string,
  name: string,
  partName: string,
  cx: number,
  cy: number,
  rIn: number,
  rOut: number,
  z: number,
  flip = false,
): CadFeature {
  return {
    id,
    name,
    partName,
    type: 'plane',
    derived: false,
    parentId: null,
    selectable: true,
    origin: [cx, cy, z],
    axis: flip ? [0, 0, -1] : [0, 0, 1],
    radius: rOut,
    length: null,
    halfAngleDeg: null,
    isInternal: false,
    area: Math.PI * (rOut * rOut - rIn * rIn),
    bbox: [cx - rOut, cy - rOut, z, cx + rOut, cy + rOut, z],
    axialMin: 0,
    axialMax: 0,
    mesh: makeSubdividedDiskMesh(cx, cy, rIn, rOut, z, flip),
  };
}

function makeConeFeature(
  id: string,
  name: string,
  partName: string,
  cx: number,
  cy: number,
  r0: number,
  z0: number,
  r1: number,
  z1: number,
): CadFeature {
  const len = z1 - z0;
  const halfAngleDeg = (Math.atan2(Math.abs(r0 - r1), Math.abs(len)) * 180) / Math.PI;
  const rMax = Math.max(r0, r1);
  return {
    id,
    name,
    partName,
    type: 'cone',
    derived: false,
    parentId: null,
    selectable: true,
    origin: [cx, cy, 0.5 * (z0 + z1)],
    axis: [0, 0, 1],
    radius: rMax,
    length: len,
    halfAngleDeg,
    isInternal: false,
    area: Math.PI * (r0 + r1) * Math.hypot(r0 - r1, len),
    bbox: [cx - rMax, cy - rMax, z0, cx + rMax, cy + rMax, z1],
    axialMin: -0.5 * len,
    axialMax: 0.5 * len,
    mesh: makeSubdividedConeMesh(cx, cy, r0, z0, r1, z1),
  };
}

function finalizeModel(
  id: string,
  name: string,
  integral: CadFeature[],
): CadModel {
  const axes = buildDerivedAxes(integral);
  const features = [...integral, ...axes];
  const partNames = [...new Set(integral.map((f) => f.partName))];
  const { bbox, center, diag } = computeModelBounds(features);
  return { id, name, source: 'builtin', partNames, features, bbox, center, diag };
}

export function createSimpleCylinderModel(): CadModel {
  const part = 'Zylinder';
  const integral: CadFeature[] = [
    makeCylinderFeature('F001', 'F001 – Zylinder (⌀20,0, L=40,0)', part, 0, 0, 10, 0, 40, false),
    makePlaneDiskFeature('F002', 'F002 – Ebene oben (Z=40,0)', part, 0, 0, 0, 10, 40, false),
    makePlaneDiskFeature('F003', 'F003 – Ebene unten (Z=0,0)', part, 0, 0, 0, 10, 0, true),
  ];
  return finalizeModel('zylinder', 'einfacher_zylinder.step (⌀20 × 40 mm)', integral);
}

export function createAufnahmestiftModel(): CadModel {
  const part = 'Aufnahmestift';
  const integral: CadFeature[] = [
    makePlaneDiskFeature('F001', 'F001 – Flansch-Unterseite (Z=0,0)', part, 0, 0, 4, 16, 0, true),
    makeCylinderFeature('F002', 'F002 – Flansch-Mantel (⌀32,0, L=8,0)', part, 0, 0, 16, 0, 8, false),
    makePlaneDiskFeature('F003', 'F003 – Flansch-Schulter (Z=8,0)', part, 0, 0, 10, 16, 8, false),
    makeCylinderFeature('F004', 'F004 – Hauptzapfen (⌀20,0, L=24,0)', part, 0, 0, 10, 8, 32, false),
    makeConeFeature('F005', 'F005 – Übergangsfase 45° (L=3,0)', part, 0, 0, 10, 32, 7, 35),
    makeCylinderFeature('F006', 'F006 – Führungszapfen (⌀14,0, L=15,0)', part, 0, 0, 7, 35, 50, false),
    makePlaneDiskFeature('F007', 'F007 – Stirnfläche oben (Z=50,0)', part, 0, 0, 4, 7, 50, false),
    makeCylinderFeature('F008', 'F008 – Durchgangsbohrung (⌀8,0, L=50,0)', part, 0, 0, 4, 0, 50, true),
  ];
  return finalizeModel('aufnahmestift', 'aufnahmestift.step (Mehrflächen-Drehteil)', integral);
}

export function createFlangeAssemblyModel(): CadModel {
  const p1 = 'Bauteil 1 – Grundflansch';
  const p2 = 'Bauteil 2 – Führungsbuchse';
  const integral: CadFeature[] = [
    // Part 1: Base Flange (Z=0..10, outer R=22, center bore R=10)
    makePlaneDiskFeature('F001', 'F001 – Auflage unten (Z=0,0)', p1, 0, 0, 10, 22, 0, true),
    makeCylinderFeature('F002', 'F002 – Flansch außen (⌀44,0, L=10,0)', p1, 0, 0, 22, 0, 10, false),
    makePlaneDiskFeature('F003', 'F003 – Passfläche Flansch (Z=10,0)', p1, 0, 0, 10, 22, 10, false),
    makeCylinderFeature('F004', 'F004 – Passbohrung Flansch (⌀20,0, L=10,0)', p1, 0, 0, 10, 0, 10, true),
    // Part 2: Guide Bushing seated on Z=10..42 (outer collar R=15 on Z=10..18, sleeve R=10 on Z=18..42, inner bore R=6)
    makePlaneDiskFeature('F005', 'F005 – Buchsen-Bund unten (Z=10,0)', p2, 0, 0, 6, 15, 10.05, true),
    makeCylinderFeature('F006', 'F006 – Buchsen-Bund außen (⌀30,0, L=8,0)', p2, 0, 0, 15, 10.05, 18, false),
    makePlaneDiskFeature('F007', 'F007 – Buchsen-Absatz (Z=18,0)', p2, 0, 0, 10, 15, 18, false),
    makeCylinderFeature('F008', 'F008 – Buchsen-Schaft (⌀20,0, L=24,0)', p2, 0, 0, 10, 18, 42, false),
    makePlaneDiskFeature('F009', 'F009 – Buchsen-Stirn oben (Z=42,0)', p2, 0, 0, 6, 10, 42, false),
    makeCylinderFeature('F010', 'F010 – Führungsbohrung (⌀12,0, L=32,0)', p2, 0, 0, 6, 10.05, 42, true),
  ];
  return finalizeModel('flansch_baugruppe', 'flansch_baugruppe.step (2 Bauteile)', integral);
}

export const BUILTIN_MODELS: Array<{ id: string; label: string; create: () => CadModel }> = [
  { id: 'zylinder', label: 'Einfacher Zylinder (⌀20 × 40)', create: createSimpleCylinderModel },
  { id: 'aufnahmestift', label: 'Aufnahmestift (Koaxial + Fase)', create: createAufnahmestiftModel },
  { id: 'flansch_baugruppe', label: 'Flansch + Buchse (2 Bauteile)', create: createFlangeAssemblyModel },
];
