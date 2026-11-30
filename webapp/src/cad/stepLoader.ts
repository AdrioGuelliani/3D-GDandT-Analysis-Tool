import type { OcctModule } from 'occt-import-js';
import type { CadFeature, CadModel, FaceMeshData, Vec3 } from './types';
import {
  buildDerivedAxes,
  classifyBrepFace,
  computeModelBounds,
  extractSubMesh,
  mergeSplitCylindersAndFilterFillets,
  subdivideFeatureMesh,
} from './featureClassifier';
import { canonicalAxis, orthoBasis, vAdd, vCross, vDot, vScale, vSub, vUnit } from './vec3';

let occtPromise: Promise<OcctModule> | null = null;

async function getOcct(): Promise<OcctModule> {
  if (!occtPromise) {
    occtPromise = (async () => {
      const mod = await import('occt-import-js');
      const factory = mod.default;
      const isBrowser = typeof window !== 'undefined';
      return factory(
        isBrowser
          ? {
              locateFile: (file: string) => `./${file}`,
            }
          : undefined,
      );
    })();
  }
  return occtPromise;
}

/**
 * Load any ISO 10303-21 STEP file (`.step` / `.stp`) into a classified CadModel.
 * Uses OpenCascade-WASM (`occt-import-js`) as primary engine; falls back cleanly to
 * the built-in pure-TypeScript STEP ASCII parser if WASM is blocked by an iframe CSP.
 */
export async function loadStepBuffer(
  buffer: Uint8Array,
  fileName: string,
): Promise<CadModel> {
  const isSingleFilePreview =
    typeof __SINGLEFILE_PREVIEW__ !== 'undefined' && __SINGLEFILE_PREVIEW__;
  let wasmUnavailable = isSingleFilePreview;

  if (!isSingleFilePreview) {
    try {
      const occt = await getOcct();
      const res = occt.ReadStepFile(buffer, {
        linearUnit: 'millimeter',
        linearDeflectionType: 'bounding_box_ratio',
        linearDeflection: 0.0025,
        angularDeflection: 0.25,
      });
      if (res && res.success && res.meshes && res.meshes.length > 0) {
        return buildModelFromOcctResult(res, fileName);
      }
    } catch (err) {
      wasmUnavailable = true;
      console.warn('OpenCascade-WASM nicht verfügbar – verwende STEP-ASCII-Fallback:', err);
    }
  }

  // Fallback: pure-TS STEP ASCII parser (handles analytic planes/cylinders/cones in CSP sandboxes)
  const text = new TextDecoder('utf-8').decode(buffer);
  const asciiModel = parseStepAsciiFallback(text, fileName);
  if (asciiModel.features.length > 0) {
    return asciiModel;
  }
  if (wasmUnavailable) {
    throw new Error(
      `STEP-Datei „${fileName}“ konnte im Einzeldatei-Fallback nicht gelesen werden. Für komplexe Freiform-STEP-Dateien bitte die GitHub-Pages-App oder lokale Vite-Version (mit OpenCascade-WASM) öffnen.`,
    );
  }
  throw new Error(
    `STEP-Datei „${fileName}“ enthält keine gültige oder lesbare 3D-Geometrie (ISO 10303-21).`,
  );
}

function formatFeatureNameWithId(id: string, feat: CadFeature): string {
  const fmt1 = (v: number) => v.toFixed(1).replace('.', ',');
  if (feat.type === 'freeform') {
    return `${id} – Verrundung / Freiform`;
  }
  if (feat.type === 'cylinder' && feat.radius !== null && feat.length !== null) {
    const kindLbl = feat.isInternal ? 'Bohrung' : 'Zylinder';
    return `${id} – ${kindLbl} (⌀${fmt1(2 * feat.radius)}, L=${fmt1(feat.length)})`;
  }
  const dashIdx = feat.name.indexOf(' – ');
  return dashIdx >= 0 ? `${id}${feat.name.slice(dashIdx)}` : `${id} – ${feat.name}`;
}

function buildModelFromOcctResult(
  res: { meshes: Array<{
    name?: string;
    color?: [number, number, number] | number[] | null;
    attributes: {
      position: { array: Float32Array | number[] };
      normal?: { array: Float32Array | number[] };
    };
    index: { array: Uint32Array | number[] };
    brep_faces?: Array<{ first: number; last: number }>;
  }> },
  fileName: string,
): CadModel {
  const integral: CadFeature[] = [];
  let faceNum = 1;
  const partNames: string[] = [];
  const rawPartColors: Record<string, number> = {};

  // Count occurrences of raw mesh names so repeated assembly instances (e.g. 3× nut) stay distinct
  const baseNames = res.meshes.map((mesh, meshIdx) => {
    const rawName = (mesh.name || '').trim();
    return rawName && !rawName.startsWith('Open CASCADE')
      ? rawName
      : res.meshes.length > 1
        ? `Bauteil ${meshIdx + 1}`
        : fileName.replace(/\.(step|stp)$/i, '');
  });
  const totalNameCounts = new Map<string, number>();
  for (const bn of baseNames) totalNameCounts.set(bn, (totalNameCounts.get(bn) ?? 0) + 1);
  const seenNameCounts = new Map<string, number>();

  res.meshes.forEach((mesh, meshIdx) => {
    const baseName = baseNames[meshIdx];
    const totalForName = totalNameCounts.get(baseName) ?? 1;
    const instIdx = (seenNameCounts.get(baseName) ?? 0) + 1;
    seenNameCounts.set(baseName, instIdx);
    const partName = totalForName > 1 ? `${baseName} #${instIdx}` : baseName;
    if (!partNames.includes(partName)) partNames.push(partName);

    if (Array.isArray(mesh.color) && mesh.color.length >= 3) {
      const [cr, cg, cb] = mesh.color;
      if (Number.isFinite(cr) && Number.isFinite(cg) && Number.isFinite(cb)) {
        const scale = cr <= 1 && cg <= 1 && cb <= 1 ? 255 : 1;
        const r = Math.max(0, Math.min(255, Math.round(cr * scale)));
        const g = Math.max(0, Math.min(255, Math.round(cg * scale)));
        const b = Math.max(0, Math.min(255, Math.round(cb * scale)));
        // Skip near-black or near-white unstyled defaults
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        if (lum > 36 && lum < 238) {
          rawPartColors[partName] = (r << 16) | (g << 8) | b;
        }
      }
    }

    const posArr = mesh.attributes.position.array;
    const normArr = mesh.attributes.normal?.array;
    const idxArr = mesh.index.array;
    const totalTris = Math.floor(idxArr.length / 3);
    const faces =
      mesh.brep_faces && mesh.brep_faces.length > 0
        ? mesh.brep_faces
        : [{ first: 0, last: Math.max(0, totalTris - 1) }];

    const solidRaw: CadFeature[] = [];
    for (const bf of faces) {
      if (bf.last < bf.first) continue;
      const subMesh = extractSubMesh(posArr, normArr, idxArr, bf.first, bf.last);
      if (subMesh.indices.length < 3) continue;
      solidRaw.push(classifyBrepFace('TMP', partName, subMesh, { allowSubArcs: true }));
    }

    const solidUnified = mergeSplitCylindersAndFilterFillets(solidRaw);
    for (const feat of solidUnified) {
      const fid = `F${String(faceNum++).padStart(3, '0')}`;
      feat.id = fid;
      feat.name = formatFeatureNameWithId(fid, feat);
      subdivideFeatureMesh(feat);
      integral.push(feat);
    }
  });

  // Only adopt native STEP colors when the assembly actually carries >= 2 distinct colors
  const distinctCols = new Set(Object.values(rawPartColors));
  const partColors = distinctCols.size >= 2 ? rawPartColors : undefined;

  const axes = buildDerivedAxes(integral);
  const features = [...integral, ...axes];
  const { bbox, center, diag } = computeModelBounds(features);
  return {
    id: `step_${Date.now()}`,
    name: fileName,
    source: 'step-wasm',
    partNames: partNames.length ? partNames : [fileName],
    partColors,
    features,
    bbox,
    center,
    diag,
  };
}

/**
 * Lightweight pure-TypeScript ISO 10303-21 STEP ASCII parser for sandboxed previews where
 * external WASM fetch is blocked. Reconstructs analytic PLANEs and CYLINDRICAL_SURFACEs
 * directly from STEP entities (`ADVANCED_FACE`, `AXIS2_PLACEMENT_3D`, `CARTESIAN_POINT`).
 */
export function parseStepAsciiFallback(stepText: string, fileName: string): CadModel {
  const entities = new Map<number, { type: string; args: string }>();
  const clean = stepText.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\r?\n/g, ' ');
  const re = /#(\d+)\s*=\s*([A-Z0-9_]+)\s*\(([^;]*)\)\s*;/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(clean)) !== null) {
    entities.set(Number(m[1]), { type: m[2], args: m[3] });
  }

  const getPoint = (id: number): Vec3 | null => {
    const e = entities.get(id);
    if (!e || (e.type !== 'CARTESIAN_POINT' && e.type !== 'DIRECTION')) return null;
    const nums = e.args.match(/[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g);
    if (!nums || nums.length < 3) return null;
    return [Number(nums[0]), Number(nums[1]), Number(nums[2])];
  };

  const getRefs = (args: string): number[] =>
    [...args.matchAll(/#(\d+)/g)].map((r) => Number(r[1]));

  const getAxis2 = (id: number): { origin: Vec3; axis: Vec3 } | null => {
    const e = entities.get(id);
    if (!e || e.type !== 'AXIS2_PLACEMENT_3D') return null;
    const refs = getRefs(e.args);
    const origin = getPoint(refs[0]);
    const axis = refs[1] ? getPoint(refs[1]) : ([0, 0, 1] as Vec3);
    if (!origin || !axis) return null;
    return { origin, axis: vUnit(axis) };
  };

  // Collect all vertex points on a face by traversing FACE_BOUND -> EDGE_LOOP -> ORIENTED_EDGE -> EDGE_CURVE -> VERTEX_POINT
  const collectFacePoints = (boundRefs: number[]): Vec3[] => {
    const pts: Vec3[] = [];
    for (const bId of boundRefs) {
      const bound = entities.get(bId);
      if (!bound) continue;
      for (const loopId of getRefs(bound.args)) {
        const loop = entities.get(loopId);
        if (!loop) continue;
        for (const oeId of getRefs(loop.args)) {
          const oe = entities.get(oeId);
          if (!oe) continue;
          const ecId = getRefs(oe.args)[0];
          const ec = entities.get(ecId);
          if (!ec) continue;
          const ecRefs = getRefs(ec.args);
          for (const vpId of ecRefs.slice(0, 2)) {
            const vp = entities.get(vpId);
            if (!vp || vp.type !== 'VERTEX_POINT') continue;
            const p = getPoint(getRefs(vp.args)[0]);
            if (p) pts.push(p);
          }
          // Also check CIRCLE (directly or wrapped inside SURFACE_CURVE) if edge curve is circular
          if (ecRefs[2]) {
            let curve = entities.get(ecRefs[2]);
            if (curve && curve.type === 'SURFACE_CURVE') {
              const scRefs = getRefs(curve.args);
              if (scRefs[0]) curve = entities.get(scRefs[0]);
            }
            if (curve && curve.type === 'CIRCLE') {
              const cRefs = getRefs(curve.args);
              const ax = getAxis2(cRefs[0]);
              const rMatch = curve.args.match(/,\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$/);
              if (ax && rMatch) {
                const r = Number(rMatch[1]);
                const [e1, e2] = orthoBasis(ax.axis);
                for (let k = 0; k < 16; k++) {
                  const a = (k / 16) * Math.PI * 2;
                  pts.push(
                    vAdd(
                      ax.origin,
                      vAdd(vScale(e1, r * Math.cos(a)), vScale(e2, r * Math.sin(a))),
                    ),
                  );
                }
              }
            }
          }
        }
      }
    }
    return pts;
  };

  const partName = fileName.replace(/\.(step|stp)$/i, '');
  const integral: CadFeature[] = [];
  let fIdx = 1;

  for (const [, ent] of entities) {
    if (ent.type !== 'ADVANCED_FACE') continue;
    const refs = getRefs(ent.args);
    if (refs.length < 2) continue;
    const surfRef = refs[refs.length - 1];
    const boundRefs = refs.slice(0, -1);
    const surf = entities.get(surfRef);
    if (!surf) continue;
    const sameSense = !ent.args.includes('.F.');
    const pts = collectFacePoints(boundRefs);
    if (pts.length < 3) continue;

    if (surf.type === 'CYLINDRICAL_SURFACE') {
      const sRefs = getRefs(surf.args);
      const ax = getAxis2(sRefs[0]);
      const rMatch = surf.args.match(/,\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$/);
      if (!ax || !rMatch) continue;
      const R = Number(rMatch[1]);
      const axis = canonicalAxis(ax.axis);
      const [e1, e2] = orthoBasis(axis);
      let zMin = Infinity,
        zMax = -Infinity;
      for (const p of pts) {
        const z = vDot(vSub(p, ax.origin), axis);
        if (z < zMin) zMin = z;
        if (z > zMax) zMax = z;
      }
      const len = Math.max(0.5, zMax - zMin);
      const zMid = 0.5 * (zMin + zMax);
      const origin = vAdd(ax.origin, vScale(axis, zMid));
      const mesh = buildCylinderMeshGeneral(origin, e1, e2, axis, R, -0.5 * len, 0.5 * len, !sameSense);
      const fid = `F${String(fIdx++).padStart(3, '0')}`;
      integral.push(classifyBrepFace(fid, partName, mesh));
    } else if (surf.type === 'CONICAL_SURFACE') {
      const sRefs = getRefs(surf.args);
      const ax = getAxis2(sRefs[0]);
      if (!ax) continue;
      const axis = canonicalAxis(ax.axis);
      const [e1, e2] = orthoBasis(axis);
      let zMin = Infinity,
        zMax = -Infinity;
      for (const p of pts) {
        const z = vDot(vSub(p, ax.origin), axis);
        if (z < zMin) zMin = z;
        if (z > zMax) zMax = z;
      }
      const len = zMax - zMin;
      if (len < 0.15) continue;
      // Compute radii near zMin and zMax
      let r0Sum = 0, r0Cnt = 0, r1Sum = 0, r1Cnt = 0;
      for (const p of pts) {
        const rel = vSub(p, ax.origin);
        const z = vDot(rel, axis);
        const rad = Math.hypot(vDot(rel, e1), vDot(rel, e2));
        if (Math.abs(z - zMin) < len * 0.25) { r0Sum += rad; r0Cnt++; }
        if (Math.abs(z - zMax) < len * 0.25) { r1Sum += rad; r1Cnt++; }
      }
      const r0 = r0Cnt > 0 ? r0Sum / r0Cnt : 1;
      const r1 = r1Cnt > 0 ? r1Sum / r1Cnt : 1;
      const zMid = 0.5 * (zMin + zMax);
      const origin = vAdd(ax.origin, vScale(axis, zMid));
      const mesh = buildConeMeshGeneral(origin, e1, e2, axis, r0, r1, -0.5 * len, 0.5 * len);
      const fid = `F${String(fIdx++).padStart(3, '0')}`;
      integral.push(classifyBrepFace(fid, partName, mesh));
    } else if (surf.type === 'PLANE') {
      const ax = getAxis2(getRefs(surf.args)[0]);
      if (!ax) continue;
      const n: Vec3 = sameSense ? ax.axis : [-ax.axis[0], -ax.axis[1], -ax.axis[2]];
      const [e1, e2] = orthoBasis(n);
      let cx = 0,
        cy = 0,
        cz = 0;
      for (const p of pts) {
        cx += p[0];
        cy += p[1];
        cz += p[2];
      }
      const center: Vec3 = [cx / pts.length, cy / pts.length, cz / pts.length];
      let maxR = 1;
      for (const p of pts) {
        const rel = vSub(p, center);
        const rad = Math.hypot(vDot(rel, e1), vDot(rel, e2));
        if (rad > maxR) maxR = rad;
      }
      const mesh = buildDiskMeshGeneral(center, e1, e2, n, maxR);
      const fid = `F${String(fIdx++).padStart(3, '0')}`;
      integral.push(classifyBrepFace(fid, partName, mesh));
    }
  }

  const axes = buildDerivedAxes(integral);
  const features = [...integral, ...axes];
  const { bbox, center, diag } = computeModelBounds(features);
  return {
    id: `step_ascii_${Date.now()}`,
    name: fileName,
    source: 'step-ascii',
    partNames: [partName],
    features,
    bbox,
    center,
    diag,
  };
}

function buildCylinderMeshGeneral(
  origin: Vec3,
  e1: Vec3,
  e2: Vec3,
  axis: Vec3,
  r: number,
  zMin: number,
  zMax: number,
  internal: boolean,
  segs = 36,
  zRings = 8,
): FaceMeshData {
  const pos: number[] = [];
  const nrm: number[] = [];
  const idx: number[] = [];
  const sgn = internal ? -1 : 1;
  for (let k = 0; k <= zRings; k++) {
    const z = zMin + (k / zRings) * (zMax - zMin);
    const cz = vAdd(origin, vScale(axis, z));
    for (let i = 0; i < segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      const radDir = vAdd(vScale(e1, Math.cos(a)), vScale(e2, Math.sin(a)));
      const p = vAdd(cz, vScale(radDir, r));
      pos.push(p[0], p[1], p[2]);
      nrm.push(sgn * radDir[0], sgn * radDir[1], sgn * radDir[2]);
    }
  }
  for (let k = 0; k < zRings; k++) {
    for (let i = 0; i < segs; i++) {
      const j = (i + 1) % segs;
      const a0 = k * segs + i;
      const a1 = k * segs + j;
      const b0 = (k + 1) * segs + i;
      const b1 = (k + 1) * segs + j;
      if (!internal) {
        idx.push(a0, a1, b1, a0, b1, b0);
      } else {
        idx.push(a0, b1, a1, a0, b0, b1);
      }
    }
  }
  return { positions: new Float32Array(pos), normals: new Float32Array(nrm), indices: new Uint32Array(idx) };
}

function buildDiskMeshGeneral(
  origin: Vec3,
  e1: Vec3,
  e2: Vec3,
  normal: Vec3,
  rMax: number,
  segs = 36,
  radRings = 4,
): FaceMeshData {
  const pos: number[] = [origin[0], origin[1], origin[2]];
  const nrm: number[] = [normal[0], normal[1], normal[2]];
  const idx: number[] = [];
  for (let k = 1; k <= radRings; k++) {
    const r = (k / radRings) * rMax;
    for (let i = 0; i < segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      const p = vAdd(origin, vAdd(vScale(e1, r * Math.cos(a)), vScale(e2, r * Math.sin(a))));
      pos.push(p[0], p[1], p[2]);
      nrm.push(normal[0], normal[1], normal[2]);
    }
  }
  // Ensure winding agrees with `normal`
  const sample0: Vec3 = [pos[3], pos[4], pos[5]];
  const sample1: Vec3 = [pos[6], pos[7], pos[8]];
  const flip = vDot(vCross(vSub(sample0, origin), vSub(sample1, origin)), normal) < 0;

  for (let i = 0; i < segs; i++) {
    const j = (i + 1) % segs;
    if (!flip) idx.push(0, 1 + i, 1 + j);
    else idx.push(0, 1 + j, 1 + i);
  }
  for (let k = 0; k < radRings - 1; k++) {
    const r0 = 1 + k * segs;
    const r1 = 1 + (k + 1) * segs;
    for (let i = 0; i < segs; i++) {
      const j = (i + 1) % segs;
      if (!flip) idx.push(r0 + i, r1 + i, r1 + j, r0 + i, r1 + j, r0 + j);
      else idx.push(r0 + i, r1 + j, r1 + i, r0 + i, r0 + j, r1 + j);
    }
  }
  return { positions: new Float32Array(pos), normals: new Float32Array(nrm), indices: new Uint32Array(idx) };
}

function buildConeMeshGeneral(
  origin: Vec3,
  e1: Vec3,
  e2: Vec3,
  axis: Vec3,
  r0: number,
  r1: number,
  zMin: number,
  zMax: number,
  segs = 36,
  zRings = 6,
): FaceMeshData {
  const pos: number[] = [];
  const nrm: number[] = [];
  const idx: number[] = [];
  const dz = zMax - zMin;
  const dr = r0 - r1;
  for (let k = 0; k <= zRings; k++) {
    const t = k / zRings;
    const z = zMin + t * dz;
    const r = r0 + t * (r1 - r0);
    const cz = vAdd(origin, vScale(axis, z));
    for (let i = 0; i < segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      const radDir = vAdd(vScale(e1, Math.cos(a)), vScale(e2, Math.sin(a)));
      const p = vAdd(cz, vScale(radDir, r));
      const n = vUnit(vAdd(vScale(radDir, dz), vScale(axis, dr)));
      pos.push(p[0], p[1], p[2]);
      nrm.push(n[0], n[1], n[2]);
    }
  }
  for (let k = 0; k < zRings; k++) {
    for (let i = 0; i < segs; i++) {
      const j = (i + 1) % segs;
      const a0 = k * segs + i;
      const a1 = k * segs + j;
      const b0 = (k + 1) * segs + i;
      const b1 = (k + 1) * segs + j;
      idx.push(a0, a1, b1, a0, b1, b0);
    }
  }
  return { positions: new Float32Array(pos), normals: new Float32Array(nrm), indices: new Uint32Array(idx) };
}
