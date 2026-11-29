import type { BBox, CadFeature, FaceMeshData, Vec3 } from './types';
import {
  canonicalAxis,
  eigenSym3x3,
  orthoBasis,
  solveLinearSystem,
  vAdd,
  vCross,
  vDot,
  vNorm,
  vScale,
  vSub,
  vUnit,
} from './vec3';

function fmt1(v: number): string {
  return v.toFixed(1).replace('.', ',');
}

function computeMeshBBox(positions: Float32Array): BBox {
  let x0 = Infinity,
    y0 = Infinity,
    z0 = Infinity;
  let x1 = -Infinity,
    y1 = -Infinity,
    z1 = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i];
    const y = positions[i + 1];
    const z = positions[i + 2];
    if (x < x0) x0 = x;
    if (y < y0) y0 = y;
    if (z < z0) z0 = z;
    if (x > x1) x1 = x;
    if (y > y1) y1 = y;
    if (z > z1) z1 = z;
  }
  return [x0, y0, z0, x1, y1, z1];
}

/** Extract a standalone indexed FaceMeshData for triangles [firstTri..lastTri]. */
export function extractSubMesh(
  posArr: Float32Array | number[],
  normArr: Float32Array | number[] | undefined,
  idxArr: Uint32Array | number[],
  firstTri: number,
  lastTri: number,
): FaceMeshData {
  const map = new Map<number, number>();
  const outPos: number[] = [];
  const outNorm: number[] = [];
  const outIdx: number[] = [];

  for (let t = firstTri; t <= lastTri; t++) {
    const base = t * 3;
    const i0 = idxArr[base];
    const i1 = idxArr[base + 1];
    const i2 = idxArr[base + 2];
    if (i0 === undefined || i1 === undefined || i2 === undefined) continue;

    // Fallback geometric triangle normal when vertex normals are absent
    let fallbackN: Vec3 = [0, 0, 1];
    if (!normArr) {
      const p0: Vec3 = [posArr[i0 * 3], posArr[i0 * 3 + 1], posArr[i0 * 3 + 2]];
      const p1: Vec3 = [posArr[i1 * 3], posArr[i1 * 3 + 1], posArr[i1 * 3 + 2]];
      const p2: Vec3 = [posArr[i2 * 3], posArr[i2 * 3 + 1], posArr[i2 * 3 + 2]];
      fallbackN = vUnit(vCross(vSub(p1, p0), vSub(p2, p0)));
    }

    for (const origIdx of [i0, i1, i2]) {
      let localIdx = map.get(origIdx);
      if (localIdx === undefined) {
        localIdx = outPos.length / 3;
        map.set(origIdx, localIdx);
        outPos.push(posArr[origIdx * 3], posArr[origIdx * 3 + 1], posArr[origIdx * 3 + 2]);
        if (normArr) {
          const n = vUnit([normArr[origIdx * 3], normArr[origIdx * 3 + 1], normArr[origIdx * 3 + 2]]);
          outNorm.push(n[0], n[1], n[2]);
        } else {
          outNorm.push(fallbackN[0], fallbackN[1], fallbackN[2]);
        }
      }
      outIdx.push(localIdx);
    }
  }

  return {
    positions: new Float32Array(outPos),
    normals: new Float32Array(outNorm),
    indices: new Uint32Array(outIdx),
  };
}

/**
 * Analytically classify a single B-Rep face mesh into Plane, Cylinder, Cone, Sphere, or Freeform
 * using exact vertex positions + normals from OpenCascade-WASM (occt-import-js).
 */
export function classifyBrepFace(
  id: string,
  partName: string,
  mesh: FaceMeshData,
): CadFeature {
  const pos = mesh.positions;
  const nrm = mesh.normals;
  const idx = mesh.indices;
  const nVerts = pos.length / 3;
  const nTris = idx.length / 3;
  const bbox = computeMeshBBox(pos);
  const diag = Math.hypot(bbox[3] - bbox[0], bbox[4] - bbox[1], bbox[5] - bbox[2]) || 1;

  // Area-weighted centroid & mean triangle normal
  let totalArea = 0;
  let cx = 0,
    cy = 0,
    cz = 0;
  let nxSum = 0,
    nySum = 0,
    nzSum = 0;
  const triNormals: Vec3[] = [];

  for (let t = 0; t < nTris; t++) {
    const i0 = idx[t * 3] * 3;
    const i1 = idx[t * 3 + 1] * 3;
    const i2 = idx[t * 3 + 2] * 3;
    const p0: Vec3 = [pos[i0], pos[i0 + 1], pos[i0 + 2]];
    const p1: Vec3 = [pos[i1], pos[i1 + 1], pos[i1 + 2]];
    const p2: Vec3 = [pos[i2], pos[i2 + 1], pos[i2 + 2]];
    const cr = vCross(vSub(p1, p0), vSub(p2, p0));
    const dblA = vNorm(cr);
    if (dblA < 1e-10) continue;
    const a = 0.5 * dblA;
    const tn = vScale(cr, 1 / dblA);
    triNormals.push(tn);
    totalArea += a;
    cx += a * ((p0[0] + p1[0] + p2[0]) / 3);
    cy += a * ((p0[1] + p1[1] + p2[1]) / 3);
    cz += a * ((p0[2] + p1[2] + p2[2]) / 3);
    nxSum += a * tn[0];
    nySum += a * tn[1];
    nzSum += a * tn[2];
  }

  const centroid: Vec3 =
    totalArea > 1e-10
      ? [cx / totalArea, cy / totalArea, cz / totalArea]
      : [(bbox[0] + bbox[3]) / 2, (bbox[1] + bbox[4]) / 2, (bbox[2] + bbox[5]) / 2];

  // --- 1. PLANE TEST ---
  const meanNLen = Math.hypot(nxSum, nySum, nzSum);
  if (meanNLen > 1e-8 && triNormals.length > 0) {
    const nBar: Vec3 = [nxSum / meanNLen, nySum / meanNLen, nzSum / meanNLen];
    let minDot = 1;
    for (const tn of triNormals) {
      const d = vDot(tn, nBar);
      if (d < minDot) minDot = d;
    }
    let maxPlaneDist = 0;
    let maxExtentR = 0;
    for (let i = 0; i < nVerts; i++) {
      const p: Vec3 = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
      const rel = vSub(p, centroid);
      const perp = vDot(rel, nBar);
      if (Math.abs(perp) > maxPlaneDist) maxPlaneDist = Math.abs(perp);
      const inPlane = vSub(rel, vScale(nBar, perp));
      const r = vNorm(inPlane);
      if (r > maxExtentR) maxExtentR = r;
    }
    if (minDot > 0.996 && maxPlaneDist < Math.max(0.02, 0.0025 * diag)) {
      const posLabel =
        Math.abs(nBar[2]) > 0.95
          ? `Z=${fmt1(centroid[2])}`
          : Math.abs(nBar[1]) > 0.95
            ? `Y=${fmt1(centroid[1])}`
            : Math.abs(nBar[0]) > 0.95
              ? `X=${fmt1(centroid[0])}`
              : `A=${fmt1(totalArea)} mm²`;
      return {
        id,
        name: `${id} – Ebene (${posLabel})`,
        partName,
        type: 'plane',
        derived: false,
        parentId: null,
        selectable: true,
        origin: centroid,
        axis: nBar,
        radius: Math.max(1.0, maxExtentR),
        length: null,
        halfAngleDeg: null,
        isInternal: false,
        area: totalArea,
        bbox,
        axialMin: 0,
        axialMax: 0,
        mesh,
      };
    }
  }

  // Gather vertex positions & normals for curved surface fits
  const verts: Vec3[] = [];
  const vNorms: Vec3[] = [];
  for (let i = 0; i < nVerts; i++) {
    verts.push([pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]]);
    vNorms.push(vUnit([nrm[i * 3], nrm[i * 3 + 1], nrm[i * 3 + 2]]));
  }

  // Uncentered normal covariance C = mean(n_i * n_i^T) for Cylinder test
  let c00 = 0,
    c01 = 0,
    c02 = 0,
    c11 = 0,
    c12 = 0,
    c22 = 0;
  let mn0 = 0,
    mn1 = 0,
    mn2 = 0;
  for (const n of vNorms) {
    c00 += n[0] * n[0];
    c01 += n[0] * n[1];
    c02 += n[0] * n[2];
    c11 += n[1] * n[1];
    c12 += n[1] * n[2];
    c22 += n[2] * n[2];
    mn0 += n[0];
    mn1 += n[1];
    mn2 += n[2];
  }
  const invN = 1 / Math.max(1, nVerts);
  const eigRaw = eigenSym3x3(
    c00 * invN,
    c01 * invN,
    c02 * invN,
    c11 * invN,
    c12 * invN,
    c22 * invN,
  );

  // --- 2. CYLINDER TEST ---
  if (eigRaw[0].value < 0.004 && eigRaw[1].value > 0.005) {
    const axis = canonicalAxis(eigRaw[0].vector);
    let maxDotAxis = 0;
    for (const n of vNorms) {
      const d = Math.abs(vDot(n, axis));
      if (d > maxDotAxis) maxDotAxis = d;
    }
    if (maxDotAxis < 0.045) {
      const [e1, e2] = orthoBasis(axis);
      // Normal-ray least squares for 2D center (cu, cv) and signed radius sR:
      // u_i = cu + sR * nu_i,  v_i = cv + sR * nv_i
      let sumNu = 0,
        sumNv = 0,
        sumN2 = 0;
      let sumU = 0,
        sumV = 0,
        sumUN = 0;
      let zMin = Infinity,
        zMax = -Infinity;
      const uArr: number[] = [];
      const vArr: number[] = [];

      for (let i = 0; i < nVerts; i++) {
        const p = verts[i];
        const n = vNorms[i];
        const u = vDot(p, e1);
        const v = vDot(p, e2);
        const z = vDot(p, axis);
        const nu = vDot(n, e1);
        const nv = vDot(n, e2);
        uArr.push(u);
        vArr.push(v);
        if (z < zMin) zMin = z;
        if (z > zMax) zMax = z;
        sumNu += nu;
        sumNv += nv;
        sumN2 += nu * nu + nv * nv;
        sumU += u;
        sumV += v;
        sumUN += u * nu + v * nv;
      }

      const sol = solveLinearSystem(
        [
          [nVerts, 0, sumNu],
          [0, nVerts, sumNv],
          [sumNu, sumNv, sumN2],
        ],
        [sumU, sumV, sumUN],
      );

      if (sol) {
        const [cu, cv, signedR] = sol;
        const R = Math.abs(signedR);
        const isInternal = signedR < 0;
        const length = zMax - zMin;
        let sqErr = 0;
        const angs: number[] = [];
        for (let i = 0; i < nVerts; i++) {
          const du = uArr[i] - cu;
          const dv = vArr[i] - cv;
          const dr = Math.hypot(du, dv) - R;
          sqErr += dr * dr;
          angs.push(Math.atan2(dv, du));
        }
        const rmsR = Math.sqrt(sqErr * invN);
        // Estimate angular span to distinguish functional cylinders/holes from tiny blends
        angs.sort((a, b) => a - b);
        let maxGap = 0;
        for (let i = 0; i < angs.length; i++) {
          const next = i + 1 < angs.length ? angs[i + 1] : angs[0] + Math.PI * 2;
          const gap = next - angs[i];
          if (gap > maxGap) maxGap = gap;
        }
        const arcSpanDeg = ((Math.PI * 2 - maxGap) * 180) / Math.PI;

        if (
          R > 0.4 &&
          length > 0.25 &&
          rmsR < Math.max(0.035, 0.006 * R) &&
          (arcSpanDeg >= 100 || (R >= 1.2 && length >= 2.0))
        ) {
          const zMid = 0.5 * (zMin + zMax);
          const origin: Vec3 = vAdd(vAdd(vScale(e1, cu), vScale(e2, cv)), vScale(axis, zMid));
          const kindLbl = isInternal ? 'Bohrung' : 'Zylinder';
          return {
            id,
            name: `${id} – ${kindLbl} (⌀${fmt1(2 * R)}, L=${fmt1(length)})`,
            partName,
            type: 'cylinder',
            derived: false,
            parentId: null,
            selectable: true,
            origin,
            axis,
            radius: R,
            length,
            halfAngleDeg: null,
            isInternal,
            area: totalArea,
            bbox,
            axialMin: zMin - zMid,
            axialMax: zMax - zMid,
            mesh,
          };
        }
      }
    }
  }

  // --- 3. CONE TEST (centered normal covariance) ---
  const mN: Vec3 = [mn0 * invN, mn1 * invN, mn2 * invN];
  let cc00 = 0,
    cc01 = 0,
    cc02 = 0,
    cc11 = 0,
    cc12 = 0,
    cc22 = 0;
  for (const n of vNorms) {
    const dx = n[0] - mN[0];
    const dy = n[1] - mN[1];
    const dz = n[2] - mN[2];
    cc00 += dx * dx;
    cc01 += dx * dy;
    cc02 += dx * dz;
    cc11 += dy * dy;
    cc12 += dy * dz;
    cc22 += dz * dz;
  }
  const eigCen = eigenSym3x3(
    cc00 * invN,
    cc01 * invN,
    cc02 * invN,
    cc11 * invN,
    cc12 * invN,
    cc22 * invN,
  );
  if (eigCen[0].value < 0.002 && eigCen[1].value > 0.005) {
    const axis = canonicalAxis(eigCen[0].vector);
    let meanDot = 0;
    for (const n of vNorms) meanDot += vDot(n, axis);
    meanDot *= invN;
    let varDot = 0;
    for (const n of vNorms) {
      const dd = vDot(n, axis) - meanDot;
      varDot += dd * dd;
    }
    const stdDot = Math.sqrt(varDot * invN);
    const absSinAlpha = Math.abs(meanDot);
    if (stdDot < 0.025 && absSinAlpha > 0.04 && absSinAlpha < 0.992) {
      const halfAngleDeg = (Math.asin(Math.min(1, absSinAlpha)) * 180) / Math.PI;
      const [e1, e2] = orthoBasis(axis);
      let zMin = Infinity,
        zMax = -Infinity;
      let uSum = 0,
        vSum = 0;
      for (const p of verts) {
        const z = vDot(p, axis);
        if (z < zMin) zMin = z;
        if (z > zMax) zMax = z;
        uSum += vDot(p, e1);
        vSum += vDot(p, e2);
      }
      const length = zMax - zMin;
      const zMid = 0.5 * (zMin + zMax);
      const origin: Vec3 = vAdd(
        vAdd(vScale(e1, uSum * invN), vScale(e2, vSum * invN)),
        vScale(axis, zMid),
      );
      let maxR = 0;
      for (const p of verts) {
        const rel = vSub(p, origin);
        const rad = vNorm(vSub(rel, vScale(axis, vDot(rel, axis))));
        if (rad > maxR) maxR = rad;
      }
      if (length > 0.15 && maxR > 0.3) {
        return {
          id,
          name: `${id} – Kegel (${fmt1(halfAngleDeg)}°, L=${fmt1(length)})`,
          partName,
          type: 'cone',
          derived: false,
          parentId: null,
          selectable: true,
          origin,
          axis,
          radius: maxR,
          length,
          halfAngleDeg,
          isInternal: false,
          area: totalArea,
          bbox,
          axialMin: zMin - zMid,
          axialMax: zMax - zMid,
          mesh,
        };
      }
    }
  }

  // --- 4. SPHERE TEST (p_i = c + sR * n_i) ---
  if (eigRaw[0].value > 0.015) {
    let sn0 = 0,
      sn1 = 0,
      sn2 = 0,
      sn2Sum = 0;
    let sp0 = 0,
      sp1 = 0,
      sp2 = 0,
      spn = 0;
    for (let i = 0; i < nVerts; i++) {
      const p = verts[i];
      const n = vNorms[i];
      sn0 += n[0];
      sn1 += n[1];
      sn2 += n[2];
      sn2Sum += n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
      sp0 += p[0];
      sp1 += p[1];
      sp2 += p[2];
      spn += vDot(p, n);
    }
    const sol = solveLinearSystem(
      [
        [nVerts, 0, 0, sn0],
        [0, nVerts, 0, sn1],
        [0, 0, nVerts, sn2],
        [sn0, sn1, sn2, sn2Sum],
      ],
      [sp0, sp1, sp2, spn],
    );
    if (sol) {
      const center: Vec3 = [sol[0], sol[1], sol[2]];
      const R = Math.abs(sol[3]);
      let sqErr = 0;
      for (const p of verts) {
        const dr = vNorm(vSub(p, center)) - R;
        sqErr += dr * dr;
      }
      const rmsR = Math.sqrt(sqErr * invN);
      if (R > 0.5 && rmsR < Math.max(0.035, 0.006 * R)) {
        return {
          id,
          name: `${id} – Kugel (⌀${fmt1(2 * R)})`,
          partName,
          type: 'sphere',
          derived: false,
          parentId: null,
          selectable: true,
          origin: center,
          axis: [0, 0, 1],
          radius: R,
          length: null,
          halfAngleDeg: null,
          isInternal: sol[3] < 0,
          area: totalArea,
          bbox,
          axialMin: 0,
          axialMax: 0,
          mesh,
        };
      }
    }
  }

  // --- 5. FALLBACK: FREEFORM / FILLET / TORUS ---
  return {
    id,
    name: `${id} – Verrundung / Freiform`,
    partName,
    type: 'freeform',
    derived: false,
    parentId: null,
    selectable: false,
    origin: centroid,
    axis: [0, 0, 1],
    radius: null,
    length: null,
    halfAngleDeg: null,
    isInternal: false,
    area: totalArea,
    bbox,
    axialMin: 0,
    axialMax: 0,
    mesh,
  };
}

/** Generate ISO 17450 derived centerlines (A001, A002, ...) for all classified cylinders. */
export function buildDerivedAxes(integralFeatures: CadFeature[]): CadFeature[] {
  const axes: CadFeature[] = [];
  let idx = 1;
  for (const f of integralFeatures) {
    if (f.type !== 'cylinder' || !f.selectable) continue;
    const aid = `A${String(idx++).padStart(3, '0')}`;
    const pMin = vAdd(f.origin, vScale(f.axis, f.axialMin));
    const pMax = vAdd(f.origin, vScale(f.axis, f.axialMax));
    const bbox: BBox = [
      Math.min(pMin[0], pMax[0]),
      Math.min(pMin[1], pMax[1]),
      Math.min(pMin[2], pMax[2]),
      Math.max(pMin[0], pMax[0]),
      Math.max(pMin[1], pMax[1]),
      Math.max(pMin[2], pMax[2]),
    ];
    axes.push({
      id: aid,
      name: `${aid} – Mittellinie (${f.id})`,
      partName: f.partName,
      type: 'axis',
      derived: true,
      parentId: f.id,
      selectable: true,
      origin: [...f.origin],
      axis: [...f.axis],
      radius: f.radius,
      length: f.length,
      halfAngleDeg: null,
      isInternal: f.isInternal,
      area: 0,
      bbox,
      axialMin: f.axialMin,
      axialMax: f.axialMax,
      mesh: null,
    });
  }
  return axes;
}

export function computeModelBounds(features: CadFeature[]): {
  bbox: BBox;
  center: Vec3;
  diag: number;
} {
  let x0 = Infinity,
    y0 = Infinity,
    z0 = Infinity;
  let x1 = -Infinity,
    y1 = -Infinity,
    z1 = -Infinity;
  for (const f of features) {
    if (f.derived) continue;
    x0 = Math.min(x0, f.bbox[0]);
    y0 = Math.min(y0, f.bbox[1]);
    z0 = Math.min(z0, f.bbox[2]);
    x1 = Math.max(x1, f.bbox[3]);
    y1 = Math.max(y1, f.bbox[4]);
    z1 = Math.max(z1, f.bbox[5]);
  }
  if (!Number.isFinite(x0)) {
    return { bbox: [-10, -10, 0, 10, 10, 40], center: [0, 0, 20], diag: 45 };
  }
  const bbox: BBox = [x0, y0, z0, x1, y1, z1];
  const center: Vec3 = [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2];
  const diag = Math.hypot(x1 - x0, y1 - y0, z1 - z0) || 40;
  return { bbox, center, diag };
}
