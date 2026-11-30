export type Vec3 = [number, number, number];
export type BBox = [number, number, number, number, number, number];

export type SurfaceType =
  | 'plane'
  | 'cylinder'
  | 'cone'
  | 'sphere'
  | 'axis'
  | 'freeform';

export interface FaceMeshData {
  /** Flat XYZ vertex positions in mm (length = 3 * numVerts). */
  positions: Float32Array;
  /** Flat unit vertex normals (length = 3 * numVerts). */
  normals: Float32Array;
  /** Triangle vertex indices (length = 3 * numTris). */
  indices: Uint32Array;
}

export interface CadFeature {
  id: string;
  name: string;
  partName: string;
  type: SurfaceType;
  derived: boolean;
  parentId: string | null;
  selectable: boolean;
  /** Reference origin on the plane / axis midpoint / sphere center (mm). */
  origin: Vec3;
  /** Unit normal (plane) or unit axis direction (cylinder, cone, axis). */
  axis: Vec3;
  /** Radius in mm (cylinder / sphere / plane bounding radius). */
  radius: number | null;
  /** Axial length in mm (cylinder / cone / derived axis). */
  length: number | null;
  /** Half apex angle in degrees (cone). */
  halfAngleDeg: number | null;
  /** True if cylinder is an internal bore/hole, false if external shaft/boss. */
  isInternal: boolean;
  /** Surface area in mm^2. */
  area: number;
  /** Axis-aligned bounding box [xmin, ymin, zmin, xmax, ymax, zmax]. */
  bbox: BBox;
  /** For cylinder/axis: min & max projection along `axis` relative to `origin`. */
  axialMin: number;
  axialMax: number;
  /** Triangle mesh belonging exclusively to this integral face (null for derived axis). */
  mesh: FaceMeshData | null;
}

export interface CadModel {
  id: string;
  name: string;
  source: 'builtin' | 'step-wasm' | 'step-ascii';
  partNames: string[];
  partColors?: Record<string, number>;
  features: CadFeature[];
  bbox: BBox;
  center: Vec3;
  diag: number;
}
