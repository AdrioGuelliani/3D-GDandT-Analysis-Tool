import type { SurfaceType, Vec3 } from '../cad/types';

export type ToleranceType =
  | 'flatness'
  | 'straightness'
  | 'cylindricity'
  | 'parallelism'
  | 'perpendicularity'
  | 'angularity'
  | 'position'
  | 'coaxiality';

export type ToleranceCategory = 'form' | 'orientation' | 'location';

export type DatumLabel = 'A' | 'B' | 'C';

export type DatumMap = Record<DatumLabel, string | null>;

/** DIN EN ISO 5459 association criterion for a datum feature. */
export type DatumAssociationType = 'CE' | 'GE' | 'GM';

export type DatumAssociationMap = Record<DatumLabel, DatumAssociationType>;

export const DEFAULT_DATUM_ASSOCIATION: DatumAssociationType = 'CE';

export function createDefaultDatumAssociations(): DatumAssociationMap {
  return { A: DEFAULT_DATUM_ASSOCIATION, B: DEFAULT_DATUM_ASSOCIATION, C: DEFAULT_DATUM_ASSOCIATION };
}

export interface ToleranceSpec {
  id: string;
  targetId: string;
  type: ToleranceType;
  valueMm: number;
  datums: DatumLabel[];
  active: boolean;
}

/**
 * DIN EN ISO 14405-1 linear size specification operators:
 * - `LP`: Lokales Zweipunktmaß (Two-point local size, ISO default)
 * - `GG`: Gauß-Größenmaß (Least-squares global associated size)
 * - `GX`: Pferchmaß (Maximum inscribed global associated size)
 * - `GN`: Hüllmaß (Minimum circumscribed global associated size)
 * - `GC`: Tschebyscheff-/Minimax-Größenmaß (Minimax global associated size)
 * - `E`: Hüllbedingung Ⓔ (Envelope requirement / Taylor principle: MMS envelope + LMS two-point)
 */
export type SizeOperator = 'LP' | 'GG' | 'GX' | 'GN' | 'GC' | 'E';

/** Linear Feature of Size category per DIN EN ISO 17450-1 / ISO 14405-1. */
export type SizeFeatureKind = 'cylinder_diameter' | 'sphere_diameter' | 'parallel_planes';

/** Linear size tolerance specification (Größenmaß) on a cylinder, sphere, or pair of opposite parallel planes. */
export interface SizeToleranceSpec {
  id: string;
  /** Primary target feature ID (cylinder, sphere, or first plane of a parallel pair). */
  targetId: string;
  /** Second opposite parallel plane ID (only for `kind === 'parallel_planes'`). */
  secondaryTargetId?: string | null;
  kind: SizeFeatureKind;
  /** Nominal linear size in mm (diameter ⌀d or parallel-plane distance L). */
  nominalMm: number;
  /** Upper limit deviation ES/es in mm (e.g. +0.050 or +0.021). */
  upperDevMm: number;
  /** Lower limit deviation EI/ei in mm (must be < upperDevMm, e.g. -0.050 or 0.000). */
  lowerDevMm: number;
  /** ISO 14405-1 size operator (`LP`, `GG`, `GX`, `GN`, `GC`, or `E`). */
  operator: SizeOperator;
  active: boolean;
}

export interface TwoPointSample {
  /** Deformed world-space point 1 (with visual ampScale applied). */
  p1: Vec3;
  /** Deformed world-space opposite point 2 (with visual ampScale applied). */
  p2: Vec3;
  /** Physical local two-point size in real mm (invariant to visual ampScale). */
  sizeMm: number;
  /** Signed deviation from nominal size in real mm (`sizeMm - nominalMm`). */
  devMm: number;
  /** True iff `lowerLimitMm <= sizeMm <= upperLimitMm`. */
  inTol: boolean;
}

/** Visual 3D geometry of an associated ideal element (cylinder, sphere, or parallel plane pair) for GG/GX/GN/GC/E. */
export type SizeAssociatedGeometry =
  | {
      kind: 'cylinder';
      /** World-space midpoint of the fitted visual cylinder axis. */
      origin: Vec3;
      /** Unit direction of the fitted visual cylinder axis. */
      axis: Vec3;
      /** Visual radius in world units (matches deformed mesh scale). */
      radius: number;
      /** Axial length of the associated cylinder shell. */
      length: number;
      /** Active surface contact points (gold dots for GX/GN/GC/E; empty for GG). */
      contactPoints: Vec3[];
    }
  | {
      kind: 'sphere';
      center: Vec3;
      radius: number;
      contactPoints: Vec3[];
    }
  | {
      kind: 'parallel_planes';
      /** Unit normal of the associated parallel plane pair (pointing from plane 2 toward plane 1). */
      normal: Vec3;
      /** Anchor point on associated plane 1 (aligned with `targetId`). */
      origin1: Vec3;
      /** Anchor point on associated plane 2 (aligned with `secondaryTargetId`). */
      origin2: Vec3;
      /** Active contact points on the opposing planes. */
      contactPoints: Vec3[];
    };

export interface SizeMeasurementResult {
  specId: string;
  targetId: string;
  secondaryTargetId?: string | null;
  kind: SizeFeatureKind;
  operator: SizeOperator;
  isInternal?: boolean;
  nominalMm: number;
  lowerLimitMm: number;
  upperLimitMm: number;
  /** Minimum local two-point size LP_min in real mm. */
  minSizeMm: number;
  /** Maximum local two-point size LP_max in real mm. */
  maxSizeMm: number;
  minSample: TwoPointSample;
  maxSample: TwoPointSample;
  samples: TwoPointSample[];
  /** Single global associated size in real mm for `GG`, `GX`, `GN`, `GC` (or MMS envelope size for `E`). */
  evaluatedSizeMm?: number;
  /** For `E` (Hüllbedingung): MMS ideal envelope size (`GN` external / `GX` internal) in real mm. */
  envelopeSizeMm?: number;
  /** For `E`: which envelope criterion governs MMS (`GN` for external shafts/thickness, `GX` for internal bores/slots). */
  envelopeOperator?: 'GN' | 'GX';
  /** For `E`: whether the ideal MMS mating envelope is respected. */
  envelopeOk?: boolean;
  /** For `E`: whether all LMS local two-point sizes are respected. */
  lmsOk?: boolean;
  /** Minimum-zone form span (real mm) for `GC` / diagnostics. */
  formSpanMm?: number;
  /** Associated 3D visual element + active contact points for `GG`, `GX`, `GN`, `GC`, and `E`. */
  associatedGeom?: SizeAssociatedGeometry;
  utilizationRatio: number;
  inTolerance: boolean;
}

export interface DrfAnalysis {
  lockedDofs: string[];
  freeDofs: string[];
  rank: number;
  primary: string | null;
  secondary: string | null;
  tertiary: string | null;
  warnings: string[];
}

export interface ValidationIssue {
  severity: 'error' | 'warning' | 'info';
  message: string;
}

export interface ToleranceCompatibility {
  allowed: boolean;
  reason: string;
  isForm: boolean;
}

export interface DatumFormIssue {
  label: DatumLabel;
  featId: string;
  featName: string;
  requiredType: ToleranceType;
  requiredSymbol: string;
  requiredName: string;
  message: string;
}

export interface EnvelopeContributor {
  kind: 'target' | 'datum';
  label: string;
  symbol: string;
  valueMm: number;
  contributionMm: number;
  note: string;
}

export interface CombinedEnvelope {
  targetId: string;
  targetType: SurfaceType;
  targetName: string;
  nominalOrigin: Vec3;
  nominalAxis: Vec3;
  radius: number;
  axialMin: number;
  axialMax: number;
  worstCaseMm: number;
  rssMm: number;
  baseHalfWidthMm: number;
  topHalfWidthMm: number;
  maxHalfWidthMm: number;
  isAxisEnvelope: boolean;
  datumChain: DatumLabel[];
  contributors: EnvelopeContributor[];
  warnings: string[];
}

export interface DeformState {
  enabled: boolean;
  playing: boolean;
  phase: number;
  speed: number;
  strength: number;
  ampScale: number;
  wave: number;
  tilt: number;
  axisBend: number;
  showZones: boolean;
  showCombinedZone: boolean;
  showAssocDatums: boolean;
  showCenterlines: boolean;
  showFcfLabels: boolean;
  showProbe: boolean;
  /** Render part surfaces translucently (X-Ray mode) to inspect internal centerlines, bores & zones. */
  transparentPart?: boolean;
  /** Surface opacity in transparent mode (0.10–0.75, default 0.26). */
  partOpacity?: number;
  /** Visual size multiplier for ISO 5459 contact-point spheres (default 1.0). */
  contactPointScale?: number;
  /**
   * Free general geometric deviation (ISO 2768 / ISO 22081 Allgemeinabweichung) in mm
   * applied to untoleranced features & unconstrained DOFs (default 0.10 mm; 0 = rigid).
   */
  generalDevMm?: number;
}

export interface AssociatedPlaneDatum {
  label: DatumLabel;
  featId: string;
  association: DatumAssociationType;
  origin: Vec3;
  normal: Vec3;
  e1: Vec3;
  e2: Vec3;
  radius: number;
  contactPoints: Vec3[];
  maxGapMm: number;
  /** Maximum protrusion above the plane (0 for exterior criteria CE/GE; > 0 for unconstrained GM). */
  maxPenetrationMm: number;
  tiltDeg: number;
}

export interface AssociatedAxisDatum {
  label: DatumLabel;
  featId: string;
  association: DatumAssociationType;
  origin: Vec3;
  axis: Vec3;
  radius: number;
  /** Optional tapered end radius at axialMin (for conical datums; defaults to radius). */
  radiusMin?: number;
  /** Optional tapered end radius at axialMax (for conical datums; defaults to radius). */
  radiusMax?: number;
  axialMin: number;
  axialMax: number;
  isInternal: boolean;
  maxDeviationMm: number;
  tiltDeg: number;
}

/** Real-time associated Datum Reference Frame (ISO 5459) computed from the live deformed datum features. */
export interface AssocDrfContext {
  planes: AssociatedPlaneDatum[];
  axes: AssociatedAxisDatum[];
  planesByLabel: Partial<Record<DatumLabel, AssociatedPlaneDatum>>;
  axesByLabel: Partial<Record<DatumLabel, AssociatedAxisDatum>>;
  datums: DatumMap;
  datumAssociations?: Partial<DatumAssociationMap>;
  /** Exact datum precedence sequence for which this context was solved (e.g. ['B'] or ['B', 'A'] or ['A', 'B', 'C']). */
  sequence?: DatumLabel[];
  /** Per-specification associated DRFs keyed by `seq.join('|')` (ISO 5459: every tolerance builds its own DRF!). */
  bySequence?: Record<string, AssocDrfContext>;
}

/** Rigid 3D orientation & anchor frame of a tolerance zone coupled to its live associated DRF (or floating form frame). */
export interface ToleranceZoneFrame {
  origin: Vec3;
  axis: Vec3;
  coupledToDatum: boolean;
  usedDatums: DatumLabel[];
  rotateDir: (v: Vec3) => Vec3;
  mapPoint: (p: Vec3) => Vec3;
}

export interface SdtHistogramBin {
  x0: number;
  x1: number;
  count: number;
}

export interface SdtReport {
  targetId: string;
  targetName: string;
  probeOrigin: Vec3;
  probeDir: Vec3;
  worstCaseMm: number;
  rssMm: number;
  meanMm: number;
  stdMm: number;
  p997Mm: number;
  maxSampleMm: number;
  samplesCount: number;
  functionalLimitMm: number;
  goldenRatio: number;
  goldenOk: boolean;
  bins: SdtHistogramBin[];
  contributors: Array<{ id: string; label: string; symbol: string; wcMm: number; rssSharePct: number }>;
}

export type PartDisplayMode = 'solid' | 'ghost' | 'hidden';

export interface AssemblyViewState {
  partModes: Record<string, PartDisplayMode>;
  colorByPart: boolean;
  explodeFactor: number;
  showMates: boolean;
}

export type MateType = 'planar' | 'coaxial' | 'distance';

export interface AssemblyMate {
  id: string;
  type: MateType;
  featAId: string;
  featBId: string;
  /** Diametral clearance (coaxial) or axial gap/gasket tolerance (planar/distance) in mm. */
  clearanceMm: number;
  active: boolean;
  autoDetected?: boolean;
  note?: string;
}

export type ClosingDirection = 'auto' | 'axial' | 'radial' | 'x' | 'y' | 'z';

export interface AssemblyClosingSpec {
  refFeatureId: string;
  targetFeatureId: string;
  direction: ClosingDirection;
  functionalLimitMm: number;
}

export interface AssemblyChainContributor {
  id: string;
  partName: string;
  kind: 'tolerance' | 'clearance' | 'tilt_abbe';
  label: string;
  symbol: string;
  wcMm: number;
  rssSharePct: number;
  leverArmMm?: number;
  note: string;
}

export interface AssemblyChainReport {
  valid: boolean;
  errorMessage?: string;
  refFeatureId: string;
  targetFeatureId: string;
  refName: string;
  targetName: string;
  pathParts: string[];
  usedMateIds: string[];
  measureDir: Vec3;
  measureLabel: string;
  isRadial: boolean;
  probeOrigin: Vec3;
  probeDir: Vec3;
  chainPoints: Vec3[];
  worstCaseMm: number;
  rssMm: number;
  meanMm: number;
  stdMm: number;
  p997Mm: number;
  maxSampleMm: number;
  cp: number;
  ppmReject: number;
  samplesCount: number;
  functionalLimitMm: number;
  goldenRatio: number;
  goldenOk: boolean;
  bins: SdtHistogramBin[];
  contributors: AssemblyChainContributor[];
  warnings: string[];
}

