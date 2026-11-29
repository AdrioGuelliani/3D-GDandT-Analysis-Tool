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

export interface ToleranceSpec {
  id: string;
  targetId: string;
  type: ToleranceType;
  valueMm: number;
  datums: DatumLabel[];
  active: boolean;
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
}

export interface AssociatedPlaneDatum {
  label: DatumLabel;
  featId: string;
  origin: Vec3;
  normal: Vec3;
  e1: Vec3;
  e2: Vec3;
  radius: number;
  contactPoints: Vec3[];
  maxGapMm: number;
  tiltDeg: number;
}

export interface AssociatedAxisDatum {
  label: DatumLabel;
  featId: string;
  origin: Vec3;
  axis: Vec3;
  radius: number;
  axialMin: number;
  axialMax: number;
  isInternal: boolean;
  maxDeviationMm: number;
  tiltDeg: number;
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
