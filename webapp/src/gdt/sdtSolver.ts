import type { CadModel, Vec3 } from '../cad/types';
import { orthoBasis, vAdd, vScale } from '../cad/vec3';
import { computeCombinedEnvelope } from './combinedEnvelope';
import type { DatumMap, SdtHistogramBin, SdtReport, ToleranceSpec } from './types';

/** Mulberry32 deterministic PRNG so Monte-Carlo results are reproducible and crisp. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller truncated normal in [-1, +1] simulating 3-sigma manufacturing distribution (Cp = 1.0). */
function randTruncNormal(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return Math.max(-1, Math.min(1, z / 3.0));
}

/**
 * Run Small Displacement Torsor (SDT) Monte-Carlo + Worst-Case Tolerance Analysis
 * for the active target feature and its datum chain.
 */
export function runSdtSimulation(
  model: CadModel,
  datums: DatumMap,
  tolerances: ToleranceSpec[],
  requestedTargetId: string | null,
  selectedFeatureId: string | null,
  functionalLimitMm = 0.1,
  numSamples = 4000,
): SdtReport | null {
  const env = computeCombinedEnvelope(model, datums, tolerances, requestedTargetId, selectedFeatureId);
  if (!env) return null;

  const target = model.features.find((f) => f.id === env.targetId);
  if (!target) return null;

  // Functional probe location & direction on the target feature
  let probeOrigin: Vec3 = [...env.nominalOrigin];
  let probeDir: Vec3 = [...env.nominalAxis];
  if (env.isAxisEnvelope) {
    // Probe at top end of cylinder/axis along perpendicular radial direction
    const [e1] = orthoBasis(env.nominalAxis);
    probeOrigin = vAdd(env.nominalOrigin, vScale(env.nominalAxis, env.axialMax));
    probeDir = e1;
  } else {
    // Probe at outer edge of plane along plane normal
    const [e1] = orthoBasis(env.nominalAxis);
    probeOrigin = vAdd(env.nominalOrigin, vScale(e1, env.radius * 0.78));
    probeDir = env.nominalAxis;
  }

  const activeContribs = env.contributors.filter((c) => c.contributionMm > 1e-9);
  const rng = mulberry32(20261129 + activeContribs.length * 97 + Math.round(env.worstCaseMm * 1e5));

  const samples = new Float64Array(numSamples);
  let sum = 0;
  let maxAbs = 0;

  for (let s = 0; s < numSamples; s++) {
    let val = 0;
    for (const c of activeContribs) {
      // Signed 1D projected SDT deviation in [-half, +half]
      const half = 0.5 * c.contributionMm;
      if (env.isAxisEnvelope) {
        // 2D radial disk sampling projected on worst axis
        const x = randTruncNormal(rng);
        const y = randTruncNormal(rng);
        const r = Math.min(1, Math.hypot(x, y));
        const ang = Math.atan2(y, x);
        val += half * r * Math.cos(ang);
      } else {
        val += half * randTruncNormal(rng);
      }
    }
    samples[s] = val;
    sum += val;
    if (Math.abs(val) > maxAbs) maxAbs = Math.abs(val);
  }

  const mean = sum / numSamples;
  let varSum = 0;
  const absSorted = new Float64Array(numSamples);
  for (let s = 0; s < numSamples; s++) {
    const d = samples[s] - mean;
    varSum += d * d;
    absSorted[s] = Math.abs(samples[s]);
  }
  const std = Math.sqrt(varSum / Math.max(1, numSamples - 1));
  absSorted.sort();
  const p997Half = absSorted[Math.min(numSamples - 1, Math.floor(numSamples * 0.997))];
  const p997Mm = p997Half * 2;

  // Build 21 symmetric histogram bins around [-wcHalf, +wcHalf]
  const wcHalf = Math.max(1e-4, 0.5 * env.worstCaseMm);
  const binCount = 21;
  const binWidth = (2 * wcHalf) / binCount;
  const bins: SdtHistogramBin[] = Array.from({ length: binCount }, (_, i) => ({
    x0: -wcHalf + i * binWidth,
    x1: -wcHalf + (i + 1) * binWidth,
    count: 0,
  }));
  for (let s = 0; s < numSamples; s++) {
    const idx = Math.floor((samples[s] + wcHalf) / binWidth);
    const clamped = Math.max(0, Math.min(binCount - 1, idx));
    bins[clamped].count++;
  }

  // Variance shares (RSS contribution %)
  const totalSq = activeContribs.reduce((acc, c) => acc + c.contributionMm * c.contributionMm, 0) || 1;
  const contributors = activeContribs.map((c, idx) => ({
    id: `c_${idx}`,
    label: c.label,
    symbol: c.symbol,
    wcMm: c.contributionMm,
    rssSharePct: ((c.contributionMm * c.contributionMm) / totalSq) * 100,
  }));

  // Golden Rule of Measurement / Tolerance Design (≤ 1/3 of functional limit or ≤ 100% check)
  const goldenRatio = functionalLimitMm > 1e-9 ? env.worstCaseMm / functionalLimitMm : 0;
  const goldenOk = env.worstCaseMm <= functionalLimitMm + 1e-9;

  return {
    targetId: env.targetId,
    targetName: env.targetName,
    probeOrigin,
    probeDir,
    worstCaseMm: env.worstCaseMm,
    rssMm: env.rssMm,
    meanMm: mean,
    stdMm: std,
    p997Mm,
    maxSampleMm: maxAbs * 2,
    samplesCount: numSamples,
    functionalLimitMm,
    goldenRatio,
    goldenOk,
    bins,
    contributors,
  };
}
