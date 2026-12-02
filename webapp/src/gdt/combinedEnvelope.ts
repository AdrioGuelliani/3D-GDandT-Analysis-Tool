import type { CadFeature, CadModel } from '../cad/types';
import { vDot, vSub } from '../cad/vec3';
import { TOL_META, usesDiameterZone } from './dinSymbols';
import type {
  CombinedEnvelope,
  DatumLabel,
  DatumMap,
  EnvelopeContributor,
  ToleranceSpec,
} from './types';

function findRelatedCylinderOrAxis(model: CadModel, feat: CadFeature): CadFeature[] {
  const res: CadFeature[] = [feat];
  if (feat.type === 'cylinder' || feat.type === 'cone') {
    const child = model.features.find((f) => f.type === 'axis' && f.parentId === feat.id);
    if (child) res.push(child);
  } else if (feat.type === 'axis' && feat.parentId) {
    const parent = model.features.find((f) => f.id === feat.parentId);
    if (parent) res.push(parent);
  }
  return res;
}

/**
 * Compute the 3D Combined Tolerance Envelope (Stackup / ∑ Kombinierte Zone) for a target feature
 * by combining its own governing tolerances with datum form/orientation propagation through the DRF chain.
 */
export function computeCombinedEnvelope(
  model: CadModel,
  datums: DatumMap,
  tolerances: ToleranceSpec[],
  requestedTargetId: string | null,
  selectedFeatureId: string | null,
): CombinedEnvelope | null {
  const activeTols = tolerances.filter((t) => t.active);
  if (activeTols.length === 0) return null;

  // Resolve target feature: explicit request -> selected feature (if toleranced) -> first non-form toleranced target -> first toleranced target
  let target: CadFeature | undefined;
  if (requestedTargetId) {
    target = model.features.find((f) => f.id === requestedTargetId);
  }
  if (!target && selectedFeatureId) {
    const sel = model.features.find((f) => f.id === selectedFeatureId);
    if (sel) {
      const grp = findRelatedCylinderOrAxis(model, sel).map((x) => x.id);
      if (activeTols.some((t) => grp.includes(t.targetId))) {
        target = sel;
      }
    }
  }
  if (!target) {
    const oriOrLoc = activeTols.find((t) => !TOL_META[t.type].isForm);
    const chosen = oriOrLoc ?? activeTols[0];
    target = model.features.find((f) => f.id === chosen.targetId);
  }
  if (!target) return null;

  const targetGroup = findRelatedCylinderOrAxis(model, target);
  const targetGroupIds = new Set(targetGroup.map((f) => f.id));
  const ownTols = activeTols.filter((t) => targetGroupIds.has(t.targetId));

  // If the selected feature has no tolerances, check if any other feature does
  if (ownTols.length === 0) {
    const fallbackTol = activeTols.find((t) => !TOL_META[t.type].isForm) ?? activeTols[0];
    const fbFeat = model.features.find((f) => f.id === fallbackTol.targetId);
    if (!fbFeat) return null;
    return computeCombinedEnvelope(model, datums, tolerances, fbFeat.id, null);
  }

  const contributors: EnvelopeContributor[] = [];
  const warnings: string[] = [];
  const datumChain: DatumLabel[] = [];

  const isAxialTarget = target.type === 'cylinder' || target.type === 'axis' || target.type === 'cone';
  const cylRef =
    target.type === 'axis' && target.parentId
      ? model.features.find((f) => f.id === target.parentId) ?? target
      : target;

  // Separate own tolerances by category
  const ownLoc = ownTols.filter((t) => TOL_META[t.type].category === 'location');
  const ownOri = ownTols.filter((t) => TOL_META[t.type].category === 'orientation');
  const ownForm = ownTols.filter((t) => TOL_META[t.type].category === 'form');

  // Determine primary governing tolerance on the target itself (ISO 1101 hierarchy: Location > Orientation > Form)
  let governingTol: ToleranceSpec | null = null;
  if (ownLoc.length > 0) {
    governingTol = ownLoc.reduce((a, b) => (a.valueMm <= b.valueMm ? a : b));
  } else if (ownOri.length > 0) {
    governingTol = ownOri.reduce((a, b) => (a.valueMm <= b.valueMm ? a : b));
  } else if (ownForm.length > 0) {
    governingTol = ownForm.reduce((a, b) => (a.valueMm <= b.valueMm ? a : b));
  }

  const govTargetFeat = governingTol
    ? model.features.find((f) => f.id === governingTol!.targetId) ?? target
    : target;
  const isAxisEnvelope = governingTol
    ? usesDiameterZone(governingTol.type, govTargetFeat.type)
    : isAxialTarget;

  let ownBaseContribution = 0;
  let ownTopContribution = 0;

  if (governingTol) {
    const gm = TOL_META[governingTol.type];
    ownBaseContribution = governingTol.valueMm;
    ownTopContribution = governingTol.valueMm;
    contributors.push({
      kind: 'target',
      label: `${target.id} ${gm.nameDe}`,
      symbol: gm.symbol,
      valueMm: governingTol.valueMm,
      contributionMm: governingTol.valueMm,
      note:
        gm.category === 'form'
          ? 'Eigene Formzone (kein Bezug aktiv)'
          : `Führende ${gm.category === 'location' ? 'Orts' : 'Richtungs'}zone relativ zu ${governingTol.datums.join('|') || '—'}`,
    });

    // Check secondary own tolerances (e.g. form refinement inside orientation)
    for (const ot of ownTols) {
      if (ot.id === governingTol.id) continue;
      const om = TOL_META[ot.type];
      if (om.isForm && ot.valueMm > governingTol.valueMm + 1e-6) {
        warnings.push(
          `${om.symbol} ${ot.valueMm.toFixed(3)} mm ist größer als ${gm.symbol} ${governingTol.valueMm.toFixed(3)} mm – verfeinernde Formtoleranz wird durch ${gm.symbol} überschrieben.`,
        );
      } else if (!om.isForm && ot.type !== governingTol.type) {
        // e.g. orientation refines location (smaller cone inside position cylinder)
        contributors.push({
          kind: 'target',
          label: `${target.id} ${om.nameDe} (Verfeinerung)`,
          symbol: om.symbol,
          valueMm: ot.valueMm,
          contributionMm: 0,
          note: `Verfeinert Winkel/Form innerhalb von ${gm.symbol}`,
        });
      }
    }
  }

  // Propagate referenced datums (primary -> secondary -> tertiary)
  const datumContributionsBase: number[] = [];
  const datumContributionsTop: number[] = [];
  const seenDatumFeatIds = new Set<string>();

  const refDatums: DatumLabel[] = [];
  for (const t of [...ownLoc, ...ownOri]) {
    for (const d of t.datums) {
      if (!refDatums.includes(d)) refDatums.push(d);
    }
  }

  for (const dLbl of refDatums) {
    const dFeatId = datums[dLbl];
    if (!dFeatId) {
      warnings.push(`Bezug ${dLbl} ist nicht belegt – Stackup unvollständig.`);
      continue;
    }
    const dFeat = model.features.find((f) => f.id === dFeatId);
    if (!dFeat || seenDatumFeatIds.has(dFeat.id)) continue;
    seenDatumFeatIds.add(dFeat.id);
    datumChain.push(dLbl);

    const dGroup = findRelatedCylinderOrAxis(model, dFeat);
    const dGroupIds = new Set(dGroup.map((x) => x.id));
    const dTols = activeTols.filter((t) => dGroupIds.has(t.targetId));

    const dForm = dTols.find((t) => TOL_META[t.type].isForm);
    const dOri = dTols.find((t) => !TOL_META[t.type].isForm);

    if (!dForm && !dOri) {
      warnings.push(
        `Bezug ${dLbl} (${dFeat.id}) hat keine eigene Formtoleranz – reale Bezugs-Unsicherheit ist nach ISO 5459 nicht begrenzt!`,
      );
      contributors.push({
        kind: 'datum',
        label: `Bezug ${dLbl} (${dFeat.id})`,
        symbol: '⚠',
        valueMm: 0,
        contributionMm: 0,
        note: 'Unbegrenzter Bezug (keine Formtoleranz zugewiesen)',
      });
      continue;
    }

    const dTol = dForm ?? dOri!;
    const dm = TOL_META[dTol.type];
    const tD = dTol.valueMm;

    if (!isAxialTarget && target.type === 'plane') {
      // Plane target relative to datum
      const targetR = Math.max(1, target.radius ?? 10);
      if (dFeat.type === 'plane') {
        const datumR = Math.max(1, dFeat.radius ?? targetR);
        // Angular rock of datum plane across its own span 2*datumR transferred to target span 2*targetR
        const lever = Math.min(3.0, targetR / datumR);
        const contrib = tD * lever;
        datumContributionsBase.push(contrib);
        datumContributionsTop.push(contrib);
        contributors.push({
          kind: 'datum',
          label: `Bezug ${dLbl} (${dFeat.id}) ${dm.nameDe}`,
          symbol: dm.symbol,
          valueMm: tD,
          contributionMm: contrib,
          note:
            Math.abs(lever - 1) < 0.05
              ? 'Bezugs-Ersatzebene (ISO 5459) überträgt Form-/Kippunsicherheit 1:1'
              : `Hebelwirkung R_Ziel/R_Bezug = ${lever.toFixed(2).replace('.', ',')}×`,
        });
      } else {
        // Datum is cylinder/axis; target is plane (e.g. perpendicular end face)
        const datumL = Math.max(1, dFeat.length ?? 20);
        const thetaD = tD / datumL;
        const contrib = thetaD * (2 * targetR);
        datumContributionsBase.push(contrib);
        datumContributionsTop.push(contrib);
        contributors.push({
          kind: 'datum',
          label: `Bezug ${dLbl} (${dFeat.id}) ${dm.nameDe}`,
          symbol: dm.symbol,
          valueMm: tD,
          contributionMm: contrib,
          note: `Achsneigung ${(thetaD * 1000).toFixed(2).replace('.', ',')} mrad × ⌀${(2 * targetR).toFixed(1).replace('.', ',')}`,
        });
      }
    } else {
      // Cylinder / Axis / Cone target -> conical frustum flare from datum along axial lever arm!
      const axMin = cylRef.axialMin;
      const axMax = cylRef.axialMax;
      const axisLen = Math.max(1, axMax - axMin);

      if (dFeat.type === 'plane') {
        const datumR = Math.max(1, dFeat.radius ?? 10);
        const thetaD = tD / (2 * datumR); // rad rocking of datum plane
        // Distance of base and top of cylinder from datum plane along axis
        const sDatum = vDot(vSub(dFeat.origin, cylRef.origin), cylRef.axis);
        const leverBase = Math.abs(axMin - sDatum);
        const leverTop = Math.abs(axMax - sDatum);
        // Diameter contribution = 2 * (thetaD * lever)
        const cBase = 2 * thetaD * leverBase;
        const cTop = 2 * thetaD * leverTop;
        datumContributionsBase.push(cBase);
        datumContributionsTop.push(cTop);
        contributors.push({
          kind: 'datum',
          label: `Bezug ${dLbl} (${dFeat.id}) ${dm.nameDe}`,
          symbol: dm.symbol,
          valueMm: tD,
          contributionMm: Math.max(cBase, cTop),
          note: `Kipp-Hebel ${Math.max(leverBase, leverTop).toFixed(1).replace('.', ',')} mm / ⌀${(2 * datumR).toFixed(1).replace('.', ',')} mm → Kegelaufweitung`,
        });
      } else {
        // Datum is coaxial/parallel cylinder or axis
        const datumL = Math.max(1, dFeat.length ?? axisLen);
        const thetaD = tD / datumL;
        const sDatumMid = vDot(vSub(dFeat.origin, cylRef.origin), cylRef.axis);
        const leverBase = Math.abs(axMin - sDatumMid);
        const leverTop = Math.abs(axMax - sDatumMid);
        const cBase = tD + 2 * thetaD * leverBase;
        const cTop = tD + 2 * thetaD * leverTop;
        datumContributionsBase.push(cBase);
        datumContributionsTop.push(cTop);
        contributors.push({
          kind: 'datum',
          label: `Bezug ${dLbl} (${dFeat.id}) ${dm.nameDe}`,
          symbol: dm.symbol,
          valueMm: tD,
          contributionMm: Math.max(cBase, cTop),
          note: `Bezugsachse (L=${datumL.toFixed(1).replace('.', ',')} mm) → Achsversatz + Kegelaufweitung`,
        });
      }
    }
  }

  const wcBase = ownBaseContribution + datumContributionsBase.reduce((a, b) => a + b, 0);
  const wcTop = ownTopContribution + datumContributionsTop.reduce((a, b) => a + b, 0);
  const worstCaseMm = Math.max(wcBase, wcTop);

  const rssSqMax =
    Math.max(ownBaseContribution, ownTopContribution) ** 2 +
    datumContributionsTop.reduce((acc, c, i) => acc + Math.max(c, datumContributionsBase[i] ?? 0) ** 2, 0);
  const rssMm = Math.sqrt(rssSqMax);

  return {
    targetId: target.id,
    targetType: target.type,
    targetName: target.name,
    nominalOrigin: [...cylRef.origin],
    nominalAxis: [...cylRef.axis],
    radius: cylRef.radius ?? 10,
    axialMin: cylRef.axialMin,
    axialMax: cylRef.axialMax,
    worstCaseMm,
    rssMm,
    baseHalfWidthMm: 0.5 * wcBase,
    topHalfWidthMm: 0.5 * wcTop,
    maxHalfWidthMm: 0.5 * worstCaseMm,
    isAxisEnvelope,
    datumChain,
    contributors,
    warnings,
  };
}
