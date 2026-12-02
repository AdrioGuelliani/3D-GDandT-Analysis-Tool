import type { CadFeature, CadModel, Vec3 } from '../cad/types';
import { vCross, vDot, vNorm, vSub } from '../cad/vec3';
import { TOL_META } from './dinSymbols';
import type {
  DatumFormIssue,
  DatumLabel,
  DatumMap,
  DrfAnalysis,
  ToleranceCompatibility,
  ToleranceSpec,
  ToleranceType,
  ValidationIssue,
} from './types';

const DOF_NAMES = ['Tx', 'Ty', 'Tz', 'Rx', 'Ry', 'Rz'];

/** Distance between two 3D lines (axes) for coaxiality / parallelism checks. */
export function axisToAxisDistance(p1: Vec3, d1: Vec3, p2: Vec3, d2: Vec3): number {
  const dp = vSub(p2, p1);
  const cr = vCross(d1, d2);
  const crNorm = vNorm(cr);
  if (crNorm < 1e-4) {
    // Parallel axes: perpendicular distance from p2 to line (p1, d1)
    const along = vDot(dp, d1);
    const perp: Vec3 = [dp[0] - along * d1[0], dp[1] - along * d1[1], dp[2] - along * d1[2]];
    return vNorm(perp);
  }
  return Math.abs(vDot(dp, cr)) / crNorm;
}

/** Check if two cylindrical/axis features share the same nominal axis (coaxial). */
export function areFeaturesCoaxial(a: CadFeature, b: CadFeature): boolean {
  if (a.id === b.id) return false;
  if (a.parentId === b.id || b.parentId === a.id) return false;
  if (!['cylinder', 'axis', 'cone'].includes(a.type) || !['cylinder', 'axis', 'cone'].includes(b.type)) {
    return false;
  }
  const cosAng = Math.abs(vDot(a.axis, b.axis));
  if (cosAng < 0.9985) return false; // > ~3 deg
  const dist = axisToAxisDistance(a.origin, a.axis, b.origin, b.axis);
  return dist < 0.25;
}

/** Check if a feature has a distinct geometric partner in the model satisfying a predicate. */
function hasOtherSelectable(
  model: CadModel,
  feat: CadFeature,
  pred: (other: CadFeature) => boolean,
): boolean {
  const sameCylGroup = (other: CadFeature): boolean =>
    other.id === feat.id || other.parentId === feat.id || feat.parentId === other.id;
  return model.features.some((o) => o.selectable && !sameCylGroup(o) && pred(o));
}

/**
 * Context-sensitive DIN EN ISO 1101 tolerance compatibility check for ANY element in ANY STEP model.
 * Incompatible tolerance types are greyed out & disabled in the UI and 3D context menu.
 */
export function getToleranceCompatibility(
  tolType: ToleranceType,
  featId: string | null,
  model: CadModel,
): ToleranceCompatibility {
  const meta = TOL_META[tolType];
  if (!featId) {
    return { allowed: false, reason: 'Kein Geometrieelement ausgewählt.', isForm: meta.isForm };
  }
  const feat = model.features.find((f) => f.id === featId);
  if (!feat || !feat.selectable) {
    return { allowed: false, reason: 'Element ist nicht tolerierbar.', isForm: meta.isForm };
  }

  const t = feat.type;

  // --- FORM TOLERANCES ---
  if (tolType === 'flatness') {
    if (t === 'plane') return { allowed: true, reason: 'Ebenheit für Planfläche zulässig.', isForm: true };
    return { allowed: false, reason: 'Ebenheit gilt nur für ebene Flächen (Planes).', isForm: true };
  }

  if (tolType === 'cylindricity') {
    if (t === 'cylinder') return { allowed: true, reason: 'Zylindrizität für Mantelfläche zulässig.', isForm: true };
    if (t === 'axis') {
      return {
        allowed: false,
        reason: 'Zylindrizität gilt für die Mantelfläche, nicht die 1D-Mittellinie (dort Geradheit wählen).',
        isForm: true,
      };
    }
    return { allowed: false, reason: 'Zylindrizität gilt nur für zylindrische Mantelflächen.', isForm: true };
  }

  if (tolType === 'straightness') {
    if (t === 'axis') return { allowed: true, reason: 'Geradheit der abgeleiteten Mittellinie (⌀t).', isForm: true };
    if (t === 'cylinder') return { allowed: true, reason: 'Geradheit der Zylinderachse / Mantellinie.', isForm: true };
    if (t === 'cone') return { allowed: true, reason: 'Geradheit der Kegelmantellinie.', isForm: true };
    return {
      allowed: false,
      reason: 'Für eine Planfläche ist Ebenheit (⏥) statt Geradheit zu verwenden.',
      isForm: true,
    };
  }

  // --- ORIENTATION TOLERANCES ---
  if (tolType === 'parallelism') {
    if (t === 'plane') {
      const ok = hasOtherSelectable(model, feat, (o) => {
        if (o.type === 'plane') return Math.abs(vDot(feat.axis, o.axis)) > 0.985;
        if (o.type === 'cylinder' || o.type === 'axis' || o.type === 'cone') return Math.abs(vDot(feat.axis, o.axis)) < 0.08;
        return false;
      });
      return ok
        ? { allowed: true, reason: 'Parallelität zu paralleler Bezugsebene oder Bezugsachse.', isForm: false }
        : { allowed: false, reason: 'Im Modell existiert keine parallele Bezugsfläche oder -achse.', isForm: false };
    }
    if (t === 'cylinder' || t === 'axis') {
      const ok = hasOtherSelectable(model, feat, (o) => {
        if (o.type === 'cylinder' || o.type === 'axis' || o.type === 'cone') return Math.abs(vDot(feat.axis, o.axis)) > 0.985;
        if (o.type === 'plane') return Math.abs(vDot(feat.axis, o.axis)) < 0.08;
        return false;
      });
      return ok
        ? { allowed: true, reason: 'Parallelität zu paralleler Achse oder Bezugsebene.', isForm: false }
        : {
            allowed: false,
            reason: 'Kein paralleles zweites Bezugselement (Achse oder achsparallele Ebene) im Modell.',
            isForm: false,
          };
    }
    return { allowed: false, reason: 'Parallelität gilt für Ebenen und Achsen/Zylinder.', isForm: false };
  }

  if (tolType === 'perpendicularity') {
    if (t === 'plane') {
      const ok = hasOtherSelectable(model, feat, (o) => {
        if (o.type === 'plane') return Math.abs(vDot(feat.axis, o.axis)) < 0.08;
        if (o.type === 'cylinder' || o.type === 'axis' || o.type === 'cone') return Math.abs(vDot(feat.axis, o.axis)) > 0.985;
        return false;
      });
      return ok
        ? { allowed: true, reason: 'Rechtwinkligkeit (90°) zu Bezugsachse oder orthogonaler Ebene.', isForm: false }
        : { allowed: false, reason: 'Kein rechtwinkliges Bezugselement im Modell vorhanden.', isForm: false };
    }
    if (t === 'cylinder' || t === 'axis') {
      const ok = hasOtherSelectable(model, feat, (o) => {
        if (o.type === 'plane') return Math.abs(vDot(feat.axis, o.axis)) > 0.985;
        if (o.type === 'cylinder' || o.type === 'axis' || o.type === 'cone') return Math.abs(vDot(feat.axis, o.axis)) < 0.08;
        return false;
      });
      return ok
        ? { allowed: true, reason: 'Rechtwinkligkeit der Achse (⌀t) zu Stirnfläche oder orthogonaler Achse.', isForm: false }
        : { allowed: false, reason: 'Keine rechtwinklige Bezugsebene oder -achse im Modell.', isForm: false };
    }
    return { allowed: false, reason: 'Rechtwinkligkeit gilt für Ebenen und Zylinder/Achsen.', isForm: false };
  }

  if (tolType === 'angularity') {
    if (t === 'cone') {
      const ok = hasOtherSelectable(model, feat, (o) => o.type === 'plane' || o.type === 'cylinder' || o.type === 'axis');
      return ok
        ? {
            allowed: true,
            reason: `Neigung der Kegelfläche (${(feat.halfAngleDeg ?? 45).toFixed(1)}°) zum Bezug.`,
            isForm: false,
          }
        : { allowed: false, reason: 'Kein Bezugselement für Neigung vorhanden.', isForm: false };
    }
    if (t === 'plane' || t === 'cylinder' || t === 'axis') {
      const ok = hasOtherSelectable(model, feat, (o) => {
        if (o.type === 'cone') return true;
        const d = Math.abs(vDot(feat.axis, o.axis));
        return d > 0.05 && d < 0.985;
      });
      return ok
        ? { allowed: true, reason: 'Neigung zu geneigtem Bezugselement (0° < α < 90°).', isForm: false }
        : {
            allowed: false,
            reason: 'Alle Bezugselemente sind exakt 0° oder 90° – dort Parallelität (∥) oder Rechtwinkligkeit (⊥) wählen.',
            isForm: false,
          };
    }
    return { allowed: false, reason: 'Neigung für diesen Flächentyp nicht anwendbar.', isForm: false };
  }

  // --- LOCATION TOLERANCES ---
  if (tolType === 'coaxiality') {
    if (t === 'cylinder' || t === 'axis' || t === 'cone') {
      const ok = hasOtherSelectable(model, feat, (o) => areFeaturesCoaxial(feat, o));
      return ok
        ? { allowed: true, reason: 'Koaxialität (⌀t) zu einer zweiten koaxialen Zylinder-/Kegelachse.', isForm: false }
        : {
            allowed: false,
            reason: 'Kein zweites koaxiales Zylinderelement im Modell (Koaxialität braucht Bezugsachse + Zielachse).',
            isForm: false,
          };
    }
    return { allowed: false, reason: 'Koaxialität gilt nur für Zylinder, Achsen und Kegel.', isForm: false };
  }

  if (tolType === 'position') {
    if (t === 'sphere') {
      return { allowed: true, reason: 'Position (S⌀t) des Kugelmittelpunkts.', isForm: false };
    }
    if (t === 'cylinder' || t === 'axis') {
      // Position needs either another distinct axis/cylinder/cone OR at least two non-parallel planes
      const hasSecondAxis = hasOtherSelectable(
        model,
        feat,
        (o) => o.type === 'cylinder' || o.type === 'axis' || o.type === 'cone',
      );
      const orthoPlanes = model.features.filter(
        (o) => o.selectable && o.type === 'plane' && Math.abs(vDot(feat.axis, o.axis)) < 0.15,
      );
      if (hasSecondAxis || orthoPlanes.length > 0) {
        return { allowed: true, reason: 'Position (⌀t) der Achse im Bezugssystem.', isForm: false };
      }
      return {
        allowed: false,
        reason: 'Einzelzylinder ohne radiale Bezugsebenen oder Zweitachse – für 90°-Ausrichtung ⊥ Rechtwinkligkeit wählen.',
        isForm: false,
      };
    }
    return {
      allowed: false,
      reason: 'Position (⌖) gilt primär für Achsen, Bohrungen, Zapfen oder Kugeln.',
      isForm: false,
    };
  }

  return { allowed: false, reason: 'Toleranzart nicht unterstützt.', isForm: meta.isForm };
}

/**
 * Build 6-DOF screw-theory / TTRS constraint Jacobian rows for a datum feature
 * in [Tx, Ty, Tz, Rx, Ry, Rz] relative to `refOrigin`, normalized by `charLen`.
 * Including the lever moment (p × u) ensures offset parallel holes/pins/spheres
 * accurately lock rotational DOFs (e.g. Rz in Plane-Hole-Hole 3-2-1 datum systems).
 */
function datumConstraintRows(
  feat: CadFeature,
  refOrigin: Vec3,
  charLen: number,
  effectiveAxis?: Vec3,
): number[][] {
  const n = effectiveAxis ?? feat.axis;
  const invL = 1 / Math.max(1, charLen);
  const p: Vec3 = [
    (feat.origin[0] - refOrigin[0]) * invL,
    (feat.origin[1] - refOrigin[1]) * invL,
    (feat.origin[2] - refOrigin[2]) * invL,
  ];
  const rows: number[][] = [];
  if (feat.type === 'plane') {
    // Locks translation along n, and rotation around any axis perpendicular to n
    rows.push([n[0], n[1], n[2], 0, 0, 0]);
    const ref: Vec3 = Math.abs(n[0]) > 0.9 ? [0, 1, 0] : [1, 0, 0];
    const e1 = vCross(n, ref);
    const l1 = vNorm(e1) || 1;
    const u1: Vec3 = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
    const u2 = vCross(n, u1);
    rows.push([0, 0, 0, u1[0], u1[1], u1[2]]);
    rows.push([0, 0, 0, u2[0], u2[1], u2[2]]);
  } else if (feat.type === 'cylinder' || feat.type === 'axis' || feat.type === 'cone') {
    // Locks 2 translations perpendicular to axis (coupled with rotation via p × u) + 2 tilt rotations
    // Suppress tiny (<0.25mm) tessellation noise when coaxial with refOrigin so coaxial cylinders stay redundant for Rz
    const rawRel = vSub(feat.origin, refOrigin);
    const along = vDot(rawRel, n);
    const perpRel: Vec3 = [
      rawRel[0] - along * n[0],
      rawRel[1] - along * n[1],
      rawRel[2] - along * n[2],
    ];
    const pEff: Vec3 =
      vNorm(perpRel) < 0.25
        ? [along * n[0] * invL, along * n[1] * invL, along * n[2] * invL]
        : p;
    const ref: Vec3 = Math.abs(n[0]) > 0.9 ? [0, 1, 0] : [1, 0, 0];
    const e1 = vCross(n, ref);
    const l1 = vNorm(e1) || 1;
    const u1: Vec3 = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
    const u2 = vCross(n, u1);
    const m1 = vCross(pEff, u1);
    const m2 = vCross(pEff, u2);
    rows.push([u1[0], u1[1], u1[2], m1[0], m1[1], m1[2]]);
    rows.push([u2[0], u2[1], u2[2], m2[0], m2[1], m2[2]]);
    rows.push([0, 0, 0, u1[0], u1[1], u1[2]]);
    rows.push([0, 0, 0, u2[0], u2[1], u2[2]]);
    if (feat.type === 'cone') {
      // Cone also locks axial translation
      const mn = vCross(pEff, n);
      rows.push([n[0], n[1], n[2], mn[0], mn[1], mn[2]]);
    }
  } else if (feat.type === 'sphere') {
    const mx = vCross(p, [1, 0, 0]);
    const my = vCross(p, [0, 1, 0]);
    const mz = vCross(p, [0, 0, 1]);
    rows.push(
      [1, 0, 0, mx[0], mx[1], mx[2]],
      [0, 1, 0, my[0], my[1], my[2]],
      [0, 0, 1, mz[0], mz[1], mz[2]],
    );
  }
  return rows;
}

/** Modified Gram-Schmidt orthonormalization on 6D row vectors -> rank & locked canonical DOFs. */
export function analyzeDrf(model: CadModel, datums: DatumMap, activeLabels?: DatumLabel[]): DrfAnalysis {
  const order: DatumLabel[] = activeLabels ?? (['A', 'B', 'C'] as DatumLabel[]).filter((l) => !!datums[l]);
  const basis: number[][] = [];
  const warnings: string[] = [];
  const usedFeatures: CadFeature[] = [];
  const usedAxes: Vec3[] = [];

  // Place DRF reference origin on the first point/axis datum (if any) so its own translations
  // remain decoupled from rotations, while secondary offset holes/spheres couple cleanly into Rz.
  const orderedFeats: Array<{ lbl: DatumLabel; feat: CadFeature }> = [];
  for (const lbl of order) {
    const fid = datums[lbl];
    if (!fid) continue;
    const feat = model.features.find((f) => f.id === fid);
    if (feat) orderedFeats.push({ lbl, feat });
  }
  const anchorFeat =
    orderedFeats.find((x) => x.feat.type !== 'plane')?.feat
    ?? orderedFeats[0]?.feat
    ?? null;
  const refOrigin: Vec3 = anchorFeat ? anchorFeat.origin : model.center;
  const charLen = Math.max(10, model.diag);

  // cos(1.5°) ≈ 0.999657 — suppresses tiny B-Rep tessellation axis noise (e.g. 0.05° on short bores)
  // so a nominal Plane + perpendicular Cylinder stays 5/6 DOF until Datum C locks the final rotation.
  const PARALLEL_SNAP_COS = 0.999657;

  for (const { lbl, feat } of orderedFeats) {
    const dup = usedFeatures.find(
      (u) => u.id === feat.id || u.parentId === feat.id || feat.parentId === u.id,
    );
    if (dup) {
      warnings.push(`Bezug ${lbl} verweist doppelt auf dasselbe Element (${dup.id}).`);
      continue;
    }
    usedFeatures.push(feat);

    let effAxis: Vec3 = feat.axis;
    if (feat.type !== 'sphere') {
      for (const prevAx of usedAxes) {
        const d = vDot(effAxis, prevAx);
        if (Math.abs(d) >= PARALLEL_SNAP_COS) {
          effAxis = d >= 0 ? prevAx : [-prevAx[0], -prevAx[1], -prevAx[2]];
          break;
        }
      }
      usedAxes.push(effAxis);
    }

    const rows = datumConstraintRows(feat, refOrigin, charLen, effAxis);
    let added = 0;
    for (const r of rows) {
      const v = [...r];
      for (const b of basis) {
        let dot = 0;
        for (let i = 0; i < 6; i++) dot += v[i] * b[i];
        for (let i = 0; i < 6; i++) v[i] -= dot * b[i];
      }
      let norm2 = 0;
      for (let i = 0; i < 6; i++) norm2 += v[i] * v[i];
      if (norm2 > 1e-7) {
        const inv = 1 / Math.sqrt(norm2);
        basis.push(v.map((x) => x * inv));
        added++;
      }
    }
    if (added === 0) {
      warnings.push(`Bezug ${lbl} (${feat.id}) sperrt keinen zusätzlichen Freiheitsgrad (redundant).`);
    }
  }

  // Project standard basis vectors e_k onto span(basis) to label locked vs free DOFs
  const lockedDofs: string[] = [];
  const freeDofs: string[] = [];
  for (let k = 0; k < 6; k++) {
    let proj2 = 0;
    for (const b of basis) proj2 += b[k] * b[k];
    if (proj2 > 0.5) lockedDofs.push(DOF_NAMES[k]);
    else freeDofs.push(DOF_NAMES[k]);
  }

  return {
    lockedDofs,
    freeDofs,
    rank: basis.length,
    primary: datums.A,
    secondary: datums.B,
    tertiary: datums.C,
    warnings,
  };
}

function isParallelPair(a: CadFeature, b: CadFeature): boolean {
  if (a.type === 'plane' && b.type === 'plane') return Math.abs(vDot(a.axis, b.axis)) > 0.98;
  if (a.type === 'plane' || b.type === 'plane') return Math.abs(vDot(a.axis, b.axis)) < 0.08;
  return Math.abs(vDot(a.axis, b.axis)) > 0.98;
}

function isPerpendicularPair(a: CadFeature, b: CadFeature): boolean {
  if (a.type === 'plane' && b.type === 'plane') return Math.abs(vDot(a.axis, b.axis)) < 0.08;
  if (a.type === 'plane' || b.type === 'plane') return Math.abs(vDot(a.axis, b.axis)) > 0.98;
  return Math.abs(vDot(a.axis, b.axis)) < 0.08;
}

/** Pick the smartest default datum reference sequence for a given tolerance & target. */
export function pickBestDrfFor(
  tolType: ToleranceType,
  targetId: string,
  datums: DatumMap,
  model: CadModel,
): DatumLabel[] {
  if (TOL_META[tolType].isForm) return [];
  const target = model.features.find((f) => f.id === targetId);
  if (!target) return [];

  const assigned: Array<{ label: DatumLabel; feat: CadFeature }> = [];
  for (const lbl of ['A', 'B', 'C'] as DatumLabel[]) {
    const id = datums[lbl];
    if (!id) continue;
    const f = model.features.find((x) => x.id === id);
    if (!f) continue;
    // Skip self and parent/child pair (e.g. F001 and A001)
    if (f.id === target.id || f.parentId === target.id || target.parentId === f.id) continue;
    assigned.push({ label: lbl, feat: f });
  }
  if (assigned.length === 0) return [];

  if (tolType === 'coaxiality') {
    const coax = assigned.find((a) => areFeaturesCoaxial(target, a.feat));
    return coax ? [coax.label] : [assigned[0].label];
  }
  if (tolType === 'parallelism') {
    const par = assigned.find((a) => isParallelPair(target, a.feat));
    return par ? [par.label] : [assigned[0].label];
  }
  if (tolType === 'perpendicularity') {
    const perp = assigned.find((a) => isPerpendicularPair(target, a.feat));
    return perp ? [perp.label] : [assigned[0].label];
  }
  if (tolType === 'position') {
    return assigned.slice(0, 3).map((a) => a.label);
  }
  return [assigned[0].label];
}

/** Validate a single ToleranceSpec against DIN EN ISO 1101 / 5459 rules. */
export function validateTolerance(
  spec: ToleranceSpec,
  model: CadModel,
  datums: DatumMap,
  allTols: ToleranceSpec[],
): ValidationIssue[] {
  const issues: ValidationIssue[] = [];
  const meta = TOL_META[spec.type];
  const feat = model.features.find((f) => f.id === spec.targetId);

  if (!feat) {
    issues.push({ severity: 'error', message: `Zielelement ${spec.targetId} existiert im Modell nicht.` });
    return issues;
  }

  const compat = getToleranceCompatibility(spec.type, spec.targetId, model);
  if (!compat.allowed) {
    issues.push({ severity: 'error', message: compat.reason });
  }

  if (spec.valueMm <= 0 || spec.valueMm > 5.0) {
    issues.push({ severity: 'warning', message: 'Toleranzwert liegt außerhalb des üblichen Bereichs (0,001–5,0 mm).' });
  }

  if (meta.isForm) {
    if (spec.datums.length > 0) {
      issues.push({ severity: 'error', message: `Formtoleranz (${meta.nameDe}) darf keinen Bezug enthalten.` });
    }
  } else {
    if (spec.datums.length === 0) {
      issues.push({ severity: 'error', message: `${meta.nameDe} erfordert mindestens ein Bezugselement (z. B. A).` });
    } else {
      const resolvedDatums: Array<{ lbl: DatumLabel; feat: CadFeature }> = [];
      for (const lbl of spec.datums) {
        const dId = datums[lbl];
        if (!dId) {
          issues.push({ severity: 'error', message: `Bezug ${lbl} ist im Bezugssystem noch nicht zugewiesen.` });
          continue;
        }
        const dFeat = model.features.find((f) => f.id === dId);
        if (!dFeat) continue;
        if (dFeat.id === feat.id || dFeat.parentId === feat.id || feat.parentId === dFeat.id) {
          issues.push({
            severity: 'error',
            message: `${feat.id} darf nicht auf sich selbst (${lbl} = ${dFeat.id}) bezogen werden.`,
          });
          continue;
        }
        resolvedDatums.push({ lbl, feat: dFeat });
      }

      if (resolvedDatums.length > 0) {
        if (spec.type === 'coaxiality') {
          const hasCoax = resolvedDatums.some((d) => areFeaturesCoaxial(feat, d.feat));
          if (!hasCoax) {
            const list = resolvedDatums.map((d) => `${d.lbl}=${d.feat.id}`).join(', ');
            issues.push({
              severity: 'error',
              message: `Koaxialität erfordert mindestens eine koaxiale Bezugsachse (${list} nicht koaxial zu ${feat.id}).`,
            });
          } else {
            // Secondary/primary supporting plane perpendicular to the axis is valid (e.g. ◎ | A | B);
            // flag only unrelated non-coaxial, non-perpendicular datums.
            for (const d of resolvedDatums) {
              if (areFeaturesCoaxial(feat, d.feat)) continue;
              const isSupportingPerpPlane =
                d.feat.type === 'plane' && Math.abs(vDot(feat.axis, d.feat.axis)) > 0.98;
              if (!isSupportingPerpPlane) {
                issues.push({
                  severity: 'error',
                  message: `Bezug ${d.lbl} (${d.feat.id}) ist weder koaxial noch rechtwinklige Stirnfläche zu ${feat.id}.`,
                });
              }
            }
          }
        } else if (spec.type === 'parallelism') {
          const hasParallel = resolvedDatums.some((d) => isParallelPair(feat, d.feat));
          if (!hasParallel) {
            issues.push({
              severity: 'error',
              message: `Parallelität (∥) erfordert einen parallelen Bezug – die gewählten Bezüge sind nicht parallel zu ${feat.id}.`,
            });
          }
        } else if (spec.type === 'perpendicularity') {
          const hasPerp = resolvedDatums.some((d) => isPerpendicularPair(feat, d.feat));
          if (!hasPerp) {
            issues.push({
              severity: 'error',
              message: `Rechtwinkligkeit (⊥) erfordert einen 90°-Bezug – die gewählten Bezüge stehen nicht rechtwinklig zu ${feat.id}.`,
            });
          }
        } else if (spec.type === 'angularity' && feat.type !== 'cone') {
          const hasOblique = resolvedDatums.some((d) => {
            if (d.feat.type === 'cone') return true;
            const c = Math.abs(vDot(feat.axis, d.feat.axis));
            return c > 0.05 && c < 0.985;
          });
          if (!hasOblique) {
            issues.push({
              severity: 'warning',
              message: `Neigung (∠) wird auf 0°/90°-Bezüge angewendet – nach ISO 1101 sind dort ∥ oder ⊥ üblich.`,
            });
          }
        }
      }
    }
  }

  // Refinement check: form tolerance on same element should be <= orientation tolerance
  if (!meta.isForm) {
    const formOnSame = allTols.find(
      (t) => t.active && t.targetId === spec.targetId && TOL_META[t.type].isForm,
    );
    if (formOnSame && formOnSame.valueMm > spec.valueMm + 1e-6) {
      issues.push({
        severity: 'warning',
        message: `Formtoleranz (${TOL_META[formOnSame.type].symbol} ${formOnSame.valueMm.toFixed(3)}) ist größer als ${meta.symbol} ${spec.valueMm.toFixed(3)} – verfeinernde Formtoleranz sollte kleiner sein.`,
      });
    }
  }

  return issues;
}

/** Check whether assigned datums have their own form tolerances (DIN EN ISO 5459 best practice). */
export function getDatumFormIssues(
  model: CadModel,
  datums: DatumMap,
  tolerances: ToleranceSpec[],
): DatumFormIssue[] {
  const issues: DatumFormIssue[] = [];
  for (const lbl of ['A', 'B', 'C'] as DatumLabel[]) {
    const fid = datums[lbl];
    if (!fid) continue;
    const feat = model.features.find((f) => f.id === fid);
    if (!feat) continue;

    // Check if any tolerance references this datum
    const isReferenced = tolerances.some((t) => t.active && t.datums.includes(lbl));
    if (!isReferenced) continue;

    if (feat.type === 'plane') {
      const hasFlat = tolerances.some((t) => t.active && t.targetId === feat.id && t.type === 'flatness');
      if (!hasFlat) {
        issues.push({
          label: lbl,
          featId: feat.id,
          featName: feat.name,
          requiredType: 'flatness',
          requiredSymbol: '⏥',
          requiredName: 'Ebenheit',
          message: `Bezug ${lbl} (${feat.id}) hat keine Ebenheitstoleranz – die Kippung der Bezugs-Ersatzebene ist nicht begrenzt.`,
        });
      }
    } else if (feat.type === 'cylinder' || feat.type === 'cone' || feat.type === 'axis') {
      const parentId = feat.type === 'axis' ? feat.parentId : feat.id;
      const parentFeat = parentId ? model.features.find((f) => f.id === parentId) : null;
      const axisFeat = model.features.find((f) => f.type === 'axis' && f.parentId === parentId);
      const hasForm = tolerances.some(
        (t) =>
          t.active &&
          (t.targetId === parentId || (axisFeat && t.targetId === axisFeat.id)) &&
          (t.type === 'cylindricity' || t.type === 'straightness'),
      );
      if (!hasForm) {
        const isConeLike = feat.type === 'cone' || parentFeat?.type === 'cone';
        const reqType: ToleranceType = feat.type === 'axis' || isConeLike ? 'straightness' : 'cylindricity';
        issues.push({
          label: lbl,
          featId: feat.id,
          featName: feat.name,
          requiredType: reqType,
          requiredSymbol: TOL_META[reqType].symbol,
          requiredName: TOL_META[reqType].nameDe,
          message: `Bezug ${lbl} (${feat.id}) hat keine Formtoleranz (${TOL_META[reqType].nameDe}) – Bezugsachse kann unbegrenzt taumeln.`,
        });
      }
    }
  }
  return issues;
}
