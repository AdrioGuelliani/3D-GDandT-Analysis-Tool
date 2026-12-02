import type { CadModel, SurfaceType } from '../cad/types';
import {
  DEFAULT_DATUM_ASSOCIATION,
  type DatumAssociationMap,
  type DatumAssociationType,
  type DatumLabel,
  type ToleranceCategory,
  type ToleranceSpec,
  type ToleranceType,
} from './types';

export interface ToleranceMeta {
  type: ToleranceType;
  symbol: string;
  nameDe: string;
  shortDe: string;
  category: ToleranceCategory;
  isForm: boolean;
  defaultValueMm: number;
  color: string;
  dinRef: string;
  description: string;
}

export const TOL_ORDER: ToleranceType[] = [
  'flatness',
  'straightness',
  'cylindricity',
  'parallelism',
  'perpendicularity',
  'angularity',
  'position',
  'coaxiality',
];

export const TOL_META: Record<ToleranceType, ToleranceMeta> = {
  flatness: {
    type: 'flatness',
    symbol: '⏥',
    nameDe: 'Ebenheit',
    shortDe: 'Ebenheit',
    category: 'form',
    isForm: true,
    defaultValueMm: 0.02,
    color: '#0ea5e9',
    dinRef: 'ISO 1101 §17.2',
    description: 'Zwei parallele Ebenen im Abstand t – kein Bezug zulässig.',
  },
  straightness: {
    type: 'straightness',
    symbol: '⎯',
    nameDe: 'Geradheit',
    shortDe: 'Geradheit',
    category: 'form',
    isForm: true,
    defaultValueMm: 0.015,
    color: '#ef4444',
    dinRef: 'ISO 1101 §17.1',
    description: 'Zylinderzone ⌀t um die abgeleitete Achse / Mittellinie – kein Bezug.',
  },
  cylindricity: {
    type: 'cylindricity',
    symbol: '⌭',
    nameDe: 'Zylindrizität',
    shortDe: 'Zylindrizität',
    category: 'form',
    isForm: true,
    defaultValueMm: 0.025,
    color: '#14b8a6',
    dinRef: 'ISO 1101 §17.4',
    description: 'Zwei koaxiale Zylinder im Radialabstand t – kein Bezug zulässig.',
  },
  parallelism: {
    type: 'parallelism',
    symbol: '∥',
    nameDe: 'Parallelität',
    shortDe: 'Parallelität',
    category: 'orientation',
    isForm: false,
    defaultValueMm: 0.03,
    color: '#10b981',
    dinRef: 'ISO 1101 §17.7',
    description: 'Orientierung parallel zum Bezugselement (Ebene oder Achse).',
  },
  perpendicularity: {
    type: 'perpendicularity',
    symbol: '⊥',
    nameDe: 'Rechtwinkligkeit',
    shortDe: 'Rechtwinkl.',
    category: 'orientation',
    isForm: false,
    defaultValueMm: 0.03,
    color: '#f59e0b',
    dinRef: 'ISO 1101 §17.8',
    description: '90°-Orientierung zum Bezug (Zylinderzone ⌀t für Achsen, Ebenenzone für Flächen).',
  },
  angularity: {
    type: 'angularity',
    symbol: '∠',
    nameDe: 'Neigung',
    shortDe: 'Neigung',
    category: 'orientation',
    isForm: false,
    defaultValueMm: 0.04,
    color: '#f97316',
    dinRef: 'ISO 1101 §17.9',
    description: 'Winkelorientierung (≠ 0° / 90°) zu einem Bezug, z. B. Fasen oder Kegel.',
  },
  position: {
    type: 'position',
    symbol: '⌖',
    nameDe: 'Position',
    shortDe: 'Position',
    category: 'location',
    isForm: false,
    defaultValueMm: 0.05,
    color: '#3b82f6',
    dinRef: 'ISO 1101 §17.10',
    description: 'Ortstoleranz der Achse/Kugelmitte relativ zum Bezugssystem (TED).',
  },
  coaxiality: {
    type: 'coaxiality',
    symbol: '◎',
    nameDe: 'Koaxialität',
    shortDe: 'Koaxialität',
    category: 'location',
    isForm: false,
    defaultValueMm: 0.03,
    color: '#06b6d4',
    dinRef: 'ISO 1101 §17.11',
    description: 'Zylinderzone ⌀t koaxial zur Bezugsachse (Wellen, Stufenbolzen, Buchsen).',
  },
};

export function usesDiameterZone(type: ToleranceType, targetType: SurfaceType): boolean {
  if (type === 'coaxiality') return true;
  if (type === 'position' && (targetType === 'cylinder' || targetType === 'axis' || targetType === 'sphere')) {
    return true;
  }
  if (
    (type === 'straightness' || type === 'perpendicularity' || type === 'parallelism' || type === 'angularity') &&
    (targetType === 'cylinder' || targetType === 'axis')
  ) {
    return true;
  }
  return false;
}

export function formatDinDecimal(valueMm: number, decimals = 3): string {
  return valueMm.toFixed(decimals).replace('.', ',');
}

export function formatUm(valueMm: number): string {
  const um = valueMm * 1000;
  if (um >= 100) return `${Math.round(um)} µm`;
  if (um >= 10) return `${um.toFixed(1).replace('.', ',')} µm`;
  return `${um.toFixed(2).replace('.', ',')} µm`;
}

/** Crisp DIN EN ISO 1101 vector SVG symbol (consistent across all OS fonts). */
export function svgTolSymbol(type: ToleranceType, size = 16, strokeColor = 'currentColor'): string {
  const sw = 1.65;
  let body = '';
  switch (type) {
    case 'flatness':
      body = `<polygon points="4,13 7,5 16,5 13,13" fill="none" stroke="${strokeColor}" stroke-width="${sw}" stroke-linejoin="round"/>`;
      break;
    case 'straightness':
      body = `<line x1="2.5" y1="9" x2="15.5" y2="9" stroke="${strokeColor}" stroke-width="${sw + 0.2}" stroke-linecap="round"/>`;
      break;
    case 'cylindricity':
      body = `<circle cx="9" cy="9" r="3.6" fill="none" stroke="${strokeColor}" stroke-width="${sw}"/>`
        + `<line x1="2.8" y1="14.2" x2="7.2" y2="3.8" stroke="${strokeColor}" stroke-width="${sw}" stroke-linecap="round"/>`
        + `<line x1="10.8" y1="14.2" x2="15.2" y2="3.8" stroke="${strokeColor}" stroke-width="${sw}" stroke-linecap="round"/>`;
      break;
    case 'parallelism':
      body = `<line x1="4.5" y1="14.5" x2="9.2" y2="3.5" stroke="${strokeColor}" stroke-width="${sw}" stroke-linecap="round"/>`
        + `<line x1="9.3" y1="14.5" x2="14" y2="3.5" stroke="${strokeColor}" stroke-width="${sw}" stroke-linecap="round"/>`;
      break;
    case 'perpendicularity':
      body = `<line x1="3" y1="14.2" x2="15" y2="14.2" stroke="${strokeColor}" stroke-width="${sw}" stroke-linecap="round"/>`
        + `<line x1="9" y1="14.2" x2="9" y2="3.4" stroke="${strokeColor}" stroke-width="${sw}" stroke-linecap="round"/>`;
      break;
    case 'angularity':
      body = `<polyline points="14.5,4.2 3.5,14 15,14" fill="none" stroke="${strokeColor}" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round"/>`;
      break;
    case 'position':
      body = `<circle cx="9" cy="9" r="4.2" fill="none" stroke="${strokeColor}" stroke-width="${sw}"/>`
        + `<line x1="9" y1="2.2" x2="9" y2="15.8" stroke="${strokeColor}" stroke-width="1.35" stroke-linecap="round"/>`
        + `<line x1="2.2" y1="9" x2="15.8" y2="9" stroke="${strokeColor}" stroke-width="1.35" stroke-linecap="round"/>`;
      break;
    case 'coaxiality':
      body = `<circle cx="9" cy="9" r="5.5" fill="none" stroke="${strokeColor}" stroke-width="${sw}"/>`
        + `<circle cx="9" cy="9" r="2.4" fill="none" stroke="${strokeColor}" stroke-width="${sw}"/>`;
      break;
  }
  return `<svg class="din-svg" width="${size}" height="${size}" viewBox="0 0 18 18" aria-hidden="true">${body}</svg>`;
}

/** DIN EN ISO 5459 Datum Triangle + Framed Letter badge. */
export function svgDatumBadge(label: DatumLabel, active = true): string {
  const cls = active ? 'din-datum-badge active' : 'din-datum-badge empty';
  return `<span class="${cls}" data-datum="${label}"><svg width="16" height="14" viewBox="0 0 16 14" aria-hidden="true"><polygon points="1,12 6,2 11,12" fill="currentColor"/><line x1="11" y1="7" x2="16" y2="7" stroke="currentColor" stroke-width="1.5"/></svg><span class="din-datum-box">${label}</span></span>`;
}

/** Draw a crisp DIN EN ISO 1101 tolerance symbol on a 2D overlay canvas. */
export function drawCanvasTolSymbol(
  ctx: CanvasRenderingContext2D,
  type: ToleranceType,
  cx: number,
  cy: number,
  size: number,
  color: string,
): void {
  const r = size * 0.42;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = Math.max(1.3, size * 0.11);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();

  switch (type) {
    case 'flatness':
      ctx.moveTo(cx - r * 0.95, cy + r * 0.6);
      ctx.lineTo(cx - r * 0.35, cy - r * 0.6);
      ctx.lineTo(cx + r * 0.95, cy - r * 0.6);
      ctx.lineTo(cx + r * 0.35, cy + r * 0.6);
      ctx.closePath();
      ctx.stroke();
      break;
    case 'straightness':
      ctx.moveTo(cx - r, cy);
      ctx.lineTo(cx + r, cy);
      ctx.stroke();
      break;
    case 'cylindricity':
      ctx.arc(cx, cy, r * 0.52, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx - r * 0.95, cy + r * 0.85);
      ctx.lineTo(cx - r * 0.25, cy - r * 0.85);
      ctx.moveTo(cx + r * 0.25, cy + r * 0.85);
      ctx.lineTo(cx + r * 0.95, cy - r * 0.85);
      ctx.stroke();
      break;
    case 'parallelism':
      ctx.moveTo(cx - r * 0.6, cy + r * 0.8);
      ctx.lineTo(cx + r * 0.05, cy - r * 0.8);
      ctx.moveTo(cx + r * 0.05, cy + r * 0.8);
      ctx.lineTo(cx + r * 0.7, cy - r * 0.8);
      ctx.stroke();
      break;
    case 'perpendicularity':
      ctx.moveTo(cx - r * 0.85, cy + r * 0.75);
      ctx.lineTo(cx + r * 0.85, cy + r * 0.75);
      ctx.moveTo(cx, cy + r * 0.75);
      ctx.lineTo(cx, cy - r * 0.85);
      ctx.stroke();
      break;
    case 'angularity':
      ctx.moveTo(cx + r * 0.8, cy - r * 0.75);
      ctx.lineTo(cx - r * 0.85, cy + r * 0.75);
      ctx.lineTo(cx + r * 0.85, cy + r * 0.75);
      ctx.stroke();
      break;
    case 'position':
      ctx.arc(cx, cy, r * 0.62, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx, cy - r * 0.98);
      ctx.lineTo(cx, cy + r * 0.98);
      ctx.moveTo(cx - r * 0.98, cy);
      ctx.lineTo(cx + r * 0.98, cy);
      ctx.stroke();
      break;
    case 'coaxiality':
      ctx.arc(cx, cy, r * 0.84, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx, cy, r * 0.38, 0, Math.PI * 2);
      ctx.stroke();
      break;
  }
  ctx.restore();
}

export interface DatumAssociationMeta {
  code: DatumAssociationType;
  shortLabel: string;
  compactDe: string;
  nameDe: string;
  normRef: string;
  description: string;
}

export const DATUM_ASSOC_ORDER: DatumAssociationType[] = ['CE', 'GE', 'GM'];

export const DATUM_ASSOC_META: Record<DatumAssociationType, DatumAssociationMeta> = {
  CE: {
    code: 'CE',
    shortLabel: '[CE]',
    compactDe: 'Prüfplatte',
    nameDe: 'Prüfplatte (Minimax außen)',
    normRef: 'ISO 5459:2011',
    description:
      'Materialaußenseitige Minimax-Ersatzgeometrie: berührt 3/2/1 äußerste Hochpunkte bzw. Hüll-/Pferchzylinder.',
  },
  GE: {
    code: 'GE',
    shortLabel: '[GE]',
    compactDe: 'ISO 2024',
    nameDe: 'Gauß außen',
    normRef: 'ISO 5459:2024',
    description:
      'Kleinste Fehlerquadrate unter der Bedingung außerhalb des Materials (1–3 Hochpunkte, robust gegen Kantengrate).',
  },
  GM: {
    code: 'GM',
    shortLabel: '[GM]',
    compactDe: 'KMG-Gauß',
    nameDe: 'KMG-Ausgleichsgeometrie',
    normRef: 'ISO 5459 [GM]',
    description:
      'Freie Gauß-Ausgleichsebene/-achse ohne Materialbedingung: schneidet durch die reale Fläche, kein Auflagerkontakt.',
  },
};

/** Format a datum reference for DIN EN ISO 5459 tolerance indicators (e.g. "A", "A[GE]", "A[GM]"). */
export function formatDatumRef(
  label: DatumLabel,
  datumAssociations?: Partial<DatumAssociationMap>,
): string {
  const assoc = datumAssociations?.[label] ?? DEFAULT_DATUM_ASSOCIATION;
  return assoc === 'CE' ? label : `${label}[${assoc}]`;
}

/** Inline-editable DIN EN ISO 1101 Feature Control Frame HTML. */
export function htmlEditableFcfFrame(
  spec: ToleranceSpec,
  model: CadModel,
  datumAssociations?: Partial<DatumAssociationMap>,
): string {
  const feat = model.features.find((f) => f.id === spec.targetId);
  const meta = TOL_META[spec.type];
  const dia = feat && usesDiameterZone(spec.type, feat.type) ? '⌀' : '';
  const valTxt = `${dia}${formatDinDecimal(spec.valueMm, 3)}`;
  const datumCells = meta.isForm
    ? ''
    : spec.datums.length > 0
      ? spec.datums
          .map((d) => {
            const assoc = datumAssociations?.[d] ?? DEFAULT_DATUM_ASSOCIATION;
            const assocMeta = DATUM_ASSOC_META[assoc];
            const txt = formatDatumRef(d, datumAssociations);
            const gmCls = assoc === 'GM' ? ' fcf-datum-gm' : '';
            return `<button type="button" class="fcf-cell fcf-datum${gmCls}" data-edit="datums" data-tol-id="${spec.id}" title="Bezug ${d}${assocMeta.shortLabel} – ${assocMeta.nameDe} (${assocMeta.normRef}) · klicken zum Bearbeiten">${txt}</button>`;
          })
          .join('')
      : `<button type="button" class="fcf-cell fcf-datum fcf-missing" data-edit="datums" data-tol-id="${spec.id}" title="Bezug zuweisen">?</button>`;

  return `<div class="din-fcf" style="--tol-color:${meta.color}">`
    + `<button type="button" class="fcf-cell fcf-sym" data-edit="type" data-tol-id="${spec.id}" title="${meta.nameDe} (${meta.dinRef}) – klicken zum Ändern">${svgTolSymbol(spec.type, 15, meta.color)}</button>`
    + `<button type="button" class="fcf-cell fcf-val" data-edit="value" data-tol-id="${spec.id}" title="Toleranzwert in mm – klicken zum Bearbeiten">${valTxt}</button>`
    + datumCells
    + `</div>`;
}
