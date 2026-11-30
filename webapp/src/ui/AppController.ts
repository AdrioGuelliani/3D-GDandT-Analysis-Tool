import { BUILTIN_MODELS } from '../cad/sampleModels';
import { loadStepBuffer } from '../cad/stepLoader';
import type { CadFeature, CadModel } from '../cad/types';
import { computeCombinedEnvelope } from '../gdt/combinedEnvelope';
import {
  formatDinDecimal,
  formatUm,
  htmlEditableFcfFrame,
  svgDatumBadge,
  svgTolSymbol,
  TOL_META,
  TOL_ORDER,
} from '../gdt/dinSymbols';
import {
  analyzeDrf,
  getDatumFormIssues,
  getToleranceCompatibility,
  pickBestDrfFor,
  validateTolerance,
} from '../gdt/dofValidator';
import { runSdtSimulation } from '../gdt/sdtSolver';
import type {
  DatumLabel,
  DatumMap,
  DeformState,
  SdtReport,
  ToleranceSpec,
  ToleranceType,
} from '../gdt/types';
import {
  type CameraPreset,
  type ContextMenuEvent,
  type HitCandidate,
  ThreeViewport,
} from '../viewer/ThreeViewport';

const VALUE_PRESETS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.1];

export class AppController {
  private viewport: ThreeViewport;
  private model: CadModel;
  private datums: DatumMap = { A: null, B: null, C: null };
  private tolerances: ToleranceSpec[] = [];
  private selectedId: string | null = null;
  private nextTolId = 1;

  // Editor form state
  private editorTolType: ToleranceType = 'flatness';
  private editorValueMm = 0.02;
  private editorDrf: DatumLabel[] = [];
  private ctxValueMm = 0.02;
  private envelopeTargetOverride: string | null = null;
  private functionalLimitMm = 0.1;
  private sdtReport: SdtReport | null = null;

  // Deformation & overlay state
  private deform: DeformState = {
    enabled: true,
    playing: false,
    phase: 0.22,
    speed: 0.4,
    strength: 0.92,
    ampScale: 85,
    wave: 0.9,
    tilt: 0.75,
    axisBend: 0.8,
    showZones: true,
    showCombinedZone: true,
    showAssocDatums: true,
    showCenterlines: true,
    showFcfLabels: true,
    showProbe: false,
  };

  // Dragging state (panels vs datum badges)
  private draggedPanelId: string | null = null;
  private draggedDatumLabel: DatumLabel | null = null;

  // Active 3D context menu state
  private ctxState: {
    x: number;
    y: number;
    hits: HitCandidate[];
    activeId: string | null;
  } | null = null;

  private toastTimer: number | null = null;
  private lastAnimTime = performance.now();
  private lastAssocUiUpdate = 0;
  private animRafId = 0;
  private treeFilterQuery = '';

  constructor() {
    const vpWrap = this.el<HTMLElement>('viewport-wrap');
    this.viewport = new ThreeViewport(vpWrap, {
      onSelect: (id, hits, cycled) => this.handleViewportSelect(id, hits, cycled),
      onHover: (id) => this.handleViewportHover(id),
      onContextMenu: (ev) => this.openContextMenu(ev),
    });

    this.populateModelSelect();
    this.bindToolbar();
    this.bindPlaybackBar();
    this.bindEditor();
    this.bindDockablePanels();
    this.bindStepDropzone();
    this.bindGlobalShortcuts();
    this.syncHostTheme();

    const filterInp = document.getElementById('tree-filter') as HTMLInputElement | null;
    filterInp?.addEventListener('input', () => {
      this.treeFilterQuery = filterInp.value.trim().toLowerCase();
      this.renderFeatureTree();
    });

    // Load default built-in cylinder model with starter GD&T configuration
    this.model = BUILTIN_MODELS[0].create();
    this.applyModel(this.model, 'zylinder');
    this.startAnimLoop();
  }

  private el<T extends HTMLElement>(id: string): T {
    const node = document.getElementById(id);
    if (!node) throw new Error(`Element #${id} nicht gefunden.`);
    return node as T;
  }

  private showToast(msg: string): void {
    const t = this.el<HTMLElement>('toast');
    t.textContent = msg;
    t.classList.add('visible');
    if (this.toastTimer !== null) window.clearTimeout(this.toastTimer);
    this.toastTimer = window.setTimeout(() => t.classList.remove('visible'), 2800);
  }

  private populateModelSelect(customFileName?: string): void {
    const sel = this.el<HTMLSelectElement>('model-select');
    const customOpt = customFileName
      ? `<option value="__custom__">📄 ${escapeHtml(customFileName)}</option>`
      : '';
    sel.innerHTML =
      customOpt
      + BUILTIN_MODELS.map((m) => `<option value="${m.id}">${escapeHtml(m.label)}</option>`).join('');
  }

  private applyModel(model: CadModel, presetKey?: string): void {
    this.model = model;
    this.datums = { A: null, B: null, C: null };
    this.tolerances = [];
    this.nextTolId = 1;
    this.envelopeTargetOverride = null;
    this.treeFilterQuery = '';
    const filterInp = document.getElementById('tree-filter') as HTMLInputElement | null;
    if (filterInp) filterInp.value = '';

    if (presetKey) {
      this.populateModelSelect();
      this.el<HTMLSelectElement>('model-select').value = presetKey;
    } else {
      this.populateModelSelect(model.name);
      this.el<HTMLSelectElement>('model-select').value = '__custom__';
    }

    if (presetKey === 'zylinder') {
      this.datums = { A: 'F003', B: null, C: null };
      this.addTolInternal('F003', 'flatness', 0.015, []);
      this.addTolInternal('F002', 'parallelism', 0.03, ['A']);
      this.addTolInternal('A001', 'perpendicularity', 0.025, ['A']);
      this.selectedId = 'F002';
    } else if (presetKey === 'aufnahmestift') {
      this.datums = { A: 'F001', B: 'A002', C: null };
      this.addTolInternal('F001', 'flatness', 0.012, []);
      this.addTolInternal('F004', 'perpendicularity', 0.02, ['A']);
      this.addTolInternal('A003', 'coaxiality', 0.025, ['B']);
      this.addTolInternal('F005', 'angularity', 0.04, ['A']);
      this.selectedId = 'A003';
    } else if (presetKey === 'flansch_baugruppe') {
      this.datums = { A: 'F001', B: 'A002', C: null };
      this.addTolInternal('F001', 'flatness', 0.015, []);
      this.addTolInternal('F003', 'parallelism', 0.02, ['A']);
      this.addTolInternal('A005', 'coaxiality', 0.03, ['B']);
      this.selectedId = 'A005';
    } else {
      // Uploaded STEP file: smartly pick largest plane as initial Datum A
      const planes = model.features
        .filter((f) => f.selectable && f.type === 'plane')
        .sort((a, b) => b.area - a.area);
      const firstSel = model.features.find((f) => f.selectable) ?? null;
      if (planes.length > 0) {
        this.datums.A = planes[0].id;
        this.addTolInternal(planes[0].id, 'flatness', 0.02, []);
      }
      this.selectedId = (planes[1] ?? firstSel)?.id ?? null;
    }

    this.viewport.setModel(model);
    this.syncEditorToSelection();
    this.refreshAll(true);
  }

  private addTolInternal(
    targetId: string,
    type: ToleranceType,
    valueMm: number,
    datums: DatumLabel[],
  ): ToleranceSpec {
    const spec: ToleranceSpec = {
      id: `T${this.nextTolId++}`,
      targetId,
      type,
      valueMm,
      datums: TOL_META[type].isForm ? [] : [...datums],
      active: true,
    };
    this.tolerances.push(spec);
    return spec;
  }

  private handleViewportSelect(id: string | null, hits: HitCandidate[], cycled: boolean): void {
    this.closePopovers();
    this.selectedId = id;
    if (id) {
      const feat = this.model.features.find((f) => f.id === id);
      if (feat) {
        const status = this.el<HTMLElement>('vp-status');
        status.textContent = cycled
          ? `Shift-Auswahl (${hits.findIndex((h) => h.id === id) + 1}/${hits.length}): ${feat.name}`
          : `Ausgewählt: ${feat.name}`;
      }
      this.syncEditorToSelection();
    } else {
      this.el<HTMLElement>('vp-status').textContent = `${this.model.name}`;
    }
    this.refreshAll(true);
    if (id) {
      const item = document.querySelector<HTMLElement>(`#feature-tree .tree-item[data-feat-id="${id}"]`);
      item?.scrollIntoView({ block: 'nearest' });
    }
  }

  private handleViewportHover(id: string | null): void {
    if (!id) {
      const sel = this.model.features.find((f) => f.id === this.selectedId);
      this.el<HTMLElement>('vp-status').textContent = sel
        ? `Ausgewählt: ${sel.name}`
        : `${this.model.name}`;
      return;
    }
    const feat = this.model.features.find((f) => f.id === id);
    if (feat) {
      this.el<HTMLElement>('vp-status').textContent = feat.derived
        ? `Mittellinie: ${feat.name}`
        : `Element: ${feat.name}`;
    }
  }

  private syncEditorToSelection(): void {
    const sel = this.el<HTMLSelectElement>('tol-target');
    const selectables = this.model.features.filter((f) => f.selectable);
    sel.innerHTML = selectables
      .map((f) => `<option value="${f.id}">${f.derived ? '↳ ' : ''}${f.name}</option>`)
      .join('');

    if (this.selectedId && selectables.some((f) => f.id === this.selectedId)) {
      sel.value = this.selectedId;
    } else if (selectables.length > 0) {
      this.selectedId = selectables[0].id;
      sel.value = this.selectedId;
    }

    // Ensure currently chosen tolerance type is compatible with the newly selected element
    const compat = getToleranceCompatibility(this.editorTolType, this.selectedId, this.model);
    if (!compat.allowed) {
      const firstOk = TOL_ORDER.find(
        (t) => getToleranceCompatibility(t, this.selectedId, this.model).allowed,
      );
      if (firstOk) this.editorTolType = firstOk;
    }

    // Smartly update DRF selection for non-form tolerances
    if (TOL_META[this.editorTolType].isForm) {
      this.editorDrf = [];
    } else if (this.selectedId) {
      this.editorDrf = pickBestDrfFor(this.editorTolType, this.selectedId, this.datums, this.model);
    }
  }

  private refreshAll(rebuildGeometry: boolean): void {
    this.sdtReport = runSdtSimulation(
      this.model,
      this.datums,
      this.tolerances,
      this.envelopeTargetOverride,
      this.selectedId,
      this.functionalLimitMm,
    );

    this.viewport.syncState({
      datums: this.datums,
      tolerances: this.tolerances,
      deformState: this.deform,
      selectedId: this.selectedId,
      activeEnvelopeTargetId: this.envelopeTargetOverride,
      sdtReport: this.sdtReport,
      rebuildGeometry,
    });

    this.renderFeatureTree();
    this.renderDrfPanel();
    this.renderEditorControls();
    this.renderToleranceList();
    this.renderEnvelopePanel();
    this.renderSdtPanel();
    this.updateTelemetryBadge();
  }

  private updateTelemetryBadge(): void {
    const tel = this.viewport.getTelemetry();
    const badge = this.el<HTMLElement>('pb-util');
    if (!this.deform.enabled) {
      badge.textContent = 'Nominal (0%)';
    } else {
      const pct = Math.min(99, tel.maxUtilPct);
      badge.textContent = pct > 0 ? `Max ${pct}% · In Zone ✓` : 'In Zone ✓';
    }
  }

  /* ==================== RENDER: FEATURE TREE ==================== */
  private renderFeatureTree(): void {
    const container = this.el<HTMLElement>('feature-tree');
    const selectables = this.model.features.filter((f) => f.selectable);
    this.el<HTMLElement>('tree-count').textContent = String(selectables.length);
    const q = this.treeFilterQuery;

    const byPart = new Map<string, CadFeature[]>();
    for (const f of this.model.features) {
      const arr = byPart.get(f.partName) ?? [];
      arr.push(f);
      byPart.set(f.partName, arr);
    }

    const typeColors: Record<CadFeature['type'], string> = {
      plane: '#38bdf8',
      cylinder: '#94a3b8',
      cone: '#f97316',
      sphere: '#14b8a6',
      axis: '#ef4444',
      freeform: '#475569',
    };

    const matchesQuery = (f: CadFeature): boolean => {
      if (!q) return true;
      const hay = `${f.id} ${f.name} ${f.partName} ${f.type}`.toLowerCase();
      return hay.includes(q);
    };

    let html = '';
    for (const [partName, feats] of byPart.entries()) {
      // Group integral features with their derived centerline right below them!
      const integral = feats.filter((f) => !f.derived);
      const derivedByParent = new Map<string, CadFeature[]>();
      for (const f of feats.filter((x) => x.derived)) {
        const key = f.parentId ?? '';
        const list = derivedByParent.get(key) ?? [];
        list.push(f);
        derivedByParent.set(key, list);
      }

      const ordered: CadFeature[] = [];
      for (const f of integral) {
        const kids = derivedByParent.get(f.id) ?? [];
        if (!q || matchesQuery(f) || kids.some(matchesQuery)) {
          ordered.push(f);
          ordered.push(...kids);
        }
      }
      if (ordered.length === 0) continue;

      html += `<div class="tree-part-head"><span>${escapeHtml(partName)}</span><span>${feats.filter((x) => !x.derived).length} Flächen</span></div>`;

      for (const f of ordered) {
        const isSel = f.id === this.selectedId;
        const datumLbls = (['A', 'B', 'C'] as DatumLabel[]).filter((l) => this.datums[l] === f.id);
        const tolCount = this.tolerances.filter((t) => t.active && t.targetId === f.id).length;

        const cls = [
          'tree-item',
          isSel ? 'selected' : '',
          f.derived ? 'derived' : '',
          !f.selectable ? 'disabled-feat' : '',
        ]
          .filter(Boolean)
          .join(' ');

        html += `<button type="button" class="${cls}" data-feat-id="${f.id}" ${f.selectable ? '' : 'disabled'}>`
          + `<span class="tree-type-dot" style="background:${typeColors[f.type]}"></span>`
          + `<span class="tree-name" title="${escapeHtml(f.name)}">${escapeHtml(f.name)}</span>`
          + `<span class="tree-tags">`
          + datumLbls.map((l) => svgDatumBadge(l, true)).join('')
          + (tolCount > 0 ? `<span class="panel-badge">${tolCount}</span>` : '')
          + `</span></button>`;
      }
    }
    if (!html) {
      html = `<div style="color:var(--text-muted); font-size:11px; padding:6px 2px;">Keine Elemente für „${escapeHtml(q)}“ gefunden.</div>`;
    }
    container.innerHTML = html;

    container.querySelectorAll<HTMLButtonElement>('.tree-item[data-feat-id]').forEach((btn) => {
      const fid = btn.dataset.featId!;
      btn.addEventListener('click', () => {
        this.selectedId = fid;
        this.syncEditorToSelection();
        this.refreshAll(true);
      });
      btn.addEventListener('contextmenu', (e) => {
        e.preventDefault();
        const feat = this.model.features.find((f) => f.id === fid);
        if (!feat || !feat.selectable) return;
        this.openContextMenu({
          clientX: e.clientX,
          clientY: e.clientY,
          hits: [{ id: feat.id, name: feat.name, type: feat.type, distance: 0, derived: feat.derived }],
          activeId: feat.id,
          shiftKey: e.shiftKey,
        });
      });
      // Allow dropping Datum A/B/C chip onto any tree feature
      btn.addEventListener('dragover', (e) => {
        if (this.draggedDatumLabel) {
          e.preventDefault();
          this.viewport.setDropTarget(fid);
        }
      });
      btn.addEventListener('dragleave', () => this.viewport.setDropTarget(null));
      btn.addEventListener('drop', (e) => {
        if (!this.draggedDatumLabel) return;
        e.preventDefault();
        this.assignDatum(this.draggedDatumLabel, fid);
        this.draggedDatumLabel = null;
        this.viewport.setDropTarget(null);
      });
    });
  }

  /* ==================== RENDER: DRF & ISO 5459 ==================== */
  private renderAssocSummary(): void {
    const tel = this.viewport.getTelemetry();
    const assocEl = this.el<HTMLElement>('drf-assoc-summary');
    if (this.deform.showAssocDatums && (tel.assocPlanes.length > 0 || tel.assocAxes.length > 0)) {
      const lines: string[] = [];
      for (const ap of tel.assocPlanes) {
        lines.push(
          `<div><strong>◫ Bezug ${ap.label} (${ap.featId})</strong>: Prüfplatte berührt ${ap.contactPoints.length} Hochpunkte · Kippung ${formatDinDecimal(ap.tiltDeg, 3)}° · Max. Spalt ${formatUm(ap.maxGapMm)}</div>`,
        );
      }
      for (const aa of tel.assocAxes) {
        const kind = aa.isInternal ? 'Pferchzylinder' : 'Hüllzylinder';
        lines.push(
          `<div><strong>◫ Bezug ${aa.label} (${aa.featId})</strong>: ${kind} + ideale Bezugsachse · Abweichung ${formatUm(aa.maxDeviationMm)}</div>`,
        );
      }
      assocEl.innerHTML = `<div class="alert-box alert-info">${lines.join('')}</div>`;
    } else {
      assocEl.innerHTML = '';
    }
  }

  private renderDrfPanel(): void {
    const analysis = analyzeDrf(this.model, this.datums);
    this.el<HTMLElement>('drf-dof-badge').textContent = `${analysis.rank}/6 DOF`;

    const slotsEl = this.el<HTMLElement>('drf-slots');
    slotsEl.innerHTML = (['A', 'B', 'C'] as DatumLabel[])
      .map((lbl) => {
        const fid = this.datums[lbl];
        const feat = fid ? this.model.features.find((f) => f.id === fid) : null;
        return `<div class="drf-slot">`
          + `<span class="drf-drag-chip" draggable="true" data-drag-datum="${lbl}" title="Auf 3D-Fläche oder Baum ziehen, um Bezug ${lbl} zuzuweisen">${svgDatumBadge(lbl, !!feat)}</span>`
          + `<span class="drf-slot-val ${feat ? '' : 'empty'}" title="${feat ? escapeHtml(feat.name) : 'Noch nicht zugewiesen'}">${feat ? escapeHtml(feat.name) : 'Nicht zugewiesen'}</span>`
          + `<button type="button" class="btn btn-sm" data-assign-datum="${lbl}" title="Aktuell ausgewähltes Element als Bezug ${lbl} setzen">← Wahl</button>`
          + (feat
            ? `<button type="button" class="panel-head-btn" data-clear-datum="${lbl}" title="Bezug ${lbl} entfernen">×</button>`
            : '')
          + `</div>`;
      })
      .join('');

    slotsEl.querySelectorAll<HTMLElement>('[data-drag-datum]').forEach((chip) => {
      const lbl = chip.dataset.dragDatum as DatumLabel;
      chip.addEventListener('dragstart', (e) => {
        this.draggedDatumLabel = lbl;
        e.dataTransfer?.setData('text/plain', `datum:${lbl}`);
      });
      chip.addEventListener('dragend', () => {
        this.draggedDatumLabel = null;
        this.viewport.setDropTarget(null);
      });
    });

    slotsEl.querySelectorAll<HTMLButtonElement>('[data-assign-datum]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const lbl = btn.dataset.assignDatum as DatumLabel;
        if (!this.selectedId) {
          this.showToast('Bitte zuerst ein Element im 3D-Modell auswählen.');
          return;
        }
        this.assignDatum(lbl, this.selectedId);
      });
    });

    slotsEl.querySelectorAll<HTMLButtonElement>('[data-clear-datum]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const lbl = btn.dataset.clearDatum as DatumLabel;
        this.assignDatum(lbl, null);
      });
    });

    const allDofs = ['Tx', 'Ty', 'Tz', 'Rx', 'Ry', 'Rz'];
    this.el<HTMLElement>('drf-dof-pills').innerHTML = allDofs
      .map(
        (d) =>
          `<span class="dof-pill ${analysis.lockedDofs.includes(d) ? 'locked' : ''}">${d}</span>`,
      )
      .join('');

    // ISO 5459 Associated Datum Summary
    this.renderAssocSummary();

    // DRF warnings + Datum form quality issues
    const warnEl = this.el<HTMLElement>('drf-warnings');
    const formIssues = getDatumFormIssues(this.model, this.datums, this.tolerances);
    let warnHtml = '';
    for (const w of analysis.warnings) {
      warnHtml += `<div class="alert-box alert-warn">⚠ ${escapeHtml(w)}</div>`;
    }
    for (const fi of formIssues) {
      warnHtml += `<div class="alert-box alert-warn">`
        + `<span>⚠ ${escapeHtml(fi.message)}</span>`
        + `<button type="button" class="btn btn-sm" data-fix-datum="${fi.featId}" data-fix-type="${fi.requiredType}">+ ${fi.requiredSymbol} ${fi.requiredName} (0,015 mm) zuweisen</button>`
        + `</div>`;
    }
    warnEl.innerHTML = warnHtml;
    warnEl.querySelectorAll<HTMLButtonElement>('[data-fix-datum]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const fid = btn.dataset.fixDatum!;
        const typ = btn.dataset.fixType as ToleranceType;
        this.addTolInternal(fid, typ, 0.015, []);
        this.showToast(`${TOL_META[typ].nameDe} (0,015 mm) für ${fid} hinzugefügt.`);
        this.refreshAll(true);
      });
    });
  }

  private assignDatum(label: DatumLabel, featId: string | null): void {
    if (featId) {
      const feat = this.model.features.find((f) => f.id === featId);
      if (!feat || !feat.selectable) {
        this.showToast('Verrundungen / Freiformflächen können nach ISO 5459 nicht als Bezug dienen.');
        return;
      }
      // Prevent duplicate assignment of same feature or parent/child cylinder+axis to multiple datum letters
      for (const other of ['A', 'B', 'C'] as DatumLabel[]) {
        if (other === label) continue;
        const oid = this.datums[other];
        if (!oid) continue;
        const ofeat = this.model.features.find((f) => f.id === oid);
        if (
          oid === featId
          || (ofeat && (ofeat.parentId === featId || feat.parentId === oid))
        ) {
          this.datums[other] = null;
        }
      }
    }
    this.datums[label] = featId;
    this.syncEditorToSelection();
    this.showToast(
      featId ? `Bezug ${label} → ${featId} zugewiesen.` : `Bezug ${label} entfernt.`,
    );
    this.refreshAll(true);
  }

  /* ==================== RENDER: CONTEXT-SENSITIVE TOLERANCE EDITOR ==================== */
  private renderEditorControls(): void {
    const grid = this.el<HTMLElement>('tol-type-grid');
    let allowedCount = 0;

    grid.innerHTML = TOL_ORDER.map((t) => {
      const meta = TOL_META[t];
      const compat = getToleranceCompatibility(t, this.selectedId, this.model);
      if (compat.allowed) allowedCount++;
      const isSel = t === this.editorTolType && compat.allowed;
      return `<button type="button" class="tol-type-btn ${isSel ? 'selected' : ''}" data-tol-type="${t}" ${compat.allowed ? '' : 'disabled'} title="${escapeHtml(compat.reason)}">`
        + `${svgTolSymbol(t, 15, compat.allowed ? meta.color : 'currentColor')}`
        + `<span>${meta.shortDe}</span>`
        + `</button>`;
    }).join('');

    this.el<HTMLElement>('tol-compat-hint').textContent = `${allowedCount}/8 zulässig`;

    grid.querySelectorAll<HTMLButtonElement>('.tol-type-btn:not(:disabled)').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.editorTolType = btn.dataset.tolType as ToleranceType;
        const meta = TOL_META[this.editorTolType];
        if (meta.isForm) {
          this.editorDrf = [];
        } else if (this.selectedId) {
          this.editorDrf = pickBestDrfFor(this.editorTolType, this.selectedId, this.datums, this.model);
        }
        this.renderEditorControls();
      });
    });

    // Update µm readout & presets
    this.el<HTMLInputElement>('tol-val').value = this.editorValueMm.toFixed(3);
    this.el<HTMLElement>('tol-val-um').textContent = formatUm(this.editorValueMm);

    // DRF toggle row
    const isForm = TOL_META[this.editorTolType].isForm;
    const drfPicks = this.el<HTMLElement>('tol-drf-picks');
    this.el<HTMLElement>('tol-drf-hint').textContent = isForm
      ? 'Formtoleranz – kein Bezug zulässig'
      : 'Primär / Sekundär / Tertiär';

    drfPicks.innerHTML = (['A', 'B', 'C'] as DatumLabel[])
      .map((lbl) => {
        const assigned = !!this.datums[lbl];
        const active = !isForm && this.editorDrf.includes(lbl);
        const disabled = isForm || !assigned;
        return `<button type="button" class="drf-pick-btn ${active ? 'active' : ''}" data-drf-lbl="${lbl}" ${disabled ? 'disabled' : ''} title="${assigned ? `Bezug ${lbl} (${this.datums[lbl]})` : `Bezug ${lbl} ist nicht belegt`}">${lbl}</button>`;
      })
      .join('');

    drfPicks.querySelectorAll<HTMLButtonElement>('.drf-pick-btn:not(:disabled)').forEach((btn) => {
      btn.addEventListener('click', () => {
        const lbl = btn.dataset.drfLbl as DatumLabel;
        if (this.editorDrf.includes(lbl)) {
          this.editorDrf = this.editorDrf.filter((x) => x !== lbl);
        } else {
          this.editorDrf = [...this.editorDrf, lbl];
        }
        this.renderEditorControls();
      });
    });
  }

  /* ==================== RENDER: ACTIVE TOLERANCES (INLINE EDITABLE DIN FCFs) ==================== */
  private renderToleranceList(): void {
    const listEl = this.el<HTMLElement>('tol-list');
    this.el<HTMLElement>('tol-count').textContent = String(this.tolerances.length);

    if (this.tolerances.length === 0) {
      listEl.innerHTML = `<div style="color:var(--text-muted); font-size:11.5px; padding:4px 0;">Noch keine Toleranzen definiert. Rechtsklick auf eine 3D-Fläche oder über den Editor oben hinzufügen.</div>`;
      return;
    }

    listEl.innerHTML = this.tolerances
      .map((tol) => {
        const feat = this.model.features.find((f) => f.id === tol.targetId);
        const issues = validateTolerance(tol, this.model, this.datums, this.tolerances);
        const issueHtml = issues
          .map(
            (is) =>
              `<div class="alert-box ${is.severity === 'error' ? 'alert-err' : 'alert-warn'}">${is.severity === 'error' ? '✖' : '⚠'} ${escapeHtml(is.message)}</div>`,
          )
          .join('');

        return `<div class="tol-row ${tol.active ? '' : 'inactive'}" data-tol-row="${tol.id}">`
          + `<div class="tol-row-top">`
          + htmlEditableFcfFrame(tol, this.model)
          + `<div class="tol-row-actions">`
          + `<button type="button" class="panel-head-btn" data-toggle-tol="${tol.id}" title="${tol.active ? 'Ausblenden' : 'Aktivieren'}">${tol.active ? '👁' : '○'}</button>`
          + `<button type="button" class="panel-head-btn" data-del-tol="${tol.id}" title="Toleranz löschen">×</button>`
          + `</div></div>`
          + `<div class="tol-row-meta">`
          + `<span title="${escapeHtml(feat?.name ?? tol.targetId)}">${escapeHtml(feat?.name ?? tol.targetId)}</span>`
          + `<span class="pb-mono">${formatUm(tol.valueMm)}</span>`
          + `</div>`
          + issueHtml
          + `</div>`;
      })
      .join('');

    listEl.querySelectorAll<HTMLButtonElement>('[data-toggle-tol]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const tol = this.tolerances.find((t) => t.id === btn.dataset.toggleTol);
        if (tol) {
          tol.active = !tol.active;
          this.refreshAll(true);
        }
      });
    });

    listEl.querySelectorAll<HTMLButtonElement>('[data-del-tol]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.tolerances = this.tolerances.filter((t) => t.id !== btn.dataset.delTol);
        this.refreshAll(true);
      });
    });

    // Inline-editable FCF cells!
    listEl.querySelectorAll<HTMLButtonElement>('.fcf-cell[data-edit]').forEach((cell) => {
      cell.addEventListener('click', (e) => {
        e.stopPropagation();
        const tolId = cell.dataset.tolId!;
        const mode = cell.dataset.edit as 'type' | 'value' | 'datums';
        this.openInlinePopover(cell, tolId, mode);
      });
    });
  }

  private openInlinePopover(anchor: HTMLElement, tolId: string, mode: 'type' | 'value' | 'datums'): void {
    const tol = this.tolerances.find((t) => t.id === tolId);
    if (!tol) return;
    this.closeContextMenu();

    const pop = this.el<HTMLElement>('inline-popover');
    if (mode === 'type') {
      pop.innerHTML = `<div class="ctx-section-lbl">Toleranzart ändern (${tol.targetId})</div>`
        + `<div class="tol-type-grid">`
        + TOL_ORDER.map((t) => {
          const c = getToleranceCompatibility(t, tol.targetId, this.model);
          const m = TOL_META[t];
          return `<button type="button" class="tol-type-btn ${t === tol.type ? 'selected' : ''}" data-pop-type="${t}" ${c.allowed ? '' : 'disabled'} title="${escapeHtml(c.reason)}">`
            + `${svgTolSymbol(t, 14, c.allowed ? m.color : 'currentColor')}<span>${m.shortDe}</span></button>`;
        }).join('')
        + `</div>`;
      pop.querySelectorAll<HTMLButtonElement>('[data-pop-type]:not(:disabled)').forEach((b) => {
        b.addEventListener('click', () => {
          const nt = b.dataset.popType as ToleranceType;
          tol.type = nt;
          tol.datums = TOL_META[nt].isForm
            ? []
            : tol.datums.length > 0
              ? tol.datums
              : pickBestDrfFor(nt, tol.targetId, this.datums, this.model);
          this.closePopovers();
          this.refreshAll(true);
        });
      });
    } else if (mode === 'value') {
      pop.innerHTML = `<div class="ctx-section-lbl">Toleranzwert bearbeiten (mm)</div>`
        + `<div style="display:flex; gap:6px;">`
        + `<input type="number" id="pop-val-inp" class="form-input form-input-mono" min="0.001" max="5" step="0.005" value="${tol.valueMm.toFixed(3)}" />`
        + `<button type="button" id="pop-val-ok" class="btn btn-primary">OK</button>`
        + `</div>`
        + `<div class="preset-row">`
        + VALUE_PRESETS.map(
          (v) => `<button type="button" class="preset-btn" data-pop-v="${v}">${formatDinDecimal(v, 3)}</button>`,
        ).join('')
        + `</div>`;
      const applyVal = (v: number) => {
        if (Number.isFinite(v) && v > 0 && v <= 5) {
          tol.valueMm = v;
          this.closePopovers();
          this.refreshAll(true);
        }
      };
      const inp = pop.querySelector<HTMLInputElement>('#pop-val-inp')!;
      pop.querySelector<HTMLButtonElement>('#pop-val-ok')!.addEventListener('click', () => applyVal(Number(inp.value)));
      inp.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') applyVal(Number(inp.value));
      });
      pop.querySelectorAll<HTMLButtonElement>('[data-pop-v]').forEach((b) => {
        b.addEventListener('click', () => applyVal(Number(b.dataset.popV)));
      });
      window.setTimeout(() => inp.select(), 10);
    } else {
      pop.innerHTML = `<div class="ctx-section-lbl">Bezugssystem für ${tol.targetId}</div>`
        + `<div class="drf-pick-row">`
        + (['A', 'B', 'C'] as DatumLabel[])
          .map((lbl) => {
            const assigned = !!this.datums[lbl];
            const active = tol.datums.includes(lbl);
            return `<button type="button" class="drf-pick-btn ${active ? 'active' : ''}" data-pop-d="${lbl}" ${assigned ? '' : 'disabled'}>${lbl}</button>`;
          })
          .join('')
        + `</div>`
        + `<button type="button" id="pop-d-done" class="btn btn-sm">Fertig</button>`;
      pop.querySelectorAll<HTMLButtonElement>('[data-pop-d]:not(:disabled)').forEach((b) => {
        b.addEventListener('click', () => {
          const d = b.dataset.popD as DatumLabel;
          if (tol.datums.includes(d)) tol.datums = tol.datums.filter((x) => x !== d);
          else tol.datums = [...tol.datums, d];
          this.openInlinePopover(anchor, tolId, 'datums');
          this.refreshAll(true);
        });
      });
      pop.querySelector('#pop-d-done')?.addEventListener('click', () => this.closePopovers());
    }

    pop.classList.add('open');
    const r = anchor.getBoundingClientRect();
    const pw = pop.offsetWidth || 270;
    const ph = pop.offsetHeight || 160;
    const left = Math.min(window.innerWidth - pw - 10, Math.max(10, r.left));
    const top = Math.min(window.innerHeight - ph - 10, Math.max(10, r.bottom + 6));
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
  }

  /* ==================== RENDER: COMBINED 3D ZONE PANEL ==================== */
  private renderEnvelopePanel(): void {
    const body = this.el<HTMLElement>('envelope-body');
    const env = computeCombinedEnvelope(
      this.model,
      this.datums,
      this.tolerances,
      this.envelopeTargetOverride,
      this.selectedId,
    );

    if (!env) {
      body.innerHTML = `<div style="color:var(--text-muted); font-size:11.5px;">Mindestens eine aktive Toleranz hinzufügen, um die kombinierte 3D-Hüllzone zu berechnen.</div>`;
      return;
    }

    const tolTargets = [...new Set(this.tolerances.filter((t) => t.active).map((t) => t.targetId))];
    const selHtml = `<div class="form-row">`
      + `<label class="form-label"><span>Ziel der Hüllzone</span><span>${env.isAxisEnvelope ? 'Kegelstumpf (⌀)' : 'Ebenenzone'}</span></label>`
      + `<select id="env-target-sel" class="form-select">`
      + `<option value="" ${!this.envelopeTargetOverride ? 'selected' : ''}>Automatisch (${env.targetId})</option>`
      + tolTargets
        .map((id) => {
          const f = this.model.features.find((x) => x.id === id);
          return `<option value="${id}" ${this.envelopeTargetOverride === id ? 'selected' : ''}>${escapeHtml(f?.name ?? id)}</option>`;
        })
        .join('')
      + `</select></div>`;

    const prefix = env.isAxisEnvelope ? '⌀' : '';
    const metricsHtml = `<div class="metric-grid">`
      + `<div class="metric-box"><div class="metric-lbl">Worst-Case (∑)</div><div class="metric-val accent">${prefix}${formatDinDecimal(env.worstCaseMm, 3)} mm</div><div class="contrib-note">${formatUm(env.worstCaseMm)}</div></div>`
      + `<div class="metric-box"><div class="metric-lbl">RSS (√∑t²)</div><div class="metric-val">${prefix}${formatDinDecimal(env.rssMm, 3)} mm</div><div class="contrib-note">${formatUm(env.rssMm)}</div></div>`
      + `</div>`;

    const contribHtml = `<div class="contrib-list">`
      + env.contributors
        .map(
          (c) =>
            `<div class="contrib-row">`
            + `<div><strong>${c.symbol} ${escapeHtml(c.label)}</strong><div class="contrib-note">${escapeHtml(c.note)}</div></div>`
            + `<span class="pb-mono">${c.contributionMm > 0 ? `+${formatUm(c.contributionMm)}` : '—'}</span>`
            + `</div>`,
        )
        .join('')
      + `</div>`;

    const warnHtml = env.warnings
      .map((w) => `<div class="alert-box alert-warn">⚠ ${escapeHtml(w)}</div>`)
      .join('');

    body.innerHTML = selHtml + metricsHtml + contribHtml + warnHtml;
    body.querySelector<HTMLSelectElement>('#env-target-sel')?.addEventListener('change', (e) => {
      const val = (e.target as HTMLSelectElement).value;
      this.envelopeTargetOverride = val || null;
      this.refreshAll(true);
    });
  }

  /* ==================== RENDER: SDT MONTE-CARLO & HISTOGRAM ==================== */
  private renderSdtPanel(): void {
    const body = this.el<HTMLElement>('sdt-body');
    const rep = this.sdtReport;
    if (!rep) {
      body.innerHTML = `<div style="color:var(--text-muted); font-size:11.5px;">Keine aktive Toleranz für die SDT-Simulation vorhanden.</div>`;
      return;
    }

    const ratioPct = Math.round(rep.goldenRatio * 100);
    const statusCls = rep.goldenOk ? (ratioPct <= 70 ? 'ok' : 'warn') : 'err';
    const statusTxt = rep.goldenOk ? `IO (${ratioPct}%)` : `NIO (${ratioPct}%)`;

    body.innerHTML = `<div class="form-row">`
      + `<label class="form-label" for="sdt-limit"><span>Funktionsgrenze (mm)</span><span>N = ${rep.samplesCount} SDT</span></label>`
      + `<input type="number" id="sdt-limit" class="form-input form-input-mono" min="0.005" max="2" step="0.01" value="${this.functionalLimitMm.toFixed(3)}" />`
      + `</div>`
      + `<div class="metric-grid">`
      + `<div class="metric-box"><div class="metric-lbl">99,7 % (Monte-Carlo)</div><div class="metric-val accent">${formatDinDecimal(rep.p997Mm, 3)} mm</div><div class="contrib-note">σ = ${formatUm(rep.stdMm)}</div></div>`
      + `<div class="metric-box"><div class="metric-lbl">Grenzwert-Check</div><div class="metric-val ${statusCls}">${statusTxt}</div><div class="contrib-note">WC ${formatUm(rep.worstCaseMm)}</div></div>`
      + `</div>`
      + `<canvas id="sdt-hist" class="hist-canvas"></canvas>`;

    body.querySelector<HTMLInputElement>('#sdt-limit')?.addEventListener('change', (e) => {
      const v = Number((e.target as HTMLInputElement).value);
      if (Number.isFinite(v) && v > 0) {
        this.functionalLimitMm = v;
        this.refreshAll(false);
      }
    });

    const canvas = body.querySelector<HTMLCanvasElement>('#sdt-hist');
    if (canvas) this.drawHistogram(canvas, rep);
  }

  private drawHistogram(canvas: HTMLCanvasElement, rep: SdtReport): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth || 290;
    const h = canvas.clientHeight || 116;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const padL = 8;
    const padR = 8;
    const padT = 14;
    const padB = 20;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const maxCnt = Math.max(1, ...rep.bins.map((b) => b.count));

    const isLight = document.documentElement.dataset.theme === 'light';
    const barCol = isLight ? '#2563eb' : '#38bdf8';
    const txtCol = isLight ? '#334155' : '#94a3b8';

    const bw = plotW / rep.bins.length;
    rep.bins.forEach((b, i) => {
      const bh = (b.count / maxCnt) * plotH;
      ctx.fillStyle = barCol;
      ctx.globalAlpha = 0.82;
      ctx.fillRect(padL + i * bw + 1, padT + plotH - bh, Math.max(1, bw - 2), bh);
    });
    ctx.globalAlpha = 1;

    // Baseline & axis ticks
    ctx.strokeStyle = isLight ? 'rgba(15,23,42,0.2)' : 'rgba(148,163,184,0.28)';
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(w - padR, padT + plotH);
    ctx.stroke();

    const wcHalf = 0.5 * rep.worstCaseMm;
    ctx.fillStyle = txtCol;
    ctx.font = '600 9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`-${formatUm(wcHalf)}`, padL, h - 5);
    ctx.textAlign = 'center';
    ctx.fillText('0', padL + plotW * 0.5, h - 5);
    ctx.textAlign = 'right';
    ctx.fillText(`+${formatUm(wcHalf)}`, w - padR, h - 5);
  }

  /* ==================== 3D RIGHT-CLICK & SHIFT+RIGHT-CLICK CONTEXT MENU ==================== */
  private openContextMenu(ev: ContextMenuEvent): void {
    this.closeInlinePopover();
    if (!ev.activeId || ev.hits.length === 0) {
      this.closeContextMenu();
      return;
    }

    this.selectedId = ev.activeId;
    this.syncEditorToSelection();
    this.refreshAll(true);

    this.ctxState = {
      x: ev.clientX,
      y: ev.clientY,
      hits: ev.hits,
      activeId: ev.activeId,
    };
    this.renderContextMenu();
  }

  private renderContextMenu(): void {
    if (!this.ctxState || !this.ctxState.activeId) return;
    const menu = this.el<HTMLElement>('ctx-menu');
    const activeId = this.ctxState.activeId;
    const feat = this.model.features.find((f) => f.id === activeId);
    if (!feat) return;

    const currentDatum = (['A', 'B', 'C'] as DatumLabel[]).find((l) => this.datums[l] === activeId) ?? null;

    const depthPills =
      this.ctxState.hits.length > 1
        ? `<div class="ctx-section-lbl">Elemente unter Cursor (Shift+Rechtsklick)</div>`
          + `<div class="ctx-depth-pills">`
          + this.ctxState.hits
            .map(
              (h) =>
                `<button type="button" class="ctx-depth-pill ${h.id === activeId ? 'active' : ''}" data-ctx-switch="${h.id}">${h.id}${h.derived ? ' (Achse)' : ''}</button>`,
            )
            .join('')
          + `</div>`
        : '';

    const datumBtns = `<div class="ctx-section-lbl">Bezug zuweisen (ISO 5459)</div>`
      + `<div class="ctx-datum-row">`
      + (['A', 'B', 'C'] as DatumLabel[])
        .map(
          (lbl) =>
            `<button type="button" class="btn btn-sm ${currentDatum === lbl ? 'btn-toggle active-green' : ''}" data-ctx-datum="${lbl}">▲ ${lbl}</button>`,
        )
        .join('')
      + (currentDatum
        ? `<button type="button" class="btn btn-sm" data-ctx-datum-clear="${currentDatum}" title="Bezug entfernen">×</button>`
        : '')
      + `</div>`;

    const presetBtns = `<div class="ctx-section-lbl">Toleranzwert (mm)</div>`
      + `<div class="preset-row">`
      + VALUE_PRESETS.map(
        (v) =>
          `<button type="button" class="preset-btn ${Math.abs(v - this.ctxValueMm) < 1e-6 ? 'btn-primary' : ''}" data-ctx-val="${v}">${formatDinDecimal(v, 3)}</button>`,
      ).join('')
      + `</div>`;

    const tolBtns = `<div class="ctx-section-lbl">Toleranz verteilen (kontextsensitiv)</div>`
      + `<div class="tol-type-grid">`
      + TOL_ORDER.map((t) => {
        const c = getToleranceCompatibility(t, activeId, this.model);
        const m = TOL_META[t];
        return `<button type="button" class="tol-type-btn" data-ctx-tol="${t}" ${c.allowed ? '' : 'disabled'} title="${escapeHtml(c.reason)}">`
          + `${svgTolSymbol(t, 14, c.allowed ? m.color : 'currentColor')}<span>${m.shortDe}</span></button>`;
      }).join('')
      + `</div>`;

    menu.innerHTML = `<div class="ctx-header">`
      + `<span class="ctx-title" title="${escapeHtml(feat.name)}">${escapeHtml(feat.name)}</span>`
      + `<button type="button" class="panel-head-btn" id="ctx-close">×</button>`
      + `</div>`
      + depthPills
      + datumBtns
      + presetBtns
      + tolBtns;

    menu.classList.add('open');

    // Clamp cleanly inside viewport bounds
    const mw = menu.offsetWidth || 286;
    const mh = menu.offsetHeight || 340;
    const left = Math.min(window.innerWidth - mw - 10, Math.max(10, this.ctxState.x + 4));
    const top = Math.min(window.innerHeight - mh - 10, Math.max(10, this.ctxState.y + 4));
    menu.style.left = `${left}px`;
    menu.style.top = `${top}px`;

    menu.querySelector('#ctx-close')?.addEventListener('click', () => this.closeContextMenu());

    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-switch]').forEach((b) => {
      b.addEventListener('click', () => {
        if (!this.ctxState) return;
        this.ctxState.activeId = b.dataset.ctxSwitch!;
        this.selectedId = this.ctxState.activeId;
        this.syncEditorToSelection();
        this.refreshAll(true);
        this.renderContextMenu();
      });
    });

    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-datum]').forEach((b) => {
      b.addEventListener('click', () => {
        this.assignDatum(b.dataset.ctxDatum as DatumLabel, activeId);
        this.closeContextMenu();
      });
    });

    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-datum-clear]').forEach((b) => {
      b.addEventListener('click', () => {
        this.assignDatum(b.dataset.ctxDatumClear as DatumLabel, null);
        this.closeContextMenu();
      });
    });

    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-val]').forEach((b) => {
      b.addEventListener('click', () => {
        this.ctxValueMm = Number(b.dataset.ctxVal);
        this.renderContextMenu();
      });
    });

    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-tol]:not(:disabled)').forEach((b) => {
      b.addEventListener('click', () => {
        const typ = b.dataset.ctxTol as ToleranceType;
        const drf = TOL_META[typ].isForm
          ? []
          : pickBestDrfFor(typ, activeId, this.datums, this.model);
        if (!TOL_META[typ].isForm && drf.length === 0) {
          this.showToast(`Hinweis: ${TOL_META[typ].nameDe} angelegt – bitte noch einen Bezug (A/B/C) zuweisen.`);
        } else {
          this.showToast(
            `${TOL_META[typ].symbol} ${formatDinDecimal(this.ctxValueMm, 3)} mm auf ${activeId} zugewiesen.`,
          );
        }
        this.addTolInternal(activeId, typ, this.ctxValueMm, drf);
        this.closeContextMenu();
        this.refreshAll(true);
      });
    });
  }

  private closeContextMenu(): void {
    this.ctxState = null;
    this.el<HTMLElement>('ctx-menu').classList.remove('open');
  }

  private closeInlinePopover(): void {
    this.el<HTMLElement>('inline-popover').classList.remove('open');
  }

  private closePopovers(): void {
    this.closeContextMenu();
    this.closeInlinePopover();
  }

  /* ==================== BINDINGS: TOOLBAR, PLAYBACK, EDITOR, STEP DROP, PANELS ==================== */
  private bindToolbar(): void {
    const fileInp = this.el<HTMLInputElement>('step-file-input');
    this.el<HTMLButtonElement>('btn-upload-step').addEventListener('click', () => fileInp.click());
    fileInp.addEventListener('change', async () => {
      const file = fileInp.files?.[0];
      if (!file) return;
      await this.loadStepFile(file);
      fileInp.value = '';
    });

    const modelSel = this.el<HTMLSelectElement>('model-select');
    modelSel.addEventListener('change', () => {
      const entry = BUILTIN_MODELS.find((m) => m.id === modelSel.value);
      if (entry) {
        this.applyModel(entry.create(), entry.id);
        this.showToast(`Modell „${entry.label}“ geladen.`);
      }
    });

    document.querySelectorAll<HTMLButtonElement>('[data-cam]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.viewport.setPresetView(btn.dataset.cam as CameraPreset);
      });
    });

    const projBtn = this.el<HTMLButtonElement>('btn-proj');
    projBtn.addEventListener('click', () => {
      const nextOrtho = !this.viewport.getProjection();
      this.viewport.setProjection(nextOrtho);
      projBtn.textContent = nextOrtho ? 'Ortho' : 'Persp';
      projBtn.classList.toggle('active', nextOrtho);
    });

    const bindOverlayToggle = (
      id: string,
      key: 'showZones' | 'showCombinedZone' | 'showAssocDatums' | 'showCenterlines' | 'showFcfLabels' | 'showProbe',
      activeCls = 'active',
    ) => {
      const b = this.el<HTMLButtonElement>(id);
      b.addEventListener('click', () => {
        this.deform[key] = !this.deform[key];
        b.classList.toggle(activeCls, this.deform[key]);
        this.refreshAll(true);
      });
    };
    bindOverlayToggle('tog-zones', 'showZones');
    bindOverlayToggle('tog-combined', 'showCombinedZone');
    bindOverlayToggle('tog-assoc', 'showAssocDatums', 'active-green');
    bindOverlayToggle('tog-axes', 'showCenterlines');
    bindOverlayToggle('tog-fcf', 'showFcfLabels');
    bindOverlayToggle('tog-probe', 'showProbe');

    const themeBtn = this.el<HTMLButtonElement>('btn-theme');
    themeBtn.addEventListener('click', () => {
      const nextLight = document.documentElement.dataset.theme !== 'light';
      this.setTheme(nextLight);
    });
  }

  private setTheme(light: boolean): void {
    const root = document.documentElement;
    root.classList.add('theme-switching');
    root.dataset.theme = light ? 'light' : 'dark';
    void root.offsetWidth;
    window.requestAnimationFrame(() => root.classList.remove('theme-switching'));
    this.el<HTMLButtonElement>('btn-theme').textContent = light ? '☾ Dunkel' : '☀ Hell';
    this.viewport.setTheme(light);
    if (this.sdtReport) {
      const canvas = document.getElementById('sdt-hist') as HTMLCanvasElement | null;
      if (canvas) this.drawHistogram(canvas, this.sdtReport);
    }
  }

  private syncHostTheme(): void {
    // Follow host themechange event when embedded in chat preview
    window.addEventListener('themechange', (e: Event) => {
      const detail = (e as CustomEvent<{ theme?: string }>).detail;
      if (detail?.theme === 'light' || detail?.theme === 'dark') {
        this.setTheme(detail.theme === 'light');
      }
    });
  }

  private async loadStepFile(file: File): Promise<void> {
    this.el<HTMLElement>('vp-status').textContent = `Lade STEP-Datei „${file.name}“…`;
    try {
      const buf = new Uint8Array(await file.arrayBuffer());
      const model = await loadStepBuffer(buf, file.name);
      const integralCount = model.features.filter((f) => !f.derived).length;
      const axisCount = model.features.filter((f) => f.derived).length;
      this.applyModel(model);
      const engineLbl = model.source === 'step-wasm' ? 'OpenCascade-WASM' : 'STEP-ASCII-Parser';
      this.showToast(
        `${file.name}: ${integralCount} B-Rep-Flächen + ${axisCount} Achsen erkannt (${engineLbl}).`,
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.showToast(msg);
      this.el<HTMLElement>('vp-status').textContent = 'STEP-Import fehlgeschlagen';
    }
  }

  private bindStepDropzone(): void {
    const vpWrap = this.el<HTMLElement>('viewport-wrap');
    const dropOverlay = this.el<HTMLElement>('step-drop-overlay');

    vpWrap.addEventListener('dragover', (e) => {
      e.preventDefault();
      if (this.draggedDatumLabel) {
        const hits = this.viewport.pickAtClient(e.clientX, e.clientY);
        this.viewport.setDropTarget(hits[0]?.id ?? null);
      } else if (e.dataTransfer?.types.includes('Files')) {
        dropOverlay.classList.add('visible');
      }
    });

    vpWrap.addEventListener('dragleave', (e) => {
      if (!vpWrap.contains(e.relatedTarget as Node | null)) {
        dropOverlay.classList.remove('visible');
        this.viewport.setDropTarget(null);
      }
    });

    vpWrap.addEventListener('drop', async (e) => {
      e.preventDefault();
      dropOverlay.classList.remove('visible');

      if (this.draggedDatumLabel) {
        const hits = this.viewport.pickAtClient(e.clientX, e.clientY);
        const targetId = hits[0]?.id ?? null;
        if (targetId) this.assignDatum(this.draggedDatumLabel, targetId);
        this.draggedDatumLabel = null;
        this.viewport.setDropTarget(null);
        return;
      }

      const file = e.dataTransfer?.files?.[0];
      if (file && /\.(step|stp)$/i.test(file.name)) {
        await this.loadStepFile(file);
      } else if (file) {
        this.showToast('Bitte eine CAD-Datei im Format .step oder .stp ablegen.');
      }
    });
  }

  private bindPlaybackBar(): void {
    const defBtn = this.el<HTMLButtonElement>('btn-deform-toggle');
    defBtn.addEventListener('click', () => {
      this.deform.enabled = !this.deform.enabled;
      defBtn.classList.toggle('active', this.deform.enabled);
      defBtn.textContent = this.deform.enabled ? '〰 Verformung An' : '〰 Nominal (Aus)';
      this.refreshAll(true);
    });

    const playBtn = this.el<HTMLButtonElement>('btn-play');
    const syncPlayBtn = () => {
      playBtn.textContent = this.deform.playing ? '⏸ Pause' : '▶ Play';
    };
    playBtn.addEventListener('click', () => {
      if (!this.deform.enabled) {
        this.deform.enabled = true;
        defBtn.classList.add('active');
        defBtn.textContent = '〰 Verformung An';
      }
      this.deform.playing = !this.deform.playing;
      syncPlayBtn();
      this.refreshAll(true);
    });

    this.el<HTMLButtonElement>('btn-phase-reset').addEventListener('click', () => {
      this.deform.phase = 0.22;
      this.el<HTMLInputElement>('sl-phase').value = '0.22';
      this.refreshAll(true);
    });

    const slPhase = this.el<HTMLInputElement>('sl-phase');
    slPhase.addEventListener('input', () => {
      this.deform.phase = Number(slPhase.value);
      this.refreshAll(true);
    });

    const slAmp = this.el<HTMLInputElement>('sl-amp');
    slAmp.addEventListener('input', () => {
      this.deform.ampScale = Number(slAmp.value);
      this.el<HTMLElement>('val-amp').textContent = `${this.deform.ampScale}×`;
      this.refreshAll(true);
    });

    const slStr = this.el<HTMLInputElement>('sl-strength');
    slStr.addEventListener('input', () => {
      this.deform.strength = Number(slStr.value);
      this.el<HTMLElement>('val-strength').textContent = `${Math.round(this.deform.strength * 100)}%`;
      this.refreshAll(true);
    });

    const manualBox = this.el<HTMLElement>('playback-manual');
    this.el<HTMLButtonElement>('btn-manual-sliders').addEventListener('click', () => {
      manualBox.classList.toggle('open');
    });

    const bindFine = (
      slId: string,
      valId: string,
      key: 'wave' | 'tilt' | 'axisBend' | 'speed',
      suffix = '',
    ) => {
      const sl = this.el<HTMLInputElement>(slId);
      sl.addEventListener('input', () => {
        const v = Number(sl.value);
        this.deform[key] = v;
        if (key !== 'speed') {
          this.deform.playing = false;
          syncPlayBtn();
        }
        const sign = key !== 'speed' && v > 0 ? '+' : '';
        this.el<HTMLElement>(valId).textContent = `${sign}${formatDinDecimal(v, key === 'speed' ? 1 : 2)}${suffix}`;
        this.refreshAll(true);
      });
    };
    bindFine('sl-wave', 'val-wave', 'wave');
    bindFine('sl-tilt', 'val-tilt', 'tilt');
    bindFine('sl-bend', 'val-bend', 'axisBend');
    bindFine('sl-speed', 'val-speed', 'speed', '×');
  }

  private bindEditor(): void {
    const targetSel = this.el<HTMLSelectElement>('tol-target');
    targetSel.addEventListener('change', () => {
      this.selectedId = targetSel.value;
      this.syncEditorToSelection();
      this.refreshAll(true);
    });

    const valInp = this.el<HTMLInputElement>('tol-val');
    valInp.addEventListener('input', () => {
      const v = Number(valInp.value);
      if (Number.isFinite(v) && v > 0) {
        this.editorValueMm = v;
        this.el<HTMLElement>('tol-val-um').textContent = formatUm(v);
      }
    });

    const presetContainer = this.el<HTMLElement>('tol-presets');
    presetContainer.innerHTML = VALUE_PRESETS.map(
      (v) => `<button type="button" class="preset-btn" data-pre="${v}">${formatDinDecimal(v, 3)}</button>`,
    ).join('');
    presetContainer.querySelectorAll<HTMLButtonElement>('[data-pre]').forEach((b) => {
      b.addEventListener('click', () => {
        this.editorValueMm = Number(b.dataset.pre);
        valInp.value = this.editorValueMm.toFixed(3);
        this.el<HTMLElement>('tol-val-um').textContent = formatUm(this.editorValueMm);
      });
    });

    this.el<HTMLButtonElement>('btn-add-tol').addEventListener('click', () => {
      if (!this.selectedId) {
        this.showToast('Bitte zuerst ein Geometrieelement im 3D-Modell oder Baum auswählen.');
        return;
      }
      const compat = getToleranceCompatibility(this.editorTolType, this.selectedId, this.model);
      if (!compat.allowed) {
        this.showToast(compat.reason);
        return;
      }
      const drf = TOL_META[this.editorTolType].isForm ? [] : [...this.editorDrf];
      this.addTolInternal(this.selectedId, this.editorTolType, this.editorValueMm, drf);
      if (!TOL_META[this.editorTolType].isForm && drf.length === 0) {
        this.showToast(
          `Hinweis: ${TOL_META[this.editorTolType].nameDe} angelegt – bitte noch einen Bezug (A/B/C) zuweisen.`,
        );
      } else {
        this.showToast(
          `${TOL_META[this.editorTolType].nameDe} (${formatDinDecimal(this.editorValueMm, 3)} mm) auf ${this.selectedId} hinzugefügt.`,
        );
      }
      this.refreshAll(true);
    });
  }

  private bindDockablePanels(): void {
    const cols = [this.el<HTMLElement>('dock-left'), this.el<HTMLElement>('dock-right')];

    document.querySelectorAll<HTMLElement>('.panel-grip').forEach((grip) => {
      const panel = grip.closest<HTMLElement>('.panel');
      if (!panel) return;
      grip.addEventListener('dragstart', (e) => {
        this.draggedPanelId = panel.id;
        panel.classList.add('dragging');
        e.dataTransfer?.setData('text/plain', `panel:${panel.id}`);
      });
      grip.addEventListener('dragend', () => {
        panel.classList.remove('dragging');
        this.draggedPanelId = null;
        cols.forEach((c) => c.classList.remove('drag-over-col'));
      });
    });

    cols.forEach((col) => {
      col.addEventListener('dragover', (e) => {
        if (!this.draggedPanelId) return;
        e.preventDefault();
        col.classList.add('drag-over-col');
        const dragged = document.getElementById(this.draggedPanelId);
        if (!dragged) return;
        const afterEl = getPanelAfterY(col, e.clientY, dragged);
        if (afterEl) col.insertBefore(dragged, afterEl);
        else col.appendChild(dragged);
      });
      col.addEventListener('dragleave', () => col.classList.remove('drag-over-col'));
      col.addEventListener('drop', (e) => {
        if (!this.draggedPanelId) return;
        e.preventDefault();
        col.classList.remove('drag-over-col');
      });
    });

    document.querySelectorAll<HTMLButtonElement>('[data-swap]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const panel = btn.closest<HTMLElement>('.panel');
        if (!panel) return;
        const parent = panel.parentElement;
        const targetCol = parent === cols[0] ? cols[1] : cols[0];
        targetCol.appendChild(panel);
      });
    });

    document.querySelectorAll<HTMLButtonElement>('[data-collapse]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const panel = btn.closest<HTMLElement>('.panel');
        if (!panel) return;
        const collapsed = panel.classList.toggle('collapsed');
        btn.textContent = collapsed ? '▸' : '▾';
      });
    });
  }

  private bindGlobalShortcuts(): void {
    this.el<HTMLElement>('ctx-menu').addEventListener('contextmenu', (e) => e.preventDefault());
    this.el<HTMLElement>('inline-popover').addEventListener('contextmenu', (e) => e.preventDefault());

    document.addEventListener('pointerdown', (e) => {
      const target = e.target as HTMLElement | null;
      if (!target) return;
      if (!target.closest('#ctx-menu') && !target.closest('#inline-popover') && !target.closest('.fcf-cell')) {
        this.closePopovers();
      }
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        this.closePopovers();
        return;
      }
      if (e.code === 'Space') {
        const tag = (document.activeElement?.tagName ?? '').toLowerCase();
        if (tag === 'input' || tag === 'select' || tag === 'textarea' || tag === 'button') return;
        e.preventDefault();
        this.el<HTMLButtonElement>('btn-play').click();
      }
    });
  }

  private startAnimLoop(): void {
    const step = (now: number) => {
      this.animRafId = requestAnimationFrame(step);
      const dt = Math.min(0.05, (now - this.lastAnimTime) / 1000);
      this.lastAnimTime = now;

      if (this.deform.enabled && this.deform.playing) {
        this.deform.phase = (this.deform.phase + dt * this.deform.speed * 0.32) % 1;
        this.el<HTMLInputElement>('sl-phase').value = this.deform.phase.toFixed(3);
        this.viewport.syncState({
          datums: this.datums,
          tolerances: this.tolerances,
          deformState: this.deform,
          selectedId: this.selectedId,
          activeEnvelopeTargetId: this.envelopeTargetOverride,
          sdtReport: this.sdtReport,
          rebuildGeometry: true,
        });
        this.updateTelemetryBadge();
        if (now - this.lastAssocUiUpdate >= 120) {
          this.lastAssocUiUpdate = now;
          this.renderAssocSummary();
        }
      }
    };
    this.animRafId = requestAnimationFrame(step);
  }

  public dispose(): void {
    cancelAnimationFrame(this.animRafId);
    this.viewport.dispose();
  }
}

function getPanelAfterY(col: HTMLElement, y: number, dragged: HTMLElement): HTMLElement | null {
  const panels = [...col.querySelectorAll<HTMLElement>('.panel')].filter((p) => p !== dragged);
  let closest: { offset: number; el: HTMLElement | null } = { offset: Number.NEGATIVE_INFINITY, el: null };
  for (const p of panels) {
    const box = p.getBoundingClientRect();
    const offset = y - box.top - box.height / 2;
    if (offset < 0 && offset > closest.offset) {
      closest = { offset, el: p };
    }
  }
  return closest.el;
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
