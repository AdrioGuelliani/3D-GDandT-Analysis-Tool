import { BUILTIN_MODELS } from '../cad/sampleModels';
import { loadStepBuffer } from '../cad/stepLoader';
import type { CadFeature, CadModel } from '../cad/types';
import {
  detectAssemblyMates,
  getPartColorHierarchy,
  hexNumToCss,
  ISO_FIT_PRESETS,
  pickDefaultAssemblyClosing,
  runAssemblyChainSimulation,
} from '../gdt/assemblyChain';
import { computeCombinedEnvelope } from '../gdt/combinedEnvelope';
import {
  DATUM_ASSOC_META,
  DATUM_ASSOC_ORDER,
  formatDatumRef,
  formatDinDecimal,
  formatUm,
  htmlEditableFcfFrame,
  svgDatumBadge,
  svgTolSymbol,
  TOL_META,
  TOL_ORDER,
  usesDiameterZone,
} from '../gdt/dinSymbols';
import {
  analyzeDrf,
  getDatumFormIssues,
  getToleranceCompatibility,
  pickBestDrfFor,
  validateTolerance,
} from '../gdt/dofValidator';
import { runSdtSimulation } from '../gdt/sdtSolver';
import {
  detectSizeFeatureCandidate,
  formatSizeLiveSummary,
  formatSizeLiveTooltip,
  formatSizeSpecLabel,
  htmlSizeSpecFrame,
  SIZE_DEVIATION_PRESETS,
  SIZE_OPERATOR_META,
  SIZE_OPERATOR_ORDER,
} from '../gdt/sizeTolerance';
import {
  createDefaultDatumAssociations,
  DEFAULT_DATUM_ASSOCIATION,
  type AssemblyChainReport,
  type AssemblyClosingSpec,
  type AssemblyMate,
  type AssemblyViewState,
  type ClosingDirection,
  type DatumAssociationMap,
  type DatumAssociationType,
  type DatumLabel,
  type DatumMap,
  type DeformState,
  type MateType,
  type PartDisplayMode,
  type SdtHistogramBin,
  type SdtReport,
  type SizeFeatureKind,
  type SizeOperator,
  type SizeToleranceSpec,
  type ToleranceSpec,
  type ToleranceType,
} from '../gdt/types';
import {
  cloneProjectRecord,
  createProjectId,
  deleteProject,
  deserializeProjectFromJson,
  listProjects,
  sanitizeDatumAssociations,
  type SavedProject,
  saveProject,
  serializeProjectToJson,
} from '../storage/projectStore';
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
  private datumAssociations: DatumAssociationMap = createDefaultDatumAssociations();
  private tolerances: ToleranceSpec[] = [];
  private sizeTolerances: SizeToleranceSpec[] = [];
  private activeDrfSeqKey: string | null = null;
  private selectedId: string | null = null;
  private nextTolId = 1;
  private nextSizeId = 1;

  // Editor form state
  private editorTab: 'gdt' | 'size' = 'gdt';
  private editorTolType: ToleranceType = 'flatness';
  private editorValueMm = 0.02;
  private editorDrf: DatumLabel[] = [];
  private editorSizeOperator: SizeOperator = 'LP';
  private editorSizeUpperMm = 0.05;
  private editorSizeLowerMm = -0.05;
  private editorSizePartnerId: string | null = null;
  private ctxValueMm = 0.02;
  private ctxDrf: DatumLabel[] = [];
  private ctxDrfUserTouched = false;
  private envelopeTargetOverride: string | null = null;
  private functionalLimitMm = 0.1;
  private sdtReport: SdtReport | null = null;

  // Saved projects (IndexedDB) state
  private savedProjects: SavedProject[] = [];
  private activeProjectId: string | null = null;
  private activeBuiltinKey: string | null = 'zylinder';
  private autoSaveTimer: number | null = null;

  // Assembly view & multi-part tolerance chain state
  private assemblyView: AssemblyViewState = {
    partModes: {},
    colorByPart: true,
    explodeFactor: 0,
    showMates: true,
  };
  private assemblyMates: AssemblyMate[] = [];
  private nextMateId = 1;
  private assemblyClosing: AssemblyClosingSpec | null = null;
  private assemblyChainReport: AssemblyChainReport | null = null;
  private sdtTab: 'single' | 'chain' = 'single';
  private showAddMateForm = false;

  // Deformation & overlay state
  private deform: DeformState = {
    enabled: true,
    playing: false,
    phase: 0.22,
    speed: 0.4,
    strength: 1.0,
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
    transparentPart: false,
    partOpacity: 0.26,
    contactPointScale: 1.0,
    generalDevMm: 0.06,
  };
  private phaseDir: 1 | -1 = 1;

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
    this.bindAssemblyControls();
    this.bindProjectManager();
    this.bindDockResizers();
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
    void this.hydrateSavedProjects();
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
    this.toastTimer = window.setTimeout(() => t.classList.remove('visible'), 3200);
  }

  private async hydrateSavedProjects(): Promise<void> {
    this.savedProjects = await listProjects();
    this.populateModelSelect();
  }

  private populateModelSelect(tempCustomName?: string): void {
    const sel = this.el<HTMLSelectElement>('model-select');
    const parts: string[] = [];
    if (tempCustomName) {
      parts.push(`<option value="__custom__">📄 ${escapeHtml(tempCustomName)}</option>`);
    }
    if (this.savedProjects.length > 0) {
      parts.push(
        `<optgroup label="💾 Gespeicherte Projekte">`
        + this.savedProjects
          .map((p) => `<option value="proj:${escapeHtml(p.id)}">📄 ${escapeHtml(p.name)}</option>`)
          .join('')
        + `</optgroup>`,
      );
    }
    parts.push(
      `<optgroup label="📐 Referenzmodelle">`
      + BUILTIN_MODELS.map((m) => `<option value="${m.id}">${escapeHtml(m.label)}</option>`).join('')
      + `</optgroup>`,
    );
    sel.innerHTML = parts.join('');

    if (tempCustomName) {
      sel.value = '__custom__';
    } else if (this.activeProjectId) {
      sel.value = `proj:${this.activeProjectId}`;
    } else if (this.activeBuiltinKey) {
      sel.value = this.activeBuiltinKey;
    }
  }

  private syncDeformSlidersUi(): void {
    const slAmp = document.getElementById('sl-amp') as HTMLInputElement | null;
    const valAmp = document.getElementById('val-amp');
    if (slAmp) slAmp.value = String(Math.round(this.deform.ampScale));
    if (valAmp) valAmp.textContent = `${Math.round(this.deform.ampScale)}×`;

    const slStr = document.getElementById('sl-strength') as HTMLInputElement | null;
    const valStr = document.getElementById('val-strength');
    if (slStr) slStr.value = this.deform.strength.toFixed(2);
    if (valStr) valStr.textContent = `${Math.round(this.deform.strength * 100)}%`;

    const slContact = document.getElementById('sl-contact-size') as HTMLInputElement | null;
    const valContact = document.getElementById('val-contact-size');
    const cScale = this.deform.contactPointScale ?? 1.0;
    if (slContact) slContact.value = cScale.toFixed(1);
    if (valContact) valContact.textContent = `${formatDinDecimal(cScale, 1)}×`;

    const slGen = document.getElementById('sl-general-dev') as HTMLInputElement | null;
    const valGen = document.getElementById('val-general-dev');
    const gDev = this.deform.generalDevMm ?? 0.06;
    if (slGen) slGen.value = gDev.toFixed(2);
    if (valGen) valGen.textContent = gDev <= 1e-6 ? '0 µm (starr)' : formatUm(gDev);

    const togTrans = document.getElementById('tog-transparent') as HTMLButtonElement | null;
    if (togTrans) togTrans.classList.toggle('active', Boolean(this.deform.transparentPart));
    const slOp = document.getElementById('sl-part-opacity') as HTMLInputElement | null;
    const valOp = document.getElementById('val-part-opacity');
    const op = this.deform.partOpacity ?? 0.26;
    if (slOp) slOp.value = op.toFixed(2);
    if (valOp) valOp.textContent = `${Math.round(op * 100)}%`;
  }

  private recommendAmpScale(diag: number): number {
    // Keep a 0.02 mm tolerance clearly visible (~2-3% of viewport) regardless of whether part is 40mm or 500mm!
    const raw = Math.round((Math.max(40, diag) * 1.65) / 5) * 5;
    return Math.max(85, Math.min(600, raw));
  }

  private applyModel(model: CadModel, presetKey?: string): void {
    this.model = model;
    this.activeProjectId = null;
    this.activeBuiltinKey = presetKey ?? null;
    this.datums = { A: null, B: null, C: null };
    this.datumAssociations = createDefaultDatumAssociations();
    this.tolerances = [];
    this.sizeTolerances = [];
    this.activeDrfSeqKey = null;
    this.editorSizePartnerId = null;
    this.nextTolId = 1;
    this.nextSizeId = 1;
    this.envelopeTargetOverride = null;
    this.treeFilterQuery = '';
    this.showAddMateForm = false;
    const filterInp = document.getElementById('tree-filter') as HTMLInputElement | null;
    if (filterInp) filterInp.value = '';

    // Adapt visual amplification scale to part size so deformation is immediately visible on large STEP parts too
    this.deform.ampScale = presetKey ? 85 : this.recommendAmpScale(model.diag);
    this.syncDeformSlidersUi();

    // Reset assembly display & explosion state
    const isAssembly = model.partNames.length > 1;
    this.assemblyView = {
      partModes: {},
      colorByPart: true,
      explodeFactor: 0,
      showMates: true,
    };
    this.syncAssemblyToolbarUi();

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
      // Custom imported STEP file: NEVER auto-assign datums or tolerances — user stays in full control!
      const firstSel = model.features.find((f) => f.selectable) ?? null;
      this.selectedId = firstSel?.id ?? null;
    }

    // Auto-detect mating contacts & default closing chain on multi-part assemblies
    if (isAssembly) {
      this.assemblyMates = detectAssemblyMates(model);
      this.nextMateId = this.assemblyMates.length + 1;
      if (presetKey === 'flansch_baugruppe') {
        this.assemblyClosing = {
          refFeatureId: 'F001',
          targetFeatureId: 'A005',
          direction: 'radial',
          functionalLimitMm: this.functionalLimitMm,
        };
      } else {
        this.assemblyClosing = pickDefaultAssemblyClosing(
          model,
          this.assemblyMates,
          this.functionalLimitMm,
        );
      }
      this.sdtTab = 'chain';
    } else {
      this.assemblyMates = [];
      this.nextMateId = 1;
      this.assemblyClosing = null;
      this.assemblyChainReport = null;
      this.sdtTab = 'single';
    }

    this.viewport.setModel(model);
    this.syncEditorToSelection();
    this.refreshAll(true);
    this.handleViewportHover(null);
  }

  private applySavedProject(proj: SavedProject): void {
    this.model = proj.model;
    this.activeProjectId = proj.id;
    this.activeBuiltinKey = null;
    this.datums = { ...proj.datums };
    this.datumAssociations = sanitizeDatumAssociations(proj.datumAssociations);
    this.tolerances = proj.tolerances.map((t) => ({ ...t, datums: [...t.datums] }));
    this.sizeTolerances = (proj.sizeTolerances ?? []).map((s) => ({ ...s }));
    this.activeDrfSeqKey = null;
    this.editorSizePartnerId = null;
    const maxTid = this.tolerances.reduce((acc, t) => {
      const m = /^T(\d+)$/.exec(t.id);
      return m ? Math.max(acc, Number(m[1])) : acc;
    }, 0);
    this.nextTolId = maxTid + 1;
    const maxSid = this.sizeTolerances.reduce((acc, s) => {
      const m = /^S(\d+)$/.exec(s.id);
      return m ? Math.max(acc, Number(m[1])) : acc;
    }, 0);
    this.nextSizeId = maxSid + 1;
    this.envelopeTargetOverride = null;
    this.treeFilterQuery = '';
    this.showAddMateForm = false;
    const filterInp = document.getElementById('tree-filter') as HTMLInputElement | null;
    if (filterInp) filterInp.value = '';

    this.functionalLimitMm = proj.functionalLimitMm || 0.1;
    this.assemblyView = {
      partModes: { ...(proj.assemblyView?.partModes ?? {}) },
      colorByPart: proj.assemblyView?.colorByPart ?? true,
      explodeFactor: proj.assemblyView?.explodeFactor ?? 0,
      showMates: proj.assemblyView?.showMates ?? true,
    };
    this.assemblyMates = (proj.assemblyMates ?? []).map((m) => ({ ...m }));
    const maxMid = this.assemblyMates.reduce((acc, m) => {
      const rx = /^M(\d+)$/.exec(m.id);
      return rx ? Math.max(acc, Number(rx[1])) : acc;
    }, 0);
    this.nextMateId = maxMid + 1;
    this.assemblyClosing = proj.assemblyClosing ? { ...proj.assemblyClosing } : null;

    const isAssembly = this.model.partNames.length > 1;
    this.sdtTab = isAssembly ? 'chain' : 'single';
    if (typeof proj.deform?.ampScale === 'number') {
      this.deform.ampScale = proj.deform.ampScale;
    } else {
      this.deform.ampScale = this.recommendAmpScale(this.model.diag);
    }
    if (typeof proj.deform?.contactPointScale === 'number') {
      this.deform.contactPointScale = proj.deform.contactPointScale;
    }
    if (typeof proj.deform?.generalDevMm === 'number') {
      this.deform.generalDevMm = proj.deform.generalDevMm;
    }
    if (typeof proj.deform?.transparentPart === 'boolean') {
      this.deform.transparentPart = proj.deform.transparentPart;
    }
    if (typeof proj.deform?.partOpacity === 'number') {
      this.deform.partOpacity = proj.deform.partOpacity;
    }
    this.deform.playing = false;
    this.syncDeformSlidersUi();
    this.syncAssemblyToolbarUi();

    const firstSel = this.model.features.find((f) => f.selectable) ?? null;
    this.selectedId = firstSel?.id ?? null;

    this.populateModelSelect();
    this.viewport.setModel(this.model);
    this.syncEditorToSelection();
    this.refreshAll(true, false);
    this.handleViewportHover(null);
  }

  private buildProjectSnapshot(id: string, name: string, createdAt?: number): SavedProject {
    const now = Date.now();
    return {
      id,
      name,
      sourceFileName: this.model.name,
      createdAt: createdAt ?? now,
      updatedAt: now,
      model: { ...this.model, name },
      datums: { ...this.datums },
      datumAssociations: { ...this.datumAssociations },
      tolerances: this.tolerances.map((t) => ({ ...t, datums: [...t.datums] })),
      sizeTolerances: this.sizeTolerances.map((s) => ({ ...s })),
      assemblyMates: this.assemblyMates.map((m) => ({ ...m })),
      assemblyClosing: this.assemblyClosing ? { ...this.assemblyClosing } : null,
      assemblyView: {
        ...this.assemblyView,
        partModes: { ...this.assemblyView.partModes },
      },
      functionalLimitMm: this.functionalLimitMm,
      deform: {
        ampScale: this.deform.ampScale,
        strength: this.deform.strength,
        contactPointScale: this.deform.contactPointScale ?? 1.0,
        generalDevMm: this.deform.generalDevMm ?? 0.06,
        transparentPart: Boolean(this.deform.transparentPart),
        partOpacity: this.deform.partOpacity ?? 0.26,
      },
    };
  }

  private scheduleAutoSave(): void {
    if (!this.activeProjectId) return;
    if (this.autoSaveTimer !== null) window.clearTimeout(this.autoSaveTimer);
    const targetId = this.activeProjectId;
    this.autoSaveTimer = window.setTimeout(() => {
      this.autoSaveTimer = null;
      if (this.activeProjectId !== targetId) return;
      const existing = this.savedProjects.find((p) => p.id === targetId);
      if (!existing) return;
      const snap = this.buildProjectSnapshot(targetId, existing.name, existing.createdAt);
      void saveProject(snap).then(() => {
        const idx = this.savedProjects.findIndex((p) => p.id === targetId);
        if (idx >= 0) this.savedProjects[idx] = snap;
      });
    }, 350);
  }

  private syncAssemblyToolbarUi(): void {
    const isAssembly = this.model.partNames.length > 1;
    const bar = document.getElementById('assembly-bar');
    if (bar) bar.style.display = isAssembly ? 'flex' : 'none';
    const togMates = document.getElementById('tog-mates') as HTMLButtonElement | null;
    if (togMates) {
      togMates.style.display = isAssembly ? '' : 'none';
      togMates.classList.toggle('active', this.assemblyView.showMates);
    }
    const slExp = document.getElementById('sl-explode') as HTMLInputElement | null;
    const valExp = document.getElementById('val-explode');
    if (slExp) slExp.value = this.assemblyView.explodeFactor.toFixed(2);
    if (valExp) valExp.textContent = `${Math.round(this.assemblyView.explodeFactor * 100)}%`;
    const colBtn = document.getElementById('btn-part-colors') as HTMLButtonElement | null;
    colBtn?.classList.toggle('active', this.assemblyView.colorByPart);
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

  private upsertSizeTolInternal(
    targetId: string,
    kind: SizeFeatureKind,
    nominalMm: number,
    upperDevMm: number,
    lowerDevMm: number,
    secondaryTargetId?: string,
    operator: SizeOperator = this.editorSizeOperator,
  ): { spec: SizeToleranceSpec; updated: boolean } {
    const hi = Math.max(upperDevMm, lowerDevMm);
    const lo = Math.min(upperDevMm, lowerDevMm);
    const existing = this.sizeTolerances.find((s) => {
      if (s.kind !== kind || s.operator !== operator) return false;
      if (kind === 'parallel_planes') {
        return (
          (s.targetId === targetId && s.secondaryTargetId === secondaryTargetId)
          || (s.targetId === secondaryTargetId && s.secondaryTargetId === targetId)
        );
      }
      return s.targetId === targetId;
    });
    if (existing) {
      existing.nominalMm = nominalMm;
      existing.upperDevMm = hi;
      existing.lowerDevMm = lo;
      existing.active = true;
      return { spec: existing, updated: true };
    }
    const spec: SizeToleranceSpec = {
      id: `S${this.nextSizeId++}`,
      targetId,
      secondaryTargetId,
      kind,
      operator,
      nominalMm,
      upperDevMm: hi,
      lowerDevMm: lo,
      active: true,
    };
    this.sizeTolerances.push(spec);
    return { spec, updated: false };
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

    // Sync default opposite parallel plane partner for ISO 14405-1 size editor
    const sizeCand = detectSizeFeatureCandidate(this.selectedId, this.model);
    if (sizeCand.eligible && sizeCand.kind === 'parallel_planes' && sizeCand.oppositePlanes?.length) {
      if (!sizeCand.oppositePlanes.some((p) => p.partnerId === this.editorSizePartnerId)) {
        this.editorSizePartnerId = sizeCand.oppositePlanes[0].partnerId;
      }
    } else {
      this.editorSizePartnerId = null;
    }
  }

  private refreshAll(rebuildGeometry: boolean, allowAutoSave = true): void {
    this.sdtReport = runSdtSimulation(
      this.model,
      this.datums,
      this.tolerances,
      this.envelopeTargetOverride,
      this.selectedId,
      this.functionalLimitMm,
    );

    if (this.model.partNames.length > 1 && this.assemblyClosing) {
      this.assemblyClosing.functionalLimitMm = this.functionalLimitMm;
      this.assemblyChainReport = runAssemblyChainSimulation(
        this.model,
        this.tolerances,
        this.assemblyMates,
        this.assemblyClosing,
      );
    } else {
      this.assemblyChainReport = null;
    }

    // Ensure activeDrfSeqKey still points to an existing DRF sequence (or fallback to Auto)
    if (this.activeDrfSeqKey && this.activeDrfSeqKey !== '__global__') {
      const validKeys = new Set(this.getDistinctDrfSequences().map((x) => x.key));
      if (!validKeys.has(this.activeDrfSeqKey)) {
        this.activeDrfSeqKey = null;
      }
    }

    this.viewport.syncState({
      datums: this.datums,
      datumAssociations: this.datumAssociations,
      tolerances: this.tolerances,
      sizeTolerances: this.sizeTolerances,
      activeDrfSeqKey: this.activeDrfSeqKey,
      deformState: this.deform,
      selectedId: this.selectedId,
      activeEnvelopeTargetId: this.envelopeTargetOverride,
      sdtReport: this.sdtReport,
      assemblyView: this.assemblyView,
      assemblyMates: this.assemblyMates,
      assemblyChainReport: this.assemblyChainReport,
      rebuildGeometry,
    });

    this.renderFeatureTree();
    this.renderDrfPanel();
    this.renderEditorControls();
    this.renderToleranceList();
    this.renderEnvelopePanel();
    this.renderSdtPanel();
    this.updateTelemetryBadge();
    if (allowAutoSave) this.scheduleAutoSave();
  }

  private updateTelemetryBadge(): void {
    const tel = this.viewport.getTelemetry();
    const badge = this.el<HTMLElement>('pb-util');
    const hasActiveTol =
      this.tolerances.some((t) => t.active) || this.sizeTolerances.some((s) => s.active);
    const failedSize = tel.sizeMeasurements.find((m) => !m.inTolerance);
    const freeMm = this.deform.generalDevMm ?? 0.06;
    if (!this.deform.enabled) {
      badge.textContent = 'Nominal (0%)';
    } else if (!hasActiveTol) {
      badge.textContent = freeMm > 1e-6 ? `Frei (${formatUm(freeMm)})` : 'Keine Toleranz';
    } else if (failedSize) {
      badge.textContent = `${SIZE_OPERATOR_META[failedSize.operator].symbol} Außerhalb ✗`;
    } else {
      const pct = Math.min(100, tel.maxUtilPct);
      badge.textContent = pct > 0 ? `Max ${pct}% · In Zone ✓` : 'In Zone ✓';
    }
  }

  /* ==================== RENDER: FEATURE TREE ==================== */
  private renderFeatureTree(): void {
    const container = this.el<HTMLElement>('feature-tree');
    const selectables = this.model.features.filter((f) => f.selectable);
    this.el<HTMLElement>('tree-count').textContent = String(selectables.length);
    const q = this.treeFilterQuery;
    const isAssembly = this.model.partNames.length > 1;
    const isLight = document.documentElement.dataset.theme === 'light';
    const useHierarchy = isAssembly && this.assemblyView.colorByPart;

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

    const isolatedPart = isAssembly
      ? (() => {
          const vis = this.model.partNames.filter(
            (p) => (this.assemblyView.partModes[p] ?? 'solid') !== 'hidden',
          );
          return vis.length === 1 ? vis[0] : null;
        })()
      : null;

    let html = '';
    for (const [partName, feats] of byPart.entries()) {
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

      const mode: PartDisplayMode = this.assemblyView.partModes[partName] ?? 'solid';
      const partIdx = Math.max(0, this.model.partNames.indexOf(partName));
      const shades = useHierarchy
        ? getPartColorHierarchy(partIdx, isLight, this.model.partColors?.[partName])
        : null;
      const swatchCss = shades ? hexNumToCss(shades.primary) : null;
      const derivedCss = shades ? hexNumToCss(shades.derived) : null;
      const isIso = isolatedPart === partName;
      const headCls = [
        'tree-part-head',
        mode === 'hidden' ? 'is-hidden' : '',
        mode === 'ghost' ? 'is-ghost' : '',
      ]
        .filter(Boolean)
        .join(' ');

      html += `<div class="${headCls}">`
        + `<span class="tree-part-left">`
        + (swatchCss ? `<span class="part-color-dot" style="background:${swatchCss}"></span>` : '')
        + `<span class="tree-part-title" title="${escapeHtml(partName)}">${escapeHtml(partName)}</span>`
        + `</span>`;

      if (isAssembly) {
        html += `<span class="part-actions">`
          + `<button type="button" class="part-act-btn ${mode === 'hidden' ? 'active' : ''}" data-part-hide="${escapeHtml(partName)}" title="${mode === 'hidden' ? 'Bauteil einblenden' : 'Bauteil ausblenden'}">${mode === 'hidden' ? '◌' : '👁'}</button>`
          + `<button type="button" class="part-act-btn ${mode === 'ghost' ? 'active' : ''}" data-part-ghost="${escapeHtml(partName)}" title="${mode === 'ghost' ? 'Deckend darstellen' : 'Halbtransparent (Geist)'}">◐</button>`
          + `<button type="button" class="part-act-btn ${isIso ? 'active' : ''}" data-part-isolate="${escapeHtml(partName)}" title="${isIso ? 'Alle Bauteile wieder anzeigen' : 'Nur dieses Bauteil isolieren'}">◎</button>`
          + `</span>`;
      } else {
        html += `<span>${integral.length} Flächen</span>`;
      }
      html += `</div>`;

      for (const f of ordered) {
        const isSel = f.id === this.selectedId;
        const datumLbls = (['A', 'B', 'C'] as DatumLabel[]).filter((l) => this.datums[l] === f.id);
        const tolCount = this.tolerances.filter((t) => t.active && t.targetId === f.id).length;
        const activeSizeOps = Array.from(
          new Set(
            this.sizeTolerances
              .filter((s) => s.active && (s.targetId === f.id || s.secondaryTargetId === f.id))
              .map((s) => s.operator),
          ),
        );

        const cls = [
          'tree-item',
          isSel ? 'selected' : '',
          f.derived ? 'derived' : '',
          !f.selectable ? 'disabled-feat' : '',
          mode === 'hidden' ? 'part-hidden' : '',
        ]
          .filter(Boolean)
          .join(' ');
        const dotColor = f.derived && derivedCss ? derivedCss : typeColors[f.type];
        const borderStyle = f.derived && derivedCss ? ` style="border-left-color:${derivedCss}"` : '';

        html += `<button type="button" class="${cls}"${borderStyle} data-feat-id="${f.id}" ${f.selectable ? '' : 'disabled'}>`
          + `<span class="tree-type-dot" style="background:${dotColor}"></span>`
          + `<span class="tree-name" title="${escapeHtml(f.name)}">${escapeHtml(f.name)}</span>`
          + `<span class="tree-tags">`
          + datumLbls.map((l) => svgDatumBadge(l, true)).join('')
          + activeSizeOps
            .map((op) => {
              const om = SIZE_OPERATOR_META[op];
              const lbl = op === 'E' ? 'Ⓔ' : op;
              return `<span class="tree-lp-badge op-${op}" title="${escapeHtml(`${om.nameDe} ${om.symbol} aktiv`)}">${lbl}</span>`;
            })
            .join('')
          + (tolCount > 0 ? `<span class="panel-badge">${tolCount}</span>` : '')
          + `</span></button>`;
      }
    }
    if (!html) {
      html = `<div style="color:var(--text-muted); font-size:11px; padding:6px 2px;">Keine Elemente für „${escapeHtml(q)}“ gefunden.</div>`;
    }
    container.innerHTML = html;

    // Bind per-part visibility / ghost / isolate buttons
    container.querySelectorAll<HTMLButtonElement>('[data-part-hide]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const pn = btn.dataset.partHide!;
        const cur = this.assemblyView.partModes[pn] ?? 'solid';
        this.assemblyView.partModes[pn] = cur === 'hidden' ? 'solid' : 'hidden';
        this.refreshAll(true);
      });
    });

    container.querySelectorAll<HTMLButtonElement>('[data-part-ghost]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const pn = btn.dataset.partGhost!;
        const cur = this.assemblyView.partModes[pn] ?? 'solid';
        this.assemblyView.partModes[pn] = cur === 'ghost' ? 'solid' : 'ghost';
        this.refreshAll(true);
      });
    });

    container.querySelectorAll<HTMLButtonElement>('[data-part-isolate]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const pn = btn.dataset.partIsolate!;
        const visibleParts = this.model.partNames.filter(
          (p) => (this.assemblyView.partModes[p] ?? 'solid') !== 'hidden',
        );
        if (visibleParts.length === 1 && visibleParts[0] === pn) {
          this.assemblyView.partModes = {};
          this.showToast('Alle Bauteile wieder eingeblendet.');
        } else {
          for (const p of this.model.partNames) {
            this.assemblyView.partModes[p] = p === pn ? 'solid' : 'hidden';
          }
          this.showToast(`Bauteil „${pn}“ isoliert.`);
        }
        this.refreshAll(true);
      });
    });

    container.querySelectorAll<HTMLButtonElement>('.tree-item[data-feat-id]').forEach((btn) => {
      const fid = btn.dataset.featId!;
      btn.addEventListener('click', () => {
        const feat = this.model.features.find((f) => f.id === fid);
        if (feat && (this.assemblyView.partModes[feat.partName] ?? 'solid') === 'hidden') {
          this.assemblyView.partModes[feat.partName] = 'solid';
        }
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
  private getDistinctDrfSequences(): Array<{ key: string; seq: DatumLabel[]; count: number }> {
    const map = new Map<string, { key: string; seq: DatumLabel[]; count: number }>();
    for (const tol of this.tolerances) {
      if (!tol.active || tol.datums.length === 0) continue;
      const valid = tol.datums.filter((d) => !!this.datums[d]);
      if (valid.length === 0) continue;
      const key = valid.join('|');
      const prev = map.get(key);
      if (prev) prev.count++;
      else map.set(key, { key, seq: valid, count: 1 });
    }
    return [...map.values()];
  }

  private renderAssocSummary(): void {
    const tel = this.viewport.getTelemetry();
    const assocEl = this.el<HTMLElement>('drf-assoc-summary');
    if (this.deform.showAssocDatums && (tel.assocPlanes.length > 0 || tel.assocAxes.length > 0)) {
      const seq = tel.displayedAssocDrf?.sequence ?? [];
      const rankNames = ['Primär', 'Sekundär', 'Tertiär'];
      const rankOf = (lbl: DatumLabel): string => {
        const idx = seq.indexOf(lbl);
        return idx >= 0 && idx < rankNames.length ? rankNames[idx] : '';
      };

      const lines: string[] = [];
      if (tel.displayedDrfSeqKey) {
        const modeLabel =
          this.activeDrfSeqKey === '__global__'
            ? 'Gesamtmodell'
            : this.activeDrfSeqKey
              ? 'Spezifikations-DRF'
              : 'Auto (gewählte Spezifikation)';
        lines.push(
          `<div style="font-weight:700; border-bottom:1px solid rgba(16,185,129,0.25); padding-bottom:3px; margin-bottom:2px;">`
            + `Bezugssystem [${tel.displayedDrfSeqKey.replace(/\|/g, ' | ')}] · ${modeLabel}`
            + `</div>`,
        );
      }

      for (const ap of tel.assocPlanes) {
        const role = rankOf(ap.label);
        const roleTag = role ? ` · ${role}` : '';
        const ptWord = ap.contactPoints.length === 1 ? 'Hochpunkt' : 'Hochpunkte';
        if (ap.association === 'GM') {
          const maxDev = Math.max(ap.maxGapMm, ap.maxPenetrationMm);
          lines.push(
            `<div><strong>◫ Bezug ${ap.label}[GM] (${ap.featId}${roleTag})</strong>: KMG-Ausgleichsebene (ohne Kontakt) · Kippung ${formatDinDecimal(ap.tiltDeg, 3)}° · Abw. ±${formatUm(maxDev)}</div>`,
          );
        } else if (ap.association === 'GE') {
          lines.push(
            `<div><strong>◫ Bezug ${ap.label}[GE] (${ap.featId}${roleTag})</strong>: Gauß außen (ISO 2024) · ${ap.contactPoints.length} ${ptWord} · Kippung ${formatDinDecimal(ap.tiltDeg, 3)}° · Max. Spalt ${formatUm(ap.maxGapMm)}</div>`,
          );
        } else {
          lines.push(
            `<div><strong>◫ Bezug ${ap.label}[CE] (${ap.featId}${roleTag})</strong>: Prüfplatte berührt ${ap.contactPoints.length} ${ptWord} · Kippung ${formatDinDecimal(ap.tiltDeg, 3)}° · Max. Spalt ${formatUm(ap.maxGapMm)}</div>`,
          );
        }
      }
      for (const aa of tel.assocAxes) {
        const role = rankOf(aa.label);
        const roleTag = role ? ` · ${role}` : '';
        const isCone = aa.radiusMin !== undefined;
        const baseKind = isCone
          ? aa.isInternal
            ? 'Pferchkegel'
            : 'Hüllkegel'
          : aa.isInternal
            ? 'Pferchzylinder'
            : 'Hüllzylinder';
        const kind =
          aa.association === 'GM'
            ? isCone
              ? 'KMG-Gauß-Kegel (Ausgleichsachse)'
              : 'KMG-Gauß-Zylinder (Ausgleichsachse)'
            : aa.association === 'GE'
              ? `Gauß-${baseKind} (ISO 2024)`
              : `${baseKind} + ideale Bezugsachse`;
        lines.push(
          `<div><strong>◫ Bezug ${aa.label}[${aa.association}] (${aa.featId}${roleTag})</strong>: ${kind} · Abweichung ${formatUm(aa.maxDeviationMm)}</div>`,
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
        const assoc = this.datumAssociations[lbl] ?? DEFAULT_DATUM_ASSOCIATION;
        const assocMeta = DATUM_ASSOC_META[assoc];
        const assocRow = feat
          ? `<div class="drf-assoc-row">`
            + `<span class="drf-assoc-label ${assoc === 'GM' ? 'is-gm' : ''}" title="${escapeHtml(assocMeta.description)}">${escapeHtml(assocMeta.compactDe)}</span>`
            + `<div class="assoc-seg" role="group" aria-label="ISO 5459 Assoziation für Bezug ${lbl}">`
            + DATUM_ASSOC_ORDER.map((code) => {
                const m = DATUM_ASSOC_META[code];
                const isAct = assoc === code;
                const actCls = isAct ? (code === 'GM' ? ' active-gm' : ' active') : '';
                return `<button type="button" class="assoc-seg-btn${actCls}" data-assoc-datum="${lbl}" data-assoc-mode="${code}" title="${escapeHtml(`${m.shortLabel} ${m.nameDe} (${m.normRef}): ${m.description}`)}">${m.shortLabel}</button>`;
              }).join('')
            + `</div></div>`
          : '';
        return `<div class="drf-slot">`
          + `<div class="drf-slot-main">`
          + `<span class="drf-drag-chip" draggable="true" data-drag-datum="${lbl}" title="Auf 3D-Fläche oder Baum ziehen, um Bezug ${lbl} zuzuweisen">${svgDatumBadge(lbl, !!feat)}</span>`
          + `<span class="drf-slot-val ${feat ? '' : 'empty'}" title="${feat ? escapeHtml(feat.name) : 'Noch nicht zugewiesen'}">${feat ? escapeHtml(feat.name) : 'Nicht zugewiesen'}</span>`
          + `<button type="button" class="btn btn-sm" data-assign-datum="${lbl}" title="Aktuell ausgewähltes Element als Bezug ${lbl} setzen">← Wahl</button>`
          + (feat
            ? `<button type="button" class="panel-head-btn" data-clear-datum="${lbl}" title="Bezug ${lbl} entfernen">×</button>`
            : '')
          + `</div>`
          + assocRow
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

    slotsEl.querySelectorAll<HTMLButtonElement>('[data-assoc-datum]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const lbl = btn.dataset.assocDatum as DatumLabel;
        const mode = btn.dataset.assocMode as DatumAssociationType;
        this.setDatumAssociation(lbl, mode);
      });
    });

    const allDofs = ['Tx', 'Ty', 'Tz', 'Rx', 'Ry', 'Rz'];
    this.el<HTMLElement>('drf-dof-pills').innerHTML = allDofs
      .map(
        (d) =>
          `<span class="dof-pill ${analysis.lockedDofs.includes(d) ? 'locked' : ''}">${d}</span>`,
      )
      .join('');

    // Per-Specification ISO 5459 DRF Switcher (shows independent datum hierarchies per tolerance!)
    const swEl = document.getElementById('drf-spec-switcher');
    if (swEl) {
      const seqs = this.getDistinctDrfSequences();
      const globalKey = (['A', 'B', 'C'] as DatumLabel[]).filter((l) => !!this.datums[l]).join('|');
      const showSwitcher =
        seqs.length >= 2 || (seqs.length === 1 && globalKey && seqs[0].key !== globalKey);
      if (showSwitcher) {
        const pills: string[] = [
          `<button type="button" class="drf-spec-pill ${this.activeDrfSeqKey === null ? 'active' : ''}" data-drf-seq="" title="Automatisch das Bezugssystem der aktuell gewählten Toleranz anzeigen">Auto</button>`,
        ];
        if (globalKey) {
          pills.push(
            `<button type="button" class="drf-spec-pill ${this.activeDrfSeqKey === '__global__' ? 'active' : ''}" data-drf-seq="__global__" title="Gesamthierarchie ${globalKey.replace(/\|/g, ' → ')} anzeigen">Global ${globalKey.replace(/\|/g, '|')}</button>`,
          );
        }
        for (const s of seqs) {
          pills.push(
            `<button type="button" class="drf-spec-pill ${this.activeDrfSeqKey === s.key ? 'active' : ''}" data-drf-seq="${s.key}" title="Eigenes ISO-5459-Bezugssystem [${s.seq.join(' | ')}] (${s.count} Spezifikation${s.count > 1 ? 'en' : ''})">[${s.seq.join('|')}]</button>`,
          );
        }
        swEl.innerHTML = `<div class="drf-spec-bar">`
          + `<div class="drf-spec-head"><span>Spezifikations-DRF (ISO 5459)</span><span>${seqs.length} Systeme</span></div>`
          + `<div class="drf-spec-pills">${pills.join('')}</div>`
          + `</div>`;
        swEl.querySelectorAll<HTMLButtonElement>('[data-drf-seq]').forEach((btn) => {
          btn.addEventListener('click', () => {
            const val = btn.dataset.drfSeq ?? '';
            this.activeDrfSeqKey = val === '' ? null : val;
            this.refreshAll(true, false);
          });
        });
      } else {
        swEl.innerHTML = '';
      }
    }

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

  private setDatumAssociation(label: DatumLabel, assoc: DatumAssociationType): void {
    if (this.datumAssociations[label] === assoc) return;
    this.datumAssociations[label] = assoc;
    const meta = DATUM_ASSOC_META[assoc];
    this.showToast(`Bezug ${label} → ${meta.shortLabel} ${meta.nameDe}`);
    this.refreshAll(true);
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
          this.datumAssociations[other] = DEFAULT_DATUM_ASSOCIATION;
        }
      }
    } else {
      this.datumAssociations[label] = DEFAULT_DATUM_ASSOCIATION;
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
    // Sync segmented tab visibility (Form & Lage vs. Größenmaß (LP))
    const gdtPane = document.getElementById('editor-gdt-pane');
    const sizePane = document.getElementById('editor-size-pane');
    if (gdtPane) gdtPane.style.display = this.editorTab === 'gdt' ? 'flex' : 'none';
    if (sizePane) sizePane.style.display = this.editorTab === 'size' ? 'flex' : 'none';
    document.querySelectorAll<HTMLButtonElement>('[data-editor-tab]').forEach((btn) => {
      const isAct = btn.dataset.editorTab === this.editorTab;
      btn.classList.toggle('active', isAct);
      btn.setAttribute('aria-selected', isAct ? 'true' : 'false');
    });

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

    // DRF toggle row with live precedence rank badges (1, 2, 3) so [B|A] vs [A|B] is explicit
    const isForm = TOL_META[this.editorTolType].isForm;
    const drfPicks = this.el<HTMLElement>('tol-drf-picks');
    this.el<HTMLElement>('tol-drf-hint').textContent = isForm
      ? 'Formtoleranz – kein Bezug zulässig'
      : this.editorDrf.length > 0
        ? `Reihenfolge: ${this.editorDrf.join(' | ')}`
        : 'Klick-Reihenfolge = Primär → Sek. → Tert.';

    drfPicks.innerHTML = (['A', 'B', 'C'] as DatumLabel[])
      .map((lbl) => {
        const assigned = !!this.datums[lbl];
        const rankIdx = !isForm ? this.editorDrf.indexOf(lbl) : -1;
        const active = rankIdx >= 0;
        const disabled = isForm || !assigned;
        const refLbl = formatDatumRef(lbl, this.datumAssociations);
        const rankSup = active ? `<sup class="drf-rank-sup">${rankIdx + 1}</sup>` : '';
        return `<button type="button" class="drf-pick-btn ${active ? 'active' : ''}" data-drf-lbl="${lbl}" ${disabled ? 'disabled' : ''} title="${assigned ? `Bezug ${refLbl} (${this.datums[lbl]}) – Klick-Reihenfolge bestimmt Primär/Sekundär/Tertiär` : `Bezug ${lbl} ist nicht belegt`}">${rankSup}${refLbl}</button>`;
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

    this.renderSizeEditorControls();
  }

  private renderSizeEditorControls(): void {
    const pane = document.getElementById('editor-size-pane');
    if (!pane) return;

    const cand = detectSizeFeatureCandidate(this.selectedId, this.model);
    if (!cand.eligible || !cand.kind) {
      pane.innerHTML = `<div class="alert-box alert-warn">`
        + `<strong>Kein lineares Größenelement</strong>`
        + `<span>${escapeHtml(cand.reason)}</span>`
        + `</div>`
        + `<div style="font-size:10.5px; color:var(--text-muted);">Zulässig nach DIN EN ISO 14405-1: Zylinder (⌀), Kugel (S⌀) oder zwei gegenüberliegende parallele Ebenen.</div>`;
      return;
    }

    let nominalMm = cand.nominalMm ?? 0;
    let partnerId: string | undefined;
    let partnerSelectHtml = '';
    if (cand.kind === 'parallel_planes' && cand.oppositePlanes && cand.oppositePlanes.length > 0) {
      const picked =
        cand.oppositePlanes.find((p) => p.partnerId === this.editorSizePartnerId)
        ?? cand.oppositePlanes[0];
      this.editorSizePartnerId = picked.partnerId;
      partnerId = picked.partnerId;
      nominalMm = picked.nominalMm;
      partnerSelectHtml = `<div class="form-row">`
        + `<label class="form-label" for="size-partner-sel"><span>Gegenebene</span><span>${picked.isInternal ? 'Innenmaß (Nut)' : 'Außenmaß'}</span></label>`
        + `<select id="size-partner-sel" class="form-select">`
        + cand.oppositePlanes
          .map(
            (p) =>
              `<option value="${p.partnerId}" ${p.partnerId === picked.partnerId ? 'selected' : ''}>${escapeHtml(p.partnerName)} (${formatDinDecimal(p.nominalMm, 2)} mm)</option>`,
          )
          .join('')
        + `</select></div>`;
    }

    const prefix =
      cand.kind === 'cylinder_diameter' ? '⌀' : cand.kind === 'sphere_diameter' ? 'S⌀' : '';
    const kindLbl =
      cand.kind === 'cylinder_diameter'
        ? cand.isInternal
          ? 'Innenzylinder (Bohrung)'
          : 'Außenzylinder (Welle/Zapfen)'
        : cand.kind === 'sphere_diameter'
          ? 'Kugel'
          : 'Paralleles Ebenenpaar';

    const hi = Math.max(this.editorSizeUpperMm, this.editorSizeLowerMm);
    const lo = Math.min(this.editorSizeUpperMm, this.editorSizeLowerMm);
    const tolBand = hi - lo;
    const minLim = nominalMm + lo;
    const maxLim = nominalMm + hi;

    const selOp = this.editorSizeOperator;
    const opMeta = SIZE_OPERATOR_META[selOp];
    const shortSub: Record<SizeOperator, string> = {
      LP: '2-Punkt',
      GG: 'Gauß L₂',
      GX: 'Pferch',
      GN: 'Hüll',
      GC: 'Minimax',
      E: 'Taylor',
    };

    const existing = this.sizeTolerances.find((s) => {
      if (s.kind !== cand.kind || s.operator !== selOp) return false;
      if (cand.kind === 'parallel_planes') {
        return (
          (s.targetId === cand.targetId && s.secondaryTargetId === partnerId)
          || (s.targetId === partnerId && s.secondaryTargetId === cand.targetId)
        );
      }
      return s.targetId === cand.targetId;
    });

    const opGridHtml = `<div class="form-row">`
      + `<span class="form-label"><span>Spezifikationsoperator</span><span>ISO 14405-1</span></span>`
      + `<div class="size-op-grid" id="size-op-grid">`
      + SIZE_OPERATOR_ORDER.map((op) => {
        const m = SIZE_OPERATOR_META[op];
        const isAct = op === selOp;
        return `<button type="button" class="size-op-btn ${isAct ? 'active' : ''}" data-size-op="${op}" style="--op-color:${m.color}" title="${escapeHtml(`${m.nameDe} (${m.dinRef}): ${m.description}`)}">`
          + `<span class="size-op-btn-sym">${m.symbol}</span>`
          + `<span class="size-op-btn-lbl">${shortSub[op]}</span>`
          + `</button>`;
      }).join('')
      + `</div>`
      + `<div class="size-op-desc" style="--op-color:${opMeta.color}">`
      + `<div class="size-op-desc-head"><span>${escapeHtml(opMeta.nameDe)}</span><span class="size-op-desc-ref">${escapeHtml(opMeta.dinRef.replace('DIN EN ', ''))}</span></div>`
      + `<div>${escapeHtml(opMeta.description)}</div>`
      + `</div>`
      + `</div>`;

    const actionNoun = selOp === 'E' ? `Hüllbedingung ${opMeta.symbol}` : `Größenmaß ${opMeta.symbol}`;

    pane.innerHTML = `<div class="size-info-card" style="border-color:${opMeta.color}59; background:${opMeta.color}14">`
      + `<div class="size-info-top">`
      + `<span class="size-info-nom">${prefix}${formatDinDecimal(nominalMm, 2)} mm</span>`
      + `<span class="size-op-badge op-${selOp}" title="${escapeHtml(`${opMeta.nameDe} (${opMeta.dinRef})`)}">${opMeta.symbol} ${shortSub[selOp]}</span>`
      + `</div>`
      + `<div class="size-info-sub">${escapeHtml(kindLbl)} · ${escapeHtml(cand.targetId)}${partnerId ? ` ↔ ${escapeHtml(partnerId)}` : ''}</div>`
      + `</div>`
      + opGridHtml
      + partnerSelectHtml
      + `<div class="size-dev-grid">`
      + `<div class="form-row">`
      + `<label class="form-label" for="size-upper"><span>Oberes Abmaß ES</span></label>`
      + `<input type="number" id="size-upper" class="form-input form-input-mono" min="-2" max="2" step="0.005" value="${this.editorSizeUpperMm.toFixed(3)}" />`
      + `</div>`
      + `<div class="form-row">`
      + `<label class="form-label" for="size-lower"><span>Unteres Abmaß EI</span></label>`
      + `<input type="number" id="size-lower" class="form-input form-input-mono" min="-2" max="2" step="0.005" value="${this.editorSizeLowerMm.toFixed(3)}" />`
      + `</div>`
      + `</div>`
      + `<div class="size-limits-preview">`
      + `<span>${prefix}${formatDinDecimal(minLim, 3)} … ${formatDinDecimal(maxLim, 3)} mm</span>`
      + `<span>T = ${formatUm(tolBand)}</span>`
      + `</div>`
      + `<div class="preset-row">`
      + SIZE_DEVIATION_PRESETS.map(
        (p, idx) =>
          `<button type="button" class="preset-btn" data-size-preset="${idx}" title="${escapeHtml(p.hint)}">${escapeHtml(p.label)}</button>`,
      ).join('')
      + `</div>`
      + `<button type="button" id="btn-add-size-tol" class="btn btn-size-primary" ${tolBand <= 1e-6 ? 'disabled' : ''}>`
      + `${existing ? `✓ ${actionNoun} aktualisieren` : `+ ${actionNoun} hinzufügen`}`
      + `</button>`;

    pane.querySelectorAll<HTMLButtonElement>('[data-size-op]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const op = btn.dataset.sizeOp as SizeOperator;
        if (op && op !== this.editorSizeOperator) {
          this.editorSizeOperator = op;
          this.renderSizeEditorControls();
        }
      });
    });

    pane.querySelector<HTMLSelectElement>('#size-partner-sel')?.addEventListener('change', (e) => {
      this.editorSizePartnerId = (e.target as HTMLSelectElement).value;
      this.renderSizeEditorControls();
    });

    const upperInp = pane.querySelector<HTMLInputElement>('#size-upper');
    const lowerInp = pane.querySelector<HTMLInputElement>('#size-lower');
    const syncDevInputs = () => {
      const u = Number(upperInp?.value);
      const l = Number(lowerInp?.value);
      if (Number.isFinite(u)) this.editorSizeUpperMm = u;
      if (Number.isFinite(l)) this.editorSizeLowerMm = l;
      const preview = pane.querySelector<HTMLElement>('.size-limits-preview');
      const addBtn = pane.querySelector<HTMLButtonElement>('#btn-add-size-tol');
      const hi2 = Math.max(this.editorSizeUpperMm, this.editorSizeLowerMm);
      const lo2 = Math.min(this.editorSizeUpperMm, this.editorSizeLowerMm);
      const band2 = hi2 - lo2;
      if (preview) {
        preview.innerHTML = `<span>${prefix}${formatDinDecimal(nominalMm + lo2, 3)} … ${formatDinDecimal(nominalMm + hi2, 3)} mm</span>`
          + `<span>T = ${formatUm(band2)}</span>`;
      }
      if (addBtn) addBtn.disabled = band2 <= 1e-6;
    };
    upperInp?.addEventListener('input', syncDevInputs);
    lowerInp?.addEventListener('input', syncDevInputs);

    pane.querySelectorAll<HTMLButtonElement>('[data-size-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const preset = SIZE_DEVIATION_PRESETS[Number(btn.dataset.sizePreset)];
        if (!preset) return;
        this.editorSizeUpperMm = preset.upperMm;
        this.editorSizeLowerMm = preset.lowerMm;
        this.renderSizeEditorControls();
      });
    });

    pane.querySelector<HTMLButtonElement>('#btn-add-size-tol')?.addEventListener('click', () => {
      const hiVal = Math.max(this.editorSizeUpperMm, this.editorSizeLowerMm);
      const loVal = Math.min(this.editorSizeUpperMm, this.editorSizeLowerMm);
      if (hiVal - loVal <= 1e-6) {
        this.showToast('Oberes Abmaß ES muss größer als unteres Abmaß EI sein.');
        return;
      }
      const { spec, updated } = this.upsertSizeTolInternal(
        cand.targetId,
        cand.kind!,
        nominalMm,
        hiVal,
        loVal,
        partnerId,
        this.editorSizeOperator,
      );
      this.showToast(
        updated
          ? `Größenmaß ${formatSizeSpecLabel(spec)} aktualisiert.`
          : `Größenmaß ${formatSizeSpecLabel(spec)} auf ${cand.targetId}${partnerId ? ` ↔ ${partnerId}` : ''} hinzugefügt.`,
      );
      this.refreshAll(true);
    });
  }

  /* ==================== RENDER: ACTIVE TOLERANCES (INLINE EDITABLE DIN FCFs & ISO 14405-1 SIZE) ==================== */
  private updateLiveSizeReadouts(): void {
    const tel = this.viewport.getTelemetry();
    const bySpec = new Map(tel.sizeMeasurements.map((m) => [m.specId, m]));
    for (const spec of this.sizeTolerances) {
      const node = document.querySelector<HTMLElement>(
        `[data-size-row="${spec.id}"] .size-live-readout`,
      );
      if (!node) continue;
      const meas = bySpec.get(spec.id);
      if (meas) {
        node.className = `size-live-readout ${meas.inTolerance ? 'ok' : 'fail'}`;
        node.title = formatSizeLiveTooltip(meas);
        node.textContent = formatSizeLiveSummary(meas, false);
      }
    }
  }

  private renderToleranceList(): void {
    const listEl = this.el<HTMLElement>('tol-list');
    const totalCount = this.tolerances.length + this.sizeTolerances.length;
    this.el<HTMLElement>('tol-count').textContent = String(totalCount);

    if (totalCount === 0) {
      listEl.innerHTML = `<div style="color:var(--text-muted); font-size:11.5px; padding:4px 0;">Noch keine Toleranzen definiert. Rechtsklick auf eine 3D-Fläche oder über den Editor oben hinzufügen.</div>`;
      return;
    }

    const tel = this.viewport.getTelemetry();
    const measBySpec = new Map(tel.sizeMeasurements.map((m) => [m.specId, m]));

    const gdtRowsHtml = this.tolerances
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
          + htmlEditableFcfFrame(tol, this.model, this.datumAssociations)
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

    const sizeRowsHtml = this.sizeTolerances
      .map((spec) => {
        const feat = this.model.features.find((f) => f.id === spec.targetId);
        const partner = spec.secondaryTargetId
          ? this.model.features.find((f) => f.id === spec.secondaryTargetId)
          : null;
        const meas = measBySpec.get(spec.id) ?? null;
        const label = partner
          ? `${feat?.id ?? spec.targetId} ↔ ${partner.id}`
          : (feat?.name ?? spec.targetId);
        return `<div class="tol-row ${spec.active ? '' : 'inactive'}" data-size-row="${spec.id}">`
          + `<div class="tol-row-top">`
          + htmlSizeSpecFrame(spec, meas)
          + `<div class="tol-row-actions">`
          + `<button type="button" class="panel-head-btn" data-toggle-size="${spec.id}" title="${spec.active ? 'Ausblenden' : 'Aktivieren'}">${spec.active ? '👁' : '○'}</button>`
          + `<button type="button" class="panel-head-btn" data-del-size="${spec.id}" title="Größenmaß löschen">×</button>`
          + `</div></div>`
          + `<div class="tol-row-meta">`
          + `<span title="${escapeHtml(label)}">${escapeHtml(label)}</span>`
          + `<span class="pb-mono">T ${formatUm(spec.upperDevMm - spec.lowerDevMm)}</span>`
          + `</div>`
          + `</div>`;
      })
      .join('');

    listEl.innerHTML = sizeRowsHtml + gdtRowsHtml;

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

    listEl.querySelectorAll<HTMLButtonElement>('[data-toggle-size]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const spec = this.sizeTolerances.find((s) => s.id === btn.dataset.toggleSize);
        if (spec) {
          spec.active = !spec.active;
          this.refreshAll(true);
        }
      });
    });

    listEl.querySelectorAll<HTMLButtonElement>('[data-del-size]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.sizeTolerances = this.sizeTolerances.filter((s) => s.id !== btn.dataset.delSize);
        this.refreshAll(true);
      });
    });

    // Inline-editable DIN Size callouts!
    listEl.querySelectorAll<HTMLElement>('.size-spec-callout .size-din-frame').forEach((frame) => {
      frame.addEventListener('click', (e) => {
        e.stopPropagation();
        const wrap = frame.closest<HTMLElement>('[data-size-id]');
        const sid = wrap?.dataset.sizeId;
        if (sid) this.openSizeInlinePopover(frame, sid);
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

  private openSizeInlinePopover(anchor: HTMLElement, sizeId: string): void {
    const spec = this.sizeTolerances.find((s) => s.id === sizeId);
    if (!spec) return;
    this.closeContextMenu();

    const pop = this.el<HTMLElement>('inline-popover');
    const opMeta = SIZE_OPERATOR_META[spec.operator];
    pop.innerHTML = `<div class="ctx-section-lbl"><span>Größenmaß ${opMeta.symbol} bearbeiten</span><span>${escapeHtml(spec.targetId)}</span></div>`
      + `<div class="pop-size-ops">`
      + SIZE_OPERATOR_ORDER.map((op) => {
        const m = SIZE_OPERATOR_META[op];
        const lbl = op === 'E' ? 'Ⓔ' : op;
        return `<button type="button" class="ctx-size-op-btn ${op === spec.operator ? 'active' : ''}" data-pop-size-op="${op}" style="--op-color:${m.color}" title="${escapeHtml(`${m.nameDe} (${m.dinRef})`)}">${lbl}</button>`;
      }).join('')
      + `</div>`
      + `<div class="size-dev-grid">`
      + `<div class="form-row"><label class="form-label" for="pop-size-up"><span>ES (mm)</span></label>`
      + `<input type="number" id="pop-size-up" class="form-input form-input-mono" min="-2" max="2" step="0.005" value="${spec.upperDevMm.toFixed(3)}" /></div>`
      + `<div class="form-row"><label class="form-label" for="pop-size-lo"><span>EI (mm)</span></label>`
      + `<input type="number" id="pop-size-lo" class="form-input form-input-mono" min="-2" max="2" step="0.005" value="${spec.lowerDevMm.toFixed(3)}" /></div>`
      + `</div>`
      + `<div class="preset-row">`
      + SIZE_DEVIATION_PRESETS.map(
        (p, idx) =>
          `<button type="button" class="preset-btn" data-pop-sp="${idx}" title="${escapeHtml(p.hint)}">${escapeHtml(p.label)}</button>`,
      ).join('')
      + `</div>`
      + `<button type="button" id="pop-size-ok" class="btn btn-size-primary">Übernehmen</button>`;

    const applySize = (u: number, l: number) => {
      if (!Number.isFinite(u) || !Number.isFinite(l)) return;
      const hi = Math.max(u, l);
      const lo = Math.min(u, l);
      if (hi - lo <= 1e-6) {
        this.showToast('ES muss größer als EI sein.');
        return;
      }
      spec.upperDevMm = hi;
      spec.lowerDevMm = lo;
      this.closePopovers();
      this.refreshAll(true);
    };

    pop.querySelectorAll<HTMLButtonElement>('[data-pop-size-op]').forEach((b) => {
      b.addEventListener('click', () => {
        const nextOp = b.dataset.popSizeOp as SizeOperator;
        if (!nextOp || nextOp === spec.operator) return;
        spec.operator = nextOp;
        this.editorSizeOperator = nextOp;
        this.showToast(`Größenmaß-Operator geändert: ${formatSizeSpecLabel(spec)}`);
        this.closePopovers();
        this.refreshAll(true);
      });
    });

    const upInp = pop.querySelector<HTMLInputElement>('#pop-size-up')!;
    const loInp = pop.querySelector<HTMLInputElement>('#pop-size-lo')!;
    pop.querySelector<HTMLButtonElement>('#pop-size-ok')?.addEventListener('click', () =>
      applySize(Number(upInp.value), Number(loInp.value)),
    );
    pop.querySelectorAll<HTMLButtonElement>('[data-pop-sp]').forEach((b) => {
      b.addEventListener('click', () => {
        const p = SIZE_DEVIATION_PRESETS[Number(b.dataset.popSp)];
        if (p) applySize(p.upperMm, p.lowerMm);
      });
    });

    pop.classList.add('open');
    const r = anchor.getBoundingClientRect();
    const pw = pop.offsetWidth || 270;
    const ph = pop.offsetHeight || 195;
    const left = Math.min(window.innerWidth - pw - 10, Math.max(10, r.left));
    const top = Math.min(window.innerHeight - ph - 10, Math.max(10, r.bottom + 6));
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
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
      pop.innerHTML = `<div class="ctx-section-lbl"><span>Bezugssystem für ${tol.targetId}</span><span class="ctx-section-hint">${tol.datums.length > 0 ? tol.datums.join(' | ') : 'Reihenfolge = 1→2→3'}</span></div>`
        + `<div class="drf-pick-row">`
        + (['A', 'B', 'C'] as DatumLabel[])
          .map((lbl) => {
            const assigned = !!this.datums[lbl];
            const rankIdx = tol.datums.indexOf(lbl);
            const active = rankIdx >= 0;
            const refLbl = formatDatumRef(lbl, this.datumAssociations);
            const rankSup = active ? `<sup class="drf-rank-sup">${rankIdx + 1}</sup>` : '';
            return `<button type="button" class="drf-pick-btn ${active ? 'active' : ''}" data-pop-d="${lbl}" ${assigned ? '' : 'disabled'}>${rankSup}${refLbl}</button>`;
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
    const envFeat = this.model.features.find((f) => f.id === env.targetId);
    const envGeomType =
      envFeat?.type === 'axis' && envFeat.parentId
        ? this.model.features.find((f) => f.id === envFeat.parentId)?.type ?? env.targetType
        : env.targetType;
    const envKindLabel = env.isAxisEnvelope
      ? 'Kegelstumpf (⌀)'
      : envGeomType === 'cone'
        ? 'Kegelmantelzone'
        : envGeomType === 'cylinder'
          ? 'Zylindermantelzone'
          : 'Ebenenzone';
    const selHtml = `<div class="form-row">`
      + `<label class="form-label"><span>Ziel der Hüllzone</span><span>${envKindLabel}</span></label>`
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

  /* ==================== RENDER: SDT MONTE-CARLO & ASSEMBLY CHAIN ==================== */
  private renderSdtPanel(): void {
    const body = this.el<HTMLElement>('sdt-body');
    const isAssembly = this.model.partNames.length > 1;
    const badge = document.getElementById('sdt-chain-badge');
    if (badge) {
      badge.style.display = isAssembly ? '' : 'none';
      const activeCnt = this.assemblyMates.filter((m) => m.active).length;
      badge.textContent = `${activeCnt} Kont.`;
    }
    if (!isAssembly) this.sdtTab = 'single';

    const tabsHtml = isAssembly
      ? `<div class="sdt-tabs">`
        + `<button type="button" class="sdt-tab ${this.sdtTab === 'single' ? 'active' : ''}" data-sdt-tab="single">Einzelteil (DRF)</button>`
        + `<button type="button" class="sdt-tab ${this.sdtTab === 'chain' ? 'active' : ''}" data-sdt-tab="chain">⛓ Baugruppen-Kette</button>`
        + `</div>`
      : '';

    if (this.sdtTab === 'chain' && isAssembly) {
      this.renderAssemblyChainTab(body, tabsHtml);
      return;
    }

    const rep = this.sdtReport;
    if (!rep) {
      body.innerHTML = tabsHtml
        + `<div style="color:var(--text-muted); font-size:11.5px;">Keine aktive Toleranz für die SDT-Simulation vorhanden.</div>`;
      this.bindSdtTabButtons(body);
      return;
    }

    const ratioPct = Math.round(rep.goldenRatio * 100);
    const statusCls = rep.goldenOk ? (ratioPct <= 70 ? 'ok' : 'warn') : 'err';
    const statusTxt = rep.goldenOk ? `IO (${ratioPct}%)` : `NIO (${ratioPct}%)`;

    body.innerHTML = tabsHtml
      + `<div class="form-row">`
      + `<label class="form-label" for="sdt-limit"><span>Funktionsgrenze (mm)</span><span>N = ${rep.samplesCount} SDT</span></label>`
      + `<input type="number" id="sdt-limit" class="form-input form-input-mono" min="0.005" max="2" step="0.01" value="${this.functionalLimitMm.toFixed(3)}" />`
      + `</div>`
      + `<div class="metric-grid">`
      + `<div class="metric-box"><div class="metric-lbl">99,7 % (Monte-Carlo)</div><div class="metric-val accent">${formatDinDecimal(rep.p997Mm, 3)} mm</div><div class="contrib-note">σ = ${formatUm(rep.stdMm)}</div></div>`
      + `<div class="metric-box"><div class="metric-lbl">Grenzwert-Check</div><div class="metric-val ${statusCls}">${statusTxt}</div><div class="contrib-note">WC ${formatUm(rep.worstCaseMm)}</div></div>`
      + `</div>`
      + `<canvas id="sdt-hist" class="hist-canvas"></canvas>`;

    this.bindSdtTabButtons(body);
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

  private bindSdtTabButtons(body: HTMLElement): void {
    body.querySelectorAll<HTMLButtonElement>('[data-sdt-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.sdtTab = btn.dataset.sdtTab as 'single' | 'chain';
        this.renderSdtPanel();
      });
    });
  }

  private renderAssemblyChainTab(body: HTMLElement, tabsHtml: string): void {
    const selectables = this.model.features.filter((f) => f.selectable);
    const byId = new Map(this.model.features.map((f) => [f.id, f]));
    const mateTypeMeta: Record<MateType, { lbl: string; sym: string }> = {
      planar: { lbl: 'Plan', sym: '◫' },
      coaxial: { lbl: 'Passung', sym: '◎' },
      distance: { lbl: 'Distanz', sym: '↔' },
    };

    // 1. Mates section
    const matesHeader = `<div class="mate-head">`
      + `<span class="form-label" style="margin:0;">Fügekontakte (${this.assemblyMates.filter((m) => m.active).length})</span>`
      + `<span class="mate-head-btns">`
      + `<button type="button" id="btn-mates-auto" class="btn btn-sm" title="Touch-Ebenen &amp; koaxiale Passungen automatisch erkennen">⚡ Auto</button>`
      + `<button type="button" id="btn-mate-add-toggle" class="btn btn-sm ${this.showAddMateForm ? 'btn-primary' : ''}" title="Neuen Fügekontakt zwischen zwei Bauteilen anlegen">${this.showAddMateForm ? '× Schließen' : '+ Kontakt'}</button>`
      + `</span></div>`;

    let addFormHtml = '';
    if (this.showAddMateForm) {
      const featOpts = selectables
        .map((f) => `<option value="${f.id}">${escapeHtml(f.id)} · ${escapeHtml(f.partName)} (${f.derived ? 'Achse' : f.type})</option>`)
        .join('');
      const defB = selectables.find((f) => f.partName !== selectables[0]?.partName)?.id ?? selectables[0]?.id ?? '';
      addFormHtml = `<div class="mate-add-form">`
        + `<div class="mate-add-grid">`
        + `<select id="mate-new-type" class="form-select"><option value="planar">◫ Plananlage</option><option value="coaxial" selected>◎ Zylinderpassung</option><option value="distance">↔ Distanz/Anschlag</option></select>`
        + `<input type="number" id="mate-new-clear" class="form-input form-input-mono" min="0" max="2" step="0.005" value="0.025" title="Fügespiel / Spalt in mm" />`
        + `</div>`
        + `<div class="preset-row">`
        + ISO_FIT_PRESETS.map((p) => `<button type="button" class="preset-btn" data-fit-preset="${p.clearanceMm}">${p.label}</button>`).join('')
        + `</div>`
        + `<select id="mate-new-a" class="form-select" title="Element auf Bauteil A">${featOpts}</select>`
        + `<select id="mate-new-b" class="form-select" title="Element auf Bauteil B">${featOpts.replace(`value="${defB}"`, `value="${defB}" selected`)}</select>`
        + `<button type="button" id="btn-mate-save" class="btn btn-sm btn-primary">+ Fügekontakt speichern</button>`
        + `</div>`;
    }

    const matesListHtml = this.assemblyMates.length === 0
      ? `<div style="color:var(--text-muted); font-size:11px;">Noch keine Fügekontakte definiert. Klicke „⚡ Auto“ oder „+ Kontakt“.</div>`
      : `<div class="mate-list">`
        + this.assemblyMates
          .map((m) => {
            const fA = byId.get(m.featAId);
            const fB = byId.get(m.featBId);
            const meta = mateTypeMeta[m.type];
            const pairTxt = `${fA?.id ?? m.featAId} (${shortPart(fA?.partName ?? '')}) ↔ ${fB?.id ?? m.featBId} (${shortPart(fB?.partName ?? '')})`;
            return `<div class="mate-row ${m.active ? '' : 'inactive'}">`
              + `<div class="mate-row-top">`
              + `<span class="mate-pill ${m.type}">${meta.sym} ${meta.lbl}</span>`
              + `<span class="mate-pair-lbl" title="${escapeHtml(pairTxt)}">${escapeHtml(pairTxt)}</span>`
              + `<button type="button" class="panel-head-btn" data-mate-toggle="${m.id}" title="${m.active ? 'Deaktivieren' : 'Aktivieren'}">${m.active ? '👁' : '○'}</button>`
              + `<button type="button" class="panel-head-btn" data-mate-del="${m.id}" title="Kontakt löschen">×</button>`
              + `</div>`
              + `<div class="mate-row-bot">`
              + `<span>${m.type === 'coaxial' ? 'Passungsspiel (⌀ mm)' : 'Spalt / Spiel (mm)'}</span>`
              + `<input type="number" class="mate-clear-inp" data-mate-clear="${m.id}" min="0" max="2" step="0.005" value="${m.clearanceMm.toFixed(3)}" />`
              + `</div></div>`;
          })
          .join('')
        + `</div>`;

    // 2. Closing measurement selectors
    const closing = this.assemblyClosing ?? pickDefaultAssemblyClosing(this.model, this.assemblyMates, this.functionalLimitMm);
    if (closing && !this.assemblyClosing) this.assemblyClosing = closing;
    const featSelectOpts = (curId: string) =>
      selectables
        .map(
          (f) =>
            `<option value="${f.id}" ${f.id === curId ? 'selected' : ''}>${escapeHtml(f.id)} · ${escapeHtml(shortPart(f.partName))} – ${escapeHtml(f.name.replace(/^[^–]+–\s*/, ''))}</option>`,
        )
        .join('');

    const closingHtml = closing
      ? `<div class="form-row">`
        + `<label class="form-label"><span>Schließmaß: Start → Ziel</span><span>Richtung</span></label>`
        + `<select id="chain-ref-sel" class="form-select">${featSelectOpts(closing.refFeatureId)}</select>`
        + `<select id="chain-tgt-sel" class="form-select">${featSelectOpts(closing.targetFeatureId)}</select>`
        + `<div class="mate-add-grid">`
        + `<select id="chain-dir-sel" class="form-select">`
        + (
          [
            ['auto', 'Auto'],
            ['radial', 'Radial (⌀)'],
            ['axial', 'Axial'],
            ['x', 'X-Achse'],
            ['y', 'Y-Achse'],
            ['z', 'Z-Achse'],
          ] as Array<[ClosingDirection, string]>
        )
          .map(([v, l]) => `<option value="${v}" ${closing.direction === v ? 'selected' : ''}>${l}</option>`)
          .join('')
        + `</select>`
        + `<input type="number" id="chain-limit" class="form-input form-input-mono" min="0.005" max="5" step="0.01" value="${this.functionalLimitMm.toFixed(3)}" title="Funktionsgrenze in mm" />`
        + `</div></div>`
      : '';

    // 3. Results, path breadcrumb, sensitivity bars & histogram
    const rep = this.assemblyChainReport;
    let resHtml = '';
    if (!rep || !rep.valid) {
      resHtml = `<div class="alert-box alert-warn">⚠ ${escapeHtml(rep?.errorMessage ?? 'Baugruppen-Kette nicht vollständig verbunden.')}</div>`;
    } else {
      const ratioPct = Math.round(rep.goldenRatio * 100);
      const statusCls = rep.goldenOk ? (ratioPct <= 70 ? 'ok' : 'warn') : 'err';
      const statusTxt = rep.goldenOk ? `IO (${ratioPct}%)` : `NIO (${ratioPct}%)`;
      const dia = rep.isRadial ? '⌀' : '';
      const pathHtml = `<div class="chain-path-pills">`
        + rep.pathParts
          .map((p) => `<span class="chain-part-chip" title="${escapeHtml(p)}">${escapeHtml(shortPart(p))}</span>`)
          .join('<span>→</span>')
        + `</div>`;

      const metricsHtml = `<div class="metric-grid">`
        + `<div class="metric-box"><div class="metric-lbl">99,7 % MC (N=${rep.samplesCount})</div><div class="metric-val accent">${dia}${formatDinDecimal(rep.p997Mm, 3)} mm</div><div class="contrib-note">σ = ${formatUm(rep.stdMm)} · Cp ${rep.cp >= 9.9 ? '>9' : formatDinDecimal(rep.cp, 2)}</div></div>`
        + `<div class="metric-box"><div class="metric-lbl">Grenzwert-Check</div><div class="metric-val ${statusCls}">${statusTxt}</div><div class="contrib-note">WC ${dia}${formatUm(rep.worstCaseMm)} · ${rep.ppmReject} ppm</div></div>`
        + `</div>`;

      const sensHtml = rep.contributors.length > 0
        ? `<div class="contrib-list">`
          + rep.contributors
            .slice(0, 6)
            .map(
              (c) =>
                `<div class="sens-row">`
                + `<div class="sens-row-top">`
                + `<span title="${escapeHtml(c.note)}"><strong>${c.symbol} ${escapeHtml(c.label)}</strong></span>`
                + `<span class="pb-mono">${Math.round(c.rssSharePct)}% · ${formatUm(c.wcMm)}</span>`
                + `</div>`
                + `<div class="sens-bar-track"><div class="sens-bar-fill ${c.kind}" style="width:${Math.max(3, Math.min(100, c.rssSharePct)).toFixed(1)}%"></div></div>`
                + `</div>`,
            )
            .join('')
          + `</div>`
        : '';

      const warnHtml = rep.warnings
        .map((w) => `<div class="alert-box alert-warn">⚠ ${escapeHtml(w)}</div>`)
        .join('');

      resHtml = pathHtml + metricsHtml + sensHtml + warnHtml + `<canvas id="sdt-hist" class="hist-canvas"></canvas>`;
    }

    body.innerHTML = tabsHtml + matesHeader + addFormHtml + matesListHtml + closingHtml + resHtml;

    // Bind events
    this.bindSdtTabButtons(body);

    body.querySelector('#btn-mates-auto')?.addEventListener('click', () => {
      this.assemblyMates = detectAssemblyMates(this.model);
      this.nextMateId = this.assemblyMates.length + 1;
      if (!this.assemblyClosing) {
        this.assemblyClosing = pickDefaultAssemblyClosing(
          this.model,
          this.assemblyMates,
          this.functionalLimitMm,
        );
      }
      this.showToast(`${this.assemblyMates.length} Fügekontakte automatisch erkannt.`);
      this.refreshAll(true);
    });

    body.querySelector('#btn-mate-add-toggle')?.addEventListener('click', () => {
      this.showAddMateForm = !this.showAddMateForm;
      this.renderSdtPanel();
    });

    body.querySelectorAll<HTMLButtonElement>('[data-fit-preset]').forEach((b) => {
      b.addEventListener('click', () => {
        const inp = body.querySelector<HTMLInputElement>('#mate-new-clear');
        if (inp) inp.value = Number(b.dataset.fitPreset).toFixed(3);
      });
    });

    body.querySelector('#btn-mate-save')?.addEventListener('click', () => {
      const typ = (body.querySelector<HTMLSelectElement>('#mate-new-type')?.value ?? 'coaxial') as MateType;
      const featAId = body.querySelector<HTMLSelectElement>('#mate-new-a')?.value ?? '';
      const featBId = body.querySelector<HTMLSelectElement>('#mate-new-b')?.value ?? '';
      const clearVal = Math.max(0, Number(body.querySelector<HTMLInputElement>('#mate-new-clear')?.value ?? 0));
      const fA = byId.get(featAId);
      const fB = byId.get(featBId);
      if (!fA || !fB || fA.partName === fB.partName) {
        this.showToast('Bitte zwei Elemente auf unterschiedlichen Bauteilen wählen.');
        return;
      }
      this.assemblyMates.push({
        id: `M${this.nextMateId++}`,
        type: typ,
        featAId,
        featBId,
        clearanceMm: Number.isFinite(clearVal) ? clearVal : 0,
        active: true,
      });
      this.showAddMateForm = false;
      this.showToast(`Fügekontakt ${featAId} ↔ ${featBId} hinzugefügt.`);
      this.refreshAll(true);
    });

    body.querySelectorAll<HTMLButtonElement>('[data-mate-toggle]').forEach((b) => {
      b.addEventListener('click', () => {
        const m = this.assemblyMates.find((x) => x.id === b.dataset.mateToggle);
        if (m) {
          m.active = !m.active;
          this.refreshAll(true);
        }
      });
    });

    body.querySelectorAll<HTMLButtonElement>('[data-mate-del]').forEach((b) => {
      b.addEventListener('click', () => {
        this.assemblyMates = this.assemblyMates.filter((x) => x.id !== b.dataset.mateDel);
        this.refreshAll(true);
      });
    });

    body.querySelectorAll<HTMLInputElement>('[data-mate-clear]').forEach((inp) => {
      inp.addEventListener('change', () => {
        const m = this.assemblyMates.find((x) => x.id === inp.dataset.mateClear);
        const v = Number(inp.value);
        if (m && Number.isFinite(v) && v >= 0) {
          m.clearanceMm = v;
          this.refreshAll(true);
        }
      });
    });

    body.querySelector<HTMLSelectElement>('#chain-ref-sel')?.addEventListener('change', (e) => {
      if (this.assemblyClosing) {
        this.assemblyClosing.refFeatureId = (e.target as HTMLSelectElement).value;
        this.refreshAll(true);
      }
    });
    body.querySelector<HTMLSelectElement>('#chain-tgt-sel')?.addEventListener('change', (e) => {
      if (this.assemblyClosing) {
        this.assemblyClosing.targetFeatureId = (e.target as HTMLSelectElement).value;
        this.refreshAll(true);
      }
    });
    body.querySelector<HTMLSelectElement>('#chain-dir-sel')?.addEventListener('change', (e) => {
      if (this.assemblyClosing) {
        this.assemblyClosing.direction = (e.target as HTMLSelectElement).value as ClosingDirection;
        this.refreshAll(true);
      }
    });
    body.querySelector<HTMLInputElement>('#chain-limit')?.addEventListener('change', (e) => {
      const v = Number((e.target as HTMLInputElement).value);
      if (Number.isFinite(v) && v > 0) {
        this.functionalLimitMm = v;
        this.refreshAll(false);
      }
    });

    if (rep?.valid) {
      const canvas = body.querySelector<HTMLCanvasElement>('#sdt-hist');
      if (canvas) this.drawHistogram(canvas, rep);
    }
  }

  private drawHistogram(
    canvas: HTMLCanvasElement,
    rep: { bins: SdtHistogramBin[]; worstCaseMm: number; functionalLimitMm?: number },
  ): void {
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

    // Optional dashed red specification limit lines when functional limit lies within ±wcHalf
    const wcHalf = Math.max(1e-4, 0.5 * rep.worstCaseMm);
    if (rep.functionalLimitMm && rep.functionalLimitMm * 0.5 < wcHalf * 0.98) {
      const limHalf = 0.5 * rep.functionalLimitMm;
      ctx.save();
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 1.25;
      ctx.setLineDash([3, 3]);
      for (const sgn of [-1, 1]) {
        const frac = (sgn * limHalf + wcHalf) / (2 * wcHalf);
        const x = padL + frac * plotW;
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, padT + plotH);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Baseline & axis ticks
    ctx.strokeStyle = isLight ? 'rgba(15,23,42,0.2)' : 'rgba(148,163,184,0.28)';
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(w - padR, padT + plotH);
    ctx.stroke();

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
  private isDatumOnSameFeature(lbl: DatumLabel, activeId: string): boolean {
    const dfid = this.datums[lbl];
    if (!dfid) return false;
    if (dfid === activeId) return true;
    const af = this.model.features.find((f) => f.id === activeId);
    const df = this.model.features.find((f) => f.id === dfid);
    return !!(af && df && (af.parentId === dfid || df.parentId === activeId));
  }

  private initCtxDrfFor(activeId: string): void {
    this.ctxDrfUserTouched = false;
    // Pre-select all valid existing model datums that do not lie on this feature itself
    this.ctxDrf = (['A', 'B', 'C'] as DatumLabel[]).filter(
      (lbl) => !!this.datums[lbl] && !this.isDatumOnSameFeature(lbl, activeId),
    );
  }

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
    this.initCtxDrfFor(ev.activeId);
    this.renderContextMenu();
  }

  private renderContextMenu(): void {
    if (!this.ctxState || !this.ctxState.activeId) return;
    const menu = this.el<HTMLElement>('ctx-menu');
    const activeId = this.ctxState.activeId;
    const feat = this.model.features.find((f) => f.id === activeId);
    if (!feat) return;

    const currentDatum = (['A', 'B', 'C'] as DatumLabel[]).find((l) => this.datums[l] === activeId) ?? null;
    const featTols = this.tolerances.filter((t) => t.targetId === activeId);

    // Keep ctxDrf pruned to currently valid, non-self model datums
    this.ctxDrf = this.ctxDrf.filter(
      (lbl) => !!this.datums[lbl] && !this.isDatumOnSameFeature(lbl, activeId),
    );
    if (!this.ctxDrfUserTouched) {
      this.ctxDrf = (['A', 'B', 'C'] as DatumLabel[]).filter(
        (lbl) => !!this.datums[lbl] && !this.isDatumOnSameFeature(lbl, activeId),
      );
    }

    const depthPills =
      this.ctxState.hits.length > 1
        ? `<div class="ctx-section-lbl"><span>Elemente unter Cursor</span><span class="ctx-section-hint">Shift+RMB</span></div>`
          + `<div class="ctx-depth-pills">`
          + this.ctxState.hits
            .map(
              (h) =>
                `<button type="button" class="ctx-depth-pill ${h.id === activeId ? 'active' : ''}" data-ctx-switch="${h.id}">${h.id}${h.derived ? ' (Achse)' : ''}</button>`,
            )
            .join('')
          + `</div>`
        : '';

    const curDatumAssoc = currentDatum
      ? (this.datumAssociations[currentDatum] ?? DEFAULT_DATUM_ASSOCIATION)
      : null;
    const ctxAssocRow = currentDatum && curDatumAssoc
      ? `<div class="ctx-assoc-row" role="group" aria-label="Assoziationskriterium für Bezug ${currentDatum}">`
        + DATUM_ASSOC_ORDER.map((code) => {
            const m = DATUM_ASSOC_META[code];
            const isAct = curDatumAssoc === code;
            const actCls = isAct ? (code === 'GM' ? ' active-gm' : ' active') : '';
            return `<button type="button" class="assoc-seg-btn${actCls}" data-ctx-assoc="${code}" title="${escapeHtml(`${m.shortLabel} ${m.nameDe} (${m.normRef}): ${m.description}`)}"><span>${m.shortLabel}</span><span class="assoc-sub">${escapeHtml(m.compactDe)}</span></button>`;
          }).join('')
        + `</div>`
      : '';

    const datumBtns = `<div class="ctx-section-lbl"><span>Bezug (ISO 5459)</span><span class="ctx-section-hint">${currentDatum ? `Aktiv: ▲ ${formatDatumRef(currentDatum, this.datumAssociations)}` : 'Klick = setzen / lösen'}</span></div>`
      + `<div class="ctx-datum-row">`
      + (['A', 'B', 'C'] as DatumLabel[])
        .map((lbl) => {
          const isMine = currentDatum === lbl;
          const otherId = !isMine ? this.datums[lbl] : null;
          const title = isMine
            ? `Bezug ${lbl} von ${activeId} entfernen`
            : otherId
              ? `Bezug ${lbl} von ${otherId} hierher verschieben`
              : `Als Bezug ${lbl} zuweisen`;
          return `<button type="button" class="btn btn-sm ${isMine ? 'btn-toggle active-green' : ''}" data-ctx-datum="${lbl}" title="${escapeHtml(title)}">▲ ${lbl}</button>`;
        })
        .join('')
      + (currentDatum
        ? `<button type="button" class="btn btn-sm ctx-clear-btn" data-ctx-datum-clear="${currentDatum}" title="Bezug ${currentDatum} entfernen">×</button>`
        : '')
      + `</div>`
      + ctxAssocRow;

    const activeTolsHtml = featTols.length > 0
      ? `<div class="ctx-section-lbl"><span>Vergeben auf ${escapeHtml(activeId)} (${featTols.length})</span><span class="ctx-section-hint">Wert / Bezug direkt ändern</span></div>`
        + `<div class="ctx-active-list">`
        + featTols
          .map((tol) => {
            const meta = TOL_META[tol.type];
            const dia = usesDiameterZone(tol.type, feat.type) ? '⌀' : '';
            const drfMini = meta.isForm
              ? `<span class="ctx-section-hint" style="margin-left:auto;">Form</span>`
              : `<span class="ctx-mini-drf">`
                + (['A', 'B', 'C'] as DatumLabel[])
                  .map((lbl) => {
                    const assignedInModel = !!this.datums[lbl];
                    const isSelf = this.isDatumOnSameFeature(lbl, activeId);
                    const disabled = !assignedInModel || isSelf;
                    const rankIdx = tol.datums.indexOf(lbl);
                    const active = rankIdx >= 0;
                    const rankSup = active ? `<sup class="drf-rank-sup">${rankIdx + 1}</sup>` : '';
                    const tip = !assignedInModel
                      ? `Bezug ${lbl} noch nicht im Modell vergeben`
                      : isSelf
                        ? `Element ist selbst Bezug ${lbl}`
                        : active
                          ? `Bezug ${formatDatumRef(lbl, this.datumAssociations)} (Rang ${rankIdx + 1}) aus Toleranz entfernen`
                          : `Bezug ${formatDatumRef(lbl, this.datumAssociations)} (${this.datums[lbl]}) zuweisen`;
                    return `<button type="button" class="ctx-mini-drf-btn ${active ? 'active' : ''}" data-ctx-edit-drf="${tol.id}" data-ctx-edit-lbl="${lbl}" ${disabled ? 'disabled' : ''} title="${escapeHtml(tip)}">${rankSup}${lbl}</button>`;
                  })
                  .join('')
                + `</span>`;
            return `<div class="ctx-active-row ${tol.active ? '' : 'inactive'}">`
              + `<span class="ctx-active-sym" title="${escapeHtml(meta.nameDe)}">${svgTolSymbol(tol.type, 13, meta.color)}${dia}</span>`
              + `<input type="number" class="ctx-active-val" data-ctx-edit-val="${tol.id}" min="0.001" max="5" step="0.005" value="${tol.valueMm.toFixed(3)}" title="Toleranzwert in mm direkt ändern" />`
              + drfMini
              + `<span class="ctx-active-actions">`
              + `<button type="button" class="panel-head-btn" data-ctx-tog-tol="${tol.id}" title="${tol.active ? 'Ausblenden' : 'Einblenden'}">${tol.active ? '👁' : '○'}</button>`
              + `<button type="button" class="panel-head-btn" data-ctx-del-tol="${tol.id}" title="${escapeHtml(meta.nameDe)} entfernen">×</button>`
              + `</span>`
              + `</div>`;
          })
          .join('')
        + `</div>`
      : '';

    const presetBtns = `<div class="ctx-section-lbl"><span>Toleranzwert (mm)</span><span class="ctx-section-hint">${formatUm(this.ctxValueMm)}</span></div>`
      + `<div class="ctx-val-row">`
      + `<div class="preset-row" style="flex:1;">`
      + VALUE_PRESETS.map(
        (v) =>
          `<button type="button" class="preset-btn ${Math.abs(v - this.ctxValueMm) < 1e-6 ? 'btn-primary' : ''}" data-ctx-val="${v}">${formatDinDecimal(v, 3)}</button>`,
      ).join('')
      + `</div>`
      + `<input type="number" id="ctx-custom-val" class="ctx-val-input" min="0.001" max="5" step="0.005" value="${this.ctxValueMm.toFixed(3)}" title="Beliebigen Toleranzwert in mm eingeben" />`
      + `</div>`;

    const anyModelDatum = (['A', 'B', 'C'] as DatumLabel[]).some((l) => !!this.datums[l]);
    const drfHint = !anyModelDatum
      ? 'noch kein Bezug im Modell'
      : this.ctxDrf.length > 0
        ? this.ctxDrf.map((l) => formatDatumRef(l, this.datumAssociations)).join(' | ')
        : 'ohne Bezug';
    const ctxDrfRow = `<div class="ctx-section-lbl"><span>Bezug für Lagetoleranz (DRF)</span><span class="ctx-section-hint">${escapeHtml(drfHint)}</span></div>`
      + `<div class="drf-pick-row">`
      + (['A', 'B', 'C'] as DatumLabel[])
        .map((lbl) => {
          const assignedInModel = !!this.datums[lbl];
          const isSelf = this.isDatumOnSameFeature(lbl, activeId);
          const disabled = !assignedInModel || isSelf;
          const rankIdx = !disabled ? this.ctxDrf.indexOf(lbl) : -1;
          const active = rankIdx >= 0;
          const refLbl = formatDatumRef(lbl, this.datumAssociations);
          const rankSup = active ? `<sup class="drf-rank-sup">${rankIdx + 1}</sup>` : '';
          const tip = !assignedInModel
            ? `Bezug ${lbl} ist noch nicht im Modell vergeben`
            : isSelf
              ? `Element ist selbst Bezug ${lbl}`
              : active
                ? `Bezug ${refLbl} (Rang ${rankIdx + 1}) abwählen`
                : `Bezug ${refLbl} (${this.datums[lbl]}) für neue Lagetoleranz wählen`;
          return `<button type="button" class="drf-pick-btn ${active ? 'active' : ''}" data-ctx-drf="${lbl}" ${disabled ? 'disabled' : ''} title="${escapeHtml(tip)}">${rankSup}${refLbl}</button>`;
        })
        .join('')
      + `</div>`;

    // ISO 14405-1 Linear Size section (LP / GG / GX / GN / GC / E) for eligible Features of Size
    const sizeCand = detectSizeFeatureCandidate(activeId, this.model);
    const matchingSizes =
      sizeCand.eligible && sizeCand.kind
        ? this.sizeTolerances.filter(
            (s) =>
              s.kind === sizeCand.kind
              && (s.targetId === sizeCand.targetId || s.secondaryTargetId === sizeCand.targetId),
          )
        : [];
    const existingSize =
      matchingSizes.find((s) => s.operator === this.editorSizeOperator) ?? matchingSizes[0] ?? null;
    const activeCtxOp: SizeOperator = existingSize?.operator ?? this.editorSizeOperator;
    let ctxSizeHtml = '';
    if (sizeCand.eligible && sizeCand.kind && sizeCand.nominalMm !== undefined) {
      const prefix =
        sizeCand.kind === 'cylinder_diameter' ? '⌀' : sizeCand.kind === 'sphere_diameter' ? 'S⌀' : '';
      const defPartner = sizeCand.oppositePlanes?.[0];
      const nomShow = existingSize?.nominalMm ?? defPartner?.nominalMm ?? sizeCand.nominalMm;
      const upShow = existingSize?.upperDevMm ?? this.editorSizeUpperMm;
      const loShow = existingSize?.lowerDevMm ?? this.editorSizeLowerMm;
      const opMeta = SIZE_OPERATOR_META[activeCtxOp];
      const previewSpec: SizeToleranceSpec = existingSize ?? {
        id: 'preview',
        targetId: sizeCand.targetId,
        secondaryTargetId: defPartner?.partnerId,
        kind: sizeCand.kind,
        operator: activeCtxOp,
        nominalMm: nomShow,
        upperDevMm: Math.max(upShow, loShow),
        lowerDevMm: Math.min(upShow, loShow),
        active: true,
      };
      ctxSizeHtml = `<div class="ctx-section-lbl"><span>Größenmaß (ISO 14405-1)</span><span class="ctx-section-hint">${prefix}${formatDinDecimal(nomShow, 2)} mm</span></div>`
        + `<div class="ctx-size-box" style="border-color:${opMeta.color}55; background:${opMeta.color}10">`
        + `<button type="button" class="btn btn-sm ctx-size-toggle ${existingSize ? 'assigned' : ''}" id="ctx-size-toggle" style="${existingSize ? `border-color:${opMeta.color}; background:${opMeta.color}28;` : ''}" title="${existingSize ? `Größenmaß ${opMeta.symbol} entfernen` : `${opMeta.nameDe} ${opMeta.symbol} zuweisen`}">`
        + `<span>📏 ${escapeHtml(formatSizeSpecLabel(previewSpec))}</span>`
        + `<span>${existingSize ? '✓ Aktiv' : '+ Anlegen'}</span>`
        + `</button>`
        + `<div class="ctx-size-ops">`
        + SIZE_OPERATOR_ORDER.map((op) => {
          const m = SIZE_OPERATOR_META[op];
          const lbl = op === 'E' ? 'Ⓔ' : op;
          const isAct = op === activeCtxOp && !!existingSize;
          return `<button type="button" class="ctx-size-op-btn ${isAct ? 'active' : ''}" data-ctx-size-op="${op}" style="--op-color:${m.color}" title="${escapeHtml(`${m.nameDe} ${m.symbol} (${m.dinRef})`)}">${lbl}</button>`;
        }).join('')
        + `</div>`
        + (existingSize
          ? `<div class="ctx-size-inputs">`
            + `<label>ES <input type="number" id="ctx-size-up" min="-2" max="2" step="0.005" value="${existingSize.upperDevMm.toFixed(3)}" /></label>`
            + `<label>EI <input type="number" id="ctx-size-lo" min="-2" max="2" step="0.005" value="${existingSize.lowerDevMm.toFixed(3)}" /></label>`
            + `</div>`
          : '')
        + `</div>`;
    }

    const tolBtns = `<div class="ctx-section-lbl"><span>Toleranzen (Klick = An / Aus)</span><span class="ctx-section-hint">kontextsensitiv</span></div>`
      + `<div class="tol-type-grid">`
      + TOL_ORDER.map((t) => {
        const c = getToleranceCompatibility(t, activeId, this.model);
        const m = TOL_META[t];
        const existing = featTols.find((x) => x.type === t);
        const tip = existing
          ? `Vergeben (${formatDinDecimal(existing.valueMm, 3)} mm${existing.datums.length ? ` | ${existing.datums.map((l) => formatDatumRef(l, this.datumAssociations)).join('|')}` : ''}) – Klicken zum Entfernen`
          : c.allowed
            ? `${c.reason} – Klicken zum Zuweisen`
            : c.reason;
        return `<button type="button" class="tol-type-btn ${existing ? 'assigned' : ''}" data-ctx-tol="${t}" ${c.allowed || existing ? '' : 'disabled'} title="${escapeHtml(tip)}">`
          + `${svgTolSymbol(t, 14, c.allowed || existing ? m.color : 'currentColor')}<span>${m.shortDe}</span></button>`;
      }).join('')
      + `</div>`;

    menu.innerHTML = `<div class="ctx-header">`
      + `<div class="ctx-header-left">`
      + `<span class="ctx-title" title="${escapeHtml(feat.name)}">${escapeHtml(feat.name)}</span>`
      + (currentDatum
        ? `<span class="ctx-datum-pill ${curDatumAssoc === 'GM' ? 'is-gm' : ''}">▲ ${formatDatumRef(currentDatum, this.datumAssociations)}</span>`
        : '')
      + `</div>`
      + `<button type="button" class="panel-head-btn" id="ctx-close" title="Schließen (Esc)">×</button>`
      + `</div>`
      + depthPills
      + datumBtns
      + ctxSizeHtml
      + activeTolsHtml
      + presetBtns
      + ctxDrfRow
      + tolBtns;

    menu.classList.add('open');

    // Clamp cleanly inside viewport bounds
    const mw = menu.offsetWidth || 310;
    const mh = menu.offsetHeight || 380;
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
        this.initCtxDrfFor(this.ctxState.activeId);
        this.syncEditorToSelection();
        this.refreshAll(true);
        this.renderContextMenu();
      });
    });

    // Datum toggle: clicking active datum removes it; clicking inactive datum assigns it (menu stays open!)
    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-datum]').forEach((b) => {
      b.addEventListener('click', () => {
        const lbl = b.dataset.ctxDatum as DatumLabel;
        const isAlreadyMine = this.datums[lbl] === activeId;
        this.assignDatum(lbl, isAlreadyMine ? null : activeId);
        this.renderContextMenu();
      });
    });

    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-datum-clear]').forEach((b) => {
      b.addEventListener('click', () => {
        this.assignDatum(b.dataset.ctxDatumClear as DatumLabel, null);
        this.renderContextMenu();
      });
    });

    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-assoc]').forEach((b) => {
      b.addEventListener('click', () => {
        if (!currentDatum) return;
        const mode = b.dataset.ctxAssoc as DatumAssociationType;
        this.setDatumAssociation(currentDatum, mode);
        this.renderContextMenu();
      });
    });

    // Context-menu ISO 14405-1 Size toggle, 1-click operator strip & inline ES/EI inputs
    menu.querySelector('#ctx-size-toggle')?.addEventListener('click', () => {
      if (existingSize) {
        const sym = SIZE_OPERATOR_META[existingSize.operator].symbol;
        this.sizeTolerances = this.sizeTolerances.filter((s) => s.id !== existingSize.id);
        this.showToast(`Größenmaß ${sym} von ${sizeCand.targetId} entfernt.`);
      } else if (sizeCand.eligible && sizeCand.kind && sizeCand.nominalMm !== undefined) {
        const partner = sizeCand.oppositePlanes?.[0];
        const nomVal = partner?.nominalMm ?? sizeCand.nominalMm;
        const { spec } = this.upsertSizeTolInternal(
          sizeCand.targetId,
          sizeCand.kind,
          nomVal,
          this.editorSizeUpperMm,
          this.editorSizeLowerMm,
          partner?.partnerId,
          activeCtxOp,
        );
        this.showToast(`Größenmaß ${formatSizeSpecLabel(spec)} zugewiesen.`);
      }
      this.refreshAll(true);
      this.renderContextMenu();
    });

    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-size-op]').forEach((b) => {
      b.addEventListener('click', () => {
        const op = b.dataset.ctxSizeOp as SizeOperator;
        if (!op) return;
        this.editorSizeOperator = op;
        if (existingSize) {
          existingSize.operator = op;
          this.showToast(`Operator gewechselt: ${formatSizeSpecLabel(existingSize)}`);
        } else if (sizeCand.eligible && sizeCand.kind && sizeCand.nominalMm !== undefined) {
          const partner = sizeCand.oppositePlanes?.[0];
          const nomVal = partner?.nominalMm ?? sizeCand.nominalMm;
          const { spec } = this.upsertSizeTolInternal(
            sizeCand.targetId,
            sizeCand.kind,
            nomVal,
            this.editorSizeUpperMm,
            this.editorSizeLowerMm,
            partner?.partnerId,
            op,
          );
          this.showToast(`Größenmaß ${formatSizeSpecLabel(spec)} zugewiesen.`);
        }
        this.refreshAll(true);
        this.renderContextMenu();
      });
    });

    const ctxSizeUp = menu.querySelector<HTMLInputElement>('#ctx-size-up');
    const ctxSizeLo = menu.querySelector<HTMLInputElement>('#ctx-size-lo');
    const applyCtxSize = () => {
      if (!existingSize || !ctxSizeUp || !ctxSizeLo) return;
      const u = Number(ctxSizeUp.value);
      const l = Number(ctxSizeLo.value);
      if (Number.isFinite(u) && Number.isFinite(l) && Math.abs(u - l) > 1e-6) {
        existingSize.upperDevMm = Math.max(u, l);
        existingSize.lowerDevMm = Math.min(u, l);
        this.refreshAll(true);
      }
    };
    ctxSizeUp?.addEventListener('change', applyCtxSize);
    ctxSizeLo?.addEventListener('change', applyCtxSize);

    // Inline editing of already-assigned tolerances on this element
    menu.querySelectorAll<HTMLInputElement>('[data-ctx-edit-val]').forEach((inp) => {
      const applyVal = () => {
        const tol = this.tolerances.find((x) => x.id === inp.dataset.ctxEditVal);
        const v = Number(inp.value);
        if (tol && Number.isFinite(v) && v > 0 && v <= 5) {
          tol.valueMm = v;
          this.refreshAll(true);
        }
      };
      inp.addEventListener('change', applyVal);
      inp.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') applyVal();
      });
    });

    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-edit-drf]:not(:disabled)').forEach((b) => {
      b.addEventListener('click', () => {
        const tol = this.tolerances.find((x) => x.id === b.dataset.ctxEditDrf);
        const lbl = b.dataset.ctxEditLbl as DatumLabel;
        if (!tol) return;
        if (tol.datums.includes(lbl)) {
          tol.datums = tol.datums.filter((d) => d !== lbl);
        } else {
          tol.datums = [...tol.datums, lbl];
        }
        this.refreshAll(true);
        this.renderContextMenu();
      });
    });

    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-tog-tol]').forEach((b) => {
      b.addEventListener('click', () => {
        const tol = this.tolerances.find((x) => x.id === b.dataset.ctxTogTol);
        if (!tol) return;
        tol.active = !tol.active;
        this.refreshAll(true);
        this.renderContextMenu();
      });
    });

    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-del-tol]').forEach((b) => {
      b.addEventListener('click', () => {
        const id = b.dataset.ctxDelTol!;
        const target = this.tolerances.find((x) => x.id === id);
        this.tolerances = this.tolerances.filter((x) => x.id !== id);
        if (target) {
          this.showToast(`${TOL_META[target.type].nameDe} von ${activeId} entfernt.`);
        }
        this.refreshAll(true);
        this.renderContextMenu();
      });
    });

    // Value presets & custom value input
    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-val]').forEach((b) => {
      b.addEventListener('click', () => {
        this.ctxValueMm = Number(b.dataset.ctxVal);
        this.renderContextMenu();
      });
    });

    const customValInp = menu.querySelector<HTMLInputElement>('#ctx-custom-val');
    customValInp?.addEventListener('change', () => {
      const v = Number(customValInp.value);
      if (Number.isFinite(v) && v > 0 && v <= 5) {
        this.ctxValueMm = v;
        this.renderContextMenu();
      }
    });

    // Pre-selection of DRF for newly added orientation/location tolerances
    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-drf]:not(:disabled)').forEach((b) => {
      b.addEventListener('click', () => {
        const lbl = b.dataset.ctxDrf as DatumLabel;
        this.ctxDrfUserTouched = true;
        if (this.ctxDrf.includes(lbl)) {
          this.ctxDrf = this.ctxDrf.filter((x) => x !== lbl);
        } else {
          this.ctxDrf = [...this.ctxDrf, lbl];
        }
        this.renderContextMenu();
      });
    });

    // Tolerance type toggle buttons: add if not assigned, remove if already assigned (menu stays open!)
    menu.querySelectorAll<HTMLButtonElement>('[data-ctx-tol]:not(:disabled)').forEach((b) => {
      b.addEventListener('click', () => {
        const typ = b.dataset.ctxTol as ToleranceType;
        const existing = this.tolerances.filter((t) => t.targetId === activeId && t.type === typ);
        if (existing.length > 0) {
          this.tolerances = this.tolerances.filter((t) => !(t.targetId === activeId && t.type === typ));
          this.showToast(`${TOL_META[typ].nameDe} von ${activeId} entfernt.`);
          this.refreshAll(true);
          this.renderContextMenu();
          return;
        }

        let drf: DatumLabel[] = [];
        if (!TOL_META[typ].isForm) {
          if (this.ctxDrfUserTouched) {
            drf = [...this.ctxDrf];
          } else {
            const best = pickBestDrfFor(typ, activeId, this.datums, this.model);
            drf = best.length > 0 ? best : [...this.ctxDrf];
          }
        }

        if (!TOL_META[typ].isForm && drf.length === 0) {
          this.showToast(`Hinweis: ${TOL_META[typ].nameDe} angelegt – bitte noch einen Bezug (A/B/C) zuweisen.`);
        } else {
          const drfTxt = drf.length > 0 ? ` | ${drf.join('|')}` : '';
          this.showToast(
            `${TOL_META[typ].symbol} ${formatDinDecimal(this.ctxValueMm, 3)} mm${drfTxt} auf ${activeId} zugewiesen.`,
          );
        }
        this.addTolInternal(activeId, typ, this.ctxValueMm, drf);
        this.refreshAll(true);
        this.renderContextMenu();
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

    const projInp = document.getElementById('project-file-input') as HTMLInputElement | null;
    projInp?.addEventListener('change', async () => {
      const file = projInp.files?.[0];
      if (!file) return;
      await this.loadProjectFile(file);
      projInp.value = '';
    });

    const modelSel = this.el<HTMLSelectElement>('model-select');
    modelSel.addEventListener('change', () => {
      const val = modelSel.value;
      if (val.startsWith('proj:')) {
        const pid = val.slice(5);
        const proj = this.savedProjects.find((p) => p.id === pid);
        if (proj) {
          this.applySavedProject(proj);
          this.showToast(`Projekt „${proj.name}“ geladen.`);
        }
        return;
      }
      const entry = BUILTIN_MODELS.find((m) => m.id === val);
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

    const togTrans = document.getElementById('tog-transparent') as HTMLButtonElement | null;
    togTrans?.addEventListener('click', () => {
      this.deform.transparentPart = !this.deform.transparentPart;
      togTrans.classList.toggle('active', Boolean(this.deform.transparentPart));
      this.showToast(
        this.deform.transparentPart
          ? 'Transparent-Ansicht aktiv – Mittellinien direkt durch das Bauteil klickbar.'
          : 'Bauteil wieder voll deckend.',
      );
      this.refreshAll(false);
    });

    const themeBtn = this.el<HTMLButtonElement>('btn-theme');
    themeBtn.addEventListener('click', () => {
      const nextLight = document.documentElement.dataset.theme !== 'light';
      this.setTheme(nextLight);
    });
  }

  private bindDockResizers(): void {
    const wb = document.getElementById('workbench');
    const leftRes = document.getElementById('resizer-left');
    const rightRes = document.getElementById('resizer-right');
    if (!wb) return;

    const LEFT_KEY = 'gdt3d_dock_left_w';
    const RIGHT_KEY = 'gdt3d_dock_right_w';
    try {
      const savedL = localStorage.getItem(LEFT_KEY);
      const savedR = localStorage.getItem(RIGHT_KEY);
      if (savedL) wb.style.setProperty('--dock-left-w', `${savedL}px`);
      if (savedR) wb.style.setProperty('--dock-right-w', `${savedR}px`);
    } catch {
      /* ignore storage restrictions */
    }

    const setup = (el: HTMLElement | null, side: 'left' | 'right', storageKey: string) => {
      if (!el) return;
      const cssVar = side === 'left' ? '--dock-left-w' : '--dock-right-w';
      let dragging = false;

      el.addEventListener('dblclick', () => {
        wb.style.removeProperty(cssVar);
        try { localStorage.removeItem(storageKey); } catch { /* ignore */ }
      });

      el.addEventListener('pointerdown', (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        dragging = true;
        el.classList.add('dragging');
        el.setPointerCapture(e.pointerId);
      });

      el.addEventListener('pointermove', (e) => {
        if (!dragging) return;
        const rect = wb.getBoundingClientRect();
        const maxW = Math.max(240, Math.min(540, Math.floor(rect.width * 0.42)));
        const raw = side === 'left' ? e.clientX - rect.left : rect.right - e.clientX;
        const clamped = Math.max(180, Math.min(maxW, Math.round(raw)));
        wb.style.setProperty(cssVar, `${clamped}px`);
      });

      const endDrag = (e: PointerEvent) => {
        if (!dragging) return;
        dragging = false;
        el.classList.remove('dragging');
        if (el.hasPointerCapture(e.pointerId)) el.releasePointerCapture(e.pointerId);
        const cur = wb.style.getPropertyValue(cssVar).replace('px', '').trim();
        if (cur) {
          try { localStorage.setItem(storageKey, cur); } catch { /* ignore */ }
        }
      };
      el.addEventListener('pointerup', endDrag);
      el.addEventListener('pointercancel', endDrag);
    };

    setup(leftRes, 'left', LEFT_KEY);
    setup(rightRes, 'right', RIGHT_KEY);
  }

  private bindProjectManager(): void {
    document.getElementById('btn-projects')?.addEventListener('click', () => this.openProjectModal());
    document.getElementById('btn-projects-close')?.addEventListener('click', () => this.closeProjectModal());
    const modal = document.getElementById('project-modal');
    modal?.addEventListener('click', (e) => {
      if (e.target === modal) this.closeProjectModal();
    });

    document.getElementById('btn-save-project')?.addEventListener('click', () => {
      void this.saveCurrentProjectAction();
    });
  }

  private async saveCurrentProjectAction(customName?: string): Promise<SavedProject> {
    if (this.activeProjectId && !customName) {
      const existing = this.savedProjects.find((p) => p.id === this.activeProjectId);
      const name = existing?.name ?? this.model.name;
      const snap = this.buildProjectSnapshot(this.activeProjectId, name, existing?.createdAt);
      await saveProject(snap);
      this.savedProjects = await listProjects();
      this.populateModelSelect();
      this.showToast(`Projekt „${snap.name}“ gespeichert.`);
      return snap;
    }

    const base = (customName ?? this.model.name.replace(/\.(step|stp)$/i, '')).trim() || 'Neues Projekt';
    const snap = this.buildProjectSnapshot(createProjectId(), base);
    await saveProject(snap);
    this.savedProjects = await listProjects();
    this.activeProjectId = snap.id;
    this.activeBuiltinKey = null;
    this.model.name = snap.name;
    this.populateModelSelect();
    this.showToast(`Als Projekt „${snap.name}“ gespeichert.`);
    return snap;
  }

  private exportProjectToFile(proj: SavedProject): void {
    const json = serializeProjectToJson(proj);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const safeName = proj.name.replace(/[^a-zA-Z0-9äöüÄÖÜß._-]+/g, '_');
    a.href = url;
    a.download = `${safeName}.gdt3d.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    this.showToast(`Projektdatei „${safeName}.gdt3d.json“ heruntergeladen.`);
  }

  private openProjectModal(): void {
    this.closePopovers();
    this.renderProjectModal();
    document.getElementById('project-modal')?.classList.add('open');
  }

  private closeProjectModal(): void {
    document.getElementById('project-modal')?.classList.remove('open');
  }

  private renderProjectModal(): void {
    const body = document.getElementById('project-modal-body');
    if (!body) return;

    const activeProj = this.activeProjectId
      ? this.savedProjects.find((p) => p.id === this.activeProjectId) ?? null
      : null;
    const currentDisplayName = activeProj?.name ?? this.model.name.replace(/\.(step|stp)$/i, '');

    const activeHtml = `<div class="proj-active-box">`
      + `<div class="form-label"><span>Aktives Modell ${activeProj ? '(gespeichertes Projekt)' : '(Referenzmodell)'}</span><span>${this.model.partNames.length} Bauteil(e) · ${this.tolerances.length + this.sizeTolerances.length} Tol.</span></div>`
      + `<div class="proj-row-flex">`
      + `<input type="text" id="proj-active-name" class="form-input" value="${escapeHtml(currentDisplayName)}" placeholder="Projektname…" />`
      + (activeProj
        ? `<button type="button" id="proj-rename-active" class="btn btn-sm btn-primary">Umbenennen</button>`
        : `<button type="button" id="proj-save-builtin" class="btn btn-sm btn-primary">💾 Als Projekt speichern</button>`)
      + `<button type="button" id="proj-dup-active" class="btn btn-sm" title="Kopie des aktuellen Standes anlegen">📋 Kopieren</button>`
      + `<button type="button" id="proj-export-active" class="btn btn-sm" title="Lokal als .gdt3d.json-Datei speichern">⬇ .gdt3d.json</button>`
      + `</div></div>`;

    const importBarHtml = `<div class="proj-row-flex">`
      + `<button type="button" id="proj-btn-step" class="btn btn-sm btn-primary">⬆ STEP importieren</button>`
      + `<button type="button" id="proj-btn-json" class="btn btn-sm">⬆ .gdt3d.json laden</button>`
      + `</div>`;

    const fmtDate = (ts: number) =>
      new Date(ts).toLocaleString('de-DE', {
        day: '2-digit',
        month: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
      });

    const listHtml = this.savedProjects.length === 0
      ? `<div style="color:var(--text-muted); font-size:11.5px; padding:8px 2px;">Noch keine gespeicherten Projekte. Importiere eine STEP-Datei oder speichere das aktuelle Modell oben.</div>`
      : `<div class="form-label"><span>Gespeicherte Projekte (${this.savedProjects.length})</span><span>Lokal im Browser (IndexedDB)</span></div>`
        + `<div class="proj-list">`
        + this.savedProjects
          .map((p) => {
            const isAct = p.id === this.activeProjectId;
            const faceCnt = p.model.features.filter((f) => !f.derived).length;
            const tolCnt = p.tolerances.length + (p.sizeTolerances?.length ?? 0);
            return `<div class="proj-item ${isAct ? 'active' : ''}">`
              + `<div class="proj-item-info">`
              + `<div class="proj-item-name" title="${escapeHtml(p.name)}">${isAct ? '● ' : ''}${escapeHtml(p.name)}</div>`
              + `<div class="proj-item-meta">${p.model.partNames.length} Teil(e) · ${faceCnt} Flächen · ${tolCnt} Tol. · ${fmtDate(p.updatedAt)}</div>`
              + `</div>`
              + `<div class="proj-item-actions">`
              + (isAct ? '' : `<button type="button" class="btn btn-sm btn-primary" data-proj-open="${p.id}">Öffnen</button>`)
              + `<button type="button" class="btn btn-sm" data-proj-copy="${p.id}" title="Projekt duplizieren">📋</button>`
              + `<button type="button" class="btn btn-sm" data-proj-export="${p.id}" title="Als .gdt3d.json herunterladen">⬇</button>`
              + `<button type="button" class="btn btn-sm" data-proj-del="${p.id}" title="Projekt löschen">🗑</button>`
              + `</div></div>`;
          })
          .join('')
        + `</div>`;

    body.innerHTML = activeHtml + importBarHtml + listHtml;

    const nameInp = body.querySelector<HTMLInputElement>('#proj-active-name');

    body.querySelector('#proj-rename-active')?.addEventListener('click', async () => {
      if (!activeProj) return;
      const nextName = (nameInp?.value ?? '').trim();
      if (!nextName) return;
      const snap = this.buildProjectSnapshot(activeProj.id, nextName, activeProj.createdAt);
      await saveProject(snap);
      this.savedProjects = await listProjects();
      this.model.name = nextName;
      this.populateModelSelect();
      this.renderProjectModal();
      this.showToast(`Projekt in „${nextName}“ umbenannt.`);
    });

    body.querySelector('#proj-save-builtin')?.addEventListener('click', async () => {
      const nextName = (nameInp?.value ?? '').trim() || currentDisplayName;
      await this.saveCurrentProjectAction(nextName);
      this.renderProjectModal();
    });

    body.querySelector('#proj-dup-active')?.addEventListener('click', async () => {
      const baseName = (nameInp?.value ?? '').trim() || currentDisplayName;
      const src = activeProj ?? this.buildProjectSnapshot(createProjectId(), baseName);
      const copy = cloneProjectRecord(src, `${baseName} (Kopie)`);
      await saveProject(copy);
      this.savedProjects = await listProjects();
      this.applySavedProject(copy);
      this.renderProjectModal();
      this.showToast(`Kopie „${copy.name}“ angelegt.`);
    });

    body.querySelector('#proj-export-active')?.addEventListener('click', () => {
      const baseName = (nameInp?.value ?? '').trim() || currentDisplayName;
      const snap = this.buildProjectSnapshot(this.activeProjectId ?? createProjectId(), baseName);
      this.exportProjectToFile(snap);
    });

    body.querySelector('#proj-btn-step')?.addEventListener('click', () => {
      this.closeProjectModal();
      this.el<HTMLInputElement>('step-file-input').click();
    });

    body.querySelector('#proj-btn-json')?.addEventListener('click', () => {
      this.closeProjectModal();
      document.getElementById('project-file-input')?.click();
    });

    body.querySelectorAll<HTMLButtonElement>('[data-proj-open]').forEach((b) => {
      b.addEventListener('click', () => {
        const p = this.savedProjects.find((x) => x.id === b.dataset.projOpen);
        if (p) {
          this.applySavedProject(p);
          this.closeProjectModal();
          this.showToast(`Projekt „${p.name}“ geöffnet.`);
        }
      });
    });

    body.querySelectorAll<HTMLButtonElement>('[data-proj-copy]').forEach((b) => {
      b.addEventListener('click', async () => {
        const src = this.savedProjects.find((x) => x.id === b.dataset.projCopy);
        if (!src) return;
        const copy = cloneProjectRecord(src, `${src.name} (Kopie)`);
        await saveProject(copy);
        this.savedProjects = await listProjects();
        this.populateModelSelect();
        this.renderProjectModal();
        this.showToast(`Projekt „${copy.name}“ kopiert.`);
      });
    });

    body.querySelectorAll<HTMLButtonElement>('[data-proj-export]').forEach((b) => {
      b.addEventListener('click', () => {
        const src = this.savedProjects.find((x) => x.id === b.dataset.projExport);
        if (src) this.exportProjectToFile(src);
      });
    });

    body.querySelectorAll<HTMLButtonElement>('[data-proj-del]').forEach((b) => {
      b.addEventListener('click', async () => {
        const id = b.dataset.projDel!;
        const target = this.savedProjects.find((x) => x.id === id);
        if (!target) return;
        await deleteProject(id);
        this.savedProjects = await listProjects();
        if (this.activeProjectId === id) {
          this.activeProjectId = null;
          if (this.savedProjects.length > 0) {
            this.applySavedProject(this.savedProjects[0]);
          } else {
            this.applyModel(BUILTIN_MODELS[0].create(), BUILTIN_MODELS[0].id);
          }
        } else {
          this.populateModelSelect();
        }
        this.renderProjectModal();
        this.showToast(`Projekt „${target.name}“ gelöscht.`);
      });
    });
  }

  private bindAssemblyControls(): void {
    const slExp = document.getElementById('sl-explode') as HTMLInputElement | null;
    const valExp = document.getElementById('val-explode');
    slExp?.addEventListener('input', () => {
      this.assemblyView.explodeFactor = Number(slExp.value) || 0;
      if (valExp) valExp.textContent = `${Math.round(this.assemblyView.explodeFactor * 100)}%`;
      this.viewport.syncState({
        datums: this.datums,
        datumAssociations: this.datumAssociations,
        tolerances: this.tolerances,
        sizeTolerances: this.sizeTolerances,
        activeDrfSeqKey: this.activeDrfSeqKey,
        deformState: this.deform,
        selectedId: this.selectedId,
        activeEnvelopeTargetId: this.envelopeTargetOverride,
        sdtReport: this.sdtReport,
        assemblyView: this.assemblyView,
        assemblyMates: this.assemblyMates,
        assemblyChainReport: this.assemblyChainReport,
        rebuildGeometry: true,
      });
      this.scheduleAutoSave();
    });

    const colBtn = document.getElementById('btn-part-colors') as HTMLButtonElement | null;
    colBtn?.addEventListener('click', () => {
      this.assemblyView.colorByPart = !this.assemblyView.colorByPart;
      colBtn.classList.toggle('active', this.assemblyView.colorByPart);
      this.refreshAll(true);
    });

    const resetBtn = document.getElementById('btn-parts-reset') as HTMLButtonElement | null;
    resetBtn?.addEventListener('click', () => {
      this.assemblyView.partModes = {};
      this.assemblyView.explodeFactor = 0;
      this.syncAssemblyToolbarUi();
      this.refreshAll(true);
      this.showToast('Alle Bauteile eingeblendet & Explosion zurückgesetzt.');
    });

    const togMates = document.getElementById('tog-mates') as HTMLButtonElement | null;
    togMates?.addEventListener('click', () => {
      this.assemblyView.showMates = !this.assemblyView.showMates;
      togMates.classList.toggle('active', this.assemblyView.showMates);
      this.refreshAll(true);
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
    this.renderFeatureTree();
    const activeRep =
      this.sdtTab === 'chain' && this.assemblyChainReport?.valid
        ? this.assemblyChainReport
        : this.sdtReport;
    if (activeRep) {
      const canvas = document.getElementById('sdt-hist') as HTMLCanvasElement | null;
      if (canvas) this.drawHistogram(canvas, activeRep);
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

      // Immediately persist imported STEP model as a clean editable project in IndexedDB!
      const cleanName = file.name.replace(/\.(step|stp)$/i, '').trim() || file.name;
      const snap = this.buildProjectSnapshot(createProjectId(), cleanName);
      snap.sourceFileName = file.name;
      await saveProject(snap);
      this.savedProjects = await listProjects();
      this.activeProjectId = snap.id;
      this.activeBuiltinKey = null;
      this.model.name = cleanName;
      this.populateModelSelect();

      const engineLbl = model.source === 'step-wasm' ? 'OpenCascade-WASM' : 'STEP-ASCII-Parser';
      this.showToast(
        `„${cleanName}“ importiert & gespeichert (${integralCount} Flächen, ${axisCount} Achsen, ${engineLbl}) – Bezüge & Toleranzen frei wählbar.`,
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.showToast(msg);
      this.el<HTMLElement>('vp-status').textContent = 'STEP-Import fehlgeschlagen';
    }
  }

  private async loadProjectFile(file: File): Promise<void> {
    try {
      const text = await file.text();
      const proj = deserializeProjectFromJson(text);
      await saveProject(proj);
      this.savedProjects = await listProjects();
      this.applySavedProject(proj);
      this.showToast(`Projekt „${proj.name}“ geladen & gespeichert.`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.showToast(msg);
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
      } else if (file && /\.json$/i.test(file.name)) {
        await this.loadProjectFile(file);
      } else if (file) {
        this.showToast('Bitte eine .step-, .stp- oder .gdt3d.json-Datei ablegen.');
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
      if (
        this.deform.playing
        && !this.tolerances.some((t) => t.active)
        && !this.sizeTolerances.some((s) => s.active)
        && (this.deform.generalDevMm ?? 0.06) <= 1e-6
      ) {
        this.showToast('Keine aktive Toleranz & Allgemeinabweichung = 0 – bitte Toleranz zuweisen oder Allgemeinabweichung erhöhen.');
      }
      this.refreshAll(true);
    });

    this.el<HTMLButtonElement>('btn-phase-reset').addEventListener('click', () => {
      this.deform.phase = 0.22;
      this.phaseDir = 1;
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

    const slContact = document.getElementById('sl-contact-size') as HTMLInputElement | null;
    const valContact = document.getElementById('val-contact-size');
    slContact?.addEventListener('input', () => {
      const v = Number(slContact.value);
      this.deform.contactPointScale = Number.isFinite(v) ? v : 1.0;
      if (valContact) valContact.textContent = `${formatDinDecimal(this.deform.contactPointScale, 1)}×`;
      this.refreshAll(true);
    });

    const slGen = document.getElementById('sl-general-dev') as HTMLInputElement | null;
    const valGen = document.getElementById('val-general-dev');
    slGen?.addEventListener('input', () => {
      const v = Number(slGen.value);
      this.deform.generalDevMm = Number.isFinite(v) ? Math.max(0, v) : 0.06;
      if (valGen) {
        valGen.textContent = this.deform.generalDevMm <= 1e-6 ? '0 µm (starr)' : formatUm(this.deform.generalDevMm);
      }
      this.refreshAll(true);
    });

    const slOp = document.getElementById('sl-part-opacity') as HTMLInputElement | null;
    const valOp = document.getElementById('val-part-opacity');
    slOp?.addEventListener('input', () => {
      const v = Number(slOp.value);
      this.deform.partOpacity = Number.isFinite(v) ? Math.max(0.1, Math.min(0.75, v)) : 0.26;
      if (valOp) valOp.textContent = `${Math.round(this.deform.partOpacity * 100)}%`;
      if (!this.deform.transparentPart) {
        this.deform.transparentPart = true;
        document.getElementById('tog-transparent')?.classList.add('active');
      }
      this.refreshAll(false);
    });
  }

  private bindEditor(): void {
    document.querySelectorAll<HTMLButtonElement>('[data-editor-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const next = btn.dataset.editorTab as 'gdt' | 'size';
        if (next === this.editorTab) return;
        this.editorTab = next;
        this.renderEditorControls();
      });
    });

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
      if (
        !target.closest('#ctx-menu')
        && !target.closest('#inline-popover')
        && !target.closest('.fcf-cell')
        && !target.closest('.size-din-frame')
      ) {
        this.closePopovers();
      }
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        this.closePopovers();
        this.closeProjectModal();
        return;
      }
      if (e.code === 'Space') {
        const tag = (document.activeElement?.tagName ?? '').toLowerCase();
        if (tag === 'input' || tag === 'select' || tag === 'textarea' || tag === 'button') return;
        if (document.getElementById('project-modal')?.classList.contains('open')) return;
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
        // True jump-free ping-pong oscillation between 0 and 1 (forward -> reverse -> forward)
        let next = this.deform.phase + this.phaseDir * dt * this.deform.speed * 0.36;
        if (next >= 1) {
          next = 1 - (next - 1);
          this.phaseDir = -1;
        } else if (next <= 0) {
          next = -next;
          this.phaseDir = 1;
        }
        this.deform.phase = Math.max(0, Math.min(1, next));
        this.el<HTMLInputElement>('sl-phase').value = this.deform.phase.toFixed(3);
        this.viewport.syncState({
          datums: this.datums,
          datumAssociations: this.datumAssociations,
          tolerances: this.tolerances,
          sizeTolerances: this.sizeTolerances,
          activeDrfSeqKey: this.activeDrfSeqKey,
          deformState: this.deform,
          selectedId: this.selectedId,
          activeEnvelopeTargetId: this.envelopeTargetOverride,
          sdtReport: this.sdtReport,
          assemblyView: this.assemblyView,
          assemblyMates: this.assemblyMates,
          assemblyChainReport: this.assemblyChainReport,
          rebuildGeometry: true,
        });
        this.updateTelemetryBadge();
        if (now - this.lastAssocUiUpdate >= 120) {
          this.lastAssocUiUpdate = now;
          this.renderAssocSummary();
          this.updateLiveSizeReadouts();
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

function shortPart(name: string): string {
  const cleaned = name.replace(/^Bauteil\s+\d+\s*[–-]\s*/i, '').trim();
  return cleaned || name;
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
