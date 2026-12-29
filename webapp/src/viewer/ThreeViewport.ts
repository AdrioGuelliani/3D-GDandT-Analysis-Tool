import * as THREE from 'three';
import type { CadFeature, CadModel, Vec3 } from '../cad/types';
import { clamp, orthoBasis, rotateVectorBetween, vAdd, vCross, vDot, vNorm, vScale, vSub, vUnit } from '../cad/vec3';
import {
  computePartExplodeOffsets,
  getPartColorHierarchy,
  getPartColorNum,
  hexNumToCss,
} from '../gdt/assemblyChain';
import { computeCombinedEnvelope } from '../gdt/combinedEnvelope';
import {
  drawCanvasTolSymbol,
  formatDatumRef,
  formatDinDecimal,
  TOL_META,
  usesDiameterZone,
} from '../gdt/dinSymbols';
import {
  computeAllAssociatedDatums,
  computeConeTaper,
  computeConeZoneShells,
  deformFaceMesh,
  evaluateDeformedAxisPoint,
  getFeatureLimits,
  resolveToleranceZoneFrame,
  type ConeShellSegment,
} from '../gdt/kinematics';
import {
  formatSizeLiveSummary,
  formatSizeSpecLabel,
  measureSizeTolerance,
  SIZE_OPERATOR_META,
} from '../gdt/sizeTolerance';
import {
  createDefaultDatumAssociations,
  type AssemblyChainReport,
  type AssemblyMate,
  type AssemblyViewState,
  type AssociatedAxisDatum,
  type AssociatedPlaneDatum,
  type AssocDrfContext,
  type CombinedEnvelope,
  type DatumAssociationMap,
  type DatumLabel,
  type DatumMap,
  type DeformState,
  type PartDisplayMode,
  type SdtReport,
  type SizeMeasurementResult,
  type SizeToleranceSpec,
  type ToleranceSpec,
} from '../gdt/types';

export interface HitCandidate {
  id: string;
  name: string;
  type: CadFeature['type'];
  distance: number;
  derived: boolean;
}

export interface ContextMenuEvent {
  clientX: number;
  clientY: number;
  hits: HitCandidate[];
  activeId: string | null;
  shiftKey: boolean;
}

export interface ViewportCallbacks {
  onSelect: (id: string | null, hits: HitCandidate[], cycled: boolean) => void;
  onHover: (id: string | null) => void;
  onContextMenu: (ev: ContextMenuEvent) => void;
}

export type CameraPreset = 'iso' | 'front' | 'right' | 'top' | 'bottom';

interface FaceRenderEntry {
  feat: CadFeature;
  mesh: THREE.Mesh;
  geometry: THREE.BufferGeometry;
  material: THREE.MeshStandardMaterial;
  edges: THREE.LineSegments | null;
  edgeVertexPairs: Uint32Array;
  basePositions: Float32Array;
  isDeformed: boolean;
}

/**
 * Precompute boundary & sharp-crease vertex index pairs once per face mesh so deformed CAD edges
 * update in-place in O(E) with zero heap allocations on every animation frame.
 */
function extractBoundaryEdgeIndexPairs(
  positions: Float32Array,
  indices: Uint32Array,
  creaseDeg = 22,
): Uint32Array {
  const cosThresh = Math.cos((creaseDeg * Math.PI) / 180);
  const edgeMap = new Map<string, { a: number; b: number; n1: Vec3; count: number; sharp: boolean }>();

  for (let i = 0; i + 2 < indices.length; i += 3) {
    const i0 = indices[i];
    const i1 = indices[i + 1];
    const i2 = indices[i + 2];
    const p0: Vec3 = [positions[i0 * 3], positions[i0 * 3 + 1], positions[i0 * 3 + 2]];
    const p1: Vec3 = [positions[i1 * 3], positions[i1 * 3 + 1], positions[i1 * 3 + 2]];
    const p2: Vec3 = [positions[i2 * 3], positions[i2 * 3 + 1], positions[i2 * 3 + 2]];
    const cross = vCross(vSub(p1, p0), vSub(p2, p0));
    if (vNorm(cross) < 1e-12) continue;
    const n = vUnit(cross);

    const triEdges: Array<[number, number]> = [
      [i0, i1],
      [i1, i2],
      [i2, i0],
    ];
    for (const [u, v] of triEdges) {
      const a = Math.min(u, v);
      const b = Math.max(u, v);
      const key = `${a}_${b}`;
      const prev = edgeMap.get(key);
      if (!prev) {
        edgeMap.set(key, { a, b, n1: n, count: 1, sharp: false });
      } else {
        prev.count++;
        if (vDot(prev.n1, n) < cosThresh) prev.sharp = true;
      }
    }
  }

  const out: number[] = [];
  for (const e of edgeMap.values()) {
    if (e.count === 1 || e.sharp) {
      out.push(e.a, e.b);
    }
  }
  return new Uint32Array(out);
}

interface Plane2DShape {
  isCircular: boolean;
  uMin: number;
  uMax: number;
  vMin: number;
  vMax: number;
  radius: number;
}

function computePlane2DShape(
  feat: CadFeature | undefined,
  origin: Vec3,
  e1: Vec3,
  e2: Vec3,
  fallbackR: number,
): Plane2DShape {
  if (!feat?.mesh || feat.mesh.positions.length < 9) {
    return {
      isCircular: true,
      uMin: -fallbackR,
      uMax: fallbackR,
      vMin: -fallbackR,
      vMax: fallbackR,
      radius: fallbackR,
    };
  }
  const pos = feat.mesh.positions;
  let uMin = Infinity,
    uMax = -Infinity,
    vMin = Infinity,
    vMax = -Infinity;
  let maxR = 0;
  for (let i = 0; i < pos.length; i += 3) {
    const rel: Vec3 = [pos[i] - origin[0], pos[i + 1] - origin[1], pos[i + 2] - origin[2]];
    const u = vDot(rel, e1);
    const v = vDot(rel, e2);
    if (u < uMin) uMin = u;
    if (u > uMax) uMax = u;
    if (v < vMin) vMin = v;
    if (v > vMax) vMax = v;
    const r = Math.hypot(u, v);
    if (r > maxR) maxR = r;
  }
  const w = Math.max(1e-3, uMax - uMin);
  const h = Math.max(1e-3, vMax - vMin);
  const aspect = Math.max(w, h) / Math.min(w, h);
  const fillRatio = feat.area / (w * h);
  // Circular/annular faces have near-1:1 aspect and area/bbox ratio near pi/4 (<= 0.84) with >= 16 vertices
  const nVerts = pos.length / 3;
  const isCircular =
    nVerts >= 16
    && aspect < 1.14
    && fillRatio < 0.85
    && fillRatio > 0.35;
  return {
    isCircular,
    uMin,
    uMax,
    vMin,
    vMax,
    radius: Math.max(1, maxR || fallbackR),
  };
}

function disposeGroup(group: THREE.Group): void {
  while (group.children.length > 0) {
    const child = group.children[0];
    group.remove(child);
    child.traverse((obj) => {
      const m = obj as THREE.Mesh;
      if (m.geometry) m.geometry.dispose();
      if (m.material) {
        if (Array.isArray(m.material)) m.material.forEach((mt) => mt.dispose());
        else m.material.dispose();
      }
    });
  }
}

function buildOrientationMatrix(axis: Vec3, origin: Vec3): THREE.Matrix4 {
  const [e1, e2, n] = orthoBasis(axis);
  const m = new THREE.Matrix4();
  // Map Three.js default Y-axis cylinder/cone to `n`, X to `e1`, Z to `e2` (right-handed: e1 x n = -e2 -> use e1, n, -e2? Check det!)
  // Right-handed basis: det([e1, n, e1 x n]) = +1. Since e1 x e2 = n, n x e1 = e2 => e1 x n = -e2!
  const zCol: Vec3 = [-e2[0], -e2[1], -e2[2]];
  m.set(
    e1[0], n[0], zCol[0], origin[0],
    e1[1], n[1], zCol[1], origin[1],
    e1[2], n[2], zCol[2], origin[2],
    0, 0, 0, 1,
  );
  return m;
}

export class ThreeViewport {
  private container: HTMLElement;
  private callbacks: ViewportCallbacks;

  private renderer: THREE.WebGLRenderer | null = null;
  private inputEl: HTMLElement;
  private scene: THREE.Scene;
  private orthoCam: THREE.OrthographicCamera;
  private perspCam: THREE.PerspectiveCamera;
  private isOrtho = true;

  private overlayCanvas: HTMLCanvasElement;
  private overlayCtx: CanvasRenderingContext2D;

  private modelGroup = new THREE.Group();
  private centerlineGroup = new THREE.Group();
  private zoneGroup = new THREE.Group();
  private combinedGroup = new THREE.Group();
  private assocDatumGroup = new THREE.Group();
  private sizeGroup = new THREE.Group();
  private mateGroup = new THREE.Group();
  private probeGroup = new THREE.Group();

  private faceEntries: FaceRenderEntry[] = [];
  private raycaster = new THREE.Raycaster();

  // Camera spherical state around Z-up (exact ±90° without gimbal lock)
  private target = new THREE.Vector3(0, 0, 20);
  private yaw = (42 * Math.PI) / 180;
  private pitch = (26 * Math.PI) / 180;
  private distance = 120;
  private orthoHalfH = 34;

  // Pointer interaction state
  private activePointerId: number | null = null;
  private pointerMode: 'none' | 'orbit' | 'pan' = 'none';
  private pointerBtn = -1;
  private pointerStartX = 0;
  private pointerStartY = 0;
  private pointerLastX = 0;
  private pointerLastY = 0;
  private pointerMoved = false;
  private suppressContextMenuUntil = 0;
  private cleanupFns: Array<() => void> = [];

  // App state synced into viewport
  private model: CadModel | null = null;
  private datums: DatumMap = { A: null, B: null, C: null };
  private datumAssociations: DatumAssociationMap = createDefaultDatumAssociations();
  private tolerances: ToleranceSpec[] = [];
  private sizeTolerances: SizeToleranceSpec[] = [];
  private activeDrfSeqKey: string | null = null;
  private deformState: DeformState | null = null;
  private selectedId: string | null = null;
  private hoveredId: string | null = null;
  private dropTargetId: string | null = null;
  private activeEnvelopeTargetId: string | null = null;
  private sdtReport: SdtReport | null = null;
  private assemblyView: AssemblyViewState = {
    partModes: {},
    colorByPart: true,
    explodeFactor: 0,
    showMates: true,
  };
  private assemblyMates: AssemblyMate[] = [];
  private assemblyChainReport: AssemblyChainReport | null = null;
  private partOffsets = new Map<string, Vec3>();
  private isLightTheme = false;

  // Cached computed overlays for HUD & status readout
  private lastEnvelope: CombinedEnvelope | null = null;
  private lastAssocDrf: AssocDrfContext | null = null;
  private lastDisplayedAssocDrf: AssocDrfContext | null = null;
  private lastDisplayedDrfSeqKey: string | null = null;
  private lastAssocPlanes: AssociatedPlaneDatum[] = [];
  private lastAssocAxes: AssociatedAxisDatum[] = [];
  private lastSizeMeasurements: SizeMeasurementResult[] = [];
  private lastDeformMaxUtil = 0;

  private width = 800;
  private height = 600;
  private resizeObserver: ResizeObserver;
  private rafId = 0;
  private needsOverlayRebuild = true;
  private destroyed = false;

  constructor(container: HTMLElement, callbacks: ViewportCallbacks) {
    this.container = container;
    this.callbacks = callbacks;

    this.scene = new THREE.Scene();

    try {
      const r = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance',
      });
      r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      r.domElement.className = 'vp-webgl';
      r.domElement.style.display = 'block';
      r.domElement.style.width = '100%';
      r.domElement.style.height = '100%';
      r.domElement.style.cursor = 'default';
      this.container.appendChild(r.domElement);
      this.renderer = r;
    } catch {
      this.renderer = null;
    }

    // 2D HUD overlay (also acts as full 3D software renderer fallback when WebGL is unavailable)
    this.overlayCanvas = document.createElement('canvas');
    this.overlayCanvas.className = 'vp-hud';
    if (!this.renderer) {
      this.overlayCanvas.style.pointerEvents = 'auto';
      this.overlayCanvas.style.cursor = 'default';
    }
    this.container.appendChild(this.overlayCanvas);
    const ctx = this.overlayCanvas.getContext('2d');
    if (!ctx) throw new Error('2D Overlay Canvas konnte nicht initialisiert werden.');
    this.overlayCtx = ctx;
    this.inputEl = this.renderer ? this.renderer.domElement : this.overlayCanvas;

    this.orthoCam = new THREE.OrthographicCamera(-40, 40, 30, -30, -2000, 2000);
    this.perspCam = new THREE.PerspectiveCamera(34, 4 / 3, 0.2, 5000);

    // Studio 3-point CAD lighting
    const hemi = new THREE.HemisphereLight(0xf1f5f9, 0x334155, 1.15);
    hemi.position.set(0, 0, 200);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffffff, 1.25);
    key.position.set(90, -110, 140);
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0x93c5fd, 0.55);
    rim.position.set(-120, 100, -40);
    this.scene.add(rim);

    const fill = new THREE.DirectionalLight(0xe2e8f0, 0.35);
    fill.position.set(0, 120, 40);
    this.scene.add(fill);

    this.scene.add(this.modelGroup);
    this.scene.add(this.centerlineGroup);
    this.scene.add(this.zoneGroup);
    this.scene.add(this.combinedGroup);
    this.scene.add(this.assocDatumGroup);
    this.scene.add(this.sizeGroup);
    this.scene.add(this.mateGroup);
    this.scene.add(this.probeGroup);

    this.bindEvents();
    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(this.container);
    this.handleResize();
    this.startLoop();
  }

  public setTheme(light: boolean): void {
    this.isLightTheme = light;
    this.updateFaceColors();
  }

  public setProjection(ortho: boolean): void {
    this.isOrtho = ortho;
    this.updateCamera();
  }

  public getProjection(): boolean {
    return this.isOrtho;
  }

  public setPresetView(preset: CameraPreset): void {
    switch (preset) {
      case 'iso':
        this.yaw = (42 * Math.PI) / 180;
        this.pitch = (26 * Math.PI) / 180;
        break;
      case 'front':
        this.yaw = -Math.PI / 2;
        this.pitch = 0;
        break;
      case 'right':
        this.yaw = 0;
        this.pitch = 0;
        break;
      case 'top':
        this.yaw = -Math.PI / 2;
        this.pitch = Math.PI / 2;
        break;
      case 'bottom':
        this.yaw = -Math.PI / 2;
        this.pitch = -Math.PI / 2;
        break;
    }
    if (this.model) this.fitToModel(this.model, false);
    this.updateCamera();
  }

  public fitToModel(model: CadModel, resetAngles = true): void {
    this.target.set(model.center[0], model.center[1], model.center[2]);
    const diag = Math.max(10, model.diag);
    this.orthoHalfH = diag * 0.66;
    this.distance = diag * 2.4;
    if (resetAngles) {
      this.yaw = (42 * Math.PI) / 180;
      this.pitch = (26 * Math.PI) / 180;
    }
    this.updateCamera();
  }

  private getPartMode(partName: string): PartDisplayMode {
    return this.assemblyView.partModes[partName] ?? 'solid';
  }

  private getPartOffset(partName: string): Vec3 {
    return this.partOffsets.get(partName) ?? [0, 0, 0];
  }

  private shiftPt(pt: Vec3, partName: string): Vec3 {
    const o = this.partOffsets.get(partName);
    if (!o || (o[0] === 0 && o[1] === 0 && o[2] === 0)) return pt;
    return [pt[0] + o[0], pt[1] + o[1], pt[2] + o[2]];
  }

  private applyPartTransforms(): void {
    if (!this.model) return;
    this.partOffsets = computePartExplodeOffsets(this.model, this.assemblyView.explodeFactor);
    for (const entry of this.faceEntries) {
      const o = this.getPartOffset(entry.feat.partName);
      entry.mesh.position.set(o[0], o[1], o[2]);
      entry.mesh.updateMatrixWorld();
    }
  }

  public setModel(model: CadModel): void {
    this.model = model;
    this.faceEntries = [];
    this.partOffsets.clear();
    disposeGroup(this.modelGroup);

    const useColors = this.assemblyView.colorByPart && model.partNames.length > 1;
    for (const feat of model.features) {
      if (feat.derived || !feat.mesh) continue;
      const geo = new THREE.BufferGeometry();
      const basePositions = new Float32Array(feat.mesh.positions);
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(basePositions), 3));
      geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(feat.mesh.normals), 3));
      geo.setIndex(new THREE.BufferAttribute(new Uint32Array(feat.mesh.indices), 1));

      const partIdx = Math.max(0, model.partNames.indexOf(feat.partName));
      const baseColor = feat.selectable
        ? getPartColorNum(partIdx, this.isLightTheme, useColors, model.partColors?.[feat.partName])
        : 0x64748b;

      const mat = new THREE.MeshStandardMaterial({
        color: baseColor,
        roughness: 0.42,
        metalness: 0.14,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });

      const mesh = new THREE.Mesh(geo, mat);
      mesh.userData = { featureId: feat.id };
      this.modelGroup.add(mesh);

      // Crisp CAD boundary / sharp feature edge lines (precomputed index pairs for 60 FPS live updates)
      const idxArr = new Uint32Array(feat.mesh.indices);
      const edgeVertexPairs = extractBoundaryEdgeIndexPairs(basePositions, idxArr, 22);
      const edgeCoords = new Float32Array(edgeVertexPairs.length * 3);
      for (let k = 0; k < edgeVertexPairs.length; k++) {
        const vi = edgeVertexPairs[k] * 3;
        const ei = k * 3;
        edgeCoords[ei] = basePositions[vi];
        edgeCoords[ei + 1] = basePositions[vi + 1];
        edgeCoords[ei + 2] = basePositions[vi + 2];
      }
      const edgeGeo = new THREE.BufferGeometry();
      edgeGeo.setAttribute('position', new THREE.BufferAttribute(edgeCoords, 3));
      const edgeMat = new THREE.LineBasicMaterial({
        color: this.isLightTheme ? 0x334155 : 0x0f172a,
        transparent: true,
        opacity: this.isLightTheme ? 0.55 : 0.72,
      });
      const edges = new THREE.LineSegments(edgeGeo, edgeMat);
      mesh.add(edges);

      this.faceEntries.push({
        feat,
        mesh,
        geometry: geo,
        material: mat,
        edges,
        edgeVertexPairs,
        basePositions,
        isDeformed: false,
      });
    }

    this.fitToModel(model, true);
    this.needsOverlayRebuild = true;
    this.applyPartTransforms();
    this.updateFaceColors();
  }

  public syncState(params: {
    datums: DatumMap;
    datumAssociations?: DatumAssociationMap;
    tolerances: ToleranceSpec[];
    sizeTolerances?: SizeToleranceSpec[];
    activeDrfSeqKey?: string | null;
    deformState: DeformState;
    selectedId: string | null;
    dropTargetId?: string | null;
    activeEnvelopeTargetId?: string | null;
    sdtReport?: SdtReport | null;
    assemblyView?: AssemblyViewState;
    assemblyMates?: AssemblyMate[];
    assemblyChainReport?: AssemblyChainReport | null;
    rebuildGeometry?: boolean;
  }): void {
    this.datums = params.datums;
    if (params.datumAssociations !== undefined) {
      this.datumAssociations = { ...params.datumAssociations };
    }
    this.tolerances = params.tolerances;
    if (params.sizeTolerances !== undefined) {
      this.sizeTolerances = params.sizeTolerances;
    }
    if (params.activeDrfSeqKey !== undefined) {
      this.activeDrfSeqKey = params.activeDrfSeqKey;
    }
    this.deformState = params.deformState;
    this.selectedId = params.selectedId;
    if (params.dropTargetId !== undefined) this.dropTargetId = params.dropTargetId;
    if (params.activeEnvelopeTargetId !== undefined) {
      this.activeEnvelopeTargetId = params.activeEnvelopeTargetId;
    }
    if (params.sdtReport !== undefined) this.sdtReport = params.sdtReport;
    if (params.assemblyView !== undefined) this.assemblyView = params.assemblyView;
    if (params.assemblyMates !== undefined) this.assemblyMates = params.assemblyMates;
    if (params.assemblyChainReport !== undefined) {
      this.assemblyChainReport = params.assemblyChainReport;
    }
    this.applyPartTransforms();
    this.updateFaceColors();
    if (params.rebuildGeometry !== false) {
      this.rebuildDeformationAndOverlays();
    } else {
      this.updateCenterlineColors();
    }
  }

  public setDropTarget(id: string | null): void {
    if (this.dropTargetId !== id) {
      this.dropTargetId = id;
      this.updateFaceColors();
      this.updateCenterlineColors();
    }
  }

  public getTelemetry(): {
    maxUtilPct: number;
    assocPlanes: AssociatedPlaneDatum[];
    assocAxes: AssociatedAxisDatum[];
    envelope: CombinedEnvelope | null;
    sizeMeasurements: SizeMeasurementResult[];
    assocDrf: AssocDrfContext | null;
    displayedAssocDrf: AssocDrfContext | null;
    displayedDrfSeqKey: string | null;
  } {
    return {
      maxUtilPct: Math.round(this.lastDeformMaxUtil * 100),
      assocPlanes: this.lastAssocPlanes,
      assocAxes: this.lastAssocAxes,
      envelope: this.lastEnvelope,
      sizeMeasurements: this.lastSizeMeasurements,
      assocDrf: this.lastAssocDrf,
      displayedAssocDrf: this.lastDisplayedAssocDrf,
      displayedDrfSeqKey: this.lastDisplayedDrfSeqKey,
    };
  }

  /** Perform a 3D raycast + 2D centerline proximity hit test at client coordinates (for click, hover, and drag-drop!). */
  public pickAtClient(clientX: number, clientY: number): HitCandidate[] {
    if (!this.model) return [];
    const rect = this.inputEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return [];
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const ndc = new THREE.Vector2((sx / rect.width) * 2 - 1, -(sy / rect.height) * 2 + 1);

    const cam = this.isOrtho ? this.orthoCam : this.perspCam;
    this.raycaster.setFromCamera(ndc, cam);

    const visibleMeshes = this.faceEntries
      .filter((e) => this.getPartMode(e.feat.partName) !== 'hidden')
      .map((e) => e.mesh);
    const hitsRaw = this.raycaster.intersectObjects(visibleMeshes, false);

    const globalTransparent = Boolean(this.deformState?.transparentPart);
    const byId = new Map<string, HitCandidate & { ghostBias: number }>();
    for (const h of hitsRaw) {
      const fid = h.object.userData.featureId as string | undefined;
      if (!fid || byId.has(fid)) continue;
      const feat = this.model.features.find((f) => f.id === fid);
      if (!feat || !feat.selectable) continue;
      const isGhost = this.getPartMode(feat.partName) === 'ghost' || globalTransparent;
      byId.set(fid, {
        id: feat.id,
        name: feat.name,
        type: feat.type,
        distance: h.distance,
        derived: false,
        // Solid faces win over translucent ghosted housings on direct click; centerlines win over transparent walls!
        ghostBias: isGhost ? 1 : 0,
      });
    }

    // Also test derived centerlines (A001, A002, ...) in screen space!
    if (!this.deformState || this.deformState.showCenterlines) {
      const visScale = this.deformState ? this.deformState.ampScale : 1;
      for (const feat of this.model.features) {
        if (!feat.derived || feat.type !== 'axis') continue;
        if (this.getPartMode(feat.partName) === 'hidden') continue;
        const len = Math.max(1e-3, feat.axialMax - feat.axialMin);
        const pad = this.getCenterlinePad(feat);
        const corePts: Vec3[] = [];
        for (let k = 0; k <= 10; k++) {
          const s = feat.axialMin + (k / 10) * len;
          const pt =
            this.deformState && this.deformState.enabled
              ? evaluateDeformedAxisPoint(
                  feat,
                  s,
                  this.model,
                  this.tolerances,
                  this.deformState,
                  visScale,
                  this.lastAssocDrf,
                  this.datums,
                  this.sizeTolerances,
                ).point
              : vAdd(feat.origin, vScale(feat.axis, s));
          corePts.push(pt);
        }
        const pFirst = corePts[0];
        const pLast = corePts[corePts.length - 1];
        const tanStart = vUnit(vSub(corePts[Math.min(2, corePts.length - 1)], pFirst));
        const tanEnd = vUnit(vSub(pLast, corePts[Math.max(0, corePts.length - 3)]));
        const extStart = vSub(pFirst, vScale(tanStart, pad));
        const extEnd = vAdd(pLast, vScale(tanEnd, pad));
        const samplePts = [extStart, ...corePts, extEnd];

        let bestDistPx = Infinity;
        let bestCamDist = Infinity;
        let prev2D: { x: number; y: number; camD: number } | null = null;

        for (const rawPt of samplePts) {
          const pt = this.shiftPt(rawPt, feat.partName);
          const p2 = this.projectToScreen(pt);
          if (!p2) {
            prev2D = null;
            continue;
          }
          if (prev2D) {
            const dPx = distPointToSegment2D(sx, sy, prev2D.x, prev2D.y, p2.x, p2.y);
            if (dPx < bestDistPx) {
              bestDistPx = dPx;
              bestCamDist = 0.5 * (prev2D.camD + p2.camD);
            }
          }
          prev2D = p2;
        }

        if (bestDistPx <= 11) {
          // When global Transparent mode is on, centerlines stay ghostBias=0 so they can be picked straight through translucent parts!
          const partGhost = !globalTransparent && this.getPartMode(feat.partName) === 'ghost';
          byId.set(feat.id, {
            id: feat.id,
            name: feat.name,
            type: 'axis',
            distance: bestCamDist,
            derived: true,
            ghostBias: partGhost ? 1 : 0,
          });
        }
      }
    }

    return [...byId.values()]
      .sort((a, b) => a.ghostBias - b.ghostBias || a.distance - b.distance)
      .map(({ ghostBias: _g, ...rest }) => rest);
  }

  private getCenterlinePad(feat: CadFeature): number {
    const len = Math.max(1, feat.axialMax - feat.axialMin);
    if (feat.halfAngleDeg !== null && feat.halfAngleDeg !== undefined) {
      return Math.max(len * 0.2, Math.min(Math.max(len * 0.95, 3.5), (feat.radius ?? 5) * 0.45));
    }
    return len * 0.16;
  }

  private getActiveCamera(): THREE.Camera {
    return this.isOrtho ? this.orthoCam : this.perspCam;
  }

  private updateCamera(): void {
    const aspect = Math.max(0.1, this.width / Math.max(1, this.height));
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);

    // Exact gimbal-lock-free Z-up camera frame for all pitch in [-pi/2, +pi/2]
    const eyeDir = new THREE.Vector3(cp * cy, cp * sy, sp);
    const camUp = new THREE.Vector3(-sp * cy, -sp * sy, cp);
    const eyePos = this.target.clone().addScaledVector(eyeDir, this.distance);

    this.orthoCam.left = -this.orthoHalfH * aspect;
    this.orthoCam.right = this.orthoHalfH * aspect;
    this.orthoCam.top = this.orthoHalfH;
    this.orthoCam.bottom = -this.orthoHalfH;
    this.orthoCam.near = -this.distance * 4;
    this.orthoCam.far = this.distance * 6;
    this.orthoCam.up.copy(camUp);
    this.orthoCam.position.copy(eyePos);
    this.orthoCam.lookAt(this.target);
    this.orthoCam.updateProjectionMatrix();
    this.orthoCam.updateMatrixWorld();

    this.perspCam.aspect = aspect;
    this.perspCam.near = Math.max(0.1, this.distance * 0.005);
    this.perspCam.far = this.distance * 14;
    this.perspCam.up.copy(camUp);
    this.perspCam.position.copy(eyePos);
    this.perspCam.lookAt(this.target);
    this.perspCam.updateProjectionMatrix();
    this.perspCam.updateMatrixWorld();
  }

  private updateFaceColors(): void {
    if (!this.model) return;
    const useColors = this.assemblyView.colorByPart && this.model.partNames.length > 1;
    const edgeColor = this.isLightTheme ? 0x334155 : 0x0f172a;
    const edgeOpacity = this.isLightTheme ? 0.55 : 0.72;
    const globalTransparent = Boolean(this.deformState?.transparentPart);
    const baseTransAlpha = clamp(this.deformState?.partOpacity ?? 0.26, 0.08, 0.85);

    for (const entry of this.faceEntries) {
      const id = entry.feat.id;
      const mode = this.getPartMode(entry.feat.partName);
      const isHidden = mode === 'hidden';
      const isGhost = mode === 'ghost';
      const isTransparent = isGhost || globalTransparent;

      entry.mesh.visible = !isHidden;
      if (entry.edges) entry.edges.visible = !isHidden;
      if (isHidden) continue;

      const partIdx = Math.max(0, this.model.partNames.indexOf(entry.feat.partName));
      let col = entry.feat.selectable
        ? getPartColorNum(partIdx, this.isLightTheme, useColors, this.model.partColors?.[entry.feat.partName])
        : 0x64748b;
      let emissive = 0x000000;
      let emissiveInt = 0;

      if (id === this.dropTargetId) {
        col = 0x06b6d4;
        emissive = 0x0891b2;
        emissiveInt = 0.28;
      } else if (id === this.selectedId) {
        col = 0xf97316;
        emissive = 0xea580c;
        emissiveInt = 0.16;
      } else if (id === this.hoveredId) {
        col = 0x38bdf8;
        emissive = 0x0284c7;
        emissiveInt = 0.14;
      }

      entry.material.color.setHex(col);
      entry.material.emissive.setHex(emissive);
      entry.material.emissiveIntensity = emissiveInt;

      const ghostAlpha = isGhost ? 0.22 : baseTransAlpha;
      const wantTransparent = isTransparent;
      const wantOpacity = isTransparent
        ? id === this.selectedId
          ? Math.min(0.62, ghostAlpha + 0.26)
          : id === this.hoveredId
            ? Math.min(0.50, ghostAlpha + 0.14)
            : ghostAlpha
        : 1.0;
      if (
        entry.material.transparent !== wantTransparent
        || Math.abs(entry.material.opacity - wantOpacity) > 1e-3
      ) {
        entry.material.transparent = wantTransparent;
        entry.material.opacity = wantOpacity;
        entry.material.depthWrite = !isTransparent;
        entry.material.needsUpdate = true;
      }
      entry.mesh.renderOrder = isTransparent ? 2 : 0;

      if (entry.edges) {
        const em = entry.edges.material as THREE.LineBasicMaterial;
        em.color.setHex(id === this.selectedId ? 0x7c2d12 : edgeColor);
        em.opacity = isTransparent
          ? id === this.selectedId
            ? 0.88
            : isGhost
              ? 0.26
              : 0.36
          : id === this.selectedId
            ? 0.95
            : edgeOpacity;
      }
    }
  }

  private usePartColorHierarchy(): boolean {
    return Boolean(this.model && this.assemblyView.colorByPart && this.model.partNames.length > 1);
  }

  private getPartDerivedHex(partName: string): number {
    if (!this.model || !this.usePartColorHierarchy()) return 0xef4444;
    const idx = Math.max(0, this.model.partNames.indexOf(partName));
    return getPartColorHierarchy(idx, this.isLightTheme, this.model.partColors?.[partName]).derived;
  }

  private getPartZoneHex(partName: string, fallbackHexCss: string): number {
    if (!this.model || !this.usePartColorHierarchy()) {
      return new THREE.Color(fallbackHexCss).getHex();
    }
    const idx = Math.max(0, this.model.partNames.indexOf(partName));
    return getPartColorHierarchy(idx, this.isLightTheme, this.model.partColors?.[partName]).zone;
  }

  private updateCenterlineColors(): void {
    this.centerlineGroup.traverse((obj) => {
      const fid = obj.userData?.featureId as string | undefined;
      if (!fid) return;
      const partName = obj.userData?.partName as string | undefined;
      const isDrop = fid === this.dropTargetId;
      const isSel = fid === this.selectedId;
      const isHov = fid === this.hoveredId;
      const baseHex = partName ? this.getPartDerivedHex(partName) : 0xef4444;
      const hex = isDrop ? 0x06b6d4 : isSel ? 0xf97316 : isHov ? 0x38bdf8 : baseHex;
      if (obj instanceof THREE.Line) {
        const mat = obj.material as THREE.LineDashedMaterial;
        mat.color.setHex(hex);
        mat.opacity = isSel || isHov || isDrop ? 1.0 : 0.92;
      } else if (obj instanceof THREE.Mesh) {
        const mat = obj.material as THREE.MeshBasicMaterial;
        mat.color.setHex(hex);
      }
    });
  }

  private addPlaneZonePlate(
    parent: THREE.Group,
    feat: CadFeature | undefined,
    origin: Vec3,
    normal: Vec3,
    fallbackR: number,
    padRatio: number,
    fillCol: THREE.Color,
    edgeCol: THREE.Color,
    fillOpacity: number,
    renderOrderBase: number,
    partOffset: Vec3 = [0, 0, 0],
    rotateDir?: (v: Vec3) => Vec3,
  ): void {
    // Compute 2D footprint in the feature's nominal basis, then rigidly rotate (e1, e2) to `normal`
    // so rectangular plates stay aligned with CAD edges and never twist or shrink when tilting with Datum A!
    let e1: Vec3;
    let e2: Vec3;
    let shape: Plane2DShape;
    if (feat && feat.type === 'plane') {
      const n0 = vUnit(feat.axis);
      const [e1_0, e2_0] = orthoBasis(n0);
      shape = computePlane2DShape(feat, feat.origin, e1_0, e2_0, fallbackR);
      if (rotateDir) {
        e1 = vUnit(rotateDir(e1_0));
        e2 = vUnit(rotateDir(e2_0));
      } else {
        e1 = vUnit(rotateVectorBetween(e1_0, n0, normal));
        e2 = vUnit(rotateVectorBetween(e2_0, n0, normal));
      }
    } else {
      [e1, e2] = orthoBasis(normal);
      shape = computePlane2DShape(feat, origin, e1, e2, fallbackR);
    }
    const drawOrigin = vAdd(origin, partOffset);

    if (shape.isCircular) {
      const r = shape.radius * (1 + padRatio);
      const q = new THREE.Quaternion().setFromUnitVectors(
        new THREE.Vector3(0, 0, 1),
        new THREE.Vector3(normal[0], normal[1], normal[2]).normalize(),
      );
      const disk = new THREE.Mesh(
        new THREE.CircleGeometry(r, 48),
        new THREE.MeshBasicMaterial({
          color: fillCol,
          transparent: true,
          opacity: fillOpacity,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      );
      disk.position.set(drawOrigin[0], drawOrigin[1], drawOrigin[2]);
      disk.quaternion.copy(q);
      disk.renderOrder = renderOrderBase;
      parent.add(disk);
      this.addContourRing(parent, drawOrigin, normal, r, edgeCol, true);
      return;
    }

    const w = Math.max(1, shape.uMax - shape.uMin);
    const h = Math.max(1, shape.vMax - shape.vMin);
    const pad = Math.max(0.8, Math.min(w, h) * padRatio);
    const u0 = shape.uMin - pad;
    const u1 = shape.uMax + pad;
    const v0 = shape.vMin - pad;
    const v1 = shape.vMax + pad;

    const c0 = vAdd(drawOrigin, vAdd(vScale(e1, u0), vScale(e2, v0)));
    const c1 = vAdd(drawOrigin, vAdd(vScale(e1, u1), vScale(e2, v0)));
    const c2 = vAdd(drawOrigin, vAdd(vScale(e1, u1), vScale(e2, v1)));
    const c3 = vAdd(drawOrigin, vAdd(vScale(e1, u0), vScale(e2, v1)));

    const quadGeo = new THREE.BufferGeometry();
    quadGeo.setAttribute(
      'position',
      new THREE.Float32BufferAttribute([...c0, ...c1, ...c2, ...c0, ...c2, ...c3], 3),
    );
    const quad = new THREE.Mesh(
      quadGeo,
      new THREE.MeshBasicMaterial({
        color: fillCol,
        transparent: true,
        opacity: fillOpacity,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    quad.renderOrder = renderOrderBase;
    parent.add(quad);

    const perim = [c0, c1, c2, c3, c0].map((p) => new THREE.Vector3(p[0], p[1], p[2]));
    const dashRef = Math.max(0.8, Math.max(w, h) * 0.045);
    const border = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(perim),
      new THREE.LineDashedMaterial({
        color: edgeCol,
        dashSize: dashRef,
        gapSize: dashRef * 0.6,
        transparent: true,
        opacity: 0.88,
      }),
    );
    border.computeLineDistances();
    border.renderOrder = renderOrderBase + 1;
    parent.add(border);
  }

  private rebuildDeformationAndOverlays(): void {
    this.needsOverlayRebuild = false;
    if (!this.model || !this.deformState) return;

    const state = this.deformState;
    const visScale = state.ampScale;
    let maxUtil = 0;

    // =========================================================================
    // STAGE 1: Compute live DIN EN ISO 5459 Associated Datum Systems (global A->B->C
    // AND per-specification DRFs for every unique datum sequence in active tolerances!)
    // =========================================================================
    const assoc = computeAllAssociatedDatums(
      this.model,
      this.datums,
      this.tolerances,
      state,
      visScale,
      this.datumAssociations,
      this.sizeTolerances,
    );
    this.lastAssocDrf = assoc;

    // =========================================================================
    // STAGE 2A: Deform ALL selectable faces (untoleranced -> free deviation;
    // toleranced -> strictly inside floating form, LP size, or DRF-coupled zone!)
    // =========================================================================
    const floatingFrames = new Map<string, { origin?: Vec3; axis?: Vec3 }>();
    const deformedPosMap = new Map<string, Float32Array>();
    const effVisScaleMap = new Map<string, number>();
    const meanRadiusShifts = new Map<string, number>();
    const meanNormalShifts = new Map<string, number>();

    for (const entry of this.faceEntries) {
      if (this.getPartMode(entry.feat.partName) === 'hidden') continue;
      const lim = state.enabled
        ? getFeatureLimits(entry.feat, this.model, this.tolerances, state, this.datums, this.sizeTolerances)
        : null;
      const shouldDeform = !!lim?.hasAny;
      if (!shouldDeform && !entry.isDeformed) continue;

      const posAttr = entry.geometry.getAttribute('position') as THREE.BufferAttribute;
      const posArr = posAttr.array as Float32Array;
      if (shouldDeform) {
        const def = deformFaceMesh(
          entry.feat,
          this.model,
          this.tolerances,
          state,
          visScale,
          assoc,
          this.datums,
          this.sizeTolerances,
        );
        if (!def.isFreeDeform && def.utilizationRatio > maxUtil) {
          maxUtil = def.utilizationRatio;
        }
        posArr.set(def.positions);
        entry.isDeformed = true;
        deformedPosMap.set(entry.feat.id, def.positions);
        effVisScaleMap.set(entry.feat.id, def.effectiveVisualScale ?? visScale);
        if (def.meanRadiusShiftMm) meanRadiusShifts.set(entry.feat.id, def.meanRadiusShiftMm);
        if (def.meanNormalShiftMm) meanNormalShifts.set(entry.feat.id, def.meanNormalShiftMm);
        if (def.floatingOrigin || def.floatingAxis) {
          floatingFrames.set(entry.feat.id, {
            origin: def.floatingOrigin,
            axis: def.floatingAxis,
          });
        }
      } else {
        posArr.set(entry.basePositions);
        entry.isDeformed = false;
      }
      posAttr.needsUpdate = true;
      entry.geometry.computeVertexNormals();

      // Zero-allocation in-place CAD boundary edge update (60 FPS even on 125-face assemblies!)
      if (entry.edges && entry.edgeVertexPairs.length > 0) {
        const edgeAttr = entry.edges.geometry.getAttribute('position') as THREE.BufferAttribute;
        const edgeArr = edgeAttr.array as Float32Array;
        const pairs = entry.edgeVertexPairs;
        for (let k = 0; k < pairs.length; k++) {
          const vi = pairs[k] * 3;
          const ei = k * 3;
          edgeArr[ei] = posArr[vi];
          edgeArr[ei + 1] = posArr[vi + 1];
          edgeArr[ei + 2] = posArr[vi + 2];
        }
        edgeAttr.needsUpdate = true;
      }
    }
    this.lastDeformMaxUtil = maxUtil;

    // =========================================================================
    // STAGE 2B: Rebuild derived centerlines (coupled to DRF & live deformation)
    // =========================================================================
    disposeGroup(this.centerlineGroup);
    if (state.showCenterlines) {
      const markerGeo = new THREE.SphereGeometry(Math.max(0.35, this.model.diag * 0.0085), 10, 10);
      for (const feat of this.model.features) {
        if (!feat.derived || feat.type !== 'axis') continue;
        if (this.getPartMode(feat.partName) === 'hidden') continue;
        const partOff = this.getPartOffset(feat.partName);
        const len = Math.max(1e-3, feat.axialMax - feat.axialMin);
        const pad = this.getCenterlinePad(feat);
        const totalAxisLen = len + 2 * pad;
        const isSel = feat.id === this.selectedId;
        const isHov = feat.id === this.hoveredId;
        const isDrop = feat.id === this.dropTargetId;

        const coreSteps = 24;
        const corePts: Vec3[] = [];
        const axLim = state.enabled
          ? getFeatureLimits(feat, this.model, this.tolerances, state, this.datums)
          : null;
        for (let k = 0; k <= coreSteps; k++) {
          const s = feat.axialMin + (k / coreSteps) * len;
          if (state.enabled) {
            const evalRes = evaluateDeformedAxisPoint(
              feat,
              s,
              this.model,
              this.tolerances,
              state,
              visScale,
              assoc,
              this.datums,
              this.sizeTolerances,
            );
            corePts.push(evalRes.point);
            if (axLim?.hasExplicitTol && evalRes.zoneRadiusMm > 1e-9) {
              const u = Math.min(0.999, evalRes.radialOffsetMm / evalRes.zoneRadiusMm);
              if (u > maxUtil) maxUtil = u;
            }
          } else {
            corePts.push(vAdd(feat.origin, vScale(feat.axis, s)));
          }
        }

        // Extend centerline smoothly along deformed end tangents
        const pFirst = corePts[0];
        const pLast = corePts[corePts.length - 1];
        const tanStart = vUnit(vSub(corePts[Math.min(2, corePts.length - 1)], pFirst));
        const tanEnd = vUnit(vSub(pLast, corePts[Math.max(0, corePts.length - 3)]));
        const extStart = vSub(pFirst, vScale(tanStart, pad));
        const extEnd = vAdd(pLast, vScale(tanEnd, pad));

        const allPts = [extStart, ...corePts, extEnd].map((pt) => {
          const sp = vAdd(pt, partOff);
          return new THREE.Vector3(sp[0], sp[1], sp[2]);
        });

        const baseAxisHex = this.getPartDerivedHex(feat.partName);
        const axisHex = isDrop ? 0x06b6d4 : isSel ? 0xf97316 : isHov ? 0x38bdf8 : baseAxisHex;
        const lineGeo = new THREE.BufferGeometry().setFromPoints(allPts);
        const dashUnit = Math.max(0.65, Math.min(totalAxisLen * 0.14, Math.max(1.2, len * 0.09)));
        const lineMat = new THREE.LineDashedMaterial({
          color: axisHex,
          dashSize: dashUnit,
          gapSize: dashUnit * 0.48,
          depthTest: false,
          transparent: true,
          opacity: isSel || isHov || isDrop ? 1.0 : 0.92,
        });
        const line = new THREE.Line(lineGeo, lineMat);
        line.userData = { featureId: feat.id, partName: feat.partName };
        line.computeLineDistances();
        line.renderOrder = 20;
        this.centerlineGroup.add(line);

        const markerMat = new THREE.MeshBasicMaterial({
          color: axisHex,
          depthTest: false,
        });
        for (const endPt of [allPts[0], allPts[allPts.length - 1]]) {
          const dot = new THREE.Mesh(markerGeo.clone(), markerMat);
          dot.userData = { featureId: feat.id, partName: feat.partName };
          dot.position.copy(endPt);
          dot.renderOrder = 21;
          this.centerlineGroup.add(dot);
        }
      }
      markerGeo.dispose();
    }
    this.lastDeformMaxUtil = maxUtil;

    // Helper for exact coaxial conical frustum shells (with apex-safe contour rings)
    const addConeShellSegment = (
      targetGroup: THREE.Group,
      centerMid: Vec3,
      axisDir: Vec3,
      seg: ConeShellSegment,
      fillCol: THREE.Color,
      edgeCol: THREE.Color,
      opacity: number,
      renderOrder: number,
    ) => {
      const segLen = Math.max(1e-3, seg.sMax - seg.sMin);
      const segMid = vAdd(centerMid, vScale(axisDir, 0.5 * (seg.sMin + seg.sMax)));
      const segOrient = buildOrientationMatrix(axisDir, segMid);
      const coneGeo = new THREE.CylinderGeometry(seg.rTop, seg.rBot, segLen, 40, 1, true);
      const coneMesh = new THREE.Mesh(
        coneGeo,
        new THREE.MeshBasicMaterial({
          color: fillCol,
          transparent: true,
          opacity,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      );
      coneMesh.applyMatrix4(segOrient);
      coneMesh.renderOrder = renderOrder;
      targetGroup.add(coneMesh);
      if (seg.rBot > 0.02) {
        this.addContourRing(targetGroup, vAdd(centerMid, vScale(axisDir, seg.sMin)), axisDir, seg.rBot, edgeCol, true);
      }
      if (seg.rTop > 0.02) {
        this.addContourRing(targetGroup, vAdd(centerMid, vScale(axisDir, seg.sMax)), axisDir, seg.rTop, edgeCol, true);
      }
    };

    // =========================================================================
    // STAGE 2C: Rebuild Individual 3D Tolerance Zones (COUPLED TO LIVE DRF!)
    // =========================================================================
    disposeGroup(this.zoneGroup);
    if (state.showZones) {
      for (const tol of this.tolerances) {
        if (!tol.active) continue;
        const feat = this.model.features.find((f) => f.id === tol.targetId);
        if (!feat || this.getPartMode(feat.partName) === 'hidden') continue;
        const partOff = this.getPartOffset(feat.partName);
        const col = new THREE.Color(this.getPartZoneHex(feat.partName, TOL_META[tol.type].color));
        const halfVisual = Math.max(0.15, 0.5 * tol.valueMm * visScale);

        if (feat.type === 'plane') {
          const zf = resolveToleranceZoneFrame(
            tol.type,
            tol.datums,
            feat,
            this.model,
            state.enabled ? assoc : null,
            state.enabled ? floatingFrames.get(feat.id) : null,
          );
          const effS = effVisScaleMap.get(feat.id) ?? visScale;
          const isOriPlane =
            tol.type === 'parallelism' || tol.type === 'perpendicularity' || tol.type === 'angularity';
          const shiftMm = state.enabled && isOriPlane ? (meanNormalShifts.get(feat.id) ?? 0) : 0;
          const planeOrigin =
            Math.abs(shiftMm) > 1e-9 ? vAdd(zf.origin, vScale(zf.axis, shiftMm * effS)) : zf.origin;
          const planeHalfVis = Math.max(0.15, 0.5 * tol.valueMm * effS);
          for (const sign of [-1, 1]) {
            const center = vAdd(planeOrigin, vScale(zf.axis, sign * planeHalfVis));
            this.addPlaneZonePlate(
              this.zoneGroup,
              feat,
              center,
              zf.axis,
              feat.radius ?? 10,
              0.12,
              col,
              col,
              0.14,
              10,
              partOff,
              zf.rotateDir,
            );
          }
        } else if (feat.type === 'cylinder' && tol.type === 'cylindricity') {
          const effS = effVisScaleMap.get(feat.id) ?? visScale;
          const meanShiftVis = state.enabled ? (meanRadiusShifts.get(feat.id) ?? 0) * effS : 0;
          const R = Math.max(0.5, (feat.radius ?? 10) + meanShiftVis);
          const cylHalfVis = Math.max(0.15, 0.5 * tol.valueMm * effS);
          const len = Math.max(1, feat.axialMax - feat.axialMin);
          const halfLen = 0.5 * len;
          const zf = resolveToleranceZoneFrame(
            'cylindricity',
            [],
            feat,
            this.model,
            state.enabled ? assoc : null,
            state.enabled ? floatingFrames.get(feat.id) : null,
          );
          const mid = vAdd(zf.origin, partOff);
          const orient = buildOrientationMatrix(zf.axis, mid);
          for (const rr of [Math.max(0.4, R - cylHalfVis), R + cylHalfVis]) {
            const cGeo = new THREE.CylinderGeometry(rr, rr, len, 40, 1, true);
            const cMat = new THREE.MeshBasicMaterial({
              color: col,
              transparent: true,
              opacity: 0.11,
              side: THREE.DoubleSide,
              depthWrite: false,
            });
            const cMesh = new THREE.Mesh(cGeo, cMat);
            cMesh.applyMatrix4(orient);
            cMesh.renderOrder = 10;
            this.zoneGroup.add(cMesh);

            this.addContourRing(this.zoneGroup, vAdd(mid, vScale(zf.axis, -halfLen)), zf.axis, rr, col, true);
            this.addContourRing(this.zoneGroup, vAdd(mid, vScale(zf.axis, halfLen)), zf.axis, rr, col, true);
          }
        } else if (
          feat.type === 'cylinder'
          || feat.type === 'axis'
          || (feat.type === 'cone' && usesDiameterZone(tol.type, feat.type))
        ) {
          // Cylindrical axis tolerance zone ⌀t — coupled to moving Prüfplatte A / Ersatzachse B / DRF!
          const cyl =
            feat.type === 'axis' && feat.parentId
              ? this.model.features.find((f) => f.id === feat.parentId) ?? feat
              : feat;
          const len = Math.max(1, cyl.axialMax - cyl.axialMin);
          const halfLen = 0.5 * len;
          const zf = resolveToleranceZoneFrame(
            tol.type,
            tol.datums,
            cyl,
            this.model,
            state.enabled ? assoc : null,
            state.enabled ? floatingFrames.get(cyl.id) : null,
          );
          const mid = vAdd(zf.origin, partOff);
          const orient = buildOrientationMatrix(zf.axis, mid);
          const zRad = Math.min((cyl.radius ?? 10) * 0.85, Math.max(0.25, halfVisual));

          const cGeo = new THREE.CylinderGeometry(zRad, zRad, len, 32, 1, true);
          const cMat = new THREE.MeshBasicMaterial({
            color: col,
            transparent: true,
            opacity: 0.22,
            side: THREE.DoubleSide,
            depthWrite: false,
          });
          const cMesh = new THREE.Mesh(cGeo, cMat);
          cMesh.applyMatrix4(orient);
          cMesh.renderOrder = 12;
          this.zoneGroup.add(cMesh);

          this.addContourRing(this.zoneGroup, vAdd(mid, vScale(zf.axis, -halfLen)), zf.axis, zRad, col, false);
          this.addContourRing(this.zoneGroup, vAdd(mid, vScale(zf.axis, halfLen)), zf.axis, zRad, col, false);
        } else if (feat.type === 'cone') {
          // Exact coaxial conical frustum tolerance shells (shared 1:1 with deformFaceMesh!)
          const zf = resolveToleranceZoneFrame(
            tol.type,
            tol.datums,
            feat,
            this.model,
            state.enabled ? assoc : null,
            state.enabled ? floatingFrames.get(feat.id) : null,
          );
          const mid = vAdd(zf.origin, partOff);
          const shells = computeConeZoneShells(feat, 0.5 * tol.valueMm, visScale);
          addConeShellSegment(this.zoneGroup, mid, zf.axis, shells.outer, col, col, 0.14, 11);
          if (shells.inner) {
            addConeShellSegment(this.zoneGroup, mid, zf.axis, shells.inner, col, col, 0.14, 11);
          }
        } else if (feat.type === 'sphere') {
          const zf = resolveToleranceZoneFrame(
            tol.type,
            tol.datums,
            feat,
            this.model,
            state.enabled ? assoc : null,
            state.enabled ? floatingFrames.get(feat.id) : null,
          );
          const zRad = Math.min((feat.radius ?? 8) * 0.85, Math.max(0.25, halfVisual));
          const sOrig = vAdd(zf.origin, partOff);
          const sphMesh = new THREE.Mesh(
            new THREE.SphereGeometry(zRad, 24, 18),
            new THREE.MeshBasicMaterial({
              color: col,
              transparent: true,
              opacity: 0.22,
              side: THREE.DoubleSide,
              depthWrite: false,
            }),
          );
          sphMesh.position.set(sOrig[0], sOrig[1], sOrig[2]);
          sphMesh.renderOrder = 12;
          this.zoneGroup.add(sphMesh);
          this.addContourRing(this.zoneGroup, sOrig, [0, 0, 1], zRad, col, true);
          this.addContourRing(this.zoneGroup, sOrig, [1, 0, 0], zRad, col, true);
        }
      }
    }

    // =========================================================================
    // STAGE 2D: Rebuild Combined 3D Tolerance Envelope (∑ Kombinierte Zone)
    // =========================================================================
    disposeGroup(this.combinedGroup);
    this.lastEnvelope = computeCombinedEnvelope(
      this.model,
      this.datums,
      this.tolerances,
      this.activeEnvelopeTargetId,
      this.selectedId,
    );
    if (state.showCombinedZone && this.lastEnvelope && this.lastEnvelope.worstCaseMm > 0) {
      const env = this.lastEnvelope;
      const targetFeat = this.model.features.find((f) => f.id === env.targetId);
      if (targetFeat && this.getPartMode(targetFeat.partName) !== 'hidden') {
        const partOff = this.getPartOffset(targetFeat.partName);
        const envFillCol = new THREE.Color(0x2563eb);
        const envEdgeCol = new THREE.Color(0x38bdf8);

        const targetGeomFeat =
          targetFeat.type === 'axis' && targetFeat.parentId
            ? this.model.features.find((f) => f.id === targetFeat.parentId) ?? targetFeat
            : targetFeat;
        const targetLim = getFeatureLimits(targetFeat, this.model, this.tolerances, state, this.datums);
        const envKind =
          targetLim.governingKind === 'location'
            ? 'location'
            : env.datumChain.length > 0
              ? 'orientation'
              : 'form';
        const envDatums =
          targetLim.governingRefDatums.length > 0 ? targetLim.governingRefDatums : env.datumChain;
        const envZf = resolveToleranceZoneFrame(
          envKind,
          envDatums,
          targetGeomFeat,
          this.model,
          state.enabled ? assoc : null,
          state.enabled ? floatingFrames.get(targetGeomFeat.id) : null,
        );

        if (!env.isAxisEnvelope) {
          if (targetGeomFeat.type === 'cone') {
            // Coaxial conical surface envelope around the cone flank (supporting flared datum propagation)
            const taper = computeConeTaper(targetGeomFeat);
            const maxR = Math.max(taper.rBot, taper.rTop, 0.5);
            const cosSafe = Math.max(0.15, taper.cosA);
            const maxHalfMm = Math.max(env.baseHalfWidthMm, env.topHalfWidthMm, 1e-6);
            const maxRadOff = maxR * 0.72;
            let envVisScale = visScale;
            if ((maxHalfMm * visScale) / cosSafe > maxRadOff) {
              envVisScale = (maxRadOff * cosSafe) / maxHalfMm;
            }
            const radOffBot = (env.baseHalfWidthMm * envVisScale) / cosSafe;
            const radOffTop = (env.topHalfWidthMm * envVisScale) / cosSafe;
            const halfLen = 0.5 * taper.len;
            const mid = vAdd(envZf.origin, partOff);

            addConeShellSegment(
              this.combinedGroup,
              mid,
              envZf.axis,
              {
                rBot: taper.rBot + radOffBot,
                rTop: taper.rTop + radOffTop,
                sMin: -halfLen,
                sMax: halfLen,
              },
              envFillCol,
              envEdgeCol,
              0.14,
              14,
            );

            const rInBot = taper.rBot - radOffBot;
            const rInTop = taper.rTop - radOffTop;
            if (rInBot >= 0 && rInTop >= 0) {
              addConeShellSegment(
                this.combinedGroup,
                mid,
                envZf.axis,
                { rBot: rInBot, rTop: rInTop, sMin: -halfLen, sMax: halfLen },
                envFillCol,
                envEdgeCol,
                0.14,
                14,
              );
            } else if ((rInBot > 0 || rInTop > 0) && Math.abs(rInTop - rInBot) > 1e-8) {
              const uZero = clamp(-rInBot / (rInTop - rInBot), 0, 1);
              const sZero = -halfLen + uZero * taper.len;
              const sInMin = rInBot <= 0 ? sZero : -halfLen;
              const sInMax = rInTop <= 0 ? sZero : halfLen;
              if (sInMax - sInMin > 1e-3) {
                addConeShellSegment(
                  this.combinedGroup,
                  mid,
                  envZf.axis,
                  {
                    rBot: Math.max(0, rInBot <= 0 ? 0 : rInBot),
                    rTop: Math.max(0, rInTop <= 0 ? 0 : rInTop),
                    sMin: sInMin,
                    sMax: sInMax,
                  },
                  envFillCol,
                  envEdgeCol,
                  0.14,
                  14,
                );
              }
            }
          } else if (targetGeomFeat.type === 'cylinder') {
            // Coaxial cylindrical surface envelope (e.g. pure Cylindricity)
            const effS = effVisScaleMap.get(targetGeomFeat.id) ?? visScale;
            const meanShiftVis = state.enabled ? (meanRadiusShifts.get(targetGeomFeat.id) ?? 0) * effS : 0;
            const R = Math.max(0.5, (targetGeomFeat.radius ?? 10) + meanShiftVis);
            const len = Math.max(1, targetGeomFeat.axialMax - targetGeomFeat.axialMin);
            const halfLen = 0.5 * len;
            const mid = vAdd(envZf.origin, partOff);
            const orient = buildOrientationMatrix(envZf.axis, mid);
            const halfV = Math.max(0.22, env.maxHalfWidthMm * effS);
            for (const rr of [Math.max(0.4, R - halfV), R + halfV]) {
              const cGeo = new THREE.CylinderGeometry(rr, rr, len, 40, 1, true);
              const cMesh = new THREE.Mesh(
                cGeo,
                new THREE.MeshBasicMaterial({
                  color: envFillCol,
                  transparent: true,
                  opacity: 0.13,
                  side: THREE.DoubleSide,
                  depthWrite: false,
                }),
              );
              cMesh.applyMatrix4(orient);
              cMesh.renderOrder = 14;
              this.combinedGroup.add(cMesh);
              this.addContourRing(this.combinedGroup, vAdd(mid, vScale(envZf.axis, -halfLen)), envZf.axis, rr, envEdgeCol, true);
              this.addContourRing(this.combinedGroup, vAdd(mid, vScale(envZf.axis, halfLen)), envZf.axis, rr, envEdgeCol, true);
            }
          } else {
            const effS = effVisScaleMap.get(targetGeomFeat.id) ?? visScale;
            const shiftMm = state.enabled && envKind === 'orientation' ? (meanNormalShifts.get(targetGeomFeat.id) ?? 0) : 0;
            const envPlaneOrigin =
              Math.abs(shiftMm) > 1e-9 ? vAdd(envZf.origin, vScale(envZf.axis, shiftMm * effS)) : envZf.origin;
            const halfV = Math.max(0.22, env.maxHalfWidthMm * effS);
            for (const sign of [-1, 1]) {
              const center = vAdd(envPlaneOrigin, vScale(envZf.axis, sign * halfV));
              this.addPlaneZonePlate(
                this.combinedGroup,
                targetGeomFeat,
                center,
                envZf.axis,
                env.radius,
                0.2,
                envFillCol,
                envEdgeCol,
                0.13,
                14,
                partOff,
                envZf.rotateDir,
              );
            }
          }
        } else {
          // True 3D Conical Frustum Envelope coupled to live moving DRF!
          const len = Math.max(1, env.axialMax - env.axialMin);
          const halfLen = 0.5 * len;
          const mid = vAdd(envZf.origin, partOff);
          const orient = buildOrientationMatrix(envZf.axis, mid);
          const maxR = Math.max(2.5, env.radius * 0.92);
          const rBase = Math.min(maxR, Math.max(0.32, env.baseHalfWidthMm * visScale));
          const rTop = Math.min(maxR, Math.max(0.32, env.topHalfWidthMm * visScale));

          const frustumGeo = new THREE.CylinderGeometry(rTop, rBase, len, 36, 1, true);
          const frustumMat = new THREE.MeshBasicMaterial({
            color: envFillCol,
            transparent: true,
            opacity: 0.17,
            side: THREE.DoubleSide,
            depthWrite: false,
          });
          const frustumMesh = new THREE.Mesh(frustumGeo, frustumMat);
          frustumMesh.applyMatrix4(orient);
          frustumMesh.renderOrder = 14;
          this.combinedGroup.add(frustumMesh);

          this.addContourRing(this.combinedGroup, vAdd(mid, vScale(envZf.axis, -halfLen)), envZf.axis, rBase, envEdgeCol, true);
          this.addContourRing(this.combinedGroup, vAdd(mid, vScale(envZf.axis, halfLen)), envZf.axis, rTop, envEdgeCol, true);
          this.addContourRing(this.combinedGroup, mid, envZf.axis, 0.5 * (rBase + rTop), envEdgeCol, true);
        }
      }
    }

    // =========================================================================
    // STAGE 2E: Render DIN EN ISO 5459 Associated Datum Planes & Axes (Per-Spec DRF!)
    // =========================================================================
    let displayAssoc: AssocDrfContext = assoc;
    let displaySeqKey: string | null = assoc.sequence && assoc.sequence.length > 0 ? assoc.sequence.join('|') : null;
    if (this.activeDrfSeqKey && this.activeDrfSeqKey !== '__global__' && assoc.bySequence?.[this.activeDrfSeqKey]) {
      displayAssoc = assoc.bySequence[this.activeDrfSeqKey];
      displaySeqKey = this.activeDrfSeqKey;
    } else if (this.activeDrfSeqKey === null && this.selectedId) {
      // Auto mode: if selected feature (or its axis/parent) has an active datum-referenced tolerance,
      // display THAT specification's independent ISO 5459 Datum Reference Frame!
      const selFeat = this.model.features.find((f) => f.id === this.selectedId);
      const relatedIds = new Set<string>([this.selectedId]);
      if (selFeat?.type === 'axis' && selFeat.parentId) relatedIds.add(selFeat.parentId);
      if (selFeat && (selFeat.type === 'cylinder' || selFeat.type === 'cone')) {
        const ax = this.model.features.find((f) => f.type === 'axis' && f.parentId === selFeat.id);
        if (ax) relatedIds.add(ax.id);
      }
      const selTol = this.tolerances.find(
        (t) => t.active && relatedIds.has(t.targetId) && t.datums.length > 0,
      );
      if (selTol) {
        const seqKey = selTol.datums.filter((d) => !!this.datums[d]).join('|');
        if (seqKey && assoc.bySequence?.[seqKey]) {
          displayAssoc = assoc.bySequence[seqKey];
          displaySeqKey = seqKey;
        }
      }
    }
    this.lastDisplayedAssocDrf = displayAssoc;
    this.lastDisplayedDrfSeqKey = displaySeqKey;
    this.lastAssocPlanes = displayAssoc.planes;
    this.lastAssocAxes = displayAssoc.axes;

    disposeGroup(this.assocDatumGroup);
    if (state.showAssocDatums) {
      const extPlateCol = new THREE.Color(0x10b981);
      const extGridCol = new THREE.Color(0x34d399);
      const gmPlateCol = new THREE.Color(0x06b6d4);
      const gmGridCol = new THREE.Color(0x22d3ee);
      const peakCol = new THREE.Color(0xfbbf24);

      for (const ap of displayAssoc.planes) {
        const datumFeat = this.model.features.find((f) => f.id === ap.featId);
        if (datumFeat && this.getPartMode(datumFeat.partName) === 'hidden') continue;
        const partOff = datumFeat ? this.getPartOffset(datumFeat.partName) : ([0, 0, 0] as Vec3);
        const isGm = ap.association === 'GM';
        const plateCol = isGm ? gmPlateCol : extPlateCol;
        const gridCol = isGm ? gmGridCol : extGridCol;

        // Align rectangular datum grid with the CAD face's nominal edges rotated cleanly onto ap.normal
        let pe1 = ap.e1;
        let pe2 = ap.e2;
        let shape: Plane2DShape;
        if (datumFeat && datumFeat.type === 'plane') {
          const n0 = vUnit(datumFeat.axis);
          const [e1_0, e2_0] = orthoBasis(n0);
          shape = computePlane2DShape(datumFeat, datumFeat.origin, e1_0, e2_0, ap.radius);
          pe1 = vUnit(rotateVectorBetween(e1_0, n0, ap.normal));
          pe2 = vUnit(rotateVectorBetween(e2_0, n0, ap.normal));
        } else {
          shape = computePlane2DShape(datumFeat, ap.origin, pe1, pe2, ap.radius);
        }

        const drawOrigin = vAdd(ap.origin, partOff);
        const w = Math.max(2, shape.uMax - shape.uMin);
        const h = Math.max(2, shape.vMax - shape.vMin);
        const pad = shape.isCircular
          ? ap.radius * 0.36
          : Math.max(1.5, Math.min(w, h) * 0.16);
        const u0 = shape.isCircular ? -ap.radius - pad : shape.uMin - pad;
        const u1 = shape.isCircular ? ap.radius + pad : shape.uMax + pad;
        const v0 = shape.isCircular ? -ap.radius - pad : shape.vMin - pad;
        const v1 = shape.isCircular ? ap.radius + pad : shape.vMax + pad;

        const c0 = vAdd(drawOrigin, vAdd(vScale(pe1, u0), vScale(pe2, v0)));
        const c1 = vAdd(drawOrigin, vAdd(vScale(pe1, u1), vScale(pe2, v0)));
        const c2 = vAdd(drawOrigin, vAdd(vScale(pe1, u1), vScale(pe2, v1)));
        const c3 = vAdd(drawOrigin, vAdd(vScale(pe1, u0), vScale(pe2, v1)));

        const quadGeo = new THREE.BufferGeometry();
        quadGeo.setAttribute(
          'position',
          new THREE.Float32BufferAttribute([...c0, ...c1, ...c2, ...c0, ...c2, ...c3], 3),
        );
        const quadMesh = new THREE.Mesh(
          quadGeo,
          new THREE.MeshBasicMaterial({
            color: plateCol,
            transparent: true,
            opacity: isGm ? 0.18 : 0.16,
            side: THREE.DoubleSide,
            depthWrite: false,
          }),
        );
        quadMesh.renderOrder = 15;
        this.assocDatumGroup.add(quadMesh);

        const gridPts: THREE.Vector3[] = [];
        const gridN = 6;
        for (let i = 0; i <= gridN; i++) {
          const frac = i / gridN;
          const u = u0 + frac * (u1 - u0);
          const v = v0 + frac * (v1 - v0);
          const a0 = vAdd(drawOrigin, vAdd(vScale(pe1, u), vScale(pe2, v0)));
          const a1 = vAdd(drawOrigin, vAdd(vScale(pe1, u), vScale(pe2, v1)));
          const b0 = vAdd(drawOrigin, vAdd(vScale(pe1, u0), vScale(pe2, v)));
          const b1 = vAdd(drawOrigin, vAdd(vScale(pe1, u1), vScale(pe2, v)));
          gridPts.push(
            new THREE.Vector3(...a0),
            new THREE.Vector3(...a1),
            new THREE.Vector3(...b0),
            new THREE.Vector3(...b1),
          );
        }
        const gridGeo = new THREE.BufferGeometry().setFromPoints(gridPts);
        const dashUnit = Math.max(0.8, Math.min(w, h) * 0.045);
        const gridMat = isGm
          ? new THREE.LineDashedMaterial({
              color: gridCol,
              transparent: true,
              opacity: 0.72,
              dashSize: dashUnit,
              gapSize: dashUnit * 0.65,
            })
          : new THREE.LineBasicMaterial({ color: gridCol, transparent: true, opacity: 0.55 });
        const gridLines = new THREE.LineSegments(gridGeo, gridMat);
        if (isGm) gridLines.computeLineDistances();
        gridLines.renderOrder = 16;
        this.assocDatumGroup.add(gridLines);

        // Gold Contact Peak Spheres (CE: 3/2/1 exterior peaks, GE: 1-3 active KKT peaks, GM: 0 contacts!)
        if (ap.contactPoints.length > 0) {
          const dotScale = clamp(state.contactPointScale ?? 1.0, 0.35, 2.5);
          const dotGeo = new THREE.SphereGeometry(
            Math.max(0.24, this.model.diag * 0.0062) * dotScale,
            14,
            14,
          );
          const dotMat = new THREE.MeshBasicMaterial({ color: peakCol, depthTest: false });
          for (const cp of ap.contactPoints) {
            const shiftedCp = vAdd(cp, partOff);
            const sph = new THREE.Mesh(dotGeo.clone(), dotMat);
            sph.position.set(shiftedCp[0], shiftedCp[1], shiftedCp[2]);
            sph.renderOrder = 25;
            this.assocDatumGroup.add(sph);
          }
          dotGeo.dispose();
        }
      }

      for (const aa of displayAssoc.axes) {
        const datumFeat = this.model.features.find((f) => f.id === aa.featId);
        if (datumFeat && this.getPartMode(datumFeat.partName) === 'hidden') continue;
        const partOff = datumFeat ? this.getPartOffset(datumFeat.partName) : ([0, 0, 0] as Vec3);
        const isGm = aa.association === 'GM';
        const axisCol = isGm ? gmPlateCol : extPlateCol;
        const ringCol = isGm ? gmGridCol : extGridCol;
        const orig = vAdd(aa.origin, partOff);
        const len = Math.max(1, aa.axialMax - aa.axialMin);
        const pad = len * 0.22;
        const p0 = vAdd(orig, vScale(aa.axis, aa.axialMin - pad));
        const p1 = vAdd(orig, vScale(aa.axis, aa.axialMax + pad));
        const axisLine = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(...p0),
            new THREE.Vector3(...p1),
          ]),
          new THREE.LineBasicMaterial({ color: axisCol, depthTest: false }),
        );
        axisLine.renderOrder = 22;
        this.assocDatumGroup.add(axisLine);

        this.addContourRing(
          this.assocDatumGroup,
          vAdd(orig, vScale(aa.axis, aa.axialMin)),
          aa.axis,
          aa.radiusMin ?? aa.radius,
          ringCol,
          isGm,
        );
        this.addContourRing(
          this.assocDatumGroup,
          vAdd(orig, vScale(aa.axis, aa.axialMax)),
          aa.axis,
          aa.radiusMax ?? aa.radius,
          ringCol,
          isGm,
        );
      }
    }

    // =========================================================================
    // STAGE 2F: DIN EN ISO 14405-1 Size Operators (LP / GG / GX / GN / GC / E)
    // =========================================================================
    disposeGroup(this.sizeGroup);
    this.lastSizeMeasurements = [];
    if (this.sizeTolerances.length > 0) {
      const refCol = new THREE.Color(0xa855f7);
      const maxCol = new THREE.Color(0xd946ef);
      const minCol = new THREE.Color(0xf59e0b);
      const goldCol = new THREE.Color(0xfbbf24);
      const dotR =
        Math.max(0.28, this.model.diag * 0.0068) * clamp(state.contactPointScale ?? 1.0, 0.45, 2.0);
      const sphereGeo = new THREE.SphereGeometry(dotR, 12, 12);
      const contactGeo = new THREE.SphereGeometry(dotR * 1.08, 14, 14);
      const upVec = new THREE.Vector3(0, 1, 0);

      for (const spec of this.sizeTolerances) {
        if (!spec.active) continue;
        const targetFeat = this.model.features.find((f) => f.id === spec.targetId);
        if (!targetFeat || this.getPartMode(targetFeat.partName) === 'hidden') continue;

        const meas = measureSizeTolerance(spec, this.model, deformedPosMap, effVisScaleMap, visScale);
        if (!meas) continue;
        this.lastSizeMeasurements.push(meas);

        if (state.enabled) {
          const u = meas.inTolerance ? Math.min(0.996, meas.utilizationRatio) : meas.utilizationRatio;
          if (u > maxUtil) maxUtil = u;
        }

        if (!state.showZones) continue;
        const partOff = this.getPartOffset(targetFeat.partName);

        const drawCaliper = (p1: Vec3, p2: Vec3, col: THREE.Color) => {
          const a = vAdd(p1, partOff);
          const b = vAdd(p2, partOff);
          const ln = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([
              new THREE.Vector3(...a),
              new THREE.Vector3(...b),
            ]),
            new THREE.LineBasicMaterial({
              color: col,
              transparent: true,
              opacity: 0.96,
              depthTest: false,
            }),
          );
          ln.renderOrder = 24;
          this.sizeGroup.add(ln);

          const dotMat = new THREE.MeshBasicMaterial({ color: col, depthTest: false });
          for (const pt of [a, b]) {
            const sMesh = new THREE.Mesh(sphereGeo.clone(), dotMat);
            sMesh.position.set(pt[0], pt[1], pt[2]);
            sMesh.renderOrder = 25;
            this.sizeGroup.add(sMesh);
          }
        };

        if (spec.operator === 'LP') {
          // Subtle dashed violet reference chords showing local two-point probing across the feature
          const dashUnit = Math.max(0.7, this.model.diag * 0.016);
          for (const smp of meas.samples) {
            const a = vAdd(smp.p1, partOff);
            const b = vAdd(smp.p2, partOff);
            const ln = new THREE.Line(
              new THREE.BufferGeometry().setFromPoints([
                new THREE.Vector3(...a),
                new THREE.Vector3(...b),
              ]),
              new THREE.LineDashedMaterial({
                color: refCol,
                dashSize: dashUnit,
                gapSize: dashUnit * 0.65,
                transparent: true,
                opacity: 0.44,
                depthTest: false,
              }),
            );
            ln.computeLineDistances();
            ln.renderOrder = 21;
            this.sizeGroup.add(ln);
          }

          // Bold LP_max caliper (magenta) and LP_min caliper (amber)
          drawCaliper(meas.maxSample.p1, meas.maxSample.p2, maxCol);
          if (state.enabled || Math.abs(meas.maxSizeMm - meas.minSizeMm) > 1e-6) {
            drawCaliper(meas.minSample.p1, meas.minSample.p2, minCol);
          }
          continue;
        }

        // Global Associated Operators (GG / GX / GN / GC) & Envelope Requirement (E / Taylor Principle)
        const geom = meas.associatedGeom;
        if (geom) {
          const shellHex =
            spec.operator === 'E'
              ? meas.envelopeOperator === 'GX'
                ? 0x10b981
                : 0xf97316
              : SIZE_OPERATOR_META[spec.operator].colorHex;
          const shellCol = new THREE.Color(shellHex);
          const isDashed = spec.operator === 'GG';
          const shellOpacity = spec.operator === 'E' ? 0.17 : 0.14;

          if (geom.kind === 'cylinder') {
            const drawOrig = vAdd(geom.origin, partOff);
            const axVec = new THREE.Vector3(geom.axis[0], geom.axis[1], geom.axis[2]).normalize();
            const q = new THREE.Quaternion().setFromUnitVectors(upVec, axVec);
            const cylMesh = new THREE.Mesh(
              new THREE.CylinderGeometry(geom.radius, geom.radius, geom.length, 48, 1, true),
              new THREE.MeshBasicMaterial({
                color: shellCol,
                transparent: true,
                opacity: shellOpacity,
                side: THREE.DoubleSide,
                depthWrite: false,
              }),
            );
            cylMesh.position.set(drawOrig[0], drawOrig[1], drawOrig[2]);
            cylMesh.quaternion.copy(q);
            cylMesh.renderOrder = 19;
            this.sizeGroup.add(cylMesh);

            const halfL = 0.5 * geom.length;
            this.addContourRing(
              this.sizeGroup,
              vAdd(drawOrig, vScale(geom.axis, -halfL)),
              geom.axis,
              geom.radius,
              shellCol,
              isDashed,
            );
            this.addContourRing(
              this.sizeGroup,
              vAdd(drawOrig, vScale(geom.axis, halfL)),
              geom.axis,
              geom.radius,
              shellCol,
              isDashed,
            );
            if (spec.operator === 'GG' || spec.operator === 'GC') {
              this.addContourRing(this.sizeGroup, drawOrig, geom.axis, geom.radius, shellCol, true);
            }
            // For Ⓔ (Hüllbedingung), show the ideal straight MMS gauge axis for contrast with the bent centerline!
            if (spec.operator === 'E') {
              const padAx = geom.length * 0.14;
              const p0 = vAdd(drawOrig, vScale(geom.axis, -(halfL + padAx)));
              const p1 = vAdd(drawOrig, vScale(geom.axis, halfL + padAx));
              const dashAx = Math.max(0.9, geom.length * 0.08);
              const axLine = new THREE.Line(
                new THREE.BufferGeometry().setFromPoints([
                  new THREE.Vector3(...p0),
                  new THREE.Vector3(...p1),
                ]),
                new THREE.LineDashedMaterial({
                  color: shellCol,
                  dashSize: dashAx,
                  gapSize: dashAx * 0.55,
                  transparent: true,
                  opacity: 0.82,
                  depthTest: false,
                }),
              );
              axLine.computeLineDistances();
              axLine.renderOrder = 22;
              this.sizeGroup.add(axLine);
            }
          } else if (geom.kind === 'sphere') {
            const drawCenter = vAdd(geom.center, partOff);
            const sphMesh = new THREE.Mesh(
              new THREE.SphereGeometry(geom.radius, 36, 24),
              new THREE.MeshBasicMaterial({
                color: shellCol,
                transparent: true,
                opacity: shellOpacity,
                side: THREE.DoubleSide,
                depthWrite: false,
              }),
            );
            sphMesh.position.set(drawCenter[0], drawCenter[1], drawCenter[2]);
            sphMesh.renderOrder = 19;
            this.sizeGroup.add(sphMesh);

            this.addContourRing(this.sizeGroup, drawCenter, [0, 0, 1], geom.radius, shellCol, isDashed);
            this.addContourRing(this.sizeGroup, drawCenter, [1, 0, 0], geom.radius, shellCol, isDashed);
            this.addContourRing(this.sizeGroup, drawCenter, [0, 1, 0], geom.radius, shellCol, isDashed);
          } else if (geom.kind === 'parallel_planes') {
            const partnerFeat = spec.secondaryTargetId
              ? this.model.features.find((f) => f.id === spec.secondaryTargetId)
              : undefined;
            const fallbackR = Math.max(targetFeat.radius ?? 10, partnerFeat?.radius ?? 10);
            this.addPlaneZonePlate(
              this.sizeGroup,
              targetFeat,
              geom.origin1,
              geom.normal,
              fallbackR,
              0.08,
              shellCol,
              shellCol,
              shellOpacity,
              19,
              partOff,
            );
            this.addPlaneZonePlate(
              this.sizeGroup,
              partnerFeat ?? targetFeat,
              geom.origin2,
              geom.normal,
              fallbackR,
              0.08,
              shellCol,
              shellCol,
              shellOpacity,
              19,
              partOff,
            );
          }

          // Gold contact points where the deformed surface kisses the associated GX / GN / GC / E ideal geometry!
          if (geom.contactPoints.length > 0) {
            const goldMat = new THREE.MeshBasicMaterial({ color: goldCol, depthTest: false });
            for (const cp of geom.contactPoints) {
              const p = vAdd(cp, partOff);
              const cMesh = new THREE.Mesh(contactGeo.clone(), goldMat);
              cMesh.position.set(p[0], p[1], p[2]);
              cMesh.renderOrder = 26;
              this.sizeGroup.add(cMesh);
            }
          }
        }

        // For Ⓔ (Hüllbedingung / Taylor Principle), ALSO render the governing LMS two-point caliper!
        if (spec.operator === 'E') {
          if (meas.isInternal) {
            drawCaliper(meas.maxSample.p1, meas.maxSample.p2, maxCol); // Internal LMS = LP_max <= d_max
          } else {
            drawCaliper(meas.minSample.p1, meas.minSample.p2, minCol); // External LMS = LP_min >= d_min
          }
        }
      }
      sphereGeo.dispose();
      contactGeo.dispose();
    }
    this.lastDeformMaxUtil = maxUtil;

    // 6. Assembly Mating Contacts & Explode-Lines + Tolerance Chain (⛓ Kontakte)
    disposeGroup(this.mateGroup);
    if (this.assemblyView.showMates && this.model.partNames.length > 1 && this.assemblyMates.length > 0) {
      const usedSet = new Set(this.assemblyChainReport?.usedMateIds ?? []);
      const markerGeo = new THREE.SphereGeometry(Math.max(0.5, this.model.diag * 0.011), 12, 12);

      for (const m of this.assemblyMates) {
        if (!m.active) continue;
        const fA = this.model.features.find((f) => f.id === m.featAId);
        const fB = this.model.features.find((f) => f.id === m.featBId);
        if (!fA || !fB) continue;
        if (this.getPartMode(fA.partName) === 'hidden' || this.getPartMode(fB.partName) === 'hidden') {
          continue;
        }
        const pA = this.shiftPt(fA.origin, fA.partName);
        const pB = this.shiftPt(fB.origin, fB.partName);
        const inChain = usedSet.has(m.id);
        const hex = m.type === 'planar' ? 0xf59e0b : m.type === 'coaxial' ? 0xa855f7 : 0x06b6d4;
        const col = new THREE.Color(hex);

        // Dashed mating link / explode guide line connecting the two mating features
        const linkGeo = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(...pA),
          new THREE.Vector3(...pB),
        ]);
        const linkLine = new THREE.Line(
          linkGeo,
          new THREE.LineDashedMaterial({
            color: col,
            dashSize: Math.max(1.2, this.model.diag * 0.025),
            gapSize: Math.max(0.7, this.model.diag * 0.014),
            transparent: true,
            opacity: inChain ? 0.96 : 0.62,
            depthTest: false,
          }),
        );
        linkLine.computeLineDistances();
        linkLine.renderOrder = 23;
        this.mateGroup.add(linkLine);

        // Contact indicator spheres & rings
        const dotMat = new THREE.MeshBasicMaterial({ color: col, depthTest: false });
        for (const pt of [pA, pB]) {
          const sph = new THREE.Mesh(markerGeo.clone(), dotMat);
          sph.position.set(pt[0], pt[1], pt[2]);
          sph.renderOrder = 24;
          this.mateGroup.add(sph);
        }

        if (m.type === 'coaxial') {
          const r = Math.min(fA.radius ?? 6, fB.radius ?? 6);
          if (r > 0.5) {
            this.addContourRing(this.mateGroup, pA, fA.axis, r, col, true);
            this.addContourRing(this.mateGroup, pB, fB.axis, r, col, true);
          }
        }
      }
      markerGeo.dispose();

      // Highlight the closing measurement arrow of the active multi-part tolerance chain
      if (this.assemblyChainReport?.valid) {
        const tgtFeat = this.model.features.find((f) => f.id === this.assemblyChainReport!.targetFeatureId);
        if (tgtFeat && this.getPartMode(tgtFeat.partName) !== 'hidden') {
          const orig = this.shiftPt(this.assemblyChainReport.probeOrigin, tgtFeat.partName);
          const dir = new THREE.Vector3(...this.assemblyChainReport.probeDir).normalize();
          const arrowLen = Math.max(3.5, this.model.diag * 0.13);
          const arrow = new THREE.ArrowHelper(
            dir,
            new THREE.Vector3(...orig),
            arrowLen,
            0xf59e0b,
            arrowLen * 0.28,
            arrowLen * 0.16,
          );
          this.mateGroup.add(arrow);
        }
      }
    }

    // 7. Functional SDT Probe Arrow
    disposeGroup(this.probeGroup);
    if (state.showProbe && this.sdtReport) {
      const targetFeat = this.model.features.find((f) => f.id === this.sdtReport!.targetId);
      if (!targetFeat || this.getPartMode(targetFeat.partName) !== 'hidden') {
        const shiftedOrig = targetFeat
          ? this.shiftPt(this.sdtReport.probeOrigin, targetFeat.partName)
          : this.sdtReport.probeOrigin;
        const dir = new THREE.Vector3(...this.sdtReport.probeDir).normalize();
        const orig = new THREE.Vector3(...shiftedOrig);
        const arrowLen = Math.max(3, this.model.diag * 0.11);
        const arrow = new THREE.ArrowHelper(dir, orig, arrowLen, 0x0ea5e9, arrowLen * 0.28, arrowLen * 0.16);
        this.probeGroup.add(arrow);
      }
    }
  }

  private addContourRing(
    parent: THREE.Group,
    center: Vec3,
    axis: Vec3,
    radius: number,
    color: THREE.Color,
    dashed: boolean,
  ): void {
    const [e1, e2] = orthoBasis(axis);
    const pts: THREE.Vector3[] = [];
    const segs = 48;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      const p = vAdd(center, vAdd(vScale(e1, radius * Math.cos(a)), vScale(e2, radius * Math.sin(a))));
      pts.push(new THREE.Vector3(p[0], p[1], p[2]));
    }
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = dashed
      ? new THREE.LineDashedMaterial({
          color,
          dashSize: Math.max(0.5, radius * 0.14),
          gapSize: Math.max(0.3, radius * 0.08),
          transparent: true,
          opacity: 0.9,
        })
      : new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 });
    const line = new THREE.Line(geo, mat);
    if (dashed) line.computeLineDistances();
    line.renderOrder = 16;
    parent.add(line);
  }

  private projectToScreen(pt: Vec3): { x: number; y: number; camD: number } | null {
    const cam = this.getActiveCamera();
    const v = new THREE.Vector3(pt[0], pt[1], pt[2]);
    const camD = v.distanceTo(cam.position);
    v.project(cam);
    if (!Number.isFinite(v.x) || !Number.isFinite(v.y)) return null;
    return {
      x: (v.x * 0.5 + 0.5) * this.width,
      y: (-v.y * 0.5 + 0.5) * this.height,
      camD,
    };
  }

  private drawSoftware3DScene(ctx: CanvasRenderingContext2D): void {
    const cam = this.getActiveCamera();
    const lightDir = new THREE.Vector3(0.45, -0.55, 0.72).normalize();
    const tris: Array<{
      x0: number; y0: number; x1: number; y1: number; x2: number; y2: number;
      depth: number; fill: string;
    }> = [];

    const tmpA = new THREE.Vector3();
    const tmpB = new THREE.Vector3();
    const tmpC = new THREE.Vector3();
    const e1 = new THREE.Vector3();
    const e2 = new THREE.Vector3();
    const nrm = new THREE.Vector3();

    for (const entry of this.faceEntries) {
      const mode = this.getPartMode(entry.feat.partName);
      if (mode === 'hidden') continue;
      const partOff = this.getPartOffset(entry.feat.partName);
      const pos = entry.geometry.getAttribute('position') as THREE.BufferAttribute;
      const idx = entry.geometry.getIndex();
      if (!pos || !idx) continue;
      const baseCol = entry.material.color;
      const br = Math.round(baseCol.r * 255);
      const bg = Math.round(baseCol.g * 255);
      const bb = Math.round(baseCol.b * 255);
      const globalTrans = Boolean(this.deformState?.transparentPart);
      const transAlpha = clamp(this.deformState?.partOpacity ?? 0.26, 0.08, 0.85);
      const alpha = mode === 'ghost' ? 0.24 : globalTrans ? transAlpha : 1;

      const arr = idx.array;
      for (let i = 0; i < arr.length; i += 3) {
        const i0 = arr[i];
        const i1 = arr[i + 1];
        const i2 = arr[i + 2];
        tmpA.fromBufferAttribute(pos, i0);
        tmpB.fromBufferAttribute(pos, i1);
        tmpC.fromBufferAttribute(pos, i2);
        e1.subVectors(tmpB, tmpA);
        e2.subVectors(tmpC, tmpA);
        nrm.crossVectors(e1, e2).normalize();

        const p0 = this.projectToScreen([tmpA.x + partOff[0], tmpA.y + partOff[1], tmpA.z + partOff[2]]);
        const p1 = this.projectToScreen([tmpB.x + partOff[0], tmpB.y + partOff[1], tmpB.z + partOff[2]]);
        const p2 = this.projectToScreen([tmpC.x + partOff[0], tmpC.y + partOff[1], tmpC.z + partOff[2]]);
        if (!p0 || !p1 || !p2) continue;

        const ndl = Math.abs(nrm.dot(lightDir));
        const shade = 0.42 + 0.58 * ndl;
        const r = Math.min(255, Math.round(br * shade));
        const g = Math.min(255, Math.round(bg * shade));
        const b = Math.min(255, Math.round(bb * shade));
        tris.push({
          x0: p0.x, y0: p0.y, x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y,
          depth: (p0.camD + p1.camD + p2.camD) / 3,
          fill: alpha < 1 ? `rgba(${r},${g},${b},${alpha})` : `rgb(${r},${g},${b})`,
        });
      }
    }

    tris.sort((a, b) => b.depth - a.depth);
    ctx.save();
    for (const t of tris) {
      ctx.fillStyle = t.fill;
      ctx.beginPath();
      ctx.moveTo(t.x0, t.y0);
      ctx.lineTo(t.x1, t.y1);
      ctx.lineTo(t.x2, t.y2);
      ctx.closePath();
      ctx.fill();
    }

    // Draw Three.js Line / LineSegments / Contact spheres from overlay groups
    const drawOverlayGroup = (group: THREE.Group, lineWidth: number) => {
      group.traverse((obj) => {
        if (obj instanceof THREE.LineSegments || obj instanceof THREE.Line) {
          const pos = obj.geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
          if (!pos) return;
          const mat = obj.material as THREE.LineBasicMaterial;
          ctx.strokeStyle = `#${mat.color.getHexString()}`;
          ctx.globalAlpha = mat.opacity ?? 0.9;
          ctx.lineWidth = lineWidth;
          ctx.setLineDash(obj.material instanceof THREE.LineDashedMaterial ? [6, 4] : []);
          const v = new THREE.Vector3();
          obj.updateMatrixWorld();
          if (obj instanceof THREE.LineSegments) {
            ctx.beginPath();
            for (let i = 0; i + 1 < pos.count; i += 2) {
              v.fromBufferAttribute(pos, i).applyMatrix4(obj.matrixWorld);
              const a = this.projectToScreen([v.x, v.y, v.z]);
              v.fromBufferAttribute(pos, i + 1).applyMatrix4(obj.matrixWorld);
              const b = this.projectToScreen([v.x, v.y, v.z]);
              if (a && b) {
                ctx.moveTo(a.x, a.y);
                ctx.lineTo(b.x, b.y);
              }
            }
            ctx.stroke();
          } else {
            ctx.beginPath();
            let started = false;
            for (let i = 0; i < pos.count; i++) {
              v.fromBufferAttribute(pos, i).applyMatrix4(obj.matrixWorld);
              const p = this.projectToScreen([v.x, v.y, v.z]);
              if (!p) continue;
              if (!started) { ctx.moveTo(p.x, p.y); started = true; }
              else ctx.lineTo(p.x, p.y);
            }
            ctx.stroke();
          }
        } else if (obj instanceof THREE.Mesh && obj.geometry instanceof THREE.SphereGeometry) {
          const mat = obj.material as THREE.MeshBasicMaterial;
          const p = this.projectToScreen([obj.position.x, obj.position.y, obj.position.z]);
          if (p) {
            ctx.setLineDash([]);
            ctx.globalAlpha = 1;
            ctx.fillStyle = `#${mat.color.getHexString()}`;
            ctx.beginPath();
            ctx.arc(p.x, p.y, 4.5, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      });
    };

    drawOverlayGroup(this.assocDatumGroup, 1.3);
    drawOverlayGroup(this.zoneGroup, 1.35);
    drawOverlayGroup(this.combinedGroup, 1.6);
    drawOverlayGroup(this.sizeGroup, 1.85);
    drawOverlayGroup(this.mateGroup, 1.7);
    drawOverlayGroup(this.centerlineGroup, 1.8);
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    ctx.restore();
    void cam;
  }

  private drawHudOverlay(software3D: boolean): void {
    const ctx = this.overlayCtx;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);

    if (software3D && this.model) {
      this.drawSoftware3DScene(ctx);
    }

    // 1. 3D XYZ Triad in bottom-left
    this.drawTriad(ctx);

    if (!this.model) return;
    const fg = this.isLightTheme ? '#0f172a' : '#f8fafc';
    const cardBg = this.isLightTheme ? 'rgba(255,255,255,0.92)' : 'rgba(15,23,42,0.88)';
    const borderCol = this.isLightTheme ? 'rgba(15,23,42,0.25)' : 'rgba(148,163,184,0.38)';

    // 2. DIN EN ISO 5459 Datum Flags (▲─[A]/[B]/[C])
    const placedBoxes: Array<{ x: number; y: number; w: number; h: number }> = [];
    const reserveY = (x: number, y: number, w: number, h: number): number => {
      let cy = y;
      for (let iter = 0; iter < 8; iter++) {
        const hit = placedBoxes.find(
          (b) => Math.abs(b.x - x) < (b.w + w) * 0.52 && Math.abs(b.y - cy) < (b.h + h) * 0.62,
        );
        if (!hit) break;
        cy += h + 6;
      }
      placedBoxes.push({ x, y: cy, w, h });
      return cy;
    };

    const center2D = this.projectToScreen(this.model.center) ?? { x: this.width * 0.5, y: this.height * 0.5, camD: 1 };
    const datumFeats: Array<{ lbl: DatumLabel; feat: CadFeature }> = [];
    for (const lbl of ['A', 'B', 'C'] as DatumLabel[]) {
      const fid = this.datums[lbl];
      if (!fid) continue;
      const feat = this.model.features.find((f) => f.id === fid);
      if (feat && this.getPartMode(feat.partName) !== 'hidden') datumFeats.push({ lbl, feat });
    }

    const pickPlaneRimPoint = (feat: CadFeature, datumIndex: number): Vec3 => {
      const [e1, e2] = orthoBasis(feat.axis);
      // Preferred outward radial direction in the plane, rotated per datum letter so multiple plane datums separate
      const prefAng = -0.65 + datumIndex * 1.4;
      const prefDir = vAdd(vScale(e1, Math.cos(prefAng)), vScale(e2, Math.sin(prefAng)));
      if (feat.mesh && feat.mesh.positions.length >= 9) {
        const pos = feat.mesh.positions;
        let bestPt: Vec3 | null = null;
        let bestScore = -Infinity;
        for (let i = 0; i < pos.length; i += 3) {
          const p: Vec3 = [pos[i], pos[i + 1], pos[i + 2]];
          const rel = vSub(p, feat.origin);
          const u = vDot(rel, e1);
          const v = vDot(rel, e2);
          const r = Math.hypot(u, v);
          if (r < 1e-4) continue;
          const align = vDot(rel, prefDir) / r; // [-1, +1]
          // Strongly favor actual material points near the outer rim along prefDir (away from center holes/axes!)
          const score = r * (0.65 + 0.55 * align);
          if (score > bestScore) {
            bestScore = score;
            bestPt = p;
          }
        }
        if (bestPt) return bestPt;
      }
      return vAdd(feat.origin, vScale(prefDir, (feat.radius ?? 10) * 0.82));
    };

    datumFeats.forEach(({ lbl, feat }, idx) => {
      let rawAnchor: Vec3;
      if (feat.type === 'plane') {
        rawAnchor = pickPlaneRimPoint(feat, idx);
      } else if (feat.type === 'axis' || feat.type === 'cylinder' || feat.type === 'cone') {
        // Place axis/cylinder datum cleanly on the centerline extension farthest from any planar datum
        const len = Math.max(1, feat.axialMax - feat.axialMin);
        const pad = len * 0.14;
        const pLo = vAdd(feat.origin, vScale(feat.axis, feat.axialMin - pad));
        const pHi = vAdd(feat.origin, vScale(feat.axis, feat.axialMax + pad));
        const planeDatum = datumFeats.find((d) => d.feat.type === 'plane')?.feat;
        if (planeDatum) {
          const dLo = Math.hypot(
            pLo[0] - planeDatum.origin[0],
            pLo[1] - planeDatum.origin[1],
            pLo[2] - planeDatum.origin[2],
          );
          const dHi = Math.hypot(
            pHi[0] - planeDatum.origin[0],
            pHi[1] - planeDatum.origin[1],
            pHi[2] - planeDatum.origin[2],
          );
          rawAnchor = dHi >= dLo ? pHi : pLo;
        } else {
          rawAnchor = pLo;
        }
      } else {
        rawAnchor = vAdd(feat.origin, [0, 0, -(feat.radius ?? 5)]);
      }

      const anchor3D = this.shiftPt(rawAnchor, feat.partName);
      const p2 = this.projectToScreen(anchor3D);
      if (!p2) return;

      // Fan leader outward from projected model center so plane & axis flags never collide
      const dxC = p2.x - center2D.x;
      const dyC = p2.y - center2D.y;
      const dC = Math.hypot(dxC, dyC);
      const dirX = dC > 10 ? dxC / dC : idx % 2 === 0 ? -1 : 1;
      const dirY = dC > 10 ? dyC / dC : feat.type === 'plane' ? 0.55 : -0.65;
      const leadDist = feat.type === 'plane' ? 54 : 62;
      const bx = clamp(p2.x + dirX * leadDist, 34, this.width - 34);
      const by = reserveY(bx, clamp(p2.y + dirY * leadDist, 28, this.height - 28), 32, 24);

      ctx.save();
      ctx.strokeStyle = '#10b981';
      ctx.fillStyle = '#10b981';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(p2.x, p2.y);
      ctx.lineTo(bx, by);
      ctx.stroke();

      // Solid DIN datum triangle oriented neatly at anchor
      const ang = Math.atan2(by - p2.y, bx - p2.x);
      const tx = Math.cos(ang);
      const ty = Math.sin(ang);
      const px = -ty;
      const py = tx;
      ctx.beginPath();
      ctx.moveTo(p2.x, p2.y);
      ctx.lineTo(p2.x + tx * 8 + px * 5, p2.y + ty * 8 + py * 5);
      ctx.lineTo(p2.x + tx * 8 - px * 5, p2.y + ty * 8 - py * 5);
      ctx.closePath();
      ctx.fill();

      // Framed Datum Box [A]
      ctx.fillStyle = cardBg;
      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 1.6;
      ctx.fillRect(bx - 12, by - 11, 24, 22);
      ctx.strokeRect(bx - 12, by - 11, 24, 22);
      ctx.fillStyle = fg;
      ctx.font = '700 12px Inter, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(lbl, bx, by + 0.5);
      ctx.restore();
    });

    // 3. DIN EN ISO 1101 Feature Control Frame Callouts
    if (this.deformState?.showFcfLabels) {
      for (const tol of this.tolerances) {
        if (!tol.active) continue;
        const feat = this.model.features.find((f) => f.id === tol.targetId);
        if (!feat || this.getPartMode(feat.partName) === 'hidden') continue;
        const meta = TOL_META[tol.type];
        const fcfColor = hexNumToCss(this.getPartZoneHex(feat.partName, meta.color));
        const dia =
          feat.type === 'sphere' && tol.type === 'position'
            ? 'S⌀'
            : usesDiameterZone(tol.type, feat.type)
              ? '⌀'
              : '';
        const valStr = `${dia}${formatDinDecimal(tol.valueMm, 3)}`;

        let anchor3D: Vec3 = feat.origin;
        if (feat.type === 'plane') {
          const [e1] = orthoBasis(feat.axis);
          anchor3D = vAdd(feat.origin, vScale(e1, (feat.radius ?? 10) * 0.72));
        } else if (feat.type === 'cylinder' || feat.type === 'axis') {
          anchor3D = vAdd(feat.origin, vScale(feat.axis, feat.axialMax * 0.55));
        } else if (feat.type === 'cone') {
          const [e1] = orthoBasis(feat.axis);
          anchor3D = vAdd(feat.origin, vScale(e1, (feat.radius ?? 6) * 0.85));
        } else if (feat.type === 'sphere') {
          anchor3D = vAdd(feat.origin, [0, 0, (feat.radius ?? 4) * 0.7]);
        }
        anchor3D = this.shiftPt(anchor3D, feat.partName);
        const p2 = this.projectToScreen(anchor3D);
        if (!p2) continue;

        const wSym = 24;
        const wVal = 52;
        const datumCells = tol.datums.map((d) => {
          const text = formatDatumRef(d, this.datumAssociations);
          const isGm = this.datumAssociations[d] === 'GM';
          const w = text.length > 1 ? 48 : 20;
          return { text, isGm, w };
        });
        const wDat = datumCells.reduce((acc, c) => acc + c.w, 0);
        const totalW = wSym + wVal + wDat;
        const hBox = 22;

        const side = p2.x >= this.width * 0.45 ? 1 : -1;
        const rawX = p2.x + side * (56 + totalW * 0.5);
        const cx = clamp(rawX, totalW * 0.5 + 12, this.width - totalW * 0.5 - 12);
        const cy = reserveY(cx, clamp(p2.y - 24, 26, this.height - 44), totalW + 8, hBox + 6);
        const x0 = cx - totalW * 0.5;
        const y0 = cy - hBox * 0.5;

        ctx.save();
        // Leader line
        ctx.strokeStyle = fcfColor;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(p2.x, p2.y);
        ctx.lineTo(side > 0 ? x0 : x0 + totalW, cy);
        ctx.stroke();

        ctx.fillStyle = fcfColor;
        ctx.beginPath();
        ctx.arc(p2.x, p2.y, 3, 0, Math.PI * 2);
        ctx.fill();

        // Outer FCF rectangle
        ctx.fillStyle = cardBg;
        ctx.strokeStyle = borderCol;
        ctx.lineWidth = 1.25;
        ctx.fillRect(x0, y0, totalW, hBox);
        ctx.strokeRect(x0, y0, totalW, hBox);

        // Left colored accent bar
        ctx.fillStyle = fcfColor;
        ctx.fillRect(x0, y0, 3, hBox);

        // Symbol cell
        drawCanvasTolSymbol(ctx, tol.type, x0 + wSym * 0.5 + 1, cy, 13, fcfColor);

        // Dividers & Value cell
        ctx.strokeStyle = borderCol;
        ctx.beginPath();
        ctx.moveTo(x0 + wSym, y0);
        ctx.lineTo(x0 + wSym, y0 + hBox);
        ctx.stroke();

        ctx.fillStyle = fg;
        ctx.font = '600 11px "JetBrains Mono", ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(valStr, x0 + wSym + wVal * 0.5, cy + 0.5);

        // Datum cells (DIN EN ISO 5459:2024 — e.g. A, A[GE], A[GM])
        let curX = x0 + wSym + wVal;
        for (const cell of datumCells) {
          ctx.strokeStyle = borderCol;
          ctx.beginPath();
          ctx.moveTo(curX, y0);
          ctx.lineTo(curX, y0 + hBox);
          ctx.stroke();
          ctx.fillStyle = cell.isGm
            ? this.isLightTheme
              ? '#0891b2'
              : '#22d3ee'
            : fg;
          ctx.font =
            cell.text.length > 1
              ? '700 10px "JetBrains Mono", ui-monospace, monospace'
              : '700 11px Inter, system-ui, sans-serif';
          ctx.fillText(cell.text, curX + cell.w * 0.5, cy + 0.5);
          curX += cell.w;
        }
        ctx.restore();
      }

      // 4. DIN EN ISO 14405-1 Linear Size Callouts (LP / GG / GX / GN / GC / Ⓔ)
      for (const spec of this.sizeTolerances) {
        if (!spec.active) continue;
        const feat = this.model.features.find((f) => f.id === spec.targetId);
        if (!feat || this.getPartMode(feat.partName) === 'hidden') continue;
        const meas = this.lastSizeMeasurements.find((m) => m.specId === spec.id) ?? null;
        const sizeAccent = SIZE_OPERATOR_META[spec.operator].color;

        let anchor3D: Vec3 = feat.origin;
        if (meas) {
          if (spec.operator !== 'LP' && meas.associatedGeom?.contactPoints?.length) {
            anchor3D = meas.associatedGeom.contactPoints[0];
          } else if (spec.operator !== 'LP' && meas.associatedGeom?.kind === 'parallel_planes') {
            anchor3D = meas.associatedGeom.origin1;
          } else if (spec.kind === 'cylinder_diameter' || spec.kind === 'sphere_diameter') {
            anchor3D = meas.maxSample.p1;
          } else {
            anchor3D = [
              0.5 * (meas.maxSample.p1[0] + meas.maxSample.p2[0]),
              0.5 * (meas.maxSample.p1[1] + meas.maxSample.p2[1]),
              0.5 * (meas.maxSample.p1[2] + meas.maxSample.p2[2]),
            ];
          }
        }
        anchor3D = this.shiftPt(anchor3D, feat.partName);
        const p2 = this.projectToScreen(anchor3D);
        if (!p2) continue;

        const mainText = formatSizeSpecLabel(spec);
        const hasLive = !!meas && !!this.deformState?.enabled;
        const subText = hasLive && meas ? formatSizeLiveSummary(meas, true) : '';

        ctx.save();
        ctx.font = '600 11px "JetBrains Mono", ui-monospace, monospace';
        const wMain = ctx.measureText(mainText).width;
        ctx.font = '600 10px "JetBrains Mono", ui-monospace, monospace';
        const wSub = subText ? ctx.measureText(subText).width : 0;
        const totalW = Math.max(122, Math.ceil(Math.max(wMain, wSub)) + 20);
        const hBox = hasLive ? 34 : 22;

        const side = p2.x >= this.width * 0.45 ? 1 : -1;
        const rawX = p2.x + side * (58 + totalW * 0.5);
        const cx = clamp(rawX, totalW * 0.5 + 12, this.width - totalW * 0.5 - 12);
        const cy = reserveY(cx, clamp(p2.y - 22, 30, this.height - 44), totalW + 8, hBox + 6);
        const x0 = cx - totalW * 0.5;
        const y0 = cy - hBox * 0.5;

        // Leader line & anchor dot
        ctx.strokeStyle = sizeAccent;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(p2.x, p2.y);
        ctx.lineTo(side > 0 ? x0 : x0 + totalW, cy);
        ctx.stroke();

        ctx.fillStyle = sizeAccent;
        ctx.beginPath();
        ctx.arc(p2.x, p2.y, 3.2, 0, Math.PI * 2);
        ctx.fill();

        // Card container + left accent bar
        ctx.fillStyle = cardBg;
        ctx.strokeStyle = borderCol;
        ctx.lineWidth = 1.25;
        ctx.fillRect(x0, y0, totalW, hBox);
        ctx.strokeRect(x0, y0, totalW, hBox);

        ctx.fillStyle = sizeAccent;
        ctx.fillRect(x0, y0, 3.5, hBox);

        // Main ISO 14405-1 specification text
        ctx.fillStyle = fg;
        ctx.font = '600 11px "JetBrains Mono", ui-monospace, monospace';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(mainText, x0 + 9, hasLive ? y0 + 11 : cy + 0.5);

        // Live measured operator readout line
        if (hasLive && meas) {
          ctx.fillStyle = meas.inTolerance
            ? this.isLightTheme
              ? '#059669'
              : '#34d399'
            : '#ef4444';
          ctx.font = '600 10px "JetBrains Mono", ui-monospace, monospace';
          ctx.fillText(subText, x0 + 9, y0 + 24.5);
        }
        ctx.restore();
      }
    }
  }

  private drawTriad(ctx: CanvasRenderingContext2D): void {
    const cx = 44;
    const cy = this.height - 44;
    const len = 26;
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const cyw = Math.cos(this.yaw);
    const syw = Math.sin(this.yaw);

    // Camera basis rows
    const rx = -syw, ry = cyw, rz = 0;
    const ux = -sp * cyw, uy = -sp * syw, uz = cp;

    const axes: Array<{ v: Vec3; col: string; lbl: string }> = [
      { v: [1, 0, 0], col: '#ef4444', lbl: 'X' },
      { v: [0, 1, 0], col: '#10b981', lbl: 'Y' },
      { v: [0, 0, 1], col: '#3b82f6', lbl: 'Z' },
    ];

    ctx.save();
    for (const ax of axes) {
      const sx = ax.v[0] * rx + ax.v[1] * ry + ax.v[2] * rz;
      const sy = ax.v[0] * ux + ax.v[1] * uy + ax.v[2] * uz;
      const ex = cx + sx * len;
      const ey = cy - sy * len;
      ctx.strokeStyle = ax.col;
      ctx.fillStyle = ax.col;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      ctx.font = '700 10px Inter, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(ax.lbl, cx + sx * (len + 9), cy - sy * (len + 9));
    }
    ctx.restore();
  }

  private endPointerInteraction(pointerId?: number): void {
    const pid = pointerId ?? this.activePointerId;
    if (pid !== null) {
      try {
        if (this.inputEl.hasPointerCapture(pid)) {
          this.inputEl.releasePointerCapture(pid);
        }
      } catch {
        // Ignore if capture was already released by the browser
      }
    }
    this.activePointerId = null;
    this.pointerMode = 'none';
    this.pointerBtn = -1;
    this.pointerMoved = false;
  }

  private bindEvents(): void {
    const dom = this.inputEl;
    const DRAG_THRESHOLD_PX = 6;

    const addListener = <K extends keyof WindowEventMap>(
      target: EventTarget,
      type: K | string,
      listener: EventListenerOrEventListenerObject,
      options?: boolean | AddEventListenerOptions,
    ) => {
      target.addEventListener(type, listener, options);
      this.cleanupFns.push(() => target.removeEventListener(type, listener, options));
    };

    // Always block the native browser context menu inside the viewport container
    addListener(this.container, 'contextmenu', (e) => {
      e.preventDefault();
    });

    // Also suppress the native context menu on window while/immediately after an RMB drag
    // (on Windows Chrome/Edge, releasing RMB after panning outside the canvas fires contextmenu
    // on whichever sidebar/toolbar element is under the cursor)
    addListener(
      window,
      'contextmenu',
      (e) => {
        if (this.pointerBtn === 2 || performance.now() < this.suppressContextMenuUntil) {
          e.preventDefault();
          e.stopPropagation();
        }
      },
      true,
    );

    // Prevent browser middle-click auto-scroll and unwanted native RMB drag selection
    addListener(dom, 'mousedown', (ev) => {
      const e = ev as MouseEvent;
      if (e.button === 1 || e.button === 2) {
        e.preventDefault();
      }
    });

    addListener(dom, 'pointerdown', (ev) => {
      const e = ev as PointerEvent;
      if (e.button !== 0 && e.button !== 1 && e.button !== 2) return;
      if (this.activePointerId !== null && this.activePointerId !== e.pointerId) {
        this.endPointerInteraction();
      }

      this.activePointerId = e.pointerId;
      this.pointerBtn = e.button;
      this.pointerMode = e.button === 0 ? 'orbit' : 'pan';
      this.pointerStartX = e.clientX;
      this.pointerStartY = e.clientY;
      this.pointerLastX = e.clientX;
      this.pointerLastY = e.clientY;
      this.pointerMoved = false;

      if (e.button === 2) {
        this.suppressContextMenuUntil = performance.now() + 1000;
      }

      try {
        dom.setPointerCapture(e.pointerId);
      } catch {
        // Window-level listeners still track the drag cleanly
      }
    });

    // Hover picking while no mouse button is actively dragging
    addListener(dom, 'pointermove', (ev) => {
      if (this.activePointerId !== null) return;
      const e = ev as PointerEvent;
      const hits = this.pickAtClient(e.clientX, e.clientY);
      const topId = hits[0]?.id ?? null;
      if (topId !== this.hoveredId) {
        this.hoveredId = topId;
        this.updateFaceColors();
        this.updateCenterlineColors();
        this.callbacks.onHover(topId);
      }
    });

    addListener(dom, 'pointerleave', () => {
      if (this.activePointerId !== null) return;
      if (this.hoveredId !== null) {
        this.hoveredId = null;
        this.updateFaceColors();
        this.updateCenterlineColors();
        this.callbacks.onHover(null);
      }
    });

    // Window-level active drag tracking (survives lostpointercapture and dragging across panels)
    addListener(window, 'pointermove', (ev) => {
      const e = ev as PointerEvent;
      if (this.activePointerId === null || e.pointerId !== this.activePointerId) return;

      // Guard against stuck drags when OS/browser swallows pointerup (e.g. outside window)
      if (e.pointerType === 'mouse' && e.buttons === 0) {
        this.endPointerInteraction(e.pointerId);
        return;
      }

      // Handle multi-button chords cleanly (e.g. pressing RMB while orbiting with LMB)
      if (e.pointerType === 'mouse') {
        const expectedMask = this.pointerBtn === 0 ? 1 : this.pointerBtn === 1 ? 4 : 2;
        if ((e.buttons & expectedMask) === 0) {
          if (e.buttons & 2) {
            this.pointerBtn = 2;
            this.pointerMode = 'pan';
            this.pointerMoved = true;
            this.pointerLastX = e.clientX;
            this.pointerLastY = e.clientY;
            this.suppressContextMenuUntil = performance.now() + 500;
            return;
          }
          if (e.buttons & 4) {
            this.pointerBtn = 1;
            this.pointerMode = 'pan';
            this.pointerMoved = true;
            this.pointerLastX = e.clientX;
            this.pointerLastY = e.clientY;
            return;
          }
          if (e.buttons & 1) {
            this.pointerBtn = 0;
            this.pointerMode = 'orbit';
            this.pointerMoved = true;
            this.pointerLastX = e.clientX;
            this.pointerLastY = e.clientY;
            return;
          }
          this.endPointerInteraction(e.pointerId);
          return;
        }
      }

      if (this.pointerBtn === 2) {
        this.suppressContextMenuUntil = performance.now() + 500;
      }

      // Deadzone: avoid nudging the 3D camera during quick clicks / right-clicks
      if (!this.pointerMoved) {
        if (Math.hypot(e.clientX - this.pointerStartX, e.clientY - this.pointerStartY) < DRAG_THRESHOLD_PX) {
          return;
        }
        this.pointerMoved = true;
        this.pointerLastX = e.clientX;
        this.pointerLastY = e.clientY;
        return;
      }

      const dx = e.clientX - this.pointerLastX;
      const dy = e.clientY - this.pointerLastY;
      this.pointerLastX = e.clientX;
      this.pointerLastY = e.clientY;
      if (dx === 0 && dy === 0) return;

      if (this.pointerMode === 'orbit') {
        // Natural inverted vertical orbit (drag down tilts to see top; drag right spins right)
        this.yaw -= dx * 0.0082;
        this.pitch = clamp(this.pitch + dy * 0.0082, -Math.PI / 2, Math.PI / 2);
        this.updateCamera();
      } else if (this.pointerMode === 'pan') {
        // Pixel-exact pan in active camera plane (both Ortho and Perspective)
        const h = Math.max(1, this.height);
        const panScale = this.isOrtho
          ? (2 * this.orthoHalfH) / h
          : (2 * this.distance * Math.tan((this.perspCam.fov * Math.PI) / 360)) / h;
        const cam = this.getActiveCamera();
        cam.updateMatrixWorld();
        const camRight = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0);
        const camUp = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 1);
        this.target.addScaledVector(camRight, -dx * panScale);
        this.target.addScaledVector(camUp, dy * panScale);
        this.updateCamera();
      }
    });

    addListener(window, 'pointerup', (ev) => {
      const e = ev as PointerEvent;
      if (this.activePointerId === null || e.pointerId !== this.activePointerId) return;

      const wasMoved = this.pointerMoved;
      const btn = this.pointerBtn;
      if (btn === 2) {
        this.suppressContextMenuUntil = performance.now() + 450;
      }
      this.endPointerInteraction(e.pointerId);

      if (!wasMoved) {
        const rect = this.container.getBoundingClientRect();
        const inside =
          e.clientX >= rect.left
          && e.clientX <= rect.right
          && e.clientY >= rect.top
          && e.clientY <= rect.bottom;
        if (!inside) return;

        const hits = this.pickAtClient(e.clientX, e.clientY);
        if (btn === 2 || (btn === 0 && e.ctrlKey)) {
          let activeId: string | null = hits[0]?.id ?? null;
          if (e.shiftKey && hits.length > 1) {
            const curIdx = hits.findIndex((h) => h.id === this.selectedId);
            const nextIdx = curIdx >= 0 ? (curIdx + 1) % hits.length : 1;
            activeId = hits[nextIdx].id;
          }
          this.callbacks.onContextMenu({
            clientX: e.clientX,
            clientY: e.clientY,
            hits,
            activeId,
            shiftKey: e.shiftKey,
          });
        } else if (btn === 0) {
          if (hits.length === 0) {
            this.callbacks.onSelect(null, [], false);
          } else if (e.shiftKey && hits.length > 1) {
            const curIdx = hits.findIndex((h) => h.id === this.selectedId);
            const nextIdx = curIdx >= 0 ? (curIdx + 1) % hits.length : 1;
            this.callbacks.onSelect(hits[nextIdx].id, hits, true);
          } else {
            this.callbacks.onSelect(hits[0].id, hits, false);
          }
        }
      }
    });

    addListener(window, 'pointercancel', (ev) => {
      const e = ev as PointerEvent;
      if (this.activePointerId !== null && e.pointerId === this.activePointerId) {
        this.endPointerInteraction(e.pointerId);
      }
    });

    addListener(dom, 'lostpointercapture', (ev) => {
      const e = ev as PointerEvent;
      if (this.activePointerId !== null && e.pointerId === this.activePointerId && e.buttons === 0) {
        this.endPointerInteraction(e.pointerId);
      }
    });

    addListener(window, 'blur', () => {
      if (this.activePointerId !== null) {
        this.endPointerInteraction();
      }
    });

    addListener(
      dom,
      'wheel',
      (ev) => {
        const e = ev as WheelEvent;
        e.preventDefault();
        const factor = e.deltaY > 0 ? 1.11 : 0.9;
        const minH = this.model ? Math.max(1.5, this.model.diag * 0.06) : 2;
        const maxH = this.model ? this.model.diag * 6 : 600;
        this.orthoHalfH = clamp(this.orthoHalfH * factor, minH, maxH);
        this.distance = clamp(this.distance * factor, minH * 2.5, maxH * 4);
        this.updateCamera();
      },
      { passive: false },
    );
  }

  private handleResize(): void {
    const rect = this.container.getBoundingClientRect();
    this.width = Math.max(100, Math.floor(rect.width));
    this.height = Math.max(100, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    if (this.renderer) {
      this.renderer.setPixelRatio(dpr);
      this.renderer.setSize(this.width, this.height, false);
    }
    this.overlayCanvas.width = Math.floor(this.width * dpr);
    this.overlayCanvas.height = Math.floor(this.height * dpr);
    this.updateCamera();
    if (this.model && !this.destroyed) {
      if (this.renderer) {
        this.renderer.render(this.scene, this.getActiveCamera());
        this.drawHudOverlay(false);
      } else {
        this.drawHudOverlay(true);
      }
    }
  }

  private startLoop(): void {
    const tick = () => {
      if (this.destroyed) return;
      this.rafId = requestAnimationFrame(tick);
      if (this.needsOverlayRebuild) {
        this.rebuildDeformationAndOverlays();
      }
      if (this.renderer) {
        this.renderer.render(this.scene, this.getActiveCamera());
        this.drawHudOverlay(false);
      } else {
        this.drawHudOverlay(true);
      }
    };
    tick();
  }

  public dispose(): void {
    this.destroyed = true;
    cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    this.endPointerInteraction();
    for (const fn of this.cleanupFns) fn();
    this.cleanupFns = [];
    disposeGroup(this.modelGroup);
    disposeGroup(this.centerlineGroup);
    disposeGroup(this.zoneGroup);
    disposeGroup(this.combinedGroup);
    disposeGroup(this.assocDatumGroup);
    disposeGroup(this.sizeGroup);
    disposeGroup(this.mateGroup);
    disposeGroup(this.probeGroup);
    if (this.renderer) {
      this.renderer.dispose();
    }
  }
}

function distPointToSegment2D(
  px: number,
  py: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
): number {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const l2 = dx * dx + dy * dy;
  if (l2 < 1e-6) return Math.hypot(px - x1, py - y1);
  const t = clamp(((px - x1) * dx + (py - y1) * dy) / l2, 0, 1);
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}
