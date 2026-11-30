import * as THREE from 'three';
import type { CadFeature, CadModel, Vec3 } from '../cad/types';
import { clamp, orthoBasis, vAdd, vDot, vScale, vSub } from '../cad/vec3';
import { computeCombinedEnvelope } from '../gdt/combinedEnvelope';
import {
  drawCanvasTolSymbol,
  formatDinDecimal,
  TOL_META,
  usesDiameterZone,
} from '../gdt/dinSymbols';
import {
  computeAllAssociatedDatums,
  deformFaceMesh,
  evaluateDeformedAxisPoint,
  getFeatureLimits,
} from '../gdt/kinematics';
import type {
  AssociatedAxisDatum,
  AssociatedPlaneDatum,
  CombinedEnvelope,
  DatumLabel,
  DatumMap,
  DeformState,
  SdtReport,
  ToleranceSpec,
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
  basePositions: Float32Array;
  isDeformed: boolean;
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

const PART_BASE_COLORS_DARK = [0x9aa9bc, 0xb8c2ce, 0x8ea4b5, 0xa8b5a8];
const PART_BASE_COLORS_LIGHT = [0x8b9eb2, 0xa6b3c2, 0x7f97ab, 0x95a898];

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
  private tolerances: ToleranceSpec[] = [];
  private deformState: DeformState | null = null;
  private selectedId: string | null = null;
  private hoveredId: string | null = null;
  private dropTargetId: string | null = null;
  private activeEnvelopeTargetId: string | null = null;
  private sdtReport: SdtReport | null = null;
  private isLightTheme = false;

  // Cached computed overlays for HUD & status readout
  private lastEnvelope: CombinedEnvelope | null = null;
  private lastAssocPlanes: AssociatedPlaneDatum[] = [];
  private lastAssocAxes: AssociatedAxisDatum[] = [];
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

  public setModel(model: CadModel): void {
    this.model = model;
    this.faceEntries = [];
    disposeGroup(this.modelGroup);

    const partPalette = this.isLightTheme ? PART_BASE_COLORS_LIGHT : PART_BASE_COLORS_DARK;
    for (const feat of model.features) {
      if (feat.derived || !feat.mesh) continue;
      const geo = new THREE.BufferGeometry();
      const basePositions = new Float32Array(feat.mesh.positions);
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(basePositions), 3));
      geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(feat.mesh.normals), 3));
      geo.setIndex(new THREE.BufferAttribute(new Uint32Array(feat.mesh.indices), 1));

      const partIdx = Math.max(0, model.partNames.indexOf(feat.partName));
      const baseColor = feat.selectable
        ? partPalette[partIdx % partPalette.length]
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

      // Crisp CAD boundary / sharp feature edge lines
      const edgeGeo = new THREE.EdgesGeometry(geo, 22);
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
        basePositions,
        isDeformed: false,
      });
    }

    this.fitToModel(model, true);
    this.needsOverlayRebuild = true;
    this.updateFaceColors();
  }

  public syncState(params: {
    datums: DatumMap;
    tolerances: ToleranceSpec[];
    deformState: DeformState;
    selectedId: string | null;
    dropTargetId?: string | null;
    activeEnvelopeTargetId?: string | null;
    sdtReport?: SdtReport | null;
    rebuildGeometry?: boolean;
  }): void {
    this.datums = params.datums;
    this.tolerances = params.tolerances;
    this.deformState = params.deformState;
    this.selectedId = params.selectedId;
    if (params.dropTargetId !== undefined) this.dropTargetId = params.dropTargetId;
    if (params.activeEnvelopeTargetId !== undefined) {
      this.activeEnvelopeTargetId = params.activeEnvelopeTargetId;
    }
    if (params.sdtReport !== undefined) this.sdtReport = params.sdtReport;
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
  } {
    return {
      maxUtilPct: Math.round(this.lastDeformMaxUtil * 100),
      assocPlanes: this.lastAssocPlanes,
      assocAxes: this.lastAssocAxes,
      envelope: this.lastEnvelope,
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

    const meshes = this.faceEntries.map((e) => e.mesh);
    const hitsRaw = this.raycaster.intersectObjects(meshes, false);

    const byId = new Map<string, HitCandidate>();
    for (const h of hitsRaw) {
      const fid = h.object.userData.featureId as string | undefined;
      if (!fid || byId.has(fid)) continue;
      const feat = this.model.features.find((f) => f.id === fid);
      if (!feat || !feat.selectable) continue;
      byId.set(fid, {
        id: feat.id,
        name: feat.name,
        type: feat.type,
        distance: h.distance,
        derived: false,
      });
    }

    // Also test derived centerlines (A001, A002, ...) in screen space!
    if (!this.deformState || this.deformState.showCenterlines) {
      const visScale = this.deformState ? this.deformState.ampScale : 1;
      for (const feat of this.model.features) {
        if (!feat.derived || feat.type !== 'axis') continue;
        const len = Math.max(1, feat.axialMax - feat.axialMin);
        const pad = len * 0.16;
        const s0 = feat.axialMin - pad;
        const s1 = feat.axialMax + pad;
        let bestDistPx = Infinity;
        let bestCamDist = Infinity;
        let prev2D: { x: number; y: number; camD: number } | null = null;

        for (let k = 0; k <= 12; k++) {
          const s = s0 + (k / 12) * (s1 - s0);
          const pt =
            this.deformState && this.deformState.enabled
              ? evaluateDeformedAxisPoint(feat, clamp(s, feat.axialMin, feat.axialMax), this.model, this.tolerances, this.deformState, visScale).point
              : vAdd(feat.origin, vScale(feat.axis, s));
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
          byId.set(feat.id, {
            id: feat.id,
            name: feat.name,
            type: 'axis',
            // Slightly bias centerline ahead when cursor sits directly on it
            distance: bestCamDist,
            derived: true,
          });
        }
      }
    }

    const sorted = [...byId.values()].sort((a, b) => a.distance - b.distance);
    return sorted;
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
    const partPalette = this.isLightTheme ? PART_BASE_COLORS_LIGHT : PART_BASE_COLORS_DARK;
    const edgeColor = this.isLightTheme ? 0x334155 : 0x0f172a;
    const edgeOpacity = this.isLightTheme ? 0.55 : 0.72;

    for (const entry of this.faceEntries) {
      const id = entry.feat.id;
      const partIdx = Math.max(0, this.model.partNames.indexOf(entry.feat.partName));
      let col = entry.feat.selectable ? partPalette[partIdx % partPalette.length] : 0x64748b;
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

      if (entry.edges) {
        const em = entry.edges.material as THREE.LineBasicMaterial;
        em.color.setHex(id === this.selectedId ? 0x7c2d12 : edgeColor);
        em.opacity = id === this.selectedId ? 0.95 : edgeOpacity;
      }
    }
  }

  private updateCenterlineColors(): void {
    this.centerlineGroup.traverse((obj) => {
      const fid = obj.userData?.featureId as string | undefined;
      if (!fid) return;
      const isDrop = fid === this.dropTargetId;
      const isSel = fid === this.selectedId;
      const isHov = fid === this.hoveredId;
      const hex = isDrop ? 0x06b6d4 : isSel ? 0xf97316 : isHov ? 0x38bdf8 : 0xef4444;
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
  ): void {
    const [e1, e2] = orthoBasis(normal);
    const shape = computePlane2DShape(feat, origin, e1, e2, fallbackR);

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
      disk.position.set(origin[0], origin[1], origin[2]);
      disk.quaternion.copy(q);
      disk.renderOrder = renderOrderBase;
      parent.add(disk);
      this.addContourRing(parent, origin, normal, r, edgeCol, true);
      return;
    }

    const w = Math.max(1, shape.uMax - shape.uMin);
    const h = Math.max(1, shape.vMax - shape.vMin);
    const pad = Math.max(0.8, Math.min(w, h) * padRatio);
    const u0 = shape.uMin - pad;
    const u1 = shape.uMax + pad;
    const v0 = shape.vMin - pad;
    const v1 = shape.vMax + pad;

    const c0 = vAdd(origin, vAdd(vScale(e1, u0), vScale(e2, v0)));
    const c1 = vAdd(origin, vAdd(vScale(e1, u1), vScale(e2, v0)));
    const c2 = vAdd(origin, vAdd(vScale(e1, u1), vScale(e2, v1)));
    const c3 = vAdd(origin, vAdd(vScale(e1, u0), vScale(e2, v1)));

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

    // 1. Update live deformed face meshes (skip untouched nominal faces for 60 FPS on complex STEP models)
    for (const entry of this.faceEntries) {
      const lim = state.enabled ? getFeatureLimits(entry.feat, this.model, this.tolerances) : null;
      const shouldDeform = !!lim?.hasAny;
      if (!shouldDeform && !entry.isDeformed) continue;

      const posAttr = entry.geometry.getAttribute('position') as THREE.BufferAttribute;
      if (shouldDeform) {
        const def = deformFaceMesh(entry.feat, this.model, this.tolerances, state, visScale);
        if (def.utilizationRatio > maxUtil) maxUtil = def.utilizationRatio;
        posAttr.array.set(def.positions);
        entry.isDeformed = true;
      } else {
        posAttr.array.set(entry.basePositions);
        entry.isDeformed = false;
      }
      posAttr.needsUpdate = true;
      entry.geometry.computeVertexNormals();
      entry.geometry.computeBoundingSphere();

      // Update silhouette/feature edge segments only when this face actually changed
      if (entry.edges) {
        entry.edges.geometry.dispose();
        entry.edges.geometry = new THREE.EdgesGeometry(entry.geometry, 22);
      }
    }
    this.lastDeformMaxUtil = maxUtil;

    // 2. Rebuild derived centerlines (DIN ISO 128-24 red dash-dot)
    disposeGroup(this.centerlineGroup);
    if (state.showCenterlines) {
      const markerGeo = new THREE.SphereGeometry(Math.max(0.35, this.model.diag * 0.0085), 10, 10);
      for (const feat of this.model.features) {
        if (!feat.derived || feat.type !== 'axis') continue;
        const len = Math.max(1, feat.axialMax - feat.axialMin);
        const pad = len * 0.16;
        const isSel = feat.id === this.selectedId;
        const isHov = feat.id === this.hoveredId;
        const isDrop = feat.id === this.dropTargetId;

        const pts: THREE.Vector3[] = [];
        const steps = 28;
        for (let k = 0; k <= steps; k++) {
          const s = feat.axialMin - pad + (k / steps) * (len + 2 * pad);
          const sClamped = clamp(s, feat.axialMin, feat.axialMax);
          const res = state.enabled
            ? evaluateDeformedAxisPoint(feat, sClamped, this.model, this.tolerances, state, visScale).point
            : vAdd(feat.origin, vScale(feat.axis, sClamped));
          const extra = s - sClamped;
          const p = extra !== 0 ? vAdd(res, vScale(feat.axis, extra)) : res;
          pts.push(new THREE.Vector3(p[0], p[1], p[2]));
        }

        const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
        const lineMat = new THREE.LineDashedMaterial({
          color: isDrop ? 0x06b6d4 : isSel ? 0xf97316 : isHov ? 0x38bdf8 : 0xef4444,
          dashSize: Math.max(1.2, len * 0.09),
          gapSize: Math.max(0.6, len * 0.04),
          depthTest: false,
          transparent: true,
          opacity: isSel || isHov || isDrop ? 1.0 : 0.92,
        });
        const line = new THREE.Line(lineGeo, lineMat);
        line.userData = { featureId: feat.id };
        line.computeLineDistances();
        line.renderOrder = 20;
        this.centerlineGroup.add(line);

        // End cross-markers for clear clickability
        const markerMat = new THREE.MeshBasicMaterial({
          color: isDrop ? 0x06b6d4 : isSel ? 0xf97316 : isHov ? 0x38bdf8 : 0xef4444,
          depthTest: false,
        });
        for (const endPt of [pts[0], pts[pts.length - 1]]) {
          const dot = new THREE.Mesh(markerGeo.clone(), markerMat);
          dot.userData = { featureId: feat.id };
          dot.position.copy(endPt);
          dot.renderOrder = 21;
          this.centerlineGroup.add(dot);
        }
      }
      markerGeo.dispose();
    }

    // 3. Rebuild Individual 3D Tolerance Zones
    disposeGroup(this.zoneGroup);
    if (state.showZones) {
      for (const tol of this.tolerances) {
        if (!tol.active) continue;
        const feat = this.model.features.find((f) => f.id === tol.targetId);
        if (!feat) continue;
        const col = new THREE.Color(TOL_META[tol.type].color);
        const halfVisual = Math.max(0.15, 0.5 * tol.valueMm * visScale);

        if (feat.type === 'plane') {
          for (const sign of [-1, 1]) {
            const center = vAdd(feat.origin, vScale(feat.axis, sign * halfVisual));
            this.addPlaneZonePlate(
              this.zoneGroup,
              feat,
              center,
              feat.axis,
              feat.radius ?? 10,
              0.12,
              col,
              col,
              0.14,
              10,
            );
          }
        } else if (feat.type === 'cylinder' && tol.type === 'cylindricity') {
          const R = feat.radius ?? 10;
          const len = Math.max(1, feat.axialMax - feat.axialMin);
          const mid = vAdd(feat.origin, vScale(feat.axis, 0.5 * (feat.axialMin + feat.axialMax)));
          const orient = buildOrientationMatrix(feat.axis, mid);
          for (const rr of [Math.max(0.4, R - halfVisual), R + halfVisual]) {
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

            this.addContourRing(this.zoneGroup, vAdd(feat.origin, vScale(feat.axis, feat.axialMin)), feat.axis, rr, col, true);
            this.addContourRing(this.zoneGroup, vAdd(feat.origin, vScale(feat.axis, feat.axialMax)), feat.axis, rr, col, true);
          }
        } else if (feat.type === 'cylinder' || feat.type === 'axis') {
          // Cylindrical axis tolerance zone ⌀t
          const cyl =
            feat.type === 'axis' && feat.parentId
              ? this.model.features.find((f) => f.id === feat.parentId) ?? feat
              : feat;
          const len = Math.max(1, cyl.axialMax - cyl.axialMin);
          const mid = vAdd(cyl.origin, vScale(cyl.axis, 0.5 * (cyl.axialMin + cyl.axialMax)));
          const orient = buildOrientationMatrix(cyl.axis, mid);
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

          this.addContourRing(this.zoneGroup, vAdd(cyl.origin, vScale(cyl.axis, cyl.axialMin)), cyl.axis, zRad, col, false);
          this.addContourRing(this.zoneGroup, vAdd(cyl.origin, vScale(cyl.axis, cyl.axialMax)), cyl.axis, zRad, col, false);
        } else if (feat.type === 'cone') {
          // Conical frustum tolerance shells (offset normal to cone wall by ±halfVisual)
          const len = Math.max(0.5, feat.axialMax - feat.axialMin);
          const mid = vAdd(feat.origin, vScale(feat.axis, 0.5 * (feat.axialMin + feat.axialMax)));
          const orient = buildOrientationMatrix(feat.axis, mid);
          let rBotSum = 0, rBotCnt = 0, rTopSum = 0, rTopCnt = 0;
          if (feat.mesh) {
            const p = feat.mesh.positions;
            const band = Math.max(0.15, len * 0.18);
            for (let i = 0; i < p.length; i += 3) {
              const rel: Vec3 = [p[i] - feat.origin[0], p[i + 1] - feat.origin[1], p[i + 2] - feat.origin[2]];
              const s = vDot(rel, feat.axis);
              const perp = vSub(rel, vScale(feat.axis, s));
              const rr = Math.hypot(perp[0], perp[1], perp[2]);
              if (s <= feat.axialMin + band) { rBotSum += rr; rBotCnt++; }
              if (s >= feat.axialMax - band) { rTopSum += rr; rTopCnt++; }
            }
          }
          const rBot = rBotCnt > 0 ? rBotSum / rBotCnt : (feat.radius ?? 10);
          const rTop = rTopCnt > 0 ? rTopSum / rTopCnt : Math.max(0.5, (feat.radius ?? 10) * 0.65);
          const cosA = Math.max(0.25, Math.cos(((feat.halfAngleDeg ?? 45) * Math.PI) / 180));
          const radOff = Math.min(Math.max(rBot, rTop) * 0.35, halfVisual / cosA);

          for (const sign of [-1, 1]) {
            const rb = Math.max(0.2, rBot + sign * radOff);
            const rt = Math.max(0.2, rTop + sign * radOff);
            const coneGeo = new THREE.CylinderGeometry(rt, rb, len, 36, 1, true);
            const coneMesh = new THREE.Mesh(
              coneGeo,
              new THREE.MeshBasicMaterial({
                color: col,
                transparent: true,
                opacity: 0.14,
                side: THREE.DoubleSide,
                depthWrite: false,
              }),
            );
            coneMesh.applyMatrix4(orient);
            coneMesh.renderOrder = 11;
            this.zoneGroup.add(coneMesh);
            this.addContourRing(this.zoneGroup, vAdd(feat.origin, vScale(feat.axis, feat.axialMin)), feat.axis, rb, col, true);
            this.addContourRing(this.zoneGroup, vAdd(feat.origin, vScale(feat.axis, feat.axialMax)), feat.axis, rt, col, true);
          }
        } else if (feat.type === 'sphere') {
          // Spherical tolerance zone S⌀t centered on nominal sphere center
          const zRad = Math.min((feat.radius ?? 8) * 0.85, Math.max(0.25, halfVisual));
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
          sphMesh.position.set(feat.origin[0], feat.origin[1], feat.origin[2]);
          sphMesh.renderOrder = 12;
          this.zoneGroup.add(sphMesh);
          this.addContourRing(this.zoneGroup, feat.origin, [0, 0, 1], zRad, col, true);
          this.addContourRing(this.zoneGroup, feat.origin, [1, 0, 0], zRad, col, true);
        }
      }
    }

    // 4. Rebuild Combined 3D Tolerance Envelope (∑ Kombinierte Zone – Cobalt Blue + Luminous Cyan!)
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
      const envFillCol = new THREE.Color(0x2563eb);
      const envEdgeCol = new THREE.Color(0x38bdf8);

      if (!env.isAxisEnvelope) {
        const halfV = Math.max(0.22, env.maxHalfWidthMm * visScale);
        const targetFeat = this.model.features.find((f) => f.id === env.targetId);
        for (const sign of [-1, 1]) {
          const center = vAdd(env.nominalOrigin, vScale(env.nominalAxis, sign * halfV));
          this.addPlaneZonePlate(
            this.combinedGroup,
            targetFeat,
            center,
            env.nominalAxis,
            env.radius,
            0.20,
            envFillCol,
            envEdgeCol,
            0.13,
            14,
          );
        }
      } else {
        // True 3D Conical Frustum Envelope showing datum-rocking flare!
        const len = Math.max(1, env.axialMax - env.axialMin);
        const mid = vAdd(env.nominalOrigin, vScale(env.nominalAxis, 0.5 * (env.axialMin + env.axialMax)));
        const orient = buildOrientationMatrix(env.nominalAxis, mid);
        const maxR = Math.max(2.5, env.radius * 0.92);
        const rBase = Math.min(maxR, Math.max(0.32, env.baseHalfWidthMm * visScale));
        const rTop = Math.min(maxR, Math.max(0.32, env.topHalfWidthMm * visScale));

        // CylinderGeometry(radiusTop, radiusBottom, height): +Y maps to +nominalAxis (axialMax), -Y maps to axialMin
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

        this.addContourRing(this.combinedGroup, vAdd(env.nominalOrigin, vScale(env.nominalAxis, env.axialMin)), env.nominalAxis, rBase, envEdgeCol, true);
        this.addContourRing(this.combinedGroup, vAdd(env.nominalOrigin, vScale(env.nominalAxis, env.axialMax)), env.nominalAxis, rTop, envEdgeCol, true);
        // Mid-height ring to emphasize conical flare
        this.addContourRing(this.combinedGroup, mid, env.nominalAxis, 0.5 * (rBase + rTop), envEdgeCol, true);
      }
    }

    // 5. Rebuild DIN EN ISO 5459 Associated Datum Planes & Axes (◫ Bezugs-Ersatz)
    disposeGroup(this.assocDatumGroup);
    const assoc = computeAllAssociatedDatums(this.model, this.datums, this.tolerances, state, visScale);
    this.lastAssocPlanes = assoc.planes;
    this.lastAssocAxes = assoc.axes;

    if (state.showAssocDatums) {
      const plateCol = new THREE.Color(0x10b981);
      const gridCol = new THREE.Color(0x34d399);
      const peakCol = new THREE.Color(0xfbbf24);

      for (const ap of assoc.planes) {
        const datumFeat = this.model.features.find((f) => f.id === ap.featId);
        const shape = computePlane2DShape(datumFeat, ap.origin, ap.e1, ap.e2, ap.radius);
        const w = Math.max(2, shape.uMax - shape.uMin);
        const h = Math.max(2, shape.vMax - shape.vMin);
        const pad = shape.isCircular
          ? ap.radius * 0.36
          : Math.max(1.5, Math.min(w, h) * 0.16);
        const u0 = shape.isCircular ? -ap.radius - pad : shape.uMin - pad;
        const u1 = shape.isCircular ? ap.radius + pad : shape.uMax + pad;
        const v0 = shape.isCircular ? -ap.radius - pad : shape.vMin - pad;
        const v1 = shape.isCircular ? ap.radius + pad : shape.vMax + pad;

        // Build translucent emerald Prüfplatte fitted to actual face extents in (ap.e1, ap.e2)
        const c0 = vAdd(ap.origin, vAdd(vScale(ap.e1, u0), vScale(ap.e2, v0)));
        const c1 = vAdd(ap.origin, vAdd(vScale(ap.e1, u1), vScale(ap.e2, v0)));
        const c2 = vAdd(ap.origin, vAdd(vScale(ap.e1, u1), vScale(ap.e2, v1)));
        const c3 = vAdd(ap.origin, vAdd(vScale(ap.e1, u0), vScale(ap.e2, v1)));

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
            opacity: 0.16,
            side: THREE.DoubleSide,
            depthWrite: false,
          }),
        );
        quadMesh.renderOrder = 15;
        this.assocDatumGroup.add(quadMesh);

        // Precision measurement grid lines on the surface plate
        const gridPts: THREE.Vector3[] = [];
        const gridN = 6;
        for (let i = 0; i <= gridN; i++) {
          const frac = i / gridN;
          const u = u0 + frac * (u1 - u0);
          const v = v0 + frac * (v1 - v0);
          const a0 = vAdd(ap.origin, vAdd(vScale(ap.e1, u), vScale(ap.e2, v0)));
          const a1 = vAdd(ap.origin, vAdd(vScale(ap.e1, u), vScale(ap.e2, v1)));
          const b0 = vAdd(ap.origin, vAdd(vScale(ap.e1, u0), vScale(ap.e2, v)));
          const b1 = vAdd(ap.origin, vAdd(vScale(ap.e1, u1), vScale(ap.e2, v)));
          gridPts.push(
            new THREE.Vector3(...a0),
            new THREE.Vector3(...a1),
            new THREE.Vector3(...b0),
            new THREE.Vector3(...b1),
          );
        }
        const gridLines = new THREE.LineSegments(
          new THREE.BufferGeometry().setFromPoints(gridPts),
          new THREE.LineBasicMaterial({ color: gridCol, transparent: true, opacity: 0.55 }),
        );
        gridLines.renderOrder = 16;
        this.assocDatumGroup.add(gridLines);

        // 3 Gold Contact Peak Spheres (ISO 5459 tripod contact points!)
        const dotGeo = new THREE.SphereGeometry(Math.max(0.55, this.model.diag * 0.013), 14, 14);
        const dotMat = new THREE.MeshBasicMaterial({ color: peakCol, depthTest: false });
        for (const cp of ap.contactPoints) {
          const sph = new THREE.Mesh(dotGeo.clone(), dotMat);
          sph.position.set(cp[0], cp[1], cp[2]);
          sph.renderOrder = 25;
          this.assocDatumGroup.add(sph);
        }
        dotGeo.dispose();
      }

      for (const aa of assoc.axes) {
        const len = Math.max(1, aa.axialMax - aa.axialMin);
        const pad = len * 0.22;
        const p0 = vAdd(aa.origin, vScale(aa.axis, aa.axialMin - pad));
        const p1 = vAdd(aa.origin, vScale(aa.axis, aa.axialMax + pad));
        const axisLine = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(...p0),
            new THREE.Vector3(...p1),
          ]),
          new THREE.LineBasicMaterial({ color: plateCol, depthTest: false }),
        );
        axisLine.renderOrder = 22;
        this.assocDatumGroup.add(axisLine);

        // Circumscribed / inscribed reference cylinder rings
        this.addContourRing(this.assocDatumGroup, vAdd(aa.origin, vScale(aa.axis, aa.axialMin)), aa.axis, aa.radius, gridCol, true);
        this.addContourRing(this.assocDatumGroup, vAdd(aa.origin, vScale(aa.axis, aa.axialMax)), aa.axis, aa.radius, gridCol, true);
      }
    }

    // 6. Functional SDT Probe Arrow
    disposeGroup(this.probeGroup);
    if (state.showProbe && this.sdtReport) {
      const dir = new THREE.Vector3(...this.sdtReport.probeDir).normalize();
      const orig = new THREE.Vector3(...this.sdtReport.probeOrigin);
      const arrowLen = Math.max(3, this.model.diag * 0.11);
      const arrow = new THREE.ArrowHelper(dir, orig, arrowLen, 0x0ea5e9, arrowLen * 0.28, arrowLen * 0.16);
      this.probeGroup.add(arrow);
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
      const pos = entry.geometry.getAttribute('position') as THREE.BufferAttribute;
      const idx = entry.geometry.getIndex();
      if (!pos || !idx) continue;
      const baseCol = entry.material.color;
      const br = Math.round(baseCol.r * 255);
      const bg = Math.round(baseCol.g * 255);
      const bb = Math.round(baseCol.b * 255);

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

        const p0 = this.projectToScreen([tmpA.x, tmpA.y, tmpA.z]);
        const p1 = this.projectToScreen([tmpB.x, tmpB.y, tmpB.z]);
        const p2 = this.projectToScreen([tmpC.x, tmpC.y, tmpC.z]);
        if (!p0 || !p1 || !p2) continue;

        const ndl = Math.abs(nrm.dot(lightDir));
        const shade = 0.42 + 0.58 * ndl;
        const r = Math.min(255, Math.round(br * shade));
        const g = Math.min(255, Math.round(bg * shade));
        const b = Math.min(255, Math.round(bb * shade));
        tris.push({
          x0: p0.x, y0: p0.y, x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y,
          depth: (p0.camD + p1.camD + p2.camD) / 3,
          fill: `rgb(${r},${g},${b})`,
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

    for (const lbl of ['A', 'B', 'C'] as DatumLabel[]) {
      const fid = this.datums[lbl];
      if (!fid) continue;
      const feat = this.model.features.find((f) => f.id === fid);
      if (!feat) continue;

      const anchor3D =
        feat.type === 'plane'
          ? vAdd(feat.origin, vScale(feat.axis, 0.2))
          : vAdd(feat.origin, vScale(feat.axis, feat.axialMin));
      const p2 = this.projectToScreen(anchor3D);
      if (!p2) continue;

      const offsetX = p2.x < this.width * 0.5 ? -46 : 46;
      const bx = clamp(p2.x + offsetX, 34, this.width - 34);
      const by = reserveY(bx, clamp(p2.y + 18, 28, this.height - 28), 32, 24);

      ctx.save();
      ctx.strokeStyle = '#10b981';
      ctx.fillStyle = '#10b981';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(p2.x, p2.y);
      ctx.lineTo(bx, by);
      ctx.stroke();

      // Solid DIN datum triangle at anchor
      ctx.beginPath();
      ctx.moveTo(p2.x, p2.y);
      ctx.lineTo(p2.x - 5, p2.y + 8);
      ctx.lineTo(p2.x + 5, p2.y + 8);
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
    }

    // 3. DIN EN ISO 1101 Feature Control Frame Callouts
    if (this.deformState?.showFcfLabels) {
      for (const tol of this.tolerances) {
        if (!tol.active) continue;
        const feat = this.model.features.find((f) => f.id === tol.targetId);
        if (!feat) continue;
        const meta = TOL_META[tol.type];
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
        const p2 = this.projectToScreen(anchor3D);
        if (!p2) continue;

        const wSym = 24;
        const wVal = 52;
        const wDat = tol.datums.length * 20;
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
        ctx.strokeStyle = meta.color;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(p2.x, p2.y);
        ctx.lineTo(side > 0 ? x0 : x0 + totalW, cy);
        ctx.stroke();

        ctx.fillStyle = meta.color;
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
        ctx.fillStyle = meta.color;
        ctx.fillRect(x0, y0, 3, hBox);

        // Symbol cell
        drawCanvasTolSymbol(ctx, tol.type, x0 + wSym * 0.5 + 1, cy, 13, meta.color);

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

        // Datum cells
        tol.datums.forEach((d, i) => {
          const dx = x0 + wSym + wVal + i * 20;
          ctx.beginPath();
          ctx.moveTo(dx, y0);
          ctx.lineTo(dx, y0 + hBox);
          ctx.stroke();
          ctx.font = '700 11px Inter, system-ui, sans-serif';
          ctx.fillText(d, dx + 10, cy + 0.5);
        });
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
