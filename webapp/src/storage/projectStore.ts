import type { CadFeature, CadModel, FaceMeshData } from '../cad/types';
import { isValidSizeOperator } from '../gdt/sizeTolerance';
import {
  createDefaultDatumAssociations,
  type AssemblyClosingSpec,
  type AssemblyMate,
  type AssemblyViewState,
  type DatumAssociationMap,
  type DatumMap,
  type DeformState,
  type SizeToleranceSpec,
  type ToleranceSpec,
} from '../gdt/types';

export interface SavedProject {
  id: string;
  name: string;
  sourceFileName: string;
  createdAt: number;
  updatedAt: number;
  model: CadModel;
  datums: DatumMap;
  datumAssociations?: DatumAssociationMap;
  tolerances: ToleranceSpec[];
  sizeTolerances?: SizeToleranceSpec[];
  assemblyMates: AssemblyMate[];
  assemblyClosing: AssemblyClosingSpec | null;
  assemblyView: AssemblyViewState;
  functionalLimitMm: number;
  deform: Partial<DeformState>;
}

const DB_NAME = 'gdt_studio_3d_db';
const DB_VERSION = 1;
const STORE_NAME = 'projects';

const memoryFallback = new Map<string, SavedProject>();

function openDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export function createProjectId(): string {
  return `proj_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

export async function listProjects(): Promise<SavedProject[]> {
  const db = await openDb();
  if (!db) {
    return [...memoryFallback.values()].sort((a, b) => b.updatedAt - a.updatedAt);
  }
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => {
        const rows = (req.result as SavedProject[] | undefined) ?? [];
        rows.sort((a, b) => b.updatedAt - a.updatedAt);
        resolve(rows);
      };
      req.onerror = () => resolve([]);
    } catch {
      resolve([]);
    }
  });
}

export async function getProject(id: string): Promise<SavedProject | null> {
  const db = await openDb();
  if (!db) return memoryFallback.get(id) ?? null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(id);
      req.onsuccess = () => resolve((req.result as SavedProject | undefined) ?? null);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function saveProject(project: SavedProject): Promise<void> {
  const record: SavedProject = { ...project, updatedAt: Date.now() };
  memoryFallback.set(record.id, record);
  const db = await openDb();
  if (!db) return;
  return new Promise((resolve, reject) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Speichern in IndexedDB fehlgeschlagen.'));
    } catch (err) {
      reject(err);
    }
  });
}

export async function deleteProject(id: string): Promise<void> {
  memoryFallback.delete(id);
  const db = await openDb();
  if (!db) return;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

export function cloneProjectRecord(source: SavedProject, newName: string): SavedProject {
  const now = Date.now();
  const clonedModel: CadModel = {
    ...source.model,
    id: `model_${now.toString(36)}`,
    name: newName,
    partNames: [...source.model.partNames],
    partColors: source.model.partColors ? { ...source.model.partColors } : undefined,
    bbox: [...source.model.bbox],
    center: [...source.model.center],
    features: source.model.features.map((f) => ({
      ...f,
      origin: [...f.origin],
      axis: [...f.axis],
      bbox: [...f.bbox],
      mesh: f.mesh
        ? {
            positions: new Float32Array(f.mesh.positions),
            normals: new Float32Array(f.mesh.normals),
            indices: new Uint32Array(f.mesh.indices),
          }
        : null,
    })),
  };

  return {
    id: createProjectId(),
    name: newName,
    sourceFileName: source.sourceFileName,
    createdAt: now,
    updatedAt: now,
    model: clonedModel,
    datums: { ...source.datums },
    datumAssociations: {
      ...createDefaultDatumAssociations(),
      ...(source.datumAssociations ?? {}),
    },
    tolerances: source.tolerances.map((t) => ({ ...t, datums: [...t.datums] })),
    sizeTolerances: (source.sizeTolerances ?? []).map((s) => ({ ...s })),
    assemblyMates: source.assemblyMates.map((m) => ({ ...m })),
    assemblyClosing: source.assemblyClosing ? { ...source.assemblyClosing } : null,
    assemblyView: {
      ...source.assemblyView,
      partModes: { ...source.assemblyView.partModes },
    },
    functionalLimitMm: source.functionalLimitMm,
    deform: { ...source.deform },
  };
}

/* ==================== PORTABLE .gdt3d.json FILE EXPORT / IMPORT ==================== */

function bytesToBase64(bytes: Uint8Array): string {
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function base64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

interface SerializedMesh {
  p: string;
  n: string;
  i: string;
}

type SerializedFeature = Omit<CadFeature, 'mesh'> & { mesh: SerializedMesh | null };
type SerializedModel = Omit<CadModel, 'features'> & { features: SerializedFeature[] };
type SerializedProject = Omit<SavedProject, 'model'> & { model: SerializedModel };

function encodeMesh(mesh: FaceMeshData): SerializedMesh {
  return {
    p: bytesToBase64(new Uint8Array(mesh.positions.buffer, mesh.positions.byteOffset, mesh.positions.byteLength)),
    n: bytesToBase64(new Uint8Array(mesh.normals.buffer, mesh.normals.byteOffset, mesh.normals.byteLength)),
    i: bytesToBase64(new Uint8Array(mesh.indices.buffer, mesh.indices.byteOffset, mesh.indices.byteLength)),
  };
}

function decodeMesh(s: SerializedMesh): FaceMeshData {
  const pb = base64ToBytes(s.p);
  const nb = base64ToBytes(s.n);
  const ib = base64ToBytes(s.i);
  const pCopy = new Uint8Array(pb.length);
  pCopy.set(pb);
  const nCopy = new Uint8Array(nb.length);
  nCopy.set(nb);
  const iCopy = new Uint8Array(ib.length);
  iCopy.set(ib);
  return {
    positions: new Float32Array(pCopy.buffer),
    normals: new Float32Array(nCopy.buffer),
    indices: new Uint32Array(iCopy.buffer),
  };
}

export function serializeProjectToJson(project: SavedProject): string {
  const payload = {
    schema: 'gdt3d_v1',
    exportedAt: new Date().toISOString(),
    project: {
      ...project,
      model: {
        ...project.model,
        features: project.model.features.map((f) => ({
          ...f,
          mesh: f.mesh ? encodeMesh(f.mesh) : null,
        })),
      },
    },
  };
  return JSON.stringify(payload);
}

export function deserializeProjectFromJson(jsonText: string): SavedProject {
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch {
    throw new Error('Ungültige Projektdatei: JSON konnte nicht gelesen werden.');
  }
  const obj = parsed as { schema?: string; project?: unknown };
  if (!obj || obj.schema !== 'gdt3d_v1' || !obj.project || typeof obj.project !== 'object') {
    throw new Error('Unbekanntes Dateiformat. Erwartet wird eine .gdt3d.json-Projektdatei.');
  }
  const raw = obj.project as SerializedProject;
  if (!raw.model || !Array.isArray(raw.model.features) || raw.model.features.length === 0) {
    throw new Error('Projektdatei enthält keine gültigen 3D-Geometriedaten.');
  }
  const now = Date.now();
  return {
    id: createProjectId(),
    name: typeof raw.name === 'string' && raw.name.trim() ? raw.name.trim() : 'Importiertes Projekt',
    sourceFileName: typeof raw.sourceFileName === 'string' ? raw.sourceFileName : 'projekt.gdt3d.json',
    createdAt: typeof raw.createdAt === 'number' ? raw.createdAt : now,
    updatedAt: now,
    model: {
      ...raw.model,
      features: raw.model.features.map((f) => ({
        ...f,
        mesh: f.mesh ? decodeMesh(f.mesh) : null,
      })),
    },
    datums: raw.datums ?? { A: null, B: null, C: null },
    datumAssociations: sanitizeDatumAssociations(raw.datumAssociations),
    tolerances: Array.isArray(raw.tolerances) ? raw.tolerances : [],
    sizeTolerances: Array.isArray(raw.sizeTolerances)
      ? raw.sizeTolerances.map((s) => ({
          ...s,
          operator: isValidSizeOperator((s as { operator?: unknown }).operator) ? s.operator : 'LP',
        }))
      : [],
    assemblyMates: Array.isArray(raw.assemblyMates) ? raw.assemblyMates : [],
    assemblyClosing: raw.assemblyClosing ?? null,
    assemblyView: raw.assemblyView ?? {
      partModes: {},
      colorByPart: true,
      explodeFactor: 0,
      showMates: true,
    },
    functionalLimitMm: typeof raw.functionalLimitMm === 'number' ? raw.functionalLimitMm : 0.1,
    deform: raw.deform ?? {},
  };
}

export function sanitizeDatumAssociations(raw?: Partial<DatumAssociationMap> | null): DatumAssociationMap {
  const base = createDefaultDatumAssociations();
  if (!raw || typeof raw !== 'object') return base;
  for (const lbl of ['A', 'B', 'C'] as const) {
    const v = raw[lbl];
    if (v === 'CE' || v === 'GE' || v === 'GM') base[lbl] = v;
  }
  return base;
}
