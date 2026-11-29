declare const __SINGLEFILE_PREVIEW__: boolean;

declare module 'occt-import-js' {
  export interface OcctBrepFace {
    first: number;
    last: number;
    color?: [number, number, number] | null;
  }
  export interface OcctMesh {
    name?: string;
    color?: [number, number, number] | null;
    attributes: {
      position: { array: Float32Array | number[] };
      normal?: { array: Float32Array | number[] };
    };
    index: { array: Uint32Array | number[] };
    brep_faces?: OcctBrepFace[];
  }
  export interface OcctReadResult {
    success: boolean;
    root?: { name?: string };
    meshes: OcctMesh[];
  }
  export interface OcctParams {
    linearUnit?: 'millimeter' | 'centimeter' | 'meter' | 'inch' | 'foot';
    linearDeflectionType?: 'bounding_box_ratio' | 'absolute_value';
    linearDeflection?: number;
    angularDeflection?: number;
  }
  export interface OcctModule {
    ReadStepFile(buffer: Uint8Array, params?: OcctParams | null): OcctReadResult;
  }
  export default function occtimportjs(options?: {
    locateFile?: (path: string, prefix?: string) => string;
  }): Promise<OcctModule>;
}
