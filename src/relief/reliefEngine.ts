import type { MeshTopologyMetrics, PreflightReport, ReliefMeshGeometry } from '../types';
import { analyzeMeshTopology } from '../stl/meshAnalysis';
import { runPrintabilityPreflight } from '../stl/preflight';
import { meshToBinaryStl, verifyBinaryStl } from '../stl/binaryStl';
import {
  computeQuantiles,
  extractLuminanceFloat32,
  mirrorFloat32Horizontal,
  resampleFloat32Bicubic,
  resampleFloat32Bilinear,
  separableBoxBlurPasses,
  synthesizePoissonBasRelief,
  type PoissonReliefResult,
} from './poissonRelief';
import { buildWatertightHeightmapMesh, type ReliefCropShape } from './heightmapMesh';

export type ReliefMode =
  | 'poisson-relief'
  | 'engraved-stamp'
  | 'raw-depth'
  | 'brightness-heightmap'
  | 'flat-extrude';

export interface ReliefGenerationInput {
  /** RGBA pixels of the source photo/graphic */
  rgba: Uint8ClampedArray | Uint8Array;
  width: number;
  height: number;
  /** Optional raw Float32 monocular depth field (required for poisson-relief, engraved-stamp, raw-depth) */
  depthField?: Float32Array;
  depthWidth?: number;
  depthHeight?: number;
}

export interface ReliefGenerationOptions {
  mode: ReliefMode;
  /** Target physical width along X in mm (default 90) */
  widthMm?: number;
  /** Minimum base thickness in mm (default 1.5) */
  baseThicknessMm?: number;
  /** Relief Z-height span in mm (default 2.5 -> total 4.0mm) */
  reliefDepthMm?: number;
  /** Target grid resolution along the longest side (default 240; mobile auto 180-200; desktop up to 360) */
  gridResolution?: number;
  /** Background flattening 0..1 (default 0.65; 1.0 = mirror-smooth 0-noise backing) */
  flattenBackground?: number;
  /** High-frequency detail fusion strength 0..1 (default 0.5) */
  detailStrength?: number;
  /** Local foreground depth high-pass sharpening multiplier 0..1.5 (default 1.0) */
  depthSharpen?: number;
  /** Crop silhouette shape (default 'rectangle') */
  cropShape?: ReliefCropShape;
  /** Optional raised beveled frame around crop border */
  frameEnabled?: boolean;
  frameWidthMm?: number;
  /**
   * Horizontal X mirror.
   * For `engraved-stamp`, defaults to `true` automatically so 3D printed stamps press forward.
   * For all other modes, defaults to `false`.
   */
  mirrorX?: boolean;
  /** Invert luminance in brightness-heightmap / flat-extrude modes (default false) */
  invertBrightness?: boolean;
  /** Threshold 0..1 for flat-extrude mode (default 0.5) */
  flatThreshold?: number;
  /** Resampling filter for Float32 fields (default 'bicubic') */
  resampling?: 'bilinear' | 'bicubic';
  /** Skip Binary STL serialization during fast interactive scrubbing if only geometry is needed */
  generateStl?: boolean;
}

export interface ReliefGenerationResult {
  mode: ReliefMode;
  /** Zero-dependency Float32 indexed triangle mesh (positions, indices, normals, boundingBoxMm) */
  mesh: ReliefMeshGeometry;
  /** Exact little-endian Binary STL bytes (null when generateStl === false) */
  stl: Uint8Array<ArrayBuffer> | null;
  stlSizeBytes: number;
  metrics: MeshTopologyMetrics;
  verifiedMetrics: MeshTopologyMetrics;
  preflight: PreflightReport;
  cols: number;
  rows: number;
  /** Final normalized [0..1] Float32 height field used to build the mesh */
  heightNormalized: Float32Array;
  /** Effective horizontal mirror state (true by default on engraved-stamp) */
  mirrorX: boolean;
  poissonStats: PoissonReliefResult['stats'] | null;
  /** Foreground soft mask if Poisson mode ran */
  foregroundMask: Float32Array | null;
  meshBuildMs: number;
  totalMs: number;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * End-to-end Image + Float32 Depth -> Watertight 3D Relief / Engraved Stamp Mesh & Binary STL engine.
 * Operates completely in Float32 (zero 8-bit Canvas quantization banding) and enforces 0/0/0 watertightness.
 */
export function generateReliefFromImage(
  input: ReliefGenerationInput,
  options: ReliefGenerationOptions
): ReliefGenerationResult {
  const t0 = performance.now();
  const { rgba, width, height } = input;
  if (width < 2 || height < 2 || rgba.length < width * height * 4) {
    throw new Error('Invalid RGBA image input for relief generation.');
  }

  const mode = options.mode;
  const widthMm = Math.max(15, Math.min(300, options.widthMm ?? 90));
  const baseThicknessMm = Math.max(0.6, Math.min(12, options.baseThicknessMm ?? 1.5));
  const reliefDepthMm = Math.max(0.4, Math.min(25, options.reliefDepthMm ?? 2.5));
  const maxGrid = Math.max(24, Math.min(360, Math.round(options.gridResolution ?? 240)));

  const aspect = height / width;
  const cols = width >= height ? maxGrid : Math.max(16, Math.round(maxGrid / aspect));
  const rows = height > width ? maxGrid : Math.max(16, Math.round(maxGrid * aspect));
  const heightMm = widthMm * ((rows - 1) / Math.max(1, cols - 1));

  // Auto-link Mirror X = true by default for Engraved Stamp mode
  const mirrorX = options.mirrorX ?? (mode === 'engraved-stamp');
  const resample =
    (options.resampling ?? 'bicubic') === 'bicubic'
      ? resampleFloat32Bicubic
      : resampleFloat32Bilinear;

  // Full Float32 luminance extraction + bicubic resampling (zero 8-bit banding)
  const rawLum = extractLuminanceFloat32(rgba, width, height);
  let lumGrid = resample(rawLum, width, height, cols, rows);
  if (mirrorX) {
    lumGrid = mirrorFloat32Horizontal(lumGrid, cols, rows);
  }

  let heightNormalized: Float32Array = new Float32Array(cols * rows);
  let poissonStats: PoissonReliefResult['stats'] | null = null;
  let foregroundMask: Float32Array | null = null;

  if (mode === 'brightness-heightmap') {
    const invert = Boolean(options.invertBrightness);
    const smoothed = separableBoxBlurPasses(lumGrid, cols, rows, 1, 1);
    const [p01, p99] = computeQuantiles(smoothed, [0.01, 0.99]);
    const span = Math.max(p99 - p01, 1e-6);
    for (let i = 0; i < heightNormalized.length; i++) {
      const v = clamp01((smoothed[i] - p01) / span);
      heightNormalized[i] = invert ? 1 - v : v;
    }
  } else if (mode === 'flat-extrude') {
    const threshold = Math.max(0.05, Math.min(0.95, options.flatThreshold ?? 0.5));
    const invert = Boolean(options.invertBrightness);
    const softBand = 0.04;
    for (let i = 0; i < heightNormalized.length; i++) {
      const v = invert ? 1 - lumGrid[i] : lumGrid[i];
      // Crisp beveled step for printable flat silhouette extrusion
      const t = clamp01((v - (threshold - softBand)) / (2 * softBand));
      heightNormalized[i] = t * t * (3 - 2 * t);
    }
  } else {
    // Depth-powered modes: raw-depth, poisson-relief, engraved-stamp
    const srcDepth = input.depthField;
    const dw = input.depthWidth ?? width;
    const dh = input.depthHeight ?? height;
    if (!srcDepth || srcDepth.length !== dw * dh) {
      throw new Error(`Mode "${mode}" requires a valid Float32 depthField (${dw}x${dh}).`);
    }

    let depthGrid = resample(srcDepth, dw, dh, cols, rows);
    if (mirrorX) {
      depthGrid = mirrorFloat32Horizontal(depthGrid, cols, rows);
    }

    if (mode === 'raw-depth') {
      const [p02, p995] = computeQuantiles(depthGrid, [0.02, 0.995]);
      const span = Math.max(p995 - p02, 1e-6);
      for (let i = 0; i < heightNormalized.length; i++) {
        heightNormalized[i] = clamp01((depthGrid[i] - p02) / span);
      }
    } else {
      const synthesized = synthesizePoissonBasRelief(depthGrid, cols, rows, {
        flattenBackground: options.flattenBackground ?? 0.65,
        detailStrength: options.detailStrength ?? 0.5,
        depthSharpen: options.depthSharpen ?? 1.0,
        luminance: lumGrid,
      });
      poissonStats = synthesized.stats;
      foregroundMask = synthesized.foregroundMask;

      if (mode === 'engraved-stamp') {
        for (let i = 0; i < heightNormalized.length; i++) {
          heightNormalized[i] = 1 - synthesized.heightNormalized[i];
        }
      } else {
        heightNormalized = synthesized.heightNormalized;
      }
    }
  }

  const meshT0 = performance.now();
  const mesh = buildWatertightHeightmapMesh(heightNormalized, cols, rows, {
    widthMm,
    heightMm,
    baseThicknessMm,
    reliefDepthMm,
    cropShape: options.cropShape ?? 'rectangle',
    frameEnabled: options.frameEnabled ?? false,
    frameWidthMm: options.frameWidthMm ?? 3.0,
  });
  const meshBuildMs = performance.now() - meshT0;

  const metrics = analyzeMeshTopology(mesh);
  let stl: Uint8Array<ArrayBuffer> | null = null;
  let verifiedMetrics = metrics;

  if (options.generateStl !== false) {
    stl = meshToBinaryStl(mesh);
    verifiedMetrics = verifyBinaryStl(stl);
  }

  const preflight = runPrintabilityPreflight(verifiedMetrics);

  return {
    mode,
    mesh,
    stl,
    stlSizeBytes: stl ? stl.byteLength : 0,
    metrics,
    verifiedMetrics,
    preflight,
    cols,
    rows,
    heightNormalized,
    mirrorX,
    poissonStats,
    foregroundMask,
    meshBuildMs,
    totalMs: performance.now() - t0,
  };
}
