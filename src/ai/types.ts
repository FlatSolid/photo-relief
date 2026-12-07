import type { ReliefGenerationOptions, ReliefGenerationResult } from '../relief/reliefEngine';

export type AiExecutionBackend = 'webgpu-q4f16' | 'wasm-simd-q8' | 'precomputed-demo';

export type ComputePhase =
  | 'idle'
  | 'probing-cache'
  | 'downloading'
  | 'warming-up'
  | 'inferring'
  | 'tiling'
  | 'meshing'
  | 'ready'
  | 'cancelled'
  | 'error';

export interface ComputeCapabilities {
  available: boolean;
  supportsDepth: boolean;
  supportsUpscale4x: boolean;
  supportsReliefMesh: boolean;
  preferredBackend: AiExecutionBackend;
  requiresNetwork: boolean;
  requiresAuth: boolean;
  maxInputSidePx: number;
  recommendedDepthSizePx: number;
  recommendedMeshGridPx: number;
  isConstrainedDevice: boolean;
  unavailableReason?: string;
}

export interface ComputeProgressEvent {
  jobId: string;
  phase: ComputePhase;
  /** 0..100 overall progress percentage */
  percent: number;
  downloadedBytes?: number;
  totalBytes?: number;
  /** Moving-window download throughput in bytes/sec during downloading phase */
  bytesPerSec?: number;
  /** Estimated remaining download time in seconds */
  etaSeconds?: number;
  backend?: AiExecutionBackend;
  cached?: boolean;
  tileIndex?: number;
  tileCount?: number;
  detail?: string;
}

export interface DepthEstimationJob {
  id?: string;
  kind: 'depth-estimation';
  rgba: Uint8ClampedArray | Uint8Array;
  width: number;
  height: number;
  /** Override input side (must be multiple of 14; defaults to 518 desktop / 392 mobile) */
  inputSizePx?: number;
  /** Force specific backend for benchmarking (default auto: webgpu-q4f16 -> wasm-simd-q8) */
  forceBackend?: 'webgpu-q4f16' | 'wasm-simd-q8';
}

export interface Upscale4xJob {
  id?: string;
  kind: 'upscale-4x';
  rgba: Uint8ClampedArray | Uint8Array;
  width: number;
  height: number;
  /** Tile size in source pixels (default 128, max 192 for OOM safety) */
  tileSizePx?: number;
  /** Overlap margin in source pixels (default 16) */
  overlapPx?: number;
}

export interface ReliefMeshJob {
  id?: string;
  kind: 'relief-mesh';
  rgba: Uint8ClampedArray | Uint8Array;
  width: number;
  height: number;
  depthField?: Float32Array;
  depthWidth?: number;
  depthHeight?: number;
  reliefOptions: ReliefGenerationOptions;
}

export type ComputeJob = DepthEstimationJob | Upscale4xJob | ReliefMeshJob;

export interface DepthEstimationOutput {
  jobId: string;
  kind: 'depth-estimation';
  depthField: Float32Array;
  width: number;
  height: number;
  backend: AiExecutionBackend;
  modelId: string;
  cached: boolean;
  downloadMs: number;
  inferenceMs: number;
  totalMs: number;
  fallbackUsed: boolean;
  warnings: string[];
}

export interface Upscale4xOutput {
  jobId: string;
  kind: 'upscale-4x';
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  scaleFactor: 4;
  tileCount: number;
  backend: AiExecutionBackend;
  modelId: string;
  cached: boolean;
  downloadMs: number;
  inferenceMs: number;
  totalMs: number;
}

export interface ReliefMeshOutput {
  jobId: string;
  kind: 'relief-mesh';
  result: ReliefGenerationResult;
  backend: AiExecutionBackend;
}

export type ComputeJobResult<T extends ComputeJob> = T extends DepthEstimationJob
  ? DepthEstimationOutput
  : T extends Upscale4xJob
    ? Upscale4xOutput
    : T extends ReliefMeshJob
      ? ReliefMeshOutput
      : never;

export type ComputeErrorCode =
  | 'UNCONFIGURED'
  | 'CONSENT_DECLINED'
  | 'MODEL_UNAVAILABLE'
  | 'ABORTED'
  | 'UNSUPPORTED_JOB'
  | 'OOM_FALLBACK_FAILED'
  | 'WORKER_ERROR'
  | 'NETWORK_ERROR'
  | 'JOB_FAILED';

export class ComputeProviderError extends Error {
  public readonly code: ComputeErrorCode;
  public readonly recoverable: boolean;
  public readonly causeDetail?: unknown;

  constructor(
    code: ComputeErrorCode,
    message: string,
    options?: { recoverable?: boolean; causeDetail?: unknown }
  ) {
    super(message);
    this.name = 'ComputeProviderError';
    this.code = code;
    this.recoverable = options?.recoverable ?? true;
    this.causeDetail = options?.causeDetail;
  }
}

export interface ComputeProvider {
  readonly id: string;
  readonly kind: 'local-browser';
  readonly capabilities: ComputeCapabilities;
  submit<T extends ComputeJob>(
    job: T,
    onProgress?: (progress: ComputeProgressEvent) => void
  ): Promise<ComputeJobResult<T>>;
  cancel(jobId: string): Promise<boolean> | boolean;
  dispose(): Promise<void> | void;
}
