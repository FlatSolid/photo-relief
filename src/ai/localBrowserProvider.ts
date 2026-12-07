import { generateReliefFromImage } from '../relief/reliefEngine';
import {
  probeBrowserAiCapabilities,
  type BrowserAiCapabilities,
} from './capabilities';
import {
  probeNetworkDeviceInfo,
  type AiDownloadPlan,
  type AiDownloadPlanItem,
  type AiModelInventory,
  type AiModelInventoryItem,
  type LocalAiTaskKind,
} from './consent';
import {
  DEFAULT_AI_CACHE_NAME,
  clearModelCache,
  fetchModelWithProgress,
  getCachedUrlBytes,
  getModelCacheStats,
  isCacheApiAvailable,
} from './modelCache';
import {
  GREENLIGHT_MODELS,
  ORT_RUNTIME_SPECS,
  resolveModelUrls,
  resolveOrtRuntimeUrls,
  type AssetUrlOptions,
  type GreenlightModelId,
  type OrtRuntimeUrls,
} from './models';
import { buildClassicOrtWorkerSource } from './ortWorkerSource';
import { runTiledUpscale4x } from './tiling';
import {
  ComputeProviderError,
  type ComputeCapabilities,
  type ComputeJob,
  type ComputeJobResult,
  type ComputeProgressEvent,
  type ComputeProvider,
  type DepthEstimationJob,
  type DepthEstimationOutput,
  type ReliefMeshJob,
  type ReliefMeshOutput,
  type Upscale4xJob,
  type Upscale4xOutput,
} from './types';

export interface LocalBrowserProviderConfig extends AssetUrlOptions {
  /** Cache API bucket name (defaults to 'flatsolid-photo-relief-v1') */
  cacheName?: string;
  /** Optional custom worker factory (useful for unit testing or bundler integration) */
  workerFactory?: () => Worker;
  /**
   * Optional hard consent gate invoked BEFORE any uncached model/runtime network fetch.
   * Return `false` to abort with `CONSENT_DECLINED` and guarantee 0 network bytes fetched.
   */
  beforeDownload?: (plan: AiDownloadPlan) => Promise<boolean> | boolean;
}

let jobSeq = 1;
function makeJobId(prefix: string): string {
  return `${prefix}_${Date.now().toString(36)}_${jobSeq++}`;
}

interface WorkerPending {
  resolve: (data: Record<string, unknown>) => void;
  reject: (err: Error) => void;
}

/**
 * Browser-local ComputeProvider driving `onnxruntime-web` directly in a Classic Blob Worker.
 * Features:
 *  - Official public HuggingFace + jsDelivr defaults out-of-the-box, or self-hosted R2/S3 via `assetBaseUrl`
 *  - Dual-track WebGPU (`q4f16`, 19.1 MB) with seamless fallback to 1-thread WASM SIMD (`q8`, 27.3 MB)
 *  - Cache API persistence with ReadableStream byte progress, cancellation & cache clear
 *  - Strict single-model residency & constrained-device downsampling (mobile / iOS Safari OOM protection)
 *  - 4x tiled Real-ESRGAN super-resolution with feathered overlap blending
 */
export class LocalBrowserProvider implements ComputeProvider {
  public readonly id = 'local-browser-onnx';
  public readonly kind = 'local-browser' as const;
  private readonly config: LocalBrowserProviderConfig;
  private readonly cacheName: string;
  private readonly ortUrls: OrtRuntimeUrls;

  private probedCaps: BrowserAiCapabilities | null = null;
  private _capabilities: ComputeCapabilities;

  private worker: Worker | null = null;
  private workerBlobUrl: string | null = null;
  private nextMsgId = 1;
  private pendingWorker = new Map<number, WorkerPending>();
  private activeControllers = new Map<string, AbortController>();
  private activeLoadedModelKey: string | null = null;
  private ortRuntimeLoaded = false;
  private disposed = false;

  constructor(config: LocalBrowserProviderConfig = {}) {
    this.config = config;
    this.cacheName = config.cacheName ?? DEFAULT_AI_CACHE_NAME;
    this.ortUrls = resolveOrtRuntimeUrls(config);
    this._capabilities = {
      available: true,
      supportsDepth: true,
      supportsUpscale4x: true,
      supportsReliefMesh: true,
      preferredBackend: 'wasm-simd-q8',
      requiresNetwork: false,
      requiresAuth: false,
      maxInputSidePx: 768,
      recommendedDepthSizePx: 518,
      recommendedMeshGridPx: 300,
      isConstrainedDevice: false,
    };
  }

  public get capabilities(): ComputeCapabilities {
    return this._capabilities;
  }

  /**
   * Returns the resolved primary & fallback URLs for a model ID based on current configuration.
   */
  public getResolvedModelUrls(modelId: GreenlightModelId): {
    primaryUrl: string;
    fallbackUrl?: string;
  } {
    return resolveModelUrls(modelId, this.config);
  }

  /**
   * Returns the resolved ONNX Runtime Web 1.21.0 asset URLs.
   */
  public getResolvedOrtUrls(): OrtRuntimeUrls {
    return { ...this.ortUrls };
  }

  public async probeCapabilities(): Promise<BrowserAiCapabilities> {
    if (!this.probedCaps) {
      this.probedCaps = await probeBrowserAiCapabilities();
      this._capabilities = {
        ...this._capabilities,
        preferredBackend: this.probedCaps.preferredBackend,
        recommendedDepthSizePx: this.probedCaps.recommendedDepthSizePx,
        recommendedMeshGridPx: this.probedCaps.recommendedMeshGridPx,
        isConstrainedDevice: this.probedCaps.isConstrainedDevice,
      };
    }
    return this.probedCaps;
  }

  public async isModelCached(modelId: GreenlightModelId): Promise<boolean> {
    const bytes = await this.getModelCachedBytes(modelId);
    return bytes !== null;
  }

  public async getModelCachedBytes(modelId: GreenlightModelId): Promise<number | null> {
    const { primaryUrl, fallbackUrl } = this.getResolvedModelUrls(modelId);
    const primaryBytes = await getCachedUrlBytes(primaryUrl, this.cacheName);
    if (primaryBytes !== null) return primaryBytes;
    if (fallbackUrl && fallbackUrl !== primaryUrl) {
      return getCachedUrlBytes(fallbackUrl, this.cacheName);
    }
    return null;
  }

  /**
   * Builds a transparent, zero-network preflight download plan listing every model and
   * runtime required for the requested tasks, their exact byte sizes, cache status, and
   * device/network guidance.
   */
  public async planDownload(
    tasks: LocalAiTaskKind[],
    options?: { forceBackend?: 'webgpu-q4f16' | 'wasm-simd-q8' }
  ): Promise<AiDownloadPlan> {
    const caps = await this.probeCapabilities();
    const effectiveBackend = options?.forceBackend ?? caps.preferredBackend;
    const uniqueTasks = Array.from(new Set(tasks));
    const items: AiDownloadPlanItem[] = [];

    for (const task of uniqueTasks) {
      if (task === 'depth') {
        const modelId: GreenlightModelId =
          effectiveBackend === 'webgpu-q4f16' ? 'depth-v2-small-q4f16' : 'depth-v2-small-q8';
        const spec = GREENLIGHT_MODELS[modelId];
        const cachedBytes = await this.getModelCachedBytes(modelId);
        const cached = cachedBytes !== null;
        items.push({
          id: spec.id,
          label:
            modelId === 'depth-v2-small-q4f16'
              ? 'Depth Anything V2 Small (WebGPU q4f16)'
              : 'Depth Anything V2 Small (WASM SIMD q8)',
          kind: 'model',
          license: spec.license,
          totalBytes: cachedBytes ?? spec.expectedBytes,
          downloadBytes: cached ? 0 : spec.expectedBytes,
          cached,
          recommendedBackend: spec.recommendedBackend,
          description: spec.description,
        });
      } else if (task === 'upscale-4x') {
        const spec = GREENLIGHT_MODELS['realesr-general-x4v3'];
        const cachedBytes = await this.getModelCachedBytes('realesr-general-x4v3');
        const cached = cachedBytes !== null;
        items.push({
          id: spec.id,
          label: 'Real-ESRGAN General x4v3 (4× Upscaler)',
          kind: 'model',
          license: spec.license,
          totalBytes: cachedBytes ?? spec.expectedBytes,
          downloadBytes: cached ? 0 : spec.expectedBytes,
          cached,
          recommendedBackend: spec.recommendedBackend,
          description: spec.description,
        });
      }
    }

    const rtKey = effectiveBackend === 'webgpu-q4f16' ? 'ort-webgpu' : 'ort-wasm';
    const rtSpec = ORT_RUNTIME_SPECS[rtKey];
    const rtLoaded = this.ortRuntimeLoaded;
    items.push({
      id: rtSpec.id,
      label: 'ONNX Runtime Web',
      kind: 'runtime',
      license: rtSpec.license,
      totalBytes: rtSpec.estimatedTransferBytes,
      downloadBytes: rtLoaded ? 0 : rtSpec.estimatedTransferBytes,
      cached: rtLoaded,
      recommendedBackend: rtSpec.recommendedBackend,
      description: rtSpec.description,
    });

    const totalDownloadBytes = items.reduce((acc, it) => acc + it.downloadBytes, 0);
    const totalAssetBytes = items.reduce((acc, it) => acc + it.totalBytes, 0);
    const allModelsCached = items
      .filter((it) => it.kind === 'model')
      .every((it) => it.cached);
    const allCached = totalDownloadBytes === 0 || allModelsCached;

    const taskLabel =
      uniqueTasks.length > 1
        ? 'AI 3D Depth + 4× Super-Resolution'
        : uniqueTasks[0] === 'upscale-4x'
          ? 'AI 4× Super-Resolution'
          : 'Local AI 3D Depth';

    return {
      tasks: uniqueTasks,
      taskLabel,
      items,
      totalDownloadBytes: allModelsCached ? 0 : totalDownloadBytes,
      totalAssetBytes,
      allCached,
      networkDevice: probeNetworkDeviceInfo(caps),
    };
  }

  /**
   * Inspects all local AI models and runtime cache usage via Cache API (0 network requests).
   */
  public async getModelInventory(): Promise<AiModelInventory> {
    const caps = await this.probeCapabilities();
    const isWebGpu = caps.preferredBackend === 'webgpu-q4f16';
    const modelOrder: GreenlightModelId[] = [
      'depth-v2-small-q4f16',
      'depth-v2-small-q8',
      'realesr-general-x4v3',
    ];

    const items: AiModelInventoryItem[] = [];
    let totalCachedBytes = 0;
    let cachedModelCount = 0;

    for (const modelId of modelOrder) {
      const spec = GREENLIGHT_MODELS[modelId];
      const cachedBytes = await this.getModelCachedBytes(modelId);
      const cached = cachedBytes !== null;
      if (cached) {
        totalCachedBytes += cachedBytes;
        cachedModelCount++;
      }

      let hardwareFit: AiModelInventoryItem['hardwareFit'] = 'optional';
      let hardwareFitLabel = 'Optional 4× Detail';
      let label = 'Real-ESRGAN General x4v3 (4× Upscaler)';
      if (modelId === 'depth-v2-small-q4f16') {
        label = 'Depth Anything V2 Small (WebGPU q4f16)';
        hardwareFit = isWebGpu ? 'active-recommended' : 'fallback';
        hardwareFitLabel = isWebGpu ? 'Recommended for your GPU' : 'Requires WebGPU f16';
      } else if (modelId === 'depth-v2-small-q8') {
        label = 'Depth Anything V2 Small (WASM SIMD q8)';
        hardwareFit = !isWebGpu ? 'active-recommended' : 'fallback';
        hardwareFitLabel = !isWebGpu ? 'Active for this device' : 'CPU Fallback';
      }

      items.push({
        id: modelId,
        label,
        kind: 'model',
        task: spec.task,
        license: spec.license,
        expectedBytes: spec.expectedBytes,
        cached,
        cachedBytes: cachedBytes ?? 0,
        hardwareFit,
        hardwareFitLabel,
        description: spec.description,
      });
    }

    const rtSpec = ORT_RUNTIME_SPECS[isWebGpu ? 'ort-webgpu' : 'ort-wasm'];
    items.push({
      id: 'ort-runtime',
      label: rtSpec.label,
      kind: 'runtime',
      task: 'runtime',
      license: rtSpec.license,
      expectedBytes: rtSpec.estimatedTransferBytes,
      cached: this.ortRuntimeLoaded,
      cachedBytes: 0,
      hardwareFit: 'active-recommended',
      hardwareFitLabel: this.ortRuntimeLoaded ? 'Loaded in session' : 'Loaded on demand',
      description: rtSpec.description,
    });

    return {
      items,
      totalCachedBytes,
      cachedModelCount,
      totalModelCount: modelOrder.length,
      cacheApiAvailable: isCacheApiAvailable(),
      preferredBackend: caps.preferredBackend,
    };
  }

  public getCacheStats() {
    return getModelCacheStats(this.cacheName);
  }

  public async clearCache(): Promise<boolean> {
    await this.releaseLoadedModel();
    this.ortRuntimeLoaded = false;
    return clearModelCache(this.cacheName);
  }

  private ensureWorker(): Worker {
    if (this.disposed) {
      throw new ComputeProviderError('WORKER_ERROR', 'LocalBrowserProvider has been disposed.', {
        recoverable: false,
      });
    }
    if (this.worker) return this.worker;

    let w: Worker;
    if (this.config.workerFactory) {
      w = this.config.workerFactory();
    } else {
      const src = buildClassicOrtWorkerSource();
      const blob = new Blob([src], { type: 'application/javascript' });
      this.workerBlobUrl = URL.createObjectURL(blob);
      // Classic Blob Worker (NO type: 'module') for Chrome/Firefox/Safari compatibility
      w = new Worker(this.workerBlobUrl);
    }

    w.onmessage = (ev: MessageEvent<Record<string, unknown>>) => {
      const data = ev.data;
      const id = Number(data?.id);
      const pending = this.pendingWorker.get(id);
      if (!pending) return;
      this.pendingWorker.delete(id);
      if (data.type === 'error') {
        pending.reject(
          new ComputeProviderError('WORKER_ERROR', String(data.message || 'ONNX worker failed.'))
        );
      } else {
        pending.resolve(data);
      }
    };
    w.onerror = (ev: ErrorEvent) => {
      const err = new ComputeProviderError(
        'WORKER_ERROR',
        ev.message || 'ONNX Classic Blob Worker crashed.'
      );
      for (const p of this.pendingWorker.values()) p.reject(err);
      this.pendingWorker.clear();
      this.activeLoadedModelKey = null;
    };

    this.worker = w;
    return w;
  }

  private postToWorker(
    payload: Record<string, unknown>,
    transfer: Transferable[] = [],
    signal?: AbortSignal
  ): Promise<Record<string, unknown>> {
    if (signal?.aborted) {
      return Promise.reject(
        new ComputeProviderError('ABORTED', 'Compute job cancelled.', { recoverable: true })
      );
    }
    const worker = this.ensureWorker();
    const id = this.nextMsgId++;
    return new Promise((resolve, reject) => {
      const onAbort = () => {
        if (this.pendingWorker.has(id)) {
          this.pendingWorker.delete(id);
          reject(
            new ComputeProviderError('ABORTED', 'Compute job cancelled.', { recoverable: true })
          );
        }
      };
      if (signal) {
        signal.addEventListener('abort', onAbort, { once: true });
      }
      this.pendingWorker.set(id, {
        resolve: (data) => {
          signal?.removeEventListener('abort', onAbort);
          resolve(data);
        },
        reject: (err) => {
          signal?.removeEventListener('abort', onAbort);
          reject(err);
        },
      });
      worker.postMessage({ ...payload, id }, transfer);
    });
  }

  public async releaseLoadedModel(): Promise<void> {
    if (!this.worker || !this.activeLoadedModelKey) return;
    try {
      await this.postToWorker({ type: 'release' });
    } catch {
      // ignore if worker already terminated
    } finally {
      this.activeLoadedModelKey = null;
    }
  }

  private async loadModelSession(
    modelId: GreenlightModelId,
    executionProviders: Array<'webgpu' | 'wasm'>,
    jobId: string,
    signal: AbortSignal,
    onProgress?: (ev: ComputeProgressEvent) => void
  ): Promise<{ cached: boolean; downloadMs: number }> {
    const spec = GREENLIGHT_MODELS[modelId];
    const backendTag = executionProviders[0] === 'webgpu' ? 'webgpu-q4f16' : 'wasm-simd-q8';
    const sessionKey = `${modelId}:${executionProviders.join(',')}`;

    if (this.activeLoadedModelKey === sessionKey) {
      onProgress?.({
        jobId,
        phase: 'warming-up',
        percent: 70,
        backend: backendTag,
        cached: true,
        detail: `Reusing loaded ${spec.id} session`,
      });
      return { cached: true, downloadMs: 0 };
    }

    const { primaryUrl, fallbackUrl } = this.getResolvedModelUrls(modelId);

    onProgress?.({
      jobId,
      phase: 'probing-cache',
      percent: 5,
      backend: backendTag,
      detail: `Checking local browser cache for ${spec.fileName}`,
    });

    // Hard consent guard: if model is NOT cached locally, ask beforeDownload gate BEFORE any fetch
    const alreadyCached = await this.isModelCached(modelId);
    if (!alreadyCached && this.config.beforeDownload) {
      const taskKind: LocalAiTaskKind = spec.task === 'upscale-4x' ? 'upscale-4x' : 'depth';
      const plan = await this.planDownload([taskKind], { forceBackend: backendTag });
      const approved = await this.config.beforeDownload(plan);
      if (!approved) {
        throw new ComputeProviderError(
          'CONSENT_DECLINED',
          'Local AI model download was cancelled before fetching any files.',
          { recoverable: true }
        );
      }
    }

    const fetched = await fetchModelWithProgress(primaryUrl, {
      cacheName: this.cacheName,
      fallbackUrl,
      expectedBytes: spec.expectedBytes,
      signal,
      onProgress: (p) => {
        onProgress?.({
          jobId,
          phase: p.cached ? 'warming-up' : 'downloading',
          percent: p.cached ? 60 : Math.max(8, Math.round(8 + p.percent * 0.55)),
          downloadedBytes: p.downloadedBytes,
          totalBytes: p.totalBytes,
          bytesPerSec: p.bytesPerSec,
          etaSeconds: p.etaSeconds,
          backend: backendTag,
          cached: p.cached,
          detail: p.cached
            ? `Loaded ${spec.fileName} from local browser cache`
            : `Downloading ${spec.fileName} (${(p.downloadedBytes / 1_000_000).toFixed(1)} / ${(p.totalBytes / 1_000_000).toFixed(1)} MB)`,
        });
      },
    });

    if (signal.aborted) {
      throw new ComputeProviderError('ABORTED', 'Cancelled before ONNX session creation.');
    }

    onProgress?.({
      jobId,
      phase: 'warming-up',
      percent: 68,
      backend: backendTag,
      cached: fetched.cached,
      detail:
        executionProviders[0] === 'webgpu'
          ? 'Preparing local WebGPU engine (first run takes 1–3s)…'
          : 'Preparing local WASM SIMD engine (first run takes 1–3s)…',
    });

    const useWebGpu = executionProviders[0] === 'webgpu';
    const ortConfig = {
      ortScriptUrl: useWebGpu ? this.ortUrls.ortWebgpuScriptUrl : this.ortUrls.ortWasmScriptUrl,
      wasmPaths: useWebGpu
        ? { wasm: this.ortUrls.jsepWasmUrl, mjs: this.ortUrls.jsepMjsUrl }
        : { wasm: this.ortUrls.pureWasmUrl, mjs: this.ortUrls.pureMjsUrl },
    };

    const transferBuf = fetched.buffer.slice(0);
    await this.postToWorker(
      {
        type: 'init-session',
        modelKey: sessionKey,
        modelBuffer: transferBuf,
        executionProviders,
        ortConfig,
      },
      [transferBuf],
      signal
    );

    this.activeLoadedModelKey = sessionKey;
    this.ortRuntimeLoaded = true;
    return { cached: fetched.cached, downloadMs: fetched.downloadMs };
  }

  private async runDepthJob(
    job: DepthEstimationJob,
    jobId: string,
    signal: AbortSignal,
    onProgress?: (ev: ComputeProgressEvent) => void
  ): Promise<DepthEstimationOutput> {
    const t0 = performance.now();
    const caps = await this.probeCapabilities();
    const warnings: string[] = [];

    const inputSizePx =
      Math.round((job.inputSizePx ?? caps.recommendedDepthSizePx) / 14) * 14 || 392;

    const tryTrack = async (
      track: 'webgpu-q4f16' | 'wasm-simd-q8'
    ): Promise<DepthEstimationOutput> => {
      const modelId = track === 'webgpu-q4f16' ? 'depth-v2-small-q4f16' : 'depth-v2-small-q8';
      const eps: Array<'webgpu' | 'wasm'> = track === 'webgpu-q4f16' ? ['webgpu', 'wasm'] : ['wasm'];
      const loadRes = await this.loadModelSession(modelId, eps, jobId, signal, onProgress);

      onProgress?.({
        jobId,
        phase: 'inferring',
        percent: 80,
        backend: track,
        cached: loadRes.cached,
        detail: `Running ${modelId} (${inputSizePx}px)…`,
      });

      const inferT0 = performance.now();
      const rgbaCopy = new Uint8Array(job.rgba.byteLength);
      rgbaCopy.set(job.rgba);

      const res = await this.postToWorker(
        {
          type: 'run-depth',
          rgbaBuffer: rgbaCopy.buffer,
          width: job.width,
          height: job.height,
          inputSizePx,
        },
        [rgbaCopy.buffer],
        signal
      );

      const depthField = new Float32Array(res.depthBuffer as ArrayBuffer);
      const inferenceMs = performance.now() - inferT0;

      onProgress?.({
        jobId,
        phase: 'ready',
        percent: 100,
        backend: track,
        cached: loadRes.cached,
        detail: `Depth estimated in ${Math.round(inferenceMs)} ms`,
      });

      return {
        jobId,
        kind: 'depth-estimation',
        depthField,
        width: Number(res.width),
        height: Number(res.height),
        backend: track,
        modelId,
        cached: loadRes.cached,
        downloadMs: loadRes.downloadMs,
        inferenceMs,
        totalMs: performance.now() - t0,
        fallbackUsed: false,
        warnings,
      };
    };

    const primaryTrack = job.forceBackend ?? caps.preferredBackend;
    try {
      return await tryTrack(primaryTrack);
    } catch (err) {
      if (
        err instanceof ComputeProviderError &&
        (err.code === 'ABORTED' || err.code === 'CONSENT_DECLINED')
      ) {
        throw err;
      }
      // Seamless automatic fallback: WebGPU q4f16 -> single-threaded WASM SIMD q8
      if (primaryTrack === 'webgpu-q4f16' && !job.forceBackend) {
        warnings.push(
          `WebGPU q4f16 unavailable (${err instanceof Error ? err.message : String(err)}); automatically fell back to single-threaded WASM SIMD q8.`
        );
        const fb = await tryTrack('wasm-simd-q8');
        return { ...fb, fallbackUsed: true, warnings };
      }
      throw err;
    }
  }

  private async runUpscaleJob(
    job: Upscale4xJob,
    jobId: string,
    signal: AbortSignal,
    onProgress?: (ev: ComputeProgressEvent) => void
  ): Promise<Upscale4xOutput> {
    const t0 = performance.now();
    const caps = await this.probeCapabilities();
    const modelId = 'realesr-general-x4v3' as const;
    const tileSizePx = job.tileSizePx ?? caps.recommendedTileSizePx;
    const overlapPx = job.overlapPx ?? 16;

    const loadRes = await this.loadModelSession(modelId, ['wasm'], jobId, signal, onProgress);

    const inferT0 = performance.now();
    const tiled = await runTiledUpscale4x(
      job.rgba,
      job.width,
      job.height,
      async ({ chwRgb, tileWidth, tileHeight }) => {
        const copy = new Float32Array(chwRgb);
        const res = await this.postToWorker(
          {
            type: 'run-upscale-tile',
            chwBuffer: copy.buffer,
            tileWidth,
            tileHeight,
          },
          [copy.buffer],
          signal
        );
        return new Float32Array(res.chwBuffer as ArrayBuffer);
      },
      {
        tileSizePx,
        overlapPx,
        signal,
        onTileProgress: (tileIndex, tileCount) => {
          const pct = Math.min(98, Math.round(70 + (tileIndex / Math.max(1, tileCount)) * 28));
          onProgress?.({
            jobId,
            phase: 'tiling',
            percent: pct,
            backend: 'wasm-simd-q8',
            cached: loadRes.cached,
            tileIndex,
            tileCount,
            detail: `AI 4× Upscaling tile ${tileIndex}/${tileCount}…`,
          });
        },
      }
    );

    const inferenceMs = performance.now() - inferT0;
    onProgress?.({
      jobId,
      phase: 'ready',
      percent: 100,
      backend: 'wasm-simd-q8',
      cached: loadRes.cached,
      tileIndex: tiled.tileCount,
      tileCount: tiled.tileCount,
      detail: `Upscaled 4× to ${tiled.width}×${tiled.height} in ${Math.round(inferenceMs)} ms`,
    });

    return {
      jobId,
      kind: 'upscale-4x',
      rgba: tiled.rgba,
      width: tiled.width,
      height: tiled.height,
      scaleFactor: 4,
      tileCount: tiled.tileCount,
      backend: 'wasm-simd-q8',
      modelId,
      cached: loadRes.cached,
      downloadMs: loadRes.downloadMs,
      inferenceMs,
      totalMs: performance.now() - t0,
    };
  }

  private async runReliefMeshJob(
    job: ReliefMeshJob,
    jobId: string,
    onProgress?: (ev: ComputeProgressEvent) => void
  ): Promise<ReliefMeshOutput> {
    const caps = await this.probeCapabilities();
    onProgress?.({
      jobId,
      phase: 'meshing',
      percent: 50,
      backend: caps.preferredBackend,
      detail: 'Running Float32 Poisson relief solver & building watertight mesh…',
    });

    const result = generateReliefFromImage(
      {
        rgba: job.rgba,
        width: job.width,
        height: job.height,
        depthField: job.depthField,
        depthWidth: job.depthWidth,
        depthHeight: job.depthHeight,
      },
      {
        ...job.reliefOptions,
        gridResolution: job.reliefOptions.gridResolution ?? caps.recommendedMeshGridPx,
      }
    );

    onProgress?.({
      jobId,
      phase: 'ready',
      percent: 100,
      backend: caps.preferredBackend,
      detail: `Built ${result.verifiedMetrics.triangleCount.toLocaleString()} watertight tris`,
    });

    return {
      jobId,
      kind: 'relief-mesh',
      result,
      backend: caps.preferredBackend,
    };
  }

  public async submit<T extends ComputeJob>(
    job: T,
    onProgress?: (progress: ComputeProgressEvent) => void
  ): Promise<ComputeJobResult<T>> {
    const jobId = job.id || makeJobId(job.kind);
    const controller = new AbortController();
    this.activeControllers.set(jobId, controller);

    try {
      if (job.kind === 'depth-estimation') {
        return (await this.runDepthJob(
          job,
          jobId,
          controller.signal,
          onProgress
        )) as ComputeJobResult<T>;
      }
      if (job.kind === 'upscale-4x') {
        return (await this.runUpscaleJob(
          job,
          jobId,
          controller.signal,
          onProgress
        )) as ComputeJobResult<T>;
      }
      if (job.kind === 'relief-mesh') {
        return (await this.runReliefMeshJob(job, jobId, onProgress)) as ComputeJobResult<T>;
      }
      throw new ComputeProviderError(
        'UNSUPPORTED_JOB',
        `Unsupported compute job kind: ${String((job as { kind?: unknown }).kind)}.`,
        { recoverable: false }
      );
    } catch (err) {
      if (
        err instanceof ComputeProviderError &&
        (err.code === 'ABORTED' || err.code === 'CONSENT_DECLINED')
      ) {
        onProgress?.({
          jobId,
          phase: 'cancelled',
          percent: 0,
          detail: err.code === 'CONSENT_DECLINED' ? 'Download declined' : 'Cancelled',
        });
      } else {
        onProgress?.({
          jobId,
          phase: 'error',
          percent: 0,
          detail: err instanceof Error ? err.message : String(err),
        });
      }
      throw err;
    } finally {
      this.activeControllers.delete(jobId);
    }
  }

  public cancel(jobId: string): boolean {
    const ctrl = this.activeControllers.get(jobId);
    if (!ctrl) return false;
    ctrl.abort();
    this.activeControllers.delete(jobId);
    return true;
  }

  public async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    for (const ctrl of this.activeControllers.values()) {
      ctrl.abort();
    }
    this.activeControllers.clear();

    if (this.worker) {
      try {
        await this.releaseLoadedModel();
      } catch {
        // ignore
      }
      this.worker.terminate();
      this.worker = null;
    }
    if (this.workerBlobUrl) {
      URL.revokeObjectURL(this.workerBlobUrl);
      this.workerBlobUrl = null;
    }
    for (const p of this.pendingWorker.values()) {
      p.reject(new ComputeProviderError('ABORTED', 'Provider disposed.'));
    }
    this.pendingWorker.clear();
  }
}

export function createLocalBrowserProvider(
  config: LocalBrowserProviderConfig = {}
): LocalBrowserProvider {
  return new LocalBrowserProvider(config);
}
