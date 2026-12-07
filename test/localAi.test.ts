import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  DEFAULT_ORT_CDN_BASE_URL,
  GREENLIGHT_MODELS,
  ORT_RUNTIME_ASSETS,
  buildClassicOrtWorkerSource,
  computeTileGrid,
  createAiConsentManager,
  createLocalBrowserProvider,
  fetchModelWithProgress,
  formatAssetSizeMb,
  probeBrowserAiCapabilities,
  resolveModelUrls,
  resolveOrtRuntimeUrls,
  runTiledUpscale4x,
  type ComputeProgressEvent,
  type StorageLike,
} from '../src/index';

class MockWorker {
  public onmessage: ((ev: MessageEvent) => void) | null = null;
  public onerror: ((ev: ErrorEvent) => void) | null = null;
  public readonly receivedMessages: Array<Record<string, unknown>> = [];
  public failWebGpuInit = false;
  public terminated = false;

  public postMessage(msg: Record<string, unknown>): void {
    this.receivedMessages.push(msg);
    const id = msg.id;
    const type = msg.type;

    queueMicrotask(() => {
      if (this.terminated || !this.onmessage) return;
      if (type === 'init-session') {
        const eps = (msg.executionProviders as string[]) || [];
        if (this.failWebGpuInit && eps[0] === 'webgpu') {
          this.onmessage({
            data: { id, type: 'error', message: 'WebGPU DeviceLost / OutOfMemory simulated' },
          } as MessageEvent);
          return;
        }
        this.onmessage({
          data: { id, type: 'session-ready', modelKey: msg.modelKey, reused: false },
        } as MessageEvent);
        return;
      }
      if (type === 'run-depth') {
        const w = 28;
        const h = 28;
        const depth = new Float32Array(w * h);
        for (let y = 0; y < h; y++) {
          for (let x = 0; x < w; x++) {
            const dx = (x / (w - 1)) * 2 - 1;
            const dy = (y / (h - 1)) * 2 - 1;
            depth[y * w + x] = Math.max(0.1, 1.5 - Math.hypot(dx, dy));
          }
        }
        this.onmessage({
          data: { id, type: 'depth-result', depthBuffer: depth.buffer, width: w, height: h },
        } as MessageEvent);
        return;
      }
      if (type === 'run-upscale-tile') {
        const tw = Number(msg.tileWidth);
        const th = Number(msg.tileHeight);
        const src = new Float32Array(msg.chwBuffer as ArrayBuffer);
        const outW = tw * 4;
        const outH = th * 4;
        const out = new Float32Array(3 * outW * outH);
        const inPlane = tw * th;
        const outPlane = outW * outH;
        for (let c = 0; c < 3; c++) {
          for (let y = 0; y < outH; y++) {
            const sy = Math.min(th - 1, Math.floor(y / 4));
            for (let x = 0; x < outW; x++) {
              const sx = Math.min(tw - 1, Math.floor(x / 4));
              out[c * outPlane + y * outW + x] = src[c * inPlane + sy * tw + sx];
            }
          }
        }
        this.onmessage({
          data: { id, type: 'upscale-tile-result', chwBuffer: out.buffer },
        } as MessageEvent);
        return;
      }
      if (type === 'release') {
        this.onmessage({ data: { id, type: 'released' } } as MessageEvent);
      }
    });
  }

  public terminate(): void {
    this.terminated = true;
  }
}

function createMockCacheStorage(): CacheStorage {
  const buckets = new Map<string, Map<string, ArrayBuffer>>();
  return {
    open: async (name: string) => {
      if (!buckets.has(name)) buckets.set(name, new Map());
      const store = buckets.get(name)!;
      return {
        match: async (req: RequestInfo | URL) => {
          const key = typeof req === 'string' ? req : req instanceof URL ? req.href : req.url;
          const buf = store.get(key);
          if (!buf) return undefined;
          return new Response(buf.slice(0), {
            status: 200,
            headers: { 'Content-Length': String(buf.byteLength) },
          });
        },
        put: async (req: RequestInfo | URL, res: Response) => {
          const key = typeof req === 'string' ? req : req instanceof URL ? req.href : req.url;
          store.set(key, await res.arrayBuffer());
        },
        keys: async () => Array.from(store.keys()).map((url) => ({ url }) as Request),
      } as unknown as Cache;
    },
    delete: async (name: string) => buckets.delete(name),
    has: async (name: string) => buckets.has(name),
    keys: async () => Array.from(buckets.keys()),
    match: async () => undefined,
  } as unknown as CacheStorage;
}

describe('@flatsolid/photo-relief: LocalBrowserProvider, ONNX Classic Worker, Cache API & 4x Tiling', () => {
  const origFetch = globalThis.fetch;
  const origCaches = (globalThis as unknown as { caches?: CacheStorage }).caches;

  afterEach(() => {
    globalThis.fetch = origFetch;
    if (origCaches !== undefined) {
      (globalThis as unknown as { caches?: CacheStorage }).caches = origCaches;
    } else {
      delete (globalThis as unknown as { caches?: CacheStorage }).caches;
    }
    vi.restoreAllMocks();
  });

  it('resolves official public HuggingFace & jsDelivr defaults and supports custom assetBaseUrl', () => {
    const defDepth = resolveModelUrls('depth-v2-small-q4f16');
    expect(defDepth.primaryUrl).toMatch(/^https:\/\/huggingface\.co\/onnx-community\/depth-anything-v2-small\//);
    expect(defDepth.fallbackUrl).toMatch(/^https:\/\/hf-mirror\.com\//);

    const defOrt = resolveOrtRuntimeUrls();
    expect(defOrt.ortWebgpuScriptUrl).toBe(`${DEFAULT_ORT_CDN_BASE_URL}ort.webgpu.min.js`);
    expect(defOrt.pureWasmUrl).toBe(`${DEFAULT_ORT_CDN_BASE_URL}ort-wasm-simd-threaded.wasm`);

    const customDepth = resolveModelUrls('depth-v2-small-q8', {
      assetBaseUrl: 'https://r2.example.com/v1',
    });
    expect(customDepth.primaryUrl).toBe('https://r2.example.com/v1/depth-anything-v2-small-q8.onnx');
    expect(customDepth.fallbackUrl).toMatch(/^https:\/\/huggingface\.co\//);

    const customOrt = resolveOrtRuntimeUrls({ assetBaseUrl: 'https://r2.example.com/v1' });
    expect(customOrt.ortWasmScriptUrl).toBe('https://r2.example.com/v1/ort/1.21.0/ort.wasm.min.js');
    expect(ORT_RUNTIME_ASSETS.length).toBe(6);
  });

  it('enforces Classic Blob Worker invariants and strictly commercial-safe greenlight models', () => {
    const src = buildClassicOrtWorkerSource();
    expect(src).toContain('importScripts(cfg.ortScriptUrl)');
    expect(src).toContain('self.ort.env.wasm.numThreads = 1');
    expect(src).toContain('self.ort.env.wasm.proxy = false');
    expect(src).toContain('self.ort.env.wasm.wasmPaths = cfg.wasmPaths');
    expect(src).toContain('releaseActiveSession');
    expect(src).toContain('.dispose()');
    expect(src).not.toMatch(/\bimport\s*\(/);

    const specs = Object.values(GREENLIGHT_MODELS);
    expect(specs.length).toBe(3);
    for (const s of specs) {
      expect(['Apache-2.0', 'BSD-3-Clause']).toContain(s.license);
      expect(s.id).not.toMatch(/base|large|giant/i);
      expect(s.sha256).toMatch(/^[a-f0-9]{64}$/);
      expect(s.expectedBytes).toBeGreaterThan(1_000_000);
      expect(s.externalInitializers).toBe(0);
    }
    expect(GREENLIGHT_MODELS['depth-v2-small-q4f16'].inputName).toBe('pixel_values');
    expect(GREENLIGHT_MODELS['depth-v2-small-q4f16'].outputName).toBe('predicted_depth');
    expect(GREENLIGHT_MODELS['depth-v2-small-q8'].inputName).toBe('pixel_values');
    expect(GREENLIGHT_MODELS['depth-v2-small-q8'].outputName).toBe('predicted_depth');
    expect(GREENLIGHT_MODELS['realesr-general-x4v3'].inputName).toBe('input');
    expect(GREENLIGHT_MODELS['realesr-general-x4v3'].outputName).toBe('output');
  });

  it('executes 4x tiled super-resolution with smooth overlap feathering (zero tile seams)', async () => {
    const w = 180;
    const h = 150;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        rgba[idx] = Math.round((x / (w - 1)) * 220 + 15);
        rgba[idx + 1] = Math.round((y / (h - 1)) * 220 + 15);
        rgba[idx + 2] = 128;
        rgba[idx + 3] = 255;
      }
    }

    const plan = computeTileGrid(w, h, 96, 16);
    expect(plan.length).toBeGreaterThanOrEqual(4);

    const progressSteps: Array<[number, number]> = [];
    const res = await runTiledUpscale4x(
      rgba,
      w,
      h,
      ({ chwRgb, tileWidth, tileHeight }) => {
        const outW = tileWidth * 4;
        const outH = tileHeight * 4;
        const out = new Float32Array(3 * outW * outH);
        const inPlane = tileWidth * tileHeight;
        const outPlane = outW * outH;
        for (let c = 0; c < 3; c++) {
          for (let y = 0; y < outH; y++) {
            const sy = Math.min(tileHeight - 1, y / 4);
            const y0 = Math.floor(sy);
            const y1 = Math.min(tileHeight - 1, y0 + 1);
            const fy = sy - y0;
            for (let x = 0; x < outW; x++) {
              const sx = Math.min(tileWidth - 1, x / 4);
              const x0 = Math.floor(sx);
              const x1 = Math.min(tileWidth - 1, x0 + 1);
              const fx = sx - x0;
              const v00 = chwRgb[c * inPlane + y0 * tileWidth + x0];
              const v10 = chwRgb[c * inPlane + y0 * tileWidth + x1];
              const v01 = chwRgb[c * inPlane + y1 * tileWidth + x0];
              const v11 = chwRgb[c * inPlane + y1 * tileWidth + x1];
              out[c * outPlane + y * outW + x] =
                (v00 + (v10 - v00) * fx) * (1 - fy) + (v01 + (v11 - v01) * fx) * fy;
            }
          }
        }
        return out;
      },
      {
        tileSizePx: 96,
        overlapPx: 16,
        onTileProgress: (i, n) => progressSteps.push([i, n]),
      }
    );

    expect(res.width).toBe(w * 4);
    expect(res.height).toBe(h * 4);
    expect(res.tileCount).toBe(plan.length);
    expect(progressSteps.length).toBe(plan.length);

    let maxAdjJump = 0;
    const midY = Math.floor(res.height / 2);
    for (let x = 1; x < res.width; x++) {
      const a = res.rgba[(midY * res.width + x - 1) * 4];
      const b = res.rgba[(midY * res.width + x) * 4];
      maxAdjJump = Math.max(maxAdjJump, Math.abs(b - a));
    }
    expect(maxAdjJump).toBeLessThanOrEqual(3);
  });

  it('streams model bytes with progress, persists in Cache API, and supports cache eviction', async () => {
    (globalThis as unknown as { caches: CacheStorage }).caches = createMockCacheStorage();
    const payload = new Uint8Array(64 * 1024).fill(42);
    let fetchCalls = 0;

    globalThis.fetch = (async () => {
      fetchCalls++;
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(payload.subarray(0, 32 * 1024));
          controller.enqueue(payload.subarray(32 * 1024));
          controller.close();
        },
      });
      return new Response(stream, {
        status: 200,
        headers: {
          'Content-Type': 'application/octet-stream',
          'Content-Length': String(payload.byteLength),
        },
      });
    }) as typeof fetch;

    const progressEvents: number[] = [];
    const first = await fetchModelWithProgress('https://cdn.example.test/v1/model.onnx', {
      cacheName: 'test-ai-cache',
      onProgress: (p) => progressEvents.push(p.percent),
    });

    expect(first.cached).toBe(false);
    expect(first.bytes).toBe(payload.byteLength);
    expect(fetchCalls).toBe(1);
    expect(progressEvents[progressEvents.length - 1]).toBe(100);

    const second = await fetchModelWithProgress('https://cdn.example.test/v1/model.onnx', {
      cacheName: 'test-ai-cache',
    });
    expect(second.cached).toBe(true);
    expect(second.bytes).toBe(payload.byteLength);
    expect(fetchCalls).toBe(1);
  });

  it('runs LocalBrowserProvider with zero-config defaults, WebGPU->WASM fallback, 4x upscale & watertight relief mesh', async () => {
    (globalThis as unknown as { caches: CacheStorage }).caches = createMockCacheStorage();
    const mockWorker = new MockWorker();
    mockWorker.failWebGpuInit = true;

    const origGpu = (navigator as unknown as { gpu?: unknown }).gpu;
    Object.defineProperty(navigator, 'gpu', {
      configurable: true,
      value: {
        requestAdapter: async () => ({
          features: new Set(['shader-f16']),
        }),
      },
    });

    const dummyOnnx = new Uint8Array(4096).fill(7);
    globalThis.fetch = (async () =>
      new Response(dummyOnnx, {
        status: 200,
        headers: { 'Content-Length': String(dummyOnnx.byteLength) },
      })) as typeof fetch;

    const provider = createLocalBrowserProvider({
      cacheName: 'test-provider-cache',
      workerFactory: () => mockWorker as unknown as Worker,
    });

    try {
      const caps = await provider.probeCapabilities();
      expect(caps.preferredBackend).toBe('webgpu-q4f16');

      const rgba = new Uint8ClampedArray(64 * 48 * 4).fill(180);
      const events: ComputeProgressEvent[] = [];

      const depthRes = await provider.submit(
        { kind: 'depth-estimation', rgba, width: 64, height: 48 },
        (ev) => events.push(ev)
      );
      expect(depthRes.fallbackUsed).toBe(true);
      expect(depthRes.backend).toBe('wasm-simd-q8');
      expect(depthRes.modelId).toBe('depth-v2-small-q8');
      expect(depthRes.depthField.length).toBe(28 * 28);
      expect(events.some((e) => e.phase === 'ready')).toBe(true);

      const upRes = await provider.submit({
        kind: 'upscale-4x',
        rgba,
        width: 64,
        height: 48,
        tileSizePx: 32,
        overlapPx: 6,
      });
      expect(upRes.width).toBe(256);
      expect(upRes.height).toBe(192);
      expect(upRes.scaleFactor).toBe(4);
      expect(upRes.tileCount).toBeGreaterThanOrEqual(4);

      const meshRes = await provider.submit({
        kind: 'relief-mesh',
        rgba,
        width: 64,
        height: 48,
        depthField: depthRes.depthField,
        depthWidth: depthRes.width,
        depthHeight: depthRes.height,
        reliefOptions: {
          mode: 'poisson-relief',
          widthMm: 80,
          gridResolution: 48,
        },
      });
      expect(meshRes.result.verifiedMetrics.isWatertight).toBe(true);
      expect(meshRes.result.verifiedMetrics.boundaryEdges).toBe(0);
      expect(meshRes.result.verifiedMetrics.nonManifoldEdges).toBe(0);
      expect(meshRes.result.stl).toBeInstanceOf(Uint8Array);

      const statsBefore = await provider.getCacheStats();
      expect(statsBefore.entries).toBeGreaterThanOrEqual(2);
      await provider.clearCache();
      const statsAfter = await provider.getCacheStats();
      expect(statsAfter.entries).toBe(0);
    } finally {
      await provider.dispose();
      Object.defineProperty(navigator, 'gpu', { configurable: true, value: origGpu });
    }
  });

  it('probes constrained device caps cleanly without throwing in headless env', async () => {
    const caps = await probeBrowserAiCapabilities();
    expect(caps.recommendedDepthSizePx % 14).toBe(0);
    expect([392, 518]).toContain(caps.recommendedDepthSizePx);
  });

  it('enforces AI Consent state machine (ask / allow-once / always-allow / revoke) with strictly 0 network bytes before consent', async () => {
    (globalThis as unknown as { caches: CacheStorage }).caches = createMockCacheStorage();
    const store = new Map<string, string>();
    const mockStorage: StorageLike = {
      getItem: (k) => store.get(k) ?? null,
      setItem: (k, v) => {
        store.set(k, v);
      },
      removeItem: (k) => {
        store.delete(k);
      },
    };

    const consent = createAiConsentManager({
      storageKey: 'test_ai_consent_v1',
      storage: mockStorage,
    });

    expect(consent.getMode()).toBe('ask');

    let fetchCount = 0;
    const dummyOnnx = new Uint8Array(2048).fill(9);
    globalThis.fetch = (async () => {
      fetchCount++;
      return new Response(dummyOnnx, {
        status: 200,
        headers: { 'Content-Length': String(dummyOnnx.byteLength) },
      });
    }) as typeof fetch;

    const mockWorker = new MockWorker();
    const provider = createLocalBrowserProvider({
      assetBaseUrl: 'https://models.example.test/v1/',
      cacheName: 'test-consent-cache',
      workerFactory: () => mockWorker as unknown as Worker,
      beforeDownload: (plan) => {
        const uncached = plan.items.filter((i) => !i.cached).map((i) => i.id);
        return consent.consumeAuthorization(uncached);
      },
    });

    try {
      const multiPlan = await provider.planDownload(['depth', 'upscale-4x']);
      expect(fetchCount).toBe(0);
      expect(multiPlan.allCached).toBe(false);
      expect(multiPlan.items.length).toBe(3);
      expect(multiPlan.totalDownloadBytes).toBeGreaterThan(25_000_000);
      expect(formatAssetSizeMb(multiPlan.totalDownloadBytes)).toMatch(/MB$/);
      expect(consent.needsConsent(multiPlan)).toBe(true);

      const rgba = new Uint8ClampedArray(32 * 32 * 4).fill(120);
      await expect(
        provider.submit({ kind: 'depth-estimation', rgba, width: 32, height: 32 })
      ).rejects.toMatchObject({ code: 'CONSENT_DECLINED' });
      expect(fetchCount).toBe(0);

      const depthPlan = await provider.planDownload(['depth']);
      expect(consent.applyDecision('cancel', depthPlan)).toBe(false);
      expect(consent.getMode()).toBe('ask');
      expect(fetchCount).toBe(0);

      expect(consent.applyDecision('allow-once', depthPlan)).toBe(true);
      expect(consent.getMode()).toBe('ask');
      expect(store.get('test_ai_consent_v1')).toBeUndefined();

      const depthRes = await provider.submit({
        kind: 'depth-estimation',
        rgba,
        width: 32,
        height: 32,
      });
      expect(depthRes.depthField.length).toBe(28 * 28);
      expect(fetchCount).toBe(1);

      const upPlan = await provider.planDownload(['upscale-4x']);
      expect(consent.needsConsent(upPlan)).toBe(true);
      await expect(
        provider.submit({ kind: 'upscale-4x', rgba, width: 32, height: 32, tileSizePx: 32 })
      ).rejects.toMatchObject({ code: 'CONSENT_DECLINED' });
      expect(fetchCount).toBe(1);

      const cachedDepthPlan = await provider.planDownload(['depth']);
      expect(cachedDepthPlan.allCached).toBe(true);
      expect(cachedDepthPlan.totalDownloadBytes).toBe(0);
      expect(consent.needsConsent(cachedDepthPlan)).toBe(false);

      const invBefore = await provider.getModelInventory();
      expect(invBefore.cachedModelCount).toBe(1);
      expect(invBefore.totalCachedBytes).toBe(dummyOnnx.byteLength);
      expect(fetchCount).toBe(1);

      expect(consent.applyDecision('always-allow', upPlan)).toBe(true);
      expect(consent.getMode()).toBe('always');
      expect(store.get('test_ai_consent_v1')).toBe('always');
      expect(consent.needsConsent(upPlan)).toBe(false);

      const upRes = await provider.submit({
        kind: 'upscale-4x',
        rgba,
        width: 32,
        height: 32,
        tileSizePx: 32,
      });
      expect(upRes.scaleFactor).toBe(4);
      expect(fetchCount).toBe(2);

      consent.revokeAlwaysAllow();
      expect(consent.getMode()).toBe('ask');
      expect(store.get('test_ai_consent_v1')).toBeUndefined();

      await provider.clearCache();
      const invAfter = await provider.getModelInventory();
      expect(invAfter.cachedModelCount).toBe(0);
      expect(invAfter.totalCachedBytes).toBe(0);
    } finally {
      await provider.dispose();
    }
  });

  it('aborts in-flight model download cleanly via AbortController without stalling', async () => {
    (globalThis as unknown as { caches: CacheStorage }).caches = createMockCacheStorage();
    const ac = new AbortController();

    globalThis.fetch = (async (_url: RequestInfo | URL, init?: RequestInit) => {
      const signal = init?.signal;
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(new Uint8Array(16 * 1024));
          if (signal?.aborted) {
            controller.error(Object.assign(new Error('Aborted'), { name: 'AbortError' }));
            return;
          }
          signal?.addEventListener('abort', () => {
            try {
              controller.error(Object.assign(new Error('Aborted'), { name: 'AbortError' }));
            } catch {
              // already closed
            }
          });
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { 'Content-Length': String(10 * 1024 * 1024) },
      });
    }) as typeof fetch;

    const promise = fetchModelWithProgress('https://cdn.example.test/v1/abort-test.onnx', {
      cacheName: 'test-abort-cache',
      signal: ac.signal,
      onProgress: (p) => {
        if (p.downloadedBytes > 0) {
          ac.abort();
        }
      },
    });

    await expect(promise).rejects.toMatchObject({ code: 'ABORTED' });
  });
});
