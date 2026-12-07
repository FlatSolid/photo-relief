import { ComputeProviderError } from './types';

export const DEFAULT_AI_CACHE_NAME = 'flatsolid-photo-relief-v1';

export interface ModelDownloadProgress {
  url: string;
  downloadedBytes: number;
  totalBytes: number;
  percent: number;
  cached: boolean;
  bytesPerSec?: number;
  etaSeconds?: number;
}

export interface FetchModelOptions {
  cacheName?: string;
  fallbackUrl?: string;
  expectedBytes?: number;
  signal?: AbortSignal;
  onProgress?: (progress: ModelDownloadProgress) => void;
}

export interface FetchModelResult {
  buffer: ArrayBuffer;
  url: string;
  cached: boolean;
  bytes: number;
  downloadMs: number;
}

function getCacheStorage(): CacheStorage | null {
  try {
    if (typeof globalThis.caches !== 'undefined' && typeof globalThis.caches.open === 'function') {
      return globalThis.caches;
    }
  } catch {
    // Restricted opaque origin or SSR
  }
  return null;
}

/**
 * Fast (<10 ms) Cache API preflight check returning exact cached bytes (or null if absent).
 */
export async function getCachedUrlBytes(
  url: string,
  cacheName = DEFAULT_AI_CACHE_NAME
): Promise<number | null> {
  const storage = getCacheStorage();
  if (!storage) return null;
  try {
    const cache = await storage.open(cacheName);
    const hit = await cache.match(url);
    if (!hit || !hit.ok) return null;
    const lenHeader = hit.headers.get('content-length');
    if (lenHeader && Number.isFinite(Number(lenHeader)) && Number(lenHeader) > 0) {
      return Number(lenHeader);
    }
    const buf = await hit.clone().arrayBuffer();
    return buf.byteLength;
  } catch {
    return null;
  }
}

export function isCacheApiAvailable(): boolean {
  return getCacheStorage() !== null;
}

/**
 * Fast (<10 ms) Cache API preflight check to detect if a model is already stored locally.
 */
export async function checkModelCached(
  url: string,
  cacheName = DEFAULT_AI_CACHE_NAME
): Promise<boolean> {
  const bytes = await getCachedUrlBytes(url, cacheName);
  return bytes !== null;
}

/**
 * Reports count & total cached bytes inside the named Cache API bucket.
 */
export async function getModelCacheStats(
  cacheName = DEFAULT_AI_CACHE_NAME
): Promise<{ entries: number; totalBytes: number; urls: string[] }> {
  const storage = getCacheStorage();
  if (!storage) return { entries: 0, totalBytes: 0, urls: [] };
  try {
    const cache = await storage.open(cacheName);
    const reqs = await cache.keys();
    let totalBytes = 0;
    const urls: string[] = [];
    for (const req of reqs) {
      urls.push(req.url);
      const res = await cache.match(req);
      if (!res) continue;
      const lenHeader = res.headers.get('content-length');
      if (lenHeader && Number.isFinite(Number(lenHeader))) {
        totalBytes += Number(lenHeader);
      } else {
        const buf = await res.clone().arrayBuffer();
        totalBytes += buf.byteLength;
      }
    }
    return { entries: urls.length, totalBytes, urls };
  } catch {
    return { entries: 0, totalBytes: 0, urls: [] };
  }
}

/**
 * One-click Cache API eviction for local AI weights.
 */
export async function clearModelCache(cacheName = DEFAULT_AI_CACHE_NAME): Promise<boolean> {
  const storage = getCacheStorage();
  if (!storage) return false;
  try {
    return await storage.delete(cacheName);
  } catch {
    return false;
  }
}

async function streamFetchSingle(
  url: string,
  options: {
    expectedBytes?: number;
    signal?: AbortSignal;
    onProgress?: (progress: ModelDownloadProgress) => void;
  }
): Promise<{ buffer: ArrayBuffer; contentType: string }> {
  const res = await fetch(url, {
    method: 'GET',
    mode: 'cors',
    credentials: 'omit',
    signal: options.signal,
  });

  if (!res.ok) {
    throw new ComputeProviderError(
      'MODEL_UNAVAILABLE',
      `Model asset request failed (${res.status}) for ${url}.`,
      { recoverable: true }
    );
  }

  const contentType = res.headers.get('content-type') || 'application/octet-stream';
  const headerLen = Number(res.headers.get('content-length') || 0);
  const totalBytes =
    Number.isFinite(headerLen) && headerLen > 0 ? headerLen : (options.expectedBytes ?? 0);

  if (!res.body || typeof res.body.getReader !== 'function') {
    const buffer = await res.arrayBuffer();
    options.onProgress?.({
      url,
      downloadedBytes: buffer.byteLength,
      totalBytes: buffer.byteLength,
      percent: 100,
      cached: false,
    });
    return { buffer, contentType };
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let downloadedBytes = 0;
  const startTime = performance.now();

  try {
    while (true) {
      if (options.signal?.aborted) {
        await reader.cancel();
        throw new ComputeProviderError('ABORTED', 'Model download cancelled by user.', {
          recoverable: true,
        });
      }
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        chunks.push(value);
        downloadedBytes += value.byteLength;
        const effectiveTotal = Math.max(totalBytes, downloadedBytes);
        const denom = Math.max(effectiveTotal, 1);
        const percent = Math.min(99, Math.round((downloadedBytes / denom) * 100));
        const elapsedSec = Math.max(0.05, (performance.now() - startTime) / 1000);
        const bytesPerSec = downloadedBytes / elapsedSec;
        const remainingBytes = Math.max(0, effectiveTotal - downloadedBytes);
        const etaSeconds = bytesPerSec > 1024 ? remainingBytes / bytesPerSec : undefined;
        options.onProgress?.({
          url,
          downloadedBytes,
          totalBytes: effectiveTotal,
          percent,
          cached: false,
          bytesPerSec,
          etaSeconds,
        });
      }
    }
  } catch (err) {
    if (err instanceof ComputeProviderError) throw err;
    if ((err as { name?: string })?.name === 'AbortError' || options.signal?.aborted) {
      throw new ComputeProviderError('ABORTED', 'Model download cancelled by user.', {
        recoverable: true,
        causeDetail: err,
      });
    }
    throw new ComputeProviderError(
      'NETWORK_ERROR',
      `Network error while streaming ${url}: ${err instanceof Error ? err.message : String(err)}`,
      { recoverable: true, causeDetail: err }
    );
  }

  const merged = new Uint8Array(downloadedBytes);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }

  options.onProgress?.({
    url,
    downloadedBytes,
    totalBytes: downloadedBytes,
    percent: 100,
    cached: false,
  });

  return { buffer: merged.buffer, contentType };
}

/**
 * Fetches an ONNX model with persistent Cache API lookup, ReadableStream byte progress,
 * AbortSignal cancellation, and automatic fallbackUrl retry.
 */
export async function fetchModelWithProgress(
  primaryUrl: string,
  options: FetchModelOptions = {}
): Promise<FetchModelResult> {
  const t0 = performance.now();
  const cacheName = options.cacheName ?? DEFAULT_AI_CACHE_NAME;
  const storage = getCacheStorage();

  // 1) Fast Cache API hit check (primary URL, then fallback URL)
  if (storage) {
    try {
      const cache = await storage.open(cacheName);
      const urlsToCheck = options.fallbackUrl ? [primaryUrl, options.fallbackUrl] : [primaryUrl];
      for (const candidate of urlsToCheck) {
        const hit = await cache.match(candidate);
        if (hit && hit.ok) {
          const buffer = await hit.arrayBuffer();
          options.onProgress?.({
            url: candidate,
            downloadedBytes: buffer.byteLength,
            totalBytes: buffer.byteLength,
            percent: 100,
            cached: true,
          });
          return {
            buffer,
            url: candidate,
            cached: true,
            bytes: buffer.byteLength,
            downloadMs: performance.now() - t0,
          };
        }
      }
    } catch {
      // Proceed to network fetch if Cache API throws in private browsing
    }
  }

  // 2) Streaming network fetch (primary -> optional fallbackUrl)
  const urls =
    options.fallbackUrl && options.fallbackUrl !== primaryUrl
      ? [primaryUrl, options.fallbackUrl]
      : [primaryUrl];

  let lastError: unknown = null;
  for (const url of urls) {
    try {
      const { buffer, contentType } = await streamFetchSingle(url, {
        expectedBytes: options.expectedBytes,
        signal: options.signal,
        onProgress: options.onProgress,
      });

      // Persist clean response into Cache API for instant subsequent runs
      if (storage) {
        try {
          const cache = await storage.open(cacheName);
          const responseToStore = new Response(buffer.slice(0), {
            status: 200,
            headers: {
              'Content-Type': contentType,
              'Content-Length': String(buffer.byteLength),
            },
          });
          await cache.put(url, responseToStore);
        } catch {
          // Ignore quota exceeded; model still runs in memory
        }
      }

      return {
        buffer,
        url,
        cached: false,
        bytes: buffer.byteLength,
        downloadMs: performance.now() - t0,
      };
    } catch (err) {
      if (err instanceof ComputeProviderError && err.code === 'ABORTED') {
        throw err;
      }
      lastError = err;
    }
  }

  if (lastError instanceof ComputeProviderError) {
    throw lastError;
  }
  throw new ComputeProviderError(
    'MODEL_UNAVAILABLE',
    `Unable to download ONNX model from ${urls.join(' or ')}.`,
    { recoverable: true, causeDetail: lastError }
  );
}
