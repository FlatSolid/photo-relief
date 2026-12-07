export const ORT_VERSION = '1.21.0' as const;

export const DEFAULT_ORT_CDN_BASE_URL =
  `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/` as const;

export const FALLBACK_ORT_CDN_BASE_URL =
  `https://unpkg.com/onnxruntime-web@${ORT_VERSION}/dist/` as const;

export interface GreenlightModelSpec {
  id: 'depth-v2-small-q4f16' | 'depth-v2-small-q8' | 'realesr-general-x4v3';
  task: 'depth' | 'upscale-4x';
  fileName: string;
  primaryUrl: string;
  fallbackUrl: string;
  expectedBytes: number;
  sha256: string;
  externalInitializers: 0;
  inputName: string;
  outputName: string;
  license: 'Apache-2.0' | 'BSD-3-Clause';
  quantization: 'q4f16' | 'q8' | 'fp32';
  recommendedBackend: 'webgpu' | 'wasm';
  description: string;
}

export interface OrtRuntimeAssetSpec {
  fileName: string;
  relativePath: string;
  license: 'MIT';
  contentType: string;
  bytes: number;
  sha256: string;
  primaryUrl: string;
  fallbackUrl: string;
}

export interface OrtRuntimeSpec {
  id: 'ort-webgpu' | 'ort-wasm';
  label: string;
  license: 'MIT';
  /** Typical brotli/gzip compressed transfer size over HTTPS CDN */
  estimatedTransferBytes: number;
  recommendedBackend: 'webgpu' | 'wasm';
  description: string;
}

export interface OrtRuntimeUrls {
  ortWebgpuScriptUrl: string;
  ortWasmScriptUrl: string;
  jsepWasmUrl: string;
  jsepMjsUrl: string;
  pureWasmUrl: string;
  pureMjsUrl: string;
}

/**
 * Strictly commercial-safe greenlight ONNX model registry (zero CC-BY-NC, zero GPL/AGPL).
 * Only the Small variant of Depth Anything V2 (Apache-2.0) and realesr-general-x4v3 (BSD-3-Clause).
 * Byte sizes, SHA-256 digests, and ONNX tensor I/O names are verified against real single-file ONNX graphs.
 */
export const GREENLIGHT_MODELS: Record<
  'depth-v2-small-q4f16' | 'depth-v2-small-q8' | 'realesr-general-x4v3',
  GreenlightModelSpec
> = {
  'depth-v2-small-q4f16': {
    id: 'depth-v2-small-q4f16',
    task: 'depth',
    fileName: 'depth-anything-v2-small-q4f16.onnx',
    primaryUrl:
      'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_q4f16.onnx',
    fallbackUrl:
      'https://hf-mirror.com/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_q4f16.onnx',
    expectedBytes: 19_126_267,
    sha256: 'eca72971aea64216d767c70c534160de53b5435b588d362bac6dbd5a73f9bf1e',
    externalInitializers: 0,
    inputName: 'pixel_values',
    outputName: 'predicted_depth',
    license: 'Apache-2.0',
    quantization: 'q4f16',
    recommendedBackend: 'webgpu',
    description: 'Depth Anything V2 Small (q4f16 WebGPU, Apache-2.0, 19.1 MB)',
  },
  'depth-v2-small-q8': {
    id: 'depth-v2-small-q8',
    task: 'depth',
    fileName: 'depth-anything-v2-small-q8.onnx',
    primaryUrl:
      'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx',
    fallbackUrl:
      'https://hf-mirror.com/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx',
    expectedBytes: 27_258_801,
    sha256: 'fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d',
    externalInitializers: 0,
    inputName: 'pixel_values',
    outputName: 'predicted_depth',
    license: 'Apache-2.0',
    quantization: 'q8',
    recommendedBackend: 'wasm',
    description: 'Depth Anything V2 Small (q8 WASM SIMD, Apache-2.0, 27.3 MB)',
  },
  'realesr-general-x4v3': {
    id: 'realesr-general-x4v3',
    task: 'upscale-4x',
    fileName: 'realesr-general-x4v3.onnx',
    primaryUrl:
      'https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx',
    fallbackUrl:
      'https://hf-mirror.com/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx',
    expectedBytes: 4_866_417,
    sha256: '1940a93ee08283a0a7286183186357b1688fe9fa8ede74604b424586aaddf112',
    externalInitializers: 0,
    inputName: 'input',
    outputName: 'output',
    license: 'BSD-3-Clause',
    quantization: 'fp32',
    recommendedBackend: 'wasm',
    description: 'Real-ESRGAN General x4v3 Compact 4x Denoise Upscaler (BSD-3-Clause, 4.9 MB)',
  },
};

export type GreenlightModelId = keyof typeof GREENLIGHT_MODELS;

/**
 * Six locked MIT-licensed ONNX Runtime Web 1.21.0 files required for Classic Blob Worker execution.
 */
export const ORT_RUNTIME_ASSETS: ReadonlyArray<OrtRuntimeAssetSpec> = [
  {
    fileName: 'ort.webgpu.min.js',
    relativePath: `ort/${ORT_VERSION}/ort.webgpu.min.js`,
    license: 'MIT',
    contentType: 'application/javascript; charset=utf-8',
    bytes: 347_794,
    sha256: '4f397348ce6919c6787a798e228d529a0f0f97af6d65ffa4c51787fcd5d7d314',
    primaryUrl: `${DEFAULT_ORT_CDN_BASE_URL}ort.webgpu.min.js`,
    fallbackUrl: `${FALLBACK_ORT_CDN_BASE_URL}ort.webgpu.min.js`,
  },
  {
    fileName: 'ort.wasm.min.js',
    relativePath: `ort/${ORT_VERSION}/ort.wasm.min.js`,
    license: 'MIT',
    contentType: 'application/javascript; charset=utf-8',
    bytes: 46_627,
    sha256: '7158db72c0437b79292a930b88f9a0595309a711e99037ffc40fd2c5dd289f5f',
    primaryUrl: `${DEFAULT_ORT_CDN_BASE_URL}ort.wasm.min.js`,
    fallbackUrl: `${FALLBACK_ORT_CDN_BASE_URL}ort.wasm.min.js`,
  },
  {
    fileName: 'ort-wasm-simd-threaded.jsep.wasm',
    relativePath: `ort/${ORT_VERSION}/ort-wasm-simd-threaded.jsep.wasm`,
    license: 'MIT',
    contentType: 'application/wasm',
    bytes: 23_914_392,
    sha256: '0663b902fb3937883a34375926bdfe3e1c86cd4c99cbc04c06a7cdf46c78bdde',
    primaryUrl: `${DEFAULT_ORT_CDN_BASE_URL}ort-wasm-simd-threaded.jsep.wasm`,
    fallbackUrl: `${FALLBACK_ORT_CDN_BASE_URL}ort-wasm-simd-threaded.jsep.wasm`,
  },
  {
    fileName: 'ort-wasm-simd-threaded.jsep.mjs',
    relativePath: `ort/${ORT_VERSION}/ort-wasm-simd-threaded.jsep.mjs`,
    license: 'MIT',
    contentType: 'application/javascript; charset=utf-8',
    bytes: 53_602,
    sha256: 'b69c8812bf2d8356dd248fef0abb35e22d1f05f9c593ca34d4b942f35ea93592',
    primaryUrl: `${DEFAULT_ORT_CDN_BASE_URL}ort-wasm-simd-threaded.jsep.mjs`,
    fallbackUrl: `${FALLBACK_ORT_CDN_BASE_URL}ort-wasm-simd-threaded.jsep.mjs`,
  },
  {
    fileName: 'ort-wasm-simd-threaded.wasm',
    relativePath: `ort/${ORT_VERSION}/ort-wasm-simd-threaded.wasm`,
    license: 'MIT',
    contentType: 'application/wasm',
    bytes: 12_666_427,
    sha256: '06b3f98e5aa2fffec1e3ac57a48bf1073828c6624e14d210750bc596c2e35d65',
    primaryUrl: `${DEFAULT_ORT_CDN_BASE_URL}ort-wasm-simd-threaded.wasm`,
    fallbackUrl: `${FALLBACK_ORT_CDN_BASE_URL}ort-wasm-simd-threaded.wasm`,
  },
  {
    fileName: 'ort-wasm-simd-threaded.mjs',
    relativePath: `ort/${ORT_VERSION}/ort-wasm-simd-threaded.mjs`,
    license: 'MIT',
    contentType: 'application/javascript; charset=utf-8',
    bytes: 26_583,
    sha256: 'e9ba2350c370278fc90108f1514fb9ce6a4051341ab977b5b0dca7eca9e78dfa',
    primaryUrl: `${DEFAULT_ORT_CDN_BASE_URL}ort-wasm-simd-threaded.mjs`,
    fallbackUrl: `${FALLBACK_ORT_CDN_BASE_URL}ort-wasm-simd-threaded.mjs`,
  },
] as const;

export const ORT_RUNTIME_SPECS: Record<'ort-webgpu' | 'ort-wasm', OrtRuntimeSpec> = {
  'ort-webgpu': {
    id: 'ort-webgpu',
    label: 'ONNX Runtime Web (WebGPU Engine)',
    license: 'MIT',
    estimatedTransferBytes: 3_100_000,
    recommendedBackend: 'webgpu',
    description: 'Browser-local WebGPU + WASM runtime engine (MIT, ~3.1 MB transfer)',
  },
  'ort-wasm': {
    id: 'ort-wasm',
    label: 'ONNX Runtime Web (WASM SIMD Engine)',
    license: 'MIT',
    estimatedTransferBytes: 3_100_000,
    recommendedBackend: 'wasm',
    description: 'Single-threaded WASM SIMD local runtime engine (MIT, ~3.1 MB transfer)',
  },
};

export interface AssetUrlOptions {
  /** Self-hosted CDN/R2 base URL (e.g. 'https://cdn.example.com/v1/'). Omit for public HuggingFace + jsDelivr defaults. */
  assetBaseUrl?: string;
  /** Alias for `assetBaseUrl` when specifying model root explicitly. */
  modelBaseUrl?: string;
  /** Optional fallback mirror base URL when self-hosting models. */
  fallbackBaseUrl?: string;
  /** Optional base URL hosting onnxruntime-web 1.21.0 files. */
  ortBaseUrl?: string;
  /** Explicit per-file ORT asset URL overrides. */
  ortUrls?: Partial<OrtRuntimeUrls>;
}

function ensureTrailingSlash(url: string): string {
  return url.endsWith('/') ? url : `${url}/`;
}

/**
 * Resolves primary & fallback URLs for a greenlight ONNX model.
 * Uses self-hosted `assetBaseUrl` / `modelBaseUrl` when provided, or official HuggingFace + hf-mirror defaults.
 */
export function resolveModelUrls(
  modelId: GreenlightModelId,
  options: AssetUrlOptions = {}
): { primaryUrl: string; fallbackUrl?: string } {
  const spec = GREENLIGHT_MODELS[modelId];
  const customBase = (options.modelBaseUrl ?? options.assetBaseUrl)?.trim();
  if (customBase) {
    const primaryUrl = `${ensureTrailingSlash(customBase)}${spec.fileName}`;
    const fbBase = options.fallbackBaseUrl?.trim();
    const fallbackUrl = fbBase ? `${ensureTrailingSlash(fbBase)}${spec.fileName}` : spec.primaryUrl;
    return { primaryUrl, fallbackUrl };
  }
  return {
    primaryUrl: spec.primaryUrl,
    fallbackUrl: spec.fallbackUrl,
  };
}

/**
 * Resolves absolute URLs for the 6 ONNX Runtime Web 1.21.0 runtime files.
 * Uses `ortBaseUrl`, `${assetBaseUrl}ort/1.21.0/`, or official jsDelivr CDN defaults.
 */
export function resolveOrtRuntimeUrls(options: AssetUrlOptions = {}): OrtRuntimeUrls {
  const customBase = (options.modelBaseUrl ?? options.assetBaseUrl)?.trim();
  const ortBase = ensureTrailingSlash(
    options.ortBaseUrl?.trim() ||
      (customBase ? `${ensureTrailingSlash(customBase)}ort/${ORT_VERSION}/` : DEFAULT_ORT_CDN_BASE_URL)
  );
  return {
    ortWebgpuScriptUrl: options.ortUrls?.ortWebgpuScriptUrl ?? `${ortBase}ort.webgpu.min.js`,
    ortWasmScriptUrl: options.ortUrls?.ortWasmScriptUrl ?? `${ortBase}ort.wasm.min.js`,
    jsepWasmUrl: options.ortUrls?.jsepWasmUrl ?? `${ortBase}ort-wasm-simd-threaded.jsep.wasm`,
    jsepMjsUrl: options.ortUrls?.jsepMjsUrl ?? `${ortBase}ort-wasm-simd-threaded.jsep.mjs`,
    pureWasmUrl: options.ortUrls?.pureWasmUrl ?? `${ortBase}ort-wasm-simd-threaded.wasm`,
    pureMjsUrl: options.ortUrls?.pureMjsUrl ?? `${ortBase}ort-wasm-simd-threaded.mjs`,
  };
}
