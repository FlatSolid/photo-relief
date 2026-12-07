import type { AiExecutionBackend } from './types';

export interface BrowserAiCapabilities {
  hasWebGpu: boolean;
  hasShaderF16: boolean;
  hasWasmSimd: boolean;
  isConstrainedDevice: boolean;
  isIosSafari: boolean;
  deviceMemoryGb: number | null;
  preferredBackend: 'webgpu-q4f16' | 'wasm-simd-q8';
  recommendedDepthSizePx: number;
  recommendedMeshGridPx: number;
  recommendedTileSizePx: number;
}

// Minimal valid 16-byte WebAssembly SIMD probe module (v128.const)
const WASM_SIMD_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, 0x03,
  0x02, 0x01, 0x00, 0x0a, 0x0a, 0x01, 0x08, 0x00, 0x41, 0x00, 0xfd, 0x0f, 0x26, 0x0b,
]);

export function detectWasmSimd(): boolean {
  try {
    if (typeof WebAssembly === 'undefined' || typeof WebAssembly.validate !== 'function') {
      return false;
    }
    return WebAssembly.validate(WASM_SIMD_PROBE_BYTES);
  } catch {
    return false;
  }
}

export function detectConstrainedDevice(): {
  isConstrainedDevice: boolean;
  isIosSafari: boolean;
  deviceMemoryGb: number | null;
} {
  if (typeof navigator === 'undefined') {
    return { isConstrainedDevice: false, isIosSafari: false, deviceMemoryGb: null };
  }
  const ua = navigator.userAgent || '';
  const isIos =
    /iPhone|iPad|iPod/i.test(ua) ||
    (navigator.platform === 'MacIntel' && (navigator.maxTouchPoints ?? 0) > 1);
  const isMobile = isIos || /Android|Mobile/i.test(ua);
  const mem =
    typeof (navigator as unknown as { deviceMemory?: number }).deviceMemory === 'number'
      ? (navigator as unknown as { deviceMemory: number }).deviceMemory
      : null;
  const isLowMem = mem !== null && mem <= 4;
  return {
    isConstrainedDevice: isMobile || isLowMem,
    isIosSafari: isIos,
    deviceMemoryGb: mem,
  };
}

/**
 * Dual-track hardware probe:
 * - Track 1 (WebGPU + shader-f16): loads compact 19.1 MB q4f16 ONNX model
 * - Track 2 (Fallback): single-threaded WASM SIMD + 27.3 MB q8 model (requires zero COOP/COEP)
 * Also enforces mobile / low-memory OOM safety downsampling (392x392 depth, 200px relief mesh).
 */
export async function probeBrowserAiCapabilities(): Promise<BrowserAiCapabilities> {
  const { isConstrainedDevice, isIosSafari, deviceMemoryGb } = detectConstrainedDevice();
  const hasWasmSimd = detectWasmSimd();

  let hasWebGpu = false;
  let hasShaderF16 = false;

  try {
    const gpu = (
      globalThis.navigator as unknown as {
        gpu?: {
          requestAdapter: (opts?: { powerPreference?: string }) => Promise<{
            features?: { has: (f: string) => boolean };
          } | null>;
        };
      }
    )?.gpu;

    if (gpu && typeof gpu.requestAdapter === 'function') {
      const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (adapter) {
        hasWebGpu = true;
        hasShaderF16 = Boolean(adapter.features && adapter.features.has('shader-f16'));
      }
    }
  } catch {
    hasWebGpu = false;
    hasShaderF16 = false;
  }

  // Only select WebGPU q4f16 when both WebGPU adapter and shader-f16 are present
  const preferredBackend: 'webgpu-q4f16' | 'wasm-simd-q8' =
    hasWebGpu && hasShaderF16 ? 'webgpu-q4f16' : 'wasm-simd-q8';

  return {
    hasWebGpu,
    hasShaderF16,
    hasWasmSimd,
    isConstrainedDevice,
    isIosSafari,
    deviceMemoryGb,
    preferredBackend,
    // Both 392 (28*14) and 518 (37*14) are exact multiples of ViT patch size 14
    recommendedDepthSizePx: isConstrainedDevice ? 392 : 518,
    recommendedMeshGridPx: isConstrainedDevice ? 200 : 300,
    recommendedTileSizePx: isConstrainedDevice ? 128 : 192,
  };
}

export function formatBackendLabel(backend: AiExecutionBackend): string {
  switch (backend) {
    case 'webgpu-q4f16':
      return 'WebGPU (q4f16)';
    case 'wasm-simd-q8':
      return 'WASM SIMD 1T (q8)';
    case 'precomputed-demo':
      return 'Precomputed Demo (0 KB)';
  }
}
