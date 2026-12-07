# `@flatsolid/photo-relief`

> **Turn photos into 100% watertight 3D-printable bas-reliefs and engraved stamps locally in the browser or Node.js.**  
> WebGPU/WASM `Depth Anything V2 Small` + 2-level Conjugate Gradient Poisson bas-relief solver + pure-TypeScript Binary STL writer · **Zero runtime dependencies** · MIT licensed.

[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg?style=flat-square)](./LICENSE)
[![Zero Runtime Deps](https://img.shields.io/badge/dependencies-0-2563eb.svg?style=flat-square)](./package.json)
[![Try it live](https://img.shields.io/badge/Try_it_live_(no_install)-svgtostl.org-ea580c.svg?style=flat-square)](https://svgtostl.org/image-to-stl)

**[Try it live (no install) → svgtostl.org/image-to-stl](https://svgtostl.org/image-to-stl)**

---

## Why Poisson Bas-Relief Beats Naive Grayscale Heightmaps

Converting a photograph's pixel brightness directly into Z-height (`z = luminance`) fails on real photos:

- **Dark eyes, hair & shadows collapse into deep holes**, while white shirts or bright sky turn into tall cliffs.
- **Camera perspective tilt** (e.g., ground closer at the bottom, sky farther at the top) creates a giant wedge-shaped slab instead of a flat wall plaque.
- **Noisy textured backgrounds** (grass, foliage, fabric) eat half the Z-budget and print as rough sandpaper.
- **8-bit canvas heightmaps** introduce visible Z-staircase banding on smooth faces.

`@flatsolid/photo-relief` fixes every one of these in pure `Float32Array` math with a **2-stage pipeline**:

1. **Stage 1 — Browser-Local AI Monocular Depth (Optional in Browser)**  
   Runs Apache-2.0 **`Depth Anything V2 Small`** inside a Classic Blob Web Worker via `onnxruntime-web` (`1.21.0`) — **WebGPU `q4f16`** (~19.1 MB) with automatic fallback to single-threaded **WASM SIMD `q8`** (~27.3 MB, requiring **zero** `COOP`/`COEP` headers). Includes optional 4× tiled **`Real-ESRGAN General x4v3`** (BSD-3-Clause, 4.9 MB) for low-resolution photos, persistent browser `Cache API` storage, and an explicit user consent state machine.
2. **Stage 2 — 5-Step Float32 Gradient-Domain Poisson Bas-Relief + Watertight STL (Node.js & Browser)**
   - **Closed-form least-squares plane detrending** removes linear perspective slopes so backing plates stay perfectly flat.
   - **Weyrich hyperbolic gradient compression** (`P90.5`) preserves smooth foreground facial curvature while compressing harsh silhouette cliffs.
   - **2-level coarse-to-fine Conjugate Gradient Poisson solver** (4× coarse warm-start + full-resolution Neumann refinement) integrates gradients back into a continuous Float32 height surface in milliseconds.
   - **Bimodal Otsu + adaptive quantile foreground mask** with zero-noise background gating suppresses background texture noise by **>17×** (or exact `0`-noise mirror-smooth backing at `flattenBackground: 1.0`) while preserving large close-up portraits.
   - **Watertight closed-shell mesher & pure-TS Binary STL writer** builds an indexed `Float32Array` Z-up millimeter mesh (supporting `rectangle`, `rounded`, `circle`, `oval`, and `heart` crops, optional raised frames, and auto-`mirrorX` engraved stamps) and self-verifies **0 open edges, 0 non-manifold edges, 0 orientation mismatches, and strictly positive enclosed volume**.

---

## Install

```bash
npm install @flatsolid/photo-relief
```

Zero runtime `dependencies` — works identically in Node.js (≥ 20), Web Workers, and modern browsers.

---

## Quick Start

### 1. Generate a Watertight Bas-Relief STL (Node.js or Browser, Pre-Supplied Depth Map)

```ts
import { generateReliefFromImage } from '@flatsolid/photo-relief';

// Provide RGBA pixels and a Float32 monocular depth map (any resolution; bicubic resampled in Float32)
const result = generateReliefFromImage(
  {
    rgba,        // Uint8ClampedArray | Uint8Array (width * height * 4)
    width,
    height,
    depthField,  // Float32Array (depthWidth * depthHeight)
    depthWidth,
    depthHeight,
  },
  {
    mode: 'poisson-relief', // 'poisson-relief' | 'engraved-stamp' | 'raw-depth' | 'brightness-heightmap' | 'flat-extrude'
    widthMm: 90,
    baseThicknessMm: 1.5,
    reliefDepthMm: 2.5,     // Total thickness = 4.0 mm seated flush on Z = 0
    gridResolution: 240,
    flattenBackground: 0.85,
    detailStrength: 0.5,
    cropShape: 'oval',      // 'rectangle' | 'rounded' | 'rounded-rect' | 'circle' | 'oval' | 'heart'
    frameEnabled: true,
  }
);

console.log(result.verifiedMetrics);
// { isWatertight: true, boundaryEdges: 0, nonManifoldEdges: 0, orientationMismatches: 0, ... }

// Binary STL ready for Bambu Studio, PrusaSlicer, Cura, or disk write
const stlBytes: Uint8Array = result.stl!;
```

#### Engraved Stamp Mode (Auto Horizontal Mirror)

```ts
const stamp = generateReliefFromImage(
  { rgba, width, height, depthField, depthWidth, depthHeight },
  {
    mode: 'engraved-stamp', // Automatically sets mirrorX: true so pressed stamps read forward
    widthMm: 60,
    baseThicknessMm: 1.5,
    reliefDepthMm: 2.5,
    cropShape: 'circle',
  }
);
```

#### Zero-Overhead Three.js / React Three Fiber Integration

Because `@flatsolid/photo-relief` outputs raw `Float32Array` typed buffers with zero 3D engine lock-in, wrapping into Three.js takes 3 lines:

```ts
import * as THREE from 'three';

const geometry = new THREE.BufferGeometry();
geometry.setAttribute('position', new THREE.BufferAttribute(result.mesh.positions, 3));
geometry.setAttribute('normal', new THREE.BufferAttribute(result.mesh.normals, 3));
geometry.setIndex(new THREE.BufferAttribute(result.mesh.indices, 1));
```

---

### 2. Full Browser-Local AI Pipeline (Depth Anything V2 Small + Explicit User Consent)

No server uploads required. By default, models stream lazily on demand from verified public HuggingFace + jsDelivr endpoints and persist in the browser's `Cache API`.

```ts
import {
  createLocalBrowserProvider,
  createAiConsentManager,
  formatAssetSizeMb,
  generateReliefFromImage,
} from '@flatsolid/photo-relief';

const consent = createAiConsentManager();

const ai = createLocalBrowserProvider({
  // Optional: omit to use public HuggingFace + jsDelivr defaults,
  // or pass your own Cloudflare R2 / S3 CDN root:
  // assetBaseUrl: 'https://cdn.example.com/v1/',
  beforeDownload: async (plan) => {
    if (!consent.needsConsent(plan)) return true;
    const approved = window.confirm(
      `Download ${plan.taskLabel} (${formatAssetSizeMb(plan.totalDownloadBytes)}) to run locally in your browser?`
    );
    return consent.applyDecision(approved ? 'allow-once' : 'cancel', plan);
  },
});

// 1) Estimate Float32 depth locally in a Classic Blob Worker (WebGPU q4f16 -> auto WASM SIMD q8 fallback)
const depth = await ai.submit(
  { kind: 'depth-estimation', rgba, width, height },
  (ev) => console.log(`${ev.phase}: ${ev.percent}%`, ev.detail ?? '')
);

// 2) Synthesize Poisson bas-relief & verified watertight Binary STL
const relief = generateReliefFromImage(
  {
    rgba,
    width,
    height,
    depthField: depth.depthField,
    depthWidth: depth.width,
    depthHeight: depth.height,
  },
  {
    mode: 'poisson-relief',
    widthMm: 90,
    reliefDepthMm: 2.5,
    flattenBackground: 0.85,
  }
);

// Download Binary STL in browser
const blob = new Blob([relief.stl!], { type: 'model/stl' });
```

---

## Commercially Safe Model & Runtime Stack

Every artifact is strictly permissive (zero GPL/AGPL, zero CC-BY-NC), verified with locked SHA-256 digests and automated CI license audits (`npm run verify:licenses`):

| Component | Artifact | License | Size | Execution |
| :--- | :--- | :---: | ---: | :--- |
| **Core Library** | `@flatsolid/photo-relief` (0 runtime deps) | **MIT** | ~21.1 KB gz | Browser, Worker, Node.js |
| **ONNX Runtime** | `onnxruntime-web` `1.21.0` (loaded lazily) | **MIT** | ~3.1 MB transfer | Classic Blob Worker (no COOP/COEP) |
| **Depth (GPU)** | `Depth Anything V2 Small` (`q4f16`) | **Apache-2.0** | 19.1 MB | WebGPU (`shader-f16`) |
| **Depth (CPU)** | `Depth Anything V2 Small` (`q8`) | **Apache-2.0** | 27.3 MB | Single-thread WASM SIMD |
| **4× Upscaler** | `Real-ESRGAN General x4v3` (tiled) | **BSD-3-Clause** | 4.9 MB | Single-thread WASM SIMD |

---

## Self-Hosting Weights on Cloudflare R2 / S3

For production apps seeking custom-domain caching and zero egress fees, use the included upload script to download, SHA-256 verify, and upload all 9 locked assets (3 ONNX models + 6 ORT 1.21.0 files):

```bash
# Preview every SHA-256 verified upload without touching remote storage
./scripts/r2-upload-template.sh --bucket my-ai-models --prefix v1 --dry-run

# Download, verify checksums, and upload to Cloudflare R2 with immutable caching
./scripts/r2-upload-template.sh --bucket my-ai-models --prefix v1
```

Configure bucket CORS for `GET` / `HEAD`, then pass your custom domain to `createLocalBrowserProvider`:

```ts
const ai = createLocalBrowserProvider({
  assetBaseUrl: 'https://models.example.com/v1/',
});
```

---

## Development & Verification

```bash
npm install
npm run ci   # Runs typecheck -> vitest -> verify:licenses -> build (ESM, CJS, .d.ts)
```

---

## License

Code: [MIT License](./LICENSE).  
Upstream runtime and pretrained model attributions: see [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md).

---

*Part of FlatSolid — [flatsolid.org](https://flatsolid.org)*
