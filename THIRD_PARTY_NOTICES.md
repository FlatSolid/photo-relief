# Third-Party Notices

`@flatsolid/photo-relief` is licensed under the **MIT License** (see [`LICENSE`](./LICENSE)).

This library is built exclusively around **permissively licensed, commercially safe** runtime engines and pretrained ONNX model weights (`MIT`, `Apache-2.0`, and `BSD-3-Clause`). It does **not** bundle binary model weights, and it strictly excludes copyleft (`GPL`/`AGPL`) libraries and non-commercial (`CC-BY-NC`) model variants (such as Depth Anything V2 Base/Large/Giant).

---

## 1. Runtime Engine

### ONNX Runtime Web (`onnxruntime-web` v1.21.0)
- **License**: MIT License
- **Copyright**: Copyright (c) Microsoft Corporation
- **Source**: https://github.com/microsoft/onnxruntime
- **Files fetched lazily at runtime** (never bundled into the npm package):
  - `ort.webgpu.min.js`
  - `ort.wasm.min.js`
  - `ort-wasm-simd-threaded.jsep.wasm` / `.mjs`
  - `ort-wasm-simd-threaded.wasm` / `.mjs`

---

## 2. Commercially Permissive Pretrained Models

Pretrained ONNX weights are never committed to this repository or bundled into the npm package. When the optional browser-local AI pipeline is invoked, models are fetched lazily on demand from either a self-hosted CDN (`assetBaseUrl`) or the verified public upstream mirrors listed below.

### Depth Anything V2 Small (`depth-v2-small-q4f16` & `depth-v2-small-q8`)
- **License**: Apache License 2.0 (`Apache-2.0`)
- **Original Authors**: Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, Hengshuang Zhao — [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)
- **ONNX Distribution**: [onnx-community/depth-anything-v2-small](https://huggingface.co/onnx-community/depth-anything-v2-small) (`onnx/model_q4f16.onnx` for WebGPU f16, `onnx/model_quantized.onnx` for WASM SIMD q8; single-file graphs with 0 external initializers)
- *Compliance Note*: Only the **Small** checkpoint of Depth Anything V2 is Apache-2.0 licensed and permitted in this library. Larger checkpoints (Base, Large, Giant) carry CC-BY-NC-4.0 terms and are intentionally excluded.

### Real-ESRGAN General x4v3 (`realesr-general-x4v3`)
- **License**: BSD 3-Clause License (`BSD-3-Clause`)
- **Original Authors**: Xintao Wang et al. — [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- **ONNX Distribution**: [CoderViking/realesr-general-x4v3-onnx](https://huggingface.co/CoderViking/realesr-general-x4v3-onnx) (`realesr-general-x4v3.onnx`, compact single-file 4× super-resolution model)

---

## 3. Algorithmic References

- Weyrich, T., Deng, J., Barnes, C., Rusinkiewicz, S., & Finkelstein, A. (2007). *Digital Bas-Relief from 3D Scenes*. ACM Transactions on Graphics (SIGGRAPH 2007). (Gradient-domain compression & Poisson surface reconstruction inspiration; clean-room TypeScript implementation.)

---

## 4. Development & Build Tooling (`devDependencies` Only)

The published `@flatsolid/photo-relief` package has **zero runtime `dependencies`**. Local development, bundling, and testing rely solely on permissive open-source tooling (`esbuild`, `typescript`, `vitest` — MIT / Apache-2.0 / BSD / ISC), audited automatically in CI via `npm run verify:licenses`.
