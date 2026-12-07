export interface DetrendPlaneResult {
  detrended: Float32Array;
  planeA: number;
  planeB: number;
  planeC: number;
}

export interface PoissonSolveResult {
  height: Float32Array;
  coarseIterations: number;
  fineIterations: number;
  initialResidualSq: number;
  finalResidualSq: number;
  solveMs: number;
}

export interface AdaptiveMaskResult {
  mask: Float32Array;
  otsuThreshold: number;
  otsuSeparability: number;
  qLow: number;
  qHigh: number;
  foregroundCoverage: number;
}

export interface PoissonReliefOptions {
  /** 0..1 background flattening factor (default 0.65; 1.0 = mirror-smooth 0-noise backing) */
  flattenBackground?: number;
  /** 0..1 dual-scale tanh high-frequency luminance detail fusion strength (default 0.5) */
  detailStrength?: number;
  /** 0..1.5 local foreground depth high-pass sharpening multiplier (default 1.0) */
  depthSharpen?: number;
  /** Quantile for Weyrich gradient compression alpha (default 0.905) */
  gradientQuantile?: number;
  /** Max coarse CG iterations (default 600) */
  coarseMaxIters?: number;
  /** Max fine CG iterations (default 160) */
  fineMaxIters?: number;
  /** CG squared residual tolerance (default 1e-12) */
  cgToleranceSq?: number;
  /** Optional grayscale luminance field [0..1] at exact grid size (cols * rows) */
  luminance?: Float32Array;
}

export interface PoissonReliefResult {
  /** Normalized final relief height in [0, 1] (Float32, zero 8-bit quantization) */
  heightNormalized: Float32Array;
  /** Intermediate detrended depth */
  detrended: Float32Array;
  /** Intermediate Poisson-integrated smooth relief base in [0, 1] */
  poissonBase: Float32Array;
  /** Adaptive bimodal Otsu + quantile foreground soft mask in [0, 1] */
  foregroundMask: Float32Array;
  stats: {
    planeA: number;
    planeB: number;
    planeC: number;
    alphaThreshold: number;
    coarseIterations: number;
    fineIterations: number;
    initialResidualSq: number;
    finalResidualSq: number;
    otsuThreshold: number;
    otsuSeparability: number;
    foregroundCoverage: number;
    poissonSolveMs: number;
    totalPipelineMs: number;
  };
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Exact quantile selection via sorted Float32 copy.
 */
export function computeQuantile(values: Float32Array, q: number): number {
  const n = values.length;
  if (n === 0) return 0;
  const copy = new Float32Array(values);
  copy.sort();
  const idx = clamp(Math.floor(q * (n - 1)), 0, n - 1);
  return copy[idx];
}

export function computeQuantiles(values: Float32Array, qs: number[]): number[] {
  const n = values.length;
  if (n === 0) return qs.map(() => 0);
  const copy = new Float32Array(values);
  copy.sort();
  return qs.map((q) => copy[clamp(Math.floor(q * (n - 1)), 0, n - 1)]);
}

/**
 * Extracts normalized [0..1] alpha-aware luminance from RGBA bytes into a Float32Array.
 */
export function extractLuminanceFloat32(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number
): Float32Array {
  const out = new Float32Array(width * height);
  for (let p = 0, i = 0; p < out.length; p++, i += 4) {
    const a = rgba[i + 3] / 255;
    const r = rgba[i] * a + 255 * (1 - a);
    const g = rgba[i + 1] * a + 255 * (1 - a);
    const b = rgba[i + 2] * a + 255 * (1 - a);
    out[p] = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  }
  return out;
}

/**
 * Mirrors a 2D Float32 field horizontally (left <-> right) for stamp/mold workflows.
 */
export function mirrorFloat32Horizontal(
  src: Float32Array,
  width: number,
  height: number
): Float32Array {
  const dst = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      dst[row + x] = src[row + (width - 1 - x)];
    }
  }
  return dst;
}

/**
 * Pure Float32 bilinear resampling (zero 8-bit Canvas quantization).
 */
export function resampleFloat32Bilinear(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number
): Float32Array {
  if (srcW === dstW && srcH === dstH) return new Float32Array(src);
  const dst = new Float32Array(dstW * dstH);
  const scaleX = srcW > 1 && dstW > 1 ? (srcW - 1) / (dstW - 1) : 0;
  const scaleY = srcH > 1 && dstH > 1 ? (srcH - 1) / (dstH - 1) : 0;

  for (let y = 0; y < dstH; y++) {
    const sy = y * scaleY;
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const fy = sy - y0;
    const row0 = y0 * srcW;
    const row1 = y1 * srcW;
    const dstRow = y * dstW;
    for (let x = 0; x < dstW; x++) {
      const sx = x * scaleX;
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const fx = sx - x0;
      const v00 = src[row0 + x0];
      const v10 = src[row0 + x1];
      const v01 = src[row1 + x0];
      const v11 = src[row1 + x1];
      const top = v00 + (v10 - v00) * fx;
      const bot = v01 + (v11 - v01) * fx;
      dst[dstRow + x] = top + (bot - top) * fy;
    }
  }
  return dst;
}

function cubicCatmullRom(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * t +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
  );
}

/**
 * Pure Float32 Catmull-Rom bicubic resampling (eliminates 8-bit staircase artifacts on bas-reliefs).
 */
export function resampleFloat32Bicubic(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number
): Float32Array {
  if (srcW === dstW && srcH === dstH) return new Float32Array(src);
  if (srcW < 4 || srcH < 4) {
    return resampleFloat32Bilinear(src, srcW, srcH, dstW, dstH);
  }
  const dst = new Float32Array(dstW * dstH);
  const scaleX = dstW > 1 ? (srcW - 1) / (dstW - 1) : 0;
  const scaleY = dstH > 1 ? (srcH - 1) / (dstH - 1) : 0;

  const sampleClamped = (x: number, y: number): number => {
    const cx = x < 0 ? 0 : x >= srcW ? srcW - 1 : x;
    const cy = y < 0 ? 0 : y >= srcH ? srcH - 1 : y;
    return src[cy * srcW + cx];
  };

  for (let y = 0; y < dstH; y++) {
    const sy = y * scaleY;
    const iy = Math.floor(sy);
    const fy = sy - iy;
    const dstRow = y * dstW;
    for (let x = 0; x < dstW; x++) {
      const sx = x * scaleX;
      const ix = Math.floor(sx);
      const fx = sx - ix;

      const r0 = cubicCatmullRom(
        sampleClamped(ix - 1, iy - 1),
        sampleClamped(ix, iy - 1),
        sampleClamped(ix + 1, iy - 1),
        sampleClamped(ix + 2, iy - 1),
        fx
      );
      const r1 = cubicCatmullRom(
        sampleClamped(ix - 1, iy),
        sampleClamped(ix, iy),
        sampleClamped(ix + 1, iy),
        sampleClamped(ix + 2, iy),
        fx
      );
      const r2 = cubicCatmullRom(
        sampleClamped(ix - 1, iy + 1),
        sampleClamped(ix, iy + 1),
        sampleClamped(ix + 1, iy + 1),
        sampleClamped(ix + 2, iy + 1),
        fx
      );
      const r3 = cubicCatmullRom(
        sampleClamped(ix - 1, iy + 2),
        sampleClamped(ix, iy + 2),
        sampleClamped(ix + 1, iy + 2),
        sampleClamped(ix + 2, iy + 2),
        fx
      );

      dst[dstRow + x] = cubicCatmullRom(r0, r1, r2, r3, fy);
    }
  }
  return dst;
}

/**
 * O(W*H) sliding-window separable box blur repeated `passes` times (3 passes closely approximates Gaussian).
 */
export function separableBoxBlurPasses(
  src: Float32Array,
  width: number,
  height: number,
  radius: number,
  passes = 3
): Float32Array {
  const r = Math.max(0, Math.round(radius));
  if (r === 0 || passes <= 0) return new Float32Array(src);

  let cur = new Float32Array(src);
  const tmp = new Float32Array(width * height);

  for (let pass = 0; pass < passes; pass++) {
    // Horizontal pass with running window sum
    for (let y = 0; y < height; y++) {
      const row = y * width;
      let sum = 0;
      let count = 0;
      const initEnd = Math.min(width - 1, r);
      for (let x = 0; x <= initEnd; x++) {
        sum += cur[row + x];
        count++;
      }
      for (let x = 0; x < width; x++) {
        tmp[row + x] = sum / count;
        const addIdx = x + r + 1;
        if (addIdx < width) {
          sum += cur[row + addIdx];
          count++;
        }
        const remIdx = x - r;
        if (remIdx >= 0) {
          sum -= cur[row + remIdx];
          count--;
        }
      }
    }

    // Vertical pass with running window sum
    const next = new Float32Array(width * height);
    for (let x = 0; x < width; x++) {
      let sum = 0;
      let count = 0;
      const initEnd = Math.min(height - 1, r);
      for (let y = 0; y <= initEnd; y++) {
        sum += tmp[y * width + x];
        count++;
      }
      for (let y = 0; y < height; y++) {
        next[y * width + x] = sum / count;
        const addIdx = y + r + 1;
        if (addIdx < height) {
          sum += tmp[addIdx * width + x];
          count++;
        }
        const remIdx = y - r;
        if (remIdx >= 0) {
          sum -= tmp[remIdx * width + x];
          count--;
        }
      }
    }
    cur = next;
  }

  return cur;
}

/**
 * Step 1: Closed-form orthogonal least-squares plane detrending.
 * Removes linear perspective ground/sky slopes so the backing plate remains flat instead of wedge-shaped.
 */
export function detrendPlaneFloat32(
  depth: Float32Array,
  width: number,
  height: number
): DetrendPlaneResult {
  const n = width * height;
  const cx = (width - 1) * 0.5;
  const cy = (height - 1) * 0.5;

  let sumD = 0;
  let sumXD = 0;
  let sumYD = 0;
  let sumXX = 0;
  let sumYY = 0;

  for (let y = 0; y < height; y++) {
    const dy = y - cy;
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const dx = x - cx;
      const d = depth[row + x];
      sumD += d;
      sumXD += dx * d;
      sumYD += dy * d;
      sumXX += dx * dx;
      sumYY += dy * dy;
    }
  }

  const planeA = sumXX > 1e-12 ? sumXD / sumXX : 0;
  const planeB = sumYY > 1e-12 ? sumYD / sumYY : 0;
  const planeC = n > 0 ? sumD / n : 0;

  const detrended = new Float32Array(n);
  for (let y = 0; y < height; y++) {
    const dy = y - cy;
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const dx = x - cx;
      detrended[row + x] = depth[row + x] - (planeA * dx + planeB * dy + planeC);
    }
  }

  return { detrended, planeA, planeB, planeC };
}

/**
 * Step 2: Weyrich gradient-domain hyperbolic soft compression.
 * Preserves smooth facial/subject curvature (|g| << alpha) while compressing sharp background cliffs (|g| >> alpha).
 */
export function compressGradientsWeyrich(
  field: Float32Array,
  width: number,
  height: number,
  quantile = 0.905
): { gx: Float32Array; gy: Float32Array; alpha: number } {
  const n = width * height;
  const rawGx = new Float32Array(n);
  const rawGy = new Float32Array(n);
  const mags = new Float32Array(n);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const p = row + x;
      const gx = x + 1 < width ? field[p + 1] - field[p] : 0;
      const gy = y + 1 < height ? field[p + width] - field[p] : 0;
      rawGx[p] = gx;
      rawGy[p] = gy;
      mags[p] = Math.hypot(gx, gy);
    }
  }

  const qVal = computeQuantile(mags, clamp(quantile, 0.5, 0.995));
  const alpha = Math.max(qVal, 1e-6);

  const gxOut = new Float32Array(n);
  const gyOut = new Float32Array(n);
  for (let p = 0; p < n; p++) {
    const gxv = rawGx[p];
    const gyv = rawGy[p];
    gxOut[p] = gxv / (1 + Math.abs(gxv) / alpha);
    gyOut[p] = gyv / (1 + Math.abs(gyv) / alpha);
  }

  return { gx: gxOut, gy: gyOut, alpha };
}

/**
 * Computes RHS b = D^T g (negative Neumann divergence) for the SPSD normal equation (-Delta) h = D^T g.
 */
function computeNeumannRhs(
  gx: Float32Array,
  gy: Float32Array,
  width: number,
  height: number
): Float32Array {
  const b = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const p = row + x;
      let val = 0;
      if (x > 0) val += gx[p - 1];
      if (x + 1 < width) val -= gx[p];
      if (y > 0) val += gy[p - width];
      if (y + 1 < height) val -= gy[p];
      b[p] = val;
    }
  }
  return b;
}

/**
 * Applies the symmetric positive semi-definite Neumann negative Laplacian A*u = D^T (D u).
 */
function applyNeumannNegLaplacian(
  u: Float32Array,
  out: Float32Array,
  width: number,
  height: number
): void {
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const p = row + x;
      const c = u[p];
      let sum = 0;
      if (x > 0) sum += c - u[p - 1];
      if (x + 1 < width) sum += c - u[p + 1];
      if (y > 0) sum += c - u[p - width];
      if (y + 1 < height) sum += c - u[p + width];
      out[p] = sum;
    }
  }
}

function runConjugateGradientPoisson(
  b: Float32Array,
  x: Float32Array,
  width: number,
  height: number,
  maxIters: number,
  tolSq: number
): { iterations: number; initialResidualSq: number; finalResidualSq: number } {
  const n = width * height;
  const r = new Float32Array(n);
  const p = new Float32Array(n);
  const Ap = new Float32Array(n);

  applyNeumannNegLaplacian(x, Ap, width, height);
  let rsOld = 0;
  for (let i = 0; i < n; i++) {
    const ri = b[i] - Ap[i];
    r[i] = ri;
    p[i] = ri;
    rsOld += ri * ri;
  }

  const initialResidualSq = rsOld;
  if (rsOld <= tolSq) {
    return { iterations: 0, initialResidualSq, finalResidualSq: rsOld };
  }

  let iter = 0;
  for (; iter < maxIters; iter++) {
    applyNeumannNegLaplacian(p, Ap, width, height);
    let pAp = 0;
    for (let i = 0; i < n; i++) pAp += p[i] * Ap[i];
    if (pAp <= 1e-24) break;

    const alpha = rsOld / pAp;
    let rsNew = 0;
    for (let i = 0; i < n; i++) {
      x[i] += alpha * p[i];
      const ri = r[i] - alpha * Ap[i];
      r[i] = ri;
      rsNew += ri * ri;
    }

    if (rsNew <= tolSq) {
      rsOld = rsNew;
      iter++;
      break;
    }

    const beta = rsNew / rsOld;
    for (let i = 0; i < n; i++) {
      p[i] = r[i] + beta * p[i];
    }
    rsOld = rsNew;
  }

  // Zero-mean gauge normalization
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= Math.max(1, n);
  for (let i = 0; i < n; i++) x[i] -= mean;

  return { iterations: iter, initialResidualSq, finalResidualSq: rsOld };
}

/**
 * Downsamples gradient fields by 4x for coarse-grid Poisson warm-starting:
 * sums along the derivative axis and averages along the orthogonal axis so coarse step amplitudes match.
 */
function downsampleGradients4x(
  gx: Float32Array,
  gy: Float32Array,
  width: number,
  height: number
): { gxCoarse: Float32Array; gyCoarse: Float32Array; cw: number; ch: number } {
  const cw = Math.max(4, Math.floor(width / 4));
  const ch = Math.max(4, Math.floor(height / 4));
  const gxCoarse = new Float32Array(cw * ch);
  const gyCoarse = new Float32Array(cw * ch);

  const sx = width / cw;
  const sy = height / ch;

  for (let cy = 0; cy < ch; cy++) {
    const y0 = Math.floor(cy * sy);
    const y1 = Math.min(height, Math.max(y0 + 1, Math.floor((cy + 1) * sy)));
    const rowCount = y1 - y0;
    for (let cx = 0; cx < cw; cx++) {
      const x0 = Math.floor(cx * sx);
      const x1 = Math.min(width, Math.max(x0 + 1, Math.floor((cx + 1) * sx)));
      const colCount = x1 - x0;

      if (cx + 1 < cw) {
        let sumX = 0;
        for (let y = y0; y < y1; y++) {
          const row = y * width;
          for (let x = x0; x < x1; x++) {
            sumX += gx[row + x];
          }
        }
        gxCoarse[cy * cw + cx] = sumX / rowCount;
      }

      if (cy + 1 < ch) {
        let sumY = 0;
        for (let x = x0; x < x1; x++) {
          for (let y = y0; y < y1; y++) {
            sumY += gy[y * width + x];
          }
        }
        gyCoarse[cy * cw + cx] = sumY / colCount;
      }
    }
  }

  return { gxCoarse, gyCoarse, cw, ch };
}

/**
 * Step 3: 2-level coarse-to-fine Conjugate Gradient Poisson solver (4x coarse warm-start + full-res refinement).
 */
export function solvePoisson2LevelCG(
  gx: Float32Array,
  gy: Float32Array,
  width: number,
  height: number,
  options?: {
    coarseMaxIters?: number;
    fineMaxIters?: number;
    tolSq?: number;
  }
): PoissonSolveResult {
  const t0 = performance.now();
  const coarseMaxIters = options?.coarseMaxIters ?? 600;
  const fineMaxIters = options?.fineMaxIters ?? 160;
  const tolSq = options?.tolSq ?? 1e-12;

  let x0: Float32Array;
  let coarseIterations = 0;

  if (width >= 16 && height >= 16) {
    const { gxCoarse, gyCoarse, cw, ch } = downsampleGradients4x(gx, gy, width, height);
    const bCoarse = computeNeumannRhs(gxCoarse, gyCoarse, cw, ch);
    const xCoarse = new Float32Array(cw * ch);
    const coarseRes = runConjugateGradientPoisson(
      bCoarse,
      xCoarse,
      cw,
      ch,
      coarseMaxIters,
      tolSq
    );
    coarseIterations = coarseRes.iterations;
    x0 = resampleFloat32Bilinear(xCoarse, cw, ch, width, height);
  } else {
    x0 = new Float32Array(width * height);
  }

  const bFine = computeNeumannRhs(gx, gy, width, height);
  const fineRes = runConjugateGradientPoisson(bFine, x0, width, height, fineMaxIters, tolSq);

  // Robust [P02, P99.8] normalization into [0, 1]
  const [p02, p998] = computeQuantiles(x0, [0.02, 0.998]);
  const span = Math.max(p998 - p02, 1e-6);
  const heightNorm = new Float32Array(x0.length);
  for (let i = 0; i < x0.length; i++) {
    heightNorm[i] = clamp01((x0[i] - p02) / span);
  }

  return {
    height: heightNorm,
    coarseIterations,
    fineIterations: fineRes.iterations,
    initialResidualSq: fineRes.initialResidualSq,
    finalResidualSq: fineRes.finalResidualSq,
    solveMs: performance.now() - t0,
  };
}

/**
 * Step 4: Intelligent foreground soft mask combining Bimodal Otsu thresholding with adaptive quantile bounds
 * and 3-pass Gaussian-approximating blur. Avoids flattening large foreground close-up portraits.
 */
export function computeAdaptiveForegroundMask(
  detrended: Float32Array,
  width: number,
  height: number
): AdaptiveMaskResult {
  const n = width * height;
  const [p01, p15, p50, p62, p97, p995] = computeQuantiles(detrended, [
    0.01, 0.15, 0.5, 0.62, 0.97, 0.995,
  ]);
  const histMin = p01;
  const histMax = Math.max(p995, histMin + 1e-6);
  const histSpan = histMax - histMin;

  // 256-bin histogram for Bimodal Otsu
  const BINS = 256;
  const hist = new Uint32Array(BINS);
  for (let i = 0; i < n; i++) {
    const norm = clamp01((detrended[i] - histMin) / histSpan);
    const bin = Math.min(BINS - 1, Math.floor(norm * (BINS - 1)));
    hist[bin]++;
  }

  let totalMean = 0;
  for (let b = 0; b < BINS; b++) {
    totalMean += b * (hist[b] / n);
  }
  let totalVar = 0;
  for (let b = 0; b < BINS; b++) {
    const diff = b - totalMean;
    totalVar += diff * diff * (hist[b] / n);
  }

  let w0 = 0;
  let sum0 = 0;
  let bestBetween = -1;
  let bestBin = 128;

  for (let b = 0; b < BINS - 1; b++) {
    const prob = hist[b] / n;
    w0 += prob;
    if (w0 <= 1e-6) continue;
    const w1 = 1 - w0;
    if (w1 <= 1e-6) break;
    sum0 += b * prob;
    const m0 = sum0 / w0;
    const m1 = (totalMean - sum0) / w1;
    const between = w0 * w1 * (m0 - m1) * (m0 - m1);
    if (between > bestBetween) {
      bestBetween = between;
      bestBin = b;
    }
  }

  const otsuSeparability = totalVar > 1e-9 ? clamp01(bestBetween / totalVar) : 0;
  const otsuThreshold = histMin + (bestBin / (BINS - 1)) * histSpan;

  // Blend Otsu threshold with median quantile based on bimodal separability.
  // When a close-up subject occupies >55% of the frame, Otsu drops below p50, preserving the whole subject.
  const blend = otsuSeparability >= 0.2 ? Math.min(0.92, otsuSeparability * 1.25) : 0;
  const rawLow = p50 + (otsuThreshold - p50) * blend;
  const qLow = clamp(rawLow, p15, p62);
  const qHigh = Math.max(qLow + 1e-5, p97);
  const invSpan = 1 / (qHigh - qLow);

  const rawMask = new Float32Array(n);
  let fgCount = 0;
  for (let i = 0; i < n; i++) {
    const t = clamp01((detrended[i] - qLow) * invSpan);
    const s = t * t * (3 - 2 * t); // cubic Hermite smoothstep
    rawMask[i] = s;
    if (s >= 0.5) fgCount++;
  }

  const blurRadius = Math.max(1, Math.round(Math.max(width, height) / 120));
  const mask = separableBoxBlurPasses(rawMask, width, height, blurRadius, 3);

  return {
    mask,
    otsuThreshold,
    otsuSeparability,
    qLow,
    qHigh,
    foregroundCoverage: fgCount / Math.max(1, n),
  };
}

/**
 * Full 5-stage Float32 Gradient-Domain Poisson Bas-Relief synthesis pipeline:
 *  1) Least-squares plane detrending
 *  2) Weyrich gradient hyperbolic soft compression (P90.5)
 *  3) 2-level coarse-to-fine CG Poisson solver (4x warm start + full-res refinement)
 *  4) Adaptive Bimodal Otsu + quantile foreground soft mask + 3-pass blur
 *  5) Dual-scale tanh detail fusion with zero-noise background gating:
 *       detailGate = 0.15 * f_keep + (1 - 0.15 * f_keep) * M
 *     (At flattenBackground = 1.0 => f_keep = 0 => background detail weight = 0.0 -> mirror-smooth base.)
 */
export function synthesizePoissonBasRelief(
  depthField: Float32Array,
  width: number,
  height: number,
  options: PoissonReliefOptions = {}
): PoissonReliefResult {
  const t0 = performance.now();
  const n = width * height;
  if (depthField.length !== n) {
    throw new Error(`Depth field length (${depthField.length}) does not match ${width}x${height}.`);
  }

  const flattenBackground = clamp01(options.flattenBackground ?? 0.65);
  const detailStrength = clamp01(options.detailStrength ?? 0.5);
  const depthSharpen = clamp(options.depthSharpen ?? 1.0, 0, 1.5);
  const fKeep = 1 - flattenBackground;

  // Step 1: Least-squares plane detrending
  const detrend = detrendPlaneFloat32(depthField, width, height);

  // Step 2: Weyrich hyperbolic gradient compression
  const comp = compressGradientsWeyrich(
    detrend.detrended,
    width,
    height,
    options.gradientQuantile ?? 0.905
  );

  // Step 3: 2-level coarse-to-fine CG Poisson solve
  const poisson = solvePoisson2LevelCG(comp.gx, comp.gy, width, height, {
    coarseMaxIters: options.coarseMaxIters ?? 600,
    fineMaxIters: options.fineMaxIters ?? 160,
    tolSq: options.cgToleranceSq ?? 1e-12,
  });

  // Step 4: Adaptive bimodal Otsu + quantile foreground soft mask
  const fg = computeAdaptiveForegroundMask(detrend.detrended, width, height);

  // Step 5: Local depth high-pass + dual-scale tanh luminance detail fusion
  const maxDim = Math.max(width, height);

  // Normalize detrended depth to [0, 1] for scale-invariant local depth high-pass
  const [d02, d995] = computeQuantiles(detrend.detrended, [0.02, 0.995]);
  const dSpan = Math.max(d995 - d02, 1e-6);
  const depthNorm = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    depthNorm[i] = clamp01((detrend.detrended[i] - d02) / dSpan);
  }
  const rDepthHp = Math.max(2, Math.round(maxDim / 30));
  const depthLow = separableBoxBlurPasses(depthNorm, width, height, rDepthHp, 3);
  const poissonLow = separableBoxBlurPasses(poisson.height, width, height, rDepthHp, 3);

  let lumFineHp: Float32Array | null = null;
  let lumMidHp: Float32Array | null = null;
  if (options.luminance && options.luminance.length === n && detailStrength > 1e-4) {
    const lum = options.luminance;
    const finePasses = Math.max(2, Math.round(width / 70));
    const lumFineLow = separableBoxBlurPasses(lum, width, height, 1, finePasses);
    const rMid = Math.max(2, Math.round(maxDim / 45));
    const lumMidLow = separableBoxBlurPasses(lum, width, height, rMid, 3);

    lumFineHp = new Float32Array(n);
    lumMidHp = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      lumFineHp[i] = lum[i] - lumFineLow[i];
      lumMidHp[i] = lum[i] - lumMidLow[i];
    }
  }

  const zRaw = new Float32Array(n);
  const bgDetailBase = 0.15 * fKeep;
  for (let i = 0; i < n; i++) {
    const m = fg.mask[i];
    // (1) Background-flattened Poisson base
    const baseTerm = poisson.height[i] * (fKeep + (1 - fKeep) * m);
    // (2) Bounded halo-free foreground 3D depth sharpening:
    //     tanh saturation prevents sharp real-photo silhouette cliffs from stealing Z-budget.
    const pHp = poisson.height[i] - poissonLow[i];
    const dHp = depthNorm[i] - depthLow[i];
    const sharpenTerm =
      depthSharpen * m * m * (0.28 * Math.tanh(5.0 * pHp) + 0.16 * Math.tanh(4.0 * dHp));
    // (3) Zero-noise background-gated dual-scale tanh micro-detail fusion
    let detailTerm = 0;
    if (lumFineHp && lumMidHp) {
      const detailGate = bgDetailBase + (1 - bgDetailBase) * m;
      const micro = 0.16 * Math.tanh(4 * lumFineHp[i]) + 0.16 * Math.tanh(3 * lumMidHp[i]);
      detailTerm = detailStrength * detailGate * micro;
    }
    zRaw[i] = baseTerm + sharpenTerm + detailTerm;
  }

  // Step 6: Robust [P01, P99.8] normalization into [0, 1]
  // Note: when flattenBackground === 1.0, preserve exact 0 baseline where M===0 by anchoring low bound at >= 0
  const [p01, p998] = computeQuantiles(zRaw, [0.01, 0.998]);
  const lowBound = flattenBackground >= 0.999 ? Math.max(0, p01) : p01;
  const highBound = Math.max(p998, lowBound + 1e-6);
  const invRange = 1 / (highBound - lowBound);

  const heightNormalized = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    heightNormalized[i] = clamp01((zRaw[i] - lowBound) * invRange);
  }

  return {
    heightNormalized,
    detrended: detrend.detrended,
    poissonBase: poisson.height,
    foregroundMask: fg.mask,
    stats: {
      planeA: detrend.planeA,
      planeB: detrend.planeB,
      planeC: detrend.planeC,
      alphaThreshold: comp.alpha,
      coarseIterations: poisson.coarseIterations,
      fineIterations: poisson.fineIterations,
      initialResidualSq: poisson.initialResidualSq,
      finalResidualSq: poisson.finalResidualSq,
      otsuThreshold: fg.otsuThreshold,
      otsuSeparability: fg.otsuSeparability,
      foregroundCoverage: fg.foregroundCoverage,
      poissonSolveMs: poisson.solveMs,
      totalPipelineMs: performance.now() - t0,
    },
  };
}
