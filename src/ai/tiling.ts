import { ComputeProviderError } from './types';

export interface TiledUpscaleOptions {
  /** Tile size in source pixels (default 128, clamped 32..192 to prevent browser/mobile OOM) */
  tileSizePx?: number;
  /** Overlap feather margin in source pixels (default 16, clamped 4..32) */
  overlapPx?: number;
  /** AbortSignal to cancel between tiles */
  signal?: AbortSignal;
  /** Per-tile progress callback */
  onTileProgress?: (tileIndex: number, tileCount: number) => void;
}

export interface TileRunInput {
  /** Planar NCHW Float32 RGB in [0, 1] of length 3 * tileWidth * tileHeight */
  chwRgb: Float32Array;
  tileWidth: number;
  tileHeight: number;
}

export type TileInferenceRunner = (input: TileRunInput) => Promise<Float32Array> | Float32Array;

export interface TilePlanRect {
  /** Source rectangle top-left (clamped to image bounds) */
  srcX: number;
  srcY: number;
  srcW: number;
  srcH: number;
  /** Effective overlap margins on each side in source pixels (0 on outer image border) */
  padLeft: number;
  padRight: number;
  padTop: number;
  padBottom: number;
}

/**
 * Computes a complete covering set of overlapping source tiles for OOM-safe 4x super-resolution.
 */
export function computeTileGrid(
  width: number,
  height: number,
  tileSizePx = 128,
  overlapPx = 16
): TilePlanRect[] {
  const tileSize = Math.max(32, Math.min(192, Math.round(tileSizePx)));
  const overlap = Math.max(4, Math.min(Math.floor(tileSize / 3), Math.round(overlapPx)));
  const step = Math.max(16, tileSize - overlap * 2);

  const xStarts: number[] = [];
  for (let x = 0; x < width; x += step) {
    const start = Math.max(0, Math.min(x, Math.max(0, width - tileSize)));
    if (xStarts.length === 0 || xStarts[xStarts.length - 1] !== start) {
      xStarts.push(start);
    }
    if (start + tileSize >= width) break;
  }
  if (xStarts.length === 0) xStarts.push(0);

  const yStarts: number[] = [];
  for (let y = 0; y < height; y += step) {
    const start = Math.max(0, Math.min(y, Math.max(0, height - tileSize)));
    if (yStarts.length === 0 || yStarts[yStarts.length - 1] !== start) {
      yStarts.push(start);
    }
    if (start + tileSize >= height) break;
  }
  if (yStarts.length === 0) yStarts.push(0);

  const rects: TilePlanRect[] = [];
  for (let yi = 0; yi < yStarts.length; yi++) {
    const srcY = yStarts[yi];
    const srcH = Math.min(tileSize, height - srcY);
    for (let xi = 0; xi < xStarts.length; xi++) {
      const srcX = xStarts[xi];
      const srcW = Math.min(tileSize, width - srcX);
      rects.push({
        srcX,
        srcY,
        srcW,
        srcH,
        padLeft: srcX > 0 ? overlap : 0,
        padRight: srcX + srcW < width ? overlap : 0,
        padTop: srcY > 0 ? overlap : 0,
        padBottom: srcY + srcH < height ? overlap : 0,
      });
    }
  }
  return rects;
}

function featherWeight1D(pos: number, length: number, padStart: number, padEnd: number): number {
  let w = 1.0;
  if (padStart > 0 && pos < padStart) {
    const t = (pos + 0.5) / padStart;
    w = Math.min(w, t * t * (3 - 2 * t));
  }
  const distEnd = length - 1 - pos;
  if (padEnd > 0 && distEnd < padEnd) {
    const t = (distEnd + 0.5) / padEnd;
    w = Math.min(w, t * t * (3 - 2 * t));
  }
  return Math.max(1e-4, w);
}

/**
 * Runs 4x tiled super-resolution (e.g. realesr-general-x4v3) with smooth Hermite overlap feathering
 * so adjacent tiles blend with zero visible seams and bounded peak RAM/VRAM.
 * Preserves alpha channel via bilinear 4x upscaling.
 */
export async function runTiledUpscale4x(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  tileRunner: TileInferenceRunner,
  options: TiledUpscaleOptions = {}
): Promise<{ rgba: Uint8ClampedArray; width: number; height: number; tileCount: number }> {
  if (width < 2 || height < 2 || rgba.length < width * height * 4) {
    throw new Error('Invalid RGBA input for tiled 4x upscale.');
  }

  const SCALE = 4;
  const outW = width * SCALE;
  const outH = height * SCALE;
  const tiles = computeTileGrid(width, height, options.tileSizePx ?? 128, options.overlapPx ?? 16);

  const accumR = new Float32Array(outW * outH);
  const accumG = new Float32Array(outW * outH);
  const accumB = new Float32Array(outW * outH);
  const accumW = new Float32Array(outW * outH);

  for (let ti = 0; ti < tiles.length; ti++) {
    if (options.signal?.aborted) {
      throw new ComputeProviderError('ABORTED', 'Tiled 4x upscale cancelled by user.', {
        recoverable: true,
      });
    }

    const rect = tiles[ti];
    const tw = rect.srcW;
    const th = rect.srcH;
    const planeSize = tw * th;
    const chwRgb = new Float32Array(3 * planeSize);

    // Pack RGB tile into planar NCHW [0, 1] (compositing semi-transparent pixels cleanly over white)
    for (let y = 0; y < th; y++) {
      const sy = rect.srcY + y;
      for (let x = 0; x < tw; x++) {
        const sx = rect.srcX + x;
        const srcIdx = (sy * width + sx) * 4;
        const a = rgba[srcIdx + 3] / 255;
        const r = (rgba[srcIdx] * a + 255 * (1 - a)) / 255;
        const g = (rgba[srcIdx + 1] * a + 255 * (1 - a)) / 255;
        const b = (rgba[srcIdx + 2] * a + 255 * (1 - a)) / 255;
        const p = y * tw + x;
        chwRgb[p] = r;
        chwRgb[planeSize + p] = g;
        chwRgb[2 * planeSize + p] = b;
      }
    }

    const outTileChw = await tileRunner({ chwRgb, tileWidth: tw, tileHeight: th });
    const outTw = tw * SCALE;
    const outTh = th * SCALE;
    const outPlane = outTw * outTh;
    if (outTileChw.length < 3 * outPlane) {
      throw new ComputeProviderError(
        'JOB_FAILED',
        `4x tile runner returned insufficient buffer length (${outTileChw.length} < ${3 * outPlane}).`
      );
    }

    const padL = rect.padLeft * SCALE;
    const padR = rect.padRight * SCALE;
    const padT = rect.padTop * SCALE;
    const padB = rect.padBottom * SCALE;

    // Precompute separable 1D feather weights
    const wx = new Float32Array(outTw);
    for (let x = 0; x < outTw; x++) wx[x] = featherWeight1D(x, outTw, padL, padR);
    const wy = new Float32Array(outTh);
    for (let y = 0; y < outTh; y++) wy[y] = featherWeight1D(y, outTh, padT, padB);

    const dstBaseX = rect.srcX * SCALE;
    const dstBaseY = rect.srcY * SCALE;

    for (let y = 0; y < outTh; y++) {
      const dy = dstBaseY + y;
      const wRow = wy[y];
      const dstRowOff = dy * outW + dstBaseX;
      const srcRowOff = y * outTw;
      for (let x = 0; x < outTw; x++) {
        const w = wRow * wx[x];
        const sp = srcRowOff + x;
        const dp = dstRowOff + x;
        accumR[dp] += outTileChw[sp] * w;
        accumG[dp] += outTileChw[outPlane + sp] * w;
        accumB[dp] += outTileChw[2 * outPlane + sp] * w;
        accumW[dp] += w;
      }
    }

    options.onTileProgress?.(ti + 1, tiles.length);
  }

  // Normalize feathered channels & bilinear-upscale alpha channel
  const outRgba = new Uint8ClampedArray(outW * outH * 4);
  for (let y = 0; y < outH; y++) {
    const sy = Math.min(height - 1, (y + 0.5) / SCALE - 0.5);
    const y0 = Math.max(0, Math.floor(sy));
    const y1 = Math.min(height - 1, y0 + 1);
    const fy = Math.max(0, sy - y0);
    for (let x = 0; x < outW; x++) {
      const p = y * outW + x;
      const invW = accumW[p] > 0 ? 1 / accumW[p] : 1;
      const outIdx = p * 4;
      outRgba[outIdx] = Math.round(Math.max(0, Math.min(1, accumR[p] * invW)) * 255);
      outRgba[outIdx + 1] = Math.round(Math.max(0, Math.min(1, accumG[p] * invW)) * 255);
      outRgba[outIdx + 2] = Math.round(Math.max(0, Math.min(1, accumB[p] * invW)) * 255);

      const sx = Math.min(width - 1, (x + 0.5) / SCALE - 0.5);
      const x0 = Math.max(0, Math.floor(sx));
      const x1 = Math.min(width - 1, x0 + 1);
      const fx = Math.max(0, sx - x0);
      const a00 = rgba[(y0 * width + x0) * 4 + 3];
      const a10 = rgba[(y0 * width + x1) * 4 + 3];
      const a01 = rgba[(y1 * width + x0) * 4 + 3];
      const a11 = rgba[(y1 * width + x1) * 4 + 3];
      const aTop = a00 + (a10 - a00) * fx;
      const aBot = a01 + (a11 - a01) * fx;
      outRgba[outIdx + 3] = Math.round(aTop + (aBot - aTop) * fy);
    }
  }

  return { rgba: outRgba, width: outW, height: outH, tileCount: tiles.length };
}
