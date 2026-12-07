export type ImageKind = 'photo' | 'colorgraphic' | 'graphic';

export interface ImageClassificationReport {
  kind: ImageKind;
  originalWidth: number;
  originalHeight: number;
  analyzedWidth: number;
  analyzedHeight: number;
  uniqueQuantizedColors: number;
  smoothGradientRatio: number;
  highSaturationRatio: number;
  isLowRes: boolean;
  recommendAiRelief: boolean;
  recommendAiUpscale: boolean;
}

/**
 * Pure RGBA pixel classifier operating on a lightweight <= 96x96 thumbnail.
 * Distinguishes continuous-tone photos (ideal for AI 3D bas-relief) from flat vector-like
 * graphics/logos and flags low-resolution inputs (< 500px) that benefit from AI 4x upscaling.
 */
export function classifyImageRgba(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  originalWidth = width,
  originalHeight = height
): ImageClassificationReport {
  if (width < 2 || height < 2 || rgba.length < width * height * 4) {
    throw new Error('Invalid RGBA buffer provided to classifyImageRgba.');
  }

  // Downsample via nearest-grid sampling to at most 96x96 for sub-millisecond classification
  const maxSide = 96;
  const scale = Math.min(1, maxSide / Math.max(width, height));
  const aw = Math.max(2, Math.round(width * scale));
  const ah = Math.max(2, Math.round(height * scale));

  const lum = new Float32Array(aw * ah);
  // 15-bit RGB bitset (32768 buckets -> 4096 bytes) + 64-bin luminance bitset (handles B&W photos)
  const colorSeen = new Uint8Array(32768);
  const lumSeen = new Uint8Array(64);
  let uniqueQuantizedColors = 0;
  let uniqueLumBins = 0;
  let highSatPixels = 0;
  let opaquePixels = 0;

  for (let y = 0; y < ah; y++) {
    const sy = Math.min(height - 1, Math.floor(((y + 0.5) * height) / ah));
    for (let x = 0; x < aw; x++) {
      const sx = Math.min(width - 1, Math.floor(((x + 0.5) * width) / aw));
      const idx = (sy * width + sx) * 4;
      const a = rgba[idx + 3] / 255;
      // Composite transparent pixels over white
      const r = Math.round(rgba[idx] * a + 255 * (1 - a));
      const g = Math.round(rgba[idx + 1] * a + 255 * (1 - a));
      const b = Math.round(rgba[idx + 2] * a + 255 * (1 - a));

      const yLum = 0.299 * r + 0.587 * g + 0.114 * b;
      lum[y * aw + x] = yLum;

      if (a > 0.15) {
        opaquePixels++;
        const bucket = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3);
        if (colorSeen[bucket] === 0) {
          colorSeen[bucket] = 1;
          uniqueQuantizedColors++;
        }
        const lBin = Math.min(63, Math.floor(yLum / 4));
        if (lumSeen[lBin] === 0) {
          lumSeen[lBin] = 1;
          uniqueLumBins++;
        }
        const maxC = Math.max(r, g, b);
        const minC = Math.min(r, g, b);
        if (maxC > 40 && (maxC - minC) / maxC > 0.35) {
          highSatPixels++;
        }
      }
    }
  }

  let smoothPairs = 0;
  let totalPairs = 0;
  for (let y = 0; y < ah; y++) {
    const row = y * aw;
    for (let x = 0; x < aw; x++) {
      const v = lum[row + x];
      if (x + 1 < aw) {
        const d = Math.abs(lum[row + x + 1] - v);
        if (d > 0.75 && d < 35) smoothPairs++;
        totalPairs++;
      }
      if (y + 1 < ah) {
        const d = Math.abs(lum[row + aw + x] - v);
        if (d > 0.75 && d < 35) smoothPairs++;
        totalPairs++;
      }
    }
  }

  const smoothGradientRatio = totalPairs > 0 ? smoothPairs / totalPairs : 0;
  const highSaturationRatio = opaquePixels > 0 ? highSatPixels / opaquePixels : 0;

  let kind: ImageKind = 'graphic';
  if (
    (smoothGradientRatio >= 0.34 && uniqueQuantizedColors > 220) ||
    (smoothGradientRatio >= 0.44 && uniqueQuantizedColors >= 48) ||
    (smoothGradientRatio >= 0.52 && uniqueLumBins >= 24)
  ) {
    kind = 'photo';
  } else if (highSaturationRatio > 0.08 && uniqueQuantizedColors > 4) {
    kind = 'colorgraphic';
  }

  const maxOrig = Math.max(originalWidth, originalHeight);
  const minOrig = Math.min(originalWidth, originalHeight);
  const isLowRes = maxOrig < 500 || minOrig < 300;

  return {
    kind,
    originalWidth,
    originalHeight,
    analyzedWidth: aw,
    analyzedHeight: ah,
    uniqueQuantizedColors,
    smoothGradientRatio: Number(smoothGradientRatio.toFixed(4)),
    highSaturationRatio: Number(highSaturationRatio.toFixed(4)),
    isLowRes,
    recommendAiRelief: kind === 'photo',
    recommendAiUpscale: isLowRes,
  };
}

/**
 * Browser helper: decodes an uploaded PNG/JPG/WebP Blob into a tiny <= 96x96 canvas
 * and runs `classifyImageRgba` with zero external dependencies.
 */
export async function classifyImageFileInBrowser(
  file: Blob
): Promise<ImageClassificationReport> {
  const url = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Failed to decode image for classification.'));
      el.src = url;
    });
    const origW = Math.max(2, img.naturalWidth || 2);
    const origH = Math.max(2, img.naturalHeight || 2);
    const scale = Math.min(1, 96 / Math.max(origW, origH));
    const w = Math.max(2, Math.round(origW * scale));
    const h = Math.max(2, Math.round(origH * scale));
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D context unavailable.');
    ctx.drawImage(img, 0, 0, w, h);
    const imgData = ctx.getImageData(0, 0, w, h);
    return classifyImageRgba(imgData.data, w, h, origW, origH);
  } finally {
    URL.revokeObjectURL(url);
  }
}
