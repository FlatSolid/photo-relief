import { describe, expect, it } from 'vitest';
import {
  analyzeMeshTopology,
  buildWatertightHeightmapMesh,
  classifyImageRgba,
  compressGradientsWeyrich,
  computeAdaptiveForegroundMask,
  detrendPlaneFloat32,
  extractLuminanceFloat32,
  generateReliefFromImage,
  mirrorFloat32Horizontal,
  resampleFloat32Bicubic,
  resampleFloat32Bilinear,
  solvePoisson2LevelCG,
  synthesizePoissonBasRelief,
  toNonIndexedPositions,
  verifyBinaryStl,
  type ReliefCropShape,
} from '../src/index';

/**
 * Generates a synthetic "Cat in Noisy Grass & Trees" scene (RGBA + Float32 relative depth)
 * with strong perspective ground ramp, noisy high-frequency grass blades, dark eyes, white muzzle,
 * and whiskers — challenging both luminance heightmaps and naive depth scaling.
 */
function buildSyntheticCatMeadowScene(width = 160, height = 120): {
  rgba: Uint8ClampedArray;
  depth: Float32Array;
  bgMask: Uint8Array;
  fgMask: Uint8Array;
} {
  const rgba = new Uint8ClampedArray(width * height * 4);
  const depth = new Float32Array(width * height);
  const bgMask = new Uint8Array(width * height);
  const fgMask = new Uint8Array(width * height);

  let seed = 1337;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  for (let y = 0; y < height; y++) {
    const ny = y / (height - 1);
    for (let x = 0; x < width; x++) {
      const nx = x / (width - 1);
      const p = y * width + x;
      const idx = p * 4;

      let r: number;
      let g: number;
      let b: number;
      let d: number;

      if (ny < 0.56) {
        r = Math.round(92 + ny * 90);
        g = Math.round(150 + ny * 80);
        b = Math.round(235 + ny * 18);
        d = 0.08 + ny * 0.14;
        const canopyY = 0.24 + 0.08 * Math.sin(nx * 19.0) + 0.05 * Math.cos(nx * 31.0);
        if (ny > canopyY) {
          const foliage = 0.5 + 0.5 * Math.sin(nx * 47 + ny * 39);
          r = Math.round(26 + foliage * 24);
          g = Math.round(82 + foliage * 46);
          b = Math.round(30 + foliage * 18);
          d = 0.22 + (ny - canopyY) * 0.3;
        }
      } else {
        const blade = Math.sin(x * 1.9 + Math.sin(y * 0.7) * 2.0) * 0.5 + 0.5;
        const jitter = (rand() - 0.5) * 48;
        r = Math.max(0, Math.min(255, Math.round(78 + blade * 42 + jitter)));
        g = Math.max(0, Math.min(255, Math.round(140 + blade * 55 + jitter)));
        b = Math.max(0, Math.min(255, Math.round(24 + blade * 24 + jitter * 0.5)));
        d = 0.3 + (ny - 0.56) * 0.75; // strong perspective tilt
      }

      const dxH = (nx - 0.5) / 0.19;
      const dyH = (ny - 0.5) / 0.22;
      const rHead = Math.hypot(dxH, dyH);

      const dxB = (nx - 0.5) / 0.21;
      const dyB = (ny - 0.85) / 0.24;
      const rBody = Math.hypot(dxB, dyB);

      const leftEar =
        nx > 0.31 && nx < 0.43 && ny > 0.18 && ny < 0.4 && ny > 0.18 + Math.abs(nx - 0.34) * 1.6;
      const rightEar =
        nx > 0.57 && nx < 0.69 && ny > 0.18 && ny < 0.4 && ny > 0.18 + Math.abs(nx - 0.66) * 1.6;

      let isCat = false;
      let catDepth = 0;

      if (rBody <= 1) {
        isCat = true;
        const dome = Math.sqrt(Math.max(0, 1 - rBody * rBody));
        catDepth = Math.max(catDepth, 1.35 + dome * 0.55);
        const shade = 0.65 + 0.35 * dome;
        r = Math.round(196 * shade);
        g = Math.round(115 * shade);
        b = Math.round(48 * shade);
        if (Math.hypot((nx - 0.5) / 0.1, (ny - 0.85) / 0.15) < 1) {
          r = 242;
          g = 236;
          b = 224;
        }
      }

      if (leftEar || rightEar) {
        isCat = true;
        catDepth = Math.max(catDepth, 1.55);
        r = 185;
        g = 110;
        b = 52;
      }

      if (rHead <= 1) {
        isCat = true;
        const dome = Math.sqrt(Math.max(0, 1 - rHead * rHead));
        catDepth = Math.max(catDepth, 1.65 + dome * 0.65);
        const shade = 0.6 + 0.4 * dome;
        r = Math.round(212 * shade);
        g = Math.round(126 * shade);
        b = Math.round(52 * shade);

        const rMuz = Math.hypot((nx - 0.5) / 0.085, (ny - 0.58) / 0.075);
        if (rMuz < 1) {
          const mDome = Math.sqrt(1 - rMuz * rMuz);
          catDepth += mDome * 0.18;
          r = 244;
          g = 240;
          b = 232;
        }
        const eyeL = Math.hypot((nx - 0.435) / 0.028, (ny - 0.45) / 0.036);
        const eyeR = Math.hypot((nx - 0.565) / 0.028, (ny - 0.45) / 0.036);
        if (eyeL < 1 || eyeR < 1) {
          r = 18;
          g = 24;
          b = 34;
          catDepth += 0.05;
        }
        if (Math.abs(ny - 0.56) < 0.01 && Math.abs(nx - 0.5) > 0.06 && Math.abs(nx - 0.5) < 0.2) {
          r = 250;
          g = 250;
          b = 250;
        }
      }

      if (isCat) {
        d = catDepth;
        fgMask[p] = 1;
      } else {
        bgMask[p] = 1;
      }

      rgba[idx] = r;
      rgba[idx + 1] = g;
      rgba[idx + 2] = b;
      rgba[idx + 3] = 255;
      depth[p] = d;
    }
  }

  return { rgba, depth, bgMask, fgMask };
}

function stdDevOf(values: number[]): number {
  const mean = values.reduce((s, v) => s + v, 0) / Math.max(1, values.length);
  const variance =
    values.reduce((s, v) => s + (v - mean) * (v - mean), 0) / Math.max(1, values.length);
  return Math.sqrt(variance);
}

describe('@flatsolid/photo-relief: Float32 Poisson Bas-Relief, Engraved Stamp & Watertight Mesh', () => {
  it('removes linear perspective tilt cleanly via least-squares plane detrending', () => {
    const w = 64;
    const h = 48;
    const tilted = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        tilted[y * w + x] = 0.03 * x - 0.08 * y + 2.5;
      }
    }
    const { detrended, planeA, planeB } = detrendPlaneFloat32(tilted, w, h);
    expect(planeA).toBeCloseTo(0.03, 5);
    expect(planeB).toBeCloseTo(-0.08, 5);
    let maxAbs = 0;
    for (let i = 0; i < detrended.length; i++) {
      maxAbs = Math.max(maxAbs, Math.abs(detrended[i]));
    }
    expect(maxAbs).toBeLessThan(1e-4);
  });

  it('converges 2-level coarse-to-fine CG Poisson solver to tiny residual in milliseconds', () => {
    const { depth } = buildSyntheticCatMeadowScene(120, 90);
    const detrend = detrendPlaneFloat32(depth, 120, 90);
    const comp = compressGradientsWeyrich(detrend.detrended, 120, 90, 0.905);
    const solved = solvePoisson2LevelCG(comp.gx, comp.gy, 120, 90);

    expect(solved.coarseIterations).toBeGreaterThan(0);
    expect(solved.finalResidualSq).toBeLessThan(solved.initialResidualSq * 1e-4 + 1e-8);
    expect(solved.solveMs).toBeLessThan(500);
  });

  it('preserves large close-up foreground subjects via Bimodal Otsu adaptive mask (beating naive P50)', () => {
    const w = 80;
    const h = 80;
    const depth = new Float32Array(w * h);
    let fgPixels = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const nx = (x / (w - 1)) * 2 - 1;
        const ny = (y / (h - 1)) * 2 - 1;
        const r = Math.hypot(nx, ny);
        const p = y * w + x;
        if (r <= 0.93) {
          depth[p] = 1.6 + 0.4 * Math.sqrt(Math.max(0, 1 - (r / 0.93) ** 2));
          fgPixels++;
        } else {
          depth[p] = 0.1;
        }
      }
    }
    const detrend = detrendPlaneFloat32(depth, w, h);
    const res = computeAdaptiveForegroundMask(detrend.detrended, w, h);

    expect(res.otsuSeparability).toBeGreaterThan(0.5);
    expect(res.foregroundCoverage).toBeGreaterThan(0.58);
    expect(fgPixels / (w * h)).toBeGreaterThan(0.6);
  });

  it('suppresses noisy background variance by >17x and yields mirror-smooth 0-noise backing at flattenBackground = 1.0', () => {
    const { rgba, depth, bgMask } = buildSyntheticCatMeadowScene(120, 90);
    const lum = extractLuminanceFloat32(rgba, 120, 90);

    const naiveBrightness = generateReliefFromImage(
      { rgba, width: 120, height: 90 },
      { mode: 'brightness-heightmap', gridResolution: 120, generateStl: false }
    );
    const flatHigh = synthesizePoissonBasRelief(depth, 120, 90, {
      flattenBackground: 0.92,
      detailStrength: 0.55,
      luminance: lum,
    });
    const flat100 = synthesizePoissonBasRelief(depth, 120, 90, {
      flattenBackground: 1.0,
      detailStrength: 0.75,
      luminance: lum,
    });

    const naiveBgVals: number[] = [];
    const flatHighBgVals: number[] = [];
    const deepBgVals: number[] = [];
    for (let i = 0; i < bgMask.length; i++) {
      if (bgMask[i] === 1 && flat100.foregroundMask[i] < 0.005) {
        naiveBgVals.push(naiveBrightness.heightNormalized[i]);
        flatHighBgVals.push(flatHigh.heightNormalized[i]);
        deepBgVals.push(flat100.heightNormalized[i]);
      }
    }

    expect(deepBgVals.length).toBeGreaterThan(1000);
    const naiveStd = stdDevOf(naiveBgVals);
    const flatHighStd = stdDevOf(flatHighBgVals);
    const flat100Std = stdDevOf(deepBgVals);

    // >50x background variance suppression at flattenBackground = 0.92, and >50x std-dev (>17x) flattening at 1.0
    const varianceReduction = (naiveStd * naiveStd) / Math.max(flatHighStd * flatHighStd, 1e-12);
    expect(varianceReduction).toBeGreaterThan(50);
    expect(naiveStd / Math.max(flat100Std, 1e-6)).toBeGreaterThan(50);
    // At flattenBackground = 1.0, background detail weight is identically 0 -> mirror-smooth backing
    expect(flat100Std).toBeLessThan(0.002);
  });

  it('mirrors engraved stamps horizontally by default and inverts relief depth cleanly', () => {
    const w = 64;
    const h = 48;
    const rgba = new Uint8ClampedArray(w * h * 4);
    const depth = new Float32Array(w * h);
    // Asymmetric peak on the LEFT side (x around 20% of width)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const p = y * w + x;
        const dx = (x / (w - 1) - 0.25) / 0.14;
        const dy = (y / (h - 1) - 0.5) / 0.2;
        const r = Math.hypot(dx, dy);
        depth[p] = r < 1 ? 2.0 + Math.sqrt(1 - r * r) : 0.2;
        const shade = r < 1 ? 220 : 60;
        rgba[p * 4] = shade;
        rgba[p * 4 + 1] = shade;
        rgba[p * 4 + 2] = shade;
        rgba[p * 4 + 3] = 255;
      }
    }

    const raised = generateReliefFromImage(
      { rgba, width: w, height: h, depthField: depth, depthWidth: w, depthHeight: h },
      { mode: 'poisson-relief', widthMm: 60, gridResolution: 64, generateStl: false }
    );
    const stamp = generateReliefFromImage(
      { rgba, width: w, height: h, depthField: depth, depthWidth: w, depthHeight: h },
      { mode: 'engraved-stamp', widthMm: 60, gridResolution: 64 }
    );

    expect(raised.mirrorX).toBe(false);
    expect(stamp.mirrorX).toBe(true);
    expect(stamp.verifiedMetrics.isWatertight).toBe(true);
    expect(stamp.verifiedMetrics.boundaryEdges).toBe(0);
    expect(stamp.verifiedMetrics.nonManifoldEdges).toBe(0);

    // Find horizontal center of raised peak (left side) vs engraved cavity minimum (right side due to mirrorX)
    const midY = Math.floor(raised.rows / 2);
    let raisedMaxX = 0;
    let raisedMaxVal = -Infinity;
    let stampMinX = 0;
    let stampMinVal = Infinity;
    for (let x = 0; x < raised.cols; x++) {
      const rv = raised.heightNormalized[midY * raised.cols + x];
      if (rv > raisedMaxVal) {
        raisedMaxVal = rv;
        raisedMaxX = x;
      }
      const sv = stamp.heightNormalized[midY * stamp.cols + x];
      if (sv < stampMinVal) {
        stampMinVal = sv;
        stampMinX = x;
      }
    }
    expect(raisedMaxX).toBeLessThan(raised.cols * 0.4);
    expect(stampMinX).toBeGreaterThan(stamp.cols * 0.6);

    // Verify mirrorFloat32Horizontal is an exact involution
    const mirrored = mirrorFloat32Horizontal(depth, w, h);
    const doubleMirrored = mirrorFloat32Horizontal(mirrored, w, h);
    expect(doubleMirrored).toEqual(depth);
  });

  it('builds 0/0/0 watertight Raised Relief & Binary STL across all crop shapes including oval, circle, rounded & heart', () => {
    const { rgba, depth } = buildSyntheticCatMeadowScene(120, 90);

    const raised = generateReliefFromImage(
      { rgba, width: 120, height: 90, depthField: depth, depthWidth: 120, depthHeight: 90 },
      {
        mode: 'poisson-relief',
        widthMm: 90,
        baseThicknessMm: 1.5,
        reliefDepthMm: 2.5,
        gridResolution: 100,
        flattenBackground: 0.85,
        detailStrength: 0.55,
      }
    );
    expect(raised.mirrorX).toBe(false);
    expect(raised.stl).toBeInstanceOf(Uint8Array);
    expect(raised.stlSizeBytes).toBe(84 + raised.mesh.triangleCount * 50);
    expect(raised.verifiedMetrics.isWatertight).toBe(true);
    expect(raised.verifiedMetrics.boundaryEdges).toBe(0);
    expect(raised.verifiedMetrics.nonManifoldEdges).toBe(0);
    expect(raised.verifiedMetrics.orientationMismatches).toBe(0);
    expect(raised.verifiedMetrics.volumeCm3).toBeGreaterThan(0);
    expect(raised.verifiedMetrics.sizeXMm).toBeCloseTo(90, 1);
    expect(raised.mesh.boundingBoxMm.min.z).toBeCloseTo(0, 4);
    expect(raised.preflight.isWatertight).toBe(true);
    expect(raised.preflight.warnings).toEqual([]);

    // Verify non-indexed helper matches triangle count
    const soup = toNonIndexedPositions(raised.mesh);
    expect(soup.length).toBe(raised.mesh.triangleCount * 9);

    // Verify ALL 6 crop shapes + raised frame produce 0/0/0 watertight positive-volume meshes & STLs
    const shapes: ReliefCropShape[] = [
      'rectangle',
      'rounded',
      'rounded-rect',
      'circle',
      'oval',
      'heart',
    ];
    const dimsByShape: Record<string, { x: number; y: number }> = {};
    for (const cropShape of shapes) {
      const mesh = buildWatertightHeightmapMesh(raised.heightNormalized, raised.cols, raised.rows, {
        widthMm: 80,
        baseThicknessMm: 1.5,
        reliefDepthMm: 2.5,
        cropShape,
        frameEnabled: true,
        frameWidthMm: 3.0,
      });
      const metrics = analyzeMeshTopology(mesh);
      expect(metrics.isWatertight, `${cropShape} should be watertight`).toBe(true);
      expect(metrics.boundaryEdges, `${cropShape} boundary edges`).toBe(0);
      expect(metrics.nonManifoldEdges, `${cropShape} non-manifold edges`).toBe(0);
      expect(metrics.orientationMismatches, `${cropShape} orientation mismatches`).toBe(0);
      expect(metrics.volumeCm3, `${cropShape} positive volume`).toBeGreaterThan(0);
      expect(mesh.normals.length).toBe(mesh.positions.length);
      dimsByShape[cropShape] = { x: metrics.sizeXMm, y: metrics.sizeYMm };
    }

    // True geometric 'circle' has ~1:1 aspect ratio, whereas 'oval' preserves the 4:3 rectangle aspect!
    expect(Math.abs(dimsByShape.circle.x - dimsByShape.circle.y)).toBeLessThan(2.5);
    expect(dimsByShape.oval.x / dimsByShape.oval.y).toBeGreaterThan(1.25);

    // Verify re-parsed Binary STL matches watertightness
    const reparsed = verifyBinaryStl(raised.stl!);
    expect(reparsed.isWatertight).toBe(true);
    expect(reparsed.boundaryEdges).toBe(0);
    expect(reparsed.nonManifoldEdges).toBe(0);
    expect(reparsed.orientationMismatches).toBe(0);
    expect(reparsed.volumeCm3).toBeGreaterThan(0);
  });

  it('supports raw-depth, brightness-heightmap, and flat-extrude modes with watertight output', () => {
    const { rgba, depth } = buildSyntheticCatMeadowScene(80, 60);

    for (const mode of ['raw-depth', 'brightness-heightmap', 'flat-extrude'] as const) {
      const res = generateReliefFromImage(
        {
          rgba,
          width: 80,
          height: 60,
          depthField: mode === 'raw-depth' ? depth : undefined,
        },
        {
          mode,
          widthMm: 60,
          gridResolution: 48,
          resampling: 'bilinear',
        }
      );
      expect(res.verifiedMetrics.isWatertight, `${mode} watertight`).toBe(true);
      expect(res.verifiedMetrics.boundaryEdges).toBe(0);
      expect(res.verifiedMetrics.nonManifoldEdges).toBe(0);
      expect(res.stl).not.toBeNull();
    }
  });

  it('resamples Float32 fields smoothly with bicubic & bilinear interpolation (zero 8-bit staircase)', () => {
    const src = new Float32Array(16 * 16);
    for (let y = 0; y < 16; y++) {
      for (let x = 0; x < 16; x++) {
        src[y * 16 + x] = (x + y) / 30;
      }
    }
    const upBicubic = resampleFloat32Bicubic(src, 16, 16, 64, 64);
    const upBilinear = resampleFloat32Bilinear(src, 16, 16, 64, 64);
    expect(upBicubic.length).toBe(64 * 64);
    expect(upBilinear.length).toBe(64 * 64);
    const uniqueDiag = new Set<number>();
    for (let i = 0; i < 64; i++) {
      uniqueDiag.add(Math.round(upBicubic[i * 64 + i] * 10000));
    }
    expect(uniqueDiag.size).toBeGreaterThan(55);
  });

  it('classifies continuous-tone photos vs flat logos and flags low-res (<500px) images', () => {
    const { rgba } = buildSyntheticCatMeadowScene(160, 120);
    const photoReport = classifyImageRgba(rgba, 160, 120, 1024, 768);
    expect(photoReport.kind).toBe('photo');
    expect(photoReport.recommendAiRelief).toBe(true);
    expect(photoReport.isLowRes).toBe(false);

    const logoRgba = new Uint8ClampedArray(96 * 96 * 4);
    for (let y = 0; y < 96; y++) {
      for (let x = 0; x < 96; x++) {
        const idx = (y * 96 + x) * 4;
        const inside = Math.hypot(x - 48, y - 48) < 30;
        const v = inside ? 15 : 255;
        logoRgba[idx] = v;
        logoRgba[idx + 1] = v;
        logoRgba[idx + 2] = v;
        logoRgba[idx + 3] = 255;
      }
    }
    const logoReport = classifyImageRgba(logoRgba, 96, 96, 240, 240);
    expect(logoReport.kind).toBe('graphic');
    expect(logoReport.recommendAiRelief).toBe(false);
    expect(logoReport.isLowRes).toBe(true);
    expect(logoReport.recommendAiUpscale).toBe(true);

    const badgeRgba = new Uint8ClampedArray(96 * 96 * 4);
    const palette: Array<[number, number, number]> = [
      [255, 255, 255],
      [234, 88, 12],
      [37, 99, 235],
      [22, 163, 74],
      [234, 179, 8],
      [15, 23, 42],
    ];
    for (let y = 0; y < 96; y++) {
      for (let x = 0; x < 96; x++) {
        const idx = (y * 96 + x) * 4;
        const band = Math.floor(x / 16) % palette.length;
        const [r, g, b] = palette[band];
        badgeRgba[idx] = r;
        badgeRgba[idx + 1] = g;
        badgeRgba[idx + 2] = b;
        badgeRgba[idx + 3] = 255;
      }
    }
    const badgeReport = classifyImageRgba(badgeRgba, 96, 96, 800, 800);
    expect(badgeReport.kind).toBe('colorgraphic');
    expect(badgeReport.recommendAiRelief).toBe(false);
    expect(badgeReport.isLowRes).toBe(false);
  });
});
