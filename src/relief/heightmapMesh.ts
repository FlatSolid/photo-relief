import type { BoundingBox3D, ReliefMeshGeometry } from '../types';

export type ReliefCropShape =
  | 'rectangle'
  | 'rounded'
  | 'rounded-rect'
  | 'circle'
  | 'oval'
  | 'heart';

export interface HeightmapMeshOptions {
  /** Physical width along X in mm (default 90) */
  widthMm: number;
  /** Physical height along Y in mm (derived from aspect if omitted) */
  heightMm?: number;
  /** Base slab minimum thickness in mm (default 1.5) */
  baseThicknessMm?: number;
  /** Relief depth added above baseThicknessMm in mm (default 2.5; total max height = base + relief) */
  reliefDepthMm?: number;
  /** Outer silhouette crop shape (default 'rectangle') */
  cropShape?: ReliefCropShape;
  /** Add a smooth raised outer frame border around the relief perimeter (default false) */
  frameEnabled?: boolean;
  /** Frame border width in mm (default 3.0) */
  frameWidthMm?: number;
  /** Frame height relative to total thickness (default 0.95) */
  frameHeightRatio?: number;
}

/**
 * Evaluates normalized signed interior distance (<= 0 inside, > 0 outside) for supported crop shapes
 * in normalized coordinates u, v in [-1, 1] (v points upward).
 * - 'circle' produces a true geometric circular medallion inscribed inside widthMm x heightMm.
 * - 'oval' produces an aspect-filling ellipse across widthMm x heightMm.
 * - 'rounded' and 'rounded-rect' produce a smooth rounded-corner rectangle.
 */
function evalCropSdf(
  u: number,
  v: number,
  shape: ReliefCropShape,
  widthMm: number,
  heightMm: number
): number {
  if (shape === 'rectangle') {
    return Math.max(Math.abs(u) - 1, Math.abs(v) - 1);
  }
  if (shape === 'oval') {
    return Math.hypot(u, v) - 0.98;
  }
  if (shape === 'circle') {
    const minDim = Math.max(1e-6, Math.min(widthMm, heightMm));
    const px = u * (widthMm / minDim);
    const py = v * (heightMm / minDim);
    return Math.hypot(px, py) - 0.98;
  }
  if (shape === 'rounded' || shape === 'rounded-rect') {
    const r = 0.24;
    const qx = Math.abs(u) - (0.98 - r);
    const qy = Math.abs(v) - (0.98 - r);
    const outside = Math.hypot(Math.max(qx, 0), Math.max(qy, 0));
    const inside = Math.min(Math.max(qx, qy), 0);
    return outside + inside - r;
  }
  // Heart implicit SDF in normalized [-1, 1]^2 (shifted slightly down so tip & lobes sit centered)
  const hx = u * 1.18;
  const hy = (v + 0.08) * 1.18;
  const a = hx * hx + hy * hy - 0.85;
  const implicit = a * a * a - hx * hx * hy * hy * hy;
  // Convert algebraic sign to approximate radial distance
  return implicit <= 0 ? -Math.pow(-implicit, 1 / 3) * 0.45 : Math.pow(implicit, 1 / 3) * 0.45;
}

/**
 * Keeps only the largest 4-connected active component and eliminates all diagonal pinch vertices
 * so the boundary of active cells is strictly a 2-manifold simple polygon ring set (0 non-manifold edges).
 */
function sanitizeCellMaskManifold(
  mask: Uint8Array,
  cellCols: number,
  cellRows: number
): Uint8Array {
  const total = cellCols * cellRows;
  const clean = new Uint8Array(mask);

  // 1) Eliminate diagonal checkerboard pinches iteratively
  let changed = true;
  let guard = 0;
  while (changed && guard < 32) {
    changed = false;
    guard++;
    for (let r = 0; r < cellRows - 1; r++) {
      for (let c = 0; c < cellCols - 1; c++) {
        const i00 = r * cellCols + c;
        const i10 = i00 + 1;
        const i01 = i00 + cellCols;
        const i11 = i01 + 1;
        const a = clean[i00];
        const b = clean[i10];
        const d = clean[i01];
        const e = clean[i11];
        if (a === 1 && e === 1 && b === 0 && d === 0) {
          clean[i10] = 1;
          changed = true;
        } else if (b === 1 && d === 1 && a === 0 && e === 0) {
          clean[i00] = 1;
          changed = true;
        }
      }
    }
  }

  // 2) Retain only largest 4-connected component (eliminates detached single-cell speckles)
  const visited = new Uint8Array(total);
  let bestComp: number[] = [];
  const queue = new Int32Array(total);

  for (let i = 0; i < total; i++) {
    if (clean[i] === 0 || visited[i] === 1) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;
    const comp: number[] = [];

    while (head < tail) {
      const cur = queue[head++];
      comp.push(cur);
      const cr = Math.floor(cur / cellCols);
      const cc = cur - cr * cellCols;
      if (cc > 0) {
        const nb = cur - 1;
        if (clean[nb] === 1 && visited[nb] === 0) {
          visited[nb] = 1;
          queue[tail++] = nb;
        }
      }
      if (cc + 1 < cellCols) {
        const nb = cur + 1;
        if (clean[nb] === 1 && visited[nb] === 0) {
          visited[nb] = 1;
          queue[tail++] = nb;
        }
      }
      if (cr > 0) {
        const nb = cur - cellCols;
        if (clean[nb] === 1 && visited[nb] === 0) {
          visited[nb] = 1;
          queue[tail++] = nb;
        }
      }
      if (cr + 1 < cellRows) {
        const nb = cur + cellCols;
        if (clean[nb] === 1 && visited[nb] === 0) {
          visited[nb] = 1;
          queue[tail++] = nb;
        }
      }
    }

    if (comp.length > bestComp.length) {
      bestComp = comp;
    }
  }

  const out = new Uint8Array(total);
  for (let i = 0; i < bestComp.length; i++) {
    out[bestComp[i]] = 1;
  }

  // Re-check pinches after component filter (edge case safety)
  for (let r = 0; r < cellRows - 1; r++) {
    for (let c = 0; c < cellCols - 1; c++) {
      const i00 = r * cellCols + c;
      const i10 = i00 + 1;
      const i01 = i00 + cellCols;
      const i11 = i01 + 1;
      if (out[i00] === 1 && out[i11] === 1 && out[i10] === 0 && out[i01] === 0) {
        out[i10] = 1;
      } else if (out[i10] === 1 && out[i01] === 1 && out[i00] === 0 && out[i11] === 0) {
        out[i00] = 1;
      }
    }
  }

  return out;
}

/**
 * Computes area-weighted smooth per-vertex unit normals for an indexed triangle mesh.
 */
function computeSmoothVertexNormals(positions: Float32Array, indices: Uint32Array): Float32Array {
  const normals = new Float32Array(positions.length);
  for (let t = 0; t < indices.length; t += 3) {
    const i0 = indices[t] * 3;
    const i1 = indices[t + 1] * 3;
    const i2 = indices[t + 2] * 3;

    const ax = positions[i0];
    const ay = positions[i0 + 1];
    const az = positions[i0 + 2];

    const abx = positions[i1] - ax;
    const aby = positions[i1 + 1] - ay;
    const abz = positions[i1 + 2] - az;

    const acx = positions[i2] - ax;
    const acy = positions[i2 + 1] - ay;
    const acz = positions[i2 + 2] - az;

    // Cross product magnitude equals 2x triangle area -> natural area-weighted smooth normal
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;

    normals[i0] += nx;
    normals[i0 + 1] += ny;
    normals[i0 + 2] += nz;

    normals[i1] += nx;
    normals[i1 + 1] += ny;
    normals[i1 + 2] += nz;

    normals[i2] += nx;
    normals[i2 + 1] += ny;
    normals[i2 + 2] += nz;
  }

  for (let i = 0; i < normals.length; i += 3) {
    const nx = normals[i];
    const ny = normals[i + 1];
    const nz = normals[i + 2];
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12) {
      const inv = 1 / len;
      normals[i] = nx * inv;
      normals[i + 1] = ny * inv;
      normals[i + 2] = nz * inv;
    } else {
      normals[i] = 0;
      normals[i + 1] = 0;
      normals[i + 2] = 1;
    }
  }

  return normals;
}

function computeBoundingBox3D(positions: Float32Array): BoundingBox3D {
  if (positions.length < 3) {
    return {
      min: { x: 0, y: 0, z: 0 },
      max: { x: 0, y: 0, z: 0 },
      size: { x: 0, y: 0, z: 0 },
    };
  }
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i];
    const y = positions[i + 1];
    const z = positions[i + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }

  return {
    min: { x: minX, y: minY, z: minZ },
    max: { x: maxX, y: maxY, z: maxZ },
    size: { x: maxX - minX, y: maxY - minY, z: maxZ - minZ },
  };
}

/**
 * Expands an indexed `ReliefMeshGeometry` into flat non-indexed triangle vertex positions
 * (9 floats per triangle) for renderers or exporters that expect non-indexed buffers.
 */
export function toNonIndexedPositions(mesh: ReliefMeshGeometry): Float32Array {
  const out = new Float32Array(mesh.indices.length * 3);
  for (let i = 0; i < mesh.indices.length; i++) {
    const srcOff = mesh.indices[i] * 3;
    const dstOff = i * 3;
    out[dstOff] = mesh.positions[srcOff];
    out[dstOff + 1] = mesh.positions[srcOff + 1];
    out[dstOff + 2] = mesh.positions[srcOff + 2];
  }
  return out;
}

/**
 * Builds a 100% watertight, manifold, closed-shell `ReliefMeshGeometry` in Z-up millimeter units
 * seated flush on Z = 0 from a normalized [0..1] Float32 height field.
 *
 * Guarantees: 0 open boundary edges, 0 non-manifold edges, 0 orientation mismatches, positive volume.
 * Zero runtime dependencies — works identically in Web Workers, browsers, and Node.js.
 */
export function buildWatertightHeightmapMesh(
  normalizedHeight: Float32Array,
  cols: number,
  rows: number,
  options: HeightmapMeshOptions
): ReliefMeshGeometry {
  if (cols < 2 || rows < 2 || normalizedHeight.length !== cols * rows) {
    throw new Error(`Invalid heightmap grid ${cols}x${rows} (len=${normalizedHeight.length}).`);
  }

  const widthMm = Math.max(10, Math.min(400, options.widthMm));
  const heightMm = Math.max(
    10,
    Math.min(400, options.heightMm ?? (widthMm * (rows - 1)) / Math.max(1, cols - 1))
  );
  const tMin = Math.max(0.4, Math.min(20, options.baseThicknessMm ?? 1.5));
  const reliefSpan = Math.max(0.2, Math.min(40, options.reliefDepthMm ?? 2.5));
  const tMax = tMin + reliefSpan;
  const cropShape: ReliefCropShape = options.cropShape ?? 'rectangle';
  const frameEnabled = Boolean(options.frameEnabled);
  const frameWidthMm = Math.max(1.0, Math.min(15, options.frameWidthMm ?? 3.0));
  const frameHeightRatio = Math.max(0.2, Math.min(1.15, options.frameHeightRatio ?? 0.95));

  const cellCols = cols - 1;
  const cellRows = rows - 1;
  const totalCells = cellCols * cellRows;

  // Compute physical Z thickness per grid vertex
  const zGrid = new Float32Array(cols * rows);
  const frameRefDim =
    cropShape === 'circle' ? Math.min(widthMm, heightMm) : Math.max(widthMm, heightMm);
  const frameNormBand = (frameWidthMm / Math.max(frameRefDim, 1e-4)) * 2.0;
  const frameZ = tMin + reliefSpan * frameHeightRatio;

  for (let r = 0; r < rows; r++) {
    const v = 1 - (2 * r) / cellRows; // +1 top .. -1 bottom
    const row = r * cols;
    for (let c = 0; c < cols; c++) {
      const u = (2 * c) / cellCols - 1; // -1 left .. +1 right
      const idx = row + c;
      const h01 = normalizedHeight[idx];
      const clampedH = h01 < 0 ? 0 : h01 > 1 ? 1 : h01;
      let z = tMin + clampedH * reliefSpan;

      if (frameEnabled) {
        const sdf = evalCropSdf(u, v, cropShape, widthMm, heightMm);
        // Smooth raised bevel lip along inner rim of the active crop silhouette
        if (sdf <= 0 && sdf >= -frameNormBand) {
          const edgeDist = -sdf / Math.max(frameNormBand, 1e-4); // 0 at outer edge, 1 at inner lip
          // Trapezoidal beveled rim (rises steeply from inner border to flat crown)
          const bevelT = edgeDist < 0.72 ? 1 : Math.max(0, (1 - edgeDist) / 0.28);
          const smoothRim = bevelT * bevelT * (3 - 2 * bevelT);
          const rimZ = tMin + (frameZ - tMin) * smoothRim;
          if (rimZ > z) z = rimZ;
        }
      }
      zGrid[idx] = Math.max(0.3, Math.min(tMax * 1.25, z));
    }
  }

  // Determine active cells for crop silhouette
  let cellMask: Uint8Array = new Uint8Array(totalCells);
  if (cropShape === 'rectangle') {
    cellMask.fill(1);
  } else {
    let activeCount = 0;
    for (let r = 0; r < cellRows; r++) {
      const v = 1 - (2 * (r + 0.5)) / cellRows;
      for (let c = 0; c < cellCols; c++) {
        const u = (2 * (c + 0.5)) / cellCols - 1;
        if (evalCropSdf(u, v, cropShape, widthMm, heightMm) <= 0) {
          cellMask[r * cellCols + c] = 1;
          activeCount++;
        }
      }
    }
    if (activeCount < 4) {
      cellMask.fill(1);
    } else {
      cellMask = sanitizeCellMaskManifold(cellMask, cellCols, cellRows);
    }
  }

  // Count active cells & boundary edges for exact typed-array preallocation
  let activeCells = 0;
  let boundaryEdgeCount = 0;
  for (let r = 0; r < cellRows; r++) {
    const rowOff = r * cellCols;
    for (let c = 0; c < cellCols; c++) {
      if (cellMask[rowOff + c] === 0) continue;
      activeCells++;
      if (r === 0 || cellMask[rowOff - cellCols + c] === 0) boundaryEdgeCount++;
      if (r === cellRows - 1 || cellMask[rowOff + cellCols + c] === 0) boundaryEdgeCount++;
      if (c === 0 || cellMask[rowOff + c - 1] === 0) boundaryEdgeCount++;
      if (c === cellCols - 1 || cellMask[rowOff + c + 1] === 0) boundaryEdgeCount++;
    }
  }

  // Map grid vertices to compact sequential vertex IDs (top & bottom planes)
  const gridCount = cols * rows;
  const topVid = new Int32Array(gridCount).fill(-1);
  const botVid = new Int32Array(gridCount).fill(-1);
  let vertCount = 0;

  for (let r = 0; r < cellRows; r++) {
    const cellRow = r * cellCols;
    for (let c = 0; c < cellCols; c++) {
      if (cellMask[cellRow + c] === 0) continue;
      const gTL = r * cols + c;
      const gTR = gTL + 1;
      const gBL = gTL + cols;
      const gBR = gBL + 1;
      if (topVid[gTL] < 0) topVid[gTL] = vertCount++;
      if (topVid[gTR] < 0) topVid[gTR] = vertCount++;
      if (topVid[gBL] < 0) topVid[gBL] = vertCount++;
      if (topVid[gBR] < 0) topVid[gBR] = vertCount++;
    }
  }
  for (let g = 0; g < gridCount; g++) {
    if (topVid[g] >= 0) {
      botVid[g] = vertCount++;
    }
  }

  const positions = new Float32Array(vertCount * 3);
  for (let r = 0; r < rows; r++) {
    const y = (0.5 - r / cellRows) * heightMm;
    const row = r * cols;
    for (let c = 0; c < cols; c++) {
      const g = row + c;
      const tv = topVid[g];
      if (tv < 0) continue;
      const x = (c / cellCols - 0.5) * widthMm;
      const z = zGrid[g];
      positions[tv * 3] = x;
      positions[tv * 3 + 1] = y;
      positions[tv * 3 + 2] = z;

      const bv = botVid[g];
      positions[bv * 3] = x;
      positions[bv * 3 + 1] = y;
      positions[bv * 3 + 2] = 0;
    }
  }

  // Exact triangle count: 2 top + 2 bottom per active cell + 2 per boundary side wall edge
  const triCount = activeCells * 4 + boundaryEdgeCount * 2;
  const indices = new Uint32Array(triCount * 3);
  let ptr = 0;

  const pushTri = (a: number, b: number, c: number) => {
    indices[ptr++] = a;
    indices[ptr++] = b;
    indices[ptr++] = c;
  };

  for (let r = 0; r < cellRows; r++) {
    const cellRow = r * cellCols;
    for (let c = 0; c < cellCols; c++) {
      if (cellMask[cellRow + c] === 0) continue;

      const gTL = r * cols + c;
      const gTR = gTL + 1;
      const gBL = gTL + cols;
      const gBR = gBL + 1;

      const tTL = topVid[gTL];
      const tTR = topVid[gTR];
      const tBL = topVid[gBL];
      const tBR = topVid[gBR];

      const bTL = botVid[gTL];
      const bTR = botVid[gTR];
      const bBL = botVid[gBL];
      const bBR = botVid[gBR];

      // Top relief shell (+Z outward CCW)
      pushTri(tBL, tBR, tTR);
      pushTri(tBL, tTR, tTL);

      // Flat bottom plate at Z = 0 (-Z outward CCW from below)
      pushTri(bBL, bTR, bBR);
      pushTri(bBL, bTL, bTR);

      // Side walls wherever an adjacent cell is absent (exact reverse half-edge pairing)
      // North wall (+Y)
      if (r === 0 || cellMask[cellRow - cellCols + c] === 0) {
        pushTri(tTL, tTR, bTR);
        pushTri(tTL, bTR, bTL);
      }
      // South wall (-Y)
      if (r === cellRows - 1 || cellMask[cellRow + cellCols + c] === 0) {
        pushTri(tBR, tBL, bBL);
        pushTri(tBR, bBL, bBR);
      }
      // West wall (-X)
      if (c === 0 || cellMask[cellRow + c - 1] === 0) {
        pushTri(tBL, tTL, bTL);
        pushTri(tBL, bTL, bBL);
      }
      // East wall (+X)
      if (c === cellCols - 1 || cellMask[cellRow + c + 1] === 0) {
        pushTri(tTR, tBR, bBR);
        pushTri(tTR, bBR, bTR);
      }
    }
  }

  const normals = computeSmoothVertexNormals(positions, indices);
  const boundingBoxMm = computeBoundingBox3D(positions);

  return {
    positions,
    indices,
    normals,
    vertexCount: vertCount,
    triangleCount: triCount,
    boundingBoxMm,
  };
}
