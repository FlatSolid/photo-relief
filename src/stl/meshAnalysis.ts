import type { MeshTopologyMetrics, TriangleMeshLike } from '../types';

const QUANTIZE_SCALE = 10000; // 0.0001 mm precision (well within float32 binary STL precision)
const DEGENERATE_AREA_EPS = 1e-9; // mm^2
const MAX_PACKED_VERT_ID = 67_108_864; // 2^26 => u * 2^26 + v <= 2^52 < Number.MAX_SAFE_INTEGER

function quantKey(x: number, y: number, z: number): string {
  const qx = Math.round(x * QUANTIZE_SCALE) || 0;
  const qy = Math.round(y * QUANTIZE_SCALE) || 0;
  const qz = Math.round(z * QUANTIZE_SCALE) || 0;
  return `${qx},${qy},${qz}`;
}

/**
 * Performs exact half-edge topological manifold & watertight verification on any indexed or
 * non-indexed Float32 triangle mesh (zero runtime dependencies).
 */
export function analyzeMeshTopology(mesh: TriangleMeshLike): MeshTopologyMetrics {
  const { positions, indices } = mesh;
  const posVertCount = Math.floor(positions.length / 3);
  if (posVertCount === 0) {
    return {
      triangleCount: 0,
      vertexCount: 0,
      uniqueEdgeCount: 0,
      boundaryEdges: 0,
      nonManifoldEdges: 0,
      orientationMismatches: 0,
      degenerateTriangles: 0,
      sizeXMm: 0,
      sizeYMm: 0,
      sizeZMm: 0,
      volumeCm3: 0,
      surfaceAreaCm2: 0,
      isWatertight: false,
      isPrintableReady: false,
    };
  }

  const triCount = indices ? Math.floor(indices.length / 3) : Math.floor(posVertCount / 3);

  const vertexMap = new Map<string, number>();
  let nextVertId = 0;

  // Cache raw index -> welded ID when mesh is indexed to avoid redundant Map lookups
  const weldedCache = indices ? new Int32Array(posVertCount).fill(-1) : null;

  const getWeldedId = (rawIdx: number): number => {
    if (weldedCache) {
      const cached = weldedCache[rawIdx];
      if (cached >= 0) return cached;
    }
    const off = rawIdx * 3;
    const key = quantKey(positions[off], positions[off + 1], positions[off + 2]);
    const existing = vertexMap.get(key);
    if (existing !== undefined) {
      if (weldedCache) weldedCache[rawIdx] = existing;
      return existing;
    }
    const id = nextVertId++;
    if (id >= MAX_PACKED_VERT_ID) {
      throw new Error('Mesh exceeds maximum supported unique vertex count for topology verification.');
    }
    vertexMap.set(key, id);
    if (weldedCache) weldedCache[rawIdx] = id;
    return id;
  };

  // Packed key: lo * 2^26 + hi -> packed value: (bwd << 16) | fwd (counts clamped at 32767)
  const edgeCounts = new Map<number, number>();

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  let degenerateTriangles = 0;
  let signedVolumeMm3 = 0;
  let surfaceAreaMm2 = 0;

  const recordEdge = (u: number, v: number) => {
    const forward = u < v;
    const key = forward
      ? u * MAX_PACKED_VERT_ID + v
      : v * MAX_PACKED_VERT_ID + u;
    const packed = edgeCounts.get(key) ?? 0;
    let fwd = packed & 0xffff;
    let bwd = (packed >>> 16) & 0xffff;
    if (forward) {
      if (fwd < 32767) fwd++;
    } else {
      if (bwd < 32767) bwd++;
    }
    edgeCounts.set(key, (bwd << 16) | fwd);
  };

  for (let t = 0; t < triCount; t++) {
    const base = t * 3;
    const i0 = indices ? indices[base] : base;
    const i1 = indices ? indices[base + 1] : base + 1;
    const i2 = indices ? indices[base + 2] : base + 2;

    const v0 = getWeldedId(i0);
    const v1 = getWeldedId(i1);
    const v2 = getWeldedId(i2);

    const o0 = i0 * 3;
    const o1 = i1 * 3;
    const o2 = i2 * 3;

    const ax = positions[o0];
    const ay = positions[o0 + 1];
    const az = positions[o0 + 2];
    const bx = positions[o1];
    const by = positions[o1 + 1];
    const bz = positions[o1 + 2];
    const cx = positions[o2];
    const cy = positions[o2 + 1];
    const cz = positions[o2 + 2];

    if (ax < minX) minX = ax;
    if (ax > maxX) maxX = ax;
    if (ay < minY) minY = ay;
    if (ay > maxY) maxY = ay;
    if (az < minZ) minZ = az;
    if (az > maxZ) maxZ = az;
    if (bx < minX) minX = bx;
    if (bx > maxX) maxX = bx;
    if (by < minY) minY = by;
    if (by > maxY) maxY = by;
    if (bz < minZ) minZ = bz;
    if (bz > maxZ) maxZ = bz;
    if (cx < minX) minX = cx;
    if (cx > maxX) maxX = cx;
    if (cy < minY) minY = cy;
    if (cy > maxY) maxY = cy;
    if (cz < minZ) minZ = cz;
    if (cz > maxZ) maxZ = cz;

    const abx = bx - ax;
    const aby = by - ay;
    const abz = bz - az;
    const acx = cx - ax;
    const acy = cy - ay;
    const acz = cz - az;
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    const area2 = Math.hypot(nx, ny, nz);

    if (v0 === v1 || v1 === v2 || v2 === v0 || area2 * 0.5 <= DEGENERATE_AREA_EPS) {
      degenerateTriangles++;
      continue;
    }

    surfaceAreaMm2 += area2 * 0.5;

    const bxcX = by * cz - bz * cy;
    const bxcY = bz * cx - bx * cz;
    const bxcZ = bx * cy - by * cx;
    signedVolumeMm3 += (ax * bxcX + ay * bxcY + az * bxcZ) / 6;

    recordEdge(v0, v1);
    recordEdge(v1, v2);
    recordEdge(v2, v0);
  }

  let boundaryEdges = 0;
  let nonManifoldEdges = 0;
  let orientationMismatches = 0;

  for (const packed of edgeCounts.values()) {
    const fwd = packed & 0xffff;
    const bwd = (packed >>> 16) & 0xffff;
    const total = fwd + bwd;
    if (total === 1) {
      boundaryEdges++;
    } else if (total > 2) {
      nonManifoldEdges++;
    } else if (total === 2 && (fwd !== 1 || bwd !== 1)) {
      orientationMismatches++;
    }
  }

  const validTriangles = triCount - degenerateTriangles;
  const volumeCm3 = signedVolumeMm3 / 1000;
  const surfaceAreaCm2 = surfaceAreaMm2 / 100;
  const sizeXMm = Number.isFinite(minX) ? Math.max(0, maxX - minX) : 0;
  const sizeYMm = Number.isFinite(minY) ? Math.max(0, maxY - minY) : 0;
  const sizeZMm = Number.isFinite(minZ) ? Math.max(0, maxZ - minZ) : 0;

  const isWatertight =
    validTriangles > 0 &&
    boundaryEdges === 0 &&
    nonManifoldEdges === 0 &&
    orientationMismatches === 0 &&
    volumeCm3 > 0;

  const isPrintableReady = isWatertight && degenerateTriangles === 0;

  return {
    triangleCount: triCount,
    vertexCount: nextVertId,
    uniqueEdgeCount: edgeCounts.size,
    boundaryEdges,
    nonManifoldEdges,
    orientationMismatches,
    degenerateTriangles,
    sizeXMm,
    sizeYMm,
    sizeZMm,
    volumeCm3,
    surfaceAreaCm2,
    isWatertight,
    isPrintableReady,
  };
}
