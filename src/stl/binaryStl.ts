import type {
  BoundingBox3D,
  MeshTopologyMetrics,
  ParsedBinaryStl,
  TriangleMeshLike,
} from '../types';
import { analyzeMeshTopology } from './meshAnalysis';

export interface BinaryStlWriteOptions {
  /** Custom ASCII header (max 80 bytes; automatically adjusted if it begins with "solid") */
  header?: string;
  /** Shift Z coordinates so minimum Z sits flush on Z = 0 (default true, slicer Z-up standard) */
  seatOnZ0?: boolean;
}

const DEFAULT_STL_HEADER = 'FlatSolid photo-relief binary STL (Z-up, mm)';

function toUint8View(data: Uint8Array | ArrayBufferLike): Uint8Array {
  return data instanceof Uint8Array ? data : new Uint8Array(data);
}

/**
 * Pure-TypeScript Binary STL writer (zero runtime dependencies).
 * Produces an exact `84 + 50 * triangleCount` byte little-endian Binary STL `Uint8Array`
 * seated cleanly on Z = 0 for Bambu Studio, PrusaSlicer, Cura, and CNC/CAM slicers.
 */
export function meshToBinaryStl(
  mesh: TriangleMeshLike,
  options: BinaryStlWriteOptions = {}
): Uint8Array<ArrayBuffer> {
  const { positions, indices } = mesh;
  const triCount = indices
    ? Math.floor(indices.length / 3)
    : Math.floor(positions.length / 9);

  // Determine Z offset so bottom rests flush on Z = 0
  let zOffset = 0;
  if (options.seatOnZ0 !== false && triCount > 0) {
    let minZ = Infinity;
    if (indices) {
      for (let i = 0; i < indices.length; i++) {
        const z = positions[indices[i] * 3 + 2];
        if (z < minZ) minZ = z;
      }
    } else {
      for (let i = 2; i < triCount * 9; i += 3) {
        const z = positions[i];
        if (z < minZ) minZ = z;
      }
    }
    if (Number.isFinite(minZ) && Math.abs(minZ) > 1e-4) {
      zOffset = -minZ;
    }
  }

  const out = new Uint8Array(84 + triCount * 50);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);

  // 80-byte header (must NOT start with "solid" so binary parsers never misidentify it as ASCII STL)
  let headerText = options.header ?? DEFAULT_STL_HEADER;
  if (/^solid\b/i.test(headerText)) {
    headerText = `FlatSolid ${headerText}`;
  }
  const headerLen = Math.min(80, headerText.length);
  for (let i = 0; i < headerLen; i++) {
    out[i] = headerText.charCodeAt(i) & 0x7f;
  }

  // Triangle count (uint32 LE)
  view.setUint32(80, triCount, true);

  let offset = 84;
  for (let t = 0; t < triCount; t++) {
    const base = t * 3;
    const o0 = (indices ? indices[base] : base) * 3;
    const o1 = (indices ? indices[base + 1] : base + 1) * 3;
    const o2 = (indices ? indices[base + 2] : base + 2) * 3;

    const ax = positions[o0];
    const ay = positions[o0 + 1];
    const az = positions[o0 + 2] + zOffset;
    const bx = positions[o1];
    const by = positions[o1 + 1];
    const bz = positions[o1 + 2] + zOffset;
    const cx = positions[o2];
    const cy = positions[o2 + 1];
    const cz = positions[o2 + 2] + zOffset;

    const abx = bx - ax;
    const aby = by - ay;
    const abz = bz - az;
    const acx = cx - ax;
    const acy = cy - ay;
    const acz = cz - az;

    let nx = aby * acz - abz * acy;
    let ny = abz * acx - abx * acz;
    let nz = abx * acy - aby * acx;
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12) {
      nx /= len;
      ny /= len;
      nz /= len;
    } else {
      nx = 0;
      ny = 0;
      nz = 0;
    }

    // Face normal
    view.setFloat32(offset, nx, true);
    view.setFloat32(offset + 4, ny, true);
    view.setFloat32(offset + 8, nz, true);
    // Vertex 0
    view.setFloat32(offset + 12, ax, true);
    view.setFloat32(offset + 16, ay, true);
    view.setFloat32(offset + 20, az, true);
    // Vertex 1
    view.setFloat32(offset + 24, bx, true);
    view.setFloat32(offset + 28, by, true);
    view.setFloat32(offset + 32, bz, true);
    // Vertex 2
    view.setFloat32(offset + 36, cx, true);
    view.setFloat32(offset + 40, cy, true);
    view.setFloat32(offset + 44, cz, true);
    // Attribute byte count = 0
    view.setUint16(offset + 48, 0, true);
    offset += 50;
  }

  return out;
}

/**
 * Pure-TypeScript Binary STL parser returning Float32 positions, face normals, and bounding box.
 */
export function parseBinaryStl(data: Uint8Array | ArrayBufferLike): ParsedBinaryStl {
  const bytes = toUint8View(data);
  if (bytes.byteLength < 84) {
    throw new Error(`Invalid Binary STL: buffer too short (${bytes.byteLength} bytes < 84).`);
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const triangleCount = view.getUint32(80, true);
  const expectedBytes = 84 + triangleCount * 50;
  if (bytes.byteLength !== expectedBytes) {
    throw new Error(
      `Invalid Binary STL: expected ${expectedBytes} bytes for ${triangleCount} triangles, got ${bytes.byteLength} bytes.`
    );
  }

  let header = '';
  for (let i = 0; i < 80; i++) {
    const ch = bytes[i];
    if (ch === 0) break;
    header += String.fromCharCode(ch);
  }
  header = header.trim();

  const positions = new Float32Array(triangleCount * 9);
  const normals = new Float32Array(triangleCount * 9);

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  let offset = 84;
  for (let t = 0; t < triangleCount; t++) {
    const nx = view.getFloat32(offset, true);
    const ny = view.getFloat32(offset + 4, true);
    const nz = view.getFloat32(offset + 8, true);

    const base = t * 9;
    for (let v = 0; v < 3; v++) {
      const vOff = offset + 12 + v * 12;
      const x = view.getFloat32(vOff, true);
      const y = view.getFloat32(vOff + 4, true);
      const z = view.getFloat32(vOff + 8, true);

      const dst = base + v * 3;
      positions[dst] = x;
      positions[dst + 1] = y;
      positions[dst + 2] = z;

      normals[dst] = nx;
      normals[dst + 1] = ny;
      normals[dst + 2] = nz;

      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }

    offset += 50;
  }

  const boundingBoxMm: BoundingBox3D =
    triangleCount > 0 && Number.isFinite(minX)
      ? {
          min: { x: minX, y: minY, z: minZ },
          max: { x: maxX, y: maxY, z: maxZ },
          size: { x: maxX - minX, y: maxY - minY, z: maxZ - minZ },
        }
      : {
          min: { x: 0, y: 0, z: 0 },
          max: { x: 0, y: 0, z: 0 },
          size: { x: 0, y: 0, z: 0 },
        };

  return {
    header,
    triangleCount,
    positions,
    normals,
    boundingBoxMm,
  };
}

/**
 * Re-parses a serialized Binary STL buffer and runs exact half-edge watertight topology verification.
 * Proves that float32 Binary STL serialization preserved 0 open edges, 0 non-manifold edges,
 * 0 orientation mismatches, and strictly positive enclosed volume.
 */
export function verifyBinaryStl(data: Uint8Array | ArrayBufferLike): MeshTopologyMetrics {
  const parsed = parseBinaryStl(data);
  return analyzeMeshTopology({ positions: parsed.positions });
}
