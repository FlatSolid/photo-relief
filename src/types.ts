export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface BoundingBox3D {
  min: Vec3;
  max: Vec3;
  size: Vec3;
}

/**
 * Zero-dependency indexed triangle mesh in Z-up millimeter coordinates (seated flush on Z = 0).
 * Compatible with Three.js (`new THREE.BufferAttribute(mesh.positions, 3)`), Babylon.js, R3F,
 * Web Workers, and Node.js without pulling any 3D runtime dependency.
 */
export interface ReliefMeshGeometry {
  /** Interleaved vertex XYZ positions in mm. Length = vertexCount * 3. */
  positions: Float32Array;
  /** Triangle vertex indices (CCW outward winding). Length = triangleCount * 3. */
  indices: Uint32Array;
  /** Smooth area-weighted per-vertex unit normals (XYZ). Length = vertexCount * 3. */
  normals: Float32Array;
  /** Number of unique indexed vertices. */
  vertexCount: number;
  /** Number of triangles in the closed watertight shell. */
  triangleCount: number;
  /** Axis-aligned bounding box in millimeters. */
  boundingBoxMm: BoundingBox3D;
}

/**
 * Minimal mesh interface accepted by topology analysis and Binary STL serialization.
 * Works with both indexed `ReliefMeshGeometry` and non-indexed triangle soups.
 */
export interface TriangleMeshLike {
  positions: Float32Array;
  indices?: Uint32Array | Uint16Array | null;
}

export interface ParsedBinaryStl {
  header: string;
  triangleCount: number;
  /** Non-indexed triangle vertex positions (9 floats per triangle: v0, v1, v2). */
  positions: Float32Array;
  /** Non-indexed per-vertex face normals from the STL facets (9 floats per triangle). */
  normals: Float32Array;
  boundingBoxMm: BoundingBox3D;
}

export interface MeshTopologyMetrics {
  triangleCount: number;
  vertexCount: number;
  uniqueEdgeCount: number;
  boundaryEdges: number;
  nonManifoldEdges: number;
  orientationMismatches: number;
  degenerateTriangles: number;
  sizeXMm: number;
  sizeYMm: number;
  sizeZMm: number;
  volumeCm3: number;
  surfaceAreaCm2: number;
  isWatertight: boolean;
  isPrintableReady: boolean;
}

export interface PreflightReport {
  metrics: MeshTopologyMetrics;
  openEdges: number;
  nonManifoldEdges: number;
  degenerateTriangles: number;
  isWatertight: boolean;
  triangleCount: number;
  bboxMm: Vec3;
  minFeatureMm: number;
  hasThinFeatures: boolean;
  warnings: string[];
}
