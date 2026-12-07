import { describe, expect, it } from 'vitest';
import {
  analyzeMeshTopology,
  buildWatertightHeightmapMesh,
  meshToBinaryStl,
  parseBinaryStl,
  runPrintabilityPreflight,
  verifyBinaryStl,
} from '../src/index';

describe('@flatsolid/photo-relief: Pure-TS Binary STL & Watertight Topology Verifier', () => {
  it('writes and round-trip parses Binary STL seated flush on Z=0 with safe non-solid header', () => {
    // Build a small floating heightmap and shift it up by +5mm to verify seatOnZ0 normalization
    const grid = new Float32Array(16 * 16).fill(0.5);
    const mesh = buildWatertightHeightmapMesh(grid, 16, 16, {
      widthMm: 40,
      baseThicknessMm: 2.0,
      reliefDepthMm: 2.0,
    });
    const shifted = new Float32Array(mesh.positions);
    for (let i = 2; i < shifted.length; i += 3) shifted[i] += 5.0;

    const stl = meshToBinaryStl(
      { positions: shifted, indices: mesh.indices },
      { header: 'solid sneaky-ascii-prefix' }
    );
    expect(stl.byteLength).toBe(84 + mesh.triangleCount * 50);

    const parsed = parseBinaryStl(stl);
    expect(parsed.triangleCount).toBe(mesh.triangleCount);
    expect(parsed.header.toLowerCase().startsWith('solid')).toBe(false);
    expect(parsed.boundingBoxMm.min.z).toBeCloseTo(0, 4);
    expect(parsed.boundingBoxMm.max.z).toBeCloseTo(3.0, 3);

    const verified = verifyBinaryStl(stl.buffer);
    expect(verified.isWatertight).toBe(true);
    expect(verified.isPrintableReady).toBe(true);
    expect(verified.boundaryEdges).toBe(0);
    expect(verified.nonManifoldEdges).toBe(0);
    expect(verified.orientationMismatches).toBe(0);
    expect(verified.volumeCm3).toBeCloseTo((40 * 40 * 3.0) / 1000, 1);
  });

  it('detects open boundary edges, non-manifold edges, and flipped orientation accurately', () => {
    // Single open triangle -> 3 boundary edges, not watertight
    const singleTri = new Float32Array([0, 0, 0, 10, 0, 0, 0, 10, 0]);
    const openMetrics = analyzeMeshTopology({ positions: singleTri });
    expect(openMetrics.isWatertight).toBe(false);
    expect(openMetrics.boundaryEdges).toBe(3);
    expect(openMetrics.nonManifoldEdges).toBe(0);

    const preflight = runPrintabilityPreflight(openMetrics);
    expect(preflight.isWatertight).toBe(false);
    expect(preflight.warnings.length).toBeGreaterThan(0);

    // Three triangles sharing one edge (0,0,0)->(10,0,0) -> 1 non-manifold edge
    const nonManifoldPositions = new Float32Array([
      0, 0, 0, 10, 0, 0, 5, 10, 0,
      0, 0, 0, 10, 0, 0, 5, -10, 0,
      0, 0, 0, 10, 0, 0, 5, 0, 10,
    ]);
    const nmMetrics = analyzeMeshTopology({ positions: nonManifoldPositions });
    expect(nmMetrics.isWatertight).toBe(false);
    expect(nmMetrics.nonManifoldEdges).toBe(1);

    // Two adjacent triangles with same edge direction -> orientation mismatch
    const flippedPositions = new Float32Array([
      0, 0, 0, 10, 0, 0, 5, 10, 0,
      0, 0, 0, 10, 0, 0, 5, -10, 0,
    ]);
    const flipMetrics = analyzeMeshTopology({ positions: flippedPositions });
    expect(flipMetrics.orientationMismatches).toBe(1);
    expect(flipMetrics.isWatertight).toBe(false);
  });

  it('rejects truncated or malformed Binary STL buffers with descriptive errors', () => {
    expect(() => parseBinaryStl(new Uint8Array(40))).toThrow(/too short/i);

    const bad = new Uint8Array(84 + 10);
    new DataView(bad.buffer).setUint32(80, 5, true);
    expect(() => parseBinaryStl(bad)).toThrow(/expected 334 bytes/i);
  });
});
