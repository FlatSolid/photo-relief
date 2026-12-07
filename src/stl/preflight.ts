import type { MeshTopologyMetrics, PreflightReport, TriangleMeshLike } from '../types';
import { analyzeMeshTopology } from './meshAnalysis';

export interface PrintabilityPreflightOptions {
  /** Minimum recommended wall/thickness in mm (default 0.8 for 0.4 mm FDM nozzles) */
  thinFeatureThresholdMm?: number;
}

/**
 * Printability Preflight Analyzer:
 * Combines exact half-edge watertightness, triangle count, millimeter bounding box,
 * and thin-section warnings (< 0.8 mm for 0.4 mm FDM nozzles).
 */
export function runPrintabilityPreflight(
  meshOrMetrics: TriangleMeshLike | MeshTopologyMetrics,
  options?: PrintabilityPreflightOptions
): PreflightReport {
  const metrics: MeshTopologyMetrics =
    'isWatertight' in meshOrMetrics
      ? meshOrMetrics
      : analyzeMeshTopology(meshOrMetrics);

  const thinThreshold = options?.thinFeatureThresholdMm ?? 0.8;
  const minFeatureMm = Math.min(metrics.sizeXMm, metrics.sizeYMm, metrics.sizeZMm);
  const hasThinFeatures = minFeatureMm > 0 && minFeatureMm < thinThreshold;

  const warnings: string[] = [];
  if (!metrics.isWatertight) {
    warnings.push(
      `Mesh topology reported ${metrics.boundaryEdges} open edges, ${metrics.nonManifoldEdges} non-manifold edges, and ${metrics.orientationMismatches} orientation mismatches.`
    );
  }
  if (metrics.degenerateTriangles > 0) {
    warnings.push(`Mesh contains ${metrics.degenerateTriangles} degenerate zero-area triangles.`);
  }
  if (hasThinFeatures) {
    warnings.push(
      `Thin section detected (~${minFeatureMm.toFixed(2)} mm < ${thinThreshold.toFixed(1)} mm recommended for 0.4 mm nozzles). Increase base thickness or use a finer nozzle.`
    );
  }

  return {
    metrics,
    openEdges: metrics.boundaryEdges,
    nonManifoldEdges: metrics.nonManifoldEdges,
    degenerateTriangles: metrics.degenerateTriangles,
    isWatertight: metrics.isWatertight,
    triangleCount: metrics.triangleCount,
    bboxMm: {
      x: metrics.sizeXMm,
      y: metrics.sizeYMm,
      z: metrics.sizeZMm,
    },
    minFeatureMm,
    hasThinFeatures,
    warnings,
  };
}
