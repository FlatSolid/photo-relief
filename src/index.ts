// @flatsolid/photo-relief (MIT) — Photo-to-Watertight-STL Bas-Relief & Local AI Engine

export type {
  BoundingBox3D,
  MeshTopologyMetrics,
  ParsedBinaryStl,
  PreflightReport,
  ReliefMeshGeometry,
  TriangleMeshLike,
  Vec3,
} from './types';

// ---------- Stage 1 & 2: Float32 Poisson Bas-Relief Synthesis & Watertight Meshing ----------

export {
  compressGradientsWeyrich,
  computeAdaptiveForegroundMask,
  computeQuantile,
  computeQuantiles,
  detrendPlaneFloat32,
  extractLuminanceFloat32,
  mirrorFloat32Horizontal,
  resampleFloat32Bicubic,
  resampleFloat32Bilinear,
  separableBoxBlurPasses,
  solvePoisson2LevelCG,
  synthesizePoissonBasRelief,
  type AdaptiveMaskResult,
  type DetrendPlaneResult,
  type PoissonReliefOptions,
  type PoissonReliefResult,
  type PoissonSolveResult,
} from './relief/poissonRelief';

export {
  buildWatertightHeightmapMesh,
  toNonIndexedPositions,
  type HeightmapMeshOptions,
  type ReliefCropShape,
} from './relief/heightmapMesh';

export {
  classifyImageFileInBrowser,
  classifyImageRgba,
  type ImageClassificationReport,
  type ImageKind,
} from './relief/imageClassifier';

export {
  generateReliefFromImage,
  type ReliefGenerationInput,
  type ReliefGenerationOptions,
  type ReliefGenerationResult,
  type ReliefMode,
} from './relief/reliefEngine';

// ---------- Zero-Dependency Binary STL & Watertight Topology Verification ----------

export { analyzeMeshTopology } from './stl/meshAnalysis';

export {
  runPrintabilityPreflight,
  type PrintabilityPreflightOptions,
} from './stl/preflight';

export {
  meshToBinaryStl,
  parseBinaryStl,
  verifyBinaryStl,
  type BinaryStlWriteOptions,
} from './stl/binaryStl';

// ---------- Browser-Local ONNX Depth & 4x Tiled Upscaling (WebGPU + WASM SIMD) ----------

export {
  DEFAULT_ORT_CDN_BASE_URL,
  FALLBACK_ORT_CDN_BASE_URL,
  GREENLIGHT_MODELS,
  ORT_RUNTIME_ASSETS,
  ORT_RUNTIME_SPECS,
  ORT_VERSION,
  resolveModelUrls,
  resolveOrtRuntimeUrls,
  type AssetUrlOptions,
  type GreenlightModelId,
  type GreenlightModelSpec,
  type OrtRuntimeAssetSpec,
  type OrtRuntimeSpec,
  type OrtRuntimeUrls,
} from './ai/models';

export {
  ComputeProviderError,
  type AiExecutionBackend,
  type ComputeCapabilities,
  type ComputeErrorCode,
  type ComputeJob,
  type ComputeJobResult,
  type ComputePhase,
  type ComputeProgressEvent,
  type ComputeProvider,
  type DepthEstimationJob,
  type DepthEstimationOutput,
  type ReliefMeshJob,
  type ReliefMeshOutput,
  type Upscale4xJob,
  type Upscale4xOutput,
} from './ai/types';

export {
  detectConstrainedDevice,
  detectWasmSimd,
  formatBackendLabel,
  probeBrowserAiCapabilities,
  type BrowserAiCapabilities,
} from './ai/capabilities';

export {
  AiConsentManager,
  DEFAULT_AI_CONSENT_STORAGE_KEY,
  createAiConsentManager,
  formatAssetSizeMb,
  probeNetworkDeviceInfo,
  type AiConsentDecision,
  type AiConsentManagerOptions,
  type AiConsentMode,
  type AiConsentSnapshot,
  type AiDownloadPlan,
  type AiDownloadPlanItem,
  type AiModelInventory,
  type AiModelInventoryItem,
  type AiNetworkDeviceInfo,
  type LocalAiTaskKind,
  type StorageLike,
} from './ai/consent';

export {
  DEFAULT_AI_CACHE_NAME,
  checkModelCached,
  clearModelCache,
  fetchModelWithProgress,
  getCachedUrlBytes,
  getModelCacheStats,
  isCacheApiAvailable,
  type FetchModelOptions,
  type FetchModelResult,
  type ModelDownloadProgress,
} from './ai/modelCache';

export {
  computeTileGrid,
  runTiledUpscale4x,
  type TileInferenceRunner,
  type TilePlanRect,
  type TileRunInput,
  type TiledUpscaleOptions,
} from './ai/tiling';

export { buildClassicOrtWorkerSource } from './ai/ortWorkerSource';

export {
  LocalBrowserProvider,
  createLocalBrowserProvider,
  type LocalBrowserProviderConfig,
} from './ai/localBrowserProvider';
