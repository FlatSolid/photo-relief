import type { BrowserAiCapabilities } from './capabilities';
import type { GreenlightModelId } from './models';

export type AiConsentMode = 'ask' | 'always';
export type AiConsentDecision = 'allow-once' | 'always-allow' | 'cancel';
export type LocalAiTaskKind = 'depth' | 'upscale-4x';

export const DEFAULT_AI_CONSENT_STORAGE_KEY = 'flatsolid_photo_relief_consent_v1';

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export interface AiDownloadPlanItem {
  id: string;
  label: string;
  kind: 'model' | 'runtime';
  license: string;
  /** Full asset size in bytes */
  totalBytes: number;
  /** Remaining bytes to download (0 when already cached or loaded) */
  downloadBytes: number;
  cached: boolean;
  recommendedBackend?: 'webgpu' | 'wasm';
  description?: string;
}

export interface AiNetworkDeviceInfo {
  saveData: boolean;
  effectiveType: string | null;
  isSlowNetwork: boolean;
  isConstrainedDevice: boolean;
  deviceMemoryGb: number | null;
  preferredBackend: 'webgpu-q4f16' | 'wasm-simd-q8';
  estimatedInferenceLabel: string;
  warningMessage: string | null;
}

export interface AiDownloadPlan {
  tasks: LocalAiTaskKind[];
  taskLabel: string;
  items: AiDownloadPlanItem[];
  totalDownloadBytes: number;
  totalAssetBytes: number;
  allCached: boolean;
  networkDevice: AiNetworkDeviceInfo;
}

export interface AiModelInventoryItem {
  id: GreenlightModelId | 'ort-runtime';
  label: string;
  kind: 'model' | 'runtime';
  task: 'depth' | 'upscale-4x' | 'runtime';
  license: string;
  expectedBytes: number;
  cached: boolean;
  cachedBytes: number;
  hardwareFit: 'active-recommended' | 'fallback' | 'optional';
  hardwareFitLabel: string;
  description: string;
}

export interface AiModelInventory {
  items: AiModelInventoryItem[];
  totalCachedBytes: number;
  cachedModelCount: number;
  totalModelCount: number;
  cacheApiAvailable: boolean;
  preferredBackend: 'webgpu-q4f16' | 'wasm-simd-q8';
}

export interface AiConsentSnapshot {
  mode: AiConsentMode;
  onceGrantedIds: string[];
}

export interface AiConsentManagerOptions {
  /** Storage key in localStorage (host app can inject a custom key) */
  storageKey?: string;
  /** Custom Storage implementation for tests or SSR */
  storage?: StorageLike | null;
}

/**
 * Formats byte count into concise decimal MB matching model distribution specs (e.g. 19.1 MB, 0 MB).
 */
export function formatAssetSizeMb(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB';
  const mb = bytes / 1_000_000;
  if (mb < 0.1) return '<0.1 MB';
  return `${mb.toFixed(1)} MB`;
}

/**
 * Inspects navigator.connection (Data Saver / 2g / 3g) + probed hardware capabilities
 * with strictly ZERO network requests.
 */
export function probeNetworkDeviceInfo(caps: BrowserAiCapabilities): AiNetworkDeviceInfo {
  let saveData = false;
  let effectiveType: string | null = null;

  try {
    const conn = globalThis.navigator as unknown as {
      connection?: { saveData?: boolean; effectiveType?: string };
      mozConnection?: { saveData?: boolean; effectiveType?: string };
      webkitConnection?: { saveData?: boolean; effectiveType?: string };
    };
    const net = conn?.connection || conn?.mozConnection || conn?.webkitConnection;
    if (net) {
      saveData = Boolean(net.saveData);
      effectiveType = typeof net.effectiveType === 'string' ? net.effectiveType : null;
    }
  } catch {
    // Ignore restricted navigator environments
  }

  const isSlowNetwork =
    saveData ||
    effectiveType === 'slow-2g' ||
    effectiveType === '2g' ||
    effectiveType === '3g';

  const isWebGpu = caps.preferredBackend === 'webgpu-q4f16';
  const estimatedInferenceLabel = isWebGpu
    ? 'WebGPU Ready · ~0.2–0.6s per photo'
    : caps.isConstrainedDevice
      ? 'CPU WASM Mode (Mobile) · ~3–6s per photo'
      : 'CPU WASM SIMD Mode · ~1.5–4s per photo';

  const warnings: string[] = [];
  if (saveData) {
    warnings.push('Data Saver mode is enabled on your connection.');
  } else if (effectiveType === 'slow-2g' || effectiveType === '2g' || effectiveType === '3g') {
    warnings.push(
      `Slower cellular/network detected (${effectiveType.toUpperCase()}). Download may take longer.`
    );
  }
  if (caps.isConstrainedDevice) {
    const memNote = caps.deviceMemoryGb ? ` (${caps.deviceMemoryGb} GB RAM)` : '';
    warnings.push(
      `Mobile/compact device detected${memNote} — input automatically caps at ${caps.recommendedDepthSizePx}px for smooth memory usage.`
    );
  }

  return {
    saveData,
    effectiveType,
    isSlowNetwork,
    isConstrainedDevice: caps.isConstrainedDevice,
    deviceMemoryGb: caps.deviceMemoryGb,
    preferredBackend: caps.preferredBackend,
    estimatedInferenceLabel,
    warningMessage: warnings.length > 0 ? warnings.join(' ') : null,
  };
}

function resolveDefaultStorage(): StorageLike | null {
  try {
    if (typeof globalThis.localStorage !== 'undefined') {
      return globalThis.localStorage;
    }
  } catch {
    // SSR or opaque storage blocked
  }
  return null;
}

/**
 * Reusable, zero-dependency consent state machine for browser-local AI model downloads.
 * Supports:
 *  - 'ask' (default): prompt before downloading uncached models
 *  - 'always': persisted in localStorage, skips prompts until revoked
 *  - one-time session grants ('allow-once') scoped to specific uncached asset IDs
 */
export class AiConsentManager {
  private readonly storageKey: string;
  private readonly storage: StorageLike | null;
  private mode: AiConsentMode;
  private onceGranted = new Set<string>();

  constructor(options: AiConsentManagerOptions = {}) {
    this.storageKey = options.storageKey || DEFAULT_AI_CONSENT_STORAGE_KEY;
    this.storage = options.storage !== undefined ? options.storage : resolveDefaultStorage();
    this.mode = this.readPersistedMode();
  }

  private readPersistedMode(): AiConsentMode {
    if (!this.storage) return 'ask';
    try {
      const raw = this.storage.getItem(this.storageKey);
      return raw === 'always' ? 'always' : 'ask';
    } catch {
      return 'ask';
    }
  }

  public getMode(): AiConsentMode {
    if (this.storage) {
      this.mode = this.readPersistedMode();
    }
    return this.mode;
  }

  public setMode(next: AiConsentMode): void {
    this.mode = next;
    if (next === 'ask') {
      this.onceGranted.clear();
    }
    if (!this.storage) return;
    try {
      if (next === 'always') {
        this.storage.setItem(this.storageKey, 'always');
      } else {
        this.storage.removeItem(this.storageKey);
      }
    } catch {
      // Ignore private browsing quota errors
    }
  }

  public revokeAlwaysAllow(): void {
    this.setMode('ask');
  }

  public clearOnceGrants(): void {
    this.onceGranted.clear();
  }

  /**
   * Grants one-time download permission for specific asset IDs (in-memory only, never persisted).
   */
  public grantOnce(assetIds: string[]): void {
    for (const id of assetIds) {
      if (id) this.onceGranted.add(id);
    }
  }

  public hasOnceGrant(assetIds: string[]): boolean {
    if (assetIds.length === 0) return true;
    return assetIds.every((id) => this.onceGranted.has(id));
  }

  /**
   * Checks whether every uncached asset ID in `uncachedAssetIds` is authorized (either via 'always'
   * or a matching one-time grant), consuming one-time grants on success.
   */
  public consumeAuthorization(uncachedAssetIds: string[]): boolean {
    if (uncachedAssetIds.length === 0) return true;
    if (this.getMode() === 'always') return true;
    if (this.hasOnceGrant(uncachedAssetIds)) {
      for (const id of uncachedAssetIds) {
        this.onceGranted.delete(id);
      }
      return true;
    }
    return false;
  }

  /**
   * Returns true if a download plan requires asking the user before fetching any bytes.
   * Already-cached plans (0 bytes) and 'always' mode return false.
   */
  public needsConsent(plan: AiDownloadPlan): boolean {
    if (plan.allCached || plan.totalDownloadBytes <= 0) return false;
    if (this.getMode() === 'always') return false;
    const uncachedIds = plan.items.filter((i) => !i.cached).map((i) => i.id);
    return !this.hasOnceGrant(uncachedIds);
  }

  /**
   * Applies the user's explicit modal choice ('allow-once' | 'always-allow' | 'cancel').
   * Returns true if execution may proceed, false if user cancelled.
   */
  public applyDecision(decision: AiConsentDecision, plan: AiDownloadPlan): boolean {
    if (decision === 'cancel') {
      return false;
    }
    if (decision === 'always-allow') {
      this.setMode('always');
      return true;
    }
    const uncachedIds = plan.items.filter((i) => !i.cached).map((i) => i.id);
    this.grantOnce(uncachedIds);
    return true;
  }

  public getSnapshot(): AiConsentSnapshot {
    return {
      mode: this.getMode(),
      onceGrantedIds: Array.from(this.onceGranted),
    };
  }
}

export function createAiConsentManager(
  options?: AiConsentManagerOptions
): AiConsentManager {
  return new AiConsentManager(options);
}
