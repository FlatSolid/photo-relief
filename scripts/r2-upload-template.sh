#!/usr/bin/env bash
# Generic Cloudflare R2 / S3 self-hosting upload template for @flatsolid/photo-relief
# Downloads & SHA-256 verifies all 9 commercially safe assets
# (3 ONNX models + 6 ONNX Runtime Web 1.21.0 files) and uploads them
# to a Cloudflare R2 bucket with immutable caching headers.
#
# Usage:
#   ./scripts/r2-upload-template.sh --bucket my-ai-bucket --prefix v1
#   ./scripts/r2-upload-template.sh --bucket my-ai-bucket --prefix v1 --dry-run
#   ./scripts/r2-upload-template.sh --download-only

set -euo pipefail

BUCKET=""
PREFIX="v1"
CACHE_DIR=".cache"
DRY_RUN=0
DOWNLOAD_ONLY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --bucket)
      BUCKET="${2:-}"
      shift 2
      ;;
    --prefix)
      PREFIX="${2:-v1}"
      shift 2
      ;;
    --cache-dir)
      CACHE_DIR="${2:-.cache}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --download-only)
      DOWNLOAD_ONLY=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--bucket <r2-bucket>] [--prefix <v1>] [--cache-dir <.cache>] [--dry-run] [--download-only]"
      exit 0
      ;;
    *)
      echo "Unknown flag: $1" >&2
      exit 1
      ;;
  esac
done

PREFIX="${PREFIX#/}"
PREFIX="${PREFIX%/}"

if [ "$DOWNLOAD_ONLY" -eq 0 ] && [ -z "$BUCKET" ]; then
  echo "Error: --bucket <name> is required unless --download-only is set." >&2
  exit 1
fi

sha256_of() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

fetch_and_verify() {
  local rel="$1"
  local expected_sha="$2"
  local url_primary="$3"
  local url_fallback="$4"
  local dest="${CACHE_DIR}/${rel}"

  mkdir -p "$(dirname "$dest")"

  if [ -f "$dest" ]; then
    local actual
    actual="$(sha256_of "$dest")"
    if [ "$actual" = "$expected_sha" ]; then
      echo "[CACHED]   ${rel}"
      return 0
    fi
    echo "[REFRESH]  ${rel} checksum mismatch, re-downloading..."
  fi

  echo "[FETCH]    ${rel}"
  if ! curl -fSL --retry 2 --connect-timeout 10 --max-time 300 -o "${dest}.tmp" "$url_primary" 2>/dev/null; then
    rm -f "${dest}.tmp"
    echo "[MIRROR]   Trying fallback URL for ${rel}..."
    curl -fSL --retry 2 --connect-timeout 10 --max-time 300 -o "${dest}.tmp" "$url_fallback"
  fi

  local got_sha
  got_sha="$(sha256_of "${dest}.tmp")"
  if [ "$got_sha" != "$expected_sha" ]; then
    rm -f "${dest}.tmp"
    echo "SHA-256 mismatch for ${rel}: expected ${expected_sha}, got ${got_sha}" >&2
    exit 1
  fi
  mv "${dest}.tmp" "$dest"
  echo "[VERIFIED] ${rel} (${got_sha})"
}

upload_r2() {
  local rel="$1"
  local content_type="$2"
  local src="${CACHE_DIR}/${rel}"
  local key="${PREFIX}/${rel}"

  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[DRY-RUN]  wrangler r2 object put \"${BUCKET}/${key}\" --remote --file=\"${src}\" --content-type=\"${content_type}\" --cache-control=\"public, max-age=31536000, immutable\""
    return 0
  fi

  npx wrangler r2 object put "${BUCKET}/${key}" \
    --remote \
    --file="${src}" \
    --content-type="${content_type}" \
    --cache-control="public, max-age=31536000, immutable"
}

echo "=== Step 1: Download & verify 9 locked permissive assets ==="

# 3 single-file ONNX models (Apache-2.0 / BSD-3-Clause, 0 external initializers)
fetch_and_verify \
  "depth-anything-v2-small-q4f16.onnx" \
  "eca72971aea64216d767c70c534160de53b5435b588d362bac6dbd5a73f9bf1e" \
  "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_q4f16.onnx" \
  "https://hf-mirror.com/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_q4f16.onnx"

fetch_and_verify \
  "depth-anything-v2-small-q8.onnx" \
  "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d" \
  "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx" \
  "https://hf-mirror.com/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx"

fetch_and_verify \
  "realesr-general-x4v3.onnx" \
  "1940a93ee08283a0a7286183186357b1688fe9fa8ede74604b424586aaddf112" \
  "https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx" \
  "https://hf-mirror.com/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx"

# 6 ORT 1.21.0 runtime files (MIT)
fetch_and_verify \
  "ort/1.21.0/ort.webgpu.min.js" \
  "4f397348ce6919c6787a798e228d529a0f0f97af6d65ffa4c51787fcd5d7d314" \
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.js" \
  "https://unpkg.com/onnxruntime-web@1.21.0/dist/ort.webgpu.min.js"

fetch_and_verify \
  "ort/1.21.0/ort.wasm.min.js" \
  "7158db72c0437b79292a930b88f9a0595309a711e99037ffc40fd2c5dd289f5f" \
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.js" \
  "https://unpkg.com/onnxruntime-web@1.21.0/dist/ort.wasm.min.js"

fetch_and_verify \
  "ort/1.21.0/ort-wasm-simd-threaded.jsep.wasm" \
  "0663b902fb3937883a34375926bdfe3e1c86cd4c99cbc04c06a7cdf46c78bdde" \
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort-wasm-simd-threaded.jsep.wasm" \
  "https://unpkg.com/onnxruntime-web@1.21.0/dist/ort-wasm-simd-threaded.jsep.wasm"

fetch_and_verify \
  "ort/1.21.0/ort-wasm-simd-threaded.jsep.mjs" \
  "b69c8812bf2d8356dd248fef0abb35e22d1f05f9c593ca34d4b942f35ea93592" \
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort-wasm-simd-threaded.jsep.mjs" \
  "https://unpkg.com/onnxruntime-web@1.21.0/dist/ort-wasm-simd-threaded.jsep.mjs"

fetch_and_verify \
  "ort/1.21.0/ort-wasm-simd-threaded.wasm" \
  "06b3f98e5aa2fffec1e3ac57a48bf1073828c6624e14d210750bc596c2e35d65" \
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort-wasm-simd-threaded.wasm" \
  "https://unpkg.com/onnxruntime-web@1.21.0/dist/ort-wasm-simd-threaded.wasm"

fetch_and_verify \
  "ort/1.21.0/ort-wasm-simd-threaded.mjs" \
  "e9ba2350c370278fc90108f1514fb9ce6a4051341ab977b5b0dca7eca9e78dfa" \
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort-wasm-simd-threaded.mjs" \
  "https://unpkg.com/onnxruntime-web@1.21.0/dist/ort-wasm-simd-threaded.mjs"

if [ "$DOWNLOAD_ONLY" -eq 1 ]; then
  echo "=== Done (--download-only). All 9 assets verified in ${CACHE_DIR}/ ==="
  exit 0
fi

echo "=== Step 2: Upload 9 assets to R2 bucket '${BUCKET}' under '${PREFIX}/' ==="

upload_r2 "depth-anything-v2-small-q4f16.onnx" "application/octet-stream"
upload_r2 "depth-anything-v2-small-q8.onnx" "application/octet-stream"
upload_r2 "realesr-general-x4v3.onnx" "application/octet-stream"

upload_r2 "ort/1.21.0/ort.webgpu.min.js" "application/javascript; charset=utf-8"
upload_r2 "ort/1.21.0/ort.wasm.min.js" "application/javascript; charset=utf-8"
upload_r2 "ort/1.21.0/ort-wasm-simd-threaded.jsep.wasm" "application/wasm"
upload_r2 "ort/1.21.0/ort-wasm-simd-threaded.jsep.mjs" "application/javascript; charset=utf-8"
upload_r2 "ort/1.21.0/ort-wasm-simd-threaded.wasm" "application/wasm"
upload_r2 "ort/1.21.0/ort-wasm-simd-threaded.mjs" "application/javascript; charset=utf-8"

echo "=== Done! Configure CORS (GET/HEAD, AllowedOrigins) on bucket '${BUCKET}' and pass assetBaseUrl: 'https://<your-custom-domain>/${PREFIX}/' ==="
