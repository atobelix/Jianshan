#!/usr/bin/env bash
set -euo pipefail

# Downloads Apple's official DepthAnythingV2SmallF16.mlpackage (Apache-2.0) from Hugging Face
# and compiles it into Jianshan/Resources/Models/DepthAnythingV2SmallF16.mlmodelc for ANE execution.

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="$REPO_ROOT/Jianshan/Resources/Models"
COMPILED_MODEL="$OUT_DIR/DepthAnythingV2SmallF16.mlmodelc"

if [[ -d "$COMPILED_MODEL" ]]; then
  echo "[OK] DepthAnythingV2SmallF16.mlmodelc already exists."
  exit 0
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

BASE_URL="https://huggingface.co/apple/coreml-depth-anything-v2-small/resolve/main/DepthAnythingV2SmallF16.mlpackage"
PKG_DIR="$TMP_DIR/DepthAnythingV2SmallF16.mlpackage"
mkdir -p "$PKG_DIR/Data/com.apple.CoreML/weights" "$OUT_DIR"

echo "Downloading Apple Core ML DepthAnythingV2SmallF16.mlpackage..."
curl -fL --retry 3 "$BASE_URL/Manifest.json" -o "$PKG_DIR/Manifest.json"
curl -fL --retry 3 "$BASE_URL/Data/com.apple.CoreML/model.mlmodel" -o "$PKG_DIR/Data/com.apple.CoreML/model.mlmodel"
curl -fL --retry 3 "$BASE_URL/Data/com.apple.CoreML/weights/weight.bin" -o "$PKG_DIR/Data/com.apple.CoreML/weights/weight.bin"

echo "Compiling Core ML model for Apple Neural Engine (iOS 17+)..."
xcrun coremlcompiler compile "$PKG_DIR" "$OUT_DIR"

if [[ ! -d "$COMPILED_MODEL" ]]; then
  echo "::error::coremlcompiler did not produce $COMPILED_MODEL"
  exit 1
fi

du -sh "$COMPILED_MODEL"
echo "[OK] Bundled $COMPILED_MODEL successfully."
