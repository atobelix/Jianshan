#!/usr/bin/env bash
set -euo pipefail

echo "=== 见山 (Jianshan) iOS 工程初始化脚本 ==="

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "提示：iOS 应用编译与真机调试需要在 macOS + Xcode 15.4+ 环境下运行。"
  exit 1
fi

if ! command -v xcodegen >/dev/null 2>&1; then
  echo "正在通过 Homebrew 安装 XcodeGen..."
  brew install xcodegen
fi

echo "正在拉取并编译苹果官方 Core ML 深度模型 (DepthAnythingV2SmallF16)..."
chmod +x scripts/fetch_depth_model.sh
./scripts/fetch_depth_model.sh || echo "提示：模型下载跳过，应用将自动使用多帧交叉验证点云构网。"

echo "正在根据 project.yml 生成 Jianshan.xcodeproj..."
xcodegen generate

echo "完成！正在打开 Xcode..."
open Jianshan.xcodeproj
