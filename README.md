# 见山 (Jianshan)

> 面向无 LiDAR iOS 设备的纯原生摄影测量地形采集与高程建模应用（Swift + SwiftUI + ARKit + RealityKit + Metal）。

“见山”取意于“看山是山”——用轻盈自然的 Apple 原生交互，还原边坡与微地形的真实绝对高程。

## 核心架构与模块

项目严格遵循 **Clean Architecture + MVVM + Swift Actors**，并将底层引擎拆分为 7 个本地 Swift Package（位于 `Packages/`）：

| 模块 | 路径 | 核心能力 |
| :--- | :--- | :--- |
| **JianshanDomain** | `Packages/JianshanDomain` | 纯 Swift 领域模型（`TerrainProject`, `KeyframeMeta`, `ControlPoint`, `Transform7P`）、引擎协议与业务用例 |
| **CaptureEngine** | `Packages/CaptureEngine` | `ARKit` 世界追踪、相机内参锁定（对焦/曝光/白平衡）、`Accelerate vImage` 拉普拉斯方差模糊检测、体素降采样与 `DiskWriterActor` 增量落盘 |
| **ReconstructionEngine** | `Packages/ReconstructionEngine` | iOS 17+ `PhotogrammetrySession`（`.sequential` 时序加速、三档精度、温控保护与 `BGProcessingTask` 保活）及 `CloudCOLMAPReconstructor` 扩展接口 |
| **GeodesyEngine** | `Packages/GeodesyEngine` | `Accelerate LAPACK (dgesvd_)` Umeyama 七参数相似变换与 RMSE 残差评估、WGS84 UTM / CGCS2000 3° 带投影、EGM2008 水准面插值及 AprilTag 标靶接口 |
| **RenderingEngine** | `Packages/RenderingEngine` | `RealityKit` 3D 视口 + 自定义 Metal 着色器（`ElevationTerrain.metal`）实现高程伪彩色渲染、屏幕空间导数 `fwidth()` 120fps 动态等高线与射线高程探针 |
| **RTKBridge** | `Packages/RTKBridge` | 预留方案 B 接口：`ManualInputSource`、`MockNMEASource`、`BLENMEASource`（CoreBluetooth）、`TCPNMEASource`（Network）及纯 Swift `NMEA0183Parser`（`*XX` 校验和、`$GNGGA`/`$GNGST`） |
| **ProjectStorage** | `Packages/ProjectStorage` | `.terrainproj` Document Bundle 持久化、`SwiftData` 轻量化索引、LAS 1.2 二进制点云 / DXF 等高线 / PDF 精度报告导出 |

## 界面视图（iOS HIG 深色毛玻璃风格）

* **项目工作台 (`ProjectHubView`)**：卡片网格、精度状态徽章、一键清理缓存、左下角悬浮「新建扫描」主按钮。
* **AR 采集取景器 (`CaptureHUDView`)**：顶部状态胶囊（张数/存储/温控/RTK 状态）、底部控制坞（纯扫描质检/轻量化预览切换、内参锁定、自动抽帧/手动单拍、重叠度与质检提醒）。
* **3D 地形与高程配准工作台 (`ModelStudioView`)**：全屏 3D 交互画布 + 三段式抽屉（三维重建 & 控制点 GCP 面板 + RMSE 误差高亮）。
* **高程分析与导出 (`ElevationLegendView` & `ExportSheetView`)**：右侧高程色带图例、0.1m/0.5m/1.0m 实时等高距切换、点击表面高程探针与原生 `ShareLink` 导出。

## 如何编译与运行（macOS / Xcode 或 GitHub Actions）

由于 iOS 原生框架（`SwiftUI`、`ARKit`、`RealityKit`、`Metal`、`PhotogrammetrySession`）仅支持在 macOS Xcode 环境下编译打包：

### 方式 1：在 Mac 上一键打开 Xcode（推荐）

将本目录同步到 macOS（macOS 14+ / Xcode 15.4+）后运行：

```bash
chmod +x scripts/setup_macos.sh
./scripts/setup_macos.sh
```

脚本会自动通过 Homebrew 安装 `xcodegen`，根据 `project.yml` 生成 `Jianshan.xcodeproj` 并在 Xcode 中打开；随后连接 iPhone（iOS 17+）即可真机编译运行。

### 方式 2：无需 Mac，直接用 GitHub Actions 云端验证编译与单元测试

仓库已内置 `.github/workflows/ios-build.yml`（基于 `macos-15` 运行环境）。将代码推送到 GitHub 后，Actions 会自动执行 `xcodegen generate`、iOS Simulator 编译以及 `JianshanTests` 单元测试。

### 可选增强：接入 C++ PROJ / OpenCV AprilTag

* `GeodesyEngine` 已内置纯 Swift 高精度 UTM / CGCS2000 投影与 EGM2008 网格插值；如需接入完整 C++ `PROJ.xcframework` 或 `OpenCV2.xcframework`，只需将二进制 framework 放入 `Packages/GeodesyEngine/` 并在 `GeodesyEngineService` / `DefaultFiducialDetector` 中替换实现即可，Domain 与 UI 层零改动。
