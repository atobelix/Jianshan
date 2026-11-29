# 见山（Jianshan）v0.0.4 空间三维重建架构重构设计方案（RFC v3.0）

> **文档状态**：架构设计草案（待拍板评审）  
> **目标版本**：`v0.0.4`（严格遵循小版本递增策略，拒绝跨级跳号）  
> **适用仓库**：`Jianshan`（原生 iOS Swift / Metal / XcodeGen 工程）  
> **基准代码**：`main @ 12c9fde`（`v0.0.3`）  
> **参考开源库（均已拉取至 `reference/`，已 `.gitignore`）**：
> - [`shuta-ochiai/Splatelier`](https://github.com/shuta-ochiai/Splatelier)（Apache-2.0，纯视觉无 LiDAR 端侧 BA + MVS + 3DGS + GOF-TSDF 网格提取完整标杆）
> - [`rayanht/msplat`](https://github.com/rayanht/msplat)（Apache-2.0，零外部框架依赖纯 C++/Metal 融合 3DGS 训练引擎）
> - [`scier/MetalSplatter`](https://github.com/scier/MetalSplatter)（MIT，Apple 平台事实标准 3DGS 实时 Metal 渲染器 + `SplatIO` / `SPZ`）
> - [`Voxelio-app/ios-gaussian-splatting-demo`](https://github.com/Voxelio-app/ios-gaussian-splatting-demo)（PolyForm Noncommercial 1.0.0，仅作端侧数据包与训练交互设计参考，不拷贝其业务代码）

---

## 目录

1. [重构背景与 v0.0.3 根因复盘](#1-重构背景与-v003-根因复盘)
2. [v0.0.4 架构总目标与核心设计原则](#2-v004-架构总目标与核心设计原则)
3. [参考开源库深度源码评估与选型决策](#3-参考开源库深度源码评估与选型决策)
4. [总体系统架构与端到端数据流](#4-总体系统架构与端到端数据流)
5. [实时扫描子系统设计（CaptureEngine v2）](#5-实时扫描子系统设计captureengine-v2)
6. [离线几何前处理子系统设计（GeometryCore：帧质检 + BA + MVS）](#6-离线几何前处理子系统设计geometrycore帧质检--ba--mvs)
7. [端侧 3DGS 训练与几何监督子系统设计（GaussianEngine）](#7-端侧-3dgs-训练与几何监督子系统设计gaussianengine)
8. [从 3DGS 提取可量测网格与地形/GIS 衔接（Meshing & Geodesy）](#8-从-3dgs-提取可量测网格与地形gis-衔接meshing--geodesy)
9. [双模态 3D 视口与交互架构（RenderingEngine v2）](#9-双模态-3d-视口与交互架构renderingengine-v2)
10. [工程包拓扑、持久化格式与 Schema v3 迁移](#10-工程包拓扑持久化格式与-schema-v3-迁移)
11. [内存预算、热控节流与前后台断点续算（R6 闭环）](#11-内存预算热控节流与前后台断点续算r6-闭环)
12. [构建系统、依赖治理与 GitHub Actions CI/CD 改造](#12-构建系统依赖治理与-github-actions-cicd-改造)
13. [分阶段实施路线图与工期估算](#13-分阶段实施路线图与工期估算)
14. [测试体系、量化验收基准与风险缓解矩阵](#14-测试体系量化验收基准与风险缓解矩阵)
15. [待拍板决策清单](#15-待拍板决策清单)

---

## 1. 重构背景与 v0.0.3 根因复盘

### 1.1 实机表现与现象汇总

在 `v0.0.2` → `v0.0.3`（`12c9fde`）的迭代中，团队围绕单目深度估计算法与稀疏体素 TSDF 做了大量工程修补（包括拓扑安全 QEM 简化、1.8 cm 实时网格、原生 4:3 Core ML 裁切输入、放宽仿射截距 `beta ∈ [-2.5, 2.5]`、柔化 free-space carving、录制态门控 UI 等）。然而在**无 LiDAR 的标准版 iPhone** 真机实测中，仍存在两类无法通过调参消除的结构性缺陷：

1. **实时扫描阶段（Live Scan）几何错位**：
   - 屏幕叠加的逼近三角网在真实桌面、工位物体上出现明显“假起伏”（网格一个起伏、真实桌面一个起伏），边长即便压到 1.8 cm 仍无法贴合实物轮廓。
   - 实时扫描视觉反馈滞后，且缺乏基于真实视差的覆盖密度指示。
2. **离线建模阶段（Offline Reconstruction）模型碎裂与纸片化**：
   - 融合预览中看似有大量散点/体素，但经 Surface Nets 提取与后处理后，最终真实空间模型退化为大量浮空三角碎片（见实机测试截图 `IMG_6774.jpg`、`IMG_6775.jpg`）。
   - 杂乱桌面（显示器、键盘、线缆、杯具、边缘薄结构）呈现“纸片状”，侧视勉强可见，正视完全无法辨识场景结构。

### 1.2 数学与物理层面的根因剖析

通过对照最新学术文献（[Learning-based Monocular Depth Estimation for Photogrammetric 3D Reconstruction, 2026](https://www.researchgate.net/publication/410761027_Learning-based_Monocular_Depth_Estimation_for_Photogrammetric_3D_Reconstruction)）与行业成熟方案（[Splatelier](https://github.com/shuta-ochiai/Splatelier)、[Niantic Spatial Pipeline](https://www.nianticspatial.com/blog/geometrically-accurate-reconstruction)），可以确认 `v0.0.3` 失败的根本原因并非某一行代码 bug，而是**四个底层假设同时失效**：

| 维度 | `v0.0.3` 当前实现 | 根本物理缺陷 | 后果 |
|---|---|---|---|
| **深度源** | `DepthAnythingV2SmallF16` 单帧相对视差 + 每帧仿射 `(α, β)` 拟合法 | 单目深度是单帧语义猜测，跨视角存在**非线性局部曲率漂移**，线性仿射 `1/z = αd + β` 无法拉平弯曲的深度场 | 多帧投影到同一 3D 空间时误差达 3–10 cm，TSDF 正负符号场互相抵消，零交叉面断裂成碎片 |
| **位姿源** | 直接信任 ARKit 实时 `cameraTransform` | ARKit VIO 在环绕扫描中存在累计漂移，且其内部隐式回环会突然“折弯”局部轨迹 | 即使深度完全准确，未平差的位姿也会导致重影、分层与双层墙面 |
| **扫描/建模耦合** | 扫描期与离线期共用同一套单目深度 + TSDF 逻辑 | 把面向“实时交互反馈”的粗糙近似直接当成“最终成片”的几何引擎 | 预览和成片承受同样的先天上限，越调参越顾此失彼 |
| **表达范式** | 单一显式三角网格（TSDF + Surface Nets + Atlas 烘焙） | 显式体素网格对桌面细杆、线缆、反光屏幕、弱纹理区域天然不友好，且纹理拼接极易在几何不准时出现严重重影 | 真实空间观感远不如 3D Gaussian Splatting（3DGS）的辐射场表达 |

### 1.3 为什么必须做方向性架构重构而非继续小修小补

继续在 `DepthKit`（`OrientedDepthEstimator` + `MetricScaleLockSolver` + `MultiViewPhotometricRefiner`）和 `SpatialFusionCore`（单目深度 TSDF）上打补丁，存在三个不可逾越的死胡同：

1. **信息论瓶颈**：单张图片不包含绝对尺度与跨视角几何约束；再怎么优化仿射对齐（哪怕换成更高阶多项式），在稀疏 ARKit 特征点不足的纯色桌面或复杂室内场景中都无法稳定收敛。
2. **表达能力瓶颈**：见山的第一定位是**空间三维重建（真实空间浏览）**，第二定位是**地形高程分析与测绘导出**。显式 TSDF 网格即便在 LiDAR 机型上也难以达到照片级真实观感；而在无 LiDAR 机型上，纯靠 TSDF 更是两头落空。
3. **维护成本倒挂**：当前 `v0.0.3` 中自研了近 5,500 行实验性质的深度校准、体素池、Surface Nets、UV Chart 打包、纹理均衡与 Z-Buffer 烘焙代码，已暴露出多处结构性债务（见 `docs/v0.1.0-spatial-refactor/code_review_v0.1.0.md`），维护这套非主流自研管线的成本远高于切换到行业验证的 **BA + MVS + 3DGS + GOF-TSDF** 主干架构。

---

## 2. v0.0.4 架构总目标与核心设计原则

### 2.1 产品与工程总目标

`v0.0.4` 的核心使命是：**让一台没有 LiDAR 的普通 iPhone（A14 及以上，如 iPhone 12/13/14/15/16 标准版），纯靠单摄像头 + IMU + 本地 GPU，即可在扫描时看到真正贴合实物的实时三维覆盖反馈，并在扫描结束 1–4 分钟内于手机本地产出照片级连贯的真实空间（3DGS），同时自动提取出可用于见山高程设色、等高线、测距、RTK/GCP 配准与 GIS 导出的水密/干净三角网格（OBJ/PLY/USDZ）。**

同时，针对配备 LiDAR 的 iPhone Pro / iPad Pro 机型，将其作为**可选的硬件增强通道**（直接提供米制深度先验与加速种子点），而非硬性门槛。

### 2.2 六大核心设计原则

1. **扫描与建模彻底解耦（Capture ≠ Final Reconstruction）**：
   - 扫描阶段的唯一职责是：**采集高质量低模糊关键帧 + 精确 ARKit 相对运动 + 实时几何覆盖反馈**。扫描期的实时预览（Streaming MVS 实时面元 / Surfel）绝不直接充当最终成片。
   - 离线阶段的职责是：**对落盘数据集执行全局光束法平差（BA）→ 稠密多视角立体匹配（MVS）→ 端侧 3DGS 训练 → GOF 表面深度 TSDF 网格提取**。
2. **彻底淘汰单目相对深度 TSDF，拥抱多视角几何（Multi-View Geometry）**：
   - 任何进入三维空间的几何点，都必须经过**多帧视差三角化（Plane-Sweep + SGM + 跨视角一致性检验）**或**多视角辐射场光度收敛（3DGS）**，不再使用单帧相对深度猜测直接融体素。
   - 移除 `DepthAnythingV2SmallF16.mlmodelc` 强依赖，安装包瘦身且不再受 Core ML 相对深度模型协议与推理畸变束缚。
3. **双表达统一（Dual-Representation First-Class Citizen）**：
   - **主资产（真实空间）**：压缩 3DGS 资产（`.spz` / `.ply`），由 `MetalSplatter` 渲染，负责极致的真实感、光影、薄结构与自由漫游。
   - **伴生资产（几何量测与地形）**：由收敛后的 3DGS 场渲染一致表面深度（Gaussian Opacity Fields, `T = 0.5`）并经 TSDF + Marching Cubes 提取的 `TerrainMesh`（`.obj` / `.ply`），无缝复用见山已有的 `GeodesyEngine`（AprilTag、Umeyama 7P、CGCS2000）、`RTKBridge` 与 `TerrainExporters`（GeoTIFF/DEM/DXF/LAS/OBJ/USDZ）。
4. **站立在成熟、协议友好、经得起检验的开源底座之上**：
   - 仅引入 **Apache-2.0 / MIT** 商用友好协议的成熟原生组件，拒绝 Unity 封装、拒绝闭源收费 SDK（如 Niantic NSDK）、拒绝 AGPL/非商限制组件（`ios-gaussian-splatting-demo` 仅阅读参考，绝不拷贝代码）。
5. **100% 端侧离线优先 + 保留开放数据契约**：
   - 扫描数据集采用行业通用的标准结构（`transforms.json` + `frames/` + `sparse_points.bin`），既能在手机本地完成端到端重建，也天然兼容桌面端 COLMAP / Nerfstudio / `CloudCOLMAPReconstructor` 扩展。
6. **工程级稳定性（热控、内存上限、断点续算、严格并发）**：
   - 彻底兑现前代未完成的 R6 承诺：前后台切换监听（`willResignActive` / `didBecomeActive`）、分阶段可恢复 Checkpoint、热态动态降频与显存上限保护。

---

## 3. 参考开源库深度源码评估与选型决策

我们在 `C:\software\Jianshan\reference\` 下完整拉取并阅读了四个核心开源仓库的源码与构建配置，逐项评估如下：

### 3.1 `shuta-ochiai/Splatelier`（Apache-2.0）——核心架构蓝本与几何/训练引擎

通过通读 `reference/Splatelier/Package.swift` 及 `Sources/` 下 247 个源码文件，确认其是目前 GitHub 上**唯一完整跑通“无 LiDAR iPhone 纯视觉 → 实时 MVS 面元预览 → 离线 BA + MVS → 端侧 3DGS → GOF 自动提取 TSDF 网格”全链路的 Apache-2.0 原生 Swift 工程**。

**关键源码解剖**：
- **实时扫描层（`Sources/Capture/LiveMVSReconstructor.swift` + `StreamingMVS.swift` + `CaptureSurfelMap.swift`）**：
  - 每到达一个关键帧，先计算 Census 特征，再与之前的关键帧在 GPU 上跑 Plane-Sweep + SGM 立体匹配，经过跨视角深度一致性检查后，才将确认的点插入 7 层八叉树多分辨率面元图 `CaptureSurfelMap`（最细 `5 mm`，按像素在表面上的物理投影尺寸 `pixelSize / cos(θ)` 自动分配层级，靠近拍时自动细化覆盖粗面元，并自动剔除浮在实测表面前方的粗面元 `carve`）。
  - **这直接解释了为什么纯视觉无 LiDAR 手机在扫描时能看到紧贴桌面且越扫越清晰的三维覆盖效果！**
- **帧质检层（`Sources/Capture/CaptureFrameQualityFilter.swift`）**：
  - 核心创新是用**物理运动模糊像素数**（由 ARKit 相机线速度/角速度 × 曝光时间算出，`maxMotionBlurPixels = 3.0 px`）替代传统拉普拉斯方差，避免把“清晰但低纹理的桌面/白墙”误判为模糊帧；同时叠加基于边缘宽度的 `blurScore` 与过曝/欠曝门控，并设 `minKeepFraction = 0.65` 兜底。
- **位姿平差层（`Sources/Capture/CaptureBA.swift` + `Sources/Trainer/Geometry/BundleAdjustment*.swift` + `ORBPipeline.swift`）**：
  - 在 GPU 上提取 FAST + BRIEF（ORB）特征并做近邻与回环匹配（结合 ARKit 特征点共视 bitset），使用基于点消元 QR 分解的平方根光束法平差（Square-Root BA，`ba_point_qr.metal` + `ba_point_reduce.metal` + Accelerate `ACCELERATE_NEW_LAPACK`）。
  - 关键工程细节：约束相机更贴近 ARKit 的**帧间相对运动**而非 ARKit 绝对位姿（避免 ARKit 内部突然回环跳变撕裂重建）。
- **离线稠密 MVS 层（`Sources/Trainer/Geometry/CostVolumeMVS.swift` + `PlaneSweepCostVolume.swift` + `SGMAggregation.swift`）**：
  - 复现 Mobile3DRecon（ISMAR 2020）：每帧选 `M = 5` 个最佳共视参考帧，构建 `K = 64` 层深度假设的 Improved Census 代价体，运行 SIMD-group 优化的 8 路径 SGM 聚合（`sgm_aggregate_simd.metal`），再做 `confidenceThreshold = 0.15` 过滤与 Galliani/fusibile 多视角一致性融合（`vMin = 2`, `relTol = 0.02`, 深度平均），最后做 `5 mm` 体素去重。
- **端侧 3DGS 训练与几何监督（`Sources/Trainer/GaussianTrainer.swift` + `Training/GeometryRegularization.swift` + `GaussianSurfaceDepth.swift`）**：
  - 基于 `mlx-swift` + 预编译 Slang→Metal 着色器（`.metal` 文件已检入仓库，**编译 App 时无需安装 Slang 工具链**）。
  - 采用 PocketGS 圆盘初始化、MCMC + ImprovedGS+ 长轴分裂致密化、PPISP 逐帧曝光/白平衡补偿、方向球谐背景壳、以及 **Geometry-Grounded Gaussian Opacity Field（GOF）深度正则化**。
- **自动网格提取（`Sources/Capture/CaptureMeshing.swift` + `TSDFFusion.swift` + `MarchingCubes.swift`）**：
  - 从训练好的 3DGS 模型渲染每个视角的 `T = 0.5` 射线透射率表面深度（`gof_depth.metal`，15 步二分搜索），裁剪到 `2.5 × medianDepth`，送入两级稀疏 `8³` 块 TSDF 融合（`tsdf_integrate.metal`），再经 Marching Cubes 与连通域过滤（`minComponentTriangles = 200`）输出干净三角网格。
- **平台与依赖约束**：
  - `Package.swift` 声明 `swift-tools-version: 6.0`、`.iOS(.v18)`，依赖 `ml-explore/mlx-swift`（MIT）与 `scier/spz-swift`（MIT）。

### 3.2 `rayanht/msplat`（Apache-2.0）——纯 C++/Metal 零依赖训练引擎评估

通读 `reference/msplat/CMakeLists.txt`、`scripts/build-xcframework.sh`、`core/include/msplat_c_api.h`、`swift/Package.swift` 后，发现其优势与短板同样清晰：

- **优势**：
  - **绝对零第三方机器学习框架依赖**：仅依赖系统 Metal / MPS / ImageIO / CoreGraphics（以及 header-only 的 `nlohmann/json`、`nanoflann`），无 `mlx-swift` 包体与金属库加载开销。
  - **极致速度与低内存**：单 Metal Command Encoder 内融合投影、16×16 Tile 局部双调排序（Bitonic Sort）、光栅化、可分离 11-tap SSIM、反向传播与融合 Adam，支持原生 `.ckpt` 断点保存与加载（`msplat_trainer_save_checkpoint` / `load_checkpoint`）以及零拷贝实时渲染预览（`msplat_trainer_render_pose_to_buffer`）。
- **局限（决定其不能单独替代 Splatelier 全链路）**：
  1. **缺少几何前处理**：`msplat` 仅是纯 3DGS 训练器，输入假设已经是精确位姿的 COLMAP / Nerfstudio 数据集 + 初始点云；在无 LiDAR iPhone 上若直接喂 ARKit 原始位姿，缺乏 BA 与 MVS 种子点会导致场景发糊或重影。
  2. **缺少几何正则与 GOF 表面深度提取**：`msplat` 以视觉 PSNR 为单一优化目标，没有 `GaussianOpacityField` / 2DGS 表面约束，直接拿它的 3D 高斯转网格会出现表面空洞与漂浮物，不利于见山的测绘与高程分析。
  3. **上游构建脚本仅针对 macOS**：`CMakeLists.txt` 第 61 行硬编码 `xcrun -sdk macosx metal`，`swift/Package.swift` 仅声明 `.macOS(.v15)`；若要编入 iOS 需改造 CMake iOS 交叉编译脚本（针对 `iphoneos` arm64 与 `iphonesimulator` 生成双架构 XCFramework 与 `iphoneos` metallib）。

### 3.3 `scier/MetalSplatter`（MIT）——毫无争议的 3DGS 渲染器标准选型

通读 `reference/MetalSplatter/Package.swift` 与源码结构：
- 模块划分极其干净：`PLYIO`（独立二进制/ASCII PLY 读写）、`SplatIO`（统一读写 `.ply` / `.splat` / `.spz`，依赖 `scier/spz-swift`）、`MetalSplatter`（核心 `SplatRenderer` + `SplatSorter` + `MultiStageRenderPath.metal`）。
- 726+ Stars，经 Apple Vision Pro、iOS、macOS 大量生产应用检验，MIT 协议完全无商用限制。
- **重要细节（从 Splatelier `Package.swift` 注释中发现的实战经验）**：标准版 `MetalSplatter` 在非 sRGB 目标纹理上的混合色彩空间与训练期略有差异，Splatelier 对其做了轻量 patch 使其在 sRGB 空间与训练期合成完全一致，并增加了移动时随机透明防闪烁（SteadySplats）与网格叠加层支持。见山可直接通过局部 Swift Package 引入 `MetalSplatter`（含该色彩空间对齐补丁）。

### 3.4 核心技术路线最终选型决策（架构 ADR）

综合以上源码实读结果，我们在两条具体实现路线之间做出明确权衡：

| 对比维度 | 路线 I（推荐主选）：采用 Splatelier 架构体系（`mlx-swift` + 预编译 Metal 内核 + `MetalSplatter`） | 路线 II（备选）：自拼装纯 Metal 栈（移植 Splatelier BA/MVS 到纯 Metal + `msplat` 训练 + `MetalSplatter`） |
|---|---|---|
| **无 LiDAR 端到端完整度** | **100% 闭环**：实时 Streaming MVS 面元 + 离线 BA + 离线 MVS + 3DGS（含 PPISP 曝光补偿 + GOF 几何正则）+ 自动 TSDF 网格提取全部已有 Apache-2.0 参考实现 | BA、MVS、GOF 表面深度提取全需脱离 MLX 重写为纯 Metal/Swift 胶水代码，工作量翻 3–4 倍且极易引入数值回归 |
| **可量测网格与地形精度** | **极高**：内置 `GaussianSurfaceDepth`（GOF `T=0.5`）几何监督，导出的网格平整、水密、无漂浮物，直接喂给见山 `GeodesyEngine` | **中偏低**：`msplat` 无几何监督，高斯容易“看着对但几何悬空”，后续网格提取仍需另起炉灶 |
| **工程构建复杂度** | **低–中**：纯 SwiftPM 管理（`mlx-swift` + `spz-swift` + 本地 `MetalSplatter`），XcodeGen + GitHub Actions `macos-15` 直接构建，**无需 CMake 交叉编译** | **高**：需维护 CMake iOS 交叉编译、`MsplatCore.xcframework` 产物与两套 Metal Shader 编译链 |
| **最低 iOS 版本要求** | 需将 `project.yml` 从 `iOS 17.0` 升级至 **`iOS 18.0`**（Swift 6.0），硬件要求 A14+（iPhone 12 及以上） | 理论上可留在 iOS 17.0，但 `MetalSplatter` 最新版同样已要求 `iOS 18.0` / Swift 6.1 |
| **包体与内存开销** | `mlx-swift` 静态库与 `mlx.metallib` 会增加约 15–25 MB IPA 体积（比 v0.0.3 移除的 50 MB `DepthAnythingV2SmallF16.mlmodelc` 反而**更小**！） | 包体最小（约增加 3–5 MB），训练期峰值内存略低 ~15% |

**架构决策（ADR-001）**：
- **首选路线 I（Splatelier 全栈架构移植与深度整合）**作为见山 `v0.0.4` 的正式技术底座：以 **Swift 6 + `mlx-swift` + Splatelier 预编译 Metal 内核（Apache-2.0）+ `MetalSplatter`（MIT）+ `spz-swift`（MIT）** 重构见山的扫描与重建主干；同时保留抽象协议 `GaussianTrainerEngine`，使未来在需要超低内存设备适配时仍可平滑插拔 `msplat` 后端。
- **最低系统版本**：`project.yml` 升级 `IPHONEOS_DEPLOYMENT_TARGET` 至 `18.0`，`SWIFT_VERSION` 升级至 `6.0`（当前 GitHub Actions `macos-15` Runner 已默认搭载 Xcode 16 + iOS 18 SDK，且 2026 年末现役主力无 LiDAR iPhone 12–16 均运行 iOS 18+）。
- **彻底清理废弃资产**：移除 `DepthAnythingV2SmallF16` 模型下载与打包脚本、`DepthKit` 中的单目相对深度校准与光度精修管线，以及 `ReconstructionEngine` 中旧版单目 TSDF 烘焙代码。

---

## 4. 总体系统架构与端到端数据流

### 4.1 顶层分层架构图

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Jianshan App (SwiftUI / iOS 18+)                     │
│  ProjectHubView  │  CaptureHUDView (v2)  │  ModelStudioView (双模态视口)     │
└────────┬───────────────────────┬──────────────────────────┬─────────────────┘
         │                       │                          │
         ▼                       ▼                          ▼
┌───────────────────┐  ┌──────────────────────────┐  ┌────────────────────────┐
│  ProjectStorage   │  │    CaptureEngine (v2)    │  │  RenderingEngine (v2)  │
│  Bundle Schema v3 │  │ • ARKit 6DoF + 关键帧门控 │  │ • 真实空间: MetalSplatter│
│  • transforms.json│  │ • LiveMVSReconstructor   │  │ • 高程/测绘: RealityKit │
│  • frames/*.jpg   │  │ • CaptureSurfelMap (7层) │  │   + ElevationTerrain   │
│  • scene.spz/.ply │  │ • LiDAR 可选增强采集      │  │ • 统一 OrbitCamera +   │
│  • mesh.obj/.ply  │  │ • 录制态严格门控          │  │   测距 / GCP / 剖面探针 │
│  • checkpoint/    │  └────────────┬─────────────┘  └───────────▲────────────┘
└────────┬──────────┘               │                            │
         │                          ▼                            │
         │          ┌───────────────────────────────────┐        │
         │          │    ReconstructionEngine (v2)      │        │
         │          │  SpatialReconstructionPipeline    │        │
         │          │  (Actor + Thermal + Checkpoint)   │        │
         │          └─┬───────────────┬───────────────┬─┘        │
         │            │               │               │          │
         ▼            ▼               ▼               ▼          │
┌────────────────────────────────────────────────────────────────┴────────────┐
│                           核心计算包层 (Local SPM)                           │
│                                                                             │
│  ┌──────────────────────┐ ┌──────────────────────┐ ┌──────────────────────┐ │
│  │  GeometryCore (新增)  │ │ GaussianEngine (新增) │ │ SpatialFusionCore(留)│ │
│  │ • FrameQualityFilter │ │ • PocketGS 圆盘初始化 │ │ • GOF 深度 TSDF 融合  │ │
│  │ • ORB + ARKit BA     │ │ • MLX+Metal 3DGS 训练 │ │ • Marching Cubes     │ │
│  │ • StreamingMVS       │ │ • MCMC+ImprovedGS+   │ │ • 连通域碎片剔除      │ │
│  │ • CostVolumeMVS(SGM) │ │ • PPISP 曝光/白平衡   │ │ • MeshBVH 射线求交    │ │
│  │ • PoseGraph 回环      │ │ • GOF 表面深度监督    │ │                      │ │
│  └──────────────────────┘ └──────────────────────┘ └──────────────────────┘ │
│                                                                             │
│  ┌──────────────────────┐ ┌──────────────────────┐ ┌──────────────────────┐ │
│  │   GeodesyEngine (留)  │ │    RTKBridge (留)    │ │  JianshanDomain (扩) │ │
│  │ • AprilTag 标靶识别   │ │ • BLE / TCP NMEA0183 │ │ • SplatAsset 元数据   │ │
│  │ • Umeyama 7 参数配准  │ │ • 实时 RTK 状态流    │ │ • Schema v3 契约     │ │
│  │ • CGCS2000 / UTM 投影 │ │                      │ │ • 统一进度与检查点模型 │ │
│  └──────────────────────┘ └──────────────────────┘ └──────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 4.2 端到端数据流（扫描 → 离线重建 → 双模态查看与测绘导出）

```text
[Stage 0: 实时扫描（点击“开始录制”后激活）]
  ARKit ARFrame (1920x1440 YCbCr + 6DoF Pose + Intrinsics + Exposure + FeaturePoints [+ Optional LiDAR])
    ├──► 实时关键帧选择器 (位姿基线 ≥ 5cm / 旋转 ≥ 5° + 运动模糊预筛)
    │       ├──► 异步落盘 (DiskWriterActor → frames/frame_NNNN.jpg + manifest.jsonl)
    │       └──► LiveMVSReconstructor (后台串行 GPU 队列, maxBacklog=2)
    │               └──► StreamingMVS (512px Census → PlaneSweep → SGM → 一致性过滤)
    │                       └──► CaptureSurfelMap (7级多分辨率面元 + 前景雕刻)
    │                               └──► CaptureSurfelRenderer (叠加在相机画面上，仅做实时贴合反馈)
    └──► AprilTag / RTK 控制点观测（实时记录到 calibration_observations.json）

[Stage 1: 离线前处理与帧清洗（进度 0% → 12%）]
  读取落盘关键帧 → CaptureFrameQualityFilter (物理运动模糊 ≤ 3px + 边缘宽度 + 曝光裁剪门控)
    └──► 保留清晰有效帧（保底 ≥ 65% 或 ≥ 12 帧）→ 写入 Checkpoint Stage 1

[Stage 2: 全局位姿精修 BA（进度 12% → 28%）]
  ORB (FAST+BRIEF) 特征提取与匹配 + ARKit 共视回环检测 (covisible bitset)
    └──► Square-Root Bundle Adjustment (GPU 点消元 QR + Accelerate Shifted CholeskyQR)
            └──► 输出精修后相机位姿 refined_poses.json（锁住米制尺度，消除回环折弯）→ Checkpoint Stage 2

[Stage 3: 稠密多视角立体匹配 MVS 种子点（进度 28% → 45%）]
  以精修位姿运行 CostVolumeMVS (M=5 参考帧, K=64 深度层, Improved Census, 8 路径 SIMD SGM)
    └──► Galliani 多视角一致性融合 (vMin=2, relTol=0.02, 深度平均) + 5mm 体素去重
            └──► 若有 LiDAR 则将重投影 LiDAR 深度并入种子点 → seed_cloud.ply → Checkpoint Stage 3

[Stage 4: 端侧 3DGS 辐射场训练（进度 45% → 85%）]
  PocketGS 圆盘初始化 + 方向球谐背景 + PPISP 逐帧曝光/白平衡补偿
    └──► Coarse-to-Fine 迭代（按质量档位 800 / 1800 / 2900 步）+ GOF 几何深度正则化
            └──► 定期推流实时训练预览帧至 ModelStudioView + 热控降频 + 每 250 步落盘 Checkpoint
                    └──► 导出主资产 scene.spz（SPZ 压缩，体积缩小 ~90%）+ scene.ply

[Stage 5: GOF 表面深度提取与可量测网格生成（进度 85% → 100%）]
  GaussianOpacityField.surfaceDepthViews (每训练视角渲染 T=0.5 透射率等值面深度，15 步二分)
    └──► 裁剪至 2.5×medianDepth → 两级稀疏 8³ 块 TSDF 融合 → Marching Cubes → 连通域剔除 (<200 三角)
            └──► 输出伴生网格 raw_mesh.obj / raw_mesh.ply + MeshBVH 索引
                    └──► 自动接入 GeodesyEngine（高程极值、7参数配准、等高线、GeoTIFF/DEM/DXF/LAS 导出）
```

---

## 5. 实时扫描子系统设计（CaptureEngine v2）

### 5.1 为什么放弃“单目实时 TSDF 三角网”，改用“Streaming MVS 多分辨率面元（Surfel）”

用户在 `v0.0.3` 实测中反馈了两个核心痛点：
1. 未点击开始录制前，后台就在跑找平与逼近网格（浪费性能且干扰构图）——该交互门控在 `v0.0.3` 已修正，**`v0.0.4` 必须继续严格保留**。
2. 录制过程中，逼近网格与真实桌面起伏不一致，且网格粒度粗糙。

在 `v0.0.4` 中，我们彻底移除 `ARCaptureCoordinator` 中对 `OrientedDepthEstimator`（Core ML 单目深度）与 `LiveTSDF` 的调用，改为借鉴 `Splatelier` 的 **`LiveMVSReconstructor` + `CaptureSurfelMap` + `CaptureSurfelRenderer`** 架构：

- **几何真实性保障**：面元（Surfel）的位置与法向全部来自**多帧视差立体匹配（Streaming MVS）**，且必须通过跨视角深度一致性检查（`vMin = 2`, `relTol = 0.02`）才允许显示。单帧噪点或错误视差不会上屏。
- **自适应贴合精度（7 层 LOD 面元）**：
  - `CaptureSurfelMap` 维护 7 个分辨率层级：`finestCellMeters = 0.005`（5 mm），第 $L$ 层边长为 $0.005 \times 2^L$（即 `5mm / 1cm / 2cm / 4cm / 8cm / 16cm / 32cm`）。
  - 插入点时根据相机到表面的实际像素物理足迹 `footprint = pixelSize / max(0.3, |dot(view, normal)|)` 自动落入对应层级。
  - 远看时用粗面元快速铺满覆盖状态；手机凑近桌面或物体时，自动在更细的 5mm–1cm 层级生成锐利面元，当子块达到 `hideWhenRefinedChildren = 4` 时自动隐藏父级粗面元，视觉上呈现“越近扫越细腻、紧贴实物表面”的效果。
- **动态前景雕刻（Carving）**：
  - 每次新关键帧产出一张通过一致性检验的深度图，立即调用 `surfelMap.carve(...)` 清除浮在实测表面前方的历史误检面元，彻底消除“空中漂浮脏片”。
- **可选的覆盖度着色模式**：
  - 每个面元记录 `viewCount`（被多少个独立关键帧观测到），透明度随 `viewCount` 从 `0.55`（1 帧）平滑提升到 `0.95`（≥4 帧），并支持用户一键切换「真实着色面元」与「扫描覆盖度热力图（缺拍提示）」。

### 5.2 ARKit 采集管线与关键帧准入策略

`ARCaptureCoordinator` 在 `v0.0.4` 中的职责收口为纯采集协调器，运行参数严格规范如下：

1. **ARSession 配置**：
   - `ARWorldTrackingConfiguration()`，启用 `planeDetection = [.horizontal, .vertical]`（仅用于初始化参考地面高度与测距吸附，不再画粗糙平面）。
   - 视频格式：优先选择原生 **4:3 高清晰度格式**（如 `1920×1440 @ 30fps` 或 `1440×1080 @ 30fps`），保证视场角最大化且与相机传感器一致。
   - **LiDAR 条件分支**：若 `ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)` 为 `true`，开启 `.smoothedSceneDepth` 并同步缓存 `depths/NNNN_lidar.f16` 与 `depths/NNNN_conf.u8`；无 LiDAR 机型自动跳过，不报警告、不降级体验。
   - **曝光与白平衡策略**：默认允许自动曝光适应复杂室内外光比（离线阶段由 PPISP 统一补偿每帧曝光与白平衡增益），同时保留 HUD 上的手动 AE/AWB 锁定按钮供专业用户使用。

2. **关键帧实时准入器（`CaptureRealtimeFrameSelector`）**：
   - 仅在 `isRecording == true` 时工作，未录制态仅做 60fps 相机透传渲染（零 GPU 计算、零内存增长）。
   - 触发新关键帧的条件（满足任一且通过防抖门控）：
     - 平移基线 `distance(currentPos, lastKeyPos) >= 0.06 m`（桌面近景自适应下探至 `0.03 m`，由当前 ARKit 特征点中位深度 `d_med` 决定：`minBaseline = clamp(0.04 * d_med, 0.03, 0.25)`）。
     - 视角旋转 `angle(currentRot, lastKeyRot) >= 6.0°`。
   - **实时物理运动模糊预检**：
     - 根据当前帧的瞬时角速度 $\omega$（`CMDeviceMotion` / 位姿差分）、线速度 $v$、曝光时长 $\Delta t$ 及焦距 $f_x$，实时估算最大像素拖影：
       $$\text{blurPx} = \left( f_x \cdot \|\omega\| + \frac{f_x \cdot \|v_{\perp}\|}{d_{\text{med}}} \right) \cdot \Delta t$$
     - 当 $\text{blurPx} > 4.5\text{ px}$ 时，实时跳过该帧并在 HUD 轻提示“移动稍快，放慢速度”，不浪费磁盘与 Live MVS 队列。

3. **零阻塞背压控制（Backpressure）**：
   - `LiveMVSReconstructor` 运行在独立串行队列 `qos: .userInitiated`，设 `maxBacklog = 2`。队列满时仅跳过实时 MVS 可视化，**绝不丢弃磁盘关键帧录制**，确保最终建模数据的完整性永远高于实时预览帧率。
   - `DiskWriterActor` 负责将 JPEG（质量 `0.90`，保留全分辨率或统一缩放到长边 `1440 px`）与 `KeyframeMeta` 流式写入 `.terrainproj/raw_capture/`，避免内存堆积。

---

## 6. 离线几何前处理子系统设计（GeometryCore：帧质检 + BA + MVS）

这是决定无 LiDAR 手机能否产出**不碎、不飘、不重影**真实三维空间的**最核心基石**。我们新建本地 Swift Package `Packages/GeometryCore`，将以下三阶段做成完全独立、可单元测试、可离线复现（支持导入录制包重跑）的纯几何计算模块。

### 6.1 Stage 1：基于物理运动模糊的离线帧清洗（`CaptureFrameQualityFilter`）

直接对标 `Splatelier/Sources/Capture/CaptureFrameQualityFilter.swift` 的工程经验：

1. **双轨模糊判定**：
   - 优先使用录制期记录的**物理运动模糊像素值**（`maxMotionBlurPixels = 3.0 px`），从根本上解决传统拉普拉斯方差把“清晰白墙/纯色桌面”误杀的问题。
   - 若缺失运动元数据，则回退至 `sharpness`（梯度能量）+ `blurScore`（边缘宽度法，`maxBlurScore = 0.65`, `blurScoreSharpCeiling = 0.60`）联合判定。
2. **曝光异常剔除**：
   - 剔除过暗（`meanLuma < 0.04`）、过曝（`meanLuma > 0.96`）或高光/暗部死白死黑比例超过 `35%` 的废帧。
3. **保底留存机制**：
   - 保证至少保留 `max(12, Int(totalFrames * 0.65))` 帧，按模糊度由低到高回补，避免极端低纹理场景把帧全部删光导致重建中断。

### 6.2 Stage 2：ORB + ARKit 联合光束法平差（`BundleAdjustmentEngine`）

直接解决 ARKit 原始位姿漂移与回环折弯问题（对标 `Splatelier/Sources/Capture/CaptureBA.swift` 与 `Trainer/Geometry/BundleAdjustment*.swift`）：

1. **特征提取与匹配（GPU Metal 加速）**：
   - 在降采样灰度图（长边 `~720 px`）上通过 `fast_corner.metal` + `brief_descriptor.metal` 提取每帧 800–1,200 个旋转不变 ORB 特征点。
   - 帧对匹配策略：
     - **时序邻接对**：每帧与前后 $k \in \{1, 2, 4\}$ 帧做 `brief_match.metal` + Lowe Ratio Test (`0.8`) + 本质矩阵/基础矩阵 Sampson 误差 RANSAC 剔除。
     - **空间共视回环对**：利用每帧可见 ARKit 特征点位图（`visiblePointBits`）与相机空间距离（`< 0.25 × orbitDiameter`）+ 视线夹角（`dot > 0.707`，即 `< 45°`），自动发现非相邻回环帧对（`minGap = 10`, 每帧最多 3 对），做 ORB 匹配并建立闭环观测。
2. **平方根光束法平差（Square-Root BA）**：
   - 优化变量：全部关键帧的 6DoF 位姿增量 $\Delta \xi_i \in \mathfrak{se}(3)$ 与三角化 3D 地标点 $\Delta X_j \in \mathbb{R}^3$。
   - 目标函数包含两项：
     $$E(\xi, X) = \sum_{(i,j)\in\mathcal{O}} \rho_{\text{Huber}}\!\left(\|\pi(K_i, T_i X_j) - u_{ij}\|^2\right) + \lambda_{\text{rel}} \sum_{i} \left\|\log\!\left((T_{i+1}^{\text{ARKit}} (T_i^{\text{ARKit}})^{-1})^{-1} T_{i+1} T_i^{-1}\right)\right\|^2$$
   - **关键设计**：第二项为**帧间相对位姿先验**（而非绝对位姿先验），既锁住了 ARKit IMU 提供的**真实米制尺度**（避免纯视觉单目尺度漂移），又允许平差自由修正 ARKit 自身回环产生的全局折弯！
   - 求解器：GPU 执行逐点 QR 消元（`ba_point_qr.metal` + `ba_point_reduce.metal`）将海量的 3D 点消去，得到仅含相机位姿的舒尔补正规方程（维度 $6N \times 6N$），在 CPU 上用 Apple Accelerate 新版 LAPACK（`-DACCELERATE_NEW_LAPACK`，规避旧版 `sposv_` 堆越界风险）做 Shifted CholeskyQR / LM 迭代（最多 15 轮，阻尼 $\mu$ 失败自动增大重试）。
   - 迭代几何精修（IGR）：外层跑 2 轮「BA → 重三角化（`dlt_triangulate.metal`）→ 剔除重投影误差 > 2.5 px 的外点 → 再 BA」。

### 6.3 Stage 3：多视角代价体立体匹配（`CostVolumeMVSEngine`）

在平差后的精准位姿基础上，彻底取代单目深度网络，为 3DGS 生成高精度、几何一致的稠密种子点云（对标 `Splatelier/Sources/Trainer/Geometry/CostVolumeMVS.swift`）：

1. **参考帧选择（`ReferenceSelection`）**：
   - 对每个目标帧 $i$，结合共视点数量与三角化基线夹角（优选夹角 $5^\circ \text{–} 35^\circ$），挑出最优的 `M = 5` 个参考帧。
2. **自适应深度范围**：
   - 用目标帧可见的 BA 稀疏 3D 点计算深度分位数（`5%` 与 `95%`），外扩为 `[0.5 × q05, 1.5 × q95]`，沿逆深度（视差）均匀切分为 `K = 64` 层深度假设平面（近密远疏，保证近景桌面毫米级分辨率）。
3. **Improved Census 变换 + Plane-Sweep 代价体融合**：
   - 在 MVS 工作分辨率（长边 `~512 px`）上计算 `improved_census_transform.metal`（对光照、曝光变化高度鲁棒）。
   - 逐层执行 `plane_sweep_cost.metal`，将 `M = 5` 个参考帧的汉明距离代价按 Mobile3DRecon 公式加权融合为单一 `[H, W, 64]` 代价体。
4. **8 路径 SIMD-Group SGM 聚合**：
   - 调用 `sgm_aggregate_simd.metal` 沿 8 个方向执行半全局匹配平滑（利用 Apple GPU 32-wide SIMD group 并行加速），再经 `depth_filter.metal` 做亚像素抛物线拟合与置信度门控（次优/最优代价比 `confidenceThreshold = 0.15`，排除半径 `secondMinExcludeRadius = 2`）。
5. **Galliani / Fusibile 多视角一致性融合（消除重复纹理飞点）**：
   - 调用 `mvs_fusion_consistency.metal` 将目标帧每个有效深度像素重投影至最多 8 个邻近参考帧的深度图：
     - 要求至少 `vMin = 2` 个邻近视角满足相对深度误差 $|z - D_j| / z \le 0.02$ 且重投影像素误差 $\le 1.5\text{ px}$。
     - 通过后对各一致视角的深度取平均（COLMAP 同款策略），反投影至世界坐标，再经 `5 mm` 体素去重得到最终稠密种子点云 `P_seed`。
   - **LiDAR 融合快通道**：若该帧具备高置信度 LiDAR 深度（`confidence == 2`），将其按精修位姿重投影并与 MVS 种子点合并（优先补足纯白无纹理墙面）。

---

## 7. 端侧 3DGS 训练与几何监督子系统设计（GaussianEngine）

新建本地 Swift Package `Packages/GaussianEngine`，封装端侧 3DGS 训练全流程，并预留引擎抽象接口以隔离底层实现细节。

### 7.1 训练引擎抽象契约（`GaussianTrainerEngine`）

```swift
public struct GaussianTrainingConfiguration: Codable, Sendable, Equatable {
    public var targetIterations: Int            // preview: 800, standard: 1800, high: 2900
    public var maxGaussians: Int                // 4GB机型: 120_000, 6GB+: 250_000, 8GB+: 400_000
    public var trainingLongSidePx: Int          // 720 ~ 1080
    public var shDegree: Int                    // 默认 2（导出时填充至 deg-3 兼容布局）
    public var enablePPISPExposureComp: Bool    // 默认 true（逐帧曝光/白平衡补偿）
    public var enableGOFGeometryReg: Bool       // 默认 true（几何深度监督，确保后续网格质量）
    public var checkpointIntervalSteps: Int     // 默认 250 步
    public var previewIntervalSteps: Int        // 默认 100 步推送训练预览图
}

public protocol GaussianTrainerEngine: Actor {
    func prepare(datasetURL: URL, seedCloudURL: URL, config: GaussianTrainingConfiguration) async throws
    func resumeIfAvailable(checkpointURL: URL) async throws -> Int
    func stepBatch(count: Int) async throws -> GaussianStepMetrics
    func renderPreviewRGBA(cameraIndex: Int) async throws -> (data: Data, width: Int, height: Int)
    func saveCheckpoint(to url: URL) async throws
    func exportPLY(to url: URL) async throws
    func exportSPZ(to url: URL) async throws
    func renderSurfaceDepthViews() async throws -> [SurfaceDepthView]
}
```

### 7.2 核心训练机制（确保无 LiDAR 场景真实、锐利且几何准确）

1. **PocketGS 圆盘初始化（`fromPointCloudDisc`）**：
   - 利用 MVS 稠密点云与局部 3-NN 平均距离初始化扁平圆盘状高斯（法向对齐局部表面），相比传统各向同性球形初始化，首轮收敛速度提升 2 倍以上，且大幅减少早期“棉絮状”浮空伪影。
2. **视角稀疏化与采样均衡**：
   - 参照 `CaptureTraining.recommendedTrainingViewCap`：训练视角上限设为 `max(120, frameCount * 2 / 5)`，超出时按视角覆盖均匀性做最远点采样（FPS），避免用户在某处停留过久导致局部过拟合。
3. **Coarse-to-Fine 渐进分辨率调度**：
   - 前 30% 迭代使用 `1/2` 分辨率快速锁定宏观几何与色彩，后 70% 切入全训练分辨率精雕纹理细节，在同等耗时下显著提升 PSNR/SSIM。
4. **PPISP 逐帧曝光与白平衡补偿（`PhotometricGains`）**：
   - 手机自由绕拍时自动曝光（AE）与自动白平衡（AWB）不可避免地会产生帧间亮度/色温跳变；传统 3DGS 会被迫生成半透明“雾状浮空高斯”去拟合亮度差。
   - 引入轻量级逐帧仿射光度增益（`PhotometricGains.swift`）与背景球谐壳（`BackgroundSH.swift`），彻底吸收环境光变化与远景天空/窗外背景，把主场景高斯留给真实物体表面。
5. **MCMC + ImprovedGS+ 混合致密化与严格显存上限**：
   - 用 MCMC 采样重定位替代传统无上限分裂，严格遵守 `maxGaussians` 硬上限（按设备物理内存自动分档：4GB 机型 12 万、6GB 机型 25 万、8GB+ 机型 40 万），从根源杜绝 iOS Jetsam OOM 闪退。
6. **GOF 几何深度正则化（`GeometryRegularization`）**：
   - 训练后半段开启可微表面深度监督（`GaussianSurfaceDepth`，`gof_depth.metal` + `gof_depth_bwd.metal`），约束高斯的透射率 `T = 0.5` 等值面贴合平滑的真实表面法向（`geo_normals_fwd/bwd.metal`），同时利用 MVS 表面掩码抑制无观测区域的浮空噪声。
   - **这一步是连接“照片级 3DGS”与“测绘级 Mesh”的桥梁**：未加几何正则的 3DGS 虽然渲染好看但提取网格全是毛刺；加上 GOF 监督后，同一套高斯模型既能当真实空间渲染，又能直接导出干净的实体网格！

### 7.3 质量档位与端侧耗时预算（基于 iPhone 14/15 A15–A16 实测推算）

| 质量档位 (`ReconstructionQuality`) | 迭代步数 | 高斯上限（6GB 机型） | 预计端侧总耗时（含 BA+MVS+3DGS+Mesh） | 适用场景 |
|---|---|---|---|---|
| `.preview`（快速预览） | `800` 步 | `120,000` | **约 45 – 75 秒** | 现场快速确认扫描是否完整、有无漏拍 |
| `.standard`（标准推荐） | `1,800` 步 | `250,000` | **约 1.5 – 2.5 分钟** | 日常桌面、房间、小型边坡/构筑物重建 |
| `.high`（高精细节） | `2,900` 步 | `350,000` | **约 3.0 – 4.5 分钟** | 精细文物、复杂地形、需要高清特写与精密量测 |

---

## 8. 从 3DGS 提取可量测网格与地形/GIS 衔接（Meshing & Geodesy）

见山区别于纯消费级 3DGS 浏览器的核心竞争力在于：**不仅能看照片级真实空间，还能对同一场景做 3D 距离测量、高程设色、等高线叠加、AprilTag / 标尺 / RTK 7 参数大地配准，以及 GeoTIFF / DEM / DXF / LAS / OBJ / USDZ 专业导出**。

3DGS 本身是半透明椭球体集合，不能直接拿来做严格的水密剖面、等高线或 DXF/GeoTIFF 导出。因此 `v0.0.4` 在 3DGS 训练收敛后的 Stage 5 引入 **GOF 深度渲染 → 两级稀疏 TSDF 融合 → Marching Cubes → 连通域清洗** 流水线，自动生成与 3DGS 严格同坐标系的伴生实体网格。

### 8.1 GOF 透射率等值面深度渲染（`GaussianOpacityField`）

对标 `Splatelier/Sources/Trainer/Geometry/GaussianSurfaceDepth.swift` 与 `GaussianOpacityField.swift`：

1. **物理定义**：对每个精修训练相机视角的像素射线 $r(t) = o + t d$，在无序透射率场（Order-Free Ray Transmittance, `stochasticSolid` 剖面）上寻找透射率首次降至 $T(t^*) = 0.5$ 的深度 $t^*$。
2. **GPU 快速求根**：
   - 先通过 `gof_prepare.metal` 将所有可见高斯的均值、四元数与尺度变换到射线局部框架 $M = S^{-1} R^T$，$o_g = M(\text{campos} - \mu)$。
   - 对每个像素通过 `gof_depth.metal`（或稀疏采样时的 SIMD 协作核 `gof_depth_coop.metal`）执行 **15 步二分搜索**（每轮将区间 8 等分，仅需 5 趟），精确锁定表面深度 $t^*$；射线总不透明度不足 0.5 的像素标记为 `<= 0`（背景/天空直接剔除）。
3. **深度裁切与范围防膨胀**：
   - 统计所有视角有效深度的全局中位数 `medianDepth`。
   - 将网格分配上限设为 `allocationMaxDepth = 2.5 * medianDepth`（背景球谐壳和极远处的建筑不参与体素网格包络计算，避免撑大包络盒导致前景体素变粗）。

### 8.2 两级稀疏 8³ 块 TSDF 融合与 Marching Cubes（`SpatialFusionCore v2`）

见山现有的 `Packages/SpatialFusionCore` 保留作为**高精度几何网格融合与空间查询底座**，但彻底升级其内部数据结构与使用场景（不再接单目深度，只接 GOF 一致深度或 MVS/LiDAR 深度）：

1. **两级无哈希常量寻址结构（对标 `Splatelier/Sources/Trainer/Geometry/TSDFFusion.swift`）**：
   - 粗网格（Block Grid）：`blockDims = (bx, by, bz)`，`blockIndex: [Int32]` 存池索引（`-1` 未分配），每块固定 $8^3 = 512$ 个体素。
   - 体素池（Pool）：仅在有效深度像素 $\pm \text{truncation}$（`truncationVoxels = 4`）范围内分配块；默认 `voxelSize = 0.005 m`（5 mm），若超预算（`maxVoxels = 16_000_000` 适配 6GB iPhone，约 192 MB；4GB 机型设为 `8_000_000`），自动按比例放大 `voxelSize` 并重分配，绝不静默截断丢块！
   - **彻底根除 `v0.0.3` 审查问题 A5 / B2 / B4**：
     - 离线阶段一次性分配显存常驻缓冲区并按 `voxelsPerDispatch = 2_000_000` 分批执行 `tsdf_integrate.metal`（1 线程 = 1 体素扫描全部视角），彻底消除每帧 144 MB × 2 次 CPU/GPU 往返拷贝！
2. **Marching Cubes 提取与碎片清洗**：
   - 使用经典 256 查表 Marching Cubes 提取零等值面，要求立方体 8 个角点全部满足观测权重 `weight >= minWeight`（默认 `3.0`），彻底杜绝 `v0.0.3` 审查问题 B3（跨块顶点缺失静默丢面产生裂口）。
   - 提取后执行连通域分析（Union-Find / BFS），剔除三角形数 `< minComponentTriangles`（默认 `200`）的孤立浮空碎片。
   - **顶点着色与可选纹理**：直接采样融合后的体素线性平均色作为顶点色（满足高程设色、测绘预览与快速 OBJ/PLY 导出）；高精导出模式下按需复用 `MeshPostProcessor`（保锐边 Taubin 平滑 + 拓扑安全 QEM 简化）控制目标面数。

### 8.3 与见山既有测绘/地形模块的无缝衔接

| 现有见山模块 | 文件路径 | `v0.0.4` 衔接方式（100% 复用已有投资） |
|---|---|---|
| **坐标投影与大地水准面** | `Packages/GeodesyEngine/Sources/GeodesyEngine/CoordinateProjector.swift` | 完全保留。对 GOF-TSDF 提取的 `TerrainMesh` 与 3DGS 场景共享同一套 `Transform7P`（旋转 $R$、平移 $t$、尺度 $s$）。 |
| **Umeyama 7 参数配准** | `Packages/GeodesyEngine/Sources/GeodesyEngine/UmeyamaSolver.swift` | 完全保留。用户在 3D 视口打 GCP 点（射线求交优先打在伴生网格 `MeshBVH` 上，毫米级精准吸附）或自动识别 AprilTag 标靶，求解 7 参数后同时作用于网格与 3DGS 渲染矩阵。 |
| **AprilTag 标靶识别** | `Packages/GeodesyEngine/Sources/GeodesyEngine/AprilTagDetector.swift` | 完全保留。在扫描期与离线精修帧上自动检测标靶像素角点，结合 BA 精修位姿反算高精度 3D 标靶中心。 |
| **RTK / NMEA0183** | `Packages/RTKBridge/Sources/RTKBridge/` | 完全保留。继续支持 BLE / TCP 外部 RTK 接收机与手动录入控制点。 |
| **多格式 GIS / 3D 导出** | `Packages/ProjectStorage/Sources/ProjectStorage/TerrainExporters.swift` | 保留全部既有导出（GeoTIFF DEM、ASCII Grid、DXF 等高线、LAS 点云、OBJ/PLY/USDZ 网格），并新增 **`.spz`（压缩高斯）**、**`.ply`（标准 3DGS PLY）**、**`.splat`** 导出选项。 |

### 8.4 3DGS 坐标系与 7 参数配准（`Transform7P`）的数学一致性

由于 3DGS 模型与 GOF-TSDF 网格源自**完全相同的 BA 精修世界坐标系**，当用户完成控制点/标尺/RTK 7 参数配准得到相似变换：
$$X_{\text{geo}} = s \cdot R \cdot X_{\text{local}} + t$$

- **网格资产**：直接对顶点应用 $(s, R, t)$ 变换并生成 `calibrated_mesh.obj` / `calibrated_mesh.ply`；
- **3DGS 资产**：无需重新训练！渲染期仅需在 `SplatRenderer` 的 Model Matrix 中左乘相似变换矩阵，即可让真实空间与高程网格、GCP 标靶针、测距线段在像素级完全重合；导出配准版 `.ply`/`.spz` 时按相似变换同步更新均值 $\mu' = s R \mu + t$、尺度 $\sigma' = s \sigma$、旋转四元数 $q' = q_R \otimes q$ 及球谐系数旋转即可。

---

## 9. 双模态 3D 视口与交互架构（RenderingEngine v2）

### 9.1 现有 `RenderingEngine` 的瓶颈分析

当前 `Packages/RenderingEngine/Sources/RenderingEngine/TerrainSceneController.swift` 完全构建在 RealityKit `ARView` 之上，仅支持加载 `ModelEntity`（`.usdz` / `MeshResource`），无法原生渲染 3D Gaussian Splatting，且在 `ModelStudioView` 中切换“真实空间”与“高程设色”时只是替换同一个低质量网格的材质。

### 9.2 `v0.0.4` 统一双模态视口架构

在 `RenderingEngine` 中构建**双引擎同相机同步视口**，用户在 `ModelStudioView` 底部切换分段开关时，相机姿态（`OrbitCameraController` 状态）零跳变无缝衔接：

```text
                       ModelStudioView (SwiftUI)
                                  │
                     ┌────────────┴────────────┐
                     │  OrbitCameraController  │  (@MainActor, CADisplayLink 惯性阻尼)
                     │  (单一真相相机状态源)     │
                     └────────────┬────────────┘
                                  │ 同步 ViewMatrix / ProjectionMatrix
          ┌───────────────────────┴───────────────────────┐
          ▼                                               ▼
┌─────────────────────────────────┐     ┌─────────────────────────────────┐
│ 模式 A：真实空间（默认主视图）    │     │ 模式 B：高程设色 / 测绘分析视图   │
│ GaussianViewportController      │     │ TerrainSceneController (保留)    │
│ • 底层: MetalSplatter (MTKView) │     │ • 底层: RealityKit / Metal      │
│ • 数据: scene.spz / scene.ply   │     │ • 数据: raw/calibrated_mesh.obj │
│ • 叠加层: 同一深度缓冲绘制       │     │ • 材质: ElevationTerrain.metal  │
│   - 3D 测距线 & 端点针           │     │   (等高线 + 色带 + 坡度着色)     │
│   - GCP 标靶标注                 │     │ • 工具: 高程探针 / 剖面 / 打点   │
│   - 可选半透明线框网格叠层       │     │ • 射线求交: MeshBVH 精确拾取     │
│   - 训练中实时渐进预览图         │     │                                 │
└─────────────────────────────────┘     └─────────────────────────────────┘
```

### 9.3 关键渲染细节与交互增强

1. **统一 `OrbitCameraController`（修复旧审查项 B9）**：
   - 严格标注 `@MainActor`，统一驱动 `MetalSplatter` 的 `MTKView` 与 `TerrainSceneController` 的 `ARView`。
   - 补齐 `CADisplayLink` 惯性衰减阻尼（旋转角速度与缩放阻尼平滑衰减），并修复 `zoom()` 中 `aspect` 保护为 `max(aspect, 0.2)` 与 `rayForNormalizedScreen` 完全一致。
2. **真实空间中的精准射线拾取（测距与 GCP 打点）**：
   - 在“真实空间（3DGS）”模式下，用户点击屏幕做**距离测量**或**表面打点（GCP）**时，不靠粗糙的高斯中心近似，而是将屏幕射线直接投射到同坐标系的伴生网格 **`MeshBVH`** 上求精确三角面交点（无伴生网格时回退到 3DGS 深度缓冲区回读），确保在照片级画面里也能像 Apple 测距仪一样毫米级精准落点！
3. **训练过程的“活体可视化”体验**：
   - 解决此前用户吐槽“建模过程只能看到一堆栅格散点，看不出样子”的痛点：
     - Stage 2–3（BA + MVS）：在视口中展示逐渐丰富的**稠密真彩色 MVS 点云 + 精修相机轨迹视锥**。
     - Stage 4（3DGS 训练）：每 100 步渲染一张当前视角的高斯渐进成片预览（或直接热更新轻量化预览高斯），让用户肉眼可见画面从模糊色块一路锐化成照片级真实空间！
     - Stage 5（网格提取）：完成后自动平滑切入可自由 360° 旋转的 `MetalSplatter` 真实空间。
4. **基础清理与方向矫正工具（借鉴 Splatelier `SplatViewerKit`）**：
   - **一键立正（Orient）**：利用录制期重力向量 `gravityVector` 自动重力拉平，并提供 90° 微调按钮。
   - **浮空噪点清理（Floater Culling）与包围盒裁剪（Box Crop）**：支持在 3D 视口中框选裁掉远处无关杂物，清理后可保存并同步作用于导出资产。

---

## 10. 工程包拓扑、持久化格式与 Schema v3 迁移

### 10.1 本地 Swift Packages 重组方案

对比 `v0.0.3` 的 9 个本地包，`v0.0.4` 做**减法与清晰分层**（淘汰废弃的 `DepthKit`，新增职责纯粹的 `GeometryCore` 与 `GaussianEngine`，引入成熟第三方渲染包 `MetalSplatter`）：

| 包名 | 状态 | 核心职责 | 依赖关系 |
|---|---|---|---|
| `JianshanDomain` | **保留并升级** | 领域模型（`TerrainProject` Schema v3、`SplatAssetMeta`、`ReconstructionCheckpoint`、`KeyframeMeta`）、协议与日志 | 无外部依赖 |
| `GeometryCore` | **新增** | 帧质检（物理运动模糊）、GPU ORB 提取匹配、Square-Root BA（QR 消元 + Accelerate NEW_LAPACK）、`StreamingMVS`、`CostVolumeMVS`（Plane-Sweep + SIMD SGM + Galliani 一致性）、`PoseGraph` | `JianshanDomain`, `mlx-swift` |
| `GaussianEngine` | **新增** | `GaussianTrainerEngine` 协议、PocketGS 圆盘初始化、3DGS 训练循环（MCMC + ImprovedGS+ + PPISP + 方向 SH 背景）、`GaussianSurfaceDepth`（GOF 几何监督与深度渲染）、SPZ/PLY 导出 | `JianshanDomain`, `GeometryCore`, `mlx-swift`, `spz-swift` |
| `SpatialFusionCore` | **保留并精简** | 两级稀疏 8³ 块 TSDF 融合（接 GOF/MVS 深度）、Marching Cubes、连通域去碎片、`MeshBVH`；**删除**旧版单目深度实时融合与有缺陷的 `SurfaceNets` 跨块逻辑 | `JianshanDomain`, `mlx-swift`（仅 TSDF 核）或纯 Metal |
| `CaptureEngine` | **重构 (v2)** | `ARCaptureCoordinator`、`CaptureRealtimeFrameSelector`、`LiveMVSReconstructor`、`CaptureSurfelMap`、`CaptureSurfelRenderer`、`DiskWriterActor`、LiDAR 可选采集；**移除**一切 Core ML 单目深度调用 | `JianshanDomain`, `GeometryCore`, `GeodesyEngine` |
| `ReconstructionEngine` | **重构 (v2)** | `SpatialReconstructionPipeline`（主协调 Actor，串联 Stage 1→5）、`ThermalPacingScheduler`（热控 + 真正可恢复 Checkpoint + 前后台生命周期）、`MeshPostProcessor`、保留 `CloudCOLMAPReconstructor` 扩展接口；**删除**旧版 `ObjectCaptureReconstructor` 单目管线、`CoreMLDepthEstimator`、`SpatialTSDFVolume`、`MultiViewTextureBaker`、`DecoupledTextureBaker` | `JianshanDomain`, `GeometryCore`, `GaussianEngine`, `SpatialFusionCore`, `ProjectStorage` |
| `RenderingEngine` | **重构 (v2)** | 双模态视口：`GaussianViewportController`（基于 `MetalSplatter`）+ `TerrainSceneController`（高程设色/等高线）+ 统一 `@MainActor OrbitCameraController` + 测距/GCP 叠加层 | `JianshanDomain`, `SpatialFusionCore`, `ProjectStorage`, `MetalSplatter`, `SplatIO` |
| `GeodesyEngine` | **完全保留** | `AprilTagDetector`、`CoordinateProjector`、`UmeyamaSolver` | `JianshanDomain` |
| `RTKBridge` | **完全保留** | `GNSSSources`（Manual/Mock/BLE/TCP）、`NMEA0183Parser` | `JianshanDomain` |
| `ProjectStorage` | **保留并扩展** | `.terrainproj` Bundle Schema v3 读写、`transforms.json` 生成、`TerrainMeshIO`、`TerrainExporters`（新增 SPZ/3DGS-PLY 导出） | `JianshanDomain`, `SplatIO` |
| `DepthKit` | **废弃移除** | 原单目相对深度 `OrientedDepthEstimator`、`MetricScaleLockSolver`、`OnlineScaleTracker`、`MultiViewPhotometricRefiner` 整包下线 | — |

> **关键亮点**：移除 `DepthKit` 及旧 `ReconstructionEngine` 冗余文件后，净删减约 4,800 行高债务实验代码，替换为结构清晰、有完整数学文献和工程验证支撑的模块化新管线。

### 10.2 `.terrainproj` Bundle Schema v3 目录结构

采用行业通用的 **Nerfstudio / COLMAP 友好目录布局**，既满足端侧原生重建，又允许用户把整个 `.terrainproj` 包导出到 Mac/PC 上用外部工具（如 Splatelier CLI、msplat、Nerfstudio、COLMAP）二次精修：

```text
<ProjectName>_<UUID8>.terrainproj/
├── project.json                  # TerrainProject (schemaVersion = 3)
├── thumbnail.jpg                 # 封面缩略图
├── calibration.json              # CalibrationRecord (GCP + Transform7P + CRS)
├── raw_capture/                  # 采集原始数据包（可清理以释放空间，默认保留）
│   ├── transforms.json           # 行业标准相机内参 + ARKit 4x4 camera-to-world 位姿
│   ├── capture_manifest.jsonl    # 逐帧元数据（曝光、角速度、线速度、物理模糊像素、重力向量）
│   ├── arkit_sparse.bin          # ARKit 原始稀疏特征点与帧共视索引
│   ├── images/
│   │   ├── frame_00000.jpg       # 清晰关键帧（原生 4:3，JPEG 0.90）
│   │   └── ...
│   └── lidar/                    # 可选（仅 LiDAR 机型存在）
│       ├── frame_00000_depth.f16
│       └── frame_00000_conf.u8
├── reconstruction/               # 离线重建中间产物与断点检查点（支持 R6 断点续算）
│   ├── checkpoint.json           # 全局状态机（completedStage, trainingStep, configHash, timestamp）
│   ├── stage1_filtered.json      # 清洗后保留帧列表
│   ├── stage2_refined_poses.json # BA 精修后位姿与 3D 稀疏地标点
│   ├── stage3_seed_cloud.ply     # MVS（+LiDAR）稠密种子点云
│   └── stage4_trainer.ckpt       # 3DGS 训练器完整断点状态（参数 + Adam 动量 + 步数）
└── outputs/                      # 最终用户资产
    ├── scene.spz                 # 主资产：SPZ 压缩 3DGS（体积约为 PLY 的 10%，默认加载）
    ├── scene.ply                 # 可选导出：标准 3DGS PLY（SH deg-3 兼容格式）
    ├── raw_mesh.obj              # 伴生资产：GOF-TSDF 提取的可量测网格（本地坐标）
    ├── raw_mesh.ply              # 伴生资产：顶点色 PLY
    └── calibrated_mesh.obj       # 经 7 参数大地配准后的测绘网格（配准后生成）
```

### 10.3 `TerrainProject` 领域模型增量字段（向后兼容旧项目）

在 `Packages/JianshanDomain/Sources/JianshanDomain/Models/TerrainProject.swift` 中以可选字段扩展（`schemaVersion: 3`），确保 `v0.0.2` / `v0.0.3` 的历史项目仍能正常打开并查看其旧网格：

```swift
public enum SpatialAssetKind: String, Codable, Sendable, Equatable {
    case legacyMeshOnly      // v0.0.2 / v0.0.3 历史项目
    case gaussianSplatOnly   // 仅完成 3DGS 训练（或用户关闭了网格提取）
    case dualSplatAndMesh    // v0.0.4 默认：同时拥有 3DGS 真实空间 + GOF 可量测网格
}

// TerrainProject 新增可选字段：
public var assetKind: SpatialAssetKind?
public var splatModelRelativePath: String?         // e.g. "outputs/scene.spz"
public var splatCount: Int?                        // 高斯数量，用于 UI 展示与内存预估
public var trainingIterationsCompleted: Int?       // 已完成训练步数（支持“继续精炼训练”）
public var hasResumableCheckpoint: Bool?           // 列表页显示“可继续建模”徽标
```

---

## 11. 内存预算、热控节流与前后台断点续算（R6 闭环）

前代 `v0.0.3` 审查报告指出最严重的工程缺陷之一是 **A1（检查点只写不读）与 A2（无前后台切换监听）**。`v0.0.4` 端侧 3DGS 训练耗时 1.5–4 分钟，必须把生命周期安全与资源治理作为一等公民设计进管线。

### 11.1 按设备物理内存自动分档预算（杜绝 Jetsam OOM）

在 `ProcessInfo.processInfo.physicalMemory` 启动探测的基础上，为不同档位 iPhone 制定硬性内存天花板（遵循 iOS Jetsam 约 50%–60% 物理内存的红线）：

| 设备物理内存档位 | 代表机型 | Jetsam 红线 | 见山峰值预算 | 训练分辨率上限 | `maxGaussians` | TSDF `maxVoxels` |
|---|---|---|---|---|---|---|
| **4 GB 档** | iPhone 12 / 13 / 14 (部分) | ~2.2 GB | **≤ 1.3 GB** | 长边 `720 px` | `120,000` | `8,000,000` |
| **6 GB 档** | iPhone 14 / 15 标准版 | ~3.6 GB | **≤ 2.2 GB** | 长边 `960 px` | `250,000` | `16,000,000` |
| **8 GB+ 档** | iPhone 15 Pro / 16 全系 | ~5.0 GB | **≤ 3.2 GB** | 长边 `1080 px` | `400,000` | `32,000,000` |

**内存控制铁律**：
- 离线阶段严格**分阶段释放**：Stage 2（BA）结束立刻释放所有灰度图与 ORB 描述子；Stage 3（MVS）结束立刻释放 Census 代价体缓冲；Stage 4（3DGS）训练图像以 `uint8` 驻留并在按需采样时转 `float32`，避免全图 `float32` 常驻内存爆炸；Stage 5（TSDF）开始前先将训练器 Adam 动量缓冲卸载，仅保留渲染所需的精简高斯参数。
- 每完成一个 stage 调用 `MLX.GPU.clearCache()` 主动归还 Metal 临时池内存。

### 11.2 热态分级降频与散热暂停（`ThermalPacingScheduler v2`）

监听 `ProcessInfo.thermalStateDidChangeNotification`，在每个训练批次（每 10 步）与每个 MVS 关键帧间执行自适应节流：

- `.nominal`：全速运行，批间无延迟。
- `.fair`：正常推进，降低预览图推送频率（200 步一次）。
- `.serious`：启动热控限速——每完成 10 步训练主动 `Task.sleep(for: .milliseconds(120))` 让 SoC 散热；若正在运行 Live MVS 则自动降频至每隔 2 个关键帧算一次。
- `.critical`：**立即优雅挂起**：等待当前正在执行的 Metal Command Buffer 完成 → 自动落盘当前 Stage Checkpoint → 推送 `.pausedForThermal` 状态通知 UI 显示“设备温度偏高，已安全保存进度（第 X 步），冷却后点击继续”→ 释放 GPU 缓冲。

### 11.3 前后台切换监听与真正可恢复的 Checkpoint（彻底闭环 A1 / A2）

1. **前后台生命周期守卫（`ReconstructionLifecycleGuard`）**：
   - 在 `SpatialReconstructionPipeline` 启动时向 `NotificationCenter.default` 注册：
     - `UIApplication.willResignActiveNotification` / `UIApplication.didEnterBackgroundNotification`
     - `UIApplication.didBecomeActiveNotification`
   - 当用户切走微信、接电话或锁屏时：
     - 通过 `UIApplication.shared.beginBackgroundTask` 申请约 25 秒的短暂善后窗口。
     - 设置原子中断标志 `shouldSuspendForBackground = true`；训练循环在当前单个 `step()` 完成后（< 50 ms）立刻停下，**绝不在后台继续提交 Metal Command Buffer**（避免 iOS 直接 `0xdead10cc` / GPU 后台违规杀进程！）。
     - 在善后窗口内把当前阶段产物或 `stage4_trainer.ckpt` 原子落盘（先写 `.tmp` 再 `replaceItemAt`），更新 `checkpoint.json`，释放 GPU 内存，并调用 `endBackgroundTask`。
2. **启动自动检测与断点续算**：
   - 当用户切回 App（`didBecomeActive`）或重启 App 进入 `ModelStudioView` 时，读取 `reconstruction/checkpoint.json`：
     - 校验 `configHash` 与 `completedStage`；
     - 若 Stage 1–3 已完成，直接跳过已落盘的 `stage2_refined_poses.json` 与 `stage3_seed_cloud.ply`；
     - 若处于 Stage 4（例如已训完 1,250 / 1,800 步），直接调用 `trainer.resumeIfAvailable(checkpointURL)` 恢复参数与 Adam 优化器状态，从第 1,251 步无缝续算！
   - 同时保留“**继续精炼训练（Train More）**”能力：用户先跑 `.preview`（800 步）看效果满意后，可直接基于已保存的断点再追加训练到 1,800 或 2,900 步，无需从头再来。

---

## 12. 构建系统、依赖治理与 GitHub Actions CI/CD 改造

### 12.1 外部依赖白名单与许可证合规审查

遵循用户“**用成熟、经得起检验的开源库，不乱引杂牌依赖**”的原则，`v0.0.4` 引入的外部 Swift Package 严格控制在 **3 个**，全部为 Apache-2.0 或 MIT 商用友好协议，且全部锁死精确版本号/Commit：

| 依赖名称 | 来源仓库 | 协议 | 职责 | 接入方式 |
|---|---|---|---|---|
| `mlx-swift` | [`ml-explore/mlx-swift`](https://github.com/ml-explore/mlx-swift) | MIT | Apple 官方维护的 Apple Silicon / Metal 张量与图执行引擎，支撑 `GeometryCore` 与 `GaussianEngine` 的 GPU 算子与自动微分 | SPM 版本锁定（`from: "0.33.0"`） |
| `spz-swift` | [`scier/spz-swift`](https://github.com/scier/spz-swift) | MIT | Niantic SPZ 压缩 3DGS 格式纯 Swift 编解码器（将 PLY 体积压缩约 90%） | SPM 版本锁定（`from: "2.1.0"`） |
| `MetalSplatter` | [`scier/MetalSplatter`](https://github.com/scier/MetalSplatter)（含 sRGB 混合对齐补丁） | MIT | 726★ Apple 平台事实标准 Metal 3DGS 渲染器（含 `PLYIO` 与 `SplatIO`） | 置于 `Vendor/MetalSplatter` 本地 SPM 包（锁死修订，便于携带 sRGB 补丁与自定义深度输出） |

**明确不引入的依赖**：
- 不引入 `StepMesh` / Rust 工具链（见山不需要 STEP CAD 导入，避免在 CI 中维护 Rust 交叉编译链）。
- 不引入 `FlexGlue` / `DINOv3`（约 230 MB 模型权重 + DINOv3 加密分发协议限制，对日常桌面/房间扫描收益不足以抵消维护成本，后续如做超大室外闭环再另案评估）。
- 不引入 `DepthAnythingV2SmallF16.mlmodelc`（彻底删除 `scripts/fetch_depth_model.sh` 与 Core ML 模型绑定，**直接减少 ~50 MB 安装包体积**）。

### 12.2 `project.yml`（XcodeGen）关键变更设计

```yaml
name: Jianshan
options:
  bundleIdPrefix: com.jianshan
  deploymentTarget:
    iOS: "18.0"          # 从 17.0 升级至 18.0，原生匹配 mlx-swift / MetalSplatter / Swift 6
  xcodeVersion: "16.2"
  createIntermediateGroups: true
  defaultConfig: Debug

settings:
  base:
    SWIFT_VERSION: "6.0"
    IPHONEOS_DEPLOYMENT_TARGET: "18.0"
    TARGETED_DEVICE_FAMILY: "1"
    ENABLE_USER_SCRIPT_SANDBOXING: "YES"
    SWIFT_STRICT_CONCURRENCY: "complete"   # 从 targeted 升级为 complete，根除数据竞争隐患
    OTHER_CFLAGS: "$(inherited) -DACCELERATE_NEW_LAPACK"

packages:
  # 外部成熟依赖（版本锁定）
  mlx-swift:
    url: https://github.com/ml-explore/mlx-swift
    from: "0.33.0"
  spz-swift:
    url: https://github.com/scier/spz-swift.git
    from: "2.1.0"
  MetalSplatter:
    path: Vendor/MetalSplatter

  # 本地业务与引擎包
  JianshanDomain:
    path: Packages/JianshanDomain
  GeometryCore:
    path: Packages/GeometryCore
  GaussianEngine:
    path: Packages/GaussianEngine
  SpatialFusionCore:
    path: Packages/SpatialFusionCore
  CaptureEngine:
    path: Packages/CaptureEngine
  ReconstructionEngine:
    path: Packages/ReconstructionEngine
  GeodesyEngine:
    path: Packages/GeodesyEngine
  RenderingEngine:
    path: Packages/RenderingEngine
  RTKBridge:
    path: Packages/RTKBridge
  ProjectStorage:
    path: Packages/ProjectStorage
```

同时修改 `Info.plist` 版本号：
- `CFBundleShortVersionString`: `"0.0.4"`
- `CFBundleVersion`: `"4"`
- 清理 `UIBackgroundModes` 中任何与后台 Metal 相关的冗余声明（仅保留合法的 `bluetooth-central` 用于外部 BLE RTK 接收机）。

### 12.3 GitHub Actions CI/CD 流水线适配（`.github/workflows/`）

针对 `ios-build.yml` 与 `ios-ipa.yml`（均运行在 `macos-15` Runner）的改造要点：

1. **移除 Core ML 模型下载步骤**：删除 `Bundle Apple Core ML Depth Anything V2 (ANE)` 步骤与 `DepthAnythingV2SmallF16.mlmodelc` 存在性断言。
2. **SPM 依赖缓存加速**：为 `.build/` 与 `SourcePackages` 配置 `actions/cache@v4`（Key 绑定 `Package.resolved` + `project.yml` 哈希），将 `mlx-swift` 初次拉取与编译时间从 ~6 分钟压至 ~1.5 分钟。
3. **预编译 Metal Shader 校验**：
   - 将 Splatelier 已编译验证的 `.metal` 内核与 `.refl.json` 反射元数据纳入 `Packages/GeometryCore/Sources/GeometryCore/Resources/Shaders/` 与 `Packages/GaussianEngine/Sources/GaussianEngine/Resources/Shaders/`，由 Xcode `xcodebuild` 在 Archive 时直接编译进各模块 Bundle 的 `default.metallib`（无需在 CI 安装 Slang 编译器）。
4. **单元测试与真机未签名 IPA 双流水线**：
   - `ios-build.yml`：在 iOS 18 Simulator 上编译并执行纯 CPU/数值逻辑单测（帧质检、ORB 数学、BA 舒尔补求解、Surfel 八叉树、Schema v3 持久化、Checkpoint 读写、Geodesy/RTK 回归测试）。
   - `ios-ipa.yml`：以 `Release` 配置执行 `xcodebuild archive -destination 'generic/platform=iOS'`，打包 `Jianshan-0.0.4-unsigned.ipa`（注意：3DGS 训练与 `MetalSplatter` 必须在 **Release** 构建下测试，Debug 模式下速度慢 10 倍以上），校验 `arm64` 架构、版本号与 `mlx.metallib` 完整性，支持 Tag 自动附挂到 GitHub Release。

---

## 13. 分阶段实施路线图与工期估算

遵循“**方向性重构、分阶段可编译、每阶段有独立真机可验证里程碑**”的原则，将 `v0.0.4` 拆解为 **5 个垂直阶段（Phase 0 → Phase 4）**，拒绝一次性改完几万行代码导致长期编不过。

### Phase 0：工程底座升级与依赖接入（预计 1–2 天）
- **目标**：升级至 iOS 18.0 + Swift 6.0，接入 `mlx-swift`、`spz-swift`、`Vendor/MetalSplatter`，建立 `GeometryCore` 与 `GaussianEngine` 骨架包，CI 跑通空壳构建与单测。
- **关键改动**：
  - 更新 `project.yml`、`.github/workflows/ios-build.yml`、`.github/workflows/ios-ipa.yml`。
  - 拷入并配置 `Vendor/MetalSplatter`（含 sRGB 混合补丁）。
  - 在 `JianshanDomain` 中新增 `SpatialAssetKind`、`SplatAssetMeta`、`ReconstructionCheckpoint` 与 Schema v3 字段（保持向后兼容旧项目）。
- **里程碑验收**：GitHub Actions `Build & Test` ✅ + `Build Unsigned IPA` ✅，老项目列表正常打开不崩溃。

### Phase 1：离线几何前处理（`GeometryCore`：帧质检 + BA + CostVolume MVS）（预计 4–5 天）
- **目标**：在无 LiDAR 手机录制的数据集上，跑通完整的 **物理运动模糊筛选 → ORB + ARKit 联合 BA → Plane-Sweep + SIMD SGM MVS → 多视角一致性稠密种子点云**。
- **关键改动**：
  - 实现 `CaptureFrameQualityFilter`（物理模糊像素门控 + 曝光门控）。
  - 移植并适配 GPU ORB（`fast_corner.metal`, `brief_descriptor.metal`, `brief_match.metal`）与 Square-Root BA（`ba_point_qr.metal`, `ba_point_reduce.metal`, `ACCELERATE_NEW_LAPACK`）。
  - 移植并适配 `CostVolumeMVS`（Improved Census + Plane-Sweep + 8 路径 SIMD SGM + Galliani 多视角一致性融合 + 可选 LiDAR 深度并入）。
  - 编写离线单元测试：使用合成多视角相机与真值深度验证 BA 重投影误差收敛至 `< 1.0 px`、MVS 一致性点云误差 `< 1.5%`。
- **里程碑验收**：真机扫完桌面后，能在工程目录生成干净、贴合、无分层重影的 `stage3_seed_cloud.ply` 并在视口预览。

### Phase 2：端侧 3DGS 训练引擎与双模态视口（`GaussianEngine` + `RenderingEngine v2`）（预计 5–6 天）
- **目标**：打通 **端侧 3DGS 训练 → SPZ 压缩导出 → `MetalSplatter` 真实空间 60fps 交互渲染**，彻底解决“真实空间碎成纸片”的核心痛点。
- **关键改动**：
  - 在 `GaussianEngine` 中实现 PocketGS 圆盘初始化、Coarse-to-Fine 训练循环、PPISP 逐帧曝光/白平衡补偿、方向 SH 背景、MCMC + ImprovedGS+ 致密化、GOF 几何正则化及 `.ckpt` 断点持久化。
  - 在 `RenderingEngine` 中新增 `GaussianViewportController`（封装 `MetalSplatter.SplatRenderer`），与统一 `@MainActor OrbitCameraController`（带惯性阻尼）绑定。
  - 更新 `ModelStudioView`：训练期间展示实时渐进渲染图，完成后自动切入 `MetalSplatter` 真实空间。
  - 接入 `ThermalPacingScheduler v2` 与 `ReconstructionLifecycleGuard`（前后台切换自动保存 Checkpoint 与恢复续算）。
- **里程碑验收**：在无 LiDAR iPhone 真机上扫完杂乱工位桌面，1.5–3 分钟本地产出照片级连贯真实空间；切后台 1 分钟再切回，训练从断点无缝续算不闪退。

### Phase 3：实时扫描层彻底替换（`CaptureEngine v2`：Live MVS + 7 级 Surfel）（预计 3–4 天）
- **目标**：彻底拆除实时单目深度 TSDF 网格，换上真正贴合实物的 **Streaming MVS 7 级多分辨率面元预览**，并完整移除废弃的 `DepthKit`。
- **关键改动**：
  - 在 `CaptureEngine` 中实现 `CaptureRealtimeFrameSelector`（基于物理模糊与自适应基线）与 `LiveMVSReconstructor`（后台串行 GPU 队列，`maxBacklog = 2`）。
  - 实现 `CaptureSurfelMap`（7 层 LOD，最细 5mm，前景雕刻）与 `CaptureSurfelRenderer`（Metal 渲染叠加至相机实时画面，支持真实着色与覆盖度热力图切换）。
  - 严格保持“未点击开始录制前，零预览面元、零 GPU 重计算”的录制态门控。
  - 彻底删除 `Packages/DepthKit`、旧版 `LiveScan.metal` 单目网格路径及 `scripts/fetch_depth_model.sh`。
- **里程碑验收**：无 LiDAR 真机扫桌面时，实时面元紧贴真实桌面与物体轮廓，靠近物体时自动从粗变细，无“网格一个起伏、桌面一个起伏”的错位现象；实时帧率稳定 ≥ 30fps。

### Phase 4：GOF 自动网格提取、测绘/GIS 闭环与退场清理（预计 3–4 天）
- **目标**：从收敛后的 3DGS 场自动提取干净可量测网格，无缝接回见山的高程设色、等高线、3D 测距、AprilTag/RTK 7 参数配准与全套 GIS 导出，删除全部遗留废弃代码。
- **关键改动**：
  - 在 `SpatialFusionCore v2` 中实现基于 GOF `T=0.5` 表面深度的两级稀疏 `8³` 块 TSDF 融合 + Marching Cubes + 连通域过滤（`minComponentTriangles = 200`）。
  - 在 `ModelStudioView` 中打通「真实空间（3DGS）」↔「高程设色（GOF Mesh）」零跳变切换，并在真实空间模式下接入 `MeshBVH` 精准射线拾取（测距 + GCP 打点）。
  - 在 `TerrainExporters` 中新增 `.spz` / `.ply`（3DGS）导出选项，回归验证 GeoTIFF / DEM / DXF / LAS / OBJ / USDZ 与 `Transform7P` 联动。
  - 彻底删除旧 `ObjectCaptureReconstructor`、`CoreMLDepthEstimator`、`SpatialTSDFVolume`、`MultiViewTextureBaker`、`DecoupledTextureBaker`，全仓排查并清理 `@unchecked Sendable` 残留。
- **里程碑验收**：全套回归测试 + 真机端到端验收（扫描 → 3DGS 真实空间 → 高程设色/等高线 → 测距误差校验 → 导出 SPZ/OBJ/GeoTIFF），发布 `v0.0.4` 未签名 IPA。

---

## 14. 测试体系、量化验收基准与风险缓解矩阵

### 14.1 自动化测试体系（`Tests/JianshanTests` + 各 Package Tests）

针对前代测试过弱（如仅测均匀平面导致裂口漏网）的教训，`v0.0.4` 建立四层测试防线：

1. **几何数值单元测试（Simulator / macOS 可跑）**：
   - `CaptureFrameQualityFilterTests`：验证物理运动模糊 > 3px 精准剔除、低纹理锐利白墙不被误杀、保底 65% 回补逻辑。
   - `BundleAdjustmentMathTests`：构造带 3cm 平移噪声与 2° 旋转噪声的合成环绕轨道（含 15° 回环折弯），验证 Square-Root BA 迭代后位姿误差收敛至 `< 2mm / 0.1°`，且尺度漂移 `< 0.5%`。
   - `CaptureSurfelMapTests`：验证 7 层 LOD 分级、父级粗面元在 4 个子块细化后自动隐藏、以及 `carve` 精准清除前景漂浮点。
   - `TSDFMarchingCubesTests`：构造非均匀权重（边界权重 1–2 与内部权重 5 混合）及带小孤立噪点块的体素场，验证无裂口、且 `< 200` 三角碎片被 100% 剔除。
2. **持久化与断点续算回归测试**：
   - `SchemaV3MigrationTests`：验证 `v0.0.2`/`v0.0.3` 历史 `.terrainproj` 无损读取 + `v0.0.4` 新包 `transforms.json` / `checkpoint.json` 原子读写。
   - `CheckpointResumeTests`：模拟在 Stage 2 完成、Stage 4 第 500 步强行中断后重启管线，验证跳过前序阶段并准确从第 501 步续算。
3. **大地测量与导出回归测试**：
   - 保留现有 `GeodesyAndRTKTests.swift`，新增 `SplatTransform7PTests` 验证 7 参数相似变换后 3DGS 中心点与伴生网格顶点偏差 `< 1e-5 m`。
4. **真机端到端黄金场景验收（实机基准）**：
   - 必须通过 3 类典型无 LiDAR iPhone 实测场景：
     - **场景 A（室内杂乱桌面/工位）**：含显示器、键盘、水杯、线缆（检验薄结构与无纸片感）。
     - **场景 B（室内房间角落/白墙+家具）**：检验低纹理区域不乱飘、不爆内存。
     - **场景 C（户外微地形/台阶/小型边坡）**：检验真实空间 + 高程设色 + 等高线 + 标尺测距精度。

### 14.2 `v0.0.4` 量化上线验收门槛

| 验收指标 | `v0.0.3` 现状 | `v0.0.4` 硬性验收门槛 | 测量方式 |
|---|---|---|---|
| **实时扫描贴合度** | 桌面明显错位起伏 | 多视角一致面元贴合桌面/物体，无明显悬空层错 | 无 LiDAR 真机录屏目测 + 深度重投影一致性 |
| **真实空间视觉连贯性** | 散成三角碎片/纸片 | 场景完整可辨识，显示器/桌面物体清晰连续，Holdout PSNR ≥ 22 dB（室内标准测试集） | 真机渲染截屏 + 留出帧 PSNR/SSIM |
| **网格几何完整性** | 碎片化、存在裂口 | GOF-TSDF 提取网格水密平滑，无浮空碎渣，3D 标尺测距相对误差 ≤ 3%（1m 桌面实测） | 实体卷尺对比 App 3D 测距工具 |
| **单次重建耗时（标准档）** | ~1–2 分钟（但结果不可用） | 6GB 无 LiDAR iPhone（60–100 帧）总耗时 ≤ 3.5 分钟 | 真机端到端计时日志 |
| **峰值内存占用** | 离线期存在 288MB 拷贝尖峰 | 6GB 机型峰值 ≤ 2.2 GB，4GB 机型 ≤ 1.3 GB，连续 3 次建模 0 次 OOM | Xcode Instruments Allocations / VM Tracker |
| **前后台中断续算** | 0%（无实现） | 训练中切后台 60s 再恢复，断点续算成功率 100%，无 GPU 违规崩溃 | 真机切后台/锁屏反复压力测试 |
| **安装包体积（Unsigned IPA）** | ~65 MB（含 50MB 单目模型） | **≤ 40 MB**（移除 Core ML 单目模型，净瘦身） | GitHub Actions `ls -lh` 产物校验 |

### 14.3 核心技术风险与缓解策略

| 风险项 | 严重度 | 触发原因 | 架构级缓解措施 |
|---|---|---|---|
| **R1：4GB 老机型训练期 OOM 闪退** | 高 | `mlx-swift` 计算图缓存 + 训练图像 + 高斯梯度同时驻留 | 严格按 `physicalMemory` 分档限死 `maxGaussians` 与分辨率；训练图以 `uint8` 常驻；每 stage 结束强制 `GPU.clearCache()`；阶段间显式释放前置大对象。 |
| **R2：纯白墙/强反光表面 MVS 种子点稀疏** | 中 | 立体匹配在完全无纹理区域 Census 响应平坦 | ① 3DGS 训练本身可通过光度梯度在 MCMC 致密化中向弱纹理区域生长补全；② 扫描 HUD 实时显示覆盖度提示，引导用户带入边缘/参考纹理；③ 有 LiDAR 机型自动融合 LiDAR 深度兜底。 |
| **R3：`mlx-swift` 在 GitHub Actions `macos-15` 编译耗时过长或版本冲突** | 中 | `mlx-swift` 含 C++ / Metal 源码编译 | 锁死与 Splatelier 验证通过的精确版本（`0.33.0`）；在 CI 启用 `SourcePackages` 缓存；Phase 0 第一时间验证全量 Archive 绿灯。 |
| **R4：iOS 18.0 升级导致极少数旧系统用户无法安装** | 低 | `mlx-swift` 与 `MetalSplatter` 均已最低要求 iOS 18.0 / Swift 6 | 与用户确认测试机已升级至 iOS 18+；在 Release Notes 中明确标注 `iOS 18.0+ / A14+`。 |
| **R5：切后台瞬间未完成 Metal 编码导致系统强杀** | 高 | iOS 严格禁止后台提交 Metal 指令 | 引入 `ReconstructionLifecycleGuard` 监听 `willResignActive`（而非过晚的 `didEnterBackground`），收到通知立刻停止新提交并 `waitUntilCompleted` 当前极短单步，随后在 `beginBackgroundTask` 窗口内纯 CPU 落盘 Checkpoint。 |

---

## 15. 待拍板决策清单

在启动 Phase 0 动手改代码之前，请确认以下 **3 个边界问题**，确认后即可按 Phase 0 → Phase 4 逐步推进：

1. **最低系统版本确认（iOS 18.0）**：
   - `mlx-swift` 与 `MetalSplatter` 最新稳定版均要求 **iOS 18.0+ / A14 芯片及以上（iPhone 12 及以后）**。请确认你的测试 iPhone 系统版本已达到 iOS 18.0+。
2. **默认引擎路线确认（路线 I：Splatelier 全栈架构体系）**：
   - 确认采用 **路线 I（Swift 6 + `mlx-swift` + Splatelier Apache-2.0 预编译 Metal 内核 + `MetalSplatter` MIT + `spz-swift` MIT）**，彻底替代 `DepthAnythingV2` 单目深度与旧 TSDF，同时保留 `GaussianTrainerEngine` 协议抽象。
3. **版本与分支策略确认**：
   - 在 `main` 上切出重构特性分支（例如 `feat/v0.0.4-3dgs-mvs-overhaul`），每个 Phase 完成后跑通 GitHub Actions CI + 未签名 IPA 供你真机实测，全部验收通过后再合并并打 `v0.0.4` Tag。

---

## 附录 A：现有仓库文件去留与重构映射表

为确保后续实施阶段零遗漏，下表逐一列出 `v0.0.3` 核心文件的处置策略：

| 现有路径 | 处置 | 说明 |
|---|---|---|
| `Packages/DepthKit/**`（全部 5 个文件） | **删除** | 单目相对深度估算、在线尺度追踪与光度精修全部下线 |
| `scripts/fetch_depth_model.sh` | **删除** | 不再下载打包 `DepthAnythingV2SmallF16.mlmodelc` |
| `Packages/ReconstructionEngine/.../CoreMLDepthEstimator.swift` | **删除** | 废弃 |
| `Packages/ReconstructionEngine/.../SpatialTSDFVolume.swift` | **删除** | 由 `SpatialFusionCore v2` 两级稀疏 TSDF 替代 |
| `Packages/ReconstructionEngine/.../MultiViewTextureBaker.swift` | **删除** | 废弃 |
| `Packages/ReconstructionEngine/.../DecoupledTextureBaker.swift` | **删除** | 废弃（真实空间由 3DGS 直接呈现，网格仅作几何与高程载体） |
| `Packages/ReconstructionEngine/.../ZBufferVisibilityPass.swift` | **删除** | 随旧纹理烘焙下线 |
| `Packages/ReconstructionEngine/.../ObjectCaptureReconstructor.swift` | **重写替换** | 替换为 `SpatialReconstructionPipeline`（串联 Stage 1→5 + Checkpoint） |
| `Packages/ReconstructionEngine/.../ThermalPacingScheduler.swift` | **升级 (v2)** | 补齐真实 Checkpoint 读写与 `ReconstructionLifecycleGuard` |
| `Packages/ReconstructionEngine/.../MeshPostProcessor.swift` | **保留** | 继续用于高精度网格导出的保锐边平滑与拓扑安全 QEM 简化 |
| `Packages/ReconstructionEngine/.../SparseTerrainMeshReconstructor.swift` | **精简保留** | 保留 `CloudCOLMAPReconstructor` 云端扩展路径 |
| `Packages/SpatialFusionCore/.../VoxelChunkPool.swift` 等旧 TSDF | **重构 (v2)** | 升级为两级稀疏 `8³` 块 TSDF + Marching Cubes + 连通域过滤；保留 `MeshBVH.swift` |
| `Packages/CaptureEngine/.../ARCaptureCoordinator.swift` | **重构 (v2)** | 移除单目深度与旧 LiveTSDF，接入 `LiveMVSReconstructor` + `CaptureSurfelMap` |
| `Packages/CaptureEngine/.../LiveScanMetalView.swift` & `LiveScan.metal` | **重构 (v2)** | 升级为 `CaptureSurfelRenderer`（实时相机底图 + 7 级多分辨率面元叠加） |
| `Packages/RenderingEngine/.../TerrainSceneController.swift` | **保留并协同** | 负责「高程设色/等高线」模式；新增 `GaussianViewportController` 负责「真实空间」 |
| `Packages/RenderingEngine/.../OrbitCameraController.swift` | **升级 (v2)** | 标注 `@MainActor`、补齐 `CADisplayLink` 惯性阻尼与 `aspect` 保护 |
| `Packages/GeodesyEngine/**` & `Packages/RTKBridge/**` | **完全保留** | 100% 复用已有大地测量、标靶识别与 RTK 桥接能力 |
| `Packages/ProjectStorage/**` | **扩展 (v3)** | 升级 Schema v3、读写 `transforms.json`/`.spz`、兼容历史 `.terrainproj` |
| `Jianshan/Features/Capture/**` | **微调适配** | 保留录制态门控，新增实时面元/覆盖度视图切换按钮 |
| `Jianshan/Features/Calibration/ModelStudioView*.swift` | **升级适配** | 接入双模态视口、训练实时预览图、断点续算按钮与 SPZ 导出 |

---

## 附录 B：参考资料与核心论文索引

1. **开源工程参考（已拉取至 `reference/`）**：
   - [`shuta-ochiai/Splatelier`](https://github.com/shuta-ochiai/Splatelier)（Apache-2.0）— 端侧无 LiDAR iOS 3DGS 全栈实现
   - [`rayanht/msplat`](https://github.com/rayanht/msplat)（Apache-2.0）— 零外部框架依赖纯 Metal 3DGS 训练引擎
   - [`scier/MetalSplatter`](https://github.com/scier/MetalSplatter)（MIT）— Apple 平台 Metal 3DGS 实时渲染器与 `SplatIO`
   - [`Voxelio-app/ios-gaussian-splatting-demo`](https://github.com/Voxelio-app/ios-gaussian-splatting-demo)（PolyForm Noncommercial，仅作架构对照参考）
2. **核心算法论文**：
   - Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, ACM TOG (SIGGRAPH 2023)
   - Yang et al., *Mobile3DRecon: Real-time Monocular 3D Reconstruction on a Mobile Phone*, ISMAR 2020（Plane-Sweep + SGM 移动端立体匹配）
   - Demmel et al., *Square Root Bundle Adjustment for Large-Scale Reconstruction*, CVPR 2021（QR 点消元平方根 BA）
   - Kheradmand et al., *3D Gaussian Splatting as Markov Chain Monte Carlo*, NeurIPS 2024（受控数量致密化）
   - Yu et al., *Gaussian Opacity Fields: Efficient Adaptive Surface Reconstruction in Unbounded Scenes*, ACM TOG 2024（透射率 `T=0.5` 表面深度提取）
   - *PocketGS: On-Device Training of 3D Gaussian Splatting for High Perceptual Modeling*, arXiv 2601.17354（移动端圆盘初始化与采集架构）
   - *Geometry-Grounded Gaussian Splatting*, arXiv 2601.17835（可微深度与法向几何正则化）
   - *PPISP: Physically-Plausible Compensation and Control of Photometric Variations in Radiance Field Reconstruction*, arXiv 2601.18336（逐帧曝光与白平衡补偿）
   - Curless & Levoy, *A Volumetric Method for Building Complex Models from Range Images*, SIGGRAPH 1996（TSDF 融合）
   - Keller et al., *Real-time 3D Reconstruction in Dynamic Scenes using Point-based Fusion*, 3DV 2013（多分辨率面元融合）

---

## 附录 C：核心 Swift 协议、持久化 Schema 与 Metal 内核调度详规

本附录提供 Phase 0–4 直接可落地的核心接口签名、磁盘 JSON 契约与 Metal 计算管线参数，作为后续各模块编码的唯一接口真相源（Single Source of Truth）。

### C.1 采集数据契约：`raw_capture/transforms.json` 与 `capture_manifest.jsonl`

为同时兼容端侧 `GeometryCore` / `GaussianEngine`、`msplat` 备选后端、Nerfstudio 以及桌面端二次精修工具，`transforms.json` 严格遵循标准 OpenGL 相机坐标系约定（`+X` 右、`+Y` 上、`-Z` 视线向前），而 ARKit 原生 `camera.transform` 已符合该约定（无需额外翻转轴，仅需注意 UI 方向旋转矩阵归一化）。

```json
{
  "schema_version": 3,
  "camera_model": "OPENCV",
  "fl_x": 1412.64,
  "fl_y": 1412.64,
  "cx": 720.0,
  "cy": 540.0,
  "w": 1440,
  "h": 1080,
  "k1": 0.0,
  "k2": 0.0,
  "p1": 0.0,
  "p2": 0.0,
  "has_lidar": false,
  "gravity_world": [0.0, -1.0, 0.0],
  "frames": [
    {
      "frame_index": 0,
      "file_path": "images/frame_00000.jpg",
      "timestamp": 1795935287.437,
      "transform_matrix": [
        [0.9991, -0.0124,  0.0402,  0.0000],
        [0.0118,  0.9998,  0.0151,  0.0000],
        [-0.0404, -0.0146, 0.9991,  0.0000],
        [0.0000,  0.0000,  0.0000,  1.0000]
      ],
      "exposure_duration_s": 0.00833,
      "iso": 64.0,
      "motion_blur_px": 0.82,
      "lidar_depth_path": null
    }
  ]
}
```

逐帧诊断与质检日志写入 `capture_manifest.jsonl`（每行一个 JSON 对象，流式追加写盘，即便采集期 App 意外闪退也能保留已录制的全部关键帧）：

```json
{"idx":0,"ts":1795935287.437,"img":"images/frame_00000.jpg","blur_px":0.82,"ang_vel":0.14,"lin_vel":0.09,"exp_s":0.00833,"exp_ev":0.0,"med_depth":1.15,"feat_cnt":312,"lidar":false}
{"idx":1,"ts":1795935287.771,"img":"images/frame_00001.jpg","blur_px":1.15,"ang_vel":0.22,"lin_vel":0.12,"exp_s":0.00833,"exp_ev":-0.04,"med_depth":1.12,"feat_cnt":348,"lidar":false}
```

### C.2 断点状态机契约：`reconstruction/checkpoint.json`

```swift
public enum PipelineStageID: Int, Codable, Sendable, Comparable {
    case notStarted = 0
    case stage1FrameFilterDone = 1
    case stage2BundleAdjustmentDone = 2
    case stage3DenseMVSDone = 3
    case stage4GaussianTrainingInProgress = 4
    case stage4GaussianTrainingDone = 5
    case stage5MeshExtractionDone = 6

    public static func < (lhs: Self, rhs: Self) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

public struct ReconstructionCheckpoint: Codable, Sendable, Equatable {
    public let schemaVersion: Int                 // 固定为 3
    public let projectID: UUID
    public let configHash: String                 // SHA256(quality + memoryTier + engineVersion)
    public var completedStage: PipelineStageID
    public var trainingStepCompleted: Int
    public var trainingTargetSteps: Int
    public var currentGaussianCount: Int
    public var lastSavedAt: Date
    public var pauseReason: String?               // "background" | "thermal_critical" | "user_paused"

    // 各阶段落盘产物相对路径（位于 reconstruction/ 下）
    public var stage1FilteredFile: String?        // "stage1_filtered.json"
    public var stage2RefinedPosesFile: String?    // "stage2_refined_poses.json"
    public var stage3SeedCloudFile: String?       // "stage3_seed_cloud.ply"
    public var stage4TrainerCheckpointFile: String? // "stage4_trainer.ckpt"
}
```

### C.3 核心子系统 Swift 协议定义

#### 1. 实时扫描预览协议（`CaptureEngine v2`）

```swift
public enum LivePreviewDisplayMode: String, CaseIterable, Sendable {
    case texturedSurfels     // 真实着色 7 层多分辨率面元
    case coverageHeatmap     // 按 viewCount 着色（红=仅1帧，黄=2-3帧，绿=≥4帧充分覆盖）
    case hidden              // 仅纯相机画面（极致省电模式）
}

public struct LiveSurfelSnapshot: Sendable {
    public let surfels: [CaptureSurfel]
    public let processedKeyframes: Int
    public let droppedKeyframes: Int
    public let activeCellCount: Int
    public let avgLatencyMs: Double
}

public protocol LiveReconstructionPreviewEngine: Sendable {
    func submitKeyframe(
        rgbData: Data,
        width: Int,
        height: Int,
        intrinsics: SIMD4<Float>,          // (fx, fy, cx, cy)
        cameraToWorld: simd_float4x4,
        arkitFeaturePoints: [SIMD3<Float>],
        lidarDepth: (data: Data, width: Int, height: Int)?
    )
    func stopAndFlush() async -> LiveSurfelSnapshot
    func reset() async
}
```

#### 2. 离线几何前处理协议（`GeometryCore`）

```swift
public struct RefinedGeometryBundle: Sendable {
    public let keptFrameIndices: [Int]
    public let refinedCameraToWorld: [simd_float4x4]
    public let sparseLandmarks: [SIMD3<Float>]
    public let baReprojectionRMSEPx: Float
    public let seedCloudURL: URL                  // stage3_seed_cloud.ply
    public let seedPointCount: Int
    public let mvsDepthViewCount: Int
}

public protocol OfflineGeometryPreprocessor: Actor {
    func runFrameFilter(
        captureDir: URL,
        parameters: FrameQualityParameters
    ) async throws -> [Int]

    func runBundleAdjustment(
        captureDir: URL,
        frameIndices: [Int],
        progress: @Sendable (Double, String) -> Void
    ) async throws -> (poses: [simd_float4x4], landmarks: [SIMD3<Float>], rmsePx: Float)

    func runCostVolumeMVS(
        captureDir: URL,
        frameIndices: [Int],
        refinedPoses: [simd_float4x4],
        landmarks: [SIMD3<Float>],
        outputSeedPLY: URL,
        progress: @Sendable (Double, String) -> Void
    ) async throws -> Int
}
```

#### 3. 双模态视口协同协议（`RenderingEngine v2`）

```swift
public enum StudioViewportMode: String, CaseIterable, Identifiable, Sendable {
    case realSpace3DGS = "真实空间"       // MetalSplatter 渲染 scene.spz
    case hypsometricMesh = "高程设色"     // RealityKit/Metal 渲染 GOF-TSDF 网格 + 等高线

    public var id: String { rawValue }
}

@MainActor
public protocol SpatialViewportCameraSync: AnyObject {
    func applyCameraState(
        viewMatrix: simd_float4x4,
        projectionMatrix: simd_float4x4,
        viewportSize: CGSize
    )
    func raycastSurface(normalizedScreenPoint: CGPoint) -> SIMD3<Float>?
}
```

### C.4 Metal 计算内核清单与调度预算（基于 A15 / A16 GPU）

所有计算核均直接以编译验证过的 `.metal` 源码纳入各自本地 Package 资源，由 Xcode 构建期统一编译为 `default.metallib`（无需运行时在线编译开销）：

| 所属阶段 | Metal 内核文件 | 核心功能 | 典型调度规模 | 单次耗时参考（A15/A16） |
|---|---|---|---|---|
| **Stage 2 (BA)** | `fast_corner.metal` + `brief_descriptor.metal` | 每帧 GPU 提取 ORB 角点与 256-bit 二值描述子 | `720×540` 灰度图，16×16 线程组 | ~1.5 ms / 帧 |
| **Stage 2 (BA)** | `brief_match.metal` | GPU 暴力汉明距离近邻匹配 + Ratio Test | `1000×1000` 特征对 | ~0.8 ms / 帧对 |
| **Stage 2 (BA)** | `ba_point_qr.metal` + `ba_point_reduce.metal` | 平方根 BA 逐点 QR 消元并归约舒尔补 | 5k–30k 3D 地标点 | ~8–20 ms / BA 迭代 |
| **Stage 2 (BA)** | `dlt_triangulate.metal` | 多视角线性三角化与外点剔除 | 5k–30k 轨迹 | ~2 ms / 轮 |
| **Stage 3 (MVS)** | `improved_census_transform.metal` | 抗光照变化 Improved Census 编码 | `512×384` | ~0.6 ms / 帧 |
| **Stage 3 (MVS)** | `plane_sweep_cost.metal` | `M=5` 参考帧 × `K=64` 深度层代价体融合 | `512×384×64` | ~12–18 ms / 帧 |
| **Stage 3 (MVS)** | `sgm_aggregate_simd.metal` | 8 路径 SIMD-Group 并行半全局聚合 | `512×384×64` | ~18–25 ms / 帧 |
| **Stage 3 (MVS)** | `mvs_fusion_consistency.metal` | Galliani 多视角重投影深度一致性过滤 | `512×384` × 8 邻帧 | ~4 ms / 帧 |
| **Stage 4 (3DGS)** | `project_to_screen_fwd/bwd.metal` | 3D 高斯投影、协方差与 SH 前/反向传播 | 120k–350k 高斯 | ~4–8 ms / step |
| **Stage 4 (3DGS)** | `tile_emit_pairs.metal` + `rasterize_fwd/bwd.metal` | 16×16 Tile 分配与 α 混合前/反向光栅化 | `960×720` | ~10–18 ms / step |
| **Stage 4 (3DGS)** | `ssim_fwd_tiled.metal` + `ssim_bwd_tiled.metal` | Threadgroup 共享内存融合 SSIM 损失与梯度 | `960×720` | ~2–3 ms / step |
| **Stage 4 (3DGS)** | `gof_depth.metal` + `gof_depth_bwd.metal` | GOF `T=0.5` 可微表面深度前/反向传播 | 步长 `stride=2` 稀疏监督 | ~6–10 ms / step |
| **Stage 5 (Mesh)** | `tsdf_integrate.metal` | 两级稀疏 `8³` 块 TSDF 投影融合 | 分批 `2M` 体素/dispatch | ~150 ms / 批次 |

### C.5 `SpatialReconstructionPipeline` 状态迁移与异常恢复规范

```text
                ┌────────────────┐
                │   .preparing   │ ◄── 检查 checkpoint.json（存在则直接跳转对应已完成 Stage）
                └───────┬────────┘
                        ▼
             ┌─────────────────────┐
             │ .filteringOutliers  │  Stage 1: 物理模糊与曝光清洗 → 写 stage1_filtered.json
             └──────────┬──────────┘
                        ▼
             ┌─────────────────────┐
             │  .matchingFeatures  │  Stage 2: GPU ORB + Square-Root BA → 写 stage2_refined_poses.json
             └──────────┬──────────┘
                        ▼
             ┌─────────────────────┐
             │.denseReconstruction │  Stage 3: CostVolumeMVS (SGM) → 写 stage3_seed_cloud.ply
             └──────────┬──────────┘
                        ▼
             ┌─────────────────────┐
             │ .smoothingIterations│  Stage 4: 3DGS 训练（含 GOF 正则）→ 每 250 步写 stage4_trainer.ckpt
             │   (3DGS Training)   │◄──┬── 收到 willResignActive / thermal == .critical
             └──────────┬──────────┘   │       └─► 当前单步结束 → 落盘 ckpt → 推送 .pausedForThermal / 挂起
                        │              └── 切回前台 / 冷却后点击继续 → 从 ckpt 无缝恢复
                        ▼
             ┌─────────────────────┐
             │     .texturing      │  Stage 5: GOF 表面深度 → 两级 TSDF → Marching Cubes → 导出 .spz + .obj
             │ (Meshing & Export)  │
             └──────────┬──────────┘
                        ▼
                ┌────────────────┐
                │   .completed   │ ──► 更新 TerrainProject (Schema v3) → 通知 ModelStudioView 切入真实空间
                └────────────────┘
```

### C.6 并发安全与 `@unchecked Sendable` 清零规范

`project.yml` 开启 `SWIFT_STRICT_CONCURRENCY = "complete"` 后，各新模块必须遵守以下并发约束：
1. **所有有状态引擎默认声明为 `actor`**（如 `SpatialReconstructionPipeline`、`OfflineGeometryPreprocessor`、`GaussianTrainerEngine`、`DiskWriterActor`），严禁暴露 `public var` 可变共享数组（根除旧审查项 B1）。
2. **UI 与相机控制器统一标注 `@MainActor`**（`ModelStudioViewModel`、`CaptureHUDViewModel`、`OrbitCameraController`、`GaussianViewportController`、`TerrainSceneController`）。
3. **跨 Actor 传递的数据结构全部为纯值类型 `struct` 且显式遵循 `Sendable`**（`LiveSurfelSnapshot`、`ReconstructionCheckpoint`、`ReconstructionProgress`、`GaussianStepMetrics`），全仓目标将旧遗留的 11 处 `@unchecked Sendable` 清零至 `≤ 2` 处（仅允许用于底层 C/Metal 非托管句柄封装且内部加 `OSAllocatedUnfairLock` 保护）。
