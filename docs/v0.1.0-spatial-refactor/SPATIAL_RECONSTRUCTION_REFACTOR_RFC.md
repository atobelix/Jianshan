# 见山（Jianshan）v0.1.0 空间三维重建架构系统性重构方案（RFC v2.0）

| 文档属性 | 内容 |
| :--- | :--- |
| **文档编号与版本** | `RFC-2026-001` · **v2.0（已全量吸收 `review.md` 架构评审意见）** |
| **目标版本** | `v0.1.0`（从 `v0.0.2` 基线演进，全阶段支持特性开关回退至 `v0.0.2` 管线） |
| **代码基线** | `main @ ccd0538`（Release `v0.0.2`，56 个 Swift/Metal 文件，约 9,871 行代码） |
| **目标平台** | iOS 17.0+（iPhone 优先；非 LiDAR 普通机型主力支持，LiDAR Pro 机型兼具高精快通道与真值评测采集能力） |
| **核心产品定位** | **真实三维空间还原为第一优先级**；地形高程、等高线、坐标配准与 GIS 导出作为附属可计算产品 |
| **文档状态** | **已定稿并进入分阶段工程实施（Phase 0 → Phase 5）** |

## 0. 评审意见逐条落实追踪表（Review Resolution Matrix）

| 评审编号 | 评审核心问题 | v2.0 落实方案摘要 |
| :--- | :--- | :--- |
| **R1** | `VIOTriangulationStore` 反投影再三角化前提不成立；全局 `(α, β)` 修不了 5–10% 非线性误差 | 删除 DLT+GN 伪独立三角化；升级 `FeaturePointTracker`（方差+次数+基线权重 → `scale_priors.bin`）；Phase 1 主线改为 **VIO 基线窄范围多视角光度精修（Metal Plane-Sweep ±12%, 16 假设）**；接入 `AprilTagDetector` 作独立真值与自动定标 |
| **R2** | 阶段 1B 实为非线性；`2K` 写错为 96；`β` 单位笔误 | 改为 **非线性 Levenberg-Marquardt + 每轮重线性化 + 外层 IRLS Huber**；修正 `2K ≤ 128`；统一 $\beta$ 单位 $\text{m}^{-1}$ |
| **R3** | 紧截断不治双层；`×2.2` 雕刻易蚀穿；`half` 精度不足；缺沿射线 SDF/块分配/法向平滑 | 改为 **Voxblox 深度相关截断** 与 $1/\sigma_z^2$ 权重；单目雕刻降至 `0.30×` 且仅限高置信像素；体素升至 **12B (FP32 TSDF + FP32 Weight)**；沿射线 SDF + Chunk Allocation Pass + 深度平滑法向 |
| **R4** | 双融合管线重复且存在包循环依赖；应复用深度缓存；实时网格预期与竞品硬件需明确 | 新建底层共享包 **`SpatialFusionCore`** 与 **`DepthKit`**；关键帧深度落盘复用；实时 4cm 网格定位为「扫描覆盖/进度反馈网格」 |
| **R5** | UV 参数化与视角分配耦合；缺线性光、元数据锁曝光、高分帧、逐纹素遮挡与动态剔除 | 彻底解耦：**`CXAtlas` (`xatlas`)** 统一密度 UV + Waechter 光度 MRF + **逐纹素 Z-buffer 遮挡与动态物体剔除** + 线性光全局均衡/接缝调平 + 锁曝光/高分关键帧 + **4096²** 图集 |
| **R6** | iOS 禁止 `BGProcessingTask` 后台提交 Metal GPU 命令 | 废弃后台跑 Metal；降级为 **前台禁熄屏 + 阶段检查点恢复** |
| **R7** | 透明 `MTKView` 叠加层有帧错位；`.lines` 无 AA 闪烁 | 一步到位**单一 `MTKView`**（独立渲染线程 YCbCr 背景 + Stencil 蓝膜 + **Barycentric AA 线框** + 视锥） |
| **A–J / S3 / S4** | 测距排查与消融、P10/P90 解耦平滑、5×5 飞边腐蚀、竖屏转正、全局 Cell Surface Nets 负向传播、闭环预测温控、统计验收、BVH 测距/准星/四元数轨道、Actor 统一、非阻断进度弧、Phase 0 回放、FeatureFlags、Schema v2 | 全部逐条纳入本重构实现与回归测试矩阵 |

> 完整章节细则与数学推导已冻结为 v2.0 架构规范，按 Phase 0 → Phase 5 顺序落地并由自动化测试与 CI 门禁逐项验证。
