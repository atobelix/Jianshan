# v0.1.0 重构代码质量审查报告

审查对象：main @ HEAD（`fix(DepthKit): include reprojected disparity gradient term...`，CI 绿）
审查范围：相对 v0.0.2（ccd0538）新增/修改的约 5,500 行代码
审查方式：逐文件深读 + 与 RFC v2.0（docs/v0.1.0-spatial-refactor/SPATIAL_RECONSTRUCTION_REFACTOR_RFC.md）逐条对照

CI 状态：Build & Test ✅ / Unsigned IPA ✅（LM 收敛 bug 已在最新提交修复）

---

## A. 严重问题（功能缺失 / 正确性风险）

### A1. 检查点恢复「只写不读」——R6 核心承诺无实现路径
- `ThermalPacingScheduler.saveCheckpoint` 只写 `checkpoint.json` 元数据（stage/step 计数）。
- 全仓库**没有任何 load/resume 逻辑**：`ObjectCaptureReconstructor` 启动时不读 checkpoint，不会从断点继续。
- RFC §5.3.3 的「Stage 1 深度与尺度参数 / Stage 2 精修深度 / Stage 3 原始网格」检查点产物落盘完全不存在；验收项「切后台挂起并恢复续算成功率 ≥ 99%」无法达成。

### A2. 无前后台切换监听
- 全仓库无 `willResignActiveNotification` / `didBecomeActiveNotification` 处理。
- 切后台时不会「完成当前帧并持久化、优雅挂起 GPU 管线」——iOS 直接冻结进程，无保存动作。

### A3. 逐纹素 Z-buffer 遮挡判定缺失（R5 核心诉求未根治）
- `ZBufferVisibilityPass` 只在**三角形级**候选评分时用了（`bake()` L163，查三角形质心可见性）。
- `rasterizeTexelsLinear` 逐纹素反算 3D 后**直接采样贴图，不查 Z-buffer**。
- RFC §5.4.2 明确要求逐纹素遮挡测试；被前景部分遮挡的三角形仍会发生透射重影——这正是 v0.0.2 的病灶之一。

### A4. 动态物体颜色离群剔除缺失，但注释声称已实现
- 文件头注释（L17）写有 "Dynamic object outlier rejection (median linear color consistency)"。
- 代码中无任何 median 色差对比 / ΔE 阈值剔除逻辑。
- **注释与实现不符**——交给修改 agent 时必须注意：不能信任注释，要以 RFC §5.4.2 为准。

### A5. GPU 融合路径每帧全量池拷贝（性能/内存设计缺陷）
- `TSDFFusionEngine.integrateGPU`：每帧 `makeBuffer(bytes: store.pool, ...)` 把整个体素池从 CPU 拷上 GPU，算完后 `store.pool = Array(...)` 全量拷回。
- 离线 24,000 块时 = 144 MB × 2 次/帧 的分配与拷贝；实时采集期（60fps）在 4GB 机型上不可行。
- RFC §6.2/内存预算要求常驻 MTLBuffer + 增量更新 + 乒乓复用，均未实现。
- 另有 `cmd.waitUntilCompleted()` 同步阻塞 actor，采集期会卡住整个融合 actor。

### A6. 逐纹素光栅化无 writtenMask 保护，相邻三角形互相覆盖
- `rasterizeTexelsLinear` 重心坐标容差 `w >= -0.05`（边缘外扩 5%）后**直接写 atlas，不检查 `writtenMask`**。
- 相邻三角形互相侵入对方 5% 像素带，后写入者覆盖先写入者 → 接缝处 5% 尺度的颜色错位。
- 对比：`fillFlatTriangle`（fallback 路径）有 `guard !writtenMask` —— 两条路径行为不一致。

### A7. 自研 chart UV 的曲面自交/畸变风险（xatlas 缺位的代价已兑现）
- `buildUniformDensityChartUVs`：法向 dot ≥ 0.65（约 49° 偏差）的三角形即并入同一 chart，做单平面切向投影。
- 曲面（圆角、墙角过渡）投影后必然拉伸/折叠/自交；RFC 用 xatlas 正是为了避免这一点。
- 且无 UV 自交检测。RFC §5.4.1 与代码现实是两套口径，必须二选一：要么集成 CXAtlas，要么把自研方案写回 RFC 并补自交检测。

### A8. `extractColoredPreviewCloud` 与增量快照竞争消费 dirty 队列
- 两者都调用 `mesher.updateDirtyChunksAndCompact`（内部 `consumeDirtyChunks` 清空脏集）。
- 任何一方先调用都会「偷走」脏块，另一方拿到空集——语义互踩，容易产生难以复现的渲染不更新 bug。

---

## B. 中等问题（与 RFC 承诺不符 / 性能 / 架构）

### B1. 并发模型与评审 I 的承诺不符
- `VoxelChunkStore` 是 `class + @unchecked Sendable` 而非 RFC §5.3.1 承诺的 actor；`pool` 是 `public var`，可从 actor 外改写。
- 全仓 `@unchecked Sendable` 残留 11 处。
- `SWIFT_STRICT_CONCURRENCY` 仍为 `minimal`（project.yml）。

### B2. LRU 淘汰机制不存在（死代码）
- `lastTouched` 数组维护了 frameStamp，但**没有任何淘汰逻辑**；超 `maxChunks` 后直接拒绝分配新块 → 远处新表面永不融合，且静默无日志。
- RFC §6.1 的「LRU 预算管理」未兑现。

### B3. Surface Nets 跨块顶点缺失时静默丢三角形
- `compactAllChunks` 对引用不存在顶点的 quad 直接 `continue` 丢弃。
- cell 顶点生成条件（8 角 valid≥4）与 quad 生成条件（2 voxel weight 达标）不对称，边界 + 权重不足场景可产生裂口。
- 现有裂口测试只用均匀平面（所有 weight 相同），**构造不出这个场景**——测试太弱。

### B4. `compactAllChunks` 每次全量重建
- RFC 说增量压实 <3ms；实际每次遍历全部 chunkCaches 重建 keyToIndex + 全部数组。大网格时采集期开销随总顶点线性增长。

### B5. Chunk Allocation 步长与 RFC 不符
- `marchStep = max(2×voxelSize, trunc×0.5)`，RFC §5.3.2 说 0.8×voxelSize。步长过粗可能漏标记应分配的 chunk → 表面缺块。

### B6. LM 联合求解与 RFC §5.2.2 的三处偏差
- 无「共视重叠度 > 35%」门控（只有 baseline 0.03–1.8m 门控）。
- 采样点未按「高梯度」筛选（RFC 要求），是全图 8×8 网格均匀采样。
- 超过 64 帧时**截断取前 64 帧**（应均匀采样）；`dim`（2K≤128）算了没用（`_ = dim` 死代码），调用者放大 `maxFramesForJointSolve` 时无上限检查。
- `sposv_` 失败（info≠0）直接 return nil → LM 步 break，没有加大阻尼 μ 重试的路径。

### B7. MRF 实际是 ICM 贪心，且无光度接缝代价
- `bake()` L183-208 是逐三角 ICM（8 轮），平滑项只有视角一致性 + 二面角 boost。
- RFC §5.4.2 要求的「Waechter 线性光 RGB 接缝代价」不存在——但文件头注释又声称有。

### B8. 纹理均衡的解码开销翻倍
- `solveLinearColorHarmonization` 对每个视角**全分辨率解码**（高分帧 4032×3024 RGBA ≈ 48MB）只为采样几百个 seam 点；随后 bake 又逐视角再解码一次。
- RFC 内存预算（离线期 ≤480MB）会被击穿；应解码缩略图。
- `decodeRGBA` 无 EXIF 方向处理（CGImageSource 默认不应用 orientation）——若帧带方向标记会横躺。

### B9. 交互层与 RFC §5.5 的偏差
- **惯性阻尼缺失**：RFC 承诺 CADisplayLink 平滑惯性衰减，`OrbitCameraController` 无 velocity/damping 状态。
- `OrbitCameraController` 未标 `@MainActor`（RFC §6.2 要求严格 @MainActor）。
- MeshBVH 是中点分裂（median split），RFC 说 SAH——注释诚实，口径不符。
- `zoom()` 的 focalOffset 用 `aspect` 无 `max(aspect, 0.2)` 保护，与 `rayForNormalizedScreen` 不一致。

### B10. 法向计算留在 CPU
- `computeSmoothedCameraNormals` 纯 CPU 双重循环（518×392×9 邻域 ≈ 2M 次/帧），RFC §5.3.2 说在 Metal 里做。采集期每帧都是负担。

### B11. 相机背景用 BT.601 full-range 公式
- ARKit capturedImage 通常是 video-range（16–235）。full-range 解码会导致黑位偏移、对比度轻微压缩。需确认数据范围并按 range 选择系数。

### B12. 实时网格 45k 三角形硬截断
- `updateUnifiedMesh` 按索引顺序 `maxTris = min(triCount, 45_000)` 截断——空间上可能整块区域静默消失，且无日志。

### B13. project.yml 残留与 R6 矛盾
- 仍保留 `BGTaskSchedulerPermittedIdentifiers` + `UIBackgroundModes: processing`——RFC 已废弃「后台跑 Metal」。
- Info.plist 声明了后台模式却没有对应实现，审核时反而有风险。

### B14. LiDAR 快通道未见接入证据
- RFC §5.1.1/§7.1 Phase 5 承诺 LiDAR 机型走 ARMeshAnchor/.smoothedSceneDepth 统一契约；ARCaptureCoordinator 中未找到接入点（isLiDAR 标志存在，但无 mesh anchor / scene depth 消费代码）。

---

## C. 小问题（口径不一致 / 死代码 / 风格）

1. **Magic number 多处口径不一**（建议集中为常量并统一）：
   - 深度范围：kernel/engine `0.22–7.5` vs solver `0.22–8.0` vs baker `0.15–12.0` vs ZBuffer `0.15–15.0`
   - β 范围：solver `[-0.35, 0.50]` vs OnlineScaleTracker `[-0.45, 0.60]`
   - exposureGain clamp：代码 `0.70–1.45` vs RFC `[0.75, 1.32]`
   - veil alpha 0.38 vs RFC 0.40；Z-buffer targetWidth 640 vs RFC 960×720
2. 死代码：`MetricScaleLockSolver` L311 `_ = dim`；`VoxelChunkStore.lastTouched`；`TSDFParamsGPU.camPosWorld` 传了但 Metal kernel 未使用。
3. `evaluateCrossResidualAndJacobian` L388-389 的 `0.5 * (...) * 2.0` 冗余（等价于中心差分），可读性差。
4. `TSDFParamsGPU` Swift/Metal 手工内存布局无 static_assert 校验（当前恰好一致，但 SIMD3<Float> stride 16 vs Metal float3 align 16 属于脆弱耦合）——GPU/CPU Parity 测试应覆盖这一点。
5. AprilTag 全局锁定：factor 过滤 0.25–4.0 硬编码；`estimatedScaleFactor` 的语义（估/真比值方向）未在注释中写明，α、β 同除的推导依赖该语义，易错。
6. `solveLinearColorHarmonization` 用 `[Int: [Int: SIMD3<Float>]]` 嵌套字典，效率低且难读。
7. `MetricScaleLockSolver` L159-160 像素投影中 `Float(zM)` 精度截断（Double→Float 后再除）。
8. `Int16(clamping:)` 处理 ChunkKey 越界是静默折叠而非拒绝，远处错误点会聚到边界 chunk。
9. chart 打包 `loScale=20`、`members.count<800`、ICM 8 轮等参数全部硬编码且无注释依据。
10. `orbit()` 是纯 Turntable（yaw 固定世界 Y 轴），RFC 说 Arcball/Turntable 混合——越顶后 yaw 自由度退化。
11. Tier B 判定用 `priors.anchors.count`（全部锚点）而非有效锚点数；`count * 6` 等阈值无注释依据。

---

## D. 测试缺口（RFC §7.3 对照）

| RFC 要求 | 现状 |
|---|---|
| MetricScaleLockSolverTests | ✅ 有（已修收敛 bug） |
| MultiViewPhotometricRefinerTests | ✅ 有 CPU 部分 |
| GlobalSurfaceNetsCrackTests | ⚠️ 有但场景太弱（无权重不足/边界 case） |
| **FusionBackendParityTests（GPU vs CPU <1e-4）** | ❌ **缺失，GPU 路径从未执行过** |
| **DecoupledTextureBakerTests** | ❌ **完全缺失**（UV 自交/透射剔除/接缝色差均无验证） |
| **ScaleBarAndAprilTagCalibrationTests** | ❌ 缺失（applyKnownScaleBar 闭环无测试） |
| OrbitAndBVHTests | ✅ 有 |

**最重要的一条：所有 Metal kernel 只通过了 CI 编译检查，运行时正确性零验证。**

---

## E. 值得保留的优点（改代码时不要推倒重来）

- 卫生指标好：无 `try!`/`as!`/`fatalError`、无 TODO 残留；文件头 RFC/评审条目可追溯。
- LM 解析雅可比含重投影视差梯度链式推导，质量扎实，且有解析 vs 数值校验测试。
- Z-buffer 用 1/z 正确插值；遮挡容差公式与 RFC 一致。
- GlobalCellKey 全局键控 Surface Nets、沿射线 SDF、深度自适应截断、高置信低权雕刻——RFC 硬核算法项基本按图施工。
- Schema v1 向后兼容有测试；FeatureFlags 全量 + legacyV002Fallback 一键回退。
- OnlineScaleTracker 的 P10/P90 分位解耦设计正确。
- 事件驱动 ANE（>5cm / >5° / 静止 2s 节流）与深度缓存落盘符合 RFC §5.1.3。
- OrientedDepthEstimator 四方向转正 + 逆旋转 + fx/fy 独立缩放，逻辑完备。

---

## F. 建议的修复优先级（给执行 agent）

1. **P0**：A1+A2（检查点恢复 + 前后台挂起）——否则 R6 验收项全部落空
2. **P0**：A3+A4+A6（逐纹素遮挡 + 离群剔除 + mask 保护）——纹理质量三项核心，注释与实现必须对齐
3. **P0**：A5（GPU 常驻 buffer + 增量更新，去掉每帧全量拷贝与 waitUntilCompleted）
4. **P1**：D 表三个缺失测试（尤其 GPU/CPU Parity——顺带覆盖 B4 内存布局校验）
5. **P1**：A7 决策（xatlas vs 自研+自交检测）+ A8 dirty 队列竞争
6. **P2**：B 类逐项；C 类可顺手清理
7. **P2**：project.yml 清理 BGTaskScheduler 残留、strict concurrency 升级
