# 独立 GPU 测量与配准：实现拆分

2026-10-09 只读核对代码、安装源码与现有实测证据。目标是运行时不依赖 PixInsight 的独立 GPU 管线；原生辅助版是过渡和验收参照。以下不涉及改动现有 dirty resident 文件，也未启动 PI/GPU 重任务。

## 当前实现差异

| 环节 | 实际 GLASS 代码 | WBPP 基线及处置 |
|---|---|---|
| 测量输入 | `resident_reference_scout.py:18` 默认最多 64 帧、原始光场中心 768 像素裁剪、步长 8；不是全幅校准图 | 必须切到全部校准光场，保持 normalized Float32、pedestal 处理和真实校准分组；稀疏 scout 仅能用于性能估计 |
| 星点与形态 | `star_detect_kernels.cu:236,650` 为局部极大值、网格 top-k/NMS、正背景残差加权质心；scout CUDA 分支的 FWHM/偏心率是 `None` | SS 配置为完整结构检测、椭圆 Moffat4、最多 8000 PSF 拟合。现 CPU `star_detect.py` 的二阶矩高斯 FWHM 也不是其替代；需新实现 |
| 信号/噪声/权重 | `combined_quality_weight` 是自定义乘积；`wbpp_measurements.py` 只导入原生结果和计算公开 PSFSW 公式 | 需产生真实 totalFlux/totalMeanFlux/M*/N*/sigmaN；仅有权重公式不能从像素得到权重。自动参考排序规则可复用 |
| 星表匹配 | `registration_kernels.cu:781,1237,1529` 为三角形描述符、4 参数 similarity、互为最近邻与 similarity 重拟合 | 基线是五边形、每星 20 描述符、RANSAC tolerance 1.9/maxIterations 2000、homography。需新增匹配/鲁棒投影求解；不能只把最终矩阵扩成 3×3 |
| 重采样 | resident `warp_kernels.cu:388` 已支持投影分母，但为 Float32 普通 Lanczos、内边框裁去 2/3 像素，clamp 是局部 min/max 扩展 | 需另建 PCL 分支：Float64 坐标/FMA、4097 节点 LUT、矩修正、负贡献去振铃、镜像支持、域外零、输出 [0,1]。可直接依据已有 **CPU** `wbpp_resampling.py` 移植并验收 |
| 失败与筛选 | resident 自动门限为至少 4 inliers，可选 RMS；reference scout 按主导方向和自定义分数挑选 | 不能以当前 193/7 恰好一致代替失效规则匹配。保留原生失败样本，逐个确认触发原因 |

一个必须拆开的依赖：最终 II 的 PSF 权重复用了 **ImageCalibration 写出的信号/噪声属性**；SS 的形态/星数来自另一条测量链。首帧原生 IC `PCL:Signal:PSFCounts=2599`，SS `numberOfStars=2560`。IC 配置 `maxStars=24576`；SS `maxPSFFits=8000`。因此不能用一个截断星表同时冒充校准信号估计和 SS 测量。检测底层可共享，配置、拟合数量、缓存复用与输出必须分开。

## 按依赖实施与验收

1. **先移植已知重采样数学到 CUDA。** 输入为直接传入的 H 和图像，输出 registered 图及域掩膜；复用 GPU 内存/流和矩阵分派基础设施，重写插值数值内核。用现有 48 个 PCL 标准值和 35 个真实区域验收。现 CPU 对 143,360 像素仍有 1 ULP/近零差异，需明确记录并进一步消除，不能声称其已经全图逐位一致。
2. **建立完整图像结构检测内核。** 按安装 `StarDetector.cpp` 分拆热像素中值、Gaussian 高通/截断/重标定、形态学、à trous k-sigma 阈值、连通结构、局部背景/峰值/形状筛选。旧网格 top-k 可复用容量管理、压紧和稳定排序部件；不能复用其输出作为最终星表。验收逐像素结构图、候选集合、坐标、排序、边界和饱和/双星剔除。
3. **实现共享 PSF/背景估计器，再分别接 IC 与 SS。** 先有可检查 CPU 参考，再 CUDA 化椭圆 Moffat4 的解析 Jacobian/Levenberg–Marquardt、采样区域增长、拟合终止/拒绝、通量孔径；补充 PSFSignalEstimator 的均值通量 Robust Chauvenet Winsorization、稳定求和、加速多尺度中值背景残差、M* 中位数、N* 的 Sn 估计和 sigmaN 噪声分支。分别核对每颗星和全帧标量；已有 200 帧缓存只够核对全帧结果。
4. **新增五边形匹配与投影拟合。** 从统一星表生成描述符，锁定归一化/顶点排序/邻域/容差，再锁定 RANSAC 抽样与评分、多轮 inlier 更新、H 归一化及拒绝条件。当前 similarity CUDA 可作调试初值和对照，不能承担等价分支。对照原生 XDRZ 的 H、配对残差与注册图；同图可对齐不是矩阵算法匹配证据。
5. **接回独立流水线。** 校准图→独立 IC/SS 测量→分组筛选/参考选择→独立 H→GPU 重采样→独立 LN 估计→已有 GPU LN/GESD/加权。原生 XISF 属性、缓存、XDRZ 仅保留为开发验收输入；独立运行不得暗中读取它们或启动 PI。LN 模型估计是本文件范围外的另一个关键阻断。

## 证据充分度与真正阻断

- **现在可实现、原生证据较充分：** 固定 Lanczos3 重采样分支；`select_registration_reference`、`select_ln_reference` 的脚本规则和 PSFSW 公式。前者尚需 CUDA 版本，后两者可在主机调度执行，不意味着重计算在 CPU。
- **数学源码可读，但缺中间量对照：** 安装 PCL 的 `StarDetector.cpp`、`PSFFit.cpp`、`PSFEstimator.cpp`、`PSFSignalEstimator.cpp`；2026 PSFFit 使用解析 Jacobian，不能把旧版 MINPACK/有限差分实现直接当作当前等价版。需先得到星表、PSF 参数、残差/噪声分支的标准输出，避免最终标量接近却输入星集不同。
- **当前最强阻断：** StarAlignment 五边形描述符与 RANSAC/精化的实际控制流程没有被现有日志或 H 唯一确定；现模块源码树中缺该 process 实现。需要原生小型几何探针、可获得版本源码对照或二进制分析来确定，而不能凭 `polygonSides=5` 任选五边形匹配器。SubframeSelector 的属性复用/截尾统计与当前版本默认值也需过程级核验。
- **尚无覆盖：** 其他 `Auto` 插值选择、畸变样条、mosaic、CFA/RGB、旋转/缩放极值和所有 GUI 分支。基线无畸变的 mono 用例完成前不把这些标为支持。

具体证据入口：`docs/wbpp_resampling_parity.md`、`docs/wbpp_measurements.md`；C 盘 `evidence/wbpp_native_measurements.json`、`wbpp_native_integration_weights.json`、`pcl_lanczos_probe/`；原生日志 `wbpp/logs/20261008134030.log:3555` 与对应 ProcessContainer 的 SS 参数。独立版验收首先要求在不提供原生中间产物、不存在可用 PI 可执行文件的环境中完成同一原始素材请求，再分别报告阶段数值误差及最后三张叠加/剔除图的差异。
