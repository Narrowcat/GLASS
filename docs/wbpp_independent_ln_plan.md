# 独立 GPU LocalNormalization 实施合同

基线：PixInsight 1.9.5 build 1706 / WBPP 3.1.2；审计日期 2026-10-09。本文是实施与验证计划，不是已实现声明。

目标是由 GLASS 自己的 GPU 路径从图像估计 LN 模型、生成参考图并完成归一化。生产调用不能依赖 PixInsight、原生生成的 XNML、预先导出的 PSF 权重或缓存模型。PixInsight 仅用于开发期间的独立对照。CPU 可以做文件 I/O、参数校验和调度；科学计算是否在 GPU 上执行必须如实报告，不能把 CPU 数值回退命名为 GPU。

## 已有能力与缺口

| 部分 | 已确认的依据 | 可复用范围 / 尚缺内容 |
|---|---|---|
| 已有模型的应用 | `wbpp_local_normalization.py`、`wbpp_gpu.py`，原生中间量和最终叠加对照 | 可直接复用系数应用；不能证明模型估计正确 |
| WBPP 参考选择及执行顺序 | 已安装 `BPP-SubframeAnalyzer.js`、`BPP-Processing.js`、`BPP-Operations.js` | 可实现同样的排序、成员选择、预 LN、参考叠加、最终 LN 和失败分支；质量指标必须自己计算 |
| 星检测与 PSF 光度 | 已安装 PCL `StarDetector.cpp`、`PSFEstimator.cpp`、`PSFFit.cpp` | 有可独立重写的公开数学流程；需核对 LN 实际传入的参数、数值精度和拟合失败规则 |
| 星对匹配与稳健尺度 | PCL `PSFScaleEstimator.cpp` | 可独立实现并逐阶段验证；它的可选局部曲面不能未经证明就视为 LN 的 A 场生成器 |
| 背景、掩膜、填补、系数场生成 | LocalNormalization 官方本地文档及已有 XNML | 未找到 LocalNormalization process 的完整估计实现；噪声估计、邻域填补、采样核、平滑及网格生成仍需中间量探针 |
| 当前 resident LN | `resident_cuda.py:_grid_local_norm_coefficients`、`cpp/cuda/local_norm_kernels.cu` | 分块 mean/std 和分段常数应用，与上述算法不同，不作为 WBPP LN 的替代实现 |

`src/glass/gpu/local_norm.py` 当前直接导出 CPU 函数；`engine/local_norm.py` 的 GPU 统计加 CPU 场估计也不是独立 GPU PSF/LN。现有 CUDA 星检测主要是阈值局部极大和候选筛选，不能直接等同 PCL 的多尺度结构检测、局部背景 SNR 与椭圆 PSF 拟合。

## 分步输入、输出与验收合同

以下接口名是建议的内部阶段合同，不表示已有公开 API。每阶段都返回有效状态、失败原因、实际参数、精度和后端；中间量可选导出，供原生 oracle 对照。

1. **选择与合成参考图。** 输入为自行完成测量、筛选和配准的图像、指标与有效域。按 WBPP 配置排序：PSFSignalWeight / PSFSNR 降序，Mstar / median 升序，星数降序。单帧模式取最优；其他模式在有效帧数至少 3 时取 `max(3, min(maxIntegratedFrames, floor(n/3)))`，计数排除已有 `__integrated__` 项。并列排序和非有限指标需固定实测规则。先把候选帧对最优帧估计 LN，再合成参考。该合成是 Average、输出 AdditiveWithScaling、拒绝 LocalRejectionNormalization、PSFSignalWeight、低端 range=0、minWeight=0；不能换成简单中值，也不能直接使用配准参考图。候选 LN 任一失败/缺失或参考叠加失败时，WBPP 回退最优单帧，必须记录原因。
2. **`detect_stars_gpu`。** 对参考和目标独立生成结构图、连通结构、局部背景/离散度、SNR、重心、边界框、峰值和候选目录。按 PCL 独立实现热像素滤波、多尺度背景移除、形态学、噪声门槛、自动最小结构面积、饱和与聚集源控制；并保存各步掩膜。LN 背景处理的 hot-pixel/noise 参数与 PSF 检测同名参数是两套控制，不能合并。最优星数量限制必须沿用确定的排序与截断次序。
3. **`fit_psf_catalog_gpu`。** 输入结构目录和原始像素，输出每颗星的拟合类型、背景 B、振幅、中心、轴长/角度/形状、误差、光度和失败状态。PCL 会扩展采样框直到中值基本稳定；椭圆 PSF 拟合与模型选择不是二阶矩 FWHM。当前公开实现先以 median/MAD 截去高端样本来估计背景，拟合约束和收敛条件也要进入合同。光度区分整采样框正背景以上的 `flux` 与 PSF 孔径内的 `signal`：后者使用源像素的正背景残差，孔径轴半径为 `FWTM_radius * fitted_axis * growth + 1`。不能用拟合峰值、无限域模型积分或固定方框求和替代。误差使用两端各 10% Winsorized 的绝对残差均值；拟合重心、近重复和无显著信号的淘汰次序需保留。
4. **`estimate_relative_scale_gpu`。** 输入参考/目标 PSF 目录，输出配对 ID、坐标、信号比、保留掩膜、尺度和离散度。公开 helper 在容差方框内选最近匹配，先用拟合中心，不足时重试重心；并非已证明的一对一全局指派。比例方向是 `reference.signal / target.signal`。采用三阶段 Robust Chauvenet：median/稳健线拟合离散度、median/68.3% 绝对偏差分位、mean/sample std；含有限样本修正及逐端删除规则。用 golden 样本固定每阶段的候选和淘汰顺序，不能改成一次 sigma clipping。helper 的默认值只是库默认值，LN 的实际配置须单独验证。
5. **`estimate_background_pair_gpu`。** 输入配准图、有效域、相对尺度和两套背景拒绝参数，输出参考/目标背景场、填补后的工作图、拒绝掩膜、采样坐标/值/支持数。官方文档明确：低于或等于 lowClipping、高于或等于 highClipping 的样本用邻域统计估计替换；热像素中值处理、可选 Gaussian 降噪、相对于局部背景噪声的异常检测参与模型生成。准确的噪声统计、填补次序、掩膜扩张、空洞/边缘处理、背景采样及平滑未证实，必须先取得中间量，不能暂用格子均值或 std 冒充。候选参考预 LN 开启 referenceRejection；最终逐帧 LN 沿用 native process 的有效设置，不能把两个阶段共用一个隐含开关。
6. **`build_ln_model_gpu`。** 输入以上中间量，输出自有 A/B Float32 系数矩阵、bias、global scale/location、relative-scale 元数据、参考几何、requested/effective scale 和有效标记。公开 PSF helper 的可选局部模型对保留比值减去全局尺度后，做 SurfaceSimplifier 和平滑薄板曲面；这仅为待验证实现候选，未证明 LN 如何启用、采样或合并该曲面。A/B 与背景场的组合、bias/global 估计、局部尺度修正、矩阵节点位置、预滤波/降采样和失效判定均须由探针锁定。星数不足或失败不能悄悄生成 identity LN；区分参考构建回退与最终帧模型失效/排除。
7. **应用与叠加。** 用自有模型调用已验证 CUDA LN 应用，随后沿用已验证的拒绝归一化、GESD 和加权平均。模型生成阶段不提前把 raw=0 填补结果写回科学图像；原始零值哨兵、输出与拒绝归一化、整行拒绝平移和最终范围缩放仍由 integration 层处理。

PSFFlux 与 MultiscaleAnalysis 是两条不同的尺度估计分支。后者用 wavelet/morphology 提取共同显著结构后估计尺度，不能成为前者失败时未经用户参数授权的自动替换。优先完成实际 WBPP 默认 PSF 分支；尚未实现的选项显式拒绝，并继续追踪完整参数覆盖。

## 优先消除的证据缺口

| 待确认问题 | 最小原生开发探针及需要保存的数据 |
|---|---|
| PSF 目录、参数绑定和光度 | 单星/多星已知 Gaussian 与 Moffat，改变 FWHM、椭率、亚像素中心、背景、饱和与混叠；比较检测目录、采样框、拟合参数、signal/flux、失效原因和有效配对。先建立独立 PCL helper oracle，再确认原生 LN 调用绑定 |
| 全局尺度和局部尺度修正 | 固定背景只改变星通量，再固定星通量只改背景；加入空间变化的通量梯度；分别开关 localScaleCorrection。保存 relative scale、局部修正模型和 A/B，确认恒定/空间变化分量如何组合 |
| 背景与异常填补 | 平面/曲面背景、无星场、星云结构，逐个加入热/冷点、卫星线、饱和块、零边框；单独切换拒绝及滤波参数，导出背景和拒绝图。文档规定这些图只在 **view execution** 输出，global execution 会忽略输出请求 |
| scale 和矩阵几何 | 扫描档位交界前后与非整齐图幅，记录 requested/effective scale、矩阵形状及节点响应。已知档位为 32、64、128、192、256、384、512、768、1024、1536、2048、3072、4096、6144、8192；舍入策略未确认。实际请求 1605 → 1536，9600×6422 图的矩阵是 50×33，不能把 scale 当节点间距 |
| bias/global、空数据与失效 | 给相同星场添加可控常量、负背景、pedestal、全零/无星/过少星及局部空洞；区分内部工作图填补、模型有效性与最终输出，保存 process 实际参数和 XNML 元数据 |
| 参考图生成 | 3、8、9、14、15 帧及并列分数，验证成员、初次 LN、参考合成的每种拒绝方法、失败回退；使用自产质量指标和权重，不导入 native 指标作为运行输入 |

上述探针是下一轮取证任务；本次计划审计没有运行 PI 或重 GPU 工作。探针尽量小，重数据继续放真实 C 盘。原生输出及 helper oracle 只进入开发证据目录，生产模型和缓存必须记录 `producer=glass`、图像内容摘要、阶段版本、参数和上游来源；未知或 native 来源不能通过独立模式校验。

## GPU 实施顺序与完成门槛

先建立星检测 → PSF 拟合 → 配对 → 稳健尺度的可注入数学参考和小型 golden 数据，再分别实现 CUDA；该模块应与测量/权重阶段共享星光度基础，避免 LN 与测量使用两套不相容的 PSF。每星拟合适合独立线程块，目录排序/配对/稳健裁剪及曲面求解也需明确 GPU 实现和确定的归约次序。独立 CPU 参考只作开发验证，不能静默进入生产 GPU 路径。

同时完成上表背景与系数场探针，得到明确合同再实现背景估计、曲面/网格生成；随后接通两次 LN 和参考合成，最后验证完整 raw→master。只实现某一数学候选时应标记 `candidate`，不得把“可运行”或最终图高相关性升级为“WBPP 等价”。阶段验收首先比较目录/匹配/掩膜/系数场，再比较归一化样本和最终拒绝图，避免下游抵消掩盖上游错误。

最终独立验收必须在 PixInsight 不可用、无 native XNML/指标缓存的环境中，从原始素材通过 JSON CLI 和 Python API 完成；运行报告列出每个科学阶段的真实后端、模型自产证据、支持参数与尚未证实的边界。实际默认参数的逐阶段对照通过后，再逐项扩展 GUI 分支；不能以缩小参数表掩盖缺失功能。

## 已验证应用层的复用边界

`WBPPNormalizationData` 与 `wbpp_gpu.apply_ln(..., arithmetic="imageintegration")` 已处理连续 B-spline 坐标/边界、Float32 系数、Float64 插值、明确的 FMA/累加次序，以及 bias/global 合并。独立模型应直接构造对应数据对象，无须先经过原生 XNML。`RelativeScaleFactors` 是元数据，不能再次乘入已经含尺度的 A 场。模型生成、系数网格生成与应用插值是不同步骤，应用正确不代表网格估计正确。

既有实证包括 327,680 个强边界模型样本、82,046 个非恒定 A/bias/global/非整齐几何样本，以及真实 61,651,200 像素模型应用。193 帧最终 replay 的主图与低/高拒绝图也各 61,651,200 像素全位一致，见 `C:/wbpp195_benchmark_20261008/evidence/full_prepared_replay_v3_comparison.json`。这些使用原生提供的配准图、模型和权重，验证的是**模型应用及叠加**，不作为独立估计器完成证据。具体数值语义与可复用测试见 [wbpp_local_normalization_parity.md](wbpp_local_normalization_parity.md) 和 [wbpp_integration_parity.md](wbpp_integration_parity.md)。

## 本地审计定位

- WBPP：`C:/Program Files/PixInsight/src/scripts/BatchPreprocessing/BPP-SubframeAnalyzer.js:671`；`BPP-Processing.js:500`、`:690`；`BPP-Operations.js:2386`。
- PCL 2.11.0（源码发布日期 2026-09-27）：`C:/Program Files/PixInsight/src/pcl/StarDetector.cpp:98`、`:550`；`PSFEstimator.cpp:52`、`:136`；`PSFFit.cpp:685`、`:709`、`:823`、`:1220`；`PSFScaleEstimator.cpp:110`、`:201`、`:251`。按公开数学独立实现，不复制供应商实现进产品。
- 过程文档：`C:/Program Files/PixInsight/doc/tools/LocalNormalization/LocalNormalization.html`，§3.2、§3.4、§3.5、§3.6。`LocalNormalizationData.cpp/.h` 是模型容器与应用代码，不是模型估计器。
- 当前替代路径：`src/glass/engine/resident_cuda.py:2009`、`src/glass/engine/local_norm.py:80`、`src/glass/gpu/local_norm.py:3`、`cpp/cuda/local_norm_kernels.cu:30`、`cpp/cuda/star_detect_kernels.cu:5`。
