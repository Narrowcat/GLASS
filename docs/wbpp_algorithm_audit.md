# WBPP 3.1.2 / GLASS 步骤与算法差异审计

审计日期：2026-10-08。基线：本机 PixInsight 1.9.5 build 1706 / WBPP 3.1.2；GLASS 0.2.0a1 的已保存 CUDA resident 实测。本文是源代码和运行证据审计，不是兼容性认证，也不表示下述差异已经修复。

**最初审计的两条流水线不具备步骤级等价性。差异从输入分组和校准主帧就开始，并非只缺一个更好的 LocalNormalization。** “260 张输入、193 张参与最后叠加”和成品相关系数不能证明执行了同样的工作。

本轮已完成的修正：新增显式 `wbpp-3.1.2` 单色 PRE 分组路径，并在 C 盘完整重跑 200 张，实际使用 bias/dark/flat 各 20 张、193 张参与叠加，耗时 94.437 秒。默认 `mono-fits-v1` 保留旧数值路径，方便旧任务复现；新分组路径不表示其它算法已匹配。以下矩阵保留原始实测的差异证据。

同时修复 resident 平场摘要虚报 `per_flat` 的问题，记录实际 `master_after_stack`、真实归一化系数和源 ID；新增执行清单与步骤审计 JSON。统一接口目录包含 197 个已核查的 WBPP automation 字段，GLASS 仅接收已实现的精确映射，暂不支持的算法参数明确拒绝。详见 [统一参数接口](wbpp_shared_parameters.md)、[分组范围](wbpp_grouping.md) 和 [外部调用说明](agent_api.md)。

## 0.2.0a2 的执行路径与验证范围

新增 `wbpp-run` / `glass.api.run_wbpp_job` 原生辅助路径。它通过本机 WBPP 完成校准、像素修正、pedestal、测量、差帧筛选、配准和 LN 模型估计，再由独立 GLASS CUDA 模块执行 LN 应用、GESD 和 PSF 加权叠加。它保留实际流程、输入成员、原生模型和权重证据；旧 resident 路径仍是下面历史差异矩阵描述的独立实现，不能混称已经修复。

- 原生辅助接口已完成 9 张 2048×2048 light 与各 3 张校准帧的完整执行；其 master、低/高拒绝图与同一准备结果的原生 ImageIntegration 全图逐位一致（各 4,194,304 像素）。
- 独立 NumPy/CUDA 实现已包含校准与平场位置统计、pedestal、连续 XNML 应用、原生 GESD/Sn Winsorized 规则、PSF 权重读取以及 homography/Lanczos3 参考重采样。各自验证边界见对应 `wbpp_*_parity.md`。
- 已修复 LN 原生融合舍入、完整图像行的拒绝归一化偏移，以及原生 Student-t/CDF 的收敛条件。193 张真实输入的完整重放，主图和低／高拒绝图各 61,651,200 像素，全部逐位一致；没有拟合几何或亮度，没有排除边缘。独立从原始 260 个文件启动的完整 API 任务也成功，新生成结果再次与对应原生最终叠加的三张全图逐位一致。证据为 `evidence/full_prepared_replay_v3_comparison.json` 与 `evidence/hybrid_api_full_v1_comparison.json`（位于本轮 C 盘证据目录）。
- 独立 PSF 测量、LN 模型估计和星点匹配尚未替换为等价实现；完整界面、任意参数组合、所有可选流程也未获得等价认证。新路径显式拒绝不支持的设置。

接口、依赖与边界见 [原生辅助流程](wbpp_native_assisted.md) 和 [可执行数值阶段](wbpp_executable_stages.md)。

## 证据与判断边界

- WBPP 调度、参数映射和分组依据来自用户授权检查的已安装 JavaScript；没有把供应商实现复制进 GLASS。
- 执行参数与实际帧数依据两份日志：第一次运行建立校准产物，第二次复用这些产物并完成配准、LN 和叠加。
- GLASS 的实际执行以 `resident_artifacts.json`、`resident_calibration_contract.json`、`frame_quality.json`、`integration_results.json` 为准；通用 CPU 路径有某个功能不代表这次 resident 路径执行过。
- WBPP 脚本主要调用 PixInsight 二进制处理模块。可以确定“调用什么、传什么、先后顺序”，但不能凭参数名宣称掌握二进制模块的完整估计器、边界条件或浮点行为。
- 下文“未匹配”指有正面证据显示不同；“未知”指尚未得到足够算法证据；“可选未覆盖”指此次关闭/不适用但完整接口必须处理。

证据路径简写：

| 简写 | 路径 |
|---|---|
| `WB/` | `C:/Program Files/PixInsight/src/scripts/BatchPreprocessing/` |
| `PI/` | `C:/Program Files/PixInsight/` |
| `G/` | `C:/Users/ljs/WORK/astro/gpuwbpp/` |
| `R/` | `C:/wbpp195_benchmark_20261008/glass/run/` |
| `L1` | `C:/wbpp195_benchmark_20261008/wbpp/logs/20261008132740.log` |
| `L2` | `C:/wbpp195_benchmark_20261008/wbpp/logs/20261008134030.log` |

文件与行号均指本次审计时的本地文件。后续版本应通过版本号和源码指纹重新核对，而不是将行号作为永久接口。

## 已执行的步骤匹配矩阵

| 顺序 / 步骤 | WBPP 实际行为与证据 | GLASS 实际行为与证据 | 判定与必修项 |
|---|---|---|---|
| 1. 输入分组 | 区分 PRE/POST；类型、binning、尺寸及类型相关的滤镜/CFA/曝光容差，再应用配置的分组关键词。POST 且配准启用时允许源尺寸不同。`WB/BPP-FrameGroup.js:1201`、`WB/BPP-StackEngine.js:378`。本组每类校准 20 张。 | 按类型、滤镜、曝光、gain、offset、**精确温度浮点数**、binning、尺寸分桶。`G/src/glass/planner/grouping.py:14`；`R/processing_plan.json#/groups`。 | **未匹配，P0。** 必须统一关键词、曝光容差、PRE/POST 和温度策略。不能仅统一路径列表。 |
| 2. 校准组匹配 | 按兼容关键词、尺寸、binning 选 bias；dark 选择最接近曝光，并结合关键词匹配数；flat 还检查 filter/CFA。存在明确 override / forceNoDark / forceNoFlat。`WB/BPP-CalibrationMatcher.js:106,176,347,433`。 | sensor 条件相同后 bias/flat 取第一个候选；dark 优先精确曝光，否则取首个候选；匹配时不检查温度。`G/src/glass/planner/matching.py:10,19,24,30`。 | **未匹配，P0。** 分桶用了温度、匹配却忽略温度，造成校准帧丢在未选组；需要逐帧归属表及歧义报错。 |
| 3. Master bias 输入 | 20 张，`L1:262`；无输出归一化、无拒绝归一化、等权 WinsorizedSigmaClip，`L1:51,64`。 | 实际 **6 张**，`R/resident_calibration_contract.json#/outputs/0/bias_count`；median/IQR Winsorized，3/3 sigma、一次迭代。`R/resident_artifacts.json#/policy`。 | **未匹配。** 先修输入集合；同名 Winsorized 的内部统计量仍需单独验证。 |
| 4. Master dark 输入与 bias 语义 | 20 张 raw dark，`L1:593`。WBPP 不预先校准 dark 组；使用时根据是否 dark optimization 决定是否需要 bias。`WB/BPP-CalibrationMatcher.js:119,137`。 | 实际 **11 张**，master 保留 bias；`G/src/glass/engine/resident_cuda.py:7016`。 | **部分结构相同，输入未匹配。** 本例都是 bias-inclusive dark；这不代表 optimization / mismatch exposure 分支相同。 |
| 5. 单张 flat 校准 | 先对各张 flat 做 ImageCalibration，后叠加。此例使用 master bias，无可用匹配 flat-dark。`WB/BPP-Pipeline.js:399`；`L1:697` 起的 IC 实例。 | resident 路径对 raw flat **先叠加**，再从 master flat 减 bias。`G/src/glass/engine/resident_cuda.py:7027,7042,6848`。 | **未匹配，P0。** 顺序必须改变；像素剔除是非线性的，不能用“减 bias 与平均可交换”论证等价。 |
| 6. Master flat 归一化与剔除 | 20 张，Multiplicative 输出归一化、EqualizeFluxes 拒绝归一化、GESD。`L1:1131,1132,1133,1347`。 | 实际 **4 张**；raw flat Winsorized 叠完后减 bias，除以 master median；最后下限钳制到 0.05。`R/resident_master_cache.json`；`G/src/glass/engine/resident_cuda.py:6848`。 | **未匹配，P0。** 需要逐 flat 标度、拒绝空间和主 flat 标度的独立产物。 |
| 7. light bias/dark 扣除 | 本例无独立 master bias，直接减 bias-inclusive 600s dark；`L2:22,57,59`。未启用 optimizeDarks。 | 本例同曝光比例为 1，减 bias-inclusive dark；一般路径会按 light/dark 曝光比缩放。`G/cpp/src/native_bindings.cpp:17156`、`G/cpp/cuda/calibration_kernels.cu:25`。 | **本例算式部分对应。** 曝光比缩放不等于 PI dark optimization；独立参数名与能力声明是必需的。 |
| 8. light flat 校正 | PI 使用 flatScaleClippingFactor=0.05，并采用模块的 flat 尺度估计。`WB/BPP-Processing.js:1931`；IC 日志。 | 除以已经归一化且 floored 的 master flat，分母最小 0.05。`G/cpp/cuda/calibration_kernels.cu:34`。 | **未证明对应。** `flatScaleClippingFactor` 是尺度估计参数，不能直接映射成逐像素 `flat_floor`。 |
| 9. 校准内置高像素修复 | `IC.cosmeticCorrectionHigh=true`、highSigma=10、kernelRadius=1；日志确实出现执行。`L1:1486,1547,1590`；设置来源 `WB/BPP-Processing.js:1958`。 | cosmetic policy 为 false，实际 source-DQ invalid 样本计数为 0。`R/resident_artifacts.json#/policy`、`R/resident_source_dq_execution.json`。 | **缺失步骤，P0。** 不可只看单独 CosmeticCorrection 是否关闭就判定 WBPP 未做像素修复。 |
| 10. 自动输出 pedestal | Auto，limit=0.00010；正常光帧日志可见实际加 1 DN。`L2:92`；`L1:1592`。 | 固定 pedestal=0.0；`R/resident_artifacts.json#/policy`。 | **未匹配，P0。** 需要按帧记录自动值、单位、加值顺序及输出属性；LN 对 pedestal 有后续依赖。 |
| 11. 校准后测量 | SubframeSelector 接收每个 active item 的当前（本例已校准）文件；测 FWHM/eccentricity、PSF Signal Weight/PSFSNR、SNR、median/MAD/Mstar 等。`WB/BPP-SubframeAnalyzer.js:400,486`；`WB/BPP-Pipeline.js:563`。 | reference scout 测 **64/200 张 raw light**；中心 768×768 区域按 stride=8 采样成 96×96。本次 CUDA scout 与 CPU guard 不一致后使用 CPU 结果。`R/frame_quality.json`；`G/src/glass/engine/resident_reference_scout.py:127,278,314,354`。 | **未匹配，P0。** 参考侦察不是全量校准后质量测量。需要分离这两个步骤和结果名称。 |
| 12. 差帧筛选 | 在配准之前，按所选权重除以组内最大值，再与 minWeight 比较；`WB/BPP-Operations.js:1535,1584`。首次 0.05 筛掉 193 张，重试设为 0。 | 本次主要在配准/配准质量门中将 7 张权重归零，没有 PSF 权重筛选的同等前置阶段。`R/resident_frame_masks.json`。 | **未匹配。** 最终同排 7 张不等于选择策略等价，尤其不能据此验证首轮异常权重。 |
| 13. 配准参考选择 | 成功重试手动选择校准 LIGHT_H_0001；`L2:3551`。自动模式由测量/可选 WCS 分支选择。 | raw scout 偏好主 PIERSIDE/rotation，再星数/样本质量排序；选 F000225，即 LIGHT_H_0165。`R/frame_quality.json`；`G/src/glass/engine/resident_reference_scout.py:881`。 | **未匹配。** A/B 应固定同一个外部参考及输出几何。参考不同会给最终比较再引入一次重采样。 |
| 14. 星点检测与匹配 | StarAlignment，structureLayers=5；本次 **五边形**（useTriangles=false、polygonSides=5）、RANSAC tolerance=1.9。`L2:3555,3583,3592`；`WB/BPP-Operations.js:1937`。 | resident grid-top-NMS，8×8 网格、max candidates=64，三角形 descriptor，similarity 模型，centroid refine。`R/resident_artifacts.json#/artifacts/0/resident_registration`。 | **未匹配。** 检测器、匹配描述符、几何自由度与失败门均应分开测试；same success count 不足以证明一致。 |
| 15. 重采样 | StarAlignment Auto、clampingThreshold=0.30；`L2:3616`。Auto 最终选择哪个插值器仍需模块/输出证据，不能从名字假定。 | Lanczos3，clamp=-1，日志标记 unclamped_specialized；`R/resident_artifacts.json#/artifacts/0/resident_registration`。 | **未匹配/Auto 内部未知。** 核、负瓣限制、边界、像素中心和有效覆盖都需要一一固定。 |
| 16. LN 候选选取 | 从 193 张有效帧按 PSFSignalWeight 排序，最多 20，且数量限制为 floor(N/3)、至少 3；不足 3 回退单张。`WB/BPP-SubframeAnalyzer.js:671,711`；`L2:14058`。 | 直接复用配准单张参考 F000225，没有候选合成阶段。`R/local_norm_results.json`。 | **缺失子流程，P0。** LN reference selection 必须与 registration reference selection 分开。 |
| 17. LN 参考预归一化 | 先用最好一张 LIGHT_H_0135 对 20 张候选运行 LN，referenceRejection=true。`WB/BPP-Processing.js:528`；`L2:14063`。 | 无此独立阶段。 | **缺失子流程，P0。** 必须输出候选 LN 数据及有效/失败状态，不能只“先叠 20 张”。 |
| 18. LN 参考叠加 | Average；**AdditiveWithScaling 输出归一化**；**LocalRejectionNormalization 拒绝归一化**；PSFSignalWeight、GESD、range low=0、minWeight=0。`WB/BPP-Processing.js:683`；`L2:14501,14514,14516`。 | 无此独立阶段。 | **缺失子流程，P0。** 特别要独立表达输出归一化和拒绝归一化，不能共用一个 `normalization` 开关。 |
| 19. 全量 LN 模型估计 | 使用合成参考，scale=1605px（短边6422 / UI grid size4）；PSFSignal scale、背景采样32、referenceRejection=false、target threshold3.2、hot filter2、PSF minSNR40/maxStars24576/typeAuto 等。`WB/BPP-Operations.js:2386`；`L2:15064`。 | 256×256 网格，计算配对像素均值和标准差；scale=reference_std/source_std、offset 对齐均值；无 PSF 星通量模型。`G/src/glass/engine/resident_cuda.py:2009,13375`。 | **算法不同，P0。** `gridSize=4` 不是 `tile_size=4/256`；参数单位与转换必须明确。 |
| 20. LN 系数应用 | PCL LN 数据结构公开描述及实现为 bicubic B-spline 系数场，并有 bias/global normalization 参数。`PI/include/pcl/LocalNormalizationData.h:117,820`。WBPP 通常写 xnml，由 Integration 应用。 | CUDA 直接按 x/tile_width、y/tile_height 选整块常系数，原地改写像素；**没有系数场插值**。`G/cpp/cuda/local_norm_kernels.cu:30`。 | **算法不同，P0。** 除了模型估计，还必须匹配连续系数场、坐标约定和全局参数；现状可能产生格子边界不连续。 |
| 21. LN 无效数据 | 全量 LN 设置 generateInvalidData=true；失败可产生 invalid xnml，由 ImageIntegration 排除对应图。`WB/BPP-Operations.js:2419`。 | 零配对像素会把帧权重归零；单格为空则用单位scale/零offset，低std仅offset。`G/src/glass/engine/resident_cuda.py:2024,13412`。 | **未匹配。** 缺数据、低信号、失败参考、边界与整帧淘汰是独立语义。 |
| 22. 主叠加权重 | PSFSignalWeight；支持 PSFSNR、PSFScaleSNR、SNREstimate、公式 CSV 等。`WB/BPP-Processing.js:888`；`L2:18239`。 | 本次等权1，7张为0；现有 optional simple_snr 也是本项目自定义统计，不能冒称 PSF 权重。`R/integration_results.json#/frame_weights`；`G/src/glass/engine/resident_cuda.py:2060,13179`。 | **未匹配，P0。** 权重结果和用于权重的测量需可导出、可注入、可逐帧比对。 |
| 23. 主叠加输出/拒绝归一化 | 两者分别为 LocalNormalization / LocalRejectionNormalization。使用 LN 时**不减 pedestal**，因为 LN 在带 pedestal 数据上计算。`WB/BPP-Processing.js:923`；`L2:18252`。 | 提前原地应用单一 grid-LN 结果，拒绝和输出都消费该变换后堆栈；没有对应的两个独立归一化策略。 | **未匹配，P0。** 必须建两套语义明确的数据变换，尤其参考叠加的两者并不相同。 |
| 24. 像素剔除选择与参数 | 本次 GESD，outliers fraction0.30、alpha0.05；Auto按帧数/类型：≤6 percentile，≤14或bias/dark用winsorized，其余GESD。`WB/BPP-FrameGroup.js:1411`；`L2:18253`。 | median/IQR Winsorized，3/3sigma，一次；min samples3、max_reject_fraction=0.015；CUDA/CPU parity 指 GLASS 自己的 CPU 基线。`R/integration_results.json#/rejection_semantics`。 | **算法不同，P0。** 不可将 sigma 映射成 alpha，亦不可把 CPU parity 标签解读为 WBPP parity。 |
| 25. 剔除保护语义 | GESD max outliers fraction 是 GESD 的模型参数；没有证据支持与 GLASS guard 同义。 | 若候选剔除使保留样本少于3，或剔除比例超过1.5%，**撤销该像素全部 sigma 剔除**；并非“最多剔除1.5%”。`G/cpp/cuda/integration_kernels.cu:2353,2744`。 | **算法不同。** 必须记录候选拒绝数、最终拒绝数、guard回退标志；高污染测试不可遗漏。 |
| 26. 范围剪裁与无数据 | light rangeClipLow=true、rangeLow=0，rangeClipHigh=false；主图超范围结果 truncate=false。`WB/BPP-Processing.js:907`。 | 已检查的 resident hardened 内核仅按帧权重和 finite 过滤输入，并无对应 low=0 range test；允许有限负值参与。`G/cpp/cuda/integration_kernels.cu:2416`。 | **未匹配。** 范围拒绝与 sigma 拒绝须分开，warp无覆盖与真实零像素亦不能混用。 |
| 27. 输出、映射和可恢复状态 | calibrated/registered XISF、XNML、XDRZ、master/rejection maps、逐process缓存及日志。 | FITS master、coverage/weight/rejection/DQ maps、JSON 状态；resident中间图默认不逐帧落盘。 | **部分功能同类，接口不统一。** 缓存键须包含完整有效参数；审计模式应支持同阶段产物导出，性能模式可保留GPU驻留。 |

## 校准帧数量错误的具体追踪

`R/processing_plan.json` 中的温度分桶如下；WBPP 同一素材每类全部 20 张参与主帧建立（见 `L1:262,593,1347`）。

| 类型 | GLASS 桶温度与张数 | 本次实际被选中 |
|---|---|---|
| bias | -19.5:6；-19.6:5；-19.7:3；-19.8:3；-19.9:3 | -19.5，6张 |
| dark | -19.9:11；-20.0:9 | -19.9，11张 |
| flat | -20.0:4；-20.1:15；-20.2:1 | -20.0，4张 |

这不是主动指定的性能采样。分组器用温度精确值分桶，而匹配器忽略温度并取排序后的首个候选。结果是输入扫描成功但多数校准帧没参与本次主帧。现有 calibration contract 验证的是“有源张数、有产物”，并没有与 WBPP 计划或全部适用输入集合比较；所以它可以通过而兼容性仍错误。

统一接口必须要求每个输入 ID 最后落入一个明确状态：被使用、因用户筛选排除、元数据不兼容、存在歧义而拒绝、或属于另一个输出组。提供文件路径、输入总数和最终 master 路径不足以闭合这件事。

## 本次未启用的 WBPP 分支

以下是必须列入能力矩阵的分支，不代表它们都能在当前 GLASS resident 中执行：

| 分支 | WBPP 依据 | GLASS 对齐要求 |
|---|---|---|
| Overscan 多区域及裁切 | `WB/BPP-Processing.js:1963` | GLASS 的 rows/columns 简单参数不能冒充四组 source/target rectangles；保持分组输出几何一致。 |
| dark optimization、flat-dark、手动master override | `WB/BPP-CalibrationMatcher.js:122,129,137`；`WB/BPP-Processing.js:1925` | 曝光缩放、拟合优化、dark保bias、dark已校准必须分开；先拒绝未实现组合。 |
| 独立 CosmeticCorrection 模板及 low/high 数据 | `WB/BPP-Pipeline.js:527`、`WB/BPP-Operations.js:302` | 不同于 IC 内置 high correction；GLASS source-DQ masking 不等于像素修复。 |
| Linear Pattern Subtraction | `WB/BPP-Pipeline.js:492` | 记录位置在校准后、后续测量/配准之前；未实现不得忽略开关。 |
| CFA、Debayer、RGB/分通道输出、白平衡 | `WB/BPP-Pipeline.js:535`、`WB/BPP-Operations.js:502` | 当前本机 API 的 mono-fits-v1 应明确拒绝；不要因CPU旁路存在代码就宣称resident支持。 |
| 自定义公式权重、交互/自动frame selection | `WB/BPP-Pipeline.js:572`；`WB/BPP-SubframeAnalyzer.js:155` | 统一表达式语义、缺失测量、minWeight应用时机和结果回写。 |
| 配准distortion/WCS/group reference | `WB/BPP-Operations.js:1963`；`WB/BPP-Pipeline.js:554` | similarity 不能静默承接非线性变换；参考frame和输出坐标必须可追踪。 |
| LN单张/合成/交互选择、multiscale scale估计 | `WB/BPP-Processing.js:503`；`WB/BPP-LNReferenceSelector.js:1216`；`WB/BPP-Operations.js:2402` | 参考生成方法、选择metric、scale方法分别成字段；仅名字相同不算支持。 |
| 大尺度剔除、Percentile/LinearFit/RCR等 | `WB/BPP-Processing.js:847,867,878`；`WB/BPP-StackEngine.js:1224` | 逐算法能力状态；没有实现就返回机器可读unsupported，不默认转winsorized。 |
| FastIntegration | `WB/BPP-Pipeline.js:749`、`WB/BPP-Processing.js:1267` | 是替代分支，不能与普通SA+LN+II的计时混算；要求独立流程图。 |
| Drizzle、CFA drizzle、多scale | `WB/BPP-Pipeline.js:784`、`WB/BPP-Processing.js:1591` | XDRZ/XNML输入、drop shrink/kernel/scale/权重独立验证；目前非同类能力。 |
| Autocrop、RGB重组、PlateSolve | `WB/BPP-Pipeline.js:799,849,863` | 记录可选后处理和坐标/元数据改变，不能只比较裁切后相关系数。 |

## 安装源码、头文件与二进制边界

本机 `PI/src` 顶层为 `3rdparty`、`bootstrap`、`pcl`、`scripts`。未发现处理模块的 `src/modules` 树，也没有搜索到 `.pdb` 文件。WBPP JavaScript 可读；ImageCalibration、ImageIntegration、ImageRegistration、SubframeSelector 等处理模块以 `PI/bin/*-pxm.dll` 安装。

`PI/include/pcl/LocalNormalizationData.h` 和 `PI/src/pcl/LocalNormalizationData.cpp` 确实可读，但其范围是 LN 数据的存储/解析、系数与应用插值，**不是 LocalNormalization 的 PSF 检测、背景建模和尺度估计模块完整实现**。类似地，PCL 中有一般数学/图像工具不等于处理模块每个算法已经公开或已核验。

本次没有盲目反编译二进制，因为脚本、日志、PCL 和 GLASS 源码已经足以证明上述不一致。下一步需要针对具体未明行为建立最小输入与数值探针；必要时再定位对应模块，而不是将整个DLL的反编译当成“完整理解”的证据。优先未知项为：PI的flat尺度裁剪、自动pedestal取值/钳制、PSF权重估计、LN背景与PSF估计、StarAlignment Auto插值选择、GESD实现与最终范围处理。

## 统一外部参数接口的语义约束

一套 request schema 可以服务两种后端，但它必须保留**算法语义**，不能把不同算法映射到一个模糊布尔值。

1. 每次运行保存 `requested_parameters`、`effective_parameters`、`backend`、PI/WBPP/GLASS版本、阶段序列及算法ID；自动参数转换需给出原始单位、换算后单位和推导来源。
2. 分组、匹配和参考选择都是参数化阶段。保存显式组成员、每个light对应的master成员，以及registration/LN各自reference。
3. 至少分离 `flat_calibration`、`flat_integration`、`light_calibration`、`measurement`、`frame_selection`、`registration`、`ln_reference_pre_normalization`、`ln_reference_integration`、`local_normalization`、`integration`。
4. 每个integration实例分别指定 combine、output normalization、rejection normalization、weighting、rejection algorithm、range clipping和pedestal规则；master/LN-reference/final-light不是一套参数套到底。
5. 不支持的算法/参数组合必须返回 `unsupported` 和具体字段，不允许静默忽略、强制替代或仍写 `parity=true`。通用CLI参数目录、可生成WBPP参数和GPU可执行支持是三个不同层级。
6. 兼容等级至少分“可表示”“已映射到目标process”“已执行此阶段”“数值验证通过”。每一等级要带证据；成品像素相关性属于结果探针，不能代替过程一致性。

## 修复与验收顺序

| 优先级 | 工作 | 必须产出的验收证据 |
|---|---|---|
| P0-A | 分组/匹配修复、输入账户闭合 | 这组数据使用20/20/20张校准帧；分组关键词/温度抖动/曝光容差/手动override的独立测试；无静默丢帧。 |
| P0-B | 明确并统一calibration单位、flat顺序、pixel correction、pedestal | 使用相同master和相同原始帧逐项启用比较；保存校准图、坏点mask、每帧pedestal、flat scale；边缘/饱和/负值分开统计。 |
| P0-C | 全量校准后测量与权重 | 固定同一已校准输入，导出逐帧PSF指标、筛选决定、reference排名和最终权重；原始侦察单列为性能优化。 |
| P0-D | 固定reference与配准几何/插值 | 相同星表/外部变换矩阵注入用于隔离warp；星点残差、通量、FWHM、负瓣与覆盖掩膜分别比较。 |
| P0-E | 完整LN子流程与连续模型 | 在相同配准图上单独运行；先比20张候选名单，再比候选LN、合成reference、全量LN系数场/背景残差。包含渐变、云层、弱星云、空格、边界与饱和源。 |
| P0-F | 权重/归一化/剔除/范围处理 | 用固定输入及注入权重/LN场隔离integration；逐像素样本向量验证保留集合、拒绝map、guard、0/负值/NaN、少帧和大污染比例；再做真实数据回归。 |
| P1 | 可选分支及接口覆盖 | 每个开关有实际执行器或明确unsupported；process参数导出与请求round-trip保真。 |
| P2 | 等价流程性能测试 | 只有前述门通过之后才做同源、同参数、同输出阶段、同冷/热缓存策略的SSD基准；旧73.67秒不能作为同工作量WBPP加速结论。 |

后续每完成一项应替换其状态并链接实际证据。本文最直接的结论是：现有 GLASS 可以产生有用的叠加结果，但必须停止把“步骤名称存在”当成“WBPP步骤匹配”。
