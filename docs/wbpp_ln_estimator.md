# 独立 CUDA LN 模型估计器

`glass.engine.wbpp_ln_estimator` 从配准参考图和目标图自行估计背景、PSF 相对尺度与 A/B 模型；不调用 PixInsight，不读取原生 XNML。它与现有 `wbpp_gpu.apply_ln` 的模型应用层分开。当前实现正在与 PixInsight 1.9.5 build 1706 / WBPP 3.1.2 的阶段输出对照，`audit.equivalence=not_certified` 不能改写为全面等价。

```python
from glass.engine.wbpp_ln_estimator import (
    config_from_wbpp, prepare_ln_reference_gpu, estimate_ln_model_gpu,
)
from glass.engine.wbpp_gpu import apply_ln

# reference/target 为同几何的二维 Float32 注册图，使用 PI normalized sample 单位。
cfg = config_from_wbpp(reference.shape, wbpp_parameters)
state = prepare_ln_reference_gpu(reference, config=cfg)
estimated = estimate_ln_model_gpu(reference, target, reference_state=state)
if not estimated.valid:
    raise RuntimeError(estimated.reason)
normalized = apply_ln(target, estimated.model, arithmetic="imageintegration")
```

批处理复用 `LNReferenceEstimate`。构建候选参考时传 `reference_integration=True`，同时将第一张有效且文件路径不同于参考的目标作为 `auxiliary_target`。原生在批处理目标循环之前只构建一次参考背景，该辅助图决定参考异常拒绝；后续目标必须共享这份状态。不得通过图像内容相同来判断文件身份。

**参考本人仍要估计模型。** 原生 LN 的参考和目标预处理不对称，即使两者为同一文件，B 也可能非零；现有原生 self-reference 案例已证明。WBPP 的候选和最终目标列表都包含参考本人，没有 identity 快捷分支。

## 已实现阶段

- 使用共享 CUDA 多尺度星检测与椭圆 PSF 拟合。自动 PSF 类型、源像素孔径 signal、最大星数、最小 SNR、饱和与聚集源控制进入配置；检测使用原始图，不能使用填补/滤波后的背景工作图。
- CUDA 拟合中心匹配；配对数量不足时尝试检测重心，再对 `reference.signal/target.signal` 做三阶段 Robust Chauvenet。线拟合离散度使用带截距的 L1 拟合。`robust_chauvenet_gpu` 同时供测量阶段复用，默认 large_sample_size=20000，PSFSignalEstimator 的批量模式应显式传 1，PSFScaleEstimator 的逐尾模式传 0。
- 剪裁、背景采样中位数、紧支撑背景填补；参考保护与目标单侧异常拒绝；多尺度中值残差、Gaussian 平滑、连续还原。原生默认两套拒绝阈值的交叉绑定、不同噪声估计时机已明确进入实现，已通过下述组合探针对照。
- 由完整背景生成 Float32 A/B，然后做宽核 B-spline 降采样。默认 A 为 PSF 相对尺度，B 先用 Float32 FMA 计算再降采样；bias=0，默认无 global 分量。不能先缩小两张背景后做相减。
- 返回可直接应用的 `WBPPNormalizationData`、有效状态及审计信息。阶段失效不返回假 identity。所有图像统计和估计运行 CUDA，无 CPU 数值回退。

可注入阶段：`estimate_relative_scale_gpu`、`build_model_from_backgrounds_gpu`。注入背景的来源标记为 caller_supplied；完整估计器标记 self_generated_cuda。`return_maps=True` 可返回背景、保护/拒绝图和星对数据，便于阶段比较；默认 audit 不携带 NumPy 数组，可序列化 JSON。

## 参数与边界

`LNConfig` 保存背景、两套滤波/检测控制和 PSF 参数。`config_from_wbpp` 映射共享 WBPP 名称，pre/full scale 请求都是短边除以 grid size；请求经整数赋值后选最近合法档位，中点选较小档。模型网格大小使用 `round_even(dimension * float32(modelScalingFactor/effectiveScale))`。完整过程要求短边至少 256 且不小于两倍 effective scale。

默认使用本机已实测的卷积交叉阈值 `separable_threshold=17`，写入 audit；它来自 PCL 性能配置，不是所有机器通用常量。Float32/FMA、重采样坐标、图像分块与卷积累加次序属于数值合同。

当前单色 PSF 及 noScale 分支已有验收证据。MultiscaleAnalysis 新增实现正在扩展验收：从显著结构交集中的 Float32 背景扣除残差估计尺度；低于 64 个有效样本返回 invalid，不能用局部均值或标准差替代。局部 PSF 尺度修正和 global location normalization 不由当前 WBPP 脚本设置，仍显式报 `LNUnsupportedError`。尚无 RGB 完整估计接口。

星匹配使用 GPU 构造的稳定 quadtree 叶序，容量 40、几何 epsilon=1e-8，遍历 NW、NE、SW、SE；完全等距时采用这个搜索次序。新增官方 PCL 编译 oracle 位于 `expansion_v2/ln/quadtree`，GPU 验收结果另行记录。

可选诊断图使用 `apply_ln_process_gpu(image, model, truncate=True)`，返回 Float32 数组。其纵向行准备、横向 FMA 顺序不同于 ImageIntegration；精确零输入保持零，默认输出截断到 [0,1]。`truncate=False` 保留范围外值。它只消费本估计器生成的模型，不启动原生进程。

`model.relative_scale_factors` 表示 WBPP 文件消费者读到的值：原生 XNML 将这些 Double 元数据按 `%.16g` 写出，再由 `strtod` 读取，可能舍入一个 Double ULP。本模块独立重现这一步文本边界；GPU 生成 A/B 和 audit 中的原始尺度不降精度。PSF 与 Multiscale 两种方法统一处理；noScale 的该字段为 `None`，与原生不写相对尺度节点一致。ImageIntegration 的 PSFScaleSNR 使用这个读回值；DrizzleIntegration 的权重来自前一步写入的 XDRZ，局部像素归一化直接使用 A/B，不再次乘相对尺度。

WBPP 界面映射的范围为：grid size 3..32，PSF growth 0.5..4，max stars 256..24576，min SNR 0..1000，low clipping 0..0.45，high clipping 0.5..1，以及 Gaussian、Moffat 1.5/4/6/8/10、Auto 七种选择。较宽的 `LNConfig` 是底层独立过程接口，不能据此声称 WBPP 界面提供额外参数。

原生 `PSFEstimator::SetGrowthFactorForFluxMeasurement` 把 growth 转为 Float32 后限制在 [0.5,2]，尽管 WBPP 控件允许 4。本模块在 LN 调用层执行同样的限制，不改变共享 PSFFit 原语。短边除 grid 后请求尺度小于 32 时，原生 PJSR 属性赋值即失败，不能擅自 clamp 成 32；`scale_edges_v1` 已验证 8/12/31 失败、32 成功。

失败语义由调用层保留：候选参考合成若任一 LN 结果缺失或整次过程失败，WBPP 清理新生成的模型，直接使用最佳单帧；候选叠加失败也退回最佳单帧（BPP-Processing.js 710–738）。最终目标的无效尺度对应 invalid 模型，由叠加阶段排除。参考单帧与合成的选择由工作流负责，估计器均接受参考图像及可复用的 reference state。

填补背景的有效节点少于 16 时，通过专用 `LNDataError(code="ln_data_failed")` 报告科学数据不足。候选调用层可据此退回最佳单帧，最终目标可据此标记失败；无有效参考状态时不能继续估计。CUDA 执行/内存错误、非法配置和未实现分支不属于此类型，不应作为科学失败吞掉。

## 当前验证证据

独立背景 CUDA 在参考/目标 × scale32/64/128/192 的八幅 513×385 背景上，**1,580,040 个 Float32 样本全部逐位一致**：`C:/wbpp195_benchmark_20261008/evidence/independent_ln_background_comparison.json`。从原生背景注入 CUDA A/B 生成器，四档 **16,464 个 A 和 B 系数分别全部逐位一致**，对应 `tests/test_wbpp_ln_estimator.py::test_native_background_to_all_coefficient_bits`。前者验证背景滤波，后者验证系数生成；不能据此宣称自产 PSF 或完整拒绝/填补已等价。

拒绝、填补、自参考和有序批处理的原生开发 fixtures 位于 `native_probes/independent_ln_fields_v1`、`native_probes/independent_ln_rejection_v3`。逆向与中间图依据见 [wbpp_ln_reverse_evidence.md](wbpp_ln_reverse_evidence.md)；模型应用的独立证明见 [wbpp_local_normalization_parity.md](wbpp_local_normalization_parity.md)。开发 oracle 文件不是生产依赖。

完整自产 PSF 路径已在 `independent_ln_fields_v1/psf_no_reject` 对照：输入仅两张原始注册图，GPU 自行检测、Auto PSF 拟合、41 对星匹配、RCR 相对尺度、背景与系数生成，A/B 各 3072 系数全部逐位一致。证据为 `evidence/independent_ln_psf_complete_comparison.json`。

build10 的完整九案例已通过：剪裁、sampling delta16/32/64、参考异常及目标异常拒绝全部由 GPU 自行计算，所有 A/B、可比背景像素及两侧拒绝图逐位一致。证据为 `evidence/independent_ln_complete_comparison_build10.json`，生产输入只有 raw pixels 与配置。

真实 2048×2048 默认 LN 隔离案例也通过：相同的原生注册参考/目标像素是唯一图像输入，自有检测、PSF、RCR、默认 hot2、剪裁/拒绝/背景生成后，A/B 各 1024 系数、两侧可比背景及拒绝图全部逐位一致。证据为 `evidence/independent_ln_real_build10.json/.npz` 与 `evidence/independent_ln_real_maps_comparison_build10.json`，CUDA SHA256 为 `006a3e545c4e3d3e43d523a1f4ce2f82be94d698acc18d32335198311a1201f7`。这验证相同配准像素上的模型估计，不能代替全独立上游流水线验收。

LN 噪声必须使用独立的归一化 decimal-rounded 5×5 二维小波核，不能复用测量阶段精确可分离 B3。四张原生 private wavelet 层共 790,020 个 Float32 样本逐位一致，证据为 `evidence/independent_ln_wavelet_comparison_build10.json`。build10 的 44 项 LN 测试通过，无跳过。

build11 的 48 项 LN 测试通过，无跳过；真实默认模型保持逐位一致。通用 RCR 的 builtin Double 统计与 PSFScale 自定义样本统计已区分，后者保留已验证的顺序运算。仅 16 个有效节点、其余大面积剪裁的合法几何也已修复：删除人工填补半径上限后，197,505 个像素全部恢复常数 0.25，无非有限值。

build13 / 0.2.0a3 保留 53 项 LN 测试及 14 个原生背景/模型案例逐位一致；最后的 Keys 首项 FMA 修正已进入该基线。独立安装后的 84 张 raw 验收包含 8 张候选 LN、合成参考、24 张最终 LN 模型和最终三图逐位一致，见 `independent_release_a3/installed_pipeline_comparison.json`。

build15c 的 59 项 LN 测试通过。新增真实 2048×2048 PSF 参数矩阵含七种模型、growth 0.5/4、SNR 0/1000、maxStars 256、禁用聚集源和 coarse/fine 网格。14 个有效配置各自的 A/B 及 4,194,304 像素诊断图逐位一致；SNR 1000 与原生同为 invalid。growth 4 的 setter 限制修正单独复验。证据：`expansion_v2/ln/psf_controls_v1/gpu_comparison_build15c.json` 与 `gpu_comparison_growth_clamp.json`。前一报告保存了修正前的 growth 4 差异，须合看后一报告，不能把旧差异抹去。

GPU quadtree 匹配与本机官方 PCL 头文件编译的 1,236 次查询全部返回相同目标身份，覆盖叶容量 39/40/41、退化轴和等距离并列：`expansion_v2/ln/quadtree/gpu_comparison.json`。这是公开实现的编译 oracle，不能改称直接调用原生 PSFScaleEstimator 私有配对入口。

build16c 修正了 LN 过程专用样条系数的横/纵不同运算顺序，以及多尺度目标结构估计前恢复原始像素的步骤。四个正/负越界、截断开/关案例的 A/B 与 790,020 个诊断像素全部逐位一致；14 个真实 PSF 模型重应用的 58,720,256 个诊断像素也保持逐位一致。证据为 `expansion_v2/ln/diagnostic_v1/gpu_comparison_build16c.json` 和 `psf_controls_v1/diagnostic_recheck_build16c.json`。对应 CUDA SHA256 为 `c6770c20e7c5d6e7952856c8e19998aed7436a98fd07f7d7ce669222d4384a85`。

实际触发最大星数上限的 588 星、1025×769 合成图进一步验证了 maxStars=256/24576：两例各自 A/B 的 3072 个系数及 788,225 个诊断像素全部逐位一致，见 `expansion_v2/ln/star_cap_v1/gpu_comparison_build16c.json`。原 2048×2048 图星数不足 256，单靠该图不能验证截取分支。

`expansion_v2/ln/relative_metadata_serialization.json` 检查了 21 个 PSF/多尺度案例的相对尺度元数据，独立模拟 XNML 十进制写出/读回后全部 Double 逐位一致；其中六例原始 GPU Double 与文件读值存在最后一位差异。依据为本机 PCL `LocalNormalizationData.cpp:413`、`String.h:8389` 与读取器 `LocalNormalizationData.cpp:134`，不是为拟合某个测试样本增加的量化。

多尺度 masked-rejection 案例的参考/目标背景、拒绝图、结构图与 A/B 在 build16c 全部逐位一致；constant-low-signal 的零结构与 invalid 状态也匹配。见 `expansion_v2/ln/multiscale_analysis/comparison_build16c_masked.json`。这些案例的数值正确不代表较大样本的性能验收已完成。

MultiscaleAnalysis 使用自产背景上的显著结构交集。结构提取包含三轮 B3 多尺度残差扣除、两轮多尺度中值残差及圆形开运算；尺度样本由 Float32 背景扣除后转 Double 求比值。其 Robust Chauvenet 采用独立过程的逐尾/批量规则，不复用 PSFSignalEstimator 的批量设置。精确 radix 中位选择、双单调臂偏差合并与协作载入均在 CUDA 执行，有序求和保留原生次序；每个 kernel 最多八轮外层拒绝，状态留在 GPU，由 host 只读完成标志续跑。这不等于任意大输入都有固定的单 kernel 耗时保证。

私有同源码 CUDA 对照已覆盖 14,707→11,847 保留样本，以及 52,933→23,336、跨过 30,000 分界的批量/逐尾状态转换。后者有 12,271 轮拒绝，Float32 A 与原生一致；完整共享入口验收另行记录。报告位于 `expansion_v2/ln/multiscale_analysis/parallel_probe_v2_diffuse_only.json`、`parallel_probe_v2_diffuse_tiled.json`。大例的两侧背景、结构共 3,160,080 个样本全部逐位一致，见 `multiscale_batch_v1/stage_build16c.json`。

**多尺度的高拒绝率场景目前有明显性能限制。** 上述两个私有 GPU 尺度估计分别约 30.7 秒和 447.4 秒；大例原生完整 LN 单次约 33.4 秒。这里记录实测开销，不宣称该分支加速。默认 PSF 分支不经过这套多尺度 RCR；没有 CPU 科学计算回退，也没有为了速度改变拒绝顺序或精度。

以上 evidence 相对路径均位于 `C:/wbpp195_benchmark_20261008`。开发 oracle 不进入生产运行。新增分支的参数矩阵与结果保存在 `expansion_v2/ln`；实现已存在不等于其所有分支已完成数值验收。
