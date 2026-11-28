# ImageIntegration 数值参考与原生验证

基线是本机 PixInsight 1.9.5 build 1706。`glass.engine.wbpp_integration` 实现了可单独调用的 NumPy 叠加参考阶段；它与已有 resident 主流水线分开，不能把本模块的验收结果自动算到旧流水线上。

2026-10-08 原生探针验证：**24 个 ImageIntegration 实例，393,216 个输出像素**。在明确复现原生文件读入的 `[0,1]` 截断后，每个实例的叠加结果转为 float32，与原生输出逐位一致；已生成的低/高拒绝图也全部逐位一致。覆盖 3、8、15、20、50 帧，GESD 三组显著性/异常比例，Winsorized sigma 4/3 与 0/0，低/高范围拒绝，全拒绝回退，只有一或两个有效样本，以及常量、零和多异常样本。

完整证据在 `C:/wbpp195_benchmark_20261008/native_probes/integration_reference_comparison.json`，包括每例输入、原生有效参数实例和输出的 SHA-256。原生批次分别是该目录下的 `native_v2`、`integration_v2`、`integration_edges_v2`。测试文件 `tests/test_wbpp_integration.py` 保存了可脱离 PixInsight 运行的关键向量回归。

**真实全图 CUDA 验收也已通过：复用同一批 193 张原生已配准图、各自 XNML 和原生 PSF 权重，CUDA 严格 LN、原生 GESD 临界表及加权叠加输出的主图、低拒绝图、高拒绝图各 61,651,200 像素，与原生 WBPP 基线全部逐位一致。** 证据为 `C:/wbpp195_benchmark_20261008/evidence/full_prepared_replay_v3_comparison.json`。这一结果验证已准备数据上的最终叠加阶段及该参数组合；前序标定、配准、LN 模型估计和权重测量在此对照中明确复用了原生结果。

## 必须区分的 GESD 规则

本次发现，当前 ImageIntegration 的 GESD 与安装目录里的 PCL 同名辅助类、2023 年公开模块实现均有差异。仅照搬其中任何一个都无法通过实际测试。

| 规则 | 候选统计 | 最终拒绝集合 |
|---|---|---|
| 当前 ImageIntegration，`rule="imageintegration"` | 每轮均值与样本标准差，移除绝对学生化偏差最大的样本 | 每个通过对应显著性阈值的候选单独拒绝 |
| 安装的 PCL 辅助类，`rule="pcl_tail"` | 同上 | 显著候选扩张为低/高两端连续区间 |
| Rosner 标准定义，`rule="rosner"` | 同上 | 最后一个显著候选之前的全部候选 |
| 2023 年公开 ImageIntegration | 截尾均值中心 | 从第一个候选开始，遇到不显著者停止 |

例如 20 个样本中有 14 个约为 0.2，另有 `0.4, 0.45, 0.5, 0.55, 0.6, 0.8`。当前原生模块拒绝 `0.4, 0.45, 0.8`，保留其他三个高值；PCL 辅助类会扩展拒绝区间。这个非连续集合是可复现的原生行为，不应“修正”为更符合直觉的通用 GESD。

当前模块还把临界值存为 float32。一例 3 帧、alpha=0.001 的独立探针正好位于该量化边界：保留双精度临界值会误拒绝一个样本。本实现只在 `imageintegration` 规则下量化临界值；统计量和求和用 float64。

临界值的数学定义依据 [NIST 的 GESD 说明](https://itl.nist.gov/div898/handbook/eda/section3/eda35h3.htm)。Student-t 分位数通过不完全 beta 函数计算，没有增加 SciPy 运行依赖。`esd_critical_values` 保留高精度数学分位数；原生执行使用独立的 `imageintegration_esd_critical_values`，保留 CDF 连分式的收敛精度和逆 CDF 的概率误差停止条件，再量化到 Float32。

这个区分修复了真实 193 帧叠加的边界差异：像素 `(x2818,y6)` 有 170 个有效样本，候选统计量 `3.4834525569124084` 位于高精度量化阈值 `3.483452558517456` 和原生近似阈值 `3.4834518432617188` 之间。用更精确的数学分位数反而少拒绝一帧。修正后，包含全部已发现差异的 82 个完整图像行、787,200 像素的主图及两张拒绝图均逐位一致；证据 `evidence/full_replay_differing_rows_native_threshold.json`。

CDF 本身的停止条件也会影响 alpha=.2、剩余 84 样本的一处边界。本实现通过独立的分子/分母连分式递推匹配该收敛条件，没有复制供应商的 Lentz 实现。直接编译安装的 PCL 头文件产生了 55,008 个阈值（3–193 样本、alpha=.05/.001/.2），本实现的 Float32 阈值全部位一致；证据 `evidence/ln_fast_oracle/threshold_comparison.json`。追加覆盖所有 3–4096 有效样本数、相同三组 alpha 的 12,282 个独立阈值也全部位一致，见 `unique_threshold_comparison.json`。该有限范围不代表所有可能参数已穷尽。

原生 `esd_beta_boundary_v1` 随后确认了 CDF 收敛边界：84 帧中的 16 个构造样本总体，其统计量都夹在修正前后的阈值之间；原生与最终实现均拒绝对应高值。整幅主图及两张拒绝图各 16,384 像素全部位一致，见 `native_probes/esd_beta_boundary_v1/numpy_comparison.json`。

## 调用与阶段注入

```python
from glass.engine.wbpp_integration import (
    AffineNormalization, IntegrationConfig, integrate_stack,
)

result = integrate_stack(
    registered_stack,                    # (frame, y, x)，原生归一化像素单位
    config=IntegrationConfig(
        rejection="gesd", esd_rule="imageintegration",
        range_low=0, empty_pixel="median",
        output_range="imageintegration", sample_precision="float32",
    ),
    output_normalization=AffineNormalization(
        mode="local", scale=output_scale, offset=output_offset,
        source="injected-xnml-fields",
    ),
    rejection_normalization=AffineNormalization(
        mode="local", scale=rejection_scale, offset=rejection_offset,
        source="injected-xnml-fields",
    ),
    weights=psf_weights,
    weights_source="native-PSF-measurement-fixture",
)
```

输出与拒绝的 normalization 是两个独立对象。每帧系数可以是 `(N,)`，已求值的局部系数场可以是 `(N,H,W)`。本模块不以图像均值/方差代替 WBPP 的 PSF 权重、location/scale 估计或 LN 场；这些阶段的结果必须明确注入。`source` 记录系数/权重的来源。

`AffineNormalization` 是系数注入的数学参考，不携带完整 XNML 的 bias/global 融合执行信息。当前原生严格 LN 应通过 `model.apply(..., arithmetic="imageintegration", dtype=np.float32)` 或对应 CUDA 入口应用已有 XNML，再进入拒绝/组合阶段；不能把复杂 XNML 先压成普通 `scale*sample+offset` 表达式后声称所有舍入边界等价。生产 `prepared_integration` 使用严格路径。

`IntegrationResult` 提供输出图、最终接受掩膜、候选掩膜、每种拒绝原因、coverage、weight_sum、实际权重、两套归一化样本和 `fallback_used`。GESD 候选掩膜包含所有被依次移除并检验的样本，不能当成最终拒绝掩膜。权重参与帧选择和最终平均，不改变 GESD 的均值/标准差定义。

平场可分别传 `mode="multiplicative"` 和 `mode="equalize_fluxes"`，系数由外部 flat location 估计阶段提供。它们不隐式把 master flat 改成中值 1。Bias/dark 可选 `rejection="winsorized"`；该参考实现使用 Sn 初始尺度、迭代 Winsorization 和首次 cutoff，不是旧 GLASS 的 median/IQR 单轮替代。

## 已明确的边界

- 原生文件读入会把本次 XISF/FITS 浮点文件中的范围外数据截到 `[0,1]`；这由原生 `ImageWindow.open` 读回证明。数组注入 API **不隐式执行文件读入截断**，允许隔离 pedestal 或 normalization 后产生的负值。比较文件执行结果时，调用者必须复现文件读入层。
- Range rejection 的边界包含等号；先减需要减除的 pedestal，再做 range rejection，最后 normalization。LN 时禁止再次减 pedestal。
- Additive、AdditiveWithScaling、Scale、Local 的原始精确零是哨兵，默认保留为零。`preserve_zero=False` 仅用于显式数学实验。
- 加权平均在输出 normalization 之后排除精确零值；这一步不改变统计拒绝的输入总体。原生 `ln_rejection_v1` 探针中，三帧 `.25/.5/.75` 经 LN 减 `.25`，等关键词权重输出为 `.375`；若保留下来的归一化样本全为零，输出零而不触发原始样本中值回退。
- `sample_precision="float32"` 默认复现原生单精度样本缓冲区，包括 pedestal 运算结果和两套 normalization 的结果；累加和参考输出数组用 float64。比较原生默认 32 位输出时需要转为 float32。
- `empty_pixel="median"` 使用归一化后的原始样本中值回填全部被 range/statistical rejection 排除的像素，并保持 coverage=0、weight_sum=0 与单独 fallback 标志。明确无几何覆盖、非有限值或整帧零权重的数据仍排除；这部分是数组接口约束，不声称原生接受 NaN 的语义。
- 默认 `empty_pixel="nan"` 和 `output_range="preserve"` 便于审计中间值。复现原生最终阶段应明确选 `median` 与 `imageintegration`。后者在负最小值时仿射缩放，只有最大值大于 1 时纯除以最大值；`clip` 对应 truncate。整图范围变换不能分别在小 tile 上独立执行。
- `output_range="imageintegration"` 先量化到原生默认 Float32 输出精度，再判断整图范围。负最小值时先做 Float32 减法，再乘 Float64 倒数，结果存为 Float32；仅正向越界时使用 Float32 除法；范围外常量截到 `[0,1]`。返回数组仍用 float64 容器承载这些 Float32 值。这些算术边界核对了安装的 PCL `Image.h`、`Image.cpp`、`PixelTraits.h`；本次探针不构成所有范围外 normalization 组合的证明。
- `esdLowRelaxation != 1`、未实现的拒绝算法、缺失的注入模型及含糊的参数组合明确报错。

本轮验收消除了已测向量上的 GESD、Winsorized、范围拒绝和全拒绝回退差异。它没有证明 PSF 测量/权重估计、LN 模型估计、全部 UI 参数、所有浮点边界或完整 WBPP 流水线等价。返回元数据仍使用 `native_equivalence="not_certified"`，具体通过的范围由上述证据记录限定。

## 来源与复现

本实现独立表达数学公式与行为契约，没有复制供应商实现。用于核对的本地文件包括 `PixInsight/include/pcl/GeneralizedESDRejection.h`、`WinsorizedSigmaClippingRejection.h`、`Math.h`，以及 WBPP 的 `BPP-Processing.js`。历史行为与缓冲类型参考官方仓库 [2023 ImageIntegration](https://gitlab.com/pixinsight/PCL/-/tree/def4aea37a7b8214ae0a68645ff6d72192c8cfc6/src/modules/processes/ImageIntegration)，其具体版本行为须通过当前原生探针确认。

常规回归：`python -m pytest tests/test_wbpp_integration.py -q`。当前 44 项通过；其中少数黄金向量直接来自原生探针，其他测试验证独立归一化、权重、候选/最终掩膜分离和严格错误边界。有限权重之和若超出 float64 表示范围会明确报错，避免错误地返回零亮度图像。原生 `tiny_weight_v1` 三实例还确认，只有 `1e-30` 或 `1e-16` 小权重帧有效时仍正常加权；2023 年源码中的微小分母归零行为已不适用于当前原生版本。

## 追加拒绝归一化审计

原生 `ln_rejection_v2` 强对照证明，负的局部拒绝归一化值会按完整图像行的最小值平移后再执行拒绝；最终输出 normalization 不作该平移。逐像素或全图最小值都不能替代行最小值，且 Float32 舍入使平移影响拒绝结果。参考引擎现对 `mode="local"` 的统计拒绝执行这一平移；调用时每个 tile 必须覆盖完整图像行。

追加的 `ln_application_recovery_v1` 使用 20 个原生 Float64、无拒绝实例恢复每帧 LN 后的 Float32 样本。每个实例输入三张相同副本，通过原生 `outputRangeLow/High` 逆转最终范围变换，最大逆算误差为 0.000244141 个 Float32 ULP。将恢复样本注入逐行平移及 GPU GESD 后，全部 16,384 像素的两张拒绝图逐位一致。

该强对照暴露并定位了 LN 插值舍入细节：通用插值路径在 327,680 个极端模型样本中有 259 个单 ULP 差异，继而导致 11 个拒绝图像素不同。新增显式 `arithmetic="imageintegration"` 路径保留当前原生的垂直 FMA、横向累加和 global 系数合并顺序，已消除全部 259 个差异。五个追加原生实例覆盖非恒定 A、bias、global 及非整齐几何，另外 82,046 个恢复样本也全部逐位一致。证据为 `ln_application_general_v1/numpy_imageintegration_comparison.json`；通用 `pcl_xy` 路径与该严格执行模式保持明确区分。
