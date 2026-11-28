# XNML LocalNormalization 系数应用层验证

基线：PixInsight 1.9.5 build 1706 / WBPP 3.1.2，2026-10-08。

已实现 `glass.engine.wbpp_local_normalization`，用于读取 WBPP/PixInsight 生成的 XNML，并在 NumPy 中按 PCL 的坐标、B-spline 边界、bias 和 global normalization 规则应用已有系数。

**独立原生验证：一个真实 XNML 对 61,651,200 像素的应用结果，转成 Float32 后与 PixInsight 的结果全部逐位一致。** 这是“已有模型的应用”验证；该模块不估计 PSF、背景或 scale，不生成 WBPP 的复合参考，也不表示整个 LocalNormalization process 已复现。旧 resident `grid_mean_std` 路径不会自动变成该实现。

## Python 接口

```python
import numpy as np
from glass.engine.wbpp_local_normalization import read_xnml

model = read_xnml("registered/light.xnml")

# 输入必须与该 XNML target 的数值单位和 reference 坐标一致。
# PI 的 XISF 通常使用 [0,1] 样本，不可直接将 raw FITS ADU 当成同单位。
normalized = model.apply(image, dtype=np.float32, arithmetic="imageintegration")

# origin 是该 tile 左上角在 reference 图中的 (x, y)，不是局部零点。
tile = model.apply(image[100:200, 300:500], origin=(300, 100),
                   arithmetic="imageintegration")

# 多通道明确给出轴；矩阵内部布局为 [channel, row, column]。
rgb = model.apply(rgb_image, channel_axis=-1)

# 稀疏样本/模型探针不必分配全图。
a, b = model.coefficients(x=[0, 4800, 9599], y=[0, 3211, 6421])
values = model.normalize_samples([0.01, 0.01, 0.01], [0, 4800, 9599], [0, 3211, 6421])
```

`arithmetic="pcl_xy"` 是保留的通用二维数学模式，也是默认值；`arithmetic="imageintegration"` 显式选择本机原生 ImageIntegration 的浮点执行顺序。`apply`、`normalize_samples`、`coefficients` 均接受该选项。严格模式的 CPU 参考在 Python 3.13 及更新版本使用 `math.fma`，较早 Python 使用系统数学库正确舍入的 FMA；CUDA 实现使用显式 GPU FMA，不经 CPU 数值回退。

还提供 `parse_xnml(xml)` 和 `apply_xnml_normalization(image, path_or_model, **options)`。所有方法不读取 XML 内引用的图像路径、不覆盖输入、不自动裁切/截断/拉伸输出。默认 Float64 输出用于数值验证，可显式选择 Float32。`apply` 按行分块限制临时分配；当前 NumPy 参考实现对该 61MP 图耗时约 42 秒，不是 GPU 性能实现。

无效标记的 XNML 保留路径、几何和元数据，但在应用时抛出 `InvalidNormalizationError`。损坏数据、维度/通道不一致和范围外坐标抛出 `XNMLError`；未安装的可选压缩解码器抛出 `XNMLCodecUnavailableError`。

## 必须保留的数值语义

设参考尺寸为 `W×H`，系数矩阵为 `Mw×Mh`，图像坐标从 0 开始：

- 系数空间坐标为 `(x*Mw/W, y*Mh/H)`，没有半像素偏移，也不是 `(Mw-1)/(W-1)`。
- A/B 系数矩阵按 PCL 保存成 Float32；即使文件声明 Float64，解码后也先转 Float32。插值及变换使用 Float64。
- 使用 centered cardinal cubic B-spline 的可分离二维卷积。整数网格处也会平滑邻点；它不是“穿过每个控制点”的插值预滤波模型。
- 垂直越界行复制端点。左边复制首列；最右中心列的四个横向样本索引为 `{Mw-2, Mw-1, Mw-1, Mw-2}`，不能替换成普通四点 clamp。单列退化模型采用唯一列。
- 局部变换：`v = A(x,y) * (input - bias[channel]) + B(x,y)`。
- 若定义 global normalization，继续计算 `(v - target_location[channel]) * global_scale[channel] + reference_location[channel]`。
- `RelativeScaleFactors` 是独立元数据，**不能再次乘到像素上**。真实样本中 scaling 矩阵已经包含该尺度。
- NaN/Inf 输入传播。应用已有 LN 函数不隐式改变范围、不把零样本当成无数据。ImageIntegration 的零样本处理属于另一层，见下文。

`LocalNormalization.scale` 是模型元数据，不能直接当成系数网格间距。此次请求日志的 `LN.scale=1605`，实际 XNML 的 scale 为 **1536**，而系数矩阵为 **50×33**、图像为 **9600×6422**。说明 native process 会调整请求；接口必须分别保存 requested/effective 值，不能由 GUI grid size 猜测最终矩阵。

### ImageIntegration 的严格浮点模式

数学等价的表达式在 Float32 舍入边界上会产生不同结果。原生强对照确认，当前 ImageIntegration 按行先做垂直插值，使用逐项 Float64 FMA；横向四项从最后一项向第一项相加，乘加不融合；B-spline 权重的除六通过乘 `1/6` 实现。最终局部变换用 FMA。全局变换存在时，它先合并系数：`Aeff=A*S`、`Beff=fma(B-T,S,R)`，然后计算 `fma(Aeff, input-bias, Beff)`；先算局部输出再应用 global 会在已测的一处边界产生单 ULP 差异。

这些执行细节来自原生样本恢复和独立 C++/NumPy/CUDA 对照。安装的 PCL Windows 项目配置为 MSVC v143、`/O2 /fp:fast /arch:AVX2`；直接照数学公式或未优化的头文件 oracle 不能替代当前执行路径的浮点验收。严格模式仍返回调用者指定的 Float32/Float64 dtype，ImageIntegration 的样本缓冲区需明确选择 Float32。

## XNML 数据支持

| 数据 | 支持与验证 |
|---|---|
| XNML 1.0 XML、命名空间、valid 标记、路径/时间/几何/数据版本 | 已解析，非法/歧义结构明确报错 |
| Scale、ZeroOffset，多通道，默认或显式 Bias | 已实现；缺省 bias=0 |
| GlobalNormalization 的 Scale/ReferenceLocation/TargetLocation | 已实现；长度与通道数检查 |
| RelativeScaleFactors | 保存，长度校验，不重复应用 |
| Float32/Float64 little-endian channel data | 已实现；Float64 按 PCL 转 Float32 |
| 原始 base64、LZ4/LZ4HC、zlib | 已实现；LZ4 raw-block 解码独立编写，无额外依赖 |
| `+sh` byte shuffling、多 Subblock、不可压缩 raw subblock | 已实现；拼接所有解压子块后再解除 byte shuffling |
| zstd / zstd+sh | 支持可选 `zstandard` 解码器；未安装时显式报错，本机当前未验证该 codec |

PCL 的 XNML reader 用目标矩阵的 Float32 item size（4字节）解除 byte shuffling，Float64 兼容输入分支也如此。本实现照此读取；不能根据 `sampleFormat=Float64` 擅自改为8字节打散。它对非有限系数和畸形XML采取明确失败，而非复刻PCL的部分错误恢复与UI警告行为。

## 验证证据

### 原始 PCL 头文件 oracle

在 `C:/wbpp195_benchmark_20261008/evidence/pcl_ln_probe/` 编译了一个小型 C++ 程序，直接 include 本机 `pcl/BicubicInterpolation.h`，调用原始 `BicubicBSplineInterpolation<float>`。没有把供应商实现复制进仓库；独立可执行程序只为未调用的异常显示方法提供链接 stub。

3×4 的递增矩阵上，测试了9个含左上/右下和小数坐标的位置。NumPy 与原头文件输出在 `5e-15` 绝对误差内一致。这些原生结果已作为固定 golden 数值写入测试，防止只拿相同的 Python 公式互相验证。C++ 使用 `/std:c++20`，没有 fast-math 选项。

### 真实 XNML 解析

成功读取基准目录下全部 **214 个 XNML**，包括 LN 参考构建和最终 LN 的数据；全部 valid、scale=1536、矩阵 `[1,33,50]`。没有错误。

选作应用验证的文件：

`C:/wbpp195_benchmark_20261008/wbpp/registered/Light_BIN-1_9600x6422_EXPOSURE-600.00s_FILTER-H_mono/LIGHT_H_0001_c_r.xnml`

SHA256：`3988c2e2c344ac73dcd009271fe86964c4130cc50d9367d6e48be56652146d9d`。

### PixInsight 原生应用 oracle

独立原生探针将同一目标图和该 XNML 作为3个相同输入交给 ImageIntegration，等权、无像素拒绝、LN 输出归一化、无范围剪裁、不减 pedestal。使用3份相同输入是为了执行真正的 native Integration 应用路径，同时消除不同图之间的平均差异。

| 探针 | 结果 |
|---|---|
| 输入为 Float32(0.01) 常数图，6422×9600；输出全部在[0,1]，无需rescale | NumPy Float64输出与native Float32最大差 `4.65660874443552e-10`，RMS `1.41982783557917e-10`；NumPy转Float32后 **61,651,200像素全部精确一致，max=0** |
| 真实已配准图；native输出自动rescale | 严格 GPU LN 加原始零样本哨兵及原生 Float32 全图范围变换后，**61,651,200 像素全部逐位一致**；证据 `ln_apply_v1/gpu_native_arithmetic_comparison.json` |

机器可读证据与 native 配置/日志保存在：

- `C:/wbpp195_benchmark_20261008/native_probes/ln_constant_v1/numpy_application_comparison.json`
- `C:/wbpp195_benchmark_20261008/native_probes/ln_constant_v1/ln_apply/integration.npy`
- `C:/wbpp195_benchmark_20261008/native_probes/ln_apply_v1/numpy_application_comparison.json`
- `C:/wbpp195_benchmark_20261008/native_probes/ln_apply_v1/numpy_ii_semantics_comparison.json`
- `C:/wbpp195_benchmark_20261008/native_probes/ln_apply_v1/gpu_native_arithmetic_comparison.json`
- `C:/wbpp195_benchmark_20261008/native_probes/ln_constant_v1/numpy_imageintegration_comparison.json`：CPU 严格模式再次验证全 61,651,200 像素，全部位一致，参考运行耗时 139.3 秒。

原生验证文件位于本机C盘，不是仓库测试依赖；对应本地集成测试在文件不存在时跳过，数学/解析测试仍可独立运行。

### 强边界模型与全局合并

`ln_application_recovery_v1` 用 20 个三副本、无拒绝、Float64 输出实例恢复每帧原生 LN 的 Float32 样本。逆转原生最终范围变换后，最大恢复误差只有 0.000244141 个 Float32 ULP，最近 Float32 值可明确确定。通用数学路径在 327,680 个强边界样本上存在 259 个单 ULP 差异；新的严格 CPU/CUDA 模式已全部消除。

`ln_application_general_v1` 追加非恒定 A、非零 bias、global、bias 加 global，以及 130×127 非整齐几何共五个实例。82,046 个恢复样本也全部逐位一致；最大恢复不确定度为 0.0625 个 Float32 ULP。关键原生数值已嵌入单元测试，包括 global 合并的那一个边界样本。CPU 比较证据在 `ln_application_general_v1/numpy_imageintegration_comparison.json`。

严格 LN 接到逐行拒绝平移、GESD、均值及 Float32 最终范围变换后，强模型的主图、低拒绝图和高拒绝图各 16,384 像素也全部位一致：`ln_rejection_v2/numpy_complete_comparison.json`。这些探针验证当前基线及所列输入，不宣称所有其他 PixInsight 构建或浮点输入组合均已穷尽。

真实最终叠加对照也已完成：同一批 193 张原生已配准图、各自已有 XNML、原生 PSF 权重经 CUDA 严格 LN/GESD/加权平均后，主图及低/高拒绝图各 61,651,200 像素与原生 WBPP 基线全部位一致，见 `C:/wbpp195_benchmark_20261008/evidence/full_prepared_replay_v3_comparison.json`。这验证了已有模型在最终叠加中的应用；模型估计及配准仍是明确复用的原生输入阶段。

### ImageIntegration 零样本语义

真实 source 图中恰有8个 Float32 精确0。即使关闭 `rangeClipLow`，PI ImageIntegration仍将这些输入作为无数据处理，使三个输入均为0处的集成输出在rescale前保持0，没有执行 `A*0+B`。例如 `(8416,6399)` 在native rescale后为 `0.0005867955`，正是0经过输出rescale的值。

这不是 XNML 系数插值不一致。PCL LN函数可以对0求值；把“0等于缺数据”写进通用LN应用会破坏其合同。后续 integration adapter 必须单独处理有效样本mask、全无数据输出和结果范围缩放。

## 源码依据与剩余边界

| 依据 | 审计位置 |
|---|---|
| XNML parsing、Float64转Float32、压缩与byte shuffle | `C:/Program Files/PixInsight/src/pcl/LocalNormalizationData.cpp:166,431` |
| 系数坐标比例与插值初始化 | 同文件 `:33` |
| bias/global顺序、relative scale不参与application | `C:/Program Files/PixInsight/include/pcl/LocalNormalizationData.h:820` |
| B-spline、边界邻域 | `C:/Program Files/PixInsight/include/pcl/BicubicInterpolation.h:71,218,674` |
| RowInterpolation的垂直复制及横向右边界约定 | `C:/Program Files/PixInsight/include/pcl/LocalNormalizationData.h:225` |
| 拼接子块后解除shuffle、raw subblock判断 | `C:/Program Files/PixInsight/src/pcl/Compression.cpp:240,350` |

该交付消除了已有 XNML **应用层**的一项核心差异，并提供了可给 GPU kernel 对照的参考。以下仍是独立任务：PSF光度尺度与背景模型估计器、坏点/星点剔除、LN复合参考选取及构建、global/relative scale生成、无效模型判定、拒绝归一化与输出归一化的组合，以及整条WBPP流程的同参数验收。不得把本模块的成功等同于全部这些任务完成。
