# 当前计算并行瓶颈与投入门槛

最新完整独立原始输入验收为 full23/source26/6E45：80.034753 秒，官方 532.951539 秒，约 6.659002 倍，比 full22 的 94.564795 秒减少 14.530043 秒。10 倍门槛为 53.295154 秒，尚差 26.739599 秒。条件性 5 倍数值门槛已经跨过，但尚无证据证明 10 倍不可达，也没有完成与官方全流程的科学对齐。

以下瓶颈定位使用不可变 3454 原生候选和冻结 Python 源。它包含 6881 Simplifier、9C51 LN 和四帧 PTDS 测量组织；随后与 Claude 的 DI 生命周期合入 6E45 做一次 full23。算子回放使用真实全分辨率中间输入，不作为新原始输入验收。

## 并行组织图

| 计算 | 帧之间 | 星点、像素或模型内部 | 必须保留的依赖与当前实现限制 |
| --- | --- | --- | --- |
| IC 完整图像统计 | root 按原预算准入，最多四帧 | 像素筛选/排序、四层 wavelet、行统计等已经使用大量 block；行统计为 16 条有序补偿链 | 裁剪阈值、MRS 迭代和 wavelet 下一层依赖上一结果；独立统计分量和帧可并行。大量标量交接及小 finish 内核仍产生空隙 |
| SS 所需统计 | 同上 | 仅 extrema/location/deviation；无需额外 IC/noise/background 诊断 | 原科学字段仍需完整计算，不能拿 IC 的完整 23 项调用与 SS 的所需统计当成同一个检测算子 |
| 恒星检测及刻画 | IC/SS/SA/LN 当前支持受预算约束的跨帧准备 | 像素滤波并行；每颗星一个 160 线程 block，控制线程与 128 个服务线程协作；候选分批 | 原有方向性 greedy 段生长和 flux 顺序仍有单线程部分；它们的所有权/顺序属于科学语义。刻画仍有有序浮点链和慢星拖尾。此前分区原型完整检测仅快 1–2%，已撤回 |
| 固定 PSF 与 SA PSF | 已有跨帧任务 cohort 和动态领任务 | 每颗星保留完整求解状态；SS 固定 PSF 使用 256 样本窗口，IC/LN 使用既有 64 线程实现 | 求解迭代与收敛依赖前一步；不同星点独立。SS 256 线程版本的寄存器/共享状态会影响驻留，值得评估 32/64 线程服务 64 样本，但必须保留原 64 样本有序 dot 和四条 residual 链 |
| SS RCR、LN relative RCR | SS 已跨帧批处理；LN 使用已有协作实现 | 有序选择与独立分量已经协作；部分标量导数和迭代仍有长链 | 修改加法结合顺序需要最终影响证据。只取符号的 ordered derivative 可研究严格误差界和原序回退，不能直接换普通 reduction |
| 配准匹配及畸变 | 初始匹配和 `DistortionState::advance/prepare_final` 仍逐状态协调；独立 spline 求解已经 cohort | 新 Simplifier 按树节点并行；DDM 矩阵构造/更新并行，正确器及 spline solve 每模型主要一个 block；orthogonalize 仍单线程 | 同一状态的迭代、Arnoldi 正交化顺序、三角解的前后项存在依赖；模型、坐标分量和部分准备工作之间独立。已有 cohort 不代表 188 个 SM 都有足够任务 |
| LN 完整阶段 | 检测准备受预算约束，原 PSF cohort；候选与最终模型保留原顺序 | relative RCR 和精确整数 centroid 已优化；TPS/稀疏支持等保持原流程 | 候选排名、最终参考选择和空间场依赖前序结果；当前收益需要完整选择与模型阶段测量，不能只引用一个 RCR 内核 |
| LPS | 一个 context 持有复用 workspace，mutex 串行各帧 | 像素内核、排序和 line statistics 已并行；column→读边界归一化→row 有科学依赖 | wavelet 层有依赖。实测关键运算管线已经繁忙，增加 context/stream 不能当作整段收益；应先估算省掉重复运算的上限 |

## IC 比 SS 慢的实际来源

当前 F16 预热后，分别只捕获一个统计或检测算子。所有完整 IC/所需 SS 数值和检测数组检查通过，关闭后资源为零。

| 当前算子 | 调用墙钟秒（剖析环境） | GPU kernel 并集秒 | 时间线内空隙秒 | kernel 数 | 实际 scratch 峰值 GB / 原准入 GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| IC 完整统计 | 0.357808 | 0.228325 | 0.116392 | 484 | 3.337 / 7.958 |
| IC 检测与刻画 | 0.190213 | 0.138148 | 0.038226 | 133 | 1.973 / 5.542 |
| SS 所需统计 | 0.013200 | 0.004556 | 0.008270 | 28 | 0.500 / 2.040 |
| SS 检测与刻画 | 0.180933 | 0.130637 | 0.036728 | 131 | 1.973 / 5.542 |

差额主要是 IC 完整统计工作，而非检测与刻画慢 2.7 倍。IC 统计的主要 GPU 时间为四次 b3_2d（64.96ms）、20 次 precise_moments（34.54ms）、17 次 image_moment_rows（29.51ms）及背景修复/插值；检测的主要时间为刻画（IC 82.79ms、SS 77.35ms）和 greedy grow（26.24ms、25.03ms）。这些都是代表帧的定位证据，不能相加外推整段或 full20。

实际峰值不能直接充当准入上界。完整统计仍持有多个 wavelet/smooth、clipped、background/residual/Sn 距离数组，且 Thrust 的 radix sort 会另申请对齐 alternate keys 和当前 CUB 临时区。检测的 segment 数依图像内容变化。要收紧 caps，须覆盖这些容量、临时区、分支和生命周期。

## 八帧宽度的整段门槛

当前 helper 的四帧上限是已验证的组织选择，并非所有情况下都由预算卡住。八份原 IC caps（63.668GB）及八张输入（1.973GB）低于完整请求的 88,674,926,592B GPU 上限。私有隔离回放的总 cap 设为 88 GiB（94,489,280,512B），管理峰值实测 65,644,732,416B，仍低于该完整请求上限；它不代表生产总 cap 被放宽。仅在私有 helper 中允许八帧，使用八张不同真实全分辨率输入，比较完整 IC/SS（包括相同的 PSF cohort、汇总和 RCR），未降低 native caps，未增加阶段间并发。

| 八张真实输入的完整测量 | 四帧组织前后均值秒 | 八帧组织秒 | 实际减少 |
| --- | ---: | ---: | ---: |
| IC | 4.213073 | 4.016285 | 0.196788 秒，4.67% |
| SS | 4.507142 | 4.350220 | 0.156923 秒，3.48% |

32 项科学字段和目录/PSF 数组对比一致。8587 次分配全部释放，8745 个事件全部退休，物理设备峰值 24.940GB，未靠 GC 完成关闭。收益没有达到当前投入门槛：不扩大生产默认宽度，不为宽度单独继续收紧 caps 或运行 full20。保留当前已验证四帧组织；进一步组织应解决争用、任务粒度和有序链，而非假定更多帧必然更快。

## 当前配准与 LPS 硬件证据

3454 三帧完整初始匹配+畸变回放保持全部模型/坐标网格一致，GPU span 2.645648 秒，kernel 并集 2.514284 秒，空隙 0.130530 秒。DDM corrector solve 累计 0.311513 秒、LU solve 0.185996、spline solve 0.169856；初始 cooperative DLT 0.181324，orthogonalize 0.126670，tree layout 0.113285。DDM solve 的 gridX 为 1 或少数组，gridY 代表独立模型；仍需结合实际模型数与拖尾分析。外层状态准备与初始匹配逐帧协调也值得研究。3.831MB 的 CUDA 复制及约 2.004 秒 CPU memcpy API 包含等待，不能称为通信耗时。

3454 真实 LPS 预热后 span 0.412670 秒，kernel 并集 0.402476 秒，含复制的空隙仅 0.003025 秒。主要 kernel 累计：radix sort 0.122222 秒、Gaussian 0.094085、Keys 0.077215、Mitchell 0.036543、median 0.028014。最终像素 digest 与旧已验证回放一致，35 次设备分配全部释放，关闭后资源为零。

独立 NCU 捕获中，size257 Gaussian 约 9.737ms，SM throughput 88.39%、活跃 warp 94.65%、FMA-heavy 管线 70.78%，DRAM active 2.66%；所测 Keys 约 8.422ms，SM/FP64 管线 85.65%、活跃 warp 61.93%、DRAM active 1.83%。这是具体内核的证据，不是整个 GPU 或完整链路已到硬件上限的结论。LPS 的帧并发和局部省时方案必须先通过整段收益估算。

剖析控制器的停止/导出会增加 Python 包围墙钟，LPS/配准回放报告中的包围时间不作正常计时对比；GPU 时间线和 NCU 计数用于定位，正常完整阶段才用于收益验收。

## 当前交付顺序

Claude 新提交 6882c60a 基于 17bad62e，拥有 DI 生命周期、融合快速坐标及 warp 共享采样头范围。root 在 PRO 6000 上独立冻结构建并验证后，经 400870a6 合并新提交，旧 619ad209 未合并。三帧真实完整 DI 的前后对照均值 1.539742 秒降至 0.851162 秒，减少 44.72%；两份共 1.973GB 最终数组逐位一致。原计划 cap 内峰值 2.762GB，三帧几何只分配三次；Nsys 分配 2892→45、stream 同步 2900→53、时间线空隙 0.614392→0.058947 秒。低 cap 回退、queued LUT 后失败、第一块无效网格、已消费块后的次序错误、递增块容量及同上下文恢复通过，137 项相关检查通过。

完整 full23 从全部原始输入独立重建母版和 20 张链路。12 个母版平面、全部 IC 23 项统计与 IC/SS 科学字段、六份最终数组与 full22 一致；18 帧纳入、F25/F31 配准失败保持一致。对官方的既有差异保持：II 最大误差 0.2298483、DI 图像 0.2104547、DI 权重 0.1543807，低/高剔除分别 216/404 像素不同。该结果证明优化保持上一 GPU 科学结果，不证明官方全流程对齐。

| 完整阶段墙钟 | full22 秒 | full23 秒 |
| --- | ---: | ---: |
| 母版 | 0.991410 | 1.441723 |
| Light 校准及 IC | 15.602644 | 13.378878 |
| LPS/CC/SS | 22.435920 | 20.804861 |
| 配准，含目录准备 | 20.689354 | 16.305160 |
| LN 参考 | 5.915884 | 4.443762 |
| 最终 LN | 8.129897 | 4.930270 |
| II | 4.458777 | 4.471783 |
| DI | 9.735102 | 5.472481 |
| 端到端 | 94.564795 | 80.034753 |

阶段窗口包含原标签之外的 IC/LN cohort 工作及当前 `sa_parallel_detect`；不把逐帧重叠调用相加，也不把上表当作总时间的互斥分解。当前单类 callable 为 SA match 8.874200 秒、IC parallel prepare 8.594339、LPS 8.261353、DI 5.470936、SS PSF 3.080421、SS RCR 2.199148。下一轮针对仍大的完整测量/匹配组织研究，避免为单个低收益方案重复 full20。

full23 FrameStore 读/H2D 8,631,168,000B，D2H 5,918,832,000B，写 5,918,859,600B，临时写/重复写/分配失败为零。管理 GPU 峰值 38,492,179,456B、RAM 601,440B；原生设备峰值 21,455,228,572B，18121 次分配全部释放，49030 个事件全部退休，设备/tensor/event/pinned/leaked 和待退休预算均关闭为零。独立 observer 的进程树 RSS 峰值 677,109,760B、系统 VRAM 峰值 32,588,005,376B，二者与管理/native 自有峰值口径不同。原生复制另包含算法内部 D2D 244,392,025,216B 和标量/目录传输，不能与 FrameStore 图像传输重复相加。

保持 54 行计划、fsync、精度标准及阶段间依赖。full21 的 18 个旧生成 NPY 共 5,918,517,504B 经当前 full23 文件 SHA256 一致验证后直接清理；保留 full22/full23、旧元数据/证据、原始/官方输入和源快照。已安装 3A8C 未替换，未打包、发布或恢复 200 张。

证据根：`C:/wbpp195_benchmark_20261008/official20_algorithm_v1/operator_parity_v1`。新增定位材料为 `measurement_current_ic_ss_breakdown_3454_v1.json`、`measurement_compute_width8_stage_v1/{report,decision}.json`、`nsys_registration_current_3454_v1/analysis.json`、`nsys_lps_current_3454_v1/analysis.json`、`ncu_lps_current_3454_{gaussian_pass_kernel,keys_kernel}_v1`、`di_lifecycle_root_gate_v1.json`、`full23_master_comparison_v1.json`、`obsolete_full21_npy_cleanup_v1.json`。完整报告为上一级 `operator_full20_v23_summary.json`、`operator_full20_stage_comparison_v23.json`、`operator_full20_gpu_comparison_v23.json`、`operator_full20_final_comparison_v23.json`。

## 当前组合 full24

当前冻结 source27 / native90319BE6 在同一原始 35 张输入和同一请求下独立重建母版及 20 张链路。正常 CLI 墙钟为 **71.023355700 秒**，相较 full23 减少 **9.011396800 秒**，官方基线除以该时间为 **7.503891273 倍**。距离 53.295154 秒还需减少 17.728201700 秒；没有 10 倍不可达的证据，也没有降级目标。已安装 3A8C 保持原样。

本次组合使用 dc338c91 参考统计精确选秩、ed6dda1d LPS 精确 median/MAD、f14e77b2 暗场精确统计及八行 block、3628a3d4 Gaussian/Keys 运算复用，以及 root72192e4e 的 SS prepared model 64 线程/64 窗口。64 窗口保留原有 64 样本 normal tile、四条残差链、样本、模型、迭代和收敛条件；消除了 prepared model 每个 SM 仅一个驻留 block 的限制，实际 worker 上限 188→1128。固定标签改为 native 查询的 sample_window、block_threads 和 sampling_route；IC/LN 仍走原 legacy64。

| 完整阶段墙钟 | full23 秒 | full24 秒 |
| --- | ---: | ---: |
| Light 校准及 IC | 13.378878 | 12.881150 |
| LPS/CC/SS | 20.804861 | 13.383703 |
| 配准，含目录准备 | 16.305160 | 16.324866 |
| LN 参考 | 4.443762 | 4.292254 |
| 最终 LN | 4.930270 | 4.905352 |
| II | 4.471783 | 4.001953 |
| DI | 5.472481 | 5.485189 |
| 端到端 | 80.034753 | 71.023356 |

逐帧 LPS callable 8.261353→3.526915 秒，SS PSF cohort 3.080421→1.162713 秒。当前完整阶段的明显收益来自重复算术/加载的复用和更多独立星点驻留；不是局部速度的外推。阶段窗口和 callable 口径不同，重叠区间不相加。

12 个母版平面、20 帧全部 IC 23 项统计及科学字段、20 帧 SS 科学字段及所需统计、六份最终数组与 full23 逐位一致。18 帧纳入和 F25/F31 的失败保持。对官方的 II、DI、权重及 216/404 个低/高剔除像素差异均未消失；这次通过的是优化前后结果保持，不能称为官方全流程对齐。

FrameStore 图像读/H2D 8,631,168,000B、D2H 5,918,832,000B、写 5,918,859,600B，临时写/重复写/分配失败为零；管理 GPU 峰值 38,738,784,256B、RAM 601,440B，native 自有峰值 21,455,228,572B。18120 次分配全部释放、49029 个事件全部退休，设备、tensor、event、pinned、leaked 和所有待退休预算关闭为零。native 内部 D2D 146,736,524,416B，相比 full23 的 244,392,025,216B 降低，不能和 FrameStore 字节重复计数。observer 进程树 RSS 峰值 639,705,088B、系统 VRAM 峰值 30,354,604,032B，仍是另外两种口径。

当前最大两个 callable 为 IC parallel prepare 8.794636 秒和 SA match cohort 8.879619 秒。新采样使用相同 90319BE6 和 source27：三张真实完整配准中初始匹配调用共 0.357472 秒，畸变 cohort 2.332655 秒；模型系数和正反坐标网格保持一致。仅把初始匹配逐帧循环变并发，理论覆盖有限，暂不实现。畸变仍有少量模型/block、单线程正交化和树布局、顺序三角解链；当前源码和时间线需要一起评估整个畸变组织，不能把已有 batch 当作并行充分。这次剖析的包围墙钟包含 profiler 停止，不能用它替代正常阶段吞吐。

候选门槛证据为 `combined_ss64_root_gate_v1.json`、`claude_three_selectors_root_gate_v1.json`、`claude_lps_resample_root_gate_v1.json`，本次完整报告为上一级 `operator_full20_v24_summary.json`、`operator_full20_stage_comparison_v24.json`、`operator_full20_gpu_comparison_v24.json`、`operator_full20_ss_intermediates_v24.json`、`operator_full20_final_comparison_v24.json` 及 `full24_master_comparison_v1.json`。Claude 98cd4b17 host combine、6efe6d6f DI angle 和 e91a5ed0 Mitchell 仍待 root 评审，不在 full24 内。fsync、精度策略、阶段间依赖和预算上限不变。
