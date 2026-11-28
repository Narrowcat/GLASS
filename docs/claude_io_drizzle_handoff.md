# Claude 并行分支交接：读写头尾、Drizzle 精确加速、PSF/RCR 建议

分支 `claude/io-drizzle-exact`，worktree `C:/Users/ljs/WORK/astro/gpuwbpp_claude_io`，
基于 09207cbe。三个提交都只改不影响科学结果的实现，默认路径的输出与基线逐字节一致。
没有在 pro6000 上编译 native、跑 GPU、跑仓库测试或 full20；这些留给你按自己的节奏做。

## 提交

| 提交 | 范围 | 目标 |
|---|---|---|
| 5bdff99c | `engine/wbpp_raw_reader.py` | 母版阶段约 8s 的 GPU 空等、compute 等 cache 的 8.0s、background 等待 56.8s |
| 1ab5d952 | `wbpp_independent._snapshot_inputs` | input_provenance 2.8s |
| ea4c5036 | DI kernel/header/bindings、`drizzle_memory_requirements`、一条计划测试、`tools/drizzle_lut_ab` | DI 15.9s 中的 FP64 accumulate |

### 1. 原始 FITS 读取（5bdff99c）

问题：一个 stripe 的读取和 F64 转换全程持有 reader 级 RLock；临时量按 24 字节/像素计入
transient，约 9.5MB payload 就占满 64MiB transient。4 个 prefetch worker 实际串行，
写盘 chunk 也要排队。

改法：BITPIX=16、BZERO=32768、BSCALE=1、无 BLANK 的平面直接按文件偏移读大端码值，
再查 65536 项表。表的每一项就是原公式作用在该码值上的结果：
RAW_F32 为 float32(float64(u)/65535)，SA_F32 为 float32(u)*(float32(1)/float32(65535))，
RAW_U16 为码值本身，所以逐位等价。锁只保护头信息和表缓存。scratch 固定为
256Ki 元素的块（码值加 intp 索引）。推荐 stripe 取 transient 的四分之一（`_TRANSIENT_SHARE`），
可以同时容纳 4 个解码。预算上限不变。其他布局（浮点、有符号、缩放、BLANK）仍走原 astropy 路径，
报错信息不变。

见证（只用 CPU）：65536 个码值、随机 1531×1907 平面、三种 profile、六种对齐/不对齐分块，
与旧 reader 逐字节一致。一张真实 9600×6422 light 上，RAW_F32 单线程 0.70→1.99GB/s，
4 线程 6.31GB/s，输出逐字节一致。

### 2. 输入哈希并行（1ab5d952）

每个文件仍在哈希前后各取一次 stat 签名，签名不同就报 input_changed。最多 8 个线程并行；
记录按原顺序写回；所有已启动的读取结束后，按原顺序抛出第一个错误。

### 3. Drizzle 快速模式的精确面积表（ea4c5036）

快速（LUT）模式下的 drop 只由四个整数决定：子像素 ix、iy（0..100）、角度 0..90、
长度 0..10，再加上 scale。3×3 候选源像素的重叠面积另外只依赖 drop shrink 和 kernel。
每个 workspace 用和逐像素路径相同的设备函数（`lut_shape`、`quad_bounds`、`kernel_area`）
算一次面积表：10.2M 个 drop × 9 个 double，共 735MB；按角度分 91 次 launch，避开显示 GPU 的看门狗。
accumulate 只算出索引并读 9 个面积，候选顺序和 `<=1e-16` 跳过规则都不变；
索引越界或输入非有限时回到逐像素路径。

单色 LN 曲面只依赖参考像素，改为每次 launch 先按参考行填一次（多留一行余量，余量外仍逐像素计算），
不再每个输出像素各算一次。每个线程独占自己的输出像素，所以 F32 累加值放在寄存器里，
更新序列与原来完全相同。快速模式下原先算出又被覆盖的角点 quad 不再计算。
非快速路径和所有算术顺序都没有改动。

两个缓存都可选。`DrizzleWorkspace` 通过原有的 `reserve()` 计入预算，
`info()` 里记录 builds 和 fallbacks；预算不够时跳过缓存，逐像素计算，结果相同。
`drizzle_memory_requirements` 新增 `overlap_lut_bytes`（快速模式）和 `ln_row_cache_bytes`，
所以阶段准入已包含它们。

见证：用 `tools/drizzle_lut_ab` 独立 A/B（RTX 4060 Ti sm_89，CUDA 12.8），与 09207cbe 的 digest 全部一致：
- 185 个小规模组合：kernel 0/1/2 × scale 1/1.5/2/3 × shrink 0.9/1/0.5 × 五种旋转，
  另加 homography、无 LN/无剔除、kernel 3/4/6；
- 6 个 RGGB 三通道 CFA 组合；
- 一张 9600×6422→19200×12844 的单色 LN+剔除帧，两份 1.97GB 输出逐字节一致。

全尺寸单帧 accumulate 耗时 2678→452ms（只开面积表 845ms，只开 LN 行缓存 2258ms），
另加一次性建表 123ms。

## 请你做的验证

1. 编译 native，跑 `tests/test_wbpp_raw_reader.py`、`test_wbpp_independent*.py`、
   `test_wbpp_drizzle_*`、`test_wbpp_frame_store.py` 及你常用的整组。
2. 在 PRO 6000 上用 harness 做一次 A/B，或用项目内 resident workspace 对比
   `drizzle_accumulate`（legacy 函数不带缓存），比较输出字节。
3. 按你的节奏计时：阶段 span 和 full20。

## 风险和可能要调整的地方

- 计划里多出 735MB 的 DI 面积表。小预算压力测试里，原本刚好放得下的 DI 准入可能失败；
  也可能在 `reserve` 通过后被 job transfer context 拒绝，计入 allocation_failures。
  workspace 会退回逐像素路径，结果不变，但计数会变。
- 有断言计划精确数值或 `info()` 键集合的测试需要更新。
- `_TRANSIENT_SHARE=4` 可以调；写盘 chunk 也用 transient。
- DI 的阶段耗时里，除 accumulate 外，每个 chunk 还有约 2 次同步、几次分配和 `cudaMemGetInfo`。
  宽 19200 时 geometry_rows 为 54，每帧约 238 个 chunk。建议用 nsys 拆一次 DI 阶段再决定是否加大 chunk。

## PSF / RCR 建议（都可以做到逐位等价）

依据：SS `fit_catalog` 的 issue active 为 1.64%，每条指令 53 个周期里有 38.4 个是 barrier 等待；
RCR 的 issue 为 0.048%，barrier 约占 71%。

PSF（`wbpp_psf_cooperative.cuh`）：
1. `finish()` 现在由 lane 0 独自遍历全部 n 个样本，包括 FP64 kernel 求值和 `ordered_mad`；
   Auto 模式下每颗星要做 5 次。逐元素量（|残差|、v>0、椭圆内判定）可以全 block 并行写进 scratch；
   flux/signal 仍由 lane 0 按 k 顺序累加。MAD 用已有的精确 `median_cooperative`：输入经过 fabs，
   都是非负且非 -0，任何精确的 rank 选择都给出相同的位。
2. `prepare()` 里 n<1024 的 median 由 lane 0 串行做，可以改用基数 rank（负值仍走现有回退）。
   `kept` 压缩改成保序的 ballot+prefix；求最大值改成并行归约（样本都是有限值，max 与顺序无关）。
3. SS window256 是 256 线程、162 寄存器，所以每个 SM 只能放 1 颗星，lane 0 做 QR/trust_step 时整个 SM 空着。
   这正是 persistent pool 在 SS 上只有 1.85×、IC_legacy64 有 4.2× 的原因。改成一颗星对应 32 或 64 线程，
   SAMPLE_WINDOW 取 64：normal 的 64 样本 tile 依次累加、残差的 4 条链按全局下标（尾部在全局 n4 处），
   都与窗口大小无关，所以结果逐位相同。每个 SM 能驻留的星数从 1 提到 6–12，其他星的并行段可以掩盖串行控制。
4. `normal_cooperative` 每个 tile 只有 35/256 个 lane 在做点积。把每个条目的 8 条 FMA 链分给 8 个 lane，
   再用 shuffle 按固定合并树合并，依赖链从 64 级降到 8 级加 3 级合并。
5. LM 的 factor/trust_step 是真实的逐星依赖，不必并行，靠第 3 条提高占用率来掩盖。

RCR（`wbpp_measurement_rcr_cooperative.cuh`）：
1. `objective()` 的导数只用于符号判断：`ffirst>=0`、`ffirst*fsecond>0`、`derivative*ffirst>=0`。
   可以并行求和，并给出误差界 2·(n·u·Σ|terms|) 再加一个绝对保护量（如 1e-150）。
   |并行和| 大于这个界时，它的符号就是顺序和的符号；否则回退到 lane 0 的原顺序求和。
   控制流和最终 a+b 不变。这里每次求值都去掉一条 O(n) 的串行链，每轮剔除可能有几十次求值。
2. `median_work`（L1 中位数）：d5817a3a 的 `exact_rcr_select` 已经协作复现了原分区序列，这一条已完成。
   如果还想更快：先用基数 rank 取值，值非零时位模式唯一，直接用；值为 ±0 时再走现有的精确选择。
3. `at_one()` 的四条累加链分给 4 个 lane，各自按原顺序累加，再按原规则配对合并。
4. 外层每轮只剔除一个样本，这个迭代结构属于算法本身，保持不变。
