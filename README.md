# GLASS — GPU-Accelerated Light & Astro Stacking System

**GLASS** 是一款面向深空天文摄影的本地 NVIDIA CUDA 预处理与叠加加速引擎。当前 **R21 PixInsight 集成版**直接接入本机 **PixInsight 1.9.5 原生 WBPP 3.1.2 面板**，完整保留原界面布局、7 个标签页操作习惯、预览、进程图标与宿主星图解析能力，同时将校准、星点检测与 PSF 测量、配准与薄板样条畸变校正（TPS）、局部归一化（LN）、大尺度剔除（LSR）、主帧叠加与 Drizzle 等重计算流程全面交由 GPU（默认纯 FP64 精度）执行。

---

## 一、实测加速效果与精度（20 帧 / 200 帧全链路对照）

所有对照均在 **PixInsight 1.9.5（build 1706）/ WBPP 3.1.2** 自动化端到端环境下以**完全一致的 190 项全局参数与分组覆写**执行，均启用全链路重负载（CosmeticCorrection 进程图标 + 线性条纹扣除 LPS + 暗场优化 + TPS 畸变校正 + 局部归一化 LN + 大尺度剔除 LSR + 自动像素剔除 + 2× Drizzle），计算精度均为 **纯 FP64**，原始数据与输出均位于本地 NVMe SSD。

- **20 帧数据集（`full35`）**：5 Bias + 5 Dark + 5 Flat + 20 Light（共 35 帧，QHY600M 9600×6422，6165 万像素，单色 Hα）
- **200 帧数据集（`full200`）**：20 Bias + 20 Dark + 20 Flat + 200 Light（共 260 帧，9600×6422，6165 万像素，单色 Hα）

### 1. 三卡实测耗时与加速比（PI 1.9.5 端到端）

表格中 20 帧及 PRO 6000 200 帧列出最优轮次耗时（括号内附两轮实测值），加速比分别按纯后端计算耗时与 PixInsight 宿主端到端总耗时（含面板桥接、FITS 导出及自动打开成品窗口）相对同机原生 WBPP 3.1.2 基准核算：

| 显卡 / 显存 / 架构 | 测试主机 CPU / 内存 / 盘 | 数据集 | 原生 WBPP 3.1.2 | GLASS 后端耗时（加速比） | GLASS PI 端到端（加速比） | 峰值显存 / 峰值占盘（临时溢出写） |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **RTX PRO 6000**（96 GB, `sm_120`） | i9-14900KF / 64 GB / NVMe | 20 帧 `full35` | 487.11 s | **53.03 s**（58.91/53.03 s，**9.19×**） | **64.89 s**（72.04/64.89 s，**7.51×**） | 91.9 GiB / 7.6 GiB（溢出 0.0 GiB） |
| **RTX PRO 6000**（96 GB, `sm_120`） | i9-14900KF / 64 GB / NVMe | 200 帧 `full200` | 4072.38 s（67.9 min） | **580.15 s**（580.15/592.50 s，**7.02×**） | **598.09 s**（9.97 min，**6.81×**） | 93.1 GiB / 28.3–46.9 GiB（溢出 24.5 GiB） |
| **RTX 5080**（16 GB, `sm_120` 主显） | i7-13700KF / 64 GB / NVMe | 20 帧 `full35` | 461.99 s | **125.97 s**（128.22/125.97 s，**3.67×**） | **140.68 s**（145.24/140.68 s，**3.28×**） | 10.5 GiB / 7.6 GiB（溢出 0.0 GiB） |
| **RTX 5080**（16 GB, `sm_120` 主显） | i7-13700KF / 64 GB / NVMe | 200 帧 `full200` | 4253.75 s（70.9 min） | **1654.64 s**（27.6 min，**2.57×**） | **1673.28 s**（27.9 min，**2.54×**） | 10.6 GiB / 82.6 GiB（累计溢出 201.9 GiB） |
| **RTX 4060 Ti**（8 GB, `sm_89` 副卡） | i7-13700KF / 64 GB / NVMe | 20 帧 `full35` | 461.99 s | **218.84 s**（219.70/218.84 s，**2.11×**） | **234.09 s**（235.25/234.09 s，**1.97×**） | 6.2 GiB / 7.6 GiB（溢出 0.0 GiB） |
| **RTX 4060 Ti**（8 GB, `sm_89` 副卡） | i7-13700KF / 64 GB / NVMe | 200 帧 `full200` | 4253.75 s（70.9 min） | **3391.27 s**（56.5 min，**1.25×**） | **3412.44 s**（56.9 min，**1.25×**） | 6.2 GiB / 82.9 GiB（累计溢出 242.0 GiB） |

### 2. 数值一致性与跨卡逐位一致性

- **三卡跨架构输出逐位一致**：同一编译产物在 **RTX PRO 6000（`sm_120`）**、**RTX 5080（`sm_120`）** 与 **RTX 4060 Ti（`sm_89`）** 上执行 20 帧 `full35` 与 200 帧 `full200`，全部 **19/19 项终产物浮点数组（Master Bias / Dark / Flat、Master Light 像素/权重/高低剔除图、2× Drizzle 像素/权重/剔除图）SHA-256 100% 逐位一致**，显存与文件句柄收尾零残留。
- **与原生 WBPP 3.1.2 精度对齐**：35 帧标准校准+配准+LN+叠加同批对照中，自动参考帧与全部主帧 6165 万像素与原生 WBPP 逐位对齐；200 帧开启 TPS 畸变校正 + LN + LSR + 2× Drizzle 全重算子链路下为高精度数值一致（中心 90% 区域 ImageIntegration / Drizzle 均方根残差约为背景噪声的 0.26%，Pearson 相关系数 0.9999999999）。

### 3. 影响实际加速比的四个关键因素

1. **流程算子复杂度**：开启 LPS、TPS 畸变校正、LN、LSR、2× Drizzle 等重计算环节时，GPU 大规模并行优势充分释放（PRO 6000 达 7–9 倍）；若仅开启基础校准+配准+叠加的轻量流程，FITS 读写与导图开窗占比升高，实测加速比约为 2.6–2.9 倍。
2. **输出盘介质**：**务必将 Output Directory 放在本地 NVMe / SATA SSD**。外接 USB 机械硬盘在写出主帧与落盘暂存时会造成显著 I/O 等待。
3. **显存容量与 FP64 算力比**：R21 默认以纯 FP64 执行科学主链路并自动启用分级流式存储。游戏卡（尤其 Ada `sm_89` 如 RTX 4060 Ti 8 GB）受限于消费级架构 1:64 的原生 FP64 吞吐比以及 200 帧超出显存后的本地 SSD 分级换入换出，200 帧重负载仍可稳定跑通但加速幅度（1.25 倍）自然低于 16 GB Blackwell（2.57 倍）与 96 GB 工作站卡（7.02 倍）。
4. **Windows WDDM 主显示卡预留边界**：在 Windows WDDM 下，若显卡同时承担系统主桌面合成（插着显示器且驻留 `dwm.exe`，如表中的 RTX 5080），单进程越过 `DXGI AvailableForReservation`（约占显存一半）会触发数十秒的内核桌面显存整理停顿，因此引擎自动将主显固定池控制在 `AvailableForReservation - 1 GiB`（RTX 5080 为 6.50 GiB）以换取最优总耗时；若主板带核显（iGPU）并将显示器接在核显上，使独立 N 卡作为纯计算副卡运行，GLASS 会自动识别并解锁完整 `DXGI Budget`（约 85%–90% 物理显存）。

---

## 二、运行环境要求

- **操作系统**：Windows 10 / Windows 11（64 位）
- **PixInsight**：已安装 **PixInsight 1.9.5**（内置原生 **WBPP 3.1.2**）
- **显卡与驱动**：
  - 已内置原生机器码架构：NVIDIA **Ada Lovelace（`sm_89`，RTX 40 系列）** 与 **Blackwell（`sm_120`，RTX 50 / RTX PRO Blackwell 系列）**
  - 驱动要求：支持 CUDA 13.2+ 运行时的较新 NVIDIA Windows 驱动（实测已验证 `596.21` 与 `610.88`）
- **内存与硬盘**：建议 32 GB 及以上系统内存；输出目录须位于本地固定磁盘 SSD（处理 200 帧 60MP 含 2× Drizzle 全链路时，8 GB / 16 GB 显卡实测峰值占盘约 83 GiB，建议预留 **100 GB 以上**可用 SSD 空间）

---

## 三、安装与配置到 PixInsight（便携包 3 步完成）

便携发布包 [**`GLASS-PixInsight-R21-win64.zip`（点击直接下载，137 MB）**](https://github.com/Narrowcat/GLASS/releases/latest/download/GLASS-PixInsight-R21-win64.zip)（亦可前往 [GitHub Releases 页面](https://github.com/Narrowcat/GLASS/releases/latest) 核对 `.sha256` 校验文件）已内置 Python 3.12 运行时、科学计算依赖与编译好的 `_glass_wbpp_native` CUDA 原生扩展，**不需要另行安装 Python、Conda 或 CUDA Toolkit**，也**绝不修改** PixInsight 安装目录内的任何文件或用户原有的 WBPP 缓存。

### 第 1 步：解压到本地可写目录

将便携压缩包解压到任意可写且路径不含特殊控制字符的本地目录（推荐本地 SSD），例如：

```text
D:\Astro\GLASS-PixInsight-R21\
```

保持目录内的 `setup-pixinsight.cmd`、`pixinsight\`、`src\`、`runtime\` 相对结构完整，不要单独把生成的 `GLASS.js` 拷离该目录。

### 第 2 步：运行一次安装脚本生成本机 `GLASS.js`

由于 PixInsight 的 `#include` 指令需要指向本机实际的 PixInsight 与解压目录路径，**首次解压或移动目录后**需生成一次本机 `GLASS.js`：

- **方式 A（推荐，一键自动配置并自检 GPU）**：双击运行目录内的 `setup-pixinsight.cmd`（源码树下亦位于 [`pixinsight/setup-pixinsight.cmd`](pixinsight/setup-pixinsight.cmd)）；若你的 PixInsight 安装在自定义路径，可在终端传入路径：

```cmd
setup-pixinsight.cmd "D:\Program Files\PixInsight"
```

- **方式 B（手动 PowerShell 命令）**：

```powershell
Set-Location D:\Astro\GLASS-PixInsight-R21
Remove-Item .\GLASS.js -ErrorAction SilentlyContinue
& .\runtime\python.exe .\pixinsight\install_wbpp_panel.py `
  --pixinsight "C:\Program Files\PixInsight" `
  --python .\runtime\python.exe `
  --output .\GLASS.js
```

> [!TIP]
> 传入的 PixInsight 根目录下应存在 `src\scripts\BatchPreprocessing\BPP-Main.js`。面板持久化配置与参考帧缓存默认存放在同级 `.glass-state\` 目录，与原生 WBPP 完全隔离。

### 第 3 步：加入 PixInsight 菜单并启动

1. 打开 PixInsight 1.9.5，点击顶部菜单 **`Script` → `Feature Scripts...`**。
2. 点击 **`Add`**，选择刚才的解压目录（如 `D:\Astro\GLASS-PixInsight-R21`），确认扫描结果出现 `GLASS` 后点击 **`Done`**。
3. 此后直接从 **`Script` → `Preprocessing` → `GLASS`** 启动面板（窗口标题显示 `GLASS — Weighted Batch Preprocessing 3.1.2`）。
   - 若仅临时运行一次，也可直接通过 **`Script` → `Execute Script File...`** 选中根目录下的 `GLASS.js`。

---

## 四、日常使用与注意事项

1. **操作习惯零门槛迁移**：面板布局与原生 WBPP 3.1.2 完全一致。在 `Bias` / `Darks` / `Flats` / `Lights` 或左下角 **`Directory`** 导入 FITS / XISF 素材，在 `Calibration`、`Post-Calibration`、`Pipeline` 配置分组关键字、CosmeticCorrection 进程图标、Drizzle、AutoCrop、Plate Solving 等，选好本地 SSD 上的 **Output Directory** 后可先点 **`Diagnostics`** 预检，再点 **`Run`**。
2. **输出隔离与自动开窗**：每次点击 `Run` 会在指定输出目录下创建独立子目录 `GLASS-<时间戳>-...`，不会覆盖原始素材或旧结果；运行结束后自动导出全部 Master FITS，在 Process Console 打印路径，并自动在 PixInsight 中打开最多 6 张主亮场成品图。
3. **默认精简中间落盘**：面板默认启用 `checkpoint_policy: "final"`，仅写出最终主帧与 Drizzle 成品以节省 SSD 写入并提升速度；若任务仅勾选校准、仅配准、显式保存 LN 图像或 FastIntegration 配准帧，对应终端图像会自动保留。
4. **安全取消与多卡选卡**：运行中点击 **`Cancel`** 会触发协作退出并自动回收子进程树、显存池与临时文件句柄。多显卡主机可在启动 PixInsight 前设置环境变量 `CUDA_VISIBLE_DEVICES`（填卡号或 `nvidia-smi -L` 查到的 `GPU-...` UUID）指定计算卡。

---

## 五、功能范围与当前已知边界

- **已覆盖主流单色与彩色工作流**：单色 16-bit/32-bit/64-bit FITS 与标准 XISF（无压缩 / zlib / lz4 / lz4hc / zstd）；全部 8 种 Bayer CFA 排列及 Bilinear / VNG / SuperPixel 去马赛克（含白平衡保留、CFA 2× Drizzle、CFA FastIntegration、RGB 自动合成）；带 `COLORSPC=RGB` 或 `CTYPE3=RGB` 标识的 3 通道 FITS 与 RGB XISF；Overscan、暗场优化、Pedestal、CosmeticCorrection 图标、LPS、选帧赋权（含交互式选帧器）、StarAlignment + TPS 畸变校正、LocalNormalization（含交互式参考帧选择）、LSR、Winsorized / Percentile / LinearFit / ESD / RCR 像素剔除、ImageIntegration、2× Drizzle、FastIntegration、AutoCrop、宿主 `ImageSolver` 星图解析及分步续跑。
- **平台与架构边界**：当前仅面向 Windows x64，内置 `sm_89`（RTX 40）与 `sm_120`（RTX 50 / PRO Blackwell）原生 CUDA 内核；暂不支持 macOS / Linux、AMD / Intel 显卡或更早期 N 卡架构（如 RTX 30 `sm_86` / RTX 20 `sm_75`）。
- **未接管的私有脚本钩子**：`usePipelineScript`（Event Script）与 `usePipelineBuilderScript` 自定义外部 JS 注入钩子未开放，勾选后会在 `Diagnostics` 阶段明确提示拒收；未带标准 RGB 标识的普通三维 FITS 立方体亦会显式拒收以免误判光谱/时序数据。
- **FITS 头卡说明**：导出 FITS 的科学像素与 WCS 坐标严格对齐，软件标识与生成时间等非科学辅助头卡按 GLASS 规范写入。

---

## 六、常见问题排查（FAQ）

1. **`Feature Scripts` 添加目录后看不到 `GLASS`，或启动报错找不到 `BPP-Main.js`**
   - 解压后未执行 `setup-pixinsight.cmd`，或移动了目录 / 更换了 PixInsight 安装盘符。重新运行一次 `setup-pixinsight.cmd`，再进 `Feature Scripts → Regenerate` 即可。
2. **提示要求 PixInsight 1.9.5 / WBPP 3.1.2**
   - 本面板直接挂载在 WBPP 3.1.2 宿主脚本之上，请将 PixInsight 更新至 1.9.5（build 1706 及以上）。
3. **报错 `cuda_unavailable` 或显存初始化失败**
   - 检查显卡是否为 RTX 40 / RTX 50 / PRO Blackwell 系列且驱动已更新至支持 CUDA 13.2+ 的版本，并关闭占用大量显存的游戏、渲染器或本地大模型进程后重试。
4. **输出速度明显偏慢**
   - 检查 Output Directory 是否指向了机械硬盘、NAS 映射盘或 USB 移动硬盘（切换至本地内置 NVMe SSD 即可恢复正常吞吐）。

---

## 七、命令行调用、源码开发与文档索引

除 PixInsight 面板集成外，GLASS 亦可作为独立 JSON CLI 与 Python 库运行：

```powershell
# 便携包独立 JSON CLI 入口
.\glass-agent.cmd wbpp-independent-schema
$env:GLASS_WBPP_PRECISION = 'all=fp64'
.\r21.cmd --request C:\astro\job.json --output C:\astro\jobs\target-01\output

# 开发环境安装与回归测试
py -3.12 -m pip install -e ".[dev,report]"
glass doctor --allow-cpu-only
py -3.12 -m pytest
```

- [PixInsight 面板英文简明指南](pixinsight/README.md)
- [独立 WBPP 引擎请求契约与 Python API](docs/wbpp_independent_api.md)
- [Agent / CLI JSON 接口文档](docs/agent_api.md)
- [R21 便携包构建、原生编译与基线记录](releases/r21/README.md)
- [R21 请求配置示例](releases/r21/request.example.json)
- [项目架构概览](docs/project_overview.md)
