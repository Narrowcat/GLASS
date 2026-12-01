# GLASS for PixInsight (R21)

The panel requires **PixInsight 1.9.5** (with **WBPP 3.1.2** installed) on 64-bit Windows with an NVIDIA Ada (`sm_89`, RTX 40) or Blackwell (`sm_120`, RTX 50 / RTX PRO Blackwell) GPU and a CUDA 13.2+ driver.

For the full Chinese user guide, 3-GPU benchmark tables, and FAQ, see the repository root [`README.md`](../README.md).

## Quick Setup (3 Steps)

1. Download [**`GLASS-PixInsight-R21-win64.zip`**](https://github.com/Narrowcat/GLASS/releases/latest/download/GLASS-PixInsight-R21-win64.zip) from [GitHub Releases](https://github.com/Narrowcat/GLASS/releases/latest) and extract `setup-pixinsight.cmd`, `pixinsight/`, `src/`, and `runtime/` together into a writable local SSD folder (for example `D:\Astro\GLASS-PixInsight-R21`).
2. Generate the local `GLASS.js` entry script once after extracting or moving the folder:
   - Double-click `setup-pixinsight.cmd` (or run `setup-pixinsight.cmd "D:\Path\To\PixInsight"`), **or** run manually:
     ```powershell
     Set-Location D:\Astro\GLASS-PixInsight-R21
     Remove-Item .\GLASS.js -ErrorAction SilentlyContinue
     & .\runtime\python.exe .\pixinsight\install_wbpp_panel.py `
       --pixinsight "C:\Program Files\PixInsight" `
       --python .\runtime\python.exe `
       --output .\GLASS.js
     ```
3. In PixInsight 1.9.5, open **Script → Feature Scripts… → Add**, select the bundle folder, click **Done**, then launch **Script → Preprocessing → GLASS** (or run `GLASS.js` directly via **Script → Execute Script File…**).

## Operational Notes

- Each **Run** creates a fresh `GLASS-…` subdirectory inside the chosen **Output Directory** (use a local NVMe/SATA SSD; reserve ≥ 100 GB free space for 200-frame 60MP Drizzle workflows).
- Completed Light Masters and calibration Masters are exported as FITS, listed in the Process Console, and up to six Light products open automatically.
- Interactive runs default to `checkpoint_policy: "final"` to minimize intermediate disk writes while preserving terminal outputs for calibration-only, registration-only, explicit LN, and FastIntegration workflows.
- Persistent panel state and reference caches live in `.glass-state` under the independent `GLASS` settings namespace and never touch native WBPP caches or PixInsight installation files.
- Click **Cancel** for cooperative shutdown and automatic process-tree / GPU pool cleanup. On multi-GPU systems, set `CUDA_VISIBLE_DEVICES` (ordinal or `GPU-…` UUID) before launching PixInsight.
- See [`docs/wbpp_independent_api.md`](../docs/wbpp_independent_api.md) for supported input formats and product contracts.
