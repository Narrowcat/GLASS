# R21 portable baseline

The last production **GPUWBPP-sm120-staged-fb520f1e** bundle used the Python engine at `fb520f1eedf047891c19cf0590b4f3b6ef9f708b` and the WBPP extension built from `bb67d09e80e6e2798f568f91e72f2b6c1dbddc8e`. The deployed CPython 3.12 x64 extension has SHA-256 `e50f5e53ea96809210110718cc3e280f432b189443425479b7fc332f5fbb3428`. The release targets Windows and the RTX PRO 6000 (SM120). The development archive records both original source revisions. The baseline preserves the native file tree identified by the [native source lock](native-source.lock.json). The [payload lock](payload.lock.json) identifies each shipped file and the original deployment manifest.

## Run one job

Extract the ZIP to a writable local directory. From the directory containing `runtime`, run the following PowerShell commands. Use a separate job parent for each request. The launcher writes `compute_precision.json` next to the output directory and the engine writes `job.json` inside it.

```powershell
.\glass-agent.cmd wbpp-independent-schema
$env:GLASS_WBPP_PRECISION = 'all=fp64'
.\r21.cmd --input C:\astro\raw --output C:\astro\jobs\target-01\output --gpu 0
```

The [R21 example](request.example.json) enables adaptive batches, background transfers and rolling measurements with data hashing disabled. Supply your raw FITS groups and adjust the science parameters for your data. Use an absolute path for an explicit reference image. Input and output arguments on the command line resolve from the caller's directory. The example includes no job deadline. The original shipped `job.example.json` remains available for historical comparisons.

The `r21.cmd` launcher defaults to `request.r21.json`. Supply `--request your-job.json` to select your own request. The portable entry calls `glass.api.run_wbpp_independent_job` directly, prints a JSON result and returns a nonzero exit status on failure. A staged request uses the same entry with `processing.mode` set to `calibrate_only`, `post_calibrated` or `align_masters`. Inspect the schema for the frame, producer manifest or master image fields required by your mode. [Engine API](../../docs/wbpp_independent_api.md)

## Rebuild the portable ZIP

The original release reused the CPython 3.12.10 runtime and dependencies from **GPUWBPP-sm120-staged-40e39607** (R20). Extract that portable artifact, then supply its directory and the pinned R21 WBPP extension. The original R20 `requirements.lock` describes the wheels before the engine overlay. The file-level lock is the identity of the final package. The archived input locations and the R20 ZIP hash are listed in the [source inventory](evidence/sources.json).

Run these commands from the repository root with Python 3.12. The output path must be new and on a volume supporting hard links, such as NTFS.

```powershell
$base = 'C:\artifacts\GPUWBPP-sm120-staged-40e39607'
$native = 'C:\artifacts\bb67d09e\_glass_wbpp_native.cp312-win_amd64.pyd'
py -3.12 releases/r21/build.py --base-release $base --native $native --out dist/r21.zip
```

The builder verifies input bytes against the 4,591 deployed file hashes. It takes engine modules from this checkout, the WBPP extension from the explicit binary input and the remaining runtime dependencies from the base release. This folder contains the deployed portable entry and launcher templates. The ZIP also contains the R21 example, a relative-path manifest and the temporary directory used by the launchers. Fixed ordering, timestamps, permissions and compression settings make ZIP builds repeatable with the same Python/zlib version. The builder prints the archive SHA-256.

## Compile the native extension from source

The deployed binary reused R20 objects and rebuilt the final integration kernel for the exact sorted-distance rank change. The [build receipt](evidence/native-build.json) preserves the original object fingerprints and changed source hashes. The original compiler flags include strict host FP, disabled CUDA FMA contraction and per-thread default streams. The original compile command included SM89 and SM120 machine code and compute_120 PTX. Production and the science comparison below exercised SM120.

To reproduce that incremental build, use the VS 2022 x64 developer environment with MSVC 14.44, CPython 3.12 x64 and pybind11 3.0.4. Set `$cuda` to the CUDA 13.2 toolkit and `$r20Build` to the preserved R20 Ninja binary directory containing `CMakeFiles`. The builder checks the native source tree and the SHA-256 of each reused object, then compiles the kernel and links the module. It checks the selected toolkit explicitly on machines with multiple CUDA versions.

```powershell
git worktree add --detach ../r21-native glass-r21-baseline
$cuda = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2'
$r20Build = 'C:\claude_fp_research\native_stream\build'  # R20 object archive extracted here
python releases/r21/build_native_incremental.py --source ../r21-native --base-build $r20Build --cuda $cuda --out ../r21-relinked
python releases/r21/build.py --base-release $base --native ../r21-relinked/_glass_wbpp_native.cp312-win_amd64.pyd --rebuilt-native --out dist/r21-relinked.zip
```

For a full compile, use the same separate checkout because CMake writes the extension under `src`. Open a VS 2022 x64 developer shell with CUDA 13.2 (nvcc 13.2.78), Ninja, CMake and CPython 3.12 x64 on PATH. The example uses pybind11 3.0.4. Run the following from a PowerShell session inheriting that environment.

```powershell
$python = (Get-Command python.exe).Source
$pybind = & $python -m pybind11 --cmakedir
cmake -S ../r21-native -B ../r21-native-build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DGLASS_BUILD_WBPP_CUDA=ON -DGLASS_WBPP_PER_THREAD_COMPUTE=ON `
  -DGLASS_CUDA_RUNTIME_LIBRARY=Shared '-DCMAKE_CUDA_ARCHITECTURES=89-real;120-real;120-virtual' `
  -DCMAKE_CUDA_FLAGS=--threads=1 "-DPython3_EXECUTABLE=$python" "-Dpybind11_DIR=$pybind"
cmake --build ../r21-native-build --target _glass_wbpp_native --parallel 3
$rebuilt = '../r21-native/src/_glass_wbpp_native.cp312-win_amd64.pyd'
Get-FileHash -Algorithm SHA256 $rebuilt
py -3.12 releases/r21/build.py --base-release $base --native $rebuilt --rebuilt-native --out dist/r21-rebuilt.zip
```

The rebuild gets its own binary fingerprint, directory name and manifest. Its science results must cite that fingerprint. An isolated source build can differ from the incremental production link in object bytes and compiler metadata.

## What was compared?

At FP64, R16 and R21 selected 18 of 20 and 193 of 200 lights from the fixed benchmark. Direct comparisons after the timed processes exited found identical binary files and identical calibration/measurement records, selected frames, reference IDs and frame accounting. The runs used the same inputs and settings, disabled engine data SHA and retained the OS cache.

| Lights | Complete process, R16 | Complete process, R21 | Binary files compared per run |
| ---: | ---: | ---: | ---: |
| 20 | 76.737 / 70.634 s | 66.578 / 66.280 s | 60 |
| 200 | 1361.069 s | 559.641 s | 424 |

The 20-light runs used ABBA order. The 200-light case had one run per implementation. This comparison establishes parity with R16 on those fixtures. The separate official PixInsight comparison on the earlier R16/R20/Sn builds retained small pixel differences. Full R21 parity with PixInsight remains open. [Per-run comparison results](evidence/comparison.json)

Two repetitions of the mixed profile (`all=fp32,registration=fp64`) matched each other on 60 files for the 20-light case. Against FP64, full-image RMS differences were 0.00186342 for ordinary integration and 0.00191012 for drizzle. Cropping 5% from each edge gave 0.0000114882 and 0.0000296295 respectively. FP32 and DF64 have no full-pipeline science acceptance in this release record. [Spatial differences](evidence/mixed-spatial.csv)

To reproduce the historical comparison, use the same 20 or 200 lights with their 20 bias, 20 dark and 20 flat frames. Start from the R21 example, set `wbpp_parameters.referenceImage` to the absolute path of `Light/LIGHT_H_0135.fits` in that fixture and set `options.gpu_memory_budget_bytes` to `102641958912` on the reference hardware. This was the upper limit passed in the timing runs. The native runtime negotiated its actual allocation. Compare completed output directories with:

```powershell
py -3.12 releases/r21/compare.py C:\results\reference C:\results\candidate
```

If the reference has already retired calibrated and registered arrays, add `--finals-only` to compare the six retained integration and drizzle arrays and the science records. The complete historical comparison includes intermediate arrays. [Evidence provenance](evidence/sources.json)

On 28 November 2026 the package was built twice, once from a clean checkout. Both archives had identical bytes. All 4,591 deployed payload members matched the production inventory. The CPU regression selection passed 305 tests. An isolated synthetic calibration exercised the portable CUDA entry and produced a native FP64 precision receipt. [Candidate validation](evidence/rc-checks.json)

The first full-budget 20-light replay was interrupted by a host restart. Two completed FP64 replays used a 24 GiB GPU budget and a 6 GiB host budget. The production extension reproduced all six retained R16 final arrays. The incrementally compiled extension (`72c9eea4…`) then matched the production extension on all 60 saved arrays, 40 measurement records, selection, reference and source accounting. Both runs closed their frame stores. The 200-light results above apply to the production extension. The separate full CMake compile reached object generation and was discontinued after the incremental link succeeded.

## Production outcomes and known failures

The 60-target batch ended with 50 complete, nine partial and one failed target (NGC5907). Of 283 post-calibration units, 270 succeeded. Nine had fewer than three usable lights. Four other post-calibration units failed, including two that depended on failed calibration jobs.

| Target and channel | Engine observation | Consequence |
| --- | --- | --- |
| M16 OIII | A background frame-store operation failed. The CUDA consumer error also prevented workspace retirement during shutdown. | The 39-frame post-calibration job failed. |
| C32 G | The engine could not reserve its fixed GPU arena. | The 17-frame calibration job failed and its dependent post-calibration job could not run. |
| NGC5907 Ha | The 4-frame calibration job and an independent 9-frame post-calibration job each reported the fixed-arena error. | The 52-frame post-calibration job depending on the 4-frame producer also failed. |

For an arena fault, inspect the computed budget in [the runtime allocator](../../src/glass/wbpp_independent_store.py) and the granularity check in [FrameStore](../../src/glass/engine/wbpp_frame_store.py). For M16, the reported exception chain ends at the consumer-safety flag in [device tensor synchronization](../../cpp/src/wbpp_device_tensor.cpp). The underlying causes remain open.

Normal terminal cleanup eventually released all 654 processing units. Final checks found all 896 registered FITS paths with matching sizes. Pixel equality is established only for the benchmark comparisons above. [Batch receipt and affected unit IDs](evidence/batch.json)

## Release assets

The verified Windows artifact is GLASS-R21-RC.zip. Its SHA-256 is recorded in [the acceptance receipt](evidence/rc-checks.json). The glass-r21-baseline tag identifies the source snapshot. The older Windows tag workflow serves the v0.1.0-windows packages.
