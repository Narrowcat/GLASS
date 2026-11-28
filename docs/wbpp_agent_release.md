# Local native-assisted CUDA release

The `0.2.0a2` package adds the `wbpp-3.1.2-native-assisted-cuda` profile
to the existing local JSON CLI and Python API. It requires the caller's installed
PixInsight 1.9.5 build 1706 and WBPP 3.1.2. PixInsight, its license, scripts, and
native processing modules are not redistributed in this bundle.

The profile executes calibration, pixel correction, pedestal handling,
measurement, frame selection, registration, LN reference generation and LN model
estimation through the installed WBPP implementation. GLASS applies the resulting
LN models, GESD rejection and PSF-weighted integration on CUDA. These execution
boundaries are recorded in the result. This is a native-assisted implementation;
the independent GLASS resident pipeline remains separately available.

Supported inputs are monochrome FITS frames. Parameters use native WBPP names;
the profile schema specifies the accepted subset and fixed controls. Final
integration uses Average, PSFSignalWeight, local output/rejection normalization,
and GESD. `rejection_4=999` requires at least 15 prepared active frames;
explicit `rejection_4=8` requires at least three. Settings outside the verified
profile fail explicitly. A GPU is required; this profile does not silently run
its numerical stages on CPU. Whole-interface equivalence is not certified.

## Validated delivery

Local archive: `dist/GLASS-Agent-0.2.0a2-win64-cp312.zip`. The adjacent directory
contains `install.cmd`, `glass-agent.cmd`, `requirements.lock`, instructions,
the working source snapshot, validation evidence and `release_manifest.json`.
The earlier a1 archive remains separate.

- Full replay of 193 native-prepared frames at 9600 x 6422: master, low and high
  rejection maps each match all 61,651,200 Float32 bit patterns exactly.
- A fresh public API run from 20 bias, 20 dark, 20 flat and 200 raw light frames
  used all 260 sources, selected 193 active lights and independently reproduced
  the same exact agreement with native final ImageIntegration on its new intermediates.
- Comparisons include all borders and apply no geometric or intensity fitting.
  Reports: `full_prepared_replay_v3_comparison.json` and
  `hybrid_api_full_v1_comparison.json` under bundle `evidence/`.
- 633 targeted tests passed without skips, including real resampling fixtures.
  Clean offline installation passed isolated module/resource/version checks,
  native CUDA primitives, CPU/CUDA public jobs, explicit CUDA-unavailable failure
  and a complete nine-light job with a custom 100 DN calibration pedestal.
  See `evidence/validation.json` and `a2_targeted_tests.txt`.
- The installed custom-pedestal job was also compared with an independent
  native final integration: all 4,194,304 pixels of each of its three images
  are bit-identical. See `evidence/installed_a2_group_comparison.json`.

These results validate the tested monochrome profile and inputs. They do not
certify all WBPP GUI options or the separate independent resident pipeline.
Runs overlapped with other native/GPU work; their durations establish completion,
not an isolated performance comparison.

The supplied WBPP extension targets **Blackwell compute capability 12.0**
(`sm_120` plus `compute_120` PTX), tested on RTX PRO 6000 Blackwell. It was built
with CUDA 13.2.78 and a static CUDA runtime; it does not target earlier NVIDIA
architectures. Those require a compatible rebuild and numerical validation.
The bundle includes the required MSVCP140 DLL. Build versions, dependency list,
floating-point flags and the binary hash are recorded in `evidence/wbpp_cuda_build.json`.

## Calling from another project

Run `install.cmd` in an assembled bundle using Windows x64 / CPython 3.12. It
creates a local virtual environment and installs only bundled wheels, requiring
their recorded hashes. Python, a compatible NVIDIA driver, and the licensed
PixInsight installation are external prerequisites; the CUDA toolkit is not
required at runtime.

```powershell
.\runtime\Scripts\python.exe -m glass.agent_cli wbpp-run-schema
.\runtime\Scripts\python.exe -m glass.agent_cli wbpp-run --request C:/astro/request.json
```

Example request with a deliberate minimum-weight choice:

```json
{
  "api_version": "1",
  "input_root": "C:/astro/raw",
  "output_dir": "C:/astro/results/wbpp-job-001",
  "wbpp_parameters": {"minWeight": 0, "rejection_4": 8},
  "options": {"tile_rows": 32, "timeout_seconds": 7200}
}
```

Use a fresh output directory on physical SSD storage. `output_dir` must be
disjoint from the input directory. The command emits one JSON object; detailed
native and CUDA logs are stored in the job directory. In Python, the equivalent
operation is `glass.api.run_wbpp_job(request)` and the schema query is
`glass.api.wbpp_job_schema()`. Configuration, subprocess, and result errors remain
machine-readable. See `agent_api.md` and `wbpp_executable_stages.md` for the other
local operations.

`call_wbpp.py --glass-python <bundle>/runtime/Scripts/python.exe --request <request.json>`
demonstrates subprocess invocation from a separate Python environment without
installing GLASS into that caller. The older `call_glass.py` example selects the
independent resident `run` endpoint.

## Build and validate a new artifact

The following procedure reproduces the release; validation evidence is listed
above. Preserve existing artifacts and select fresh build/output directories
when repeating it. Keep core and native distribution versions equal. Finish and test both
native builds before packaging; the wheel builder never compiles them itself.

1. Build the core wheel and source distribution into a **new** artifact directory:

   ```powershell
   .venv/Scripts/python.exe -m build --wheel --sdist --outdir dist/agent-v2
   ```

2. Package both same-ABI `.pyd` modules into the paired native wheel. Supply each
   redistributable DLL actually required by these builds with `--runtime-dll`;
   static and shared CUDA builds can have different dependencies. The existing
   helper refuses to overwrite an existing wheel.

   ```powershell
   .venv/Scripts/python.exe packaging/build_native_wheel.py --native src/_glass_cuda_native.cp312-win_amd64.pyd --wbpp-native src/_glass_wbpp_native.cp312-win_amd64.pyd --version 0.2.0a2 --out dist/agent-v2
   ```

   The command above shows the module arguments; add the required DLL arguments
   before using a shared-runtime build. Inspect both binaries' dependencies and
   use the isolated validation below to detect unresolved dependencies. The
   wheel records both native module hashes, DLL hashes, matching core version,
   ABI, and standard wheel RECORD entries.

3. Populate `dist/agent-v2/wheelhouse` with the dependency wheels. The existing
   `dist/agent-v1/constraints.txt` pins the previously tested CPython 3.12 runtime
   dependencies; they can be reused if the current core resolves against them.
   Resolution can use a local previously populated wheelhouse without network:

   ```powershell
   .venv/Scripts/python.exe -m pip download --no-index --only-binary=:all: --find-links dist/agent-v1/wheelhouse --dest dist/agent-v2/wheelhouse --constraint dist/agent-v1/constraints.txt "dist/agent-v2/glass_stack-0.2.0a2-py3-none-any.whl[report]"
   ```

   Default WBPP LZ4 model decoding needs no additional package. If accepting
   zstd XNML inputs, explicitly include the optional `zstandard` wheel and its
   installation hash. Do not infer that an empty or partial wheelhouse supports
   offline installation; the clean installation is the dependency check.

4. Create a fresh validation venv and install the wheels with `--no-index` and
   the local artifact/wheelhouse directories. Then execute:

   ```powershell
   .venv/Scripts/python.exe packaging/validate_agent_release.py --python dist/agent-v2/validation_env/Scripts/python.exe --out C:/wbpp195_benchmark_20261008/installed_a2_validation --expected-version 0.2.0a2 --require-wbpp-cuda
   ```

   Validation uses isolated Python (`-I`), clears source/toolkit environment
   variables and removes CUDA toolkit directories from PATH. It verifies
   installed module paths, both distribution versions, packaged JavaScript,
   GPU LN/GESD/weighted reduction, existing CPU/CUDA synthetic public jobs, and
   explicit CUDA-unavailable failure. `--wbpp-request <fresh-request.json>`
   additionally runs a complete installed native-assisted job; it requires the
   local PixInsight installation and a fresh output directory. Numerical
   comparison to native output remains separate evidence, rather than being
   inferred from a successful process exit.

5. Assemble only after checks pass. Supply the new validation and numerical
   comparison reports explicitly using repeated `--evidence` arguments:

   ```powershell
   .venv/Scripts/python.exe packaging/assemble_agent_bundle.py --artifacts dist/agent-v2 --out dist/GLASS-Agent-0.2.0a2-win64-cp312 --require-wbpp-native --evidence C:/wbpp195_benchmark_20261008/installed_a2_validation/validation.json
   ```

   The assembler checks the core/native versions and new module/resource
   presence, rejects conflicting wheel versions, and never overwrites a bundle.
   It includes the current working source snapshot (including the project-owned
   JS adapter), CLI/Python instructions, pinned offline wheels, evidence, and
   file hashes. Previous alpha evidence is not silently attached to the new
   release. `agent_release_validation.md` remains labeled historical a1 context;
   the release manifest's `validation_evidence` identifies current evidence.

All tools create local files only. They do not publish to a package index,
GitHub release, or external service.
