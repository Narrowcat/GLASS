# Local independent CUDA release (experimental)

`0.2.0a4` expands the `wbpp-3.1.2-independent-cuda-raw-v1` profile. Other projects
can invoke the local JSON CLI or Python API without PixInsight. The supported
raw monochrome workflow independently generates masters, calibrated and corrected
lights, measurements, registration, LN references and models, and integration.
The profile remains experimental and returns `wbpp_equivalence: "not_certified"`;
it does not implement every WBPP GUI branch. Consult `wbpp_independent_api.md`
and the request schema before generating jobs.

The earlier native-assisted endpoint remains available with its separate
PixInsight prerequisite. Existing a1, a2 and a3 archives are retained unchanged.
Historical resident timing and earlier native-assisted comparisons do not serve
as independent a4 validation.

## External caller

The offline bundle targets **Windows x64, CPython 3.12 and NVIDIA Blackwell
compute capability 12.0**. It includes native CUDA modules, their required
redistributable DLLs, pinned dependencies, source, schemas, examples and validation
evidence. Install Python 3.12 and a compatible NVIDIA driver separately. Neither
the CUDA toolkit nor PixInsight is required for the independent profile.

Run `install.cmd` once to create the bundle's `runtime` environment and install
the bundled wheels using SHA-256-locked requirements. From another project:

```powershell
<bundle>/runtime/Scripts/python.exe -I -m glass.agent_cli wbpp-independent-schema
<bundle>/runtime/Scripts/python.exe -I -m glass.agent_cli wbpp-independent-run --request C:/astro/request.json
```

Use `wbpp-independent-request.example.json` as a starting point and fresh output
storage on a physical SSD. `--request -` accepts JSON on stdin; stdout contains
one result object. Detailed progress and logs remain in the output directory.
The bundled `call_wbpp_independent.py` needs only Python's standard library in
the caller's environment. To call directly in the GLASS environment:

```python
from glass.api import run_wbpp_independent_job, wbpp_independent_job_schema

schema = wbpp_independent_job_schema()
job = run_wbpp_independent_job(request)
if job["status"] != "succeeded":
    raise RuntimeError(job["error"])
outputs = job["result"]["outputs"]
```

Generated images are NPY, with own LN coefficients in NPZ and JSON metadata.
Load arrays with `allow_pickle=False`. Results identify source, binary and output
hashes. Unsupported settings and unavailable CUDA fail explicitly.

## Evidence and reproducibility

`release_manifest.json` identifies the independent profile and exact validation
files included with that artifact. Those files document their tested inputs and
numerical scope; a successful execution alone is not a numerical comparison.
Full GUI equivalence and performance acceleration are not inferred from them.

The current GPU revision has these finite comparisons, each recomputed from
original inputs with native outputs used only as external reference evidence:

| Case | GPU wall time | Numerical result |
| --- | ---: | --- |
| 24 original 2048-square Lights without calibration frames | 69.00 s | Registered images, LN models/reference, rejection maps and final image are bit-identical; 65 continuous SS scalars differ by at most 4 Float64 ULPs |
| 20 Bias, 20 Dark, 20 Flat, 24 Lights; distortion correction, LN, II and Drizzle | 61.66 s | Every compared stage and final product is bit-identical |
| One original Light, isolated old/new measurement | 17.1763 / 1.19473 s | Independent detections, all 29 PSF fields and SS values are bit-identical; 14.38x measurement speedup |
| Second 61MP Light after independently rebuilding all masters; old/new calibration, IC and I/O | 60.4488 / 4.04887 s | Master/calibrated files, target dark factors and IC metrics are identical; the current job prepares fixed masters once and overlaps bounded I/O |

The strict comparator still records the non-identical SS scalars. Its separate
measurement-roundoff result requires all images, models, rejection decisions
and frame/reference choices to remain exact. These fixtures do not establish
a 200-frame native-versus-GPU timing result.

The local release process uses committed source in a clean detached worktree
on C:, excludes unrelated working edits, and preserves previous bundles:

1. Finish the CUDA build and numerical comparisons, then record the approved
   `_glass_wbpp_native` SHA-256. Freeze the source before building the core wheel.
2. Build a matching `glass-stack` core wheel and source distribution with
   `python -m build --wheel --sdist --outdir <artifacts>`.
3. Build the paired native wheel using `packaging/build_native_wheel.py`, with
   both same-ABI native modules, version `0.2.0a4`, each required `--runtime-dll`,
   and `--expected-wbpp-sha256 <approved-hash>`. A changed binary is rejected.
4. Populate the local wheelhouse, create a clean venv, and install only those
   wheels and pinned dependencies with `--no-index`.
5. Run `packaging/validate_agent_release.py` with `--python <venv-python>`,
   `--out <fresh-validation-directory>`, `--expected-version 0.2.0a4`,
   `--require-wbpp-cuda`, `--require-independent-cuda`, both `--wheel` paths,
   and `--independent-request <fresh-raw-job-request.json>`.
6. Compare that installed raw job against the separately produced native oracle
   using `benchmarks/compare_wbpp_independent.py`. Keep the report and its scope.
7. Assemble with `packaging/assemble_agent_bundle.py --artifacts <artifacts>
   --out <fresh-bundle-directory> --require-independent-cuda
   --independent-validation <validation.json>` and explicit `--evidence` files
   for the numerical comparisons and build provenance.

Installed validation uses isolated Python (`-I`), strips source/toolkit paths,
checks installed files against the exact wheels, verifies both distribution
versions, compares the CLI and Python schemas, checks every independent CUDA
entry point, and runs a complete raw job. CUDA-disabled calls must fail instead
of silently switching to CPU. The assembly gate requires this successful raw
job without requesting PixInsight and rejects validation from different wheels.
It also compares every core Python/JavaScript file to the working source before
creating the snapshot, exports the schema from the actual core wheel, and hashes
all delivered files. These scripts create local artifacts only.
