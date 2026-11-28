# S3 PSF precision scope

`GLASS_WBPP_PRECISION` independently selects `psf_fixed` and `psf_sa`.
The default remains FP64. No scientific-output adoption is implied.

Selected arithmetic covers fixed-family OrderedPSF preparation (apart from
sin/cos), kernels and Jacobians; circular Gaussian kernels/Jacobians; variable
beta Moffat kernels/Jacobians; all residual squares and four ordered accumulation
chains; all eight-chain ordered dots and sequential 64-sample normal tile sums;
final residuals, flux, aperture signal and ordered residual-MAD accumulation.
Serial, crops, prepared64, legacy64, circular256 and cohort launches dispatch
their matching type. Occupancy queries use the same selected kernel instance.

Parameters and LM factor/trust-step/acceptance arithmetic remain Double. The
small solver matrices have 7, 5 or 8 parameters according to the original model.
Normal accumulation is Real and converts once into these Double matrices.
Double cooperative instances retain their original shared-entry updates and
barrier schedule. Other types add one matrix-handoff barrier before mirroring.
Sampling preparation, median values (including the even-count average), rank
keys, sort/partition, model-selection/duplicate procedures, output geometry and
SA final selection remain original Double/integer code. The two Double workspace
planes, capacities, thread counts, sample windows and launch schedules remain.
FP32 shared pixel arrays shrink; Double state layouts match the frozen source.

All original tolerances, `DBL_EPSILON`, factor rank tests and evaluation limits
remain unchanged. In particular FP32 does not get a looser convergence threshold.

Residual Double arithmetic in lower precision: model-preparation sin/cos and
output theta/geometry; Double sampling/median preparation; LM and controls;
input/output conversion for Double storage. Variable-beta df64 invokes shared
`log_` and `exp_`, which evaluate through Double **inside the pixel hot loops**.
The fixed production moffat4 path has no transcendental pixel operations. The
Gaussian alternative evaluates the original degree-13 expression with Real
arithmetic and a Float32-range binary scaling factor. Its FP64 instance calls the
original Gaussian evaluator unchanged. df64 has Float32 exponent range.

CPU source check: `python -X utf8 tools/precision_variants/psf_cpu_check.py`.
This compares scalar arithmetic and all synthetic final output fields against
git `1abcee21`, using explicit host FMA and `/fp:strict`. It asserts all three
Double cooperative state sizes against the frozen source. Extracted prepared64,
legacy64 and circular256 evaluators also execute with 64/256 host threads and
`std::barrier`, comparing all three Real types to their scalar evaluators. Host
barriers do not establish GPU memory-model/code-generation parity. Inputs are synthetic.
`psf_cpu_results.json` records the observed results; no timing is inferred.

Isolated compile, without GPU execution:
`python -X utf8 tools/precision_variants/psf_compile.py`.
CUDA 13.2, sm_120, `--fmad=false`, production host compile options. `--ptx-only`
performs the device front-end/code-generation check without running ptxas.

Pending serialized GPU checks: FP64 bit parity for prepared64 **and** legacy64,
scalar/crops and SA circular/serial/cohort; df64/FP32 status and science fields,
evaluation/iteration/limit/failure counts; model/aperture/centroid and downstream
selection changes; ptxas registers/spills, occupancy and actual timings.
Current real SS controls are model `moffat4` (enum 2), adaptive true,
tolerance `1e-8`, center offset 0, centroid filter false, reject duplicates false,
max samples 32768. The `1e-6`/filter-true defaults select legacy64 and cannot
stand in for the current prepared64 production route.
