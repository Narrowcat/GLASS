# Independent CUDA stellar-structure detector

`glass.engine.wbpp_star_detector.detect_stars_gpu` runs complete-image multiscale
structure detection without PixInsight, its libraries, or native star catalogs.
The source reference is the installed PCL 2.11 `StarDetector.cpp`, released
2026-09-27. This implementation independently expresses the mathematics in CUDA;
it does not compile or link vendor source into the product.

Candidate characterization uses independent GPU blocks and a device-memory
budget capped at 512 MiB. Each candidate keeps its original serial arithmetic;
scan-line structure ownership and final flux ordering are unchanged. The audit
records actual batch sizes, counts and workspace bytes. The initial finite,
positive-zero-clamped extrema use a reduction instead of sorting the full image.

On a freshly calibrated 9600-by-6422 image, detection fell from 8.74866 s to
2.00874 s. All 12,647 diagnostic candidate rows, 3,039 selected stars, statuses
and ordering are bit-identical to the prior implementation. The surrounding IC
measurement fell from 10.1299 s to 3.40819 s. Both runs rebuilt their own masters
and calibrated input from original FITS; comparison artifacts were not inputs.

The pipeline includes optional inversion, median hot-pixel removal, optional
Gaussian denoising, Gaussian high-pass background removal, truncation/rescaling,
dilation, B3 à trous wavelet k-sigma noise estimation, adaptive thresholding and
erosion. Structures use downward scan-line growth with the leftmost overlapping
run, matching the detector's traversal semantics rather than substituting a
generic 8-connected component labeler. Local maxima, adaptive annular median/MAD
background, stretched barycenters, significant-pixel flux, peak and kurtosis,
geometric/SNR/shape/cluster/saturation filtering, automatic minimum star size,
nearby-source rejection and decreasing-flux ordering execute on CUDA.
Equal Float32 fluxes follow the native nonstable median-of-three quicksort
permutation (11-item insertion threshold), without an added source-ID tie break.
This ordering matters when a later stage selects a catalog prefix.

The CPU validates the request, schedules kernels, copies image/catalog buffers,
and exports diagnostics. Pixel-dependent reductions and threshold arithmetic,
including noise convergence and automatic size selection, execute on the GPU.
There is no numerical CPU fallback. Optional PSF fitting is a separate shared
stage; detector flux is the sum of significant original pixels, including
background, and must not be confused with fitted PSF aperture signal.

```python
from glass.engine.wbpp_star_detector import detect_stars_gpu

detection = detect_stars_gpu(image_float32, options={"min_structure_size": 0})
xy = detection["xy"]
flux = detection["flux"]
```

`stars` contains accepted rows in decreasing-flux order. `catalog` retains all
scan-line structures, with matching `valid` and numeric `status` arrays. The
24 float64 columns are `x, y, x0, y0, x1, y1, sample_x0, sample_y0, sample_x1,
sample_y1, area, flux, background, background_sigma, peak, maximum, snr, kurtosis,
significant_count, local_maxima, structure_id, coverage, reserved0, reserved1`.
All rectangles are half-open. The detection rectangle expands the structure by
two pixels; the sampling rectangle follows the adaptive background annulus.
Coordinates are pixel-index centroids, matching PCL `Star.pos`. The PSF solver
must add 0.5 when converting to geometric pixel-center coordinates.

Use distinct detector requests for calibration signal estimation and subframe
shape measurement. The detector has no implicit `maxStars` truncation. Callers
choose the relevant catalog limit after detection, and must not reuse a single
truncated catalog for both stages. Calibration can set
`allow_clustered_sources=True, no_local_maxima_detection=True`.

`return_maps=True` exports the dilated/rescaled high-pass map, binary structure
map, local maxima map, detection image, median/noise-filtered structure input,
and Gaussian-smoothed background. Catalog/workspace limits raise explicit failures;
large diffuse objects cannot silently disappear because of a fixed scratch cap.
Input samples must be finite normalized float32 values in [0,1]. The public
wrapper rejects unknown parameters and unsupported PSF controls.

Native equivalence remains `not_certified` beyond the recorded test coverage.
`separable_filter_size=17` matches this baseline machine's persisted
`SeparableConvolutionFasterThanNonseparable` setting; kernels below that size use
general 2-D convolution. PCL's API-free fallback of five taps does **not** match
the installed runtime on small noiseless structures. The request and audit record
the actual cutoff explicitly; it is not a universal WBPP constant.

The Float32 convolution implements native fixed-tap FMA chains and generic
3/8/4/2/1 tap groups, with the actual width-dependent SIMD/scalar-tail FMA rules.
The barycenter uses Float32 subtraction followed by Float64 reciprocal scaling;
both coordinates share one denominator reciprocal. Globally turning FMA on or
off, or using two final coordinate divisions, fails bitwise equivalence.
An optional mask restricts acceptance at the rounded centroid, matching the
native detection call; it does not zero the structure map. Filters whose support
exceeds either image dimension produce the native zero-image result.

`upper_limit_relative=True` computes the saturation limit from the original input
maximum on CUDA, as required by the LN PSF profile. Its effective value is returned
for auditing. The shared device-pointer C++ helpers expose median/Gaussian filters,
exact-separable-B3 layer noise, and separate k-sigma statistics for supplied detail
planes. Callers with rounded 2-D B3 coefficients must generate their own details
and call the statistics helper rather than changing the detector's noise kernel.

Development evidence lives under physical C:
`C:/wbpp195_benchmark_20261008/native_probes/independent_measurement_v1`.
The 256 x 192 noisy Moffat fixture and a real 2048 x 2048 calibrated frame match
all 4,243,456 structure-map pixels and all 64 accepted stars' first 13 catalog
columns bitwise, including both Float64 coordinates. Ten additional clean/noisy
boundary, saturation, hot-pixel, cluster, sensitivity and noise-filter cases
match all 307,200 public structure-map pixels and all 44 accepted star rows using
the recorded cutoff. Six odd-width 173 x 137 cases add 142,206 exact map pixels
and 38 exact star rows. Direct Gaussian intermediate comparisons exercise the
SIMD/scalar-tail arithmetic. A 16-star identical-flux fixture verifies the
native nonstable catalog permutation against the native binary sorter.
Production calls do not load any of these references. Optional regression tests
read them only when `GLASS_WBPP_PARITY_ROOT` is set.

The final build-10 verification passed all 64 detector tests without skips.
`C:/wbpp195_benchmark_20261008/native_probes/independent_detector_build10/comparison.json`
records the executable and source SHA-256 hashes, input/config/reference hashes,
18 detector cases (4,692,862 map pixels and 146 accepted rows), 30 direct Gaussian
comparisons (781,220 pixels), and the equal-flux ordering oracle. Every compared
Float32 map and Float64 catalog value matches at the bit level. This verifies the
first 13 catalog columns exposed by the recorded native API; it does not certify
the other diagnostic columns or all possible WBPP configurations. Production
audit therefore retains `equivalence="not_certified"`.

PCL's public `structureMap()` ignores `noiseReductionFilterRadius`, while its
`stars()` applies that filter to a private detection image. The detector returns
the actual map used for detection. Comparisons with the public native map must
therefore disable that radius in a separate request; the catalog comparison keeps
the requested radius enabled. The oracle tests explicitly enforce this distinction.
