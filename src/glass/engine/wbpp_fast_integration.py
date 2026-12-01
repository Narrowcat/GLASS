"""Independent numerical stages specific to PixInsight FastIntegration.

FastIntegration is a separate registration/integration algorithm. This module
implements WBPP's monochrome FI profile without routing its controls to
ImageIntegration. The original-image API runs the complete scientific chain;
the registered-batch API is also available as a clearly separated component.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend


class FastIntegrationError(ValueError):
    code = "invalid_fast_integration"


@dataclass(frozen=True)
class FastIntegrationSettings:
    enabled: bool = False
    save_registered_images: bool = False
    weighting_scheme: int = 0
    generate_rejection_maps: bool = True
    generate_drizzle_data: bool = False


def validate_fast_integration_parameters(parameters: Mapping | None = None) -> dict[str, Any]:
    """Validate the real WBPP group controls without loading CUDA or files."""
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, Mapping):
        raise FastIntegrationError("FastIntegration parameters must be a mapping")
    values = {"enabled": False, "saveRegisteredImages": False, "weightingScheme": 0}
    unknown = set(parameters) - values.keys()
    if unknown:
        raise FastIntegrationError(f"unknown FastIntegration controls: {sorted(unknown)}")
    values.update(parameters)
    for key in ("enabled", "saveRegisteredImages"):
        if type(values[key]) is not bool:
            raise FastIntegrationError(f"{key} must be boolean")
    scheme = values["weightingScheme"]
    if type(scheme) is not int or scheme not in (0, 1, 2):
        raise FastIntegrationError("weightingScheme must be 0 (none), 1 (PSF SNR), or 2 (resolution)")
    return values


def wbpp_batch_plan(frame_size_bytes: int, available_memory_bytes: int) -> dict[str, int]:
    """Reproduce BPP-Processing's FI batch/prefetch arithmetic.

    Memory refers to the available host RAM used by WBPP, not CUDA free memory.
    The resulting batch boundaries affect rejection and are scientifically
    significant; GPU row tiling must preserve them.
    """
    for name, value in (("frame_size_bytes", frame_size_bytes),
                        ("available_memory_bytes", available_memory_bytes)):
        if type(value) is not int or value <= 0:
            raise FastIntegrationError(f"{name} must be a positive integer")
    samples = frame_size_bytes / 4
    maximum = math.floor((available_memory_bytes * .9 - 12 * samples) / (9 * samples))
    batch = maximum if maximum < 20 else 20 if maximum < 40 else min(100, maximum / 2)
    # FastIntegration's integer process parameter truncates the JS number.
    batch = int(max(10, batch))
    prefetch = int(min(100, max(0, maximum - batch)))
    return {"integrationBatchSize": batch, "integrationPrefetchSize": prefetch,
            "estimatedMaximumFrames": maximum}


def _native():
    native = _backend()
    if not getattr(native, "cuda_fast_integration", False):
        raise CUDAUnavailableError("this CUDA module lacks independent FastIntegration primitives")
    return native


def _plane(image, name: str) -> np.ndarray:
    values = np.asarray(image)
    if values.ndim != 2 or min(values.shape) < 1 or values.dtype.kind not in "fiu":
        raise FastIntegrationError(f"{name} must be a nonempty real monochrome plane")
    return np.ascontiguousarray(values, dtype=np.float32)


def source_statistics_gpu(image) -> np.ndarray:
    """Compute FI's double median/MAD on CUDA.

    An exactly zero MAD is replaced by one, matching FI.  This is not the
    BWMV/MRS/statistical population used by ordinary ImageIntegration. Targets
    use their registered image; the reference uses its original image.
    """
    return np.asarray(_native().fast_integration_statistics(_plane(image, "image")))


@dataclass(frozen=True)
class FastIntegrationBatchResult:
    pixels: np.ndarray
    coverage: np.ndarray
    weight_sums: np.ndarray
    rejection_low: np.ndarray | None
    rejection_high: np.ndarray | None
    rejection_masks: np.ndarray | None
    source_statistics: np.ndarray
    reference_statistics: np.ndarray
    audit: dict[str, Any]


def integrate_registered_batches_gpu(
    registered_images: Sequence[np.ndarray], *, reference_image: np.ndarray,
    weights: Sequence[float] | None = None,
    batch_size: int = 50, tile_rows: int = 64, rejection: str = "winsorized",
    sigma_low: float = 3., sigma_high: float = 3.,
    generate_rejection_maps: bool = True, return_rejection_masks: bool = False,
) -> FastIntegrationBatchResult:
    """Integrate already registered planes using FI's distinct batch arithmetic.

    Target statistics are computed from the registered planes. Reference
    statistics are computed from the original reference image. Weights are
    already measured FI weights; omitted weights mean equal weights. This
    component does not estimate PSF SNR/resolution weights or registration and
    cannot be advertised as a full FastIntegration run. No native-produced
    statistics or model files are loaded.

    Pixels and statistics are processed on CUDA. Host work only validates
    metadata, assembles row tiles, and schedules the exact batch boundaries.
    """
    if isinstance(registered_images, np.ndarray) and registered_images.ndim == 2:
        raise FastIntegrationError("registered_images must be a sequence of planes")
    count = len(registered_images)
    if count < 1:
        raise FastIntegrationError("a nonempty registered sequence is required")
    if type(batch_size) is not int or not 1 <= batch_size <= 100:
        raise FastIntegrationError("batch_size must be an integer in [1,100]")
    if type(tile_rows) is not int or tile_rows < 1:
        raise FastIntegrationError("tile_rows must be a positive integer")
    if rejection not in ("none", "winsorized"):
        raise FastIntegrationError("this WBPP component supports none or winsorized rejection")
    for name, value in (("sigma_low", sigma_low), ("sigma_high", sigma_high)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
            raise FastIntegrationError(f"{name} must be a finite number in [0,10]")
        if not math.isfinite(value) or not 0 <= value <= 10:
            raise FastIntegrationError(f"{name} must be a finite number in [0,10]")
    for name, value in (("generate_rejection_maps", generate_rejection_maps),
                        ("return_rejection_masks", return_rejection_masks)):
        if type(value) is not bool:
            raise FastIntegrationError(f"{name} must be boolean")
    planes = [_plane(value, "registered image") for value in registered_images]
    reference = _plane(reference_image, "reference image")
    shape = reference.shape
    if any(p.shape != shape for p in planes):
        raise FastIntegrationError("reference and registered geometries must match")
    if weights is None:
        frame_weights = np.ones(count, np.float64)
    else:
        raw_weights = np.asarray(weights)
        if raw_weights.shape != (count,) or raw_weights.dtype.kind not in "fiu":
            raise FastIntegrationError("weights must be a matching numeric vector")
        frame_weights = np.ascontiguousarray(raw_weights, dtype=np.float64)
        if not all(math.isfinite(float(w)) and w > 0 for w in frame_weights):
            raise FastIntegrationError("weights must be finite and positive")
    native = _native()
    source_stats = np.stack([native.fast_integration_statistics(p) for p in planes])
    reference_stats = native.fast_integration_statistics(reference)
    accumulator = native.FastIntegrationAccumulator(*shape)
    masks = np.empty((count, *shape), np.uint8) if return_rejection_masks else None
    boundaries = []
    for first in range(0, count, batch_size):
        last = min(count, first + batch_size)
        boundaries.append([first, last])
        for top in range(0, shape[0], tile_rows):
            bottom = min(shape[0], top + tile_rows)
            tile = np.stack([p[top:bottom] for p in planes[first:last]])
            result = accumulator.add_tile(
                tile, source_stats[first:last], reference_stats, frame_weights[first:last],
                top, {"none": 0, "winsorized": 2}[rejection],
                float(sigma_low), float(sigma_high), return_rejection_masks)
            if masks is not None:
                masks[first:last, top:bottom] = result
    result = accumulator.finish(count)
    return FastIntegrationBatchResult(
        pixels=result["pixels"], coverage=result["coverage"], weight_sums=result["weight_sums"],
        rejection_low=result["rejection_low"] if generate_rejection_maps else None,
        rejection_high=result["rejection_high"] if generate_rejection_maps else None,
        rejection_masks=masks, source_statistics=source_stats,
        reference_statistics=np.asarray(reference_stats), audit={
            "scope": "fast_integration_registered_batch_component", "producer": "glass",
            "actual_backend": "cuda", "cpu_fallback": False,
            "native_runtime_required": False, "complete_fast_integration": False,
            "source_statistics": "double_median_and_MAD_after_registration",
            "normalization": "scale_and_zero_offset", "output_dtype": "float64",
            "rejection": rejection, "sigma_low": sigma_low, "sigma_high": sigma_high,
            "batch_boundaries": boundaries, "tile_rows": tile_rows,
            "weight_source": "equal" if weights is None else "caller_measured",
            "sample_mask_bits": {"high": 1, "low": 2, "invalid": 8},
            "equivalence": "not_certified",
            "validation_evidence": "equal_weight_WSC_native_20x1024x1024_exact_component",
        })


def reference_catalog_gpu(reference_image) -> dict[str, Any]:
    """Detect and spatially select the fixed WBPP FI reference framework."""
    from glass.engine.wbpp_star_detector import detect_stars_gpu

    image = _plane(reference_image, "reference image")
    detection = detect_stars_gpu(image, options={"noise_reduction_filter_radius": 2})
    stars = np.asarray(detection["stars"])
    selected = np.asarray(_native().fast_integration_reference_stars(
        np.ascontiguousarray(stars[:, [0, 1, 11]]), image.shape[1], image.shape[0],
        60, 120., .5), dtype=np.int32)
    return {"stars": np.ascontiguousarray(stars[selected]), "selected_indices": selected,
            "detection": detection, "audit": {
                "producer": "glass", "actual_backend": "cuda", "cpu_fallback": False,
                "native_runtime_required": False, "reference_star_separation": 120,
                "maximum_reference_stars": 60, "noise_reduction_filter_radius": 2}}


def track_local_stars_gpu(image, reference_catalog, *, previous_matrix=None) -> dict[str, Any]:
    """Run FI's local tracking branch with WBPP's two growing search windows.

    ``reference_catalog`` is the original selected 24-column detector catalog.
    ``previous_matrix`` maps reference coordinates to the previous target.
    Fewer than eight matched stars requests FI's separate full-alignment branch;
    this component reports that outcome without silently substituting a solver.
    """
    from glass.engine.wbpp_star_detector import detect_stars_gpu

    source = _plane(image, "target image")
    catalog = np.asarray(reference_catalog)
    if catalog.ndim != 2 or catalog.shape[1] != 24 or catalog.dtype.kind not in "fiu":
        raise FastIntegrationError("reference_catalog must be a real 24-column detector catalog")
    catalog = np.ascontiguousarray(catalog, dtype=np.float64)
    if not np.isfinite(catalog).all():
        raise FastIntegrationError("reference_catalog must be finite")
    search = catalog if previous_matrix is None else np.asarray(
        _native().fast_integration_project_catalog(catalog, previous_matrix))
    height, width = source.shape
    found, matched, attempts = [], [], []
    for index, star in enumerate(search):
        extent = max(40, abs(int(star[8] - star[6])))
        cx = int((int(star[6]) + int(star[8])) / 2)
        cy = int((int(star[7]) + int(star[9])) / 2)
        for attempt in range(2):
            radius = (extent + 20 * attempt) // 2
            x0, y0 = max(0, cx - radius), max(0, cy - radius)
            x1, y1 = min(width, cx + radius), min(height, cy + radius)
            if x0 >= x1 or y0 >= y1:
                continue
            detection = detect_stars_gpu(source[y0:y1, x0:x1], options={
                "noise_reduction_filter_radius": 2})
            if not len(detection["stars"]):
                continue
            local = detection["stars"][0].copy()
            # Integer rectangle/coordinate translations carry no statistical work.
            local[[0, 2, 4, 6, 8]] += x0
            local[[1, 3, 5, 7, 9]] += y0
            found.append(local)
            matched.append(index)
            attempts.append(attempt + 1)
            break
    indices = np.asarray(matched, np.int32)
    targets = np.asarray(found, np.float64).reshape(-1, 24)
    return {"target_stars": targets, "reference_stars": catalog[indices],
            "search_stars": search, "reference_indices": indices,
            "attempts": np.asarray(attempts, np.int32),
            "requires_full_alignment": len(indices) < 8,
            "audit": {"actual_backend": "cuda", "cpu_fallback": False,
                      "native_runtime_required": False, "minimum_search_size": 40,
                      "search_expansion": 20, "maximum_search_iterations": 2,
                      "fit_psf": False, "matched_stars": len(indices)}}


def fit_local_alignment_gpu(tracking_result: Mapping[str, Any]) -> dict[str, Any]:
    """Fit target-to-reference DLT then its native-order inverse on CUDA."""
    return _fit_tracking(tracking_result, minimum_stars=8)


def _fit_tracking(tracking_result: Mapping[str, Any], *, minimum_stars: int) -> dict[str, Any]:
    from glass.engine.wbpp_registration_gpu import fit_homography

    target = np.asarray(tracking_result["target_stars"])
    reference = np.asarray(tracking_result["reference_stars"])
    if len(target) < minimum_stars:
        raise FastIntegrationError(f"local tracking requires at least {minimum_stars} matching stars")
    fit = fit_homography(target[:, :2], reference[:, :2])
    summary = np.asarray(_native().fast_integration_alignment_statistics(fit["residuals"]))
    return {"matrix": fit["inverse_matrix"], "forward_matrix": fit["matrix"],
            "residuals": fit["residuals"], "median_error": float(summary[0]),
            "peak_error": float(summary[1]), "requires_full_alignment": bool(summary[0] > 4.),
            "audit": {**fit["audit"], "scope": "fast_integration_local_alignment",
                      "matrix_direction": "reference_to_target", "median_error_tolerance": 4.}}


def measure_frame_weight_gpu(image, reference_catalog, matrix, *, weighting_scheme: int) -> dict[str, Any]:
    """Measure FI's native PSF SNR or resolution weight from source pixels.

    The reference catalog is the original FI selection. PSF detection, fitting,
    model selection, noise estimation, and scalar aggregation run on CUDA.
    Native FI uses the second accepted crop's noise for every PSF contribution;
    this observed behavior is retained. Actual integration uses raw weights;
    the separate native CSV normalization does not change those weights.
    """
    from glass.engine.wbpp_psf import fit_psf_crops_gpu

    if type(weighting_scheme) is not int or weighting_scheme not in (0, 1, 2):
        raise FastIntegrationError("weighting_scheme must be 0, 1, or 2")
    if weighting_scheme == 0:
        return {"weight": 1., "audit": {"weighting_scheme": 0, "weight_source": "equal"}}
    source = _plane(image, "target image")
    native = _native()
    rectangles = np.asarray(native.fast_integration_weight_rectangles(reference_catalog, matrix))
    height, width = source.shape
    crop_indices, crops = [], []
    for index, (x0, y0, x1, y1) in enumerate(rectangles):
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            continue
        crop_indices.append(index)
        crops.append(np.ascontiguousarray(source[y0:y1, x0:x1]))
    if not crops or (weighting_scheme == 1 and len(crops) < 2):
        raise FastIntegrationError("FI weighting lacks the required in-bounds reference-star crops")
    crop_stack = np.stack(crops)
    searches = np.asarray(native.fast_integration_weight_search(crop_stack))
    candidates = np.zeros((len(crops), 9, 29), np.float64)
    candidates[:, :, 0] = 1  # Invalid region until a real PSF fit succeeds.
    models = ("gaussian", "moffat", "moffat10", "moffat8", "moffat6",
              "moffat4", "moffat25", "moffat15", "lorentzian")
    successful = np.flatnonzero(searches[:, 0] == 1)
    if len(successful):
        catalog = np.ascontiguousarray(searches[successful, 1:7])
        fitted_crops = np.ascontiguousarray(crop_stack[successful])
        for model_index, model in enumerate(models):
            psf = fit_psf_crops_gpu(fitted_crops, catalog, model=model, tolerance=1e-8)
            candidates[successful, model_index] = psf["catalog"]
    chosen = np.asarray(native.fast_integration_weight_select(candidates))
    noise = np.asarray(native.fast_integration_weight_noise(crop_stack[1:2])) \
        if weighting_scheme == 1 else np.zeros((1, 2), np.float64)
    weight = float(native.fast_integration_weight_reduce(chosen, float(noise[0, 0]), weighting_scheme - 1))
    if not math.isfinite(weight) or weight <= 0:
        raise FastIntegrationError("FI weighting did not produce a positive finite frame weight")
    return {"weight": weight, "psfs": chosen, "searches": searches,
            "reference_indices": np.asarray(crop_indices, np.int32),
            "rectangles": rectangles[crop_indices], "noise": noise,
            "audit": {"scope": "fast_integration_frame_weight", "producer": "glass",
                      "actual_backend": "cuda", "cpu_fallback": False,
                      "native_runtime_required": False, "equivalence": "not_certified",
                      "weighting_scheme": weighting_scheme, "signal": "PSF_aperture_signal",
                      "noise_source": "second_accepted_crop" if weighting_scheme == 1 else None,
                      "noise_iterations": 4 if weighting_scheme == 1 else None,
                      "weight_normalization": "raw_native_integration_weight",
                      "crop_count": len(crops)}}


def recover_reference_framework_gpu(reference_image, target_catalog, inverse_matrix) -> dict[str, Any]:
    """Rebuild local correspondences after FI's full-catalog alignment.

    FI spatially selects stars in the target, projects their sampling rectangles
    into the original reference, and redetects the reference centroid. These
    correspondences, not the global RANSAC matrix itself, drive the final local
    DLT fit. ``inverse_matrix`` maps target to reference.
    """
    from glass.engine.wbpp_star_detector import detect_stars_gpu

    reference = _plane(reference_image, "reference image")
    target = np.ascontiguousarray(target_catalog, dtype=np.float64)
    height, width = reference.shape
    native = _native()
    selected = np.asarray(native.fast_integration_reference_stars(
        np.ascontiguousarray(target[:, [0, 1, 11]]), width, height, 60, 120., .5))
    stars = target[selected]
    projected = np.asarray(native.fast_integration_project_catalog(stars, inverse_matrix))
    found, targets, indices = [], [], []
    for index, (star, search) in enumerate(zip(stars, projected)):
        if not (40 <= search[0] < width - 40 and 40 <= search[1] < height - 40):
            continue
        x0, y0, x1, y1 = (int(v) for v in search[6:10])
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
        if x0 >= x1 or y0 >= y1:
            continue
        detection = detect_stars_gpu(reference[y0:y1, x0:x1], options={
            "noise_reduction_filter_radius": 2})
        if not len(detection["stars"]):
            continue
        local = detection["stars"][0].copy()
        local[[0, 2, 4, 6, 8]] += x0
        local[[1, 3, 5, 7, 9]] += y0
        found.append(local)
        targets.append(star)
        indices.append(int(selected[index]))
    return {"reference_stars": np.asarray(found, np.float64).reshape(-1, 24),
            "target_stars": np.asarray(targets, np.float64).reshape(-1, 24),
            "target_indices": np.asarray(indices, np.int32),
            "requires_full_alignment": len(found) < 4,
            "audit": {"actual_backend": "cuda", "cpu_fallback": False,
                      "scope": "fast_integration_reference_framework_recovery",
                      "native_runtime_required": False, "matched_stars": len(found)}}


@dataclass(frozen=True)
class FastIntegrationResult:
    pixels: np.ndarray
    coverage: np.ndarray
    weight_sums: np.ndarray
    rejection_low: np.ndarray | None
    rejection_high: np.ndarray | None
    frames: list[dict[str, Any]]
    reference_statistics: np.ndarray
    reference_catalog: np.ndarray
    audit: dict[str, Any]


def drizzle_metadata_gpu(statistics, reference_statistics, weights, *, normalize_weights=False) -> dict[str, Any]:
    """Generate FI XDRZ's numerical fields on CUDA for one integration batch.

    ``normalize_weights`` controls the native reporting maximum for a batch;
    it does not alter the raw weights used for integration. The caller supplies
    the original reference statistics and registered-image statistics. XDRZ's
    alignment matrix is the solution's reference-to-source matrix unchanged,
    with a separate alignment origin of (.5,.5). Rejection bytes retain FI's
    native bits: high=1, low=2, invalid=8.
    """
    if type(normalize_weights) is not bool:
        raise FastIntegrationError("normalize_weights must be boolean")
    native = _native()
    if not hasattr(native, "fast_integration_drizzle_metadata"):
        raise CUDAUnavailableError("FI drizzle metadata requires the updated CUDA extension")
    values = np.asarray(native.fast_integration_drizzle_metadata(
        statistics, reference_statistics, weights, normalize_weights))
    return {"location": values[:, 0], "reference_location": values[:, 1],
            "scale": values[:, 2], "weights": values[:, 3],
            "alignment_origin": (.5, .5),
            "audit": {"actual_backend": "cuda", "cpu_fallback": False,
                      "native_runtime_required": False, "normalize_weights": normalize_weights}}


def _load_plane(value, loader: Callable | None, name: str) -> np.ndarray:
    if loader is not None:
        return _plane(loader(value), name)
    if isinstance(value, (str, Path)):
        from glass.engine.contracts import TileWindow
        from glass.engine.wbpp_measurement_gpu import normalize_xisf_input_gpu
        from glass.io.image_source import image_source_for_path

        with image_source_for_path(value) as source:
            if source.channels != 1:
                raise FastIntegrationError("FastIntegration currently requires monochrome inputs")
            sample_format = source.metadata.get("xisf_sample_format")
            if (sample_format is not None and sample_format != "Float32") or (
                    sample_format is None and int(source.metadata.get("BITPIX", 0)) != -32):
                raise FastIntegrationError("direct FI files require Float32 samples; use the raw runner or a normalized loader for integer inputs")
            values = _plane(source.read_tile(TileWindow(0, source.height, 0, source.width)), name)
            return normalize_xisf_input_gpu(values)
    return _plane(value, name)


def integrate_fast_gpu(
    images: Sequence[Any], *, reference_image: Any,
    source_ids: Sequence[str] | None = None, reference_source_id: str | None = None,
    registration_seeds: Mapping[str, Sequence[int]] | None = None,
    loader: Callable | None = None, weighting_scheme: int = 0,
    batch_size: int = 50, tile_rows: int = 64,
    generate_rejection_maps: bool = True, include_rejection_masks: bool = False,
    registered_callback: Callable | None = None, shared_alignment: Mapping[str, Mapping] | None = None,
) -> FastIntegrationResult:
    """Run WBPP's FI profile from original monochrome image pixels on CUDA.

    Inputs can be arrays, FITS/XISF paths, or loader-specific opaque objects.
    ``registered_callback(source_id, pixels, solution, audit)`` runs after its
    batch is integrated. The solution includes both matrix directions, measured
    statistics, raw weight, and GPU-generated Drizzle metadata; requested
    per-frame rejection masks are included in the solution. The caller owns
    persistence and downstream drizzle output. Arrays and custom loaders must
    supply normalized image samples in the same units as the native reader.

    Only a batch of registered planes is retained. Source identifiers, input
    ordering, successful frame ordering and actual rejection batch boundaries
    are explicit. Missing CUDA capabilities and callback/I/O errors are fatal;
    a scientific registration failure is recorded as a failed frame.
    Optional ``registration_seeds`` maps source IDs to a single uint64 seed
    for replay of the nested FI global matcher; generated seeds enter the audit.
    """
    if isinstance(images, (str, Path)) or (isinstance(images, np.ndarray) and images.ndim == 2):
        raise FastIntegrationError("images must be a sequence of image inputs")
    count = len(images)
    if count < 1:
        raise FastIntegrationError("a nonempty image sequence is required")
    if type(weighting_scheme) is not int or weighting_scheme not in (0, 1, 2):
        raise FastIntegrationError("weighting_scheme must be 0, 1, or 2")
    if type(batch_size) is not int or not 1 <= batch_size <= 100:
        raise FastIntegrationError("batch_size must be an integer in [1,100]")
    if type(tile_rows) is not int or tile_rows < 1:
        raise FastIntegrationError("tile_rows must be a positive integer")
    for name, value in (("generate_rejection_maps", generate_rejection_maps),
                        ("include_rejection_masks", include_rejection_masks)):
        if type(value) is not bool:
            raise FastIntegrationError(f"{name} must be boolean")
    if registered_callback is not None and not callable(registered_callback):
        raise FastIntegrationError("registered_callback must be callable")
    if loader is not None and not callable(loader):
        raise FastIntegrationError("loader must be callable")
    identifiers = [str(i) for i in range(count)] if source_ids is None else list(source_ids)
    if len(identifiers) != count or any(not isinstance(v, str) or not v for v in identifiers):
        raise FastIntegrationError("source_ids must be nonempty strings matching images")
    if len(set(identifiers)) != count:
        raise FastIntegrationError("source_ids must be unique")
    if shared_alignment is not None and (not isinstance(shared_alignment, Mapping)
            or set(shared_alignment) - set(identifiers)):
        raise FastIntegrationError("Shared alignment must refer to this color plane's source identities")
    if reference_source_id is not None and (not isinstance(reference_source_id, str) or not reference_source_id):
        raise FastIntegrationError("reference_source_id must be a nonempty string or None")
    if registration_seeds is not None:
        if not isinstance(registration_seeds, Mapping) or set(registration_seeds) - set(identifiers):
            raise FastIntegrationError("registration_seeds must map existing source IDs to seed vectors")
        registration_seeds = dict(registration_seeds)
        for source_id, seeds in registration_seeds.items():
            try:
                values = tuple(seeds)
            except TypeError as exc:
                raise FastIntegrationError("registration seed values must be vectors") from exc
            if len(values) != 1 or type(values[0]) is not int or not 0 < values[0] < 2**64:
                raise FastIntegrationError("FI replay requires one nonzero uint64 seed per source")
            registration_seeds[source_id] = values

    from glass.engine.wbpp_registration_gpu import RegistrationError
    from glass.engine.wbpp_star_detector import detect_stars_gpu
    from glass.engine.wbpp_warp_gpu import warp

    native = _native()
    reference = _load_plane(reference_image, loader, "reference image")
    reference_stats = source_statistics_gpu(reference)
    framework = reference_catalog_gpu(reference) if shared_alignment is None else None
    original_framework = framework["stars"] if framework is not None else np.empty((0, 2))
    local_framework = original_framework
    if shared_alignment is None and len(local_framework) < 4:
        raise FastIntegrationError("FI reference has fewer than four usable reference stars")
    shape = reference.shape
    accumulator = native.FastIntegrationAccumulator(*shape)
    previous_matrix = None
    previous_source_id = reference_source_id
    framework_source_id = reference_source_id
    original_framework_active = True
    records, pending, batch_boundaries = [], [], []
    integrated = 0

    def finish_batch():
        nonlocal integrated
        if not pending:
            return
        batch_records = [item[0] for item in pending]
        stats = np.ascontiguousarray([item["statistics"] for item in batch_records])
        weights = np.ascontiguousarray([item["weight"] for item in batch_records])
        drizzle = drizzle_metadata_gpu(stats, reference_stats, weights,
                                       normalize_weights=not batch_boundaries)
        masks = np.empty((len(pending), *shape), np.uint8) if include_rejection_masks else None
        for top in range(0, shape[0], tile_rows):
            bottom = min(shape[0], top + tile_rows)
            tile = np.stack([item[1][top:bottom] for item in pending])
            flags = accumulator.add_tile(tile, stats, reference_stats, weights, top,
                                         2, 3., 3., include_rejection_masks)
            if masks is not None:
                masks[:, top:bottom] = flags
        batch_boundaries.append([record["source_id"] for record in batch_records])
        for index, (record, pixels) in enumerate(pending):
            record["status"] = "integrated"
            record["batch_index"] = len(batch_boundaries) - 1
            record["drizzle_metadata"] = {
                key: float(drizzle[key][index]) for key in ("location", "reference_location", "scale")}
            record["drizzle_metadata"].update(
                weight=float(drizzle["weights"][index]), alignment_origin=drizzle["alignment_origin"])
            record["audit"]["drizzle_weight_normalized"] = record["batch_index"] == 0
            if masks is not None and registered_callback is None:
                record["rejection_mask"] = masks[index]
            if registered_callback is not None:
                solution = {key: record[key] for key in (
                    "matrix", "inverse_matrix", "statistics", "weight", "median_error", "peak_error",
                    "drizzle_metadata")}
                solution["reference_statistics"] = reference_stats.copy()
                if masks is not None:
                    solution["rejection_mask"] = masks[index]
                registered_callback(record["source_id"], pixels, solution, record["audit"])
        integrated += len(pending)
        pending.clear()

    for index, item in enumerate(images):
        source = _load_plane(item, loader, "target image")
        if source.shape != shape:
            raise FastIntegrationError("FI source and reference geometries must match")
        # This GPU scan rejects nonfinite input before a failed-star outcome can
        # hide a numerical error. The registered statistics are measured later.
        source_statistics_gpu(source)
        if shared_alignment is not None:
            sid = identifiers[index]
            if sid not in shared_alignment:
                records.append({"source_id": sid, "input_index": index, "status": "failed",
                                "error": "The shared alignment rejected the guide frame"})
                continue
            accepted = shared_alignment[sid]
            registered = warp(source, accepted["matrix"], output_shape=shape,
                              pixel_interpolation=4, clamping_threshold=.3).pixels
            record = {key: accepted[key] for key in ("matrix", "inverse_matrix", "weight", "median_error", "peak_error")}
            record.update(source_id=sid, input_index=index, status="pending", statistics=source_statistics_gpu(registered),
                          audit={"actual_backend": "cuda", "alignment": "shared_cfa_guide",
                                 "weighting_scheme": weighting_scheme, "pixel_interpolation": "Lanczos3"})
            records.append(record)
            pending.append((record, registered))
            if len(pending) == batch_size:
                finish_batch()
            continue
        record = {"source_id": identifiers[index], "input_index": index, "status": "pending",
                  "previous_source_id": previous_source_id,
                  "previous_is_reference": previous_matrix is None,
                  "reference_framework": {"source_id": framework_source_id,
                                          "kind": "original_reference" if original_framework_active else "global_recovery",
                                          "star_xy": local_framework[:, :2].tolist()}}
        tracking = track_local_stars_gpu(source, local_framework, previous_matrix=previous_matrix)
        fit = None
        if not tracking["requires_full_alignment"]:
            try:
                fit = fit_local_alignment_gpu(tracking)
            except RegistrationError:
                fit = None
        use_global = fit is None or fit["requires_full_alignment"]
        global_audit = None
        next_framework = local_framework
        try:
            if use_global:
                from glass.engine.wbpp_fast_registration_gpu import match_fast_catalogs

                target_catalog = detect_stars_gpu(source, options={
                    "noise_reduction_filter_radius": 2})["stars"]
                if min(len(framework["detection"]["stars"]), len(target_catalog)) < 5:
                    raise FastIntegrationError("FI full alignment has fewer than five detected stars")
                full = match_fast_catalogs(framework["detection"]["stars"][:, :2], target_catalog[:, :2],
                                          worker_seeds=None if registration_seeds is None else
                                          registration_seeds.get(identifiers[index]))
                global_audit = full["audit"]
                recovered = recover_reference_framework_gpu(reference, target_catalog, full["inverse_matrix"])
                next_framework = recovered["reference_stars"]
                tracking = track_local_stars_gpu(source, recovered["target_stars"])
                tracking["reference_stars"] = recovered["reference_stars"][tracking["reference_indices"]]
                fit = fit_local_alignment_gpu(tracking)
                if fit["requires_full_alignment"]:
                    raise FastIntegrationError("FI rebuilt framework exceeded median alignment tolerance")
            weight_result = measure_frame_weight_gpu(
                source, original_framework, fit["matrix"], weighting_scheme=weighting_scheme)
        except (RegistrationError, FastIntegrationError) as exc:
            record.update(status="failed", error=str(exc), full_alignment=use_global)
            if global_audit is None and isinstance(exc, RegistrationError):
                global_audit = exc.audit
            if global_audit is not None:
                record["global_alignment_audit"] = global_audit
            records.append(record)
            continue
        previous_matrix = np.asarray(fit["matrix"])
        previous_source_id = identifiers[index]
        # FI retains the complete search framework, including stars temporarily
        # absent from this fit. A global recovery replaces that framework.
        local_framework = np.asarray(next_framework)
        if use_global:
            framework_source_id = identifiers[index]
            original_framework_active = False
        record["fitted_reference_xy"] = tracking["reference_stars"][:, :2].tolist()
        registered = warp(source, previous_matrix, output_shape=shape,
                          pixel_interpolation=4, clamping_threshold=.3).pixels
        stats = source_statistics_gpu(registered)
        record.update(matrix=previous_matrix, inverse_matrix=np.asarray(fit["forward_matrix"]),
                      median_error=fit["median_error"], peak_error=fit["peak_error"],
                      matched_stars=len(tracking["target_stars"]), full_alignment=use_global,
                      statistics=stats, weight=weight_result["weight"], audit={
                          "actual_backend": "cuda", "native_runtime_required": False,
                          "cpu_fallback": False, "alignment": "full_recovery" if use_global else "local",
                          "weighting_scheme": weighting_scheme, "pixel_interpolation": "Lanczos3"})
        if global_audit is not None:
            record["audit"]["global_alignment"] = global_audit
        records.append(record)
        pending.append((record, registered))
        if len(pending) == batch_size:
            finish_batch()
    finish_batch()
    if integrated == 0:
        raise FastIntegrationError("FastIntegration produced no successfully integrated frames")
    result = accumulator.finish(integrated)
    return FastIntegrationResult(
        pixels=result["pixels"], coverage=result["coverage"], weight_sums=result["weight_sums"],
        rejection_low=result["rejection_low"] if generate_rejection_maps else None,
        rejection_high=result["rejection_high"] if generate_rejection_maps else None,
        frames=records, reference_statistics=reference_stats, reference_catalog=original_framework,
        audit={"scope": "fast_integration_original_image_pipeline", "producer": "glass",
               "actual_backend": "cuda", "cpu_fallback": False, "native_runtime_required": False,
               "reference_source_id": reference_source_id, "weighting_scheme": weighting_scheme,
               "input_frames": count, "integrated_frames": integrated,
               "failed_frames": count - integrated, "batch_source_ids": batch_boundaries,
               "alignment_scheduling": "shared_cfa_guide" if shared_alignment is not None else "input_order_latest_successful_predecessor",
               "native_scheduling_note": "parallel native readers can change alignment predecessor order",
               "batch_size": batch_size, "tile_rows": tile_rows,
               "rejection": "winsorized", "sigma_low": 3., "sigma_high": 3.,
               "equivalence": "not_certified", "complete_fast_integration": True,
               "validation_profile": "FI_1.3.4_mono_WBPP_3.1.2_finite_native_cases_exact"})
