"""Independent CUDA PSF fitting and source-pixel aperture photometry.

This module does not import PixInsight, load native catalogs, or fall back to a
CPU numerical implementation. Source coordinates are detector pixel indices;
the fitter adds 0.5 to obtain geometrical pixel centers. Rectangles are half-open
detector bounding boxes. Direct ``adaptive=False`` uses the requested rectangle
and the documented PSFFit inclusive upper sample boundary (x1+1, y1+1).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend
from glass.engine.wbpp_measurement_gpu import _is_device_tensor, _device_image_spec, _workspace_limit

PSF_MODELS = {
    "auto": -1,
    "gaussian": 0,
    "moffat25": 1,
    "moffat4": 2,
    "moffat6": 3,
    "moffat8": 4,
    "moffat10": 5,
    "moffat15": 6,
    "lorentzian": 7,
    "moffat": 8,
}
PSF_COLUMNS = (
    "status",
    "termination",
    "B",
    "A",
    "cx",
    "cy",
    "sx",
    "sy",
    "theta",
    "beta",
    "mad",
    "flux",
    "signal",
    "signal_count",
    "barycenter_x",
    "barycenter_y",
    "x0",
    "y0",
    "x1",
    "y1",
    "evaluations",
    "iterations",
    "fwhmx",
    "fwhmy",
    "fwtmx",
    "fwtmy",
    "source_index",
    "initial_background",
    "model_code",
)
PSF_STATUS = {
    0: "fitted",
    1: "invalid_sampling_region",
    2: "sampling_capacity_exceeded",
    3: "nonfinite_sample",
    4: "fit_failed",
    5: "invalid_fitted_parameters",
    6: "psf_larger_than_region",
    7: "insignificant_signal",
    8: "centroid_rejected",
    9: "duplicate_centroid",
    11: "beta_upper_limit",
}


def fit_psf_catalog_gpu(
    image: ArrayLike,
    catalog: ArrayLike,
    *,
    model: str = "moffat4",
    growth: float = 1.0,
    adaptive: bool = True,
    tolerance: float = 1e-6,
    centroid_tolerance: float = 1.5,
    background_variation: float = 0.1,
    max_samples: int = 32768,
    reject_duplicates: bool = True,
    center_offset: float = 0.5,
    centroid_filter: bool = True,
    circular: bool = False,
    cooperative: bool | None = None,
    workspace_bytes: int | None = None,
    workspace_limit_bytes: int | None = None,
) -> dict[str, Any]:
    """Fit an elliptical PSF to every source using CUDA Float64 arithmetic.

    ``catalog`` has at least six columns: x,y,x0,y0,x1,y1. Detector catalogs
    with additional fields can be supplied directly. The returned full catalog
    preserves input order and failure rows; ``valid`` selects acceptable fits.
    ``signal`` is the positive source-pixel excess above fitted background within
    the (axis-aligned) native FWTM-growth aperture. ``flux`` uses the full sample
    region. Neither is an integral of the analytic model. No bright-tail removal,
    MAD weighting, or reordering is performed at this layer.

    ``moffat`` fits beta as an eighth parameter. It is separate from the fixed
    models used by ``auto``. FastIntegration uses this model with explicit
    sampling rectangles, ``center_offset=0`` and ``tolerance=1e-8``.

    Supported models use 64 threads per source by default on capable builds.
    The eight noncircular fixed models and ``auto`` retain Float64 LM arithmetic,
    the original reduction order, and Auto's strict minimum-MAD selection.
    Set ``cooperative=False`` for the serial comparison path; True requires
    the cooperative implementation. Both implementations batch
    sources within a device-memory budget instead of a fixed 128-source limit.
    """
    if model not in PSF_MODELS:
        raise ValueError(f"unsupported PSF model: {model}")
    if not isinstance(circular, (bool, np.bool_)) or (circular and model != "gaussian"):
        raise ValueError("circular PSF currently requires the Gaussian model")
    if cooperative is not None and not isinstance(cooperative, (bool, np.bool_)):
        raise ValueError("cooperative must be boolean or None")
    if cooperative and (model == "moffat" or circular):
        raise ValueError("cooperative PSF supports noncircular fixed models and Auto only")
    device_input = _is_device_tensor(image)
    if device_input:
        shape = _device_image_spec(image)
        source = image
    else:
        source = np.asarray(image)
    stars = np.asarray(catalog)
    if not device_input and (source.ndim != 2 or not source.size or np.iscomplexobj(source)):
        raise ValueError("PSF image must be a nonempty real 2-D array")
    if stars.ndim != 2 or stars.shape[1] < 6 or np.iscomplexobj(stars):
        raise ValueError("PSF catalog requires at least six real columns")
    for value, low, high, label in (
        (growth, 0.1, 10, "growth"),
        (tolerance, 1e-12, 1e-3, "tolerance"),
        (centroid_tolerance, 0, 1e9, "centroid_tolerance"),
        (background_variation, 0.005, 1, "background_variation"),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not low <= value <= high
            or not math.isfinite(value)
        ):
            raise ValueError(f"PSF {label} is outside its finite supported range")
    if (
        isinstance(max_samples, (bool, np.bool_))
        or not isinstance(max_samples, (int, np.integer))
        or not 16 <= max_samples <= 1048576
    ):
        raise ValueError("max_samples must be an integer in [16,1048576]")
    if not all(
        isinstance(v, (bool, np.bool_)) for v in (adaptive, reject_duplicates, centroid_filter)
    ):
        raise ValueError("PSF adaptive/reject_duplicates/centroid_filter must be boolean")
    if isinstance(center_offset, (bool, np.bool_)) or center_offset not in (0, 0.5):
        raise ValueError("center_offset must be 0 or 0.5")
    native = _backend()
    if not getattr(native, "cuda_psf_fitting", False):
        raise CUDAUnavailableError(
            "The installed CUDA module does not contain independent PSF fitting"
        )
    if cooperative is None:
        cooperative = model != "moffat" and not circular and getattr(native, "cuda_psf_cooperative", False)
    if cooperative and not getattr(native, "cuda_psf_cooperative", False):
        raise CUDAUnavailableError("The installed CUDA module has no cooperative PSF fitter")
    if device_input and not getattr(native, "cuda_psf_device_inputs", False):
        raise CUDAUnavailableError("The installed CUDA module has no device-input PSF fitter")
    scheduling = {"cooperative": True} if cooperative else {}
    if workspace_bytes is not None:
        scheduling["workspace_bytes"] = _workspace_limit(workspace_bytes, 512 * 1024**2, name="workspace_bytes")
    if device_input:
        estimate = psf_workspace_estimate(shape, len(stars), max_samples=max_samples, workspace_bytes=workspace_bytes)
        scheduling["workspace_limit_bytes"] = _workspace_limit(workspace_limit_bytes, estimate["suggested_limit_bytes"])
    elif workspace_limit_bytes is not None:
        raise ValueError("workspace_limit_bytes requires a DeviceTensor input")
    fit = native.fit_psf_catalog_device if device_input else native.fit_psf_catalog
    packet = fit(
            source if device_input else np.ascontiguousarray(source, dtype=np.float32),
            np.ascontiguousarray(stars[:, :6], dtype=np.float64),
            PSF_MODELS[model], adaptive, float(np.float32(growth)), float(tolerance),
            float(np.float32(centroid_tolerance)), float(np.float32(background_variation)),
            int(max_samples), reject_duplicates, float(center_offset), bool(centroid_filter), bool(circular),
            **scheduling)
    records = np.asarray(packet["catalog"] if device_input else packet)
    result = _fixed_psf_result(records, model=model, adaptive=adaptive, reject_duplicates=reject_duplicates,
        center_offset=center_offset, centroid_filter=centroid_filter, circular=circular, cooperative=cooperative)
    if device_input:
        result["device_workspace"] = dict(packet["workspace"])
        result["device_input"] = True
    return result


def _fixed_psf_result(records, *, model, adaptive, reject_duplicates, center_offset, centroid_filter,
                      circular=False, cooperative=True):
    result = {name: records[:, index] for index, name in enumerate(PSF_COLUMNS)}
    result.update(
        {
            "valid": records[:, 0] == 0,
            "catalog": records,
            "columns": PSF_COLUMNS,
            "rect": records[:, 16:20].astype(np.int64),
            "source_index": records[:, 26].astype(np.int64),
            "status": records[:, 0].astype(np.int32),
            "model_code": records[:, 28].astype(np.int32),
            "status_names": PSF_STATUS,
            "model": model,
            "backend": "cuda",
            "producer": "glass",
            "cpu_fallback": False,
            "equivalence": "under_validation",
            "adaptive_sampling": bool(adaptive),
            "duplicates_rejected": bool(reject_duplicates),
            "center_offset": float(center_offset),
            "centroid_filter": bool(centroid_filter),
            "centroid_coordinates": "geometric_pixel_centers",
            "circular": bool(circular),
            "cooperative": bool(cooperative),
        }
    )
    return result


def psf_workspace_estimate(shape, star_count: int, *, max_samples: int = 32768,
                           workspace_bytes: int | None = None) -> dict[str, Any]:
    """Exact maximum explicit buffer bytes for this PSF call (image excluded)."""
    if (len(shape) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v <= 0 for v in shape)
            or math.prod(shape) > 2**31 - 1):
        raise ValueError("PSF workspace requires a positive 2-D shape")
    if isinstance(star_count, (bool, np.bool_)) or not isinstance(star_count, (int, np.integer)) or not 0 <= star_count <= 2**31 - 1:
        raise ValueError("PSF workspace requires an int32 catalog count")
    if isinstance(max_samples, (bool, np.bool_)) or not isinstance(max_samples, (int, np.integer)) or not 16 <= max_samples <= 1048576:
        raise ValueError("PSF workspace max_samples must be in [16,1048576]")
    scratch = _workspace_limit(workspace_bytes, 512 * 1024**2, name="workspace_bytes")
    per_source = 16 * int(max_samples)
    batch = min(int(star_count), max(1, scratch // per_source))
    peak = int(star_count) * (6 * 8 + len(PSF_COLUMNS) * 8 + 4) + batch * per_source
    return {"suggested_limit_bytes": max(1, peak), "fixed_catalog_result_flag_bytes": int(star_count) * 284,
            "candidate_workspace_limit_bytes": scratch, "minimum_source_bytes": per_source,
            "maximum_batch_size": batch, "cap_enforcement": "all_explicit_PSF_buffers"}


def fit_psf_catalog_device_gpu(image: Any, catalog: ArrayLike, **options) -> dict[str, Any]:
    """Explicit DeviceTensor image and host source-catalog metadata."""
    _device_image_spec(image)
    return fit_psf_catalog_gpu(image, catalog, **options)


def fit_psf_crops_gpu(
    images: ArrayLike,
    catalog: ArrayLike,
    *,
    model: str = "moffat",
    growth: float = 1.0,
    tolerance: float = 1e-8,
    background_variation: float = 0.1,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Fit one source per independent same-size crop in a single CUDA batch.

    ``images`` is (N,H,W); catalog row i supplies crop i's x,y,x0,y0,x1,y1.
    This direct fitting profile uses the given geometric center and inclusive
    upper sample boundary, clipped to its own image. It performs no adaptive
    expansion, centroid filtering, or duplicate rejection across crops.
    Pixel coordinates and floating-point operations match individual direct
    ``fit_psf_catalog_gpu`` calls. Images are never assembled into a larger map.
    """
    source = np.asarray(images)
    stars = np.asarray(catalog)
    if source.ndim != 3 or min(source.shape[1:]) <= 0 or np.iscomplexobj(source):
        raise ValueError("PSF crops must be a real (N,H,W) array with positive H,W")
    if (
        stars.ndim != 2
        or stars.shape[1] < 6
        or stars.shape[0] != source.shape[0]
        or np.iscomplexobj(stars)
    ):
        raise ValueError("PSF crop catalog requires one row per crop and six columns")
    if model not in PSF_MODELS:
        raise ValueError(f"unsupported PSF model: {model}")
    for value, low, high, label in (
        (growth, 0.1, 10, "growth"),
        (tolerance, 1e-12, 1e-3, "tolerance"),
        (background_variation, 0.005, 1, "background_variation"),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not low <= value <= high
            or not math.isfinite(value)
        ):
            raise ValueError(f"PSF {label} is outside its finite supported range")
    if max_samples is None:
        max_samples = max(16, source.shape[1] * source.shape[2])
    if (
        isinstance(max_samples, (bool, np.bool_))
        or not isinstance(max_samples, (int, np.integer))
        or not 16 <= max_samples <= 1048576
    ):
        raise ValueError("max_samples must be an integer in [16,1048576]")
    native = _backend()
    if not hasattr(native, "fit_psf_crops"):
        raise CUDAUnavailableError(
            "The installed CUDA module does not contain batched PSF crop fitting"
        )
    records = np.asarray(
        native.fit_psf_crops(
            np.ascontiguousarray(source, dtype=np.float32),
            np.ascontiguousarray(stars[:, :6], dtype=np.float64),
            PSF_MODELS[model],
            float(np.float32(growth)),
            float(tolerance),
            float(np.float32(background_variation)),
            int(max_samples),
        )
    )
    result = {name: records[:, index] for index, name in enumerate(PSF_COLUMNS)}
    result.update(
        {
            "valid": records[:, 0] == 0,
            "catalog": records,
            "columns": PSF_COLUMNS,
            "rect": records[:, 16:20].astype(np.int64),
            "source_index": records[:, 26].astype(np.int64),
            "status": records[:, 0].astype(np.int32),
            "model_code": records[:, 28].astype(np.int32),
            "status_names": PSF_STATUS,
            "model": model,
            "backend": "cuda",
            "producer": "glass",
            "cpu_fallback": False,
            "equivalence": "under_validation",
            "adaptive_sampling": False,
            "duplicates_rejected": False,
            "center_offset": 0.0,
            "centroid_filter": False,
            "centroid_coordinates": "geometric_pixel_centers",
            "circular": False,
            "independent_crops": True,
            "max_samples": int(max_samples),
        }
    )
    return result


def refine_star_alignment_psf_gpu(
    image: ArrayLike,
    detector_result: dict[str, Any],
    *,
    centroid_tolerance: float = 0.5,
    max_samples: int = 32768,
    workspace_bytes: int | None = None,
    workspace_limit_bytes: int | None = None,
    parallel_finalize: bool = False,
    gpu_timing: bool = False,
    cooperative_circular: bool = False,
) -> dict[str, Any]:
    """Apply StarAlignment's circular-Gaussian refinement to a detector result.

    Pass the complete ``detect_stars_gpu`` result and its original image. The
    pre-PSF candidate set is recovered from detector statuses on CUDA: prior
    minimum-area and conflicting-source rejections are reconsidered. Image
    inversion/noise filtering follow the detector's recorded options. The GPU
    fits five parameters at tolerance 1e-8, rounds Star attributes to Float32,
    repeats automatic minimum-area/duplicate rejection, then orders by flux.

    Returned ``stars`` and ``xy`` use pixel-index coordinates, with the fitted
    geometrical center reduced by 0.5. This entry point is for the SA fitPSF
    branch; callers decide Never/Always/DistortionOnly before invoking it.
    """
    from glass.engine.wbpp_star_detector import CATALOG_COLUMNS, STATUS, _validated_options

    if not isinstance(detector_result, dict):
        raise TypeError("SA PSF refinement requires the complete detector result")
    audit = detector_result.get("audit", {})
    if "options" not in audit or audit.get("psf_fitting", False):
        raise ValueError("SA PSF refinement requires an unrefined detector result with options")
    options = _validated_options(audit["options"])
    if any(type(flag) is not bool for flag in (parallel_finalize, gpu_timing, cooperative_circular)):
        raise ValueError("SA PSF scheduling and timing flags must be boolean")
    device_input = _is_device_tensor(image)
    if device_input:
        shape = _device_image_spec(image)
        source = image
    else:
        source = np.asarray(image)
    catalog = np.asarray(detector_result.get("catalog"))
    status = np.asarray(detector_result.get("status"))
    if not device_input and (source.ndim != 2 or not source.size or np.iscomplexobj(source)):
        raise ValueError("SA PSF image must be a nonempty real two-dimensional array")
    if catalog.ndim != 2 or catalog.shape[1] != 24 or np.iscomplexobj(catalog):
        raise ValueError("SA PSF requires the full detector catalog with 24 columns")
    if status.ndim != 1 or status.shape[0] != len(catalog) or status.dtype.kind not in "iu":
        raise ValueError("SA PSF requires aligned integer detector statuses")
    if (
        isinstance(centroid_tolerance, (bool, np.bool_))
        or not isinstance(centroid_tolerance, (int, float, np.number))
        or not 0 <= centroid_tolerance <= 1e9
        or not math.isfinite(centroid_tolerance)
    ):
        raise ValueError("centroid_tolerance must be finite and nonnegative")
    if (
        isinstance(max_samples, (bool, np.bool_))
        or not isinstance(max_samples, (int, np.integer))
        or not 16 <= max_samples <= 1048576
    ):
        raise ValueError("max_samples must be an integer in [16,1048576]")
    native = _backend()
    if not hasattr(native, "refine_sa_psf"):
        raise CUDAUnavailableError("the CUDA module does not contain StarAlignment PSF refinement")
    scheduling = {}
    if device_input:
        if not getattr(native, "cuda_sa_psf_device_inputs", False):
            raise CUDAUnavailableError("the CUDA module does not contain device-input StarAlignment PSF refinement")
        estimate = sa_refine_workspace_estimate(shape, len(catalog), options=options,
            max_samples=max_samples, workspace_bytes=workspace_bytes)
        scheduling = {"workspace_bytes": estimate["candidate_workspace_limit_bytes"],
                      "workspace_limit_bytes": _workspace_limit(workspace_limit_bytes, estimate["suggested_limit_bytes"])}
        if parallel_finalize or gpu_timing:
            if not getattr(native, "cuda_sa_psf_parallel_finalize", False):
                raise CUDAUnavailableError("the CUDA module lacks admitted SA finalization/timing")
            scheduling.update(parallel_finalize=parallel_finalize, gpu_timing=gpu_timing)
        if cooperative_circular:
            if not getattr(native, "cuda_sa_psf_circular_cooperative", False):
                raise CUDAUnavailableError("the CUDA module lacks the circular cooperative SA solver")
            scheduling["cooperative_circular"] = True
    elif workspace_bytes is not None or workspace_limit_bytes is not None:
        raise ValueError("SA PSF workspace reservations require a DeviceTensor input")
    elif parallel_finalize or gpu_timing or cooperative_circular:
        raise ValueError("SA PSF scheduling and timing require a DeviceTensor input")
    refine = native.refine_sa_psf_device if device_input else native.refine_sa_psf
    result = dict(
        refine(
            source if device_input else np.ascontiguousarray(source, dtype=np.float32),
            np.ascontiguousarray(catalog, dtype=np.float64),
            np.ascontiguousarray(status, dtype=np.int32),
            float(np.float32(centroid_tolerance)),
            int(max_samples),
            options["min_structure_size"] == 0,
            options["invert"],
            options["noise_reduction_filter_radius"],
            options["hot_pixel_filter_radius"],
            options["separable_filter_size"],
            True,
            **scheduling,
        )
    )
    return _finish_sa_result(result, options, centroid_tolerance, device_input=device_input)


def _finish_sa_result(result, options, centroid_tolerance, *, device_input, shared_workspace=False):
    from glass.engine.wbpp_star_detector import CATALOG_COLUMNS, STATUS
    result["columns"] = (*CATALOG_COLUMNS[:22], "psf_signal", "psf_mad")
    result["psf_columns"] = PSF_COLUMNS
    result["status_names"] = {
        **STATUS,
        **{20 + key: "psf_" + name for key, name in PSF_STATUS.items()},
    }
    result["xy"] = np.ascontiguousarray(result["stars"][:, :2])
    result["flux"] = np.ascontiguousarray(result["stars"][:, 11])
    result["source_index"] = result["sorted_indices"]
    result["valid"] = np.asarray(result["valid"], dtype=np.bool_)
    result["audit"] = {
        "producer": "glass",
        "backend": "cuda",
        "cpu_fallback": False,
        "native_runtime_required": False,
        "stage": "star_alignment_psf_refinement",
        "equivalence": "under_validation",
        "options": options,
        "psf_fitting": True,
        "model": "gaussian",
        "circular": True,
        "fit_tolerance": 1e-8,
        "centroid_tolerance": float(np.float32(centroid_tolerance)),
        "coordinate_convention": "pixel_index_centroid",
        "selection_backend": "cuda",
        "sorting_backend": "cuda",
        "min_star_size": result["min_star_size"],
        "successful_fits": result["successful_fits"],
        "star_count": len(result["stars"]),
    }
    if device_input:
        result["audit"].update(device_input=True)
        if shared_workspace:
            result["audit"]["workspace_accounting"] = "shared_cohort"
        else:
            result["audit"]["device_workspace"] = dict(result["device_workspace"])
        if "device_scheduling" in result:
            result["audit"]["device_scheduling"] = dict(result["device_scheduling"])
        if "gpu_stage_timing" in result:
            result["audit"]["gpu_stage_timing"] = dict(result["gpu_stage_timing"])
    return result


def sa_refine_workspace_estimate(shape, candidate_count: int, *, options=None,
        max_samples: int = 32768, workspace_bytes: int | None = None) -> dict[str, Any]:
    """Admit all catalog rows and required preprocessing, never fewer sources.

    Fixed outputs/metadata use 653 bytes per detector candidate plus 12 bytes.
    The default retains the original 128-source scratch budget; an explicitly
    admitted larger workspace may fit more independent sources. The image is
    borrowed; inversion/noise preprocessing alone requires a private plane.
    Native hard admission also includes nested filter allocations/copy audits.
    """
    from glass.engine.wbpp_star_detector import _validated_options
    # Share shape/count/sample-cap validation with the ordinary fitter.
    psf_workspace_estimate(shape, candidate_count, max_samples=max_samples)
    effective = _validated_options(options)
    per_source = 16 * int(max_samples)
    scratch = _workspace_limit(workspace_bytes, 128 * per_source, name="workspace_bytes")
    batch = min(int(candidate_count), scratch // per_source)
    if candidate_count and not batch:
        raise ValueError("SA PSF candidate workspace cannot fit one source")
    image_bytes = 4 * math.prod(shape) if effective["invert"] or effective["noise_reduction_filter_radius"] else 0
    filter_bytes = 12 * math.prod(shape) if effective["noise_reduction_filter_radius"] else 0
    fixed = 653 * int(candidate_count) + 12
    return {"suggested_limit_bytes": fixed + batch * per_source + image_bytes + filter_bytes + 64 * 1024,
            "fixed_catalog_result_bytes": fixed, "candidate_workspace_limit_bytes": scratch,
            "maximum_batch_size": batch, "private_image_bytes": image_bytes,
            "filter_workspace_suggestion_bytes": filter_bytes,
            "cap_enforcement": "all_SA_PSF_buffers_and_nested_filter_temporaries"}


def refine_star_alignment_psf_device_gpu(image: Any, detector_result: dict[str, Any], **options) -> dict[str, Any]:
    _device_image_spec(image)
    return refine_star_alignment_psf_gpu(image, detector_result, **options)


class SAPsfWorkspaceError(RuntimeError):
    def __init__(self, message, code, audit):
        super().__init__(message)
        self.code, self.audit = code, audit


def fixed_psf_cohort_workspace_estimate(star_counts, *, max_samples=32768, workspace_bytes=None,
        reject_duplicates=True, maximum_workers=2048):
    """Pure byte bound for one shared complete-source fitting pool."""
    counts = list(star_counts)
    if not 1 <= len(counts) <= 64 or any(type(n) is not int or n < 0 for n in counts) or sum(counts) > 2**31-1:
        raise ValueError("fixed PSF cohort counts must be aligned nonnegative int32 counts")
    if type(max_samples) is not int or not 16 <= max_samples <= 1048576 or type(maximum_workers) is not int or not 1 <= maximum_workers <= 65536:
        raise ValueError("invalid fixed PSF cohort sample/worker capacity")
    if type(reject_duplicates) is not bool:
        raise ValueError("reject_duplicates must be boolean")
    payload = _workspace_limit(workspace_bytes, 512*1024**2, name="workspace_bytes")
    fixed = sum(counts)*288 + len(counts)*32 + 4 + (max(counts)*4 if reject_duplicates else 0)
    slots = min(sum(counts), maximum_workers, max(1,payload//(max_samples*16)))
    return {"candidate_workspace_limit_bytes": payload, "suggested_limit_bytes": fixed+slots*max_samples*16,
            "fixed_catalog_task_result_bytes": fixed, "maximum_workers": maximum_workers,
            "per_source_sample_capacity": max_samples, "science_rows_truncated": False}


def fit_psf_catalog_cohort_gpu(images, star_catalogs, *, model="moffat4", adaptive=True, growth=1.0,
        tolerance=1e-6, centroid_tolerance=1.5, background_variation=0.1, max_samples=32768,
        reject_duplicates=True, center_offset=0.5, centroid_filter=True, workspace_bytes=None,
        workspace_limit_bytes=None, maximum_workers=2048):
    """Independent fixed/Auto fits in one same-job default-stream cohort."""
    images, catalogs = list(images), list(star_catalogs)
    if not 1 <= len(images) <= 64 or len(images) != len(catalogs):
        raise ValueError("PSF cohort requires 1..64 aligned images/catalogs")
    if model not in PSF_MODELS or PSF_MODELS[model] > 7:
        raise ValueError("fixed PSF cohorts support fixed families and Auto")
    if any(type(x) is not bool for x in (adaptive, reject_duplicates, centroid_filter)):
        raise ValueError("PSF cohort flags must be boolean")
    for value, lo, hi in [(growth,.1,10),(tolerance,1e-12,1e-3),(centroid_tolerance,0,float('inf')),
                          (background_variation,float(np.float32(.005)),1)]:
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.number)) or not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError("invalid fixed PSF cohort fitting limits")
    if center_offset not in (0,.5):
        raise ValueError("center_offset must be 0 or 0.5")
    inputs=[]
    for image,catalog in zip(images,catalogs,strict=True):
        _device_image_spec(image)
        data=np.asarray(catalog)
        if data.ndim != 2 or data.shape[1] < 6 or np.iscomplexobj(data):
            raise ValueError("PSF cohort catalogs need six real coordinate/box columns")
        inputs.append(np.ascontiguousarray(data[:,:6],dtype=np.float64))
    plan=fixed_psf_cohort_workspace_estimate([len(x) for x in inputs],max_samples=max_samples,
        workspace_bytes=workspace_bytes,reject_duplicates=reject_duplicates,maximum_workers=maximum_workers)
    limit=_workspace_limit(workspace_limit_bytes,plan["suggested_limit_bytes"])
    native=_backend()
    if not getattr(native,"cuda_fixed_psf_cohort",False):
        raise CUDAUnavailableError("the native module lacks admitted fixed PSF cohorts")
    try:
        packet=dict(native.fit_fixed_psf_cohort_device(images,inputs,PSF_MODELS[model],adaptive,
            float(np.float32(growth)),float(tolerance),float(np.float32(centroid_tolerance)),float(np.float32(background_variation)),
            max_samples,reject_duplicates,float(center_offset),centroid_filter,
            workspace_bytes=plan["candidate_workspace_limit_bytes"],workspace_limit_bytes=limit,maximum_workers=maximum_workers))
    except RuntimeError as error:
        if not hasattr(error,"audit"):
            raise
        raise SAPsfWorkspaceError(str(error),getattr(error,"code","fixed_psf_cohort_execution_failed"),dict(error.audit)) from error
    packet["results"]=[_fixed_psf_result(np.asarray(r),model=model,adaptive=adaptive,reject_duplicates=reject_duplicates,
        center_offset=center_offset,centroid_filter=centroid_filter) for r in packet.pop("catalogs")]
    for result in packet["results"]:
        result.update(device_input=True,workspace_accounting="shared_cohort")
    return packet


def sa_refine_cohort_workspace_estimate(shapes, candidate_counts, *, options=None,
        max_samples=32768, workspace_bytes=None, maximum_workers=2048):
    """Pure admission bound for complete source tasks, never catalog truncation."""
    from glass.engine.wbpp_star_detector import _validated_options
    shapes, counts = list(shapes), list(candidate_counts)
    if not 1 <= len(shapes) <= 64 or len(shapes) != len(counts):
        raise ValueError("SA PSF cohort requires 1..64 aligned shapes/counts")
    if isinstance(max_samples, (bool, np.bool_)) or not isinstance(max_samples, (int, np.integer)) or not 16 <= max_samples <= 1048576:
        raise ValueError("max_samples must be an integer in [16,1048576]")
    if type(maximum_workers) is not int or not 1 <= maximum_workers <= 65536:
        raise ValueError("maximum_workers must be a positive integer <=65536")
    cfg = _validated_options(options)
    pixels, total = [], 0
    for shape, count in zip(shapes, counts, strict=True):
        if len(shape) != 2 or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1 for n in shape):
            raise ValueError("SA PSF cohort shapes must be positive 2-D integer shapes")
        size = int(shape[0]) * int(shape[1])
        if size > 2**31-1 or isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 0:
            raise ValueError("invalid SA PSF cohort pixel or catalog count")
        pixels.append(size*4)
        total += int(count)
    if total > 2**31-1:
        raise ValueError("SA PSF cohort row count exceeds int32")
    payload = _workspace_limit(workspace_bytes, 512*1024**2, name="workspace_bytes")
    per_source = int(max_samples)*16
    slots = min(total, maximum_workers, max(1, payload//per_source))
    fixed = total*661 + len(shapes)*84 + 4
    private = sum(b for b,n in zip(pixels,counts,strict=True) if n) if cfg["invert"] or cfg["noise_reduction_filter_radius"] else 0
    radius = cfg["noise_reduction_filter_radius"]
    filtering = max((b*3+4*(2*radius+1)**2 for b,n in zip(pixels,counts,strict=True) if n), default=0) if radius else 0
    return {"candidate_workspace_limit_bytes": payload, "suggested_limit_bytes": fixed+private+max(filtering, slots*per_source),
            "fixed_catalog_result_and_task_bytes": fixed, "private_image_bytes": private,
            "filter_workspace_suggestion_bytes": filtering, "per_source_work_bytes": per_source,
            "maximum_workers": maximum_workers, "work_bytes_upper_bound": slots*per_source,
            "sample_capacity_unchanged": int(max_samples), "science_rows_truncated": False}


def refine_star_alignment_psf_cohort_gpu(images, detector_results, *, centroid_tolerance=0.5,
        max_samples=32768, workspace_bytes=None, workspace_limit_bytes=None, maximum_workers=2048,
        gpu_timing=False):
    """Refine independent complete catalogs in one admitted default-stream pool."""
    from glass.engine.wbpp_star_detector import _validated_options
    images, detected = list(images), list(detector_results)
    if not 1 <= len(images) <= 64 or len(images) != len(detected):
        raise ValueError("SA PSF cohort requires 1..64 aligned images/detector results")
    if isinstance(centroid_tolerance, (bool, np.bool_)) or not isinstance(centroid_tolerance, (int, float, np.number)) or not math.isfinite(centroid_tolerance) or not 0 <= centroid_tolerance <= 1e9:
        raise ValueError("centroid_tolerance must be finite and nonnegative")
    if type(gpu_timing) is not bool:
        raise ValueError("gpu_timing must be boolean")
    shapes, catalogs, statuses, configs = [], [], [], []
    for image, result in zip(images, detected, strict=True):
        shapes.append(_device_image_spec(image))
        if not isinstance(result, dict) or "options" not in result.get("audit", {}) or result["audit"].get("psf_fitting", False):
            raise ValueError("SA PSF cohort requires unrefined detector results with options")
        cfg = _validated_options(result["audit"]["options"])
        # Detection can automatically enlarge this per-frame transport/scratch
        # capacity. It is not consumed by the PSF fitter; retain all actual
        # scientific controls and each frame's capacity in its own audit.
        if configs and any(cfg[k] != configs[0][k] for k in cfg if k != "max_candidate_pixels"):
            raise ValueError("one SA PSF cohort requires common detector controls")
        configs.append(cfg)
        catalog, status = np.asarray(result.get("catalog")), np.asarray(result.get("status"))
        if catalog.ndim != 2 or catalog.shape[1] != 24 or np.iscomplexobj(catalog):
            raise ValueError("SA PSF requires the full detector catalog with 24 columns")
        if status.ndim != 1 or len(status) != len(catalog) or status.dtype.kind not in "iu":
            raise ValueError("SA PSF requires aligned integer detector statuses")
        catalogs.append(np.ascontiguousarray(catalog, dtype=np.float64));statuses.append(np.ascontiguousarray(status, dtype=np.int32))
    cfg = configs[0]
    plan = sa_refine_cohort_workspace_estimate(shapes, [len(c) for c in catalogs], options=cfg,
        max_samples=max_samples, workspace_bytes=workspace_bytes, maximum_workers=maximum_workers)
    limit = _workspace_limit(workspace_limit_bytes, plan["suggested_limit_bytes"])
    native = _backend()
    if not getattr(native, "cuda_sa_psf_cohort", False):
        raise CUDAUnavailableError("the CUDA module lacks admitted SA PSF cohorts")
    try:
        packet = dict(native.refine_sa_psf_cohort_device(images, catalogs, statuses,
            float(np.float32(centroid_tolerance)), int(max_samples), cfg["min_structure_size"] == 0,
            cfg["invert"], cfg["noise_reduction_filter_radius"], cfg["hot_pixel_filter_radius"], cfg["separable_filter_size"],
            workspace_bytes=plan["candidate_workspace_limit_bytes"], workspace_limit_bytes=limit,
            maximum_workers=maximum_workers, gpu_timing=gpu_timing))
    except RuntimeError as error:
        if not hasattr(error, "audit"):
            raise
        raise SAPsfWorkspaceError(str(error), getattr(error, "code", "sa_psf_cohort_execution_failed"), dict(error.audit)) from error
    packet["results"] = [_finish_sa_result(dict(r), options, centroid_tolerance, device_input=True,
        shared_workspace=True) for r, options in zip(packet["results"], configs, strict=True)]
    return packet
