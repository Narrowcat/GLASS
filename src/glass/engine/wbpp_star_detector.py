"""Independent CUDA multiscale stellar-structure detection.

The executable algorithm follows the documented PCL 2.11 detector stages; it
does not call PixInsight or import native star lists. Native equivalence remains
an explicit validation property, not an assumption from matching formulas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend
from glass.engine.wbpp_measurement_gpu import _is_device_tensor, _device_image_spec, _workspace_limit


CATALOG_COLUMNS = (
    "x", "y", "x0", "y0", "x1", "y1", "sample_x0", "sample_y0",
    "sample_x1", "sample_y1", "area", "flux", "background", "background_sigma",
    "peak", "maximum", "snr", "kurtosis", "significant_count", "local_maxima",
    "structure_id", "coverage", "reserved0", "reserved1",
)
STATUS = {
    0: "accepted", 1: "geometric_rejection", 2: "background_not_converged",
    3: "no_significant_samples", 4: "clustered_source", 5: "undefined_centroid",
    6: "above_upper_limit", 7: "distorted_structure", 8: "masked_centroid",
    9: "candidate_workspace_exceeded", 10: "below_min_snr", 11: "below_sensitivity",
    12: "flat_structure", 13: "below_automatic_size", 14: "conflicting_source",
}
_INITIAL_CANDIDATE_PIXELS = 65536
_MAX_CANDIDATE_PIXELS = 4194304
_INITIAL_CANDIDATES = 1000000
_MAX_CANDIDATES = 1000000


@dataclass(frozen=True)
class StarDetectorOptions:
    structure_layers: int = 5
    noise_layers: int = 0
    hot_pixel_filter_radius: int = 1
    noise_reduction_filter_radius: int = 0
    min_structure_size: int = 0
    local_detection_filter_radius: int = 2
    sensitivity: float = 0.5
    peak_response: float = 0.5
    min_snr: float = 0.0
    bright_threshold: float = 3.0
    max_distortion: float = 0.6
    local_maxima_detection_limit: float = 0.75
    upper_limit: float = 1.0
    upper_limit_relative: bool = False
    allow_clustered_sources: bool = False
    no_local_maxima_detection: bool = False
    invert: bool = False
    # None grows the temporary workspace on capacity failure. An explicit
    # integer remains a hard caller-specified bound, not a science threshold.
    max_candidate_pixels: int | None = None
    max_candidates: int = 1000000
    # Recorded PI 1.9.5 build 1706 machine performance setting. PCL's API-free
    # fallback is 5, but that differs from this native baseline's arithmetic.
    separable_filter_size: int = 17


def _validated_options(options: StarDetectorOptions | dict | None) -> dict[str, Any]:
    if options is None:
        options = StarDetectorOptions()
    if isinstance(options, dict):
        extra = set(options) - {f.name for f in fields(StarDetectorOptions)}
        if extra:
            raise ValueError(f"unknown star detector options: {sorted(extra)}")
        options = StarDetectorOptions(**options)
    if not isinstance(options, StarDetectorOptions):
        raise TypeError("options must be StarDetectorOptions, dict, or None")
    data = asdict(options)
    if data["max_candidate_pixels"] is None:
        data["max_candidate_pixels"] = _INITIAL_CANDIDATE_PIXELS
    ints = {
        "structure_layers": (1, 8), "noise_layers": (0, 4),
        "hot_pixel_filter_radius": (0, 3), "noise_reduction_filter_radius": (0, 64),
        "min_structure_size": (0, 2**31 - 1), "local_detection_filter_radius": (1, 5),
        "max_candidate_pixels": (256, _MAX_CANDIDATE_PIXELS), "max_candidates": (1, 1000000),
        "separable_filter_size": (3, 257),
    }
    for key, (lo, hi) in ints.items():
        value = data[key]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{key} must be an integer")
        if not lo <= value <= hi:
            raise ValueError(f"{key} must be in [{lo}, {hi}]")
        data[key] = int(value)
    reals = {
        "sensitivity": (0, 1), "peak_response": (0, 1), "min_snr": (0, 1e30),
        "bright_threshold": (1, 100), "max_distortion": (0, 1),
        "local_maxima_detection_limit": (.1, 1), "upper_limit": (0, 1),
    }
    for key, (lo, hi) in reals.items():
        value = data[key]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"{key} must be a real number")
        if not lo <= value <= hi or not math.isfinite(value):
            raise ValueError(f"{key} must be finite and in [{lo}, {hi}]")
        data[key] = float(value)
    for key in ("allow_clustered_sources", "no_local_maxima_detection", "invert", "upper_limit_relative"):
        if not isinstance(data[key], (bool, np.bool_)):
            raise ValueError(f"{key} must be boolean")
        data[key] = bool(data[key])
    return data


def detect_stars_gpu(
    image: ArrayLike, *, options: StarDetectorOptions | dict | None = None,
    mask: ArrayLike | None = None, return_maps: bool = False,
    workspace_bytes: int | None = None, workspace_limit_bytes: int | None = None,
) -> dict[str, Any]:
    """Detect complete-frame structures on CUDA without an implicit CPU fallback.

    ``stars`` is a C-contiguous N x 24 float64 catalog sorted by decreasing flux;
    ``catalog`` retains all structures with aligned ``valid`` and ``status``.
    Coordinates are pixel-index centroids (PCL Star.pos), and rectangles are
    half-open. A PSF fit initialized in geometric pixel-center coordinates must
    add 0.5 to x/y. Flux here sums significant original pixels including local
    background, as in the detector; it is not fitted PSF aperture signal.

    The default candidate workspace starts at 65536 pixels and doubles on
    capacity failure, up to 4194304. An explicit ``max_candidate_pixels`` is
    a fixed bound that raises when exhausted. With the automatic workspace, structures
    still larger than the native limit are excluded as non-stars and counted in the audit.

    Candidates run independently in separate CUDA blocks, with unchanged
    per-candidate arithmetic. Scratch batches use at most 512 MiB or one eighth
    of currently free device memory, with room for at least one candidate.
    """
    effective = _validated_options(options)
    automatic_workspace = (
        options is None
        or isinstance(options, StarDetectorOptions) and options.max_candidate_pixels is None
        or isinstance(options, dict) and options.get("max_candidate_pixels") is None
    )
    device_input = _is_device_tensor(image)
    if device_input:
        shape = _device_image_spec(image, minimum=3)
        source = image
    else:
        source = np.asarray(image)
        if source.ndim != 2 or min(source.shape) < 3 or np.iscomplexobj(source):
            raise ValueError("star detection requires a real two-dimensional image, at least 3 x 3")
        if source.size > 2**31 - 1:
            raise ValueError("star detector requires fewer than 2^31 pixels")
        source = np.ascontiguousarray(source, dtype=np.float32)
        if workspace_bytes is not None or workspace_limit_bytes is not None:
            raise ValueError("detector workspace reservations require a DeviceTensor input")
    if mask is not None:
        if _is_device_tensor(mask):
            if not device_input or tuple(mask.shape) != shape or np.dtype(mask.dtype) != np.dtype(np.uint8):
                raise ValueError("device mask must be matching uint8 with a device image")
        else:
            selected = np.asarray(mask)
            if selected.shape != source.shape or selected.dtype.kind not in "bu":
                raise ValueError("mask must be a matching boolean or unsigned-byte image")
            mask = np.ascontiguousarray(selected != 0, dtype=np.uint8)
    native = _backend()
    if not hasattr(native, "detect_stars"):
        raise CUDAUnavailableError("this WBPP CUDA module does not contain the independent star detector")
    if device_input and not getattr(native, "cuda_star_detector_device_inputs", False):
        raise CUDAUnavailableError("this CUDA module does not contain device-input star detection")
    if device_input:
        candidate_bytes = _workspace_limit(workspace_bytes, 512 * 1024**2, name="workspace_bytes")
        estimate = detector_workspace_estimate(shape, options=effective, workspace_bytes=candidate_bytes)
        total_limit = _workspace_limit(workspace_limit_bytes, estimate["suggested_limit_bytes"])
    automatic_candidates = (
        options is None
        or isinstance(options, StarDetectorOptions) and options.max_candidates == _INITIAL_CANDIDATES
        or isinstance(options, dict) and "max_candidates" not in options
    )
    count_capacities = [effective["max_candidates"]]
    capacities, exceeded_counts = [], []
    while True:
        capacity = effective["max_candidate_pixels"]
        try:
            if device_input:
                result = dict(native.detect_stars_device(source, effective, mask, bool(return_maps),
                    workspace_bytes=candidate_bytes, workspace_limit_bytes=total_limit))
            else:
                result = dict(native.detect_stars(source, effective, mask, bool(return_maps)))
        except RuntimeError as error:
            # This exact native error denotes directory capacity, before source
            # selection/PSF fitting. Never swallow unrelated CUDA/data failures.
            if (str(error) != "star detector max_candidates exceeded"
                    or not automatic_candidates or effective["max_candidates"] >= _MAX_CANDIDATES):
                raise
            previous = effective["max_candidates"]
            effective["max_candidates"] = min(previous * 2, _MAX_CANDIDATES)
            count_capacities.append(effective["max_candidates"])
            # Respect caller-owned workspace reservations. Only an automatic
            # limit may grow; explicit limits remain enforced by native allocation.
            if device_input and workspace_limit_bytes is None:
                total_limit = detector_workspace_estimate(shape, options=effective,
                    workspace_bytes=candidate_bytes)["suggested_limit_bytes"]
            import sys
            print(f"GLASS_STAR_CANDIDATE_CAPACITY_RETRY from={previous} to={effective['max_candidates']}",
                  file=sys.stderr, flush=True)
            continue
        capacities.append(capacity)
        exceeded = int(np.count_nonzero(result["status"] == 9))
        exceeded_counts.append(exceeded)
        if not exceeded:
            break
        if automatic_workspace and capacity >= _MAX_CANDIDATE_PIXELS:
            # A connected structure larger than the native limit (about 2048 x 2048 pixels)
            # cannot be a star; keep it excluded (status 9) instead of aborting the job.
            # The marker line lets operators list affected jobs from their retained logs.
            import sys
            print(f"GLASS_OVERSIZED_STAR_STRUCTURES_EXCLUDED count={exceeded} limit={_MAX_CANDIDATE_PIXELS}", file=sys.stderr, flush=True)
            break
        if not automatic_workspace:
            policy = "explicit capacity"
            raise RuntimeError(
                f"star detector candidate workspace exceeded at {capacity} pixels "
                f"({policy}); attempted capacities {capacities}; "
                f"{exceeded} candidates remain; increase max_candidate_pixels if below "
                f"the native limit {_MAX_CANDIDATE_PIXELS}"
            )
        effective["max_candidate_pixels"] = min(capacity * 2, _MAX_CANDIDATE_PIXELS)
        # Drop potentially large map arrays before another full CUDA attempt.
        del result
    result["columns"] = CATALOG_COLUMNS
    result["status_names"] = STATUS.copy()
    result["xy"] = np.ascontiguousarray(result["stars"][:, :2])
    result["flux"] = np.ascontiguousarray(result["stars"][:, 11])
    result["audit"] = {
        "producer": "glass", "backend": "cuda", "cpu_fallback": False,
        "native_runtime_required": False, "stage": "multiscale_star_detection",
        "equivalence": "not_certified", "options": effective,
        "pixel_statistics_backend": "cuda", "structure_growth_backend": "cuda",
        "psf_fitting": False, "coordinate_convention": "pixel_index_centroid",
        "min_star_size": result["min_star_size"],
        "structure_median": result["structure_median"],
        "threshold": result["threshold"], "noise": result["noise"],
        "candidate_count": len(result["catalog"]), "star_count": len(result["stars"]),
        "convolution_crossover": effective["separable_filter_size"],
        "effective_upper_limit": result["effective_upper_limit"],
        "candidate_count_workspace": {
            "automatic": automatic_candidates,
            "attempt_capacities": count_capacities,
            "retry_count": len(count_capacities) - 1,
            "capacity": effective["max_candidates"],
            "native_limit": _MAX_CANDIDATES,
        },
        "candidate_workspace": {
            "automatic": automatic_workspace,
            "attempt_capacities": capacities,
            "exceeded_candidate_counts": exceeded_counts,
            "retry_count": len(capacities) - 1,
            "capacity": effective["max_candidate_pixels"],
            "native_limit": _MAX_CANDIDATE_PIXELS,
            "oversized_structures_excluded": exceeded_counts[-1],
        },
    }
    if "candidate_batch_size" in result:
        result["audit"]["candidate_scheduling"] = {
            "block_threads": 1,
            "candidates_per_block": 1,
            "batch_size": result["candidate_batch_size"],
            "batch_count": result["candidate_batch_count"],
            "workspace_bytes": result["candidate_workspace_bytes"],
        }
    if "device_workspace" in result:
        result["audit"].update(device_input=True, device_workspace=dict(result["device_workspace"]))
    return result


def detector_workspace_estimate(shape, *, options=None, workspace_bytes=None) -> dict[str, Any]:
    """Pure admission suggestion; actual owned/CUB scratch has a native hard cap."""
    if (len(shape) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 3 for v in shape)
            or math.prod(shape) > 2**31 - 1):
        raise ValueError("detector workspace requires a 2-D shape of at least 3 x 3")
    effective = _validated_options(options)
    candidate = _workspace_limit(workspace_bytes, 512 * 1024**2, name="workspace_bytes")
    return {"suggested_limit_bytes": 80 * math.prod(shape) + candidate + 64 * effective["max_candidates"] + 64 * 1024**2,
            "candidate_workspace_limit_bytes": candidate,
            "minimum_candidate_bytes": effective["max_candidate_pixels"] * 8,
            "cap_enforcement": "all_device_vectors_and_Thrust_algorithm_temporaries"}


def detect_stars_device_gpu(image: Any, **options) -> dict[str, Any]:
    """Explicit DeviceTensor detection; output catalogs remain host metadata."""
    _device_image_spec(image, minimum=3)
    return detect_stars_gpu(image, **options)
