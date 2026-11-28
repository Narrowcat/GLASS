"""Independent CUDA estimation of WBPP local-normalization models.

Model application is a separate stage. This module never reads XNML files or
starts PixInsight. Development oracles are not a production input dependency.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
import hashlib
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend
from glass.engine.wbpp_local_normalization import WBPPNormalizationData, WBPPDeviceNormalizationData
from glass.engine.wbpp_measurement_gpu import _is_device_tensor


class LNEstimationError(RuntimeError):
    code = "ln_estimation_failed"


class LNDataError(LNEstimationError):
    """Insufficient scientific input; CUDA/configuration failures stay fatal."""

    code = "ln_data_failed"


class LNUnsupportedError(ValueError):
    code = "ln_unsupported_parameter"


SCALES = (32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192)


@dataclass(frozen=True, slots=True)
class LNConfig:
    scale: float = 1024
    method: str = "psf"
    no_scale: bool = False
    rejection: bool = True
    reference_rejection: bool = False
    reference_threshold: float = 3.0
    target_threshold: float = 3.2
    hot_pixel_filter_radius: int = 2
    noise_reduction_filter_radius: int = 0
    low_clipping: float = 0.000045
    high_clipping: float = 0.85
    background_sampling_delta: int = 32
    model_scaling_factor: float = 8.0
    psf_model: str = "auto"
    psf_growth: float = 1.0
    psf_max_stars: int = 24576
    psf_min_snr: float = 40.0
    allow_clustered_sources: bool = True
    psf_structure_layers: int = 5
    psf_noise_layers: int = 1
    psf_hot_pixel_filter_radius: int = 1
    psf_noise_reduction_filter_radius: int = 0
    psf_min_structure_size: int = 0
    saturation_threshold: float = 0.75
    saturation_relative: bool = True
    search_tolerance: float = 4.0
    rejection_limit: float = 0.3
    local_scale_corrections: bool = False
    global_location_normalization: bool = False
    separable_threshold: int = 17


@dataclass(frozen=True, slots=True)
class LNModelEstimate:
    model: WBPPNormalizationData
    audit: dict[str, Any]
    valid: bool
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class LNReferenceEstimate:
    background: np.ndarray
    protection_map: np.ndarray
    rejection_map: np.ndarray
    psf: Mapping[str, Any] | np.ndarray | None
    reference_digest: str
    config: LNConfig
    audit: dict[str, Any]
    ratio_input: np.ndarray | None = None
    structure_map: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class LNDeviceReferenceEstimate:
    reference_image: Any
    background: Any
    protection_map: Any
    rejection_map: Any
    psf: Mapping[str, Any] | np.ndarray | None
    reference_identity: Any
    config: LNConfig
    audit: dict[str, Any]
    ratio_input: Any | None = None
    structure_map: Any | None = None

    @property
    def reference_digest(self):
        return None  # Immutable catalog identity replaces full-image host hashing.

    def device_tensors(self) -> dict[str, Any]:
        return {name: value for name in ("reference_image", "background", "protection_map",
                                        "rejection_map", "ratio_input", "structure_map")
                if (value := getattr(self, name)) is not None}

    def with_device_tensors(self, tensors: dict[str, Any]):
        if set(tensors) - set(self.device_tensors()):
            raise ValueError("unknown prepared LN device buffer")
        return replace(self, **tensors)


def effective_scale(requested: float) -> int:
    """Nearest native scale, with the smaller scale winning an exact tie."""
    if isinstance(requested, (bool, np.bool_)) or not math.isfinite(requested):
        raise ValueError("LN scale must be finite")
    if not 32 <= requested <= 8192:
        raise ValueError("LN scale must be in [32,8192]")
    # Integer process parameter assignment precedes the native permitted-scale
    # selection; callers retain the unrounded requested value in their audit.
    assigned = int(requested)
    return min(SCALES, key=lambda scale: abs(scale - assigned))


def config_from_wbpp(
    shape: tuple[int, int], wbpp_parameters: Mapping[str, Any] | None = None,
    *, reference_integration: bool = False,
) -> LNConfig:
    """Map the shared WBPP controls to one candidate/final LN process."""
    params = dict(wbpp_parameters or {})
    grid = params.get("localNormalizationGridSize", 4)
    if isinstance(grid, (bool, np.bool_)) or not math.isfinite(grid) or grid <= 0:
        raise ValueError("localNormalizationGridSize must be positive and finite")
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("LN shape must be (height,width)")
    psf_type = params.get("localNormalizationPsfType", 6)
    models = ("gaussian", "moffat15", "moffat4", "moffat6", "moffat8", "moffat10", "auto")
    if isinstance(psf_type, str):
        psf_type = psf_type.rsplit("_", 1)[-1].lower()
        psf_type = {"moffata": "moffat10"}.get(psf_type, psf_type)
        if psf_type not in models:
            raise ValueError("unknown WBPP localNormalizationPsfType")
        model = psf_type
    elif isinstance(psf_type, int) and not isinstance(psf_type, bool) and 0 <= psf_type < len(models):
        model = models[psf_type]
    else:
        raise ValueError("unknown WBPP localNormalizationPsfType")
    method = params.get("localNormalizationMethod", 0)
    if method not in (0, 1):
        raise ValueError("localNormalizationMethod must be 0 or 1")
    return LNConfig(
        scale=min(shape) / grid, method="psf" if method == 0 else "multiscale",
        reference_rejection=bool(reference_integration), psf_model=model,
        psf_growth=params.get("localNormalizationPsfGrowth", 1.0),
        psf_max_stars=params.get("localNormalizationPsfMaxStars", 24576),
        psf_min_snr=params.get("localNormalizationPsfMinSNR", 40.0),
        allow_clustered_sources=params.get("localNormalizationPsfAllowClusteredSources", True),
        low_clipping=params.get("localNormalizationLowClippingLevel", 0.000045),
        high_clipping=params.get("localNormalizationHighClippingLevel", 0.85),
    )


def _config(config: LNConfig | Mapping[str, Any] | None) -> LNConfig:
    if config is None:
        config = LNConfig()
    if isinstance(config, Mapping):
        unknown = set(config) - {field.name for field in fields(LNConfig)}
        if unknown:
            raise ValueError(f"unknown LN parameters: {sorted(unknown)}")
        config = LNConfig(**config)
    if not isinstance(config, LNConfig):
        raise TypeError("config must be LNConfig, a parameter mapping, or None")
    effective_scale(config.scale)
    for name in ("no_scale", "rejection", "reference_rejection", "allow_clustered_sources",
                 "saturation_relative", "local_scale_corrections", "global_location_normalization"):
        if not isinstance(getattr(config, name), (bool, np.bool_)):
            raise ValueError(f"{name} must be boolean")
    limits = {
        "reference_threshold": (0.1, 100), "target_threshold": (0.1, 100),
        "low_clipping": (0, 1), "high_clipping": (0, 1),
        "model_scaling_factor": (1, 64), "psf_growth": (0.1, 10),
        "psf_min_snr": (0, 1e30), "saturation_threshold": (0, 1),
        "search_tolerance": (0, 1e9), "rejection_limit": (0, 1),
    }
    for name, (low, high) in limits.items():
        value = getattr(config, name)
        if isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be finite and in [{low},{high}]")
    if config.low_clipping >= config.high_clipping:
        raise ValueError("low_clipping must be below high_clipping")
    int_limits = {
        "hot_pixel_filter_radius": (0, 3), "noise_reduction_filter_radius": (0, 64),
        "background_sampling_delta": (1, 1024), "psf_max_stars": (0, 1000000),
        "psf_structure_layers": (1, 8), "psf_noise_layers": (0, 4),
        "psf_hot_pixel_filter_radius": (0, 3), "psf_noise_reduction_filter_radius": (0, 64),
        "psf_min_structure_size": (0, 2**31 - 1),
        "separable_threshold": (1, 257),
    }
    for name, (low, high) in int_limits.items():
        value = getattr(config, name)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not low <= value <= high:
            raise ValueError(f"{name} must be an integer in [{low},{high}]")
    if config.method not in {"psf", "multiscale"}:
        raise ValueError("LN method must be psf or multiscale")
    if config.psf_model not in {"auto", "gaussian", "moffat15", "moffat25", "moffat4", "moffat6", "moffat8", "moffat10"}:
        raise ValueError("unknown LN PSF model")
    return config


def _native():
    native = _backend()
    if not getattr(native, "cuda_ln_estimator", False):
        raise CUDAUnavailableError("The installed CUDA module has no independent LN estimator")
    return native


def robust_chauvenet_gpu(
    values: ArrayLike, *, rejection_limit: float = 0.5, large_sample_size: int = 20000,
) -> dict[str, Any]:
    """Run RCR on CUDA; zero selects PSFScale sample-object arithmetic.

    The result includes sorted values/original indices, the half-open retained
    interval, location, dispersion and iteration count. Constant/near-constant
    samples stop at zero dispersion, even if a distant minority remains. A
    positive large_sample_size uses native builtin-Double vector statistics;
    zero uses generic ordered means and single-tail removal as PSFScale does.
    """
    data = np.asarray(values)
    if data.ndim != 1 or not data.size or np.iscomplexobj(data):
        raise ValueError("RCR requires a nonempty real vector")
    if isinstance(rejection_limit, (bool, np.bool_)) or not math.isfinite(rejection_limit) or not 0 <= rejection_limit <= 1:
        raise ValueError("rejection_limit must be finite and in [0,1]")
    if isinstance(large_sample_size, (bool, np.bool_)) or not isinstance(large_sample_size, (int, np.integer)) or large_sample_size < 0:
        raise ValueError("large_sample_size must be a nonnegative integer")
    result = dict(_native().ln_robust_chauvenet(
        np.ascontiguousarray(data, dtype=np.float64), float(rejection_limit), int(large_sample_size),
    ))
    if result["status"]:
        raise LNEstimationError(f"RCR failed with status {result['status']}")
    result["audit"] = {
        "producer": "glass", "backend": "cuda", "cpu_fallback": False,
        "algorithm": "three_phase_robust_chauvenet_l1_intercept_fit",
        "equivalence": "not_certified", "large_sample_size": int(large_sample_size),
        "sample_arithmetic": "sample_object" if large_sample_size == 0 else "builtin_double_vector",
    }
    return result


def _matching_catalog(catalog: Mapping[str, Any] | ArrayLike) -> np.ndarray:
    if isinstance(catalog, Mapping):
        names = ("cx", "cy", "barycenter_x", "barycenter_y", "signal")
        try:
            data = np.column_stack([catalog[name] for name in names]).astype(np.float64)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"PSF catalog requires columns {names}") from exc
        if "valid" in catalog:
            valid = np.asarray(catalog["valid"], dtype=bool)
            if valid.shape != (len(data),):
                raise ValueError("PSF valid mask shape does not match its rows")
            # Serialize an existing fitting state, rather than fitting or
            # estimating any pixel quantity on the host.
            data[~valid, 4] = 0
    else:
        data = np.asarray(catalog)
    if data.ndim != 2 or data.shape[1] != 5 or np.iscomplexobj(data):
        raise ValueError("matching catalog must have five columns: cx,cy,bx,by,signal")
    return np.ascontiguousarray(data, dtype=np.float64)


def estimate_relative_scale_gpu(
    reference_psf: Mapping[str, Any] | ArrayLike,
    target_psf: Mapping[str, Any] | ArrayLike,
    *, search_tolerance: float = 4.0, rejection_limit: float = 0.3,
    device_anchor=None, workspace_bytes=None,
) -> dict[str, Any]:
    """Match registered PSFs and robustly estimate reference/target signal."""
    for value, name, maximum in ((search_tolerance, "search_tolerance", 1e9),
                                  (rejection_limit, "rejection_limit", 1)):
        if isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or not 0 <= value <= maximum:
            raise ValueError(f"invalid {name}")
    native = _native()
    function = native.ln_relative_scale_device_anchor if device_anchor is not None else native.ln_relative_scale
    result = dict(function(
        *((device_anchor,) if device_anchor is not None else ()),
        _matching_catalog(reference_psf), _matching_catalog(target_psf),
        float(search_tolerance), float(rejection_limit),
        **({"workspace_bytes": workspace_bytes} if device_anchor is not None else {}),
    ))
    result["valid"] = result["status"] == 0 and result["count"] > 0 and 1.0 + result["scale"] != 1.0
    result["audit"] = {
        "producer": "glass", "backend": "cuda", "cpu_fallback": False,
        "algorithm": "registered_psf_signal_ratio_robust_chauvenet",
        "equivalence": "not_certified", "matching_tie_rule": "stable_quadtree_nw_ne_sw_se",
        "matching_leaf_capacity": 40, "matching_geometry_epsilon": 1e-8,
    }
    return result


def apply_ln_process_gpu(
    image: ArrayLike, model: WBPPNormalizationData, *, truncate: bool = True, workspace_bytes=None,
) -> np.ndarray:
    """Generate the normalized diagnostic image using LN process arithmetic.

    ImageIntegration has a distinct interpolation summation order. This entry
    point is for the optional WBPP normalized image product; it preserves exact
    zero input samples and optionally clips the Float32 result to [0,1].
    """
    if not isinstance(model, (WBPPNormalizationData, WBPPDeviceNormalizationData)) or not model.valid:
        raise ValueError("a valid independently generated LN model is required")
    if model.channels != 1 or model.scaling is None or model.zero_offset is None:
        raise ValueError("LN diagnostic output currently requires a mono model")
    if model.has_global_normalization:
        raise LNUnsupportedError("LN process global normalization is not a WBPP-exposed setting")
    if not isinstance(truncate, (bool, np.bool_)):
        raise ValueError("truncate must be boolean")
    device = _is_device_tensor(image)
    data = image if device else np.asarray(image)
    if len(data.shape) != 2 or data.shape != (model.reference_height, model.reference_width) or (not device and np.iscomplexobj(data)):
        raise ValueError("LN diagnostic image geometry must match the reference model")
    native = _native()
    if device:
        if not isinstance(model, WBPPDeviceNormalizationData):
            raise ValueError("device LN process requires device coefficient buffers")
        if not getattr(native, "cuda_ln_device_state", False):
            raise CUDAUnavailableError("WBPP CUDA module requires LN device state rebuild")
        return native.ln_apply_process_device(data, model.scaling, model.zero_offset,
            float(model.bias[0]), bool(truncate), workspace_bytes=workspace_bytes)
    if not hasattr(native, "ln_apply_process"):
        raise CUDAUnavailableError("The installed CUDA module has no LN process application")
    return np.asarray(native.ln_apply_process(
        np.ascontiguousarray(data, dtype=np.float32), model.scaling[0], model.zero_offset[0],
        float(model.bias[0]), bool(truncate),
    ), dtype=np.float32)


def build_model_from_backgrounds_gpu(
    reference_background: ArrayLike, target_background: ArrayLike,
    *, scale: float, relative_scale: float = 1.0, model_scaling_factor: float = 8.0,
    no_scale: bool = False, workspace_bytes=None,
) -> LNModelEstimate:
    """Generate A/B from independently estimated backgrounds on CUDA.

    This injectable stage does not certify the provenance of its input arrays;
    the complete estimator supplies its own CUDA background products.
    """
    device = _is_device_tensor(reference_background)
    if device != _is_device_tensor(target_background):
        raise ValueError("LN background inputs must share the host/device representation")
    ref = reference_background if device else np.asarray(reference_background)
    tgt = target_background if device else np.asarray(target_background)
    if len(ref.shape) != 2 or ref.shape != tgt.shape or not all(ref.shape) or (not device and (np.iscomplexobj(ref) or np.iscomplexobj(tgt))):
        raise ValueError("LN backgrounds must be matching nonempty real 2-D arrays")
    effective = effective_scale(scale)
    if min(ref.shape) < 2 * effective:
        raise ValueError("LN image dimensions must be at least twice the effective scale")
    if not math.isfinite(relative_scale) or relative_scale <= 0:
        raise ValueError("relative_scale must be finite and positive")
    if not math.isfinite(model_scaling_factor) or not 1 <= model_scaling_factor <= 64:
        raise ValueError("model_scaling_factor must be in [1,64]")
    native = _native()
    if not hasattr(native, "ln_build_model"):
        raise CUDAUnavailableError("The installed CUDA module has no LN coefficient estimator")
    if device and not getattr(native, "cuda_ln_device_state", False):
        raise CUDAUnavailableError("WBPP CUDA module requires LN device state rebuild")
    function = native.ln_build_model_device if device else native.ln_build_model
    result = dict(function(
        ref if device else np.ascontiguousarray(ref, dtype=np.float32),
        tgt if device else np.ascontiguousarray(tgt, dtype=np.float32),
        effective, float(relative_scale), float(model_scaling_factor), bool(no_scale),
        **({"workspace_bytes": workspace_bytes} if device else {}),
    ))
    model_type = WBPPDeviceNormalizationData if device else WBPPNormalizationData
    model = model_type(
        reference_width=ref.shape[1], reference_height=ref.shape[0], scale=effective,
        data_version=2, valid=True,
        scaling=result["scaling"] if device else np.asarray(result["scaling"], dtype=np.float32)[None, ...],
        zero_offset=result["zero_offset"] if device else np.asarray(result["zero_offset"], dtype=np.float32)[None, ...],
        bias=np.zeros(1, dtype=np.float64),
        # WBPP passes a serialized XNML to ImageIntegration. PCL writes scalar
        # metadata with %.16g, then reads it with strtod; this can change one
        # Float64 ULP. Keep full precision for GPU A/B construction and audit,
        # but expose the file-consumer value here for PSFScaleSNR weighting.
        relative_scale_factors=(None if no_scale else
                                np.array([float(format(float(relative_scale), ".16g"))], dtype=np.float64)),
    )
    return LNModelEstimate(model, {
        "producer": "glass", "backend": "cuda", "cpu_fallback": False,
        "native_runtime_required": False, "stage": "ln_coefficients_from_backgrounds",
        "equivalence": "not_certified", "requested_scale": float(scale),
        "effective_scale": effective, "model_scaling_factor": model_scaling_factor,
        "model_shape": list(model.scaling.shape), "relative_scale": relative_scale,
        "relative_scale_metadata": (None if no_scale else float(model.relative_scale_factors[0])),
        "relative_scale_metadata_encoding": "xnml_16_significant_decimal",
        "input_background_provenance": "caller_supplied", "no_scale": bool(no_scale),
        "device_input_output": device, "workspace_bytes": result.get("workspace_bytes"),
    }, True)


def _image(image: ArrayLike, config: LNConfig) -> np.ndarray:
    if _is_device_tensor(image):
        if len(image.shape) != 2 or image.dtype != np.dtype(np.float32) or math.prod(image.shape) > 2**31 - 1:
            raise ValueError("LN device image must be an int32-indexed Float32 plane")
        if min(image.shape) < max(256, 2 * effective_scale(config.scale)):
            raise ValueError("LN requires min(width,height) >= max(256,2*effective_scale)")
        return image
    data = np.asarray(image)
    if data.ndim != 2 or np.iscomplexobj(data) or data.size > 2**31 - 1:
        raise ValueError("LN image must be a real, int32-indexed two-dimensional array")
    if min(data.shape) < max(256, 2 * effective_scale(config.scale)):
        raise ValueError("LN requires min(width,height) >= max(256,2*effective_scale)")
    return np.ascontiguousarray(data, dtype=np.float32)


def _digest(image: np.ndarray) -> str:
    if _is_device_tensor(image):
        raise ValueError("device image provenance requires an immutable catalog identity")
    return hashlib.sha256(memoryview(image).cast("B")).hexdigest()


def _controls(config: LNConfig) -> dict[str, Any]:
    values = asdict(config)
    values["scale"] = effective_scale(config.scale)
    return values


def _implemented(config: LNConfig) -> None:
    if config.local_scale_corrections:
        raise LNUnsupportedError("Independent local PSF scale-correction surfaces are not implemented")
    if config.global_location_normalization:
        raise LNUnsupportedError("Independent global location normalization has not yet been validated")


def ln_device_requirements(shape, *, config=None, operation="reference", psf_workspace_bytes=None) -> dict[str, Any]:
    """CPU metadata for admission; outputs and transient scratch are separate.

    An estimate simultaneously holds its target background/maps and generated
    coefficient grids. PSF detection/fitting headroom covers that separate child
    stage without retaining a private image population or host frame cache.
    """
    options = _config(config)
    _implemented(options)
    shape = tuple(shape)
    if len(shape) != 2 or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or x < 1 for x in shape):
        raise ValueError("LN shape must be two positive integer dimensions")
    h, w = map(int, shape)
    effective = effective_scale(options.scale)
    n = h * w
    if n > 2**31 - 1 or min(shape) < max(256, 2 * effective):
        raise ValueError("LN requires an int32 plane with min(width,height) >= max(256,2*effective_scale)")
    outputs = {}

    def add(name, dtype, geometry):
        outputs[name] = {"shape": tuple(geometry), "dtype": np.dtype(dtype).name,
                         "nbytes": math.prod(geometry) * np.dtype(dtype).itemsize}

    delta = options.background_sampling_delta
    columns = (w - 1 - (w % delta) // 2) // delta + 1
    rows = (h - 1 - (h % delta) // 2) // delta + 1
    sample_bytes = columns * rows * (2 * (delta // 2) + 1)**2 * 4
    workspace = 128 * n + sample_bytes + 32 * 1024**2
    multiscale = options.method == "multiscale" and not options.no_scale
    if operation == "reference":
        add("background", np.float32, shape)
        add("protection_map", np.uint8, shape)
        add("rejection_map", np.uint8, shape)
        if multiscale:
            add("ratio_input", np.float32, shape)
            add("structure_map", np.uint8, shape)
    elif operation in ("target", "estimate"):
        add("background", np.float32, shape)
        add("rejection_map", np.uint8, shape)
        if multiscale:
            add("structure_map", np.uint8, shape)
    elif operation == "process":
        add("pixels", np.float32, shape)
        workspace = 4
    elif operation not in ("model", "multiscale"):
        raise ValueError("unknown LN device operation")
    if operation in ("model", "estimate"):
        ratio = float(np.float32(options.model_scaling_factor) / np.float32(effective))
        gw, gh = round(w * ratio), round(h * ratio)
        if min(gw, gh) < 1 or gw * h > 2**31 - 1:
            raise ValueError("LN coefficient geometry exceeds int32 indexing")
        add("scaling", np.float32, (1, gh, gw))
        add("zero_offset", np.float32, (1, gh, gw))
        model_workspace = 8 * (gw * h + gw) + 4
        workspace = model_workspace if operation == "model" else max(workspace, model_workspace)
    if operation in ("reference", "estimate") and not options.no_scale and options.method == "psf":
        workspace = max(workspace, 1024**3 + 32 * n)
        if psf_workspace_bytes is not None:
            from glass.engine.wbpp_psf import psf_workspace_estimate
            count = options.psf_max_stars or 100000
            workspace = max(workspace, psf_workspace_estimate(shape, count,
                workspace_bytes=psf_workspace_bytes)["suggested_limit_bytes"])
    return {"outputs": outputs, "output_bytes": sum(x["nbytes"] for x in outputs.values()),
            "workspace_bytes": workspace, "compute_stream": "default",
            "workspace_policy": "conservative_private_scratch_and_thrust_reserve",
            "reader_normalization": "caller_explicit_reader_view"}


def _scale_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if not isinstance(value, np.ndarray)}


def _background_call(native, function, *args, **kwargs):
    try:
        return dict(function(*args, **kwargs))
    except RuntimeError as error:
        # The native exception has its own C++ type. Never infer scientific
        # failure from a substring that could mask a CUDA/runtime failure.
        if isinstance(error, getattr(native, "LNDataError", ())):
            raise LNDataError(str(error)) from error
        raise


def ln_psf_catalog_controls(config):
    """The complete detector and effective fitter controls for one LN image."""
    from glass.engine.wbpp_star_detector import StarDetectorOptions
    config = _config(config)
    _implemented(config)
    detector = StarDetectorOptions(
        structure_layers=config.psf_structure_layers, noise_layers=config.psf_noise_layers,
        hot_pixel_filter_radius=config.psf_hot_pixel_filter_radius,
        noise_reduction_filter_radius=config.psf_noise_reduction_filter_radius,
        min_structure_size=config.psf_min_structure_size, min_snr=config.psf_min_snr,
        allow_clustered_sources=config.allow_clustered_sources,
        upper_limit=config.saturation_threshold, upper_limit_relative=config.saturation_relative,
        separable_filter_size=config.separable_threshold)
    # Preserve PSFEstimator's Float32 setter and narrower growth clamp.
    growth = min(2.0, max(0.5, float(np.float32(config.psf_growth))))
    return detector, {"model": config.psf_model, "growth": growth}


def ln_psf_catalog_signature(config):
    config = _config(config)
    detector, fitter = ln_psf_catalog_controls(config)
    return (tuple(sorted(asdict(detector).items())), tuple(sorted(fitter.items())), config.psf_max_stars)


@dataclass(frozen=True, slots=True)
class LNBoundPSFCatalog:
    """CPU matching rows from this job's exact image version and fit controls."""
    catalog: Any
    image_identity: Any
    fit_signature: tuple


def bind_ln_psf_catalog(result, config, image_identity):
    hash(image_identity)
    rows = _matching_catalog(result)
    rows.flags.writeable = False
    return LNBoundPSFCatalog(rows, image_identity, ln_psf_catalog_signature(config))


def _bound_ln_psf_catalog(catalog, config, image_identity):
    if isinstance(catalog, LNBoundPSFCatalog):
        if catalog.image_identity != image_identity or catalog.fit_signature != ln_psf_catalog_signature(config):
            raise ValueError("prepared LN PSF catalog does not match this image version and fitting controls")
        return catalog.catalog
    return catalog


def detect_ln_psf_catalog_gpu(image, config, *, workspace_bytes=None):
    """Original LN detector with a CPU-only complete fitting draft."""
    from glass.engine.wbpp_star_detector import detect_stars_gpu
    config = _config(config)
    image = _image(image, config)
    detector, fitter = ln_psf_catalog_controls(config)

    # Relative saturation, including image maximum and threshold arithmetic,
    # is evaluated by the shared CUDA detector.
    detection = detect_stars_gpu(image, options=detector,
        **({"workspace_limit_bytes": workspace_bytes} if _is_device_tensor(image) and workspace_bytes is not None else {}))
    stars = detection["stars"]
    if config.psf_max_stars:
        stars = stars[:config.psf_max_stars]
    return {"stars": np.ascontiguousarray(stars[:, :6]), "detection_audit": detection["audit"],
            "fitter_options": fitter}


def _fit_catalog(image: np.ndarray, config: LNConfig, *, workspace_bytes=None,
                 psf_workspace_bytes=None) -> Mapping[str, Any]:
    from glass.engine.wbpp_psf import fit_psf_catalog_gpu
    draft = detect_ln_psf_catalog_gpu(image, config, workspace_bytes=workspace_bytes)
    result = fit_psf_catalog_gpu(image, draft["stars"], **draft["fitter_options"],
        **({"workspace_limit_bytes": workspace_bytes} if _is_device_tensor(image) and workspace_bytes is not None else {}),
        **({"workspace_bytes": psf_workspace_bytes} if psf_workspace_bytes is not None else {}))
    result["detection_audit"] = draft["detection_audit"]
    result["effective_growth"] = draft["fitter_options"]["growth"]
    return result


def prepare_ln_reference_gpu(
    reference: ArrayLike, *, config: LNConfig | Mapping[str, Any] | None = None,
    auxiliary_target: ArrayLike | None = None,
    reference_catalog: Mapping[str, Any] | ArrayLike | None = None,
    reference_identity=None, workspace_bytes=None, psf_workspace_bytes=None,
) -> LNReferenceEstimate:
    """Prepare one reusable reference, matching global LN batch semantics.

    For reference rejection, ``auxiliary_target`` must be the first enabled
    target whose path differs from the reference path. Array equality is not a
    substitute for that file-identity decision; the caller selects it. The
    reference itself remains a normal target when its output model is needed.
    """
    options = _config(config)
    _implemented(options)
    source = _image(reference, options)
    device = _is_device_tensor(source)
    if device and reference_identity is None:
        raise ValueError("DeviceTensor LN requires an immutable reference_identity")
    if device:
        hash(reference_identity)
    auxiliary = None if auxiliary_target is None else _image(auxiliary_target, options)
    if auxiliary is not None and _is_device_tensor(auxiliary) != device:
        raise ValueError("LN reference and auxiliary must share the host/device representation")
    if auxiliary is not None and auxiliary.shape != source.shape:
        raise ValueError("reference auxiliary target geometry must match")
    if options.rejection and options.reference_rejection and auxiliary is None:
        raise ValueError("reference rejection requires the first distinct enabled target")
    native = _native()
    if device and not getattr(native, "cuda_ln_device_state", False):
        raise CUDAUnavailableError("WBPP CUDA module requires LN device state rebuild")
    if not hasattr(native, "ln_reference_background"):
        raise CUDAUnavailableError("The installed CUDA module has no reference background estimator")
    if options.method == "multiscale" and not options.no_scale and not hasattr(native, "ln_multiscale_scale"):
        raise CUDAUnavailableError("The installed CUDA module has no multiscale LN estimator")
    psf = None
    if not options.no_scale and options.method == "psf":
        psf = _fit_catalog(source, options, workspace_bytes=workspace_bytes,
            psf_workspace_bytes=psf_workspace_bytes) if reference_catalog is None else _bound_ln_psf_catalog(reference_catalog, options, reference_identity)
        _matching_catalog(psf)
    function = native.ln_reference_background_device if device else native.ln_reference_background
    result = _background_call(native, function, source, auxiliary, _controls(options),
        **({"workspace_bytes": workspace_bytes} if device else {}))
    audit = {
        "producer": "glass", "backend": "cuda", "cpu_fallback": False,
        "native_runtime_required": False, "stage": "ln_reference_estimation",
        "equivalence": "not_certified", "parameters": asdict(options),
        "effective_scale": effective_scale(options.scale),
        "reference_sha256": None if device else _digest(source),
        "reference_identity": str(reference_identity) if device else None,
        "auxiliary_target_sha256": None if device or auxiliary is None else _digest(auxiliary),
        "noise": result["noise"], "clipped": result["clipped"],
        "rejected": result["rejected"], "sampling_nodes": result["sampling_nodes"],
        "psf_input": ("unused" if options.no_scale or options.method == "multiscale" else
                       "self_detected_and_fitted" if reference_catalog is None or isinstance(reference_catalog, LNBoundPSFCatalog) else "caller_supplied_fitted_catalog"),
        "background_algorithm": "clip_shepard_fill_multiscale_median_gaussian",
        "separable_convolution_threshold": options.separable_threshold,
        "device_input_output": device, "workspace_bytes": result.get("workspace_bytes"),
        "input_reader_normalization": "caller_explicit_reader_view",
    }
    if device:
        return LNDeviceReferenceEstimate(source, result["background"], result["protection_map"],
            result["rejection_map"], psf, reference_identity, options, audit,
            result.get("ratio_input"), result.get("structure_map"))
    return LNReferenceEstimate(
        np.asarray(result["background"], dtype=np.float32),
        np.asarray(result["protection_map"], dtype=np.uint8),
        np.asarray(result["rejection_map"], dtype=np.uint8), psf,
        audit["reference_sha256"], options, audit,
        result.get("ratio_input"), result.get("structure_map"),
    )


def estimate_ln_model_gpu(
    reference: ArrayLike, target: ArrayLike, *,
    config: LNConfig | Mapping[str, Any] | None = None,
    reference_state: LNReferenceEstimate | None = None,
    reference_catalog: Mapping[str, Any] | ArrayLike | None = None,
    target_catalog: Mapping[str, Any] | ArrayLike | None = None,
    auxiliary_target: ArrayLike | None = None,
    return_maps: bool = False, reference_identity=None, target_identity=None, workspace_bytes=None,
    psf_workspace_bytes=None,
) -> LNModelEstimate:
    """Estimate a self-generated LN model from registered mono Float32 images.

    Pass a prepared reference state for a batch. Without one, reference
    rejection uses the explicit auxiliary target, or this target for a single
    view-like call. It never substitutes an identity model for self-reference.
    """
    if reference_state is not None and not isinstance(reference_state, (LNReferenceEstimate, LNDeviceReferenceEstimate)):
        raise TypeError("reference_state must be LNReferenceEstimate")
    options = _config(reference_state.config if config is None and reference_state is not None else config)
    _implemented(options)
    source = _image(reference, options)
    data = _image(target, options)
    device = _is_device_tensor(source)
    if _is_device_tensor(data) != device:
        raise ValueError("LN reference and target must share the host/device representation")
    if device and reference_identity is None:
        raise ValueError("DeviceTensor LN requires an immutable reference_identity")
    if device:
        hash(reference_identity)
    if source.shape != data.shape:
        raise ValueError("LN reference and target must have identical registered geometry")
    if reference_state is None:
        reference_state = prepare_ln_reference_gpu(
            source, config=options, reference_catalog=reference_catalog,
            auxiliary_target=data if auxiliary_target is None else auxiliary_target,
            reference_identity=reference_identity, workspace_bytes=workspace_bytes,
            psf_workspace_bytes=psf_workspace_bytes,
        )
    elif not isinstance(reference_state, LNDeviceReferenceEstimate if device else LNReferenceEstimate):
        raise TypeError("reference_state must be LNReferenceEstimate")
    elif reference_state.config != options or (reference_state.reference_identity != reference_identity if device else reference_state.reference_digest != _digest(source)):
        raise ValueError("prepared LN reference does not match current image content and parameters")
    if reference_state.background.shape != data.shape:
        raise ValueError("prepared LN background geometry does not match")
    native = _native()
    background = _background_call(
        native, native.ln_target_background_device if device else native.ln_target_background, data,
        reference_state.protection_map if device else np.ascontiguousarray(reference_state.protection_map, dtype=np.uint8), _controls(options),
        **({"workspace_bytes": workspace_bytes} if device else {}),
    )
    relative: dict[str, Any] = {"valid": True, "scale": 1.0, "count": 0, "no_scale": True}
    if not options.no_scale and options.method == "psf":
        psf = _fit_catalog(data, options, workspace_bytes=workspace_bytes,
            psf_workspace_bytes=psf_workspace_bytes) if target_catalog is None else _bound_ln_psf_catalog(target_catalog, options, target_identity)
        relative = estimate_relative_scale_gpu(
            reference_state.psf, psf, search_tolerance=options.search_tolerance,
            rejection_limit=options.rejection_limit,
            device_anchor=data if device else None, workspace_bytes=workspace_bytes,
        )
    elif not options.no_scale:
        if reference_state.ratio_input is None or reference_state.structure_map is None or "structure_map" not in background:
            raise CUDAUnavailableError("The installed CUDA module lacks multiscale LN state estimation")
        function = native.ln_multiscale_scale_device if device else native.ln_multiscale_scale
        relative = dict(function(
            reference_state.ratio_input, data, reference_state.background, background["background"],
            reference_state.structure_map, background["structure_map"], float(options.rejection_limit),
            **({"workspace_bytes": workspace_bytes} if device else {}),
        ))
        relative["valid"] = relative["status"] == 0 and relative["count"] > 0 and 1.0 + relative["scale"] != 1.0
        relative["algorithm"] = "significant_structure_residual_ratio_robust_chauvenet"
    if not relative["valid"]:
        model = (WBPPDeviceNormalizationData if device else WBPPNormalizationData)(
            reference_width=data.shape[1], reference_height=data.shape[0],
            scale=effective_scale(options.scale), data_version=2, valid=False,
            scaling=None, zero_offset=None, bias=None, declared_channels=1,
        )
        return LNModelEstimate(model, {
            "producer": "glass", "backend": "cuda", "cpu_fallback": False,
            "native_runtime_required": False, "relative_scale": _scale_summary(relative),
            "parameters": asdict(options), "equivalence": "not_certified",
        }, False, "insufficient_valid_psf_scale_matches" if options.method == "psf" else "insufficient_multiscale_structure_samples")
    estimate = build_model_from_backgrounds_gpu(
        reference_state.background, background["background"], scale=options.scale,
        relative_scale=relative["scale"], model_scaling_factor=options.model_scaling_factor,
        no_scale=options.no_scale,
        workspace_bytes=workspace_bytes,
    )
    audit = dict(estimate.audit)
    audit.update({
        "stage": "independent_ln_estimation", "parameters": asdict(options),
        "input_background_provenance": "self_generated_cuda",
        "reference_sha256": reference_state.reference_digest, "target_sha256": None if device else _digest(data),
        "reference_identity": str(reference_identity) if device else None,
        "target_identity": str(target_identity) if device and target_identity is not None else None,
        "reference": reference_state.audit, "relative_scale_estimate": _scale_summary(relative),
        "target_noise": background["noise"], "target_clipped": background["clipped"],
        "target_rejected": background["rejected"], "target_sampling_nodes": background["sampling_nodes"],
        "psf_input": ("unused" if options.no_scale or options.method == "multiscale" else
                       "self_detected_and_fitted" if target_catalog is None or isinstance(target_catalog, LNBoundPSFCatalog) else "caller_supplied_fitted_catalog"),
        "separable_convolution_threshold": options.separable_threshold,
    })
    if return_maps:
        audit["maps"] = {
            "reference_background": reference_state.background,
            "reference_protection": reference_state.protection_map,
            "reference_rejection": reference_state.rejection_map,
            "target_background": background["background"],
            "target_rejection": background["rejection_map"],
            "psf_pairing": relative,
        }
        if options.method == "multiscale" and not options.no_scale:
            audit["maps"].update({"reference_structure": reference_state.structure_map,
                                  "target_structure": background["structure_map"]})
    return LNModelEstimate(estimate.model, audit, True)
