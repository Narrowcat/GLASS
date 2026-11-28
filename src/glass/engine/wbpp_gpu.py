"""Explicit CUDA primitives for verified WBPP stage interoperability.

These host-array APIs run their numerical kernels in a separate optional CUDA
module. They never substitute a CPU implementation when CUDA is unavailable.
XNML coefficient estimation and native ImageIntegration policy remain separate
from coefficient application and statistical candidate rejection.
"""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from glass.engine.wbpp_integration import imageintegration_esd_critical_values
from glass.engine.wbpp_local_normalization import WBPPNormalizationData, XNMLError


class CUDAUnavailableError(RuntimeError):
    """The requested CUDA computation cannot execute on this installation."""

    code = "cuda_unavailable"


def _load_native():
    try:
        return importlib.import_module("_glass_wbpp_native")
    except (ImportError, OSError) as exc:
        raise CUDAUnavailableError(
            "WBPP CUDA primitives are not installed; build with GLASS_BUILD_WBPP_CUDA=ON"
        ) from exc


def _backend():
    native = _load_native()
    if not native.cuda_available():
        raise CUDAUnavailableError("WBPP CUDA primitives require an available NVIDIA CUDA device")
    return native


def available_cuda() -> bool:
    """Query availability without launching a numerical kernel or allocating buffers."""
    try:
        return bool(_load_native().cuda_available())
    except (CUDAUnavailableError, RuntimeError):
        return False


def backend_status() -> dict[str, Any]:
    """Return actual optional-module and device identity, with bounded error details."""
    try:
        native = _backend()
        return {
            "available": True,
            "implementation": native.implementation,
            "arithmetic": native.arithmetic,
            "module_path": native.__file__,
            "device": dict(native.device_info()),
            "cpu_fallback": False,
            "independent_components": {
                name: hasattr(native, entry) for name, entry in {
                    "masters": "masters_build", "calibration": "calibrate",
                    "cosmetic_calibration": "calibrate_cosmetic", "star_detection": "detect_stars",
                    "psf_fitting": "fit_psf_catalog", "registration": "registration_catalogs",
                    "resampling": "warp_homography", "ln_model_coefficients": "ln_build_model",
                    "ln_reference_background": "ln_reference_background",
                    "ln_target_background": "ln_target_background",
                    "ln_psf_scale": "ln_relative_scale", "ln_rejection": "ln_robust_chauvenet",
                    "measurement_statistics": "measurement_statistics",
                    "final_integration": "final_integration_tile",
                    "overscan": "overscan", "dark_optimization": "dark_optimization",
                    "cosmetic_template": "cosmetic_template",
                    "linear_pattern_subtraction": "linear_pattern_apply",
                    "distortion_resampling": "interpolate_coordinate_grid",
                    "ln_multiscale_analysis": "ln_multiscale_scale",
                    "expanded_integration": "final_integration_expanded_tile",
                    "drizzle_integration": "drizzle_accumulate",
                    "fast_integration": "fast_integration_reject_samples",
                    "fast_registration": "fast_registration",
                }.items()
            },
            "ln": "xnml-bicubic-bspline-application",
            "imageintegration_ln_arithmetic": bool(
                getattr(native, "imageintegration_ln_arithmetic", False)
            ),
            "gesd": "imageintegration-individual-significant-candidates",
            "gesd_critical_value_dtype": "float32 for imageintegration, float64 for pcl_tail",
            "gesd_critical_value_solver": "native_probability_bisection_0_50_tolerance_1e-9",
            "integration": "injected-weighted-average",
            "local_rejection_row_shift": bool(getattr(native, "local_rejection_row_shift", False)),
            "cuda_calibration": bool(getattr(native, "cuda_calibration", False)),
            "calibration_statistics_backend": (
                "cuda_thrust_sort_reduce" if getattr(native, "cuda_calibration", False) else None
            ),
            "calibration_arithmetic": (
                "float32_explicit_reciprocal_fma_no_implicit_contraction"
                if getattr(native, "cuda_calibration", False) else None
            ),
        }
    except (CUDAUnavailableError, RuntimeError) as exc:
        return {"available": False, "cpu_fallback": False, "error": str(exc)}


def apply_ln(
    image: ArrayLike,
    model: WBPPNormalizationData,
    *,
    origin: tuple[int, int] = (0, 0),
    channel: int = 0,
    channel_axis: int | None = None,
    dtype: np.typing.DTypeLike = np.float64,
    arithmetic: str = "pcl_xy",
) -> NDArray:
    """Apply existing XNML coefficients on CUDA; preserve their sample units.

    ``origin`` is the tile's (x,y) offset in the full reference image. Multichannel
    arrays require an explicit ``channel_axis``. This applies local bias/A/B and
    optional global normalization, without clipping or multiplying relative-scale
    metadata again. Inputs may contain NaN/Inf, which propagate as in NumPy.

    Native ImageIntegration stores normalized samples as Float32 before ESD and
    weighted summation: its callers must request ``dtype=np.float32`` here.
    Float64 remains the default for the mathematical XNML application operation.
    ``arithmetic='imageintegration'`` selects the native row evaluator's verified
    explicit FMA/reduction order; ``pcl_xy`` preserves generic XY evaluation.
    """
    if not isinstance(model, WBPPNormalizationData):
        raise TypeError("model must be WBPPNormalizationData from read_xnml/parse_xnml")
    if arithmetic not in {"pcl_xy", "imageintegration"}:
        raise XNMLError("LN arithmetic must be pcl_xy or imageintegration")
    model._require_valid(channel)
    if len(origin) != 2 or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in origin
    ):
        raise XNMLError("origin requires integer (x,y) pixel coordinates")
    output_dtype = np.dtype(dtype)
    if output_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise XNMLError("normalization output dtype must be float32 or float64")
    source = np.asarray(image)
    if np.iscomplexobj(source):
        raise XNMLError("normalization input must have real samples")
    if channel_axis is None:
        if source.ndim != 2:
            raise XNMLError("2-D image required unless channel_axis is specified")
        planes = source[None, ...]
        channels = [channel]
    else:
        if source.ndim != 3 or channel != 0:
            raise XNMLError("multichannel input requires 3-D data and channel=0")
        if (
            isinstance(channel_axis, (bool, np.bool_))
            or not isinstance(channel_axis, (int, np.integer))
            or not -3 <= channel_axis < 3
        ):
            raise XNMLError("channel_axis must identify a dimension of the 3-D input")
        planes = np.moveaxis(source, channel_axis, 0)
        if planes.shape[0] != model.channels:
            raise XNMLError("input channel count does not match XNML")
        channels = list(range(model.channels))
    height, width = planes.shape[-2:]
    x0, y0 = origin
    if (
        width < 1 or height < 1 or x0 < 0 or y0 < 0
        or x0 + width > model.reference_width or y0 + height > model.reference_height
    ):
        raise XNMLError("input rectangle must fit inside the reference geometry")
    native = _backend()
    if arithmetic == "imageintegration" and not getattr(native, "imageintegration_ln_arithmetic", False):
        raise CUDAUnavailableError("WBPP CUDA module must be rebuilt for ImageIntegration LN arithmetic")
    result = np.empty(planes.shape, dtype=output_dtype)
    assert model.scaling is not None and model.zero_offset is not None and model.bias is not None
    for plane, coefficient_channel in enumerate(channels):
        global_parameters = (1.0, 0.0, 0.0)
        if model.global_scale is not None:
            assert model.global_target_location is not None
            assert model.global_reference_location is not None
            global_parameters = (
                model.global_scale[coefficient_channel],
                model.global_target_location[coefficient_channel],
                model.global_reference_location[coefficient_channel],
            )
        arguments = (
            np.ascontiguousarray(planes[plane], dtype=np.float64),
            np.ascontiguousarray(model.scaling[coefficient_channel], dtype=np.float64),
            np.ascontiguousarray(model.zero_offset[coefficient_channel], dtype=np.float64),
            model.reference_width, model.reference_height, x0, y0,
            model.bias[coefficient_channel], *global_parameters,
        )
        if arithmetic == "imageintegration":
            result[plane] = native.apply_ln(*arguments, True)
        else:
            result[plane] = native.apply_ln(*arguments)
    return result[0] if channel_axis is None else np.moveaxis(result, 0, channel_axis)


def _esd_flags(
    samples: ArrayLike,
    *,
    valid: ArrayLike | None = None,
    outliers_fraction: float = 0.3,
    alpha: float = 0.05,
    rule: str = "imageintegration",
    local_normalization_rows: bool = False,
) -> NDArray[np.uint8]:
    """Compute ESD rejection on CUDA for each pixel population.

    The first axis contains frames. ``valid`` explicitly excludes range-invalid
    or nonfinite samples before statistical rejection; excluded samples have
    False in the returned mask. Without ``valid``, every sample must be finite.
    ``imageintegration`` rejects each individually significant candidate, as
    verified against installed ImageIntegration. ``pcl_tail`` is the distinct
    sorted-tail rule from the PCL helper. Critical values are computed on CPU;
    the native integration rule stores these thresholds at Float32 precision.
    sample sorting, statistics, candidate selection and masks execute on GPU.
    """
    if rule not in {"pcl_tail", "imageintegration"}:
        raise ValueError("CUDA ESD rule must be imageintegration or pcl_tail")
    if np.iscomplexobj(samples):
        raise ValueError("ESD samples must be real")
    data = np.ascontiguousarray(samples, dtype=np.float64)
    if data.ndim < 1 or any(size < 1 for size in data.shape):
        raise ValueError("ESD samples require nonempty frame and pixel dimensions")
    if not isinstance(local_normalization_rows, bool):
        raise ValueError("local_normalization_rows must be boolean")
    if local_normalization_rows and data.ndim != 3:
        raise ValueError("local rejection normalization requires full-width frames x rows x columns")
    if valid is None:
        mask = np.ones(data.shape, dtype=bool)
    else:
        mask = np.asarray(valid)
        if mask.shape != data.shape or mask.dtype != np.dtype(bool):
            raise ValueError("ESD valid must be a boolean array matching samples")
    if not np.all(np.isfinite(data[mask])):
        raise ValueError("ESD valid samples must be finite")
    frames = data.shape[0]
    largest = imageintegration_esd_critical_values(
        frames, outliers_fraction=outliers_fraction, alpha=alpha,
    )
    stride = max(1, len(largest))
    thresholds = np.zeros((frames + 1, stride), dtype=np.float64)
    iterations = np.zeros(frames + 1, dtype=np.int32)
    matrix = data.reshape(frames, -1)
    validity = np.ascontiguousarray(mask.reshape(frames, -1), dtype=np.uint8)
    for count in np.unique(validity.sum(axis=0)):
        count = int(count)
        values = imageintegration_esd_critical_values(
            count, outliers_fraction=outliers_fraction, alpha=alpha,
        )
        if rule == "imageintegration":
            # ImageIntegration caches lambda as Float32. Native three-frame
            # boundary probes distinguish this from the PCL helper's double.
            values = values.astype(np.float32).astype(np.float64)
        iterations[count] = len(values)
        thresholds[count, :len(values)] = values
    native = _backend()
    if local_normalization_rows and not getattr(native, "local_rejection_row_shift", False):
        raise CUDAUnavailableError("WBPP CUDA module must be rebuilt for local rejection row shifts")
    result = native.generalized_esd_mask(
        matrix, validity, thresholds, iterations, rule == "imageintegration",
        data.shape[-1] if local_normalization_rows else 0,
    )
    return np.asarray(result, dtype=np.uint8).reshape(data.shape)


def generalized_esd_mask(
    samples: ArrayLike,
    *,
    valid: ArrayLike | None = None,
    outliers_fraction: float = 0.3,
    alpha: float = 0.05,
    rule: str = "imageintegration",
    local_normalization_rows: bool = False,
) -> NDArray[np.bool_]:
    """Return per-sample statistical rejection on CUDA, without range clipping.

    Frame axis is first. Explicit ``valid`` excludes samples before statistics.
    Native ImageIntegration uses independent significant candidates and Float32
    critical values; ``pcl_tail`` selects the distinct sorted-tail helper rule.
    """
    return _esd_flags(
        samples, valid=valid, outliers_fraction=outliers_fraction, alpha=alpha, rule=rule,
        local_normalization_rows=local_normalization_rows,
    ) != 0


def generalized_esd_masks(
    samples: ArrayLike,
    *,
    valid: ArrayLike | None = None,
    outliers_fraction: float = 0.3,
    alpha: float = 0.05,
    rule: str = "imageintegration",
    local_normalization_rows: bool = False,
) -> dict[str, NDArray[np.bool_]]:
    """Return rejected/low/high masks from one GPU ESD execution.

    Direction is classified by the initial eligible population's median inside
    the kernel. CPU code only decodes the returned flags; it does not recompute
    sample statistics or estimate rejection directions.
    """
    native = _backend()
    if getattr(native, "esd_mask_encoding", None) != "low=1,high=2":
        raise CUDAUnavailableError("WBPP CUDA module must be rebuilt for directional ESD masks")
    flags = _esd_flags(
        samples, valid=valid, outliers_fraction=outliers_fraction, alpha=alpha, rule=rule,
        local_normalization_rows=local_normalization_rows,
    )
    return {"rejected": flags != 0, "low": (flags & 1) != 0, "high": (flags & 2) != 0}


def weighted_average(
    samples: ArrayLike, weights: ArrayLike, accepted: ArrayLike,
) -> dict[str, NDArray]:
    """Reduce accepted samples with injected frame weights on the GPU.

    Return float64 ``image``/``weight_sum`` and uint32 ``coverage`` arrays in
    the input's trailing pixel shape. Zero-weight frames do not contribute to
    coverage. Empty populations produce NaN and zero weight/count. No weight
    estimator, hidden clipping, or rejection-recovery policy is applied.
    Supply Float32-normalized samples and Float64 weights for ImageIntegration
    interoperability; this primitive deliberately preserves caller precision.
    """
    if np.iscomplexobj(samples) or np.iscomplexobj(weights):
        raise ValueError("weighted average requires real samples and weights")
    data = np.ascontiguousarray(samples, dtype=np.float64)
    frame_weights = np.ascontiguousarray(weights, dtype=np.float64)
    mask = np.asarray(accepted)
    if data.ndim < 1 or any(size < 1 for size in data.shape):
        raise ValueError("weighted average requires nonempty frame and pixel dimensions")
    if frame_weights.shape != (data.shape[0],):
        raise ValueError("weighted average requires one weight per frame")
    if not np.isfinite(frame_weights).all() or np.any(frame_weights < 0):
        raise ValueError("weights must be finite and nonnegative")
    with np.errstate(over="ignore"):
        if not np.isfinite(np.sum(frame_weights, dtype=np.float64)):
            raise ValueError("sum of weights must be finite in float64")
    if mask.shape != data.shape or mask.dtype != np.dtype(bool):
        raise ValueError("accepted must be a boolean array matching samples")
    matrix = data.reshape(data.shape[0], -1)
    validity = np.ascontiguousarray(mask.reshape(matrix.shape), dtype=np.uint8)
    native = _backend()
    result = native.weighted_average(matrix, frame_weights, validity)
    if np.any((result["coverage"] > 0) & ~np.isfinite(result["image"])):
        raise ValueError("weighted average exceeded float64 arithmetic range")
    return {key: np.asarray(value).reshape(data.shape[1:]) for key, value in result.items()}


def calibrate_light(
    raw: ArrayLike,
    *,
    master_bias: ArrayLike | None = None,
    master_dark: ArrayLike | None = None,
    master_flat: ArrayLike | None = None,
    calibrate_dark: bool = False,
    optimize_darks: bool = False,
    input_pedestal_dn: float = 0,
    bias_pedestal_dn: float = 0,
    dark_pedestal_dn: float = 0,
    flat_pedestal_dn: float = 0,
    flat_scale_clipping_factor: float = 0.05,
    output_pedestal_mode: str = "literal",
    output_pedestal_dn: float = 0,
    auto_pedestal_limit: float = 0.0001,
    overscan: bool = False,
    cfa: bool = False,
):
    """Calibrate normalized Float32 mono samples entirely on CUDA.

    All pixel validation, flat statistics, automatic pedestal statistics and
    image arithmetic execute on the device. Python validates the schema and
    transfers host arrays; it does not estimate or inject image statistics.
    Masters must match the target geometry. A supplied flat is already
    calibrated. ``calibrate_dark`` explicitly subtracts the supplied bias from
    the dark before calibrating the target; no exposure ratio is inferred.
    """
    from glass.engine.wbpp_calibration import CalibrationResult, UnsupportedCalibration

    for name, option in (("calibrate_dark", calibrate_dark), ("optimize_darks", optimize_darks),
                         ("overscan", overscan), ("cfa", cfa)):
        if type(option) is not bool:
            raise ValueError(f"{name} must be boolean")
    if optimize_darks:
        raise UnsupportedCalibration("CUDA native dark optimization is not implemented")
    if overscan or cfa:
        raise UnsupportedCalibration("CUDA overscan and CFA calibration are not implemented")
    if output_pedestal_mode not in {"literal", "auto"}:
        raise UnsupportedCalibration("output pedestal mode must be literal or auto")

    def scalar(value, name):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"{name} must be a finite number")
        try:
            number = float(value)
        except (OverflowError, TypeError, ValueError):
            raise ValueError(f"{name} must be a finite number") from None
        if not math.isfinite(number):
            raise ValueError(f"{name} must be a finite number")
        return number

    pedestals = [scalar(value, name) for name, value in (
        ("input_pedestal_dn", input_pedestal_dn), ("bias_pedestal_dn", bias_pedestal_dn),
        ("dark_pedestal_dn", dark_pedestal_dn), ("flat_pedestal_dn", flat_pedestal_dn),
    )]
    fraction = scalar(flat_scale_clipping_factor, "flat_scale_clipping_factor")
    limit = scalar(auto_pedestal_limit, "auto_pedestal_limit")
    literal = scalar(output_pedestal_dn, "output_pedestal_dn")
    if not 0 <= fraction <= 0.25 or not 0 < limit <= 0.01:
        raise ValueError("flat clipping fraction or auto pedestal limit outside supported range")
    if not 0 <= literal <= 65535 or literal != int(literal):
        raise ValueError("literal output pedestal must be an integer in [0,65535] DN")

    def image(value, name):
        array = np.asarray(value)
        if array.ndim != 2 or not array.size or array.dtype.kind not in "fiu":
            raise ValueError(f"{name} must be a nonempty two-dimensional real monochrome array")
        # Host conversion defines the interface's sample representation. Finiteness
        # and all pixel-dependent decisions are checked by the device kernels.
        return np.ascontiguousarray(array, dtype=np.float32)

    target = image(raw, "raw")
    masters = []
    for name, value in (("master_bias", master_bias), ("master_dark", master_dark),
                        ("master_flat", master_flat)):
        array = None if value is None else image(value, name)
        if array is not None and array.shape != target.shape:
            raise ValueError(f"{name} shape does not match target")
        masters.append(array)
    native = _backend()
    if not getattr(native, "cuda_calibration", False):
        raise CUDAUnavailableError("WBPP CUDA module must be rebuilt for independent calibration")
    result = dict(native.calibrate(
        target, *masters, calibrate_dark, *pedestals, fraction,
        output_pedestal_mode == "auto", int(literal), limit,
    ))
    pixels = result.pop("pixels")
    result.update(
        actual_backend="cuda", cpu_fallback=False, intensity_units="normalized_0_1",
        input_pedestal_dn=pedestals[0], bias_enabled=master_bias is not None,
        dark_enabled=master_dark is not None, flat_enabled=master_flat is not None,
        calibrate_dark=calibrate_dark, dark_scale_factor=1.0 if master_dark is not None else None,
        flat_scale_clipping_factor=fraction if master_flat is not None else None,
        flat_divisor_minimum=float(np.float32(1e-15)) if master_flat is not None else None,
        output_pedestal_model="cuda_tail_order_statistic" if output_pedestal_mode == "auto" else "literal_dn16",
        auto_pedestal_limit=limit if output_pedestal_mode == "auto" else None,
        truncation_stage="after_output_pedestal", native_1_9_5_numerical_parity="not_certified",
        pixel_statistics_backend="cuda_thrust_sort_reduce",
        flat_reciprocal_profile="x86_midpoint_integer_seed_fma_and_scalar_tail" if master_flat is not None else None,
        operation_order=["input_pedestal", "bias_dark_subtraction", "flat_division",
                         "output_pedestal", "truncate_0_1"],
        execution_stages=[
            {"stage": "pixel_validation_and_pedestal_removal", "backend": "cuda"},
            {"stage": "flat_robust_scale", "backend": "cuda", "executed": master_flat is not None},
            {"stage": "bias_dark_flat_calibration", "backend": "cuda"},
            {"stage": "auto_pedestal_tail", "backend": "cuda", "executed": output_pedestal_mode == "auto"},
            {"stage": "output_pedestal_clamp_and_counts", "backend": "cuda"},
        ],
    )
    result["keywords"] = {"PEDESTAL": result["output_pedestal_dn"]} if result["output_pedestal_dn"] else {}
    return CalibrationResult(pixels=pixels, audit=result)


def calibrate_flat(
    raw: ArrayLike, *, master_bias: ArrayLike | None = None,
    master_dark: ArrayLike | None = None, calibrate_dark: bool = False,
    optimize_darks: bool = False, input_pedestal_dn: float = 0,
    bias_pedestal_dn: float = 0, dark_pedestal_dn: float = 0,
    output_pedestal_dn: float = 0, overscan: bool = False, cfa: bool = False,
):
    """CUDA calibration of one raw flat, before master-flat integration."""
    return calibrate_light(
        raw, master_bias=master_bias, master_dark=master_dark,
        calibrate_dark=calibrate_dark, optimize_darks=optimize_darks,
        input_pedestal_dn=input_pedestal_dn, bias_pedestal_dn=bias_pedestal_dn,
        dark_pedestal_dn=dark_pedestal_dn, output_pedestal_dn=output_pedestal_dn,
        overscan=overscan, cfa=cfa,
    )
