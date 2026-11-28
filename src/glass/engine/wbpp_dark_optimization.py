"""Independent CUDA ImageCalibration dark-factor estimation.

The input dark is already pedestal/bias/overscan corrected. The target is before
bias/dark subtraction, as in native ImageCalibration. No PixInsight runtime or
CPU scientific fallback is used. Array layouts are HW or planar CHW.

Image statistics, objective row sums and every search decision run on CUDA.
The row-parallel search combines each objective pass's row sums in row order
either on one CUDA thread or, when the calling thread uses the default IEEE
environment, on the native host with the same double operations; the audit's
``row_combination`` names the place, with its host buffer, readback and
launch-argument bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


class UnsupportedDarkOptimization(ValueError):
    code = "unsupported_dark_optimization"


@dataclass(frozen=True)
class DarkOptimizationResult:
    factors: NDArray[np.float32]
    audit: dict[str, Any]


def _image(value: ArrayLike, name: str) -> NDArray[np.float32]:
    data = np.asarray(value)
    if data.ndim not in (2, 3) or not data.size or data.dtype.kind not in "fiu":
        raise UnsupportedDarkOptimization(f"{name} must be a nonempty HW or CHW real array")
    if data.ndim == 3 and not 1 <= data.shape[0] <= 3:
        raise UnsupportedDarkOptimization(f"{name} supports one to three planar channels")
    with np.errstate(over="ignore", invalid="ignore"):
        data = np.ascontiguousarray(data, dtype=np.float32)
    if not np.isfinite(data).all():
        raise UnsupportedDarkOptimization(f"{name} must remain finite in float32")
    return data


def _real(value: float, name: str, upper: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise UnsupportedDarkOptimization(f"{name} must be a finite number in [0,{upper}]")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        raise UnsupportedDarkOptimization(f"invalid {name}") from None
    if not math.isfinite(number) or not 0 <= number <= upper:
        raise UnsupportedDarkOptimization(f"{name} must be in [0,{upper}]")
    return float(np.float32(number))


def validate_parameters(parameters: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Pure validation of native dark-optimization fields, with native defaults.

    Accepts a mapping containing only darkOptimizationLow,
    darkOptimizationThreshold, and darkOptimizationWindow. No image, CUDA import,
    allocation or device probe is needed. Floating controls are rounded to the
    native float32 parameter representation. Unknown fields fail explicitly.
    """
    defaults = {"darkOptimizationLow": 3.0, "darkOptimizationThreshold": 0.0,
                "darkOptimizationWindow": 1024}
    if parameters is None:
        return defaults
    if not isinstance(parameters, Mapping):
        raise UnsupportedDarkOptimization("dark optimization parameters must be a mapping")
    unknown = set(parameters) - defaults.keys()
    if unknown:
        raise UnsupportedDarkOptimization(f"unknown dark optimization fields: {sorted(map(str, unknown))}")
    values = dict(defaults, **parameters)
    values["darkOptimizationLow"] = _real(values["darkOptimizationLow"], "darkOptimizationLow", 10)
    values["darkOptimizationThreshold"] = _real(values["darkOptimizationThreshold"], "darkOptimizationThreshold", 1)
    window = values["darkOptimizationWindow"]
    if isinstance(window, (bool, np.bool_)) or not isinstance(window, (int, np.integer)) or not 0 <= window <= 65535:
        raise UnsupportedDarkOptimization("darkOptimizationWindow must be an integer in [0,65535]")
    values["darkOptimizationWindow"] = int(window)
    return values


def optimize_dark(
    target: ArrayLike,
    prepared_dark: ArrayLike,
    *,
    low: float = 3.0,
    threshold: float = 0.0,
    window: int = 1024,
    cfa_bin: int = 1,
    parallel_rows: bool | None = None,
) -> DarkOptimizationResult:
    """Estimate native-style nonnegative per-channel dark factors on CUDA.

    ``low``, ``threshold``, and ``window`` correspond to darkOptimizationLow,
    deprecated darkOptimizationThreshold, and darkOptimizationWindow. A positive
    threshold sets an absolute normalized threshold for the first dark channel;
    native's derived low value is reused for subsequent channels. Window zero
    uses the entire image. CFA bin 2 is Bayer, 3 X-Trans, and 1 disables binning.
    The returned factors apply to the full-resolution, unthresholded dark.
    """
    if parallel_rows is not None and not isinstance(parallel_rows, (bool, np.bool_)):
        raise UnsupportedDarkOptimization("parallel_rows must be boolean or None")
    image, dark = _image(target, "target"), _image(prepared_dark, "prepared_dark")
    channels = image.shape[0] if image.ndim == 3 else 1
    dark_channels = dark.shape[0] if dark.ndim == 3 else 1
    if image.shape[-2:] != dark.shape[-2:] or dark_channels > channels:
        raise UnsupportedDarkOptimization("target and dark geometries/channels are incompatible")
    controls = validate_parameters({"darkOptimizationLow": low,
                                    "darkOptimizationThreshold": threshold,
                                    "darkOptimizationWindow": window})
    low, threshold, window = (controls[name] for name in
                             ("darkOptimizationLow", "darkOptimizationThreshold", "darkOptimizationWindow"))
    if isinstance(cfa_bin, (bool, np.bool_)) or not isinstance(cfa_bin, (int, np.integer)) or cfa_bin not in (1, 2, 3):
        raise UnsupportedDarkOptimization("cfa_bin must be 1, 2, or 3")
    if cfa_bin > 1 and (channels != 1 or dark_channels != 1):
        raise UnsupportedDarkOptimization("CFA binning requires monochrome input")
    if min(image.shape[-2:]) // cfa_bin < 2 or max(image.shape[-2:]) > 65535:
        raise UnsupportedDarkOptimization("unsupported optimization image dimensions")
    from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend
    native = _backend()
    if not getattr(native, "cuda_dark_optimization", False):
        raise CUDAUnavailableError("installed CUDA module lacks dark optimization")
    if parallel_rows is None:
        parallel_rows = bool(getattr(native, "cuda_dark_optimization_parallel", False))
    if parallel_rows and not getattr(native, "cuda_dark_optimization_parallel", False):
        raise CUDAUnavailableError("installed CUDA module lacks row-parallel dark optimization")
    operation = native.dark_optimization_parallel if parallel_rows else native.dark_optimization
    output = operation(image, dark, low, threshold, int(window), int(cfa_bin))
    factors = np.asarray(output.pop("factors"), dtype=np.float32)
    # A positive deprecated threshold combined with a zero-MAD first channel
    # can propagate NaN to later channel thresholds in the native process.
    # The CUDA comparison preserves its "not below threshold" behavior; expose
    # the undefined threshold as JSON-safe null with an explicit diagnostic.
    degenerate = [c for c, value in enumerate(output["thresholds"]) if math.isnan(value)]
    if degenerate:
        output["thresholds"] = [None if math.isnan(value) else value
                                for value in output["thresholds"]]
    audit = dict(output, backend="cuda", input_units="normalized", low=low,
                 threshold=threshold, window=int(window), cfa_bin=int(cfa_bin),
                 degenerate_threshold_channels=degenerate,
                 objective="stddev_fma32_target_minus_factor_thresholded_dark",
                 search_interval_tolerance=0.0005, native_reference="PI-1.9.5-build1706",
                 native_runtime_required=False, wbpp_equivalence="not_certified")
    audit["objective_parallelism"] = "independent_rows" if parallel_rows else "serial_rows"
    return DarkOptimizationResult(factors, audit)


def optimize_dark_device(target, prepared_dark, *, low=3.0, threshold=0.0,
                         window=1024, cfa_bin=1, workspace=None) -> DarkOptimizationResult:
    """DeviceTensor overload; only factors and audit scalars return to Python."""
    controls = validate_parameters({"darkOptimizationLow": low,
                                    "darkOptimizationThreshold": threshold,
                                    "darkOptimizationWindow": window})
    if isinstance(cfa_bin, (bool, np.bool_)) or not isinstance(cfa_bin, (int, np.integer)) or cfa_bin not in (1, 2, 3):
        raise UnsupportedDarkOptimization("CFA bin must be 1, 2, or 3")
    for name, value in (("target", target), ("prepared_dark", prepared_dark)):
        if not hasattr(value, "device_id") or np.dtype(value.dtype) != np.dtype(np.float32):
            raise UnsupportedDarkOptimization(f"{name} requires a Float32 DeviceTensor")
        if len(value.shape) not in (2, 3):
            raise UnsupportedDarkOptimization(f"{name} requires device HW or planar CHW")
    if target.shape[-2:] != prepared_dark.shape[-2:] or target.device_id != prepared_dark.device_id:
        raise UnsupportedDarkOptimization("target and prepared dark device/geometry differ")
    from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend
    native = _backend()
    if not getattr(native, "cuda_dark_optimization_device", False):
        raise CUDAUnavailableError("CUDA module lacks DeviceTensor dark optimization")
    output = dict(native.dark_optimization_device(target, prepared_dark,
        controls["darkOptimizationLow"], controls["darkOptimizationThreshold"],
        controls["darkOptimizationWindow"], int(cfa_bin), workspace))
    factors = np.asarray(output.pop("factors"), dtype=np.float32)
    degenerate = [c for c, value in enumerate(output["thresholds"]) if math.isnan(value)]
    if degenerate:
        output["thresholds"] = [None if math.isnan(value) else value for value in output["thresholds"]]
    return DarkOptimizationResult(factors, dict(output, backend="cuda", input_units="normalized",
        low=controls["darkOptimizationLow"], threshold=controls["darkOptimizationThreshold"],
        window=controls["darkOptimizationWindow"], cfa_bin=int(cfa_bin),
        degenerate_threshold_channels=degenerate, device_input=True,
        objective="stddev_fma32_target_minus_factor_thresholded_dark", search_interval_tolerance=.0005,
        native_reference="PI-1.9.5-build1706", native_runtime_required=False, wbpp_equivalence="not_certified"))
