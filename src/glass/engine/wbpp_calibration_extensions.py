"""Independent CUDA extensions for native ImageCalibration branch semantics."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import threading
from types import MappingProxyType
from typing import Any

import numpy as np

from glass.engine.wbpp_calibration import CalibrationResult, UnsupportedCalibration


_OVERSCAN_FIELDS = {"overscanEnabled", "overscanImageX0", "overscanImageY0",
                    "overscanImageX1", "overscanImageY1", "overscanRegions"}


def _readonly_array(value):
    """Own immutable bytes, not a writable view of a caller's master or mask."""
    array = np.ascontiguousarray(value)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, np.ndarray):
        return _readonly_array(value)
    return value.item() if isinstance(value, np.generic) else value


def _thaw(value):
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


@dataclass(frozen=True, slots=True, eq=False)
class PreparedCalibrationContext:
    """Job-owned immutable master state; never a global or persistent cache.

    Construct with :func:`prepare_calibration_context`. Reuse only for targets
    in the same job/group with the same shape and calibration configuration.
    Master pixels and defect maps own readonly bytes; neither caller mutation
    nor an attempt to enable an ndarray's write flag can change them. Target
    optimization, correction, pedestal and measurement results are not stored.
    """

    input_shape: tuple[int, ...]
    output_shape: tuple[int, int, int]
    _options: Mapping[str, Any]
    _bias: Any
    _dark: Any
    _flat: Any
    _maps: tuple
    _preparation: Mapping[str, Any]
    _optimization: Mapping[str, Any]
    _scales: tuple

    @property
    def audit(self) -> dict[str, Any]:
        """A detached JSON-safe record of target-independent preparation."""
        return {
            "operation": "prepare_image_calibration_masters",
            "scope": "job_group", "persistent_cache": False,
            "actual_backend": "cuda", "cpu_fallback": False,
            "input_shape": list(self.input_shape), "output_shape": list(self.output_shape),
            "master_preparation": _thaw(self._preparation),
            "flat_scaling_factors": list(self._scales),
            "dark_optimization": _thaw(self._optimization),
            "cosmetic_maps": [_thaw(item.audit) for item in self._maps],
        }

    def __reduce_ex__(self, protocol):
        raise TypeError("PreparedCalibrationContext is job-local and cannot be serialized")


@dataclass(eq=False)
class PreparedDeviceCalibrationContext:
    """Job-owned published masters/defect state plus accounted private scratch."""
    input_shape: tuple
    output_shape: tuple
    _options: Mapping
    _bias: Any
    _dark: Any
    _flat: Any
    _optimization_dark: Any
    _maps: tuple
    _preparation: Mapping
    _optimization: Mapping
    _scales: tuple
    _workspace: Any
    _closed: bool = False
    _lock: Any = field(default_factory=threading.RLock, repr=False)

    @property
    def audit(self):
        with self._lock:
            tensors = {id(x): x for x in (self._bias, self._dark, self._flat, self._optimization_dark) if x is not None}
            return {"operation": "prepare_image_calibration_masters", "scope": "job_group",
                "persistent_cache": False, "actual_backend": "cuda", "cpu_fallback": False,
                "device_context": True, "closed": self._closed,
                "input_shape": list(self.input_shape), "output_shape": list(self.output_shape),
                "master_preparation": _thaw(self._preparation), "flat_scaling_factors": list(self._scales),
                "dark_optimization": _thaw(self._optimization), "cosmetic_maps": [m.info() for m in self._maps],
                "persistent_master_bytes": sum(x.nbytes for x in tensors.values()),
                "workspace": dict(self._workspace.info()), "whole_image_h2d_bytes": 0, "whole_image_d2h_bytes": 0}

    def close(self):
        with self._lock:
            if self._closed:
                return
            for context in self._maps:
                context.close()
            self._workspace.close()
            self._bias = self._dark = self._flat = self._optimization_dark = None
            self._closed = True

    def __reduce_ex__(self, protocol):
        raise TypeError("device calibration contexts cannot be serialized")


def _device_channels(image):
    return 1 if len(image.shape) == 2 else image.shape[0]


def _device_image(image, name="image"):
    if (not hasattr(image, "device_id") or not hasattr(image, "info")
            or np.dtype(image.dtype) != np.dtype(np.float32) or len(image.shape) not in (2, 3)):
        raise UnsupportedCalibration(f"{name} requires a Float32 HW or planar CHW DeviceTensor")
    return image


def overscan_device(image, parameters, *, input_pedestal_dn=0, workspace=None):
    """Explicit device read/overscan boundary; no host pixel representation."""
    image = _device_image(image)
    config = validate_overscan_config(parameters, image.shape[-2:])
    pedestal = _finite(input_pedestal_dn, "input_pedestal_dn")
    if config["overscanEnabled"]:
        crop = [config[k] for k in ("overscanImageX0", "overscanImageY0", "overscanImageX1", "overscanImageY1")]
        regions = [r[1:] for r in config["overscanRegions"] if r[0]]
    else:
        crop, regions = [0, 0, image.shape[-1], image.shape[-2]], []
    native = _native()
    if not getattr(native, "cuda_calibration_device", False):
        from glass.engine.wbpp_gpu import CUDAUnavailableError
        raise CUDAUnavailableError("CUDA module lacks DeviceTensor calibration")
    result = native.overscan_device(image, np.asarray(regions, np.int32).reshape(-1, 8),
                                    np.asarray(crop, np.int32), pedestal, workspace)
    return CalibrationResult(result["pixels"], {
        "operation": "overscan", "actual_backend": "cuda", "cpu_fallback": False,
        "input_pedestal_dn": pedestal, "configuration": config, "crop_origin": crop[:2],
        "input_shape": list(image.shape), "output_shape": list(result["pixels"].shape),
        "group_levels": np.asarray(result["group_levels"]).tolist(),
        "source_range": [float(np.float32(.00002)), float(np.float32(.99998))],
        "source_range_inclusion": "strict", "truncated": False,
        "operation_order": ["input_pedestal", "source_median_groups_in_order", "crop"], "device_io": True})


def _planes(image, channel_axis=None):
    value = np.asarray(image)
    if value.dtype.kind not in "fiu" or not value.size:
        raise UnsupportedCalibration("images require nonempty real normalized samples")
    if value.ndim == 2:
        value = value[None]
    elif value.ndim == 3 and type(channel_axis) is int and -3 <= channel_axis < 3:
        value = np.moveaxis(value, channel_axis, 0)
    else:
        raise UnsupportedCalibration("multi-channel images require explicit channel_axis")
    if value.shape[0] not in (1, 3):
        raise UnsupportedCalibration("calibration supports one mono or three RGB nominal channels")
    with np.errstate(over="ignore", invalid="ignore"):
        return np.ascontiguousarray(value, dtype=np.float32)


def _finite(value, name, low=None, high=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise UnsupportedCalibration(f"{name} must be finite")
    try:
        value = float(value)
    except (ValueError, OverflowError):
        raise UnsupportedCalibration(f"{name} must be finite") from None
    if not math.isfinite(value) or low is not None and value < low or high is not None and value > high:
        raise UnsupportedCalibration(f"{name} is outside its finite supported range")
    return value


def validate_cfa_pattern(pattern):
    """Return a resolved native Bayer (2x2) or X-Trans (6x6) RGB tile.

    Automatic metadata detection belongs to the file adapter. This validator
    accepts an explicit row-major string, never infers CFA from image values.
    """
    if pattern is None or pattern == "":
        return None
    if not isinstance(pattern, str) or len(pattern) not in (4, 36) or set(pattern) != set("RGB"):
        raise UnsupportedCalibration("cfa_pattern must be a 4- or 36-character resolved RGB tile")
    if len(pattern) == 4 and pattern not in {"RGGB", "BGGR", "GBRG", "GRBG"}:
        raise UnsupportedCalibration("unsupported Bayer tile")
    return pattern


def _native():
    from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend
    native = _backend()
    if not hasattr(native, "calibration_prepared"):
        raise CUDAUnavailableError("WBPP CUDA module must be rebuilt for extended calibration")
    return native


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 <= value <= 2147483647:
        raise UnsupportedCalibration(f"{name} must be a nonnegative int32")
    return int(value)


def validate_overscan_config(config: Mapping[str, Any], input_shape=None) -> dict[str, Any]:
    """Pure validation of native IC controls, without importing a CUDA module.

    Rectangles use half-open pixel coordinates. ``input_shape`` is optional
    ``(height,width)``; include it to validate bounds before allocating buffers.
    """
    if not isinstance(config, Mapping):
        raise UnsupportedCalibration("overscan configuration must be an object")
    unknown = set(config)-_OVERSCAN_FIELDS
    if unknown:
        raise UnsupportedCalibration(f"unknown overscan controls: {sorted(unknown)}")
    enabled = config.get("overscanEnabled", False)
    if type(enabled) is not bool:
        raise UnsupportedCalibration("overscanEnabled must be boolean")
    if input_shape is not None:
        if len(input_shape) != 2:
            raise UnsupportedCalibration("input_shape must be (height,width)")
        height, width = (_integer(v, "input_shape") for v in input_shape)
        if not height or not width:
            raise UnsupportedCalibration("overscan input shape must be nonempty")
    else:
        height = width = None
    crop = [_integer(config.get(name, 0), name) for name in
            ("overscanImageX0", "overscanImageY0", "overscanImageX1", "overscanImageY1")]

    def rect(values, label):
        if values[0] >= values[2] or values[1] >= values[3]:
            raise UnsupportedCalibration(f"{label} must be a nonempty half-open rectangle")
        if width is not None and (values[2] > width or values[3] > height):
            raise UnsupportedCalibration(f"{label} exceeds the input image")

    if enabled:
        rect(crop, "overscan image rectangle")
    rows = config.get("overscanRegions", [])
    if not isinstance(rows, (list, tuple)) or len(rows) > 4:
        raise UnsupportedCalibration("overscanRegions requires at most four rows")
    result_rows = []
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != 9 or type(row[0]) is not bool:
            raise UnsupportedCalibration("overscan region requires enabled plus eight coordinates")
        values = [_integer(v, f"overscanRegions[{i}]") for v in row[1:]]
        if row[0]:
            rect(values[:4], f"overscan source {i}")
            rect(values[4:], f"overscan target {i}")
        result_rows.append([row[0], *values])
    return dict(zip(("overscanImageX0", "overscanImageY0", "overscanImageX1", "overscanImageY1"), crop),
                overscanEnabled=enabled, overscanRegions=result_rows)


def overscan(
    image, parameters: Mapping[str, Any], *, channel_axis: int | None = None,
    input_pedestal_dn: float = 0,
) -> CalibrationResult:
    """Remove input pedestal and grouped overscan, then crop, entirely on CUDA.

    Output remains untruncated for subsequent calibration. Source rectangles
    sharing a target contribute equally through their own medians. Groups are
    processed in first-occurrence order; later source rectangles observe prior
    subtractions. This is intentionally not a per-row overscan fit.
    """
    array = np.asarray(image)
    if array.dtype.kind not in "fiu" or not array.size:
        raise UnsupportedCalibration("overscan input must contain real normalized samples")
    if channel_axis is None:
        if array.ndim != 2:
            raise UnsupportedCalibration("a multi-channel image requires explicit channel_axis")
        planes = array[None]
    else:
        if (array.ndim != 3 or isinstance(channel_axis, bool) or not isinstance(channel_axis, int)
                or not -3 <= channel_axis < 3):
            raise UnsupportedCalibration("channel_axis must address a 3-D image")
        planes = np.moveaxis(array, channel_axis, 0)
    if not 1 <= planes.shape[0] <= 16:
        raise UnsupportedCalibration("overscan supports one to sixteen channels")
    config = validate_overscan_config(parameters, planes.shape[-2:])
    if (isinstance(input_pedestal_dn, (bool, np.bool_))
            or not isinstance(input_pedestal_dn, (int, float, np.number))):
        raise UnsupportedCalibration("input pedestal must be finite")
    try:
        pedestal = float(input_pedestal_dn)
    except (ValueError, OverflowError):
        raise UnsupportedCalibration("input pedestal must be finite") from None
    if not math.isfinite(pedestal):
        raise UnsupportedCalibration("input pedestal must be finite")
    if config["overscanEnabled"]:
        crop = [config[name] for name in
                ("overscanImageX0", "overscanImageY0", "overscanImageX1", "overscanImageY1")]
        regions = [r[1:] for r in config["overscanRegions"] if r[0]]
    else:
        crop = [0, 0, planes.shape[2], planes.shape[1]]
        regions = []
    from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend

    native = _backend()
    if not getattr(native, "cuda_overscan", False):
        raise CUDAUnavailableError("WBPP CUDA module must be rebuilt for overscan")
    result = native.overscan(np.ascontiguousarray(planes, dtype=np.float32),
                             np.asarray(regions, np.int32).reshape(-1, 8), np.asarray(crop, np.int32), pedestal)
    output = np.asarray(result["pixels"], np.float32)
    pixels = output[0] if channel_axis is None else np.moveaxis(output, 0, channel_axis)
    return CalibrationResult(pixels, {
        "operation": "overscan", "actual_backend": "cuda", "cpu_fallback": False,
        "input_pedestal_dn": pedestal, "configuration": config,
        "crop_origin": crop[:2], "input_shape": list(array.shape), "output_shape": list(pixels.shape),
        "group_levels": np.asarray(result["group_levels"]).tolist(),
        "source_range": [float(np.float32(.00002)), float(np.float32(.99998))],
        "source_range_inclusion": "strict", "truncated": False,
        "operation_order": ["input_pedestal", "source_median_groups_in_order", "crop"],
    })


def _prepare_calibration_context_impl(
    input_shape, *, master_bias=None, master_dark=None, master_flat=None,
    calibrate_bias: bool = False, calibrate_dark: bool = False,
    calibrate_flat: bool = False, optimize_darks: bool = False,
    input_pedestal_dn: float = 0, bias_pedestal_dn: float = 0,
    dark_pedestal_dn: float = 0, flat_pedestal_dn: float = 0,
    flat_scale_clipping_factor: float = .05,
    output_pedestal_mode: str = "literal", output_pedestal_dn: int = 0,
    auto_pedestal_limit: float = .0001,
    overscan_config: Mapping[str, Any] | None = None,
    cfa_pattern: str | None = None, separate_cfa_flat_scaling_factors: bool = True,
    dark_optimization_low: float = 3, dark_optimization_threshold: float = 0,
    dark_optimization_window: int = 1024, channel_axis: int | None = None,
    cosmetic_low: bool = False, cosmetic_high: bool = False,
    cosmetic_low_sigma: int = 5, cosmetic_high_sigma: int = 10,
    cosmetic_kernel_radius: int = 1,
    _device_anchor=None, _device_workspace_budget_bytes=None,
) -> PreparedCalibrationContext:
    """Prepare fixed masters once, using the existing CUDA scientific kernels.

    ``input_shape`` is the full raw target shape, including its channel axis.
    All keyword names/defaults match :func:`calibrate_light`. Output pedestal
    controls and the default target input pedestal are stored, but their
    application is performed anew for every target. No target pixels, fitted
    target dark factors or target-derived metadata enter the context.
    """
    from glass.engine.wbpp_cosmetic import CosmeticMap, build_cosmetic_map, _integer as cosmetic_integer

    for name, value in (("calibrate_bias", calibrate_bias), ("calibrate_dark", calibrate_dark),
                        ("calibrate_flat", calibrate_flat), ("optimize_darks", optimize_darks),
                        ("separate_cfa_flat_scaling_factors", separate_cfa_flat_scaling_factors),
                        ("cosmetic_low", cosmetic_low), ("cosmetic_high", cosmetic_high)):
        if type(value) is not bool:
            raise UnsupportedCalibration(f"{name} must be boolean")
    cfa_pattern = validate_cfa_pattern(cfa_pattern)
    clipping = _finite(flat_scale_clipping_factor, "flat_scale_clipping_factor", 0, .25)
    limit = _finite(auto_pedestal_limit, "auto_pedestal_limit", np.finfo(np.float32).tiny, .01)
    if output_pedestal_mode not in {"literal", "auto"}:
        raise UnsupportedCalibration("output_pedestal_mode must be literal or auto")
    pedestal = _integer(output_pedestal_dn, "output_pedestal_dn")
    if pedestal > 65535:
        raise UnsupportedCalibration("output_pedestal_dn must be in [0,65535]")
    ls = cosmetic_integer(cosmetic_low_sigma, "cosmetic_low_sigma", 1, 100)
    hs = cosmetic_integer(cosmetic_high_sigma, "cosmetic_high_sigma", 1, 100)
    radius = cosmetic_integer(cosmetic_kernel_radius, "cosmetic_kernel_radius", 1, 10)
    if not isinstance(input_shape, (list, tuple)) or len(input_shape) not in (2, 3):
        raise UnsupportedCalibration("input_shape must describe a 2-D or explicit-channel 3-D image")
    shape = tuple(_integer(size, "input_shape") for size in input_shape)
    if not all(shape):
        raise UnsupportedCalibration("input_shape must be nonempty")
    if len(shape) == 2:
        plane_shape = (1, *shape)
    elif type(channel_axis) is int and -3 <= channel_axis < 3:
        axis = channel_axis % 3
        plane_shape = (shape[axis], *(size for i, size in enumerate(shape) if i != axis))
    else:
        raise UnsupportedCalibration("multi-channel images require explicit channel_axis")
    if plane_shape[0] not in (1, 3):
        raise UnsupportedCalibration("calibration supports one mono or three RGB nominal channels")
    if cfa_pattern and plane_shape[0] != 1:
        raise UnsupportedCalibration("a CFA mosaic must have one channel")
    input_pedestal = _finite(input_pedestal_dn, "input_pedestal_dn")
    overscan_parameters = validate_overscan_config({} if overscan_config is None else overscan_config,
                                                  plane_shape[-2:])
    output_shape = plane_shape
    if overscan_parameters["overscanEnabled"]:
        output_shape = (plane_shape[0],
                        overscan_parameters["overscanImageY1"]-overscan_parameters["overscanImageY0"],
                        overscan_parameters["overscanImageX1"]-overscan_parameters["overscanImageX0"])
    if _device_anchor is not None:
        if len(shape) == 3 and channel_axis % 3 != 0:
            raise UnsupportedCalibration("DeviceTensor calibration requires planar channel_axis=0")
        return _prepare_device_context_validated(shape, output_shape, _device_anchor,
            _device_workspace_budget_bytes, (master_bias, master_dark, master_flat),
            (calibrate_bias, calibrate_dark, calibrate_flat),
            (bias_pedestal_dn, dark_pedestal_dn, flat_pedestal_dn), clipping,
            {"channel_axis": channel_axis, "cfa_pattern": cfa_pattern,
             "cfa_bin": 2 if cfa_pattern and len(cfa_pattern) == 4 else 3 if cfa_pattern else 1,
             "overscan_config": overscan_parameters, "input_pedestal_dn": input_pedestal,
             "optimize_darks": optimize_darks, "dark_optimization_low": dark_optimization_low,
             "dark_optimization_threshold": dark_optimization_threshold, "dark_optimization_window": dark_optimization_window,
             "output_pedestal_mode": output_pedestal_mode, "output_pedestal_dn": pedestal,
             "auto_pedestal_limit": limit, "cosmetic_kernel_radius": radius},
            separate_cfa_flat_scaling_factors, cosmetic_low, cosmetic_high, ls, hs)
    native = _native()
    preparation = {}

    def prepare(image, name, apply_overscan, input_pedestal):
        if image is None:
            return None
        planes = _planes(image, channel_axis)
        result = overscan(planes, overscan_parameters if apply_overscan else {}, channel_axis=0,
                          input_pedestal_dn=input_pedestal)
        preparation[name] = result.audit
        return np.ascontiguousarray(result.pixels)

    bias = prepare(master_bias, "bias", calibrate_bias, bias_pedestal_dn)
    dark = prepare(master_dark, "dark", calibrate_dark, dark_pedestal_dn)
    flat = prepare(master_flat, "flat", calibrate_flat, flat_pedestal_dn)
    for name, image in (("bias", bias), ("dark", dark), ("flat", flat)):
        if image is not None and image.shape[-2:] != output_shape[-2:]:
            raise UnsupportedCalibration(f"prepared {name} dimensions differ from cropped target")
        if cfa_pattern and image is not None and image.shape[0] != 1:
            raise UnsupportedCalibration("CFA calibration masters must have one channel")
    if (cosmetic_low or cosmetic_high) and dark is not None and dark.shape[0] < output_shape[0]:
        raise UnsupportedCalibration(
            "IC cosmetic correction requires a dark channel for each target channel; "
            "native mono-dark/RGB correction accesses invalid memory")

    def apply(image, bias_master=None, dark_master=None, flat_master=None, factors=None):
        if factors is None:
            factors = np.ones(image.shape[0], np.float32)
        return np.asarray(native.calibration_prepared(image, bias_master, dark_master, flat_master,
                                                       np.ascontiguousarray(factors, np.float32)))

    if dark is not None and calibrate_dark and bias is not None:
        dark = apply(dark, bias_master=bias)
    optimization = {}
    cfa_bin = 2 if cfa_pattern and len(cfa_pattern) == 4 else 3 if cfa_pattern else 1

    options = {"channel_axis": channel_axis, "cfa_pattern": cfa_pattern, "cfa_bin": cfa_bin,
               "overscan_config": overscan_parameters, "input_pedestal_dn": input_pedestal,
               "optimize_darks": optimize_darks, "dark_optimization_low": dark_optimization_low,
               "dark_optimization_threshold": dark_optimization_threshold,
               "dark_optimization_window": dark_optimization_window,
               "output_pedestal_mode": output_pedestal_mode, "output_pedestal_dn": pedestal,
               "auto_pedestal_limit": limit, "cosmetic_kernel_radius": radius}

    scales = []
    if flat is not None:
        if calibrate_flat:
            flat = apply(flat, bias, dark, factors=_dark_factors(flat, dark, options, optimization, "flat"))
        tile = cfa_pattern if separate_cfa_flat_scaling_factors else None
        pattern = np.asarray(["RGB".index(c) for c in tile] if tile else [], np.int32)
        normalized = native.calibration_normalize_flat(flat, clipping, pattern)
        flat = np.asarray(normalized["pixels"], np.float32)
        scales = np.asarray(normalized["scales"]).tolist()
    maps = []
    if cosmetic_low or cosmetic_high:
        if dark is None:
            raise UnsupportedCalibration("IC cosmetic correction requires a master dark")
        for c in range(output_shape[0]):
            defect_map = build_cosmetic_map(dark[min(c, dark.shape[0]-1)], low=cosmetic_low,
                                            high=cosmetic_high, low_sigma=ls, high_sigma=hs)
            maps.append(CosmeticMap(_readonly_array(defect_map.mask), _freeze(defect_map.audit)))
    return PreparedCalibrationContext(
        shape, output_shape, _freeze(options),
        *(_readonly_array(image) if image is not None else None for image in (bias, dark, flat)),
        tuple(maps), _freeze(preparation), _freeze(optimization), tuple(scales),
    )


def _device_matched_dark(dark, channels, native):
    if dark is None or _device_channels(dark) == channels:
        return dark
    planes = [dark if len(dark.shape) == 2 else native.calibration_channel_device(dark, min(c, _device_channels(dark)-1))
              for c in range(channels)]
    return native.calibration_join_channels_device(planes)


def _device_factors(image, dark, options, optimization, label, workspace):
    if dark is None or not options["optimize_darks"]:
        return np.ones(_device_channels(image), np.float32)
    from glass.engine.wbpp_dark_optimization import optimize_dark_device
    matched = _device_matched_dark(dark, _device_channels(image), _native())
    result = optimize_dark_device(image, matched, low=options["dark_optimization_low"],
        threshold=options["dark_optimization_threshold"], window=options["dark_optimization_window"],
        cfa_bin=options["cfa_bin"], workspace=workspace)
    optimization[label] = result.audit
    return result.factors


def _prepare_device_context_validated(shape, output_shape, anchor, budget, masters, flags,
        pedestals, clipping, options, separate_cfa, cosmetic_low, cosmetic_high, ls, hs):
    from glass.engine.wbpp_cosmetic import CosmeticDeviceContext
    if not hasattr(anchor, "device_id") or not hasattr(anchor, "nbytes"):
        raise UnsupportedCalibration("anchor requires a job DeviceTensor")
    if budget is not None and (isinstance(budget, (bool, np.bool_)) or
            not isinstance(budget, (int, np.integer)) or not 0 < budget <= 2**63-1):
        raise UnsupportedCalibration("workspace_budget_bytes must be a positive Int64 or None")
    native = _native()
    if not getattr(native, "cuda_calibration_device", False):
        from glass.engine.wbpp_gpu import CUDAUnavailableError
        raise CUDAUnavailableError("CUDA module lacks DeviceTensor calibration")
    workspace = native.create_calibration_device_workspace(anchor, budget)
    preparation, optimization, maps = {}, {}, []
    try:
        prepared = []
        for name, image, enabled, pedestal in zip(("bias", "dark", "flat"), masters, flags, pedestals, strict=True):
            if image is None:
                prepared.append(None)
                continue
            _device_image(image, name)
            if image.device_id != anchor.device_id:
                raise UnsupportedCalibration("calibration masters and anchor belong to different devices")
            result = overscan_device(image, options["overscan_config"] if enabled else {},
                                     input_pedestal_dn=pedestal, workspace=workspace)
            image = result.pixels
            if tuple(image.shape[-2:]) != tuple(output_shape[-2:]):
                raise UnsupportedCalibration(f"prepared {name} dimensions differ from cropped target")
            if options["cfa_pattern"] and _device_channels(image) != 1:
                raise UnsupportedCalibration("CFA calibration masters must have one channel")
            preparation[name] = result.audit
            prepared.append(image)
        bias, dark, flat = prepared
        if dark is not None and flags[1] and bias is not None:
            dark = native.calibration_prepared_device(dark, bias, None, None,
                                                      np.ones(_device_channels(dark), np.float32), workspace)
        scales = []
        if flat is not None:
            if flags[2]:
                factors = _device_factors(flat, dark, options, optimization, "flat", workspace)
                flat = native.calibration_prepared_device(flat, bias, dark, None, factors, workspace)
            tile = options["cfa_pattern"] if separate_cfa else None
            pattern = np.asarray(["RGB".index(c) for c in tile] if tile else [], np.int32)
            normalized = native.calibration_normalize_flat_device(flat, clipping, pattern, workspace)
            flat, scales = normalized["pixels"], list(normalized["scales"])
        if cosmetic_low or cosmetic_high:
            if dark is None:
                raise UnsupportedCalibration("IC cosmetic correction requires a master dark")
            # A mono dark supplies one sensor defect map for every RGB target plane.
            # Keep a single owner for that device map rather than copying it three times.
            for c in range(min(output_shape[0], _device_channels(dark))):
                plane = dark if len(dark.shape) == 2 else native.calibration_channel_device(dark, c)
                maps.append(CosmeticDeviceContext(plane, low=cosmetic_low, high=cosmetic_high, low_sigma=ls, high_sigma=hs))
        optimization_dark = _device_matched_dark(dark, output_shape[0], native) if options["optimize_darks"] else dark
        return PreparedDeviceCalibrationContext(shape, output_shape, _freeze(options), bias, dark, flat,
            optimization_dark, tuple(maps), _freeze(preparation), _freeze(optimization), tuple(scales), workspace)
    except BaseException:
        for context in maps:
            context.close()
        workspace.close()
        raise


def prepare_calibration_context(
    input_shape, *, master_bias=None, master_dark=None, master_flat=None,
    calibrate_bias: bool = False, calibrate_dark: bool = False,
    calibrate_flat: bool = False, optimize_darks: bool = False,
    input_pedestal_dn: float = 0, bias_pedestal_dn: float = 0,
    dark_pedestal_dn: float = 0, flat_pedestal_dn: float = 0,
    flat_scale_clipping_factor: float = .05,
    output_pedestal_mode: str = "literal", output_pedestal_dn: int = 0,
    auto_pedestal_limit: float = .0001,
    overscan_config: Mapping[str, Any] | None = None,
    cfa_pattern: str | None = None, separate_cfa_flat_scaling_factors: bool = True,
    dark_optimization_low: float = 3, dark_optimization_threshold: float = 0,
    dark_optimization_window: int = 1024, channel_axis: int | None = None,
    cosmetic_low: bool = False, cosmetic_high: bool = False,
    cosmetic_low_sigma: int = 5, cosmetic_high_sigma: int = 10,
    cosmetic_kernel_radius: int = 1,
) -> PreparedCalibrationContext:
    """Backward-compatible host preparation; DeviceTensor uses an explicit API."""
    options = locals().copy()
    options.pop("input_shape")
    return _prepare_calibration_context_impl(input_shape, **options)


def prepare_calibration_device_context(input_shape, *, anchor, workspace_budget_bytes=None, **options):
    """Prepare immutable masters on their job's GPU; no pixel downloads occur."""
    if workspace_budget_bytes is None:
        workspace_budget_bytes = calibration_device_memory_requirements(input_shape)["workspace_budget_bytes"]
    return _prepare_calibration_context_impl(input_shape, _device_anchor=anchor,
        _device_workspace_budget_bytes=workspace_budget_bytes, **options)


def calibration_device_memory_requirements(input_shape, *, prepared_master_shapes=(), cosmetic_channels=0):
    """Pure conservative admission sizes; excludes already resident inputs.

    The scratch cap is enforced by the native pool, including Thrust temporary
    storage. Exact current/peak ownership is returned by context.audit; a
    caller may provide a smaller explicit cap to exercise pressure handling.
    """
    if not isinstance(input_shape, (tuple, list)) or len(input_shape) not in (2, 3):
        raise UnsupportedCalibration("device memory shape requires HW or planar CHW")
    shape = tuple(_integer(x, "dimension") for x in input_shape)
    if not all(shape) or len(shape) == 3 and shape[0] not in (1, 3):
        raise UnsupportedCalibration("invalid device memory geometry")
    total = math.prod(shape)
    plane = shape[-2] * shape[-1]
    if isinstance(cosmetic_channels, bool) or not isinstance(cosmetic_channels, int) or not 0 <= cosmetic_channels <= 3:
        raise UnsupportedCalibration("cosmetic_channels must be in [0,3]")
    master_bytes = 0
    for master in prepared_master_shapes:
        if not isinstance(master, (tuple, list)) or len(master) not in (2, 3) or any(type(x) is not int or x < 1 for x in master):
            raise UnsupportedCalibration("invalid prepared master memory shape")
        master_bytes += 4 * math.prod(master)
    cosmetic = {}
    if cosmetic_channels:
        from glass.engine.wbpp_cosmetic import estimate_cosmetic_device
        cosmetic = estimate_cosmetic_device(shape[-2:])
    return {"workspace_budget_bytes": 64 * total + 2 * 1024**2,
        "persistent_prepared_master_bytes": master_bytes,
        "target_transient_output_upper_bound_bytes": 12 * total,
        "cosmetic_persistent_upper_bound_bytes": cosmetic_channels * cosmetic.get("persistent_max_bytes", 0),
        "cosmetic_prepare_peak_extra_bytes": cosmetic.get("prepare_peak_extra_bytes", 0),
        "input_frame_bytes": 4 * total, "plane_pixels": plane,
        "input_bytes_excluded_from_workspace": True, "workspace_limit_enforced": True}


def calibrate_with_device_context(raw, context, *, input_pedestal_dn=None) -> CalibrationResult:
    if not isinstance(context, PreparedDeviceCalibrationContext):
        raise UnsupportedCalibration("context must be a PreparedDeviceCalibrationContext")
    with context._lock:
        if context._closed:
            raise UnsupportedCalibration("device calibration context is closed")
        return _calibrate_device_locked(raw, context, input_pedestal_dn)


def _calibrate_device_locked(raw, context, input_pedestal_dn):
    raw = _device_image(raw, "raw")
    if tuple(raw.shape) != tuple(context.input_shape):
        raise UnsupportedCalibration("raw device shape differs from the prepared calibration context")
    options, workspace, native = context._options, context._workspace, _native()
    pedestal = options["input_pedestal_dn"] if input_pedestal_dn is None else input_pedestal_dn
    prepared = overscan_device(raw, options["overscan_config"], input_pedestal_dn=pedestal, workspace=workspace)
    target = prepared.pixels
    target_preparation = prepared.audit
    optimization = _thaw(context._optimization)
    factors = _device_factors(target, context._optimization_dark, options, optimization, "target", workspace)
    calibrated = native.calibration_prepared_device(target, context._bias, context._dark, context._flat, factors, workspace)
    del target, prepared
    if context._maps:
        planes = []
        for c in range(_device_channels(calibrated)):
            correction = context._maps[0] if len(context._maps) == 1 else context._maps[c]
            plane = calibrated if len(calibrated.shape) == 2 else native.calibration_channel_device(calibrated, c)
            planes.append(correction.apply_device(plane, kernel_radius=options["cosmetic_kernel_radius"],
                                                  sampling_step=options["cfa_bin"]).pixels)
        calibrated = planes[0] if len(raw.shape) == 2 else native.calibration_join_channels_device(planes)
        del plane, planes
    finalized = dict(native.calibration_finalize_device(calibrated, options["output_pedestal_mode"] == "auto",
        options["output_pedestal_dn"], options["auto_pedestal_limit"], workspace))
    pixels = finalized.pop("pixels")
    del calibrated
    return CalibrationResult(pixels, {**finalized, "actual_backend": "cuda", "cpu_fallback": False,
        "native_runtime_required": False, "operation": "extended_image_calibration", "device_io": True,
        "keywords": {"PEDESTAL": finalized["output_pedestal_dn"]} if finalized["output_pedestal_dn"] else {},
        "cfa_pattern": options["cfa_pattern"], "cfa_sampling_step": options["cfa_bin"], "debayered": False,
        "flat_scaling_factors": list(context._scales), "dark_factors": factors.tolist(),
        "master_preparation": {"target": target_preparation, **_thaw(context._preparation)},
        "dark_optimization": optimization, "cosmetic_maps": [m.info() for m in context._maps],
        "crop_origin": target_preparation["crop_origin"], "workspace": dict(workspace.info()),
        "whole_image_h2d_bytes": 0, "whole_image_d2h_bytes": 0,
        "operation_order": ["input_pedestals", "overscan_and_crop", "master_dark_bias_subtraction",
            "master_flat_optimization_and_calibration", "flat_normalization", "target_dark_optimization",
            "target_bias_dark_flat", "ic_cosmetic", "shared_output_pedestal", "truncate_0_1"]})


def _dark_factors(image, dark, options, optimization, label):
    if dark is None or not options["optimize_darks"]:
        return np.ones(image.shape[0], np.float32)
    from glass.engine.wbpp_dark_optimization import optimize_dark

    matched_dark = dark
    if dark.shape[0] != image.shape[0]:
        matched_dark = np.ascontiguousarray(np.stack([
            dark[min(c, dark.shape[0]-1)] for c in range(image.shape[0])]))
    result = optimize_dark(image, matched_dark, low=options["dark_optimization_low"],
                           threshold=options["dark_optimization_threshold"],
                           window=options["dark_optimization_window"], cfa_bin=options["cfa_bin"])
    optimization[label] = result.audit
    return result.factors


def calibrate_with_context(raw, context: PreparedCalibrationContext, *, input_pedestal_dn=None) -> CalibrationResult:
    """Calibrate one target; all target-dependent operations still execute.

    The optional input pedestal overrides the context default for this target
    only. Returned audits are detached ordinary dictionaries, never views of
    context state. Discard the context when its job/group finishes.
    """
    from glass.engine.wbpp_cosmetic import apply_cosmetic_map

    if not isinstance(context, PreparedCalibrationContext):
        raise UnsupportedCalibration("context must be a PreparedCalibrationContext")
    if np.asarray(raw).shape != context.input_shape:
        raise UnsupportedCalibration("raw shape differs from the prepared calibration context")
    options = context._options
    raw_planes = _planes(raw, options["channel_axis"])
    input_pedestal = options["input_pedestal_dn"] if input_pedestal_dn is None else input_pedestal_dn
    prepared_target = overscan(raw_planes, options["overscan_config"], channel_axis=0,
                               input_pedestal_dn=input_pedestal)
    target = np.ascontiguousarray(prepared_target.pixels)
    preparation = {"target": prepared_target.audit, **_thaw(context._preparation)}
    optimization = _thaw(context._optimization)
    target_factors = _dark_factors(target, context._dark, options, optimization, "target")
    native = _native()
    calibrated = np.asarray(native.calibration_prepared(
        target, context._bias, context._dark, context._flat, np.ascontiguousarray(target_factors, np.float32)))
    for c, defect_map in enumerate(context._maps):
        calibrated[c] = apply_cosmetic_map(calibrated[c], defect_map,
                                           kernel_radius=options["cosmetic_kernel_radius"],
                                           sampling_step=options["cfa_bin"]).pixels
    finalized = dict(native.calibration_finalize(calibrated, options["output_pedestal_mode"] == "auto",
                                                options["output_pedestal_dn"], options["auto_pedestal_limit"]))
    pixels = np.asarray(finalized.pop("pixels"), np.float32)
    pixels = pixels[0] if np.asarray(raw).ndim == 2 else np.moveaxis(pixels, 0, options["channel_axis"])
    return CalibrationResult(pixels, {
        **finalized, "actual_backend": "cuda", "cpu_fallback": False,
        "native_runtime_required": False, "operation": "extended_image_calibration",
        "keywords": {"PEDESTAL": finalized["output_pedestal_dn"]} if finalized["output_pedestal_dn"] else {},
        "cfa_pattern": options["cfa_pattern"], "cfa_sampling_step": options["cfa_bin"], "debayered": False,
        "flat_scaling_factors": list(context._scales), "dark_factors": target_factors.tolist(),
        "master_preparation": preparation, "dark_optimization": optimization,
        "cosmetic_maps": [_thaw(item.audit) for item in context._maps],
        "crop_origin": preparation["target"]["crop_origin"],
        "operation_order": ["input_pedestals", "overscan_and_crop", "master_dark_bias_subtraction",
                            "master_flat_optimization_and_calibration", "flat_normalization",
                            "target_dark_optimization", "target_bias_dark_flat", "ic_cosmetic",
                            "shared_output_pedestal", "truncate_0_1"],
    })


def calibrate_light(
    raw, *, master_bias=None, master_dark=None, master_flat=None,
    calibrate_bias: bool = False, calibrate_dark: bool = False,
    calibrate_flat: bool = False, optimize_darks: bool = False,
    input_pedestal_dn: float = 0, bias_pedestal_dn: float = 0,
    dark_pedestal_dn: float = 0, flat_pedestal_dn: float = 0,
    flat_scale_clipping_factor: float = .05,
    output_pedestal_mode: str = "literal", output_pedestal_dn: int = 0,
    auto_pedestal_limit: float = .0001,
    overscan_config: Mapping[str, Any] | None = None,
    cfa_pattern: str | None = None, separate_cfa_flat_scaling_factors: bool = True,
    dark_optimization_low: float = 3, dark_optimization_threshold: float = 0,
    dark_optimization_window: int = 1024, channel_axis: int | None = None,
    cosmetic_low: bool = False, cosmetic_high: bool = False,
    cosmetic_low_sigma: int = 5, cosmetic_high_sigma: int = 10,
    cosmetic_kernel_radius: int = 1,
) -> CalibrationResult:
    """One-shot CUDA calibration, with the original signature and audit fields.

    Repeated targets should instead create one job-local context and call
    :func:`calibrate_with_context` for each frame. Neither path imports PI.
    """
    options = locals().copy()
    options.pop("raw")
    array = np.asarray(raw)
    if array.dtype.kind not in "fiu" or not array.size:
        raise UnsupportedCalibration("images require nonempty real normalized samples")
    context = prepare_calibration_context(array.shape, **options)
    return calibrate_with_context(raw, context)
