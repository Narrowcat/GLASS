"""Independent CUDA WBPP linear defect detection and pattern subtraction.

The WBPP mode is 0=columns, 1=rows, 2=columns followed by rows. Detection
uses a separately integrated, unregistered non-CFA reference. PixInsight is a
development oracle and is not imported, launched, or loaded by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


class UnsupportedLinearPattern(ValueError):
    code = "unsupported_linear_pattern"


@dataclass(frozen=True)
class LinearDefects:
    shape: tuple[int, int]
    mode: int
    rejection_limit: int
    columns: tuple[tuple[int, int, int], ...] = ()
    rows: tuple[tuple[int, int, int], ...] = ()
    audit: dict[str, Any] | None = None
    channels: int = 1


@dataclass(frozen=True)
class LinearPatternResult:
    pixels: NDArray[np.float32]
    defects: LinearDefects
    audit: dict[str, Any]


@dataclass(frozen=True)
class DeviceLinearPatternResult:
    """Immutable published device pixels; the job owns download/writeback policy."""

    pixels: Any
    defects: LinearDefects
    audit: dict[str, Any]


def _integer(value: Any, name: str, maximum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise UnsupportedLinearPattern(f"{name} must be an integer in [0,{maximum}]")
    if not 0 <= value <= maximum:
        raise UnsupportedLinearPattern(f"{name} must be an integer in [0,{maximum}]")
    return int(value)


def _image(value: ArrayLike, channel_axis: int | None = None) -> tuple[NDArray[np.float32], int | None]:
    image = np.asarray(value)
    axis = None
    if image.ndim == 2:
        if channel_axis is not None:
            raise UnsupportedLinearPattern("2-D mono images do not accept channel_axis")
    elif image.ndim == 3:
        if (isinstance(channel_axis, (bool, np.bool_)) or
                not isinstance(channel_axis, Integral) or channel_axis not in (0, 2, -1)):
            raise UnsupportedLinearPattern("3-D RGB requires explicit channel_axis=0 or 2/-1")
        axis = int(channel_axis) % 3
        if image.shape[axis] != 3:
            raise UnsupportedLinearPattern("LPS requires exactly three RGB channels")
        image = np.moveaxis(image, axis, 0)
    else:
        raise UnsupportedLinearPattern("LPS requires a 2-D mono or 3-D RGB image")
    if min(image.shape[-2:]) <= 257 or image.dtype.kind not in "fiu":
        raise UnsupportedLinearPattern("LPS requires real samples and each spatial dimension > 257")
    with np.errstate(over="ignore", invalid="ignore"):
        image = np.ascontiguousarray(image, dtype=np.float32)
    if not np.all(np.isfinite(image)):
        raise UnsupportedLinearPattern("LPS samples must remain finite in Float32")
    return image, axis


def _backend():
    from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend as cuda_backend

    native = cuda_backend()
    if not getattr(native, "cuda_linear_pattern", False):
        raise CUDAUnavailableError("installed WBPP CUDA module lacks linear pattern subtraction")
    return native


def _check_rgb(native: Any, image: NDArray[np.float32]) -> None:
    if image.ndim == 3 and not getattr(native, "cuda_linear_pattern_rgb", False):
        from glass.engine.wbpp_gpu import CUDAUnavailableError
        raise CUDAUnavailableError("installed WBPP CUDA module lacks RGB linear pattern subtraction")


def parameter_schema() -> dict[str, Any]:
    """The WBPP UI-facing controls; numerical internals are fixed by WBPP."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "linearPatternSubtraction": {"type": "boolean", "default": False},
            "linearPatternSubtractionMode": {"type": "integer", "enum": [0, 1, 2], "default": 1},
            "linearPatternSubtractionRejectionLimit": {
                "type": "integer", "minimum": 0, "maximum": 15, "default": 5,
            },
        },
        "mode_order": {"0": ["columns"], "1": ["rows"], "2": ["columns", "rows"]},
        "native_baseline": "PixInsight 1.9.5 build 1706 / WBPP 3.1.2",
    }


def detect(reference: ArrayLike, *, mode: int = 1, rejection_limit: int = 5,
           channel_axis: int | None = None) -> LinearDefects:
    """Detect whole/partial defects from a WBPP LDD integration reference.

    The caller must construct the reference with WBPP's unregistered-light
    integration settings (Average and DontCare overrides). This function does
    not accept a native defect map or a precomputed multiscale model.
    """
    mode = _integer(mode, "mode", 2)
    rejection_limit = _integer(rejection_limit, "rejection_limit", 15)
    image, _ = _image(reference, channel_axis)
    native = _backend()
    _check_rgb(native, image)
    channels = 1 if image.ndim == 2 else 3
    results = {}
    for columns in ([True] if mode == 0 else [False] if mode == 1 else [True, False]):
        result = native.linear_pattern_detect(image, columns, rejection_limit, False)
        results["columns" if columns else "rows"] = result
    audit = {
        "backend": "cuda", "native_dependency": False,
        "reference_shape": list(image.shape),
        "channels": channels, "statistics_scope": "all_nominal_channels",
        "mode": mode, "rejection_limit": rejection_limit,
        "detection": {name: {key: value for key, value in data.items() if key != "layers"}
                      for name, data in results.items()},
    }
    return LinearDefects(
        tuple(image.shape[-2:]), mode, rejection_limit,
        tuple(tuple(v) for v in results.get("columns", {}).get("lines", [])),
        tuple(tuple(v) for v in results.get("rows", {}).get("lines", [])), audit, channels,
    )


def _validate_defects(defects: LinearDefects, shape: tuple[int, int], channels: int) -> None:
    if not isinstance(defects, LinearDefects) or defects.shape != shape:
        raise UnsupportedLinearPattern("defect reference shape must match the target image")
    if (isinstance(defects.channels, (bool, np.bool_)) or
            not isinstance(defects.channels, Integral) or defects.channels != channels):
        raise UnsupportedLinearPattern("defect reference channels must match the target image")
    mode = _integer(defects.mode, "mode", 2)
    _integer(defects.rejection_limit, "rejection_limit", 15)
    if (mode == 0 and defects.rows) or (mode == 1 and defects.columns):
        raise UnsupportedLinearPattern("defect orientations disagree with mode")
    for columns, lines in [(True, defects.columns), (False, defects.rows)]:
        para, perp = (shape[0], shape[1]) if columns else (shape[1], shape[0])
        accepted: list[tuple[int, int, int]] = []
        for line in lines:
            if len(line) != 3:
                raise UnsupportedLinearPattern("defect segments require coordinate/start/end")
            c = _integer(line[0], "coordinate", perp-1)
            a = _integer(line[1], "start", para-1)
            b = _integer(line[2], "end", para-1)
            if b < a or any(c == d and a <= z and b >= y for d, y, z in accepted):
                raise UnsupportedLinearPattern("defect segments must be ordered and disjoint")
            accepted.append((c, a, b))


def apply(image: ArrayLike, defects: LinearDefects, *,
          channel_axis: int | None = None) -> LinearPatternResult:
    """Subtract detected patterns, in WBPP orientation order, on independent CUDA.

    This is the file-output branch: no display-only median recentering or
    [0,1] truncation. Even an empty defect list follows native background
    validation; zero background is a processing failure.
    """
    pixels, axis = _image(image, channel_axis)
    channels = 1 if pixels.ndim == 2 else 3
    _validate_defects(defects, tuple(pixels.shape[-2:]), channels)
    native = _backend()
    _check_rgb(native, pixels)
    stages = []
    execution = None
    if defects.mode == 2 and getattr(native, "cuda_linear_pattern_resident_sequence", False):
        result = native.linear_pattern_apply_sequence(
            pixels, defects.rejection_limit, defects.columns, defects.rows, False,
        )
        pixels = result["pixels"]
        execution = result["execution"]
        for orientation, stage in zip(("columns", "rows"), result["stages"], strict=True):
            stage = dict(stage)
            stage.pop("layers", None)
            stages.append({"orientation": orientation, **stage})
    else:
        # Retain single-direction calls and compatibility with older CUDA
        # modules. The resident capability never falls back to host science.
        orientations = [True] if defects.mode == 0 else [False] if defects.mode == 1 else [True, False]
        for columns in orientations:
            result = native.linear_pattern_apply(
                pixels, columns, defects.rejection_limit,
                defects.columns if columns else defects.rows, False,
            )
            pixels = result.pop("pixels")
            result.pop("layers", None)
            stages.append({"orientation": "columns" if columns else "rows", **result})
    if axis is not None and axis != 0:
        pixels = np.ascontiguousarray(np.moveaxis(pixels, 0, axis))
    return LinearPatternResult(pixels, defects, {
        "backend": "cuda", "native_dependency": False,
        "algorithm": "median-wavelet-LDD-LPS", "layers": 9,
        "global_rejection_limit": max(5, defects.rejection_limit),
        "display_recenter": False, "output_truncation": False,
        "channels": channels, "channel_axis": axis,
        "statistics_scope": "all_nominal_channels",
        "stages": stages,
        **({"execution": execution} if execution is not None else {}),
    })


def correct(image: ArrayLike, reference: ArrayLike, *, mode: int = 1,
            rejection_limit: int = 5, channel_axis: int | None = None) -> LinearPatternResult:
    """Detect independently from the supplied reference, then correct target."""
    return apply(image, detect(reference, mode=mode, rejection_limit=rejection_limit,
                               channel_axis=channel_axis), channel_axis=channel_axis)


def _device_backend():
    from glass.engine.wbpp_gpu import CUDAUnavailableError
    native = _backend()
    if not getattr(native, "cuda_linear_pattern_device_context", False):
        raise CUDAUnavailableError("installed WBPP CUDA module lacks LPS DeviceTensor contexts")
    return native


def _device_image(image, native):
    if not isinstance(image, native.DeviceTensor):
        raise UnsupportedLinearPattern("device LPS requires an explicit DeviceTensor")
    shape = tuple(image.shape)
    if (np.dtype(image.dtype) != np.dtype(np.float32) or
            (len(shape) != 2 and (len(shape) != 3 or shape[0] != 3)) or
            min(shape[-2:]) <= 257):
        raise UnsupportedLinearPattern("device LPS requires Float32 mono or planar RGB with dimensions > 257")
    return shape


def query_device_context_memory(reference, *, mode: int = 1, rejection_limit: int = 5) -> dict[str, Any]:
    """Query bounded CUDA scratch before the global job admits a context.

    This performs device/CUB size queries but allocates no image storage. The
    reported peak excludes the already-owned reference and the per-frame output;
    the job must reserve output bytes independently before calling apply_device.
    """
    mode = _integer(mode, "mode", 2)
    rejection_limit = _integer(rejection_limit, "rejection_limit", 15)
    native = _device_backend()
    _device_image(reference, native)
    return dict(native.linear_pattern_device_memory(reference, mode, rejection_limit))


class LinearPatternDeviceContext:
    """Job-owned reference defects and one bounded reusable compute workspace.

    No frame cache, host image fallback, implicit normalization, or per-frame
    parameter uploads. The global scheduler supplies memory admission and owns
    the input/output DeviceTensor lifetimes and file-read profiles.
    """

    def __init__(self, native, handle, defects: LinearDefects, shape):
        self._native, self._handle = native, handle
        self.defects, self.shape = defects, tuple(shape)

    def info(self) -> dict[str, Any]:
        return dict(self._handle.info())

    def apply_device(self, image) -> DeviceLinearPatternResult:
        if _device_image(image, self._native) != self.shape:
            raise UnsupportedLinearPattern("LPS device context image shape differs from its reference")
        output = self._handle.apply_device(image)
        orientations = ("columns", "rows") if self.defects.mode == 2 else (
            "columns" if self.defects.mode == 0 else "rows",)
        stages = []
        for orientation, result in zip(orientations, output["stages"], strict=True):
            result = dict(result)
            result.pop("layers", None)
            stages.append({"orientation": orientation, **result})
        return DeviceLinearPatternResult(output["pixels"], self.defects, {
            "backend": "cuda", "native_dependency": False,
            "algorithm": "median-wavelet-LDD-LPS", "layers": 9,
            "global_rejection_limit": max(5, self.defects.rejection_limit),
            "display_recenter": False, "output_truncation": False,
            "channels": self.defects.channels, "statistics_scope": "all_nominal_channels",
            "stages": stages, "execution": dict(output["execution"]),
        })

    def close(self) -> None:
        self._handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        return False


def prepare_device_context(reference, *, mode: int = 1, rejection_limit: int = 5) -> LinearPatternDeviceContext:
    """Detect LDD once from a device reference and retain job-accounted artifacts.

    The reference tensor is borrowed through a compute-stream lease and is not
    retained by this context. LPS consumes ordinary process pixels, including
    finite samples outside [0,1]. In both-orientation mode, the private column
    result receives the default XISF read normalization before rows, matching
    native WBPP's save/reopen boundary. The final output remains untruncated.
    All targets must share the reference's device and Float32 mono/CHW shape.
    """
    mode = _integer(mode, "mode", 2)
    rejection_limit = _integer(rejection_limit, "rejection_limit", 15)
    native = _device_backend()
    shape = _device_image(reference, native)
    handle = native.prepare_linear_pattern_device_context(reference, mode, rejection_limit)
    try:
        orientations = ("columns", "rows") if mode == 2 else ("columns" if mode == 0 else "rows",)
        detection = {name: {key: value for key, value in dict(result).items() if key != "layers"}
                     for name, result in zip(orientations, handle.detections(), strict=True)}
        channels = 1 if len(shape) == 2 else 3
        defects = LinearDefects(tuple(shape[-2:]), mode, rejection_limit,
            tuple(tuple(v) for v in detection.get("columns", {}).get("lines", [])),
            tuple(tuple(v) for v in detection.get("rows", {}).get("lines", [])),
            {"backend": "cuda", "native_dependency": False, "reference_shape": list(shape),
             "channels": channels, "statistics_scope": "all_nominal_channels", "mode": mode,
             "rejection_limit": rejection_limit, "detection": detection}, channels)
        return LinearPatternDeviceContext(native, handle, defects, shape)
    except BaseException:
        handle.close()
        raise
