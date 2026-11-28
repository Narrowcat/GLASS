"""Independent CUDA CosmeticCorrection process templates (not IC cosmetic maps)."""
from __future__ import annotations

from dataclasses import dataclass
import copy
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


class CosmeticTemplateError(ValueError):
    """Invalid scientific CosmeticCorrection template configuration."""

    code = "invalid_cosmetic_template"


class NativeCosmeticGeometryError(CosmeticTemplateError):
    """The native process requests an out-of-allocation row-defect sample."""

    code = "native_cosmetic_undefined_geometry"


_BOOLEANS = ("cfa", "useMasterDark", "hotDarkCheck", "coldDarkCheck", "useAutoDetect",
             "hotAutoCheck", "coldAutoCheck", "useDefectList")
_REALS = {"amount": (1.0, 1.0), "hotDarkLevel": (1.0, 1.0), "coldDarkLevel": (0.0, 1.0),
          "hotAutoValue": (3.0, 50.0), "coldAutoValue": (3.0, 50.0)}
_DEFECT_FLAGS = ("defectEnabled", "defectIsRow", "defectIsRange")
_DEFECT_COORDS = ("defectAddress", "defectBegin", "defectEnd")


def config_schema() -> dict[str, Any]:
    """Return machine-readable process parameters; output routing belongs to the caller."""
    row = {key: {"type": "boolean", "default": False} for key in _DEFECT_FLAGS}
    row.update({key: {"type": "integer", "minimum": 0, "maximum": 65535, "default": 0}
                for key in _DEFECT_COORDS})
    props = {key: {"type": "boolean", "default": False} for key in _BOOLEANS}
    props.update({key: {"type": "number", "minimum": 0, "maximum": high, "default": default}
                  for key, (default, high) in _REALS.items()})
    props["masterDarkPath"] = {"type": "string", "default": ""}
    props["defects"] = {"type": "array", "default": [], "items": {
        "type": "object", "additionalProperties": False, "properties": row}}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
            "additionalProperties": False, "properties": props}


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate without importing a CUDA module, normalizing native float parameters."""
    if not isinstance(config, dict):
        raise CosmeticTemplateError("CosmeticCorrection parameters must be an object")
    unknown = config.keys() - config_schema()["properties"].keys()
    if unknown:
        raise CosmeticTemplateError(f"Unknown CosmeticCorrection parameters: {sorted(unknown)}")
    out: dict[str, Any] = {}
    for name in _BOOLEANS:
        value = config.get(name, False)
        if type(value) is not bool:
            raise CosmeticTemplateError(f"{name} must be boolean")
        out[name] = value
    for name, (default, high) in _REALS.items():
        value = config.get(name, default)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not 0 <= value <= high or not math.isfinite(value)):
            raise CosmeticTemplateError(f"{name} must be finite in [0,{high}]")
        out[name] = float(np.float32(value))
    path = config.get("masterDarkPath", "")
    if not isinstance(path, str) or "\0" in path:
        raise CosmeticTemplateError("masterDarkPath must be a string without NUL")
    out["masterDarkPath"] = path
    defects = config.get("defects", [])
    if not isinstance(defects, list):
        raise CosmeticTemplateError("defects must be an array of parameter objects")
    out["defects"] = []
    for index, row in enumerate(defects):
        if not isinstance(row, dict) or row.keys() - {*_DEFECT_FLAGS, *_DEFECT_COORDS}:
            raise CosmeticTemplateError(f"defects[{index}] must contain native defect column names")
        normalized = {}
        for name in _DEFECT_FLAGS:
            value = row.get(name, False)
            if type(value) is not bool:
                raise CosmeticTemplateError(f"defects[{index}].{name} must be boolean")
            normalized[name] = value
        for name in _DEFECT_COORDS:
            value = row.get(name, 0)
            if type(value) is not int or not 0 <= value <= 65535:
                raise CosmeticTemplateError(f"defects[{index}].{name} must be an integer in [0,65535]")
            normalized[name] = value
        out["defects"].append(normalized)
    return out


@dataclass(frozen=True)
class CosmeticTemplateResult:
    pixels: np.ndarray
    audit: dict[str, Any]


def _image(value: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2 or min(array.shape) < 13 or array.dtype.kind not in "fiu":
        raise CosmeticTemplateError(f"{name} must be a numeric 2-D image at least 13 by 13")
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.ascontiguousarray(array, dtype=np.float32)
    if not np.all(np.isfinite(array)):
        raise CosmeticTemplateError(f"{name} must have finite Float32 samples")
    return array


def _validate_row_geometry(shape: tuple[int, int], config: dict[str, Any]) -> None:
    """Check address geometry only, before uploading or performing pixel science."""
    height, width = shape
    if not config["useDefectList"] or height >= width:
        return
    step = 2 if config["cfa"] else 1
    offsets = (-2*step, -step, step, 2*step)
    for d in config["defects"]:
        if not d["defectEnabled"] or not d["defectIsRow"] or d["defectAddress"] >= height:
            continue
        first, last = ((min(d["defectBegin"], d["defectEnd"]),
                        min(max(d["defectBegin"], d["defectEnd"]), width-1))
                       if d["defectIsRange"] else (0, width-1))
        if first > last:
            continue
        xs = [min(last+dx, height-1) for dx in offsets
              if max(first+dx, 0) <= min(last+dx, height-1)]
        ys = [d["defectAddress"]+dy for dy in offsets if 0 <= d["defectAddress"]+dy < width]
        if xs and ys and max(ys)*width+max(xs) >= width*height:
            raise NativeCosmeticGeometryError(
                f"native row defect at y={d['defectAddress']} reads outside the {width}x{height} "
                "image allocation because its neighborhood bounds are transposed; "
                "use column/ranged defects whose native source addresses stay inside the image")


def validate_geometry(shape: tuple[int, int] | list[int], config: dict[str, Any]) -> dict[str, Any]:
    """Validate dimensions/metadata without allocating images or loading CUDA.

    Return the normalized config. Geometry errors identify the native process's
    out-of-allocation source addresses, not a restriction to square images.
    """
    parameters = validate_config(config)
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2
            or any(type(n) is not int or not 13 <= n <= 2147483647 for n in shape)):
        raise CosmeticTemplateError("shape must contain height and width, each in [13,2147483647]")
    _validate_row_geometry(tuple(shape), parameters)
    return parameters


def _channels(value: ArrayLike, name: str, channel_axis: int | None) -> tuple[np.ndarray, int | None]:
    array = np.asarray(value)
    if array.ndim == 2:
        if channel_axis is not None:
            raise CosmeticTemplateError(f"{name}: channel_axis must be None for a 2-D image")
        return _image(array, name)[None], None
    if (array.ndim != 3 or type(channel_axis) is not int or not -3 <= channel_axis <= 2
            or array.shape[channel_axis] != 3):
        raise CosmeticTemplateError(f"{name}: RGB requires an explicit channel_axis and exactly 3 channels")
    axis = channel_axis % 3
    planar = np.moveaxis(array, axis, 0)
    return np.stack([_image(plane, name) for plane in planar]), axis


def cosmetic_correct(image: ArrayLike, config: dict[str, Any],
                     master_dark: ArrayLike | None = None, *, channel_axis: int | None = None,
                     master_dark_channel_axis: int | None = None) -> CosmeticTemplateResult:
    """Execute template science on CUDA, with no PixInsight/CPU science fallback.

    ``masterDarkPath`` is provenance only here: the caller resolves and reads it
    before supplying ``master_dark``. RGB arrays require an explicit channel axis;
    a 2-D master is broadcast as in the native process. A separate master axis
    can be specified when its layout differs. CFA uses step-2 sampling, and
    suppresses quantized-zero master samples only for a color master. Finite
    out-of-range samples are clipped on CUDA at the native file-reader boundary.
    """
    parameters = validate_config(config)
    planes, axis = _channels(image, "image", channel_axis)
    _validate_row_geometry(planes.shape[-2:], parameters)
    dark = None
    if parameters["useMasterDark"] and (parameters["hotDarkCheck"] or parameters["coldDarkCheck"]):
        if master_dark is None:
            raise CosmeticTemplateError("master_dark is required by this template")
        dark_axis = (master_dark_channel_axis if master_dark_channel_axis is not None else
                     channel_axis if np.asarray(master_dark).ndim == 3 else None)
        dark, _ = _channels(master_dark, "master_dark", dark_axis)
        if dark.shape[-2:] != planes.shape[-2:]:
            raise CosmeticTemplateError("master_dark dimensions must match image")
    from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend

    native = _backend()
    if not getattr(native, "cuda_cosmetic_template", False):
        raise CUDAUnavailableError("installed WBPP CUDA module lacks CosmeticCorrection templates")
    results = []
    outputs = []
    mapping = []
    for c, plane in enumerate(planes):
        dc = min(c, len(dark)-1) if dark is not None else None
        mapping.append(dc)
        try:
            # Native filters and statistics select one channel at a time. A
            # mono master is reused; a color master's quantized zeros are
            # excluded only when the native CFA switch is enabled.
            args = (plane, parameters, dark[dc] if dark is not None else None)
            result = (native.cosmetic_template(*args, master_dark_is_color=True)
                      if parameters["cfa"] and dark is not None and len(dark) == 3
                      else native.cosmetic_template(*args))
        except ValueError as error:
            if str(error).startswith("native_cosmetic_undefined_geometry:"):
                raise NativeCosmeticGeometryError(str(error)) from error
            raise
        outputs.append(np.asarray(result.pop("pixels"), dtype=np.float32))
        results.append(result)
    output = outputs[0] if axis is None else np.moveaxis(np.stack(outputs), 0, axis)
    if axis is None:
        result = results[0]
    else:
        counters = ("dark_hot_count", "dark_cold_count", "auto_hot_count", "auto_cold_count",
                    "defect_list_count", "input_clipped_low_count", "input_clipped_high_count")
        result = {name: sum(r[name] for r in results) for name in counters}
        result.update(channels=3, channel_axis=axis, master_channel_mapping=mapping,
                      channel_audits=results, auto_median=[r["auto_median"] for r in results],
                      auto_avgdev=[r["auto_avgdev"] for r in results])
    return CosmeticTemplateResult(output, {
        "operation": "cosmetic_correction_template", "backend": "cuda",
        "native_runtime_required": False, "sample_units": "normalized",
        "input_reader_policy": "truncate_0_1_before_filters_and_statistics",
        "parameters": parameters, "correction_order": ["master_hot", "master_cold", "auto_hot",
                                                       "auto_cold", "defect_list"],
        "wbpp_equivalence": "not_certified", **result,
    })


@dataclass(frozen=True)
class DeviceCosmeticTemplateResult:
    """An immutable shared DeviceTensor plus the same scientific audit fields."""

    pixels: Any
    audit: dict[str, Any]


def _device_backend():
    from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend

    native = _backend()
    if not getattr(native, "cuda_cosmetic_template_device", False):
        raise CUDAUnavailableError("installed WBPP CUDA module lacks device-resident CC templates")
    return native


def _device_shape(tensor: Any, native: Any, name: str) -> tuple[int, ...]:
    if not isinstance(tensor, native.DeviceTensor):
        raise CosmeticTemplateError(f"{name} must be a DeviceTensor; uploads belong to the job runtime")
    shape = tuple(tensor.shape)
    if (np.dtype(tensor.dtype) != np.dtype(np.float32)
            or (len(shape) != 2 and (len(shape) != 3 or shape[0] != 3))
            or any(type(n) is not int or n < 1 for n in shape)):
        raise CosmeticTemplateError(f"{name} must be Float32 HW or CHW with three channels")
    return shape


def _device_parameters(anchor: Any, config: dict[str, Any], master_dark: Any, native: Any):
    parameters = validate_config(config)
    shape = _device_shape(anchor, native, "anchor")
    validate_geometry(shape[-2:], parameters)
    master_channels = 0
    used_master = parameters["useMasterDark"] and (parameters["hotDarkCheck"] or parameters["coldDarkCheck"])
    if master_dark is not None:
        master_shape = _device_shape(master_dark, native, "master_dark")
        if used_master:
            if master_shape[-2:] != shape[-2:] or master_dark.device_id != anchor.device_id:
                raise CosmeticTemplateError("master_dark DeviceTensor dimensions/device must match the anchor")
            master_channels = 3 if len(master_shape) == 3 else 1
    elif used_master:
        raise CosmeticTemplateError("master_dark DeviceTensor is required by this template")
    return parameters, shape, master_channels


def query_device_context_memory(anchor: Any, config: dict[str, Any], master_dark: Any = None) -> dict[str, Any]:
    """Query exact algorithm workspace and conservative compact-map bounds.

    No allocations, transfers, or pixel computations are performed. CUDA/CUB
    queries establish the actual device-specific scratch size. Input, anchor,
    and master bytes already belong to the caller's global accounting domain.
    """
    validate_config(config)
    native = _device_backend()
    parameters, _, _ = _device_parameters(anchor, config, master_dark, native)
    return dict(native.cosmetic_template_device_requirements(anchor, parameters, master_dark))


class CosmeticTemplateDeviceContext:
    """One bounded reusable workspace and immutable template maps in the job's domain.

    Construction consumes device master data once and retains neither the
    anchor nor the master frame. Input/output layouts are HW or CHW, always
    Float32. Each process call creates a separate immutable published tensor;
    closing the context cannot invalidate returned tensors. All calls use the
    null compute stream and are serialized by the native context.
    """

    def __init__(self, anchor: Any, config: dict[str, Any], master_dark: Any = None):
        validate_config(config)
        native = _device_backend()
        parameters, shape, master_channels = _device_parameters(anchor, config, master_dark, native)
        self._parameters = parameters
        self._shape = shape
        self._device_id = anchor.device_id
        self._master_channels = master_channels
        self._backend = native
        self._native = native.create_cosmetic_template_device_context(anchor, parameters, master_dark)

    @property
    def parameters(self) -> dict[str, Any]:
        return copy.deepcopy(self._parameters)

    def info(self) -> dict[str, Any]:
        """Exact retained bytes (workspace included), transfer counters, lifecycle."""
        return dict(self._native.info())

    def process(self, image: Any) -> DeviceCosmeticTemplateResult:
        shape = _device_shape(image, self._backend, "image")
        if shape != self._shape or image.device_id != self._device_id:
            raise CosmeticTemplateError("image DeviceTensor shape/device must match its context")
        try:
            result = self._native.process(image)
        except ValueError as error:
            if str(error).startswith("native_cosmetic_undefined_geometry:"):
                raise NativeCosmeticGeometryError(str(error)) from error
            raise CosmeticTemplateError(str(error)) from error
        output = result["pixels"]
        if _device_shape(output, self._backend, "output") != shape or output.device_id != self._device_id:
            raise RuntimeError("CC device backend returned an incompatible output tensor")
        channels = result["channel_audits"]
        expected_channels = 3 if len(shape) == 3 else 1
        if len(channels) != expected_channels:
            raise RuntimeError("CC device backend returned an incomplete channel audit")
        if expected_channels == 1:
            science = dict(channels[0])
        else:
            counters = ("dark_hot_count", "dark_cold_count", "auto_hot_count", "auto_cold_count",
                        "defect_list_count", "input_clipped_low_count", "input_clipped_high_count")
            science = {name: sum(c[name] for c in channels) for name in counters}
            science.update(channels=3, channel_axis=0, channel_audits=channels,
                           master_channel_mapping=[min(c, self._master_channels-1)
                                                   if self._master_channels else None for c in range(3)],
                           auto_median=[c["auto_median"] for c in channels],
                           auto_avgdev=[c["auto_avgdev"] for c in channels])
        return DeviceCosmeticTemplateResult(output, {
            "operation": "cosmetic_correction_template", "backend": "cuda",
            "native_runtime_required": False, "sample_units": "normalized",
            "input_reader_policy": "truncate_0_1_before_filters_and_statistics",
            "parameters": self.parameters,
            "correction_order": ["master_hot", "master_cold", "auto_hot", "auto_cold", "defect_list"],
            "wbpp_equivalence": "not_certified", "device_resident": True,
            "device_context": self.info(), **science,
        })

    def close(self) -> None:
        self._native.close()

    def __enter__(self) -> CosmeticTemplateDeviceContext:
        if self.info()["closed"]:
            raise RuntimeError("CosmeticCorrection device context is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def prepare_device_context(anchor: Any, config: dict[str, Any], master_dark: Any = None) -> CosmeticTemplateDeviceContext:
    """Prepare a reusable device template using the anchor's allocation domain."""
    return CosmeticTemplateDeviceContext(anchor, config, master_dark)
