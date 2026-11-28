"""Read and apply PixInsight XNML coefficient data, without estimating LN models.

This independently written NumPy implementation follows the data contract in
PCL LocalNormalizationData and BicubicBSplineInterpolation (1.9.5 build 1706).
It is an interoperability layer, not an implementation of the LocalNormalization
process's PSF/background estimator. See docs/wbpp_local_normalization_parity.md.

Coordinates are zero-based *reference image* coordinates. Samples, biases and
offsets must use the units of the XNML source (normally normalized PI samples,
not raw FITS ADU). The application does not truncate or rescale its output.
"""

from __future__ import annotations

import base64
import binascii
import ctypes
import ctypes.util
from dataclasses import dataclass, fields, replace
from functools import lru_cache
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import zlib
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


class XNMLError(ValueError):
    """Malformed, incompatible, or unusable normalization data."""


class XNMLCodecUnavailableError(XNMLError):
    """A recognized compression codec needs an optional dependency."""


class InvalidNormalizationError(XNMLError):
    """An XNML marked invalid cannot normalize an image."""


_MAX_XML_BYTES = 64 * 1024 * 1024
_MAX_CHANNEL_BYTES = 256 * 1024 * 1024
_XNML_NAMESPACE = "http://www.pixinsight.com/xnml"


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _children(element: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in element if _tag(child) == name]


def _one(element: ET.Element, name: str, *, required: bool = True) -> ET.Element | None:
    matches = _children(element, name)
    if len(matches) > 1:
        raise XNMLError(f"duplicate {name} element")
    if not matches:
        if required:
            raise XNMLError(f"missing {name} element")
        return None
    return matches[0]


def _integer(element: ET.Element, name: str, *, minimum: int = 1) -> int:
    try:
        value = int(element.attrib[name])
    except (KeyError, ValueError) as exc:
        raise XNMLError(f"{_tag(element)} requires integer {name}") from exc
    if value < minimum:
        raise XNMLError(f"{_tag(element)} {name} must be >= {minimum}")
    return value


def _text(element: ET.Element | None) -> str:
    return "" if element is None else "".join(element.itertext()).strip()


def _vector(element: ET.Element) -> NDArray[np.float64]:
    try:
        values = np.asarray([float(v.strip()) for v in _text(element).split(",")], dtype=np.float64)
    except ValueError as exc:
        raise XNMLError(f"invalid {_tag(element)} numeric vector") from exc
    if not 1 <= values.size <= 256 or not np.isfinite(values).all():
        raise XNMLError(f"{_tag(element)} requires 1..256 finite components")
    return values


def _base64(element: ET.Element) -> bytes:
    try:
        return base64.b64decode("".join(_text(element).split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise XNMLError("invalid base64 channel data") from exc


def _lz4_block(data: bytes, expected: int) -> bytes:
    """Decode the raw LZ4 block format; XNML supplies the decompressed length."""
    output = bytearray()
    cursor = 0

    def length(initial: int) -> int:
        nonlocal cursor
        result = initial
        if initial == 15:
            while True:
                if cursor >= len(data):
                    raise XNMLError("truncated LZ4 length")
                extra = data[cursor]
                cursor += 1
                result += extra
                if result > expected:
                    raise XNMLError("LZ4 length exceeds channel size")
                if extra != 255:
                    break
        return result

    while cursor < len(data):
        token = data[cursor]
        cursor += 1
        literal_count = length(token >> 4)
        if cursor + literal_count > len(data) or len(output) + literal_count > expected:
            raise XNMLError("invalid LZ4 literal length")
        output.extend(data[cursor : cursor + literal_count])
        cursor += literal_count
        if cursor == len(data):
            break
        if cursor + 2 > len(data):
            raise XNMLError("truncated LZ4 match offset")
        distance = int.from_bytes(data[cursor : cursor + 2], "little")
        cursor += 2
        if distance == 0 or distance > len(output):
            raise XNMLError("invalid LZ4 match offset")
        match_count = length(token & 15) + 4
        if len(output) + match_count > expected:
            raise XNMLError("LZ4 match exceeds channel size")
        # Periodic extension also handles overlapping LZ4 matches.
        period = bytes(output[-distance:])
        repeats, tail = divmod(match_count, distance)
        output.extend(period * repeats)
        output.extend(period[:tail])
    if len(output) != expected:
        raise XNMLError(f"LZ4 size mismatch: expected {expected}, got {len(output)}")
    return bytes(output)


def _decompress(data: bytes, codec: str, expected: int) -> bytes:
    # PCL stores incompressible subblocks as raw bytes, even within compressed
    # channels. Do not pass such blocks through the codec.
    if len(data) == expected:
        return data
    if not data or len(data) > expected:
        raise XNMLError("invalid compressed subblock size")
    if codec in {"lz4", "lz4hc"}:
        return _lz4_block(data, expected)
    if codec == "zlib":
        try:
            decoder = zlib.decompressobj()
            result = decoder.decompress(data, expected + 1)
            if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                raise XNMLError("incomplete or oversized zlib subblock")
        except zlib.error as exc:
            raise XNMLError("invalid zlib subblock") from exc
    elif codec == "zstd":
        try:
            import zstandard
        except ImportError as exc:
            raise XNMLCodecUnavailableError(
                "XNML zstd data requires the optional zstandard package"
            ) from exc
        try:
            result = zstandard.ZstdDecompressor().decompress(data, max_output_size=expected)
        except zstandard.ZstdError as exc:
            raise XNMLError("invalid zstd subblock") from exc
    else:
        raise XNMLError(f"unsupported XNML compression codec: {codec}")
    if len(result) != expected:
        raise XNMLError(f"{codec} size mismatch: expected {expected}, got {len(result)}")
    return result


def _channel_bytes(element: ET.Element, max_bytes: int) -> bytes:
    compression = element.get("compression", "").strip().casefold()
    if not compression:
        result = _base64(element)
        if len(result) > max_bytes:
            raise XNMLError("channel data exceeds declared matrix size")
        return result
    codec = compression.removesuffix("+sh")
    if codec not in {"lz4", "lz4hc", "zlib", "zstd"}:
        raise XNMLError(f"unsupported XNML compression codec: {compression}")
    subblocks = _children(element, "Subblock")
    if not subblocks:
        raise XNMLError("compressed ChannelData requires Subblock elements")
    chunks: list[bytes] = []
    total = 0
    for block in subblocks:
        size = _integer(block, "uncompressedSize")
        total += size
        if total > max_bytes:
            raise XNMLError("subblocks exceed declared channel size")
        chunks.append(_decompress(_base64(block), codec, size))
    result = b"".join(chunks)
    if compression.endswith("+sh"):
        # PCL's XNML reader uses the destination Float32 matrix item size,
        # including the legacy Float64 input branch. Unshuffle *after* joining
        # subblocks: the byte planes can cross subblock boundaries.
        full = len(result) // 4 * 4
        result = (
            np.frombuffer(result[:full], dtype=np.uint8).reshape(4, -1).T.tobytes()
            + result[full:]
        )
    return result


def _matrix(element: ET.Element) -> NDArray[np.float32]:
    width = _integer(element, "width")
    height = _integer(element, "height")
    channels = _integer(element, "numberOfChannels")
    if channels > 256:
        raise XNMLError("normalization matrices support at most 256 channels")
    sample_format = element.get("sampleFormat", "Float32")
    if sample_format not in {"Float32", "Float64"}:
        raise XNMLError(f"unsupported sampleFormat: {sample_format}")
    samples = width * height
    max_bytes = samples * (8 if sample_format == "Float64" else 4)
    if max_bytes > _MAX_CHANNEL_BYTES or max_bytes * channels > _MAX_CHANNEL_BYTES:
        raise XNMLError("normalization matrices exceed supported memory size")
    encoded_channels = _children(element, "ChannelData")
    if len(encoded_channels) != channels:
        raise XNMLError("ChannelData count does not match numberOfChannels")
    result = np.empty((channels, height, width), dtype=np.float32)
    for index, encoded in enumerate(encoded_channels):
        raw = _channel_bytes(encoded, max_bytes)
        # This Float32-length fallback for sampleFormat=Float64 matches PCL's
        # legacy reader. All stored coefficients end up as Float32 in PCL.
        if len(raw) == samples * 4:
            dtype = "<f4"
        elif sample_format == "Float64" and len(raw) == samples * 8:
            dtype = "<f8"
        else:
            raise XNMLError(f"invalid {_tag(element)} channel byte count: {len(raw)}")
        with np.errstate(over="ignore", invalid="ignore"):
            result[index] = np.frombuffer(raw, dtype=dtype).reshape(height, width)
    if not np.isfinite(result).all():
        raise XNMLError("normalization coefficients must be finite Float32 values")
    return result


@lru_cache(maxsize=1)
def _fma_function():
    """Resolve correctly rounded scalar FMA for the numerical reference path."""
    if hasattr(math, "fma"):
        return math.fma
    library = ctypes.CDLL("ucrtbase" if os.name == "nt" else ctypes.util.find_library("m") or None)
    try:
        function = library.fma
    except AttributeError as exc:
        raise XNMLError("imageintegration arithmetic requires a system fused multiply-add function") from exc
    function.argtypes = (ctypes.c_double, ctypes.c_double, ctypes.c_double)
    function.restype = ctypes.c_double
    return function


def _fma_arrays(a: ArrayLike, b: ArrayLike, c: ArrayLike) -> NDArray[np.float64]:
    """Reference vector FMA; the separate CUDA implementation runs production tiles."""
    arrays = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (a, b, c)))
    function = _fma_function()
    values = np.fromiter((function(x, y, z) for x, y, z in zip(*(v.flat for v in arrays))),
                         dtype=np.float64, count=arrays[0].size)
    return values.reshape(arrays[0].shape)


def _spline_weights(
    fraction: NDArray[np.float64], *, arithmetic: str = "pcl_xy",
) -> NDArray[np.float64]:
    """Centered cardinal cubic B-spline kernel at four neighboring nodes."""
    distances = np.abs(np.arange(-1, 3, dtype=np.float64) - fraction[..., None])
    if arithmetic == "imageintegration":
        # Preserve each product and the reciprocal multiplication observed in
        # native Float32 sample recovery probes. Algebraic rearrangements can
        # cross Float32 ties after interpolation.
        inside = (4 - (6 * distances) * distances
                  + ((3 * distances) * distances) * distances) * (1.0 / 6.0)
        outside_distance = np.maximum(2 - distances, 0)
        outside = (outside_distance * outside_distance) * outside_distance * (1.0 / 6.0)
        return np.where(distances < 1, inside, outside)
    inside = (4 - 6 * distances**2 + 3 * distances**3) / 6
    outside = np.maximum(2 - distances, 0) ** 3 / 6
    return np.where(distances < 1, inside, outside)


def _axis_neighbors(
    coordinate: NDArray[np.float64], count: int, *, horizontal: bool,
    arithmetic: str = "pcl_xy",
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    central = np.floor(coordinate).astype(np.int64)
    neighbors = np.clip(central[..., None] + np.arange(-1, 3), 0, count - 1)
    if horizontal:
        # PCL's default XY interpolator replicates rows but its rightmost
        # horizontal neighborhood reflects the fourth sample one column back.
        neighbors[..., 3] = np.where(central == count - 1, max(0, count - 2), neighbors[..., 3])
    return neighbors, _spline_weights(coordinate - central, arithmetic=arithmetic)


@dataclass(frozen=True, slots=True)
class WBPPNormalizationData:
    """Decoded coefficient data. Matrix axes are (channel, row, column)."""

    reference_width: int
    reference_height: int
    scale: int | None
    data_version: int
    valid: bool
    scaling: NDArray[np.float32] | None
    zero_offset: NDArray[np.float32] | None
    bias: NDArray[np.float64] | None
    global_scale: NDArray[np.float64] | None = None
    global_reference_location: NDArray[np.float64] | None = None
    global_target_location: NDArray[np.float64] | None = None
    relative_scale_factors: NDArray[np.float64] | None = None
    reference_image: str = ""
    target_image: str = ""
    creation_time: str = ""
    source_path: str | None = None
    declared_channels: int | None = None

    @property
    def channels(self) -> int:
        return self.scaling.shape[0] if self.scaling is not None else self.declared_channels or 0

    @property
    def has_global_normalization(self) -> bool:
        return self.global_scale is not None

    def _require_valid(self, channel: int) -> None:
        if not self.valid or self.scaling is None or self.zero_offset is None or self.bias is None:
            raise InvalidNormalizationError("XNML is invalid or contains no usable coefficient data")
        if not isinstance(channel, (int, np.integer)) or not 0 <= channel < self.channels:
            raise XNMLError(f"channel must be in [0, {self.channels})")

    def coefficients(
        self, x: ArrayLike, y: ArrayLike, *, channel: int = 0, arithmetic: str = "pcl_xy",
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Interpolate local A and B at broadcastable reference coordinates.

        No global transform or bias is folded into the returned coefficients.
        RelativeScaleFactors is metadata; PCL does not apply it here or a second
        time during normalization. Pixel-center coordinates are integer valued;
        fractional positions are also accepted for model inspection.
        """
        self._require_valid(channel)
        if arithmetic not in {"pcl_xy", "imageintegration"}:
            raise XNMLError("arithmetic must be pcl_xy or imageintegration")
        x_values, y_values = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        )
        if (
            not np.isfinite(x_values).all()
            or not np.isfinite(y_values).all()
            or np.any(x_values < 0)
            or np.any(x_values >= self.reference_width)
            or np.any(y_values < 0)
            or np.any(y_values >= self.reference_height)
        ):
            raise XNMLError("coordinates must be finite and inside the reference geometry")
        assert self.scaling is not None and self.zero_offset is not None
        _, matrix_height, matrix_width = self.scaling.shape
        xi, xw = _axis_neighbors(
            x_values * (matrix_width / self.reference_width), matrix_width, horizontal=True,
            arithmetic=arithmetic,
        )
        if arithmetic == "imageintegration":
            # Evaluate the vertical coefficient vector once for each distinct
            # row coordinate; this also bounds scalar reference FMA overhead.
            unique_y, inverse = np.unique(y_values, return_inverse=True)
            inverse = inverse.reshape(y_values.shape)
            yi, yw = _axis_neighbors(
                unique_y * (matrix_height / self.reference_height), matrix_height,
                horizontal=False, arithmetic=arithmetic,
            )
            outputs = []
            for matrix in (self.scaling[channel], self.zero_offset[channel]):
                vertical = matrix[yi[:, 0], :] * yw[:, 0, None]
                for row in range(1, 4):
                    vertical = _fma_arrays(matrix[yi[:, row], :], yw[:, row, None], vertical)
                terms = [vertical[inverse, xi[..., col]] * xw[..., col] for col in range(4)]
                outputs.append(((terms[3] + terms[2]) + terms[1]) + terms[0])
            return outputs[0], outputs[1]
        yi, yw = _axis_neighbors(
            y_values * (matrix_height / self.reference_height), matrix_height, horizontal=False
        )
        outputs = []
        for matrix in (self.scaling[channel], self.zero_offset[channel]):
            interpolated = np.zeros(x_values.shape, dtype=np.float64)
            for row in range(4):
                horizontal = np.zeros(x_values.shape, dtype=np.float64)
                for col in range(4):
                    horizontal += matrix[yi[..., row], xi[..., col]] * xw[..., col]
                interpolated += horizontal * yw[..., row]
            outputs.append(interpolated)
        return outputs[0], outputs[1]

    def normalize_samples(
        self, values: ArrayLike, x: ArrayLike, y: ArrayLike, *, channel: int = 0,
        arithmetic: str = "pcl_xy",
    ) -> NDArray[np.float64]:
        """Apply local bias/A/B, then optional global target/scale/reference.

        NaN and infinity propagate from the input; range clipping is the
        integration/output caller's policy and is deliberately separate.
        """
        a, b = self.coefficients(x, y, channel=channel, arithmetic=arithmetic)
        assert self.bias is not None
        adjusted = np.asarray(values, dtype=np.float64) - self.bias[channel]
        if arithmetic == "imageintegration":
            if self.global_scale is not None:
                assert self.global_target_location is not None
                assert self.global_reference_location is not None
                # Native II folds global normalization into the local affine
                # coefficients. Normalizing locally first changes rounding at
                # cancellation boundaries (native bias_global recovery probe).
                a = a * self.global_scale[channel]
                b = _fma_arrays(b - self.global_target_location[channel],
                                self.global_scale[channel], self.global_reference_location[channel])
            return _fma_arrays(a, adjusted, b)
        result = a * adjusted + b
        if self.global_scale is not None:
            assert self.global_target_location is not None
            assert self.global_reference_location is not None
            result = (result - self.global_target_location[channel]) * self.global_scale[channel]
            result += self.global_reference_location[channel]
        return np.asarray(result, dtype=np.float64)

    def apply(
        self,
        image: ArrayLike,
        *,
        origin: tuple[int, int] = (0, 0),
        channel: int = 0,
        channel_axis: int | None = None,
        rows_per_chunk: int = 32,
        dtype: np.typing.DTypeLike = np.float64,
        arithmetic: str = "pcl_xy",
    ) -> NDArray:
        """Normalize a full image or rectangular tile using bounded row chunks.

        For a 2-D image choose its coefficient channel with ``channel``. For
        multichannel input explicitly set ``channel_axis`` (0 or -1 are usual);
        the channel count must match XNML. ``origin`` is (x, y) in the reference
        image, never the raw or cropped input's unrelated coordinate system.
        """
        self._require_valid(channel)
        if arithmetic not in {"pcl_xy", "imageintegration"}:
            raise XNMLError("arithmetic must be pcl_xy or imageintegration")
        if (
            not isinstance(rows_per_chunk, (int, np.integer))
            or rows_per_chunk < 1
            or len(origin) != 2
            or any(not isinstance(v, (int, np.integer)) for v in origin)
        ):
            raise XNMLError("origin and rows_per_chunk require integer pixel coordinates/sizes")
        output_dtype = np.dtype(dtype)
        if output_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise XNMLError("normalization output dtype must be float32 or float64")
        source = np.asarray(image)
        if channel_axis is None:
            if source.ndim != 2:
                raise XNMLError("2-D image required unless channel_axis is specified")
            planes = source[None, ...]
            channels = [channel]
        else:
            if source.ndim != 3 or channel != 0:
                raise XNMLError("multichannel input requires 3-D data and channel=0")
            if not isinstance(channel_axis, (int, np.integer)) or not -3 <= channel_axis < 3:
                raise XNMLError("channel_axis must identify a dimension of the 3-D input")
            planes = np.moveaxis(source, channel_axis, 0)
            if planes.shape[0] != self.channels:
                raise XNMLError("input channel count does not match XNML")
            channels = list(range(self.channels))
        height, width = planes.shape[-2:]
        x0, y0 = origin
        if (
            width < 1 or height < 1 or x0 < 0 or y0 < 0
            or x0 + width > self.reference_width or y0 + height > self.reference_height
        ):
            raise XNMLError("input rectangle must fit inside the reference geometry")
        result = np.empty(planes.shape, dtype=output_dtype)
        xs = np.arange(x0, x0 + width, dtype=np.float64)[None, :]
        for plane, coefficient_channel in enumerate(channels):
            for y_start in range(0, height, rows_per_chunk):
                y_stop = min(height, y_start + rows_per_chunk)
                ys = np.arange(y0 + y_start, y0 + y_stop, dtype=np.float64)[:, None]
                result[plane, y_start:y_stop] = self.normalize_samples(
                    planes[plane, y_start:y_stop], xs, ys, channel=coefficient_channel,
                    arithmetic=arithmetic,
                )
        return result[0] if channel_axis is None else np.moveaxis(result, 0, channel_axis)


@dataclass(frozen=True, slots=True)
class WBPPDeviceNormalizationData:
    """Public device coefficient buffers with the same scalar model contract.

    Consumers borrow these buffers through the global job store. Replacing
    fields with store handles preserves metadata and permits eviction; callers
    supply a replaced model with acquired DeviceTensors during GPU operations.
    Export explicitly materializes only the small coefficient matrices.
    """

    reference_width: int
    reference_height: int
    scale: int | None
    data_version: int
    valid: bool
    scaling: Any | None
    zero_offset: Any | None
    bias: NDArray[np.float64] | None
    global_scale: NDArray[np.float64] | None = None
    global_reference_location: NDArray[np.float64] | None = None
    global_target_location: NDArray[np.float64] | None = None
    relative_scale_factors: NDArray[np.float64] | None = None
    reference_image: str = ""
    target_image: str = ""
    creation_time: str = ""
    source_path: str | None = None
    declared_channels: int | None = None

    def __post_init__(self):
        for name in ("bias", "global_scale", "global_reference_location",
                     "global_target_location", "relative_scale_factors"):
            value = getattr(self, name)
            if value is not None:
                scalar_vector = np.array(value, dtype=np.float64, copy=True, order="C")
                if scalar_vector.ndim != 1 or not 1 <= scalar_vector.size <= 256 or not np.isfinite(scalar_vector).all():
                    raise XNMLError("device normalization metadata requires 1..256 finite scalar components")
                scalar_vector.setflags(write=False)
                object.__setattr__(self, name, scalar_vector)

    @property
    def channels(self) -> int:
        if self.scaling is None:
            return self.declared_channels or 0
        shape = getattr(self.scaling, "shape", None)
        return (self.scaling.spec.shape if shape is None else shape)[0]

    @property
    def has_global_normalization(self) -> bool:
        return self.global_scale is not None

    def _require_valid(self, channel: int) -> None:
        if not self.valid or self.scaling is None or self.zero_offset is None or self.bias is None:
            raise InvalidNormalizationError("XNML is invalid or contains no usable coefficient data")
        if isinstance(channel, (bool, np.bool_)) or not isinstance(channel, (int, np.integer)) or not 0 <= channel < self.channels:
            raise XNMLError(f"channel must be in [0, {self.channels})")

    def device_tensors(self) -> dict[str, Any]:
        return {name: value for name in ("scaling", "zero_offset")
                if (value := getattr(self, name)) is not None}

    def with_device_tensors(self, tensors: dict[str, Any]):
        if set(tensors) - {"scaling", "zero_offset"}:
            raise ValueError("unknown device normalization buffer")
        return replace(self, **tensors)

    def materialize(self, transfer_context) -> WBPPNormalizationData:
        values = {field.name: getattr(self, field.name) for field in fields(WBPPNormalizationData)}
        for name, tensor in self.device_tensors().items():
            values[name] = transfer_context.download(tensor)
            values[name].setflags(write=False)
        return WBPPNormalizationData(**values)


def parse_xnml(xml: str | bytes, *, source_path: str | None = None) -> WBPPNormalizationData:
    """Decode an XNML 1.0 document. Invalid-tagged files remain inspectable.

    Coefficients are stored in Float32 as in PCL; interpolation and application
    accumulate in Float64. No paths named inside XML are opened automatically.
    """
    raw = xml.encode("utf-8") if isinstance(xml, str) else xml
    if len(raw) > _MAX_XML_BYTES:
        raise XNMLError("XNML document exceeds supported size")
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        raise XNMLError("XNML documents cannot contain DTD or entity declarations")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise XNMLError(f"invalid XNML XML: {exc}") from exc
    if root.tag not in {"xnml", f"{{{_XNML_NAMESPACE}}}xnml"} or root.get("version") != "1.0":
        raise XNMLError("expected an XNML version 1.0 document")
    valid_text = root.get("valid", "true").strip().casefold()
    if valid_text not in {"true", "false", "1", "0"}:
        raise XNMLError("valid must be true or false")
    valid = valid_text in {"true", "1"}
    geometry = _one(root, "ReferenceGeometry")
    assert geometry is not None
    width = _integer(geometry, "width")
    height = _integer(geometry, "height")
    declared_channels = (
        _integer(geometry, "numberOfChannels") if "numberOfChannels" in geometry.attrib else None
    )
    local = _one(root, "LocalNormalization", required=valid)
    scale = _integer(local, "scale", minimum=16) if local is not None else None
    try:
        data_version = int(local.get("version", "0")) if local is not None else 0
    except ValueError as exc:
        raise XNMLError("LocalNormalization version must be an integer") from exc
    relative_element = _one(root, "RelativeScaleFactors", required=False)
    relative = _vector(relative_element) if relative_element is not None else None
    common = dict(
        reference_width=width,
        reference_height=height,
        scale=scale,
        data_version=data_version,
        valid=valid,
        relative_scale_factors=relative,
        reference_image=_text(_one(root, "ReferenceImage", required=False)),
        target_image=_text(_one(root, "TargetImage", required=False)),
        creation_time=_text(_one(root, "CreationTime", required=False)),
        source_path=source_path,
        declared_channels=declared_channels,
    )
    if not valid:
        return WBPPNormalizationData(**common, scaling=None, zero_offset=None, bias=None)
    assert local is not None and scale is not None
    scale_element = _one(local, "Scale")
    offset_element = _one(local, "ZeroOffset")
    assert scale_element is not None and offset_element is not None
    a, b = _matrix(scale_element), _matrix(offset_element)
    if a.shape != b.shape:
        raise XNMLError("Scale and ZeroOffset matrix geometries differ")
    channels, matrix_height, matrix_width = a.shape
    if width < max(scale, matrix_width) or height < max(scale, matrix_height):
        raise XNMLError("reference geometry is smaller than the scale or coefficient matrix")
    if declared_channels is not None and declared_channels != channels:
        raise XNMLError("ReferenceGeometry channel count differs from coefficient matrices")
    bias_element = _one(local, "Bias", required=False)
    bias = _vector(bias_element) if bias_element is not None else np.zeros(channels, dtype=np.float64)
    global_element = _one(root, "GlobalNormalization", required=False)
    global_values: dict[str, NDArray[np.float64]] = {}
    if global_element is not None:
        for xml_name, field in (
            ("Scale", "global_scale"),
            ("ReferenceLocation", "global_reference_location"),
            ("TargetLocation", "global_target_location"),
        ):
            element = _one(global_element, xml_name)
            assert element is not None
            global_values[field] = _vector(element)
    for vector in [bias, relative, *global_values.values()]:
        if vector is not None and vector.size != channels:
            raise XNMLError("normalization vector length does not match coefficient channels")
    for array in [a, b, bias, relative, *global_values.values()]:
        if array is not None:
            array.setflags(write=False)
    return WBPPNormalizationData(**common, scaling=a, zero_offset=b, bias=bias, **global_values)


def read_xnml(path: str | Path) -> WBPPNormalizationData:
    """Read a local XNML file; referenced image paths are metadata only."""
    source = Path(path)
    if source.stat().st_size > _MAX_XML_BYTES:
        raise XNMLError("XNML document exceeds supported size")
    return parse_xnml(source.read_bytes(), source_path=str(source.resolve()))


def apply_xnml_normalization(
    image: ArrayLike, data: WBPPNormalizationData | str | Path, **kwargs
) -> NDArray:
    """Convenience wrapper around :meth:`WBPPNormalizationData.apply`."""
    normalization = data if isinstance(data, WBPPNormalizationData) else read_xnml(data)
    return normalization.apply(image, **kwargs)
