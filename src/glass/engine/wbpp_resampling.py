"""Independent reference for PCL 2.11 Lanczos-3 and injected homographies.

This module does not detect stars, estimate transforms, or implement distortion
splines. It applies a supplied transform and uses the documented moment-corrected
Lanczos filter. See docs/wbpp_resampling_parity.md for evidence and limitations.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

__all__ = [
    "HomographyAlignment",
    "interpolate_lanczos3",
    "lanczos3_weights",
    "read_xdrz_alignment",
    "resample_homography",
]

_OFFSETS = np.arange(-2, 4, dtype=np.int64)
_LUT_INTERVALS = 4096


@lru_cache(maxsize=1)
def _fma_function():
    """Get correctly rounded FMA without requiring Python 3.13 or a compiler."""
    if hasattr(math, "fma"):
        return np.frompyfunc(math.fma, 3, 1)
    import ctypes
    import ctypes.util
    import sys

    library = "ucrtbase" if sys.platform == "win32" else ctypes.util.find_library("m")
    try:
        function = ctypes.CDLL(library).fma
    except (OSError, AttributeError) as exc:
        raise RuntimeError("homography parity requires a C99 fma implementation") from exc
    function.argtypes = [ctypes.c_double] * 3
    function.restype = ctypes.c_double
    return np.frompyfunc(function, 3, 1)


def _fma(a, b, c):
    return np.asarray(_fma_function()(a, b, c), dtype=np.float64)


def _corrected_weights(phase: np.ndarray) -> np.ndarray:
    """Minimum affine adjustment enforcing sum(w)=1 and sum(w*offset)=phase."""
    displacement = _OFFSETS - phase[..., None]
    distance = np.abs(displacement)
    angle = np.pi * distance
    sinc = np.ones_like(angle)
    np.divide(np.sin(angle), angle, out=sinc, where=angle > 1e-7)
    window = np.ones_like(angle)
    np.divide(np.sin(angle / 3), angle / 3, out=window, where=angle / 3 > 1e-7)
    weights = np.where(distance < 3, sinc * window, 0)
    # The two constraints are a 2-by-2 least-norm projection onto an affine
    # correction in displacement. Six taps give a strictly positive determinant.
    t_sum = np.sum(displacement, axis=-1)
    t_squared_sum = np.sum(displacement * displacement, axis=-1)
    weight_deficit = 1 - np.sum(weights, axis=-1)
    moment_deficit = -np.sum(weights * displacement, axis=-1)
    determinant = 6 * t_squared_sum - t_sum * t_sum
    constant = (weight_deficit * t_squared_sum - moment_deficit * t_sum) / determinant
    slope = (6 * moment_deficit - t_sum * weight_deficit) / determinant
    return weights + constant[..., None] + slope[..., None] * displacement


@lru_cache(maxsize=1)
def _real_lut() -> np.ndarray:
    result = _corrected_weights(np.arange(_LUT_INTERVALS + 1) / _LUT_INTERVALS)
    result.setflags(write=False)
    return result


def lanczos3_weights(phase, *, use_lut: bool = True) -> np.ndarray:
    """Return six moment-corrected weights for phases in [0,1].

    The final dimension represents integer offsets [-2,-1,0,1,2,3]. Float32
    PCL interpolation uses a linearly interpolated 4097-node float64 table.
    """
    phase = np.asarray(phase, dtype=np.float64)
    if np.any(~np.isfinite(phase)) or np.any((phase < 0) | (phase > 1)):
        raise ValueError("Lanczos phases must be finite and in [0, 1]")
    if not use_lut:
        return _corrected_weights(phase)
    position = phase * _LUT_INTERVALS
    index = np.minimum(position.astype(np.int64), _LUT_INTERVALS - 1)
    fraction = position - index
    table = _real_lut()
    return table[index] + fraction[..., None] * (table[index + 1] - table[index])


def _mirror_indices(index: np.ndarray, size: int) -> np.ndarray:
    """PCL's single border reflection, clipped for images smaller than the taps."""
    return np.clip(np.where(index < 0, -index, np.where(index >= size,
                   2 * size - 2 - index, index)), 0, size - 1)


def _source_image(image) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 2 or not all(image.shape):
        raise ValueError("expected a nonempty two-dimensional monochrome image")
    if image.dtype.kind != "f" or image.dtype.itemsize not in (4, 8):
        raise ValueError("image samples must be Float32 or Float64 in image units")
    return image


def interpolate_lanczos3(image, x, y, *, clamping_threshold: float = 0.3,
                         use_lut: bool | None = None) -> np.ndarray:
    """Evaluate continuous pixel-index coordinates inside the source image.

    Pixel (0,0) has coordinate (0,0); x < width and y < height are accepted.
    Mirroring applies to taps, not to out-of-image evaluation coordinates.
    Negative thresholds disable deringing; [0,1] enables PCL's nonlinear clamp.
    Accumulation and return values are float64, with no output-range clipping.
    """
    image = _source_image(image)
    if not np.isfinite(clamping_threshold) or clamping_threshold > 1:
        raise ValueError("clamping_threshold must be finite and <= 1")
    if use_lut is None:
        use_lut = image.dtype.itemsize == 4
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64),
                               np.asarray(y, dtype=np.float64))
    height, width = image.shape
    if np.any(~np.isfinite(x) | ~np.isfinite(y)) or np.any(
        (x < 0) | (x >= width) | (y < 0) | (y >= height)
    ):
        raise ValueError("interpolation coordinates must lie inside the source image")
    ix, iy = x.astype(np.int64), y.astype(np.int64)
    wx = lanczos3_weights(x - ix, use_lut=use_lut)
    wy = lanczos3_weights(y - iy, use_lut=use_lut)
    columns = _mirror_indices(ix[..., None] + _OFFSETS, width)
    rows = _mirror_indices(iy[..., None] + _OFFSETS, height)
    positive_sum = np.zeros(x.shape, dtype=np.float64)
    negative_sum = np.zeros_like(positive_sum)
    positive_weight = np.zeros_like(positive_sum)
    negative_weight = np.zeros_like(positive_sum)
    # Row-major sequential accumulation is significant at floating precision.
    # The sign is that of the weighted sample, including negative input samples.
    for row in range(6):
        for column in range(6):
            weight = wx[..., column] * wy[..., row]
            sample = image[rows[..., row], columns[..., column]].astype(np.float64)
            if np.any(~np.isfinite(sample)):
                raise ValueError("nonfinite source samples in interpolation support")
            value = sample * weight
            negative = value < 0
            positive_sum += np.where(negative, 0, value)
            negative_sum -= np.where(negative, value, 0)
            positive_weight += np.where(negative, 0, weight)
            negative_weight -= np.where(negative, weight, 0)
    empty = positive_sum == 0
    saturated = np.zeros_like(empty)
    if clamping_threshold >= 0:
        threshold = float(np.float32(clamping_threshold))
        ratio = np.divide(negative_sum, positive_sum, out=np.zeros_like(positive_sum),
                          where=~empty)
        saturated = ratio >= 1
        transition = (ratio > threshold) & ~saturated & ~empty
        factor = np.ones_like(ratio)
        if threshold < 1:
            factor[transition] -= ((ratio[transition] - threshold) / (1 - threshold)) ** 2
        negative_sum *= factor
        negative_weight *= factor
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (positive_sum - negative_sum) / (positive_weight - negative_weight)
        if clamping_threshold >= 0:
            result = np.where(saturated, positive_sum / positive_weight, result)
            result = np.where(empty, 0, result)
    return result


@dataclass(frozen=True, slots=True)
class HomographyAlignment:
    """XDRZ homography from reference coordinates to source coordinates.

    The matrix acts directly on zero-based pixel indices. ``alignment_origin``
    is retained as drizzle metadata; it is NOT a pre/post resampling offset.
    This distinction is verified against real StarAlignment Float32 outputs.
    """

    matrix: np.ndarray
    reference_width: int
    reference_height: int
    alignment_origin: tuple[float, float] = (0.5, 0.5)
    source_image: str | None = None
    alignment_target_image: str | None = None

    def __post_init__(self):
        matrix = np.array(self.matrix, dtype=np.float64, copy=True)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError("alignment matrix must be a finite 3-by-3 homography")
        if np.linalg.matrix_rank(matrix) != 3:
            raise ValueError("alignment matrix must be invertible")
        if self.reference_width <= 0 or self.reference_height <= 0:
            raise ValueError("reference geometry must be positive")
        origin = tuple(float(x) for x in self.alignment_origin)
        if len(origin) != 2 or not all(np.isfinite(origin)):
            raise ValueError("alignment_origin must contain two finite coordinates")
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "alignment_origin", origin)

    def source_coordinates(self, x, y, *, fused: bool = True
                           ) -> tuple[np.ndarray, np.ndarray]:
        """Map output indices with PCL's nested, explicitly ordered FMA.

        ``fused=False`` models builds without PCL's FMA hardware flag. Modern
        tested Windows StarAlignment output agrees with the fused path.
        """
        x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64),
                                   np.asarray(y, dtype=np.float64))
        h = self.matrix
        def component(row):
            if fused:
                return _fma(h[row, 0], x, _fma(h[row, 1], y, h[row, 2]))
            return h[row, 0] * x + (h[row, 1] * y + h[row, 2])

        denominator = component(2)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = component(0) / denominator
            v = component(1) / denominator
        return u, v


def read_xdrz_alignment(path: str | Path) -> HomographyAlignment:
    """Read projective alignment only; reject additional distortion transforms."""
    root = ET.parse(path).getroot()
    if root.tag.rsplit("}", 1)[-1] != "xdrz" or root.get("version") not in ("1.0", "1.1"):
        raise ValueError("expected XDRZ version 1.0 or 1.1")
    fields = {element.tag.rsplit("}", 1)[-1]: element for element in root}
    if any("spline" in name.lower() for name in fields):
        raise NotImplementedError("XDRZ distortion splines are not supported")
    try:
        geometry = fields["ReferenceGeometry"]
        matrix = np.asarray([float(v) for v in fields["AlignmentMatrix"].text.split(",")])
        matrix = matrix.reshape(3, 3)
        origin = fields.get("AlignmentOrigin")
        return HomographyAlignment(
            matrix, int(geometry.attrib["width"]), int(geometry.attrib["height"]),
            (float(origin.get("x")), float(origin.get("y"))) if origin is not None
            else (0.5, 0.5),
            fields["SourceImage"].text if "SourceImage" in fields else None,
            fields["AlignmentTargetImage"].text if "AlignmentTargetImage" in fields else None,
        )
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError(f"invalid XDRZ homography: {exc}") from exc


def resample_homography(image, alignment: HomographyAlignment, *,
                        output_origin: tuple[int, int] = (0, 0),
                        output_shape: tuple[int, int] | None = None,
                        clamping_threshold: float = 0.3, use_lut: bool | None = None,
                        fill_value: float = 0, rows_per_chunk: int = 32,
                        clip_output: bool = True, fused_coordinates: bool = True,
                        dtype=None) -> np.ndarray:
    """Apply a supplied registration, optionally to a reference-coordinate crop.

    Coordinates outside the source image or at a projective singularity are
    filled. Interpolated samples are clipped to [0,1] by default, as observed in
    StarAlignment output; ``clip_output=False`` returns the unbounded convolution.
    No pedestal adjustment or intensity rescaling is performed. ``output_origin``
    is (x,y); ``output_shape`` is (height,width).
    """
    image = _source_image(image)
    if not np.isfinite(clamping_threshold) or clamping_threshold > 1:
        raise ValueError("clamping_threshold must be finite and <= 1")
    if not np.isfinite(fill_value):
        raise ValueError("fill_value must be finite")
    if output_shape is None:
        output_shape = (alignment.reference_height, alignment.reference_width)
    height, width = output_shape
    x0, y0 = output_origin
    if any(int(v) != v for v in (height, width, x0, y0, rows_per_chunk)):
        raise ValueError("output geometry and rows_per_chunk must be integers")
    if height <= 0 or width <= 0 or rows_per_chunk <= 0 or x0 < 0 or y0 < 0:
        raise ValueError("invalid output geometry or chunk size")
    if x0 + width > alignment.reference_width or y0 + height > alignment.reference_height:
        raise ValueError("output crop exceeds reference geometry")
    height, width, x0, y0, rows_per_chunk = map(int, (height, width, x0, y0, rows_per_chunk))
    dtype = np.dtype(image.dtype if dtype is None else dtype)
    if dtype.kind != "f" or dtype.itemsize not in (4, 8):
        raise ValueError("output dtype must be Float32 or Float64")
    result = np.full((height, width), fill_value, dtype=dtype)
    for row in range(0, height, rows_per_chunk):
        stop = min(row + rows_per_chunk, height)
        y, x = np.mgrid[y0 + row:y0 + stop, x0:x0 + width]
        u, v = alignment.source_coordinates(x, y, fused=fused_coordinates)
        inside = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (v >= 0)
        inside &= (u < image.shape[1]) & (v < image.shape[0])
        tile = result[row:stop]
        samples = interpolate_lanczos3(image, u[inside], v[inside],
                                       clamping_threshold=clamping_threshold, use_lut=use_lut)
        tile[inside] = np.clip(samples, 0, 1) if clip_output else samples
    return result
