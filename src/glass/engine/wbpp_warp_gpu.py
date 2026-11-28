"""Independent CUDA Lanczos-3 resampling of an explicitly supplied homography.

No PixInsight installation is required at runtime. Image statistics, projective
coordinates, filtering, source-domain masks and clipping execute on the device;
the host only validates the contract, prepares filter constants and transfers data.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend
from glass.engine.wbpp_measurement_gpu import _is_device_tensor
from glass.engine.wbpp_resampling import HomographyAlignment

__all__ = ["WarpResult", "backend_status", "warp", "warp_coordinates", "warp_uint16", "warp_coordinates_uint16",
           "interpolate_coordinate_grid", "INTERPOLATION_MODES"]

INTERPOLATION_MODES = {
    0: "NearestNeighbor", 1: "Bilinear", 2: "BicubicSpline", 3: "BicubicBSpline",
    4: "Lanczos3", 5: "Lanczos4", 6: "Lanczos5", 7: "MitchellNetravali",
    8: "CatmullRom", 9: "CubicBSplineFilter", 10: "Auto",
}


@dataclass(frozen=True)
class WarpResult:
    pixels: Any
    valid: Any
    audit: dict[str, Any]


def backend_status() -> dict[str, Any]:
    """Report the actual extension capability; an older extension is unavailable."""
    try:
        native = _backend()
        supported = bool(getattr(native, "cuda_homography_warp", False))
        return {
            "available": supported,
            "actual_backend": "cuda" if supported else None,
            "cpu_fallback": False,
            "module_path": native.__file__,
            "device": dict(native.device_info()),
            "arithmetic": getattr(native, "warp_arithmetic", None),
            "interpolation_modes": bool(getattr(native, "cuda_warp_interpolation_modes", False)),
            "coordinate_maps": bool(getattr(native, "cuda_warp_coordinate_maps", False)),
            "uint16_source": bool(getattr(native, "cuda_warp_uint16", False)),
            "coordinate_grid": bool(getattr(native, "cuda_warp_coordinate_grid", False)),
            "coordinate_grid_points": bool(getattr(native, "cuda_warp_coordinate_grid_points", False)),
        }
    except (CUDAUnavailableError, RuntimeError) as exc:
        return {"available": False, "cpu_fallback": False, "error": str(exc)}


def _pair(value, name: str, *, positive: bool) -> tuple[int, int]:
    try:
        values = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must contain two integers") from exc
    if len(values) != 2 or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
        or v < int(positive) or v >= 2**30 for v in values
    ):
        raise ValueError(f"{name} must contain two {'positive' if positive else 'nonnegative'} integers below 2^30")
    return int(values[0]), int(values[1])


def _scalar(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real scalar") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real scalar")
    return result


def warp_device_requirements(source_shape, *, reference_shape=None, output_shape=None,
                             source_dtype=np.float32, output_dtype=None,
                             use_lut=True, pixel_interpolation=4) -> dict[str, Any]:
    """Geometry-only reservation bound; preserves complete-reference-row pairing."""
    source = _pair(source_shape, "source shape", positive=True)
    reference = _pair(source if reference_shape is None else reference_shape, "reference shape", positive=True)
    output = _pair(reference if output_shape is None else output_shape, "output shape", positive=True)
    input_dtype = np.dtype(source_dtype)
    if input_dtype not in (np.dtype(np.float32), np.dtype(np.float64), np.dtype(np.uint16)):
        raise ValueError("warp source dtype must be Float32, Float64 or UInt16")
    result_dtype = np.dtype(np.float32 if input_dtype == np.dtype(np.uint16) else input_dtype) if output_dtype is None else np.dtype(output_dtype)
    if result_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("warp output dtype must be Float32 or Float64")
    if isinstance(pixel_interpolation, (bool, np.bool_)) or pixel_interpolation not in INTERPOLATION_MODES:
        raise ValueError("pixel_interpolation must be in [0,10]")
    n = math.prod(output)
    integer = input_dtype == np.dtype(np.uint16)
    # Auto may resolve to Lanczos3; a maximum table also covers explicit 4/5.
    lanczos = pixel_interpolation in (4, 5, 6, 10)
    order = 5 if pixel_interpolation == 10 else pixel_interpolation - 1
    table = ((order * 65535 + 1) * 4 if integer else 2 * order * 4097 * 8) if lanczos else (0 if integer else 6 * 4097 * 8)
    row_pairs = reference[1] * output[0] if not integer and use_lut and lanczos else 1
    return {"outputs": {"pixels": {"shape": output, "dtype": result_dtype.name, "nbytes": n * result_dtype.itemsize},
                        "valid": {"shape": output, "dtype": "uint8", "nbytes": n}},
            "output_bytes": n * (result_dtype.itemsize + 1),
            "workspace_bytes": table + row_pairs + 48, "compute_stream": "default"}


def coordinate_grid_device_requirements(node_shape, output_shape) -> dict[str, Any]:
    nodes = tuple(node_shape)
    output = _pair(output_shape, "output shape", positive=True)
    if len(nodes) != 3 or nodes[2] != 2 or min(nodes[:2]) < 2:
        raise ValueError("coordinate nodes require rows>=2,columns>=2,2")
    nbytes = math.prod(output) * 16
    return {"outputs": {"coordinates": {"shape": (*output, 2), "dtype": "float64", "nbytes": nbytes}},
            "output_bytes": nbytes, "workspace_bytes": (nodes[0] + 4) * (nodes[1] + 4) * 16 + 4,
            "compute_stream": "default"}


def warp(
    image,
    homography,
    *,
    output_shape=None,
    output_origin=(0, 0),
    reference_shape=None,
    clamping_threshold=0.3,
    fill_value=0,
    clip_output=True,
    use_lut=None,
    dtype=None,
    pixel_interpolation=4,
    filter_radius=None,
    _coordinate_map=None,
    _source_uint16=False,
    workspace_bytes=None,
) -> WarpResult:
    """Warp a monochrome Float32/Float64 image entirely on CUDA.

    ``homography`` is either a finite invertible 3×3 matrix or a
    :class:`HomographyAlignment`. It maps zero-based integer output/reference
    pixel coordinates directly to source coordinates. No inversion, matrix
    renormalization, or half-pixel shift is applied. Shape pairs are (height,
    width); ``output_origin`` is (x,y). Crops must fit ``reference_shape``.

    LUT4096 interpolation is the default for Float32; direct Lanczos is the
    default for Float64. Native bit identity is validated for the Float32 LUT
    profile on the documented oracle corpus, not promised for every compiler,
    device, interpolation choice, or image. Invalid source-domain coordinates
    receive ``fill_value`` and valid=False. Nonfinite source samples are rejected
    by device validation, including samples outside the evaluated support.
    """
    device = _is_device_tensor(image)
    source = image if device else np.asarray(image)
    if len(source.shape) != 2 or not all(source.shape):
        raise ValueError("warp requires a nonempty two-dimensional monochrome image")
    if _source_uint16 and (source.dtype.kind != "u" or source.dtype.itemsize != 2):
        raise ValueError("integer warp image samples must be original UInt16 codes")
    if not _source_uint16 and (source.dtype.kind != "f" or source.dtype.itemsize not in (4, 8)):
        raise ValueError("warp image samples must be Float32 or Float64 in image units")
    _pair(source.shape, "source shape", positive=True)
    source_dtype = np.dtype(np.uint16 if _source_uint16 else np.float32 if source.dtype.itemsize == 4 else np.float64)
    if not device:
        source = np.ascontiguousarray(source, dtype=source_dtype)
    output_dtype = (np.dtype(np.float32) if _source_uint16 else source_dtype) if dtype is None else np.dtype(dtype)
    if output_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("warp output dtype must be Float32 or Float64")
    if isinstance(homography, HomographyAlignment):
        default_shape = (homography.reference_height, homography.reference_width)
        matrix = homography.matrix
        if reference_shape is not None and _pair(reference_shape, "reference shape", positive=True) != default_shape:
            raise ValueError("reference shape must agree with HomographyAlignment")
    else:
        default_shape = source.shape
        matrix = homography
    reference = _pair(default_shape if reference_shape is None else reference_shape,
                      "reference shape", positive=True)
    shape = _pair(reference if output_shape is None else output_shape, "output shape", positive=True)
    origin = _pair(output_origin, "output origin", positive=False)
    if origin[0] + shape[1] > reference[1] or origin[1] + shape[0] > reference[0]:
        raise ValueError("warp output crop exceeds the reference geometry")
    # Only nine user-supplied matrix constants are inspected on the host.
    try:
        if np.iscomplexobj(matrix):
            raise ValueError("homography constants must be real")
        matrix = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("homography must be a finite invertible 3 by 3 matrix") from exc
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError("homography must be a finite invertible 3 by 3 matrix")
    matrix = np.ascontiguousarray(matrix)
    threshold = _scalar(clamping_threshold, "clamping threshold")
    if not -1 <= threshold <= 1:
        raise ValueError("clamping threshold must be in [-1,1]")
    fill = _scalar(fill_value, "fill value")
    if abs(fill) > float(np.finfo(output_dtype).max):
        raise ValueError("fill value is not representable in the output dtype")
    if not isinstance(clip_output, (bool, np.bool_)):
        raise ValueError("clip_output must be boolean")
    if use_lut is not None and not isinstance(use_lut, (bool, np.bool_)):
        raise ValueError("use_lut must be boolean or None")
    lut = _source_uint16 or (source_dtype == np.dtype(np.float32) if use_lut is None else bool(use_lut))
    if _source_uint16 and (not clip_output or use_lut is False or output_dtype != np.dtype(np.float32)):
        raise ValueError("integer source warp requires source clipping, integer LUTs and Float32 output")
    if isinstance(pixel_interpolation, (bool, np.bool_)) or not isinstance(pixel_interpolation, (int, np.integer)) or pixel_interpolation not in INTERPOLATION_MODES:
        raise ValueError("pixel_interpolation must be a StarAlignment integer enum in [0,10]")
    if filter_radius is not None and (
        isinstance(filter_radius, (bool, np.bool_)) or not isinstance(filter_radius, (int, np.integer))
        or not 1 <= filter_radius < 2**30 or pixel_interpolation < 7
    ):
        raise ValueError("filter_radius requires a positive integer and a cubic filter/Auto mode")
    native = _backend()
    if not getattr(native, "cuda_homography_warp", False):
        raise CUDAUnavailableError("WBPP CUDA module must be rebuilt with the homography warp kernels")
    arguments = (
        source, matrix, shape[0], shape[1], origin[0], origin[1], reference[1], threshold, fill,
        bool(clip_output), lut, output_dtype == np.dtype(np.float64),
    )
    if _source_uint16:
        if not getattr(native, "cuda_warp_uint16", False):
            raise CUDAUnavailableError("WBPP CUDA module must be rebuilt for UInt16 source interpolation")
        if device and not getattr(native, "cuda_warp_device_inputs", False):
            raise CUDAUnavailableError("WBPP CUDA module requires device warp rebuild")
        function = native.warp_homography_uint16_device if device else native.warp_homography_uint16
        result = function(
            *arguments[:9], int(pixel_interpolation),
            0 if filter_radius is None else int(filter_radius), _coordinate_map,
            **({"workspace_bytes": workspace_bytes} if device else {}),
        )
    elif getattr(native, "cuda_warp_interpolation_modes", False):
        if device and not getattr(native, "cuda_warp_device_inputs", False):
            raise CUDAUnavailableError("WBPP CUDA module requires device warp rebuild")
        function = native.warp_homography_device if device else native.warp_homography
        result = function(*arguments, int(pixel_interpolation),
                          0 if filter_radius is None else int(filter_radius), _coordinate_map,
                          **({"workspace_bytes": workspace_bytes} if device else {}))
    elif pixel_interpolation == 4 and _coordinate_map is None and filter_radius is None:
        result = native.warp_homography(*arguments)
    else:
        raise CUDAUnavailableError("WBPP CUDA module must be rebuilt for interpolation modes and coordinate maps")
    resolved = int(result["statistics"].get("resolved_interpolation", 4))
    audit = {
        "operation": "coordinate_map_resampling" if _coordinate_map is not None else "homography_resampling",
        "actual_backend": "cuda",
        "cpu_fallback": False,
        "native_runtime_required": False,
        "arithmetic": native.warp_uint16_arithmetic if _source_uint16 else native.warp_arithmetic,
        "source_shape": list(source.shape),
        "reference_shape": list(reference),
        "output_shape": list(shape),
        "output_origin": list(origin),
        "matrix": matrix.tolist(),
        "matrix_direction": "output_reference_to_source_integer_pixel_coordinates",
        "input_dtype": source_dtype.name,
        "output_dtype": output_dtype.name,
        "use_lut": bool(lut and 4 <= resolved <= 6),
        "pixel_interpolation": int(pixel_interpolation),
        "resolved_interpolation": resolved,
        "resolved_interpolation_name": INTERPOLATION_MODES[resolved],
        "filter_radius_override": filter_radius,
        "lut_intervals": (65535 if _source_uint16 else 4096) if lut and 4 <= resolved <= 6 else None,
        "point_grouping": "packed_valid_pairs_over_complete_reference_row" if not _source_uint16 and lut and 4 <= resolved <= 6 else None,
        "source_sample_quantization": "uint16_round_nearest_even_before_float32_conversion" if _source_uint16 else None,
        "clamping_threshold": float(np.float32(threshold)),
        "clip_output": bool(clip_output),
        "fill_value": fill,
        "statistics": dict(result["statistics"]),
        "execution": {
            "device_input_output": device,
            "workspace_bytes": result.get("workspace_bytes"),
            "compute_stream": "default",
            "parameter_validation": "host",
            "filter_constants": "host_image_independent",
            "source_finite_validation": "not_applicable_uint16" if _source_uint16 else "cuda",
            "coordinates_and_source_domain": "cuda",
            "lanczos_interpolation_and_clipping": "cuda",
            "pixel_statistics": "cuda",
        },
    }
    return WarpResult(result["pixels"], result["valid"] if device else result["valid"].view(np.bool_), audit)


def warp_coordinates(
    image, coordinates, *, global_matrix=None, reference_shape=None,
    output_origin=(0, 0), output_shape=None, pixel_interpolation=4,
    clamping_threshold=0.3, fill_value=0, clip_output=True, use_lut=None,
    dtype=None, filter_radius=None,
    _source_uint16=False,
    workspace_bytes=None,
) -> WarpResult:
    """Sample explicit reference-to-source coordinates computed by another stage.

    ``coordinates`` must contain Float64[output_rows, full_reference_width, 2].
    Every reference column is required even for an x crop, to preserve native
    valid-point pairing. The first coordinate row corresponds to output_origin.y.
    Nonfinite coordinates are outside the source domain. Auto and cubic filter
    radius selection require the global homography unless an explicit radius
    override is supplied; the matrix does not transform the provided coordinates.
    """
    coordinate_device = _is_device_tensor(coordinates)
    xy = coordinates if coordinate_device else np.asarray(coordinates)
    if len(xy.shape) != 3 or xy.shape[2] != 2 or xy.dtype.kind != "f" or xy.dtype.itemsize != 8 or not all(xy.shape):
        raise ValueError("coordinates must be Float64[rows,full_reference_width,2]")
    origin = _pair(output_origin, "output origin", positive=False)
    reference = _pair((xy.shape[0] + origin[1], xy.shape[1]) if reference_shape is None else reference_shape,
                      "reference shape", positive=True)
    if xy.shape[1] != reference[1]:
        raise ValueError("coordinates must include every column of the reference geometry")
    shape = _pair((xy.shape[0], reference[1] - origin[0]) if output_shape is None else output_shape,
                  "output shape", positive=True)
    if shape[0] != xy.shape[0]:
        raise ValueError("coordinate row count must match the output tile rows")
    if global_matrix is None:
        if isinstance(pixel_interpolation, (int, np.integer)) and pixel_interpolation >= 7 and filter_radius is None:
            raise ValueError("Auto and cubic filter modes require global_matrix or an explicit filter_radius")
        global_matrix = np.eye(3)
    return warp(image, global_matrix, output_shape=shape, output_origin=origin,
                reference_shape=reference, pixel_interpolation=pixel_interpolation,
                clamping_threshold=clamping_threshold, fill_value=fill_value,
                clip_output=clip_output, use_lut=use_lut, dtype=dtype,
                filter_radius=filter_radius, _coordinate_map=xy if coordinate_device else np.ascontiguousarray(xy, dtype=np.float64),
                _source_uint16=_source_uint16, workspace_bytes=workspace_bytes)


def warp_uint16(
    image, homography, *, output_shape=None, output_origin=(0, 0), reference_shape=None,
    clamping_threshold=0.3, fill_value=0, pixel_interpolation=4, filter_radius=None, workspace_bytes=None,
) -> WarpResult:
    """Resample original UInt16 codes to the native Float32 registered format.

    Pass the unsigned integer image before detector normalization. Lanczos uses
    the native Float32 LUT with 65535 phases and moment correction. Every mode
    filters in source DN, clips to [0,65535], rounds to the nearest even UInt16,
    then converts with the Float32 reciprocal of 65535. This boundary differs
    from normalizing the input and rounding the result of :func:`warp`.

    Geometry and interpolation enums follow :func:`warp`. Invalid coordinates
    receive ``fill_value`` directly in output image units. Output is Float32;
    image filtering and quantization execute on CUDA, without a CPU fallback.
    """
    return warp(image, homography, output_shape=output_shape, output_origin=output_origin,
                reference_shape=reference_shape, clamping_threshold=clamping_threshold,
                fill_value=fill_value, pixel_interpolation=pixel_interpolation,
                filter_radius=filter_radius, _source_uint16=True, workspace_bytes=workspace_bytes)


def warp_coordinates_uint16(
    image, coordinates, *, global_matrix=None, reference_shape=None,
    output_origin=(0, 0), output_shape=None, pixel_interpolation=4,
    clamping_threshold=0.3, fill_value=0, filter_radius=None, workspace_bytes=None,
) -> WarpResult:
    """Apply explicit source coordinates with the UInt16 interpolation boundary.

    Coordinates use Float64[output_rows,full_reference_width,2], with the same
    crop and global-matrix contract as :func:`warp_coordinates`. The input must
    contain original UInt16 codes; output semantics follow :func:`warp_uint16`.
    """
    return warp_coordinates(image, coordinates, global_matrix=global_matrix,
                            reference_shape=reference_shape, output_origin=output_origin,
                            output_shape=output_shape, pixel_interpolation=pixel_interpolation,
                            clamping_threshold=clamping_threshold, fill_value=fill_value,
                            filter_radius=filter_radius, _source_uint16=True, workspace_bytes=workspace_bytes)


def interpolate_coordinate_grid(
    nodes, *, reference_shape, delta=8.0, grid_origin=(0, 0),
    output_origin=None, output_shape=None, workspace_bytes=None,
) -> np.ndarray:
    """Evaluate the StarAlignment distortion grid entirely on CUDA.

    Nodes are the unpadded Float64[1+ceil(H/delta),1+ceil(W/delta),2]
    mapping samples from the upstream TPS evaluation. CUDA extrapolates two
    border cells quadratically and evaluates the native Double B-spline profile.
    No half-pixel shift is applied. Output shape is [rows,columns,2] and can be
    passed directly to :func:`warp_coordinates` when it includes complete rows.
    """
    device = _is_device_tensor(nodes)
    values = nodes if device else np.asarray(nodes)
    if len(values.shape) != 3 or values.shape[2] != 2 or values.dtype.kind != "f" or values.dtype.itemsize != 8:
        raise ValueError("coordinate nodes must be Float64[grid_rows,grid_columns,2]")
    reference = _pair(reference_shape, "reference shape", positive=True)
    spacing = _scalar(delta, "grid delta")
    if spacing <= 0 or 1.0 + spacing == 1.0:
        raise ValueError("grid delta must be positive and numerically significant")

    def origin(value, name):
        try:
            pair = tuple(value)
        except TypeError as exc:
            raise ValueError(f"{name} requires two integer coordinates") from exc
        if len(pair) != 2 or any(isinstance(v, (bool, np.bool_)) or
                                not isinstance(v, (int, np.integer)) or not -2**30 < v < 2**30 for v in pair):
            raise ValueError(f"{name} requires two bounded integer coordinates")
        return int(pair[0]), int(pair[1])

    grid = origin(grid_origin, "grid origin")
    start = grid if output_origin is None else origin(output_origin, "output origin")
    shape = reference if output_shape is None else _pair(output_shape, "output shape", positive=True)
    if start[0] < grid[0] or start[1] < grid[1] or start[0] + shape[1] > grid[0] + reference[1] or start[1] + shape[0] > grid[1] + reference[0]:
        raise ValueError("coordinate output crop must lie inside the grid reference rectangle")
    expected = (1 + math.ceil(reference[0] / spacing), 1 + math.ceil(reference[1] / spacing), 2)
    if values.shape != expected:
        raise ValueError("coordinate node geometry must equal 1+ceil(reference/delta)")
    native = _backend()
    if not getattr(native, "cuda_warp_coordinate_grid", False):
        raise CUDAUnavailableError("WBPP CUDA module must be rebuilt for distortion coordinate grids")
    if device and not getattr(native, "cuda_warp_coordinate_grid_device", False):
        raise CUDAUnavailableError("WBPP CUDA module requires device coordinate grid rebuild")
    function = native.interpolate_coordinate_grid_device if device else native.interpolate_coordinate_grid
    return function(values if device else np.ascontiguousarray(values, dtype=np.float64),
        reference[1], reference[0], grid[0], grid[1], start[0], start[1], shape[1], shape[0], spacing,
        **({"workspace_bytes": workspace_bytes} if device else {}))


def interpolate_grid_points(nodes, xy, *, delta=8.0, grid_origin=(0, 0)) -> np.ndarray:
    """Evaluate a native distortion grid at Float64[N,2] fractional coordinates.

    Coordinates use the same absolute reference space as the grid nodes. The
    complete-support domain extends one cell before the first node and one
    cell after the final node (exclusive), including drizzle edge vertices.
    CUDA validates node/query finiteness and domain. No image statistics or
    coordinate interpolation execute on the host.
    """
    values, points = np.asarray(nodes), np.asarray(xy)
    if values.ndim != 3 or values.shape[2] != 2 or min(values.shape[:2]) < 2 or values.dtype.kind != "f" or values.dtype.itemsize != 8:
        raise ValueError("coordinate nodes must be Float64[rows>=2,columns>=2,2]")
    if points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind != "f" or points.dtype.itemsize != 8:
        raise ValueError("coordinate query points must be Float64[N,2]")
    spacing = _scalar(delta, "grid delta")
    if spacing <= 0 or 1.0 + spacing == 1.0:
        raise ValueError("grid delta must be positive and numerically significant")
    try:
        origin = tuple(grid_origin)
    except TypeError as exc:
        raise ValueError("grid origin requires two integer coordinates") from exc
    if len(origin) != 2 or any(isinstance(v, (bool, np.bool_)) or
                              not isinstance(v, (int, np.integer)) or not -2**30 < v < 2**30 for v in origin):
        raise ValueError("grid origin requires two bounded integer coordinates")
    native = _backend()
    if not getattr(native, "cuda_warp_coordinate_grid_points", False):
        raise CUDAUnavailableError("WBPP CUDA module must be rebuilt for fractional grid points")
    return native.interpolate_grid_points(np.ascontiguousarray(values, dtype=np.float64),
        np.ascontiguousarray(points, dtype=np.float64), int(origin[0]), int(origin[1]), spacing)
