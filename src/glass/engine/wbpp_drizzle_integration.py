"""Independent drop-footprint integration for WBPP drizzle branches.

Inputs are our own unresampled pixels, reference-to-source transforms, pixel
rejection masks and normalization estimates. This module neither parses XDRZ
nor invokes PixInsight. Frame order is significant for float32 accumulation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend
from glass.engine.wbpp_local_normalization import WBPPDeviceNormalizationData, WBPPNormalizationData


class DrizzleUnsupportedError(ValueError):
    code = "drizzle_unsupported_parameter"


@dataclass(frozen=True, slots=True)
class DrizzleConfig:
    scale: int = 1
    drop_shrink: float = 0.9
    kernel: int = 0
    grid_size: int = 16
    use_lut: bool = False
    origin_x: float = 0.5
    origin_y: float = 0.5
    cfa_pattern: str = ""
    cfa_channel: int = -1
    truncate: bool = False


@dataclass(frozen=True, slots=True)
class DrizzleResult:
    pixels: Any
    weights: Any
    audit: dict[str, Any]


def validate_config(config: DrizzleConfig | Mapping[str, Any] | None = None) -> DrizzleConfig:
    """Validate before CUDA allocation; unsupported numeric paths fail closed."""
    value = DrizzleConfig() if config is None else config
    if isinstance(value, Mapping):
        value = DrizzleConfig(**value)
    if not isinstance(value, DrizzleConfig):
        raise ValueError("config must be a DrizzleConfig or mapping")
    for key, lo, hi in (("scale", 1, 4), ("kernel", 0, 8), ("grid_size", 4, 100), ("cfa_channel", -1, 2)):
        number = getattr(value, key)
        if isinstance(number, (bool, np.bool_)) or not isinstance(number, (int, np.integer)) or not lo <= number <= hi:
            raise ValueError(f"{key} must be an integer in [{lo},{hi}]")
    for key in ("drop_shrink", "origin_x", "origin_y"):
        number = getattr(value, key)
        if isinstance(number, (bool, np.bool_)) or not isinstance(number, (int, float, np.number)) or not math.isfinite(number):
            raise ValueError(f"{key} must be finite")
    if not 0 < value.drop_shrink <= 1 or np.float32(value.drop_shrink) == 0:
        raise ValueError("drop_shrink must be in (0,1]; zero creates undefined native normalization")
    for key in ("use_lut", "truncate"):
        if not isinstance(getattr(value, key), (bool, np.bool_)):
            raise ValueError(f"{key} must be boolean")
    if not isinstance(value.cfa_pattern, str):
        raise ValueError("cfa_pattern must be a string")
    if value.cfa_pattern:
        size = math.isqrt(len(value.cfa_pattern))
        if not 2 <= size <= 16 or size * size != len(value.cfa_pattern) or set(value.cfa_pattern) - set("RGB"):
            raise ValueError("CFA pattern must be a square of RGB samples")
    elif value.cfa_channel != -1:
        raise ValueError("a CFA channel requires a CFA pattern")
    return value


def config_from_wbpp(drizzle_data: Mapping[str, Any]) -> DrizzleConfig:
    """Map the actual WBPP process assignments (GUI gridSize is not assigned)."""
    return validate_config(DrizzleConfig(
        scale=drizzle_data.get("scale", 1),
        drop_shrink=drizzle_data.get("dropShrink", 0.9),
        kernel=drizzle_data.get("function", 0),
        use_lut=drizzle_data.get("fast", True),
        # BPP-Processing.doDrizzleIntegration omits kernelGridSize, leaving 16.
        grid_size=16,
    ))


def _array(value: ArrayLike, dtype: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=dtype)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values")
    return np.ascontiguousarray(result)


def _device_tensor(value, native) -> bool:
    tensor_type = getattr(native, "DeviceTensor", None)
    return tensor_type is not None and isinstance(value, tensor_type)


def distortion_geometry_gpu(
    model: Mapping[str, Any] | None,
    *,
    reference_shape: tuple[int, int],
    config: DrizzleConfig | Mapping[str, Any] | None = None,
    grid: ArrayLike | None = None,
    output_rows: tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Generate one frame's native DI corner or center/edge mappings on CUDA.

    ``model`` is the independent registration result's ``distortion_model``.
    A caller may supply its independently computed eight-pixel ``grid`` instead.
    Host coordinate construction is metadata; spline evaluation and the mapped
    source-coordinate origin addition both run on CUDA.
    """
    from glass.engine.wbpp_registration_gpu import distortion_grid
    from glass.engine.wbpp_warp_gpu import interpolate_grid_points

    cfg = validate_config(config)
    if len(reference_shape) != 2 or any(type(v) is not int or v < 1 for v in reference_shape):
        raise ValueError("reference_shape must contain positive integer height and width")
    if grid is None and model is None:
        raise ValueError("independent distortion model or grid is required")
    nodes = distortion_grid(model, reference_shape=reference_shape) if grid is None else grid
    height, width = reference_shape[0] * cfg.scale, reference_shape[1] * cfg.scale
    first_row, last_row = (0, height) if output_rows is None else output_rows
    if (type(first_row) is not int or type(last_row) is not int
            or not 0 <= first_row < last_row <= height):
        raise ValueError("output_rows must be a nonempty range within the output image")
    height = last_row - first_row
    native = _backend()
    if not hasattr(native, "drizzle_offset_coordinates"):
        raise CUDAUnavailableError("CUDA drizzle coordinate entry point is unavailable")

    def coordinates(rows: int, columns: int, dx: float, dy: float) -> np.ndarray:
        result = np.empty((rows, columns, 2), dtype=np.float64)
        pixel = 1.0 / cfg.scale
        x = np.arange(columns, dtype=np.float64) * pixel
        # Match DI reference metadata: x0-origin then half a scaled pixel.
        x = x + pixel - cfg.origin_x if dx == 1 else x - cfg.origin_x + dx * pixel
        for start in range(0, rows, 64):
            stop = min(rows, start + 64)
            y = np.arange(first_row + start, first_row + stop, dtype=np.float64) * pixel - cfg.origin_y + dy * pixel
            query = np.empty((stop - start, columns, 2), dtype=np.float64)
            query[..., 0] = x
            query[..., 1] = y[:, None]
            mapped = interpolate_grid_points(nodes, query.reshape(-1, 2), delta=8)
            shifted = native.drizzle_offset_coordinates(mapped, cfg.origin_x, cfg.origin_y)
            result[start:stop] = shifted.reshape(stop - start, columns, 2)
        return result

    if cfg.use_lut:
        return {"source_centers": coordinates(height, width, 0.5, 0.5),
                "source_edge_centers": coordinates(height, width, 1.0, 0.5)}
    # Native right/bottom edges use (x0 + pixel), not (ox + 1) * pixel.
    # At non-binary scales, shared neighboring corners can differ by one ULP.
    vertices = np.empty((height, width, 4, 2), dtype=np.float64)
    pixel = 1.0 / cfg.scale
    x0 = np.arange(width, dtype=np.float64) * pixel
    x1 = x0 + pixel
    for start in range(0, height, 64):
        stop = min(height, start + 64)
        y0 = np.arange(first_row + start, first_row + stop, dtype=np.float64) * pixel
        y1 = y0 + pixel
        query = np.empty((stop - start, width, 4, 2), dtype=np.float64)
        for corner, (x, y) in enumerate(((x0, y1), (x0, y0), (x1, y0), (x1, y1))):
            query[..., corner, 0] = x - cfg.origin_x
            query[..., corner, 1] = y[:, None] - cfg.origin_y
        mapped = interpolate_grid_points(nodes, query.reshape(-1, 2), delta=8)
        shifted = native.drizzle_offset_coordinates(mapped, cfg.origin_x, cfg.origin_y)
        vertices[start:stop] = shifted.reshape(stop - start, width, 4, 2)
    return {"source_vertices": vertices}


def iter_distortion_geometry_gpu(model, *, reference_shape, config, rows=64):
    """Yield bounded geometry; the independent TPS grid is evaluated once."""
    from glass.engine.wbpp_registration_gpu import distortion_grid

    if type(rows) is not int or rows < 1:
        raise ValueError("geometry rows must be a positive integer")
    nodes = distortion_grid(model, reference_shape=reference_shape)
    height = reference_shape[0] * config.scale
    for start in range(0, height, rows):
        stop = min(height, start + rows)
        yield start, stop, distortion_geometry_gpu(
            None, reference_shape=reference_shape, config=config, grid=nodes,
            output_rows=(start, stop),
        )


def _geometry_chunks(vertices, centers, edges, *, height, rows):
    """Slice supplied mappings without copying or materializing all frames."""
    for start in range(0, height, rows):
        stop = min(height, start + rows)
        geometry = {}
        if vertices.size:
            geometry["source_vertices"] = vertices[start:stop + (vertices.ndim == 3)]
        if centers.size:
            geometry["source_centers"] = centers[start:stop]
            geometry["source_edge_centers"] = edges[start:stop]
        yield start, stop, geometry


def drizzle_ln_workspace_bytes(model) -> int:
    """Owned Float64 coefficient storage needed by one frame; metadata only."""
    if model is None:
        return 0
    required = 0
    for name in ("scaling", "zero_offset"):
        value = getattr(model, name, None)
        if value is None:
            continue
        spec = getattr(value, "spec", value)
        shape, dtype = tuple(spec.shape), np.dtype(spec.dtype)
        if len(shape) != 3 or dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("LN coefficients must be Float32/Float64 channel grids")
        # Host arrays are uploaded as doubles. Device/FrameHandle Float64 can
        # be borrowed; Float32 is promoted exactly on CUDA for interpolation.
        if isinstance(value, np.ndarray) or dtype == np.dtype(np.float32):
            required += math.prod(shape) * 8
    return required


def drizzle_memory_requirements(reference_shape, source_shape, *, config=None,
                                channels=1, source_channels=1, geometry_rows=64,
                                borrowed_rejection=False, ln_workspace_bytes=0):
    """Allocation-free stage planning; all sizes exclude other stages' caches."""
    cfg = validate_config(config)
    for shape in (reference_shape, source_shape):
        if len(shape) != 2 or any(type(v) is not int or v < 1 for v in shape):
            raise ValueError("memory-plan image shapes must be positive integer pairs")
    if channels not in (1, 3) or source_channels not in (1, 3):
        raise ValueError("memory-plan channels must be one or three")
    if type(geometry_rows) is not int or geometry_rows < 1:
        raise ValueError("geometry_rows must be a positive integer")
    if type(borrowed_rejection) is not bool or type(ln_workspace_bytes) is not int or ln_workspace_bytes < 0:
        raise ValueError("invalid borrowed rejection or LN workspace budget")
    height, width = reference_shape[0] * cfg.scale, reference_shape[1] * cfg.scale
    rows = min(height, geometry_rows, max(1, (64 * 1024**2) // (width * 64)))
    geometry = rows * width * (32 if cfg.use_lut else 64)
    accumulators = height * width * channels * 8
    source = source_shape[0] * source_shape[1] * source_channels * 4
    rejection = reference_shape[0] * reference_shape[1] * channels
    grid_h, grid_w = 1 + (reference_shape[0] + 7) // 8, 1 + (reference_shape[1] + 7) // 8
    grid = grid_h * grid_w * 16
    padded = (grid_h + 4) * (grid_w + 4) * 16
    query = geometry // 2 if cfg.use_lut else geometry
    # Exact optional caches: fast-mode overlap areas for every quantized drop
    # (persist for the job) and monochrome LN surfaces of one launch's rows.
    overlap_lut = (4 + 101 * 101 * 91 * 11 * 9) * 8 if cfg.use_lut else 0
    ln_rows = 2 * reference_shape[1] * (rows // cfg.scale + 4) * 8 if channels == 1 else 0
    scratch = max(1024**3, overlap_lut + grid + padded + query + ln_rows + 16 * 1024**2)
    owned = (accumulators + (0 if borrowed_rejection else rejection) + geometry + scratch
             + ln_workspace_bytes)
    return {"accumulator_bytes": accumulators, "source_frame_bytes": source,
            "rejection_frame_bytes": rejection, "geometry_rows": rows,
            "geometry_chunk_bytes": geometry,
            "coordinate_query_bytes": query, "distortion_grid_bytes": grid,
            "padded_grid_bytes": padded, "persistent_output_bytes": accumulators,
            "geometry_evaluation_reserve_bytes": scratch,
            "overlap_lut_bytes": overlap_lut, "ln_row_cache_bytes": ln_rows,
            "full_geometry_bytes_avoided": height * width * (32 if cfg.use_lut else 64),
            "workspace_bytes_excluding_borrowed_source": owned,
            "transient_workspace_bytes": owned - accumulators,
            "ln_workspace_bytes": ln_workspace_bytes, "borrowed_rejection": borrowed_rejection,
            "minimum_stage_reserve_bytes": owned + source}


def integrate_drizzle_gpu(
    images: Sequence[ArrayLike],
    matrices: ArrayLike,
    *,
    reference_shape: tuple[int, int] | None = None,
    weights: ArrayLike | None = None,
    locations: ArrayLike | None = None,
    scales: ArrayLike | None = None,
    reference_locations: ArrayLike | None = None,
    pedestals: ArrayLike | None = None,
    rejection_masks: Sequence[Any] | None = None,
    models: Sequence[WBPPNormalizationData | WBPPDeviceNormalizationData | None] | None = None,
    source_vertices: Sequence[ArrayLike | None] | None = None,
    source_centers: Sequence[ArrayLike | None] | None = None,
    source_edge_centers: Sequence[ArrayLike | None] | None = None,
    distortion_models: Sequence[Mapping[str, Any] | None] | None = None,
    distortion_grids: Sequence[Any | None] | None = None,
    config: DrizzleConfig | Mapping[str, Any] | None = None,
    resident: bool = True,
    geometry_rows: int = 64,
    device_budget_bytes: int | None = None,
    transfer_context: Any | None = None,
    return_device: bool = False,
    source_coordinate_scale: int = 1,
) -> DrizzleResult:
    """Integrate source drops using independent reference-grid metadata.

    ``matrices`` map reference to source coordinates around origin (0.5,0.5),
    as used by our registration stage. ``source_vertices`` optionally provides
    independently evaluated TPS mappings on every output-pixel corner, in
    source pixel boundary coordinates. Accepts a shared corner grid of shape
    ``(output_h+1,output_w+1,2)`` or native per-pixel ``(output_h,output_w,4,2)``
    quads ordered bottom-left, top-left, top-right, bottom-right. The automatic
    distortion helper uses quads to preserve scale-three boundary rounding.
    Fast TPS uses independently evaluated source_centers and source_edge_centers
    (right-edge midpoint), each output_h,output_w,2. Source pedestals use
    normalized sample units and are subtracted on CUDA before integration.
    Images are H,W or C,H,W; weights and global statistics are N,C.
    Nonzero rejection bytes reject the corresponding reference pixel.
    Published Float32 DeviceTensor inputs are borrowed under a compute lease;
    no normalization or host materialization is implicit. An ``acquire(index)``
    source sequence can hold the shared FrameStore pin through each full frame.
    Device TPS grids and generated coordinate blocks remain entirely on CUDA.
    Masks and models can also expose ``acquire(index)`` context managers. Their
    leases remain inside that frame's source scope. UInt8 masks are read directly;
    Float32 LN grids are promoted exactly to Float64 on CUDA, while Float64 grids
    are borrowed. Small bias/global-normalization vectors remain host metadata.
    ``resident=True`` keeps the two accumulators on the creating GPU until the
    final download; source frames and TPS geometry are bounded. ``resident=False``
    retains the original transfer path for numerical comparisons. A device
    budget constrains this workspace, never authorizes using another job's data.
    """
    cfg = validate_config(config)
    if type(resident) is not bool:
        raise ValueError("resident must be boolean")
    if type(return_device) is not bool or (return_device and not resident):
        raise ValueError("return_device requires resident=True")
    if type(geometry_rows) is not int or geometry_rows < 1:
        raise ValueError("geometry_rows must be a positive integer")
    if device_budget_bytes is not None and (type(device_budget_bytes) is not int or device_budget_bytes < 0):
        raise ValueError("device_budget_bytes must be a nonnegative integer or None")
    # Both process parameters are native Float32; all subsequent geometry uses
    # the converted binary64 value of the assigned Float32.
    cfg = DrizzleConfig(**{**asdict(cfg), "drop_shrink": float(np.float32(cfg.drop_shrink))})
    count = len(images)
    if count < 3:
        raise ValueError("WBPP drizzle integration requires at least three frames")
    transforms = _array(matrices, np.float64, "matrices")
    if transforms.shape != (count, 3, 3):
        raise ValueError("matrices must have shape frames,3,3")
    if np.any(np.abs(np.linalg.det(transforms)) < np.finfo(np.float64).tiny):
        raise ValueError("drizzle transforms must be nonsingular")
    native = _backend()
    acquisition = callable(getattr(images, "acquire", None))
    first = None if acquisition else images[0]
    if acquisition:
        first_shape = tuple(images.source_shape)
    else:
        if not _device_tensor(first, native):
            first = np.asarray(first)
        first_shape = tuple(first.shape)
    first_ndim = len(first_shape)
    if not resident and (acquisition or _device_tensor(first, native)):
        raise ValueError("device or leased drizzle inputs require the resident path")
    if return_device and transfer_context is None and not acquisition and not _device_tensor(first, native):
        raise ValueError("device outputs require a common transfer_context or device source anchor")
    if first_ndim not in (2, 3):
        raise ValueError("drizzle images must have shape H,W or C,H,W")
    shape = first_shape[-2:] if reference_shape is None else reference_shape
    if len(shape) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1 for v in shape):
        raise ValueError("reference_shape must contain two positive integers")
    channels = 3 if cfg.cfa_pattern and cfg.cfa_channel < 0 else 1 if cfg.cfa_pattern or first_ndim == 2 else first_shape[0]
    if channels not in (1, 3):
        raise ValueError("drizzle supports mono and RGB")
    for values, name in ((models, "models"), (rejection_masks, "rejection_masks"), (source_vertices, "source_vertices"), (source_centers, "source_centers"), (source_edge_centers, "source_edge_centers"), (distortion_models, "distortion_models"), (distortion_grids, "distortion_grids")):
        if values is not None and len(values) != count:
            raise ValueError(f"{name} must have one entry per input frame")

    def table(values: ArrayLike | None, default: float, name: str) -> np.ndarray:
        if values is None:
            return np.full((count, channels), default, dtype=np.float64)
        a = _array(values, np.float64, name)
        if a.shape == (count,) and channels == 1:
            a = a[:, None]
        if a.shape != (count, channels):
            raise ValueError(f"{name} must have shape frames,channels")
        return a

    w = table(weights, 1, "weights")
    if np.any(w < 0) or not np.any(w > 0):
        raise ValueError("drizzle requires nonnegative weights and positive coverage")
    loc = table(locations, 0, "locations")
    scaling = table(scales, 1, "scales")
    ref = table(reference_locations, 0, "reference_locations")
    pedestal = table(pedestals, 0, "pedestals")
    if np.any(pedestal < 0) or np.any(pedestal > 1):
        raise ValueError("source pedestals must be in [0,1]")
    if not all(hasattr(native, name) for name in ("drizzle_accumulate", "drizzle_finalize")):
        raise CUDAUnavailableError("independent CUDA drizzle entry points are unavailable")
    output_shape = (channels, shape[0] * cfg.scale, shape[1] * cfg.scale)
    requested_geometry_rows = geometry_rows
    ln_workspace = (0 if models is None else int(models.workspace_bytes)
                    if hasattr(models, "workspace_bytes") else
                    max((drizzle_ln_workspace_bytes(m) for m in models), default=0))
    borrowed_rejection = callable(getattr(rejection_masks, "acquire", None))
    if isinstance(rejection_masks, (tuple, list)) and not borrowed_rejection:
        borrowed_rejection = all(_device_tensor(mask, native) for mask in rejection_masks)
    memory_plan = drizzle_memory_requirements(tuple(int(v) for v in shape), tuple(int(v) for v in first_shape[-2:]),
                                             config=cfg, channels=channels,
                                             source_channels=1 if cfg.cfa_pattern or first_ndim == 2 else first_shape[0],
                                             geometry_rows=geometry_rows, borrowed_rejection=borrowed_rejection,
                                             ln_workspace_bytes=ln_workspace)
    geometry_rows = memory_plan["geometry_rows"]
    workspace = None
    workspace_audit = {"policy": "legacy_host_accumulators", "resident": False}
    if resident:
        if not hasattr(native, "create_drizzle_workspace"):
            raise CUDAUnavailableError("resident drizzle requires the updated CUDA workspace entry point")
        extra = {} if transfer_context is None else {"transfer_context": transfer_context}
        workspace = native.create_drizzle_workspace(*output_shape, device_budget_bytes, **extra)
    else:
        sums = np.zeros(output_shape, dtype=np.float32)
        coverage = np.zeros_like(sums)
    empty_f64 = np.empty(0, dtype=np.float64)
    cfa = np.empty(0, dtype=np.int32)
    if cfg.cfa_pattern:
        size = math.isqrt(len(cfg.cfa_pattern))
        cfa = np.array(["RGB".index(v) for v in cfg.cfa_pattern], dtype=np.int32).reshape(size, size)
    options = asdict(cfg)
    options.update(reference_width=shape[1], reference_height=shape[0])
    try:
        for index in range(count):
            with ExitStack() as frame_scope:
                image = frame_scope.enter_context(images.acquire(index)) if acquisition else first if index == 0 else images[index]
                first = None
                source_on_device = _device_tensor(image, native)
                if source_on_device:
                    if not resident:
                        raise ValueError("DeviceTensor drizzle inputs require the resident path")
                    if np.dtype(image.dtype) != np.dtype(np.float32):
                        raise ValueError("device drizzle inputs must be the published Float32 read view")
                    source = image
                    source_shape = tuple(source.shape)
                    if len(source_shape) == 2:
                        source_shape = (1, *source_shape)
                else:
                    source = _array(image, np.float32, f"image[{index}]")
                    if source.ndim == 2:
                        source = source[None]
                    source_shape = source.shape
                if len(source_shape) != 3 or source_shape[0] != (1 if cfg.cfa_pattern else channels):
                    raise ValueError("input drizzle channel counts must match")
                norms = np.zeros((channels, 9), dtype=np.float64)
                norms[:, 0], norms[:, 1], norms[:, 2], norms[:, 3] = w[index], loc[index], scaling[index], ref[index]
                norms[:, 6] = 1
                norms[:, 8] = pedestal[index]
                a = b = empty_f64
                model = (None if models is None else frame_scope.enter_context(models.acquire(index))
                         if callable(getattr(models, "acquire", None)) else models[index])
                if model is not None:
                    if not model.valid or model.scaling is None or model.zero_offset is None or model.bias is None:
                        raise ValueError("drizzle requires valid independent LN models")
                    if (model.reference_height, model.reference_width) != tuple(shape) or model.channels != channels:
                        raise ValueError("drizzle LN geometry must match reference")
                    if _device_tensor(model.scaling, native):
                        if not resident or np.dtype(model.scaling.dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
                            raise ValueError("device LN coefficients require resident Float32/Float64 tensors")
                        a = model.scaling
                    else:
                        a = _array(model.scaling, np.float64, "LN scaling")
                    if _device_tensor(model.zero_offset, native):
                        if not resident or np.dtype(model.zero_offset.dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
                            raise ValueError("device LN coefficients require resident Float32/Float64 tensors")
                        b = model.zero_offset
                    else:
                        b = _array(model.zero_offset, np.float64, "LN offset")
                    if len(a.shape) != 3 or a.shape != b.shape or a.shape[0] != channels:
                        raise ValueError("LN coefficient grids must have matching channels,height,width geometry")
                    norms[:, 4] = model.bias
                    if model.global_scale is not None:
                        norms[:, 5], norms[:, 6], norms[:, 7] = model.global_target_location, model.global_scale, model.global_reference_location
                mask = np.empty(0, dtype=np.uint8)
                if rejection_masks is not None:
                    original_mask = (frame_scope.enter_context(rejection_masks.acquire(index))
                                     if callable(getattr(rejection_masks, "acquire", None)) else rejection_masks[index])
                    if _device_tensor(original_mask, native):
                        if not resident or np.dtype(original_mask.dtype) != np.dtype(np.uint8):
                            raise ValueError("device rejection masks require resident UInt8 tensors")
                        mask = original_mask
                        mask_shape = tuple(mask.shape)
                        if len(mask_shape) == 2:
                            mask_shape = (1, *mask_shape)
                    else:
                        original_mask = np.asarray(original_mask)
                        if original_mask.dtype.kind not in "biu":
                            raise ValueError("drizzle rejection masks must contain boolean or integer values")
                        mask = np.ascontiguousarray(original_mask != 0, dtype=np.uint8)
                        if mask.ndim == 2:
                            mask = mask[None]
                        mask_shape = mask.shape
                    if mask_shape != (channels, *shape):
                        raise ValueError("drizzle rejection geometry must match reference")
                vertices = empty_f64
                if source_vertices is not None and source_vertices[index] is not None:
                    vertices = _array(source_vertices[index], np.float64, "source_vertices")
                    if vertices.shape not in ((output_shape[1] + 1, output_shape[2] + 1, 2), (*output_shape[1:], 4, 2)):
                        raise ValueError("invalid drizzle source vertex geometry")
                center = edge = empty_f64
                if source_centers is not None and source_centers[index] is not None:
                    center = _array(source_centers[index], np.float64, "source_centers")
                if source_edge_centers is not None and source_edge_centers[index] is not None:
                    edge = _array(source_edge_centers[index], np.float64, "source_edge_centers")
                if center.size or edge.size:
                    if center.shape != (*output_shape[1:], 2) or edge.shape != center.shape:
                        raise ValueError("drizzle center and edge mappings must both have outputH,outputW,2 geometry")
                if cfg.use_lut and vertices.size and not center.size:
                    raise DrizzleUnsupportedError("fast TPS drizzle requires independent center and right-edge midpoint mappings")
                distortion = None if distortion_models is None else distortion_models[index]
                device_grid = (None if distortion_grids is None or source_coordinate_scale != 1
                               else frame_scope.enter_context(distortion_grids.acquire(index))
                               if callable(getattr(distortion_grids, "acquire", None)) else distortion_grids[index])
                if device_grid is not None and not resident:
                    raise ValueError("device distortion grids require the resident path")
                scaled_grid = None
                if distortion is not None and source_coordinate_scale != 1:
                    from glass.engine.wbpp_registration_gpu import distortion_grid

                    scaled_grid = distortion_grid(distortion, reference_shape=tuple(shape))
                    scaled_grid *= source_coordinate_scale
                    scaled_grid += (source_coordinate_scale - 1) / 2
                if distortion is not None and not resident:
                    if vertices.size or center.size or edge.size:
                        raise ValueError("provide either independent distortion models or explicit source mappings")
                    geometry = distortion_geometry_gpu(distortion, reference_shape=tuple(shape), config=cfg,
                                                       grid=scaled_grid)
                    vertices = geometry.get("source_vertices", empty_f64)
                    center = geometry.get("source_centers", empty_f64)
                    edge = geometry.get("source_edge_centers", empty_f64)
                if resident:
                    if (distortion is not None or device_grid is not None) and (vertices.size or center.size or edge.size):
                        raise ValueError("provide either independent distortion models or explicit source mappings")
                    workspace.begin_frame(source, transforms[index], norms, mask, cfa, a, b, options)
                    if scaled_grid is not None:
                        if transfer_context is None:
                            raise ValueError("Scaled CFA distortion requires a job transfer context")
                        device_grid = transfer_context.upload(scaled_grid)
                    elif distortion is not None and device_grid is None and source_on_device:
                        from glass.engine.wbpp_registration_gpu import distortion_grid_device
                        device_grid = distortion_grid_device(distortion, source, reference_shape=tuple(shape))
                    # The workspace owns its upload now; no previous CPU source survives
                    # the next lazy load. Rejection/LN arrays are also copied at begin.
                    del source, image
                    if device_grid is not None or distortion is not None:
                        if device_grid is not None:
                            workspace.set_distortion_grid(device_grid)
                        else:
                            workspace.set_distortion_model(distortion)
                        for start in range(0, output_shape[1], geometry_rows):
                            workspace.accumulate_distortion_rows(start, min(geometry_rows, output_shape[1] - start))
                    else:
                        chunks = _geometry_chunks(vertices, center, edge, height=output_shape[1], rows=geometry_rows)
                        for start, stop, geometry in chunks:
                            workspace.accumulate_rows(geometry.get("source_vertices", empty_f64),
                                                      geometry.get("source_centers", empty_f64),
                                                      geometry.get("source_edge_centers", empty_f64), start, stop - start)
                    workspace.end_frame()
                    del device_grid
                else:
                    result = native.drizzle_accumulate(source, transforms[index], sums, coverage, norms, mask, cfa, vertices, center, edge, a, b, options)
                    sums, coverage = result["sums"], result["weights"]
                    del source, image
        if resident:
            result = (workspace.finalize(cfg.drop_shrink, cfg.truncate, True) if return_device
                      else workspace.finalize(cfg.drop_shrink, cfg.truncate))
            workspace_audit = {**workspace.info(), "resident": True, "geometry_rows": geometry_rows,
                               "requested_geometry_rows": requested_geometry_rows}
        else:
            result = native.drizzle_finalize(sums, coverage, cfg.drop_shrink, cfg.truncate)
    finally:
        if workspace is not None:
            workspace.close()
    pixels, coverage = result["pixels"], result["weights"]
    if channels == 1 and not return_device:
        pixels, coverage = pixels[0], coverage[0]
    return DrizzleResult(pixels=pixels, weights=coverage, audit={
        "algorithm": "independent_cuda_drizzle_drop_intersections",
        "native_version": "PixInsight-1.9.5-build1706",
        "certification": "device_handoff_pending_gpu_parity" if resident else "native_213_case_corpus_bit_exact",
        "certification_scope": "recorded H, independent TPS, CFA, normalization, rejection and kernel cases; not all possible inputs",
        "frames": count, "reference_shape": list(shape), "config": asdict(cfg),
        "uses_source_samples": True, "native_files_required": False,
        "memory": workspace_audit,
        "memory_plan": memory_plan,
    })
