"""Independent CUDA construction of bounded WBPP monochrome calibration masters.

Inputs are normalized Float32 arrays, with grouping/matching already resolved.
No file reader, PixInsight process, cache, or CPU image-statistics fallback is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from glass.engine import wbpp_gpu
from glass.engine.wbpp_final_integration import integration_esd_critical_values


class MasterSemanticsError(ValueError):
    """The requested master branch has no independent implementation."""

    code = "unsupported_master_semantics"


@dataclass(frozen=True)
class MasterConfig:
    rejection: str = "auto"
    combination: str = "average"
    sigma_low: float = 4.0
    sigma_high: float = 3.0
    winsorization_cutoff: float = 5.0
    esd_outliers_fraction: float = 0.3
    esd_alpha: float = 0.05
    percentile_low: float = 0.2
    percentile_high: float = 0.1
    linear_fit_low: float = 5.0
    linear_fit_high: float = 3.5
    rcr_limit: float = 0.1
    large_scale_rejection: bool = False
    large_scale_layers: int = 2
    large_scale_growth: int = 2


@dataclass(frozen=True)
class MasterResult:
    pixels: NDArray[np.float32]
    rejection_low: NDArray[np.uint32]
    rejection_high: NDArray[np.uint32]
    coverage: NDArray[np.uint32]
    frame_locations: NDArray[np.float64] | None
    normalization_scales: NDArray[np.float64]
    audit: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DeviceMasterResult:
    pixels: Any
    rejection_low: Any
    rejection_high: Any
    coverage: Any
    frame_locations: NDArray[np.float64] | None
    normalization_scales: NDArray[np.float64]
    audit: dict[str, Any]
    workspace: Any = field(repr=False)


@dataclass(frozen=True)
class _ResidentFrames:
    workspace: Any
    count: int
    shape: tuple[int, int]
    frame_type: str
    precalibrated: bool


def _number(value: Any, name: str, lower: float, upper: float, *, open_lower=False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite real number")
    try:
        number = float(value)
    except (ValueError, OverflowError, TypeError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(number) or number > upper or number < lower or (open_lower and number == lower):
        raise ValueError(f"{name} is outside its supported range")
    return number


def _array(value: ArrayLike, name: str, ndim: int) -> NDArray[np.float32]:
    result = np.asarray(value)
    if result.dtype != np.dtype(np.float32):
        raise ValueError(f"{name} requires normalized Float32 samples, without implicit dtype conversion")
    if result.ndim != ndim or any(size < 1 for size in result.shape):
        raise ValueError(f"{name} requires {ndim} nonempty dimensions")
    return np.ascontiguousarray(result)


def validate_master_config(config: MasterConfig, frame_type: str, count: int) -> str:
    """Validate parameters without loading CUDA; return resolved rejection.

    ``count`` is the selected input population, before any per-pixel rejection.
    The native WBPP workflow requires >=3 frames; the existing one-frame/no-
    rejection primitive remains available for callers outside that workflow.
    """
    if not isinstance(config, MasterConfig):
        raise TypeError("config must be MasterConfig")
    if frame_type not in {"bias", "dark", "flat"}:
        raise MasterSemanticsError("frame_type must be bias, dark, or flat")
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or not 1 <= count <= 4096:
        raise MasterSemanticsError("independent master construction requires 1..4096 frames")
    if config.combination not in {"average", "median", "minimum", "maximum"}:
        raise MasterSemanticsError("unknown master combination")
    if config.rejection not in {"auto", "none", "percentile", "sigma", "winsorized", "linear_fit", "gesd", "rcr"}:
        raise MasterSemanticsError("unknown master rejection algorithm")
    _number(config.sigma_low, "sigma_low", 0, 10)
    _number(config.sigma_high, "sigma_high", 0, 10)
    _number(config.winsorization_cutoff, "winsorization_cutoff", 1, 100)
    _number(config.esd_outliers_fraction, "esd_outliers_fraction", 0, 1)
    _number(config.esd_alpha, "esd_alpha", 0, 1)
    _number(config.percentile_low, "percentile_low", 0, 1)
    _number(config.percentile_high, "percentile_high", 0, 1)
    _number(config.linear_fit_low, "linear_fit_low", 0, 10)
    _number(config.linear_fit_high, "linear_fit_high", 0, 10)
    _number(config.rcr_limit, "rcr_limit", 0, 1)
    if not isinstance(config.large_scale_rejection, bool):
        raise ValueError("large_scale_rejection must be boolean")
    if config.large_scale_rejection and frame_type != "flat":
        raise MasterSemanticsError("WBPP master large-scale rejection applies only to flats")
    for name, upper in (("large_scale_layers", 6), ("large_scale_growth", 20)):
        value = getattr(config, name)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 1 <= value <= upper:
            raise ValueError(f"{name} requires an integer within [1,{upper}]")
    rejection = config.rejection
    if rejection == "auto":
        rejection = "percentile" if count <= 6 else "winsorized" if count <= 14 or frame_type != "flat" else "gesd"
    if rejection != "none" and count < 3:
        raise ValueError("statistical rejection requires at least three frames")
    if rejection == "linear_fit" and count < 5:
        raise ValueError("native linear-fit rejection requires at least five frames")
    return rejection


def _sources(frames: Any) -> tuple[list[NDArray[np.float32]], NDArray[np.float32] | None]:
    if isinstance(frames, np.ndarray):
        source = _array(frames, "frames", 3)
        return [source[i] for i in range(len(source))], source
    if isinstance(frames, (str, bytes, os.PathLike)):
        raise ValueError("frames must be a sequence of individual Float32 images or .npy paths")
    try:
        items = list(frames)
    except TypeError as exc:
        raise ValueError("frames must be an image sequence") from exc
    if not 1 <= len(items) <= 4096:
        raise MasterSemanticsError("independent master construction requires 1..4096 frames")
    resolved = []
    for item in items:
        if isinstance(item, (str, os.PathLike)):
            path = Path(item)
            if path.suffix.lower() != ".npy":
                raise ValueError("streamed master paths must be normalized Float32 .npy files")
            item = np.load(path, mmap_mode="r", allow_pickle=False)
        image = _array(item, "frame", 2)
        if resolved and image.shape != resolved[0].shape:
            raise ValueError("all master frame geometry must match")
        resolved.append(image)
    return resolved, None


def build_master(
    frames: ArrayLike, *, frame_type: str, master_bias: ArrayLike | None = None,
    master_dark: ArrayLike | None = None, config: MasterConfig | None = None,
    precalibrated: bool = False, work_dir: str | os.PathLike[str] | None = None,
) -> MasterResult:
    """Build one master, with every pixel/statistic computation on CUDA.

    For flats, ``master_dark`` is an already matched **flat dark**; it is never
    selected automatically from a light-dark group. Calibration uses the native
    unoptimized factor-one branch with no input/output pedestal, then truncates
    each flat before estimating its location. Bias/dark masters combine their
    raw stacks. No master-flat unit-median rescaling is performed.

    Frames may be a Float32 stack, a sequence of individual Float32 images, or
    normalized .npy paths (memory mapped). The extended path keeps image stacks
    out of host/device memory and processes bounded tiles after per-frame GPU
    statistics. ``precalibrated=True`` accepts flats already processed by the
    separate calibration stage, including overscan/crop/dark optimization.
    """
    if frame_type not in {"bias", "dark", "flat"}:
        raise MasterSemanticsError("frame_type must be bias, dark, or flat")
    resident = frames if isinstance(frames, _ResidentFrames) else None
    if resident is not None:
        if resident.frame_type != frame_type or resident.precalibrated != precalibrated:
            raise ValueError("resident master calibration mode differs")
        sources, source = [], None
        count, frame_shape = resident.count, resident.shape
    else:
        sources, source = _sources(frames)
        count, frame_shape = len(sources), sources[0].shape
    cfg = MasterConfig() if config is None else config
    rejection = validate_master_config(cfg, frame_type, count)
    if not isinstance(precalibrated, bool):
        raise ValueError("precalibrated must be boolean")
    if precalibrated and (frame_type != "flat" or master_bias is not None or master_dark is not None):
        raise MasterSemanticsError("precalibrated requires flats without additional calibration masters")
    masters = []
    for name, value in (("master_bias", master_bias), ("master_dark", master_dark)):
        if value is None:
            masters.append(None)
            continue
        if frame_type != "flat":
            raise MasterSemanticsError("calibration masters apply only to flat inputs")
        master = _array(value, name, 2)
        if master.shape != frame_shape:
            raise ValueError(f"{name} geometry must match the flat frames")
        masters.append(master)
    thresholds = np.empty(0, dtype=np.float64)
    if rejection == "gesd":
        # Distribution constants depend only on population size and parameters;
        # no image statistics or fitted coefficients are computed on the CPU.
        thresholds = integration_esd_critical_values(
            count, outliers_fraction=cfg.esd_outliers_fraction, alpha=cfg.esd_alpha,
        ).astype(np.float32).astype(np.float64)
    native = wbpp_gpu._backend()
    if not getattr(native, "cuda_masters", False):
        raise wbpp_gpu.CUDAUnavailableError("WBPP CUDA module must be rebuilt for master construction")
    fast_path = (source is not None and count <= 64 and not precalibrated
                 and cfg.combination == "average" and not cfg.large_scale_rejection
                 and rejection in {"none", "winsorized", "gesd"})
    if fast_path:
        result = native.masters_build(source, frame_type == "flat", *masters,
                                     {"none": 0, "winsorized": 1, "gesd": 2}[rejection],
                                     cfg.sigma_low, cfg.sigma_high, cfg.winsorization_cutoff, thresholds)
    else:
        if not getattr(native, "cuda_masters_extended", False):
            raise wbpp_gpu.CUDAUnavailableError("WBPP CUDA module must be rebuilt for extended masters")
        controls = {name: getattr(cfg, name) for name in (
            "sigma_low", "sigma_high", "winsorization_cutoff", "percentile_low", "percentile_high",
            "linear_fit_low", "linear_fit_high", "rcr_limit", "large_scale_rejection",
            "large_scale_layers", "large_scale_growth")}
        controls["rejection"] = {"none": 0, "gesd": 1, "percentile": 2, "winsorized": 3,
                                 "sigma": 4, "linear_fit": 5, "rcr": 6}[rejection]
        def execute(storage=None):
            if resident is not None:
                return native.masters_build_streamed(
                    [], frame_type == "flat", precalibrated, None, None,
                    {"average": 0, "median": 1, "minimum": 2, "maximum": 3}[cfg.combination],
                    controls, thresholds, storage, resident.workspace)
            return native.masters_build_streamed(
                sources, frame_type == "flat", precalibrated, *masters,
                {"average": 0, "median": 1, "minimum": 2, "maximum": 3}[cfg.combination],
                controls, thresholds, storage)
        if cfg.large_scale_rejection:
            if work_dir is not None:
                Path(work_dir).mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="glass-master-masks-", dir=work_dir) as scratch:
                storage = np.lib.format.open_memmap(Path(scratch) / "flags.npy", mode="w+",
                                                   dtype=np.uint8, shape=(count, *frame_shape))
                try:
                    result = execute(storage)
                finally:
                    storage.flush()
                    storage._mmap.close()
        else:
            result = execute()
    flat = frame_type == "flat"
    return MasterResult(
        result["image"], result["rejection_low"], result["rejection_high"], result["coverage"],
        result["frame_locations"] if flat else None, result["normalization_scales"],
        {"implementation": "independent_cuda_wbpp_masters_v1" if fast_path else "independent_cuda_wbpp_masters_v2",
         "frame_type": frame_type, "frame_count": count, "rejection": rejection, "combination": cfg.combination,
         "requested_rejection": cfg.rejection,
         "sigma_low": float(np.float32(cfg.sigma_low)),
         "sigma_high": float(np.float32(cfg.sigma_high)),
         "winsorization_cutoff": float(np.float32(cfg.winsorization_cutoff)),
         "esd_outliers_fraction": float(np.float32(cfg.esd_outliers_fraction)),
         "esd_alpha": float(np.float32(cfg.esd_alpha)),
         **{name: float(np.float32(getattr(cfg, name))) for name in (
             "percentile_low", "percentile_high", "linear_fit_low", "linear_fit_high", "rcr_limit")},
         "frame_order": "input_order_reference_index_0", "weight_mode": "DontCare",
         "output_normalization": "Multiplicative" if flat else "NoNormalization",
         "rejection_normalization": "EqualizeFluxes" if flat else "NoRejectionNormalization",
         "location_estimator": "cuda_range_clipped_median" if flat else None,
         "location_sample_counts": result["location_sample_counts"].tolist() if flat else None,
         "flat_calibration": {"bias": master_bias is not None, "flat_dark": master_dark is not None,
                              "dark_factor": None if precalibrated else 1.0, "pedestal_dn": 0,
                              "precalibrated": precalibrated} if flat else None,
         "large_scale_rejection": cfg.large_scale_rejection,
         "large_scale_executed": cfg.large_scale_rejection and rejection != "none",
         "output_sample_precision": "float64" if cfg.large_scale_rejection and rejection != "none" else "float32",
         "large_scale_layers": cfg.large_scale_layers, "large_scale_growth": cfg.large_scale_growth,
         "large_scale_added": result.get("large_scale_added", 0),
         "streamed": not fast_path, "tile_pixels": result.get("tile_pixels"),
         "resident_input": bool(result.get("resident_input", False)),
         "range_clipping": False, "truncate_on_out_of_range": True,
         "subtract_pedestals": False, "unit_median_master_normalization": False,
         "statistics_backend": "cuda", "cpu_fallback": False, "native_process_executed": False,
         "scope": "one_preselected_monochrome_group_separate_decode_and_calibration"},
    )


def try_build_master_resident(
    frame_ids, reader, *, frame_type: str, shape: tuple[int, int],
    master_bias=None, master_dark=None, config: MasterConfig | None = None,
    precalibrated: bool = False, work_dir=None, device_cache_bytes: int | None = None,
) -> tuple[MasterResult | None, dict[str, Any]]:
    """Try one job/group's decoder-to-CUDA route without intermediate NPYs.

    ``reader(source_id)`` returns one normalized Float32 image, optionally
    already calibrated/cropped. It is called in original group order only
    after device capacity has been reserved. None means the caller should
    restart this group from its original inputs through the existing streamed
    implementation. Only cache/resource failures trigger that fallback;
    invalid source data and scientific failures remain errors.
    """
    identities = tuple(frame_ids)
    cfg = MasterConfig() if config is None else config
    validate_master_config(cfg, frame_type, len(identities))
    if (len(shape) != 2 or any(isinstance(x, (bool, np.bool_)) or
            not isinstance(x, (int, np.integer)) or not 1 <= x <= 2147483647 for x in shape)):
        raise ValueError("resident master shape requires positive Int32 height,width")
    shape = tuple(map(int, shape))
    if not isinstance(precalibrated, bool):
        raise ValueError("precalibrated must be boolean")
    if precalibrated and (frame_type != "flat" or master_bias is not None or master_dark is not None):
        raise MasterSemanticsError("precalibrated requires flats without additional calibration masters")
    if device_cache_bytes is not None and (
            isinstance(device_cache_bytes, (bool, np.bool_)) or not isinstance(device_cache_bytes, (int, np.integer))
            or not 0 <= device_cache_bytes <= 2**63 - 1):
        raise ValueError("device_cache_bytes must be None or a nonnegative Int64")
    calibration_masters = []
    for name, value in (("master_bias", master_bias), ("master_dark", master_dark)):
        if value is None:
            calibration_masters.append(None)
        else:
            if frame_type != "flat":
                raise MasterSemanticsError("calibration masters apply only to flats")
            image = _array(value, name, 2)
            if image.shape != shape:
                raise ValueError(f"{name} geometry must match the flat frames")
            calibration_masters.append(image)
    audit = {"policy": "current_master_group_gpu_else_original_streamed", "tier": "disk_streamed",
             "source_ids": list(identities), "uploaded_frames": 0,
             "temporary_input_npy_count": 0, "cross_job_cache": False}
    if device_cache_bytes == 0 or len(identities) < 3:
        audit["fallback_reason"] = "disabled_by_budget" if device_cache_bytes == 0 else "cache_requires_three_frames"
        return None, audit
    native = wbpp_gpu._backend()
    if not getattr(native, "cuda_masters_resident_input", False):
        audit["fallback_reason"] = "master_input_cache_backend_unavailable"
        return None, audit
    workspace = None
    result = None
    try:
        workspace = native.create_master_input_workspace(
            len(identities), shape[1], shape[0], frame_type == "flat", precalibrated,
            *calibration_masters, budget_bytes=device_cache_bytes)
        audit["device"] = dict(workspace.info())
        if not audit["device"]["enabled"]:
            audit["fallback_reason"] = audit["device"]["fallback_reason"]
            return None, audit
        for index, source_id in enumerate(identities):
            image = _array(reader(source_id), "decoded master frame", 2)
            if image.shape != shape:
                raise ValueError("decoded master frame geometry differs from its group")
            workspace.enqueue_frame(index, image)
            audit["uploaded_frames"] = index + 1
            del image
        workspace.seal()
        result = build_master(_ResidentFrames(workspace, len(identities), shape, frame_type, precalibrated),
            frame_type=frame_type, master_bias=calibration_masters[0], master_dark=calibration_masters[1],
            config=cfg, precalibrated=precalibrated, work_dir=work_dir)
        audit.update(tier="gpu", fallback_reason=None, device=dict(workspace.info()),
                     input_transport="decoder_to_pinned_h2d_then_device_tiles")
        result.audit["input_cache"] = audit
        return result, audit
    except (MemoryError, RuntimeError) as error:
        message = str(error)
        if not isinstance(error, MemoryError) and not (
                "cudaErrorMemoryAllocation" in message or ": out of memory" in message.lower()):
            raise
        audit.update(fallback_reason="resident_master_resource_allocation_failed", fallback_detail=message)
        return None, audit
    finally:
        if workspace is not None:
            workspace.close()
            audit["released_before_next_master_group"] = True


def build_master_device(
    frames, *, frame_type: str, master_bias=None, master_dark=None,
    config: MasterConfig | None = None, precalibrated=False, anchor=None,
    frame_count: int | None = None, shape=None, workspace=None, tile_rows: int = 64,
) -> DeviceMasterResult:
    """Build published device masters from a group or a global-store provider.

    A sequence must contain same-job Float32 HW DeviceTensors. For partial
    residency, pass ``frames(index, first_row, rows)`` and explicit
    ``frame_count``, ``shape``, and job ``anchor``. The provider can return an
    entire resident image or exactly the requested row stripe. Flat location
    estimation first requests each complete frame, then tile requests follow.
    The operator never creates another whole-group image cache and never
    downloads output pixels; only per-frame scalar locations/counts return.
    Keep/reuse the returned workspace, or close it after this stage to retire
    scratch. Published outputs are independent of workspace lifetime.
    """
    if callable(frames):
        if frame_count is None or shape is None or anchor is None:
            raise ValueError("a device master provider requires frame_count, shape and job anchor")
        provider = frames
    else:
        images = tuple(frames)
        if not images:
            raise ValueError("device master group must be nonempty")
        if frame_count is not None and frame_count != len(images):
            raise ValueError("frame_count differs from device master group")
        frame_count = len(images)
        shape = tuple(images[0].shape) if shape is None else tuple(shape)
        anchor = images[0] if anchor is None else anchor
        for image in images:
            if (not hasattr(image, "device_id") or np.dtype(image.dtype) != np.dtype(np.float32)
                    or tuple(image.shape) != shape or len(image.shape) != 2):
                raise ValueError("device master images require uniform Float32 HW DeviceTensors")
        def provider(index, first_row, rows):
            return images[index]
    cfg = MasterConfig() if config is None else config
    rejection = validate_master_config(cfg, frame_type, frame_count)
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2 or
            any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or not 1 <= x <= 2**31-1 for x in shape)):
        raise ValueError("device master shape requires positive Int32 height,width")
    if isinstance(tile_rows, (bool, np.bool_)) or not isinstance(tile_rows, (int, np.integer)) or tile_rows < 1:
        raise ValueError("device master tile_rows must be a positive integer")
    if not isinstance(precalibrated, bool):
        raise ValueError("precalibrated must be boolean")
    if precalibrated and (frame_type != "flat" or master_bias is not None or master_dark is not None):
        raise MasterSemanticsError("precalibrated requires flats without additional calibration masters")
    for image in (master_bias, master_dark):
        if image is not None and (frame_type != "flat" or not hasattr(image, "device_id") or
                np.dtype(image.dtype) != np.dtype(np.float32) or tuple(image.shape) != tuple(shape)):
            raise MasterSemanticsError("device flat calibration masters must match the group's Float32 HW geometry")
    native = wbpp_gpu._backend()
    if not getattr(native, "cuda_masters_device", False):
        raise wbpp_gpu.CUDAUnavailableError("CUDA module lacks DeviceTensor master generation")
    memory = master_device_memory_requirements(frame_count, shape, config=cfg, frame_type=frame_type, tile_rows=tile_rows)
    owned_workspace = workspace is None
    if owned_workspace:
        workspace = native.create_calibration_device_workspace(anchor, memory["workspace_budget_bytes"])
    controls = {name: getattr(cfg, name) for name in (
        "sigma_low", "sigma_high", "winsorization_cutoff", "percentile_low", "percentile_high",
        "linear_fit_low", "linear_fit_high", "rcr_limit", "large_scale_rejection", "large_scale_layers", "large_scale_growth")}
    controls["rejection"] = {"none": 0, "gesd": 1, "percentile": 2, "winsorized": 3,
                             "sigma": 4, "linear_fit": 5, "rcr": 6}[rejection]
    thresholds = (integration_esd_critical_values(frame_count, outliers_fraction=cfg.esd_outliers_fraction,
                  alpha=cfg.esd_alpha).astype(np.float32).astype(np.float64) if rejection == "gesd" else np.empty(0, np.float64))
    try:
        result = dict(native.masters_build_device(provider, frame_count, shape[1], shape[0], frame_type == "flat",
            precalibrated, master_bias, master_dark, {"average": 0, "median": 1, "minimum": 2, "maximum": 3}[cfg.combination],
            controls, thresholds, anchor, workspace, int(tile_rows)))
    except BaseException:
        if owned_workspace:
            workspace.close()
        raise
    flat = frame_type == "flat"
    audit = {"implementation": "independent_cuda_wbpp_masters_device_v1", "frame_type": frame_type,
        "frame_count": frame_count, "rejection": rejection, "requested_rejection": cfg.rejection,
        "combination": cfg.combination, "frame_order": "input_order_reference_index_0", "weight_mode": "DontCare",
        "output_normalization": "Multiplicative" if flat else "NoNormalization",
        "rejection_normalization": "EqualizeFluxes" if flat else "NoRejectionNormalization",
        "location_estimator": "cuda_range_clipped_median" if flat else None,
        "location_sample_counts": result["location_sample_counts"].tolist() if flat else None,
        "flat_calibration": {"bias": master_bias is not None, "flat_dark": master_dark is not None,
                             "dark_factor": None if precalibrated else 1., "pedestal_dn": 0, "precalibrated": precalibrated} if flat else None,
        "large_scale_rejection": cfg.large_scale_rejection, "large_scale_layers": cfg.large_scale_layers,
        "large_scale_growth": cfg.large_scale_growth, "large_scale_added": result["large_scale_added"],
        "large_scale_executed": cfg.large_scale_rejection and rejection != "none",
        "output_sample_precision": "float64" if cfg.large_scale_rejection and rejection != "none" else "float32",
        "tile_pixels": result["tile_pixels"], "provider_calls": result["provider_calls"],
        "workspace_reserved_bytes": result["workspace_reserved_bytes"], "workspace_peak_used_bytes": result["workspace_peak_used_bytes"],
        "large_scale_workspace_bound_bytes": result["large_scale_workspace_bound_bytes"],
        "output_bytes": result["output_bytes"], "whole_image_h2d_bytes": 0, "whole_image_d2h_bytes": 0,
        "statistics_backend": "cuda", "cpu_fallback": False, "native_process_executed": False,
        "range_clipping": False, "truncate_on_out_of_range": True, "subtract_pedestals": False,
        "unit_median_master_normalization": False, "private_input_cache": False,
        "memory_reservation": memory,
        **{key: float(np.float32(getattr(cfg, key))) for key in ("sigma_low", "sigma_high", "winsorization_cutoff",
            "percentile_low", "percentile_high", "linear_fit_low", "linear_fit_high", "rcr_limit", "esd_outliers_fraction", "esd_alpha")}}
    return DeviceMasterResult(result["image"], result["rejection_low"], result["rejection_high"], result["coverage"],
        result["frame_locations"] if flat else None, result["normalization_scales"], audit, result["workspace"])


def master_device_memory_requirements(frame_count, shape, *, config=None, frame_type="bias", tile_rows=64):
    """Pure admission budget for device outputs, reusable scratch and LS.

    Source residency belongs to the global store and is intentionally excluded.
    Largest-scale rejection has an additional shared-helper upper bound outside
    the bounded private pool. No image payload, allocation or CUDA query occurs.
    """
    cfg = MasterConfig() if config is None else config
    rejection = validate_master_config(cfg, frame_type, frame_count)
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2 or
            any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or x < 1 for x in shape)):
        raise ValueError("master device memory shape requires positive height,width")
    if isinstance(tile_rows, (bool, np.bool_)) or not isinstance(tile_rows, (int, np.integer)) or tile_rows < 1:
        raise ValueError("tile_rows must be a positive integer")
    height, width = map(int, shape)
    pixels = height * width
    rows = min(height, int(tile_rows), max(1, 128 * 1024**2 // (int(frame_count) * 42 * width)))
    large = cfg.large_scale_rejection and rejection != "none"
    tile = int(frame_count) * rows * width
    group_masks = int(frame_count) * pixels if large else 0
    metadata = 64 * int(frame_count) + 128
    pool = max(16 * pixels if frame_type == "flat" else 0,
               42 * tile + group_masks + (3 * pixels if large else 0)) + metadata + 2 * 1024**2
    return {"workspace_budget_bytes": pool, "device_output_bytes": 16 * pixels,
            "large_scale_extra_upper_bound_bytes": 17 * pixels if large else 0,
            "full_frame_location_input_bytes": 4 * pixels if frame_type == "flat" else 0,
            "tile_rows": rows, "tile_pixels": rows * width, "private_input_cache_bytes": 0,
            "source_residency_owned_by_global_store": True, "workspace_limit_enforced": True}


def build_masters(
    *, bias_frames: ArrayLike | None = None, dark_frames: ArrayLike | None = None,
    flat_frames: ArrayLike | None = None, flat_dark: ArrayLike | None = None,
    config: MasterConfig | None = None,
) -> dict[str, MasterResult]:
    """Construct preselected groups; light-dark is never reused as flat-dark.

    Flat-dark, when supplied, replaces the generated bias in the unoptimized
    flat calibration branch. Otherwise generated bias calibrates every flat.
    At least one group is required; grouping and metadata matching are external.
    """
    if bias_frames is None and dark_frames is None and flat_frames is None:
        raise ValueError("at least one calibration frame group is required")
    if flat_dark is not None and flat_frames is None:
        raise ValueError("flat_dark requires flat_frames")
    # Validate every group's geometry/configuration before any GPU construction.
    shapes = {}
    validated = {}
    for kind, frames in (("bias", bias_frames), ("dark", dark_frames), ("flat", flat_frames)):
        if frames is not None:
            sources, source = _sources(frames)
            shapes[kind] = sources[0].shape
            validated[kind] = source if source is not None else sources
            validate_master_config(MasterConfig() if config is None else config, kind, len(sources))
    if flat_frames is not None:
        if flat_dark is not None:
            if _array(flat_dark, "flat_dark", 2).shape != shapes["flat"]:
                raise ValueError("flat_dark geometry must match flat_frames")
        elif bias_frames is not None and shapes["bias"] != shapes["flat"]:
            raise ValueError("bias geometry must match flat_frames")
    output = {}
    for kind, frames in (("bias", bias_frames), ("dark", dark_frames)):
        if frames is not None:
            output[kind] = build_master(validated[kind], frame_type=kind, config=config)
    if flat_frames is not None:
        bias = output["bias"].pixels if flat_dark is None and "bias" in output else None
        output["flat"] = build_master(validated["flat"], frame_type="flat", master_bias=bias,
                                      master_dark=flat_dark, config=config)
    return output
