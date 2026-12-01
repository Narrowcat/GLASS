"""Independent mono final integration with all pixel arithmetic on CUDA.

Inputs are independently registered Float32 planes, independently estimated LN
models and measured PSF signal weights. No native image properties, XNML files,
PixInsight process, or resident-engine approximation is consulted.
"""

from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from functools import lru_cache
import gc
import hashlib
import json
import math
from pathlib import Path
import queue
import re
import threading
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

from glass.engine import wbpp_gpu
from glass.engine.wbpp_integration import imageintegration_esd_critical_values, _critical_values
from glass.engine.wbpp_local_normalization import WBPPNormalizationData, WBPPDeviceNormalizationData
from glass.engine.wbpp_npy_input import NpyInputError, NpyPlane
from glass.engine.wbpp_host_cache import HostPlaneCache

_WORKING_BYTES = 2 * 1024**3
_PARAMETERS = {"ESD_Outliers_4", "ESD_Significance_4", "minWeight", "rejection",
               "percentileLow_4", "percentileHigh_4", "sigmaLow_4", "sigmaHigh_4",
               "combination", "linearFitLow_4", "linearFitHigh_4", "rcrLimit_4",
               "clipLow", "clipHigh", "generateRejectionMaps", "evaluateSNR",
               "largeScaleClipLow", "largeScaleClipHigh",
               "largeScaleClipLowProtectedLayers", "largeScaleClipHighProtectedLayers",
               "largeScaleClipLowGrowth", "largeScaleClipHighGrowth"}
_BOOLEAN_PARAMETERS = {"clipLow", "clipHigh", "generateRejectionMaps", "evaluateSNR",
                       "largeScaleClipLow", "largeScaleClipHigh"}
_REJECTIONS = {"none": 0, "gesd": 1, "percentile": 2, "winsorized": 3,
               "sigma": 4, "linear_fit": 5, "rcr": 6}
_WEIGHT_MODES = {"PSFSignalWeight", "PSFSNR", "PSFScaleSNR", "SNREstimate", "CSVWeightsFile", "DontCare"}


class FinalIntegrationError(ValueError):
    code = "invalid_final_integration"


class IntegrationDataError(FinalIntegrationError):
    """Valid settings cannot integrate the supplied image/measurement data.

    A composite-reference caller can catch this class to apply WBPP's fallback
    to its best frame. Configuration, unsupported capabilities and CUDA runtime
    failures deliberately do not use this class.
    """

    code = "integration_data_failed"


_NATIVE_DATA_FAILURES = frozenset({
    "nonfinite reference integration source samples",
    "reference integration has fewer than two usable location samples",
    "reference integration has zero or insignificant BWMV scale",
    "nonfinite integration input samples",
    "nonfinite normalized integration samples",
    "nonfinite integrated output samples",
    "small-population rejection failed to converge",
})


def _native_data_call(function, *args, **kwargs):
    """Translate only the explicit native data failures, never broad failures."""
    try:
        return function(*args, **kwargs)
    except (ValueError, RuntimeError) as exc:
        if str(exc) in _NATIVE_DATA_FAILURES:
            raise IntegrationDataError(str(exc)) from exc
        raise


def _reference_statistics(native, plane: np.ndarray | NpyPlane) -> np.ndarray:
    if isinstance(plane, NpyPlane):
        try:
            # The native entry point copies synchronously. Release each file
            # mapping before opening the next statistics input, including when
            # the native call fails; never retain the entire stack's mappings.
            with plane.mapped() as image:
                result = _native_data_call(native.final_integration_reference_statistics,
                                           np.ascontiguousarray(image))
        except NpyInputError as error:
            raise FinalIntegrationError(str(error)) from error
    else:
        result = _native_data_call(native.final_integration_reference_statistics,
                                   np.ascontiguousarray(plane))
    return _checked_reference_statistics(result)


def _checked_reference_statistics(result) -> np.ndarray:
    if result is None:
        raise IntegrationDataError("GPU returned no usable reference statistics")
    statistics = np.asarray(result)
    if not statistics.size:
        raise IntegrationDataError("GPU returned no usable reference statistics")
    if statistics.shape != (6,) or statistics.dtype.kind not in "fiu":
        raise FinalIntegrationError("GPU returned malformed reference statistics")
    # These six values are GPU-estimated metadata. This check does not scan or
    # recompute image statistics and cannot conceal a CUDA runtime failure.
    if (not all(math.isfinite(float(value)) for value in statistics)
            or statistics[1] < 0 or statistics[2] < 0
            or statistics[3] <= 0 or statistics[4] <= 0 or statistics[5] < 2):
        raise IntegrationDataError("GPU returned invalid reference statistics")
    return statistics


def _warm_device_inputs(cache, planes) -> None:
    """Bounded one-frame lookahead; native owns all async-copy source buffers."""
    def load(plane):
        if isinstance(plane, NpyPlane):
            image = np.empty(plane.shape, np.float32)
            plane.read_rows(0, plane.shape[0], image)
            return image
        return np.ascontiguousarray(plane)

    # At most the current and next frame are anonymous host staging. The
    # native enqueue copies into its own two pinned slots before returning,
    # so discarding a frame here cannot race an outstanding H2D operation.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="glass-ii-prefetch") as reader:
        pending = reader.submit(load, planes[0])
        try:
            for index in range(len(planes)):
                image = pending.result()
                pending = reader.submit(load, planes[index + 1]) if index + 1 < len(planes) else None
                cache.enqueue_frame(index, image)
                del image
        finally:
            if pending is not None:
                pending.cancel()
    cache.seal()


@dataclass(frozen=True)
class FinalIntegrationResult:
    pixels: np.ndarray
    coverage: np.ndarray
    rejection_low: np.ndarray | None
    rejection_high: np.ndarray | None
    audit: dict[str, Any]
    outputs: dict[str, str]
    rejection_masks: np.ndarray | None = None
    normalization_statistics: np.ndarray | None = None
    drizzle_metadata: dict[str, Any] | None = None
    slope: np.ndarray | None = None


def _settings(parameters: Mapping | None) -> dict[str, Any]:
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, Mapping):
        raise FinalIntegrationError("wbpp_parameters must be a mapping")
    unknown = set(parameters) - _PARAMETERS
    if unknown:
        raise FinalIntegrationError(f"unsupported final integration parameters: {sorted(unknown)}")
    settings = {"ESD_Outliers_4": 0.3, "ESD_Significance_4": 0.05, "minWeight": 0.0,
                "rejection": "gesd", "percentileLow_4": .2, "percentileHigh_4": .1,
                "sigmaLow_4": 4.0, "sigmaHigh_4": 3.0, "combination": "average",
                "linearFitLow_4": 5.0, "linearFitHigh_4": 4.0, "rcrLimit_4": .1,
                "clipLow": True, "clipHigh": True, "generateRejectionMaps": True,
                "evaluateSNR": False, "largeScaleClipLow": False, "largeScaleClipHigh": False,
                "largeScaleClipLowProtectedLayers": 2, "largeScaleClipHighProtectedLayers": 2,
                "largeScaleClipLowGrowth": 2, "largeScaleClipHighGrowth": 2}
    for key, value in parameters.items():
        if key == "rejection":
            if value not in (*_REJECTIONS, "auto"):
                raise FinalIntegrationError("unsupported rejection algorithm")
            settings[key] = value
            continue
        if key == "combination":
            if value not in ("average", "median", "minimum", "maximum"):
                raise FinalIntegrationError("unsupported integration combination")
            settings[key] = value
            continue
        if key in _BOOLEAN_PARAMETERS:
            if type(value) is not bool:
                raise FinalIntegrationError(f"{key} must be boolean")
            settings[key] = value
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
            raise FinalIntegrationError(f"{key} must be a finite number")
        try:
            number = float(value)
        except (ValueError, OverflowError, TypeError):
            raise FinalIntegrationError(f"{key} must be a finite number") from None
        if not math.isfinite(number):
            raise FinalIntegrationError(f"{key} must be a finite number")
        settings[key] = number
    if not 0 <= settings["minWeight"] <= 1:
        raise FinalIntegrationError("minWeight must be in [0,1]")
    if not all(0 <= settings[name] <= 1 for name in ("percentileLow_4", "percentileHigh_4")):
        raise FinalIntegrationError("percentile clipping limits must be in [0,1]")
    if not all(0 <= settings[name] <= 10 for name in ("sigmaLow_4", "sigmaHigh_4")):
        raise FinalIntegrationError("sigma clipping limits must be in [0,10]")
    if not all(0 <= settings[name] <= 10 for name in ("linearFitLow_4", "linearFitHigh_4")):
        raise FinalIntegrationError("linear fit clipping limits must be in [0,10]")
    if not 0 <= settings["rcrLimit_4"] <= 1:
        raise FinalIntegrationError("RCR limit must be in [0,1]")
    for name in ("largeScaleClipLowProtectedLayers", "largeScaleClipHighProtectedLayers",
                 "largeScaleClipLowGrowth", "largeScaleClipHighGrowth"):
        maximum = 6 if name.endswith("Layers") else 20
        if settings[name] != int(settings[name]) or not 1 <= settings[name] <= maximum:
            raise FinalIntegrationError(f"{name} must be an integer in [1,{maximum}]")
        settings[name] = int(settings[name])
    integration_esd_critical_values(3, outliers_fraction=settings["ESD_Outliers_4"],
                                        alpha=settings["ESD_Significance_4"])
    return settings


def validate_integration_parameters(parameters: Mapping | None = None) -> dict[str, Any]:
    """Validate and materialize ordinary ImageIntegration controls without IO."""
    return _settings(parameters)


def integration_esd_critical_values(n: int, *, outliers_fraction: float = .3,
                                    alpha: float = .05) -> np.ndarray:
    """Current II accepts closed [0,1] ESD controls, with >=1 test for n>=3.

    These are parameter-only scalar constants, not source-image statistics.
    Native oracle esd_endpoints_v2 verifies that both endpoints execute.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0:
        raise FinalIntegrationError("ESD frame count must be a nonnegative integer")
    values = []
    for name, value in (("outliers_fraction", outliers_fraction), ("alpha", alpha)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
            raise FinalIntegrationError(f"{name} must be a finite number in [0,1]")
        try:
            value = float(value)
        except (ValueError, OverflowError, TypeError):
            raise FinalIntegrationError(f"{name} must be a finite number in [0,1]") from None
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise FinalIntegrationError(f"{name} must be in [0,1]")
        values.append(float(np.float32(value)))
    fraction, significance = values
    if 0 < fraction < 1 and 0 < significance < 1:
        return imageintegration_esd_critical_values(n, outliers_fraction=fraction, alpha=significance)
    return np.asarray(_critical_values(int(n), fraction, significance, True), dtype=np.float64)


@lru_cache(maxsize=16)
def _thresholds(frames: int, fraction: float, alpha: float,
                rejection: str = "gesd") -> tuple[np.ndarray, np.ndarray]:
    """Only count/configuration dependent; no source pixels are read here."""
    largest = integration_esd_critical_values(frames, outliers_fraction=fraction, alpha=alpha)
    table = np.zeros((frames + 1, max(1, len(largest))), dtype=np.float64)
    iterations = np.zeros(frames + 1, dtype=np.int32)
    for count in range(frames + 1):
        if rejection != "gesd":
            continue
        values = integration_esd_critical_values(count, outliers_fraction=fraction, alpha=alpha)
        iterations[count] = len(values)
        table[count, :len(values)] = values.astype(np.float32).astype(np.float64)
    table.flags.writeable = False
    iterations.flags.writeable = False
    return table, iterations


def _model(model: WBPPNormalizationData | None, shape: tuple[int, int]) -> dict | None:
    if model is None:
        return None
    if not isinstance(model, (WBPPNormalizationData, WBPPDeviceNormalizationData)):
        raise FinalIntegrationError("models must contain WBPPNormalizationData or None")
    model._require_valid(0)
    if model.channels != 1 or (model.reference_height, model.reference_width) != shape:
        raise FinalIntegrationError("LN model channel count or reference geometry differs from inputs")
    assert model.scaling is not None and model.zero_offset is not None and model.bias is not None
    global_values = (1.0, 0.0, 0.0)
    if model.global_scale is not None:
        assert model.global_target_location is not None and model.global_reference_location is not None
        global_values = (model.global_scale[0], model.global_target_location[0], model.global_reference_location[0])
    device = isinstance(model, WBPPDeviceNormalizationData)
    return {"scaling": model.scaling if device else np.ascontiguousarray(model.scaling[0], dtype=np.float64),
            "offset": model.zero_offset if device else np.ascontiguousarray(model.zero_offset[0], dtype=np.float64),
            "bias": float(model.bias[0]), "global_scale": float(global_values[0]),
            "global_target": float(global_values[1]), "global_reference": float(global_values[2])}


def _image(value: np.ndarray | str | Path) -> np.ndarray | NpyPlane:
    if isinstance(value, (str, Path)):
        try:
            return NpyPlane.inspect(value)
        except NpyInputError as error:
            raise FinalIntegrationError(str(error)) from error
    array = np.asarray(value)
    if array.ndim != 2 or not array.size or array.dtype != np.dtype(np.float32):
        raise FinalIntegrationError("images must be nonempty two-dimensional normalized Float32 planes")
    return array


def _integrate_gpu(
    images: Sequence[np.ndarray | str | Path],
    models: Sequence[WBPPNormalizationData | None],
    psf_signal_weights: Sequence[float],
    *,
    output_dir: str | Path | None = None,
    source_ids: Sequence[str] | None = None,
    wbpp_parameters: Mapping | None = None,
    tile_rows: int = 32,
    reference_mode: bool = False,
    weight_mode: str = "PSFSignalWeight",
    normalization: str = "local",
    pedestals: Sequence[float] | None = None,
    pedestals_dn16: Sequence[float] | None = None,
    subtract_pedestals: bool = False,
    return_rejection_masks: bool = False,
    integration_metrics: Sequence[Mapping] | None = None,
    device_cache_bytes: int | None = None,
    host_cache_bytes: int | None = None,
    _resources: ExitStack,
) -> FinalIntegrationResult:
    """Integrate independent image/model/measurement stage products on CUDA.

    Full-width row tiles preserve native local rejection row normalization.
    ``None`` model entries explicitly select identity normalization. They do not
    trigger LN estimation or load models from file metadata. Positive measured
    weights are maximum-normalized before optional ``minWeight`` filtering.
    ``reference_mode=True`` selects the distinct composite LN reference stage:
    whole-image CUDA median/two-sided BWMV estimate AdditiveWithScaling output,
    while supplied LN models normalize the rejection population only.

    Results are in-memory arrays unless ``output_dir`` names a new directory;
    that mode writes NPY arrays and returns writable memory maps, plus JSON
    provenance. Source images must be Float32 in normalized sample units. Range
    clipping and nonfinite detection run on CUDA. No numerical CPU fallback.
    """
    started = perf_counter()
    for name, value in (("device_cache_bytes", device_cache_bytes), ("host_cache_bytes", host_cache_bytes)):
        if value is not None and (type(value) is not int or value < 0):
            raise FinalIntegrationError(f"{name} must be a nonnegative integer or None")
    settings = _settings(wbpp_parameters)
    if type(reference_mode) is not bool:
        raise FinalIntegrationError("reference_mode must be boolean")
    if weight_mode not in _WEIGHT_MODES:
        raise FinalIntegrationError("unsupported ImageIntegration weight mode")
    if normalization not in ("local", "additive_with_scaling", "none"):
        raise FinalIntegrationError("unsupported ImageIntegration normalization")
    if type(subtract_pedestals) is not bool or type(return_rejection_masks) is not bool:
        raise FinalIntegrationError("subtract_pedestals and return_rejection_masks must be boolean")
    if subtract_pedestals and (reference_mode or normalization == "local"):
        raise FinalIntegrationError("WBPP subtracts pedestals only with local normalization disabled")
    if reference_mode and settings["minWeight"] != 0:
        raise FinalIntegrationError("native reference integration requires minWeight=0")
    if isinstance(tile_rows, bool) or not isinstance(tile_rows, int) or not 1 <= tile_rows <= 4096:
        raise FinalIntegrationError("tile_rows must be an integer in [1,4096]")
    if len(images) > 4096 or len(models) != len(images) or len(psf_signal_weights) != len(images):
        raise FinalIntegrationError("require 3..4096 images and matching models and weights")
    if len(images) < 3:
        raise IntegrationDataError("at least three integration inputs are required")
    if settings["rejection"] == "linear_fit" and len(images) < 5:
        raise IntegrationDataError("linear fit rejection requires at least five selected images")
    if pedestals is not None and pedestals_dn16 is not None:
        raise FinalIntegrationError("provide only one pedestal unit convention")
    pedestal_source = pedestals_dn16 if pedestals_dn16 is not None else pedestals
    if pedestal_source is None:
        pedestal_values = [0.0] * len(images)
    else:
        if len(pedestal_source) != len(images):
            raise FinalIntegrationError("pedestals must match image count")
        pedestal_values = []
        for value in pedestal_source:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
                raise FinalIntegrationError("pedestals must be finite nonnegative scalars")
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError):
                raise FinalIntegrationError("pedestals must be finite nonnegative scalars") from None
            if not math.isfinite(value) or value < 0:
                raise FinalIntegrationError("pedestals must be finite nonnegative scalars")
            pedestal_values.append(value)
    if integration_metrics is not None and len(integration_metrics) != len(images):
        raise FinalIntegrationError("integration_metrics must match image count")
    identities = list(source_ids) if source_ids is not None else [str(i) for i in range(len(images))]
    if (len(identities) != len(images) or any(not isinstance(i, str) or not i.strip() for i in identities)
            or len(set(identities)) != len(identities)):
        raise FinalIntegrationError("source_ids must be matching unique nonempty strings")
    if integration_metrics is not None:
        for identity, document in zip(identities, integration_metrics, strict=True):
            if (not isinstance(document, Mapping) or document.get("context") != "ImageIntegration_registered"
                    or document.get("frame_id") != identity or not isinstance(document.get("metrics"), Mapping)):
                raise FinalIntegrationError("integration_metrics must be matching registered-image measurement documents")
    measured_weights = []
    for value in psf_signal_weights:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
            raise FinalIntegrationError("PSF signal weights must be finite nonnegative scalars")
        try:
            weight = float(value)
        except (TypeError, ValueError, OverflowError):
            raise FinalIntegrationError("PSF signal weights must be finite nonnegative scalars") from None
        if not math.isfinite(weight) or weight < 0:
            raise FinalIntegrationError("PSF signal weights must be finite nonnegative scalars")
        measured_weights.append(weight)
    weighting_required = settings["combination"] == "average" or return_rejection_masks
    if weight_mode == "DontCare" or not weighting_required:
        measured_weights = [1.] * len(images)
    planes = [_image(image) for image in images]
    shape = planes[0].shape
    if any(plane.shape != shape for plane in planes):
        raise FinalIntegrationError("all image geometries must match")
    packed_models = [_model(model, shape) for model in models]
    if sum(weight > 0 for weight in measured_weights) < 3:
        raise IntegrationDataError("at least three positive frame weights are required")
    native = wbpp_gpu._backend()
    if not getattr(native, "cuda_final_integration", False) or not hasattr(native, "final_integration_weights"):
        raise wbpp_gpu.CUDAUnavailableError("rebuild WBPP CUDA module for independent final integration weights")
    weight_data = native.final_integration_weights(np.asarray(measured_weights, dtype=np.float64),
        settings["minWeight"], np.asarray(pedestal_values, dtype=np.float64), pedestals_dn16 is not None)
    normalized_weights = weight_data["normalized_weights"].tolist()
    normalized_pedestals = weight_data["normalized_pedestals"].tolist()
    if not all(math.isfinite(weight) for weight in normalized_weights):
        raise IntegrationDataError("GPU weight normalization returned insignificant or nonfinite weights")
    active = [i for i, selected in enumerate(weight_data["selected"]) if selected]
    if len(active) < 3:
        raise IntegrationDataError("minWeight leaves fewer than three integration inputs")
    requested_rejection = settings["rejection"]
    if requested_rejection == "auto":
        # WBPP chooses Auto from successful group frames before II applies its
        # minWeight/weight filtering. Filtering must not reselect an algorithm.
        settings["rejection"] = "percentile" if len(images) <= 6 else "winsorized" if len(images) <= 14 else "gesd"
    height, width = shape
    # CUDA holds raw, clipped, normalized, rejection scratch, sort scratch and
    # masks, while the host holds a transfer tile. Include per-output scratch.
    capacity = _WORKING_BYTES // ((72 * len(active) + 64) * width)
    if capacity < 1:
        raise FinalIntegrationError("one full input row exceeds the 2 GiB working-set budget")
    rows = min(tile_rows, height, capacity)
    thresholds, iterations = _thresholds(len(active), settings["ESD_Outliers_4"],
                                         settings["ESD_Significance_4"], settings["rejection"])
    if settings["rejection"] in ("percentile", "winsorized") and not getattr(native, "cuda_light_rejection", False):
        raise wbpp_gpu.CUDAUnavailableError("rebuild WBPP CUDA module for percentile/winsorized integration")
    workspace_supported = hasattr(native, "create_final_integration_workspace")
    expanded = (workspace_supported or normalization != "local" or subtract_pedestals or return_rejection_masks
                or weight_mode != "PSFSignalWeight" or settings["combination"] != "average"
                or settings["rejection"] in ("sigma", "linear_fit", "rcr")
                or len(active) > 64 and settings["rejection"] in ("percentile", "winsorized")
                or not settings["clipLow"] or not settings["clipHigh"]
                or settings["largeScaleClipLow"] or settings["largeScaleClipHigh"] or settings["evaluateSNR"])
    if expanded and not getattr(native, "cuda_expanded_integration", False):
        raise wbpp_gpu.CUDAUnavailableError("rebuild WBPP CUDA module for expanded ImageIntegration")
    weights = np.asarray([normalized_weights[i] for i in active], dtype=np.float64)
    selected_models = [packed_models[i] for i in active]
    active_planes = [planes[index] for index in active]
    device_cache = None
    device_info = {"enabled": False, "fallback_reason": "device_cache_backend_unavailable"}
    can_cache = (workspace_supported and hasattr(native, "create_final_integration_input_cache")
                 and hasattr(getattr(native, "FinalIntegrationWorkspace", None), "integrate_cached_tile"))
    if device_cache_bytes == 0:
        device_info["fallback_reason"] = "disabled_by_budget"
    elif can_cache:
        coefficient_bytes = sum(model["scaling"].nbytes + model["offset"].nbytes
                                for model in selected_models if model is not None)
        workspace_reserve = ((72 * len(active) + 64) * width * rows + coefficient_bytes
                             + weights.nbytes + thresholds.nbytes + iterations.nbytes + len(active) * 64)
        native_budget = (None if device_cache_bytes is None else
                         min(device_cache_bytes, (1 << (8 * np.dtype(np.uintp).itemsize)) - 1))
        candidate = native.create_final_integration_input_cache(len(active), width, height,
            workspace_reserve, width * height * 32, budget_bytes=native_budget)
        _resources.callback(candidate.close)
        device_info = dict(candidate.info())
        if device_info["enabled"]:
            try:
                _warm_device_inputs(candidate, active_planes)
            except MemoryError:
                # No science has run on a partially populated cache. Discard
                # it before trying the bounded host/disk path.
                candidate.close()
                device_info = {**device_info, **dict(candidate.info()),
                               "fallback_reason": "host_prefetch_allocation_failed"}
            except NpyInputError as error:
                raise FinalIntegrationError(str(error)) from error
            else:
                device_cache = candidate
                device_info = dict(candidate.info())
                device_info["host_prefetch_frames"] = 1
                device_info["host_staging_upper_bound_bytes"] = 2 * width * height * 4
        else:
            candidate.close()
    host_cache = None
    if device_cache is None:
        host_cache = HostPlaneCache(active_planes, budget_bytes=host_cache_bytes)
        _resources.callback(host_cache.close)

    def source_at(position):
        try:
            return host_cache.get(position)
        except NpyInputError as error:
            raise FinalIntegrationError(str(error)) from error

    def host_tier(info):
        resident = len(active_planes) - sum(isinstance(plane, NpyPlane) for plane in active_planes)
        resident += info["resident_planes"]
        return "ram" if resident == len(active_planes) else "ram_disk" if resident else "disk"

    reference_statistics = None
    drizzle_metadata = None
    if reference_mode or normalization == "additive_with_scaling" or return_rejection_masks:
        if not hasattr(native, "final_integration_reference_statistics"):
            raise wbpp_gpu.CUDAUnavailableError("rebuild WBPP CUDA module for reference integration")
        reference_statistics = np.empty((len(active), 6), dtype=np.float64)
        for position in range(len(active)):
            reference_statistics[position] = (_checked_reference_statistics(
                _native_data_call(device_cache.reference_statistics, position)) if device_cache is not None
                else _reference_statistics(native, source_at(position)))
        metadata = native.final_integration_metadata(reference_statistics, weights,
            np.asarray([pedestal_values[i] for i in active], dtype=np.float64) if subtract_pedestals else None,
            pedestals_dn16 is not None)
        reference_statistics = np.asarray(metadata["statistics"])
        if return_rejection_masks:
            table = np.asarray(metadata["drizzle_table"])
            drizzle_metadata = {"source_ids": [identities[i] for i in active], "backend": "cuda",
                **{key: np.ascontiguousarray(table[:, column]) for column, key in enumerate(
                    ("locations", "reference_locations", "scales", "pedestals", "weights"))}}
    output = None if output_dir is None else Path(output_dir).resolve()
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
    products, paths = {}, {}
    product_names = ["pixels", "coverage"]
    if settings["generateRejectionMaps"]:
        product_names.extend(("rejection_low", "rejection_high"))
        if settings["rejection"] == "linear_fit":
            product_names.append("slope")
    large_scale = settings["rejection"] != "none" and (
        settings["largeScaleClipLow"] and settings["clipLow"] or
        settings["largeScaleClipHigh"] and settings["clipHigh"])
    needs_masks = return_rejection_masks or large_scale
    for name in product_names + (["rejection_masks"] if needs_masks else []):
        dtype = np.uint32 if name == "coverage" else np.float32
        product_shape = shape
        if name == "rejection_masks":
            dtype, product_shape = np.uint8, (len(active), *shape)
        if output is None:
            products[name] = np.empty(product_shape, dtype=dtype)
        else:
            path = output / ("master.npy" if name == "pixels" else f"{name}.npy")
            products[name] = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=product_shape)
            paths[name] = str(path)
    audit: dict[str, Any] = {
        "status": "running", "scope": "independent_final_integration", "actual_backend": "cuda",
        "pixel_statistics_backend": "cuda", "cpu_fallback": False, "requires_pixinsight": False,
        "native_metadata_read": False, "wbpp_equivalence": "not_certified",
        "parameters": settings, "shape": list(shape), "tile_rows": rows,
        "rejection_requested": requested_rejection,
        "auto_rejection_group_frames": len(images),
        "working_set_budget_bytes": _WORKING_BYTES,
        "weight_mode": weight_mode, "weight_normalization": "maximum_per_channel",
        "weight_normalization_arithmetic": "raw_times_reciprocal_maximum", "weight_metadata_backend": "cuda",
        "frame_weighting_required": weighting_required and weight_mode != "DontCare",
        "weights_source": "caller_supplied_measurements",
        "ln_models_source": "caller_supplied_stage_products",
        "upstream_provenance_verified": False,
        "reference_mode": reference_mode,
        "output_normalization": "AdditiveWithScaling" if reference_mode or normalization == "additive_with_scaling" else
                                "LocalNormalization" if normalization == "local" else "NoNormalization",
        "rejection_normalization": "LocalRejectionNormalization" if reference_mode or normalization == "local" else
                                   "Scale" if normalization == "additive_with_scaling" else "NoRejectionNormalization",
        "subtract_pedestals": subtract_pedestals,
        "pedestals_normalized": [normalized_pedestals[i] for i in active],
        "pedestal_input_units": "DN16" if pedestals_dn16 is not None else "normalized",
        "reference_statistics": None if reference_statistics is None else reference_statistics.tolist(),
        "active_frame_ids": [identities[i] for i in active],
        "normalized_weights": weights.tolist(),
        "drizzle_weights": None if drizzle_metadata is None else drizzle_metadata["weights"].tolist(),
        "drizzle_weight_normalization": "max_normalized_weight_divided_by_reference_weight",
        "drizzle_metadata": None if drizzle_metadata is None else
            {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in drizzle_metadata.items()},
        "large_scale_rejection_executed": large_scale,
        "counts": {}, "input_frames": len(images), "active_frames": len(active),
        "inputs": [{"source_id": identity, "measured_psf_signal_weight": measured_weights[i],
                    "normalized_weight": normalized_weights[i], "selected": i in active,
                    "normalization": "identity" if models[i] is None else "supplied_coefficients"}
                   for i, identity in enumerate(identities)],
        "stages": ["gpu_read_range_validation_and_clipping",
                   "gpu_local_normalization" if normalization == "local" and not reference_mode else
                   "gpu_additive_with_scaling" if reference_mode or normalization == "additive_with_scaling" else
                   "gpu_no_normalization",
                   "gpu_whole_row_rejection_shift", f"gpu_rejection_{settings['rejection']}", "gpu_zero_sample_policy",
                   f"gpu_combination_{settings['combination']}", "gpu_rejection_maps", "gpu_global_output_range"],
        "parameter_only_host_work": ["ESD critical values"],
        "input_io": {
            "file_planes": sum(isinstance(plane, NpyPlane) for plane in planes),
            "fortran_file_planes": sum(isinstance(plane, NpyPlane) and plane.fortran_order for plane in planes),
            "file_statistics_mapping_limit": 1,
            "file_tile_transport": "device_to_device" if device_cache is not None else "fixed_ram_subset_then_bounded_readinto",
            "transfer_buffer_bytes": 0 if device_cache is not None else len(active) * rows * width * 4,
            "caller_owned_arrays_closed": False,
        },
        "input_cache": {"policy": "whole_group_gpu_else_fixed_ram_subset_and_disk",
                        "tier": "gpu" if device_cache is not None else host_tier(host_cache.info()),
                        "device": device_info,
                        "host": None if host_cache is None else host_cache.info()},
    }
    if reference_mode:
        audit["stages"].insert(0, "gpu_full_image_median_two_sided_mad_bwmv")
        audit["stages"].insert(5, "gpu_additive_with_scaling_output")
    minimum, maximum = float("inf"), float("-inf")
    extra = {}
    if reference_statistics is not None:
        extra["reference_statistics"] = reference_statistics
    if settings["rejection"] in ("percentile", "winsorized"):
        extra.update(rejection_mode=_REJECTIONS[settings["rejection"]],
                     percentile_low=settings["percentileLow_4"], percentile_high=settings["percentileHigh_4"],
                     sigma_low=settings["sigmaLow_4"], sigma_high=settings["sigmaHigh_4"])
    if expanded:
        options = {
            "rejection": _REJECTIONS[settings["rejection"]],
            "combination": ("average", "median", "minimum", "maximum").index(settings["combination"]),
            "output_normalization": 1 if reference_mode or normalization == "additive_with_scaling" else 0 if normalization == "local" else 2,
            "rejection_normalization": 0 if reference_mode or normalization == "local" else 1 if normalization == "additive_with_scaling" else 2,
            "weighted": weight_mode != "DontCare", "return_rejection_masks": needs_masks,
            "pedestal_dn16": pedestals_dn16 is not None,
            "clip_low": settings["clipLow"], "clip_high": settings["clipHigh"],
            "percentile_low": settings["percentileLow_4"], "percentile_high": settings["percentileHigh_4"],
            "sigma_low": settings["sigmaLow_4"], "sigma_high": settings["sigmaHigh_4"],
            "linear_fit_low": settings["linearFitLow_4"], "linear_fit_high": settings["linearFitHigh_4"],
            "rcr_limit": settings["rcrLimit_4"],
        }
        extra["options"] = options
        if subtract_pedestals:
            extra["pedestals"] = np.asarray([pedestal_values[i] for i in active], dtype=np.float64)
    workspace = None
    try:
        # Reuse one flat buffer. A short last tile is a prefix reshaped with its
        # active height, so each frame remains tightly packed for the CUDA ABI.
        transfer_buffer = None if device_cache is not None else np.empty(len(active) * rows * width, dtype=np.float32)
        samples = None
        if workspace_supported:
            workspace = _native_data_call(native.create_final_integration_workspace,
                selected_models, weights, thresholds, iterations, width, height, rows, options,
                reference_statistics=reference_statistics, pedestals=extra.get("pedestals"))
            audit["workspace"] = {"scope": "this_integration_call", **dict(workspace.info())}
        for integration_pass in range(2 if large_scale else 1):
            if integration_pass:
                audit["rejection_pass_counts"] = audit["counts"]
                audit["counts"] = {}
                minimum, maximum = float("inf"), float("-inf")
                # Whole spatial planes are necessary for the multiscale median
                # transform; transfer and replace each frame, not a huge stack.
                for position in range(len(active)):
                    products["rejection_masks"][position] = native.final_expand_rejection_flags(
                        np.ascontiguousarray(products["rejection_masks"][position]),
                        low=settings["largeScaleClipLow"] and settings["clipLow"],
                        high=settings["largeScaleClipHigh"] and settings["clipHigh"],
                        low_layers=settings["largeScaleClipLowProtectedLayers"],
                        high_layers=settings["largeScaleClipHighProtectedLayers"],
                        low_growth=settings["largeScaleClipLowGrowth"], high_growth=settings["largeScaleClipHighGrowth"])
            for y0 in range(0, height, rows):
                y1 = min(height, y0 + rows)
                if device_cache is None:
                    samples = transfer_buffer[:len(active) * (y1 - y0) * width].reshape(len(active), y1 - y0, width)
                    for position in range(len(active)):
                        plane = source_at(position)
                        if isinstance(plane, NpyPlane):
                            try:
                                plane.read_rows(y0, y1, samples[position])
                            except NpyInputError as error:
                                raise FinalIntegrationError(str(error)) from error
                        else:
                            samples[position] = plane[y0:y1]
                override = (np.ascontiguousarray(products["rejection_masks"][:, y0:y1])
                            if integration_pass else None)
                if device_cache is not None:
                    tile = dict(_native_data_call(workspace.integrate_cached_tile, device_cache, y0, y1 - y0,
                                                  rejection_override=override))
                elif workspace is not None:
                    # Fixed controls/models remain unchanged in both passes.
                    # The explicit override selects the existing Double output
                    # normalization branch for the large-scale second pass.
                    tile = dict(_native_data_call(workspace.integrate_tile, samples, y0,
                                                  rejection_override=override))
                else:
                    arguments = (samples, selected_models, weights, thresholds, iterations, height, y0)
                    call_extra = dict(extra)
                    if override is not None:
                        call_extra["rejection_override"] = override
                    tile_function = native.final_integration_expanded_tile if expanded else native.final_integration_tile
                    tile = dict(_native_data_call(tile_function, *arguments, **call_extra))
                for name, array in products.items():
                    if name == "rejection_masks":
                        array[:, y0:y1] = tile[name]
                    elif name != "slope" or integration_pass == 0:
                        array[y0:y1] = tile[name]
                for key, count in tile["counts"].items():
                    audit["counts"][key] = audit["counts"].get(key, 0) + int(count)
                minimum, maximum = min(minimum, float(tile["minimum"])), max(maximum, float(tile["maximum"]))
        del samples, transfer_buffer
        if device_cache is not None:
            audit["input_cache"]["device"] = {**device_info, **dict(device_cache.info())}
            device_cache.close()
        if host_cache is not None:
            audit["input_cache"]["host"] = host_cache.info()
            audit["input_cache"]["tier"] = host_tier(audit["input_cache"]["host"])
            host_cache.close()
            plane = None
        audit["input_cache"]["released_before_final_diagnostics"] = True
        if workspace is not None:
            audit["workspace"] = {"scope": "this_integration_call", **dict(workspace.info())}
            # Release the tile population before whole-image final diagnostics.
            workspace.close()
            audit["workspace"]["released_before_final_diagnostics"] = True
            workspace = None
        transform = None
        if minimum < 0 or maximum > 1:
            transform = "constant_clamp" if minimum < 0 and minimum == maximum else (
                "rescale" if minimum < 0 else "divide_maximum")
            # Native scalar division has vector groups of 16 and a distinct
            # final scalar tail. Keep chunk boundaries aligned independently
            # of the caller's integration tile size. This pass holds only one
            # output plane, so at most 15 extra rows remain memory bounded.
            alignment = 16 // math.gcd(width, 16)
            rescale_rows = max(alignment, rows // alignment * alignment)
            for y0 in range(0, height, rescale_rows):
                y1 = min(height, y0 + rescale_rows)
                products["pixels"][y0:y1] = native.final_integration_rescale(
                    np.ascontiguousarray(products["pixels"][y0:y1]), minimum, maximum)
        audit.update(status="succeeded", elapsed_seconds=perf_counter() - started,
                     output_range={"minimum": minimum, "maximum": maximum, "transform": transform})
        if settings["evaluateSNR"]:
            from glass.engine.wbpp_measurement_gpu import evaluate_integration_image_gpu

            measurement = evaluate_integration_image_gpu(products["pixels"], clamp_domain=transform is not None)
            statistics = np.asarray(native.final_integration_diagnostic_statistics(products["pixels"]))
            if statistics.shape != (6,) or not np.isfinite(statistics).all():
                raise IntegrationDataError("GPU returned invalid final diagnostic statistics")
            metrics = measurement["metrics"]
            low, high = metrics["noiseScaleLow"], metrics["noiseScaleHigh"]
            scalars = native.final_integration_diagnostic_scalars(statistics, low, high)
            audit["diagnostics"] = {
                "measurement": measurement, "statistics": statistics.tolist(),
                "finalNoiseEstimateRK": metrics["noise"],
                "finalNoiseAlgorithmRK": metrics["noiseAlgorithm"],
                "finalScaleEstimateRK": float(scalars[0]),
                "finalLocationEstimateRK": float(statistics[0]),
                "finalNoiseScaleEstimateLowRK": low, "finalNoiseScaleEstimateHighRK": high,
                "noise_scale_scalar": float(scalars[1]),
                "finalPSFTotalFluxEstimateRK": metrics["PSFTotalFlux"],
                "finalPSFTotalPowerFluxEstimateRK": metrics["PSFTotalPowerFlux"],
                "finalPSFTotalMeanFluxEstimateRK": metrics["PSFTotalMeanFlux"],
                "finalPSFTotalMeanPowerFluxEstimateRK": metrics["PSFTotalMeanPowerFlux"],
                "finalPSFMStarEstimateRK": metrics["MStar"], "finalPSFNStarEstimateRK": metrics["NStar"],
                "finalPSFCountRK": metrics["PSFCount"],
                # Current native II retains these legacy read-only fields at
                # zero. They are not estimates of a computed gain/reduction.
                "referenceNoiseReductionRK": 0., "medianNoiseReductionRK": 0.,
                "referenceSNRIncrementRK": 0., "averageSNRIncrementRK": 0.,
                "legacy_gain_fields_populated": False,
                "metadata_scalar_finalization_backend": "cuda",
                "input_noise_estimates": None if integration_metrics is None else
                    [integration_metrics[i]["metrics"].get("noise") for i in active],
            }
        if output is not None:
            for array in products.values():
                array.flush()
            audit["outputs"] = {}
            for name, path in paths.items():
                with Path(path).open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                audit["outputs"][name] = {"path": path, "sha256": digest}
            (output / "result.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except Exception as exc:
        if output is not None:
            failure = {**audit, "status": "failed", "error": str(exc),
                       "error_code": getattr(exc, "code", "integration_failed"),
                       "elapsed_seconds": perf_counter() - started}
            (output / "result.json").write_text(json.dumps(failure, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        raise
    finally:
        if workspace is not None:
            workspace.close()
    products.setdefault("rejection_low", None)
    products.setdefault("rejection_high", None)
    if not return_rejection_masks:
        products.pop("rejection_masks", None)
    return FinalIntegrationResult(**products, audit=audit, outputs=paths,
                                  normalization_statistics=reference_statistics, drizzle_metadata=drizzle_metadata)


def integrate_gpu(
    images: Sequence[np.ndarray | str | Path],
    models: Sequence[WBPPNormalizationData | None],
    psf_signal_weights: Sequence[float],
    *,
    output_dir: str | Path | None = None,
    source_ids: Sequence[str] | None = None,
    wbpp_parameters: Mapping | None = None,
    tile_rows: int = 32,
    reference_mode: bool = False,
    weight_mode: str = "PSFSignalWeight",
    normalization: str = "local",
    pedestals: Sequence[float] | None = None,
    pedestals_dn16: Sequence[float] | None = None,
    subtract_pedestals: bool = False,
    return_rejection_masks: bool = False,
    integration_metrics: Sequence[Mapping] | None = None,
    device_cache_bytes: int | None = None,
    host_cache_bytes: int | None = None,
) -> FinalIntegrationResult:
    """Integrate on CUDA with per-call GPU, fixed-subset RAM, then disk inputs.

    Cache caps are bytes; None chooses a headroom-protected automatic budget,
    and zero disables that tier. Pixel arithmetic and frame order are identical
    across tiers. No cache survives this call, including an exceptional return.
    """
    with ExitStack() as resources:
        return _integrate_gpu(images, models, psf_signal_weights,
            output_dir=output_dir, source_ids=source_ids, wbpp_parameters=wbpp_parameters,
            tile_rows=tile_rows, reference_mode=reference_mode, weight_mode=weight_mode,
            normalization=normalization, pedestals=pedestals, pedestals_dn16=pedestals_dn16,
            subtract_pedestals=subtract_pedestals, return_rejection_masks=return_rejection_masks,
            integration_metrics=integration_metrics, device_cache_bytes=device_cache_bytes,
            host_cache_bytes=host_cache_bytes, _resources=resources)


def _diagnostic_with_arena_reclaim(store, protected, call, *, exhaustion_info=None):
    """Run a read-only native diagnostic or fresh plane allocation; on fixed-arena
    exhaustion release hidden owners, coalesce confirmed idle cache (then drain it)
    and rerun.

    The call publishes nothing and reads only leased, immutable pixels, so a
    later attempt recomputes/allocates the same values. Leased inputs stay protected.
    A failed attempt's traceback can keep device tensors from its frames and
    from earlier cyclic garbage alive outside FrameStore accounting, so it is
    released and collected before any reclaim.
    """
    def record(attempt, phase, error_text):
        snapshot = getattr(store, "arena_snapshot", None)
        if snapshot is None:
            return
        try:
            path = Path(store.temp_root).parent / f"arena_pressure_{attempt}_{phase}.json"
            path.write_text(json.dumps(dict(error=error_text, attempt=attempt, phase=phase, **snapshot()),
                                       indent=1, default=str), encoding="utf-8")
        except OSError:
            pass

    for attempt in range(3):
        try:
            return call()
        except MemoryError as error:
            match = re.match(
                r"fixed_gpu_arena_exhausted: requested=(\d+)\b(?: available=\d+ largest=(\d+)\b)?",
                str(error),
            )
            if match is None:
                raise
            if exhaustion_info is not None:
                exhaustion_info["attempts"] = attempt + 1
                if attempt == 0:
                    exhaustion_info["requested"] = int(match[1])
                    exhaustion_info["largest_before"] = int(match[2]) if match[2] is not None else None
            record(attempt, "failed", str(error))
            if attempt == 2:
                raise
            error.__traceback__ = error.__context__ = error.__cause__ = None
            requested = int(match[1])
        gc.collect()
        record(attempt, "collected", None)
        store.reclaim_gpu_contiguous(requested, protected=protected, force_one=True, drain_idle=attempt >= 1)


@dataclass(frozen=True)
class StoreIntegrationResult:
    outputs: dict
    mask_handles: dict
    audit: dict
    normalization_statistics: np.ndarray | None = None
    drizzle_metadata: dict | None = None

    @property
    def pixel_handle(self):
        return self.outputs["pixels"]


class _BlockFeeder:
    """Keeps the next tile moving into the workspace staging area.

    Each worker owns a fixed share of the frames, so it keeps its NPY row handles
    across tiles. Disk stripes pass through a small RAM buffer; frames still on
    the device are copied directly. Compute only takes tiles that are complete.
    """

    def __init__(self, store, workspace, handles, *, rows, height, width, workers=4):
        self.store, self.workspace, self.handles = store, workspace, handles
        self.rows, self.height, self.width = rows, height, width
        self.workers = min(workers, len(handles))
        self.counters = dict(device_stripes=0, host_or_disk_stripes=0, host_read_s=0.0)
        self._state = threading.Condition()
        self._tile, self._ready, self._error = None, None, None
        self._generation = self._finished = 0
        self._slot_free, self._stop = True, False
        self._threads = [threading.Thread(target=self._worker, args=(share,), name="ii-feed", daemon=True)
                         for share in range(self.workers)]
        self._threads.append(threading.Thread(target=self._drive, name="ii-feed-drive", daemon=True))
        for thread in self._threads:
            thread.start()

    def _fail(self, error):
        with self._state:
            if self._error is None:
                self._error = error
            self._state.notify_all()

    def _drive(self):
        try:
            for y in range(0, self.height, self.rows):
                active = min(self.rows, self.height - y)
                with self._state:
                    while not self._slot_free and not self._stop and self._error is None:
                        self._state.wait()
                    if self._stop or self._error is not None:
                        return
                    self._slot_free = False
                self.workspace.begin_next(y, active)
                with self._state:
                    self._generation += 1
                    self._tile, self._finished = (self._generation, y, active), 0
                    self._state.notify_all()
                    while self._finished < self.workers and not self._stop and self._error is None:
                        self._state.wait()
                    if self._stop or self._error is not None:
                        return
                    self._ready = y, active
                    self._state.notify_all()
        except BaseException as error:
            self._fail(error)

    def _worker(self, share):
        stripe = np.empty((self.rows, self.width), np.float32)
        seen = 0
        try:
            with self.store.row_read_session():
                while True:
                    with self._state:
                        while ((self._tile is None or self._tile[0] == seen)
                               and not self._stop and self._error is None):
                            self._state.wait()
                        if self._stop or self._error is not None:
                            return
                        seen, y, active = self._tile
                    device = host = 0
                    read_seconds = 0.0
                    for index in range(share, len(self.handles), self.workers):
                        handle = self.handles[index]
                        with self.store.try_acquire_device(handle) as tensor:
                            if tensor is not None:
                                self.workspace.stage_next(index, tensor)
                                device += 1
                                continue
                        started = perf_counter()
                        self.store.read_rows(handle, y, active, stripe[:active])
                        read_seconds += perf_counter() - started
                        self.workspace.stage_next(index, stripe[:active])
                        host += 1
                    with self._state:
                        self.counters["device_stripes"] += device
                        self.counters["host_or_disk_stripes"] += host
                        self.counters["host_read_s"] += read_seconds
                        self._finished += 1
                        self._state.notify_all()
        except BaseException as error:
            self._fail(error)

    def take(self):
        with self._state:
            while self._ready is None and self._error is None:
                self._state.wait()
            if self._error is not None:
                raise self._error
            ready, self._ready = self._ready, None
            return ready

    def advance(self):
        with self._state:
            self._slot_free = True
            self._state.notify_all()

    def close(self):
        with self._state:
            self._stop = True
            self._state.notify_all()
        for thread in self._threads:
            thread.join()
        return self._error


class _MaskSink:
    """Compute copies each tile's masks to RAM; one thread files them by frame."""

    def __init__(self, bank, *, frames, rows, width):
        self.bank, self.frames, self.width = bank, frames, width
        self.wait_seconds = 0.0
        self._free, self._work = queue.Queue(), queue.Queue(maxsize=2)
        for _ in range(2):
            self._free.put(np.empty(frames * rows * width, np.uint8))
        self._error = None
        self._thread = threading.Thread(target=self._drain, name="ii-mask-sink", daemon=True)
        self._thread.start()

    def _drain(self):
        while True:
            item = self._work.get()
            if item is None:
                return
            y, active, block = item
            try:
                if self._error is None:
                    view = block[:self.frames * active * self.width].reshape(self.frames, active, self.width)
                    for index, row in enumerate(self.bank):
                        if row["kind"] == "host":
                            row["array"][y:y + active] = view[index]
                        elif row["kind"] == "disk":
                            row["producer"].write_rows(y, view[index])
            except BaseException as error:
                self._error = error
            finally:
                self._free.put(block)

    def acquire(self):
        started = perf_counter()
        block = self._free.get()
        self.wait_seconds += perf_counter() - started
        if self._error is not None:
            raise self._error
        return block

    def submit(self, y, active, block):
        self._work.put((y, active, block))

    def close(self):
        if self._thread.is_alive():
            self._work.put(None)
            self._thread.join()
        return self._error


def integrate_store_gpu(store, inputs, models, psf_signal_weights, *, output_key,
                        source_ids=None, wbpp_parameters=None, tile_rows=None,
                        reference_mode=False, weight_mode="PSFSignalWeight", normalization="local",
                        pedestals=None, pedestals_dn16=None, subtract_pedestals=False,
                        return_rejection_masks=False, integration_metrics=None, mask_keys=None,
                        preserve_validation_masks=False, block_streaming=False, rejection_group_frames=None):
    """Ordinary II over one global FrameStore, without a second input cache.

    Inputs are registered process pixels plus separate LN models, never an
    already locally normalized image. Device hits are leased one frame at a
    time; RAM/disk misses supply only the current full-width stripe. Returned
    handles remain owned by the caller/store and are immediately GPU-consumable
    through producer events. Saving/checkpoint policy belongs to the caller.
    ``preserve_validation_masks`` retains current masks for external validation
    without requesting Drizzle metadata or changing the weight-selection policy.
    """
    from glass.engine.wbpp_frame_store import FrameHandle, FrameKey, FrameSpec, CapacityError

    settings = _settings(wbpp_parameters)
    frames = len(inputs)
    if frames > 4096 or len(models) != frames or len(psf_signal_weights) != frames:
        raise FinalIntegrationError("require 3..4096 matching store inputs, models and weights")
    if frames < 3:
        raise IntegrationDataError("at least three integration inputs are required")
    if rejection_group_frames is None:
        rejection_group_frames = frames
    elif type(rejection_group_frames) is not int or not frames <= rejection_group_frames <= 4096:
        raise FinalIntegrationError("rejection group size must cover the selected inputs")
    if not isinstance(output_key, FrameKey) or any(not isinstance(h, FrameHandle) or h.job_id != store.job_id for h in inputs):
        raise FinalIntegrationError("integration inputs/output key must belong to the supplied FrameStore")
    shape = inputs[0].spec.shape
    if len(shape) != 2 or any(h.spec.shape != shape or h.spec.dtype != np.dtype(np.float32) for h in inputs):
        raise FinalIntegrationError("integration store inputs require matching mono Float32 process planes")
    height, width = shape
    for model in models:
        _model(model, shape)  # Geometry/validity preflight without hydrating tensor handles.
    identities = list(source_ids) if source_ids is not None else [h.key.source_id for h in inputs]
    if len(identities) != frames or len(set(identities)) != frames or any(not isinstance(s, str) or not s for s in identities):
        raise FinalIntegrationError("source_ids must be matching unique nonempty strings")
    if weight_mode not in _WEIGHT_MODES or normalization not in ("local", "additive_with_scaling", "none"):
        raise FinalIntegrationError("unsupported integration weight or normalization mode")
    if any(type(v) is not bool for v in (
            reference_mode, subtract_pedestals, return_rejection_masks, preserve_validation_masks)):
        raise FinalIntegrationError("integration mode flags must be booleans")
    if reference_mode and settings["minWeight"] != 0:
        raise FinalIntegrationError("native reference integration requires minWeight=0")
    if subtract_pedestals and (reference_mode or normalization == "local"):
        raise FinalIntegrationError("WBPP subtracts pedestals only with local normalization disabled")
    if tile_rows is not None and (type(tile_rows) is not int or tile_rows < 1):
        raise FinalIntegrationError("tile_rows must be a positive integer or None")
    if integration_metrics is not None and (len(integration_metrics) != frames or any(
        not isinstance(row, Mapping) or row.get("context") != "ImageIntegration_registered" or
        row.get("frame_id") != identities[i] or not isinstance(row.get("metrics"), Mapping)
        for i, row in enumerate(integration_metrics))):
        raise FinalIntegrationError("integration_metrics must be matching registered-image measurement documents")
    if pedestals is not None and pedestals_dn16 is not None:
        raise FinalIntegrationError("provide only one pedestal unit convention")
    pedestal_values = list(pedestals_dn16 if pedestals_dn16 is not None else pedestals if pedestals is not None else [0.] * frames)
    raw_weights = list(psf_signal_weights)
    if len(pedestal_values) != frames:
        raise FinalIntegrationError("pedestals must match image count")
    for values in (raw_weights, pedestal_values):
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number))
               or not math.isfinite(v) or v < 0 for v in values):
            raise FinalIntegrationError("weights/pedestals require finite nonnegative scalars")
    if weight_mode == "DontCare" or settings["combination"] != "average" and not return_rejection_masks:
        raw_weights = [1.] * frames
    native = wbpp_gpu._backend()
    if not hasattr(native, "final_integration_workspace_requirements"):
        raise wbpp_gpu.CUDAUnavailableError("rebuild CUDA module for global-store ImageIntegration")
    context = store.transfer_context
    with store.workspace(33 * frames + 4096, label="II weight metadata"):
        weight_data = native.final_integration_weights(np.asarray(raw_weights, np.float64), settings["minWeight"],
            np.asarray(pedestal_values, np.float64), pedestals_dn16 is not None, transfer_context=context)
    active = [i for i, selected in enumerate(weight_data["selected"]) if selected]
    if len(active) < 3:
        raise IntegrationDataError("minWeight leaves fewer than three integration inputs")
    if settings["rejection"] == "linear_fit" and rejection_group_frames < 5:
        raise IntegrationDataError("linear fit rejection requires at least five selected images")
    requested_rejection = settings["rejection"]
    if requested_rejection == "auto":
        settings["rejection"] = ("percentile" if rejection_group_frames <= 6 else
                                 "winsorized" if rejection_group_frames <= 14 else "gesd")
    handles = [inputs[i] for i in active]
    ids = [identities[i] for i in active]
    weights = np.asarray(weight_data["normalized_weights"])[active].copy()
    count = len(active)
    thresholds, iterations = _thresholds(count, settings["ESD_Outliers_4"], settings["ESD_Significance_4"], settings["rejection"])
    large_scale = settings["rejection"] != "none" and (
        settings["largeScaleClipLow"] and settings["clipLow"] or settings["largeScaleClipHigh"] and settings["clipHigh"])
    needs_masks = return_rejection_masks or preserve_validation_masks or large_scale
    # The large-scale pass reads masks back between tiles and keeps the staged path.
    stream = bool(block_streaming and not large_scale and getattr(store, "mover_enabled", False)
                  and getattr(native, "cuda_final_integration_block_streaming", False)
                  and store.ram_budget_bytes >= 256 * 1024**2)
    statistics = None
    drizzle = None
    if reference_mode or normalization == "additive_with_scaling" or return_rejection_masks:
        statistics = np.empty((count, 6), np.float64)
        # Whole-frame statistics require one input plane plus sort/deviation
        # workspace, never a whole-group input allocation or host materialize.
        statistics_bytes = width * height * 32 + 4 * 1024**2
        # Same bound as the final diagnostics: whole-sort fallbacks stay inside the fixed arena (new
        # natives) and arena exhaustion is reclaimed and retried; the computation is read-only.
        bounded = {"workspace_limit_bytes": statistics_bytes} if getattr(native, "final_integration_tensor_statistics_workspace", False) else {}
        with store.workspace(statistics_bytes, label="II reference statistics") as reservation:
            for position, handle in enumerate(handles):
                if getattr(store, "mover_enabled", False):
                    store.set_wanted(handles[position + 1:position + 9])
                with store.acquire_device(handle) as tensor:
                    statistics[position] = _checked_reference_statistics(_diagnostic_with_arena_reclaim(store, (handle,),
                        lambda: _native_data_call(native.final_integration_tensor_statistics, tensor, True, **bounded)))
                tensor = None
            if getattr(store, "mover_enabled", False):
                store.set_wanted(())
        with store.workspace(104 * count + 4096, label="II normalization metadata"):
            metadata = native.final_integration_metadata(statistics, weights,
                np.asarray([pedestal_values[i] for i in active], np.float64) if subtract_pedestals else None,
                pedestals_dn16 is not None, transfer_context=context)
        statistics = np.asarray(metadata["statistics"])
        if return_rejection_masks:
            table = np.asarray(metadata["drizzle_table"])
            drizzle = {"source_ids": ids, "backend": "cuda", **{
                key: np.ascontiguousarray(table[:, col]) for col, key in enumerate(
                    ("locations", "reference_locations", "scales", "pedestals", "weights"))}}

    options = {"rejection": _REJECTIONS[settings["rejection"]],
        "combination": ("average", "median", "minimum", "maximum").index(settings["combination"]),
        "output_normalization": 1 if reference_mode or normalization == "additive_with_scaling" else 0 if normalization == "local" else 2,
        "rejection_normalization": 0 if reference_mode or normalization == "local" else 1 if normalization == "additive_with_scaling" else 2,
        "weighted": weight_mode != "DontCare", "return_rejection_masks": needs_masks,
        "pedestal_dn16": pedestals_dn16 is not None, "clip_low": settings["clipLow"], "clip_high": settings["clipHigh"],
        "percentile_low": settings["percentileLow_4"], "percentile_high": settings["percentileHigh_4"],
        "sigma_low": settings["sigmaLow_4"], "sigma_high": settings["sigmaHigh_4"],
        "linear_fit_low": settings["linearFitLow_4"], "linear_fit_high": settings["linearFitHigh_4"], "rcr_limit": settings["rcrLimit_4"]}
    if stream:
        options["async_staging"] = True
    pedestal_table = np.asarray([pedestal_values[i] for i in active], np.float64) if subtract_pedestals else None
    audit = {"status": "running", "scope": "global_store_image_integration", "actual_backend": "cuda",
        "native_runtime_required": False, "parameters": settings, "active_frame_ids": ids,
        "auto_rejection_group_frames": rejection_group_frames, "rejection_requested": requested_rejection,
        "normalized_weights": weights.tolist(), "reference_statistics": None if statistics is None else statistics.tolist(),
        "reference_mode": reference_mode, "subtract_pedestals": subtract_pedestals,
        "preserve_validation_masks": preserve_validation_masks,
        "pedestal_input_units": "DN16" if pedestals_dn16 is not None else "normalized",
        "pedestals_normalized": np.asarray(weight_data["normalized_pedestals"])[active].tolist(),
        "output_normalization": "AdditiveWithScaling" if reference_mode or normalization == "additive_with_scaling" else
                                "LocalNormalization" if normalization == "local" else "NoNormalization",
        "rejection_normalization": "LocalRejectionNormalization" if reference_mode or normalization == "local" else
                                   "Scale" if normalization == "additive_with_scaling" else "NoRejectionNormalization",
        "counts": {}, "input_transports": {
            "device_stripes": 0,
            "host_or_disk_stripes": 0,
            "host_read_s": 0.0,
            "mask_host_read_s": 0.0,
            "host_from": {"ram": 0, "device": 0, "disk": 0},
            "tile_loop_s": 0.0,
        },
        "workspace_policy": "global_admission_and_actual_device_headroom", "shape": list(shape)}
    outputs, final_masks, temporary_masks = {}, {}, []
    published_internal = []
    phase_complete = False
    minimum, maximum = float("inf"), float("-inf")

    def derived(name, source_id=None):
        return FrameKey(output_key.source_id if source_id is None else source_id,
                        str(output_key.version) + ":ii:" + name, output_key.reader_profile + ":" + name)

    with ExitStack() as lifetime:
        output_producers, output_tensors = {}, {}
        mask_bank = []
        tensor = source = workspace = None
        def cleanup_failed_phase():
            nonlocal tensor, source, workspace
            if not phase_complete:
                output_tensors.clear()
                for row in mask_bank:
                    row["tensor"] = row["array"] = None
                tensor = source = workspace = None
                for handle in published_internal:
                    try: store.discard(handle)
                    except Exception: pass  # Preserve the original failure if the job is already closing.
        lifetime.callback(cleanup_failed_phase)
        product_names = ["pixels", "coverage"]
        if settings["generateRejectionMaps"]:
            product_names += ["rejection_low", "rejection_high"]
            if settings["rejection"] == "linear_fit": product_names += ["slope"]
        for name in product_names:
            dtype = np.uint32 if name == "coverage" else np.float32
            producer = lifetime.enter_context(store.reserve_producer(output_key if name == "pixels" else derived(name), FrameSpec(shape, dtype)))
            dtype_name = np.dtype(dtype).name
            tensor = _diagnostic_with_arena_reclaim(
                store, (),
                lambda dtype_name=dtype_name: native.final_integration_allocate_plane(context, width, height, dtype_name),
            )
            output_producers[name], output_tensors[name] = producer, tensor

        with ExitStack() as model_leases:
            packed_models = []
            for index in active:
                model = models[index]
                if isinstance(model, WBPPDeviceNormalizationData):
                    fields = {name: model_leases.enter_context(store.acquire_device(value)) if isinstance(value, FrameHandle) else value
                              for name, value in model.device_tensors().items()}
                    model = model.with_device_tensors(fields)
                packed_models.append(_model(model, shape))
            def requirement(rows):
                return dict(native.final_integration_workspace_requirements(packed_models, weights, thresholds, iterations,
                    width, height, rows, options, reference_statistics=statistics, pedestals=pedestal_table))
            # The LN reference stacks a few frames; only the final stack needs the whole device.
            overflow = stream and not reference_mode and any(not store.status(handle)["device_resident"] for handle in handles)
            if overflow:
                # Most frames must stream anyway: give the device to the two areas.
                store.settle_workspace_retirements()
                store.drain_device()
            one = requirement(1)
            per_row = requirement(2)["reserve_bytes"] - one["reserve_bytes"] if height > 1 else one["reserve_bytes"]
            fixed = one["reserve_bytes"] - per_row
            budget = store.budget_info()
            # Admission may evict cold global versions; no local input cache
            # competes with the store. The adaptive share is not a fixed cap.
            flexible = max(0, budget["gpu_budget_bytes"] - budget["gpu_producer_bytes"] - budget["gpu_workspace_bytes"])
            target = max(one["reserve_bytes"], max(budget["gpu_available_bytes"], flexible // 8))
            requested_rows = height if tile_rows is None else min(height, tile_rows)
            mask_bytes = count * height * width if needs_masks else 0
            mask_device = (not stream or not needs_masks
                           or (not overflow and mask_bytes <= budget["gpu_available_bytes"] // 2))
            if stream:
                # Block size comes from the device, not from a fixed row count.
                requested_rows = height
                target = max(one["reserve_bytes"], flexible * 7 // 8 if overflow else
                             max(budget["gpu_available_bytes"] - (mask_bytes if mask_device else 0), flexible // 8))
            requested_rows = min(requested_rows, max(1, store.transient_budget_bytes // (width * 4)))
            if stream and not mask_device:
                requested_rows = min(requested_rows, max(1, store.ram_budget_bytes // (4 * count * width)))
            rows = min(requested_rows, max(1, (target - fixed) // per_row))
            arena = (context.info() if hasattr(context, "info") else {}).get("gpu_arena", {})
            largest_free = int(arena.get("largest_free_bytes", 0)) if arena.get("budget_bytes") else 0
            if largest_free:
                while rows > 4 and requirement(rows)["allocated_bytes"] > largest_free:
                    rows = max(4, rows // 2)
            planned = requirement(rows)
            workspace_reservation = lifetime.enter_context(store.workspace(planned["reserve_bytes"], label="II tiled population"))
            physical = native.final_integration_memory_info(store.device_id)
            # This entry point has already reserved the complete workspace
            # in the whole-job budget (including output/cache/consumer leases).
            # Do not subtract the legacy stage safety reserve again, or reject
            # reusable cudaMallocAsync pool memory from a free-only snapshot.
            # Physical availability is telemetry; actual allocation failure is
            # propagated by the native workspace constructor without fallback.
            safety = 0
            # The fixed arena can hold enough free bytes yet no single block for one stripe buffer
            # (M101 L, 621 frames: 1.38 GB requested, 2.7 GB free, largest 0.69 GB). The constructor
            # publishes nothing, so on exhaustion: drop failed-attempt references, coalesce idle cache,
            # retry; then halve the stripe. Tiling never changes the result (tile-invariance tests).
            attempt = 0
            while True:
                try:
                    workspace = native.create_final_integration_workspace(packed_models, weights, thresholds, iterations,
                        width, height, rows, options, reference_statistics=statistics, pedestals=pedestal_table,
                        transfer_context=context)
                    break
                except MemoryError as error:
                    match = re.match(r"fixed_gpu_arena_exhausted: requested=(\d+) ", str(error))
                    if match is None or (rows == 1 and attempt >= 2):
                        raise
                    requested = int(match[1])
                    error.__traceback__ = error.__context__ = error.__cause__ = None
                gc.collect()
                store.reclaim_gpu_contiguous(requested, force_one=True, drain_idle=attempt >= 1)
                if attempt >= 1:
                    rows = max(1, rows // 2)
                attempt += 1
                audit.setdefault("workspace_arena_retries", []).append(
                    dict(attempt=attempt, requested_bytes=requested, next_tile_rows=rows))
            actual_requirement = requirement(rows)
            lifetime.callback(workspace.close)
            audit.update(block_streaming=dict(enabled=stream, overflow=overflow, masks_on_device=mask_device),
                         tile_rows=rows, workspace_reserve_bytes=planned["reserve_bytes"],
                         workspace_required_bytes=actual_requirement["allocated_bytes"], gpu_safety_reserve_bytes=safety,
                         gpu_admission_policy="whole_job_frame_store_once",
                         gpu_physical_free_bytes_at_admission=int(physical["free_bytes"]),
                         gpu_minimum_stripe_reserve_bytes=int(one["reserve_bytes"]))
        # Coefficient leases end after the workspace's exact GPU promotion.
        packed_models = None
        model = fields = None

        if needs_masks:
            host_masks = 0
            if not mask_device:
                lifetime.enter_context(store.host_scratch(2 * count * rows * width))
            for source_id in ids:
                final_key = mask_keys[source_id] if mask_keys is not None else derived("mask", source_id)
                key = derived("raw-mask", source_id) if large_scale else final_key
                kind, producer, tensor, array = "device", None, None, None
                arena_info = {}
                try:
                    if not mask_device:
                        raise CapacityError("streamed masks stay off the device")
                    device_producer = store.reserve_producer(key, FrameSpec(shape, np.uint8))
                except CapacityError:
                    kind = "host"
                else:
                    with ExitStack() as device_scope:
                        device_scope.enter_context(device_producer)
                        try:
                            tensor = _diagnostic_with_arena_reclaim(
                                store, (),
                                lambda: native.final_integration_allocate_plane(context, width, height, "uint8"),
                                exhaustion_info=arena_info,
                            )
                        except MemoryError as error:
                            if not arena_info:
                                raise
                            error.__traceback__ = error.__context__ = error.__cause__ = None
                            if arena_info["largest_before"] is None and hasattr(context, "info"):
                                arena_info["largest_before"] = (
                                    context.info().get("gpu_arena", {}).get("largest_free_bytes")
                                )
                            kind = "host"
                        else:
                            producer = device_producer
                            lifetime.enter_context(device_scope.pop_all())
                    device_producer = None
                if kind == "host":
                    try:
                        if not mask_device and host_masks + height * width > store.ram_budget_bytes // 2:
                            raise CapacityError("streamed masks keep RAM free for stripes")
                        producer = store.reserve_producer(key, FrameSpec(shape, np.uint8), device=False)
                        host_masks += height * width
                    except CapacityError:
                        kind = "disk"
                        producer = store.reserve_disk_producer(key, FrameSpec(shape, np.uint8))
                    lifetime.enter_context(producer)
                    if kind == "host": array = producer.array
                    if arena_info:
                        audit.setdefault("mask_arena_fallbacks", []).append({
                            "source_id": source_id,
                            "requested": arena_info["requested"],
                            "largest_before": arena_info["largest_before"],
                            "attempts": arena_info["attempts"],
                            "final_kind": kind,
                        })
                mask_bank.append({"kind": kind, "producer": producer, "tensor": tensor, "array": array,
                                  "final_key": final_key, "source_id": source_id})
            audit["mask_storage"] = {kind: sum(row["kind"] == kind for row in mask_bank) for kind in ("device", "host", "disk")}

        host_stripe = np.empty((rows, width), np.float32)
        mask_stripe = np.empty((rows, width), np.uint8) if large_scale else None
        for pass_index in range(2 if large_scale else 1):
            if pass_index:
                audit["rejection_pass_counts"] = audit["counts"]
                audit["counts"] = {}
                minimum, maximum = float("inf"), float("-inf")
                layers = max(settings["largeScaleClipLowProtectedLayers"] if settings["largeScaleClipLow"] else 1,
                             settings["largeScaleClipHighProtectedLayers"] if settings["largeScaleClipHigh"] else 1)
                ls_bytes = native.final_large_scale_workspace_bytes(width, height, layers)
                with store.workspace(ls_bytes, label="II full-spatial large-scale rejection") as ls_reservation:
                    for row in mask_bank:
                        with store.reserve_producer(row["final_key"], FrameSpec(shape, np.uint8)) as destination:
                            with store.acquire_device(row["handle"]) as source:
                                try:
                                    tensor = _diagnostic_with_arena_reclaim(
                                        store, (row["handle"],),
                                        lambda source=source: native.final_expand_rejection_tensor(source,
                                            low=settings["largeScaleClipLow"] and settings["clipLow"],
                                            high=settings["largeScaleClipHigh"] and settings["clipHigh"],
                                            low_layers=settings["largeScaleClipLowProtectedLayers"], high_layers=settings["largeScaleClipHighProtectedLayers"],
                                            low_growth=settings["largeScaleClipLowGrowth"], high_growth=settings["largeScaleClipHighGrowth"]),
                                    )
                                    row["expanded"] = destination.publish(tensor)
                                    published_internal.append(row["expanded"])
                                finally:
                                    tensor = source = None
                        store.discard(row["handle"])
                        row["tensor"] = row["array"] = None
            if stream:
                transports = audit["input_transports"]
                tile_loop_started = perf_counter()
                feeder = _BlockFeeder(store, workspace, handles, rows=rows, height=height, width=width)
                sink = (_MaskSink(mask_bank, frames=count, rows=rows, width=width)
                        if any(row["kind"] != "device" for row in mask_bank) else None)
                mask_targets = [row["tensor"] for row in mask_bank] if needs_masks else []
                block_wait = 0.0
                try:
                    for _ in range(0, height, rows):
                        started = perf_counter()
                        y, active_rows = feeder.take()
                        block_wait += perf_counter() - started
                        workspace.promote_next()
                        feeder.advance()
                        tile = _native_data_call(workspace.finish_tile, output_tensors, mask_targets)
                        if sink is not None:
                            block = sink.acquire()
                            workspace.read_mask_block(block)
                            sink.submit(y, active_rows, block)
                        for key, value in tile["counts"].items(): audit["counts"][key] = audit["counts"].get(key, 0) + int(value)
                        minimum, maximum = min(minimum, float(tile["minimum"])), max(maximum, float(tile["maximum"]))
                finally:
                    feeder_error = feeder.close()
                    sink_error = sink.close() if sink is not None else None
                    transports["tile_loop_s"] += perf_counter() - tile_loop_started
                    transports["device_stripes"] += feeder.counters["device_stripes"]
                    transports["host_or_disk_stripes"] += feeder.counters["host_or_disk_stripes"]
                    transports["host_read_s"] += feeder.counters["host_read_s"]
                    transports["block_wait_s"] = block_wait
                    transports["mask_sink_wait_s"] = sink.wait_seconds if sink is not None else 0.0
                if feeder_error is not None or sink_error is not None:
                    raise feeder_error or sink_error
            row_session = store.row_read_session() if hasattr(store, "row_read_session") and not stream else nullcontext()
            resident_handles = [*handles, *([row['expanded'] for row in mask_bank] if pass_index else [])]
            resident_scope = (store.try_acquire_devices(resident_handles)
                              if not stream and hasattr(store, 'try_acquire_devices') else nullcontext(None))
            with row_session, resident_scope as resident:
                tile_loop_started = perf_counter()
                try:
                    for y in range(0, 0 if stream else height, rows):
                        active_rows = min(rows, height - y)
                        workspace.begin_tile(y, active_rows, bool(pass_index))
                        for index, handle in enumerate(handles):
                            with (nullcontext(resident[index]) if resident is not None else store.try_acquire_device(handle)) as tensor:
                                if tensor is not None:
                                    workspace.stage_frame(index, tensor)
                                    audit["input_transports"]["device_stripes"] += 1
                                else:
                                    stripe = host_stripe[:active_rows]
                                    if hasattr(store, "status"):
                                        st = store.status(handle)
                                        tier = "ram" if st["host_resident"] else ("device" if st["device_resident"] else "disk")
                                    else:
                                        tier = "disk"
                                    audit["input_transports"]["host_from"][tier] += 1
                                    read_started = perf_counter()
                                    store.read_rows(handle, y, active_rows, stripe)
                                    audit["input_transports"]["host_read_s"] += perf_counter() - read_started
                                    workspace.stage_frame(index, stripe)
                                    audit["input_transports"]["host_or_disk_stripes"] += 1
                            tensor = None
                            if pass_index:
                                with (nullcontext(resident[len(handles)+index]) if resident is not None else store.try_acquire_device(mask_bank[index]["expanded"])) as mask:
                                    if mask is not None: workspace.stage_frame(index, mask, True)
                                    else:
                                        stripe = mask_stripe[:active_rows]
                                        mask_read_started = perf_counter()
                                        store.read_rows(mask_bank[index]["expanded"], y, active_rows, stripe)
                                        audit["input_transports"]["mask_host_read_s"] += perf_counter() - mask_read_started
                                        workspace.stage_frame(index, stripe, True)
                                mask = None
                        destinations = (output_tensors if not large_scale or pass_index else
                                        {name: value for name, value in output_tensors.items() if name == "slope"})
                        if pass_index: destinations = {name: value for name, value in destinations.items() if name != "slope"}
                        tile = _native_data_call(workspace.finish_tile, destinations,
                            [row["tensor"] for row in mask_bank] if needs_masks and not pass_index else [])
                        if needs_masks and not pass_index:
                            for index, row in enumerate(mask_bank):
                                if row["kind"] != "device":
                                    stripe = workspace.mask_rows(index)
                                    if row["kind"] == "host": row["array"][y:y + active_rows] = stripe
                                    else: row["producer"].write_rows(y, stripe)
                        for key, value in tile["counts"].items(): audit["counts"][key] = audit["counts"].get(key, 0) + int(value)
                        minimum, maximum = min(minimum, float(tile["minimum"])), max(maximum, float(tile["maximum"]))
                finally:
                    resident = None
                    if not stream:
                        audit["input_transports"]["tile_loop_s"] += perf_counter() - tile_loop_started
            if needs_masks and not pass_index:
                for row in mask_bank:
                    if row["kind"] == "device":
                        native.final_integration_publish_plane(row["tensor"])
                        row["handle"] = row["producer"].publish(row["tensor"])
                    else: row["handle"] = row["producer"].publish()
                    published_internal.append(row["handle"])
                    if large_scale: temporary_masks.append(row["handle"])
                    row["tensor"] = row["array"] = None
        audit["workspace"] = dict(workspace.info())
        workspace.close()
        # Drop the closed workspace and the last tile destination map, which
        # still references the output planes. Diagnostics below evict outputs
        # from FrameStore; a stale local reference keeps their arena slices live
        # (986 MB of a 3.96 GB 4060 Ti arena).
        workspace = destinations = tile = None
        for name, tensor in output_tensors.items():
            native.final_integration_publish_plane(tensor, minimum, maximum, name == "pixels")
            workspace_reservation.track(tensor)
            outputs[name] = output_producers[name].publish(tensor, retain=1)
        for row in mask_bank:
            handle = row["expanded"] if large_scale else row["handle"]
            if return_rejection_masks or preserve_validation_masks: final_masks[row["source_id"]] = handle
            else: store.discard(handle)
            row["tensor"] = row["array"] = None
        audit["output_range"] = {"minimum": minimum, "maximum": maximum,
            "transform": ("constant_clamp" if minimum < 0 and minimum == maximum else "rescale" if minimum < 0 else "divide_maximum")
                         if minimum < 0 or maximum > 1 else None}
        output_tensors.clear()
        tensor = None
        phase_complete = True

    if settings["evaluateSNR"]:
        from glass.engine.wbpp_measurement_gpu import (
            evaluate_integration_image_device_gpu, measurement_pipeline_workspace_estimate,
        )
        from glass.engine.wbpp_job_runtime import measurement_admission, operator_gpu_headroom
        transform = audit["output_range"]["transform"]
        estimate = measurement_pipeline_workspace_estimate(shape, context="integration", input_is_xisf=transform is not None)
        estimate = measurement_admission(estimate, outputs["pixels"].spec.nbytes,
            operator_gpu_headroom(store, settle_retirements=True))
        with store.workspace(estimate["reserve_bytes"], label="II final signal/noise diagnostics") as reservation:
            with store.acquire_device(outputs["pixels"]) as tensor:
                measurement = _diagnostic_with_arena_reclaim(store, (outputs["pixels"],),
                    lambda: evaluate_integration_image_device_gpu(tensor, workspace_limits=estimate["workspace_limits"],
                        clamp_domain=transform is not None))
        tensor = None
        statistics_bytes = width * height * 32 + 4 * 1024**2
        # Bound the whole-sort statistics to this reservation inside the fixed arena (new natives);
        # older natives allocate outside the arena with plain cudaMalloc.
        bounded = {"workspace_limit_bytes": statistics_bytes} if getattr(native, "final_integration_tensor_statistics_workspace", False) else {}
        with store.workspace(statistics_bytes, label="II final location/scale") as reservation:
            with store.acquire_device(outputs["pixels"]) as tensor:
                final_statistics = np.asarray(_diagnostic_with_arena_reclaim(store, (outputs["pixels"],),
                    lambda: native.final_integration_tensor_statistics(tensor, False, **bounded)))
        tensor = None
        metrics = measurement["metrics"]
        with store.workspace(4096, label="II diagnostic metadata"):
            scalars = native.final_integration_diagnostic_scalars(final_statistics,
                metrics["noiseScaleLow"], metrics["noiseScaleHigh"], transfer_context=context)
        audit["diagnostics"] = {"measurement": measurement, "statistics": final_statistics.tolist(),
            "finalNoiseEstimateRK": metrics["noise"], "finalNoiseAlgorithmRK": metrics["noiseAlgorithm"],
            "finalLocationEstimateRK": float(final_statistics[0]), "finalScaleEstimateRK": float(scalars[0]),
            "finalNoiseScaleEstimateLowRK": metrics["noiseScaleLow"], "finalNoiseScaleEstimateHighRK": metrics["noiseScaleHigh"],
            "noise_scale_scalar": float(scalars[1]),
            "finalPSFTotalFluxEstimateRK": metrics["PSFTotalFlux"],
            "finalPSFTotalPowerFluxEstimateRK": metrics["PSFTotalPowerFlux"],
            "finalPSFTotalMeanFluxEstimateRK": metrics["PSFTotalMeanFlux"],
            "finalPSFTotalMeanPowerFluxEstimateRK": metrics["PSFTotalMeanPowerFlux"],
            "finalPSFMStarEstimateRK": metrics["MStar"], "finalPSFNStarEstimateRK": metrics["NStar"],
            "finalPSFCountRK": metrics["PSFCount"], "referenceNoiseReductionRK": 0., "medianNoiseReductionRK": 0.,
            "referenceSNRIncrementRK": 0., "averageSNRIncrementRK": 0., "legacy_gain_fields_populated": False,
            "metadata_scalar_finalization_backend": "cuda", "input_noise_estimates": None if integration_metrics is None else
                [integration_metrics[i]["metrics"].get("noise") for i in active]}
    audit["status"] = "succeeded"
    return StoreIntegrationResult(outputs, final_masks, audit, statistics, drizzle)
