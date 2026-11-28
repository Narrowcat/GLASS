"""Independent CUDA ImageCalibration signal/noise and SubframeSelector metrics.

Pixels, wavelets, MMT backgrounds, robust scales and PSF fitting are evaluated
from the supplied image. This module never consumes native metric caches.
Host code validates configuration, transports arrays and assembles audit records.
Catalog statistics, ordering and final scientific formulas execute on CUDA.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
import sys
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend


STAT_COLUMNS = (
    "median", "MAD", "stdDev", "mean", "avgDev", "noiseScaleLow", "noiseScaleHigh",
    "noiseKSigma", "noiseKSigmaFraction", "noise", "noiseFraction", "mrsLayers",
    "MStar", "SnResidual", "NStar", "residualCount", "modelWidth", "modelHeight",
    "unclippedCount", "minimum", "maximum", "ssMedian", "ssMedianMeanDev",
)
VECTOR_COLUMNS = ("count", "median", "mad", "mean", "stddev", "sum", "sum_squares",
                  "avgdev", "minimum", "maximum", "sn")


class MeasurementError(RuntimeError):
    """A valid input frame cannot supply scientifically usable measurements."""

    code = "measurement_failed"


@dataclass(frozen=True)
class MeasurementParameters:
    noise_algorithm: str = "mrs"
    noise_convolution: str = "nonseparable_rounded_fma"
    background_scale: int = 256
    psf_model: str = "moffat4"
    psf_growth: float = 1.0
    max_stars: int = 24576
    saturation_threshold: float = 1.0
    saturation_relative: bool = False
    ic_noise_layers: int = 1
    ss_psf_model: str = "moffat4"
    ss_max_psf_fits: int = 8000
    trimming_factor: float = .1
    pedestal_dn: float = 0.0
    # ImageCalibration measures after pedestal addition and clipping. SS only
    # subtracts the known output pedestal from its location estimate.
    ic_detector_options: dict[str, Any] | None = None
    ss_detector_options: dict[str, Any] | None = None


@dataclass(frozen=True)
class IntegrationMeasurementParameters:
    """Current II controls used when inherited IC metadata are unavailable."""

    noise_algorithm: str = "mrs"
    psf_model: str = "moffat4"
    psf_structure_layers: int = 5
    mrs_min_data_fraction: float = .01
    ignore_noise_metadata: bool = False


INTEGRATION_WEIGHT_MODES = ("PSFSignalWeight", "PSFSNR", "PSFScaleSNR", "SNREstimate")


def integration_measurement_parameters(
    parameters: IntegrationMeasurementParameters | dict | None = None,
) -> IntegrationMeasurementParameters:
    """Pure validation shared by workflow contracts and direct component calls."""
    if parameters is None:
        parameters = IntegrationMeasurementParameters()
    if isinstance(parameters, dict):
        extra = set(parameters) - {field.name for field in fields(IntegrationMeasurementParameters)}
        if extra:
            raise ValueError(f"unknown integration measurement parameters: {sorted(extra)}")
        parameters = IntegrationMeasurementParameters(**parameters)
    if not isinstance(parameters, IntegrationMeasurementParameters):
        raise TypeError("parameters must be IntegrationMeasurementParameters, dict, or None")
    if parameters.noise_algorithm not in ("ksigma", "mrs", "nstar"):
        raise ValueError("unsupported II noise algorithm")
    if parameters.psf_model not in {*FWTM_FACTORS, "auto"}:
        raise ValueError("unsupported II PSF model")
    if (isinstance(parameters.psf_structure_layers, (bool, np.bool_)) or
            not isinstance(parameters.psf_structure_layers, (int, np.integer)) or
            not 1 <= parameters.psf_structure_layers <= 8):
        raise ValueError("II psf_structure_layers must be an integer in [1,8]")
    if isinstance(parameters.mrs_min_data_fraction, (bool, np.bool_)) or parameters.mrs_min_data_fraction != .01:
        raise ValueError("Only native baseline mrs_min_data_fraction=0.01 is currently supported")
    if not isinstance(parameters.ignore_noise_metadata, (bool, np.bool_)):
        raise ValueError("ignore_noise_metadata must be boolean")
    return parameters


def _parameters(parameters: MeasurementParameters | dict | None) -> MeasurementParameters:
    if parameters is None:
        parameters = MeasurementParameters()
    if isinstance(parameters, dict):
        unknown = set(parameters) - {field.name for field in fields(MeasurementParameters)}
        if unknown:
            raise ValueError(f"unknown measurement parameters: {sorted(unknown)}")
        parameters = MeasurementParameters(**parameters)
    if not isinstance(parameters, MeasurementParameters):
        raise TypeError("parameters must be MeasurementParameters, dict, or None")
    if parameters.noise_algorithm not in ("ksigma", "mrs", "nstar"):
        raise ValueError("noise_algorithm must be ksigma, mrs, or nstar")
    if parameters.noise_convolution not in NOISE_CONVOLUTIONS:
        raise ValueError("unsupported noise_convolution")
    if parameters.psf_model not in {*FWTM_FACTORS, "auto"}:
        raise ValueError("unsupported IC psf_model")
    if parameters.ss_psf_model not in FWHM_FACTORS:
        raise ValueError("unsupported SS psf_model")
    if parameters.background_scale not in (32, 64, 128, 192, 256, 384, 512, 768, 1024):
        raise ValueError("unsupported background_scale")
    for name, low, high in (("psf_growth", .1, 10), ("saturation_threshold", .1, 1),
                            ("trimming_factor", 0, 1), ("pedestal_dn", 0, 65535)):
        value = getattr(parameters, name)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"invalid {name}")
    for name, high in (("max_stars", 1000000), ("ss_max_psf_fits", 1000000), ("ic_noise_layers", 4)):
        value = getattr(parameters, name)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 <= value <= high:
            raise ValueError(f"invalid {name}")
    if not isinstance(parameters.saturation_relative, (bool, np.bool_)):
        raise ValueError("saturation_relative must be boolean")
    return parameters


def config_from_wbpp(parameters: dict | None = None, *, pedestal_dn: float = 0) -> MeasurementParameters:
    """Validate the WBPP request and select its fixed IC/SS process defaults.

    WBPP structure/sensitivity controls belong to StarAlignment. They do not
    change SubframeSelector or ImageCalibration measurement configuration.
    ``pedestal_dn`` is the actual calibration output pedestal, not WBPP's
    formula-weight ``pedestal`` parameter.
    """
    from glass.wbpp_parameters import validate_parameters
    validate_parameters(parameters or {}, target="wbpp")
    return _parameters(MeasurementParameters(pedestal_dn=pedestal_dn))


def _native():
    native = _backend()
    if not getattr(native, "cuda_measurement_statistics", False):
        raise CUDAUnavailableError("CUDA extension does not include independent measurement statistics")
    return native


def _is_device_tensor(value: Any) -> bool:
    """Check the loaded native type without loading/querying CUDA or __array__."""
    native = sys.modules.get("_glass_wbpp_native")
    tensor_type = getattr(native, "DeviceTensor", None)
    return tensor_type is not None and isinstance(value, tensor_type)


def _device_image_spec(image: Any, *, minimum: int = 1) -> tuple[int, int]:
    if not _is_device_tensor(image):
        raise TypeError("device image must be an explicit native DeviceTensor")
    shape = tuple(image.shape)
    if (len(shape) != 2 or min(shape) < minimum or math.prod(shape) > 2**31 - 1
            or np.dtype(image.dtype) != np.dtype(np.float32)):
        raise ValueError("device image must be a nonempty 2-D float32 tensor with fewer than 2^31 pixels")
    return shape


def _workspace_limit(value: int | None, default: int, *, name: str = "workspace_limit_bytes") -> int:
    if value is None:
        return default
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer byte reservation")
    return int(value)


def measurement_workspace_estimate(shape: tuple[int, int], *, subframe_only: bool = False) -> dict[str, Any]:
    """CPU admission suggestion; native allocator enforces the actual byte cap.

    The margin covers four wavelet/smooth pairs, robust-scale/sort temporaries,
    and background repair. It is not a claim about measured peak allocation.
    An insufficient admission raises a resource error; no scientific fallback.
    """
    if (len(shape) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v <= 0 for v in shape)
            or math.prod(shape) > 2**31 - 1):
        raise ValueError("measurement workspace requires a positive 2-D shape")
    pixels = math.prod(shape)
    if not isinstance(subframe_only, (bool, np.bool_)):
        raise ValueError("subframe_only must be boolean")
    return {"suggested_limit_bytes": (32 if subframe_only else 128) * pixels + 64 * 1024**2,
            "normalized_output_bytes": 4 * pixels,
            "cap_enforcement": "all_device_vectors_and_Thrust_algorithm_temporaries",
            "insufficient_limit": "measurement_workspace_budget_exceeded"}


def _measurement_workspace_options(limits: dict[str, int] | None) -> dict[str, dict[str, int]]:
    if limits is None:
        return {"statistics": {}, "detector": {}, "psf": {}, "summary": {}}
    if not isinstance(limits, dict) or set(limits) - {"statistics", "detector", "psf", "summary", "detector_candidates", "psf_candidates"}:
        raise ValueError("workspace_limits must contain statistics/detector/psf byte reservations")
    result = {"statistics": {}, "detector": {}, "psf": {}, "summary": {}}
    for key, value in limits.items():
        target = key.removesuffix("_candidates")
        name = "workspace_bytes" if key.endswith("_candidates") else "workspace_limit_bytes"
        result[target][name] = _workspace_limit(value, 1, name=key)
    return result


def catalog_workspace_estimate(count: int) -> dict[str, int]:
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or not 0 <= count <= 2**31 - 1:
        raise ValueError("catalog workspace requires an int32 sample count")
    return {"suggested_limit_bytes": 128 * int(count) + 1024**2}


def measurement_pipeline_workspace_estimate(shape, *, context: str = "ss", input_is_xisf: bool = False,
        parameters=None, detector_workspace_bytes: int | None = None,
        psf_workspace_bytes: int | None = None, include_statistics_diagnostics: bool = True) -> dict[str, Any]:
    """Plan one sequential IC/SS/II call, excluding its already owned input.

    Candidate buffers are included in their operator caps. The normalization
    output, when requested, remains live across the sequential operators and
    is added once. A native cap enforces each admission suggestion; it is not
    an assertion about previously measured peak or guaranteed success.
    """
    from glass.engine.wbpp_star_detector import detector_workspace_estimate, _validated_options
    from glass.engine.wbpp_psf import psf_workspace_estimate
    if not isinstance(include_statistics_diagnostics, (bool, np.bool_)):
        raise ValueError("include_statistics_diagnostics must be boolean")
    if not include_statistics_diagnostics and context != "ss":
        raise ValueError("Required-only pixel statistics are supported only for SS")
    statistics = measurement_workspace_estimate(shape, subframe_only=not include_statistics_diagnostics)
    if not isinstance(input_is_xisf, (bool, np.bool_)):
        raise ValueError("input_is_xisf must be boolean")
    if context == "integration":
        integration_measurement_parameters(parameters)
        maximum_candidates = _validated_options(None)["max_candidates"]
        maximum_fits = maximum_candidates
    elif context in ("ic", "ss"):
        config = _parameters(parameters)
        ic = _validated_options(config.ic_detector_options)
        ss = _validated_options(config.ss_detector_options)
        maximum_candidates = ic["max_candidates"] if context == "ic" else max(ic["max_candidates"], ss["max_candidates"])
        maximum_fits = min(config.max_stars or maximum_candidates, maximum_candidates)
        if context == "ss":
            maximum_fits = max(maximum_fits, min(config.ss_max_psf_fits or maximum_candidates, maximum_candidates))
    else:
        raise ValueError("workspace context must be ic, ss, or integration")
    detector = detector_workspace_estimate(shape, options={"max_candidates": maximum_candidates}, workspace_bytes=detector_workspace_bytes)
    psf = psf_workspace_estimate(shape, maximum_fits, workspace_bytes=psf_workspace_bytes)
    limits = {"statistics": statistics["suggested_limit_bytes"], "detector": detector["suggested_limit_bytes"],
              "psf": psf["suggested_limit_bytes"], "summary": catalog_workspace_estimate(maximum_fits)["suggested_limit_bytes"],
              "detector_candidates": detector["candidate_workspace_limit_bytes"],
              "psf_candidates": psf["candidate_workspace_limit_bytes"]}
    normalized_bytes = statistics["normalized_output_bytes"] if input_is_xisf else 0
    return {"workspace_limits": limits, "normalization_output_bytes": normalized_bytes,
            "reserve_bytes": max(limits[key] for key in ("statistics", "detector", "psf", "summary")) + normalized_bytes,
            "maximum_fits_for_admission": maximum_fits,
            "accounting": "input excluded; sequential operator caps overlap by max; normalization output added once"}


def _record_workspace(records: dict | None, name: str, value: dict) -> None:
    if records is not None:
        records.setdefault(name, []).append(dict(value))


def _summary_workspace(image: Any, workspaces: dict, records: dict) -> dict:
    return ({"workspace_anchor": image, "_workspace_records": records, **workspaces["summary"]}
            if _is_device_tensor(image) else {})


def vector_statistics_gpu(values: ArrayLike) -> dict[str, float]:
    """GPU median/MAD/Sn and stable sums, for finite source-catalog values."""
    data = np.asarray(values)
    if data.ndim != 1 or np.iscomplexobj(data):
        raise ValueError("statistics input must be a real vector")
    result = _native().measurement_vector_statistics(np.ascontiguousarray(data, dtype=np.float64))
    return dict(zip(VECTOR_COLUMNS, map(float, result), strict=True))


def robust_sn_gpu(values: ArrayLike) -> float:
    """PCL finite-sample Sn, before the N*=2.03636*Sn normalization."""
    return vector_statistics_gpu(values)["sn"]


def morphology_vectors_gpu(sx: ArrayLike, sy: ArrayLike, *, model: str = "moffat4",
                           workspace_anchor: Any = None, workspace_limit_bytes: int | None = None,
                           _workspace_records: dict | None = None) -> np.ndarray:
    """FWHM/eccentricity from fitted axes with native SS Float64 arithmetic."""
    if model not in FWHM_FACTORS:
        raise ValueError("unsupported SS psf_model")
    major, minor = np.asarray(sx), np.asarray(sy)
    if (major.ndim != 1 or minor.shape != major.shape or
            np.iscomplexobj(major) or np.iscomplexobj(minor)):
        raise ValueError("PSF axes must be matching real vectors")
    axes = np.ascontiguousarray(np.column_stack((major, minor)), dtype=np.float64)
    if np.any(~np.isfinite(axes)) or np.any(axes <= 0) or np.any(major < minor):
        raise ValueError("PSF axes must be finite, positive, and major >= minor")
    if workspace_anchor is not None:
        _device_image_spec(workspace_anchor)
        limit = _workspace_limit(workspace_limit_bytes, catalog_workspace_estimate(len(axes))["suggested_limit_bytes"])
        packet = _native().measurement_morphology_device(workspace_anchor, axes, FWHM_FACTORS[model], workspace_limit_bytes=limit)
        _record_workspace(_workspace_records, "morphology", packet["workspace"])
        return packet["values"]
    return _native().measurement_morphology(axes, FWHM_FACTORS[model])


def pedestal_corrected_median(median: float, pedestal_dn: float) -> float:
    """Convert the CUDA image location using the native scalar FMA on device."""
    if not math.isfinite(median) or not math.isfinite(pedestal_dn) or not 0 <= pedestal_dn <= 65535:
        raise ValueError("invalid median or output pedestal")
    return float(_native().measurement_location_snr(float(median), float(pedestal_dn), 0., 0., 0., True)[0])



NOISE_CONVOLUTIONS = {"separable": 0, "separable_fma": 1,
                      "nonseparable_rounded": 2, "nonseparable_rounded_fma": 3,
                      "nonseparable_exact": 4, "nonseparable_exact_fma": 5}


def normalize_xisf_input_gpu(image: ArrayLike) -> Any:
    """Apply the default Float32 XISF reader boundary on CUDA.

    NaN, both infinities and negative zero become positive zero, then samples
    are clipped to [0,1]. Final-image diagnostics may explicitly reuse this
    operation on a disposable copy after output rescaling; the process output
    is never replaced. Nondefault XISF ranges/hints are outside this explicit
    default reader profile.
    """
    if _is_device_tensor(image):
        _device_image_spec(image)
        native = _native()
        if not getattr(native, "cuda_measurement_device_inputs", False):
            raise CUDAUnavailableError("CUDA extension does not include device-input measurement")
        return native.measurement_normalize_xisf_device(image)
    source = np.asarray(image)
    if source.ndim != 2 or not source.size or np.iscomplexobj(source):
        raise ValueError("XISF input must be a nonempty real 2-D array")
    return _native().measurement_normalize_xisf(np.ascontiguousarray(source, dtype=np.float32))


def background_statistics_gpu(
    image: ArrayLike, *, scale: int = 256, noise_algorithm: str = "mrs",
    background: bool = True, trimming_factor: float = .1,
    noise_convolution: str = "separable_fma", ic_arithmetic: bool = False,
    integration_mrs: bool = False,
    workspace_limit_bytes: int | None = None,
) -> dict[str, Any]:
    """Compute image statistics, wavelet noise and optional M*/N* on CUDA."""
    device_input = _is_device_tensor(image)
    if device_input:
        shape = _device_image_spec(image)
    else:
        source = np.asarray(image)
        if source.ndim != 2 or not source.size or np.iscomplexobj(source):
            raise ValueError("measurement image must be a nonempty real 2-D array")
    _parameters({"background_scale": scale, "noise_algorithm": noise_algorithm,
                 "trimming_factor": trimming_factor, "noise_convolution": noise_convolution})
    if not isinstance(background, (bool, np.bool_)):
        raise ValueError("background must be boolean")
    if not isinstance(ic_arithmetic, (bool, np.bool_)):
        raise ValueError("ic_arithmetic must be boolean")
    if not isinstance(integration_mrs, (bool, np.bool_)):
        raise ValueError("integration_mrs must be boolean")
    arguments = (int(scale),
        {"ksigma": 0, "mrs": 1, "nstar": 2}[noise_algorithm], bool(background), float(trimming_factor),
        NOISE_CONVOLUTIONS[noise_convolution], bool(ic_arithmetic), bool(integration_mrs))
    workspace = None
    if device_input:
        native = _native()
        if not getattr(native, "cuda_measurement_device_inputs", False):
            raise CUDAUnavailableError("CUDA extension does not include device-input measurement")
        limit = _workspace_limit(workspace_limit_bytes, measurement_workspace_estimate(shape)["suggested_limit_bytes"])
        packet = native.measurement_statistics_device(image, *arguments, workspace_limit_bytes=limit)
        values, workspace = packet["values"], packet["workspace"]
    else:
        if workspace_limit_bytes is not None:
            raise ValueError("workspace_limit_bytes requires a DeviceTensor input")
        values = _native().measurement_statistics(np.ascontiguousarray(source, dtype=np.float32), *arguments)
    result = dict(zip(STAT_COLUMNS, map(float, values), strict=True))
    result["noiseAlgorithm"] = "N-star" if result["mrsLayers"] == -1 else "MRS" if result["mrsLayers"] else "K-Sigma"
    result["audit"] = {"backend": "cuda", "pixel_statistics_backend": "cuda",
                       "scalar_finalization_backend": "cuda",
                       "native_runtime_required": False, "cpu_fallback": False,
                       "background_evaluated": bool(background), "equivalence": "under_validation",
                       "noise_convolution": noise_convolution, "ic_arithmetic": bool(ic_arithmetic),
                       "mrs_acceptance": "float32_product_integer_threshold" if integration_mrs else "double_fraction"}
    if workspace is not None:
        result["audit"].update(device_input=True, device_workspace=dict(workspace))
    return result


def normalize_xisf_device_gpu(image: Any) -> Any:
    """Explicit immutable DeviceTensor read-boundary output in the same job."""
    _device_image_spec(image)
    return normalize_xisf_input_gpu(image)


def background_statistics_device_gpu(image: Any, **options) -> dict[str, Any]:
    """Explicit device input; never invokes NumPy conversion on image pixels."""
    _device_image_spec(image)
    return background_statistics_gpu(image, **options)


def subframe_statistics_device_gpu(image: Any, *, trimming_factor: float = .1,
        workspace_limit_bytes: int | None = None) -> dict[str, Any]:
    """Only SS extrema/location/deviation; no additional IC/noise diagnostics."""
    shape = _device_image_spec(image)
    _parameters({"trimming_factor": trimming_factor})
    native = _native()
    if not getattr(native, "cuda_measurement_subframe_statistics", False):
        raise CUDAUnavailableError("CUDA extension does not include required SS pixel statistics")
    limit = _workspace_limit(workspace_limit_bytes, measurement_workspace_estimate(shape, subframe_only=True)["suggested_limit_bytes"])
    packet = native.measurement_subframe_statistics_device(image, float(trimming_factor), workspace_limit_bytes=limit)
    result = dict(zip(STAT_COLUMNS[19:], map(float, packet["values"]), strict=True))
    result["audit"] = {"backend": "cuda", "device_input": True, "cpu_fallback": False,
        "native_runtime_required": False, "statistics_scope": "required_SS_pixel_statistics",
        "device_workspace": dict(packet["workspace"])}
    return result


def _rcr_mean_deviation(values: np.ndarray, *, workspace_anchor: Any = None,
                        workspace_limit_bytes: int | None = None,
                        _workspace_records: dict | None = None, cooperative: bool = False) -> tuple[float, float, dict]:
    if not isinstance(cooperative, (bool, np.bool_)):
        raise ValueError("cooperative RCR must be boolean")
    data = np.ascontiguousarray(values, dtype=np.float64)
    if workspace_anchor is not None:
        _device_image_spec(workspace_anchor)
        limit = _workspace_limit(workspace_limit_bytes, catalog_workspace_estimate(len(data))["suggested_limit_bytes"])
        native = _native()
        if cooperative and not getattr(native, "cuda_measurement_rcr_cooperative", False):
            raise CUDAUnavailableError("CUDA extension does not include cooperative measurement RCR")
        packet = native.measurement_rcr_summary_device(workspace_anchor, data, workspace_limit_bytes=limit,
            **({"cooperative": True} if cooperative else {}))
        values = packet["values"]
        routing = ("serial_requested" if not cooperative else "serial_small_vector" if len(data) < 64
                   else "serial_capacity" if len(data) > 8192 else "cooperative_with_complete_serial_numeric_guard")
        _record_workspace(_workspace_records, "rcr", {**packet["workspace"],
            "cooperative_requested": bool(cooperative), "routing_policy": routing,
            "actual_implementation": routing if routing.startswith("serial_") else "not_exposed_by_summary_api"})
    else:
        if cooperative:
            raise ValueError("cooperative RCR requires an explicit workspace DeviceTensor")
        values = _native().measurement_rcr_summary(data)
    mean, deviation, count, sigma = map(float, values)
    if count <= 0:
        raise MeasurementError("PSF morphology rejection retained no measurements")
    return mean, deviation, {"retained": int(count), "total": len(data), "sigma": sigma}



def rcr_triplet_device_gpu(workspace_anchor: Any, vectors: Any, *, rcr_context: Any,
                           workspace_limit_bytes: int | None = None,
                           _workspace_records: dict | None = None) -> tuple:
    """Opt-in SS scheduling, preserving the existing three metric tuples."""
    _device_image_spec(workspace_anchor)
    if np.iscomplexobj(vectors):
        raise ValueError("RCR triplet requires real metadata vectors")
    data = np.ascontiguousarray(vectors, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] != 3:
        raise ValueError("RCR triplet requires three equally sized metadata vectors")
    native = _native()
    if not getattr(native, "cuda_measurement_rcr_context_experimental", False):
        raise CUDAUnavailableError("CUDA extension does not include experimental RCR context")
    requirements = native.measurement_rcr_context_requirements(rcr_context.max_count, data.shape[1])
    limit = _workspace_limit(workspace_limit_bytes, requirements["suggested_triplet_workspace_limit_bytes"])
    packet = rcr_context.summarize_triplet(workspace_anchor, data, workspace_limit_bytes=limit)
    _record_workspace(_workspace_records, "rcr_triplet", {**packet["workspace"], "routing_policy": packet["routing"]})
    summaries = []
    for row in packet["values"]:
        mean, deviation, count, sigma = map(float, row)
        if count <= 0:
            raise MeasurementError("PSF morphology rejection retained no measurements")
        summaries.append((mean, deviation, {"retained": int(count), "total": data.shape[1], "sigma": sigma}))
    return tuple(summaries)

def rcr_probe_device_gpu(workspace_anchor: Any, values: ArrayLike, *, cooperative: bool = False,
                         workspace_limit_bytes: int | None = None) -> dict[str, Any]:
    """Opt-in algorithm diagnostic: summaries, intervals, iterations and mask.

    This does not change any IC/SS/LN/II production default or input vector.
    Routing beyond block capacity or numeric guards executes the full old GPU
    algorithm. Returned masks index the original host metadata vector.
    """
    _device_image_spec(workspace_anchor)
    if not isinstance(cooperative, (bool, np.bool_)):
        raise ValueError("cooperative RCR must be boolean")
    data = np.asarray(values)
    if data.ndim != 1 or np.iscomplexobj(data):
        raise ValueError("RCR probe requires a real metadata vector")
    native = _native()
    if not getattr(native, "cuda_measurement_rcr_cooperative", False):
        raise CUDAUnavailableError("CUDA extension does not include measurement RCR diagnostics")
    limit = _workspace_limit(workspace_limit_bytes, catalog_workspace_estimate(len(data))["suggested_limit_bytes"])
    return dict(native.measurement_rcr_probe_device(workspace_anchor, np.ascontiguousarray(data, dtype=np.float64),
        workspace_limit_bytes=limit, cooperative=bool(cooperative)))



FWHM_FACTORS = {"gaussian": 2.3548200450309493, "moffat25": 1.1305006161394060,
                "moffat4": .8699588840921645, "moffat6": .6998915581984769,
                "moffat8": .6016900619596693, "moffat10": .5358113941912513,
                "moffat15": 1.5328418730817597, "lorentzian": 2.}
FWTM_FACTORS = {"gaussian": 4.291932052578694, "moffat25": 2.459175822514185,
                "moffat4": 1.764402913213331, "moffat6": 1.367917055412454,
                "moffat8": 1.155026289161115, "moffat10": 1.017694279819175,
                "moffat15": 3.816589489904712, "lorentzian": 6.}


def _signal_metrics(psfs: dict, statistics: dict, growth: float, *, workspace_anchor: Any = None,
                    workspace_limit_bytes: int | None = None, _workspace_records: dict | None = None) -> dict[str, Any]:
    if not np.any(psfs["valid"]):
        raise MeasurementError("no valid signal PSF fits; a signal weight cannot be calculated")
    # Column packing is transport only. CUDA compacts valid rows, orders them,
    # computes aperture means, rejects/winsorizes and evaluates all formulas.
    rows = np.ascontiguousarray(np.column_stack([psfs[name] for name in
        ("valid", "signal", "sx", "sy", "fwtmx", "fwtmy")]), dtype=np.float64)
    arguments = (float(growth), FWTM_FACTORS.get(psfs["model"], 0.), statistics["noise"], statistics["MStar"], statistics["NStar"])
    if workspace_anchor is not None:
        _device_image_spec(workspace_anchor)
        limit = _workspace_limit(workspace_limit_bytes, catalog_workspace_estimate(len(rows))["suggested_limit_bytes"])
        packet = _native().measurement_signal_metrics_device(workspace_anchor, rows, *arguments, workspace_limit_bytes=limit)
        values = packet["values"]
        _record_workspace(_workspace_records, "signal", packet["workspace"])
    else:
        values = _native().measurement_signal_metrics(rows, *arguments)
    flux, power, mean_flux, mean_power, count, weight, psfsnr, lo, hi = map(float, values)
    count, lo, hi = int(count), int(lo), int(hi)
    if not count or hi <= lo:
        raise MeasurementError("PSF mean-flux rejection retained no measurements")
    weight = weight if math.isfinite(weight) else None
    psfsnr = psfsnr if math.isfinite(psfsnr) else None
    return {"PSFSignalWeight": weight, "PSFSNR": psfsnr,
            "PSFTotalFlux": flux, "PSFTotalPowerFlux": power,
            "PSFTotalMeanFlux": mean_flux, "PSFTotalMeanPowerFlux": mean_power,
            "PSFCount": count, "MStar": statistics["MStar"], "Mstar": statistics["MStar"], "NStar": statistics["NStar"],
            "noise": statistics["noise"], "noiseFraction": statistics["noiseFraction"],
            "noiseScaleLow": statistics["noiseScaleLow"], "noiseScaleHigh": statistics["noiseScaleHigh"],
            "noiseAlgorithm": statistics["noiseAlgorithm"],
            "meanFluxRCR": {"retained_begin": lo, "retained_end": hi, "winsorized": lo+count-hi},
            "valid_signal_weight": weight is not None,
            "signal_weight_error": None if weight is not None else "zero_background_or_noise"}


def _independent_ic_metadata(document: dict, frame_id: str) -> dict:
    if not isinstance(document, dict):
        raise TypeError("inherited_metadata must be an independent IC measurement document")
    audit = document.get("audit", {})
    if (document.get("frame_id") != frame_id or audit.get("producer") != "glass" or
            audit.get("native_measurements_imported") is not False):
        raise ValueError("inherited metadata must be independently computed for this frame")
    ic = document.get("ic")
    if not isinstance(ic, dict):
        raise ValueError("inherited document has no IC metadata")
    required = ("noise", "noiseScaleLow", "noiseScaleHigh", "PSFTotalFlux", "PSFTotalPowerFlux",
                "PSFTotalMeanFlux", "PSFTotalMeanPowerFlux", "PSFCount", "MStar", "NStar")
    for name in required:
        value = ic.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"inherited IC metadata has invalid {name}")
    if "PSFSignalWeight" not in ic or "PSFSNR" not in ic:
        raise ValueError("inherited IC metadata is missing signal weights")
    return dict(ic)


def measure_ic_frame_gpu(
    image: ArrayLike, frame_id: str, *, parameters: MeasurementParameters | dict | None = None,
    include_catalogs: bool = False,
    workspace_limits: dict[str, int] | None = None,
    _prepare_psf: bool = False,
) -> dict[str, Any]:
    """Measure IC output before later image processing, without running SS."""
    from glass.engine.wbpp_star_detector import detect_stars_gpu
    from glass.engine.wbpp_psf import fit_psf_catalog_gpu
    config = _parameters(parameters)
    workspaces = _measurement_workspace_options(workspace_limits)
    workspace_records = {}
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ValueError("frame_id must be a nonempty string")
    if not isinstance(include_catalogs, (bool, np.bool_)):
        raise ValueError("include_catalogs must be boolean")
    stats = background_statistics_gpu(image, scale=config.background_scale,
        noise_algorithm=config.noise_algorithm, trimming_factor=config.trimming_factor,
        noise_convolution=config.noise_convolution, ic_arithmetic=True, **workspaces["statistics"])
    options = {"noise_layers": config.ic_noise_layers, "allow_clustered_sources": True,
               "no_local_maxima_detection": True}
    options.update(config.ic_detector_options or {})
    options.update(upper_limit=config.saturation_threshold, upper_limit_relative=config.saturation_relative)
    stars = detect_stars_gpu(image, options=options, **workspaces["detector"])
    if _prepare_psf:
        return PreparedFixedPSFMeasurement("ic", frame_id, config, stats, stars,
            workspaces, include_catalogs=include_catalogs)
    psfs = fit_psf_catalog_gpu(image, stars["stars"][:config.max_stars or None],
        model=config.psf_model, growth=config.psf_growth, **workspaces["psf"])
    return _finish_ic_measurement(image, frame_id, config, stats, stars, psfs,
        workspaces, include_catalogs=include_catalogs)


def _finish_ic_measurement(image, frame_id, config, stats, stars, psfs, workspaces,
        *, include_catalogs=False, shared_psf_record=None):
    workspace_records = {}
    if _is_device_tensor(image):
        _record_workspace(workspace_records, "statistics", stats["audit"]["device_workspace"])
        _record_workspace(workspace_records, "detector", stars["audit"]["device_workspace"])
        _record_workspace(workspace_records, "psf", shared_psf_record if shared_psf_record is not None else psfs["device_workspace"])
    ic = _signal_metrics(psfs, stats, config.psf_growth, **_summary_workspace(image, workspaces, workspace_records))
    catalog = {"detected": len(stars["stars"]), "fitted": ic["PSFCount"]}
    if include_catalogs:
        catalog.update(detector=stars, psf=psfs)
    return {"schema_version": 1, "frame_id": frame_id, "context": "ImageCalibration_output",
        "ic": ic, "statistics": stats, "catalogs": {"ic": catalog},
        "audit": {"producer": "glass", "backend": "cuda", "cpu_fallback": False,
            "native_measurements_imported": False, "native_runtime_required": False,
            "signal_weight_backend": "cuda", "catalog_statistics_backend": "cuda",
            "background_scalar_finalization_backend": "cuda", "parameters": asdict(config),
            **({"device_workspace_records": workspace_records} if _is_device_tensor(image) else {}),
            "equivalence": "under_validation"}}



def measure_calibrated_frame_gpu(
    image: ArrayLike, frame_id: str, *, parameters: MeasurementParameters | dict | None = None,
    include_catalogs: bool = False, inherited_ic_metadata: bool = True,
    inherited_metadata: dict | None = None, input_is_xisf: bool = False,
    workspace_limits: dict[str, int] | None = None, rcr_context: Any = None,
    _defer_rcr: bool = False, include_statistics_diagnostics: bool = True,
    _prepare_psf: bool = False,
) -> dict[str, Any]:
    """Measure a complete normalized calibrated frame without PixInsight.

    IC signal/noise and SS morphology use separate detector/fitter profiles.
    With ``inherited_ic_metadata=True``, SS reuses independently calculated IC
    signal/noise values. False runs the native SS fallback measurement profile
    and returns ``ic=None``. It never fabricates IC metadata for an uncalibrated
    frame. Undefined native
    infinite weights become null with a machine-readable reason.
    """
    if rcr_context is not None and not _is_device_tensor(image):
        raise ValueError("RCR context is supported only for device SS measurement")
    if _defer_rcr and (rcr_context is None or not _is_device_tensor(image)):
        raise ValueError("Deferred SS RCR requires a device image and RCR context")
    from glass.engine.wbpp_star_detector import detect_stars_gpu
    from glass.engine.wbpp_psf import fit_psf_catalog_gpu
    config = _parameters(parameters)
    workspaces = _measurement_workspace_options(workspace_limits)
    workspace_records = {}
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ValueError("frame_id must be a nonempty string")
    if not isinstance(include_catalogs, (bool, np.bool_)):
        raise ValueError("include_catalogs must be boolean")
    if not isinstance(inherited_ic_metadata, (bool, np.bool_)):
        raise ValueError("inherited_ic_metadata must be boolean")
    if not isinstance(input_is_xisf, (bool, np.bool_)):
        raise ValueError("input_is_xisf must be boolean")
    if not isinstance(include_statistics_diagnostics, (bool, np.bool_)):
        raise ValueError("include_statistics_diagnostics must be boolean")
    prior_ic = None
    if inherited_metadata is not None:
        if not inherited_ic_metadata:
            raise ValueError("inherited_metadata conflicts with inherited_ic_metadata=False")
        prior_ic = _independent_ic_metadata(inherited_metadata, frame_id)
        defaults = MeasurementParameters()
        prior_parameters = inherited_metadata.get("audit", {}).get("parameters", {})
        for name in ("noise_algorithm", "noise_convolution", "background_scale", "psf_model",
                     "psf_growth", "max_stars", "saturation_threshold", "saturation_relative",
                     "ic_noise_layers", "ic_detector_options"):
            if (getattr(config, name) != getattr(defaults, name) and
                    getattr(config, name) != prior_parameters.get(name)):
                raise ValueError(f"{name} cannot override inherited IC metadata")
    if not inherited_ic_metadata:
        defaults = MeasurementParameters()
        for name in ("noise_algorithm", "noise_convolution", "background_scale", "psf_model",
                     "psf_growth", "max_stars", "saturation_threshold", "saturation_relative",
                     "ic_noise_layers", "ic_detector_options"):
            if getattr(config, name) != getattr(defaults, name):
                raise ValueError(f"{name} configures IC and is not applied by standalone SS")
    if not include_statistics_diagnostics and (prior_ic is None or not _is_device_tensor(image)):
        raise ValueError("Required-only SS statistics need a device image and validated inherited IC metadata")
    if _prepare_psf and (prior_ic is None or input_is_xisf):
        raise ValueError("SS PSF preparation requires prior independent IC metadata and an already normalized image")
    if input_is_xisf:
        image = normalize_xisf_input_gpu(image)
    if include_statistics_diagnostics:
        stats = background_statistics_gpu(image, scale=config.background_scale,
            noise_algorithm=config.noise_algorithm, trimming_factor=config.trimming_factor,
            noise_convolution=config.noise_convolution if inherited_ic_metadata else "separable_fma",
            ic_arithmetic=bool(inherited_ic_metadata), **workspaces["statistics"])
    else:
        stats = subframe_statistics_device_gpu(image, trimming_factor=config.trimming_factor,
            **workspaces["statistics"])
    ic_options = {"noise_layers": config.ic_noise_layers if inherited_ic_metadata else 0, "allow_clustered_sources": True,
                  "no_local_maxima_detection": True}
    ic_options.update(config.ic_detector_options or {})
    ic_options["upper_limit"] = config.saturation_threshold if inherited_ic_metadata else 1.
    ic_options["upper_limit_relative"] = config.saturation_relative if inherited_ic_metadata else False
    if prior_ic is None:
        ic_stars = detect_stars_gpu(image, options=ic_options, **workspaces["detector"])
        ic_catalog = ic_stars["stars"][:(config.max_stars or None) if inherited_ic_metadata else None]
        ic_psfs = fit_psf_catalog_gpu(image, ic_catalog, model=config.psf_model, growth=config.psf_growth, **workspaces["psf"])
        if _is_device_tensor(image):
            _record_workspace(workspace_records, "signal_detector", ic_stars["audit"]["device_workspace"])
            _record_workspace(workspace_records, "signal_psf", ic_psfs["device_workspace"])
        ic = _signal_metrics(ic_psfs, stats, config.psf_growth, **_summary_workspace(image, workspaces, workspace_records))
        ic_summary = {"detected": len(ic_stars["stars"]), "fitted": ic["PSFCount"]}
        if include_catalogs:
            ic_summary.update({"detector": ic_stars, "psf": ic_psfs})
    else:
        ic = prior_ic
        prior_catalog = inherited_metadata.get("catalogs", {}).get("ic") or {}
        ic_summary = {name: prior_catalog[name] for name in ("detected", "fitted") if name in prior_catalog}
        if include_catalogs:
            ic_summary.update({name: prior_catalog[name] for name in ("detector", "psf") if name in prior_catalog})
    ss_options = dict(config.ss_detector_options or {})
    if ss_options.get("allow_clustered_sources", False):
        ss_options["no_local_maxima_detection"] = True
    ss_stars = detect_stars_gpu(image, options=ss_options, **workspaces["detector"])
    ss_catalog = ss_stars["stars"][:config.ss_max_psf_fits or None]
    if _prepare_psf:
        return PreparedFixedPSFMeasurement("ss", frame_id, config, stats, ss_stars,
            workspaces, include_catalogs=include_catalogs, ic=ic, ic_summary=ic_summary,
            ic_options=ic_options, inherited_ic_metadata=inherited_ic_metadata,
            input_is_xisf=input_is_xisf, prior_ic=prior_ic,
            include_statistics_diagnostics=include_statistics_diagnostics,
            workspace_records=workspace_records)
    ss_psfs = fit_psf_catalog_gpu(image, ss_catalog, model=config.ss_psf_model,
        reject_duplicates=False, center_offset=0., centroid_filter=False, tolerance=1e-8, **workspaces["psf"])
    return _finish_ss_measurement(image, frame_id, config, stats, ss_stars, ss_psfs,
        workspaces, include_catalogs=include_catalogs, ic=ic, ic_summary=ic_summary,
        ic_options=ic_options, inherited_ic_metadata=inherited_ic_metadata,
        input_is_xisf=input_is_xisf, prior_ic=prior_ic,
        include_statistics_diagnostics=include_statistics_diagnostics,
        workspace_records=workspace_records, rcr_context=rcr_context, _defer_rcr=_defer_rcr)


def _finish_ss_measurement(image, frame_id, config, stats, ss_stars, ss_psfs, workspaces,
        *, include_catalogs, ic, ic_summary, ic_options, inherited_ic_metadata,
        input_is_xisf, prior_ic, include_statistics_diagnostics, workspace_records,
        rcr_context=None, _defer_rcr=False, shared_psf_record=None):
    if _is_device_tensor(image):
        _record_workspace(workspace_records, "statistics", stats["audit"]["device_workspace"])
        _record_workspace(workspace_records, "detector", ss_stars["audit"]["device_workspace"])
        _record_workspace(workspace_records, "psf", shared_psf_record if shared_psf_record is not None else ss_psfs["device_workspace"])
    valid = ss_psfs["valid"]
    if not np.any(valid):
        raise MeasurementError("no valid SS PSF fits")
    summary_workspace = _summary_workspace(image, workspaces, workspace_records)
    morphology = morphology_vectors_gpu(ss_psfs["sx"][valid], ss_psfs["sy"][valid], model=config.ss_psf_model, **summary_workspace)
    fwhm, eccentricity = morphology[:, 0], morphology[:, 1]
    # Validated measurement-only scheduling. The native numeric/capacity guards
    # still evaluate the complete original vector. IC/LN/II and host SS retain
    # their old route, and every scientific parameter/counter is unchanged.
    rcr_workspace = {**summary_workspace, "cooperative": _is_device_tensor(image)}
    if _defer_rcr:
        vectors = np.array((fwhm, eccentricity, ss_psfs["mad"][valid]), dtype=np.float64, order="C", copy=True)
        vectors.flags.writeable = False
        (fwhm_mean, fwhm_dev, fwhm_rcr), (ecc_mean, ecc_dev, ecc_rcr), (residual, residual_dev, residual_rcr) = ((None, None, None),) * 3
    elif rcr_context is not None:
        if not _is_device_tensor(image):
            raise ValueError("RCR context is supported only for device SS measurement")
        summaries = rcr_triplet_device_gpu(image, (fwhm, eccentricity, ss_psfs["mad"][valid]),
            rcr_context=rcr_context,
            workspace_limit_bytes=summary_workspace.get("workspace_limit_bytes"),
            _workspace_records=workspace_records)
        (fwhm_mean, fwhm_dev, fwhm_rcr), (ecc_mean, ecc_dev, ecc_rcr), (residual, residual_dev, residual_rcr) = summaries
    else:
        fwhm_mean, fwhm_dev, fwhm_rcr = _rcr_mean_deviation(fwhm, **rcr_workspace)
        ecc_mean, ecc_dev, ecc_rcr = _rcr_mean_deviation(eccentricity, **rcr_workspace)
        residual, residual_dev, residual_rcr = _rcr_mean_deviation(ss_psfs["mad"][valid], **rcr_workspace)
    location_arguments = (
        stats["ssMedian"], config.pedestal_dn, ic["noiseScaleLow"], ic["noiseScaleHigh"],
        ic["noise"], bool(inherited_ic_metadata))
    if _is_device_tensor(image):
        limit = _workspace_limit(workspaces["summary"].get("workspace_limit_bytes"), catalog_workspace_estimate(0)["suggested_limit_bytes"])
        packet = _native().measurement_location_snr_device(image, *location_arguments, workspace_limit_bytes=limit)
        location_values = packet["values"]
        _record_workspace(workspace_records, "location_snr", packet["workspace"])
    else:
        location_values = _native().measurement_location_snr(*location_arguments)
    location, snr = map(float, location_values)
    ss = {**ic, "FWHM": fwhm_mean, "FWHMMeanDev": fwhm_dev,
          "eccentricity": ecc_mean, "eccentricityMeanDev": ecc_dev,
          "numberOfStars": len(ss_stars["stars"]), "numberOfPSFFits": int(np.count_nonzero(valid)),
          "starResidual": residual, "starResidualMeanDev": residual_dev,
          "median": location,
          "mad": stats["ssMedianMeanDev"], "medianMeanDev": stats["ssMedianMeanDev"], "SNR": snr,
          "morphologyRCR": {"FWHM": fwhm_rcr, "eccentricity": ecc_rcr, "starResidual": residual_rcr}}
    catalogs = {"ic": ic_summary,
                "ss": {"detected": ss["numberOfStars"], "fitted": ss["numberOfPSFFits"]}}
    if include_catalogs:
        catalogs["ss"].update({"detector": ss_stars, "psf": ss_psfs})
    if not inherited_ic_metadata:
        catalogs["ss_signal"] = catalogs["ic"]
        catalogs["ic"] = None
    assembled = {"schema_version": 1, "frame_id": frame_id, "ic": ic if inherited_ic_metadata else None,
            "signal": ic, "ss": ss,
            "statistics": stats, "catalogs": catalogs,
            "audit": {"producer": "glass", "backend": "cuda", "cpu_fallback": False,
                      "native_runtime_required": False, "native_measurements_imported": False,
                      "signal_weight_and_ss_summary_backend": "cuda", "catalog_statistics_backend": "cuda",
                      "background_scalar_finalization_backend": "cuda",
                      **({"device_workspace_records": workspace_records} if _is_device_tensor(image) else {}),
                      "host_operations": ["validation", "array_transport", "convergence_branching", "scheduling", "json_assembly"],
                      "equivalence": "under_validation", "parameters": asdict(config),
                      "inherited_ic_metadata": bool(inherited_ic_metadata),
                      "input_reader_normalization": "xisf_default_cuda" if input_is_xisf else "none_process_pixels",
                      "ic_metadata_inherited_from_prior_stage": prior_ic is not None,
                      "statistics_diagnostics_included": bool(include_statistics_diagnostics),
                      "ss_signal_source": "independently_computed_ic_metrics" if inherited_ic_metadata else "standalone_ss_recomputation",
                      "signal_detector_options": ic_options,
                      "units": {"FWHM": "pixel", "median": "normalized", "noise": "normalized",
                                "mad": "trimmed_mean_absolute_deviation_not_MAD"}}}
    return DeferredSSMeasurement(assembled, vectors) if _defer_rcr else assembled


class PreparedFixedPSFMeasurement:
    """One-shot CPU draft between detection and fitting; holds no device owner."""

    def __init__(self, kind, frame_id, config, stats, stars, workspaces, **options):
        self.kind, self.frame_id = kind, frame_id
        self.data = dict(config=config, stats=stats, stars=stars, workspaces=workspaces, options=options)
        self.catalog = stars["stars"][:(config.max_stars if kind == "ic" else config.ss_max_psf_fits) or None]
        self.psf_options = (dict(model=config.psf_model, growth=config.psf_growth) if kind == "ic" else
            dict(model=config.ss_psf_model, reject_duplicates=False, center_offset=0., centroid_filter=False, tolerance=1e-8))
        self.state = "waiting_psf"

    def cancel(self):
        self.data = self.catalog = None
        self.state = "cancelled"

    def finalize(self, image, psfs, *, shared_psf_record=None, rcr_context=None, defer_rcr=False):
        if self.state != "waiting_psf":
            raise RuntimeError("PSF measurement draft has already been consumed or cancelled")
        _device_image_spec(image)
        if self.kind == "ss" and defer_rcr and rcr_context is None:
            raise ValueError("Deferred SS RCR requires the original job RCR context")
        data = self.data
        try:
            if self.kind == "ic":
                result = _finish_ic_measurement(image, self.frame_id, data["config"], data["stats"],
                    data["stars"], psfs, data["workspaces"], shared_psf_record=shared_psf_record, **data["options"])
            else:
                result = _finish_ss_measurement(image, self.frame_id, data["config"], data["stats"],
                    data["stars"], psfs, data["workspaces"], shared_psf_record=shared_psf_record,
                    rcr_context=rcr_context, _defer_rcr=defer_rcr, **data["options"])
        except BaseException:
            self.cancel()
            raise
        self.data = self.catalog = None
        self.state = "finalized"
        return result


def prepare_fixed_psf_measurement_device_gpu(image, frame_id, *, ic=False, **options):
    """Compute the original statistics and detector once, before a fitting cohort."""
    _device_image_spec(image)
    measure = measure_ic_frame_gpu if ic else measure_calibrated_frame_gpu
    return measure(image, frame_id, _prepare_psf=True, **options)


class DeferredSSMeasurement:
    """One-shot CPU metadata draft; owns no image or native context."""
    def __init__(self, assembled, vectors):
        self.assembled, self.vectors = assembled, vectors
        self.state = "waiting_rcr_batch"

    def cancel(self):
        self.vectors = None
        self.assembled = None
        self.state = "cancelled"

    def finalize(self, summaries, *, workspace=None, implementations=None):
        if self.state != "waiting_rcr_batch":
            raise RuntimeError("SS draft has already been consumed or cancelled")
        if isinstance(summaries, BaseException):
            self.cancel()
            raise summaries
        if len(summaries) != 3:
            raise ValueError("SS finalization requires three complete RCR summaries")
        assembled = self.assembled
        for metric, deviation, summary in zip(("FWHM", "eccentricity", "starResidual"),
                ("FWHMMeanDev", "eccentricityMeanDev", "starResidualMeanDev"), summaries):
            mean, dev, rejection = summary
            assembled["ss"][metric] = mean
            assembled["ss"][deviation] = dev
            assembled["ss"]["morphologyRCR"][metric] = rejection
        if workspace is not None:
            # Batch workspace is reported once by the group, never charged to
            # every frame or added as overlapping per-frame stage time.
            assembled["audit"]["rcr_batch"] = {"scope": "group_shared_workspace",
                "actual_implementations": implementations}
        self.vectors = None
        self.assembled = None
        self.state = "finalized"
        return assembled


def prepare_calibrated_frame_device_gpu(image, frame_id, **options):
    _device_image_spec(image)
    return measure_calibrated_frame_gpu(image, frame_id, _defer_rcr=True, **options)


def rcr_batch_workspace_limit_gpu(rcr_context, drafts):
    """Sum ragged explicit reservations with opaque Thrust headroom."""
    native = _native()
    return max(4 * 1024**2, sum(int(native.measurement_rcr_context_requirements(
        rcr_context.max_count, draft.vectors.shape[1])["suggested_triplet_workspace_limit_bytes"])
        for draft in drafts))


def finalize_calibrated_batch_device_gpu(anchor, drafts, *, rcr_context, workspace_limit_bytes):
    """Run one native batch; return independent scientific failures per frame."""
    _device_image_spec(anchor)
    limit = _workspace_limit(workspace_limit_bytes, 0)
    if workspace_limit_bytes is None or limit <= 0:
        raise ValueError("SS batch requires an explicit positive workspace cap")
    if any(d.state != "waiting_rcr_batch" for d in drafts):
        raise RuntimeError("SS batch contains an already consumed draft")
    try:
        packet = rcr_context.summarize_batch(anchor, [d.vectors for d in drafts], workspace_limit_bytes=limit)
        values = np.asarray(packet["values"])
        if (values.dtype != np.float64 or values.shape != (len(drafts), 3, 4)
                or len(packet["implementations"]) != len(drafts)):
            raise RuntimeError("Malformed native SS RCR batch summaries")
    except BaseException:
        for draft in drafts:
            draft.cancel()
        raise
    outcomes = []
    for frame, draft in enumerate(drafts):
        summaries = []
        for row in values[frame]:
            mean, deviation, count, sigma = map(float, row)
            if count <= 0:
                summaries = MeasurementError("PSF morphology rejection retained no measurements")
                break
            summaries.append((mean, deviation, {"retained": int(count), "total": draft.vectors.shape[1], "sigma": sigma}))
        try:
            outcomes.append(draft.finalize(summaries, workspace=packet["workspace"],
                implementations=packet["implementations"][frame]))
        except MeasurementError as error:
            outcomes.append(error)
    return outcomes, packet["workspace"]


def measure_integration_frame_gpu(
    image: ArrayLike, frame_id: str, *, weighting: str = "PSFSignalWeight",
    inherited_metadata: dict | None = None, relative_scale: float | None = None,
    parameters: IntegrationMeasurementParameters | dict | None = None, require_weight: bool = True,
    input_is_xisf: bool = False,
    workspace_limits: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Measure raw II weights for a registered image, independently of SS.

    Complete independently computed IC metadata can be reused, matching native
    II's default behavior. Absent/ignored metadata are recomputed from these
    registered pixels using II's own noise and signal profiles. Relative scale
    is the current Double value from the independent LN model, not a new PSF
    match or a Float32 conversion. Returned weights are not normalized here.
    """
    from glass.engine.wbpp_psf import fit_psf_catalog_gpu
    from glass.engine.wbpp_star_detector import detect_stars_gpu

    config = integration_measurement_parameters(parameters)
    workspaces = _measurement_workspace_options(workspace_limits)
    workspace_records = {}
    if not isinstance(require_weight, (bool, np.bool_)):
        raise ValueError("require_weight must be boolean")
    if not isinstance(input_is_xisf, (bool, np.bool_)):
        raise ValueError("input_is_xisf must be boolean")
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ValueError("frame_id must be a nonempty string")
    if weighting not in INTEGRATION_WEIGHT_MODES:
        raise ValueError(f"unsupported measured II weight mode: {weighting}")
    if relative_scale is not None and (isinstance(relative_scale, (bool, np.bool_)) or
            not isinstance(relative_scale, (int, float, np.number)) or
            not math.isfinite(relative_scale) or relative_scale <= 0):
        raise ValueError("LN relative_scale must be finite and positive")
    if weighting == "PSFScaleSNR" and relative_scale is None:
        raise ValueError("PSFScaleSNR requires the independent LN relative_scale")
    if _is_device_tensor(image):
        _device_image_spec(image)
        source = image
    else:
        source = np.asarray(image)
        if source.ndim != 2 or not source.size or np.iscomplexobj(source):
            raise ValueError("integration measurement image must be a nonempty real 2-D array")
    if input_is_xisf:
        source = normalize_xisf_input_gpu(source)

    inherited = {}
    if inherited_metadata is not None:
        if not isinstance(inherited_metadata, dict):
            raise TypeError("inherited_metadata must be an independent measurement document")
        audit = inherited_metadata.get("audit", {})
        if (inherited_metadata.get("frame_id") != frame_id or audit.get("producer") != "glass" or
                audit.get("native_measurements_imported") is not False):
            raise ValueError("inherited metadata must be independently computed for this frame")
        if not config.ignore_noise_metadata:
            inherited = inherited_metadata.get("ic") or {}

    def positive_fields(names):
        return all(isinstance(inherited.get(name), (int, float)) and
                   math.isfinite(inherited[name]) and inherited[name] > 0 for name in names)

    signal_names = ("PSFTotalFlux", "PSFTotalPowerFlux", "PSFTotalMeanFlux",
                    "PSFTotalMeanPowerFlux", "PSFCount", "MStar", "NStar")
    reuse_signal = positive_fields(signal_names)
    reuse_noise = positive_fields(("noise",))
    reuse_scale = reuse_noise and positive_fields(("noiseScaleLow", "noiseScaleHigh"))
    stats = None
    if not (reuse_signal and reuse_noise and reuse_scale):
        # II uses separable convolution, but its compiled correction multiplies
        # reciprocal constants (SS/Image's fallback correction divides).
        stats = background_statistics_gpu(source, noise_algorithm=config.noise_algorithm,
            noise_convolution="separable_fma", ic_arithmetic=True, integration_mrs=True, **workspaces["statistics"])
        if _is_device_tensor(source):
            _record_workspace(workspace_records, "statistics", stats["audit"]["device_workspace"])
    noise = inherited["noise"] if reuse_noise else stats["noise"]
    low = inherited["noiseScaleLow"] if reuse_scale else stats["noiseScaleLow"]
    high = inherited["noiseScaleHigh"] if reuse_scale else stats["noiseScaleHigh"]
    catalogs = None
    if reuse_signal:
        signal = {name: inherited[name] for name in signal_names}
    else:
        stars = detect_stars_gpu(source, options={"structure_layers": config.psf_structure_layers,
            "noise_layers": 0, "allow_clustered_sources": True,
            "no_local_maxima_detection": True, "upper_limit": 1., "upper_limit_relative": False}, **workspaces["detector"])
        psfs = fit_psf_catalog_gpu(source, stars["stars"], model=config.psf_model, **workspaces["psf"])
        if _is_device_tensor(source):
            _record_workspace(workspace_records, "detector", stars["audit"]["device_workspace"])
            _record_workspace(workspace_records, "psf", psfs["device_workspace"])
        catalogs = {"detected": len(stars["stars"]), "fitted": int(np.count_nonzero(psfs["valid"]))}
        if catalogs["fitted"]:
            signal = _signal_metrics(psfs, stats, 1., **_summary_workspace(source, workspaces, workspace_records))
        else:
            signal = {name: 0 for name in signal_names}
            signal.update(MStar=stats["MStar"], NStar=stats["NStar"])
    weight_arguments = (signal["PSFTotalFlux"], signal["PSFTotalMeanFlux"],
        noise, signal["MStar"], signal["NStar"], low, high,
        float(relative_scale) if relative_scale is not None else 0.)
    if _is_device_tensor(source):
        limit = _workspace_limit(workspaces["summary"].get("workspace_limit_bytes"), catalog_workspace_estimate(0)["suggested_limit_bytes"])
        packet = _native().measurement_integration_weights_device(source, *weight_arguments, workspace_limit_bytes=limit)
        raw = packet["values"]
        _record_workspace(workspace_records, "integration_weights", packet["workspace"])
    else:
        raw = _native().measurement_integration_weights(*weight_arguments)
    weights = {name: float(value) if math.isfinite(value) else None for name, value in
        zip(("PSFSignalWeight", "PSFSNR", "SNREstimate", "PSFScaleSNR"), raw, strict=True)}
    selected = weights[weighting]
    if require_weight and (selected is None or selected <= 0 or 1. + selected == 1.):
        raise MeasurementError(f"Zero or insignificant ImageIntegration {weighting} weight")
    metrics = {**{name: signal[name] for name in signal_names}, **weights,
        "noise": noise, "noiseScaleLow": low, "noiseScaleHigh": high,
        "noiseAlgorithm": inherited.get("noiseAlgorithm") if reuse_noise else stats["noiseAlgorithm"],
        "noiseFraction": inherited.get("noiseFraction") if reuse_noise else stats["noiseFraction"],
        "PSFScale": float(relative_scale) if relative_scale is not None else None,
        "SNR": weights["SNREstimate"]}
    return {"schema_version": 1, "frame_id": frame_id, "context": "ImageIntegration_registered",
        "metrics": metrics, "weight": {"algorithm": weighting, "value": selected, "normalized": False},
        "catalogs": catalogs,
        "audit": {"producer": "glass", "backend": "cuda", "cpu_fallback": False,
            "native_runtime_required": False, "native_measurements_imported": False,
            "weight_formula_backend": "cuda", "catalog_statistics_backend": "cuda",
            "background_scalar_finalization_backend": "cuda" if stats is not None else "inherited",
            **({"device_workspace_records": workspace_records} if _is_device_tensor(source) else {}),
            "signal_source": "independent_ic_metadata" if reuse_signal else "registered_pixels",
            "noise_source": "independent_ic_metadata" if reuse_noise else "registered_pixels",
            "noise_scale_source": "independent_ic_metadata" if reuse_scale else "registered_pixels",
            "relative_scale_source": "independent_ln_model" if relative_scale is not None else None,
            "input_reader_normalization": "xisf_default_cuda" if input_is_xisf else "none_process_pixels",
            "parameters": asdict(config), "equivalence": "under_validation"}}


def evaluate_integration_image_gpu(
    image: ArrayLike, frame_id: str = "integrated_image", *,
    parameters: IntegrationMeasurementParameters | dict | None = None,
    workspace_limits: dict[str, int] | None = None,
    clamp_domain: bool = False,
) -> dict[str, Any]:
    """II final-image signal/noise diagnostics without enforcing a valid weight.

    Zero/no-star estimates remain visible to the caller; they do not invalidate
    an already completed integration solely because no PSF weight is usable.
    Final location/scale and reference-noise ratios are integration-level data.
    After rescaling, clamp_domain permits a diagnostic-only normalized copy
    for Float32 rounding overshoot. The original image remains unchanged.
    """
    result = measure_integration_frame_gpu(image, frame_id, weighting="SNREstimate",
        parameters=parameters, require_weight=False, workspace_limits=workspace_limits,
        input_is_xisf=clamp_domain)
    if clamp_domain:
        result["audit"]["diagnostic_input_domain"] = "clamped_copy"
        result["audit"]["input_reader_normalization"] = "none_process_pixels"
    result["context"] = "ImageIntegration_final_diagnostics"
    return result


def measure_ic_frame_device_gpu(image: Any, frame_id: str, **options) -> dict[str, Any]:
    _device_image_spec(image)
    return measure_ic_frame_gpu(image, frame_id, **options)


def measure_calibrated_frame_device_gpu(image: Any, frame_id: str, **options) -> dict[str, Any]:
    _device_image_spec(image)
    return measure_calibrated_frame_gpu(image, frame_id, **options)


def measure_integration_frame_device_gpu(image: Any, frame_id: str, **options) -> dict[str, Any]:
    _device_image_spec(image)
    return measure_integration_frame_gpu(image, frame_id, **options)


def evaluate_integration_image_device_gpu(image: Any, frame_id: str = "integrated_image", *,
        parameters=None, workspace_limits: dict[str, int] | None = None,
        clamp_domain: bool = False) -> dict[str, Any]:
    _device_image_spec(image)
    return evaluate_integration_image_gpu(image, frame_id, parameters=parameters,
        workspace_limits=workspace_limits, clamp_domain=clamp_domain)
