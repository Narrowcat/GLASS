"""File-based numerical stages for controlled WBPP comparisons.

These endpoints execute individual algorithms. They do not estimate an XNML
model or substitute for the complete WBPP workflow. NPY samples use PixInsight
normalized image units and top-down coordinates; no implicit DN conversion.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping

from glass.api import (
    API_VERSION, GlassAPIError, _atomic_json, _child_environment, _process_options,
)

STAGES = ("calibrate_flat", "calibrate_light", "ln_apply", "gesd_rejection", "integration",
          "prepared_integration")

CALIBRATION_PARAMETERS = [
    "calibrate_dark", "optimize_darks", "input_pedestal_dn", "bias_pedestal_dn",
    "dark_pedestal_dn", "output_pedestal_dn",
]
LIGHT_CALIBRATION_PARAMETERS = [
    *CALIBRATION_PARAMETERS, "flat_pedestal_dn", "flat_scale_clipping_factor",
    "output_pedestal_mode", "auto_pedestal_limit",
]


def stage_schema() -> dict[str, Any]:
    return {
        "api_version": API_VERSION,
        "scope": "individual_numerical_stages",
        "sample_units": "normalized",
        "coordinate_convention": "top_down_integer_pixel_centers",
        "input_format": "NPY numeric arrays; allow_pickle=False",
        "stages": {
            "calibrate_flat": {
                "required_inputs": ["image"], "optional_inputs": ["master_bias", "master_dark"],
                "backends": ["cpu", "cuda"], "parameters": CALIBRATION_PARAMETERS,
                "description": "Calibrate one flat before master integration, with explicit DN16 pedestals.",
                "native_dependency": False,
            },
            "calibrate_light": {
                "required_inputs": ["image"],
                "optional_inputs": ["master_bias", "master_dark", "master_flat"],
                "backends": ["cpu", "cuda"], "parameters": LIGHT_CALIBRATION_PARAMETERS,
                "description": "Calibrate with supplied masters; CUDA computes flat statistics and automatic pedestal.",
                "native_dependency": False,
                "unsupported": ["dark_optimization", "overscan", "CFA", "cosmetic_correction"],
            },
            "prepared_integration": {
                "required_inputs": ["manifest"], "backends": ["cuda"],
                "parameters": ["ESD_Outliers_4", "ESD_Significance_4", "minWeight"],
                "options": ["tile_rows"],
                "description": "Stream native registered XISF/XNML and supplied PSF weights through CUDA.",
            },
            "ln_apply": {
                "required_inputs": ["image", "xnml"], "backends": ["cpu", "cuda"],
                "parameters": ["origin", "channel", "arithmetic", "output_dtype"],
                "arithmetic": {"values": ["pcl_xy", "imageintegration"], "default": "pcl_xy"},
                "output_dtype": {"values": ["float32", "float64"], "default": "float64"},
                "description": "Apply supplied XNML, including spline/bias/global coefficients.",
            },
            "gesd_rejection": {
                "required_inputs": ["stack"], "optional_inputs": ["valid_mask"],
                "backends": ["cpu", "cuda"],
                "parameters": ["ESD_Outliers_4", "ESD_Significance_4"],
                "description": "Return the native-probed ImageIntegration GESD mask; range clipping is separate.",
            },
            "integration": {
                "required_inputs": ["stack"], "optional_inputs": ["weights", "valid_mask"],
                "backends": ["cpu", "cuda"],
                "parameters": ["ESD_Outliers_4", "ESD_Significance_4", "minWeight"],
                "description": "Average/GESD, range-low=0, supplied weights, identity normalization.",
            },
        },
        "wbpp_equivalence": "not_certified",
    }


def _calibration_parameters(params: dict[str, Any]) -> dict[str, Any]:
    """Validate scalar controls before creating output or starting a worker."""
    for key, value in params.items():
        if key in {"calibrate_dark", "optimize_darks"}:
            valid = type(value) is bool
        elif key == "output_pedestal_mode":
            valid = value in ("literal", "auto")
        elif key == "flat_scale_clipping_factor":
            valid = type(value) in (int, float) and 0 <= value <= 0.25
        elif key == "auto_pedestal_limit":
            valid = type(value) in (int, float) and 0 < value <= 0.01
        elif key == "output_pedestal_dn":
            valid = (type(value) in (int, float) and 0 <= value <= 65535
                     and value == int(value))
        else:
            valid = type(value) in (int, float) and -65535 <= value <= 65535
        if not valid:
            raise GlassAPIError("invalid_request", f"Invalid calibration parameter {key}.")
    if params.get("optimize_darks", False):
        raise GlassAPIError("unsupported_parameter", "Dark optimization is not implemented.")
    if params.get("output_pedestal_mode", "literal") == "auto" and params.get("output_pedestal_dn", 0):
        raise GlassAPIError("conflicting_parameters", "Automatic pedestal cannot also specify a literal value.")
    return dict(params)


def _validate(request: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(request, Mapping):
        raise GlassAPIError("invalid_request", "Stage request must be an object.")
    allowed = {"api_version", "stage", "backend", "inputs", "parameters", "output_dir",
               "sample_units", "timeout_seconds", "options"}
    if set(request) - allowed:
        raise GlassAPIError("invalid_request", "Unknown stage request fields.")
    if request.get("api_version") != API_VERSION:
        raise GlassAPIError("unsupported_api_version", 'api_version must be "1".')
    stage = request.get("stage")
    if stage not in STAGES:
        raise GlassAPIError("unsupported_stage", f"stage must be one of {STAGES}.")
    if request.get("sample_units") != "normalized":
        raise GlassAPIError("invalid_units", "Explicit sample_units='normalized' is required.")
    backend = request.get("backend", "cuda")
    spec = stage_schema()["stages"][stage]
    if backend not in spec["backends"]:
        raise GlassAPIError("unsupported_backend", f"{stage} supports {spec['backends']}.")
    inputs = request.get("inputs")
    required = set(spec["required_inputs"])
    permitted = required | set(spec.get("optional_inputs", []))
    if not isinstance(inputs, dict) or not required <= inputs.keys() or inputs.keys() - permitted:
        raise GlassAPIError("invalid_request", f"{stage} requires inputs {sorted(required)}.")
    resolved = {}
    for key, value in inputs.items():
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise GlassAPIError("invalid_request", f"inputs.{key} requires a file path.")
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise GlassAPIError("input_not_found", str(path))
        suffix = {"xnml": ".xnml", "manifest": ".json"}.get(key, ".npy")
        if path.suffix.lower() != suffix:
            raise GlassAPIError("unsupported_input", f"inputs.{key} requires {suffix}.")
        resolved[key] = str(path)
    params = request.get("parameters", {})
    if not isinstance(params, dict) or params.keys() - set(spec["parameters"]):
        raise GlassAPIError("unsupported_parameter", f"Supported parameters: {spec['parameters']}")
    if stage in {"calibrate_flat", "calibrate_light"}:
        params = _calibration_parameters(params)
        if params.get("calibrate_dark", False) and not {"master_bias", "master_dark"} <= inputs.keys():
            raise GlassAPIError("invalid_request", "calibrate_dark requires both master_bias and master_dark.")
        for key, source_key in (("bias_pedestal_dn", "master_bias"),
                                ("dark_pedestal_dn", "master_dark"),
                                ("flat_pedestal_dn", "master_flat")):
            if params.get(key, 0) and source_key not in inputs:
                raise GlassAPIError("invalid_request", f"{key} requires {source_key}.")
        if "flat_scale_clipping_factor" in params and "master_flat" not in inputs:
            raise GlassAPIError("invalid_request", "flat_scale_clipping_factor requires master_flat.")
        if "auto_pedestal_limit" in params and params.get("output_pedestal_mode", "literal") != "auto":
            raise GlassAPIError("invalid_request", "auto_pedestal_limit requires automatic pedestal mode.")
    elif stage == "ln_apply":
        origin = params.get("origin", [0, 0])
        if not isinstance(origin, (list, tuple)) or len(origin) != 2 or any(
            type(v) is not int or v < 0 for v in origin
        ):
            raise GlassAPIError("invalid_request", "origin requires nonnegative integer [x,y].")
        channel = params.get("channel", 0)
        if type(channel) is not int or channel < 0:
            raise GlassAPIError("invalid_request", "channel requires a nonnegative integer.")
        arithmetic = params.get("arithmetic", "pcl_xy")
        dtype = params.get("output_dtype", "float64")
        if arithmetic not in ("pcl_xy", "imageintegration") or dtype not in ("float32", "float64"):
            raise GlassAPIError("invalid_request", "Unsupported LN arithmetic or output_dtype.")
        params = {"origin": list(origin), "channel": channel,
                  "arithmetic": arithmetic, "output_dtype": dtype}
    else:
        from glass.wbpp_parameters import validate_parameters
        params = validate_parameters(params, target="wbpp")
        for key in ("ESD_Outliers_4", "ESD_Significance_4"):
            if key in params and not 0 < params[key] < 1:
                raise GlassAPIError("invalid_request", f"{key} must be inside (0,1).")
    options = request.get("options", {})
    if not isinstance(options, dict) or options.keys() - set(spec.get("options", [])):
        raise GlassAPIError("invalid_request", f"Supported options: {spec.get('options', [])}")
    if "tile_rows" in options and (type(options["tile_rows"]) is not int
                                   or not 1 <= options["tile_rows"] <= 256):
        raise GlassAPIError("invalid_request", "tile_rows must be an integer in [1,256].")
    target = request.get("output_dir")
    if not isinstance(target, str) or not target.strip() or "\0" in target:
        raise GlassAPIError("invalid_request", "output_dir requires a new directory path.")
    output = Path(target).expanduser().resolve()
    if output.exists():
        raise GlassAPIError("output_exists", f"Use a new output directory: {output}")
    if any(Path(path).is_relative_to(output) for path in resolved.values()):
        raise GlassAPIError("overlapping_paths", "Stage output must not contain its inputs.")
    timeout = request.get("timeout_seconds", 1800)
    if type(timeout) not in (int, float) or not 0 < timeout <= 604800:
        raise GlassAPIError("invalid_request", "timeout_seconds must be finite and in (0,604800].")
    return {"api_version": API_VERSION, "stage": stage, "backend": backend, "inputs": resolved,
            "parameters": params, "output_dir": str(output), "sample_units": "normalized",
            "timeout_seconds": timeout, "options": options}


def run_stage(request: Mapping[str, Any]) -> dict[str, Any]:
    """Run one stage in a disposable process; no CUDA initialization in caller."""
    normalized = _validate(request)
    output = Path(normalized["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    _atomic_json(output / "request.json", normalized)
    started = time.perf_counter()
    result = {"api_version": API_VERSION, "stage": normalized["stage"],
              "backend": normalized["backend"], "output_dir": str(output),
              "scope": "individual_numerical_stage", "wbpp_equivalence": "not_certified"}
    with (output / "engine.log").open("w", encoding="utf-8") as log:
        try:
            child = subprocess.run(
                [sys.executable, "-m", "glass.wbpp_stages", str(output / "request.json")],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                env=_child_environment(), timeout=normalized["timeout_seconds"],
                check=False, **_process_options(),
            )
            payload = output / "stage_result.json"
            if payload.exists():
                result.update(json.loads(payload.read_text(encoding="utf-8")))
            else:
                result.update(status="failed", error={"code": "stage_crashed",
                              "message": f"Child exited {child.returncode}; see engine.log."})
            if child.returncode and result.get("status") == "succeeded":
                result.update(status="failed", error={"code": "stage_crashed",
                              "message": f"Child exited {child.returncode}."})
        except subprocess.TimeoutExpired:
            result.update(status="timed_out", error={"code": "timeout", "message": "Stage timed out."})
    result["elapsed_seconds"] = round(time.perf_counter() - started, 6)
    result["log_path"] = str(output / "engine.log")
    _atomic_json(output / "result.json", result)
    return result


def _hash_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _execute(request: dict) -> dict:
    import numpy as np

    inputs = request["inputs"]
    output = Path(request["output_dir"])
    params = request["parameters"]
    cuda = request["backend"] == "cuda"
    evidence = {key: {"path": path, "sha256": _hash_file(path)} for key, path in inputs.items()}
    if request["stage"] == "prepared_integration":
        from glass.engine.wbpp_replay import execute
        result = execute(inputs["manifest"], output / "products", wbpp_parameters=params,
                         tile_rows=request.get("options", {}).get("tile_rows", 32))
        return {"status": "succeeded", "actual_backend": "cuda", "inputs": evidence,
                "replay": result, "wbpp_equivalence": "not_certified"}

    def load(key: str) -> np.ndarray:
        array = np.load(inputs[key], mmap_mode="r", allow_pickle=False)
        if array.dtype.kind not in "fbiu" or array.ndim not in (1, 2, 3) or 0 in array.shape:
            raise ValueError(f"{key} requires a nonempty real numerical array with 1-3 dimensions.")
        return array

    metadata: dict[str, Any] = {}
    products = {}
    if request["stage"] in {"calibrate_flat", "calibrate_light"}:
        if cuda:
            from glass.engine import wbpp_gpu as calibration
        else:
            from glass.engine import wbpp_calibration as calibration
        image = load("image")
        masters = {key: load(key) for key in ("master_bias", "master_dark", "master_flat")
                   if key in inputs}
        if image.ndim != 2 or any(value.ndim != 2 for value in masters.values()):
            raise ValueError("Calibration images require shape [height,width].")
        calibrated = getattr(calibration, request["stage"])(image, **masters, **params)
        products["calibrated"] = calibrated.pixels
        metadata = {**calibrated.audit, "native_process_executed": False,
                    "masters_source": "supplied_arrays", "master_generation_executed": False,
                    "cosmetic_correction_executed": False}
    elif request["stage"] == "ln_apply":
        from glass.engine.wbpp_local_normalization import read_xnml
        model = read_xnml(inputs["xnml"])
        image = load("image")
        if image.ndim != 2:
            raise ValueError("image requires shape [height,width].")
        kwargs = {"origin": tuple(params["origin"]), "channel": params["channel"],
                  "arithmetic": params["arithmetic"], "dtype": params["output_dtype"]}
        if cuda:
            from glass.engine.wbpp_gpu import apply_ln
            products["normalized"] = apply_ln(image, model, **kwargs)
        else:
            products["normalized"] = model.apply(image, **kwargs)
        metadata = {"algorithm": "xnml_bicubic_bspline", "model_source": "external_xnml",
                    "estimator_executed": False, "effective_scale": model.scale,
                    "reference_geometry": [model.reference_width, model.reference_height],
                    "data_version": model.data_version, "origin": params["origin"],
                    "arithmetic": params["arithmetic"], "output_dtype": params["output_dtype"]}
    else:
        from glass.engine.wbpp_integration import IntegrationConfig, generalized_esd, integrate_stack
        stack = load("stack")
        if stack.ndim not in (2, 3) or not 2 <= stack.shape[0] <= 512:
            raise ValueError("stack requires shape [2..512,pixels] or [2..512,height,width].")
        stack = np.asarray(stack, dtype=np.float32)
        valid = load("valid_mask") if "valid_mask" in inputs else None
        if valid is not None and (valid.dtype != bool or valid.shape != stack.shape):
            raise ValueError("valid_mask must be boolean with the stack shape.")
        fraction = params.get("ESD_Outliers_4", 0.3)
        alpha = params.get("ESD_Significance_4", 0.05)
        if request["stage"] == "gesd_rejection":
            if cuda:
                from glass.engine.wbpp_gpu import generalized_esd_mask
                products["rejected"] = generalized_esd_mask(
                    stack, valid=np.isfinite(stack) if valid is None else valid & np.isfinite(stack),
                    outliers_fraction=fraction, alpha=alpha,
                )
            else:
                flat = stack.reshape(stack.shape[0], -1)
                eligible = np.isfinite(flat)
                if valid is not None:
                    eligible &= valid.reshape(flat.shape)
                rejected = np.zeros(flat.shape, dtype=bool)
                for pixel in range(flat.shape[1]):
                    indices = np.flatnonzero(eligible[:, pixel])
                    rejected[indices, pixel] = generalized_esd(
                        flat[indices, pixel], outliers_fraction=fraction, alpha=alpha,
                    ).rejected
                products["rejected"] = rejected.reshape(stack.shape)
            metadata = {"algorithm": "gesd_imageintegration", "range_clipping_executed": False,
                        "sample_precision": "float32", "statistics_precision": "float64",
                        "effective_parameters": {"ESD_Outliers_4": fraction, "ESD_Significance_4": alpha}}
        else:
            weights = load("weights") if "weights" in inputs else None
            if cuda:
                from glass.engine.wbpp_gpu import generalized_esd_mask, weighted_average
                weights = np.ones(stack.shape[0]) if weights is None else np.asarray(weights)
                minimum = params.get("minWeight", 0)
                if (weights.shape != (stack.shape[0],) or not np.isfinite(weights).all()
                        or np.any(weights < 0) or not 0 <= minimum <= 1):
                    raise ValueError("Require finite nonnegative per-frame weights and minWeight in [0,1].")
                relative = weights / weights.max() if weights.max() else np.zeros_like(weights)
                active = (weights > 0) & (relative >= minimum)
                eligible = np.isfinite(stack) & (stack > 0)
                eligible &= active.reshape((stack.shape[0],) + (1,) * (stack.ndim - 1))
                if valid is not None:
                    eligible &= valid
                rejected = generalized_esd_mask(stack, valid=eligible,
                                               outliers_fraction=fraction, alpha=alpha)
                accepted = eligible & ~rejected
                products.update(weighted_average(stack, weights, accepted))
                products.update(accepted=accepted, statistical_rejected=rejected)
                metadata = {"algorithm": "gesd_imageintegration_weighted_average",
                            "output_normalization": "none", "rejection_normalization": "none",
                            "weights_source": inputs.get("weights", "equal"), "range_low": 0,
                            "range_endpoints": "inclusive_rejection", "empty_pixel": "nan",
                            "gpu_stages": ["statistical_rejection", "weighted_average"]}
            else:
                result = integrate_stack(
                    stack, config=IntegrationConfig(esd_outliers_fraction=fraction, esd_alpha=alpha,
                                                   min_relative_weight=params.get("minWeight", 0)),
                    weights=weights, weights_source=inputs.get("weights", "equal"), valid_mask=valid,
                )
                for name in ("image", "accepted", "coverage", "weight_sum"):
                    products[name] = getattr(result, name)
                products["statistical_rejected"] = (
                    result.reasons["statistical_low"] | result.reasons["statistical_high"]
                )
                metadata = result.metadata
    files = {}
    for name, array in products.items():
        path = output / (name + ".npy")
        np.save(path, array, allow_pickle=False)
        files[name] = {"path": str(path), "shape": list(array.shape), "dtype": str(array.dtype),
                       "sha256": _hash_file(path)}
    return {"status": "succeeded", "actual_backend": request["backend"], "inputs": evidence,
            "outputs": files, "metadata": metadata, "wbpp_equivalence": "not_certified"}


def _main() -> int:
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        result = _execute(request)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        result = {"status": "failed", "error": {"code": getattr(exc, "code", "stage_failed"),
                  "message": str(exc)}}
    _atomic_json(Path(request["output_dir"]) / "stage_result.json", result)
    return 0 if result["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(_main())
