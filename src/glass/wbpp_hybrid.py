"""Explicit native-prepared, CUDA-integrated WBPP local jobs.

This profile requires the caller's PixInsight installation. Native calibration,
measurements, registration and LN estimation are recorded as native operations;
only the separately validated final numerical stages execute in GLASS CUDA.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping
import uuid

from glass.api import (
    API_VERSION, GlassAPIError, JOB_FILE, _atomic_json, _now, _version,
    _child_environment, _process_options,
)

PROFILE = "wbpp-3.1.2-native-assisted-cuda"


def request_schema() -> dict:
    from glass.wbpp_hybrid_contract import hybrid_parameter_schema
    from glass.wbpp_group_parameters import group_override_schema, group_parameter_catalog
    parameters = hybrid_parameter_schema()
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
        "additionalProperties": False,
        "properties": {
            "api_version": {"const": API_VERSION},
            "input_root": {"type": "string", "minLength": 1},
            "output_dir": {"type": "string", "minLength": 1},
            "wbpp_parameters": parameters,
            "group_overrides": group_override_schema(),
            "options": {"type": "object", "additionalProperties": False, "properties": {
                "tile_rows": {"type": "integer", "minimum": 1, "maximum": 256, "default": 32},
                "timeout_seconds": {"type": "number", "exclusiveMinimum": 0,
                                    "maximum": 604800, "default": 7200},
                "pixinsight_executable": {"type": "string", "minLength": 1},
                "wbpp_source_root": {"type": "string", "minLength": 1},
            }},
        },
        "api_version": API_VERSION, "profile": PROFILE,
        "required": ["api_version", "input_root", "output_dir"],
        "optional": ["wbpp_parameters", "group_overrides", "options"],
        "input_scope": "monochrome FITS raw frames; PixInsight 1.9.5 build1706 / WBPP3.1.2 required",
        "options": {"tile_rows": "integer 1..256; default32",
                    "timeout_seconds": "positive number up to604800; default7200; includes preflight",
                    "pixinsight_executable": "installed PixInsight executable",
                    "wbpp_source_root": "installed BatchPreprocessing script directory"},
        "native_stages": ["master_calibration", "flat_calibration", "light_calibration",
                          "pixel_correction", "pedestal", "measurement", "frame_selection",
                          "registration", "ln_reference", "ln_estimation"],
        "cuda_stages": ["ln_application", "gesd_rejection", "weighted_average"],
        "standalone": False, "wbpp_equivalence": "not_certified",
        "wbpp_parameters_schema": parameters,
        "group_parameters_catalog": group_parameter_catalog(),
    }


def _validate(request: Mapping[str, Any]) -> dict:
    from glass.wbpp_hybrid_contract import validate_hybrid_parameters
    from glass.wbpp_group_parameters import validate_group_overrides
    if not isinstance(request, Mapping) or request.keys() - {
        "api_version", "input_root", "output_dir", "wbpp_parameters", "group_overrides", "options",
    }:
        raise GlassAPIError("invalid_request", "Unknown fields or non-object hybrid request.")
    if request.get("api_version") != API_VERSION:
        raise GlassAPIError("unsupported_api_version", 'api_version must be "1".')
    if "group_overrides" in request and request["group_overrides"] is None:
        raise GlassAPIError("invalid_group_parameter", "group_overrides must be an array; omit it for defaults.")
    paths = {}
    for key in ("input_root", "output_dir"):
        value = request.get(key)
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise GlassAPIError("invalid_request", f"{key} must be a nonempty path.")
        paths[key] = Path(value).expanduser().resolve()
    source, output = paths["input_root"], paths["output_dir"]
    if not source.is_dir():
        raise GlassAPIError("input_not_found", str(source))
    if source.is_relative_to(output) or output.is_relative_to(source):
        raise GlassAPIError("overlapping_paths", "Input and output must be disjoint.")
    if output.exists():
        raise GlassAPIError("output_exists", str(output))
    options = request.get("options", {})
    if not isinstance(options, dict) or options.keys() - set(request_schema()["options"]):
        raise GlassAPIError("invalid_request", "Unknown hybrid options.")
    normalized = {"tile_rows": 32, "timeout_seconds": 7200,
                  "pixinsight_executable": "C:/Program Files/PixInsight/bin/PixInsight.exe",
                  "wbpp_source_root": "C:/Program Files/PixInsight/src/scripts/BatchPreprocessing",
                  **options}
    timeout = normalized["timeout_seconds"]
    if type(timeout) not in (int, float) or not 0 < timeout <= 604800 or not math.isfinite(timeout):
        raise GlassAPIError("invalid_request", "timeout_seconds must be finite and in (0,604800].")
    if type(normalized["tile_rows"]) is not int or not 1 <= normalized["tile_rows"] <= 256:
        raise GlassAPIError("invalid_request", "tile_rows must be an integer in [1,256].")
    for key, is_file in (("pixinsight_executable", True), ("wbpp_source_root", False)):
        value = normalized[key]
        if not isinstance(value, str) or not value or "\0" in value:
            raise GlassAPIError("invalid_request", f"{key} requires a local path.")
        path = Path(value).expanduser().resolve()
        if not (path.is_file() if is_file else (path / "BPP-Main.js").is_file()):
            raise GlassAPIError("native_dependency_missing", str(path))
        normalized[key] = str(path)
    contract = validate_hybrid_parameters(request.get("wbpp_parameters", {}))
    return {"api_version": API_VERSION, "input_root": str(source), "output_dir": str(output),
            "options": normalized, "contract": contract,
            "group_overrides": validate_group_overrides(request.get("group_overrides", [])),
            "wbpp_parameters": dict(request.get("wbpp_parameters", {}))}


def _prepared_manifest(group: dict) -> dict:
    from glass.engine.wbpp_local_normalization import read_xnml
    from glass.engine.wbpp_measurements import integration_weights_from_xisf
    inputs, paths = [], {}
    for frame in group["active_frames"]:
        source = str(Path(frame["source_path"]).resolve())
        identity = "L-" + hashlib.sha256(source.casefold().encode("utf-8")).hexdigest()[:24]
        if identity in paths:
            raise GlassAPIError("ambiguous_input", "Duplicate active native source identity.")
        model = read_xnml(frame["xnml_path"])
        if not model.valid:
            raise GlassAPIError(
                "incomplete_native_output",
                f"Active native frame has invalid LocalNormalization data: {source}",
            )
        paths[identity] = frame["registered_path"]
        inputs.append({"source_id": identity, "source_path": source,
                       "image_path": frame["registered_path"],
                       "local_normalization_path": frame["xnml_path"],
                       "drizzle_path": frame.get("drizzle_path")})
    data = integration_weights_from_xisf(paths)
    data.update(input_images=inputs, excluded=[], native_group_id=group["id"],
                source="actual_native_POST_group_active_frames", pixel_identity_verified=False)
    return data


def run_job(request: Mapping[str, Any]) -> dict:
    """Run native preparation and CUDA integration, with explicit phase evidence."""
    from astropy.io import fits
    from glass.metadata.scanner import scan_tree
    from glass.wbpp_hybrid_contract import validate_prepared_group
    from glass.wbpp_group_parameters import verify_group_overrides
    from glass.wbpp_native import launch_prepare, prepare_config
    from glass.wbpp_stages import run_stage

    normalized = _validate(request)
    started = time.monotonic()

    def remaining() -> float:
        value = normalized["options"]["timeout_seconds"] - (time.monotonic() - started)
        if value <= 0:
            raise TimeoutError("Hybrid processing deadline exceeded.")
        return value

    try:
        probe = subprocess.run(
            [sys.executable, "-c", "import json; from glass.engine.wbpp_gpu import backend_status; "
             "print(json.dumps(backend_status()))"], capture_output=True, text=True,
            timeout=min(30, remaining()),
            env=_child_environment(), **_process_options(),
        )
        available = probe.returncode == 0 and json.loads(probe.stdout).get("available") is True
    except (subprocess.TimeoutExpired, TimeoutError) as exc:
        raise GlassAPIError("timeout", "CUDA availability probe exceeded its deadline.") from exc
    except ValueError:
        available = False
    if not available:
        raise GlassAPIError("cuda_unavailable", "Native-assisted profile requires the WBPP CUDA module/device.")
    source, root = Path(normalized["input_root"]), Path(normalized["output_dir"])
    manifest = scan_tree(source)
    if manifest.get("warnings") or manifest.get("skipped") or not manifest["frames"]:
        raise GlassAPIError("invalid_input", "Unreadable or unsupported input; scan must be complete.")
    for frame in manifest["frames"]:
        if time.monotonic() - started >= normalized["options"]["timeout_seconds"]:
            raise GlassAPIError("timeout", "Input validation exceeded the processing deadline.")
        if frame["file_format"] != "fits" or frame["frame_type"] not in {"bias", "dark", "flat", "light"}:
            raise GlassAPIError("unsupported_input", "Hybrid profile requires classified monochrome FITS.")
        header = fits.getheader(frame["path"])
        if header.get("NAXIS") != 2 or header.get("BAYERPAT"):
            raise GlassAPIError("unsupported_input", "CFA or multichannel inputs are unsupported.")
    root.mkdir(parents=True, exist_ok=False)
    _atomic_json(root / "request.json", normalized)
    _atomic_json(root / "input_manifest.json", manifest)
    options, contract = normalized["options"], normalized["contract"]
    job = {"api_version": API_VERSION, "profile": PROFILE, "package_version": _version(),
           "job_id": str(uuid.uuid4()), "created_at": _now(), "status": "running",
           "output_dir": str(root), "phase": "native_prepare", "result": None, "error": None,
           "request": normalized, "standalone": False, "wbpp_equivalence": "not_certified",
           "completed_groups": 0, "completed_outputs": []}

    _atomic_json(root / JOB_FILE, job)
    try:
        native = root / "native"
        job.update(native_manifest_path=str(native / "native_prepare.json"),
                   native_launch_path=str(native / "launch.json"))
        _atomic_json(root / JOB_FILE, job)
        prepare_config(native, files=[frame["path"] for frame in manifest["frames"]], directories=[],
                       parameters=contract["native_parameters"],
                       group_overrides=normalized["group_overrides"],
                       source_root=Path(options["wbpp_source_root"]))
        prepared = launch_prepare(native, Path(options["pixinsight_executable"]), remaining())
        if prepared.get("launch", {}).get("status") == "timed_out":
            raise TimeoutError("Native preparation deadline exceeded.")
        observed = prepared.get("manifest", {})
        if observed.get("status") != "prepared":
            raise GlassAPIError("native_preparation_failed", str(observed.get("error") or prepared.get("error")))
        job["native_manifest_path"] = prepared["manifest_path"]
        if normalized["group_overrides"]:
            job["group_override_verification"] = verify_group_overrides(
                normalized["group_overrides"], observed,
            )
        groups = [group for group in observed["groups"]
                  if group["is_post_light"] and group["is_active"] and not group["is_hidden"]]
        if not groups:
            raise GlassAPIError("incomplete_native_output", "No active native POST light group.")
        outputs = []
        for index, group in enumerate(groups):
            job.update(phase="validate_prepared", current_group=group.get("id"), completed_groups=index)
            _atomic_json(root / JOB_FILE, job)
            validate_prepared_group(group, contract["effective_parameters"], manifest=observed)
            inputs = _prepared_manifest(group)
            manifest_path = root / f"prepared_group_{index:03d}.json"
            _atomic_json(manifest_path, inputs)
            job.update(phase="cuda_integration", current_group=group["id"], completed_groups=index,
                       progress_file=f"integration_{index:03d}/products/progress.json")
            _atomic_json(root / JOB_FILE, job)
            result = run_stage({"api_version": API_VERSION, "stage": "prepared_integration",
                                "backend": "cuda", "sample_units": "normalized",
                                "inputs": {"manifest": str(manifest_path)},
                                "parameters": contract["gpu_parameters"],
                                "options": {"tile_rows": options["tile_rows"]},
                                "output_dir": str(root / f"integration_{index:03d}"),
                                "timeout_seconds": remaining()})
            if result["status"] == "timed_out":
                raise TimeoutError("CUDA integration deadline exceeded.")
            if result["status"] != "succeeded":
                raise GlassAPIError("cuda_integration_failed", str(result.get("error")))
            outputs.append({"group_id": group["id"], "filter": group.get("filter"),
                            "prepared_manifest": str(manifest_path), "stage_result": result})
            job["completed_groups"] = index + 1
            job["completed_outputs"] = list(outputs)
            _atomic_json(root / JOB_FILE, job)
        job.update(status="succeeded", phase="complete", result={"outputs": outputs,
                   "native_manifest_path": prepared["manifest_path"],
                   "input_manifest_path": str(root / "input_manifest.json"),
                   "effective_controls": contract["effective_controls"],
                   "wbpp_equivalence": "not_certified"})
    except TimeoutError as exc:
        job.update(status="timed_out", error={"code": "timeout", "message": str(exc)})
    except KeyboardInterrupt:
        job.update(status="cancelled", error={"code": "cancelled", "message": "Caller interrupted."})
        raise
    except Exception as exc:
        job.update(status="failed", error={"code": getattr(exc, "code", "pipeline_failed"),
                                          "message": str(exc)})
    finally:
        job["finished_at"] = _now()
        job["elapsed_seconds"] = time.monotonic() - started
        _atomic_json(root / JOB_FILE, job)
    return job
