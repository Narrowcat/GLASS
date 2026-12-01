"""One local request over ordered, explicitly defined independent groups."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Mapping
import uuid

from glass.api import API_VERSION, GlassAPIError, JOB_FILE, _atomic_json, _now
from glass.wbpp_independent import _cancel_path, run_job as run_group
from glass.wbpp_independent_contract import prepare_inputs, request_schema
from glass.wbpp_staged import CONTINUATIONS, MODES, normalize_processing, safe_source_id


PROFILE = "wbpp-3.1.2-independent-batch-v1"


def batch_schema():
    child = request_schema()
    schema_version = child.pop("$schema")
    child["required"].remove("output_dir")
    output = child["properties"].pop("output_dir")
    masters = child["properties"]["processing"]["properties"]["master_inputs"]
    return {"$schema": schema_version, "title": "Ordered independent GLASS batch",
            "type": "object", "additionalProperties": False,
            "required": ["api_version", "output_dir", "processing"],
            "x-profile": PROFILE,
            "properties": {
                "api_version": {"const": API_VERSION}, "output_dir": output,
                "processing": {"type": "object", "additionalProperties": False, "required": ["mode", "groups"],
                    "properties": {
                        "mode": {"const": "batch"},
                        "groups": {"type": "array", "minItems": 1,
                            "items": {"type": "object", "additionalProperties": False, "required": ["id", "request"],
                                "properties": {"id": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"},
                                               "request": child}}},
                        "reference_image": {"type": "string", "minLength": 1,
                                            "description": "Optional common manual reference, absolute path."},
                        "shared_master_inputs": masters}}}}


def _prepare_batch(request):
    processing = request.get("processing")
    if (set(request) - {"api_version", "output_dir", "processing"} or request.get("api_version") != API_VERSION
            or not isinstance(processing, dict) or processing.get("mode") != "batch"
            or set(processing) - {"mode", "groups", "shared_master_inputs", "reference_image"}):
        raise GlassAPIError("invalid_batch", "Batch requires version, output_dir and an explicit processing.groups list")
    filename = request.get("output_dir")
    if not isinstance(filename, str) or "\0" in filename or not Path(filename).is_absolute():
        raise GlassAPIError("invalid_batch", "Batch output_dir must be absolute")
    output = Path(filename).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise GlassAPIError("output_exists", "Batch output directory must be absent or empty")
    groups = processing.get("groups")
    shared = processing.get("shared_master_inputs", {})
    reference = processing.get("reference_image")
    if not isinstance(groups, list) or not groups or not isinstance(shared, dict):
        raise GlassAPIError("invalid_batch", "Provide one or more groups and optional shared Master roles")
    if reference is not None and (not isinstance(reference, str) or "\0" in reference or not Path(reference).is_absolute()):
        raise GlassAPIError("invalid_batch", "The shared registration reference path must be absolute")
    shared = normalize_processing({"master_inputs": shared})["master_inputs"]
    children = []
    seen = set()
    for entry in groups:
        if (not isinstance(entry, dict) or set(entry) != {"id", "request"}
                or not safe_source_id(entry.get("id")) or entry["id"].endswith(".")):
            raise GlassAPIError("invalid_batch", "Each group requires a safe unique id and an independent request")
        group_id = entry["id"]
        if group_id.casefold() in seen:
            raise GlassAPIError("invalid_batch", f"Duplicate group ID: {group_id}")
        seen.add(group_id.casefold())
        child = deepcopy(entry["request"])
        if not isinstance(child, Mapping) or "output_dir" in child:
            raise GlassAPIError("invalid_batch", "The batch assigns each child output directory")
        child = dict(child)
        child["output_dir"] = str(output / "groups" / group_id)
        stage = child.get("processing", {})
        if not isinstance(stage, dict) or stage.get("mode", "raw") not in MODES:
            raise GlassAPIError("invalid_batch", "A group must be an independent raw or staged request")
        if shared and stage.get("mode", "raw") not in CONTINUATIONS:
            supplied = stage.get("master_inputs", {})
            if not isinstance(supplied, dict):
                raise GlassAPIError("invalid_batch", "The group's Master bindings must be an object")
            stage["master_inputs"] = {**shared, **supplied}
            child["processing"] = stage
        if reference is not None and stage.get("mode", "raw") in ("raw", "post_calibrated"):
            parameters = child.setdefault("wbpp_parameters", {})
            if (not isinstance(parameters, dict) or parameters.get("referenceImage") not in (None, "", reference)
                    or parameters.get("bestFrameReferenceMethod", 0) != 0):
                raise GlassAPIError("invalid_batch", "Group conflicts with the shared manual registration reference")
            parameters.update(bestFrameReferenceMethod=0, referenceImage=reference)
        try:
            prepared = prepare_inputs(child)
        except (OSError, ValueError) as error:
            raise GlassAPIError(getattr(error, "code", "invalid_request"), f"Group {group_id}: {error}") from error
        children.append({"id": group_id, "request": child, "plan": prepared})
    return output, children


def preflight_batch(request):
    output, groups = _prepare_batch(request)
    return {"api_version": API_VERSION, "status": "planned", "profile": PROFILE,
            "output_dir": str(output), "groups": groups}


def run_batch(request):
    output, groups = _prepare_batch(request)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise GlassAPIError("output_exists", "Batch output directory became nonempty")
    try:
        with (output / ".glass-job-reservation").open("x", encoding="utf-8") as reservation:
            reservation.write(_now())
    except FileExistsError as error:
        raise GlassAPIError("output_exists", "Another job reserved the batch output directory") from error
    job = {"api_version": API_VERSION, "profile": PROFILE, "job_id": str(uuid.uuid4()),
           "created_at": _now(), "output_dir": str(output), "status": "running", "stages": [],
           "standalone": True, "native_runtime_required": False, "wbpp_equivalence": "not_certified",
           "active_group": None, "result": None, "error": None}
    rows = [{"id": group["id"], "status": "pending", "output_dir": group["request"]["output_dir"]}
            for group in groups]
    job["groups"] = rows
    path = output / JOB_FILE
    cancel = _cancel_path(output, job["job_id"])
    _atomic_json(path, job)
    try:
        for group, row in zip(groups, rows, strict=True):
            if cancel.is_file():
                break
            row["status"] = "running"
            job["active_group"] = row["id"]
            _atomic_json(path, job)
            try:
                completed = run_group(group["request"], controller_cancel=cancel)
                row.update(status=completed["status"], job_id=completed["job_id"], error=completed.get("error"))
                if completed.get("worker_may_be_running"):
                    row["worker_may_be_running"] = True
                    job["worker_may_be_running"] = True
                    break
            except Exception as error:
                row.update(status="failed", error={"code": getattr(error, "code", "group_failed"),
                                                    "message": str(error)})
            _atomic_json(path, job)
    except KeyboardInterrupt:
        job["status"] = "cancelled"
    succeeded = sum(row["status"] == "succeeded" for row in rows)
    if job.get("worker_may_be_running"):
        job.update(status="failed", error={"code": "worker_termination_failed",
                                           "message": "A group may still own compute resources"})
    elif succeeded == len(rows):
        job.update(status="succeeded")
    elif cancel.is_file() or job["status"] == "cancelled":
        job.update(status="cancelled", error={"code": "cancelled", "message": "Batch cancelled; completed group outputs retained"})
    else:
        job.update(status="partial" if succeeded else "failed", error={"code": "group_failed",
                   "message": "One or more independent groups failed"})
    for row in rows:
        if row["status"] == "pending":
            row["status"] = "not_run"
        elif row["status"] == "running":
            row["status"] = job["status"]
    job.update(active_group=None, completed_at=_now(), result={"groups": rows})
    _atomic_json(path, job)
    return job
