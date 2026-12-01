"""Job-owned request/response exchange for the PixInsight decision dialogs."""
from __future__ import annotations

import os
from pathlib import Path
import time
import uuid

from glass.api import API_VERSION, GlassAPIError, _JobCancelled, _atomic_json, _read_json, inspect_job


def _token_path(root, token, suffix):
    try:
        identity = uuid.UUID(token)
    except (ValueError, TypeError, AttributeError) as error:
        raise GlassAPIError("invalid_decision", "Invalid decision token") from error
    return Path(root) / "decisions" / f"{identity}.{suffix}.json"


def _validate_selection(message, expected):
    if not isinstance(message, dict) or set(message) != {"token", "job_id", "selected_source_ids"}:
        raise GlassAPIError("invalid_decision", "A decision requires token, job_id and selected_source_ids")
    if message["token"] != expected["token"] or message["job_id"] != expected["job_id"]:
        raise GlassAPIError("decision_identity_mismatch", "The selection belongs to another decision or job")
    ids = message["selected_source_ids"]
    if (not isinstance(ids, list) or any(not isinstance(item, str) for item in ids)
            or len(set(ids)) != len(ids) or set(ids) - set(expected["source_ids"])):
        raise GlassAPIError("invalid_decision", "Select unique frame IDs from the advertised candidates")
    if expected["kind"] == "ln_reference" and (not ids or len(ids) == 2):
        raise GlassAPIError("invalid_decision", "LocalNormalization requires one reference or at least three")
    return ids


def submit_decision(output_dir, selection):
    root = Path(output_dir).resolve(strict=True)
    if not isinstance(selection, dict):
        raise GlassAPIError("invalid_decision", "Selection must be an object")
    job = inspect_job(root)
    if job["status"] != "running" or selection.get("job_id") != job.get("job_id"):
        raise GlassAPIError("decision_identity_mismatch", "The output directory is not running the selected job")
    request_path = _token_path(root, selection.get("token"), "request")
    if not request_path.is_file() or request_path.resolve() != request_path:
        raise GlassAPIError("invalid_decision", "No active request with that token")
    expected = _read_json(request_path)
    _validate_selection(selection, expected)
    response = _token_path(root, selection["token"], "response")
    temporary = response.with_suffix(f".{uuid.uuid4().hex}.tmp")
    _atomic_json(temporary, selection)
    try:
        try:
            if os.name == "nt":
                os.rename(temporary, response)
            else:
                os.link(temporary, response)
        except FileExistsError:
            if response.resolve() != response or _read_json(response) != selection:
                raise GlassAPIError("decision_already_submitted", "An earlier selection was already committed")
    finally:
        temporary.unlink(missing_ok=True)
    return {"api_version": API_VERSION, "status": "succeeded", "token": selection["token"]}


def submit_ln_preview(output_dir, selection):
    root = Path(output_dir).resolve(strict=True)
    if not isinstance(selection, dict):
        raise GlassAPIError("invalid_decision", "Preview selection must be an object")
    job = inspect_job(root)
    if job["status"] != "running" or selection.get("job_id") != job.get("job_id"):
        raise GlassAPIError("decision_identity_mismatch", "The output directory is not running the selected job")
    request_path = _token_path(root, selection.get("token"), "request")
    if not request_path.is_file() or request_path.resolve() != request_path:
        raise GlassAPIError("invalid_decision", "No active request with that token")
    expected = _read_json(request_path)
    _validate_selection(selection, expected)
    if expected["kind"] != "ln_reference" or not expected.get("supports_preview"):
        raise GlassAPIError("invalid_decision", "This decision has no LocalNormalization preview")
    preview = uuid.uuid4().hex
    source = _token_path(root, selection["token"], f"preview-{preview}.request")
    reply = _token_path(root, selection["token"], f"preview-{preview}.response")
    _atomic_json(source, selection)
    return {"api_version": API_VERSION, "status": "planned", "response_path": str(reply)}


def await_decision(root, kind, source_ids, groups, progress, *, preview=None):
    from glass.wbpp_independent import _cancel_path, _json_value

    root = Path(root).resolve()
    token = str(uuid.uuid4())
    job = inspect_job(root)
    cancel = _cancel_path(root, job["job_id"])
    request_path = _token_path(root, token, "request")
    response_path = _token_path(root, token, "response")
    request_path.parent.mkdir(exist_ok=True)
    if request_path.parent.resolve() != request_path.parent:
        raise GlassAPIError("unsafe_decision_path", "Decision directory must belong to this job")
    request = {"api_version": API_VERSION, "token": token, "kind": kind, "job_id": job["job_id"],
               "source_ids": list(source_ids), "groups": groups, "supports_preview": preview is not None}
    _atomic_json(request_path, _json_value(request))
    progress("decision_required", "running", {"token": token, "kind": kind, "request_path": str(request_path)})
    while not cancel.is_file():
        if response_path.is_file() and response_path.resolve() == response_path:
            selection = _validate_selection(_read_json(response_path), request)
            progress("decision_required", "succeeded", {"token": token, "kind": kind, "source_ids": selection})
            return selection
        if preview is not None:
            for item in sorted(request_path.parent.glob(f"{token}.preview-*.request.json")):
                answer = item.with_name(item.name.replace(".request.json", ".response.json"))
                if answer.exists() or item.resolve() != item:
                    continue
                selected = _validate_selection(_read_json(item), request)
                try:
                    result = {"status": "succeeded", **preview(selected)}
                except GlassAPIError as error:
                    result = {"status": "rejected", "error": {"code": error.code, "message": str(error)}}
                _atomic_json(answer, _json_value(result))
        time.sleep(0.125)
    raise _JobCancelled("Stopped while waiting for a panel decision")
