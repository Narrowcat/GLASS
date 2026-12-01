"""Typed continuation from completed GLASS registration and LN products."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from glass.api import GlassAPIError, _atomic_json, inspect_job
from glass.wbpp_staged import apply_stop_after, digest, fail, image_spec, reference_path_aliases, safe_source_id


SCHEMA = "glass-wbpp-registration-stage-v1"
LN_SCHEMA = "glass-wbpp-normalization-stage-v1"


def _artifact(path, root, hash_inputs):
    path = Path(path).resolve()
    if not path.is_relative_to(root):
        fail("Registered product must belong to its producer job")
    return {"path": path.relative_to(root).as_posix(), **image_spec(path),
            "sha256": digest(path) if hash_inputs else None}


def publish_registered(prepared, result, output, continuation):
    from glass.wbpp_independent import _json_value

    by_id = {entry["id"]: entry for entry in prepared["manifest"]["frames"]}
    checked = prepared["request"]["options"].get("hash_inputs", False)
    color = result.get("cfa")
    boundary = continuation.pop("boundary", "after_registration")
    normalized = boundary == "after_local_normalization"
    prior = prepared.get("registered_input")
    image_root = Path(prior["producer"]).parent if prior else output
    frames = []
    for source_id, path in result["frames"].items():
        row = {"source_id": source_id, "source": by_id[source_id], "image": _artifact(path, image_root, checked)}
        if color:
            row["color_images"] = {channel: _artifact(result["color_channels"][channel]["frames"][source_id], image_root, checked)
                                   for channel in "RB"}
        if normalized:
            row["ln_model"] = _relative_model(result.get("ln_models", {}).get(source_id), output)
            if color:
                row["color_ln_models"] = {channel: _relative_model(
                    result["color_channels"][channel].get("ln_models", {}).get(source_id), output) for channel in "RB"}
        frames.append(row)
    schema = LN_SCHEMA if normalized else SCHEMA
    document = {"schema": schema, "state": "succeeded", "boundary": boundary, "frames": frames,
                "identity": prepared["request"].get("processing", {}).get("identity"), "cfa": color,
                "group": prepared["light_groups"][0], "post_group": prepared["post_groups"][0], **continuation}
    if prior:
        document["registered_producer"] = {"path": prior["producer"], "sha256": prior["producer_sha256"]}
    if "parent_group_id" in prepared:
        document["parent_group_id"] = prepared["parent_group_id"]
    path = output / ("ln_manifest.json" if normalized else "registered_manifest.json")
    _atomic_json(path, _json_value(document))
    result["stage_manifest"] = {"path": str(path), "sha256": digest(path), "schema": schema}


def _relative_model(model, root):
    if model is None:
        fail("A retained normalized frame needs its own saved LN model")
    path = Path(model["coefficients_path"]).resolve()
    if not path.is_relative_to(root):
        fail("LN coefficients must belong to their producer job")
    return {**model, "coefficients_path": path.relative_to(root).as_posix()}


def _load_model_artifact(model, root, shape):
    relative = Path(model["coefficients_path"])
    path = (root / relative).resolve()
    if (relative.is_absolute() or not path.is_relative_to(root) or not path.is_file()
            or model.get("valid") is not True or digest(path) != model.get("sha256")
            or [model.get("reference_height"), model.get("reference_width")] != list(shape)):
        fail("Missing, changed or incompatible LocalNormalization coefficients")
    return {**model, "coefficients_path": str(path)}


def load_ln_model(runtime, source_id, artifact):
    from zipfile import ZipFile
    from glass.engine.wbpp_frame_store import FrameKey
    from glass.engine.wbpp_local_normalization import WBPPDeviceNormalizationData

    path = Path(artifact["coefficients_path"])
    if digest(path) != artifact["sha256"]:
        fail("LocalNormalization coefficient checksum mismatch")
    model_fields = {field.name for field in fields(WBPPDeviceNormalizationData)}
    values = {key: value for key, value in artifact.items() if key in model_fields}
    with ZipFile(path) as archive:
        size = sum(row.file_size for row in archive.infolist())
    with runtime.store.host_scratch(size):
        with np.load(path, allow_pickle=False) as arrays:
            if set(arrays.files) - model_fields or not {"scaling", "zero_offset", "bias"} <= set(arrays.files):
                fail("A saved LN model is missing its coefficient arrays")
            shape = arrays["scaling"].shape
            if len(shape) != 3 or shape[0] != 1 or arrays["zero_offset"].shape != shape:
                fail("LN continuation requires matching monochrome coefficient grids")
            for key in arrays.files:
                array = arrays[key]
                if key in ("scaling", "zero_offset"):
                    if array.dtype != np.dtype(np.float32):
                        fail("LN coefficients must retain Float32 precision")
                    value = runtime.store.publish_host(FrameKey(source_id, "saved_ln." + key, "ln-coefficients-f32"), array)
                else:
                    value = array
                values[key] = value
    return WBPPDeviceNormalizationData(**values)


def _load_image(root, artifact, verify):
    relative = Path(artifact["path"])
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
        fail("Missing or escaping registered artifact")
    spec = image_spec(path)
    if spec != {key: artifact[key] for key in spec} or np.dtype(spec["dtype"]) != np.dtype(np.float32):
        fail("Registered artifact must retain its Float32 geometry")
    if verify and digest(path) != artifact.get("sha256"):
        fail("Registered artifact checksum mismatch")
    return {**artifact, **spec, "path": str(path)}


def _same_image(a, b):
    return all(a[key] == b[key] for key in ("path", "shape", "dtype", "offset")) and (
        not a.get("sha256") or not b.get("sha256") or a["sha256"] == b["sha256"])


def _read_boundary(path, checksum, schema, boundary, job_id=None):
    if not path.is_file() or digest(path) != checksum.lower():
        fail("Registered manifest checksum mismatch")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("schema") != schema or data.get("boundary") != boundary or data.get("state") != "succeeded":
        fail("Producer must match the requested registration or LN boundary")
    group_id = data.get("parent_group_id")
    owner = path.parent
    if group_id is not None:
        if owner.parent.name != "groups" or group_id != owner.name + ":POST":
            fail("Registered group manifest is outside its parent job's group directory")
        owner = owner.parent.parent
    try:
        job = inspect_job(owner)
    except GlassAPIError as error:
        fail(f"Cannot confirm the producer job completed: {error}")
    result = job.get("result") or {}
    accepted = job["status"] == "succeeded"
    if group_id is not None:
        result = result.get("groups", {}).get(group_id, {})
        accepted = (job["status"] in ("succeeded", "partial") and result.get("status") == "succeeded"
                    and result.get("output_dir") == str(path.parent))
    manifest = result.get("stage_manifest") or {}
    if (not accepted or (job_id is not None and job_id != job["job_id"])
            or manifest.get("schema") != schema or manifest.get("sha256") != checksum.lower()
            or Path(manifest.get("path", "")).resolve() != path):
        fail("The completed producer job did not publish this boundary")
    return data


def prepare_registered(request):
    try:
        return _prepare_registered(request)
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        fail(f"Malformed registration or LN manifest: {error}")


def _prepare_registered(request):
    from glass.cpu.debayer import BAYER_PATTERNS
    from glass.wbpp_group_parameters import resolve_group_overrides
    from glass.wbpp_independent_color import _plane_id
    from glass.wbpp_independent_contract import (
        PROFILE, _check_cfa_references, _execution_plan, _master_config, _post_reference_bindings, _resolve_decisions,
    )

    stage = request["processing"]
    normalized = stage["mode"] == "post_normalized"
    if len(stage["producer_manifests"]) != 1:
        fail("Registered continuation needs one geometry-bound producer")
    entry = stage["producer_manifests"][0]
    path = Path(entry["path"])
    output = Path(request["output_dir"])
    if output.is_relative_to(path.parent) or path.parent.is_relative_to(output):
        fail("Consumer output must be disjoint from registered producer artifacts")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        fail("Consumer output must be absent or empty", "output_exists")
    boundary = "after_local_normalization" if normalized else "after_registration"
    data = _read_boundary(path, entry["sha256"], LN_SCHEMA if normalized else SCHEMA, boundary,
                          entry.get("producer_job_id"))
    if stage.get("identity") is not None and stage["identity"] != data.get("identity"):
        fail("Registered continuation identity differs from its producer")
    if (request["process_templates"] or stage.get("allowed_original_filters")
            or set(request["decisions"]) & {"frame_selection", "registration_reference"}):
        fail("Registered continuation reuses its earlier templates, frame selection and registration")
    if normalized and request["decisions"].get("ln_reference"):
        fail("Normalized continuation uses its existing reference and LN coefficients")
    image_root = path.parent
    previous_rows = {}
    if upstream := data.get("registered_producer"):
        previous = Path(upstream["path"]).resolve()
        if not normalized or output.is_relative_to(previous.parent) or previous.parent.is_relative_to(output):
            fail("Invalid upstream registered producer for saved LN coefficients")
        prior = _read_boundary(previous, upstream["sha256"], SCHEMA, "after_registration")
        previous_rows = {row["source_id"]: row for row in prior["frames"]}
        image_root = previous.parent
    color = stage.get("cfa")
    saved_color = data.get("cfa")
    if (color is None) != (saved_color is None):
        fail("Registered continuation CFA mode must match its producer")
    if color:
        tile = saved_color.get("pattern")
        if tile not in BAYER_PATTERNS or color["pattern"] not in ("auto", tile):
            fail("Registered continuation does not match the producer Bayer phase")
        color = {"pattern": tile, "output": color["output"]}
    verify = request["options"].get("hash_inputs", False)
    ids, frames, paths, extras = [], [], {}, {channel: {} for channel in "RB"}
    models, color_models = {}, {channel: {} for channel in "RB"}
    seen, reference_pairs = set(), []
    for row in data["frames"]:
        sid = row["source_id"]
        if not safe_source_id(sid) or sid.casefold() in seen or row["source"].get("id") != sid:
            fail("Malformed or duplicate registered frame identity")
        seen.add(sid.casefold())
        if previous_rows and (sid not in previous_rows or not _same_image(previous_rows[sid]["image"], row["image"])):
            fail("LN frame does not match its registered producer")
        image = _load_image(image_root, row["image"], verify)
        if normalized:
            models[sid] = _load_model_artifact(row["ln_model"], path.parent, image["shape"])
        ids.append(sid)
        paths[sid] = image["path"]
        reference_pairs.extend((p, sid) for p in (image["path"], row["source"].get("path"),
                                                  row["source"].get("original_source_path")))
        frames.append({**row["source"], "path": image["path"], "file_format": "npy",
                       "original_source_path": row["source"].get("original_source_path", row["source"].get("path")),
                       "staged_image": image, "checksum_optional": image.get("sha256")})
        for channel in extras if color else ():
            if previous_rows and not _same_image(previous_rows[sid]["color_images"][channel], row["color_images"][channel]):
                fail("LN color plane does not match its registered producer")
            secondary = _load_image(image_root, row["color_images"][channel], verify)
            if secondary["shape"] != image["shape"]:
                fail("Registered color planes have different geometry")
            alias = _plane_id(sid, channel)
            extras[channel][sid] = {"id": alias, "path": secondary["path"]}
            frames.append({**row["source"], "id": alias, "path": secondary["path"], "file_format": "npy",
                           "staged_image": secondary, "checksum_optional": secondary.get("sha256")})
            if normalized:
                color_models[channel][sid] = _load_model_artifact(row["color_ln_models"][channel], path.parent, secondary["shape"])
    if not ids or stage.get("frames", []) not in ([], ids) or len({tuple(f["staged_image"]["shape"]) for f in frames}) != 1:
        fail("Registered continuation retains the producer frame order and one reference geometry")
    stop = stage.get("stop_after")
    group, post = deepcopy(data["group"]), deepcopy(data["post_group"])
    for item in (group, post):
        item.update(frame_ids=ids, calibration_required=False,
                    source_frames=[{"id": sid, "source_path": paths[sid]} for sid in ids])
        item["shape"] = item["output_shape"] = list(frames[0]["staged_image"]["shape"])
    params = request["wbpp_parameters"]
    group["master_config"] = _master_config(group, {**params, "integrate": False} if stop else params)
    overrides = resolve_group_overrides(request["group_overrides"], [group, post], target="independent")
    for binding in overrides:
        if binding["group_id"] != post["id"]:
            fail("Registered continuation can change POST parameters only")
        post["parameters"].update(binding["parameters"])
    if post["parameters"]["drizzleData.enabled"] or post["parameters"]["fastIntegrationData.enabled"]:
        fail("Registered continuation supports ordinary integration with its fixed geometry")
    request["decisions"] = _post_reference_bindings(request["decisions"], [post])
    reference_paths, ambiguous = reference_path_aliases(reference_pairs)
    external = _resolve_decisions(request["decisions"], [group, post], [SimpleNamespace(**f) for f in frames],
                                  bound_paths=reference_paths, ambiguous_paths=ambiguous)
    if color:
        _check_cfa_references(external)
    if not normalized and request["wbpp_parameters"]["localNormalization"]:
        _check_ln_reference(request, post["id"], data["measurement_document"], ids)
    producer_sha = entry["sha256"].lower()
    external.append({"role": "registered_producer", "path": str(path), "expected_sha256": producer_sha})
    if upstream:
        external.append({"role": "upstream_registered_producer", "path": str(previous), "expected_sha256": upstream["sha256"]})
    plan = _execution_plan(request["wbpp_parameters"], [group], [group], request["decisions"], [post], stop_after=stop)
    apply_stop_after(plan, stop)
    plan["reference_path_source_ids"] = reference_paths
    plan["stages"].update(masters=False, calibration=False, registration=False, reference_selection=False, debayer=False,
                          measurements=False, frame_selection=False, bad_frame_rejection=False, formula_weights=False,
                          cosmetic_correction=False, linear_pattern_subtraction=False)
    plan["reused_stages"] = ["frame_selection", "registration"]
    if normalized:
        plan["stages"]["local_normalization"] = False
        plan["reuse_ln_models"] = True
        plan["reused_stages"].append("local_normalization")
    return {"profile": PROFILE, "request": request, "manifest": {"schema_version": 1, "root": request["input_root"], "frames": frames},
            "groups": [group], "light_groups": [group], "post_groups": [post], "calibration_jobs": [],
            "external_inputs": external, "execution_plan": plan, "runtime_dependencies": {"pixinsight": False},
            "registered_input": {"paths": paths, "color_planes": extras if color else {},
                                 "reference": data.get("reference"), "measured": data["measured"],
                                 "measurement_document": data["measurement_document"],
                                 "calibration_audits": data["calibration_audits"], "producer": str(path),
                                 "producer_sha256": producer_sha,
                                 **({"ln_models": models, "color_ln_models": color_models} if normalized else {})},
            **({"cfa_color": color} if color else {})}


def _check_ln_reference(request, group_id, document, ids):
    from glass.engine.wbpp_frame_selection import PARAMETER_NAMES, select_ln_reference

    decision = request["decisions"].get("ln_reference")
    if decision and "by_group" in decision:
        entry = decision["by_group"].get(group_id) or {}
        decision = {key: value for key, value in entry.items() if key != "valid"} if entry.get("valid", True) else None
    try:
        parameters = {key: value for key, value in request["wbpp_parameters"].items() if key in PARAMETER_NAMES}
        select_ln_reference(document, ids, parameters=parameters, decision=decision or None)
    except ValueError as error:
        fail(f"Cannot select LN references from the registered producer: {error}", "invalid_reference")


def continue_registered(pipeline):
    entry = pipeline.prepared["registered_input"]
    post = pipeline.prepared["post_groups"][0]
    paths = entry["paths"]
    ids = list(paths)
    for channel, planes in entry["color_planes"].items():
        pipeline.color.handles[channel] = {sid: pipeline.inputs.raw(row["id"]) for sid, row in planes.items()}
        pipeline.color.paths[channel] = {sid: row["path"] for sid, row in planes.items()}
    context = {"job_runtime": pipeline.runtime, "frame_store": pipeline.store,
               "job_transfer_context": pipeline.store.transfer_context, "group_id": post["id"],
               "group_parameters": post["parameters"], "calibration_audits": entry["calibration_audits"],
               "registered_handles": {sid: pipeline.inputs.raw(sid) for sid in ids}, "registered_read_handles": {},
               "reference_path_source_ids": pipeline.prepared["execution_plan"]["reference_path_source_ids"],
               "external_inputs": pipeline.prepared["external_inputs"], "external_handle_loader": pipeline.inputs.external_handle}
    if entry["reference"]:
        context["registration_reference"] = entry["reference"]
        pipeline.progress("registration_reference", "succeeded", entry["reference"])
    if "ln_models" in entry:
        context.update(supplied_ln_models=entry["ln_models"], color_ln_models=entry["color_ln_models"])
    return pipeline.integrate(ids, paths, entry["measured"], entry["measurement_document"], [], context,
                              {"input_source_ids": ids, "registered_producer": entry["producer"]})
