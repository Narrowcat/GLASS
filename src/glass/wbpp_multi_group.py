"""Execute one PRE/POST graph in the independent job's shared FrameStore."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from glass.api import GlassAPIError
from glass.engine.wbpp_frame_selection import PARAMETER_NAMES, resolve_registration_references
from glass.engine.wbpp_frame_store import FrameKey
from glass.engine.wbpp_job_runtime import DeviceProduction, SA_F32
from glass.wbpp_frame_isolation import attach_runtime_shutdown_error
from glass.wbpp_independent_store import _Pipeline


def _scope(root, group, *, post=None):
    is_post = post is not None
    identity = post["id"] if is_post else group["id"]
    folder = root.output / ("groups" if is_post else "pre_groups") / identity.removesuffix(":POST")
    folder.mkdir(parents=True)
    def progress(stage, status, detail=None):
        root.progress(f"{identity}/{stage}", status, detail)

    request = {**root.request, "output_dir": str(folder)}
    if is_post:
        from glass.wbpp_group_parameters import frame_filter_parameters

        if root.params["autocrop"]:
            request["wbpp_parameters"] = {**root.params, "generateRejectionMaps": True}
        filters = frame_filter_parameters(post["parameters"].get("frameFilterConfig"))
        if filters:
            request["wbpp_parameters"] = {**request["wbpp_parameters"], **filters}
        decisions = deepcopy(request["decisions"])
        if "frame_selection" in decisions:
            decisions["frame_selection"]["accepted_source_ids"] = [
                sid for sid in decisions["frame_selection"]["accepted_source_ids"] if sid in group["frame_ids"]]
        if "integration_weights" in decisions:
            decisions["integration_weights"]["weights_by_source_id"] = {
                sid: weight for sid, weight in decisions["integration_weights"]["weights_by_source_id"].items()
                if sid in group["frame_ids"]}
        request["decisions"] = decisions
    scoped = {**root.prepared, "request": request, "light_groups": [group],
              "post_groups": [post if is_post else {**group, "parameters": {}}],
              "lps_scope": group["id"] + "|lps", "parent_group_id": identity, "controller_root": str(root.output)}
    if not is_post and not root.params["integrate"]:
        scoped["retain_pre_images"] = any(group["id"] in row["source_pre_group_ids"] and
            (not root.params["imageRegistration"] or row["parameters"]["fastIntegrationData.enabled"])
            for row in root.prepared["post_groups"])
    color = group.get("cfa_color") or ({"method": "native_rgb", "output": "rgb"} if group.get("rgb_input") else None)
    if color:
        needs_mosaics = any(row["parameters"]["drizzleData.enabled"] and
                            (row["id"] == identity or group["id"] in row["source_pre_group_ids"])
                            for row in root.prepared["post_groups"])
        scoped["cfa_color"] = {**color, "retain_mosaics": needs_mosaics, "native_borders": True}
    else:
        scoped.pop("cfa_color", None)
    pipeline = _Pipeline(scoped, folder, progress, root.runtime, inputs=root.inputs)
    if not is_post:
        pipeline.masters = root.masters
    return pipeline


@contextmanager
def _stage_contexts(pipeline):
    try:
        yield
    except BaseException as error:
        try:
            pipeline.close_contexts()
        except BaseException as closing_error:
            attach_runtime_shutdown_error(error, closing_error, "stage_context_close")
        raise
    else:
        pipeline.close_contexts()


def _post_input(ids, pre_stages):
    """Bind each POST source to its one retained PRE version."""
    kept = set(ids)
    payload = {key: {} for key in ("calibrated", "paths", "audits", "ic")}
    payload.update(color_handles={}, color_paths={},
                   frame_exclusions=[], integer_ids=[], mosaics={})
    for stage in pre_stages:
        for key in ("calibrated", "paths", "audits", "ic"):
            payload[key].update((sid, value) for sid, value in stage[key].items() if sid in kept)
        payload["mosaics"].update((sid, value) for sid, value in stage["mosaics"].items() if sid in kept)
        for key in ("color_handles", "color_paths"):
            for plane, values in stage[key].items():
                payload[key].setdefault(plane, {}).update((sid, value) for sid, value in values.items() if sid in kept)
        payload["frame_exclusions"].extend(row for row in stage["frame_exclusions"] if row["source_id"] in kept)
        payload["integer_ids"].extend(sid for sid in stage["integer_ids"] if sid in kept)
    return payload


def _resolve_references(root, ready):
    rows, groups, bindings = [], [], {}
    reads, raw_ids = {}, set()
    source_paths = root.prepared["execution_plan"]["reference_path_source_ids"]
    for _, post, state in ready:
        rows.extend(state["measurement_document"]["rows"])
        groups.append({"group_id": post["id"], "source_ids": state["source_ids"],
                       "binning": post["binning"], "keywords": post["keywords"]})
        reads.update(state["reads"])
        raw_ids.update(state["integer_ids"])
        bindings.update({sid: {"source_id": sid, "path": path} for sid, path in state["paths"].items()})
    bindings.update({path: bindings[sid] for path, sid in source_paths.items() if sid in bindings})
    configuration = {name: root.params[name] for name in PARAMETER_NAMES if name in root.params}
    if configuration.get("bestFrameReferenceKeyword"):
        configuration["bestFrameReferenceKeyword"] = configuration["bestFrameReferenceKeyword"].upper()
    selections = resolve_registration_references({"rows": rows}, groups, parameters=configuration,
                                                reference_bindings=bindings,
                                                decision=root.request["decisions"].get("registration_reference"))
    shared, references_by_group = {}, {}
    for _, post, state in ready:
        choice = selections["by_group"][post["id"]]
        if choice is None:
            continue
        sid = choice.get("source_id")
        raw_profile = not state["fast"] and (sid in raw_ids or sid is None)
        key = (sid if sid is not None else choice["path"], raw_profile)
        if key not in shared:
            if sid in raw_ids and raw_profile:
                view = root.inputs.raw(sid, SA_F32)
            elif sid in reads:
                view = reads[sid]
            elif sid is None:
                external, provenance = root.inputs.external_handle(
                    choice["path"], f"external_reference_{len(shared)}", "multi_group.reference.decode",
                    star_alignment=raw_profile)
                view = root.read_view(external, "multi_group.reference.read")
                root.runtime.discard(external)
                root.progress("registration_external_reference", "succeeded", provenance)
            else:
                raise GlassAPIError("invalid_reference", f"Selected reference {sid} has no retained processing version")
            # Retain the exact reader version needed by this operator.
            frame_key = FrameKey(view.key.source_id, f"multi_group.registration_reference_{len(shared) + 1}",
                                 view.key.reader_profile)
            handles, _ = root.runtime.produce("retain_registration_reference", {"reference": view},
                {"pixels": (frame_key, view.spec)},
                lambda images, transfer: DeviceProduction({"pixels": transfer.clone(images["reference"])}))
            artifact = root.checkpoint(handles["pixels"], root.output / "references",
                                       f"reference_{len(shared) + 1}", retention="final")
            shared[key] = (handles["pixels"], artifact["path"])
            if sid is None or raw_profile and sid in raw_ids and not any(
                    not entry[2]["fast"] and sid in entry[2]["source_ids"] for entry in ready):
                root.runtime.discard(view)
        reference, choice["retained_path"] = shared[key]
        references_by_group[post["id"]] = reference
    root.progress("cross_group_reference_selection", "succeeded", selections)
    return selections, references_by_group


def _run_fast_group(scoped, state, choice, reference):
    from glass.engine.wbpp_fast_integration import FastIntegrationError
    from glass.wbpp_independent_fast import run_fast_integration

    eligible, _, calibrated, reads, _, _, _, _, context, common, _, _, _ = state["arguments"]
    if not eligible or reference is None:
        raise GlassAPIError("insufficient_frames", "FastIntegration has no usable reference or input frames")
    scoped.runtime.demand.enter_phase("fast_integration")
    scoped.progress("registration_reference", "succeeded", {"by_group": {context["group_id"]: choice}})
    handles = {sid: reads[sid] for sid in eligible}
    drizzle = context["group_parameters"]["drizzleData.enabled"]
    color = scoped.color
    context["drizzle_source_handles"] = handles if drizzle else None
    if drizzle and color:
        context.update(color.drizzle_context(scoped, eligible, "G"))

    def integrate_planes(planes, guide, directory, progress, registration, alignment=None):
        with scoped.store.acquire_host(guide) as anchor, ExitStack() as loader_leases:
            def load(handle):
                loader_leases.close()
                return loader_leases.enter_context(scoped.store.acquire_host(handle))

            return run_fast_integration(eligible, planes, anchor, choice.get("source_id"), scoped.params,
                scoped.request, directory, progress, {}, context=registration, load_frame=load,
                shared_alignment=alignment)

    color_views = {}
    try:
        value = integrate_planes(handles, reference, scoped.output, scoped.progress, context)
        if color:
            from glass.wbpp_independent_color import _channel_result

            output_channels = {"G": _channel_result(value)}
            alignment = context["registration_products"]
            for channel, originals in color.handles.items():
                native_rgb = color.config.get("method") == "native_rgb"
                stage = "post_cc.pre_sa.read" if native_rgb and drizzle else "fast.color.read"
                frames = {sid: scoped.read_view(originals[sid], stage) for sid in eligible}
                color_views.update((item.identity, item) for item in frames.values())
                guide = frames.get(choice.get("source_id"), reference)
                destination = scoped.output / ("color_" + channel)
                destination.mkdir()
                color_context = {**context, "registration_products": {}}
                if native_rgb and drizzle:
                    color_context.update(drizzle_source_handles=frames, drizzle_source_alias=channel)
                elif not native_rgb:
                    color_context["drizzle_cfa_channel"] = "RGB".index(channel)
                def progress(stage, status, detail=None):
                    scoped.progress(f"color_{channel}:{stage}", status, detail)
                current = integrate_planes(frames, guide, destination, progress, color_context, alignment)
                output_channels[channel] = _channel_result(current)
            value["color_channels"] = output_channels
            color.attach_planes(value, value["included_source_ids"])
    except FastIntegrationError as error:
        raise GlassAPIError("insufficient_frames", str(error)) from error
    finally:
        if drizzle and color:
            color.close_mosaics(scoped, context)
    color_sources = [item for mapping in color.handles.values() for item in mapping.values()] if color else []
    for handle in (*calibrated.values(), *reads.values(), *color_sources, *color_views.values()):
        if not scoped.store.status(handle)["discarded"]:
            scoped.runtime.discard(handle)
    return {**value, **common}


def _group_failed(root, post, scoped, error, results):
    if getattr(error, "runtime_shutdown_error", None) or error.code not in ("insufficient_frames", "invalid_reference"):
        raise error
    failure = {"code": error.code, "message": str(error)}
    results[post["id"]] = (scoped, {"status": "failed", "error": failure})
    root.progress("post_group", "failed", {"group_id": post["id"], "error": failure})


def execute_light_groups(root):
    plan = root.prepared
    pre_groups = plan["light_groups"]
    pre_by_id = {group["id"]: group for group in pre_groups}
    stop = root.request["processing"].get("stop_after")
    prepared = {}
    results = {}
    for group in pre_groups:
        scoped = _scope(root, group)
        root.progress("pre_group", "running", {"group_id": group["id"], "frame_ids": group["frame_ids"],
                                               "calibration": group["calibration"]})
        with _stage_contexts(scoped):
            entry = scoped.lights(prepare_only=stop != "calibration", keep_masters=True)
        if stop == "calibration":
            results[group["id"]] = (scoped, entry)
        else:
            prepared[group["id"]] = entry
        root.progress("pre_group", "succeeded", {"group_id": group["id"]})
    for handle in root.masters.values():
        root.runtime.discard(handle)
    if stop == "calibration":
        return results

    ready, review = [], []
    interactive = (root.request["options"].get("interactive_decisions")
                   and root.params["frameSelectionEnabled"] and root.params["frameSelectionInteractive"]
                   and "frame_selection" not in root.request["decisions"])
    for post in plan["post_groups"]:
        upstream = [prepared[group_id] for group_id in post["source_pre_group_ids"]]
        payload = _post_input(post["frame_ids"], upstream)
        group = {**post, "parameters": pre_by_id[post["source_pre_group_ids"][0]]["parameters"],
                 "calibration_required": False}
        scoped = _scope(root, group, post=post)
        root.progress("post_group", "running", {"group_id": post["id"], "frame_ids": post["frame_ids"]})
        try:
            with _stage_contexts(scoped):
                entry = scoped.lights(prepared_frames=payload, defer_registration=True, defer_selection=interactive)
        except GlassAPIError as error:
            _group_failed(root, post, scoped, error, results)
            continue
        if "selection_boundary" in entry:
            review.append((scoped, post, entry["selection_boundary"]))
        elif "arguments" in entry:
            ready.append((scoped, post, entry))
        else:
            results[post["id"]] = (scoped, entry)
            root.progress("post_group", "succeeded", {"group_id": post["id"]})

    if review:
        from glass.io.fits_io import write_fits_data
        from glass.wbpp_interactive import await_decision

        requested = []
        previews = root.output / "selection_previews"
        previews.mkdir()
        for _, post, state in review:
            invalid = set(state["failures"])
            candidates = []
            for row in state["document"]["rows"]:
                sid = row["source_id"]
                if sid in invalid:
                    continue
                preview = previews / f"{sid}.fits"
                root.progress("selection_preview", "running", {"source_id": sid, "group_id": post["id"]})
                with root.store.acquire_host(state["read_handles"][sid]) as pixels:
                    write_fits_data(preview, pixels)
                candidates.append({**row, "path": root.inputs.frames[sid]["path"], "preview_path": str(preview)})
            requested.append({"group_id": post["id"], "candidates": candidates})
        candidates = [row["source_id"] for group in requested for row in group["candidates"]]
        selected = set(await_decision(root.output, "frame_selection", candidates, requested, root.progress)) if candidates else set()
        for scoped, post, state in review:
            local = [sid for sid in state["ids"] if sid in selected]
            try:
                with _stage_contexts(scoped):
                    entry = scoped.finish_frame_selection(state, decision={"accepted_source_ids": local},
                                                          defer_registration=True)
            except GlassAPIError as error:
                _group_failed(root, post, scoped, error, results)
                continue
            if "arguments" in entry:
                ready.append((scoped, post, entry))
            else:
                results[post["id"]] = (scoped, entry)
                root.progress("post_group", "succeeded", {"group_id": post["id"]})

    if ready:
        selections, shared = _resolve_references(root, ready)
        try:
            for scoped, post, state in ready:
                choice = selections["by_group"][post["id"]]
                local = {**selections, "rows": [row for row in selections["rows"] if row["group_id"] == post["id"]],
                         "by_group": {post["id"]: choice}}
                try:
                    with _stage_contexts(scoped):
                        if state["fast"]:
                            result = _run_fast_group(scoped, state, choice, shared.get(post["id"]))
                        else:
                            result = scoped.register(*state["arguments"], resolved_reference=local,
                                                     shared_reference=shared.get(post["id"]))
                except GlassAPIError as error:
                    _group_failed(root, post, scoped, error, results)
                    continue
                result["registration_reference"] = choice
                results[post["id"]] = (scoped, result)
                root.progress("post_group", "succeeded", {"group_id": post["id"]})
        finally:
            for handle in {item.identity: item for item in shared.values()}.values():
                root.runtime.discard(handle)
    return results


def publish_groups(root, results):
    """Publish the group results after the one job-wide persistence barrier."""
    from glass.wbpp_independent_color import compose_rgb, publish_rgb
    from glass.wbpp_products import FINAL_LIGHT_PRODUCTS
    from glass.wbpp_staged import publish_manifest

    groups, outputs, frames = {}, {}, {}
    color_sets = defaultdict(lambda: defaultdict(list))
    if root.params["autocrop"]:
        from glass.wbpp_autocrop import crop_groups
        crop_groups(results, root.progress)
    for group_id, (pipeline, value) in results.items():
        if value.get("status") == "failed":
            groups[group_id] = value
            continue
        value.update(status="succeeded", output_dir=str(pipeline.output))
        if root.params["platesolve"] and "pixels" in value.get("outputs", {}):
            value["astrometry"] = {
                "relative_pixel_size": 2 if value.get("cfa", {}).get("method") == "superpixel" else 1,
                "drizzle_scale": pipeline.prepared["post_groups"][0]["parameters"]["drizzleData.scale"],
            }
        if (value.get("cfa") or value.get("color_processing")) and "pixels" in value.get("outputs", {}):
            cfa = value.get("cfa") or value["color_processing"]
            if root.params["recombineRGB"] and cfa["output"] == "channels" and cfa.get("channels", ["R", "G", "B"]) == ["R", "G", "B"]:
                cfa["requested_output"] = cfa["output"]
                cfa["output"] = "both"
            publish_rgb(value, pipeline.output)
        if root.request["processing"].get("stop_after") == "calibration":
            from glass.wbpp_group_parameters import group_parameter_catalog

            group = pipeline.prepared["light_groups"][0]
            first = root.inputs.frames[group["frame_ids"][0]]
            identity = root.request["processing"].get("identity", {
                "target": first.get("object_name") or group_id, "field": group_id, "channel": group["filter"] or "unfiltered"})
            identity = {**identity, "channel": group["filter"] or identity["channel"]}
            pipeline.request["processing"] = {**pipeline.request["processing"], "mode": "calibrate_only", "identity": identity}
            defaults = group_parameter_catalog(target="independent")["parameters"]
            post = pipeline.prepared["post_groups"][0]
            post["parameters"] = {name: spec["default"] for name, spec in defaults.items() if 2 in spec.get("group_modes", (1,))}
        publish_manifest(pipeline.prepared, value, pipeline.output)
        groups[group_id] = value
        outputs.update({f"{group_id}:{name}": path for name, path in value.get("outputs", {}).items()})
        frames.update(value.get("frames", {}))
        if (root.params["recombineRGB"] and not (value.get("cfa") or value.get("color_processing"))
                and "pixels" in value.get("outputs", {})):
            post = pipeline.prepared["post_groups"][0]
            channel = {"r": "R", "red": "R", "g": "G", "green": "G", "b": "B", "blue": "B"}.get(post["filter"].casefold())
            reference = value.get("registration_reference", {}).get("retained_path")
            if channel and reference:
                scope = (reference, post["binning"], tuple(sorted(post["keywords"].items())))
                color_sets[scope][channel].append((group_id, value["outputs"],
                    post["parameters"]["drizzleData.scale"]))
    primary = next((f"{group}:{value['primary_output']}" for group, value in groups.items()
                    if value.get("primary_output")), None)
    combinations = {}
    for _, channels in color_sets.items():
        if set(channels) != set("RGB") or any(len(items) != 1 for items in channels.values()):
            root.progress("recombine_rgb", "skipped", {"reason": "missing_or_ambiguous_aligned_color_channels",
                                                       "groups": {c: [item[0] for item in rows] for c, rows in channels.items()}})
            continue
        key = f"RGB-{len(combinations) + 1}"
        references = {c: channels[c][0][0] for c in "RGB"}
        directory = root.output / "rgb" / key
        combined = compose_rgb({c: channels[c][0][1]["pixels"] for c in "RGB"}, directory)
        if len({channels[c][0][2] for c in "RGB"}) == 1 and all("drizzle_pixels" in channels[c][0][1] for c in "RGB"):
            drizzled = compose_rgb({c: channels[c][0][1]["drizzle_pixels"] for c in "RGB"}, directory, name="drizzle_rgb")
            combined.update(drizzle_pixels=drizzled["pixels"], drizzle_rgb_fits=drizzled["rgb_fits"])
        combinations[key] = {"groups": references, "outputs": combined}
        outputs.update({f"{key}:{name}": path for name, path in combined.items()})
        root.progress("recombine_rgb", "succeeded", {"group_id": key, **combinations[key]})
    if combinations:
        first = next(iter(combinations))
        primary = first + (":drizzle_pixels" if "drizzle_pixels" in combinations[first]["outputs"] else ":pixels")
    host_actions = ({"plate_solve": [key for key in outputs if key.rsplit(":", 1)[-1] in FINAL_LIGHT_PRODUCTS]}
                    if root.params["platesolve"] and root.params["integrate"] else {})
    failed = [key for key, value in groups.items() if value["status"] == "failed"]
    return {"groups": groups, "failed_groups": failed, "rgb_combinations": combinations, "host_actions": host_actions,
            "masters": root.artifacts, "outputs": outputs, "frames": frames,
            "primary_output": primary, "actual_backend": "cuda", "wbpp_equivalence": "not_certified"}
