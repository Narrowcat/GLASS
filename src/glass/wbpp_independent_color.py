"""Bayer light planes for the independent R21 job's existing FrameStore."""
from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import numpy as np

from glass.api import GlassAPIError
from glass.cpu.debayer import bilinear_plane, copy_interpolation_border, superpixel_plane, vng_planes
from glass.engine.wbpp_frame_store import FrameKey, FrameSpec
from glass.engine.wbpp_job_runtime import PROCESS_F32


def _plane_id(source_id, channel):
    return f"{source_id}+{channel}"


class BayerPlanes:
    """Use green for quality and geometry; process the other two planes in the same job."""

    def __init__(self, runtime, config):
        self.runtime = runtime
        self.config = config
        selected = config.get("channels", "RGB") if config["output"] == "channels" else "RGB"
        self.handles = {channel: {} for channel in "RB" if channel in selected}
        self.paths = {channel: {} for channel in self.handles}
        self.mosaics = {}
        self.drizzle_reads = {channel: {} for channel in self.handles}

    def split(self, source_id, mosaic, gains=None):
        if self.config.get("method") == "native_rgb":
            from glass.engine.wbpp_gpu import _backend
            from glass.engine.wbpp_job_runtime import DeviceProduction

            spec = FrameSpec(mosaic.spec.shape[-2:], np.float32)
            outputs = {channel: (FrameKey(source_id if channel == "G" else _plane_id(source_id, channel),
                                          "rgb." + channel, PROCESS_F32), spec) for channel in ("G", *self.handles)}
            handles, _ = self.runtime.produce("split_rgb:" + source_id, {"rgb": mosaic}, outputs,
                lambda images, _: DeviceProduction({channel: _backend().calibration_channel_device(images["rgb"], "RGB".index(channel))
                                                    for channel in outputs}))
            for channel in self.handles:
                self.handles[channel][source_id] = handles[channel]
            self.runtime.discard(mosaic)
            return handles["G"]

        store = self.runtime.store
        method = self.config.get("method", "bilinear")
        height, width = mosaic.spec.shape
        shape = (height // 2, width // 2) if method == "superpixel" else (height, width)
        spec = FrameSpec(shape, np.float32)
        margin = 2 if method == "vng" else 1 if method == "bilinear" else 0
        padded_bytes = (height + 2 * margin) * (width + 2 * margin) * spec.dtype.itemsize
        scratch = padded_bytes if margin or gains else 0
        if method == "vng":
            scratch += min(height + 4, 68) * (width + 4) * 56
        outputs = {}
        with store.acquire_host(mosaic) as samples, store.host_scratch(scratch), ExitStack() as writers:
            data = np.pad(samples, margin, mode="reflect") if margin else samples
            pattern = self.config["pattern"]
            if gains is not None:
                if not margin:
                    data = samples.copy()
                for index, channel in enumerate(pattern):
                    y, x = divmod(index, 2)
                    data[(y + margin) % 2::2, (x + margin) % 2::2] *= np.float32(gains["RGB".index(channel)])
            if self.config.get("retain_mosaics"):
                if gains is None:
                    self.mosaics[source_id] = mosaic
                else:
                    balanced = data[margin:margin + height, margin:margin + width]
                    key = FrameKey(source_id, "debayer.white_balanced_mosaic", PROCESS_F32)
                    self.mosaics[source_id] = store.publish_host(key, balanced)
            targets = {channel: writers.enter_context(store.reserve_producer(
                FrameKey(source_id if channel == "G" else _plane_id(source_id, channel),
                         f"debayer.{channel}", PROCESS_F32), spec, device=False))
                       for channel in ("G", *self.handles)}
            if method == "vng":
                vng_planes(data, pattern, {channel: item.array for channel, item in targets.items()})
            else:
                operation = superpixel_plane if method == "superpixel" else bilinear_plane
                for channel, item in targets.items():
                    operation(data, pattern, channel, item.array)
                    if method == "bilinear" and self.config.get("native_borders") and min(shape) >= 3:
                        copy_interpolation_border(item.array, 1)
            outputs.update((channel, item.publish()) for channel, item in targets.items())
        for channel in self.handles:
            self.handles[channel][source_id] = outputs[channel]
        if self.mosaics.get(source_id) != mosaic:
            self.runtime.discard(mosaic)
        return outputs["G"]

    def discard(self, source_id):
        for handles in self.handles.values():
            handle = handles.pop(source_id, None)
            if handle is not None:
                self.runtime.discard(handle)
        if handle := self.mosaics.pop(source_id, None):
            self.runtime.discard(handle)

    def drizzle_context(self, pipeline, eligible, channel):
        if self.config.get("method") == "native_rgb":
            return {"retain_drizzle_sources": True}
        return {"drizzle_source_handles": {sid: pipeline.read_view(self.mosaics[sid], "cfa.drizzle.read")
                                             for sid in eligible},
                "drizzle_cfa_pattern": self.config["pattern"], "drizzle_cfa_channel": "RGB".index(channel),
                "drizzle_cfa_scale": 2 if self.config.get("method") == "superpixel" else 1,
                "retain_drizzle_sources": True}

    def close_mosaics(self, pipeline, context):
        handles = list(self.mosaics.values()) + list(context.get("drizzle_source_handles", {}).values())
        handles.extend(context.get("drizzle_grid_handles", {}).values())
        handles.extend(handle for channel in self.drizzle_reads.values() for handle in channel.values())
        for handle in {item.identity: item for item in handles}.values():
            if not pipeline.store.status(handle)["discarded"]:
                pipeline.runtime.discard(handle)
        self.mosaics.clear()
        for channel in self.drizzle_reads.values():
            channel.clear()

    def warp(self, pipeline, source_id, solution, reference_shape):
        for channel, handles in self.handles.items():
            channel_id = _plane_id(source_id, channel)
            original = handles[source_id]
            drizzle = self.config.get("method") == "native_rgb" and self.config.get("retain_mosaics")
            source = pipeline.read_view(original, "post_cc.pre_sa.read" if drizzle else "debayer.pre_sa.read")
            try:
                registered, _ = pipeline.resample(channel_id, source, solution, reference_shape, integer=False)
            finally:
                self.runtime.discard(original)
                if not drizzle:
                    self.runtime.discard(source)
            if drizzle:
                self.drizzle_reads[channel][source_id] = source
            handles[source_id] = registered

    def checkpoint(self, pipeline, directory, source_ids):
        for channel, handles in self.handles.items():
            for source_id in source_ids:
                artifact = pipeline.checkpoint(handles[source_id], directory / channel, source_id,
                    retention="final" if pipeline._terminal_image_directory == directory.name else "checkpoint")
                self.paths[channel][source_id] = artifact["path"]

    def attach_planes(self, result, eligible):
        if result.get("color_channels") is None:
            result["color_channels"] = {
                "G": {"frames": result.get("frames", {})},
                **{channel: {"frames": {sid: paths[sid] for sid in eligible if sid in paths}}
                   for channel, paths in self.paths.items()},
            }
        state = "color_processing" if self.config.get("method") == "native_rgb" else "cfa"
        result[state] = {"method": "bilinear", **self.config, "geometry_channel": "G", "channel_order": "RGB"}
        return result

    def integrate(self, pipeline, green, eligible, measured, document, context, *, params):
        from glass.wbpp_independent_integration_store import normalize_integrate_store

        results = {"G": _channel_result(green)}
        expected = green.get("included_source_ids")
        active = eligible if expected is None else expected
        active_ids = set(active)
        # An explicit request to save normalized images also covers frames rejected later by integration.
        normalization_ids = (eligible if params.get("localNormalization", True)
                              and params.get("localNormalizationGenerateImages") else active)
        for channel, handles in self.handles.items():
            identities = {sid: _plane_id(sid, channel) for sid in eligible}
            registered = {identities[sid]: self.paths[channel][sid] for sid in eligible}
            scoped_group = context["group_id"] + "." + channel
            scoped = {**context, "group_id": scoped_group,
                      "registered_handles": {identities[sid]: handles[sid] for sid in eligible},
                      "registered_read_handles": {}, "drizzle_source_handles": {}, "drizzle_grid_handles": {},
                      "reference_path_source_ids": {path: identities[sid]
                                                   for path, sid in context["reference_path_source_ids"].items()
                                                   if sid in identities}}
            if expected is not None:
                selection = context["color_integration_selection"]
                scoped.update(locked_color_integration={
                    "channel": channel,
                    "weights": {identities[sid]: selection["weights"][sid] for sid in active},
                    "rejection_group_frames": selection["rejection_group_frames"],
                    "ln_reference_candidates": list(identities.values()),
                })
            if context.get("drizzle_cfa_pattern"):
                scoped.update(
                    drizzle_cfa_channel="RGB".index(channel),
                    drizzle_source_handles={identities[sid]: context["drizzle_source_handles"][sid] for sid in active},
                    drizzle_grid_handles={identities[sid]: grid for sid, grid in context["drizzle_grid_handles"].items()
                                          if sid in active_ids},
                    registration_products={identities[sid]: context["registration_products"][sid] for sid in active},
                )
            elif self.config.get("retain_mosaics") and self.drizzle_reads[channel]:
                scoped.update(
                    drizzle_source_handles={identities[sid]: self.drizzle_reads[channel][sid] for sid in active},
                    drizzle_grid_handles={identities[sid]: grid for sid, grid in context["drizzle_grid_handles"].items()
                                          if sid in active_ids},
                    drizzle_grid_color_channel="RGB".index(channel),
                    registration_products={identities[sid]: context["registration_products"][sid] for sid in active},
                )
            request = _plane_request(pipeline.request, context["group_id"], scoped_group, identities, channel)
            if "interactive_ln_source_ids" in context:
                request["decisions"]["ln_reference"] = {
                    "source_ids": [identities[sid] for sid in context["interactive_ln_source_ids"]]}
            channel_document = {**document, "rows": [
                {**row, "source_id": identities[row["source_id"]], "post_group_id": scoped_group}
                for row in document["rows"] if row["source_id"] in identities]}
            channel_measured = {identities[sid]: value for sid, value in measured.items() if sid in identities}
            scoped["calibration_audits"] = {identities[sid]: context["calibration_audits"][sid] for sid in eligible}
            if "color_ln_models" in context:
                scoped["supplied_ln_models"] = {identities[sid]: context["color_ln_models"][channel][sid]
                                                for sid in eligible}
            output = pipeline.output / ("color_" + channel)
            output.mkdir()
            result = normalize_integrate_store([identities[sid] for sid in normalization_ids], registered, channel_measured,
                channel_document, params, request, output,
                lambda stage, status, detail=None: pipeline.progress(f"color_{channel}:{stage}", status, detail),
                {}, [], context=scoped)
            originals = {alias: sid for sid, alias in identities.items()}
            if expected is not None and [originals[sid] for sid in result["included_source_ids"]] != expected:
                raise GlassAPIError("inconsistent_color_selection", f"{channel} integration retained a different frame set than G")
            results[channel] = _channel_result(result, originals)
        green["color_channels"] = results
        return self.attach_planes(green, eligible)


def _plane_request(request, group_id, scoped_group, identities, channel):
    decisions = deepcopy(request.get("decisions", {}))
    ln = decisions.get("ln_reference")
    if ln:
        if "by_group" in ln:
            selected = ln["by_group"].get(group_id)
            ln["by_group"] = {scoped_group: selected} if selected else {}
        else:
            selected = ln
        if selected and "source_ids" in selected:
            selected["source_ids"] = [_plane_id(sid, channel) for sid in selected["source_ids"]]
    weights = decisions.get("integration_weights", {}).get("weights_by_source_id")
    if weights is not None:
        decisions["integration_weights"]["weights_by_source_id"] = {
            identities[sid]: weight for sid, weight in weights.items() if sid in identities}
    return {**request, "decisions": decisions}


def _channel_result(result, originals=None):
    value = {key: result[key] for key in ("outputs", "frames", "ln_models", "normalized_images", "registered_images", "included_source_ids")
             if key in result}
    if originals is not None:
        if "included_source_ids" in value:
            value["included_source_ids"] = [originals[sid] for sid in value["included_source_ids"]]
        for key in ("frames", "ln_models", "normalized_images", "registered_images"):
            if key in value:
                value[key] = {originals[sid]: path for sid, path in value[key].items()}
    return value


def publish_rgb(result, output):
    """Compose the three final, drained planes in FITS channel-first order."""
    channels = result["color_channels"]
    paths = {channel: track["outputs"]["pixels"] for channel, track in channels.items()}
    outputs = {}
    config = result.get("cfa") or result["color_processing"]
    layout = config["output"]
    selected = config.get("channels", "RGB")
    if layout in ("channels", "both"):
        outputs.update({f"{channel.lower()}_pixels": path for channel, path in paths.items()
                        if channel in selected})
    drizzle_paths = {channel: track["outputs"]["drizzle_pixels"] for channel, track in channels.items()
                     if "drizzle_pixels" in track["outputs"]}
    if layout in ("channels", "both"):
        outputs.update({f"{channel.lower()}_drizzle_pixels": path for channel, path in drizzle_paths.items()
                        if channel in selected})
    if layout != "channels":
        outputs.update(compose_rgb(paths, Path(output) / "integration"))
        if len(drizzle_paths) == 3:
            drizzled = compose_rgb(drizzle_paths, Path(output) / "drizzle")
            outputs.update(drizzle_pixels=drizzled["pixels"], drizzle_rgb_fits=drizzled["rgb_fits"])
    else:
        primary_channel = "G" if "G" in selected else selected[0]
        result["primary_output"] = primary_channel.lower() + (
            "_drizzle_pixels" if primary_channel in drizzle_paths else "_pixels")
    if layout != "rgb":
        result["color_channels"] = {channel: channels[channel] for channel in selected}
    result["outputs"] = outputs


def compose_rgb(paths, directory, *, name="rgb"):
    from glass.io.fits_io import write_fits_data

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target, fits_path = directory / (name + ".npy"), directory / (name + ".fits")
    with ExitStack() as resources:
        planes = []
        for channel in "RGB":
            plane = np.load(paths[channel], mmap_mode="r", allow_pickle=False)
            resources.callback(plane._mmap.close)
            planes.append(plane)
        shape = planes[0].shape
        dtype = planes[0].dtype
        if (len(shape) != 2 or dtype.kind != "f" or dtype.itemsize not in (4, 8)
                or any(plane.shape != shape or plane.dtype != dtype for plane in planes)):
            raise GlassAPIError("inconsistent_color_geometry", "RGB integration requires three matching floating-point planes")
        cube = np.lib.format.open_memmap(target, mode="w+", dtype=dtype, shape=(3, *shape))
        resources.callback(cube._mmap.close)
        for index, plane in enumerate(planes):
            cube[index] = plane
        cube.flush()
        write_fits_data(fits_path, cube, {"CTYPE3": "RGB", "COLORSPC": "RGB"}, dtype=dtype)
    return {"pixels": str(target), "rgb_fits": str(fits_path)}
