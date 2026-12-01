"""LN/II/DI orchestration over immutable versions in one job FrameStore.

Scientific selectors and stage operators keep the legacy process semantics.
Computed products become logical handles before their asynchronous persistence
finishes. This module owns no transfer pool, cache or private worker executor.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from glass.engine.wbpp_frame_store import FrameHandle, FrameKey, FrameSpec
from glass.engine.wbpp_job_runtime import DeviceProduction, PROCESS_F32, XISF_F32, operator_workspace_cap
from glass.wbpp_independent_integration import integration_settings


@dataclass(frozen=True)
class _DeferredRead:
    """A reader view that has not been produced yet.

    Its identity, key and spec are exactly those of the view the caller's
    resolver produces, so catalog-cache membership is decided without first
    materializing every frame of a population.
    """
    source: FrameHandle
    key: FrameKey
    spec: FrameSpec
    job_id: str

    @property
    def identity(self):
        return self.job_id, self.key


_II_PUBLIC_FIELDS = {
    "status", "actual_backend", "parameters", "shape", "tile_rows", "rejection_requested",
    "auto_rejection_group_frames", "reference_mode", "output_normalization", "rejection_normalization",
    "subtract_pedestals", "pedestals_normalized", "pedestal_input_units", "reference_statistics",
    "active_frame_ids", "normalized_weights", "counts", "rejection_pass_counts", "output_range",
    "diagnostics", "elapsed_seconds",
}


def integration_result_document(result, artifacts, source_ids, models, raw_weights, *,
                                weight_mode="PSFSignalWeight", reference_mode=False,
                                return_rejection_masks=False):
    """Restore the ordinary II audit schema without touching computed pixels.

    Scientific arrays/scalars come from this invocation's result. Artifacts are
    retained by reference so JobRuntime.defer_json sees completed hashes after
    the job-wide required-I/O drain. Transport/admission observations belong to
    a separately typed runtime audit, rather than a second scientific schema.
    """
    audit = result.audit
    # Accept the former wrapper representation while always publishing the
    # established direct audit document at the result.json root.
    if "audit" in audit and "parameters" not in audit and isinstance(audit["audit"], dict):
        audit = audit["audit"]
    document = {key: value for key, value in audit.items() if key in _II_PUBLIC_FIELDS}
    active_ids = list(audit.get("active_frame_ids", source_ids))
    settings = audit.get("parameters", {})
    weighting_required = settings.get("combination", "average") == "average" or return_rejection_masks
    measured = [float(value) for value in raw_weights]
    if weight_mode == "DontCare" or not weighting_required:
        measured = [1.] * len(source_ids)
    # This is the native metadata rule: RN64(raw * RN64(1 / maximum)). The
    # active entries below use the actual CUDA-returned values without any
    # re-estimation; the rule supplies only descriptors for filtered inputs.
    reciprocal = 1. / max(measured)
    full_normalized = [value * reciprocal for value in measured]
    actual_weights = audit.get("normalized_weights")
    if actual_weights is not None:
        if len(actual_weights) != len(active_ids):
            raise ValueError("integration metadata weights do not match active frame identities")
        actual_by_id = dict(zip(active_ids, actual_weights, strict=True))
        full_normalized = [actual_by_id.get(source_id, value)
                           for source_id, value in zip(source_ids, full_normalized, strict=True)]
    else:
        document["normalized_weights"] = [value for source_id, value in
                                           zip(source_ids, full_normalized, strict=True) if source_id in active_ids]
    statistics = getattr(result, "normalization_statistics", None)
    if "reference_statistics" not in document:
        document["reference_statistics"] = None if statistics is None else np.asarray(statistics).tolist()
    # Validation-only mask retention must not make a non-DRZ scientific call
    # claim Drizzle metadata. The ordinary return flag remains authoritative.
    drizzle_metadata = getattr(result, "drizzle_metadata", None) if return_rejection_masks else None
    document.update(
        scope="independent_final_integration", pixel_statistics_backend="cuda", cpu_fallback=False,
        requires_pixinsight=False, native_metadata_read=False, wbpp_equivalence="not_certified",
        weight_mode=weight_mode, weight_normalization="maximum_per_channel",
        weight_normalization_arithmetic="raw_times_reciprocal_maximum", weight_metadata_backend="cuda",
        frame_weighting_required=weighting_required and weight_mode != "DontCare",
        weights_source="caller_supplied_measurements", ln_models_source="caller_supplied_stage_products",
        upstream_provenance_verified=False, reference_mode=reference_mode,
        auto_rejection_group_frames=audit.get("auto_rejection_group_frames", len(source_ids)),
        active_frame_ids=active_ids, input_frames=len(source_ids), active_frames=len(active_ids),
        drizzle_metadata=drizzle_metadata,
        drizzle_weights=None if drizzle_metadata is None else drizzle_metadata["weights"],
        drizzle_weight_normalization="max_normalized_weight_divided_by_reference_weight",
        large_scale_rejection_executed=(settings.get("rejection", "none") != "none" and
            (settings.get("largeScaleClipLow", False) and settings.get("clipLow", True) or
             settings.get("largeScaleClipHigh", False) and settings.get("clipHigh", True))),
        inputs=[{"source_id": source_id, "measured_psf_signal_weight": measured[index],
                 "normalized_weight": full_normalized[index], "selected": source_id in active_ids,
                 "normalization": "identity" if models[index] is None else "supplied_coefficients"}
                for index, source_id in enumerate(source_ids)],
        parameter_only_host_work=["ESD critical values"], outputs=artifacts,
    )
    normalization = document.get("output_normalization", "LocalNormalization")
    stages = ["gpu_read_range_validation_and_clipping",
              "gpu_additive_with_scaling" if normalization == "AdditiveWithScaling" else
              "gpu_no_normalization" if normalization == "NoNormalization" else "gpu_local_normalization",
              "gpu_whole_row_rejection_shift", "gpu_rejection_" + settings.get("rejection", "none"),
              "gpu_zero_sample_policy", "gpu_combination_" + settings.get("combination", "average"),
              "gpu_rejection_maps", "gpu_global_output_range"]
    if reference_mode:
        stages.insert(0, "gpu_full_image_median_two_sided_mad_bwmv")
        stages.insert(5, "gpu_additive_with_scaling_output")
    document["stages"] = stages
    document["runtime_audit"] = {
        "schema_version": 1, "kind": "global_store_image_integration_runtime",
        "operator": {key: value for key, value in audit.items() if key not in _II_PUBLIC_FIELDS},
        "persistence_policy": "final_json_after_job_required_io",
    }
    return document


def drizzle_result_document(audit, source_ids, metadata, artifacts):
    """Keep the legacy DRZ science layout and live completion dictionaries."""
    runtime_fields = {key: audit[key] for key in ("memory", "memory_plan", "source_transport", "persistence")
                      if key in audit}
    scientific = {key: value for key, value in audit.items() if key not in runtime_fields}
    return {"audit": scientific, "source_ids": source_ids, "metadata": metadata, "outputs": artifacts,
            "runtime_audit": {"schema_version": 1, "kind": "global_store_drizzle_runtime",
                              "operator": runtime_fields, "persistence_policy": "final_json_after_job_required_io"}}


class _InvalidEstimate(Exception):
    def __init__(self, estimate):
        super().__init__(estimate.reason)
        self.estimate = estimate


def _spec_outputs(requirements, source_id, version):
    return {name: (FrameKey(source_id, version + "." + name,
                           "ln-coefficients-f32" if name in ("scaling", "zero_offset") else
                           "ln-mask-u8" if np.dtype(value["dtype"]) == np.dtype(np.uint8) else PROCESS_F32),
                   FrameSpec(tuple(value["shape"]), value["dtype"]))
            for name, value in requirements["outputs"].items()}


def _model_artifact(runtime, directory, name, model):
    """Serialize coefficient handles directly into NPZ on shared write workers."""
    from glass.api import _atomic_json
    from glass.wbpp_independent import _hash

    directory = Path(directory)
    arrays, metadata = {}, {}
    for descriptor in fields(model):
        value = getattr(model, descriptor.name)
        if isinstance(value, (FrameHandle, np.ndarray)):
            arrays[descriptor.name] = value
        else:
            metadata[descriptor.name] = value
    path = directory / (name + ".npz")
    artifact = {**metadata, "producer": "glass", "coefficients_path": str(path)}
    handles = tuple(value for value in arrays.values() if isinstance(value, FrameHandle))

    def writer(destination, store):
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for member, value in arrays.items():
                with archive.open(member + ".npy", mode="w", force_zip64=True) as stream:
                    if isinstance(value, FrameHandle):
                        np.lib.format.write_array_header_1_0(stream, dict(
                            descr=np.lib.format.dtype_to_descr(value.spec.dtype),
                            fortran_order=False, shape=value.spec.shape))
                        copied = 0
                        for offset, chunk in store.iter_chunks(value):
                            if offset != copied:
                                raise ValueError("noncontiguous model coefficient export")
                            stream.write(memoryview(chunk).cast("B"))
                            copied += chunk.nbytes
                        if copied != value.spec.nbytes:
                            raise ValueError("incomplete model coefficient export")
                    else:
                        np.lib.format.write_array(stream, value, allow_pickle=False)
        result = {**metadata, "producer": "glass", "coefficients_path": str(destination),
                  "sha256": _hash(destination)}
        _atomic_json(destination.with_suffix(".json"), result)
        return result

    return runtime.export(handles, path, writer, artifact)


def _external_shape(path):
    """Inspect geometry only; verified pixel decode belongs to the store worker."""
    from glass.api import GlassAPIError

    path = Path(path)
    if path.suffix.casefold() == ".npy":
        mapped = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            if mapped.ndim != 2 or mapped.dtype.kind != "f":
                raise GlassAPIError("invalid_reference", "NPY reference must be a normalized floating-point plane")
            return tuple(mapped.shape)
        finally:
            mapping = getattr(mapped, "_mmap", None)
            if mapping is not None:
                mapping.close()
    if path.suffix.casefold() in {".fit", ".fits", ".fts"}:
        from astropy.io import fits
        header = fits.getheader(path, ext=0)
        if header.get("NAXIS") != 2:
            raise ValueError("independent processing requires one monochrome plane")
        return int(header["NAXIS2"]), int(header["NAXIS1"])
    raise GlassAPIError("invalid_reference", "External references must be NPY or FITS images")


def fit_ln_catalogs_store(runtime, handles, config, *, cache, progress, resolve=None):
    """Original LN detection, joint fitting, budgeted complete matching rows."""
    def materialize(handle):
        # Deferred views are produced lazily, in the original order, so a
        # caching budget that stops early never reads the rest of the frames.
        if not isinstance(handle, _DeferredRead):
            return handle
        if resolve is None:
            raise ValueError("deferred LN reader views require a resolver")
        produced = resolve(handle)
        if produced.identity != handle.identity or produced.spec != handle.spec:
            raise ValueError("deferred LN reader view resolved to a different identity")
        return produced
    from glass.engine import wbpp_psf
    from glass.engine.wbpp_ln_estimator import (
        bind_ln_psf_catalog, detect_ln_psf_catalog_gpu, ln_psf_catalog_controls, ln_psf_catalog_signature)
    from glass.engine.wbpp_star_detector import detector_workspace_estimate
    from glass.engine.wbpp_job_runtime import operator_gpu_headroom, operator_payload_budget, operator_workspace_cap
    from glass.engine.wbpp_frame_store import CapacityError
    if config.no_scale or config.method != "psf" or not getattr(wbpp_psf._backend(), "cuda_fixed_psf_cohort", False):
        return
    store, signature = runtime.store, ln_psf_catalog_signature(config)
    detector, fit_options = ln_psf_catalog_controls(config)
    # Only matching rows survive this stage. They are published into the
    # actual RAM admission domain, rather than retained outside the store.
    limit = min(256*1024**2, store.ram_budget_bytes//4)
    if limit == 0:
        return
    cached = sum(item.catalog.spec.nbytes for item in cache.values())
    pending, drafts, forecast = [], [], 0
    from glass.engine import wbpp_compute_cohort
    uncached = [handle for handle in dict.fromkeys(handles) if (handle.identity, signature) not in cache]

    def detection_drafts():
        if not wbpp_compute_cohort.supported():
            for handle in uncached:
                handle = materialize(handle)
                plan = detector_workspace_estimate(handle.spec.shape, options=detector)
                plan['suggested_limit_bytes'] = operator_workspace_cap(store,
                    plan['suggested_limit_bytes'], input_bytes=handle.spec.nbytes)
                def detect(images, _):
                    return DeviceProduction({}, detect_ln_psf_catalog_gpu(images["image"], config,
                        workspace_bytes=plan["suggested_limit_bytes"]))
                _, draft = runtime.produce("ln_detect:"+handle.key.source_id, {"image": handle}, {}, detect,
                    scratch_bytes=plan["suggested_limit_bytes"], reclaim_output_on_pressure=True)
                yield handle, draft
            return
        # Bound each extra CPU detection draft batch to the existing matching
        # metadata forecast. Consume it lazily: pressure can stop caching in
        # the original order without retaining an entire frame population.
        rows = config.psf_max_stars or 20000
        width = max(1, min(4, limit // max(1, rows * 6 * 8)))
        for start in range(0, len(uncached), width):
            batch = [materialize(handle) for handle in uncached[start:start+width]]
            plans = [detector_workspace_estimate(handle.spec.shape, options=detector) for handle in batch]
            for handle, plan in zip(batch, plans, strict=True):
                plan['suggested_limit_bytes'] = operator_workspace_cap(store,
                    plan['suggested_limit_bytes'], input_bytes=handle.spec.nbytes)
            def worker(i, image):
                return detect_ln_psf_catalog_gpu(image, config, workspace_bytes=plans[i]["suggested_limit_bytes"])
            detected = wbpp_compute_cohort.run(runtime, batch,
                [plan["suggested_limit_bytes"] for plan in plans], worker,
                stage="ln_parallel_detect", progress=progress, max_workers=width)
            yield from zip(batch, detected, strict=True)

    for handle, draft in detection_drafts():
        # Bound the temporary metadata population as well as the retained
        # 5-column rows. No fit samples are truncated when caching cannot fit.
        if cached + (forecast+len(draft["stars"]))*88 + len(draft["stars"])*312 > limit:
            del draft
            break
        pending.append(handle);drafts.append(draft);forecast += len(draft["stars"])
    cursor = 0
    while cursor < len(pending):
        width = min(64, len(pending)-cursor)
        while True:
            indices = list(range(cursor,cursor+width));total = sum(len(drafts[i]["stars"]) for i in indices)
            payload = operator_payload_budget(store,total,32768*16)
            plan = wbpp_psf.fixed_psf_cohort_workspace_estimate([len(drafts[i]["stars"]) for i in indices],
                workspace_bytes=payload)
            if width > 1 and plan["suggested_limit_bytes"]+sum(pending[i].spec.nbytes for i in indices) > operator_gpu_headroom(store):
                width = max(1,width//2)
                continue
            if width == 1:
                i = indices[0]
                single = wbpp_psf.psf_workspace_estimate(pending[i].spec.shape,len(drafts[i]["stars"]),workspace_bytes=payload)
                def fit(images, _):
                    value = wbpp_psf.fit_psf_catalog_gpu(images["frame0"],drafts[i]["stars"],**fit_options,
                        workspace_bytes=single["candidate_workspace_limit_bytes"],workspace_limit_bytes=single["suggested_limit_bytes"])
                    return DeviceProduction({}, {"results": [value],"device_workspace": value["device_workspace"],
                        "device_scheduling": {"route": "original_single_frame", "frames": 1}})
                scratch = single["suggested_limit_bytes"]
            else:
                def fit(images, _):
                    return DeviceProduction({},wbpp_psf.fit_psf_catalog_cohort_gpu(
                        [images["frame"+str(j)] for j in range(width)], [drafts[i]["stars"] for i in indices],
                        **fit_options,workspace_bytes=plan["candidate_workspace_limit_bytes"],
                        workspace_limit_bytes=plan["suggested_limit_bytes"]))
                scratch = plan["suggested_limit_bytes"]
            try:
                _, packet = runtime.produce("ln_psf_cohort:"+pending[cursor].key.source_id,
                    {"frame"+str(j):pending[i] for j,i in enumerate(indices)}, {},fit,scratch_bytes=scratch, reclaim_output_on_pressure=True)
                break
            except (CapacityError,wbpp_psf.SAPsfWorkspaceError) as error:
                if width == 1 or isinstance(error,wbpp_psf.SAPsfWorkspaceError) and error.code != "fixed_psf_cohort_workspace_budget_exceeded":
                    raise
                error.__traceback__ = error.__context__ = error.__cause__ = None
                width = max(1,width//2)
        for i, result in zip(indices,packet["results"],strict=True):
            handle = pending[i]
            bound = bind_ln_psf_catalog(result,config,handle.identity)
            if not len(bound.catalog):
                drafts[i] = None
                continue
            key = (handle.identity,signature)
            tag = hashlib.sha256(repr(key).encode()).hexdigest()[:20]
            reservation = store.try_reserve_producer(FrameKey(handle.key.source_id,"ln.psf."+tag,"ln-match-f64"),
                FrameSpec.from_array(bound.catalog),device=False)
            if reservation is not None:
                with reservation:
                    owned = reservation.publish(bound.catalog)
                cache[key] = replace(bound,catalog=owned)
            drafts[i] = None
        progress("ln_psf_cohort","succeeded",{"source_ids":[pending[i].key.source_id for i in indices],
            "device_workspace":packet["device_workspace"],"device_scheduling":packet["device_scheduling"],
            "matching_catalog_ram_bytes":sum(item.catalog.spec.nbytes for item in cache.values()),
            "metadata_population_limit_bytes":limit})
        del packet,result,bound
        cursor += width


def normalize_integrate_store(eligible, registered, measured, document, params, request,
                              output, progress, masters, registration_failures, *, context=None):
    cache = {}
    try:
        return _normalize_integrate_store(eligible,registered,measured,document,params,request,
            output,progress,masters,registration_failures,context=context,ln_catalog_cache=cache)
    finally:
        if context is not None:
            for bound in cache.values():
                context["job_runtime"].discard(bound.catalog)
        cache.clear()


def _normalize_integrate_store(eligible, registered, measured, document, params, request,
                              output, progress, masters, registration_failures, *, context=None,ln_catalog_cache):
    from glass.api import GlassAPIError, _atomic_json
    from glass.engine.wbpp_final_integration import IntegrationDataError
    from glass.engine.wbpp_frame_selection import (
        PARAMETER_NAMES, integration_weights_from_measurements, select_ln_reference,
    )
    from glass.engine.wbpp_ln_estimator import (
        LNDataError, apply_ln_process_gpu, config_from_wbpp, estimate_ln_model_gpu,
        ln_device_requirements, prepare_ln_reference_gpu, ln_psf_catalog_signature,
        LNBoundPSFCatalog, _bound_ln_psf_catalog,
    )
    from glass.engine.wbpp_measurement_gpu import (
        MeasurementError, measure_integration_frame_gpu, measurement_workspace_estimate,
        normalize_xisf_input_gpu,
    )
    from glass.engine.wbpp_star_detector import detector_workspace_estimate
    from glass.wbpp_independent import _json_value, _stage_only_result

    context = context or {}
    runtime, store = context["job_runtime"], context["frame_store"]
    if runtime.store is not store:
        raise ValueError("integration must use the job runtime's FrameStore")
    runtime.demand.enter_phase("local_normalization")
    runtime.demand.reserve_working_set(min(17 * 1024**3 // 2, store.gpu_budget_bytes // 5))
    output = Path(output)
    paths = dict(registered)
    current = dict(context["registered_handles"])
    runtime.demand.needed_next(list(current.values()))
    runtime.demand.postpone(list(context.get("drizzle_source_handles", {}).values()), 3)
    for source_id in eligible:
        handle = current[source_id]
        if handle.job_id != store.job_id or handle.key.source_id != source_id:
            raise ValueError("registered handles must belong to this job and source identity")
    scope = str(context.get("group_id") or "lights")
    locked_color = context.get("locked_color_integration")
    selection_params = {key: params[key] for key in PARAMETER_NAMES if key in params}
    weighting_mode = ("PSFSignalWeight", "PSFSNR", "PSFScaleSNR", "SNREstimate", "CSVWeightsFile")[
        params.get("subframesWeightsMethod", 0)] if params.get("subframeWeightingEnabled", True) else "DontCare"
    controls = context.get("group_parameters", {})
    drizzle = (controls.get("drizzleData.enabled", False) and params.get("imageRegistration", True)
               and params.get("integrate", True))
    if params.get("combination_4", 0) != 0 and not drizzle:
        weighting_mode = "DontCare"
    ii_cache, ii_errors, ii_documents = {}, {}, set()
    read_views = {current[source_id].identity: handle
                  for source_id, handle in context.get("registered_read_handles", {}).items()
                  if source_id in current}
    owned_reads = {handle.identity for handle in read_views.values()}
    protected_reads = set()
    drizzle_identities = {handle.identity for handle in context.get("drizzle_source_handles", {}).values()}
    integration_dir = output / "integration_measurements"

    def deferred_read(handle):
        """read_view's identity without producing it; resolved by read_view."""
        if handle.key.reader_profile == XISF_F32:
            return handle
        if handle.identity in read_views:
            return read_views[handle.identity]
        shared = runtime.demand.reader_view(handle, XISF_F32)
        if shared is not None:
            return read_view(handle)
        key = FrameKey(handle.key.source_id, str(handle.key.version) + ".read", XISF_F32)
        return _DeferredRead(handle, key, FrameSpec(handle.spec.shape, np.float32), store.job_id)

    def read_view(handle):
        if handle.key.reader_profile == XISF_F32:
            return handle
        if handle.identity in read_views:
            return read_views[handle.identity]
        shared = runtime.demand.reader_view(handle, XISF_F32)
        if shared is not None:
            read_views[handle.identity] = shared
            owned_reads.add(shared.identity)
            return shared
        key = FrameKey(handle.key.source_id, str(handle.key.version) + ".read", XISF_F32)
        outputs, _ = runtime.produce("xisf_read:" + handle.key.source_id,
            {"source": handle}, {"pixels": (key, FrameSpec(handle.spec.shape, np.float32))},
            lambda inputs, _: DeviceProduction({"pixels": normalize_xisf_input_gpu(inputs["source"])}),
            reclaim_output_on_pressure=True)
        result = outputs["pixels"]
        runtime.demand.publish_reader_view(handle, XISF_F32, result)
        read_views[handle.identity] = result
        owned_reads.add(result.identity)
        return result

    def release_read(handle):
        if handle.identity not in owned_reads or handle.identity in protected_reads or handle.identity in drizzle_identities:
            return
        runtime.discard(handle)
        owned_reads.remove(handle.identity)
        for key in [key for key, value in read_views.items() if value.identity == handle.identity]:
            read_views.pop(key)

    def release_model(model):
        for handle in model.device_tensors().values():
            runtime.discard(handle)

    def release_state(state):
        for name, handle in state.device_tensors().items():
            if name != "reference_image":
                runtime.discard(handle)

    def imported_reference(item, source_id, directory):
        path = item["path"]
        expected = next((row for row in context.get("external_inputs", []) if row["path"] == path), None)
        loader = context.get("external_handle_loader")
        if loader is not None:
            raw, provenance = loader(path, source_id, "external_ln.decode", star_alignment=False)
            if raw.job_id != store.job_id or raw.key.source_id != source_id or raw.spec.dtype != np.dtype(np.float32):
                raise ValueError("external LN loader must return this job's decoded Float32 handle")
            shape = raw.spec.shape
        else:
            # A Float32 NPY is already this reader's process representation.
            # Every other input needs the main job's bounded FITS/conversion
            # loader; no private complete-plane host decoder is created here.
            from glass.wbpp_independent import _hash, _input_signature
            source = Path(path).resolve(strict=True)
            if source.suffix.casefold() != ".npy":
                raise ValueError("external LN FITS requires the job's bounded external_handle_loader")
            before = _input_signature(source)
            if expected and expected.get("input_snapshot") != before:
                raise GlassAPIError("input_changed", "Reference image changed after preparation: " + str(source))
            digest = _hash(source)
            if expected and expected.get("checksum_optional") != digest:
                raise GlassAPIError("input_changed", "Reference image bytes changed after preparation: " + str(source))
            shape = _external_shape(source)
            raw = store.register_source(FrameKey(source_id, "external_ln.decode", "explicit-reference-f32"),
                                        source, FrameSpec(shape, np.float32))
            if before != _input_signature(source):
                raise GlassAPIError("input_changed", "Reference image changed while inspecting: " + str(source))
            provenance = {"path": str(source), "sha256": digest, **before,
                          "shape": list(shape), "source": "explicit_user_reference"}
        outputs, _ = runtime.produce("ln_external_import:" + source_id, {"source": raw},
            {"pixels": (FrameKey(source_id, "external_ln.process", PROCESS_F32), FrameSpec(shape, np.float32))},
            lambda inputs, transfer: DeviceProduction({"pixels": transfer.clone(inputs["source"])}),
            reclaim_output_on_pressure=True)
        # The process clone now owns its pixels; its native copy dependency
        # protects pending reads. Other declared owners retain a shared decode.
        if raw.key.version == "external_ln.decode" and store.status(raw)["logical_references"] == 0:
            runtime.discard(raw)
        handle = outputs["pixels"]
        artifact = runtime.checkpoint(handle, directory / (source_id + ".npy"))
        paths[source_id], current[source_id] = artifact["path"], handle
        progress("ln_external_reference", "succeeded", {"input": provenance, "output": artifact})
        return handle

    def prepare(reference, config, version, auxiliary=None):
        from glass.engine.wbpp_job_runtime import operator_payload_budget
        payload = (operator_payload_budget(store, config.psf_max_stars or 100000, 32768 * 16)
                   if config.method == "psf" and not config.no_scale else None)
        plan = ln_device_requirements(reference.spec.shape, config=config, operation="reference",
                                      psf_workspace_bytes=payload)
        inputs = {"reference": reference}
        if auxiliary is not None:
            inputs["auxiliary"] = auxiliary
        output_specs = _spec_outputs(plan, scope + "|ln_reference", version)
        plan['workspace_bytes'] = operator_workspace_cap(store, plan['workspace_bytes'],
            input_bytes=sum(h.spec.nbytes for h in dict.fromkeys(inputs.values())),
            output_bytes=sum(spec.nbytes for _, spec in output_specs.values()))
        catalog = (ln_catalog_cache.get((reference.identity,ln_psf_catalog_signature(config)))
                   if ln_catalog_cache else None)

        def producer(borrowed, _):
            with ExitStack() as stack:
                resolved = (replace(catalog,catalog=stack.enter_context(store.acquire_host(catalog.catalog)))
                            if catalog is not None else None)
                state = prepare_ln_reference_gpu(borrowed["reference"], config=config,
                    auxiliary_target=borrowed.get("auxiliary"), reference_identity=reference.identity,
                    workspace_bytes=plan["workspace_bytes"], psf_workspace_bytes=payload,
                    **({"reference_catalog":resolved} if resolved is not None else {}))
            tensors = dict(state.device_tensors())
            tensors.pop("reference_image")
            logical = state.with_device_tensors({**{name: name for name in tensors}, "reference_image": reference})
            if catalog is not None:
                logical = replace(logical,psf=catalog)
            return DeviceProduction(tensors, logical)

        outputs, state = runtime.produce(version, inputs, output_specs, producer,
                                         scratch_bytes=plan["workspace_bytes"], reclaim_output_on_pressure=True)
        return state.with_device_tensors(outputs)

    def estimate(reference, source, state, config, source_id, version):
        from glass.engine.wbpp_job_runtime import operator_payload_budget
        payload = (operator_payload_budget(store, config.psf_max_stars or 100000, 32768 * 16)
                   if config.method == "psf" and not config.no_scale else None)
        plan = ln_device_requirements(reference.spec.shape, config=config, operation="estimate",
                                      psf_workspace_bytes=payload)
        coefficient_specs = {name: value for name, value in plan["outputs"].items()
                             if name in ("scaling", "zero_offset")}
        output_specs = _spec_outputs({"outputs": coefficient_specs}, source_id, version)
        temporary_bytes = sum(value["nbytes"] for name, value in plan["outputs"].items()
                              if name not in coefficient_specs)
        inputs = {"reference": reference, "target": source}
        for name, handle in state.device_tensors().items():
            inputs["state_" + name] = handle
        plan['workspace_bytes'] = operator_workspace_cap(store, plan['workspace_bytes'],
            input_bytes=sum(h.spec.nbytes for h in dict.fromkeys(inputs.values())),
            output_bytes=temporary_bytes + sum(spec.nbytes for _, spec in output_specs.values()))
        catalog = (ln_catalog_cache.get((source.identity,ln_psf_catalog_signature(config)))
                   if ln_catalog_cache else None)

        def producer(borrowed, _):
            acquired = state.with_device_tensors({name: borrowed["state_" + name]
                                                 for name in state.device_tensors()})
            with ExitStack() as stack:
                if isinstance(acquired.psf,LNBoundPSFCatalog):
                    bound = replace(acquired.psf,catalog=stack.enter_context(store.acquire_host(acquired.psf.catalog)))
                    acquired = replace(acquired,psf=_bound_ln_psf_catalog(bound,config,reference.identity))
                resolved = (replace(catalog,catalog=stack.enter_context(store.acquire_host(catalog.catalog)))
                            if catalog is not None else None)
                result = estimate_ln_model_gpu(borrowed["reference"], borrowed["target"],
                    config=config, reference_state=acquired, reference_identity=reference.identity,
                    target_identity=source.identity, workspace_bytes=plan["workspace_bytes"], psf_workspace_bytes=payload,
                    **({"target_catalog":resolved} if resolved is not None else {}))
            if not result.valid:
                raise _InvalidEstimate(result)
            tensors = dict(result.model.device_tensors())
            logical_model = result.model.with_device_tensors({name: name for name in tensors})
            return DeviceProduction(tensors, replace(result, model=logical_model))

        outputs, result = runtime.produce(version + ":" + source_id, inputs, output_specs, producer,
                                         scratch_bytes=plan["workspace_bytes"] + temporary_bytes,
                                         reclaim_output_on_pressure=True)
        return replace(result, model=result.model.with_device_tensors(outputs))

    def measured_row(source_id, model, mode):
        scale = None
        if mode == "PSFScaleSNR":
            relative = None if model is None else model.relative_scale_factors
            if relative is None or len(relative) < 1:
                raise IntegrationDataError("PSFScaleSNR requires relative scale factors in the local normalization model")
            scale = float(relative[0])
        inherited = measured.get(source_id)
        if not inherited or inherited.get("ic") is None:
            inherited = None
        # The immutable process version plus fixed reader profile identifies
        # these measurements even after their normalized pixels are DAG-dead.
        key = (source_id, current[source_id].identity, XISF_F32, scale,
               json.dumps(_json_value(inherited), sort_keys=True, separators=(",", ":")))
        if key in ii_errors:
            raise MeasurementError(ii_errors[key])
        if key not in ii_cache:
            image = read_view(current[source_id])
            shape = image.spec.shape
            ic_meta = inherited.get("ic") if isinstance(inherited, dict) else None
            if (isinstance(ic_meta, dict) and all(
                    isinstance(ic_meta.get(k), (int, float)) and math.isfinite(ic_meta.get(k)) and ic_meta.get(k) > 0
                    for k in ("PSFTotalFlux", "PSFTotalPowerFlux", "PSFTotalMeanFlux", "PSFTotalMeanPowerFlux",
                              "PSFCount", "MStar", "NStar", "noise", "noiseScaleLow", "noiseScaleHigh"))):
                scratch = 4 * 1024**2
            else:
                scratch = max(measurement_workspace_estimate(shape)["suggested_limit_bytes"],
                              detector_workspace_estimate(shape)["suggested_limit_bytes"], 1024**3)
            from glass.engine.wbpp_job_runtime import operator_workspace_cap
            scratch = operator_workspace_cap(store, scratch, input_bytes=image.spec.nbytes)
            limits = {name: scratch for name in ("statistics", "detector", "psf", "summary")}

            def producer(borrowed, _):
                row = measure_integration_frame_gpu(borrowed["image"], source_id,
                    weighting=mode, inherited_metadata=inherited, relative_scale=scale,
                    input_is_xisf=False, workspace_limits=limits)
                row["audit"]["input_reader_normalization"] = "xisf_default_cuda_cached_view"
                return DeviceProduction({}, row)

            try:
                _, row = runtime.produce("ii_measure:" + source_id, {"image": image}, {}, producer,
                                         scratch_bytes=scratch, reclaim_output_on_pressure=True)
            except MeasurementError as error:
                # Tracebacks can retain borrowed DeviceTensors and defeat
                # global eviction. Cache the failure value, never its frames.
                ii_errors[key] = str(error)
                raise
            ii_cache[key] = row
        return key, ii_cache[key]

    def checked_measurement(source_id, model, mode):
        key, base = measured_row(source_id, model, mode)
        selected = base["metrics"][mode]
        if selected is None or not math.isfinite(selected) or selected <= 0 or 1. + selected == 1.:
            raise MeasurementError(f"Zero or insignificant ImageIntegration {mode} weight")
        return key, base

    def weight_document(ids, models, reference_build=False):
        mode = "PSFSignalWeight" if reference_build else weighting_mode
        rows = []
        for source_id, model in zip(ids, models, strict=True):
            if mode in ("DontCare", "CSVWeightsFile"):
                metrics = {}
            else:
                key, base = checked_measurement(source_id, model, mode)
                metrics = base["metrics"]
                selected = metrics[mode]
                document_key = (key, mode)
                if document_key not in ii_documents:
                    integration_dir.mkdir(exist_ok=True)
                    row = {**base, "weight": {"algorithm": mode, "value": selected, "normalized": False}}
                    _atomic_json(integration_dir / (source_id + "_" + mode + ".json"), _json_value(row))
                    ii_documents.add(document_key)
                if not params.get("localNormalization", True):
                    release_read(read_views.get(current[source_id].identity, current[source_id]))
            rows.append({"source_id": source_id, "metrics": metrics})
        settings = dict(selection_params)
        settings["subframeWeightingEnabled"] = mode != "DontCare"
        if reference_build:
            settings["subframesWeightsMethod"] = 0
        overrides = request.get("decisions", {}).get("integration_weights", {}).get("weights_by_source_id")
        return integration_weights_from_measurements(
            {"rows": rows, "producer": "glass", "measurement_stage": "ImageIntegration_registered"}, ids,
            parameters=settings, formula_document=document if mode == "CSVWeightsFile" else None,
            csv_weights=overrides if mode == "CSVWeightsFile" else None)

    def integrate(ids, models, directory, reference_build=False):
        from glass.engine.wbpp_final_integration import integrate_store_gpu
        locked = locked_color if not reference_build else None
        settings = integration_settings(params, reference_build=reference_build)
        if locked:
            # The guide has already applied minWeight to the source population.
            settings["minWeight"] = 0.0
        try:
            weights = weight_document(ids, models, reference_build=reference_build)
            if locked:
                raw_weights = weights["raw_weights"]
                maximum = max(raw_weights)
                if maximum <= 0 or any(1. + weight / maximum == 1. for weight in raw_weights):
                    raise MeasurementError("Insignificant relative channel weight")
        except MeasurementError as error:
            if not locked:
                raise IntegrationDataError(str(error)) from error
            weights = {"raw_weights": [locked["weights"][sid] for sid in ids], "weight_mode": weighting_mode}
            progress("final_integration_weights", "succeeded", {"source": "green", "reason": str(error)})
        kwargs = {}
        if locked:
            kwargs["rejection_group_frames"] = locked["rejection_group_frames"]
        if not params.get("localNormalization", True) and not reference_build:
            kwargs.update(normalization="additive_with_scaling", subtract_pedestals=True,
                pedestals_dn16=[context.get("calibration_audits", {}).get(x, {}).get("output_pedestal_dn", 0) for x in ids])
        directory.mkdir()
        result = integrate_store_gpu(store, [current[x] for x in ids], models, weights["raw_weights"],
            output_key=FrameKey(scope + "|ii", directory.name if reference_build else "final_integration", PROCESS_F32),
            source_ids=ids, wbpp_parameters=settings,
            tile_rows=request["options"]["tile_rows"], reference_mode=reference_build,
            weight_mode=weights["weight_mode"], return_rejection_masks=drizzle and not reference_build,
            preserve_validation_masks=runtime.validation_internal_masks,
            block_streaming=bool(getattr(store, "mover_enabled", False)), **kwargs)
        runtime.observe_internal_masks(directory.name, result.mask_handles)
        artifacts = {name: runtime.checkpoint(handle, directory / ("master.npy" if name == "pixels" else name + ".npy"),
                                           retention="checkpoint" if reference_build else "final")
                     for name, handle in result.outputs.items()}
        document = integration_result_document(result, artifacts, ids, models, weights["raw_weights"],
            weight_mode=weights["weight_mode"], reference_mode=reference_build,
            return_rejection_masks=drizzle and not reference_build)
        runtime.defer_json(directory / "result.json", document)
        if not (drizzle and not reference_build):
            for mask in result.mask_handles.values():
                runtime.discard(mask)
        return result, artifacts

    def build_reference(candidates, selection, ln_directory, *, preview_number=None):
        """Use the same LN/II reference estimator for a preview and for a run."""
        best = candidates[0]
        reference = read_view(current[best])
        protected_reads.add(reference.identity)
        if len(candidates) == 1:
            return reference
        stem = "ln_reference" if preview_number is None else f"ln_preview_{preview_number}"
        suffix = "" if preview_number is None else f".preview_{preview_number}"
        progress("ln_reference", "running", selection)
        candidate_models = []
        candidate_state = None
        config = config_from_wbpp(reference.spec.shape, params, reference_integration=True)
        try:
            fit_ln_catalogs_store(runtime, [reference, *[deferred_read(current[sid]) for sid in candidates if sid != best]],
                config, cache=ln_catalog_cache, progress=progress, resolve=lambda deferred: read_view(deferred.source))
            auxiliary = next(x for x in candidates if x != best)
            candidate_state = prepare(reference, config, "ln_candidate.reference" + suffix, read_view(current[auxiliary]))
            for source_id in candidates:
                try:
                    result = estimate(reference, read_view(current[source_id]), candidate_state, config, source_id,
                                      "ln_candidate.model" + suffix)
                except _InvalidEstimate as invalid:
                    raise GlassAPIError("invalid_ln_model", str(invalid.estimate.reason)) from invalid
                candidate_models.append(result.model)
            combined, _ = integrate(candidates, candidate_models, output / stem, reference_build=True)
            old_reference = reference
            reference = read_view(combined.pixel_handle)
            protected_reads.discard(old_reference.identity)
            protected_reads.add(reference.identity)
            for handle in combined.outputs.values():
                runtime.discard(handle)
            for source_id, model in zip(candidates, candidate_models, strict=True):
                _model_artifact(runtime, ln_directory, "candidate_" + source_id + suffix, model)
            progress("ln_reference", "succeeded", {"selection": selection, "audit": combined.audit})
        except (GlassAPIError, IntegrationDataError, LNDataError) as error:
            if preview_number is not None or error.code not in ("invalid_ln_model", "integration_data_failed", "ln_data_failed"):
                raise
            progress("ln_reference", "failed", {"fallback_source_id": best, "error": str(error)})
        finally:
            if candidate_state is not None:
                release_state(candidate_state)
            for candidate_model in candidate_models:
                release_model(candidate_model)
        return reference

    models, included, failures, model_artifacts, normalized_images = [], list(eligible), [], {}, {}
    supplied = context.get("supplied_ln_models")
    if supplied is not None:
        from glass.wbpp_registration_handoff import load_ln_model
        models = [load_ln_model(runtime, source_id, supplied[source_id]) for source_id in included]
        model_artifacts = {source_id: supplied[source_id] for source_id in included if supplied[source_id] is not None}
        progress("local_normalization", "succeeded", {"reused_models": list(model_artifacts)})
    elif params.get("localNormalization", True):
        decision = request.get("decisions", {}).get("ln_reference")
        if decision and "by_group" in decision:
            decision = decision["by_group"].get(context.get("group_id"))
            if decision:
                decision = ({key: value for key, value in decision.items() if key != "valid"}
                            if decision.get("valid", True) else None)
        ln_dir = output / "local_normalization"
        ln_dir.mkdir()
        previews = {}
        if decision is None and params.get("localNormalizationInteractiveMode") and context.get("decision_root"):
            from glass.io.fits_io import write_fits_data
            from glass.wbpp_interactive import await_decision

            panel_dir = ln_dir / "previews"
            panel_dir.mkdir()
            candidates = []
            measures = {row["source_id"]: row["metrics"] for row in document["rows"]}
            for source_id in eligible:
                candidate = panel_dir / (source_id + ".fits")
                with store.acquire_host(read_view(current[source_id])) as image:
                    write_fits_data(candidate, image)
                candidates.append({"source_id": source_id, "preview_path": str(candidate),
                                   "metrics": measures.get(source_id, {})})
            def preview(source_ids):
                key = tuple(source_ids)
                if key not in previews:
                    ordinal = len(previews) + 1
                    selected = {"reference_source_ids": source_ids, "selection": "interactive_preview"}
                    anchor = build_reference(source_ids, selected, ln_dir, preview_number=ordinal)
                    path = panel_dir / f"reference_{ordinal}.fits"
                    with store.acquire_host(anchor) as image:
                        write_fits_data(path, image)
                    measure = context.get("measure_reference_preview")
                    try:
                        metrics = (measure(anchor, f"LN-preview-{ordinal}", inherited=False)["ss"]
                                   if measure is not None else {})
                    except MeasurementError as error:
                        raise GlassAPIError("ln_preview_measurement_failed", str(error)) from error
                    previews[key] = (anchor, {"preview_path": str(path), "metrics": metrics})
                return previews[key][1]

            selected = await_decision(context["decision_root"], "ln_reference", eligible,
                                      [{"group_id": context["group_id"], "candidates": candidates}], progress,
                                      preview=preview)
            context["interactive_ln_source_ids"] = selected
            decision = {"source_ids": selected}
        bindings = {path: {"source_id": source_id, "path": registered[source_id]}
                    for path, source_id in context.get("reference_path_source_ids", {}).items() if source_id in registered}
        reference_candidates = locked_color["ln_reference_candidates"] if locked_color else eligible
        chosen = select_ln_reference(document, reference_candidates, parameters=selection_params,
                                     decision=decision, reference_bindings=bindings)
        candidates = list(chosen.get("reference_source_ids", []))
        if chosen.get("references"):
            candidates = []
            for index, item in enumerate(chosen["references"]):
                source_id = item.get("source_id")
                if source_id not in current:
                    source_id = "external_ln_" + str(index)
                    imported_reference(item, source_id, ln_dir)
                candidates.append(source_id)
        cached = previews.get(tuple(candidates))
        reference = cached[0] if cached is not None else build_reference(candidates, chosen, ln_dir)
        if cached is not None:
            progress("ln_reference", "succeeded", {"selection": chosen, "reused_preview": cached[1]["preview_path"]})
        for anchor, _ in previews.values():
            if anchor.identity != reference.identity:
                protected_reads.discard(anchor.identity)
        ln_window = 1 if request.get("options", {}).get("per_frame", False) else 16
        if request.get('options', {}).get('adaptive_batches', False) and len(reference.spec.shape) == 2:
            from glass.engine.wbpp_adaptive_batches import plan_batches
            from glass.engine.wbpp_star_detector import detector_workspace_estimate
            plan = plan_batches(store, tuple(reference.spec.shape), len(eligible),
                detector_bytes=detector_workspace_estimate(reference.spec.shape)['suggested_limit_bytes'])
            ln_window = plan.ln_window
            progress('adaptive_ln_window', 'succeeded', plan.audit())
        config = config_from_wbpp(reference.spec.shape, params, reference_integration=False)
        reference_error = None
        try:
            fit_ln_catalogs_store(runtime,[reference,*[deferred_read(current[sid]) for sid in eligible[:ln_window]]],config,
                cache=ln_catalog_cache,progress=progress,resolve=lambda deferred: read_view(deferred.source))
            state = prepare(reference, config, "ln_final.reference")
        except LNDataError as error:
            reference_error = str(error)
        included = []
        upcoming = [current[x] for x in eligible]
        runtime.demand.needed_next(upcoming)
        for index, source_id in enumerate(eligible):
            if index > 0 and index % ln_window == 0 and reference_error is None:
                fit_ln_catalogs_store(runtime,[deferred_read(current[sid]) for sid in eligible[index:index+ln_window]],config,
                    cache=ln_catalog_cache,progress=progress,resolve=lambda deferred: read_view(deferred.source))
            progress("ln:" + source_id, "running")
            if index + 1 < len(upcoming):
                runtime.demand.needed_next(upcoming[index + 1:])
            runtime.demand.lookahead(
                upcoming[:index + 9],
                index + 1,
                working_bytes=max(getattr(runtime.demand, "_workspace_reserve", 0), min(17 * 1024**3 // 2, store.gpu_budget_bytes // 5)),
            )
            source = read_view(current[source_id])
            try:
                if reference_error is not None:
                    raise LNDataError(reference_error)
                result = estimate(reference, source, state, config, source_id, "ln_final.model")
            except LNDataError as error:
                failures.append(source_id)
                progress("ln:" + source_id, "failed", {"reason": str(error), "code": error.code})
                release_read(source)
                continue
            except _InvalidEstimate as invalid:
                failures.append(source_id)
                progress("ln:" + source_id, "failed", {"reason": invalid.estimate.reason, "audit": invalid.estimate.audit})
                release_read(source)
                continue
            artifact = _model_artifact(runtime, ln_dir, source_id, result.model)
            model_artifacts[source_id] = artifact
            if params.get("localNormalizationGenerateImages", False):
                model = result.model
                inputs = {"image": source, **model.device_tensors()}

                def producer(borrowed, _):
                    acquired = model.with_device_tensors({name: borrowed[name] for name in model.device_tensors()})
                    return DeviceProduction({"pixels": apply_ln_process_gpu(borrowed["image"], acquired, workspace_bytes=4)})

                handles, _ = runtime.produce("ln_process:" + source_id, inputs,
                    {"pixels": (FrameKey(source_id, "ln_final.normalized", PROCESS_F32), FrameSpec(source.spec.shape, np.float32))},
                    producer, scratch_bytes=4, reclaim_output_on_pressure=True)
                normalized_images[source_id] = runtime.checkpoint(handles["pixels"], ln_dir / (source_id + "_normalized.npy"),
                                                                  retention="final")
                runtime.discard(handles["pixels"])
            if params.get("integrate", True) and weighting_mode not in ("DontCare", "CSVWeightsFile"):
                # II measurement is per-frame and independent of later LN
                # models. Defer scientific weight failures until the legacy
                # final-weight gate, while releasing this pixel view now.
                try:
                    measured_row(source_id, result.model, weighting_mode)
                except (MeasurementError, IntegrationDataError):
                    pass
            models.append(result.model)
            included.append(source_id)
            progress("ln:" + source_id, "succeeded", {"model": artifact, "audit": result.audit})
            if source.identity != reference.identity and ln_catalog_cache:
                cached_target = ln_catalog_cache.pop((source.identity, ln_psf_catalog_signature(config)), None)
                if cached_target is not None:
                    runtime.discard(cached_target.catalog)
            release_read(source)
            runtime.demand.set_next_use(current[source_id], ((runtime.demand.phase + 1) << 32) + index)
        if reference_error is None:
            release_state(state)
        protected_reads.discard(reference.identity)
        release_read(reference)
    else:
        models = [None] * len(included)
        progress("local_normalization", "skipped", {"reason": "localNormalization=false"})
    if not params.get("integrate", True):
        for model in models:
            if model is not None:
                release_model(model)
        return _stage_only_result(masters, {x: registered[x] for x in included}, stage="local_normalization",
            ln_models=model_artifacts, normalized_images=normalized_images,
            registration_failed_source_ids=registration_failures, ln_failed_source_ids=failures)
    progress("final_integration", "running")
    runtime.demand.enter_phase("final_integration")
    runtime.demand.postpone(list(context.get("drizzle_source_handles", {}).values()), 2)
    runtime.demand.needed_next([current[x] for x in included])
    # Final weights are independently measured per source. A typed scientific
    # failure excludes only that source; original weighting and minWeight stay
    # in force for every retained input. Composite-reference fallback is unchanged.
    integration_exclusions = []
    if locked_color:
        selected = locked_color["weights"]
        models_by_source = dict(zip(included, models, strict=True))
        if missing := [sid for sid in selected if sid not in models_by_source]:
            raise GlassAPIError("color_normalization_failed",
                                f"LocalNormalization failed for retained {locked_color['channel']} sources: "
                                + ", ".join(missing))
        for sid, model in models_by_source.items():
            if sid not in selected and model is not None:
                release_model(model)
        included = list(selected)
        models = [models_by_source[sid] for sid in included]
    elif weighting_mode not in ("DontCare", "CSVWeightsFile"):
        from glass.wbpp_frame_isolation import partition_integration_measurements
        prior_models = dict(zip(included, models, strict=True))
        def measure_then_release(sid, model):
            # Without LN nothing released these views yet. Every later reader
            # uses the cached row, so keeping them only piles frames on disk.
            row = checked_measurement(sid, model, weighting_mode)
            release_read(read_views.get(current[sid].identity, current[sid]))
            return row
        included, models, integration_exclusions = partition_integration_measurements(
            included, models, measure_then_release)
        for exclusion in integration_exclusions:
            sid = exclusion["source_id"]
            progress("ii_measure:" + sid, "failed", {"error": exclusion["message"],
                "code": exclusion["code"], "exclusion": exclusion})
            if prior_models[sid] is not None:
                release_model(prior_models[sid])
            release_read(read_views.get(current[sid].identity, current[sid]))
        _atomic_json(output / "integration_frame_exclusions.json", {
            "frame_isolation_schema_version": 1, "frame_exclusions": integration_exclusions,
            "usable_source_ids": included, "weighting_mode": weighting_mode})
    if len(included) < 3:
        raise GlassAPIError("insufficient_frames", "Not enough valid ImageIntegration measurements remain")
    result, artifacts = integrate(included, models, output / "integration")
    if context.get("capture_color_selection") and not locked_color:
        context["color_integration_selection"] = {
            "weights": dict(zip(result.audit["active_frame_ids"], result.audit["normalized_weights"], strict=True)),
            "rejection_group_frames": result.audit["auto_rejection_group_frames"],
        }
    outputs = {name: artifact["path"] for name, artifact in artifacts.items()}
    progress("final_integration", "succeeded", {"outputs": outputs, "audit": result.audit})
    # Only actual final-II active sources can have a future DI pixel consumer.
    active_di = set(result.drizzle_metadata["source_ids"]) if drizzle else set()
    drizzle_identities = {handle.identity for source_id, handle in
        context.get("drizzle_source_handles", {}).items() if source_id in active_di}
    if drizzle:
        runtime.demand.enter_phase("drizzle")
        for handle in context["drizzle_source_handles"].values():
            if handle.identity not in drizzle_identities and not context.get("retain_drizzle_sources"):
                runtime.discard(handle)
        for source_id, handle in list(context.get("drizzle_grid_handles", {}).items()):
            if source_id not in active_di and not context.get("retain_drizzle_sources"):
                runtime.discard(handle)
                context["drizzle_grid_handles"].pop(source_id, None)
    else:
        for handle in context.get("drizzle_grid_handles", {}).values():
            runtime.discard(handle)
    # Final II is the last pixel consumer of process/registered versions.
    # Aliased PRE-SA versions still needed by DI stay protected by identity.
    for handle in current.values():
        if not drizzle or handle.identity not in drizzle_identities:
            runtime.discard(handle)
    for handle in list(read_views.values()):
        release_read(handle)
    # DI consumes only this immutable shape and scalar metadata, not II pixels.
    # Already queued exports/checkpoints retain their own read capabilities.
    for handle in result.outputs.values():
        runtime.discard(handle)
    drizzle_products = {}
    if drizzle:
        from glass.wbpp_independent_drizzle import run_drizzle_integration
        from glass.engine.wbpp_drizzle_integration import (
            config_from_wbpp as drizzle_config, drizzle_ln_workspace_bytes, drizzle_memory_requirements,
        )
        active = result.drizzle_metadata["source_ids"]
        source_shape = context["drizzle_source_handles"][active[0]].spec.shape
        config = drizzle_config({key.removeprefix("drizzleData."): value
                                 for key, value in controls.items() if key.startswith("drizzleData.")})
        channels = 1 if len(source_shape) == 2 else source_shape[0]
        model_by_id = dict(zip(included, models, strict=True))
        ln_scratch = max(drizzle_ln_workspace_bytes(model_by_id[source_id]) for source_id in active)
        plan = drizzle_memory_requirements(result.pixel_handle.spec.shape, source_shape[-2:], config=config,
                                          channels=channels, source_channels=channels,
                                          borrowed_rejection=True, ln_workspace_bytes=ln_scratch)
        shape = (result.pixel_handle.spec.shape[0] * config.scale, result.pixel_handle.spec.shape[1] * config.scale)
        if channels != 1:
            shape = (channels, *shape)
        specs = {name: (FrameKey(scope + "|drizzle", name, PROCESS_F32), FrameSpec(shape, np.float32))
                 for name in ("pixels", "weights")}
        output_bytes = sum(spec.nbytes for _, spec in specs.values())
        scratch = plan.get("transient_workspace_bytes", plan["workspace_bytes_excluding_borrowed_source"] - output_bytes)
        # Make contiguous room before any accumulator mutation. This is a
        # one-time admission preparation, never a replay of a Drizzle frame.
        store.settle_workspace_retirements()
        store.reclaim_gpu_contiguous(output_bytes + scratch)

        def producer(_, transfer):
            value = run_drizzle_integration(result.drizzle_metadata, result.mask_handles,
                model_by_id, result.pixel_handle.spec.shape, context, output, progress,
                frame_store=store, source_handles=context["drizzle_source_handles"],
                transfer_context=transfer, workspace_reserved=True, return_device=True)
            return DeviceProduction({"pixels": value.pixels, "weights": value.weights}, value.audit)

        handles, audit = runtime.produce("drizzle_integration", {}, specs, producer, scratch_bytes=scratch)
        directory = output / "drizzle"
        directory.mkdir()
        drizzle_products = {name: runtime.checkpoint(handle, directory / (name + ".npy"), retention="final")
                            for name, handle in handles.items()}
        runtime.defer_json(directory / "result.json",
            drizzle_result_document(audit, active, result.drizzle_metadata, drizzle_products))
        progress("drizzle_integration", "succeeded", {"outputs": drizzle_products, "audit": audit})
        outputs.update({"drizzle_" + name: artifact["path"] for name, artifact in drizzle_products.items()})
    for model in models:
        if model is not None:
            release_model(model)
    for mask in result.mask_handles.values():
        runtime.discard(mask)
    if drizzle:
        # Source-provider early retirement may defer aliases retained elsewhere.
        # All PRE-SA sources have no future scientific consumers after DI.
        if not context.get("retain_drizzle_sources"):
            for handle in context["drizzle_source_handles"].values():
                runtime.discard(handle)
            for handle in context.get("drizzle_grid_handles", {}).values():
                runtime.discard(handle)
        for handle in handles.values():
            runtime.discard(handle)
    return {"outputs": outputs, "primary_output": "drizzle_pixels" if drizzle else "pixels",
            "drizzle_products": drizzle_products, "masters": masters,
            "included_source_ids": result.audit.get("active_frame_ids", included),
            "integration_measurement_failed_source_ids": [row["source_id"] for row in integration_exclusions],
            "frame_exclusions": integration_exclusions,
            "registration_failed_source_ids": registration_failures, "ln_failed_source_ids": failures,
            "ln_models": model_artifacts, "normalized_images": normalized_images,
            "actual_backend": "cuda", "native_runtime_required": False, "wbpp_equivalence": "not_certified"}
