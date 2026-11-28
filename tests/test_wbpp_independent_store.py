"""CPU-only store assembly; fake device pixels cannot become host arrays."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from glass import wbpp_independent_store as assembly
from glass.api import GlassAPIError
from glass.engine.wbpp_frame_store import FrameHandle, FrameSpec
from glass.engine.wbpp_job_runtime import DeviceProduction, RAW_U16, SA_F32, XISF_F32
from glass.engine.wbpp_demand_scheduler import DemandScheduler


class Tensor:
    device_id = 0
    def __init__(self, spec, token):
        self.shape, self.dtype, self.nbytes, self.token = spec.shape, spec.dtype, spec.nbytes, token
    def __array__(self, *args, **kwargs):
        raise AssertionError("whole device images must never become host arrays")
    def synchronize(self):
        pass


class Store:
    job_id = "one-job"
    gpu_budget_bytes = 1024**3
    def __init__(self):
        self.values, self.discarded, self.events = {}, set(), []
        self.pins = self.maximum_pins = 0
        self.transfer_context = SimpleNamespace(clone=lambda image: Tensor(FrameSpec(image.shape, image.dtype), image.token))
    def add(self, key, spec, tensor=None):
        assert key not in self.values
        handle = FrameHandle(self.job_id, key, spec, str(key))
        self.values[key] = handle, tensor or Tensor(spec, key.source_id)
        return handle
    def register_source(self, key, path, spec, reader=None):
        self.events.append(("source", key))
        return self.add(key, spec)
    @contextmanager
    def acquire_device(self, handle):
        assert handle.job_id == self.job_id and handle.key not in self.discarded
        self.events.append(("acquire", handle.key))
        self.pins += 1
        self.maximum_pins = max(self.maximum_pins, self.pins)
        try:
            yield self.values[handle.key][1]
        finally:
            self.pins -= 1
    @contextmanager
    def workspace(self, nbytes, label=""):
        self.events.append(("reserve", label, nbytes))
        tail = []
        try:
            yield SimpleNamespace(track=lambda tensor: tail.append(tensor))
        finally:
            assert len(tail) <= 1
            self.events.append(("release", label))
    def discard(self, handle):
        self.discarded.add(handle.key)
        self.events.append(("discard", handle.key))
    def status(self, handle):
        return {"discarded": handle.key in self.discarded, "device_resident": handle.key not in self.discarded}
    def set_next_use(self, handle, order):
        self.events.append(("next_use", handle.key, order))
    def set_prefetch_reserve(self, nbytes, *, reset=False):
        self.events.append(("prefetch_reserve", nbytes))
    def capacity_snapshot(self):
        return {"gpu_available_bytes": self.gpu_budget_bytes, "ram_available_bytes": 0, "workspace_bytes": 0}
    def budget_info(self):
        return {"gpu_budget_bytes": self.gpu_budget_bytes,
                "gpu_workspace_bytes": 0, "gpu_producer_bytes": 0,
                "gpu_pending_retirement_bytes": 0}
    def prefetch_device(self, handles, **kwargs):
        assert not handles  # Assembly double models already resident images.
        return ()


class RecordedDemand(DemandScheduler):
    def __init__(self, runtime):
        super().__init__(runtime.store)
        self.runtime = runtime
    def lookahead(self, handles, first, **kwargs):
        self.runtime.prefetches.append((handles, first, kwargs))
        return super().lookahead(handles, first, **kwargs)


class Runtime:
    def __init__(self):
        self.store = Store()
        self.products, self.artifacts, self.prefetches = [], [], []
        self.demand = RecordedDemand(self)
        self.deferred_json, self.mask_observations = [], []
        self.validation_internal_masks = False
        self.closed = self.cancelled = self.completed = self.fail_drain = False
    def __enter__(self):
        return self
    def __exit__(self, kind, error, tb):
        assert not self.closed
        self.closed, self.cancelled = True, kind is not None
    def produce(self, stage, inputs, outputs, producer, scratch_bytes=0, reclaim_output_on_pressure=False):
        self.store.events.append(("produce_reserve", stage, tuple(outputs), scratch_bytes))
        if reclaim_output_on_pressure:
            self.store.events.append(("fresh_output_recovery", stage))
        with ExitStack() as stack:
            borrowed = {name: stack.enter_context(self.store.acquire_device(handle)) for name, handle in inputs.items()}
            result = producer(borrowed, self.store.transfer_context)
            assert isinstance(result, DeviceProduction) and set(result.tensors) == set(outputs)
            handles = {name: self.store.add(*outputs[name], result.tensors[name]) for name in outputs}
        self.products.append((stage, inputs, outputs))
        return handles, result.detail
    def checkpoint(self, handle, path, retention="checkpoint"):
        artifact = {"path": str(path), "shape": list(handle.spec.shape),
                    "dtype": str(handle.spec.dtype), "persistence": "pending"}
        self.artifacts.append(artifact)
        return artifact
    def discard(self, handle):
        self.store.discard(handle)
        self.demand.forget(handle)
    def declare_consumers(self, handle, consumers):
        self.demand.declare((handle,), consumers=consumers)
    def consumer_complete(self, handle, consumer):
        self.demand.consume(handle, consumer)
    def defer_json(self, path, metadata):
        assert not self.completed
        self.deferred_json.append((Path(path), metadata))
    def observe_internal_masks(self, stage, masks):
        assert all(handle.key not in self.store.discarded for handle in masks.values())
        self.mask_observations.append((stage, dict(masks)))
        self.store.events.append(("observe_masks", stage))
    def prefetch_window(self, handles, index, **kwargs):
        assert kwargs["bytes_budget"] <= self.store.gpu_budget_bytes
        self.prefetches.append((handles, index, kwargs))
    def complete_required(self):
        if self.fail_drain:
            raise RuntimeError("asynchronous checkpoint failed")
        self.completed = True
        for artifact in self.artifacts:
            artifact.update(persistence="complete", sha256="test")
        for path, metadata in self.deferred_json:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(metadata), encoding="utf-8")
    def completed_artifacts(self):
        assert self.completed
        return self.artifacts
    def stats(self):
        return {"test": True, "closed": self.closed}


def prepared(tmp_path, *, lights=3, calibrated=True, lps=True, cc=True, registration=True,
             integration=True, distortion=True, masters=True, measurement=True):
    from glass.wbpp_independent_contract import validate_request
    request = validate_request({"api_version": "1", "input_root": str(tmp_path / "raw"),
        "output_dir": str(tmp_path / "output"), "wbpp_parameters": {
            "autocrop": False, "platesolve": False, "fitsCoordinateConvention": 1, "pixelInterpolation": 4,
            "imageRegistration": registration, "localNormalization": integration, "integrate": integration,
            "subframeWeightingEnabled": measurement, "linearPatternSubtraction": lps,
            "distortionCorrection": distortion, "minWeight": 0}})
    controls = {"ccData.enabled": False, "ccData.highSigma": 3, "lightOutputPedestalMode": 1,
                "lightOutputPedestal": 0, "lightOutputPedestalLimit": .0001, "optimizeMasterDark": calibrated,
                "ccData.CCTemplate": "test" if cc else ""}
    none = {"master_bias": None, "master_dark": None, "master_flat": None}
    groups, frames = [], []
    if masters:
        for tag, kind in (("B", "bias"), ("D", "dark"), ("F", "flat")):
            ids = [tag + str(index) for index in range(3)]
            groups.append({"id": tag, "group_type": kind, "frame_ids": ids, "shape": [300, 320],
                "output_shape": [300, 320], "master_config": {"rejection": "none"},
                "calibration": {**none, "master_bias": "B" if kind == "flat" else None},
                "parameters": {"optimizeMasterDark": False}})
            frames.extend({"id": source_id, "path": str(tmp_path / (source_id + ".fits"))} for source_id in ids)
    ids = ["L" + str(index) for index in range(lights)]
    light = {"id": "L", "group_type": "light", "frame_ids": ids, "shape": [300, 320],
             "output_shape": [300, 320], "binning": 1, "calibration_required": calibrated,
             "calibration": {"master_bias": "B" if masters and calibrated else None,
                             "master_dark": "D" if masters and calibrated else None,
                             "master_flat": "F" if masters and calibrated else None}, "parameters": controls}
    frames.extend({"id": source_id, "path": str(tmp_path / (source_id + ".fits"))} for source_id in ids)
    if lights:
        groups.append(light)
    request["process_templates"] = {"test": {"process": "CosmeticCorrection", "parameters": {}}} if cc else {}
    return {"request": request, "groups": groups, "light_groups": [light] if lights else [],
            "post_groups": [{"id": "L:POST", "parameters": {"drizzleData.enabled": integration,
                                                                 "fastIntegrationData.enabled": False}}] if lights else [],
            "manifest": {"frames": frames}, "external_inputs": [], "execution_plan": {}}


@pytest.fixture
def science(monkeypatch):
    # This fixture models the original device adapter separately from the
    # dedicated RCR-context lifetime/guard fixture in test_store_rcr.
    monkeypatch.setattr(assembly, "_SS_RCR_CONTEXT_ENABLED", False)
    from glass.engine import wbpp_masters as master, wbpp_calibration_extensions as cal
    from glass.engine import wbpp_measurement_gpu as measurement, wbpp_star_detector as detector
    from glass.engine import wbpp_psf as psf, wbpp_registration_gpu as reg, wbpp_warp_gpu as warp
    from glass.engine import wbpp_linear_pattern as lps, wbpp_cosmetic_template as cc
    from glass.engine import wbpp_final_integration as ii, wbpp_frame_selection as selection, wbpp_gpu
    from glass import wbpp_independent_integration_store as helper
    runtime = Runtime()
    calls, contexts, helper_calls = [], [], []
    def new_runtime(output, options):
        runtime.validation_internal_masks = options.get("validation_internal_masks", False)
        return runtime, {"budget": {}}
    monkeypatch.setattr(assembly, "_new_runtime", new_runtime)
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("CPU assembly test must not load CUDA"))
    monkeypatch.setattr(psf, "_backend", lambda: SimpleNamespace())
    monkeypatch.setattr(reg, "_native", lambda: SimpleNamespace())
    def tensor(source, suffix, dtype=np.float32):
        return Tensor(FrameSpec(source.shape, dtype), source.token + suffix)
    def build(provider, *, anchor, frame_count, shape, **kwargs):
        for index in range(frame_count):
            assert isinstance(provider(index, 0, shape[0]), Tensor)
        for index in reversed(range(frame_count)):
            assert isinstance(provider(index, 2, 3), Tensor)
        calls.append(("master", kwargs["frame_type"], kwargs))
        return SimpleNamespace(pixels=tensor(anchor, ".master"), coverage=tensor(anchor, ".coverage", np.uint32),
            rejection_low=tensor(anchor, ".low", np.uint32), rejection_high=tensor(anchor, ".high", np.uint32),
            audit={}, workspace=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(master, "build_master_device", build)
    class Context:
        def __init__(self, kind, options=None):
            self.kind, self.options, self.closed = kind, options, False
            self.audit = {"prepared": True}
            self.defects = SimpleNamespace(audit={"detected": True})
            contexts.append(self)
        def close(self):
            assert not self.closed
            self.closed = True
        def apply_device(self, image):
            calls.append(("lps", image.token))
            return SimpleNamespace(pixels=tensor(image, ".lps"), audit={"output_truncation": False})
        def process(self, image):
            calls.append(("cc", image.token))
            return SimpleNamespace(pixels=tensor(image, ".cc"), audit={})
    monkeypatch.setattr(cal, "calibration_device_memory_requirements", lambda *a, **kw: {
        "workspace_budget_bytes": 10, "persistent_prepared_master_bytes": 20,
        "target_transient_output_upper_bound_bytes": 30, "cosmetic_persistent_upper_bound_bytes": 40,
        "cosmetic_prepare_peak_extra_bytes": 50})
    monkeypatch.setattr(cal, "prepare_calibration_device_context", lambda *a, **kw: Context("cal", kw))
    def calibrate(image, context):
        assert not context.closed
        calls.append(("cal", image.token))
        return SimpleNamespace(pixels=tensor(image, ".cal"), audit={"output_pedestal_dn": 13})
    monkeypatch.setattr(cal, "calibrate_with_device_context", calibrate)
    monkeypatch.setattr(lps, "query_device_context_memory", lambda *a, **kw: {
        "persistent_upper_bound_bytes": 100, "initialization_peak_workspace_bytes": 200, "output_bytes": 300})
    monkeypatch.setattr(lps, "prepare_device_context", lambda *a, **kw: Context("lps"))
    monkeypatch.setattr(cc, "query_device_context_memory", lambda *a, **kw: {
        "persistent_upper_bound_bytes": 100, "peak_construction_upper_bound_bytes": 200, "output_bytes": 300})
    monkeypatch.setattr(cc, "prepare_device_context", lambda *a, **kw: Context("cc"))
    monkeypatch.setattr(measurement, "normalize_xisf_device_gpu", lambda image: tensor(image, ".read"))
    monkeypatch.setattr(measurement, "measurement_pipeline_workspace_estimate",
                        lambda *a, **kw: {"reserve_bytes": 100,
                                         "workspace_limits": {"statistics": 200, "detector": 150,
                                                              "psf": 180, "summary": 100},
                                         "maximum_fits_for_admission": 8})
    def ic(image, source_id, **kw):
        calls.append(("ic", image.token))
        assert ".lps" not in image.token and ".cc" not in image.token
        return {"ic": {"PSFSignalWeight": 1}, "frame_id": source_id, "audit": {}}
    monkeypatch.setattr(measurement, "measure_ic_frame_device_gpu", ic)
    def ss(image, source_id, **kw):
        calls.append(("ss", image.token, kw))
        assert image.token.endswith(".read") and kw["input_is_xisf"] is False
        return {"ss": {"numberOfStars": 20, "PSFSignalWeight": 1, "PSFSNR": 1, "SNR": 1,
                       "FWHM": 1, "eccentricity": .2, "median": .3, "mad": .1, "Mstar": 1}, "ic": {}, "audit": {}}
    monkeypatch.setattr(measurement, "measure_calibrated_frame_device_gpu", ss)
    monkeypatch.setattr(selection, "select_frames", lambda document, **kw: {
        "accepted_source_ids": [row["source_id"] for row in document["rows"] if not row.get("failed")],
        "rejected_source_ids": [row["source_id"] for row in document["rows"] if row.get("failed")], "measurements": document})
    monkeypatch.setattr(selection, "resolve_registration_references", lambda document, groups, **kw: {
        "by_group": {groups[0]["group_id"]: {"source_id": groups[0]["source_ids"][0]}}})
    def integrate(store, handles, models, weights, **kw):
        calls.append(("lps_reference", handles, models, weights, kw))
        shape = handles[0].spec.shape
        output = store.add(kw["output_key"], FrameSpec(shape, np.float32),
                           Tensor(FrameSpec(shape, np.float32), "lps_reference"))
        mask_handles = {}
        assert kw["return_rejection_masks"] is False
        if kw.get("preserve_validation_masks", False):
            from glass.engine.wbpp_frame_store import FrameKey
            for handle in handles:
                key = FrameKey(handle.key.source_id, "lps_reference.mask", "uint8-mask")
                mask_handles[handle.key.source_id] = store.add(key, FrameSpec(shape, np.uint8))
        return SimpleNamespace(outputs={"pixels": output}, pixel_handle=output,
            audit={"status": "succeeded", "counts": {"rejected_high": 7}, "active_frame_ids": kw["source_ids"],
                   "normalized_weights": [1.] * len(handles), "parameters": kw["wbpp_parameters"],
                   "output_normalization": "AdditiveWithScaling", "rejection_normalization": "Scale"},
            normalization_statistics=np.ones((len(handles), 6)), drizzle_metadata=None, mask_handles=mask_handles)
    monkeypatch.setattr(ii, "integrate_store_gpu", integrate)
    monkeypatch.setattr(detector, "detector_workspace_estimate", lambda *a, **kw: {
        "candidate_workspace_limit_bytes": 10, "suggested_limit_bytes": 20})
    def detect(image, **kw):
        calls.append(("detect", image.token))
        return {"xy": np.ones((8, 2)), "stars": np.ones((8, 24)),
                "catalog": np.ones((8, 24)), "audit": {"options": {}}}
    monkeypatch.setattr(detector, "detect_stars_device_gpu", detect)
    monkeypatch.setattr(psf, "sa_refine_workspace_estimate", lambda *a, **kw: {
        "candidate_workspace_limit_bytes": 10, "suggested_limit_bytes": 20}, raising=False)
    monkeypatch.setattr(psf, "refine_star_alignment_psf_gpu", lambda image, catalog, **kw: catalog)
    monkeypatch.setattr(reg, "registration_workspace_estimate", lambda *a, **kw: {"workspace_bytes": 100}, raising=False)
    def match(reference, source, **kw):
        calls.append(("match", kw))
        return {"matrix": np.eye(3), "audit": {}, "distortion_model": {"coefficients": np.ones(8)}}
    monkeypatch.setattr(reg, "match_catalogs", match)
    monkeypatch.setattr(reg, "distortion_grid_device_requirements",
                        lambda *a, **kw: {"shape": (3, 3, 2), "scratch_nbytes": 48})
    monkeypatch.setattr(reg, "distortion_grid_device",
                        lambda model, anchor, **kw: Tensor(FrameSpec((3, 3, 2), np.float64), "nodes"))
    monkeypatch.setattr(warp, "coordinate_grid_device_requirements", lambda *a, **kw: {"workspace_bytes": 100})
    monkeypatch.setattr(warp, "interpolate_coordinate_grid",
                        lambda nodes, **kw: Tensor(FrameSpec((*kw["reference_shape"], 2), np.float64), "coordinates"))
    def resample(image, matrix, **kw):
        calls.append(("warp", image, kw))
        shape = kw["reference_shape"]
        return SimpleNamespace(pixels=Tensor(FrameSpec(shape, np.float32), image.token + ".reg"),
                               valid=Tensor(FrameSpec(shape, np.uint8), "valid"), audit={})
    for name in ("warp", "warp_uint16", "warp_coordinates", "warp_coordinates_uint16"):
        monkeypatch.setattr(warp, name, resample)
    def final(eligible, paths, measured, document, params, request, output, progress, masters, failures, *, context):
        assert context["job_runtime"] is runtime and context["frame_store"] is runtime.store
        assert context["job_transfer_context"] is runtime.store.transfer_context
        assert not runtime.completed and not runtime.closed
        assert all(not Path(path).exists() for path in paths.values())
        assert all(handle.key.version == "registered.process"
                   for handle in context["registered_handles"].values()) or not params["imageRegistration"]
        helper_calls.append(context)
        return {"outputs": {"pixels": "result.npy"}, "included_source_ids": eligible,
                "registration_failed_source_ids": failures, "masters": masters}
    monkeypatch.setattr(helper, "normalize_integrate_store", final)
    return SimpleNamespace(runtime=runtime, calls=calls, contexts=contexts, helper_calls=helper_calls,
                           measurement=measurement, selection=selection, registration=reg)


def run(tmp_path, science, **options):
    value = prepared(tmp_path, **options)
    output = Path(value["request"]["output_dir"])
    output.mkdir()
    events = []
    result = assembly.execute_store(value, output, lambda *args: events.append(args))
    return result, events, value


def test_full_store_pipeline_reuses_one_runtime_and_retains_correct_boundaries(tmp_path, science):
    result, events, _ = run(tmp_path, science)
    calls = science.calls
    assert science.runtime.closed and science.runtime.completed and not science.runtime.cancelled
    assert result["scheduler"]["closed"]
    assert len([c for c in calls if c[0] == "master"]) == 3
    assert len([c for c in calls if c[0] == "match"]) == 3
    order = [(c[0], c[1]) for c in calls if c[0] in {"lps", "cc", "ss"}]
    assert [name for name, _ in order] == ["lps", "cc", "ss"] * 3
    assert all(".cal" in token and ".lps" in token and ".cc" in token for name, token in order if name == "ss")
    assert len([c for c in science.contexts if c.kind == "lps"]) == 1
    assert len([c for c in science.contexts if c.kind == "cc"]) == 1
    assert all(context.closed for context in science.contexts)
    context = science.helper_calls[0]
    assert all(h.key.reader_profile == XISF_F32 and h.key.version == "post_cc.pre_sa.read"
               for h in context["drizzle_source_handles"].values())
    assert all(h.key not in science.runtime.store.discarded for h in context["drizzle_source_handles"].values())
    store_events = science.runtime.store.events
    pure_registration_stages = {stage for stage, _, _ in science.runtime.products
                                if stage.startswith(("tps_nodes:", "tps_coordinates:", "sa_warp:"))}
    assert pure_registration_stages
    assert pure_registration_stages <= {event[1] for event in store_events
                                        if event[0] == "fresh_output_recovery"}
    for source in context["drizzle_source_handles"].values():
        # The source is deprioritized while still in registration, before LN
        # needs the new pixels. It remains alive for its Drizzle consumer.
        future_hints = [event[2] for event in store_events
                        if event[0] == "next_use" and event[1] == source.key
                        and event[2] is not None]
        assert future_hints[-1] == ((science.runtime.demand.phase + 3) << 32)
    for source_id in context["drizzle_source_handles"]:
        discard = next(i for i, event in enumerate(store_events)
                       if event[0] == "discard" and event[1].source_id == source_id
                       and event[1].version == "post_cc.process")
        ss = next(i for i, event in enumerate(store_events)
                  if event[0] == "produce_reserve" and event[1] == "measure:" + source_id)
        assert discard < ss  # The unnormalized duplicate is dead before SA.
    assert all(artifact["persistence"] == "complete" for artifact in science.runtime.artifacts)
    assert json.loads(Path(result["checkpoint_manifest"]).read_text())["job_id"] == "one-job"
    assert events[-1][:2] == ("required_checkpoints", "succeeded")
    assert science.runtime.store.maximum_pins <= 5


def test_small_quota_retires_lps_before_cc_and_keeps_per_frame_science_order(tmp_path, science, monkeypatch):
    from glass.engine import wbpp_cosmetic_template as cc, wbpp_linear_pattern as lps
    science.runtime.store.gpu_budget_bytes = 2 * 1024**2
    monkeypatch.setattr(lps, 'query_device_context_memory', lambda *a, **kw: {
        'persistent_upper_bound_bytes': 800000, 'initialization_peak_workspace_bytes': 1200000,
        'output_bytes': 384000})
    monkeypatch.setattr(cc, 'query_device_context_memory', lambda *a, **kw: {
        'persistent_upper_bound_bytes': 400000, 'peak_construction_upper_bound_bytes': 500000,
        'output_bytes': 384000})
    original_workspace = science.runtime.store.workspace
    active = 0
    @contextmanager
    def workspace(nbytes, label=''):
        nonlocal active
        with original_workspace(nbytes, label) as lease:
            active += nbytes
            try:
                yield lease
            finally:
                active -= nbytes
    monkeypatch.setattr(science.runtime.store, 'workspace', workspace)
    monkeypatch.setattr(science.runtime.store, 'budget_info', lambda: {
        'gpu_budget_bytes': science.runtime.store.gpu_budget_bytes,
        'gpu_workspace_bytes': active, 'gpu_producer_bytes': 0, 'gpu_pending_retirement_bytes': 0})
    original = cc.prepare_device_context
    def prepare(*args, **kwargs):
        assert next(context for context in science.contexts if context.kind == 'lps').closed
        return original(*args, **kwargs)
    monkeypatch.setattr(cc, 'prepare_device_context', prepare)
    result, events, _ = run(tmp_path, science)
    order = [c[0] for c in science.calls if c[0] in {'lps', 'cc', 'ss'}]
    assert order == ['lps'] * 3 + ['cc', 'ss'] * 3
    assert all('.cal.lps.cc.read' in c[1] for c in science.calls if c[0] == 'ss')
    assert len([c for c in science.contexts if c.kind == 'cc']) == 1
    assert any(e[0] == 'postprocessing_schedule' and e[2]['mode'] == 'lps_then_cc' for e in events)
    assert science.runtime.closed and science.runtime.completed and not science.runtime.cancelled
    assert result['included_source_ids'] == ['L0', 'L1', 'L2']


@pytest.mark.parametrize("gpu_gib", [4, 64])
def test_sa_psf_batch_uses_global_headroom_without_dropping_candidates(tmp_path, science, monkeypatch, gpu_gib):
    from glass.engine import wbpp_psf, wbpp_star_detector
    count = 12000
    science.runtime.store.gpu_budget_bytes = gpu_gib * 1024**3
    committed = 2 * 1024**3
    monkeypatch.setattr(science.runtime.store, "budget_info", lambda: {
        "gpu_budget_bytes": science.runtime.store.gpu_budget_bytes,
        "gpu_workspace_bytes": committed, "gpu_producer_bytes": 0,
        "gpu_pending_retirement_bytes": 0})
    detected = {"xy": np.ones((count, 2)), "stars": np.ones((count, 6)),
                "catalog": np.ones((count, 24)), "audit": {"options": {}}}
    monkeypatch.setattr(wbpp_star_detector, "detect_stars_device_gpu", lambda *a, **kw: detected)
    planned, computed = [], []
    def estimate(shape, candidate_count, **kwargs):
        assert candidate_count == count
        payload = kwargs["workspace_bytes"]
        assert payload <= (science.runtime.store.gpu_budget_bytes - committed) // 4
        planned.append(payload)
        return {"candidate_workspace_limit_bytes": payload, "suggested_limit_bytes": payload + 65536}
    def refine(image, candidates, **kwargs):
        assert candidates is detected and len(candidates["catalog"]) == count
        reservations = [event for event in science.runtime.store.events
                        if event[0] == "produce_reserve" and event[1].startswith("sa_psf:")]
        assert reservations[-1][3] == kwargs["workspace_limit_bytes"]
        computed.append(kwargs["workspace_bytes"])
        return candidates
    monkeypatch.setattr(wbpp_psf, "sa_refine_workspace_estimate", estimate)
    monkeypatch.setattr(wbpp_psf, "refine_star_alignment_psf_gpu", refine)
    run(tmp_path, science)
    assert planned == computed and planned
    assert (planned[0] > 512 * 1024**2) == (gpu_gib == 64)
    assert science.runtime.completed and not science.runtime.cancelled


def test_no_calibration_keeps_raw_integer_sa_separate_from_ss_and_drizzle(tmp_path, science):
    run(tmp_path, science, calibrated=False, lps=False, cc=False, distortion=False)
    assert all(c[1].dtype == np.dtype(np.uint16) for c in science.calls if c[0] == "warp")
    keys = [event[1] for event in science.runtime.store.events if event[0] == "source"]
    assert sum(key.reader_profile == RAW_U16 for key in keys) == 3
    assert sum(key.reader_profile == SA_F32 for key in keys) == 3
    assert all(c[2]["inherited_ic_metadata"] is False for c in science.calls if c[0] == "ss")
    assert all(h.spec.dtype == np.dtype(np.float32) for h in science.helper_calls[0]["drizzle_source_handles"].values())


def test_master_only_job_drains_checkpoint_manifest_and_closes_once(tmp_path, science):
    result, _, _ = run(tmp_path, science, lights=0)
    assert result["last_requested_stage"] == "masters" and result["outputs"] == {}
    assert not science.helper_calls and science.runtime.closed and science.runtime.completed


def test_stage_only_does_not_invoke_helper(tmp_path, science):
    result, _, _ = run(tmp_path, science, registration=False, integration=False,
                       lps=False, cc=False, measurement=False)
    assert result["last_requested_stage"] == "calibration" and result["outputs"] == {}
    assert not science.helper_calls


def test_global_drain_failure_propagates_and_cancels_before_manifest(tmp_path, science):
    science.runtime.fail_drain = True
    with pytest.raises(RuntimeError, match="asynchronous checkpoint"):
        run(tmp_path, science)
    assert science.runtime.closed and science.runtime.cancelled
    assert not (tmp_path / "output/checkpoint_manifest.json").exists()


def test_registration_scientific_failure_preserves_remaining_ids(tmp_path, monkeypatch, science):
    original = science.registration.match_catalogs
    calls = []
    def match(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise science.registration.RegistrationError("no match", {"reason": "science"})
        return original(*args, **kwargs)
    monkeypatch.setattr(science.registration, "match_catalogs", match)
    result, _, _ = run(tmp_path, science, lights=4)
    assert result["included_source_ids"] == ["L0", "L2", "L3"]
    assert result["registration_failed_source_ids"] == ["L1"]


def test_manual_reference_can_be_a_frame_rejected_by_measurement(tmp_path, monkeypatch, science):
    original = science.measurement.measure_calibrated_frame_device_gpu
    def measure(image, source_id, **options):
        if source_id == "L0":
            raise science.measurement.MeasurementError("not accepted for integration")
        return original(image, source_id, **options)
    monkeypatch.setattr(science.measurement, "measure_calibrated_frame_device_gpu", measure)
    monkeypatch.setattr(science.selection, "resolve_registration_references", lambda document, groups, **kw: {
        "by_group": {groups[0]["group_id"]: {"source_id": "L0"}}})
    result, _, _ = run(tmp_path, science, lights=4)
    assert result["included_source_ids"] == ["L1", "L2", "L3"]
    assert result["measurement_failed_source_ids"] == ["L0"]
    assert any(call[0] == "detect" and call[1].startswith("L0") for call in science.calls)


def test_ss_failure_is_recorded_and_excluded(tmp_path, monkeypatch, science):
    original = science.measurement.measure_calibrated_frame_device_gpu
    def measure(image, source_id, **options):
        if source_id == "L1":
            raise science.measurement.MeasurementError("no PSF")
        return original(image, source_id, **options)
    monkeypatch.setattr(science.measurement, "measure_calibrated_frame_device_gpu", measure)
    result, _, _ = run(tmp_path, science, lights=4)
    assert result["measurement_failed_source_ids"] == ["L1"]
    assert result["included_source_ids"] == ["L0", "L2", "L3"]


def test_fastintegration_rejected_before_runtime_creation(tmp_path, monkeypatch):
    value = prepared(tmp_path)
    value["post_groups"][0]["parameters"]["fastIntegrationData.enabled"] = True
    monkeypatch.setattr(assembly, "_new_runtime", lambda *a: pytest.fail("unsupported stage before CUDA"))
    with pytest.raises(GlassAPIError) as caught:
        assembly.execute_store(value, tmp_path, lambda *args: None)
    assert caught.value.code == "unsupported_store_stage"


@pytest.mark.parametrize("fortran", [False, True])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_external_npy_conversion_reads_bounded_byte_stripes(tmp_path, fortran, dtype):
    source = np.arange(77, dtype=dtype).reshape(7, 11) / dtype(100)
    if fortran:
        source = np.asfortranarray(source)
    path = tmp_path / "reference.npy"
    np.save(path, source)
    with path.open("rb") as stream:
        shape, order, kind = assembly._npy_header(stream, np.lib.format.read_magic(stream))
        offset = stream.tell()
    reader = assembly._NpyFloatReader(path, shape, kind, order, offset)
    expected = np.ascontiguousarray(source, dtype=np.float32).view(np.uint8).reshape(-1)
    for first, size in ((0, 13), (7, 32), (expected.size - 15, 15)):
        actual = reader.read_bytes_admitted(path, first, size)
        np.testing.assert_array_equal(actual, expected[first:first + size])
    chunk = reader.recommended_chunk_bytes(path, 4096)
    assert chunk + reader.transport_workspace_bytes(path, 0, chunk) <= 4096


def test_plain_and_extended_calibration_flags_match_existing_runner(tmp_path):
    value = prepared(tmp_path)
    group = value["light_groups"][0]
    params = value["request"]["wbpp_parameters"]
    extended = assembly._calibration_options(group, params)
    assert extended["calibrate_bias"] and extended["calibrate_dark"]
    assert extended["dark_optimization_window"] == 0
    group["parameters"]["optimizeMasterDark"] = False
    plain = assembly._calibration_options(group, params)
    assert "calibrate_bias" not in plain and "calibrate_dark" not in plain


def test_assembly_has_no_image_downloads_or_checkpoint_pixel_reloads():
    source = Path(assembly.__file__).read_text()
    for forbidden in ("np.load(", "np.stack(", "acquire_host(", ".download(", "_read_frame(", "_read_reference("):
        assert forbidden not in source


def test_extended_flat_is_calibrated_once_and_never_subtracted_twice(tmp_path, science):
    value = prepared(tmp_path)
    flat = next(group for group in value["groups"] if group["group_type"] == "flat")
    flat["parameters"]["optimizeMasterDark"] = True
    output = Path(value["request"]["output_dir"])
    output.mkdir()
    assembly.execute_store(value, output, lambda *a: None)
    flat_master = next(call for call in science.calls if call[:2] == ("master", "flat"))
    assert flat_master[2]["precalibrated"] is True
    assert flat_master[2]["master_bias"] is None and flat_master[2]["master_dark"] is None
    assert len([call for call in science.calls if call[0] == "cal" and call[1].startswith("F")]) == 3


def test_fi_flag_with_integration_off_suppresses_sa_but_preserves_global_ln_measurement(tmp_path, science):
    value = prepared(tmp_path, integration=False, lps=False, cc=False)
    value["request"]["wbpp_parameters"]["localNormalization"] = True
    value["post_groups"][0]["parameters"]["fastIntegrationData.enabled"] = True
    output = Path(value["request"]["output_dir"])
    output.mkdir()
    result = assembly.execute_store(value, output, lambda *a: None)
    assert result["last_requested_stage"] == "measurement"
    assert len([call for call in science.calls if call[0] == "ss"]) == 3
    assert not any(call[0] in {"detect", "match", "warp"} for call in science.calls)


def test_registration_off_passes_process_and_read_handles_to_same_helper(tmp_path, science):
    result, _, _ = run(tmp_path, science, registration=False, lps=False, cc=False)
    context = science.helper_calls[0]
    assert result["included_source_ids"] == ["L0", "L1", "L2"]
    assert all(handle.key.version == "calibrated.process" for handle in context["registered_handles"].values())
    assert all(handle.key.reader_profile == XISF_F32 for handle in context["registered_read_handles"].values())


def test_external_registration_reference_uses_loader_and_same_job_domain(tmp_path, monkeypatch, science):
    reference = tmp_path / "external.npy"
    np.save(reference, np.ones((21, 23), np.float64))
    monkeypatch.setattr(science.selection, "resolve_registration_references", lambda document, groups, **kw: {
        "by_group": {groups[0]["group_id"]: {"path": str(reference)}}})
    result, _, _ = run(tmp_path, science, lps=False, cc=False, distortion=False)
    assert result["included_source_ids"] == ["L0", "L1", "L2"]
    external = [event[1] for event in science.runtime.store.events
                if event[0] == "source" and event[1].source_id == "external_registration_reference"]
    assert len(external) == 1 and external[0].version == "external_sa.decode"
    assert all(call[2]["reference_shape"] == (21, 23) for call in science.calls if call[0] == "warp")


def test_raw_snapshot_mutation_rejected_before_registration(tmp_path, science):
    value = prepared(tmp_path)
    frame = value["manifest"]["frames"][0]
    path = Path(frame["path"])
    path.write_bytes(b"original")
    from glass.wbpp_independent import _input_signature
    frame["input_snapshot"] = _input_signature(path)
    path.write_bytes(b"changed size")
    loader = assembly._Inputs(science.runtime, value)
    try:
        with pytest.raises(GlassAPIError) as caught:
            loader.raw(frame["id"])
        assert caught.value.code == "input_changed"
        assert not science.runtime.store.events
    finally:
        loader.close()


def test_context_cleanup_failure_does_not_hide_scientific_error(tmp_path, monkeypatch, science):
    from glass.engine import wbpp_calibration_extensions as cal
    primary = RuntimeError("primary science failure")
    def fail(image, context):
        def close():
            raise RuntimeError("secondary close failure")
        context.close = close
        raise primary
    monkeypatch.setattr(cal, "calibrate_with_device_context", fail)
    with pytest.raises(RuntimeError) as caught:
        run(tmp_path, science, lps=False, cc=False)
    assert caught.value is primary
    assert any("secondary close failure" in note for note in primary.__notes__)
    assert science.runtime.closed and science.runtime.cancelled


def test_runtime_budget_is_total_cap_after_once_only_cuda_context_setup(tmp_path, monkeypatch):
    from glass.engine import wbpp_gpu
    from glass.engine import wbpp_physical_memory
    calls, captured = [], {}
    def setup(**options):
        calls.append(("setup", options))
        return {"configured": True}
    def memory(**options):
        calls.append(("memory", options))
        return {"free_bytes": 8 * 1024**3, "total_bytes": 12 * 1024**3}
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: SimpleNamespace(
        prepare_job_cuda_context=setup, device_memory_info=memory))
    monkeypatch.setattr(wbpp_physical_memory, "initial_physical_capacity",
                        lambda memory: (memory["free_bytes"], {"physical": {"total_bytes": 12 * 1024**3}}))
    monkeypatch.setattr(assembly, "_available_ram", lambda: 12 * 1024**3)
    def store(**kwargs):
        captured.update(kwargs)
        return object()
    monkeypatch.setattr(assembly, "FrameStore", store)
    runtime_options = {}
    def runtime(store, **kwargs):
        runtime_options.update(kwargs)
        return SimpleNamespace(store=store)
    monkeypatch.setattr(assembly, "JobRuntime", runtime)
    _, audit = assembly._new_runtime(tmp_path, {"gpu_memory_budget_bytes": 3 * 1024**3,
        "ram_memory_budget_bytes": 2 * 1024**3, "write_queue_bytes": 1000,
        "device_cache_bytes": 7, "host_cache_bytes": 9, "validation_internal_masks": True})
    assert calls == [("setup", {"device_id": 0, "required_stack_bytes": 32768}), ("memory", {"device_id": 0})]
    assert captured["gpu_budget_bytes"] == 3 * 1024**3
    assert captured["reserve_gpu_arena"] is True
    assert captured["ram_budget_bytes"] == 2 * 1024**3
    assert captured["write_queue_bytes"] == 1000
    assert audit["cuda_context_setup"] == {"configured": True}
    assert audit["gpu_reservation_attempts"][0]["status"] == "reserved"
    assert runtime_options["validation_internal_masks"] is True


@pytest.mark.parametrize("validation_masks", [False, True])
def test_lps_result_sidecar_is_deferred_and_validation_masks_are_opt_in(tmp_path, science, validation_masks):
    value = prepared(tmp_path)
    value["request"]["options"]["validation_internal_masks"] = validation_masks
    output = Path(value["request"]["output_dir"])
    output.mkdir()
    sidecar = output / "linear_pattern_reference" / "result.json"
    pending_seen = []
    def progress(stage, status, detail=None):
        if stage == "linear_pattern_reference" and status == "succeeded":
            assert not science.runtime.completed
            assert not sidecar.exists()
            metadata = next(data for path, data in science.runtime.deferred_json if path == sidecar)
            assert "sha256" not in metadata["outputs"]["pixels"]
            pending_seen.append(True)
    assembly.execute_store(value, output, progress)
    assert pending_seen == [True]
    document = json.loads(sidecar.read_text(encoding="utf-8"))
    assert document["status"] == "succeeded"
    assert document["counts"] == {"rejected_high": 7}
    assert document["reference_statistics"] == [[1.] * 6] * 3
    assert document["drizzle_metadata"] is None
    assert document["outputs"]["pixels"]["sha256"] == "test"
    assert document["outputs"]["pixels"]["persistence"] == "complete"
    assert "audit" not in document  # Preserve the legacy direct SCI layout.
    call = next(item for item in science.calls if item[0] == "lps_reference")
    assert call[4]["return_rejection_masks"] is False
    assert call[4]["preserve_validation_masks"] is validation_masks
    assert call[4]["wbpp_parameters"]["generateRejectionMaps"] is False
    observed = science.runtime.mask_observations
    assert len(observed) == 1 and observed[0][0] == "linear_pattern_reference"
    assert len(observed[0][1]) == (3 if validation_masks else 0)
    if validation_masks:
        events = science.runtime.store.events
        observation = events.index(("observe_masks", "linear_pattern_reference"))
        for handle in observed[0][1].values():
            assert events.index(("discard", handle.key)) > observation
    assert all("mask" not in artifact["path"] for artifact in science.runtime.artifacts)
