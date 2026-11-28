"""CPU-only admission/lifetime checks for the opt-in SS RCR adapter."""
from contextlib import contextmanager
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import threading
import time
import weakref

import numpy as np
import pytest

from glass import wbpp_independent_store as assembly
from glass.engine.wbpp_frame_store import CapacityError, FrameKey, FrameSpec, FrameStore, FrameStoreError
from tests.test_wbpp_independent_store import Tensor, prepared, science as _science_fixture

science = _science_fixture


@pytest.fixture
def rcr_science(science, monkeypatch):
    from glass.engine import wbpp_gpu
    monkeypatch.setattr(assembly, "_SS_RCR_CONTEXT_ENABLED", True)
    requirements_calls, prepared_contexts, tracked, order = [], [], [], []
    store = science.runtime.store

    @contextmanager
    def workspace(nbytes, label=""):
        store.events.append(("reserve", label, nbytes))
        dependencies = []
        try:
            yield SimpleNamespace(track=dependencies.append)
        finally:
            tracked.append((label, dependencies))
            store.events.append(("release", label))
    monkeypatch.setattr(store, "workspace", workspace)

    class RcrContext:
        def __init__(self, anchor):
            # The native context retains its accounting domain, not an image.
            self.domain = store.transfer_context
            self.closed, self.fail_close = False, False
            self.tensors = {
                "quantiles": Tensor(FrameSpec((4,), np.float64), "lut.quantiles"),
                "offsets": Tensor(FrameSpec((2,), np.uint64), "lut.offsets"),
            }
            prepared_contexts.append(self)
        def device_tensors(self):
            return {} if self.closed else dict(self.tensors)
        def info(self):
            return {"persistent_bytes": 48, "live_persistent_bytes": 48,
                    "setup_temp_device_bytes": 16, "setup_temp_host_bytes": 16,
                    "setup_h2d_bytes": 16, "producer_ready": False, "device_id": 0,
                    "retains_anchor": False, "compute_stream": "default_nullptr",
                    "large_state": np.empty(0)}
        def close(self):
            order.append("rcr.close")
            self.closed = True
            if self.fail_close:
                raise RuntimeError("RCR close failed")

    def requirements(count):
        requirements_calls.append(count)
        return {"persistent_bytes": 48, "setup_temp_device_bytes": 16}
    def prepare(anchor, max_count):
        assert max_count == 8192 and store.pins == 1
        order.append("rcr.prepare")
        return RcrContext(anchor)
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: SimpleNamespace(
        measurement_rcr_context_requirements=requirements,
        measurement_prepare_rcr_context=prepare))
    original_ss, original_ic = science.measurement.measure_calibrated_frame_device_gpu, science.measurement.measure_ic_frame_device_gpu
    def ss(image, source_id, **options):
        order.append("ss:" + source_id)
        assert options["rcr_context"] is prepared_contexts[0]
        assert not options["rcr_context"].closed
        return original_ss(image, source_id, **options)
    def ic(image, source_id, **options):
        order.append("ic:" + source_id)
        assert "rcr_context" not in options
        return original_ic(image, source_id, **options)
    monkeypatch.setattr(science.measurement, "measure_calibrated_frame_device_gpu", ss)
    monkeypatch.setattr(science.measurement, "measure_ic_frame_device_gpu", ic)
    plan_calls = []
    def plan(shape, **options):
        value = {"reserve_bytes": 200, "normalization_output_bytes": 0,
                 "maximum_fits_for_admission": 8192,
                 "workspace_limits": {"statistics": 200, "detector": 150,
                                      "psf": 180, "summary": 100}}
        plan_calls.append((options, value))
        return value
    monkeypatch.setattr(science.measurement, "measurement_pipeline_workspace_estimate", plan)
    original_select = science.selection.select_frames
    def select(*args, **options):
        order.append("select")
        assert prepared_contexts[0].closed
        return original_select(*args, **options)
    monkeypatch.setattr(science.selection, "select_frames", select)
    return SimpleNamespace(science=science, requirements=requirements_calls,
                           contexts=prepared_contexts, tracked=tracked, order=order, plans=plan_calls)


def pipeline(tmp_path, runtime, *, progress=None):
    value = prepared(tmp_path, calibrated=False, masters=False, lps=False, cc=False)
    return assembly._Pipeline(value, tmp_path / "out", progress or (lambda *args: None), runtime)


def test_lazy_context_once_ss_only_closes_before_selection_and_sa(tmp_path, rcr_science, monkeypatch):
    state, science = rcr_science, rcr_science.science
    value = prepared(tmp_path, calibrated=False, masters=False, lps=False, cc=False)
    output = Path(value["request"]["output_dir"])
    output.mkdir()
    progress = []
    assembly.execute_store(value, output, lambda *args: progress.append(args))
    assert state.requirements == [8192] and len(state.contexts) == 1
    assert state.order == ["rcr.prepare", "ss:L0", "ss:L1", "ss:L2", "rcr.close", "select"]
    reservations = [event for event in science.runtime.store.events if event[:2] == ("reserve", "ss.rcr.context")]
    assert reservations == [("reserve", "ss.rcr.context", 64)]
    dependencies = [values for label, values in state.tracked if label == "ss.rcr.context"]
    assert len(dependencies) == 1 and len(dependencies[0]) == 2
    assert set(dependencies[0]) == set(state.contexts[0].tensors.values())
    assert state.contexts[0].device_tensors() == {}
    assert not any(isinstance(value, Tensor) for value in state.contexts[0].__dict__.values())
    preparation = [event[2] for event in progress if event[0] == "measurement_rcr_preparation"]
    assert len(preparation) == 1 and preparation[0]["preparation_seconds"] >= 0
    assert preparation[0]["info"]["retains_anchor"] is False
    assert "large_state" not in preparation[0]["info"] and len(json.dumps(preparation[0])) < 1000
    release = science.runtime.store.events.index(("release", "ss.rcr.context"))
    sa = next(i for i, event in enumerate(science.runtime.store.events)
              if event[0] == "produce_reserve" and event[1].startswith("sa_detect:"))
    assert release < sa


def test_ic_keeps_default_path_and_does_not_initialize_rcr(tmp_path, rcr_science):
    state = rcr_science
    owner = pipeline(tmp_path, state.science.runtime)
    raw = owner.inputs.raw("L0")
    owner.measure(raw, "L0", ic=True)
    assert not state.contexts and not state.requirements
    read = owner.read_view(raw, "test.read")
    owner.measure(read, "L0")
    owner.measure(read, "L0")
    assert len(state.contexts) == 1
    assert state.plans[0][1]["workspace_limits"]["summary"] == 100
    ic_reserve = next(event for event in state.science.runtime.store.events
                      if event[0] == "produce_reserve" and event[1] == "ic_measure:L0")
    assert ic_reserve[-1] == 200
    owner.close_ss_rcr_context()
    with pytest.raises(RuntimeError, match="SS barrier"):
        owner.measure(read, "L0")


@pytest.mark.parametrize("count, existing, original_reserve, normalized", [
    (8192, 100, 200, 0), (100000, 100, 200, 96), (12, 7 * 1024**2, 10 * 1024**2, 0)])
def test_summary_cap_uses_full_fit_count_without_mutating_science_parameters(tmp_path, rcr_science, monkeypatch,
                                                                          count, existing, original_reserve, normalized):
    state = rcr_science
    source_plan = {"maximum_fits_for_admission": count, "reserve_bytes": original_reserve,
                   "normalization_output_bytes": normalized,
                   "workspace_limits": {"summary": existing, "statistics": original_reserve}}
    configs = []
    def estimate(shape, **options):
        configs.append(options["parameters"])
        return source_plan
    monkeypatch.setattr(state.science.measurement, "measurement_pipeline_workspace_estimate", estimate)
    owner = pipeline(tmp_path, state.science.runtime)
    raw = owner.inputs.raw("L0")
    read = owner.read_view(raw, "test.read")
    owner.measure(read, "L0")
    call = next(call for call in state.science.calls if call[0] == "ss")
    # The three original rows now own two int32 selection cursor planes each:
    # 24 bytes/sample plus three 16-byte task-pointer pairs. Science counts
    # are still complete, including counts above the cooperative capacity.
    cap = max(existing, 4 * 1024**2, 207 * count + 360)
    assert call[2]["workspace_limits"]["summary"] == cap
    assert call[2]["parameters"] is configs[0]
    assert source_plan["workspace_limits"]["summary"] == existing
    reserve = next(event for event in state.science.runtime.store.events
                   if event[0] == "produce_reserve" and event[1] == "measure:L0")
    assert reserve[-1] == max(original_reserve, cap + normalized)
    owner.close_ss_rcr_context()


def test_rcr_admission_failure_propagates_before_factory(tmp_path, rcr_science, monkeypatch):
    state = rcr_science
    @contextmanager
    def deny(nbytes, label=""):
        assert label == "ss.rcr.context" and nbytes == 64
        raise CapacityError("global context admission denied")
        yield
    monkeypatch.setattr(state.science.runtime.store, "workspace", deny)
    owner = pipeline(tmp_path, state.science.runtime)
    with pytest.raises(CapacityError, match="admission"):
        owner.ss_rcr_context(owner.inputs.raw("L0"))
    assert state.requirements == [8192] and not state.contexts
    assert not owner.contexts and state.science.runtime.store.pins == 0


def test_rcr_cleanup_failure_preserves_primary_science_error(tmp_path, rcr_science, monkeypatch):
    from glass.engine import wbpp_measurement_gpu
    state = rcr_science
    primary = RuntimeError("SS science failed")
    def fail(*args, **options):
        options["rcr_context"].fail_close = True
        raise primary
    monkeypatch.setattr(wbpp_measurement_gpu, "measure_calibrated_frame_device_gpu", fail)
    value = prepared(tmp_path, calibrated=False, masters=False, lps=False, cc=False)
    output = Path(value["request"]["output_dir"])
    output.mkdir()
    with pytest.raises(RuntimeError) as error:
        assembly.execute_store(value, output, lambda *args: None)
    assert error.value is primary
    assert any("RCR close failed" in note for note in primary.__notes__)
    assert len(next(values for label, values in state.tracked if label == "ss.rcr.context")) == 2
    assert state.science.runtime.closed and state.science.runtime.cancelled


class SmallTensor:
    device_id = 0
    def __init__(self, spec, domain, gate=None):
        self.shape, self.dtype, self.nbytes = spec.shape, spec.dtype, spec.nbytes
        self.domain, self.gate = domain, gate
        self.synchronized = threading.Event()
    def info(self):
        return {"published": True}
    def synchronize(self):
        if self.gate is not None:
            assert self.gate.wait(3)
        self.synchronized.set()
    def __array__(self, *args, **kwargs):
        raise AssertionError("RCR preparation must not gather image pixels")


class SmallBackend:
    def info(self):
        return {"pinned_bytes": 0}


def eventually(check):
    deadline = time.monotonic() + 3
    while not check():
        assert time.monotonic() < deadline
        time.sleep(.005)


def test_both_lut_tensors_keep_real_global_reservation_after_failed_close(tmp_path):
    backend = SmallBackend()
    store = FrameStore(gpu_budget_bytes=160, ram_budget_bytes=0, write_queue_bytes=16,
                       transient_budget_bytes=16, temp_root=tmp_path, backend=backend)
    quantile_gate, offset_gate = threading.Event(), threading.Event()
    try:
        image = SmallTensor(FrameSpec((2, 4), np.float32), backend)
        weak_image = weakref.ref(image)
        anchor = store.publish_device(FrameKey("anchor", 0, "f32"), image)
        del image
        quantiles = SmallTensor(FrameSpec((4,), np.float64), backend, quantile_gate)
        offsets = SmallTensor(FrameSpec((2,), np.uint64), backend, offset_gate)
        class Native:
            def device_tensors(self):
                return {"quantiles": quantiles, "offsets": offsets}
            def close(self):
                raise RuntimeError("native close failure")
        def factory(images):
            assert images["anchor"].domain is backend
            return Native()
        context = assembly._Context(SimpleNamespace(store=store), "ss.rcr.context", {"anchor": anchor},
                                    factory, 64, track_native_tensors=True)
        assert context.tail is None and store.status(anchor)["leases"] == 0
        store.discard(anchor)
        eventually(lambda: store.budget_info()["gpu_live_bytes"] == 64)
        gc.collect()
        assert weak_image() is None
        with pytest.raises(RuntimeError, match="native close failure"):
            context.close()
        assert context.native is None and context.tail is None
        assert store.budget_info()["gpu_pending_workspace_bytes"] == 64
        quantile_gate.set()
        eventually(quantiles.synchronized.is_set)
        assert not offsets.synchronized.is_set() and store.budget_info()["gpu_live_bytes"] == 64
        offset_gate.set()
        eventually(lambda: store.budget_info()["gpu_live_bytes"] == 0)
        assert offsets.synchronized.is_set()
    finally:
        quantile_gate.set()
        offset_gate.set()
        store.close()


def test_context_constructor_failure_releases_admission_and_anchor_pin(tmp_path):
    backend = SmallBackend()
    store = FrameStore(gpu_budget_bytes=160, ram_budget_bytes=0, write_queue_bytes=16,
                       transient_budget_bytes=16, temp_root=tmp_path, backend=backend)
    try:
        anchor = store.publish_device(FrameKey("anchor", 0, "f32"),
                                     SmallTensor(FrameSpec((2, 4), np.float32), backend))
        primary = RuntimeError("prepare failed")
        def factory(images):
            assert images["anchor"].domain is backend
            raise primary
        with pytest.raises(RuntimeError) as error:
            assembly._Context(SimpleNamespace(store=store), "ss.rcr.context", {"anchor": anchor},
                              factory, 64, track_native_tensors=True)
        assert error.value is primary
        assert store.status(anchor)["leases"] == 0
        assert store.budget_info()["gpu_workspace_bytes"] == 0
        assert store.budget_info()["gpu_live_bytes"] == anchor.spec.nbytes
    finally:
        store.close()


def test_sa_refinement_uses_proven_cooperative_circular_and_keeps_existing_controls(tmp_path, science, monkeypatch):
    from glass.engine import wbpp_psf
    calls = []
    def refine(image, detected, **options):
        calls.append(options)
        return detected
    monkeypatch.setattr(wbpp_psf, "refine_star_alignment_psf_gpu", refine)
    owner = pipeline(tmp_path, science.runtime)
    handle = owner.inputs.raw("L0")
    owner.catalog(handle, {}, True)
    assert len(calls) == 1
    assert calls[0] == {"workspace_bytes": 10, "workspace_limit_bytes": 20,
                        "parallel_finalize": True, "cooperative_circular": True, "gpu_timing": False}


def test_disabled_rcr_selector_preserves_default_ss_calls(tmp_path, science, monkeypatch):
    monkeypatch.setattr(assembly, "_SS_RCR_CONTEXT_ENABLED", False)
    value = prepared(tmp_path, calibrated=False, masters=False, lps=False, cc=False)
    output = Path(value["request"]["output_dir"])
    output.mkdir()
    progress = []
    assembly.execute_store(value, output, lambda *args: progress.append(args))
    ss = [call for call in science.calls if call[0] == "ss"]
    assert len(ss) == 3 and all("rcr_context" not in call[2] for call in ss)
    assert not any(event[0] == "measurement_rcr_preparation" for event in progress)
    assert not any(event[:2] == ("reserve", "ss.rcr.context") for event in science.runtime.store.events)


def test_foreign_job_anchor_rejected_before_native_context_factory(tmp_path):
    stores = [FrameStore(gpu_budget_bytes=160, ram_budget_bytes=0, write_queue_bytes=16,
                        transient_budget_bytes=16, temp_root=tmp_path, backend=SmallBackend()) for _ in range(2)]
    try:
        anchor = stores[0].publish_device(FrameKey("anchor", 0, "f32"),
            SmallTensor(FrameSpec((2, 4), np.float32), stores[0].transfer_context))
        def factory(images):
            pytest.fail("native context preparation must not receive another job's anchor")
        with pytest.raises(FrameStoreError, match="different job"):
            assembly._Context(SimpleNamespace(store=stores[1]), "ss.rcr.context", {"anchor": anchor},
                              factory, 64, track_native_tensors=True)
        assert stores[1].budget_info()["gpu_workspace_bytes"] == 0
        assert stores[1].budget_info()["gpu_live_bytes"] == 0
        assert stores[0].status(anchor)["leases"] == 0
    finally:
        for store in stores:
            store.close()
