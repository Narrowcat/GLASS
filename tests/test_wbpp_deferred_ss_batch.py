"""CPU-only exact SS assembly, admission and one-shot draft contracts."""
import gc
import weakref
import numpy as np
import pytest
from glass.engine import wbpp_measurement_gpu as measurement
from tests.test_wbpp_device_measurement_dispatch import fake_native, DeviceTensorSentinel


class Context:
    max_count = 8192
    def __init__(self, fault=None): self.calls, self.fault = [], fault
    def summarize_batch(self, anchor, rows, workspace_limit_bytes):
        self.calls.append((anchor, rows, workspace_limit_bytes))
        if self.fault == "async": raise RuntimeError("producer failed")
        values = np.array([[[2., .1, r.shape[1], .2]]*3 for r in rows])
        if self.fault == "zero": values[:, :, 2] = 0
        if self.fault == "one_zero": values[0, 0, 2] = 0
        if self.fault == "dtype": values = values.astype(np.float32)
        return dict(values=values, implementations=[["triplet_count_lut"]*3 for r in rows], workspace={"peak_bytes": 128})


def draft(n):
    vectors = np.ones((3, n), dtype=np.float64)
    vectors.flags.writeable = False
    return measurement.DeferredSSMeasurement({"ss": {"morphologyRCR": {}}, "audit": {}}, vectors)


def test_complete_deferred_gpu_work_and_exact_default_scientific_assembly(fake_native):
    native, calls = fake_native
    image = DeviceTensorSentinel()
    previous = measurement.measure_ic_frame_device_gpu(image, "same")
    calls.clear()
    expected = measurement.measure_calibrated_frame_device_gpu(image, "same", inherited_metadata=previous)
    default_calls = [c[0] for c in calls]
    calls.clear()
    pending = measurement.prepare_calibrated_frame_device_gpu(image, "same", inherited_metadata=previous, rcr_context=Context())
    assert [c[0] for c in calls] == [n for n in default_calls if n != "rcr_device"]
    assert calls[-1][0] == "location_device"
    assert pending.vectors.dtype == np.float64 and pending.vectors.flags.c_contiguous
    assert not pending.vectors.flags.writeable
    np.testing.assert_array_equal(pending.vectors, [[2, 2], [.2, .2], [.01, .01]])
    context = Context()
    results, workspace = measurement.finalize_calibrated_batch_device_gpu(image, [pending], rcr_context=context, workspace_limit_bytes=100000)
    for key in ("ss", "ic", "signal", "statistics", "catalogs"):
        assert results[0][key] == expected[key]
    assert pending.vectors is None and pending.assembled is None and pending.state == "finalized"
    assert len(context.calls) == 1 and workspace == {"peak_bytes": 128}
    with pytest.raises(RuntimeError): pending.finalize([])


def test_ragged_admission_sums_each_complete_triplet_with_headroom(fake_native):
    native, _ = fake_native
    seen = []
    def requirements(max_count, n):
        seen.append((max_count, n))
        return {"suggested_triplet_workspace_limit_bytes": 4*1024**2 + 183*n}
    native.measurement_rcr_context_requirements = requirements
    drafts = [draft(n) for n in (152, 3232, 5980)]
    limit = measurement.rcr_batch_workspace_limit_gpu(Context(), drafts)
    assert seen == [(8192, 152), (8192, 3232), (8192, 5980)]
    assert limit == 3*4*1024**2 + 183*(152+3232+5980)


def test_deferred_draft_does_not_keep_source_image_alive(fake_native):
    _, calls = fake_native
    image = DeviceTensorSentinel()
    reference = weakref.ref(image)
    pending = measurement.prepare_calibrated_frame_device_gpu(image, "same", rcr_context=Context())
    calls.clear()
    del image
    gc.collect()
    assert reference() is None
    pending.cancel()


@pytest.mark.parametrize("cap", [None, 0, -1, True, 1.5])
def test_malformed_cap_rejects_before_native_call_without_consuming_drafts(fake_native, cap):
    context, pending = Context(), draft(64)
    with pytest.raises(ValueError):
        measurement.finalize_calibrated_batch_device_gpu(DeviceTensorSentinel(), [pending], rcr_context=context, workspace_limit_bytes=cap)
    assert not context.calls and pending.state == "waiting_rcr_batch"
    pending.cancel()
    assert pending.vectors is None and pending.assembled is None


@pytest.mark.parametrize("fault", ["async", "dtype"])
def test_fatal_native_failure_cancels_and_releases_all_drafts(fake_native, fault):
    drafts = [draft(64), draft(152)]
    with pytest.raises(RuntimeError):
        measurement.finalize_calibrated_batch_device_gpu(DeviceTensorSentinel(), drafts, rcr_context=Context(fault), workspace_limit_bytes=100000)
    assert all(d.state == "cancelled" and d.vectors is None and d.assembled is None for d in drafts)


@pytest.mark.parametrize("fault,failures", [("zero", 2), ("one_zero", 1)])
def test_scientific_zero_retained_is_classified_per_frame(fake_native, fault, failures):
    drafts = [draft(64), draft(152)]
    outcomes, _ = measurement.finalize_calibrated_batch_device_gpu(DeviceTensorSentinel(), drafts, rcr_context=Context(fault), workspace_limit_bytes=100000)
    assert sum(isinstance(o, measurement.MeasurementError) for o in outcomes) == failures
    assert all(d.vectors is None and d.assembled is None for d in drafts)


from tests.test_wbpp_independent_store_rcr import rcr_science, science
from tests.test_wbpp_independent_store import prepared
from glass import wbpp_independent_store as assembly
from pathlib import Path


@pytest.mark.parametrize("fatal", [False, True])
def test_global_group_waits_batches_once_and_releases_on_abort(tmp_path, rcr_science, monkeypatch, fatal):
    state, fixture = rcr_science, rcr_science.science
    from glass.engine import wbpp_gpu
    backend = wbpp_gpu._backend()
    original_prepare = backend.measurement_prepare_rcr_context
    def prepare_context(*args, **kwargs):
        context = original_prepare(*args, **kwargs)
        context.summarize_batch = lambda *a, **k: None
        return context
    backend.measurement_prepare_rcr_context = prepare_context
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: backend)
    original_ss = fixture.measurement.measure_calibrated_frame_device_gpu
    captured = []
    def prepare_ss(image, source_id, **options):
        row = original_ss(image, source_id, **options)
        row["ss"]["morphologyRCR"] = {}
        d = measurement.DeferredSSMeasurement(row, np.ones((3, 64+len(captured)), dtype=np.float64))
        captured.append(d)
        return d
    monkeypatch.setattr(fixture.measurement, "prepare_calibrated_frame_device_gpu", prepare_ss)
    def admission(context, drafts):
        assert len(drafts) == 3 and fixture.runtime.store.pins == 0
        return 123456
    monkeypatch.setattr(fixture.measurement, "rcr_batch_workspace_limit_gpu", admission)
    def finalize(anchor, drafts, **options):
        assert fixture.runtime.store.pins == 1
        assert options["workspace_limit_bytes"] == 123456
        state.order.append("batch")
        if fatal: raise RuntimeError("async cache failure")
        summary = [(1., .1, {"retained": 64}), (.2, .01, {"retained": 64}), (.01, .001, {"retained": 64})]
        return [d.finalize(summary) for d in drafts], {"peak_bytes": 100}
    monkeypatch.setattr(fixture.measurement, "finalize_calibrated_batch_device_gpu", finalize)
    value = prepared(tmp_path, calibrated=False, masters=False, lps=False, cc=False)
    output = Path(value["request"]["output_dir"])
    output.mkdir()
    progress = []
    if fatal:
        with pytest.raises(RuntimeError, match="async cache failure"):
            assembly.execute_store(value, output, lambda *a: progress.append(a))
        assert all(d.state == "cancelled" for d in captured)
        assert "select" not in state.order and fixture.runtime.cancelled
    else:
        assembly.execute_store(value, output, lambda *a: progress.append(a))
        assert state.order == ["rcr.prepare", "ss:L0", "ss:L1", "ss:L2", "batch", "rcr.close", "select"]
        assert all(d.state == "finalized" for d in captured)
        for source_id in ("L0", "L1", "L2"):
            assert (output / "calibrated" / (source_id + "_measurement.json")).exists()
        waiting = [e for e in progress if len(e)>2 and e[2] and e[2].get("waiting") == "group_rcr_batch"]
        assert len(waiting) == 3
    assert fixture.runtime.store.pins == 0
    assert all(d.vectors is None and d.assembled is None for d in captured)
    batch = [e for e in fixture.runtime.store.events if e[:2] == ("produce_reserve", "measurement_rcr_batch")]
    assert len(batch) == 1 and batch[0][3] == 123456
