"""Complete independent distortion states, capacity failure and shared accounting."""
import gc
import importlib

import numpy as np
import pytest


@pytest.fixture
def device():
    native = importlib.import_module("_glass_wbpp_native")
    if not hasattr(native, "registration_distortion_cohort") or not native.cuda_available():
        pytest.skip("native registration cohorts unavailable")
    native.prepare_job_cuda_context(device_id=0, required_stack_bytes=32768)
    return native


def _same(a, b):
    if isinstance(b, dict):
        assert set(a) == set(b)
        for k in b:
            _same(a[k], b[k])
    elif isinstance(b, np.ndarray):
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
    else:
        assert a == b


def _fields():
    r = np.random.default_rng(67111).uniform(30, 1800, (96, 2))
    shifts = (np.array([3., -2.]), np.array([-5., 1.]))
    sources = [r + shift + np.column_stack((.03*np.sin(r[:, 0]/70), .02*np.cos(r[:, 1]/90))) for shift in shifts]
    bounds = [np.column_stack((s-3, s+3)) for s in sources]
    matrices = [np.array([[1., 0., shift[0]], [0., 1., shift[1]], [0., 0., 1.]]) for shift in shifts]
    return r, sources, bounds, matrices


def test_cohort_keeps_failure_and_complete_model_states_independent(device):
    r, sources, bounds, matrices = _fields()
    matrices[0] = np.zeros((3, 3))
    expected = [device.registration_distortion(r, s, b, h) for s, b, h in zip(sources, bounds, matrices)]
    actual = device.registration_distortion_cohort(r, sources, bounds, matrices)
    assert not actual["results"][0]["audit"]["success"]
    assert actual["results"][1]["audit"]["success"]
    for a, b in zip(actual["results"], expected, strict=True):
        _same(a, b)


def test_partial_cohort_budget_failure_then_same_owner_recovers(device):
    r, sources, bounds, matrices = _fields()
    context = device.create_job_transfer_context(pinned_slot_bytes=4096)
    anchor = context.upload(np.zeros(1, np.uint8))
    before = context.info()
    try:
        for cap in (1, 16000):
            with pytest.raises(RuntimeError) as caught:
                device.registration_distortion_cohort(r, sources, bounds, matrices,
                    workspace_anchor=anchor, workspace_limit_bytes=cap)
            assert caught.value.code == "registration_workspace_budget_exceeded"
            assert caught.value.audit["peak_bytes"] <= cap
            assert caught.value.audit["live_bytes_after_call"] == caught.value.audit["retained_bytes_after_call"] == 0
            assert context.info()["live_device_bytes"] == before["live_device_bytes"]
        expected = [device.registration_distortion(r, s, b, h) for s, b, h in zip(sources, bounds, matrices)]
        actual = device.registration_distortion_cohort(r, sources, bounds, matrices,
            workspace_anchor=anchor, workspace_limit_bytes=32*1024**2)
        for a, b in zip(actual["results"], expected, strict=True):
            _same(a, b)
        audit = actual["cohort"]["device_workspace"]
        assert audit["image_transfer_bytes"] == audit["unclassified_default_copy_bytes"] == 0
        assert audit["live_bytes_after_call"] == audit["retained_bytes_after_call"] == 0
        assert 0 < audit["peak_bytes"] <= audit["limit_bytes"]
        assert context.info()["live_device_bytes"] == before["live_device_bytes"]
    finally:
        del anchor
        gc.collect()
        context.close()
    assert all(context.info()[k] == 0 for k in ("live_tensors", "live_device_bytes", "live_events", "leaked_device_bytes", "pinned_bytes"))


@pytest.mark.parametrize("mismatch", ["empty", "bounds", "matrices"])
def test_cohort_rejects_mismatched_lists_before_allocation(device, mismatch):
    r, sources, bounds, matrices = _fields()
    if mismatch == "empty":
        sources, bounds, matrices = [], [], []
    elif mismatch == "bounds":
        bounds.pop()
    else:
        matrices.pop()
    with pytest.raises(ValueError, match="cohort"):
        device.registration_distortion_cohort(r, sources, bounds, matrices)


def test_frontend_validates_all_bounds_before_backend(monkeypatch):
    from glass.engine import wbpp_registration_gpu as registration
    r, sources, bounds, _ = _fields()
    bounds[1][0, 2] = bounds[1][0, 0]
    monkeypatch.setattr(registration, "_native", lambda: pytest.fail("invalid second-frame bounds touched CUDA"))
    with pytest.raises(ValueError, match="positive width"):
        registration.match_catalogs_cohort(r, sources, source_star_bounds=bounds,
            settings=registration.RegistrationSettings(distortion_correction=True))


def test_scientific_failure_transport_does_not_retain_borrowed_images(monkeypatch):
    import weakref
    from glass.engine import wbpp_registration_gpu as registration
    r, sources, bounds, _ = _fields()
    monkeypatch.setattr(registration, "_native", lambda: type("Backend", (), {"registration_distortion_cohort": True})())
    class Borrowed:
        pass
    references = []
    def fail(*args, **kwargs):
        images = {"first": Borrowed(), "second": Borrowed()}
        references.extend(weakref.ref(value) for value in images.values())
        raise registration.RegistrationError("scientific fit failure", {"summary": {"success": False, "failure_code": 2}})
    monkeypatch.setattr(registration, "_match_catalogs_impl", fail)
    results, _ = registration.match_catalogs_cohort(r, sources, source_star_bounds=bounds,
        settings=registration.RegistrationSettings(distortion_correction=True))
    assert all(isinstance(result, registration.RegistrationError) and result.__traceback__ is None for result in results)
    assert all(reference() is None for reference in references)


def test_failure_results_release_actual_job_tensors_without_gc(device, monkeypatch):
    from glass.engine import wbpp_registration_gpu as registration
    r, sources, bounds, _ = _fields()
    monkeypatch.setattr(registration, "_native", lambda: device)
    def fail(*args, **kwargs):
        # This fixture performs no native math; its workspace call list is empty.
        raise registration.RegistrationError("expected scientific failure", {
            "summary": {"success": False, "failure_code": 2}, "device_workspace": {"calls": []}})
    monkeypatch.setattr(registration, "_match_catalogs_impl", fail)
    context = device.create_job_transfer_context(pinned_slot_bytes=4096)
    images = {str(i): context.upload(np.zeros((32, 48), np.float32)) for i in range(2)}
    def producer(borrowed):
        return registration.match_catalogs_cohort(r, sources, source_star_bounds=bounds,
            settings=registration.RegistrationSettings(distortion_correction=True), workspace_anchor=borrowed["0"])
    outcomes, _ = producer(images)
    assert all(isinstance(row, registration.RegistrationError) for row in outcomes)
    del images
    assert context.info()["live_tensors"] == context.info()["live_device_bytes"] == 0
    context.close()
    assert context.info()["live_events"] == context.info()["pinned_bytes"] == 0
