"""Registration metadata admission, ownership/accounting and numerical parity."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_registration_gpu as registration


def _points(n=32):
    reference = np.random.default_rng(910).uniform(40, 1800, (n, 2))
    return reference, reference + np.array([13., -8.])


def _audit(peak=1024):
    return dict(limit_bytes=100000, peak_bytes=peak, allocations=3,
                live_bytes_after_call=0, h2d_bytes=64, d2h_bytes=32,
                d2d_bytes=16, unclassified_default_copy_bytes=0)


def _result(n, success=True):
    return {"matrix": np.eye(3), "pair_indices": np.column_stack((np.arange(n), np.arange(n))),
            "votes": np.ones(n, dtype=np.int32), "inlier_mask": np.ones(n, dtype=np.uint8),
            "residuals": np.zeros(n), "summary": {"pairs": n, "success": success, "failure_code": 2}}


@pytest.mark.parametrize("counts", [(0, 0), (5, 6), (57, 74), (2100, 2500), (4000, 4800)])
@pytest.mark.parametrize("triangles", [False, True])
def test_cpu_estimate_is_pure_and_covers_unmodified_retry_schedule(counts, triangles, monkeypatch):
    monkeypatch.setattr(registration, "_native", lambda: pytest.fail("estimation touched CUDA"))
    settings = registration.RegistrationSettings(use_triangles=triangles)
    result = registration.registration_workspace_estimate(*counts, settings)
    minimum = 3 if triangles else 5
    expected = [(limit, nr, ns) for limit, nr, ns in registration._catalog_attempts(*counts, 0)
                if min(nr, ns) >= minimum and nr*ns <= 100_000_000]
    assert [(x["limit"], x["reference_retained"], x["source_retained"])
            for x in result["catalog_attempts"]] == expected
    assert result["workspace_bytes"] >= max((x["workspace_bytes"] for x in result["catalog_attempts"]), default=0)
    assert not result["measured_peak"] and not result["includes_driver_context_storage"]
    assert result["image_transfer_bytes"] == 0


def test_cpu_distortion_uses_full_catalog_for_tps_and_ignores_max_stars():
    settings = registration.RegistrationSettings(max_stars=8, distortion_correction=True)
    result = registration.registration_workspace_estimate(5000, 6000, settings)
    other = registration.registration_workspace_estimate(5000, 6000, replace(settings, max_stars=900))
    assert result == other
    assert result["effective_max_stars"] == 0
    assert result["max_spline_nodes"] == 4000
    assert result["distortion_workspace_bytes"] >= 8*4000**2
    assert result["required_cuda_stack_bytes_per_thread"] == 32768
    assert result["workspace_bytes"] >= result["distortion_workspace_bytes"]


@pytest.mark.parametrize("count", [-1, 262145, 1.5, True])
def test_cpu_invalid_estimate_counts(count):
    with pytest.raises(ValueError):
        registration.registration_workspace_estimate(count, 40)


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, 2**63])
def test_cpu_rejects_invalid_cap_before_backend(limit, monkeypatch):
    monkeypatch.setattr(registration, "_native", lambda: pytest.fail("invalid cap touched CUDA"))
    with pytest.raises(ValueError, match="workspace_limit_bytes"):
        registration.match_catalogs(*_points(), workspace_anchor=object(), workspace_limit_bytes=limit)


def test_cpu_cap_requires_explicit_anchor(monkeypatch):
    monkeypatch.setattr(registration, "_native", lambda: pytest.fail("missing anchor touched CUDA"))
    with pytest.raises(ValueError, match="workspace_anchor"):
        registration.match_catalogs(*_points(), workspace_limit_bytes=100)


def test_cpu_dispatch_preserves_seed_retries_and_accumulates_metadata(monkeypatch):
    class Tensor:
        pass
    anchor, calls = Tensor(), []
    settings = registration.RegistrationSettings(seed=73819, max_stars=0)

    def match(*args, **kwargs):
        calls.append((args, kwargs))
        result = _result(len(args[0]), success=len(calls)>1)
        result["device_workspace"] = _audit(1024*len(calls))
        return result

    monkeypatch.setattr(registration, "_native", lambda: SimpleNamespace(
        DeviceTensor=Tensor, cuda_registration_workspace=True, registration_catalogs=match))
    r, s = _points(400)
    result = registration.match_catalogs(r, s, settings=settings,
                                         workspace_anchor=anchor, workspace_limit_bytes=100000)
    assert [len(args[0]) for args, _ in calls] == [400, 250]
    assert all(args[6] == settings.seed for args, _ in calls)
    assert all(kwargs == {"workspace_anchor": anchor, "workspace_limit_bytes": 100000} for _, kwargs in calls)
    audit = result["audit"]["device_workspace"]
    assert audit["peak_bytes"] == 2048 and audit["h2d_bytes"] == 128
    assert len(audit["calls"]) == 2 and audit["image_transfer_bytes"] == 0


def test_cpu_budget_error_is_typed_and_never_changes_star_selection(monkeypatch):
    class Tensor:
        pass
    calls = []

    def match(*args, **kwargs):
        calls.append(args)
        error = RuntimeError("measurement_workspace_budget_exceeded")
        error.audit = _audit(0)
        error.code = "registration_workspace_budget_exceeded"
        raise error

    monkeypatch.setattr(registration, "_native", lambda: SimpleNamespace(
        DeviceTensor=Tensor, cuda_registration_workspace=True, registration_catalogs=match))
    with pytest.raises(registration.RegistrationWorkspaceError) as caught:
        registration.match_catalogs(*_points(400), workspace_anchor=Tensor(), workspace_limit_bytes=1)
    assert len(calls) == 1 and len(calls[0][0]) == 400
    assert caught.value.code == "registration_workspace_budget_exceeded"
    assert caught.value.audit["limit_bytes"] == 1


def test_cpu_distortion_receives_same_anchor_and_limit(monkeypatch):
    class Tensor:
        pass
    anchor, calls = Tensor(), []

    def match(*args, **kwargs):
        calls.append(kwargs)
        result = _result(len(args[0]))
        result["device_workspace"] = _audit()
        return result

    def distortion(*args, **kwargs):
        calls.append(kwargs)
        return {"audit": {"success": True, "device_workspace": _audit(2048)},
                "model": {"format": "test"}, "pair_indices": np.empty((0, 2), dtype=np.int32)}

    monkeypatch.setattr(registration, "_native", lambda: SimpleNamespace(
        DeviceTensor=Tensor, cuda_registration_workspace=True,
        registration_catalogs=match, registration_distortion=distortion))
    r, s = _points()
    result = registration.match_catalogs(r, s, source_star_bounds=np.column_stack((s-3, s+3)),
        settings=registration.RegistrationSettings(distortion_correction=True, max_stars=3),
        workspace_anchor=anchor, workspace_limit_bytes=100000)
    assert calls == [{"workspace_anchor": anchor, "workspace_limit_bytes": 100000}]*2
    assert result["audit"]["catalog_selection"]["effective_max_stars"] == 0
    assert result["audit"]["device_workspace"]["peak_bytes"] == 2048


def test_cpu_all_owned_registration_allocations_use_common_workspace():
    root = Path(__file__).resolve().parents[1]
    cu = (root/"cpp/cuda/wbpp_registration_kernels.cu").read_text()
    assert cu.index('"wbpp_registration_workspace.cuh"') < cu.index("<thrust/")
    assert "thrust::device_vector<" not in cu
    assert "cudaDeviceSynchronize(" not in cu
    assert "thrust::stable_sort_by_key(wbpp_measurement_policy()," in cu
    for name in ("outer_model", "distortion_model", "distortion_ddm"):
        source = (root/f"cpp/cuda/wbpp_registration_{name}.cuh").read_text()
        assert "cudaMalloc(" not in source and "cudaFree(" not in source
        assert "cudaDeviceSynchronize(" not in source


def _native_device():
    native = registration._native()
    if not getattr(native, "cuda_registration_workspace", False):
        pytest.skip("registration metadata workspace extension is not built")
    return native


def _exact(actual, expected):
    if isinstance(expected, dict):
        for key, value in expected.items():
            if key != "device_workspace":
                _exact(actual[key], value)
    elif isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
    else:
        assert actual == expected


@pytest.mark.parametrize("triangles,rigid,distortion", [(False, False, False), (True, False, False),
                                                       (False, True, False), (False, False, True)])
def test_gpu_legacy_and_bounded_registration_are_bit_identical(triangles, rigid, distortion):
    native = _native_device()
    r, s = _points(40)
    settings = registration.RegistrationSettings(use_triangles=triangles, rigid_transformations=rigid,
                                                  distortion_correction=distortion)
    kwargs = {"source_star_bounds": np.column_stack((s-3, s+3))} if distortion else {}
    legacy = registration.match_catalogs(r, s, settings=settings, **kwargs)
    # Legacy distortion establishes the same required context stack; production
    # prepares it before admission with prepare_job_cuda_context.
    context = native.JobTransferContext(0, 4096)
    anchor = context.upload(np.zeros((1, 1), dtype=np.float32))
    before = context.info()
    bounded = registration.match_catalogs(r, s, settings=settings, workspace_anchor=anchor,
        workspace_limit_bytes=registration.registration_workspace_estimate(40, 40, settings)["workspace_bytes"], **kwargs)
    _exact(bounded, legacy)
    audit, after = bounded["audit"]["device_workspace"], context.info()
    assert 0 < audit["peak_bytes"] <= audit["limit_bytes"]
    assert audit["live_bytes_after_call"] == audit["unclassified_default_copy_bytes"] == 0
    for direction in ("h2d_bytes", "d2h_bytes", "d2d_bytes"):
        assert after[direction]-before[direction] == audit[direction]
    assert after["legacy_allocations"] == before["legacy_allocations"]
    assert after["live_device_bytes"] == before["live_device_bytes"]
    context.close()


def test_gpu_budget_failure_cleans_up_without_scientific_retry():
    native = _native_device()
    context = native.JobTransferContext(0, 4096)
    anchor = context.upload(np.zeros((1, 1), dtype=np.float32))
    before = context.info()
    with pytest.raises(registration.RegistrationWorkspaceError) as caught:
        registration.match_catalogs(*_points(), workspace_anchor=anchor, workspace_limit_bytes=1)
    assert caught.value.code == "registration_workspace_budget_exceeded"
    assert caught.value.audit["peak_bytes"] == 0
    assert context.info()["live_device_bytes"] == before["live_device_bytes"]
    context.close()


def test_gpu_private_scratch_reuse_preserves_results_and_releases_capacity():
    native = _native_device()
    r, s = _points(160)
    settings = registration.RegistrationSettings(distortion_correction=True)
    bounds = np.column_stack((s-3, s+3))
    expected = registration.match_catalogs(r, s, settings=settings, source_star_bounds=bounds)
    context = native.JobTransferContext(0, 4096)
    anchor = context.upload(np.zeros((1, 1), dtype=np.float32))
    before = context.info()
    actual = registration.match_catalogs(r, s, settings=settings, source_star_bounds=bounds,
        workspace_anchor=anchor,
        workspace_limit_bytes=registration.registration_workspace_estimate(160, 160, settings)["workspace_bytes"])
    _exact(actual, expected)
    calls = actual["audit"]["device_workspace"]["calls"]
    assert sum(c["reuse_hits"] for c in calls) > 0
    for call in calls:
        assert call["allocation_requests"] == call["allocations"] + call["reuse_hits"]
        assert 0 < call["peak_bytes"] <= call["limit_bytes"]
        assert call["retained_bytes_after_call"] == call["live_bytes_after_call"] == 0
    after = context.info()
    assert after["live_device_bytes"] == before["live_device_bytes"]
    assert after["live_tensors"] == before["live_tensors"]
    assert after["leaked_device_bytes"] == 0
    context.close()


@pytest.mark.parametrize("cap", [8000, 16000, 32000])
def test_gpu_partial_scratch_budget_failure_then_same_job_recovers(cap):
    native = _native_device()
    r, s = _points(400)
    context = native.JobTransferContext(0, 4096)
    anchor = context.upload(np.zeros((1, 1), dtype=np.float32))
    before = context.info()
    with pytest.raises(registration.RegistrationWorkspaceError) as caught:
        registration.match_catalogs(r, s, workspace_anchor=anchor, workspace_limit_bytes=cap)
    assert caught.value.code == "registration_workspace_budget_exceeded"
    calls = caught.value.audit["calls"]
    assert len(calls) == 1  # No reduced-catalog scientific retry on budget errors.
    assert 0 < calls[0]["peak_bytes"] <= cap
    assert calls[0]["retained_bytes_after_call"] == calls[0]["live_bytes_after_call"] == 0
    assert context.info()["live_device_bytes"] == before["live_device_bytes"]
    recovered = registration.match_catalogs(r, s, workspace_anchor=anchor)
    expected = registration.match_catalogs(r, s)
    _exact(recovered, expected)
    assert context.info()["live_device_bytes"] == before["live_device_bytes"]
    assert context.info()["leaked_device_bytes"] == 0
    context.close()


def test_gpu_anchor_accounting_does_not_leak_to_another_job():
    native = _native_device()
    first, second = native.JobTransferContext(0, 4096), native.JobTransferContext(0, 4096)
    a = first.upload(np.zeros((1, 1), dtype=np.float32))
    b = second.upload(np.zeros((1, 1), dtype=np.float32))
    assert not a.shares_accounting_domain(b)
    before = second.info()
    result = registration.match_catalogs(*_points(), workspace_anchor=a)
    assert result["audit"]["device_workspace"]["allocations"] > 0
    assert result["audit"]["device_workspace"]["image_transfer_bytes"] == 0
    for key in ("allocations", "h2d_bytes", "d2h_bytes", "d2d_bytes", "live_device_bytes"):
        assert second.info()[key] == before[key]
    # Computation/scratch inherits the anchor's job. Explicit read-only export
    # is a separate transport operation: same-device foreign tensors may be
    # downloaded, and that D2H is charged to the requesting transfer context.
    # This does not adopt the tensor into the second job's processing domain.
    owner_before_export = first.info()
    exported = second.download(a)
    assert exported.dtype == np.float32 and exported.shape == (1, 1)
    assert exported.tobytes() == np.zeros((1, 1), dtype=np.float32).tobytes()
    after_export = second.info()
    assert after_export["d2h_bytes"]-before["d2h_bytes"] == 4
    for key in ("allocations", "h2d_bytes", "d2d_bytes", "live_device_bytes"):
        assert after_export[key] == before[key]
    for key in ("allocations", "h2d_bytes", "d2h_bytes", "d2d_bytes", "live_device_bytes"):
        assert first.info()[key] == owner_before_export[key]
    assert not second.owns(a)
    first.close()
    second.close()
