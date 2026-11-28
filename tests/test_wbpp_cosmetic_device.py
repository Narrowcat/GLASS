"""Device handoff, immutable ownership and explicit cosmetic allocation budgets."""
from concurrent.futures import ThreadPoolExecutor
import gc
import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_cosmetic as cc


def test_cpu_estimate_has_no_backend_access_and_bounds_both_prepare_phases(monkeypatch):
    monkeypatch.setattr(cc, "_backend", lambda *_: pytest.fail("pure estimate touched CUDA"))
    result = cc.estimate_cosmetic_device((6422, 9600))
    n = 6422*9600
    assert result["pixels"] == n
    assert result["persistent_max_bytes"] >= n + n*np.dtype(np.uintp).itemsize + 8
    assert result["prepare_peak_extra_bytes"] >= result["map_workspace_bytes"] + n
    assert result["prepare_peak_extra_bytes"] >= 17*n+8
    assert result["apply_extra_bytes"] == 4*n


@pytest.mark.parametrize("shape", [(), (7,), (7, 7, 1), (6, 8), (7, True), (7.5, 9),
                                  (2**31, 7), (65536, 65536), None])
def test_cpu_estimate_rejects_invalid_or_overflow_geometry(shape):
    with pytest.raises(cc.UnsupportedCosmetic):
        cc.estimate_cosmetic_device(shape)


@pytest.mark.parametrize("params", [{"low": 1}, {"high": None}, {"low_sigma": 0},
                                    {"high_sigma": True}, {"high_sigma": 101}])
def test_cpu_invalid_controls_fail_before_backend(monkeypatch, params):
    monkeypatch.setattr(cc, "_backend", lambda *_: pytest.fail("invalid parameters touched CUDA"))
    with pytest.raises(cc.UnsupportedCosmetic):
        cc.CosmeticDeviceContext(object(), **params)


def test_cpu_wrapper_preserves_handles_without_array_coercion(monkeypatch):
    class Tensor:
        shape = (11, 13)
        dtype = np.dtype(np.float32)

        def __array__(self, *_args, **_kwargs):
            pytest.fail("device tensor was coerced to a host array")

    output, mask = Tensor(), Tensor()

    class Context:
        def __init__(self, source, *_args):
            assert source is dark
            self.closed = False

        def apply_device(self, source, radius, step):
            assert source is target
            assert (radius, step) == (2, 3)
            return {"pixels": output, "audit": {"persistent_bytes": 128, "low_count": 3, "high_count": 4}}

        def mask_tensor(self):
            return mask

        def info(self):
            return {"closed": self.closed}

        def close(self):
            self.closed = True

    dark, target = Tensor(), Tensor()
    monkeypatch.setattr(cc, "_backend", lambda *_: SimpleNamespace(
        cuda_cosmetic_device=True, DeviceTensor=Tensor, CosmeticDeviceContext=Context))
    context = cc.CosmeticDeviceContext(dark)
    result = context.apply_device(target, kernel_radius=2, sampling_step=3)
    assert result.pixels is output
    assert context.mask_tensor() is mask
    assert result.audit["low_count"] == 3
    assert result.audit["cpu_fallback"] is False
    assert result.audit["placement"] == "after_master_calibration_before_output_pedestal_and_truncation"
    context.close()
    with pytest.raises(RuntimeError, match="closed"):
        context.__enter__()


@pytest.fixture
def gpu():
    try:
        native = importlib.import_module("_glass_wbpp_native")
    except (ImportError, OSError):
        pytest.skip("optional CUDA module unavailable")
    if not getattr(native, "cuda_cosmetic_device", False):
        pytest.skip("cosmetic device context requires CUDA rebuild")
    if not native.cuda_available():
        pytest.skip("CUDA device unavailable")
    return native


def _dark():
    rng = np.random.default_rng(3241)
    data = rng.normal(.1, .01, (31, 37)).astype(np.float32)
    data[10:13, 12:16] = .9
    data[0, 0] = data[-1, -1] = .8
    data[22, 13:15] = .001
    return data


@pytest.mark.parametrize("step", [1, 2, 3])
def test_gpu_reuses_map_and_indices_with_no_whole_image_transfer(gpu, step):
    dark = _dark()
    reference_map = cc.build_cosmetic_map(dark, low=True, high=True, low_sigma=2, high_sigma=2)
    transfers = gpu.JobTransferContext(pinned_slot_bytes=4096)
    source = transfers.upload(dark)
    before = transfers.info()
    context = cc.CosmeticDeviceContext(source, low=True, high=True, low_sigma=2, high_sigma=2)
    estimate = cc.estimate_cosmetic_device(dark.shape)
    np.testing.assert_equal(estimate, gpu.cosmetic_device_estimate(dark.shape[1], dark.shape[0]))
    state = context.info()
    assert state["low_count"] == reference_map.audit["low_count"]
    assert state["high_count"] == reference_map.audit["high_count"]
    for key in ("center", "mad_low", "mad_high", "sigma_low", "sigma_high", "threshold_low", "threshold_high"):
        assert state[key] == reference_map.audit[key]
    assert state["persistent_bytes"] <= estimate["persistent_max_bytes"]
    assert transfers.info()["peak_device_bytes"] <= source.nbytes + estimate["prepare_peak_extra_bytes"]
    assert transfers.info()["h2d_bytes"] == before["h2d_bytes"]
    assert transfers.info()["d2h_bytes"] == before["d2h_bytes"] + 88
    assert transfers.info()["d2d_bytes"] == before["d2d_bytes"] + 8*state["defect_count"]
    source.synchronize()
    del source
    gc.collect()
    assert transfers.info()["live_device_bytes"] == state["persistent_bytes"]
    for offset in (0, .3, -.2):
        data = dark + np.float32(offset)
        target = transfers.upload(data)
        before_apply = transfers.info()
        output = context.apply_device(target, kernel_radius=2, sampling_step=step)
        assert output.pixels.info()["published"]
        after_apply = transfers.info()
        assert after_apply["h2d_bytes"] == before_apply["h2d_bytes"]
        assert after_apply["d2h_bytes"] == before_apply["d2h_bytes"] + 8
        assert after_apply["d2d_bytes"] == before_apply["d2d_bytes"] + target.nbytes
        assert output.audit["whole_image_h2d_bytes"] == output.audit["whole_image_d2h_bytes"] == 0
        expected = cc.apply_cosmetic_map(data, reference_map, kernel_radius=2, sampling_step=step)
        np.testing.assert_array_equal(transfers.download(output.pixels).view(np.uint32), expected.pixels.view(np.uint32))
        np.testing.assert_array_equal(transfers.download(target).view(np.uint32), data.view(np.uint32))
        del output, target
        gc.collect()
    assert context.info()["apply_count"] == 3
    diagnostic_mask = context.mask_tensor()
    context.close()
    np.testing.assert_array_equal(transfers.download(diagnostic_mask), reference_map.mask)
    del diagnostic_mask
    gc.collect()
    assert transfers.info()["live_device_bytes"] == 0
    assert transfers.info()["leaked_device_bytes"] == 0
    transfers.close()


def test_gpu_concurrent_outputs_survive_context_and_input_release(gpu):
    transfers = gpu.JobTransferContext(pinned_slot_bytes=4096)
    dark = _dark()
    source = transfers.upload(dark)
    context = cc.CosmeticDeviceContext(source, low_sigma=2, high_sigma=2)
    targets = [transfers.upload(dark + np.float32(i*.1)) for i in range(4)]
    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(context.apply_device, targets))
    context.close()
    del targets, source
    gc.collect()
    reference_map = cc.build_cosmetic_map(dark, low_sigma=2, high_sigma=2)
    for i, result in enumerate(results):
        expected = cc.apply_cosmetic_map(dark + np.float32(i*.1), reference_map).pixels
        np.testing.assert_array_equal(transfers.download(result.pixels).view(np.uint32), expected.view(np.uint32))
    del result, results
    gc.collect()
    assert transfers.info()["live_device_bytes"] == 0
    transfers.close()


@pytest.mark.parametrize("kind", ["constant", "signed_zero", "tiny"])
def test_gpu_map_sort_ties_and_tiny_scales_preserve_host_bits(gpu, kind):
    if kind == "constant":
        dark = np.full((9, 11), .25, np.float32)
    elif kind == "signed_zero":
        dark = np.zeros((9, 11), np.float32)
        dark.ravel()[::2] = np.float32(-0.0)
    else:
        dark = _dark() * np.float32(1e-22)
    reference = cc.build_cosmetic_map(dark, low=True, high=True, low_sigma=1, high_sigma=1)
    transfers = gpu.JobTransferContext(pinned_slot_bytes=4096)
    source = transfers.upload(dark)
    context = cc.CosmeticDeviceContext(source, low=True, high=True, low_sigma=1, high_sigma=1)
    for key in ("center", "mad_low", "mad_high", "sigma_low", "sigma_high", "threshold_low", "threshold_high"):
        actual = np.asarray([context.info()[key]], np.float64).view(np.uint64)
        expected = np.asarray([reference.audit[key]], np.float64).view(np.uint64)
        np.testing.assert_array_equal(actual, expected)
    diagnostic = context.mask_tensor()
    np.testing.assert_array_equal(transfers.download(diagnostic), reference.mask)
    context.close()
    del source, diagnostic
    gc.collect()
    assert transfers.info()["live_device_bytes"] == 0
    transfers.close()


def test_gpu_failures_do_not_mutate_inputs_or_leak_job_scratch(gpu):
    transfers = gpu.JobTransferContext(pinned_slot_bytes=4096)
    bad = _dark()
    bad[3, 4] = np.nan
    tensor = transfers.upload(bad)
    before = transfers.info()["live_device_bytes"]
    before_traffic = transfers.info()
    with pytest.raises(ValueError, match="nonfinite"):
        cc.CosmeticDeviceContext(tensor)
    gc.collect()
    assert transfers.info()["live_device_bytes"] == before
    assert transfers.info()["d2h_bytes"] == before_traffic["d2h_bytes"] + 8
    assert transfers.info()["d2d_bytes"] == before_traffic["d2d_bytes"]
    dark = transfers.upload(_dark())
    context = cc.CosmeticDeviceContext(dark)
    before = transfers.info()["live_device_bytes"]
    before_traffic = transfers.info()
    with pytest.raises(ValueError, match="nonfinite"):
        context.apply_device(tensor)
    gc.collect()
    assert transfers.info()["live_device_bytes"] == before
    assert transfers.info()["d2h_bytes"] == before_traffic["d2h_bytes"] + 8
    assert transfers.info()["d2d_bytes"] == before_traffic["d2d_bytes"]
    assert context.info()["apply_count"] == 0
    context.close()
    with pytest.raises(RuntimeError, match="closed"):
        context.apply_device(dark)
    del dark, tensor
    gc.collect()
    assert transfers.info()["live_device_bytes"] == 0
    transfers.close()


def test_gpu_rejects_same_device_cross_job_before_allocation_or_transfer(gpu):
    first = gpu.JobTransferContext(pinned_slot_bytes=4096)
    second = gpu.JobTransferContext(pinned_slot_bytes=4096)
    source = first.upload(_dark())
    foreign = second.upload(_dark())
    context = cc.CosmeticDeviceContext(source)
    # Keep only private map/indices as the accounting-domain anchor.
    source.synchronize()
    del source
    gc.collect()
    before_first, before_second = first.info(), second.info()
    with pytest.raises(ValueError, match="another job accounting domain"):
        context.apply_device(foreign)
    for owner, before in ((first, before_first), (second, before_second)):
        after = owner.info()
        for key in ("h2d_bytes", "d2h_bytes", "d2d_bytes", "allocations", "live_device_bytes"):
            assert after[key] == before[key]
    assert context.info()["apply_count"] == 0
    context.close()
    del foreign
    gc.collect()
    assert first.info()["live_device_bytes"] == second.info()["live_device_bytes"] == 0
    first.close()
    second.close()
