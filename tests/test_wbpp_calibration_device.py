"""Device-only calibration/master adapters, ownership and exact host parity."""
import gc
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_gpu, wbpp_masters as masters
from glass.engine import wbpp_calibration_extensions as calibration
from glass.engine import wbpp_dark_optimization as dark_optimization


class MetadataTensor:
    def __init__(self, shape=(31, 37), dtype=np.float32, device_id=0):
        self.shape, self.dtype, self.device_id = shape, np.dtype(dtype), device_id
        self.nbytes = int(np.prod(shape)) * self.dtype.itemsize

    def __array__(self, *_args, **_kwargs):
        pytest.fail("device image materialized on CPU")

    def info(self):
        return {"published": True}


@pytest.mark.parametrize("shape", [(), (0, 2), (True, 2), (2, 3, 4, 5)])
def test_cpu_calibration_memory_invalid_geometry(shape, monkeypatch):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("pure estimate loaded CUDA"))
    with pytest.raises(ValueError):
        calibration.calibration_device_memory_requirements(shape)


def test_cpu_memory_reservations_exclude_global_inputs_and_account_outputs(monkeypatch):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("pure estimate loaded CUDA"))
    cal = calibration.calibration_device_memory_requirements((6422, 9600), prepared_master_shapes=[(6422, 9600)] * 3)
    assert cal["persistent_prepared_master_bytes"] == 12 * 6422 * 9600
    assert cal["workspace_limit_enforced"]
    plan = masters.master_device_memory_requirements(20, (6422, 9600), frame_type="flat",
        config=masters.MasterConfig(large_scale_rejection=True))
    assert plan["device_output_bytes"] == 16 * 6422 * 9600
    assert plan["private_input_cache_bytes"] == 0
    assert plan["large_scale_extra_upper_bound_bytes"] == 17 * 6422 * 9600


@pytest.mark.parametrize("kwargs", [{"frame_count": 3}, {"frame_count": 3, "shape": (4, 5)},
                                    {"frame_count": 2, "shape": (4, 5), "anchor": MetadataTensor()}])
def test_cpu_provider_preflight_does_not_fetch_or_probe_cuda(monkeypatch, kwargs):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("invalid request loaded CUDA"))
    with pytest.raises(ValueError):
        masters.build_master_device(lambda *args: pytest.fail("provider called"), frame_type="bias", **kwargs)


def test_cpu_device_calibration_closed_context_rejects_without_converting_pixels(monkeypatch):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("closed context loaded CUDA"))
    context = calibration.PreparedDeviceCalibrationContext((31, 37), (1, 31, 37), {},
        None, None, None, None, (), {}, {}, (), SimpleNamespace(), _closed=True)
    with pytest.raises(ValueError, match="closed"):
        calibration.calibrate_with_device_context(MetadataTensor(), context)


@pytest.mark.parametrize("controls", [{"low": -1}, {"threshold": 2}, {"cfa_bin": True}, {"window": -1}])
def test_cpu_device_dark_preflight_reads_no_samples(monkeypatch, controls):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("invalid dark controls loaded CUDA"))
    with pytest.raises(ValueError):
        dark_optimization.optimize_dark_device(MetadataTensor(), MetadataTensor(), **controls)


@pytest.fixture
def gpu():
    native = wbpp_gpu._backend()
    if not getattr(native, "cuda_calibration_device", False) or not getattr(native, "cuda_masters_device", False):
        pytest.skip("calibration/master DeviceTensor entry points require rebuild")
    if not native.cuda_available():
        pytest.skip("CUDA device unavailable")
    return native


def _frames(shape=(128, 128)):
    rng = np.random.default_rng(195321)
    bias = rng.uniform(.01, .012, shape).astype(np.float32)
    dark = bias + rng.uniform(.001, .003, shape).astype(np.float32)
    dark.reshape(-1)[::17] += np.float32(.09)
    raw = (.22 + .73 * (dark.astype(float) - bias) + rng.normal(0, .001, shape)).astype(np.float32)
    flat = rng.uniform(.6, .9, shape).astype(np.float32)
    raw.reshape(-1)[0] = 0
    flat.reshape(-1)[0] = 0
    return raw, bias, dark, flat


@pytest.mark.parametrize("options", [
    {}, {"calibrate_dark": True, "optimize_darks": True, "dark_optimization_window": 0},
    {"cosmetic_high": True, "cosmetic_low": True},
    {"output_pedestal_mode": "auto"},
    {"cfa_pattern": "RGGB"},
    {"calibrate_flat": True, "calibrate_dark": True},
])
def test_gpu_device_context_preserves_host_pixels_scalars_and_no_image_roundtrips(gpu, options):
    raw, bias, dark, flat = _frames()
    expected = calibration.calibrate_light(raw, master_bias=bias, master_dark=dark, master_flat=flat, **options)
    transfer = gpu.create_job_transfer_context(pinned_slot_bytes=4096)
    context = None
    try:
        target, b, d, f = [transfer.upload(x) for x in (raw, bias, dark, flat)]
        context = calibration.prepare_calibration_device_context(raw.shape, anchor=target,
            master_bias=b, master_dark=d, master_flat=f, **options)
        before = transfer.info()
        result = calibration.calibrate_with_device_context(target, context)
        after = transfer.info()
        assert result.pixels.info()["published"]
        # Only factors, small controls and audit scalars cross this boundary.
        assert after["h2d_bytes"] - before["h2d_bytes"] < 4096
        assert after["d2h_bytes"] - before["d2h_bytes"] < 4096
        actual = transfer.download(result.pixels)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.pixels.view(np.uint32))
        for key in ("output_pedestal_dn", "clipped_low_count", "clipped_high_count", "auto_tail_count", "dark_factors", "flat_scaling_factors"):
            np.testing.assert_array_equal(result.audit[key], expected.audit[key])
        np.testing.assert_array_equal(transfer.download(target).view(np.uint32), raw.view(np.uint32))
        context.close()
        np.testing.assert_array_equal(transfer.download(result.pixels), actual)
    finally:
        if context is not None:
            context.close()
        transfer.close()


def test_gpu_device_rgb_context_and_overscan_crop_preserve_channels(gpu):
    raw, bias, dark, flat = _frames((3, 32, 40))
    config = {"overscanEnabled": True, "overscanImageX0": 2, "overscanImageY0": 2,
              "overscanImageX1": 38, "overscanImageY1": 30,
              "overscanRegions": [[True, 0, 0, 2, 2, 2, 2, 38, 30]]}
    # Each master/target has a small independent, finite overscan reference.
    for image in (raw, bias, dark, flat):
        image[:, :2, :2] = .001
    options = dict(channel_axis=0, calibrate_bias=True, calibrate_dark=True, calibrate_flat=True,
                   cosmetic_high=True, overscan_config=config, output_pedestal_dn=7)
    expected = calibration.calibrate_light(raw, master_bias=bias, master_dark=dark, master_flat=flat, **options)
    transfer = gpu.create_job_transfer_context(pinned_slot_bytes=4096)
    context = None
    try:
        target, b, d, f = [transfer.upload(x) for x in (raw, bias, dark, flat)]
        context = calibration.prepare_calibration_device_context(raw.shape, anchor=target,
            master_bias=b, master_dark=d, master_flat=f, **options)
        result = calibration.calibrate_with_device_context(target, context)
        np.testing.assert_array_equal(transfer.download(result.pixels).view(np.uint32), expected.pixels.view(np.uint32))
        assert result.pixels.shape == (3, 28, 36)
    finally:
        if context is not None:
            context.close()
        transfer.close()


@pytest.mark.parametrize("cosmetic", [False, True])
def test_gpu_plain_pipeline_calibration_matches_legacy_nonextended_path(gpu, cosmetic):
    from glass.engine.wbpp_cosmetic import calibrate_light as plain_calibration
    raw, _bias, dark, flat = _frames()
    # The ordinary pipeline selects the unoptimized dark containing its own
    # bias, and passes calibrate_dark=False. Device context must preserve that.
    options = dict(cosmetic_high=cosmetic, cosmetic_high_sigma=10,
                   output_pedestal_mode="auto", auto_pedestal_limit=.0001)
    expected = plain_calibration(raw, master_dark=dark, master_flat=flat,
                                  calibrate_dark=False, **options)
    transfer = gpu.create_job_transfer_context(pinned_slot_bytes=4096)
    context = None
    try:
        target, d, f = [transfer.upload(x) for x in (raw, dark, flat)]
        context = calibration.prepare_calibration_device_context(raw.shape, anchor=target,
            master_dark=d, master_flat=f, calibrate_bias=False, calibrate_dark=False,
            calibrate_flat=False, optimize_darks=False, **options)
        actual = calibration.calibrate_with_device_context(target, context)
        np.testing.assert_array_equal(transfer.download(actual.pixels).view(np.uint32), expected.pixels.view(np.uint32))
        for key in ("output_pedestal_dn", "clipped_low_count", "clipped_high_count", "auto_tail_count"):
            assert actual.audit[key] == expected.audit[key]
    finally:
        if context is not None:
            context.close()
        transfer.close()


def test_gpu_device_uint16_decode_preserves_all_codes(gpu):
    source = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    transfer = gpu.create_job_transfer_context(pinned_slot_bytes=4096)
    try:
        tensor = transfer.upload(source)
        output = gpu.calibration_decode_uint16_device(tensor)
        expected = (source.astype(np.float64) / 65535).astype(np.float32)
        np.testing.assert_array_equal(transfer.download(output).view(np.uint32), expected.view(np.uint32))
    finally:
        transfer.close()


def test_gpu_device_context_rejects_foreign_job_and_budget_failure_is_clean(gpu):
    first, second = gpu.create_job_transfer_context(), gpu.create_job_transfer_context()
    try:
        source = first.upload(np.full((31, 37), .4, np.float32))
        other = second.upload(np.full((31, 37), .01, np.float32))
        workspace = gpu.create_calibration_device_workspace(source, 64)
        with pytest.raises(ValueError, match="job"):
            gpu.calibration_prepared_device(source, other, None, None, np.ones(1, np.float32), workspace)
        with pytest.raises(RuntimeError, match="budget"):
            gpu.overscan_device(source, np.empty((0, 8), np.int32), np.array([0, 0, 37, 31], np.int32), 0., workspace)
        workspace.close()
        gc.collect()
        assert first.info()["live_device_bytes"] == source.nbytes
        assert first.info()["leaked_device_bytes"] == 0
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("kind", ["bias", "flat"])
@pytest.mark.parametrize("rejection", ["none", "percentile", "sigma", "winsorized", "linear_fit", "gesd", "rcr"])
def test_gpu_device_master_outputs_exact_and_integer_maps_preserved(gpu, kind, rejection):
    data = np.random.default_rng(3210).uniform(.1, .8, (10, 35, 67)).astype(np.float32)
    data[:, 0, 0] = 0
    cfg = masters.MasterConfig(rejection=rejection)
    expected = masters.build_master(list(data), frame_type=kind, config=cfg)
    transfer = gpu.create_job_transfer_context(pinned_slot_bytes=4096)
    result = None
    try:
        frames = [transfer.upload(x) for x in data]
        before = transfer.info()
        result = masters.build_master_device(frames, frame_type=kind, config=cfg, tile_rows=9)
        after = transfer.info()
        assert after["h2d_bytes"] - before["h2d_bytes"] < 4096
        assert after["d2h_bytes"] - before["d2h_bytes"] < 4096
        for key in ("pixels", "coverage", "rejection_low", "rejection_high"):
            np.testing.assert_array_equal(transfer.download(getattr(result, key)), getattr(expected, key))
        assert result.coverage.dtype == np.dtype(np.uint32)
        np.testing.assert_array_equal(result.normalization_scales, expected.normalization_scales)
        result.workspace.close()
        np.testing.assert_array_equal(transfer.download(result.pixels), expected.pixels)
    finally:
        if result is not None:
            result.workspace.close()
        transfer.close()


def test_gpu_partial_master_provider_with_large_scale_keeps_original_order(gpu):
    data = np.random.default_rng(3211).normal(.3, .004, (10, 65, 67)).astype(np.float32)
    data[0, 10:35, 9:32] += .3
    cfg = masters.MasterConfig(combination="median", large_scale_rejection=True, large_scale_layers=1)
    expected = masters.build_master(list(data), frame_type="flat", config=cfg, precalibrated=True)
    transfer = gpu.create_job_transfer_context(pinned_slot_bytes=4096)
    anchor = transfer.upload(np.zeros(1, np.uint8))
    calls = []
    result = None

    def provider(index, y, rows):
        calls.append((index, y, rows))
        return transfer.upload(np.ascontiguousarray(data[index, y:y+rows]))

    try:
        result = masters.build_master_device(provider, frame_type="flat", frame_count=10, shape=(65, 67),
            anchor=anchor, config=cfg, precalibrated=True, tile_rows=8)
        assert calls[:10] == [(i, 0, 65) for i in range(10)]
        for key in ("pixels", "coverage", "rejection_low", "rejection_high"):
            np.testing.assert_array_equal(transfer.download(getattr(result, key)), getattr(expected, key))
        assert result.audit["private_input_cache"] is False
    finally:
        if result is not None:
            result.workspace.close()
        transfer.close()
