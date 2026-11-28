"""Device graph dispatch, bounded metadata and optional native byte parity."""

from dataclasses import replace
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_ln_estimator as ln, wbpp_warp_gpu as warp
from glass.engine.wbpp_local_normalization import WBPPDeviceNormalizationData


class FakeTensor:
    def __init__(self, shape, dtype=np.float32):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(shape)) * self.dtype.itemsize
        self.device_id = 0

    def __array__(self, *args, **kwargs):
        raise AssertionError("device samples must never enter NumPy")


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def warp_call(source, *args, **kwargs):
        calls.append(("warp", source, args, kwargs))
        h, w = args[1:3]
        return {"pixels": FakeTensor((h, w)), "valid": FakeTensor((h, w), np.uint8),
                "statistics": {"resolved_interpolation": 4}, "workspace_bytes": 1234}

    def reference(image, auxiliary, controls, **kwargs):
        calls.append(("reference", image, auxiliary, kwargs))
        return {"background": FakeTensor(image.shape), "protection_map": FakeTensor(image.shape, np.uint8),
                "rejection_map": FakeTensor(image.shape, np.uint8), "noise": .001,
                "clipped": 0, "rejected": 0, "sampling_nodes": 64, "workspace_bytes": 999}

    def target(image, protection, controls, **kwargs):
        calls.append(("target", image, protection, kwargs))
        return {"background": FakeTensor(image.shape), "rejection_map": FakeTensor(image.shape, np.uint8),
                "noise": .001, "clipped": 0, "rejected": 0, "sampling_nodes": 64}

    def model(ref, target, scale, relative, factor, no_scale, **kwargs):
        calls.append(("model", ref, target, kwargs))
        return {"scaling": FakeTensor((1, 16, 16)), "zero_offset": FakeTensor((1, 16, 16))}

    native = SimpleNamespace(DeviceTensor=FakeTensor, cuda_homography_warp=True,
        cuda_warp_interpolation_modes=True, cuda_warp_device_inputs=True, cuda_warp_uint16=True,
        cuda_warp_coordinate_grid=True, cuda_warp_coordinate_grid_device=True,
        warp_arithmetic="preserved", warp_uint16_arithmetic="preserved_integer",
        warp_homography_device=warp_call, warp_homography_uint16_device=warp_call,
        interpolate_coordinate_grid_device=lambda nodes, rw, rh, gx, gy, ox, oy, ow, oh, delta, **kw: FakeTensor((oh, ow, 2), np.float64),
        cuda_ln_estimator=True, cuda_ln_device_state=True,
        ln_reference_background=object(), ln_build_model=object(), ln_apply_process=object(),
        ln_reference_background_device=reference, ln_target_background_device=target,
        ln_build_model_device=model,
        ln_apply_process_device=lambda image, a, b, bias, truncate, **kw: FakeTensor(image.shape))
    monkeypatch.setitem(sys.modules, "_glass_wbpp_native", native)
    monkeypatch.setattr(warp, "_backend", lambda: native)
    monkeypatch.setattr(ln, "_native", lambda: native)
    return native, calls


def test_cpu_warp_keeps_image_coordinates_and_mask_as_device_handles(fake):
    source, coordinates = FakeTensor((13, 17)), FakeTensor((13, 17, 2), np.float64)
    result = warp.warp_coordinates(source, coordinates, workspace_bytes=2048)
    assert isinstance(result.pixels, FakeTensor)
    assert result.valid.dtype == np.dtype(np.uint8)
    name, received, _, kwargs = fake[1][0]
    assert name == "warp" and received is source
    assert kwargs == {"workspace_bytes": 2048}
    assert result.audit["execution"]["device_input_output"]
    integer = FakeTensor((13, 17), np.uint16)
    result = warp.warp_uint16(integer, np.eye(3))
    assert result.audit["input_dtype"] == "uint16"
    assert result.audit["source_sample_quantization"] == "uint16_round_nearest_even_before_float32_conversion"


def test_cpu_grid_outputs_device_coordinates_without_numpy_conversion(fake):
    nodes = FakeTensor((3, 4, 2), np.float64)
    output = warp.interpolate_coordinate_grid(nodes, reference_shape=(16, 24), delta=8)
    assert output.shape == (16, 24, 2)
    assert output.dtype == np.dtype(np.float64)
    requirements = warp.coordinate_grid_device_requirements(nodes.shape, (16, 24))
    assert requirements["output_bytes"] == output.nbytes
    assert requirements["workspace_bytes"] == 7 * 8 * 16 + 4


def test_cpu_ln_reuses_immutable_reference_identity_and_public_buffers(fake, monkeypatch):
    source, target = FakeTensor((256, 256)), FakeTensor((256, 256))
    config = ln.LNConfig(scale=128, no_scale=True, rejection=False)
    identity = ("job", "source", "registered", 7, "xisf_default")
    monkeypatch.setattr(ln, "_digest", lambda *args: pytest.fail("device images cannot be hashed on host"))
    state = ln.prepare_ln_reference_gpu(source, config=config, reference_identity=identity, workspace_bytes=123456789)
    assert isinstance(state, ln.LNDeviceReferenceEstimate)
    assert state.reference_digest is None
    assert set(state.device_tensors()) == {"reference_image", "background", "protection_map", "rejection_map"}
    result = ln.estimate_ln_model_gpu(source, target, reference_state=state,
        reference_identity=identity, target_identity=("target", 1), workspace_bytes=123456789)
    assert isinstance(result.model, WBPPDeviceNormalizationData)
    assert result.model.scaling.shape == (1, 16, 16)
    assert result.model.channels == 1 and not result.model.has_global_normalization
    assert len([call for call in fake[1] if call[0] == "reference"]) == 1
    assert fake[1][1][2] is state.protection_map
    with pytest.raises(ValueError, match="current image content"):
        ln.estimate_ln_model_gpu(source, target, reference_state=state, reference_identity=("wrong", 1))
    with pytest.raises(ValueError, match="reference_identity"):
        ln.prepare_ln_reference_gpu(source, config=config)
    replacement = FakeTensor((256, 256))
    assert state.with_device_tensors({"background": replacement}).background is replacement
    assert state.background is not replacement
    assert isinstance(ln.apply_ln_process_gpu(target, result.model), FakeTensor)


def test_cpu_model_export_explicitly_downloads_only_coefficients():
    model = WBPPDeviceNormalizationData(256, 256, 128, 2, True,
        FakeTensor((1, 16, 16)), FakeTensor((1, 16, 16)), np.zeros(1),
        relative_scale_factors=np.array([1.234567890123457]))
    downloaded = []

    def download(tensor):
        downloaded.append(tensor)
        return np.ones(tensor.shape, tensor.dtype)

    host = model.materialize(SimpleNamespace(download=download))
    assert downloaded == [model.scaling, model.zero_offset]
    assert not host.scaling.flags.writeable and not host.zero_offset.flags.writeable
    assert host.relative_scale_factors[0] == model.relative_scale_factors[0]
    assert model.with_device_tensors({"scaling": "global handle"}).scaling == "global handle"


def test_cpu_requirements_include_temporary_target_buffers_and_coefficients():
    config = ln.LNConfig(scale=128, no_scale=True)
    reference = ln.ln_device_requirements((256, 256), config=config, operation="reference")
    target = ln.ln_device_requirements((256, 256), config=config, operation="estimate")
    assert reference["output_bytes"] == 256 * 256 * 6
    assert target["output_bytes"] == 256 * 256 * 5 + 16 * 16 * 8
    assert target["outputs"]["scaling"]["shape"] == (1, 16, 16)
    multiscale = ln.ln_device_requirements((256, 256), config=replace(config, no_scale=False, method="multiscale"))
    assert multiscale["output_bytes"] == 256 * 256 * 11
    warp_info = warp.warp_device_requirements((13, 17), output_shape=(7, 5))
    assert warp_info["output_bytes"] == 7 * 5 * 5
    with pytest.raises(ValueError):
        ln.ln_device_requirements((True, 256), config=config)


def test_gpu_ln_larger_psf_batches_preserve_complete_model_and_admission(gpu):
    from glass.engine.wbpp_psf import psf_workspace_estimate
    yy, xx = np.indices((512, 512), dtype=np.float64)
    reference = np.random.default_rng(317).normal(.05, .0002, (512, 512))
    for cy in range(48, 480, 48):
        for cx in range(48, 480, 48):
            reference += .2 * np.exp(-((xx - cx - .2)**2 + (yy - cy + .1)**2) / 8)
    reference = reference.astype(np.float32)
    target = (reference * np.float32(1.03) + np.float32(.001)).astype(np.float32)
    config = ln.LNConfig(scale=128, rejection=False, reference_rejection=False,
                         psf_model="gaussian", psf_min_snr=0, saturation_relative=False,
                         saturation_threshold=1., allow_clustered_sources=True)
    context = gpu.create_job_transfer_context(pinned_slot_bytes=4096)
    r = t = state = result = model = None
    models = []
    try:
        r, t = context.upload(reference), context.upload(target)
        for payload in (32768 * 16, 16 * 32768 * 16):
            plan = ln.ln_device_requirements(reference.shape, config=config,
                operation="reference", psf_workspace_bytes=payload)
            psf = psf_workspace_estimate(reference.shape, config.psf_max_stars,
                                         workspace_bytes=payload)
            assert plan["workspace_bytes"] >= psf["suggested_limit_bytes"]
            state = ln.prepare_ln_reference_gpu(r, config=config, reference_identity=("ref", 1),
                workspace_bytes=plan["workspace_bytes"], psf_workspace_bytes=payload)
            target_plan = ln.ln_device_requirements(reference.shape, config=config,
                operation="estimate", psf_workspace_bytes=payload)
            result = ln.estimate_ln_model_gpu(r, t, reference_state=state, reference_identity=("ref", 1),
                workspace_bytes=target_plan["workspace_bytes"], psf_workspace_bytes=payload)
            assert result.valid
            model = result.model.materialize(context)
            models.append((model.scaling.copy(), model.zero_offset.copy(), model.bias.copy()))
            state = result = model = None
        for actual, expected in zip(models[1], models[0]):
            np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8))
    finally:
        r = t = state = result = model = None
        context.close()
    assert context.info()["live_tensors"] == context.info()["live_device_bytes"] == context.info()["live_events"] == 0


@pytest.fixture
def gpu():
    from glass.engine import wbpp_gpu
    if not wbpp_gpu.available_cuda():
        pytest.skip("optional CUDA device unavailable")
    native = wbpp_gpu._backend()
    if not all(getattr(native, flag, False) for flag in
               ("cuda_device_tensor", "cuda_warp_device_inputs", "cuda_warp_coordinate_grid_device", "cuda_ln_device_state")):
        pytest.skip("warp/LN device module requires rebuild")
    return native


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_gpu_device_warp_matches_host_sampler_and_scalar_only_downloads(gpu, dtype):
    rng = np.random.default_rng(173)
    source = rng.integers(0, 65536, (31, 37), dtype=np.uint16)
    if dtype == np.float32:
        source = (source.astype(np.float64) / 65535).astype(np.float32)
    matrix = np.array([[1., 0, .37], [0, 1., -.21], [0, 0, 1.]])
    function = warp.warp_uint16 if dtype == np.uint16 else warp.warp
    expected = function(source, matrix)
    context = gpu.JobTransferContext(pinned_slot_bytes=4096)
    try:
        tensor = context.upload(source)
        before = context.info()["d2h_bytes"]
        actual = function(tensor, matrix)
        assert context.info()["d2h_bytes"] - before <= 96
        np.testing.assert_array_equal(context.download(actual.pixels).view(np.uint32), expected.pixels.view(np.uint32))
        np.testing.assert_array_equal(context.download(actual.valid), expected.valid.astype(np.uint8))
    finally:
        context.close()


def test_gpu_grid_to_warp_keeps_coordinates_device_and_matches_host(gpu):
    shape, delta = (32, 40), 8.
    y, x = np.mgrid[:5, :6]
    nodes = np.stack((x * delta + .13, y * delta - .11), axis=-1).astype(np.float64)
    source = np.random.default_rng(71).uniform(.01, .4, shape).astype(np.float32)
    expected_xy = warp.interpolate_coordinate_grid(nodes, reference_shape=shape, delta=delta)
    expected = warp.warp_coordinates(source, expected_xy)
    context = gpu.JobTransferContext(pinned_slot_bytes=4096)
    try:
        image, node_tensor = context.upload(source), context.upload(nodes)
        before = context.info()["d2h_bytes"]
        coordinates = warp.interpolate_coordinate_grid(node_tensor, reference_shape=shape, delta=delta)
        actual = warp.warp_coordinates(image, coordinates)
        assert context.info()["d2h_bytes"] - before <= 100
        np.testing.assert_array_equal(context.download(coordinates).view(np.uint64), expected_xy.view(np.uint64))
        np.testing.assert_array_equal(context.download(actual.pixels).view(np.uint32), expected.pixels.view(np.uint32))
    finally:
        context.close()


def test_gpu_ln_persistent_reference_and_coefficients_match_host(gpu):
    rng = np.random.default_rng(2181)
    reference = rng.uniform(.05, .15, (256, 256)).astype(np.float32)
    target = (reference * np.float32(1.03) + np.float32(.001)).astype(np.float32)
    config = ln.LNConfig(scale=128, no_scale=True, rejection=False, hot_pixel_filter_radius=0)
    host_state = ln.prepare_ln_reference_gpu(reference, config=config)
    expected = ln.estimate_ln_model_gpu(reference, target, reference_state=host_state)
    context = gpu.JobTransferContext(pinned_slot_bytes=8192)
    try:
        r, t = context.upload(reference), context.upload(target)
        state = ln.prepare_ln_reference_gpu(r, config=config, reference_identity=("ref", 1))
        before = context.info()["d2h_bytes"]
        actual = ln.estimate_ln_model_gpu(r, t, reference_state=state, reference_identity=("ref", 1))
        assert context.info()["d2h_bytes"] - before < reference.nbytes
        for name in ("background", "protection_map", "rejection_map"):
            np.testing.assert_array_equal(context.download(getattr(state, name)), getattr(host_state, name))
        host_model = actual.model.materialize(context)
        np.testing.assert_array_equal(host_model.scaling.view(np.uint32), expected.model.scaling.view(np.uint32))
        np.testing.assert_array_equal(host_model.zero_offset.view(np.uint32), expected.model.zero_offset.view(np.uint32))
        expected_image = ln.apply_ln_process_gpu(target, expected.model)
        actual_image = ln.apply_ln_process_gpu(t, actual.model)
        np.testing.assert_array_equal(context.download(actual_image).view(np.uint32), expected_image.view(np.uint32))
    finally:
        context.close()
