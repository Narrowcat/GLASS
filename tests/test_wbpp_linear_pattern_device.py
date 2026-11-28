"""Device LPS contracts; CPU tests use opaque tensors and never access CUDA."""
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_linear_pattern as lps


class FakeTensor:
    def __init__(self, shape=(258, 263), dtype=np.float32, device_id=0):
        self.shape, self.dtype, self.device_id = shape, np.dtype(dtype), device_id

    def __array__(self, *args, **kwargs):
        raise AssertionError("device handoff must not request a host array")


@pytest.fixture
def backend(monkeypatch):
    calls = []

    class Handle:
        def __init__(self, reference, mode, limit):
            self.shape, self.mode, self.limit = reference.shape, mode, limit
            self.closed = False

        def detections(self):
            orientations = [True, False] if self.mode == 2 else [self.mode == 0]
            return [{"lines": [[3, 0, self.shape[-2 if columns else -1]-1]],
                     "statistics": [[.01, .001, 2.]], "layers": []}
                    for columns in orientations]

        def info(self):
            return {"closed": self.closed, "shape": self.shape, "persistent_device_bytes": 0 if self.closed else 1234}

        def apply_device(self, image):
            if self.closed:
                raise RuntimeError("LPS device context is closed")
            calls.append(("apply", image))
            return {"pixels": FakeTensor(image.shape), "stages": self.detections(),
                    "execution": {"image_upload_bytes": 0, "image_download_bytes": 0,
                                  "output_truncation": False, "published_output": True}}

        def close(self):
            calls.append(("close",))
            self.closed = True

    def prepare(reference, mode, limit):
        calls.append(("prepare", reference, mode, limit))
        return Handle(reference, mode, limit)

    def query(reference, mode, limit):
        calls.append(("query", reference, mode, limit))
        return {"persistent_upper_bound_bytes": 2000, "initialization_peak_workspace_bytes": 3000,
                "output_bytes": 4 * int(np.prod(reference.shape)), "sort_scratch_bytes": 256}

    native = SimpleNamespace(DeviceTensor=FakeTensor, cuda_linear_pattern_device_context=True,
                             prepare_linear_pattern_device_context=prepare, linear_pattern_device_memory=query)
    monkeypatch.setattr(lps, "_backend", lambda: native)
    return native, calls


@pytest.mark.parametrize("shape", [(258, 263), (3, 258, 263)])
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_device_context_detects_once_and_reuses_opaque_inputs(backend, shape, mode):
    _, calls = backend
    reference, first, second = (FakeTensor(shape) for _ in range(3))
    budget = lps.query_device_context_memory(reference, mode=mode, rejection_limit=7)
    assert budget["output_bytes"] == 4 * int(np.prod(shape))
    with lps.prepare_device_context(reference, mode=mode, rejection_limit=7) as context:
        a, b = context.apply_device(first), context.apply_device(second)
        assert isinstance(a.pixels, FakeTensor) and a.pixels is not first
        assert a.pixels is not b.pixels
        assert a.defects is b.defects is context.defects
        assert [row["orientation"] for row in a.audit["stages"]] == (
            ["columns", "rows"] if mode == 2 else ["columns" if mode == 0 else "rows"])
        assert a.audit["output_truncation"] is False
        assert a.audit["execution"]["image_upload_bytes"] == 0
        assert a.audit["execution"]["image_download_bytes"] == 0
        assert context.info()["persistent_device_bytes"] == 1234
    assert [row[0] for row in calls] == ["query", "prepare", "apply", "apply", "close"]
    assert context.info()["closed"]
    with pytest.raises(RuntimeError, match="closed"):
        context.apply_device(first)


@pytest.mark.parametrize("image", [np.ones((258, 263), np.float32), FakeTensor((258, 263, 3)),
                                   FakeTensor((1, 258, 263)), FakeTensor((257, 263)),
                                   FakeTensor(dtype=np.float64), FakeTensor((258,))])
def test_device_contract_rejects_arrays_dtype_and_ambiguous_layout_before_native(backend, image):
    _, calls = backend
    with pytest.raises(lps.UnsupportedLinearPattern):
        lps.prepare_device_context(image)
    assert calls == []


@pytest.mark.parametrize("options", [{"mode": True}, {"mode": 3}, {"rejection_limit": False},
                                     {"rejection_limit": 16}])
def test_device_controls_fail_before_accessing_native(monkeypatch, options):
    monkeypatch.setattr(lps, "_backend", lambda: pytest.fail("invalid controls must not access CUDA"))
    with pytest.raises(lps.UnsupportedLinearPattern):
        lps.query_device_context_memory(FakeTensor(), **options)


def test_device_shape_failure_does_not_launch_context(backend):
    _, calls = backend
    context = lps.prepare_device_context(FakeTensor())
    with pytest.raises(lps.UnsupportedLinearPattern, match="shape differs"):
        context.apply_device(FakeTensor((259, 263)))
    assert [row[0] for row in calls] == ["prepare"]
    context.close()


def test_failed_detection_metadata_closes_new_context(backend):
    native, calls = backend
    native.prepare_linear_pattern_device_context = lambda *args: SimpleNamespace(
        detections=lambda: [], close=lambda: calls.append(("closed_failed_prepare",)))
    with pytest.raises(ValueError):
        lps.prepare_device_context(FakeTensor())
    assert calls == [("closed_failed_prepare",)]


def test_missing_device_capability_never_uses_host_entry(monkeypatch):
    from glass.engine.wbpp_gpu import CUDAUnavailableError
    monkeypatch.setattr(lps, "_backend", lambda: SimpleNamespace(
        linear_pattern_detect=lambda *args: pytest.fail("no host fallback")))
    with pytest.raises(CUDAUnavailableError, match="DeviceTensor"):
        lps.prepare_device_context(FakeTensor())


def _gpu():
    from glass.engine.wbpp_gpu import available_cuda, _backend
    if not available_cuda():
        pytest.skip("CUDA unavailable")
    native = _backend()
    if not getattr(native, "cuda_linear_pattern_device_context", False):
        pytest.skip("rebuild module with LPS DeviceTensor context")
    return native


@pytest.mark.parametrize("channels,mode", [(1, 0), (1, 1), (1, 2), (3, 2)])
def test_gpu_context_matches_host_science_and_keeps_outputs_after_close(channels, mode):
    native = _gpu()
    rng = np.random.default_rng(62448)
    shape = (258, 263) if channels == 1 else (3, 258, 263)
    reference = rng.uniform(.1, .3, shape).astype(np.float32)
    image = reference.copy()
    image.reshape(channels, 258, 263)[:, 5:230, 11] += np.float32(.01)
    defects = lps.detect(reference, mode=mode, channel_axis=0 if channels == 3 else None)
    axis = 0 if channels == 3 else None
    if mode == 2:
        from glass.engine.wbpp_measurement_gpu import normalize_xisf_input_gpu
        first_defects = lps.LinearDefects((258, 263), 0, 5, defects.columns, (), channels=channels)
        row_defects = lps.LinearDefects((258, 263), 1, 5, (), defects.rows, channels=channels)
        first = lps.apply(image, first_defects, channel_axis=axis)
        reopened = normalize_xisf_input_gpu(first.pixels.reshape(-1, 263)).reshape(shape)
        second = lps.apply(reopened, row_defects, channel_axis=axis)
        expected = second
        expected_stages = first.audit["stages"] + second.audit["stages"]
    else:
        expected = lps.apply(image, defects, channel_axis=axis)
        expected_stages = expected.audit["stages"]
    transfer = native.JobTransferContext()
    try:
        ref = transfer.upload(reference)
        before = transfer.info()
        budget = lps.query_device_context_memory(ref, mode=mode)
        context = lps.prepare_device_context(ref, mode=mode)
        info = context.info()
        assert info["persistent_device_bytes"] <= budget["persistent_upper_bound_bytes"]
        assert transfer.info()["live_device_bytes"] - before["live_device_bytes"] == info["persistent_device_bytes"]
        assert context.defects.columns == defects.columns and context.defects.rows == defects.rows
        source = transfer.upload(image)
        source_before = transfer.info()
        result = context.apply_device(source)
        after = transfer.info()
        assert after["h2d_bytes"] == source_before["h2d_bytes"]
        assert after["d2h_bytes"] - source_before["d2h_bytes"] == result.audit["execution"]["scalar_download_bytes"]
        assert after["live_device_bytes"] - source_before["live_device_bytes"] == image.nbytes
        assert result.pixels.info()["published"]
        assert result.audit["stages"] == expected_stages
        context.close()
        actual = transfer.download(result.pixels)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.pixels.view(np.uint32))
        np.testing.assert_array_equal(transfer.download(source).view(np.uint32), image.view(np.uint32))
    finally:
        transfer.close()


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_gpu_context_read_boundary_is_between_orientations_and_not_final(mode):
    native = _gpu()
    from glass.engine.wbpp_measurement_gpu import normalize_xisf_device_gpu
    reference = np.full((258, 263), .2, np.float32)
    image = reference.copy()
    image[0, :4] = [-.25, 1.25, -0., np.nextafter(np.float32(0), np.float32(1))]
    original = image.view(np.uint32).copy()
    transfer = native.JobTransferContext()
    try:
        # Constant reference creates no protected lines: correction is identity,
        # making intermediate read semantics observable independently of models.
        context = lps.prepare_device_context(transfer.upload(reference), mode=mode)
        assert not context.defects.columns and not context.defects.rows
        source = transfer.upload(image)
        before = transfer.info()
        result = context.apply_device(source)
        after = transfer.info()
        assert after["h2d_bytes"] == before["h2d_bytes"]
        assert after["d2h_bytes"] - before["d2h_bytes"] == result.audit["execution"]["scalar_download_bytes"]
        assert after["live_device_bytes"] - before["live_device_bytes"] == image.nbytes
        context.close()
        expected = image.copy()
        if mode == 2:
            expected[0, :3] = [0., 1., 0.]
        np.testing.assert_array_equal(transfer.download(result.pixels).view(np.uint32), expected.view(np.uint32))
        np.testing.assert_array_equal(transfer.download(source).view(np.uint32), original)
        # The exact shared kernel also repairs NaN, both infinities, and -0 to
        # positive zero, preserving positive subnormals. LPS initial inputs still
        # require finite samples; this kernel is for the intermediate read only.
        dirty_bits = np.array([[0x7fc00123, 0x7f800000, 0xff800000, 0x80000000,
                                0x00000001, 0x007fffff, 0xbf800000, 0x40000000]], np.uint32)
        dirty = transfer.upload(dirty_bits.view(np.float32))
        clean = normalize_xisf_device_gpu(dirty)
        expected_bits = np.array([[0, 0, 0, 0, 1, 0x007fffff, 0, 0x3f800000]], np.uint32)
        np.testing.assert_array_equal(transfer.download(clean).view(np.uint32), expected_bits)
        np.testing.assert_array_equal(transfer.download(dirty).view(np.uint32), dirty_bits)
    finally:
        transfer.close()


def test_gpu_context_rejects_cross_job_input_and_zero_background_without_publishing():
    native = _gpu()
    a, b = native.JobTransferContext(), native.JobTransferContext()
    try:
        pixels = np.full((258, 263), .2, np.float32)
        context = lps.prepare_device_context(a.upload(pixels))
        try:
            with pytest.raises(ValueError, match="accounting domain"):
                context.apply_device(b.upload(pixels))
            with pytest.raises(ValueError, match="background level is zero"):
                context.apply_device(a.upload(np.zeros_like(pixels)))
        finally:
            context.close()
    finally:
        a.close()
        b.close()
