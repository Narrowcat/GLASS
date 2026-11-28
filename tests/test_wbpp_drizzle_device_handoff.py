"""CPU contract tests and opt-in-through-selection GPU handoff parity tests."""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_drizzle_integration as di
from glass.wbpp_independent_drizzle import LeasedDrizzleSources


class FakeTensor:
    def __init__(self, source_id, shape=(5, 7), dtype=np.float32):
        self.source_id, self.shape, self.dtype = source_id, shape, np.dtype(dtype)
        self.device_id = 0

    def __array__(self, *args, **kwargs):
        raise AssertionError("device samples must not become NumPy arrays")


class FakeStore:
    job_id = "job-local"

    def __init__(self):
        self.events, self.active = [], None

    def retain(self, handle):
        self.events.append(("retain", handle.key.source_id))

    def release(self, handle):
        self.events.append(("release", handle.key.source_id))

    @contextmanager
    def acquire_device(self, handle):
        assert self.active is None
        self.active = handle.key.source_id
        self.events.append(("acquire", self.active))
        try:
            yield FakeTensor(self.active, handle.spec.shape)
        finally:
            self.events.append(("unpin", self.active))
            self.active = None


def handles():
    return {str(i): SimpleNamespace(job_id="job-local", key=SimpleNamespace(
        source_id=str(i), version="post_cc.pre_sa.read", reader_profile="xisf-default-f32"),
        spec=SimpleNamespace(shape=(5, 7), dtype=np.dtype(np.float32))) for i in range(3)}


class FakeWorkspace:
    def __init__(self, store, *, fail=False):
        self.store, self.fail = store, fail
        self.closed = False
        self.frames = 0
        self.grids = []
        self.rows = []

    def begin_frame(self, source, *args):
        assert isinstance(source, FakeTensor)
        assert self.store.active == source.source_id
        self.source_id = source.source_id

    def set_distortion_grid(self, grid):
        assert isinstance(grid, FakeTensor)
        self.grids.append(grid)

    def accumulate_distortion_rows(self, start, rows):
        assert self.store.active == self.source_id
        if self.fail:
            raise RuntimeError("injected device geometry failure")
        self.rows.append((start, rows))

    def accumulate_rows(self, v, c, e, start, rows):
        self.accumulate_distortion_rows(start, rows)

    def end_frame(self):
        assert self.store.active == self.source_id
        self.frames += 1

    def finalize(self, shrink, truncate, return_device=False):
        if return_device:
            return {key: FakeTensor(key) for key in ("pixels", "weights")}
        return {key: np.zeros((1, 5, 7), np.float32) for key in ("pixels", "weights")}

    def info(self):
        return {"frames": self.frames, "coordinate_block_d2h_bytes": 0}

    def close(self):
        self.closed = True


def backend(monkeypatch, store, *, fail=False):
    workspace = FakeWorkspace(store, fail=fail)
    native = SimpleNamespace(DeviceTensor=FakeTensor, drizzle_accumulate=lambda: None,
                             drizzle_finalize=lambda: None,
                             create_drizzle_workspace=lambda *args, **kwargs: workspace)
    monkeypatch.setattr(di, "_backend", lambda: native)
    return workspace


@pytest.mark.parametrize("field,value", [
    ("version", "registered.process"), ("version", "post_cc.process"),
    ("reader_profile", "process-unclipped"), ("source_id", "different"),
])
def test_handle_reader_and_version_are_explicit(field, value):
    catalog = handles()
    setattr(catalog["1"].key, field, value)
    with pytest.raises(ValueError, match="post_cc.pre_sa.read"):
        LeasedDrizzleSources(FakeStore(), list(catalog), catalog)


def test_handle_from_another_job_is_rejected():
    catalog = handles()
    catalog["0"].job_id = "previous-job"
    with pytest.raises(ValueError, match="this job|post_cc.pre_sa.read"):
        LeasedDrizzleSources(FakeStore(), list(catalog), catalog)


def test_source_lease_is_held_through_all_row_consumers(monkeypatch):
    store, catalog = FakeStore(), handles()
    workspace = backend(monkeypatch, store)
    with LeasedDrizzleSources(store, list(catalog), catalog) as sources:
        result = di.integrate_drizzle_gpu(sources, np.repeat(np.eye(3)[None], 3, axis=0), geometry_rows=2)
        assert result.pixels.shape == (5, 7)
        assert sources.info()["normalization_repeated"] is False
    assert workspace.closed and workspace.frames == 3
    assert [x for x in store.events if x[0] in ("acquire", "unpin")] == [
        (kind, str(i)) for i in range(3) for kind in ("acquire", "unpin")]
    assert sum(kind == "retain" for kind, _ in store.events) == 3
    assert sum(kind == "release" for kind, _ in store.events) == 3


def test_device_tps_uses_device_grid_producer_and_never_host_coordinates(monkeypatch):
    from glass.engine import wbpp_registration_gpu as registration
    store, catalog = FakeStore(), handles()
    workspace = backend(monkeypatch, store)
    generated = []

    def generate(model, anchor, *, reference_shape):
        assert store.active == anchor.source_id
        generated.append((model, anchor.source_id, reference_shape))
        return FakeTensor("grid", (2, 2, 2), np.float64)

    monkeypatch.setattr(registration, "distortion_grid_device", generate, raising=False)
    monkeypatch.setattr(di, "distortion_geometry_gpu", lambda *a, **k: pytest.fail("host coordinates"))
    monkeypatch.setattr(di, "iter_distortion_geometry_gpu", lambda *a, **k: pytest.fail("host coordinate blocks"))
    with LeasedDrizzleSources(store, list(catalog), catalog) as sources:
        di.integrate_drizzle_gpu(sources, np.repeat(np.eye(3)[None], 3, axis=0),
                                distortion_models=[{"id": i} for i in range(3)], geometry_rows=2)
    assert len(generated) == len(workspace.grids) == 3
    assert workspace.rows == [(0, 2), (2, 2), (4, 1)] * 3


def test_device_handoff_failure_releases_store_pin_and_workspace(monkeypatch):
    store, catalog = FakeStore(), handles()
    workspace = backend(monkeypatch, store, fail=True)
    with pytest.raises(RuntimeError, match="geometry failure"):
        with LeasedDrizzleSources(store, list(catalog), catalog) as sources:
            di.integrate_drizzle_gpu(sources, np.repeat(np.eye(3)[None], 3, axis=0))
    assert workspace.closed and store.active is None
    assert sum(kind == "release" for kind, _ in store.events) == 3


def test_published_device_outputs_are_not_converted_or_sliced(monkeypatch):
    store, catalog = FakeStore(), handles()
    workspace = backend(monkeypatch, store)
    with LeasedDrizzleSources(store, list(catalog), catalog) as sources:
        result = di.integrate_drizzle_gpu(sources, np.repeat(np.eye(3)[None], 3, axis=0),
                                        transfer_context=object(), return_device=True)
    assert isinstance(result.pixels, FakeTensor) and result.pixels.shape == (5, 7)
    assert workspace.closed


def test_gpu_source_lease_and_device_outputs_match_host():
    """Run only in root's serialized GPU validation pass."""
    from glass.engine.wbpp_gpu import _backend
    native = _backend()
    context = native.create_job_transfer_context()
    rng = np.random.default_rng(469190)
    images = [rng.uniform(0.01, 0.6, (13, 17)).astype(np.float32) for _ in range(3)]
    matrices = np.repeat(np.eye(3)[None], 3, axis=0)
    matrices[1, :2, 2] = [0.17, -0.39]
    try:
        tensors = [context.upload(image) for image in images]
        baseline = di.integrate_drizzle_gpu(images, matrices, resident=False, config=di.DrizzleConfig(scale=3))
        before = context.info()
        result = di.integrate_drizzle_gpu(tensors, matrices, transfer_context=context, return_device=True,
                                         geometry_rows=5, config=di.DrizzleConfig(scale=3))
        after = context.info()
        assert after["h2d_bytes"] - before["h2d_bytes"] == result.audit["memory"]["uploaded_bytes"]
        assert after["d2h_bytes"] - before["d2h_bytes"] == result.audit["memory"]["validation_scalar_d2h_bytes"]
        assert result.audit["memory"]["borrowed_source_bytes"] == sum(image.nbytes for image in images)
        for tensor, expected in ((result.pixels, baseline.pixels), (result.weights, baseline.weights)):
            np.testing.assert_array_equal(context.download(tensor).view(np.uint32), expected.view(np.uint32))
            assert tensor.info()["published"]
        for source in tensors:
            source.synchronize()
            assert source.info()["active_read_leases"] == 0
    finally:
        context.close()


@pytest.mark.parametrize("fast", [False, True])
def test_gpu_generated_device_geometry_matches_host_coordinates(fast):
    """Root validates exact scale-three queries, origin and spline arithmetic."""
    from glass.engine.wbpp_gpu import _backend
    native = _backend()
    context = native.create_job_transfer_context()
    config = di.DrizzleConfig(scale=3, drop_shrink=0.73, use_lut=fast)
    images = [np.full((13, 17), x, np.float32) for x in (0.1, 0.2, 0.4)]
    matrices = np.repeat(np.eye(3)[None], 3, axis=0)
    # Reference width17 requires four grid columns; extend the same model.
    yy, xx = np.mgrid[:3, :4].astype(np.float64)
    nodes = np.stack((xx * 8 + 0.01 * yy * yy, yy * 8 - 0.03 * xx), axis=-1)
    try:
        geometry = di.distortion_geometry_gpu(None, reference_shape=(13, 17), config=config, grid=nodes)
        expected = di.integrate_drizzle_gpu(images, matrices, resident=False, config=config,
                                           **{key: [value] * 3 for key, value in geometry.items()})
        tensors = [context.upload(image) for image in images]
        grid = context.upload(nodes)
        before = context.info()
        result = di.integrate_drizzle_gpu(tensors, matrices, config=config, transfer_context=context,
                                         distortion_grids=[grid] * 3, return_device=True, geometry_rows=5)
        after = context.info()
        assert after["d2h_bytes"] - before["d2h_bytes"] == result.audit["memory"]["validation_scalar_d2h_bytes"]
        assert result.audit["memory"]["coordinate_block_d2h_bytes"] == 0
        np.testing.assert_array_equal(context.download(result.pixels).view(np.uint32), expected.pixels.view(np.uint32))
        np.testing.assert_array_equal(context.download(result.weights).view(np.uint32), expected.weights.view(np.uint32))
    finally:
        context.close()


def test_gpu_external_geometry_tensor_leases_protect_their_lifetimes():
    from glass.engine.wbpp_gpu import _backend
    native = _backend()
    context = native.create_job_transfer_context()
    config = di.DrizzleConfig(drop_shrink=1)
    image = np.linspace(0.1, 0.5, 35, dtype=np.float32).reshape(5, 7)
    yy, xx = np.mgrid[:6, :8].astype(np.float64)
    geometry = np.stack((xx, yy), axis=-1)
    source = context.upload(image)
    vertices = context.upload(geometry)
    expected = di.integrate_drizzle_gpu([image] * 3, np.repeat(np.eye(3)[None], 3, axis=0),
                                       config=config, source_vertices=[geometry] * 3, resident=False)
    workspace = native.create_drizzle_workspace(1, 5, 7, transfer_context=context)
    try:
        empty = np.empty(0, np.float64)
        normalization = np.zeros((1, 9), np.float64)
        normalization[0, [0, 2, 6]] = 1
        options = {**di.asdict(config), "reference_width": 7, "reference_height": 5}
        before = context.info()
        for _ in range(3):
            workspace.begin_frame(source, np.eye(3), normalization, np.empty(0, np.uint8),
                                  np.empty(0, np.int32), empty, empty, options)
            assert source.info()["active_read_leases"] == 1
            workspace.accumulate_rows_device(vertices, None, None, 0, 5)
            assert vertices.info()["active_read_leases"] == 1
            workspace.end_frame()
        result = workspace.finalize(1, False, True)
        workspace.close()
        after = context.info()
        assert after["d2h_bytes"] - before["d2h_bytes"] == workspace.info()["validation_scalar_d2h_bytes"]
        assert after["h2d_bytes"] - before["h2d_bytes"] == workspace.info()["uploaded_bytes"]
        source.synchronize()
        vertices.synchronize()
        assert source.info()["active_read_leases"] == vertices.info()["active_read_leases"] == 0
        np.testing.assert_array_equal(context.download(result["pixels"]).view(np.uint32), expected.pixels.view(np.uint32))
        np.testing.assert_array_equal(context.download(result["weights"]).view(np.uint32), expected.weights.view(np.uint32))
    finally:
        workspace.close()
        context.close()


def test_gpu_same_device_different_job_sources_and_geometry_are_rejected():
    from glass.engine.wbpp_gpu import _backend
    native = _backend()
    first, second = native.create_job_transfer_context(), native.create_job_transfer_context()
    workspace = native.create_drizzle_workspace(1, 5, 7, transfer_context=first)
    try:
        source = first.upload(np.ones((5, 7), np.float32))
        foreign = second.upload(np.ones((5, 7), np.float32))
        foreign_geometry = second.upload(np.zeros((6, 8, 2), np.float64))
        empty = np.empty(0, np.float64)
        normalization = np.zeros((1, 9), np.float64)
        normalization[0, [0, 2, 6]] = 1
        options = {**di.asdict(di.DrizzleConfig()), "reference_width": 7, "reference_height": 5}
        args = (np.eye(3), normalization, np.empty(0, np.uint8), np.empty(0, np.int32), empty, empty, options)
        with pytest.raises(ValueError, match="another job"):
            workspace.begin_frame(foreign, *args)
        workspace.begin_frame(source, *args)
        with pytest.raises(ValueError, match="another job"):
            workspace.accumulate_rows_device(foreign_geometry, None, None, 0, 5)
    finally:
        workspace.close()
        first.close()
        second.close()
