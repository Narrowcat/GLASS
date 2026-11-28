"""Three-tier input routing and device-cache lifetime; tiny fixtures only."""
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_final_integration as final, wbpp_gpu
from glass.engine.wbpp_host_cache import HostPlaneCache
from glass.engine.wbpp_npy_input import NpyPlane


def _native(monkeypatch):
    contexts, tiles, pointers, statistics = [], [], [], []

    class Workspace:
        def __init__(self, *args, **kwargs):
            self.closed = False
            contexts.append(self)

        def integrate_tile(self, samples, origin_y, **kwargs):
            tiles.append((origin_y, samples.copy()))
            pointers.append(samples.__array_interface__["data"][0])
            shape = samples.shape[1:]
            return {"pixels": samples[0].copy(), "coverage": np.full(shape, len(samples), np.uint32),
                    "rejection_low": np.zeros(shape, np.float32), "rejection_high": np.zeros(shape, np.float32),
                    "counts": {}, "minimum": 0., "maximum": .9}

        def info(self):
            return {"closed": self.closed, "tile_calls": len(tiles)}

        def close(self):
            self.closed = True

    def stats(image):
        statistics.append(image.copy())
        return np.array([.2, .01, .01, .02, .02, image.size])

    backend = SimpleNamespace(cuda_final_integration=True, cuda_expanded_integration=True,
        create_final_integration_workspace=Workspace,
        final_integration_reference_statistics=stats,
        final_integration_metadata=lambda values, *args: {"statistics": values},
        final_integration_weights=lambda values, *args: {"normalized_weights": np.ones(len(values)),
            "selected": np.ones(len(values), np.uint8), "normalized_pedestals": np.zeros(len(values))})
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: backend)
    return SimpleNamespace(contexts=contexts, tiles=tiles, pointers=pointers, statistics=statistics)


def _fake_device(monkeypatch, *, enabled=True, fail_at=None, tile_error=False):
    result = _native(monkeypatch)
    backend = wbpp_gpu._backend()
    caches, cached_calls, factory_calls = [], [], []

    class Cache:
        def __init__(self, frames, width, height, workspace, statistics, **kwargs):
            factory_calls.append((frames, width, height, workspace, statistics, kwargs))
            self.frames, self.shape = frames, (height, width)
            self.images, self.statistics_calls = {}, []
            self.closed = self.sealed = False
            caches.append(self)

        def info(self):
            return {"enabled": enabled and not self.closed, "closed": self.closed, "sealed": self.sealed,
                    "fallback_reason": "" if enabled else "insufficient_device_budget",
                    "uploaded_frames": len(self.images), "device_bytes": len(self.images) * np.prod(self.shape) * 4}

        def enqueue_frame(self, index, image):
            assert not self.closed and not self.sealed
            if index == fail_at:
                raise RuntimeError("injected upload error")
            self.images[index] = image.copy()

        def seal(self):
            assert len(self.images) == self.frames
            self.sealed = True

        def reference_statistics(self, index):
            assert self.sealed and not self.closed
            self.statistics_calls.append(index)
            return np.array([.2, .01, .01, .02, .02, np.prod(self.shape)])

        def close(self):
            self.closed = True
            self.images.clear()

    Workspace = backend.create_final_integration_workspace

    def cached_tile(self, cache, y, rows, **kwargs):
        assert cache.sealed and not cache.closed and not self.closed
        if tile_error:
            raise RuntimeError("injected cached tile error")
        cached_calls.append((y, rows))
        source = np.stack([cache.images[index][y:y + rows] for index in range(cache.frames)])
        shape = source.shape[1:]
        return {"pixels": source[0].copy(), "coverage": np.full(shape, cache.frames, np.uint32),
                "rejection_low": np.zeros(shape, np.float32), "rejection_high": np.zeros(shape, np.float32),
                "counts": {}, "minimum": 0., "maximum": .9}

    Workspace.integrate_cached_tile = cached_tile
    backend.FinalIntegrationWorkspace = Workspace
    backend.create_final_integration_input_cache = Cache
    return SimpleNamespace(**vars(result), caches=caches, cached_calls=cached_calls, factory_calls=factory_calls)


def _paths(tmp_path):
    images = np.arange(3 * 9 * 7, dtype=np.float32).reshape(3, 9, 7) / np.float32(300)
    paths = []
    for index, order in enumerate(("C", "F", "C")):
        path = tmp_path / f"frame{index}.npy"
        np.save(path, np.array(images[index], order=order))
        paths.append(path)
    return paths, images


def test_cpu_gpu_tier_uploads_once_uses_device_statistics_and_no_host_tiles(tmp_path, monkeypatch):
    paths, images = _paths(tmp_path)
    fake = _fake_device(monkeypatch)
    monkeypatch.setattr(final, "HostPlaneCache", lambda *args, **kwargs: pytest.fail("GPU tier must not duplicate RAM caching"))
    monkeypatch.setattr(NpyPlane, "mapped", lambda *args: pytest.fail("GPU warmup uses bounded readinto, not retained mappings"))
    result = final.integrate_gpu(paths, [None] * 3, [1.] * 3, tile_rows=4,
                                normalization="additive_with_scaling", device_cache_bytes=123456)
    assert fake.factory_calls[0][-1]["budget_bytes"] == 123456
    assert fake.cached_calls == [(0, 4), (4, 4), (8, 1)]
    assert fake.caches[0].statistics_calls == [0, 1, 2]
    assert not fake.tiles and not fake.statistics
    assert fake.caches[0].closed and fake.contexts[0].closed
    assert result.audit["input_cache"]["tier"] == "gpu"
    assert result.audit["input_cache"]["host"] is None
    assert result.audit["input_io"]["transfer_buffer_bytes"] == 0
    np.testing.assert_array_equal(result.pixels, images[0])


def test_cpu_gpu_budget_fallback_caches_fixed_ram_subset_and_reads_other_stripes(tmp_path, monkeypatch):
    paths, images = _paths(tmp_path)
    fake = _fake_device(monkeypatch, enabled=False)
    host_caches = []

    def host(planes, *, budget_bytes):
        cache = HostPlaneCache(planes, budget_bytes=budget_bytes, available_bytes=16 * 1024**3)
        host_caches.append(cache)
        return cache

    monkeypatch.setattr(final, "HostPlaneCache", host)
    original = NpyPlane.read_rows
    reads = Counter()

    def read(self, y0, y1, destination):
        reads[self.path.name] += 1
        return original(self, y0, y1, destination)

    monkeypatch.setattr(NpyPlane, "read_rows", read)
    result = final.integrate_gpu(paths, [None] * 3, [1.] * 3, tile_rows=4,
                                normalization="none", host_cache_bytes=images[0].nbytes)
    assert fake.caches[0].closed and not fake.cached_calls
    assert reads == {"frame1.npy": 3, "frame2.npy": 3}
    assert result.audit["input_cache"]["host"]["selected_planes"] == 1
    assert result.audit["input_cache"]["tier"] == "ram_disk"
    assert result.audit["input_cache"]["host"]["peak_resident_bytes"] == images[0].nbytes
    assert host_caches[0].info()["closed"] and not host_caches[0].info()["resident_bytes"]
    np.testing.assert_array_equal(np.concatenate([tile for _, tile in fake.tiles], axis=1), images)


def test_cpu_explicit_zero_budgets_keep_disk_only_path(tmp_path, monkeypatch):
    paths, images = _paths(tmp_path)
    fake = _fake_device(monkeypatch)
    result = final.integrate_gpu(paths, [None] * 3, [1.] * 3, tile_rows=4,
                                device_cache_bytes=0, host_cache_bytes=0)
    assert not fake.factory_calls and not fake.cached_calls
    assert result.audit["input_cache"]["device"]["fallback_reason"] == "disabled_by_budget"
    assert result.audit["input_cache"]["host"]["resident_planes"] == 0
    assert result.audit["input_cache"]["tier"] == "disk"
    np.testing.assert_array_equal(result.pixels, images[0])


@pytest.mark.parametrize("stage", ["upload", "tile"])
def test_cpu_failure_releases_device_cache_and_any_workspace(tmp_path, monkeypatch, stage):
    paths, _ = _paths(tmp_path)
    fake = _fake_device(monkeypatch, fail_at=1 if stage == "upload" else None, tile_error=stage == "tile")
    with pytest.raises(RuntimeError, match="injected"):
        final.integrate_gpu(paths, [None] * 3, [1.] * 3, normalization="none", tile_rows=4)
    assert len(fake.caches) == 1 and fake.caches[0].closed
    assert all(context.closed for context in fake.contexts)


def test_cpu_cache_never_survives_an_independent_integration_call(tmp_path, monkeypatch):
    paths, _ = _paths(tmp_path)
    fake = _fake_device(monkeypatch)
    for _ in range(2):
        final.integrate_gpu(paths, [None] * 3, [1.] * 3, normalization="none")
    assert len(fake.caches) == 2 and all(cache.closed for cache in fake.caches)


def test_cpu_prefetch_never_reads_beyond_the_next_frame(monkeypatch):
    images = [np.full((3, 4), index, np.float32) for index in range(7)]
    reads, enqueued = [], []
    original = np.ascontiguousarray

    def load(image):
        reads.append(int(image[0, 0]))
        return original(image)

    class Cache:
        def enqueue_frame(self, index, image):
            assert len(reads) <= index + 2
            enqueued.append(int(image[0, 0]))

        def seal(self):
            assert enqueued == list(range(7))

    monkeypatch.setattr(np, "ascontiguousarray", load)
    final._warm_device_inputs(Cache(), images)
    assert reads == enqueued == list(range(7))


@pytest.mark.parametrize("name,value", [("device_cache_bytes", -1), ("device_cache_bytes", True),
                                       ("host_cache_bytes", 1.5), ("host_cache_bytes", False)])
def test_cpu_cache_budgets_are_validated_before_cuda(monkeypatch, name, value):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("invalid cache budget must not initialize CUDA"))
    with pytest.raises(final.FinalIntegrationError, match=name):
        final.integrate_gpu(np.full((3, 3, 4), .2, np.float32), [None] * 3, [1.] * 3, **{name: value})


@pytest.fixture
def native():
    backend = wbpp_gpu._backend()
    if not getattr(backend, "cuda_final_integration_input_cache", False):
        pytest.skip("device input cache has not been built")
    return backend


def test_gpu_zero_budget_allocates_neither_device_nor_pinned_memory(native):
    cache = native.create_final_integration_input_cache(3, 7, 9, 0, 0, budget_bytes=0)
    try:
        info = cache.info()
        assert info["device_id"] == native.device_info()["device"]
        assert not info["enabled"] and not info["device_bytes"] and not info["pinned_bytes"]
        assert info["fallback_reason"] == "disabled_by_budget"
        assert info["safety_reserve_bytes"] >= 8 * 1024**3
    finally:
        cache.close()


@pytest.mark.parametrize("normalization,reference,large_scale", [
    ("local", False, False), ("local", True, False), ("additive_with_scaling", False, True),
])
def test_gpu_cached_and_streamed_inputs_are_bitwise_equal(native, tmp_path, normalization, reference, large_scale):
    from glass.engine.wbpp_local_normalization import WBPPNormalizationData
    rng = np.random.default_rng(84294)
    samples = rng.uniform(.12, .28, (20, 19, 31)).astype(np.float32)
    samples[:3, :2] = 0
    samples[-1, 7:9, 10:14] = .9
    paths = []
    for index, image in enumerate(samples):
        path = tmp_path / f"frame{index}.npy"
        np.save(path, np.array(image, order="F" if index % 2 else "C"))
        paths.append(path)
    models = [WBPPNormalizationData(reference_width=31, reference_height=19, scale=16, data_version=2,
        valid=True, scaling=np.full((1, 2, 3), 1 + .01 * i, np.float32),
        zero_offset=np.full((1, 2, 3), .001 * i, np.float32), bias=np.zeros(1)) for i in range(20)]
    kwargs = dict(tile_rows=6, normalization=normalization, reference_mode=reference,
                  return_rejection_masks=True, wbpp_parameters={"largeScaleClipHigh": large_scale})
    if normalization == "additive_with_scaling":
        kwargs.update(subtract_pedestals=True, pedestals_dn16=np.arange(20, dtype=np.float64))
    streamed = final.integrate_gpu(paths, models, np.linspace(.3, 1, 20),
                                  device_cache_bytes=0, host_cache_bytes=0, **kwargs)
    cached = final.integrate_gpu(paths, models, np.linspace(.3, 1, 20), **kwargs)
    assert cached.audit["input_cache"]["tier"] == "gpu"
    for field in ("pixels", "coverage", "rejection_low", "rejection_high", "rejection_masks", "normalization_statistics"):
        np.testing.assert_array_equal(getattr(cached, field), getattr(streamed, field), err_msg=field)
    for key in ("counts", "output_range", "normalized_weights", "reference_statistics"):
        assert cached.audit[key] == streamed.audit[key]


def test_gpu_copy_owns_host_staging_and_device_statistics_are_exact(native):
    rng = np.random.default_rng(114)
    originals = rng.uniform(.1, .3, (3, 9, 7)).astype(np.float32)
    cache = native.create_final_integration_input_cache(3, 7, 9, 0, 0, pinned_slot_bytes=16)
    assert cache.info()["enabled"]
    assert cache.info()["device_id"] == native.device_info()["device"]
    try:
        for index in range(3):
            temporary = originals[index].copy()
            cache.enqueue_frame(index, temporary)
            temporary[:] = .99  # Must not alter an in-flight upload.
        cache.seal()
        for index in range(3):
            np.testing.assert_array_equal(cache.reference_statistics(index),
                                          native.final_integration_reference_statistics(originals[index]))
    finally:
        cache.close()
    assert cache.info()["closed"] and not cache.info()["device_bytes"] and not cache.info()["pinned_bytes"]


def test_gpu_incomplete_cache_failure_releases_all_allocations(native):
    cache = native.create_final_integration_input_cache(3, 7, 9, 0, 0)
    assert cache.info()["enabled"]
    cache.enqueue_frame(0, np.full((9, 7), .2, np.float32))
    with pytest.raises(RuntimeError, match="incomplete"):
        cache.seal()
    assert cache.info()["closed"] and not cache.info()["device_bytes"] and not cache.info()["pinned_bytes"]
    cache.close()


@contextmanager
def _foreign_primary_context(native, owner):
    """Use the CUDA driver to change this thread's current device for testing."""
    import ctypes
    import os

    try:
        driver = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    except OSError:
        pytest.skip("CUDA driver API unavailable for device-switch regression")
    driver.cuInit.argtypes = [ctypes.c_uint]
    driver.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    driver.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    driver.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
    driver.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    release = getattr(driver, "cuDevicePrimaryCtxRelease_v2", None) or driver.cuDevicePrimaryCtxRelease
    release.argtypes = [ctypes.c_int]
    assert driver.cuInit(0) == 0
    count = ctypes.c_int()
    assert driver.cuDeviceGetCount(ctypes.byref(count)) == 0
    if count.value < 2:
        pytest.skip("requires two CUDA devices")
    other = (owner + 1) % count.value
    previous, foreign = ctypes.c_void_p(), ctypes.c_void_p()
    device = ctypes.c_int()
    assert driver.cuCtxGetCurrent(ctypes.byref(previous)) == 0
    assert driver.cuDeviceGet(ctypes.byref(device), other) == 0
    assert driver.cuDevicePrimaryCtxRetain(ctypes.byref(foreign), device) == 0
    try:
        assert driver.cuCtxSetCurrent(foreign) == 0
        if native.device_info()["device"] != other:
            pytest.skip("runtime does not expose driver-selected primary contexts")
        yield other
    finally:
        assert driver.cuCtxSetCurrent(previous) == 0
        assert release(device) == 0


def test_gpu_owner_guards_restore_foreign_device_and_reject_mismatched_workspace(native):
    import gc

    owner = native.device_info()["device"]
    images = np.random.default_rng(153).uniform(.1, .3, (3, 9, 7)).astype(np.float32)
    thresholds, iterations = final._thresholds(3, .3, .05, "none")
    options = {"rejection": 0, "output_normalization": 2, "rejection_normalization": 2}
    args = ([None] * 3, np.array([1., 2., 3.]), thresholds, iterations, 7, 9, 4, options)
    cache = native.create_final_integration_input_cache(3, 7, 9, 0, 0)
    workspace = native.create_final_integration_workspace(*args)
    destructor_cache = native.create_final_integration_input_cache(3, 7, 9, 0, 0)
    destructor_workspace = native.create_final_integration_workspace(*args)
    expected_stats = native.final_integration_reference_statistics(images[0])
    tile = np.ascontiguousarray(images[:, 2:5])
    expected = native.final_integration_expanded_tile(tile, *args[:4], 9, 2, options)
    assert workspace.info()["device_id"] == cache.info()["device_id"] == owner
    try:
        with _foreign_primary_context(native, owner) as other:
            for index in range(3):
                cache.enqueue_frame(index, images[index])
                assert native.device_info()["device"] == other
            cache.seal()
            assert native.device_info()["device"] == other
            np.testing.assert_array_equal(cache.reference_statistics(0), expected_stats)
            assert native.device_info()["device"] == other
            for actual in (workspace.integrate_cached_tile(cache, 2, 3), workspace.integrate_tile(tile, 2)):
                for field in ("pixels", "coverage", "rejection_low", "rejection_high"):
                    np.testing.assert_array_equal(actual[field], expected[field])
                assert native.device_info()["device"] == other
            foreign_workspace = native.create_final_integration_workspace(*args)
            try:
                assert foreign_workspace.info()["device_id"] == other
                with pytest.raises(ValueError, match="different CUDA devices"):
                    foreign_workspace.integrate_cached_tile(cache, 2, 3)
                assert foreign_workspace.info()["closed"]
                assert native.device_info()["device"] == other
            finally:
                foreign_workspace.close()
            cache.close()
            workspace.close()
            assert native.device_info()["device"] == other
            del destructor_cache, destructor_workspace
            gc.collect()
            assert native.device_info()["device"] == other
    finally:
        cache.close()
        workspace.close()
