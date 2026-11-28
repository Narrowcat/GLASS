"""CPU regressions for whole-job II admission; CUDA is always mocked."""
import numpy as np
import pytest

from glass.engine import wbpp_gpu, wbpp_final_integration as final
from glass.engine.wbpp_frame_store import FrameKey, FrameStore
from tests import test_wbpp_final_integration_store as protocol


def _inputs(store):
    images = np.arange(3 * 9 * 7, dtype=np.float32).reshape(3, 9, 7) / np.float32(300)
    handles = [store.add(FrameKey(str(i), "registered", "process_pixels"), image, device=i != 1)
               for i, image in enumerate(images)]
    return images, handles


def _integrate(store, handles, *, masks=False):
    return final.integrate_store_gpu(store, handles, [None] * 3, [1.] * 3,
        output_key=FrameKey("master", 1, "process_pixels"), tile_rows=4,
        normalization="none", return_rejection_masks=masks, wbpp_parameters={"rejection": "none"})


@pytest.mark.parametrize("free_bytes", [0, 2 * 1024**3, 7 * 1024**3])
def test_admitted_workspace_uses_allocator_instead_of_second_free_only_reserve(monkeypatch, free_bytes):
    protocol.backend(monkeypatch)
    wbpp_gpu._backend().final_integration_memory_info = lambda device: {
        "free_bytes": free_bytes, "total_bytes": 32 * 1024**3}
    store = protocol.Store()
    images, handles = _inputs(store)
    result = _integrate(store, handles)
    np.testing.assert_array_equal(store.entries[result.pixel_handle]["array"].view(np.uint32),
                                  np.float32(images.astype(np.float64).mean(axis=0)).view(np.uint32))
    assert result.audit["tile_rows"] == 4
    assert result.audit["gpu_physical_free_bytes_at_admission"] == free_bytes
    assert result.audit["gpu_admission_policy"] == "whole_job_frame_store_once"
    assert result.audit["gpu_safety_reserve_bytes"] == 0
    assert store.pins == store.workspaces == 0


@pytest.mark.parametrize("tier", ["device", "host", "disk"])
def test_mask_tiers_and_source_leases_survive_low_free_snapshot(monkeypatch, tier):
    protocol.backend(monkeypatch)
    wbpp_gpu._backend().final_integration_memory_info = lambda device: {
        "free_bytes": 1024**3, "total_bytes": 96 * 1024**3}
    store = protocol.Store(tier)
    images, handles = _inputs(store)
    result = _integrate(store, handles, masks=True)
    assert result.audit["mask_storage"][tier] == 3
    for index, mask in result.mask_handles.items():
        np.testing.assert_array_equal(store.entries[mask]["array"], np.uint8(images[int(index)] == 0) * 4)
    assert store.peak_pins == 1 and store.pins == store.workspaces == 0


def test_actual_native_oom_propagates_and_unwinds_without_invalidating_inputs(monkeypatch):
    protocol.backend(monkeypatch)
    native = wbpp_gpu._backend()
    native.final_integration_memory_info = lambda device: {"free_bytes": 0, "total_bytes": 96 * 1024**3}
    def fail(*args, **options):
        raise MemoryError("injected actual native allocation OOM")
    native.create_final_integration_workspace = fail
    store = protocol.Store()
    _, handles = _inputs(store)
    with pytest.raises(MemoryError, match="actual native allocation"):
        _integrate(store, handles)
    assert store.pins == store.workspaces == 0 and all(p.aborted for p in store.reservations)
    assert not store.discarded


class _Transfer:
    def allocate(self, shape, dtype):
        value = protocol.Tensor(np.empty(shape, dtype))
        value.device_id, value.synchronize = 0, lambda: None
        return value

    def upload_bytes(self, tensor, offset, chunk):
        tensor.array.view(np.uint8).reshape(-1)[offset:offset + chunk.nbytes] = chunk

    def publish_upload(self, tensor):
        tensor.published = True

    def download_bytes(self, tensor, offset, count):
        return tensor.array.view(np.uint8).reshape(-1)[offset:offset + count].copy()

    def info(self):
        return {"pinned_bytes": 0}


@pytest.mark.parametrize("tier", ["ram", "disk"])
def test_full_tiny_job_cache_evicts_only_storage_and_preserves_version_bits(monkeypatch, tmp_path, tier):
    protocol.backend(monkeypatch)
    native = wbpp_gpu._backend()
    native.final_integration_memory_info = lambda device: {"free_bytes": 0, "total_bytes": 32 * 1024**3}
    context = _Transfer()
    native.final_integration_allocate_plane = lambda context, width, height, dtype: context.allocate((height, width), dtype)
    ram = 2 * 1024**2 if tier == "ram" else 16384
    with FrameStore(gpu_budget_bytes=1024**2, ram_budget_bytes=ram, write_queue_bytes=4096,
                    transient_budget_bytes=16384, chunk_bytes=16384, backend=context, temp_root=tmp_path) as store:
        images = np.arange(3 * 9 * 7, dtype=np.float32).reshape(3, 9, 7) / np.float32(300)
        handles = []
        for index, image in enumerate(images):
            tensor = context.allocate(image.shape, image.dtype)
            tensor.array[:] = image
            tensor.published = True
            handles.append(store.publish_device(FrameKey(str(index), "registered", "process_pixels"), tensor))
        tensor = None
        filler_bytes = store.gpu_budget_bytes - sum(h.spec.nbytes for h in handles) - 1024
        filler = context.allocate((filler_bytes,), np.uint8)
        filler.array[:] = 19
        filler.published = True
        cold = store.publish_device(FrameKey("cold", 1, "unrelated-u8"), filler)
        filler = None
        result = _integrate(store, handles)
        assert not store.status(cold)["discarded"]
        assert store.status(cold)["host_resident"] is (tier == "ram")
        assert store.status(cold)["persisted"] is (tier == "disk")
        assert store.stats()["gpu_peak_bytes"] <= store.gpu_budget_bytes
        with store.acquire_host(result.pixel_handle) as actual:
            np.testing.assert_array_equal(actual.view(np.uint32),
                                          np.float32(images.astype(np.float64).mean(axis=0)).view(np.uint32))
        stripe = np.empty(16, np.uint8)
        store.read_bytes(cold, 13, stripe)
        np.testing.assert_array_equal(stripe, np.full(16, 19, np.uint8))


def test_fragmented_arena_reclaims_then_halves_the_stripe_with_identical_result(monkeypatch):
    protocol.backend(monkeypatch)
    native = wbpp_gpu._backend()
    native.final_integration_memory_info = lambda device: {"free_bytes": 0, "total_bytes": 96 * 1024**3}
    real, rows_seen = native.create_final_integration_workspace, []
    def fragmented(*args, **options):
        rows_seen.append(args[6])
        if len(rows_seen) <= 2:
            raise MemoryError("fixed_gpu_arena_exhausted: requested=1383091200 available=2736082432 largest=686284800")
        return real(*args, **options)
    native.create_final_integration_workspace = fragmented
    store = protocol.Store()
    reclaims = []
    store.reclaim_gpu_contiguous = lambda nbytes, **options: reclaims.append((nbytes, options)) or True
    images, handles = _inputs(store)
    result = _integrate(store, handles)
    np.testing.assert_array_equal(store.entries[result.pixel_handle]["array"].view(np.uint32),
                                  np.float32(images.astype(np.float64).mean(axis=0)).view(np.uint32))
    assert rows_seen == [4, 4, 2]
    assert reclaims == [(1383091200, dict(force_one=True, drain_idle=False)), (1383091200, dict(force_one=True, drain_idle=True))]
    assert result.audit["tile_rows"] == 2
    assert [r["next_tile_rows"] for r in result.audit["workspace_arena_retries"]] == [4, 2]
    assert store.pins == store.workspaces == 0


def test_other_native_memory_errors_are_not_retried(monkeypatch):
    protocol.backend(monkeypatch)
    native = wbpp_gpu._backend()
    native.final_integration_memory_info = lambda device: {"free_bytes": 0, "total_bytes": 96 * 1024**3}
    calls = []
    def fail(*args, **options):
        calls.append(1)
        raise MemoryError("injected actual native allocation OOM")
    native.create_final_integration_workspace = fail
    store = protocol.Store()
    _, handles = _inputs(store)
    with pytest.raises(MemoryError, match="actual native allocation"):
        _integrate(store, handles)
    assert len(calls) == 1
