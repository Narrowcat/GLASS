"""CPU and real-GPU regression tests for c7: final-integration plane arena reclaim & mask fallback."""
from __future__ import annotations

import gc
import weakref
import numpy as np
import pytest

from glass.engine import wbpp_final_integration as final, wbpp_gpu
from glass.engine.wbpp_frame_store import FrameKey, FrameSpec, FrameStore
from tests import test_wbpp_final_integration_store as protocol


class _ArenaFakeTransfer:
    """Fake transfer context exposing gpu_arena accounting for FrameStore reclaim tests."""

    def __init__(self, budget_bytes: int = 8 * 1024**2):
        self.budget_bytes = budget_bytes
        self.largest_free_bytes = budget_bytes
        self.live_tensors: set[int] = set()
        self.live_bytes = 0

    def _free_tid(self, tid: int, nbytes: int) -> None:
        if tid in self.live_tensors:
            self.live_tensors.remove(tid)
            self.live_bytes -= nbytes

    def allocate(self, shape, dtype):
        tensor = protocol.Tensor(np.empty(shape, dtype))
        tid = id(tensor)
        nbytes = int(tensor.nbytes)
        self.live_tensors.add(tid)
        self.live_bytes += nbytes
        tensor.device_id = 0
        tensor.synchronize = lambda: self._free_tid(tid, nbytes)
        weakref.finalize(tensor, self._free_tid, tid, nbytes)
        return tensor

    def upload_bytes(self, tensor, offset, chunk):
        tensor.array.view(np.uint8).reshape(-1)[offset:offset + chunk.nbytes] = chunk

    def publish_upload(self, tensor):
        tensor.published = True

    def download_bytes(self, tensor, offset, count):
        return tensor.array.view(np.uint8).reshape(-1)[offset:offset + count].copy()

    def info(self):
        return {
            "pinned_bytes": 0,
            "gpu_arena": {
                "budget_bytes": self.budget_bytes,
                "active_bytes": self.live_bytes,
                "available_bytes": max(0, self.budget_bytes - self.live_bytes),
                "largest_free_bytes": self.largest_free_bytes,
                "poisoned": False,
            },
        }


def _publish_inputs(store: FrameStore, context: _ArenaFakeTransfer, images: np.ndarray, *, device: bool = True):
    handles = []
    for idx, image in enumerate(images):
        key = FrameKey(str(idx), "registered", "process_pixels")
        if device:
            tensor = context.allocate(image.shape, image.dtype)
            tensor.array[:] = image
            tensor.published = True
            handles.append(store.publish_device(key, tensor))
        else:
            handles.append(store.publish_host(key, image))
    return handles


def _read_outputs(store: FrameStore, result: final.StoreIntegrationResult) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    outs = {}
    for name, handle in result.outputs.items():
        with store.acquire_host(handle) as arr:
            outs[name] = arr.copy()
    masks = {}
    for sid, handle in result.mask_handles.items():
        with store.acquire_host(handle) as arr:
            masks[sid] = arr.copy()
    return outs, masks


def test_mask_plane_exhausted_once_reclaims_and_succeeds_on_device(monkeypatch, tmp_path):
    protocol.backend(monkeypatch)
    native = wbpp_gpu._backend()
    images = np.arange(3 * 9 * 7, dtype=np.float32).reshape(3, 9, 7) / np.float32(300)
    images[1, 0, 0] = 0.0
    settings = {"rejection": "gesd", "generateRejectionMaps": True, "largeScaleClipLow": False, "largeScaleClipHigh": False}

    # Reference run without fragmentation
    ref_ctx = _ArenaFakeTransfer()
    native.final_integration_allocate_plane = lambda ctx, w, h, dt: ctx.allocate((h, w), dt)
    with FrameStore(
        gpu_budget_bytes=8 * 1024**2, ram_budget_bytes=2 * 1024**2, write_queue_bytes=65536,
        transient_budget_bytes=65536, chunk_bytes=16384, backend=ref_ctx, temp_root=tmp_path / "ref",
    ) as ref_store:
        ref_handles = _publish_inputs(ref_store, ref_ctx, images)
        ref_res = final.integrate_store_gpu(
            ref_store, ref_handles, [None] * 3, [1.0] * 3,
            output_key=FrameKey("master", 1, "process_pixels"), tile_rows=4,
            normalization="none", return_rejection_masks=True, wbpp_parameters=settings,
        )
        ref_outs, ref_masks = _read_outputs(ref_store, ref_res)

    # Fragmented run: 2nd uint8 mask fails once, reclaim evicts idle cold frame, then succeeds on device
    ctx = _ArenaFakeTransfer()
    ctx.largest_free_bytes = 32
    u8_calls = 0

    def flaky_allocate(c, w, h, dt):
        nonlocal u8_calls
        if dt == "uint8":
            u8_calls += 1
            if u8_calls == 2:
                raise MemoryError("fixed_gpu_arena_exhausted: requested=63 available=512 largest=32")
        return c.allocate((h, w), dt)

    native.final_integration_allocate_plane = flaky_allocate
    with FrameStore(
        gpu_budget_bytes=8 * 1024**2, ram_budget_bytes=2 * 1024**2, write_queue_bytes=65536,
        transient_budget_bytes=65536, chunk_bytes=16384, backend=ctx, temp_root=tmp_path / "frag1",
    ) as store:
        handles = _publish_inputs(store, ctx, images)
        cold = ctx.allocate((256,), np.uint8)
        cold.array[:] = 7
        cold.published = True
        cold_handle = store.publish_device(FrameKey("cold", 1, "cache"), cold)
        cold = None

        orig_reclaim = store.reclaim_gpu_contiguous
        reclaim_calls = []

        def tracked_reclaim(nbytes, **kw):
            reclaim_calls.append((nbytes, kw))
            ctx.largest_free_bytes = 4096
            return orig_reclaim(nbytes, **kw)

        monkeypatch.setattr(store, "reclaim_gpu_contiguous", tracked_reclaim)

        res = final.integrate_store_gpu(
            store, handles, [None] * 3, [1.0] * 3,
            output_key=FrameKey("master", 1, "process_pixels"), tile_rows=4,
            normalization="none", return_rejection_masks=True, wbpp_parameters=settings,
        )
        assert res.audit["mask_storage"] == {"device": 3, "host": 0, "disk": 0}
        assert "mask_arena_fallbacks" not in res.audit
        assert reclaim_calls == [(63, {"protected": (), "force_one": True, "drain_idle": False})]
        assert not store.status(cold_handle)["device_resident"]
        outs, masks = _read_outputs(store, res)

    for name in ref_outs:
        np.testing.assert_array_equal(outs[name].view(np.uint8), ref_outs[name].view(np.uint8))
    for sid in ref_masks:
        np.testing.assert_array_equal(masks[sid], ref_masks[sid])


@pytest.mark.parametrize("large_scale", [False, True])
def test_mask_plane_exhausted_three_times_aborts_refunds_gpu_used_and_falls_back_to_host(monkeypatch, tmp_path, large_scale):
    protocol.backend(monkeypatch)
    native = wbpp_gpu._backend()
    images = np.arange(3 * 9 * 7, dtype=np.float32).reshape(3, 9, 7) / np.float32(300)
    images[1, 0, 0] = 0.0
    settings = {
        "rejection": "gesd",
        "generateRejectionMaps": True,
        "largeScaleClipLow": False,
        "largeScaleClipHigh": large_scale,
    }

    # All-device reference
    ref_ctx = _ArenaFakeTransfer()
    orig_mock_expand = native.final_expand_rejection_tensor

    def expand_for_ctx(target_ctx):
        def _expand(source, **kw):
            raw = orig_mock_expand(source, **kw)
            out = target_ctx.allocate(raw.array.shape, raw.array.dtype)
            out.array[:] = raw.array
            out.published = True
            return out
        return _expand

    native.final_integration_allocate_plane = lambda c, w, h, dt: c.allocate((h, w), dt)
    native.final_expand_rejection_tensor = expand_for_ctx(ref_ctx)
    with FrameStore(
        gpu_budget_bytes=8 * 1024**2, ram_budget_bytes=2 * 1024**2, write_queue_bytes=65536,
        transient_budget_bytes=65536, chunk_bytes=16384, backend=ref_ctx, temp_root=tmp_path / "ref",
    ) as ref_store:
        ref_handles = _publish_inputs(ref_store, ref_ctx, images, device=False)
        ref_res = final.integrate_store_gpu(
            ref_store, ref_handles, [None] * 3, [1.0] * 3,
            output_key=FrameKey("master", 1, "process_pixels"), tile_rows=4,
            normalization="none", return_rejection_masks=True, wbpp_parameters=settings,
        )
        ref_outs, ref_masks = _read_outputs(ref_store, ref_res)

    # Mask "1" fails all 3 device attempts -> aborts device producer, refunds _gpu_used, falls back to host
    ctx = _ArenaFakeTransfer()
    native.final_expand_rejection_tensor = expand_for_ctx(ctx)
    mask_u8_attempts = 0
    target_mask_seen = 0

    def fail_second_mask_three_times(c, w, h, dt):
        nonlocal mask_u8_attempts, target_mask_seen
        if dt == "uint8":
            if target_mask_seen == 0:
                target_mask_seen = 1
                return c.allocate((h, w), dt)
            if target_mask_seen == 1:
                mask_u8_attempts += 1
                largest = 40 if mask_u8_attempts == 1 else 48
                if mask_u8_attempts <= 3:
                    if mask_u8_attempts == 3:
                        target_mask_seen = 2
                    raise MemoryError(f"fixed_gpu_arena_exhausted: requested=63 available=512 largest={largest}")
        return c.allocate((h, w), dt)

    native.final_integration_allocate_plane = fail_second_mask_three_times
    with FrameStore(
        gpu_budget_bytes=8 * 1024**2, ram_budget_bytes=2 * 1024**2, write_queue_bytes=65536,
        transient_budget_bytes=65536, chunk_bytes=16384, backend=ctx, temp_root=tmp_path / "host_fb",
    ) as store:
        handles = _publish_inputs(store, ctx, images, device=False)
        orig_reserve = store.reserve_producer
        gpu_used_snapshots = {}
        producer_bytes_snapshots = {}
        device_producers_for_mask1 = []
        expected_mask_suffix = ":ii:raw-mask" if large_scale else ":ii:mask"

        def spy_reserve(key, spec, *, device=True):
            is_mask1 = key.source_id == "1" and str(key.version).endswith(expected_mask_suffix)
            if is_mask1 and device:
                for fut in list(store._retire_futures):
                    fut.result(timeout=5)
                gpu_used_snapshots["before_device_reserve"] = store._gpu_used
                producer_bytes_snapshots["before_device_reserve"] = store.budget_info()["gpu_producer_bytes"]
                prod = orig_reserve(key, spec, device=True)
                orig_abort = prod.abort
                abort_count = 0

                def counted_abort():
                    nonlocal abort_count
                    abort_count += 1
                    orig_abort()

                prod.abort = counted_abort
                prod._get_abort_count = lambda: abort_count
                device_producers_for_mask1.append(prod)
                return prod
            if is_mask1 and not device:
                for fut in list(store._retire_futures):
                    fut.result(timeout=5)
                gpu_used_snapshots["at_host_fallback_reserve"] = store._gpu_used
                producer_bytes_snapshots["at_host_fallback_reserve"] = store.budget_info()["gpu_producer_bytes"]
            return orig_reserve(key, spec, device=device)

        monkeypatch.setattr(store, "reserve_producer", spy_reserve)
        reclaim_modes = []
        monkeypatch.setattr(
            store,
            "reclaim_gpu_contiguous",
            lambda nbytes, **kw: reclaim_modes.append((nbytes, kw.get("force_one"), kw.get("drain_idle"))) or False,
        )

        res = final.integrate_store_gpu(
            store, handles, [None] * 3, [1.0] * 3,
            output_key=FrameKey("master", 1, "process_pixels"), tile_rows=4,
            normalization="none", return_rejection_masks=True, wbpp_parameters=settings,
        )

        assert mask_u8_attempts == 3
        assert reclaim_modes == [(63, True, False), (63, True, True)]
        assert gpu_used_snapshots["at_host_fallback_reserve"] == gpu_used_snapshots["before_device_reserve"]
        assert producer_bytes_snapshots["at_host_fallback_reserve"] == producer_bytes_snapshots["before_device_reserve"]
        assert len(device_producers_for_mask1) == 1
        # Must be aborted exactly once on fallback and never closed again by lifetime ExitStack
        assert device_producers_for_mask1[0]._get_abort_count() == 1
        assert res.audit["mask_storage"] == {"device": 2, "host": 1, "disk": 0}
        assert res.audit["mask_arena_fallbacks"] == [
            {"source_id": "1", "requested": 63, "largest_before": 40, "attempts": 3, "final_kind": "host"}
        ]
        outs, masks = _read_outputs(store, res)

    for name in ref_outs:
        np.testing.assert_array_equal(outs[name].view(np.uint8), ref_outs[name].view(np.uint8))
    for sid in ref_masks:
        np.testing.assert_array_equal(masks[sid], ref_masks[sid])


def test_mask_plane_exhausted_three_times_and_host_capacity_error_falls_back_to_disk(monkeypatch, tmp_path):
    protocol.backend(monkeypatch)
    native = wbpp_gpu._backend()
    images = np.arange(3 * 9 * 7, dtype=np.float32).reshape(3, 9, 7) / np.float32(300)
    images[2, 1, 2] = 0.0
    settings = {"rejection": "gesd", "generateRejectionMaps": False, "largeScaleClipLow": False, "largeScaleClipHigh": False}

    ref_ctx = _ArenaFakeTransfer()
    native.final_integration_allocate_plane = lambda c, w, h, dt: c.allocate((h, w), dt)
    with FrameStore(
        gpu_budget_bytes=8 * 1024**2, ram_budget_bytes=2 * 1024**2, write_queue_bytes=65536,
        transient_budget_bytes=65536, chunk_bytes=16384, backend=ref_ctx, temp_root=tmp_path / "ref",
    ) as ref_store:
        ref_handles = _publish_inputs(ref_store, ref_ctx, images)
        ref_res = final.integrate_store_gpu(
            ref_store, ref_handles, [None] * 3, [1.0] * 3,
            output_key=FrameKey("master", 1, "process_pixels"), tile_rows=4,
            normalization="none", return_rejection_masks=True, wbpp_parameters=settings,
        )
        ref_outs, ref_masks = _read_outputs(ref_store, ref_res)

    ctx = _ArenaFakeTransfer()
    u8_seen = 0

    def fail_first_mask_three_times(c, w, h, dt):
        nonlocal u8_seen
        if dt == "uint8" and u8_seen < 3:
            u8_seen += 1
            raise MemoryError("fixed_gpu_arena_exhausted: requested=63 available=512 largest=36")
        return c.allocate((h, w), dt)

    native.final_integration_allocate_plane = fail_first_mask_three_times
    # ram_budget_bytes=16 forces host reserve_producer(63 B, device=False) to raise CapacityError -> disk producer!
    with FrameStore(
        gpu_budget_bytes=8 * 1024**2, ram_budget_bytes=16, write_queue_bytes=65536,
        transient_budget_bytes=65536, chunk_bytes=16384, backend=ctx, temp_root=tmp_path / "disk_fb",
    ) as store:
        handles = _publish_inputs(store, ctx, images, device=True)
        monkeypatch.setattr(store, "reclaim_gpu_contiguous", lambda *a, **kw: False)
        res = final.integrate_store_gpu(
            store, handles, [None] * 3, [1.0] * 3,
            output_key=FrameKey("master", 1, "process_pixels"), tile_rows=4,
            normalization="none", return_rejection_masks=True, wbpp_parameters=settings,
        )
        assert res.audit["mask_storage"] == {"device": 2, "host": 0, "disk": 1}
        assert res.audit["mask_arena_fallbacks"] == [
            {"source_id": "0", "requested": 63, "largest_before": 36, "attempts": 3, "final_kind": "disk"}
        ]
        # Raise RAM budget only to read back outputs via acquire_host for verification
        store.ram_budget_bytes = 2 * 1024**2
        outs, masks = _read_outputs(store, res)

    for name in ref_outs:
        np.testing.assert_array_equal(outs[name].view(np.uint8), ref_outs[name].view(np.uint8))
    for sid in ref_masks:
        np.testing.assert_array_equal(masks[sid], ref_masks[sid])


def test_output_plane_and_expand_rejection_reclaim_retry_and_succeed(monkeypatch, tmp_path):
    protocol.backend(monkeypatch)
    native = wbpp_gpu._backend()
    images = np.full((3, 9, 7), 0.25, np.float32)
    images[0, 2, 3] = 0.0
    settings = {"rejection": "gesd", "generateRejectionMaps": True, "largeScaleClipHigh": True}

    ref_ctx = _ArenaFakeTransfer()
    orig_mock_expand = native.final_expand_rejection_tensor

    def expand_on(target_ctx, source, **kw):
        raw = orig_mock_expand(source, **kw)
        out = target_ctx.allocate(raw.array.shape, raw.array.dtype)
        out.array[:] = raw.array
        out.published = True
        return out

    native.final_integration_allocate_plane = lambda c, w, h, dt: c.allocate((h, w), dt)
    native.final_expand_rejection_tensor = lambda source, **kw: expand_on(ref_ctx, source, **kw)
    with FrameStore(
        gpu_budget_bytes=8 * 1024**2, ram_budget_bytes=2 * 1024**2, write_queue_bytes=65536,
        transient_budget_bytes=65536, chunk_bytes=16384, backend=ref_ctx, temp_root=tmp_path / "ref",
    ) as ref_store:
        ref_handles = _publish_inputs(ref_store, ref_ctx, images, device=False)
        ref_res = final.integrate_store_gpu(
            ref_store, ref_handles, [None] * 3, [1.0] * 3,
            output_key=FrameKey("master", 1, "process_pixels"), tile_rows=4,
            normalization="none", return_rejection_masks=True, wbpp_parameters=settings,
        )
        ref_outs, ref_masks = _read_outputs(ref_store, ref_res)

    ctx = _ArenaFakeTransfer()
    u32_attempts = 0
    expand_attempts = 0

    def flaky_alloc(c, w, h, dt):
        nonlocal u32_attempts
        if dt == "uint32" and u32_attempts < 2:
            u32_attempts += 1
            raise MemoryError("fixed_gpu_arena_exhausted: requested=252 available=1024 largest=128")
        return c.allocate((h, w), dt)

    def flaky_expand(source, **kw):
        nonlocal expand_attempts
        if expand_attempts < 2:
            expand_attempts += 1
            raise MemoryError("fixed_gpu_arena_exhausted: requested=189 available=1024 largest=64")
        return expand_on(ctx, source, **kw)

    native.final_integration_allocate_plane = flaky_alloc
    native.final_expand_rejection_tensor = flaky_expand

    with FrameStore(
        gpu_budget_bytes=8 * 1024**2, ram_budget_bytes=2 * 1024**2, write_queue_bytes=65536,
        transient_budget_bytes=65536, chunk_bytes=16384, backend=ctx, temp_root=tmp_path / "retry_ok",
    ) as store:
        handles = _publish_inputs(store, ctx, images, device=False)
        reclaims = []
        monkeypatch.setattr(
            store,
            "reclaim_gpu_contiguous",
            lambda nbytes, **kw: reclaims.append((nbytes, kw.get("protected"), kw.get("force_one"), kw.get("drain_idle"))) or True,
        )
        res = final.integrate_store_gpu(
            store, handles, [None] * 3, [1.0] * 3,
            output_key=FrameKey("master", 1, "process_pixels"), tile_rows=4,
            normalization="none", return_rejection_masks=True, wbpp_parameters=settings,
        )
        assert u32_attempts == 2 and expand_attempts == 2
        assert reclaims[:2] == [(252, (), True, False), (252, (), True, True)]
        assert len(reclaims[2]) == 4 and reclaims[2][0] == 189 and len(reclaims[2][1]) == 1
        assert isinstance(reclaims[2][1][0], type(handles[0]))
        assert reclaims[2][2:] == (True, False)
        assert reclaims[3][0] == 189 and reclaims[3][2:] == (True, True)
        outs, masks = _read_outputs(store, res)

    for name in ref_outs:
        np.testing.assert_array_equal(outs[name].view(np.uint8), ref_outs[name].view(np.uint8))
    for sid in ref_masks:
        np.testing.assert_array_equal(masks[sid], ref_masks[sid])


@pytest.mark.parametrize("site", ["output_pixels", "output_coverage", "expand_rejection"])
def test_output_plane_and_expand_rejection_persistent_exhaustion_raises_without_leak(monkeypatch, tmp_path, site):
    protocol.backend(monkeypatch)
    native = wbpp_gpu._backend()
    images = np.full((3, 9, 7), 0.25, np.float32)
    settings = {"rejection": "gesd", "generateRejectionMaps": True, "largeScaleClipHigh": True}
    ctx = _ArenaFakeTransfer()

    calls = 0

    def alloc_plane(c, w, h, dt):
        nonlocal calls
        if (site == "output_pixels" and dt == "float32") or (site == "output_coverage" and dt == "uint32"):
            calls += 1
            raise MemoryError("fixed_gpu_arena_exhausted: requested=252 available=1024 largest=64")
        return c.allocate((h, w), dt)

    def expand_tensor(source, **kw):
        nonlocal calls
        if site == "expand_rejection":
            calls += 1
            raise MemoryError("fixed_gpu_arena_exhausted: requested=189 available=1024 largest=64")
        out = ctx.allocate(source.array.shape, source.array.dtype)
        out.array[:] = source.array
        out.published = True
        return out

    native.final_integration_allocate_plane = alloc_plane
    native.final_expand_rejection_tensor = expand_tensor

    with FrameStore(
        gpu_budget_bytes=8 * 1024**2, ram_budget_bytes=2 * 1024**2, write_queue_bytes=65536,
        transient_budget_bytes=65536, chunk_bytes=16384, backend=ctx, temp_root=tmp_path / f"fail_{site}",
    ) as store:
        handles = _publish_inputs(store, ctx, images, device=False)
        monkeypatch.setattr(store, "reclaim_gpu_contiguous", lambda *a, **kw: False)
        with pytest.raises(MemoryError, match="fixed_gpu_arena_exhausted") as excinfo:
            final.integrate_store_gpu(
                store, handles, [None] * 3, [1.0] * 3,
                output_key=FrameKey("master", 1, "process_pixels"), tile_rows=4,
                normalization="none", return_rejection_masks=True, wbpp_parameters=settings,
            )
        excinfo.value.__traceback__ = None
        del excinfo
        assert calls == 3
        gc.collect()
        store.settle_workspace_retirements()
        for fut in list(store._retire_futures):
            fut.result(timeout=5)
        budget = store.budget_info()
        assert budget["gpu_producer_bytes"] == 0
        assert budget["gpu_workspace_bytes"] == 0
        assert len(store._producers) == 0
        for h in handles:
            store.discard(h)
        for fut in list(store._retire_futures):
            fut.result(timeout=5)
        gc.collect()
        assert store._gpu_used == 0
        assert ctx.live_bytes == 0


def test_gpu_real_fixed_arena_fragmentation_mask_fallback_bit_identical(monkeypatch, tmp_path):
    try:
        native = wbpp_gpu._backend()
    except wbpp_gpu.CUDAUnavailableError:
        pytest.skip("CUDA native backend unavailable")
    if not hasattr(native, "final_integration_allocate_plane"):
        pytest.skip("global ordinary ImageIntegration API is not built")

    rng = np.random.default_rng(20261104)
    shape = (256, 512)  # uint8 mask plane = 131,072 B (128 KiB); float32 plane = 524,288 B
    images = rng.uniform(0.15, 0.75, (6, *shape)).astype(np.float32)
    images[0, 5:9, 7:11] = 0.0
    images[-1, 20:25, 30:35] = 0.99
    weights = [1.0, 0.9, 1.1, 0.95, 1.05, 1.0]
    settings = {
        "rejection": "gesd",
        "generateRejectionMaps": True,
        "largeScaleClipLow": False,
        "largeScaleClipHigh": False,
        "evaluateSNR": True,
    }

    # 1. Unfragmented real-GPU reference run (64 MiB matches FrameStore GPU_ARENA_GRANULARITY; FrameStore owns backend lifecycle)
    with FrameStore(
        gpu_budget_bytes=64 * 1024**2, ram_budget_bytes=16 * 1024**2, write_queue_bytes=1024**2,
        transient_budget_bytes=512 * 1024, chunk_bytes=65536, reserve_gpu_arena=True, temp_root=tmp_path / "gpu_ref",
    ) as ref_store:
        ref_handles = [
            ref_store.publish_host(FrameKey(str(i), "registered", "process_pixels"), images[i])
            for i in range(len(images))
        ]
        ref_res = final.integrate_store_gpu(
            ref_store, ref_handles, [None] * len(images), weights,
            output_key=FrameKey("master", 1, "process_pixels"), tile_rows=32,
            normalization="additive_with_scaling", return_rejection_masks=True, wbpp_parameters=settings,
        )
        assert ref_res.audit["mask_storage"] == {"device": 6, "host": 0, "disk": 0}
        ref_outs, ref_masks = _read_outputs(ref_store, ref_res)

    # 2. Fragmented real fixed-arena run: test-only hook partitions every >=64 KiB free block into 64 KiB chunks
    # and retains odd chunks during mask_bank allocation so largest_free_bytes (< 131,072 B) < mask_plane <= available_bytes.
    pinned_spacers = []
    real_allocate_plane = native.final_integration_allocate_plane

    with FrameStore(
        gpu_budget_bytes=64 * 1024**2, ram_budget_bytes=16 * 1024**2, write_queue_bytes=1024**2,
        transient_budget_bytes=512 * 1024, chunk_bytes=65536, reserve_gpu_arena=True, temp_root=tmp_path / "gpu_frag",
    ) as frag_store:
        frag_transfer = frag_store._backend
        try:
            frag_handles = [
                frag_store.publish_host(FrameKey(str(i), "registered", "process_pixels"), images[i])
                for i in range(len(images))
            ]
            frag_largest_expected = None
            u8_plane_calls = 0
            fragmented_once = False
            total_mask_u8_calls = 2 + 4 * 3  # masks 0,1 succeed (2 calls) + masks 2,3,4,5 retry 3x each (12 calls)

            def test_only_fragmenting_allocate_plane(ctx, w, h, dt):
                nonlocal u8_plane_calls, fragmented_once, frag_largest_expected
                is_frag_u8 = dt == "uint8" and ctx is frag_transfer
                if is_frag_u8:
                    u8_plane_calls += 1
                    if u8_plane_calls == 3 and not fragmented_once:
                        fragmented_once = True
                        frag_store.reclaim_gpu_contiguous(0, drain_idle=True)
                        chunks_64k = []
                        while int(ctx.info()["gpu_arena"]["largest_free_bytes"]) >= 65536:
                            chunks_64k.append(ctx.allocate((65536,), np.uint8))
                        pinned_spacers.extend(chunks_64k[1::2])
                        chunks_64k.clear()
                        gc.collect()
                        arena_now = ctx.info()["gpu_arena"]
                        assert 0 < arena_now["largest_free_bytes"] < w * h <= arena_now["available_bytes"]
                        frag_largest_expected = int(arena_now["largest_free_bytes"])
                try:
                    return real_allocate_plane(ctx, w, h, dt)
                finally:
                    if is_frag_u8 and u8_plane_calls == total_mask_u8_calls:
                        pinned_spacers.clear()
                        gc.collect()

            monkeypatch.setattr(native, "final_integration_allocate_plane", test_only_fragmenting_allocate_plane)

            frag_res = final.integrate_store_gpu(
                frag_store, frag_handles, [None] * len(images), weights,
                output_key=FrameKey("master", 1, "process_pixels"), tile_rows=32,
                normalization="additive_with_scaling", return_rejection_masks=True, wbpp_parameters=settings,
            )
            assert u8_plane_calls == total_mask_u8_calls
            assert frag_res.audit["mask_storage"] == {"device": 2, "host": 4, "disk": 0}
            fallbacks = frag_res.audit["mask_arena_fallbacks"]
            assert [row["source_id"] for row in fallbacks] == ["2", "3", "4", "5"]
            assert fallbacks[0]["largest_before"] == frag_largest_expected
            for row in fallbacks:
                assert row["requested"] == 131072
                assert 0 < row["largest_before"] < 131072
                assert row["attempts"] == 3
                assert row["final_kind"] == "host"
            assert frag_res.audit["diagnostics"] == ref_res.audit["diagnostics"]

            frag_outs, frag_masks = _read_outputs(frag_store, frag_res)
        finally:
            pinned_spacers.clear()
            gc.collect()

    arena_closed = frag_transfer.info()["gpu_arena"]
    assert arena_closed["active_bytes"] == 0
    assert arena_closed["poisoned"] is False

    for name in ("pixels", "coverage", "rejection_low", "rejection_high"):
        np.testing.assert_array_equal(frag_outs[name].view(np.uint8), ref_outs[name].view(np.uint8), err_msg=name)
    for sid in ref_masks:
        np.testing.assert_array_equal(frag_masks[sid], ref_masks[sid], err_msg=f"mask {sid}")
