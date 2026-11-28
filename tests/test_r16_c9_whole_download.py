"""CPU and real-GPU regression tests for R16 c9: whole-frame device download in FrameStore."""
from __future__ import annotations

import numpy as np
import pytest

from glass.engine.wbpp_frame_store import FrameKey, FrameStore, FrameStoreError
from glass.engine import wbpp_gpu


class _FakeTensor:
    device_id = 0

    def __init__(self, array: np.ndarray):
        self.array = np.array(array, copy=True, order="C")
        self.shape = self.array.shape
        self.dtype = self.array.dtype
        self.nbytes = int(self.array.nbytes)
        self.published = False

    def synchronize(self):
        return None

    def info(self):
        return {"published": self.published, "producer_ready": self.published}


class _ChunkOnlyFakeBackend:
    def __init__(self):
        self.download_bytes_calls = 0

    def allocate(self, shape, dtype):
        return _FakeTensor(np.empty(shape, dtype=dtype))

    def upload_bytes(self, tensor, offset, chunk):
        tensor.array.view(np.uint8).reshape(-1)[offset:offset + chunk.nbytes] = chunk

    def publish_upload(self, tensor):
        tensor.published = True

    def download_bytes(self, tensor, offset, count):
        self.download_bytes_calls += 1
        return tensor.array.view(np.uint8).reshape(-1)[offset:offset + count].copy()

    def info(self):
        return {"pinned_bytes": 0}


class _WholeDownloadFakeBackend(_ChunkOnlyFakeBackend):
    def __init__(self, *, hook=None):
        super().__init__()
        self.download_calls = 0
        self._hook = hook

    def download(self, tensor):
        self.download_calls += 1
        if self._hook is not None:
            return self._hook(tensor)
        return tensor.array.copy(order="C")


def _cuda_ready() -> bool:
    try:
        wbpp_gpu._backend()
        return True
    except Exception:
        return False


def test_whole_download_matches_chunked_for_spill_ram_and_load_host(tmp_path):
    rng = np.random.default_rng(20261105)
    image = rng.standard_normal((37, 53)).astype(np.float32)

    chunk_backend = _ChunkOnlyFakeBackend()
    whole_backend = _WholeDownloadFakeBackend()

    # 1) Test spill_ram (via demote_to_host)
    with FrameStore(
        gpu_budget_bytes=1024**2,
        ram_budget_bytes=1024**2,
        write_queue_bytes=65536,
        transient_budget_bytes=2048,
        chunk_bytes=1024,
        backend=chunk_backend,
        temp_root=tmp_path / "chunk_spill",
    ) as s_chunk:
        t = chunk_backend.allocate(image.shape, image.dtype)
        t.array[:] = image
        t.published = True
        h = s_chunk.publish_device(FrameKey("f0", 1, "p"), t)
        t = None
        assert s_chunk.demote_to_host(h)
        st_chunk = s_chunk.stats()
        with s_chunk.acquire_host(h) as arr_chunk:
            out_chunk = arr_chunk.copy()

    seen_loading_flags = []

    def check_loading_and_copy(tensor):
        # Verify I2.5: entry.loading is held by caller during _download_whole
        entry = whole_store_ref[0]._catalog[FrameKey("f0", 1, "p")]
        seen_loading_flags.append(bool(entry.loading))
        return tensor.array.copy(order="C")

    whole_backend_checked = _WholeDownloadFakeBackend(hook=check_loading_and_copy)
    whole_store_ref = []
    with FrameStore(
        gpu_budget_bytes=1024**2,
        ram_budget_bytes=1024**2,
        write_queue_bytes=65536,
        transient_budget_bytes=2048,
        chunk_bytes=1024,
        backend=whole_backend_checked,
        temp_root=tmp_path / "whole_spill",
    ) as s_whole:
        whole_store_ref.append(s_whole)
        t = whole_backend_checked.allocate(image.shape, image.dtype)
        t.array[:] = image
        t.published = True
        h = s_whole.publish_device(FrameKey("f0", 1, "p"), t)
        t = None
        assert s_whole.demote_to_host(h)
        st_whole = s_whole.stats()
        with s_whole.acquire_host(h) as arr_whole:
            assert not arr_whole.flags.writeable
            out_whole = arr_whole.copy()

    np.testing.assert_array_equal(out_whole.view(np.uint8), out_chunk.view(np.uint8))
    assert seen_loading_flags == [True]
    assert whole_backend_checked.download_calls == 1
    assert whole_backend_checked.download_bytes_calls == 0
    assert chunk_backend.download_bytes_calls > 1
    assert st_whole["bytes_d2h"] == image.nbytes
    assert st_chunk["bytes_d2h"] == image.nbytes
    # I2.4: whole-frame path does not consume transient budget
    assert st_whole["transient_peak_bytes"] == 0
    assert st_chunk["transient_peak_bytes"] > 0
    # I2.6: tier_timing["spill_ram"] semantics preserved
    assert st_whole["tier_timing"]["spill_ram"]["count"] == 1
    assert st_whole["tier_timing"]["spill_ram"]["bytes"] == image.nbytes

    # 2) Test _load_host directly while entry remains on device (acquire_host)
    with FrameStore(
        gpu_budget_bytes=1024**2,
        ram_budget_bytes=1024**2,
        write_queue_bytes=65536,
        transient_budget_bytes=2048,
        chunk_bytes=1024,
        backend=whole_backend,
        temp_root=tmp_path / "whole_load_host",
    ) as s_lh:
        t = whole_backend.allocate(image.shape, image.dtype)
        t.array[:] = image
        t.published = True
        h = s_lh.publish_device(FrameKey("f1", 1, "p"), t)
        t = None
        with s_lh.acquire_host(h) as host_arr:
            assert not host_arr.flags.writeable
            np.testing.assert_array_equal(host_arr.view(np.uint8), image.view(np.uint8))
        st_lh = s_lh.stats()
        assert whole_backend.download_calls == 1
        assert whole_backend.download_bytes_calls == 0
        assert st_lh["bytes_d2h"] == image.nbytes
        assert st_lh["transient_peak_bytes"] == 0
        assert st_lh["ram_live_bytes"] == image.nbytes


def test_whole_download_memory_error_falls_back_to_disk_and_rolls_back_ram(tmp_path):
    image = np.arange(4096, dtype=np.float32).reshape(64, 64)

    def raise_oom(_tensor):
        raise MemoryError("simulated host VirtualAlloc failure")

    backend = _WholeDownloadFakeBackend(hook=raise_oom)
    with FrameStore(
        gpu_budget_bytes=1024**2,
        ram_budget_bytes=1024**2,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=2048,
        backend=backend,
        temp_root=tmp_path / "oom_fallback",
    ) as store:
        t = backend.allocate(image.shape, image.dtype)
        t.array[:] = image
        t.published = True
        h = store.publish_device(FrameKey("oom", 1, "p"), t)
        t = None

        # 1) _load_host should roll back _ram_used and re-raise MemoryError without incrementing bytes_d2h
        with pytest.raises(MemoryError, match="simulated host"):
            with store.acquire_host(h):
                pass
        st_after_lh = store.stats()
        assert st_after_lh["ram_live_bytes"] == 0
        assert st_after_lh["bytes_d2h"] == 0
        assert st_after_lh["allocation_failures"] == 1

        # 2) _spill (via demote_to_host) should catch MemoryError, roll back _ram_used once,
        # increment allocation_failures, and fall back to spill_disk via chunked download_bytes!
        assert store.demote_to_host(h)
        status = store.status(h)
        assert status["persisted"] is True
        assert status["host_resident"] is False
        assert status["device_resident"] is False
        st = store.stats()
        assert st["ram_live_bytes"] == 0
        assert st["allocation_failures"] == 2
        assert st["bytes_temp_write"] == image.nbytes
        assert st["bytes_d2h"] == image.nbytes  # from spill_disk chunked download_bytes only!

        # Verify pixels survived intact on disk backing
        with store.acquire_host(h) as recovered:
            np.testing.assert_array_equal(recovered.view(np.uint8), image.view(np.uint8))


@pytest.mark.parametrize(
    "bad_hook",
    [
        lambda t: np.empty((t.shape[0] - 1, t.shape[1]), dtype=t.dtype),  # wrong shape
        lambda t: t.array.astype(np.float64),  # wrong dtype
        lambda t: np.asfortranarray(t.array),  # non-C-contiguous
    ],
)
def test_whole_download_rejects_mismatched_shape_dtype_or_contiguity(tmp_path, bad_hook):
    image = np.arange(64, dtype=np.float32).reshape(8, 8)
    backend = _WholeDownloadFakeBackend(hook=bad_hook)
    with FrameStore(
        gpu_budget_bytes=65536,
        ram_budget_bytes=65536,
        write_queue_bytes=16384,
        transient_budget_bytes=4096,
        chunk_bytes=2048,
        backend=backend,
        temp_root=tmp_path / "invalid",
    ) as store:
        t = backend.allocate(image.shape, image.dtype)
        t.array[:] = image
        t.published = True
        h = store.publish_device(FrameKey("bad", 1, "p"), t)
        t = None
        with pytest.raises(FrameStoreError, match="whole-frame download"):
            store.demote_to_host(h)
        st = store.stats()
        assert st["ram_live_bytes"] == 0
        assert st["bytes_d2h"] == 0
        assert st["bytes_temp_write"] == 0


@pytest.mark.skipif(not _cuda_ready(), reason="CUDA device unavailable")
@pytest.mark.parametrize("shape", [(2345, 2117), (6422, 9600)])
def test_gpu_real_whole_download_bit_identical_to_download_bytes(tmp_path, shape):
    rng = np.random.default_rng(42 + shape[0])
    # Deterministic float32 bit pattern including subnormals/negatives/normals
    image = rng.standard_normal(shape, dtype=np.float32)
    nbytes = int(image.nbytes)
    chunk = 16 * 1024**2

    with FrameStore(
        gpu_budget_bytes=nbytes + 64 * 1024**2,
        ram_budget_bytes=nbytes + 64 * 1024**2,
        write_queue_bytes=64 * 1024**2,
        transient_budget_bytes=64 * 1024**2,
        chunk_bytes=chunk,
        temp_root=tmp_path / f"gpu_{shape[0]}",
    ) as store:
        ctx = store.transfer_context
        tensor = ctx.upload(image)
        handle = store.publish_device(FrameKey("real", 1, "f32"), tensor)

        # Concatenate chunked download_bytes directly from native context
        assembled = np.empty(nbytes, dtype=np.uint8)
        for offset in range(0, nbytes, chunk):
            cnt = min(chunk, nbytes - offset)
            assembled[offset:offset + cnt] = ctx.download_bytes(tensor, offset, cnt)
        tensor = None

        # Spill to RAM via whole-frame FrameStore._download_whole
        assert store.demote_to_host(handle)
        with store.acquire_host(handle) as whole_arr:
            assert whole_arr.shape == shape
            assert whole_arr.dtype == np.float32
            assert whole_arr.flags.c_contiguous
            assert not whole_arr.flags.writeable
            np.testing.assert_array_equal(whole_arr.view(np.uint8).reshape(-1), assembled)
            np.testing.assert_array_equal(whole_arr.view(np.uint8), image.view(np.uint8))

        st = store.stats()
        assert st["transient_peak_bytes"] == 0
        # bytes_d2h in FrameStore counts the whole-frame spill_ram once
        assert st["bytes_d2h"] == nbytes
