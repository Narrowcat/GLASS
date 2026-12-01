"""CPU fault-injection tests for global ownership/admission, without CUDA."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
import hashlib
import io
import json
import threading
import time

import numpy as np
import pytest

from glass.engine.wbpp_frame_store import (
    CapacityError, FrameKey, FrameSpec, FrameStore, FrameStoreError,
)


class FakeTensor:
    def __init__(self, shape, dtype, backend):
        self.shape, self.dtype = tuple(shape), np.dtype(dtype)
        self.nbytes, self.device_id = FrameSpec(shape, dtype).nbytes, 0
        self.bytes = np.empty(self.nbytes, np.uint8)
        self.published = False
        self.backend = backend
        self.consumer_gate = None
        self.synchronized = threading.Event()

    def info(self):
        return {"published": self.published}

    def synchronize(self):
        if self.consumer_gate is not None:
            self.consumer_gate.wait(5)
        self.synchronized.set()


class FakeBackend:
    def __init__(self):
        self.allocations = 0
        self.h2d = self.d2h = 0
        self.fail_allocate = self.fail_upload = False
        self.last = None

    def allocate(self, shape, dtype):
        if self.fail_allocate:
            raise MemoryError("injected device allocation failure")
        self.allocations += 1
        self.last = FakeTensor(shape, dtype, self)
        return self.last

    def upload_bytes(self, tensor, offset, chunk):
        if self.fail_upload:
            raise OSError("injected upload failure")
        assert not tensor.published
        tensor.bytes[offset:offset + chunk.size] = chunk
        self.h2d += chunk.size

    def publish_upload(self, tensor):
        tensor.published = True

    def download_bytes(self, tensor, offset, nbytes):
        assert tensor.published
        self.d2h += nbytes
        return tensor.bytes[offset:offset + nbytes].copy()

    def info(self):
        return {"pinned_bytes": 64 * 1024**2, "allocations": self.allocations,
                "h2d_bytes": self.h2d, "d2h_bytes": self.d2h}


def make_store(tmp_path, **options):
    args = dict(gpu_budget_bytes=256, ram_budget_bytes=256,
                write_queue_bytes=256, transient_budget_bytes=16,
                chunk_bytes=13, temp_root=tmp_path, backend=FakeBackend())
    args.update(options)
    return FrameStore(**args)


def key(name, version=0, profile="npy-exact"):
    return FrameKey(name, version, profile)


def device_frame(store, name, array):
    with store.reserve_producer(key(name), FrameSpec.from_array(array)) as output:
        tensor = output.tensor
        store._backend.upload_bytes(tensor, 0, array.view(np.uint8).reshape(-1))
        return output.publish()


def eventually(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(.005)


def test_identity_reader_versions_job_scope_and_immutable_host(tmp_path):
    original = np.arange(8, dtype=np.float32).reshape(2, 4)
    path = tmp_path / "raw.npy"
    np.save(path, original)
    with make_store(tmp_path) as store:
        spec = FrameSpec.from_array(original)
        a = store.register_source(key("raw"), path, spec)
        assert store.register_source(key("raw"), path, spec) is a
        b = store.register_source(key("raw", 1), path, spec)
        c = store.register_source(key("raw", profile="alternate"), path, spec)
        assert len({a.identity, b.identity, c.identity}) == 3
        with pytest.raises(FrozenInstanceError):
            a.spec = spec
        assert not hasattr(a, "__array__")
        published = store.publish_host(key("published"), original, retain=2)
        original[:] = 999
        with store.acquire_host(published) as host:
            assert not host.flags.writeable
            assert host[0, 0] == 0
        store.release(published, 2)
        with pytest.raises(FrameStoreError, match="underflow"):
            store.release(published)
        with make_store(tmp_path, job_id=store.job_id) as other:
            with pytest.raises(FrameStoreError, match="unknown"):
                with other.acquire_host(a):
                    pass
    assert path.exists()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint16, np.uint8, np.uint32, np.uint64])
@pytest.mark.parametrize("fortran", [False, True])
def test_streaming_npy_signed_bits_hash_and_ram_zero(tmp_path, dtype, fortran):
    array = np.arange(35, dtype=dtype).reshape(5, 7)
    if dtype == np.float32:
        array.view(np.uint32)[0, :3] = [0x80000000, 0x7fc01234, 0x7f800000]
    if dtype == np.float64:
        array.view(np.uint64)[0, :3] = [0x8000000000000000, 0x7ff8000000001234, 0x7ff0000000000000]
    source = tmp_path / "input.npy"
    np.save(source, np.asfortranarray(array) if fortran else array)
    with make_store(tmp_path, gpu_budget_bytes=array.nbytes, ram_budget_bytes=0) as store:
        handle = store.register_source(key("input"), source, FrameSpec.from_array(array))
        store.prefetch_device([handle])[0].result(3)
        with store.acquire_device(handle) as tensor:
            np.testing.assert_array_equal(tensor.bytes, array.view(np.uint8).reshape(-1))
        target = tmp_path / "checkpoint.npy"
        ticket = store.request_save(handle, target)
        result = ticket.result(3)
        assert result.byte_hash == hashlib.sha256(target.read_bytes()).hexdigest()
        expected = io.BytesIO()
        np.save(expected, array)
        assert target.read_bytes() == expected.getvalue()
        loaded = np.load(target)
        np.testing.assert_array_equal(loaded.view(np.uint8), array.view(np.uint8))
        assert store.request_save(handle, target) is ticket
        stats = store.stats()
        assert stats["ram_live_bytes"] == 0
        assert stats["transient_peak_bytes"] <= 16
        assert stats["bytes_h2d"] == array.nbytes
        assert stats["bytes_d2h"] == array.nbytes
        assert stats["redundant_writes"] == 1
        assert stats["pinned_bytes"] == 64 * 1024**2
    assert target.exists() and source.exists()


def test_individual_gpu_ram_disk_demotion_and_clean_reuse(tmp_path):
    array = np.arange(8, dtype=np.float32)
    with make_store(tmp_path, gpu_budget_bytes=32, ram_budget_bytes=32) as store:
        a = device_frame(store, "a", array)
        b = device_frame(store, "b", array + 10)
        assert store.stats()["ram_live_bytes"] == 32
        c = device_frame(store, "c", array + 20)
        assert store.stats()["bytes_temp_write"] == 32
        with store.acquire_device(a) as tensor:
            np.testing.assert_array_equal(tensor.bytes, array.view(np.uint8))
        assert store.stats()["gpu_peak_bytes"] == 32
        # Persisted b is clean. Repeated device eviction must not rewrite it.
        with store.acquire_device(b):
            pass
        temp_bytes = store.stats()["bytes_temp_write"]
        with store.acquire_device(c):
            pass
        with store.acquire_device(b):
            pass
        assert store.stats()["bytes_temp_write"] == temp_bytes
        temp_paths = list(store._owned_paths)
    assert all(not path.exists() for path in temp_paths)


def test_lease_and_native_consumer_retirement_keep_global_budget(tmp_path):
    array = np.arange(8, dtype=np.float32)
    store = make_store(tmp_path, gpu_budget_bytes=32, ram_budget_bytes=0)
    pool = ThreadPoolExecutor(1)
    gate, acquired, done = threading.Event(), threading.Event(), threading.Event()
    try:
        handle = device_frame(store, "a", array)
        def use_workspace():
            with store.workspace(32):
                acquired.set()
                done.wait(3)
        with store.acquire_device(handle) as tensor:
            tensor.consumer_gate = gate
            future = pool.submit(use_workspace)
            time.sleep(.03)
            assert not future.done()
            assert store.stats()["bytes_d2h"] == 0
        eventually(lambda: store._lookup(handle).retiring)
        assert not acquired.is_set()
        gate.set()
        assert acquired.wait(3)
        done.set()
        future.result(3)
    finally:
        gate.set()
        done.set()
        pool.shutdown(wait=True)
        store.close()


def test_gpu_budget_waits_until_consumer_completion(tmp_path):
    array = np.arange(8, dtype=np.float32)
    store = make_store(tmp_path, gpu_budget_bytes=32, ram_budget_bytes=0)
    pool = ThreadPoolExecutor(1)
    gate = threading.Event()
    acquired = threading.Event()
    release_workspace = threading.Event()
    try:
        handle = device_frame(store, "a", array)
        with store.acquire_device(handle) as tensor:
            tensor.consumer_gate = gate
        def workspace_user():
            with store.workspace(32, "kernel-scratch"):
                acquired.set()
                release_workspace.wait(3)
        future = pool.submit(workspace_user)
        eventually(lambda: store._lookup(handle).retiring)
        assert store.stats()["gpu_live_bytes"] == 32
        assert not acquired.is_set()
        gate.set()
        assert acquired.wait(3)
        assert tensor.synchronized.is_set()
        assert store.stats()["gpu_peak_bytes"] == 32
        release_workspace.set()
        future.result(3)
    finally:
        gate.set()
        release_workspace.set()
        pool.shutdown(wait=True)
        store.close()


def test_blocked_writers_only_stall_at_byte_capacity(tmp_path, monkeypatch):
    store = make_store(tmp_path, ram_budget_bytes=96, write_queue_bytes=64, writer_workers=2)
    gate, entered = threading.Event(), threading.Event()
    original_write = store._write_npy
    def blocked(*args, **kwargs):
        entered.set()
        gate.wait(5)
        return original_write(*args, **kwargs)
    monkeypatch.setattr(store, "_write_npy", blocked)
    pool = ThreadPoolExecutor(1)
    try:
        handles = [store.publish_host(key(str(i)), np.arange(8, dtype=np.float32)) for i in range(3)]
        a = store.request_save(handles[0], tmp_path / "a.npy")
        assert entered.wait(3)
        b = store.request_save(handles[1], tmp_path / "b.npy")
        assert not a.future.done() and not b.future.done()
        third = pool.submit(store.request_save, handles[2], tmp_path / "c.npy")
        time.sleep(.03)
        assert not third.done()
        assert store.stats()["queued_write_bytes"] == 64
        gate.set()
        third.result(3).result(3)
        store.complete_required(3)
        assert store.stats()["queued_write_bytes"] == 0
    finally:
        gate.set()
        pool.shutdown(wait=True)
        store.close()


def test_output_reservation_abort_and_allocation_failure_release_bytes(tmp_path):
    backend = FakeBackend()
    with make_store(tmp_path, backend=backend, gpu_budget_bytes=32) as store:
        spec = FrameSpec((8,), np.float32)
        with store.reserve_producer(key("abort"), spec):
            assert store.stats()["gpu_live_bytes"] == 32
        assert store.stats()["gpu_live_bytes"] == 0
        backend.fail_allocate = True
        with store.reserve_producer(key("oom"), spec) as producer:
            with pytest.raises(MemoryError):
                producer.tensor
        assert store.stats()["gpu_live_bytes"] == 0
        assert store.stats()["catalog_frames"] == 0
        with pytest.raises(CapacityError):
            with store.workspace(33):
                pass


def test_upload_failure_drains_partial_device_before_budget_release(tmp_path):
    backend = FakeBackend()
    source = tmp_path / "input.npy"
    np.save(source, np.arange(8, dtype=np.float32))
    with make_store(tmp_path, backend=backend, ram_budget_bytes=0, gpu_budget_bytes=32) as store:
        handle = store.register_source(key("source"), source, FrameSpec((8,), np.float32))
        backend.fail_upload = True
        with pytest.raises(OSError, match="injected"):
            with store.acquire_device(handle):
                pass
        eventually(lambda: store.stats()["gpu_live_bytes"] == 0)
        assert backend.last.synchronized.is_set()
        backend.fail_upload = False
        with store.acquire_device(handle):
            pass


def test_writer_failure_is_propagated_and_original_preserved(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    source = tmp_path / "source.npy"
    np.save(source, np.arange(8, dtype=np.float32))
    handle = store.register_source(key("source"), source, FrameSpec((8,), np.float32))
    with pytest.raises(FrameStoreError, match="protected"):
        store.request_save(handle, source)
    def fail(*args, **kwargs):
        raise OSError("injected write failure")
    monkeypatch.setattr(store, "_write_npy", fail)
    ticket = store.request_save(handle, tmp_path / "out.npy")
    with pytest.raises(OSError, match="injected"):
        ticket.result(3)
    with pytest.raises((OSError, FrameStoreError)):
        store.complete_required()
    with pytest.raises(FrameStoreError, match="background"):
        store.close()
    assert source.exists() and not (tmp_path / "out.npy").exists()
    assert store.stats()["queued_write_bytes"] == 0


def test_close_timeout_preserves_running_writer_then_drains(tmp_path, monkeypatch):
    store = make_store(tmp_path, writer_workers=1)
    gate, entered = threading.Event(), threading.Event()
    handle = store.publish_host(key("a"), np.arange(8, dtype=np.float32))
    original = store._write_npy
    def blocked(*args, **kwargs):
        entered.set()
        gate.wait(3)
        return original(*args, **kwargs)
    monkeypatch.setattr(store, "_write_npy", blocked)
    ticket = store.request_save(handle, tmp_path / "out.npy")
    assert entered.wait(3)
    with pytest.raises(TimeoutError, match="ownership retained"):
        store.close(timeout=.01)
    assert store.stats()["ram_live_bytes"] == 32
    assert store.stats()["queued_write_bytes"] == 32
    gate.set()
    store.close(timeout=3)
    assert ticket.result().path.exists()
    assert store.stats()["ram_live_bytes"] == 0


def test_cancel_pending_optional_writer_and_drain_running(tmp_path, monkeypatch):
    store = make_store(tmp_path, writer_workers=1)
    gate, entered = threading.Event(), threading.Event()
    handles = [store.publish_host(key(str(i)), np.arange(8, dtype=np.float32)) for i in range(2)]
    original = store._write_npy
    def blocked(*args, **kwargs):
        entered.set()
        gate.wait(3)
        return original(*args, **kwargs)
    monkeypatch.setattr(store, "_write_npy", blocked)
    first = store.request_save(handles[0], tmp_path / "first.npy", required=False)
    assert entered.wait(3)
    second = store.request_save(handles[1], tmp_path / "second.npy", required=False)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(store.close, True, 3)
        eventually(lambda: second.future.cancelled())
        assert store.stats()["ram_live_bytes"] == 64
        gate.set()
        future.result(3)
    assert first.result().path.exists()
    assert not second.path.exists()
    assert store.stats()["gpu_live_bytes"] == store.stats()["ram_live_bytes"] == 0


def test_changed_source_and_full_reader_require_ram_admission(tmp_path):
    source = tmp_path / "raw.bin"
    source.write_bytes(b"raw")
    calls = []
    def reader(path):
        calls.append(path)
        return np.arange(8, dtype=np.float32)
    with make_store(tmp_path, ram_budget_bytes=0) as store:
        handle = store.register_source(key("raw"), source, FrameSpec((8,), np.float32), reader)
        with pytest.raises(CapacityError, match="host gather"):
            with store.acquire_device(handle):
                pass
        assert not calls
    with make_store(tmp_path) as store:
        handle = store.register_source(key("raw"), source, FrameSpec((8,), np.float32), reader)
        source.write_bytes(b"changed")
        with pytest.raises(FrameStoreError, match="changed"):
            with store.acquire_device(handle):
                pass
        assert not calls


def test_save_queues_while_compute_dependency_is_unready(tmp_path, monkeypatch):
    backend = FakeBackend()
    store = make_store(tmp_path, backend=backend, ram_budget_bytes=0)
    started, gate = threading.Event(), threading.Event()
    original = backend.allocate
    def blocked_allocate(*args):
        started.set()
        gate.wait(3)
        return original(*args)
    monkeypatch.setattr(backend, "allocate", blocked_allocate)
    source = tmp_path / "input.npy"
    np.save(source, np.arange(8, dtype=np.float32))
    try:
        handle = store.register_source(key("unready"), source, FrameSpec((8,), np.float32))
        compute = store.prefetch_device([handle])[0]
        assert started.wait(3)
        ticket = store.request_save(handle, tmp_path / "checkpoint.npy")
        assert not compute.done() and not ticket.future.done()
        assert not store.status(handle)["compute_ready"]
        gate.set()
        compute.result(3)
        ticket.result(3)
        assert store.status(handle)["compute_ready"] and store.status(handle)["persisted"]
        json.dumps(store.stats())
    finally:
        gate.set()
        store.close()


def test_next_use_hint_prefers_far_future_over_recent_lru(tmp_path):
    array = np.arange(8, dtype=np.float32)
    with make_store(tmp_path, gpu_budget_bytes=64, ram_budget_bytes=0) as store:
        a = device_frame(store, "a", array)
        b = device_frame(store, "b", array)
        with store.acquire_device(a):
            pass
        store.set_next_use(a, 100)
        store.set_next_use(b, 1)
        c = device_frame(store, "c", array)
        assert not store.status(a)["device_resident"]
        assert store.status(b)["device_resident"]
        assert store.status(c)["device_resident"]
        assert store.stats()["gpu_peak_bytes"] == 64


def test_bounded_reader_protocol_and_oversized_queue_frame(tmp_path):
    array = np.arange(17, dtype=np.uint16)
    source = tmp_path / "raw.bin"
    source.write_bytes(array.tobytes())
    class ByteReader:
        def read_bytes(self, path, offset, nbytes):
            with path.open("rb") as stream:
                stream.seek(offset)
                return stream.read(nbytes)
    with make_store(tmp_path, ram_budget_bytes=0, write_queue_bytes=8) as store:
        handle = store.register_source(key("bounded", profile="raw-uint16"), source,
                                       FrameSpec.from_array(array), ByteReader())
        with store.acquire_device(handle) as tensor:
            np.testing.assert_array_equal(tensor.bytes, array.view(np.uint8))
        ticket = store.request_save(handle, tmp_path / "out.npy")
        ticket.result(3)
        np.testing.assert_array_equal(np.load(ticket.path), array)
        assert store.stats()["peak_queued_write_bytes"] == 8
        assert store.stats()["transient_peak_bytes"] <= 16


def test_ram_allocation_failure_falls_back_to_owned_disk(tmp_path, monkeypatch):
    array = np.arange(8, dtype=np.float32)
    with make_store(tmp_path) as store:
        def fail_copy(*args, **kwargs):
            raise MemoryError("injected RAM copy failure")
        monkeypatch.setattr("glass.engine.wbpp_frame_store.np.array", fail_copy)
        handle = store.publish_host(key("ram-oom"), array)
        assert store.status(handle)["persisted"]
        assert store.stats()["ram_live_bytes"] == 0
        with store.acquire_device(handle) as tensor:
            np.testing.assert_array_equal(tensor.bytes, array.view(np.uint8))
        assert store.stats()["allocation_failures"] == 1


def test_two_writers_share_one_whole_frame_decoder_admission(tmp_path):
    source = tmp_path / "raw.bin"
    source.write_bytes(b"raw")
    entered, gate = threading.Event(), threading.Event()
    calls = []
    def reader(path):
        calls.append(path)
        entered.set()
        gate.wait(3)
        return np.arange(8, dtype=np.float32)
    store = make_store(tmp_path, ram_budget_bytes=32, writer_workers=2)
    try:
        handle = store.register_source(key("raw"), source, FrameSpec((8,), np.float32), reader)
        a = store.request_save(handle, tmp_path / "a.npy")
        assert entered.wait(3)
        b = store.request_save(handle, tmp_path / "b.npy")
        assert not a.future.done() and not b.future.done()
        gate.set()
        store.complete_required(3)
        assert len(calls) == 1
        assert store.stats()["ram_peak_bytes"] == 32
    finally:
        gate.set()
        store.close()


def test_workspace_close_timeout_retains_admission_until_exit(tmp_path):
    store = make_store(tmp_path, gpu_budget_bytes=32)
    active, release = threading.Event(), threading.Event()
    def user():
        with store.workspace(32):
            active.set()
            release.wait(3)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(user)
        assert active.wait(3)
        with pytest.raises(TimeoutError, match="leases"):
            store.close(timeout=.01)
        assert store.stats()["gpu_live_bytes"] == 32
        release.set()
        future.result(3)
    store.close()
    assert store.stats()["gpu_live_bytes"] == 0


def test_background_prefetch_failure_propagates_at_job_barrier(tmp_path):
    backend = FakeBackend()
    backend.fail_allocate = True
    source = tmp_path / "source.npy"
    np.save(source, np.arange(8, dtype=np.float32))
    store = make_store(tmp_path, backend=backend)
    handle = store.register_source(key("source"), source, FrameSpec((8,), np.float32))
    future = store.prefetch_device([handle])[0]
    with pytest.raises(MemoryError):
        future.result(3)
    with pytest.raises(FrameStoreError, match="background"):
        store.complete_required()
    with pytest.raises(FrameStoreError, match="background"):
        store.close()
    assert store.stats()["gpu_live_bytes"] == 0


def test_pending_save_path_cannot_alias_another_frame(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    a = store.publish_host(key("a"), np.arange(8, dtype=np.float32))
    b = store.publish_host(key("b"), np.arange(8, dtype=np.float32) + 1)
    gate = threading.Event()
    original = store._write_npy
    def blocked(*args, **kwargs):
        gate.wait(3)
        return original(*args, **kwargs)
    monkeypatch.setattr(store, "_write_npy", blocked)
    try:
        path = tmp_path / "same.npy"
        ticket = store.request_save(a, path)
        with pytest.raises(FrameStoreError, match="another frame"):
            store.request_save(b, path)
        assert store.request_save(a, path, required=True) is ticket
    finally:
        gate.set()
        store.close()


def test_gpu_retirement_failure_preserves_charge_and_owned_backing(tmp_path, monkeypatch):
    store = make_store(tmp_path, gpu_budget_bytes=32, ram_budget_bytes=0)
    array = np.arange(8, dtype=np.float32)
    handle = device_frame(store, "a", array)
    tensor = store._lookup(handle).device
    def fail_sync():
        raise OSError("injected consumer synchronization failure")
    monkeypatch.setattr(tensor, "synchronize", fail_sync)
    with pytest.raises(FrameStoreError, match="background"):
        with store.workspace(32):
            pass
    owned = list(store._owned_paths)
    assert owned and all(path.exists() for path in owned)
    assert store.stats()["gpu_live_bytes"] == 32
    with pytest.raises(FrameStoreError, match="ownership retained"):
        store.close()
    assert not store.stats()["closed"]
    assert all(path.exists() for path in owned)


def test_discard_waits_for_lease_and_native_consumers(tmp_path):
    store = make_store(tmp_path, ram_budget_bytes=0, gpu_budget_bytes=32)
    handle = store.publish_host(key("input"), np.arange(8, dtype=np.float32))
    paths = tuple(store._owned_paths)
    gate = threading.Event()
    try:
        with store.acquire_device(handle) as tensor:
            tensor.consumer_gate = gate
            store.discard(handle)
            assert store.status(handle)["discarded"]
            assert all(path.exists() for path in paths)
            assert store.stats()["gpu_live_bytes"] == 32
            with pytest.raises(FrameStoreError, match="discarded"):
                with store.acquire_device(handle):
                    pass
        eventually(lambda: store.budget_info()["gpu_pending_retirement_bytes"] == 32)
        assert all(path.exists() for path in paths)
        gate.set()
        eventually(lambda: store.stats()["gpu_live_bytes"] == 0)
        assert all(not path.exists() for path in paths)
        assert store.stats()["catalog_frames"] == 1
        with pytest.raises(FrameStoreError, match="immutable"):
            store.publish_host(key("input"), np.arange(8, dtype=np.float32))
    finally:
        gate.set()
        store.close()


def test_discard_waits_for_pending_save_and_keeps_checkpoint(tmp_path, monkeypatch):
    store = make_store(tmp_path, ram_budget_bytes=0)
    handle = store.publish_host(key("a"), np.arange(8, dtype=np.float32))
    owned = tuple(store._owned_paths)
    gate, entered = threading.Event(), threading.Event()
    original = store._write_npy
    def blocked(*args, **kwargs):
        entered.set()
        gate.wait(3)
        return original(*args, **kwargs)
    monkeypatch.setattr(store, "_write_npy", blocked)
    try:
        ticket = store.request_save(handle, tmp_path / "checkpoint.npy")
        assert entered.wait(3)
        store.discard(handle)
        assert all(path.exists() for path in owned)
        gate.set()
        result = ticket.result(3)
        eventually(lambda: all(not path.exists() for path in owned))
        assert result.path.exists()
        assert store.stats()["queued_write_bytes"] == 0
    finally:
        gate.set()
        store.close()
    assert result.path.exists()


def test_discard_frees_ram_and_preserves_registered_original(tmp_path):
    source = tmp_path / "raw.npy"
    np.save(source, np.arange(8, dtype=np.float32))
    with make_store(tmp_path) as store:
        handle = store.register_source(key("source"), source, FrameSpec((8,), np.float32))
        with store.acquire_host(handle):
            pass
        assert store.stats()["ram_live_bytes"] == 32
        store.discard(handle)
        assert store.stats()["ram_live_bytes"] == 0
        assert source.exists()
        with pytest.raises(FrameStoreError, match="discarded"):
            store.register_source(key("source"), source, FrameSpec((8,), np.float32))
    assert source.exists()


def test_same_thread_impossible_gpu_and_host_admission_fails(tmp_path):
    source = tmp_path / "raw.npy"
    np.save(source, np.arange(8, dtype=np.float32))
    with make_store(tmp_path, gpu_budget_bytes=32, ram_budget_bytes=32) as store:
        handle = store.register_source(key("source"), source, FrameSpec((8,), np.float32))
        with store.workspace(16):
            with pytest.raises(CapacityError, match="this thread"):
                with store.acquire_device(handle):
                    pass
        with store.acquire_host(handle):
            with pytest.raises(CapacityError, match="this thread"):
                store.publish_host(key("other"), np.arange(8, dtype=np.float32))
        with store.reserve_producer(key("reserved"), FrameSpec((8,), np.float32)):
            with pytest.raises(CapacityError, match="this thread"):
                with store.workspace(1):
                    pass
        assert store.stats()["gpu_live_bytes"] == 0


@pytest.mark.parametrize("fortran", [False, True])
def test_rows_and_unaligned_bytes_stream_only_requested_range(tmp_path, fortran):
    array = np.arange(30, dtype=np.float32).reshape(6, 5)
    source = tmp_path / "raw.npy"
    np.save(source, np.asfortranarray(array) if fortran else array)
    with make_store(tmp_path, ram_budget_bytes=0, gpu_budget_bytes=0,
                    transient_budget_bytes=40, chunk_bytes=13) as store:
        handle = store.register_source(key("source"), source, FrameSpec.from_array(array))
        stripe = np.empty((2, 5), np.float32)
        assert store.read_rows(handle, 2, 2, stripe) is stripe
        np.testing.assert_array_equal(stripe, array[2:4])
        assert store.stats()["bytes_disk_read"] == stripe.nbytes
        target = np.empty(7, np.uint8)
        store.read_bytes(handle, 3, target)
        np.testing.assert_array_equal(target, array.view(np.uint8).reshape(-1)[3:10])
        assert store.stats()["ram_live_bytes"] == store.stats()["gpu_live_bytes"] == 0
        assert store.stats()["transient_peak_bytes"] <= 40
        with pytest.raises(CapacityError, match="stripe"):
            store.read_rows(handle, 0, 6, np.empty_like(array))


def test_try_device_is_nonblocking_and_never_hydrates(tmp_path):
    with make_store(tmp_path) as store:
        handle = store.publish_host(key("source"), np.arange(8, dtype=np.float32))
        with store.try_acquire_device(handle) as tensor:
            assert tensor is None
        assert store.stats()["bytes_h2d"] == 0
        with store.acquire_device(handle) as expected:
            with store.try_acquire_device(handle) as actual:
                assert actual is expected
        store.discard(handle)
        with pytest.raises(FrameStoreError, match="discarded"):
            with store.try_acquire_device(handle):
                pass


def test_resident_batch_declines_partial_without_loading_or_pinning(tmp_path):
    with make_store(tmp_path) as store:
        a = device_frame(store, 'resident', np.arange(8,dtype=np.float32))
        b = store.publish_host(key('host'),np.arange(8,dtype=np.float32))
        before = store.stats()
        with store.try_acquire_devices([a,b]) as tensors:
            assert tensors is None
            assert store.status(a)['leases'] == 0
        after = store.stats()
        assert after['bytes_h2d'] == before['bytes_h2d']
        assert after['bytes_disk_read'] == before['bytes_disk_read']


def test_resident_batch_holds_unique_inputs_until_operator_exit(tmp_path):
    with make_store(tmp_path) as store:
        a = device_frame(store,'a',np.arange(8,dtype=np.float32))
        b = device_frame(store,'b',np.arange(8,dtype=np.float32))
        with store.try_acquire_devices([a,b,a]) as tensors:
            assert len(tensors) == 3 and tensors[0] is tensors[2]
            assert store.status(a)['leases'] == store.status(b)['leases'] == 1
            store.discard(a)
            assert store.status(a)['device_resident']
            tensors = None
        assert not store.status(a)['device_resident']
        assert store.status(b)['leases'] == 0


def test_resident_batch_releases_all_inputs_on_caller_error(tmp_path):
    with make_store(tmp_path) as store:
        a = device_frame(store,'a',np.arange(8,dtype=np.float32))
        with pytest.raises(RuntimeError,match='operator'):
            with store.try_acquire_devices([a]):
                raise RuntimeError('operator failed')
        assert store.status(a)['leases'] == 0


def test_resident_batch_validates_whole_set_before_any_pin(tmp_path):
    with make_store(tmp_path/'a') as store, make_store(tmp_path/'b') as other:
        a = device_frame(store,'a',np.arange(8,dtype=np.float32))
        b = device_frame(other,'b',np.arange(8,dtype=np.float32))
        with pytest.raises(FrameStoreError):
            with store.try_acquire_devices([a,b]): pass
        assert store.status(a)['leases'] == 0


def test_nonblocking_producer_admission_does_not_evict(tmp_path):
    with make_store(tmp_path, gpu_budget_bytes=32, ram_budget_bytes=32) as store:
        assert store.transfer_context is store._backend
        handle = device_frame(store, "resident", np.arange(8, dtype=np.float32))
        assert store.try_reserve_producer(key("no-device-room"), FrameSpec((8,), np.float32)) is None
        assert store.status(handle)["device_resident"]
        assert store.stats()["bytes_temp_write"] == 0
        reservation = store.try_reserve_producer(key("host-output"), FrameSpec((8,), np.float32), device=False)
        assert reservation is not None
        assert store.budget_info()["ram_available_bytes"] == 0
        assert store.try_reserve_producer(key("no-host-room"), FrameSpec((1,), np.uint8), device=False) is None
        reservation.abort()
        assert store.budget_info()["ram_available_bytes"] == 32
        assert store.available_gpu_bytes == 0


def test_workspace_retirement_is_async_and_budget_waits_without_extra_eviction(tmp_path):
    store = make_store(tmp_path, gpu_budget_bytes=96, ram_budget_bytes=0)
    pool = ThreadPoolExecutor(1)
    gate, acquired, release = threading.Event(), threading.Event(), threading.Event()
    try:
        a = device_frame(store, "a", np.arange(8, dtype=np.float32))
        b = device_frame(store, "b", np.arange(8, dtype=np.float32))
        with store.acquire_device(a) as tensor:
            tensor.consumer_gate = gate
            with store.workspace(32, "async-kernel") as scratch:
                scratch.track(tensor)
        assert not tensor.synchronized.is_set()
        assert store.budget_info()["gpu_pending_workspace_bytes"] == 32
        assert store.budget_info()["gpu_live_bytes"] == 96
        def next_kernel():
            with store.workspace(32):
                acquired.set()
                release.wait(3)
        future = pool.submit(next_kernel)
        time.sleep(.03)
        assert not acquired.is_set()
        assert store.status(a)["device_resident"] and store.status(b)["device_resident"]
        assert store.stats()["bytes_temp_write"] == 0
        gate.set()
        assert acquired.wait(3)
        release.set()
        future.result(3)
        assert store.budget_info()["gpu_pending_workspace_bytes"] == 0
    finally:
        gate.set()
        release.set()
        pool.shutdown(wait=True)
        store.close()


def test_cancel_required_save_reports_failure_after_running_writer_drains(tmp_path, monkeypatch):
    store = make_store(tmp_path, writer_workers=1)
    gate, entered = threading.Event(), threading.Event()
    handles = [store.publish_host(key(str(i)), np.arange(8, dtype=np.float32)) for i in range(2)]
    original = store._write_npy
    def blocked(*args, **kwargs):
        entered.set()
        gate.wait(3)
        return original(*args, **kwargs)
    monkeypatch.setattr(store, "_write_npy", blocked)
    first = store.request_save(handles[0], tmp_path / "first.npy")
    assert entered.wait(3)
    second = store.request_save(handles[1], tmp_path / "second.npy")
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(store.close, True, 3)
        eventually(lambda: second.future.cancelled())
        gate.set()
        with pytest.raises(FrameStoreError, match="background"):
            future.result(3)
    assert first.result().path.exists()
    assert store.stats()["closed"] and store.stats()["ram_live_bytes"] == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint32, np.uint64])
def test_disk_producer_rows_are_bounded_and_preserve_npy_bits(tmp_path, dtype):
    array = np.arange(12, dtype=dtype).reshape(3, 4)
    if dtype == np.float32:
        array.view(np.uint32)[0, :2] = [0x80000000, 0x7fc01234]
    if dtype == np.float64:
        array.view(np.uint64)[0, :2] = [0x8000000000000000, 0x7ff8000000001234]
    with make_store(tmp_path, gpu_budget_bytes=0, ram_budget_bytes=0,
                    transient_budget_bytes=32) as store:
        with store.reserve_disk_producer(key("mask"), FrameSpec.from_array(array)) as producer:
            with pytest.raises(FrameStoreError, match="incomplete"):
                producer.publish()
            for row in range(3):
                producer.write_rows(row, array[row:row + 1])
            handle = producer.publish(retain=1)
        backing = store._lookup(handle).backing.path
        expected = io.BytesIO()
        np.save(expected, array)
        assert backing.read_bytes() == expected.getvalue()
        assert store.stats()["bytes_temp_write"] == array.nbytes
        assert store.stats()["gpu_live_bytes"] == store.stats()["ram_live_bytes"] == 0
        stripe = np.empty((1, 4), dtype=dtype)
        store.read_rows(handle, 0, 1, stripe)
        np.testing.assert_array_equal(stripe.view(np.uint8), array[:1].view(np.uint8))
        store.release(handle)
        store.discard(handle)
        assert not backing.exists()


def test_incomplete_disk_producer_abort_and_chunk_admission(tmp_path):
    with make_store(tmp_path, gpu_budget_bytes=0, ram_budget_bytes=0) as store:
        with store.reserve_disk_producer(key("mask"), FrameSpec((32,), np.uint8)) as producer:
            path = producer._path
            with pytest.raises(CapacityError, match="chunk"):
                producer.write_bytes(0, np.arange(17, dtype=np.uint8))
            with pytest.raises(ValueError, match="sequential"):
                producer.write_bytes(1, np.arange(4, dtype=np.uint8))
            producer.write_bytes(0, np.arange(4, dtype=np.uint8))
        assert not path.exists()
        assert store.stats()["catalog_frames"] == 0
        assert store.stats()["bytes_temp_write"] == 4


def test_disk_producer_write_failure_cleanup_and_close_abort(tmp_path, monkeypatch):
    from pathlib import Path
    with make_store(tmp_path, gpu_budget_bytes=0, ram_budget_bytes=0) as store:
        producer = store.reserve_disk_producer(key("fail"), FrameSpec((8,), np.uint8))
        original = Path.open
        def fail(self, mode="r", *args, **kwargs):
            if self == producer._path and mode == "r+b":
                raise OSError("injected disk-producer write failure")
            return original(self, mode, *args, **kwargs)
        monkeypatch.setattr(Path, "open", fail)
        with pytest.raises(OSError, match="injected"):
            producer.write_bytes(0, np.arange(8, dtype=np.uint8))
        producer.abort()
        assert not producer._path.exists()
        other = store.reserve_disk_producer(key("unfinished"), FrameSpec((8,), np.uint8))
        other.write_bytes(0, np.arange(4, dtype=np.uint8))
        path = other._path
    assert not path.exists()


def test_registering_owned_temp_as_original_protects_it(tmp_path):
    with make_store(tmp_path, ram_budget_bytes=0) as store:
        generated = store.publish_host(key("generated"), np.arange(8, dtype=np.float32))
        path = store._lookup(generated).backing.path
        original = store.register_source(key("registered-original"), path, generated.spec)
        store.discard(generated)
        assert path.exists()
        stripe = np.empty(8, np.uint8)
        store.read_bytes(original, 0, stripe)
    assert path.exists()


def test_speculative_host_allocation_failure_defers_without_poisoning_job(tmp_path, monkeypatch):
    # A speculative host prefetch that hits the commit limit must yield like the
    # device tier instead of failing the whole job at the next barrier.
    source = tmp_path / "source.npy"
    np.save(source, np.arange(8, dtype=np.float32))
    real_empty, failing = np.empty, [True]

    def empty(shape, dtype=float, *args, **kwargs):
        if failing[0] and np.dtype(dtype) == np.float32:
            raise MemoryError("injected host commit failure")
        return real_empty(shape, dtype, *args, **kwargs)

    with make_store(tmp_path) as store:
        handle = store.register_source(key("source"), source, FrameSpec((8,), np.float32))
        monkeypatch.setattr("glass.engine.wbpp_frame_store.np.empty", empty)
        assert store.prefetch_device([handle], speculative=True, tier="host")[0].result(3) is None
        assert store.stats()["ram_live_bytes"] == 0
        assert store.stats()["allocation_failures"] == 1
        failing[0] = False
        store.complete_required(3)
        with store.acquire_host(handle) as restored:
            np.testing.assert_array_equal(restored, np.arange(8, dtype=np.float32))


@pytest.mark.parametrize("tier", ["device", "host"])
def test_queued_speculative_prefetch_of_retired_frame_is_a_miss(tmp_path, monkeypatch, tier):
    source = tmp_path / "source.npy"
    np.save(source, np.arange(8, dtype=np.float32))
    entered, release = threading.Event(), threading.Event()
    with make_store(tmp_path) as store:
        handle = store.register_source(key("source"), source, FrameSpec((8,), np.float32))
        name = f"_speculative_{tier}"
        original = getattr(store, name)

        def delayed(*args):
            entered.set()
            assert release.wait(3)
            return original(*args)

        monkeypatch.setattr(store, name, delayed)
        future = store.prefetch_device([handle], speculative=True, tier=tier)[0]
        try:
            assert entered.wait(3)
            store.discard(handle)
        finally:
            release.set()
        assert future.result(3) is None
        store.complete_required(3)
        with pytest.raises(FrameStoreError, match="discarded"):
            with store.acquire_host(handle):
                pass
    assert source.is_file()


def test_demote_to_host_spills_device_slice_and_preserves_pixels(tmp_path):
    expected = np.arange(16, dtype=np.float32)
    with make_store(tmp_path, gpu_budget_bytes=256, ram_budget_bytes=256) as store:
        handle = device_frame(store, "grid", expected)
        assert store.stats()["gpu_live_bytes"] == expected.nbytes
        with store.acquire_device(handle):
            assert store.demote_to_host(handle) is False
        assert store.demote_to_host(handle) is True
        for f in list(store._retire_futures):
            f.result(3)
        assert store.stats()["gpu_live_bytes"] == 0
        assert store.stats()["ram_live_bytes"] == expected.nbytes
        with store.acquire_host(handle) as host_arr:
            np.testing.assert_array_equal(host_arr, expected)


def test_arena_tail_reserve_packs_normal_frames_and_admits_workspaces(tmp_path):
    backend = FakeBackend()
    backend.reserve_gpu_arena = lambda nbytes: None
    with make_store(tmp_path, gpu_budget_bytes=32 * 1024**3, reserve_gpu_arena=True, backend=backend) as big:
        assert big._arena_tail_reserve_bytes == 3 * 1024**3
    with make_store(tmp_path, gpu_budget_bytes=192, ram_budget_bytes=256) as store:
        store._arena_tail_reserve_bytes = 64
        f1 = device_frame(store, "f1", np.arange(16, dtype=np.float32))
        f2 = device_frame(store, "f2", np.arange(16, dtype=np.float32))
        store.complete_required(3)
        assert store.stats()["gpu_live_bytes"] == 128
        # Third 64B frame sees soft_limit = 192 - 64 = 128 and evicts f1 to RAM
        f3 = device_frame(store, "f3", np.arange(16, dtype=np.float32))
        store.complete_required(3)
        assert store.stats()["gpu_live_bytes"] == 128
        assert store.stats()["ram_live_bytes"] == 64
        # Workspace(64) uses allow_tail=True and enters the 64B tail without eviction
        with store.workspace(64, "tail_ws"):
            assert store.stats()["gpu_live_bytes"] == 192
            assert store.stats()["ram_live_bytes"] == 64
        _ = (f1, f2, f3)


def test_cold_ram_swap_spills_far_future_ram_page(tmp_path):
    arr1 = np.arange(16, dtype=np.float32)
    arr2 = np.arange(16, 32, dtype=np.float32)
    arr3 = np.arange(32, 48, dtype=np.float32)
    with make_store(tmp_path / "primary", gpu_budget_bytes=64, ram_budget_bytes=64) as store:
        h1 = device_frame(store, "s1", arr1)
        store.set_next_use(h1, 5 << 32)
        h2 = device_frame(store, "s2", arr2)
        store.set_next_use(h2, 1 << 32)
        for f in list(store._retire_futures):
            f.result(3)
        assert store._lookup(h1).host is not None
        # Evict s2 (hotter next_use=1<<32) -> swaps cold s1 (5<<32) from RAM to job temp disk.
        h3 = device_frame(store, "s3", arr3)
        for f in list(store._retire_futures):
            f.result(3)
        e1 = store._lookup(h1)
        e2 = store._lookup(h2)
        assert e2.host is not None
        assert e1.host is None and e1.backing is not None
        spill_file = e1.backing.path
        assert spill_file.is_relative_to(store.temp_root) and spill_file.exists()
        with store.acquire_host(h1) as restored:
            np.testing.assert_array_equal(restored, arr1)
        _ = h3
    assert not spill_file.exists()


def test_row_read_session_reuses_open_handle(tmp_path, monkeypatch):
    arr = np.arange(32, dtype=np.float32).reshape(8, 4)
    with make_store(tmp_path / "primary2", gpu_budget_bytes=256, ram_budget_bytes=256, transient_budget_bytes=64) as store:
        with store.reserve_disk_producer(FrameKey("dp", "v1", "f32"), FrameSpec.from_array(arr)) as prod:
            for y in range(0, 8, 2):
                prod.write_rows(y, arr[y:y + 2])
            handle = prod.publish()
        backing_path = store._lookup(handle).backing.path
        assert backing_path.is_relative_to(store.temp_root)

        open_calls = []
        orig_open = type(backing_path).open

        def counting_open(self, *args, **kwargs):
            if self == backing_path:
                open_calls.append(args[:1])
            return orig_open(self, *args, **kwargs)

        monkeypatch.setattr(type(backing_path), "open", counting_open)
        out = np.empty_like(arr)
        with store.row_read_session():
            for y in range(0, 8, 2):
                store.read_rows(handle, y, 2, out[y:y + 2])
        np.testing.assert_array_equal(out, arr)
        assert len(open_calls) == 1


def test_row_read_session_caller_exception_closes_handles_and_unpins_all(tmp_path):
    arrays = [np.arange(i * 16, (i + 1) * 16, dtype=np.float32).reshape(4, 4) for i in range(3)]
    with make_store(tmp_path, gpu_budget_bytes=256, ram_budget_bytes=256, transient_budget_bytes=64) as store:
        handles = []
        for idx, arr in enumerate(arrays):
            with store.reserve_disk_producer(FrameKey(f"exc-{idx}", "v1", "f32"), FrameSpec.from_array(arr)) as prod:
                prod.write_rows(0, arr)
                handles.append(prod.publish())
        cached_streams = []
        stripe = np.empty((2, 4), dtype=np.float32)
        with pytest.raises(RuntimeError, match="caller aborted mid-session"):
            with store.row_read_session():
                for h in handles:
                    store.read_rows(h, 0, 2, stripe)
                cached_streams = [item[2] for item in store._workers_local.row_streams.values()]
                assert len(cached_streams) == 3
                assert all(not s.closed for s in cached_streams)
                assert all(store._lookup(h).pins == 1 for h in handles)
                raise RuntimeError("caller aborted mid-session")
        assert getattr(store._workers_local, "row_streams", None) is None
        assert all(s.closed for s in cached_streams)
        assert all(store._lookup(h).pins == 0 for h in handles)


def test_row_read_session_detects_backing_change_between_tiles(tmp_path):
    arr = np.arange(32, dtype=np.float32).reshape(8, 4)
    with make_store(tmp_path, gpu_budget_bytes=256, ram_budget_bytes=256, transient_budget_bytes=64) as store:
        with store.reserve_disk_producer(FrameKey("mut", "v1", "f32"), FrameSpec.from_array(arr)) as prod:
            for y in range(0, 8, 2):
                prod.write_rows(y, arr[y:y + 2])
            handle = prod.publish()
        backing_path = store._lookup(handle).backing.path
        out = np.empty_like(arr)
        tile0_done = False
        tile1_done = False
        cached_stream = None
        with pytest.raises(FrameStoreError, match="backing changed"):
            with store.row_read_session():
                store.read_rows(handle, 0, 2, out[0:2])
                tile0_done = True
                cached_stream = store._workers_local.row_streams[handle._token][2]
                with backing_path.open("ab") as mutated:
                    mutated.write(b"x")
                store.read_rows(handle, 2, 2, out[2:4])
                tile1_done = True
        assert tile0_done and not tile1_done
        assert cached_stream is not None and cached_stream.closed
        assert store._lookup(handle).pins == 0


def test_row_read_session_caps_cached_handles_without_lru_eviction(tmp_path, monkeypatch):
    from glass.engine import wbpp_frame_store as fs_mod

    assert fs_mod.ROW_READ_SESSION_MAX_HANDLES == 512
    monkeypatch.setattr(fs_mod, "ROW_READ_SESSION_MAX_HANDLES", 4)
    arrays = [np.arange(i * 32, (i + 1) * 32, dtype=np.float32).reshape(8, 4) for i in range(7)]
    with make_store(tmp_path, gpu_budget_bytes=512, ram_budget_bytes=512, transient_budget_bytes=64) as store:
        handles = []
        backing_paths = {}
        for idx, arr in enumerate(arrays):
            with store.reserve_disk_producer(FrameKey(f"cap-{idx}", "v1", "f32"), FrameSpec.from_array(arr)) as prod:
                for y in range(0, 8, 2):
                    prod.write_rows(y, arr[y:y + 2])
                h = prod.publish()
                handles.append(h)
                backing_paths[store._lookup(h).backing.path] = idx

        open_counts = [0] * len(arrays)
        sample_path = next(iter(backing_paths))
        orig_open = type(sample_path).open

        def counting_open(self, *args, **kwargs):
            idx = backing_paths.get(self)
            if idx is not None and args and args[0] == "rb":
                open_counts[idx] += 1
            return orig_open(self, *args, **kwargs)

        monkeypatch.setattr(type(sample_path), "open", counting_open)
        outputs = [np.empty_like(arr) for arr in arrays]
        with store.row_read_session():
            for y in range(0, 8, 2):
                for idx, h in enumerate(handles):
                    store.read_rows(h, y, 2, outputs[idx][y:y + 2])
                assert len(store._workers_local.row_streams) == 4
                assert list(store._workers_local.row_streams.keys()) == [h._token for h in handles[:4]]

        for expected, got in zip(arrays, outputs):
            np.testing.assert_array_equal(got, expected)
        # First 4 handles cached once across 4 tiles; remaining 3 opened on each of the 4 tiles.
        assert open_counts == [1, 1, 1, 1, 4, 4, 4]
        assert all(store._lookup(h).pins == 0 for h in handles)
