"""Real CUDA transport beneath job-wide cache and asynchronous persistence."""
import gc
import hashlib
import importlib
import threading

import numpy as np
import pytest

from glass.engine.wbpp_frame_store import FrameKey, FrameSpec, FrameStore


@pytest.fixture
def transport():
    try:
        native = importlib.import_module('_glass_wbpp_native')
    except (ImportError, OSError):
        pytest.skip('optional WBPP CUDA module unavailable')
    if not getattr(native, 'cuda_device_tensor', False):
        pytest.skip('CUDA module requires device tensor rebuild')
    if not native.cuda_available():
        pytest.skip('NVIDIA CUDA device unavailable')
    context = native.create_job_transfer_context(pinned_slot_bytes=1024)
    yield context
    context.close()


def _array(index):
    result = (np.arange(29 * 47, dtype=np.float32) + index).reshape(29, 47)
    result.view(np.uint32).flat[:5] = [0x80000000, 0x7fc01234, 0x7f800000, 0xff800000, 1]
    return result


def _key(index, version='process'):
    return FrameKey(str(index), version, 'unmodified-f32')


def test_real_cuda_partial_residency_streams_without_full_ram_cache(transport, tmp_path):
    size = _array(0).nbytes
    store = FrameStore(gpu_budget_bytes=2 * size, ram_budget_bytes=0,
                       write_queue_bytes=3 * size, transient_budget_bytes=2048,
                       chunk_bytes=512, backend=transport, temp_root=tmp_path / 'owned')
    handles = []
    for i in range(5):
        path = tmp_path / f'original-{i}.npy'
        np.save(path, _array(i))
        handles.append(store.register_source(_key(i), path, FrameSpec((29, 47), np.float32)))
    try:
        store.prefetch_device(handles[:2])
        for i in (0, 1, 2, 3, 4, 0):
            with store.acquire_device(handles[i]) as tensor:
                actual = transport.download(tensor)
                np.testing.assert_array_equal(actual.view(np.uint32), _array(i).view(np.uint32))
            del tensor
        stats = store.stats()
        assert stats['gpu_peak_bytes'] <= 2 * size
        assert stats['ram_peak_bytes'] == 0
        assert stats['transient_peak_bytes'] <= 2048
        assert stats['bytes_temp_write'] == 0  # Clean originals are never rewritten.
        assert stats['bytes_h2d'] == stats['bytes_disk_read']
        assert stats['bytes_h2d'] >= 5 * size
        assert transport.info()['pinned_bytes'] == 4 * 1024
    finally:
        store.close(timeout=5)
    assert transport.info()['live_device_bytes'] == 0
    assert transport.info()['live_events'] == 0
    assert all((tmp_path / f'original-{i}.npy').exists() for i in range(5))


def test_next_device_producer_proceeds_while_two_checkpoint_writes_are_pending(transport, tmp_path, monkeypatch):
    size = _array(0).nbytes
    store = FrameStore(gpu_budget_bytes=5 * size, ram_budget_bytes=2 * size,
                       write_queue_bytes=3 * size, transient_budget_bytes=2048,
                       chunk_bytes=512, backend=transport, temp_root=tmp_path / 'owned')
    handles = [store.publish_host(_key(i), _array(i)) for i in range(2)]
    for handle in handles:
        with store.acquire_device(handle):
            pass
    gate, started = threading.Event(), threading.Event()
    original_write = store._write_npy
    def delayed(*args, **kwargs):
        started.set()
        assert gate.wait(5)
        return original_write(*args, **kwargs)
    monkeypatch.setattr(store, '_write_npy', delayed)
    tickets = [store.request_save(h, tmp_path / f'checkpoint-{i}.npy') for i, h in enumerate(handles)]
    try:
        assert started.wait(2)
        assert all(not ticket.future.done() for ticket in tickets)
        # This production/consumption is independent of durable file completion.
        with store.reserve_producer(_key(0, 'next-stage'), handles[0].spec) as reservation:
            with store.acquire_device(handles[0]) as source:
                output = transport.clone(source)
                next_handle = reservation.publish(output)
            del source, output
        with store.acquire_device(next_handle) as tensor:
            np.testing.assert_array_equal(transport.download(tensor).view(np.uint32), _array(0).view(np.uint32))
        del tensor
        assert all(not ticket.future.done() for ticket in tickets)
        store.discard(handles[0])  # Pending writer keeps its original version safe.
        gate.set()
        store.complete_required(timeout=5)
        for i, ticket in enumerate(tickets):
            result = ticket.result()
            np.testing.assert_array_equal(np.load(result.path).view(np.uint32), _array(i).view(np.uint32))
            assert result.byte_hash == hashlib.sha256(result.path.read_bytes()).hexdigest()
    finally:
        gate.set()
        store.close(timeout=5)
    assert transport.info()['live_device_bytes'] == 0
    assert transport.info()['live_events'] == 0


def test_failed_required_write_propagates_and_real_device_storage_is_retired(transport, tmp_path, monkeypatch):
    size = _array(0).nbytes
    store = FrameStore(gpu_budget_bytes=2 * size, ram_budget_bytes=size,
                       write_queue_bytes=size, backend=transport, temp_root=tmp_path / 'owned')
    handle = store.publish_host(_key(0), _array(0))
    with store.acquire_device(handle):
        pass
    def fail(*_, **__):
        raise OSError('controlled required-write failure')
    monkeypatch.setattr(store, '_write_npy', fail)
    ticket = store.request_save(handle, tmp_path / 'failed.npy')
    with pytest.raises(OSError, match='controlled'):
        ticket.result(timeout=3)
    with pytest.raises(Exception, match='background'):
        store.close(timeout=5)
    assert transport.info()['live_device_bytes'] == 0
    assert transport.info()['live_events'] == 0
    assert not (tmp_path / 'failed.npy').exists()


def test_store_rejects_same_gpu_tensor_from_another_job(transport, tmp_path):
    if not hasattr(transport, 'owns'):
        pytest.skip('CUDA module requires allocation-domain rebuild')
    native = importlib.import_module('_glass_wbpp_native')
    other = native.create_job_transfer_context(pinned_slot_bytes=512)
    store = FrameStore(gpu_budget_bytes=65536, ram_budget_bytes=65536,
                       write_queue_bytes=65536, backend=transport, temp_root=tmp_path / 'owned')
    tensor = other.upload(_array(0))
    try:
        assert not transport.owns(tensor)
        with pytest.raises(ValueError, match='different job'):
            store.publish_device(_key(0), tensor)
        assert store.stats()['gpu_live_bytes'] == 0
    finally:
        del tensor
        gc.collect()
        store.close(timeout=5)
        other.close()
