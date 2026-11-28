"""Archives share frame-save budgets, errors and pre-discard ownership."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import threading

import numpy as np
import pytest

from glass.engine.wbpp_frame_store import FrameStoreError
from glass.engine.wbpp_job_runtime import JobRuntime
from tests.test_wbpp_frame_store import device_frame, make_store


def writer_for(handle, gate=None, started=None):
    def writer(path, store):
        if started is not None:
            started.set()
        if gate is not None:
            assert gate.wait(4)
        digest = hashlib.sha256()
        with path.open('xb') as output:
            for _, chunk in store.iter_chunks(handle):
                output.write(chunk)
                digest.update(chunk)
        return dict(coefficients_path=str(path), sha256=digest.hexdigest())
    return writer


def test_export_owns_queued_handle_after_logical_discard_with_zero_ram(tmp_path):
    store = make_store(tmp_path / 'cache', ram_budget_bytes=0)
    image = np.arange(16, dtype=np.float32).reshape(4, 4)
    handle = device_frame(store, 'model', image)
    gate, started = threading.Event(), threading.Event()
    runtime = JobRuntime(store, output_dir=tmp_path / 'job')
    artifact = runtime.export([handle], tmp_path / 'coefficients.npz',
                              writer_for(handle, gate, started), {'producer': 'glass'})
    try:
        assert started.wait(2)
        runtime.discard(handle)
        with pytest.raises(FrameStoreError, match='discarded'):
            next(store.iter_chunks(handle))
        assert artifact['persistence'] == 'pending'
        assert store.stats()['queued_write_bytes'] == image.nbytes
        gate.set()
        runtime.complete_required(timeout=3)
        assert artifact['persistence'] == 'complete'
        assert (tmp_path / 'coefficients.npz').read_bytes() == image.tobytes()
        assert artifact['sha256'] == hashlib.sha256(image.tobytes()).hexdigest()
        assert store.stats()['ram_peak_bytes'] == 0
    finally:
        gate.set()
        runtime.close(timeout=4)


def test_image_and_export_share_one_byte_queue(tmp_path, monkeypatch):
    store = make_store(tmp_path / 'cache', write_queue_bytes=64)
    image = np.ones((4, 4), np.float32)
    handle = device_frame(store, 'image-and-model', image)
    gate, started = threading.Event(), threading.Event()
    original_write = store._write_npy
    def delayed(*args, **kwargs):
        started.set()
        assert gate.wait(4)
        return original_write(*args, **kwargs)
    monkeypatch.setattr(store, '_write_npy', delayed)
    store.request_save(handle, tmp_path / 'image.npy')
    try:
        assert started.wait(2)
        with ThreadPoolExecutor(max_workers=1) as pool:
            queued = pool.submit(store.request_export, [handle], tmp_path / 'model.npz', writer_for(handle))
            assert not queued.done()
            gate.set()
            ticket = queued.result(3)
            ticket.result(3)
        store.complete_required(timeout=3)
        assert store.stats()['peak_queued_write_bytes'] == 64
    finally:
        gate.set()
        store.close(timeout=4)


def test_export_failure_propagates_and_does_not_claim_completion(tmp_path):
    store = make_store(tmp_path / 'cache')
    handle = device_frame(store, 'failed-model', np.ones((2, 4), np.float32))
    def fail(*_):
        raise OSError('controlled archive failure')
    ticket = store.request_export([handle], tmp_path / 'bad.npz', fail)
    with pytest.raises(OSError, match='controlled'):
        ticket.result(3)
    with pytest.raises(FrameStoreError, match='background'):
        store.close(timeout=3)
    assert store.stats()['closed']
    assert not (tmp_path / 'bad.npz').exists()


def test_export_rejects_existing_and_duplicate_handles_and_npy_alias(tmp_path):
    with make_store(tmp_path / 'cache') as store:
        handle = device_frame(store, 'model', np.ones((2, 4), np.float32))
        existing = tmp_path / 'user.npz'
        existing.write_bytes(b'original user data')
        with pytest.raises(FrameStoreError, match='exists'):
            store.request_export([handle], existing, writer_for(handle))
        with pytest.raises(ValueError, match='unique'):
            store.request_export([handle, handle], tmp_path / 'model.npz', writer_for(handle))
        with pytest.raises(ValueError, match='request_save'):
            store.request_export([handle], tmp_path / 'model.npy', writer_for(handle))
        assert existing.read_bytes() == b'original user data'
