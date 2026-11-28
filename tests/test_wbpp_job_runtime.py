"""Cross-stage scheduling and durable-success boundaries under fault injection."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import threading

import numpy as np
import pytest

from glass.engine.wbpp_frame_store import FrameKey, FrameSpec
from glass.engine.wbpp_job_runtime import DeviceProduction, JobRuntime, RuntimeBudget
from tests.test_wbpp_frame_store import make_store


def key(version):
    return FrameKey('same-raw-source', version, 'process-f32-unclipped')


def clone(borrowed, backend):
    source = borrowed['input']
    tensor = backend.allocate(source.shape, source.dtype)
    tensor.bytes[:] = source.bytes
    backend.publish_upload(tensor)
    return DeviceProduction({'pixels': tensor}, {'algorithm': 'unchanged-test-producer'})


def test_cross_stage_handle_chain_does_not_wait_for_checkpoint_or_reload(tmp_path, monkeypatch):
    store = make_store(tmp_path / 'cache', gpu_budget_bytes=2048, ram_budget_bytes=256,
                       write_queue_bytes=1024)
    image = np.arange(16, dtype=np.float32).reshape(4, 4)
    handle = store.publish_host(key('raw'), image)
    spec = FrameSpec.from_array(image)
    started, gate = threading.Event(), threading.Event()
    writer = store._write_npy
    def slow_write(*args, **kwargs):
        started.set()
        assert gate.wait(4)
        return writer(*args, **kwargs)
    monkeypatch.setattr(store, '_write_npy', slow_write)
    runtime = JobRuntime(store, output_dir=tmp_path / 'job')
    try:
        products, _ = runtime.produce('calibration', {'input': handle},
                                      {'pixels': (key('calibrated'), spec)}, clone, scratch_bytes=64)
        artifact = runtime.checkpoint(products['pixels'], tmp_path / 'cal.npy')
        assert started.wait(2)
        assert artifact['persistence'] == 'pending'
        # A different phase consumes the result while its saver is blocked.
        next_products, _ = runtime.produce('next-phase', {'input': products['pixels']},
                                           {'pixels': (key('next'), spec)}, clone, scratch_bytes=64)
        runtime.discard(products['pixels'])
        assert store.status(next_products['pixels'])['device_resident']
        assert store.stats()['bytes_h2d'] == image.nbytes
        assert not (tmp_path / 'cal.npy').exists()
        gate.set()
        runtime.complete_required(timeout=3)
        assert artifact['persistence'] == 'complete'
        assert artifact['sha256'] == hashlib.sha256((tmp_path / 'cal.npy').read_bytes()).hexdigest()
        np.testing.assert_array_equal(np.load(tmp_path / 'cal.npy'), image)
    finally:
        gate.set()
        runtime.close(timeout=4)
    records = [json.loads(row) for row in (tmp_path / 'job/scheduler_events.jsonl').read_text().splitlines()]
    assert [r['stage'] for r in records if r['event'] == 'compute_published'] == ['calibration', 'next-phase']


def test_required_write_failure_closes_resources_and_never_reports_durable_success(tmp_path, monkeypatch):
    store = make_store(tmp_path / 'cache')
    runtime = JobRuntime(store, output_dir=tmp_path / 'job')
    handle = store.publish_host(key('calibrated'), np.ones((2, 4), np.float32))
    def fail(*_, **__):
        raise OSError('deliberate checkpoint failure')
    monkeypatch.setattr(store, '_write_npy', fail)
    artifact = runtime.checkpoint(handle, tmp_path / 'cal.npy')
    with pytest.raises(OSError, match='deliberate'):
        runtime.close(timeout=3)
    assert artifact['persistence'] == 'pending'
    assert store.stats()['closed']
    assert not (tmp_path / 'cal.npy').exists()


def test_compute_owner_is_single_thread_while_io_threads_are_independent(tmp_path):
    with make_store(tmp_path / 'cache') as store:
        runtime = JobRuntime(store, output_dir=tmp_path / 'job')
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(RuntimeError, match='one thread'):
                pool.submit(runtime.prefetch, []).result()
        runtime.close(timeout=3)


def test_pending_workspace_is_not_charged_twice_in_operator_headroom(tmp_path):
    from glass.engine.wbpp_job_runtime import operator_gpu_headroom, operator_payload_budget
    started, release = threading.Event(), threading.Event()
    class PendingCompletion:
        def synchronize(self):
            started.set()
            assert release.wait(4)
    store = make_store(tmp_path / 'pending-budget', gpu_budget_bytes=4096, ram_budget_bytes=1024)
    try:
        with store.workspace(3072, label='completed-compute-pending-retirement') as workspace:
            workspace.track(PendingCompletion())
        assert started.wait(2)
        info = store.budget_info()
        assert info['gpu_workspace_bytes'] == info['gpu_pending_workspace_bytes'] == 3072
        assert info['gpu_pending_retirement_bytes'] == 3072
        assert operator_gpu_headroom(store) == 1024
        assert operator_payload_budget(store, 100, 16) == 256
    finally:
        release.set()
        store.close(timeout=3)


def test_producer_may_not_hide_device_owners_in_detail(tmp_path):
    store = make_store(tmp_path / 'cache')
    runtime = JobRuntime(store, output_dir=tmp_path / 'job')
    image = np.ones((2, 4), np.float32)
    handle = store.publish_host(key('raw'), image)
    def invalid(borrowed, backend):
        result = clone(borrowed, backend)
        result.detail = {'hidden_alias': result.tensors['pixels']}
        return result
    try:
        with pytest.raises(TypeError, match='FrameHandles'):
            runtime.produce('invalid', {'input': handle},
                            {'pixels': (key('invalid'), handle.spec)}, invalid)
    finally:
        runtime.close(timeout=3)


def test_global_budget_reserves_headroom_without_changing_stage_cache_options():
    plan = RuntimeBudget.from_capacity(96*1024**3, 48*1024**3)
    assert plan.gpu_bytes == 94*1024**3
    assert plan.ram_bytes < 32*1024**3
    assert plan.write_queue_bytes == 8*1024**3
    assert plan.transient_bytes == 64*1024**2
    assert RuntimeBudget.from_capacity(100, 200, gpu_limit=20, ram_limit=30, safety_bytes=0).gpu_bytes == 20
    with pytest.raises(ValueError, match='nonnegative integer'):
        RuntimeBudget.from_capacity(True, 200)
