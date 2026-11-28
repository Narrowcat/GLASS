"""Recovery waits for actual retirement and cannot replay accumulators."""
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import numpy as np
import pytest

from glass.engine import wbpp_frame_store as frame_store_module
from glass.engine.wbpp_frame_store import FrameKey, FrameSpec
from glass.engine.wbpp_job_runtime import DeviceProduction, JobRuntime
from tests.test_wbpp_frame_store import FakeBackend, device_frame, make_store, eventually


def test_reclaim_waits_for_consumers_and_coalesces_more_than_one_frame(tmp_path):
    backend = FakeBackend()
    with make_store(tmp_path, backend=backend, gpu_budget_bytes=128, ram_budget_bytes=256) as store:
        image = np.arange(8, dtype=np.float32)
        frames = [device_frame(store, str(i), image + i) for i in range(3)]
        a, b, protected = [store._lookup(h).device for h in frames]
        gate = a.consumer_gate = threading.Event()
        def info():
            return {'gpu_arena': {'budget_bytes': 128, 'poisoned': False,
                'largest_free_bytes': 64 if a.synchronized.is_set() and b.synchronized.is_set() else 32}}
        backend.info = info
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(store.reclaim_gpu_contiguous, 64, protected=(frames[2],))
            eventually(lambda: store.budget_info()['gpu_pending_retirement_bytes'] == 32)
            assert not task.done() and store.budget_info()['gpu_live_bytes'] == 96
            gate.set()
            assert task.result(3) is True
        assert store.budget_info()['gpu_live_bytes'] == 32
        assert not protected.synchronized.is_set()
        for i in (0, 1):
            with store.acquire_host(frames[i]) as restored:
                np.testing.assert_array_equal(restored, image + i)


def test_speculative_allocation_failure_defers_and_refunds_without_poisoning_job(tmp_path):
    backend = FakeBackend()
    with make_store(tmp_path, backend=backend) as store:
        handle = store.publish_host(FrameKey('raw', 0, 'test'), np.zeros(8, np.float32))
        backend.fail_allocate = True
        assert store.prefetch_device([handle], speculative=True)[0].result(3) is None
        assert store.budget_info()['gpu_live_bytes'] == 0
        backend.fail_allocate = False
        with store.acquire_device(handle) as tensor:
            assert tensor.nbytes == 32


@pytest.mark.parametrize('enabled,message,expected_calls', [
    (True, 'fixed_gpu_arena_exhausted: fragmented', 2),
    (False, 'fixed_gpu_arena_exhausted: fragmented', 1),
    (True, 'unrelated host allocation failed', 1)])
def test_only_explicit_fresh_output_stages_retry(tmp_path, monkeypatch, enabled, message, expected_calls):
    store = make_store(tmp_path, gpu_budget_bytes=512)
    runtime = JobRuntime(store, output_dir=tmp_path / 'job')
    image = np.arange(8, dtype=np.float32)
    source = store.publish_host(FrameKey('raw', 0, 'test'), image)
    target = FrameKey('output', 0, 'test')
    calls, reclaims = [], []
    def reclaim(nbytes, *, protected, force_one=False):
        assert force_one
        reclaims.append((nbytes, protected))
        # The first attempt is unpublished and has left all reservations.
        assert target not in store._catalog and store.budget_info()['gpu_producer_bytes'] == 0
        return True
    monkeypatch.setattr(store, 'reclaim_gpu_contiguous', reclaim)
    def producer(images, backend):
        calls.append(1)
        if len(calls) == 1:
            raise MemoryError(message)
        tensor = backend.allocate(images['input'].shape, images['input'].dtype)
        tensor.bytes[:] = images['input'].bytes
        backend.publish_upload(tensor)
        return DeviceProduction({'pixels': tensor})
    try:
        if expected_calls == 2:
            outputs, _ = runtime.produce('fresh', {'input': source}, {'pixels': (target, FrameSpec.from_array(image))},
                producer, reclaim_output_on_pressure=enabled)
            with store.acquire_host(outputs['pixels']) as result:
                np.testing.assert_array_equal(result, image)
            assert reclaims == [(32, (source,))]
        else:
            with pytest.raises(MemoryError, match=message.split(':')[0]):
                runtime.produce('accumulator', {'input': source}, {'pixels': (target, FrameSpec.from_array(image))},
                    producer, reclaim_output_on_pressure=enabled)
            assert not reclaims and target not in store._catalog
        assert len(calls) == expected_calls
    finally:
        runtime.close()


def test_replay_reclaims_the_reported_scratch_size_not_only_output_size(tmp_path, monkeypatch):
    store = make_store(tmp_path, gpu_budget_bytes=512)
    runtime = JobRuntime(store, output_dir=tmp_path / 'job')
    image = np.arange(8, dtype=np.float32)
    source = store.publish_host(FrameKey('raw', 0, 'test'), image)
    calls = []
    def reclaim(nbytes, **kw):
        assert nbytes == 64 and kw['force_one'] and kw['protected'] == (source,)
        return True
    monkeypatch.setattr(store, 'reclaim_gpu_contiguous', reclaim)
    def producer(images, backend):
        calls.append(1)
        if len(calls) == 1:
            raise MemoryError('fixed_gpu_arena_exhausted: requested=64 available=100 largest=63')
        tensor = backend.allocate(image.shape, image.dtype)
        tensor.bytes[:] = images['input'].bytes
        backend.publish_upload(tensor)
        return DeviceProduction({'pixels': tensor})
    try:
        outputs, _ = runtime.produce('new_master_workspace', {'input': source},
            {'pixels': (FrameKey('output', 0, 'test'), FrameSpec.from_array(image))}, producer,
            reclaim_output_on_pressure=True)
        assert len(calls) == 2
        with store.acquire_host(outputs['pixels']) as result:
            np.testing.assert_array_equal(result, image)
    finally:
        runtime.close()


def test_drain_idle_reclaims_all_cache_even_when_one_hole_is_large_enough(tmp_path):
    backend = FakeBackend()
    with make_store(tmp_path, backend=backend, gpu_budget_bytes=128, ram_budget_bytes=256) as store:
        image = np.arange(8, dtype=np.float32)
        frames = [device_frame(store, str(i), image + i) for i in range(3)]
        protected = store._lookup(frames[2]).device
        backend.info = lambda: {'gpu_arena': {'budget_bytes': 128, 'poisoned': False,
                                             'largest_free_bytes': 32}}
        assert store.reclaim_gpu_contiguous(32, protected=(frames[2],),
                                             force_one=True, drain_idle=True)
        assert store.budget_info()['gpu_live_bytes'] == 32
        assert store._lookup(frames[2]).device is protected
        assert not store.reclaim_gpu_contiguous(32, protected=(frames[2],), drain_idle=True)
        for i in (0, 1):
            with store.acquire_host(frames[i]) as restored:
                np.testing.assert_array_equal(restored, image + i)


def test_refragmented_private_scratch_drains_idle_before_final_fresh_attempt(tmp_path, monkeypatch):
    store = make_store(tmp_path, gpu_budget_bytes=512)
    runtime = JobRuntime(store, output_dir=tmp_path / 'job')
    image = np.arange(8, dtype=np.float32)
    source = store.publish_host(FrameKey('raw', 0, 'test'), image)
    target = FrameKey('new_master', 0, 'test')
    modes, calls = [], []
    def reclaim(nbytes, **options):
        assert nbytes == 64 and options['protected'] == (source,) and options['force_one']
        assert target not in store._catalog and store.budget_info()['gpu_producer_bytes'] == 0
        modes.append(options.get('drain_idle', False))
        return True
    monkeypatch.setattr(store, 'reclaim_gpu_contiguous', reclaim)
    def producer(images, backend):
        calls.append(1)
        if len(calls) < 3:
            raise MemoryError('fixed_gpu_arena_exhausted: requested=64 available=100 largest=63')
        tensor = backend.allocate(image.shape, image.dtype)
        tensor.bytes[:] = images['input'].bytes
        backend.publish_upload(tensor)
        return DeviceProduction({'pixels': tensor})
    try:
        outputs, _ = runtime.produce('fresh_master', {'input': source},
            {'pixels': (target, FrameSpec.from_array(image))}, producer, reclaim_output_on_pressure=True)
        assert len(calls) == 3 and modes == [False, True]
        with store.acquire_host(outputs['pixels']) as result:
            np.testing.assert_array_equal(result, image)
    finally:
        runtime.close()


def test_pressure_replay_is_bounded_even_if_cache_keeps_reappearing(tmp_path, monkeypatch):
    store = make_store(tmp_path, gpu_budget_bytes=512)
    runtime = JobRuntime(store, output_dir=tmp_path / 'job')
    image = np.arange(8, dtype=np.float32)
    source = store.publish_host(FrameKey('raw', 0, 'test'), image)
    target = FrameKey('new_master', 0, 'test')
    calls = []
    monkeypatch.setattr(store, 'reclaim_gpu_contiguous', lambda *args, **kw: True)
    def producer(images, backend):
        calls.append(1)
        raise MemoryError('fixed_gpu_arena_exhausted: requested=64 available=100 largest=63')
    try:
        with pytest.raises(MemoryError, match='fixed_gpu_arena_exhausted'):
            runtime.produce('fresh_master', {'input': source}, {'pixels': (target, FrameSpec.from_array(image))},
                            producer, reclaim_output_on_pressure=True)
        assert len(calls) == 3 and target not in store._catalog
        assert store.budget_info()['gpu_producer_bytes'] == 0
    finally:
        runtime.close()


def test_reclaim_waits_for_cache_frames_pinned_by_pending_saves(tmp_path):
    # Ti-quota masters: every idle-looking master map was still queued for its
    # checkpoint, so the first reclaim found nothing and the job failed.
    backend = FakeBackend()
    with make_store(tmp_path, backend=backend, gpu_budget_bytes=128, ram_budget_bytes=256) as store:
        image = np.arange(8, dtype=np.float32)
        frames = [device_frame(store, str(i), image + i) for i in range(2)]
        saved = store._lookup(frames[0])
        with store._cv:
            saved.pins += 1
        backend.info = lambda: {'gpu_arena': {'budget_bytes': 128, 'poisoned': False,
            'largest_free_bytes': 64 if saved.device is None else 32}}
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(store.reclaim_gpu_contiguous, 64, protected=(frames[1],), force_one=True)
            with pytest.raises(AssertionError, match='timed out'):
                eventually(task.done, timeout=.3)
            with store._cv:
                saved.pins -= 1
                store._cv.notify_all()
            assert task.result(5) is True
        assert saved.device is None
        with store.acquire_host(frames[0]) as restored:
            np.testing.assert_array_equal(restored, image)


def test_reclaim_wait_for_pinned_frames_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(frame_store_module, 'RECLAIM_BUSY_WAIT_SECONDS', .2)
    backend = FakeBackend()
    with make_store(tmp_path, backend=backend, gpu_budget_bytes=128, ram_budget_bytes=256) as store:
        image = np.arange(8, dtype=np.float32)
        frames = [device_frame(store, str(i), image + i) for i in range(2)]
        pinned = store._lookup(frames[0])
        with store._cv:
            pinned.pins += 1
        backend.info = lambda: {'gpu_arena': {'budget_bytes': 128, 'poisoned': False, 'largest_free_bytes': 32}}
        started = time.monotonic()
        assert store.reclaim_gpu_contiguous(64, protected=(frames[1],), force_one=True) is False
        assert .2 <= time.monotonic() - started < 3
        assert pinned.device is not None
        with store._cv:
            pinned.pins -= 1
