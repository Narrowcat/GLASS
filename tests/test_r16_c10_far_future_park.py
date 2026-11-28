"""CPU unit and concurrency tests for R16 c10: FrameStore.park and far_future_writeback."""
from __future__ import annotations

from contextlib import contextmanager
import errno
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from glass import wbpp_independent_contract as contract, wbpp_independent_store as assembly
from glass.api import GlassAPIError
import glass.engine.wbpp_frame_store as fs_mod
from glass.engine.wbpp_frame_store import FrameKey, FrameSpec, FrameStore, FrameStoreError
from glass.engine.wbpp_job_runtime import JobRuntime
from tests.test_r16_c9_whole_download import _WholeDownloadFakeBackend
from tests.test_wbpp_independent_store import prepared, science  # noqa: F401


def _publish_dev(store: FrameStore, backend: _WholeDownloadFakeBackend, sid: str, array: np.ndarray, ver=1):
    t = backend.allocate(array.shape, array.dtype)
    t.array[:] = array
    t.published = True
    return store.publish_device(FrameKey(sid, ver, "f32"), t)


def _wait_until(predicate, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    assert predicate(), "timed out waiting for background condition"


@contextmanager
def _pin_on_other_thread(store: FrameStore, handle):
    pinned = threading.Event()
    release = threading.Event()
    err = []

    def holder():
        try:
            with store.acquire_device(handle):
                pinned.set()
                release.wait(timeout=10.0)
        except BaseException as exc:
            err.append(exc)
            pinned.set()

    t = threading.Thread(target=holder)
    t.start()
    assert pinned.wait(timeout=5.0)
    if err:
        t.join(timeout=5.0)
        raise err[0]
    try:
        yield
    finally:
        release.set()
        t.join(timeout=5.0)
        if err:
            raise err[0]


# --- Store-level Invariants I1.1 - I1.10 ---


def test_i1_1_parked_frame_with_backing_skips_spill_to_ram_but_allows_explicit_host(tmp_path):
    """I1.1: Once backed, _spill(from_device=True) never copies a parked frame into RAM;
    explicit acquire_host or host speculative prefetch remains allowed."""
    img = np.arange(256, dtype=np.float32).reshape(16, 16)
    backend = _WholeDownloadFakeBackend()
    with FrameStore(
        gpu_budget_bytes=img.nbytes * 2,
        ram_budget_bytes=img.nbytes * 4,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=1024,
        backend=backend,
        temp_root=tmp_path / "i1_1",
    ) as store:
        h = _publish_dev(store, backend, "a", img)
        # Hold a device pin on another thread during park so _park_done establishes backing without retiring device yet
        with _pin_on_other_thread(store, h):
            assert store.park(h) == "queued"
            _wait_until(lambda: store.status(h)["persisted"] and store.stats()["park_inflight_bytes"] == 0)
            assert store.status(h)["device_resident"]
            assert not store.status(h)["host_resident"]

        # Now evict from device via demote_to_host (calls _spill(from_device=True) + _retire):
        # Because entry.parked and entry.backing is not None, it MUST NOT copy into RAM!
        assert store.demote_to_host(h)
        _wait_until(lambda: not store.status(h)["device_resident"])
        st = store.status(h)
        assert st["persisted"] is True
        assert st["host_resident"] is False
        assert store.stats()["ram_live_bytes"] == 0
        assert store.stats()["tier_timing"]["spill_ram"]["count"] == 0

        # Explicit host prefetch and acquire_host are still allowed:
        futs = store.prefetch_device([h], speculative=True, tier="host")
        futs[0].result(timeout=5)
        assert store.status(h)["host_resident"] is True
        with store.acquire_host(h) as arr:
            np.testing.assert_array_equal(arr.view(np.uint8), img.view(np.uint8))


def test_i1_2_park_releases_only_when_backed_and_unpinned_and_handles_backed_or_noop(tmp_path):
    """I1.2: Release device/host only when backing exists and no pin/producer/loading/retiring/discarded."""
    img = np.arange(256, dtype=np.float32).reshape(16, 16)
    backend = _WholeDownloadFakeBackend()
    with FrameStore(
        gpu_budget_bytes=65536,
        ram_budget_bytes=65536,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=1024,
        backend=backend,
        temp_root=tmp_path / "i1_2",
    ) as store:
        # 1) Unpinned device frame -> queued -> writes temp npy -> retires device slice automatically
        h1 = _publish_dev(store, backend, "f1", img)
        assert store.park(h1) == "queued"
        assert store.park(h1) == "noop"
        _wait_until(lambda: not store.status(h1)["device_resident"] and store.stats()["park_released"] == 1)
        assert store.status(h1)["persisted"] is True
        assert store.status(h1)["host_resident"] is False

        # 2) Already-backed frame (source registered on disk + hydrated onto device & host) -> returns "backed"
        src_path = tmp_path / "src.npy"
        np.save(src_path, img)
        h2 = store.register_source(FrameKey("f2", 1, "f32"), src_path, FrameSpec(img.shape, img.dtype))
        with store.acquire_device(h2):
            pass
        with store.acquire_host(h2):
            pass
        assert store.status(h2)["device_resident"] and store.status(h2)["host_resident"]
        before_temp = store.stats()["bytes_temp_write"]
        assert store.park(h2) == "backed"
        _wait_until(lambda: not store.status(h2)["device_resident"])
        assert not store.status(h2)["host_resident"]
        assert store.stats()["bytes_temp_write"] == before_temp  # no extra disk write!
        assert store.stats()["park_released"] == 2

        # 3) Pinned on another thread during write completion -> does NOT release while pinned
        h3 = _publish_dev(store, backend, "f3", img)
        with _pin_on_other_thread(store, h3):
            assert store.park(h3) == "queued"
            _wait_until(lambda: store.status(h3)["persisted"] and store.stats()["park_inflight_bytes"] == 0)
            assert store.status(h3)["device_resident"]
            assert store.stats()["park_released"] == 2


def test_i1_3_park_inflight_bytes_returns_to_zero_on_completion_and_close(tmp_path):
    """I1.3: _park_inflight_bytes returns to 0 after writebacks complete and is asserted in close()."""
    img = np.arange(512, dtype=np.float32).reshape(16, 32)
    backend = _WholeDownloadFakeBackend()
    store = FrameStore(
        gpu_budget_bytes=65536,
        ram_budget_bytes=65536,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=1024,
        backend=backend,
        temp_root=tmp_path / "i1_3",
    )
    handles = [_publish_dev(store, backend, f"s{i}", img + i) for i in range(4)]
    outcomes = [store.park(h) for h in handles]
    assert set(outcomes) <= {"queued", "deferred"}
    assert outcomes[0] == "queued"
    _wait_until(lambda: store.stats()["park_inflight_bytes"] == 0 and store.stats()["park_pending_count"] == 0)
    store.close()
    st = store.stats()
    assert st["park_inflight_bytes"] == 0
    assert st["park_pending_count"] == 0
    assert st["parked_count"] == 4
    assert st["park_released"] == 4
    assert st["parked_bytes"] == 4 * img.nbytes


def test_i1_4_deadlock_safety_under_tiny_gpu_budget_and_lease_prohibition(monkeypatch, tmp_path):
    """I1.4: Under tiny GPU budget with writer blocked on Event, compute eviction skips pinned parked
    frame (evicting alternate candidate or waiting cleanly without deadlock), then finishes when Event opens."""
    img = np.arange(256, dtype=np.float32).reshape(16, 16)  # 1024 bytes
    backend = _WholeDownloadFakeBackend()
    gate = threading.Event()
    writer_entered = threading.Event()

    with FrameStore(
        gpu_budget_bytes=img.nbytes * 2,  # holds at most 2 frames on GPU
        ram_budget_bytes=img.nbytes * 4,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=512,
        backend=backend,
        writer_workers=1,
        temp_root=tmp_path / "i1_4",
    ) as store:
        h_parked = _publish_dev(store, backend, "p0", img)

        # Calling park() inside acquire_device, workspace, or reserve_producer must fail immediately (I1.4)
        with store.acquire_device(h_parked):
            with pytest.raises(FrameStoreError, match="holding frame or workspace leases"):
                store.park(h_parked)
        with store.workspace(128, label="ws"):
            with pytest.raises(FrameStoreError, match="holding frame or workspace leases"):
                store.park(h_parked)
        with store.reserve_producer(FrameKey("tmp_prod", 1, "f32"), FrameSpec(img.shape, img.dtype), device=False):
            with pytest.raises(FrameStoreError, match="holding a producer reservation"):
                store.park(h_parked)

        # Ensure both h_parked and h_other are resident on the 2-frame GPU budget before parking h_parked
        with store.acquire_device(h_parked):
            pass
        h_other = _publish_dev(store, backend, "p1", img + 1)
        assert store.status(h_parked)["device_resident"]
        assert store.status(h_other)["device_resident"]

        orig_write_npy = store._write_npy

        def gated_write_npy(entry, path, **kw):
            writer_entered.set()
            assert gate.wait(timeout=5.0), "test gate timed out"
            return orig_write_npy(entry, path, **kw)

        monkeypatch.setattr(store, "_write_npy", gated_write_npy)
        try:
            assert store.park(h_parked) == "queued"
            assert writer_entered.wait(timeout=5.0)

            # Case A: Allocating 1 new frame while GPU has [h_parked (pinned by writer), h_other (unpinned)]
            # Eviction skips h_parked and evicts h_other immediately without blocking on writer!
            h_new1 = _publish_dev(store, backend, "p2", img + 2)
            assert not store.status(h_other)["device_resident"]
            assert store.status(h_new1)["device_resident"]

            # Case B: Evict h_new1 for c0, hold pin on c0, then reserve c1 so ONLY h_parked can free space!
            done_alloc = threading.Event()
            alloc_err = []

            def compute_worker():
                try:
                    with store.reserve_producer(FrameKey("c0", 1, "f32"), FrameSpec(img.shape, img.dtype)) as r0:
                        t0 = backend.allocate(img.shape, img.dtype)
                        t0.array[:] = img
                        t0.published = True
                        h_c0 = r0.publish(t0)
                    with store.acquire_device(h_c0):
                        with store.reserve_producer(FrameKey("c1", 1, "f32"), FrameSpec(img.shape, img.dtype)) as r1:
                            t1 = backend.allocate(img.shape, img.dtype)
                            t1.array[:] = img
                            t1.published = True
                            r1.publish(t1)
                except BaseException as exc:
                    alloc_err.append(exc)
                finally:
                    done_alloc.set()

            th = threading.Thread(target=compute_worker)
            th.start()
            # Give compute_worker a moment to evict h_new1, publish c0, pin c0, and block waiting for h_parked
            time.sleep(0.05)
            assert not done_alloc.is_set()

            # Release writer gate -> h_parked finishes writeback, drops pin, retires device -> compute_worker completes!
            gate.set()
            th.join(timeout=5.0)
            assert done_alloc.is_set()
            assert not alloc_err
            _wait_until(lambda: all(store.status(h)["leases"] == 0 for h in (h_parked, h_other, h_new1)))
        finally:
            gate.set()


def test_park_nonblocking_defers_when_inflight_reaches_limit(monkeypatch, tmp_path):
    """c10c (1): With writer gated on Event and limit=1 frame, parking 3 frames immediately returns
    ['queued', 'deferred', 'deferred'] without blocking caller; releasing gate writes & releases all 3."""
    img = np.arange(256, dtype=np.float32).reshape(16, 16)  # 1024 B; gpu_budget // 16 < 1024 -> limit = 1024 B (1 frame)
    backend = _WholeDownloadFakeBackend()
    gate = threading.Event()
    first_started = threading.Event()

    with FrameStore(
        gpu_budget_bytes=img.nbytes * 4,  # 4096 // 16 = 256 -> limit = max(1024, 256) = 1024 B (1 frame!)
        ram_budget_bytes=65536,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=512,
        backend=backend,
        writer_workers=1,
        temp_root=tmp_path / "bp_deferred",
    ) as store:
        h0 = _publish_dev(store, backend, "b0", img)
        h1 = _publish_dev(store, backend, "b1", img + 1)
        h2 = _publish_dev(store, backend, "b2", img + 2)

        orig_write_npy = store._write_npy

        def gated_write(entry, path, **kw):
            if entry.handle is h0:
                first_started.set()
                assert gate.wait(timeout=5.0)
            return orig_write_npy(entry, path, **kw)

        monkeypatch.setattr(store, "_write_npy", gated_write)
        try:
            outcomes = [store.park(h0), store.park(h1), store.park(h2)]
            assert outcomes == ["queued", "deferred", "deferred"]
            assert first_started.wait(timeout=5.0)

            # Deferred frames must NOT be pinned while waiting in _park_pending
            assert store.status(h0)["leases"] == 1
            assert store.status(h1)["leases"] == 0
            assert store.status(h2)["leases"] == 0
            assert store.park(h1) == "noop"

            st_mid = store.stats()
            assert st_mid["park_inflight_bytes"] == img.nbytes
            assert st_mid["park_deferred"] == 2
            assert st_mid["park_pending_peak"] == 2
            assert st_mid["park_pending_count"] == 2

            gate.set()
            _wait_until(
                lambda: store.stats()["park_released"] == 3
                and store.stats()["park_inflight_bytes"] == 0
                and store.stats()["park_pending_count"] == 0
            )
            st_end = store.stats()
            assert st_end["last_park_release_utc"] and st_end["last_park_release_utc"].endswith("Z")
            for h, expected in ((h0, img), (h1, img + 1), (h2, img + 2)):
                assert store.status(h)["persisted"] is True
                assert store.status(h)["device_resident"] is False
                assert store.status(h)["host_resident"] is False
                with store.acquire_host(h) as arr:
                    np.testing.assert_array_equal(arr.view(np.uint8), expected.view(np.uint8))
        finally:
            gate.set()


def test_park_pending_evicted_before_submission_ram_and_disk(monkeypatch, tmp_path):
    """c10c (2): Unpinned pending frame evicted before pump spills to RAM, then pump writes from host and
    frees RAM (_ram_used returns to 0); with ram_budget=0, disk spill gives it backing so pump treats it as 'backed'."""
    img = np.arange(256, dtype=np.float32).reshape(16, 16)  # 1024 B
    backend = _WholeDownloadFakeBackend()

    # Subcase A: Evicted to RAM -> pumped from host -> RAM freed back to 0
    gate_a = threading.Event()
    started_a = threading.Event()
    with FrameStore(
        gpu_budget_bytes=img.nbytes * 2,  # holds 2 frames on GPU; limit = 1024 B (1 frame)
        ram_budget_bytes=img.nbytes * 4,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=512,
        backend=backend,
        writer_workers=1,
        temp_root=tmp_path / "pending_evict_ram",
    ) as store:
        h0 = _publish_dev(store, backend, "r0", img)
        h1 = _publish_dev(store, backend, "r1", img + 1)
        orig_write = store._write_npy

        def block_h0(entry, path, **kw):
            if entry.handle is h0:
                started_a.set()
                assert gate_a.wait(timeout=5.0)
            return orig_write(entry, path, **kw)

        monkeypatch.setattr(store, "_write_npy", block_h0)
        try:
            assert store.park(h0) == "queued"
            assert store.park(h1) == "deferred"
            assert started_a.wait(timeout=5.0)

            # Publishing h2 on a 2-frame GPU budget while h0 is writer-pinned evicts unpinned pending h1 to RAM!
            h2 = _publish_dev(store, backend, "r2", img + 2)
            _wait_until(lambda: not store.status(h1)["device_resident"])
            assert store.status(h1)["host_resident"] is True
            assert store.stats()["ram_live_bytes"] == img.nbytes
            assert store.stats()["park_pending_count"] == 1
            assert store.status(h2)["device_resident"] is True

            gate_a.set()
            _wait_until(
                lambda: store.stats()["park_released"] == 2
                and store.stats()["park_inflight_bytes"] == 0
                and store.stats()["park_pending_count"] == 0
            )
            assert store.status(h1)["persisted"] is True
            assert store.status(h1)["host_resident"] is False
            assert store.stats()["ram_live_bytes"] == 0
            with store.acquire_host(h1) as arr:
                np.testing.assert_array_equal(arr.view(np.uint8), (img + 1).view(np.uint8))
        finally:
            gate_a.set()

    # Subcase B: ram_budget=0 -> evicted to disk -> pump handles via 'backed' without a second disk write
    gate_b = threading.Event()
    started_b = threading.Event()
    with FrameStore(
        gpu_budget_bytes=img.nbytes * 2,
        ram_budget_bytes=0,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=512,
        backend=backend,
        writer_workers=1,
        temp_root=tmp_path / "pending_evict_disk",
    ) as store:
        d0 = _publish_dev(store, backend, "d0", img)
        d1 = _publish_dev(store, backend, "d1", img + 10)
        orig_write_b = store._write_npy

        def block_d0(entry, path, **kw):
            if entry.handle is d0:
                started_b.set()
                assert gate_b.wait(timeout=5.0)
            return orig_write_b(entry, path, **kw)

        monkeypatch.setattr(store, "_write_npy", block_d0)
        try:
            assert store.park(d0) == "queued"
            assert store.park(d1) == "deferred"
            assert started_b.wait(timeout=5.0)

            _publish_dev(store, backend, "d2", img + 20)
            _wait_until(lambda: not store.status(d1)["device_resident"] and store.status(d1)["persisted"])

            gate_b.set()
            _wait_until(lambda: store.stats()["park_inflight_bytes"] == 0 and store.stats()["park_pending_count"] == 0)
            st_b = store.stats()
            assert st_b["park_backed"] == 1
            assert st_b["bytes_temp_write"] == 2 * img.nbytes  # 1 spill_disk(d1) + 1 park_writeback(d0)
        finally:
            gate_b.set()


def test_park_pending_discarded_before_submission_leaves_no_file(monkeypatch, tmp_path):
    """c10c (3): Discarding a pending frame before pump drops it without submitting or creating a temp file."""
    img = np.arange(256, dtype=np.float32).reshape(16, 16)
    backend = _WholeDownloadFakeBackend()
    gate = threading.Event()
    started = threading.Event()

    with FrameStore(
        gpu_budget_bytes=img.nbytes * 4,  # limit = 1 frame
        ram_budget_bytes=65536,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=512,
        backend=backend,
        writer_workers=1,
        temp_root=tmp_path / "pending_discard",
    ) as store:
        h0 = _publish_dev(store, backend, "k0", img)
        h1 = _publish_dev(store, backend, "k1", img + 1)
        orig_write = store._write_npy
        written_ids = []

        def track_and_gate(entry, path, **kw):
            written_ids.append(entry.handle.key.source_id)
            if entry.handle is h0:
                started.set()
                assert gate.wait(timeout=5.0)
            return orig_write(entry, path, **kw)

        monkeypatch.setattr(store, "_write_npy", track_and_gate)
        try:
            assert store.park(h0) == "queued"
            assert store.park(h1) == "deferred"
            assert started.wait(timeout=5.0)

            store.discard(h1)
            gate.set()
            _wait_until(lambda: store.stats()["park_inflight_bytes"] == 0 and store.stats()["park_pending_count"] == 0)
            assert written_ids == ["k0"]
            assert store.stats()["tier_timing"]["park_writeback"]["count"] == 1
            assert store.stats()["bytes_temp_write"] == img.nbytes
            assert len(list(store.temp_root.glob("*.npy"))) == 1
        finally:
            gate.set()


def test_park_write_queue_full_and_two_writers_simultaneous_completion(monkeypatch, tmp_path):
    """c10c (4): When write_queue_bytes is full, park / _pump_parks_locked neither blocks nor errors;
    releasing 2 writers simultaneously completes all pending parks without deadlock."""
    img = np.arange(256, dtype=np.float32).reshape(16, 16)  # 1024 B
    backend = _WholeDownloadFakeBackend()

    # Scenario A: 2 park writers fill write_queue_bytes (despite high _park_inflight_limit), finish simultaneously
    entered_a = threading.Barrier(3)
    release_a = threading.Barrier(3)
    with FrameStore(
        gpu_budget_bytes=img.nbytes * 64,  # 65536 // 16 = 4096 B (4 frames inflight limit > 2-frame write_queue!)
        ram_budget_bytes=65536,
        write_queue_bytes=img.nbytes * 2,  # strictly 2 frames max in write queue
        transient_budget_bytes=4096,
        chunk_bytes=512,
        backend=backend,
        writer_workers=2,
        temp_root=tmp_path / "wq_full_park",
    ) as store:
        handles = [_publish_dev(store, backend, f"p{i}", img + i) for i in range(4)]
        orig_write = store._write_npy

        def sync_first_two(entry, path, **kw):
            if entry.handle in (handles[0], handles[1]):
                entered_a.wait(timeout=5.0)
                release_a.wait(timeout=5.0)
            return orig_write(entry, path, **kw)

        monkeypatch.setattr(store, "_write_npy", sync_first_two)
        try:
            assert store.park(handles[0]) == "queued"
            assert store.park(handles[1]) == "queued"
            entered_a.wait(timeout=5.0)
            assert store.stats()["queued_write_bytes"] == img.nbytes * 2

            # Write queue is full -> must immediately defer with zero side effects (unpinned, inflight stays 2 frames)
            assert store.park(handles[2]) == "deferred"
            assert store.park(handles[3]) == "deferred"
            assert store.status(handles[2])["leases"] == 0
            assert store.status(handles[3])["leases"] == 0
            assert store.stats()["park_inflight_bytes"] == img.nbytes * 2

            # Release both writers at the exact same instant -> no deadlock, pumps p2 & p3 cleanly
            release_a.wait(timeout=5.0)
            _wait_until(
                lambda: store.stats()["park_released"] == 4
                and store.stats()["park_inflight_bytes"] == 0
                and store.stats()["park_pending_count"] == 0
            )
        finally:
            entered_a.abort()
            release_a.abort()

    # Scenario B: 2 non-park request_save writers fill write_queue_bytes, finish simultaneously -> pump deferred parks
    entered_b = threading.Barrier(3)
    release_b = threading.Barrier(3)
    out_dir = tmp_path / "wq_saves"
    out_dir.mkdir()
    with FrameStore(
        gpu_budget_bytes=img.nbytes * 64,
        ram_budget_bytes=65536,
        write_queue_bytes=img.nbytes * 2,
        transient_budget_bytes=4096,
        chunk_bytes=512,
        backend=backend,
        writer_workers=2,
        temp_root=tmp_path / "wq_full_save",
    ) as store:
        s0 = _publish_dev(store, backend, "s0", img)
        s1 = _publish_dev(store, backend, "s1", img + 1)
        q0 = _publish_dev(store, backend, "q0", img + 2)
        q1 = _publish_dev(store, backend, "q1", img + 3)
        orig_write_b = store._write_npy

        def sync_saves(entry, path, **kw):
            if entry.handle in (s0, s1):
                entered_b.wait(timeout=5.0)
                release_b.wait(timeout=5.0)
            return orig_write_b(entry, path, **kw)

        monkeypatch.setattr(store, "_write_npy", sync_saves)
        try:
            store.request_save(s0, out_dir / "s0.npy", required=True, retention="final")
            store.request_save(s1, out_dir / "s1.npy", required=True, retention="final")
            entered_b.wait(timeout=5.0)

            assert store.park(q0) == "deferred"
            assert store.park(q1) == "deferred"
            assert store.stats()["park_inflight_bytes"] == 0
            assert store.stats()["park_pending_count"] == 2

            release_b.wait(timeout=5.0)
            store.complete_required(timeout=5.0)
            _wait_until(
                lambda: store.stats()["park_released"] == 2
                and store.stats()["park_inflight_bytes"] == 0
                and store.stats()["park_pending_count"] == 0
            )
        finally:
            entered_b.abort()
            release_b.abort()


@pytest.mark.parametrize("cancel_mode", [False, True])
def test_close_with_nonempty_park_pending_does_not_submit_and_cleans_up(monkeypatch, tmp_path, cancel_mode):
    """c10c (5): close() with entries still in _park_pending stops pumping, raises no error,
    deletes all owned temps, and ends with park_inflight_bytes == 0 and park_pending_count == 0."""
    img = np.arange(256, dtype=np.float32).reshape(16, 16)
    backend = _WholeDownloadFakeBackend()
    gate = threading.Event()
    started = threading.Event()
    temp_base = tmp_path / f"close_pending_{cancel_mode}"

    store = FrameStore(
        gpu_budget_bytes=img.nbytes * 4,  # limit = 1 frame -> 2nd and 3rd go to _park_pending
        ram_budget_bytes=65536,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=512,
        backend=backend,
        writer_workers=1,
        temp_root=temp_base,
    )
    job_temp = store.temp_root
    handles = [_publish_dev(store, backend, f"cp{i}", img + i) for i in range(3)]
    orig_write = store._write_npy
    write_calls = []

    def gated_first(entry, path, **kw):
        write_calls.append(entry.handle.key.source_id)
        if not started.is_set():
            started.set()
            gate.wait(timeout=5.0)
        return orig_write(entry, path, **kw)

    monkeypatch.setattr(store, "_write_npy", gated_first)
    try:
        assert [store.park(h) for h in handles] == ["queued", "deferred", "deferred"]
        assert started.wait(timeout=5.0)
        assert store.stats()["park_pending_count"] == 2

        threading.Timer(0.03, gate.set).start()
        store.close(cancel=cancel_mode)
    finally:
        gate.set()

    # Pending entries cp1, cp2 must NOT have been submitted once close() began!
    assert write_calls == ["cp0"]
    st = store.stats()
    assert st["park_inflight_bytes"] == 0
    assert st["park_pending_count"] == 0
    assert not job_temp.exists()
    assert list(temp_base.rglob("*")) == []


def test_park_writeback_skips_sha256_and_sets_byte_hash_none(monkeypatch, tmp_path):
    """c10c (6): Park writeback uses cache_spill=True, never invokes hashlib.sha256, and produces byte_hash=None."""
    img = np.arange(256, dtype=np.float32).reshape(16, 16)
    backend = _WholeDownloadFakeBackend()
    real_hashlib = fs_mod.hashlib

    class _ForbidSha256:
        @staticmethod
        def sha256(*args, **kwargs):
            raise AssertionError("hashlib.sha256 must not be called during park writeback")

    with FrameStore(
        gpu_budget_bytes=65536,
        ram_budget_bytes=65536,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=512,
        backend=backend,
        temp_root=tmp_path / "no_sha",
    ) as store:
        h_park = _publish_dev(store, backend, "np0", img)
        h_ckpt = _publish_dev(store, backend, "np1", img + 5)
        results = []
        orig_write = store._write_npy

        def capture_result(entry, path, **kw):
            res = orig_write(entry, path, **kw)
            results.append((entry.handle.key.source_id, res))
            return res

        monkeypatch.setattr(store, "_write_npy", capture_result)
        monkeypatch.setattr(fs_mod, "hashlib", _ForbidSha256)
        assert store.park(h_park) == "queued"
        _wait_until(lambda: store.stats()["park_released"] == 1 and store.stats()["park_inflight_bytes"] == 0)

        assert len(results) == 1
        sid, save_res = results[0]
        assert sid == "np0"
        assert save_res.byte_hash is None
        persist_ev = [e for e in store.stats()["events"] if e["event"] == "persist"]
        assert len(persist_ev) == 1 and persist_ev[0]["byte_hash"] is None

        # Restore real hashlib and verify normal checkpoint request_save still computes sha256
        monkeypatch.setattr(fs_mod, "hashlib", real_hashlib)
        t_ckpt = store.request_save(h_ckpt, tmp_path / "ckpt.npy", required=True, retention="checkpoint")
        ckpt_res = t_ckpt.result(timeout=5.0)
        assert ckpt_res.byte_hash is not None and len(ckpt_res.byte_hash) == 64


def test_park_after_compute_thread_spill_disk_through_write_chunks(tmp_path):
    """Regression (c10b): _write_chunks enters _transient on _write_transfers worker and exits on caller thread.
    After a compute-thread synchronous spill_disk, calling park() on the same thread must succeed ('queued') and release."""
    frame = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)  # 16 KiB
    chunk = 4096
    backend = _WholeDownloadFakeBackend()
    with FrameStore(
        gpu_budget_bytes=2 * frame.nbytes,
        ram_budget_bytes=0,  # forces synchronous spill_disk via _write_chunks on caller thread
        write_queue_bytes=1 << 20,
        transient_budget_bytes=chunk * 2 * 2,
        chunk_bytes=chunk,
        temp_root=tmp_path / "c10b_spill",
        backend=backend,
        writer_workers=2,
    ) as store:
        assert store._write_buffer_depth == 2
        _publish_dev(store, backend, "a", frame)
        _publish_dev(store, backend, "b", frame + 1)
        # Third frame forces synchronous eviction -> spill_disk on THIS thread
        c = _publish_dev(store, backend, "c", frame + 2)
        assert store.stats()["tier_timing"]["spill_disk"]["count"] >= 1

        assert store.park(c) == "queued"
        _wait_until(lambda: store.stats()["park_released"] >= 1 and not store.status(c)["device_resident"])
        assert store.status(c)["persisted"] is True


def test_park_backed_branch_notifies_ram_waiter(tmp_path):
    """Regression (c10b): park() 'backed' branch frees host copy under _cv and calls notify_all(),
    immediately waking any thread blocked in _reserve_ram."""
    img = np.arange(256, dtype=np.float32).reshape(16, 16)  # 1024 B
    backend = _WholeDownloadFakeBackend()
    src_path = tmp_path / "backed_src.npy"
    np.save(src_path, img)

    with FrameStore(
        gpu_budget_bytes=65536,
        ram_budget_bytes=img.nbytes,  # holds at most 1 host frame!
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=512,
        backend=backend,
        temp_root=tmp_path / "c10b_notify",
    ) as store:
        h_backed = store.register_source(FrameKey("f_backed", 1, "f32"), src_path, FrameSpec(img.shape, img.dtype))
        with store.acquire_host(h_backed):
            pass
        assert store.status(h_backed)["host_resident"] is True
        assert store.stats()["ram_live_bytes"] == img.nbytes

        # Pin h_backed on device ONLY? Wait: if h_backed is unpinned in RAM, _reserve_ram would evict it itself;
        # so let's also check when _reserve_ram waits because h_backed had an active pin? No, if pinned, park won't release!
        # Wait: when does _reserve_ram wait without evicting? When another entry is entry.loading=True, or we test
        # directly with store._cv.wait in a consumer waiting on _ram_used == 0!
        woke = threading.Event()
        entered_wait = threading.Event()

        def ram_observer():
            with store._cv:
                entered_wait.set()
                while store._ram_used > 0:
                    if not store._cv.wait(timeout=5.0):
                        return
                woke.set()

        t = threading.Thread(target=ram_observer)
        t.start()
        assert entered_wait.wait(timeout=5.0)
        time.sleep(0.02)
        assert not woke.is_set()

        assert store.park(h_backed) == "backed"
        t.join(timeout=2.0)
        assert woke.is_set(), "park() 'backed' branch did not notify_all() after releasing _ram_used"


def test_i1_5_discard_while_park_writeback_inflight_deletes_owned_temp(monkeypatch, tmp_path):
    """I1.5: Discarding a frame before its park writeback finishes leaves zero temp files."""
    img = np.arange(256, dtype=np.float32).reshape(16, 16)
    backend = _WholeDownloadFakeBackend()
    gate = threading.Event()
    started = threading.Event()
    temp_base = tmp_path / "i1_5"

    with FrameStore(
        gpu_budget_bytes=65536,
        ram_budget_bytes=65536,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=512,
        backend=backend,
        writer_workers=1,
        temp_root=temp_base,
    ) as store:
        job_temp = store.temp_root
        h = _publish_dev(store, backend, "d0", img)
        orig_write = store._write_npy

        def blocked_write(entry, path, **kw):
            started.set()
            assert gate.wait(timeout=5.0)
            return orig_write(entry, path, **kw)

        monkeypatch.setattr(store, "_write_npy", blocked_write)
        assert store.park(h) == "queued"
        assert started.wait(timeout=5.0)

        store.discard(h)
        gate.set()
        _wait_until(lambda: store.stats()["park_inflight_bytes"] == 0 and store.stats()["gpu_live_bytes"] == 0)
        _wait_until(lambda: list(job_temp.glob("*")) == [])

    assert not job_temp.exists()


def test_i1_6_close_cancel_cancels_queued_drains_running_and_cleans_temps(monkeypatch, tmp_path):
    """I1.6: close(cancel=True) cancels unstarted park saves without CancelledError, drains active save, cleans all."""
    img = np.arange(256, dtype=np.float32).reshape(16, 16)
    backend = _WholeDownloadFakeBackend()
    gate = threading.Event()
    started = threading.Event()
    temp_base = tmp_path / "i1_6"

    store = FrameStore(
        gpu_budget_bytes=65536,
        ram_budget_bytes=65536,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=512,
        backend=backend,
        writer_workers=1,  # 1 worker so 2nd/3rd park remain pending in queue!
        temp_root=temp_base,
    )
    job_temp = store.temp_root
    handles = [_publish_dev(store, backend, f"c{i}", img + i) for i in range(3)]
    orig_write = store._write_npy

    def first_blocks(entry, path, **kw):
        if not started.is_set():
            started.set()
            gate.wait(timeout=5.0)
        return orig_write(entry, path, **kw)

    monkeypatch.setattr(store, "_write_npy", first_blocks)
    for h in handles:
        assert store.park(h) == "queued"
    assert started.wait(timeout=5.0)

    # Release gate shortly after close(cancel=True) begins draining the 1 running writer
    threading.Timer(0.03, gate.set).start()
    store.close(cancel=True)  # Must NOT raise CancelledError because park tickets are required=False!
    assert store.stats()["park_inflight_bytes"] == 0
    assert not job_temp.exists()
    assert list(temp_base.rglob("*")) == []


def test_i1_7_disk_write_failure_is_fatal_and_cleans_up_temps(monkeypatch, tmp_path):
    """I1.7: Disk write error (e.g. ENOSPC) during park writeback fails the job and leaves zero temp files."""
    img = np.arange(256, dtype=np.float32).reshape(16, 16)
    backend = _WholeDownloadFakeBackend()
    temp_base = tmp_path / "i1_7"

    store = FrameStore(
        gpu_budget_bytes=65536,
        ram_budget_bytes=65536,
        write_queue_bytes=65536,
        transient_budget_bytes=4096,
        chunk_bytes=512,
        backend=backend,
        temp_root=temp_base,
    )
    job_temp = store.temp_root
    h = _publish_dev(store, backend, "err", img)

    def raise_enospc(entry, path, **kw):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(store, "_write_npy", raise_enospc)
    assert store.park(h) == "queued"
    _wait_until(lambda: store.stats()["park_inflight_bytes"] == 0)

    with pytest.raises(FrameStoreError, match="background frame-store operation failed") as exc_info:
        store.complete_required()
    assert isinstance(exc_info.value.__cause__, OSError)

    with pytest.raises(FrameStoreError, match="background frame-store operation failed"):
        store.close(cancel=True)
    assert not job_temp.exists()
    assert list(temp_base.rglob("*")) == []


def test_i1_8_i1_9_i1_10_reacquire_bit_exact_and_bytes_temp_write(tmp_path):
    """I1.8, I1.9, I1.10: Re-acquiring parked frames on device/host is bit-exact; park on/off match; bytes_temp_write exact."""
    rng = np.random.default_rng(1610)
    imgs = [rng.standard_normal((24, 20)).astype(np.float32) for _ in range(4)]

    def run_pipeline(use_park: bool, sub: str):
        backend = _WholeDownloadFakeBackend()
        with FrameStore(
            gpu_budget_bytes=65536,
            ram_budget_bytes=65536,
            write_queue_bytes=65536,
            transient_budget_bytes=4096,
            chunk_bytes=1024,
            backend=backend,
            temp_root=tmp_path / sub,
        ) as store:
            with JobRuntime(store, output_dir=tmp_path / (sub + "_out"), trace=False) as rt:
                handles = [_publish_dev(store, backend, f"f{i}", img) for i, img in enumerate(imgs)]
                if use_park:
                    for h in handles[1:]:
                        assert rt.park(h) in ("queued", "deferred")
                    _wait_until(
                        lambda: store.stats()["park_inflight_bytes"] == 0
                        and store.stats()["park_pending_count"] == 0
                        and all(not store.status(h)["device_resident"] for h in handles[1:])
                    )
                    st = store.stats()
                    # I1.10: bytes_temp_write incremented by exact nbytes of parked frames
                    assert st["bytes_temp_write"] == sum(h.spec.nbytes for h in handles[1:])
                    assert st["tier_timing"]["park_writeback"]["count"] == 3
                    assert st["tier_timing"]["park_writeback"]["bytes"] == sum(h.spec.nbytes for h in handles[1:])

                # I1.8: Hydrate back onto host and device -> bit-exact
                dev_sum = np.zeros_like(imgs[0], dtype=np.float64)
                host_copies = []
                for h, expected in zip(handles, imgs, strict=True):
                    with store.acquire_host(h) as harr:
                        np.testing.assert_array_equal(harr.view(np.uint8), expected.view(np.uint8))
                        host_copies.append(harr.copy())
                    with store.acquire_device(h) as dten:
                        np.testing.assert_array_equal(dten.array.view(np.uint8), expected.view(np.uint8))
                        dev_sum += dten.array.astype(np.float64)
                return dev_sum, host_copies

    sum_off, host_off = run_pipeline(False, "off")
    sum_on, host_on = run_pipeline(True, "on")
    np.testing.assert_array_equal(sum_on.view(np.uint8), sum_off.view(np.uint8))
    for a, b in zip(host_on, host_off, strict=True):
        np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))


# --- Contract & independent_store integration tests ---


def _install_mock_park(science):
    parked = []

    def store_park(handle):
        parked.append(handle)
        science.runtime.store.events.append(("park", handle.key))
        return "queued"

    science.runtime.store.park = store_park
    science.runtime.store.stats = lambda: {
        "closed": science.runtime.closed,
        "parked_count": len(parked),
        "parked_bytes": sum(h.spec.nbytes for h in parked),
        "park_backed": 0,
        "park_released": len(parked),
        "park_deferred": 0,
        "park_pending_peak": 0,
        "park_pending_count": 0,
        "park_inflight_bytes": 0,
    }
    science.runtime.park = lambda handle: science.runtime.store.park(handle)
    return parked


@pytest.mark.parametrize(
    "gpu_budget,ram_budget,mode,drizzle,expected_enabled",
    [
        # 3 frames of 300x320 f32 = 3 * 384,000 = 1,152,000 B -> floor = 1,728,000 B, need = 2,304,000 B
        # Note: raw CFA calibration admission requires gpu_budget >= 1,536,170 B
        (2_000_000, 500_000, "auto", True, False),   # cap 2.5 MB > need 2.304 MB -> auto OFF
        (1_800_000, 200_000, "auto", True, True),    # floor <= cap 2.0 MB < need -> auto ON
        (1_600_000, 127_999, "auto", True, False),   # cap = floor - 1 -> auto OFF
        (1_600_000, 128_000, "auto", True, True),    # cap = floor -> auto ON
        (1_800_000, 503_999, "auto", True, True),    # cap = need - 1 -> auto ON
        (1_800_000, 504_000, "auto", True, False),   # cap = need -> auto OFF
        (1_600_000, 100_000, "on", True, True),      # explicit ON below floor -> ON
        (10_000_000, 10_000_000, "on", True, True),  # explicit ON above need -> ON
        (1_800_000, 200_000, "off", True, False),    # explicit OFF despite floor <= cap < need
        (1_800_000, 200_000, "on", False, False),    # drizzle OFF -> never parks even when mode="on"
    ],
)
def test_independent_store_far_future_writeback_modes_reference_and_events(
    tmp_path, science, gpu_budget, ram_budget, mode, drizzle, expected_enabled  # noqa: F811
):
    parked = _install_mock_park(science)
    science.runtime.store.gpu_budget_bytes = gpu_budget
    science.runtime.store.ram_budget_bytes = ram_budget

    val = prepared(tmp_path)
    val["request"]["options"]["far_future_writeback"] = mode
    val["post_groups"][0]["parameters"]["drizzleData.enabled"] = drizzle
    output = Path(val["request"]["output_dir"])
    output.mkdir()
    events = []
    assembly.execute_store(val, output, lambda *args: events.append(args))

    ff_events = [e for e in events if e[0] == "far_future_writeback"]
    assert len(ff_events) == 1
    _, status, detail = ff_events[0]
    assert status == "succeeded"
    expected_need = 3 * 300 * 320 * 4 * 2
    expected_floor = 3 * 300 * 320 * 4 * 3 // 2
    assert detail == {
        "mode": mode,
        "enabled": expected_enabled,
        "need_bytes": expected_need,
        "floor_bytes": expected_floor,
        "capacity_bytes": gpu_budget + ram_budget,
    }

    summary_events = [e for e in events if e[0] == "far_future_writeback_summary"]
    assert len(summary_events) == 1
    assert summary_events[0][1] == "succeeded"
    assert summary_events[0][2]["enabled"] is expected_enabled

    if expected_enabled:
        # L0 is reference_id -> must NOT be parked; L1 & L2 reads ARE parked; grid_handles NEVER parked!
        parked_ids = [h.key.source_id for h in parked]
        assert parked_ids == ["L1", "L2"]
        assert all(h.key.version == "post_cc.pre_sa.read" for h in parked)
        assert summary_events[0][2]["parked_count"] == 2
        assert summary_events[0][2]["outcomes"] == {"backed": 0, "queued": 2, "deferred": 0, "noop": 0}
        assert summary_events[0][2]["park_deferred"] == 0
        assert summary_events[0][2]["park_pending_peak"] == 0
    else:
        assert parked == []
        assert summary_events[0][2]["parked_count"] == 0


def test_independent_store_far_future_writeback_integer_mode(tmp_path, science):  # noqa: F811
    """Integer SA mode (no calibration, no LPS/CC) with Drizzle enabled also parks non-reference reads."""
    parked = _install_mock_park(science)
    val = prepared(tmp_path, calibrated=False, masters=False, lps=False, cc=False)
    val["request"]["options"]["far_future_writeback"] = "on"
    val["post_groups"][0]["parameters"]["drizzleData.enabled"] = True
    output = Path(val["request"]["output_dir"])
    output.mkdir()
    events = []
    assembly.execute_store(val, output, lambda *args: events.append(args))

    reg_ref = next(e for e in events if e[0] == "registration_reference")[2]
    assert reg_ref["raw_uint16_star_alignment_reader"] is True
    assert [h.key.source_id for h in parked] == ["L1", "L2"]
    assert all(h.key.version == "post_cc.pre_sa.read" for h in parked)


def test_contract_and_register_reject_invalid_far_future_writeback_option(tmp_path, science):  # noqa: F811
    assert "far_future_writeback" in contract.request_schema()["properties"]["options"]["properties"]

    required_wbpp = {
        "autocrop": False,
        "platesolve": False,
        "fitsCoordinateConvention": 1,
        "pixelInterpolation": 4,
    }
    base_req = {
        "api_version": "1",
        "input_root": str(tmp_path / "in"),
        "output_dir": str(tmp_path / "out"),
        "wbpp_parameters": required_wbpp,
        "options": {"scheduler": "global", "far_future_writeback": "auto"},
    }
    validated = contract.validate_request(base_req)
    assert validated["options"]["far_future_writeback"] == "auto"

    # Website requests omitting far_future_writeback remain valid without needing the key
    omitted = contract.validate_request({
        "api_version": "1",
        "input_root": str(tmp_path / "in"),
        "output_dir": str(tmp_path / "out"),
        "wbpp_parameters": required_wbpp,
        "options": {"scheduler": "global"},
    })
    assert "far_future_writeback" not in omitted["options"]

    with pytest.raises(contract.IndependentContractError) as exc1:
        contract.validate_request({**base_req, "options": {"scheduler": "global", "far_future_writeback": "bogus"}})
    assert exc1.value.code == "invalid_request"

    with pytest.raises(contract.IndependentContractError) as exc2:
        contract.validate_request({**base_req, "options": {"scheduler": "legacy", "far_future_writeback": "on"}})
    assert exc2.value.code == "invalid_request"

    # Direct execute_store call bypassing validate_request also rejects invalid option
    _install_mock_park(science)
    val = prepared(tmp_path)
    val["request"]["options"]["far_future_writeback"] = "invalid_mode"
    output = Path(val["request"]["output_dir"])
    output.mkdir()
    with pytest.raises(GlassAPIError) as exc3:
        assembly.execute_store(val, output, lambda *a: None)
    assert exc3.value.code == "invalid_request"


def test_pending_park_progresses_when_export_returns_write_queue_capacity(tmp_path):
    """c10d: Completing request_export returns write_queue_bytes and pumps _park_pending."""
    image = np.arange(16, dtype=np.float32).reshape(4, 4)
    backend = _WholeDownloadFakeBackend()
    started, release = threading.Event(), threading.Event()
    store = FrameStore(
        gpu_budget_bytes=image.nbytes * 4,
        ram_budget_bytes=image.nbytes * 4,
        transient_budget_bytes=image.nbytes,
        write_queue_bytes=image.nbytes,
        chunk_bytes=image.nbytes,
        writer_workers=1,
        backend=backend,
        temp_root=tmp_path / "scratch",
    )

    def publish(name):
        t = backend.allocate(image.shape, image.dtype)
        t.array[:] = image
        t.published = True
        return store.publish_device(FrameKey(name, 1, "f32"), t)

    h_export, h_park = publish("export"), publish("park")

    def export(path, _store):
        started.set()
        assert release.wait(5)
        path.write_bytes(b"finished")
        return {"ok": True}

    try:
        ticket = store.request_export([h_export], tmp_path / "export.bin", export)
        assert started.wait(5)
        assert store.park(h_park) == "deferred"
        release.set()
        ticket.future.result(timeout=5)
        # This fence runs after the export's callback on the only writer.
        # The second fence also drains any park enqueued by that callback.
        store._writers.submit(lambda: None).result(timeout=5)
        store._writers.submit(lambda: None).result(timeout=5)
        stats = store.stats()
        summary = {
            "queue_bytes": stats["queued_write_bytes"],
            "park_pending_count": stats["park_pending_count"],
            "park_inflight_bytes": stats["park_inflight_bytes"],
            "park_released": stats["park_released"],
            "park_status": store.status(h_park),
        }
        assert stats["park_pending_count"] == 0, summary
        assert stats["park_released"] == 1, summary
    finally:
        release.set()
        store.close(cancel=True, timeout=5)

