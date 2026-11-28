"""Background mover rules, on the CPU fake backend.

Compute never does I/O or eviction; disk only goes to RAM; the device is only
filled from RAM; nothing moves while everything fits; each frame is written once.
"""
import threading
import time

import numpy as np
import pytest

from glass.engine.wbpp_demand_scheduler import DemandScheduler
from glass.engine.wbpp_frame_store import FrameSpec, FrameStore, FrameStoreError
from glass.engine.wbpp_job_runtime import DeviceProduction, JobRuntime
from tests.test_wbpp_frame_store import FakeBackend, device_frame, eventually, key


FRAME = 16  # bytes per test frame


def frame(value):
    return np.full((2, 2), value, np.float32)


def make_store(tmp_path, **options):
    args = dict(gpu_budget_bytes=4 * FRAME, ram_budget_bytes=2 * FRAME,
                write_queue_bytes=64, transient_budget_bytes=16,
                chunk_bytes=16, temp_root=tmp_path, backend=FakeBackend(),
                prefetch_workers=2, mover=True)
    args.update(options)
    return FrameStore(**args)


def sources(tmp_path, count):
    paths = []
    for index in range(count):
        path = tmp_path / f"s{index}.npy"
        np.save(path, frame(index))
        paths.append(path)
    return paths


def register(store, paths):
    return [store.register_source(key(f"s{i}"), p, FrameSpec.from_array(frame(0))) for i, p in enumerate(paths)]


def value_of(tensor):
    return float(np.frombuffer(tensor.bytes.tobytes(), np.float32)[0])


def test_nothing_moves_while_everything_fits(tmp_path):
    with make_store(tmp_path, gpu_budget_bytes=64 * FRAME) as store:
        handles = [device_frame(store, f"f{i}", frame(i)) for i in range(8)]
        for i, handle in enumerate(handles):
            with store.acquire_device(handle) as tensor:
                assert value_of(tensor) == i
        stats = store.stats()
        assert stats["bytes_d2h"] == 0 and stats["bytes_temp_write"] == 0
        assert stats["tier_timing"]["evict_for_gpu_background"]["count"] == 0
        for handle in handles:
            store.discard(handle)


def test_compute_thread_never_evicts_or_writes(tmp_path):
    with make_store(tmp_path) as store:
        main = threading.get_ident()
        seen = []
        original_spill = store._spill
        original_write = store._write_npy

        def spill(entry, *, from_device):
            seen.append(threading.get_ident())
            return original_spill(entry, from_device=from_device)

        def write(entry, path, **options):
            seen.append(threading.get_ident())
            return original_write(entry, path, **options)

        store._spill = spill
        store._write_npy = write
        handles = [device_frame(store, f"f{i}", frame(i)) for i in range(12)]
        assert seen and main not in seen
        assert store.stats()["tier_timing"]["evict_for_gpu_compute"]["count"] == 0
        for i, handle in enumerate(handles):
            with store.acquire_device(handle) as tensor:
                assert value_of(tensor) == i
        assert main not in seen
        for handle in handles:
            store.discard(handle)


def test_disk_only_reaches_device_through_ram(tmp_path):
    with make_store(tmp_path) as store:
        handles = register(store, sources(tmp_path, 6))
        for i, handle in enumerate(handles):
            with store.acquire_device(handle) as tensor:
                assert value_of(tensor) == i
        timing = store.stats()["tier_timing"]
        assert timing["hydrate_device_from_backing"]["count"] == 0
        assert timing["hydrate_device_from_ram"]["count"] == 6
        assert timing["hydrate_host_from_backing"]["count"] == 6


def test_wanted_frames_are_ready_before_compute_asks(tmp_path):
    with make_store(tmp_path) as store:
        handles = register(store, sources(tmp_path, 4))
        store.set_wanted(handles[:2])
        eventually(lambda: all(store.status(h)["device_resident"] for h in handles[:2]))
        before = store.stats()["wait_seconds"]
        for handle in handles[:2]:
            with store.acquire_device(handle):
                pass
        assert store.stats()["wait_seconds"] == before
        assert store.stats()["device_hits"] == 2


def test_lookahead_names_next_frames_for_the_mover(tmp_path):
    with make_store(tmp_path) as store:
        demand = DemandScheduler(store)
        handles = register(store, sources(tmp_path, 4))
        assert demand.lookahead(handles, 1) == ()
        eventually(lambda: all(store.status(h)["device_resident"] for h in handles[1:]))
        assert not store.status(handles[0])["device_resident"]


def test_overflow_writes_each_frame_once_across_passes(tmp_path):
    with make_store(tmp_path) as store:
        handles = [device_frame(store, f"f{i}", frame(i)) for i in range(12)]
        def one_pass():
            for i, handle in enumerate(handles):
                store.set_wanted(handles[i + 1:i + 3])
                with store.acquire_device(handle) as tensor:
                    assert value_of(tensor) == i
        one_pass()
        written = store.stats()["bytes_temp_write"]
        assert written <= 12 * FRAME
        one_pass()
        one_pass()
        assert store.stats()["bytes_temp_write"] <= 12 * FRAME
        for handle in handles:
            store.discard(handle)


def test_farthest_next_use_leaves_first(tmp_path):
    with make_store(tmp_path, ram_budget_bytes=8 * FRAME) as store:
        handles = [device_frame(store, f"f{i}", frame(i)) for i in range(4)]
        for i, handle in enumerate(handles):
            store.set_next_use(handle, i)
        device_frame(store, "new", frame(9))
        eventually(lambda: not store.status(handles[3])["device_resident"])
        assert all(store.status(h)["device_resident"] for h in handles[:3])


def test_reservation_waits_for_mover_not_for_itself(tmp_path):
    with make_store(tmp_path) as store:
        handles = [device_frame(store, f"f{i}", frame(i)) for i in range(4)]
        extra = device_frame(store, "extra", frame(5))
        assert store.stats()["tier_timing"]["evict_for_gpu_background"]["count"] >= 1
        assert store.status(extra)["device_resident"]
        assert sum(store.status(h)["device_resident"] for h in handles) <= 3
        with store.acquire_device(handles[0]) as tensor:
            assert value_of(tensor) == 0


def test_upcoming_frames_stay_in_ram_while_compute_waits_for_room(tmp_path):
    # Found on real hardware: a retiring frame covered the need, so nothing was evicted,
    # and upcoming frames kept refilling the room compute was waiting for.
    paths = sources(tmp_path, 1)
    with make_store(tmp_path) as store:
        handle = register(store, paths)[0]
        token = object()
        with store._cv:
            store._mover_needs[token] = -store.gpu_budget_bytes  # waiting, nothing left to evict
        store.set_wanted([handle])
        eventually(lambda: store.status(handle)["host_resident"])
        time.sleep(0.2)
        assert not store.status(handle)["device_resident"]
        with store._cv:
            del store._mover_needs[token]
            store._cv.notify_all()
        eventually(lambda: store.status(handle)["device_resident"])
        store.set_wanted(())


def test_writer_never_waits_for_ram_that_needs_a_writer(tmp_path):
    # Found on real hardware: every writer waited for RAM, and RAM held dirty frames
    # whose flush was queued behind those same writers.
    with make_store(tmp_path, writer_workers=1) as store:
        handles = [device_frame(store, f"f{i}", frame(i)) for i in range(4)]
        with store.workspace(2 * FRAME, label="push two frames to RAM"):
            pass
        eventually(lambda: store.budget_info()["ram_live_bytes"] >= 2 * FRAME)
        resident = next(h for h in handles if store.status(h)["device_resident"] and not store.status(h)["host_resident"])
        ticket = store.request_save(resident, tmp_path / "out.npy")
        result = ticket.future.result(timeout=10)
        assert np.array_equal(np.load(tmp_path / "out.npy"), frame(handles.index(resident)))
        assert result is not None


def test_drain_keeps_dirty_frames_in_ram_and_writes_only_the_rest(tmp_path):
    with make_store(tmp_path, ram_budget_bytes=2 * FRAME) as store:
        handles = [device_frame(store, f"f{i}", frame(i)) for i in range(4)]
        store.drain_device()
        states = [store.status(h) for h in handles]
        assert not any(s["device_resident"] for s in states)
        assert sum(s["host_resident"] for s in states) == 2
        assert store.stats()["bytes_temp_write"] == 2 * FRAME
        for i, handle in enumerate(handles):
            with store.acquire_device(handle) as tensor:
                assert value_of(tensor) == i


def test_drain_drops_clean_frames_without_writing(tmp_path):
    paths = sources(tmp_path, 3)
    with make_store(tmp_path) as store:
        handles = register(store, paths)
        for handle in handles:
            with store.acquire_device(handle):
                pass
        store.drain_device()
        assert not any(store.status(h)["device_resident"] for h in handles)
        assert store.stats()["bytes_temp_write"] == 0


def test_drain_gives_clean_ram_to_dirty_frames(tmp_path):
    paths = sources(tmp_path, 2)
    with make_store(tmp_path, ram_budget_bytes=2 * FRAME) as store:
        clean = register(store, paths)
        with store._cv:
            for i, handle in enumerate(clean):
                store._lookup(handle).host = frame(i)
                store._ram_used += FRAME
        dirty = [device_frame(store, f"d{i}", frame(10 + i)) for i in range(2)]
        store.drain_device()
        assert all(store.status(h)["host_resident"] for h in dirty)
        assert store.stats()["bytes_temp_write"] == 0


def test_frame_discarded_while_uploading_leaves_the_device(tmp_path):
    paths = sources(tmp_path, 1)
    with make_store(tmp_path) as store:
        handle = register(store, paths)[0]
        original = store._load_device

        def load(entry, **options):
            result = original(entry, **options)
            store.discard(handle)
            return result

        store._load_device = load
        store.set_wanted([handle])
        eventually(lambda: store._lookup(handle, allow_discarded=True).discarded)
        eventually(lambda: store.budget_info()["gpu_live_bytes"] == 0)


def test_quiet_uploads_keep_wanted_frames_off_the_device(tmp_path):
    paths = sources(tmp_path, 1)
    with make_store(tmp_path) as store:
        handle = register(store, paths)[0]
        with store.quiet_uploads():
            store.set_wanted([handle])
            eventually(lambda: store.status(handle)["host_resident"])
            time.sleep(0.2)
            assert not store.status(handle)["device_resident"]
        eventually(lambda: store.status(handle)["device_resident"])
        store.set_wanted(())


def test_read_only_stage_replays_after_arena_pressure_with_uploads_held(tmp_path):
    paths = sources(tmp_path, 1)
    with make_store(tmp_path) as store:
        handle = register(store, paths)[0]
        runtime = JobRuntime(store, output_dir=tmp_path / "job")
        calls, quiet = [], []
        original = store.reclaim_gpu_contiguous

        def reclaim(nbytes, **options):
            quiet.append((store._mover_quiet, options.get("wait_busy")))
            return original(nbytes, **options)

        store.reclaim_gpu_contiguous = reclaim

        def producer(images, _):
            calls.append(1)
            if len(calls) == 1:
                raise MemoryError("fixed_gpu_arena_exhausted: requested=16 available=32 largest=8")
            return DeviceProduction({}, "measured")

        _, value = runtime.produce("measure:x", {"image": handle}, {}, producer, reclaim_output_on_pressure=True)
        assert value == "measured" and len(calls) == 2
        assert set(quiet) == {(1, False)} and store._mover_quiet == 0


def test_save_goes_through_ram_and_frees_device_while_disk_is_slow(tmp_path):
    with make_store(tmp_path) as store:
        gate = threading.Event()
        original = store._write_npy

        def slow(entry, path, **options):
            gate.wait(5)
            return original(entry, path, **options)

        store._write_npy = slow
        handle = device_frame(store, "a", frame(7))
        target = tmp_path / "a.npy"
        ticket = store.request_save(handle, target)
        eventually(lambda: store.status(handle)["host_resident"])
        others = [device_frame(store, f"f{i}", frame(i)) for i in range(4)]
        eventually(lambda: not store.status(handle)["device_resident"])
        assert not ticket.future.done()
        gate.set()
        ticket.result(5)
        np.testing.assert_array_equal(np.load(target), frame(7))
        assert store.stats()["bytes_d2h"] >= FRAME
        for other in others:
            store.discard(other)


def test_slow_disk_never_stops_uploads(tmp_path):
    with make_store(tmp_path, gpu_budget_bytes=2 * FRAME, ram_budget_bytes=2 * FRAME) as store:
        gate = threading.Event()
        original = store._write_npy

        def slow(entry, path, **options):
            gate.wait(5)
            return original(entry, path, **options)

        store._write_npy = slow
        dirty = [device_frame(store, f"d{i}", frame(i)) for i in range(5)]
        ready = register(store, sources(tmp_path, 1))
        store.set_wanted(ready)
        # Writers are blocked on disk; the mover must stay free to serve clean frames.
        eventually(lambda: store._mover_writes >= 1)
        assert store._mover_thread.is_alive()
        gate.set()
        eventually(lambda: store.status(ready[0])["device_resident"])
        for handle in dirty:
            store.discard(handle)


def test_save_with_full_ram_streams_and_keeps_data(tmp_path):
    with make_store(tmp_path, ram_budget_bytes=0) as store:
        handle = device_frame(store, "a", frame(3))
        target = tmp_path / "a.npy"
        store.request_save(handle, target).result(5)
        np.testing.assert_array_equal(np.load(target), frame(3))
        with store.acquire_device(handle) as tensor:
            assert value_of(tensor) == 3


def test_writer_streaming_from_device_keeps_device_slice(tmp_path):
    with make_store(tmp_path, ram_budget_bytes=0, gpu_budget_bytes=FRAME) as store:
        gate = threading.Event()
        original = store._write_npy

        def slow(entry, path, **options):
            gate.wait(5)
            return original(entry, path, **options)

        store._write_npy = slow
        handle = device_frame(store, "a", frame(4))
        ticket = store.request_save(handle, tmp_path / "a.npy")
        eventually(lambda: handle is not None and store._catalog[handle.key].pins == 1
                   and store._catalog[handle.key].save_pins == 0)
        assert store.status(handle)["device_resident"]
        gate.set()
        ticket.result(5)


def test_two_saves_of_one_frame_release_all_pins(tmp_path):
    with make_store(tmp_path) as store:
        handle = device_frame(store, "a", frame(6))
        first = store.request_save(handle, tmp_path / "a.npy")
        second = store.request_save(handle, tmp_path / "b.npy")
        first.result(5), second.result(5)
        eventually(lambda: store._catalog[handle.key].pins == 0)
        assert store._catalog[handle.key].save_pins == 0
        assert (tmp_path / "a.npy").exists() and (tmp_path / "b.npy").exists()


def test_compute_ram_reservation_never_flushes_on_its_own_thread(tmp_path):
    with make_store(tmp_path, ram_budget_bytes=2 * FRAME, gpu_budget_bytes=FRAME) as store:
        main = threading.get_ident()
        seen = []
        original = store._write_npy

        def write(entry, path, **options):
            seen.append(threading.get_ident())
            return original(entry, path, **options)

        store._write_npy = write
        handles = [store.publish_host(key(f"h{i}"), frame(i)) for i in range(6)]
        assert seen and main not in seen
        with store.acquire_host(handles[0]) as host:
            assert host[0, 0] == 0
        for handle in handles:
            store.discard(handle)


def test_arena_reclaim_runs_on_the_mover(tmp_path):
    with make_store(tmp_path) as store:
        main = threading.get_ident()
        seen = []
        original = store._backend.info

        def info():
            seen.append(threading.get_ident())
            return original()

        store._backend.info = info
        assert store.reclaim_gpu_contiguous(FRAME) is False
        assert seen and main not in seen


def test_frame_larger_than_ram_budget_uploads_directly(tmp_path):
    with make_store(tmp_path, ram_budget_bytes=0) as store:
        handles = register(store, sources(tmp_path, 2))
        for i, handle in enumerate(handles):
            with store.acquire_device(handle) as tensor:
                assert value_of(tensor) == i


def test_read_failure_reaches_compute_instead_of_hanging(tmp_path):
    with make_store(tmp_path) as store:
        handles = register(store, sources(tmp_path, 2))
        (tmp_path / "s0.npy").write_bytes(b"not a frame anymore")
        with pytest.raises(FrameStoreError):
            with store.acquire_device(handles[0]):
                pass
        # One unreadable frame does not poison the job.
        with store.acquire_device(handles[1]) as tensor:
            assert value_of(tensor) == 1


def test_failed_wanted_frame_only_fails_the_consumer_that_asks(tmp_path):
    with make_store(tmp_path) as store:
        handles = register(store, sources(tmp_path, 2))
        (tmp_path / "s0.npy").write_bytes(b"not a frame anymore")
        store.set_wanted(handles)
        eventually(lambda: store.status(handles[1])["device_resident"])
        store.discard(handles[0])


def test_close_with_reads_pending_does_not_hang(tmp_path):
    store = make_store(tmp_path, prefetch_workers=1)
    handles = register(store, sources(tmp_path, 8))
    store.set_wanted(handles)
    store.close(cancel=True, allow_cancelled_required=True)
    assert store._mover_thread is not None and not store._mover_thread.is_alive()


def test_mover_off_is_unchanged_default(tmp_path):
    with FrameStore(gpu_budget_bytes=2 * FRAME, ram_budget_bytes=2 * FRAME, write_queue_bytes=64,
                    transient_budget_bytes=16, chunk_bytes=16, temp_root=tmp_path, backend=FakeBackend()) as store:
        assert store.mover_enabled is False and store._mover_thread is None
        handles = [device_frame(store, f"f{i}", frame(i)) for i in range(3)]
        assert store.stats()["tier_timing"]["evict_for_gpu_compute"]["count"] >= 1
        for handle in handles:
            store.discard(handle)
