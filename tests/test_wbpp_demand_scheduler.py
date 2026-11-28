from pathlib import Path
import threading

import numpy as np
import pytest

from glass.engine.wbpp_demand_scheduler import PersistencePolicy
from glass.engine.wbpp_frame_store import FrameKey, FrameSpec, FrameStore, FrameStoreError
from glass.engine.wbpp_job_runtime import JobRuntime
from tests.test_wbpp_frame_store import FakeBackend, device_frame


def runtime(tmp_path, *, gpu=512, ram=512, mode="all", selected=(), backend=None):
    store = FrameStore(
        gpu_budget_bytes=gpu,
        ram_budget_bytes=ram,
        write_queue_bytes=512,
        transient_budget_bytes=64,
        chunk_bytes=16,
        backend=backend or FakeBackend(),
        temp_root=tmp_path,
        prefetch_workers=4,
    )
    return JobRuntime(
        store, output_dir=tmp_path / "out", checkpoint_policy=mode, checkpoint_stages=selected
    )


def disk_frames(rt, tmp_path, n):
    handles = []
    for i in range(n):
        path = tmp_path / f"raw{i}.npy"
        np.save(path, np.full((2, 2), i, dtype=np.float32))
        handles.append(
            rt.store.register_source(
                FrameKey(str(i), "raw", "npy"), path, FrameSpec((2, 2), np.float32)
            )
        )
    return handles


def test_all_fitting_future_frames_prefetch_without_eight_frame_limit(tmp_path):
    rt = runtime(tmp_path)
    frames = disk_frames(rt, tmp_path, 20)
    futures = rt.demand.lookahead(frames, 0, working_bytes=128)
    assert len(futures) == 20
    assert all(f.result(3) is not None for f in futures)
    assert rt.store.stats()["bytes_h2d"] == 20 * 16
    before = rt.store.stats()["bytes_disk_read"]
    rt.demand.enter_phase("next_scientific_step")
    assert not rt.demand.lookahead(frames, 0)
    for h in frames:
        with rt.store.acquire_device(h):
            pass
    assert rt.store.stats()["bytes_disk_read"] == before
    rt.close()


def test_partial_prefetch_keeps_declared_compute_headroom(tmp_path):
    rt = runtime(tmp_path, gpu=80, ram=0)
    frames = disk_frames(rt, tmp_path, 20)
    futures = rt.demand.lookahead(frames, 0, working_bytes=32)
    assert len(futures) == 3
    for f in futures:
        f.result(3)
    assert rt.store.capacity_snapshot()["gpu_available_bytes"] == 32
    with rt.store.workspace(32, "actual-compute"):
        assert (
            rt.store.prefetch_device(frames[3:4], speculative=True, reserve_bytes=32)[0].result(3)
            is None
        )
    rt.close()


def test_queued_prefetch_does_not_overbook_when_repeated(tmp_path):
    gate = threading.Event()
    backend = FakeBackend()
    original = backend.upload_bytes

    def slow(*args):
        gate.wait(3)
        return original(*args)

    backend.upload_bytes = slow
    rt = runtime(tmp_path, gpu=80, ram=0, backend=backend)
    frames = disk_frames(rt, tmp_path, 10)
    first = rt.demand.lookahead(frames, 0, working_bytes=32)
    assert len(first) == 3
    assert not rt.demand.lookahead(frames, 0, working_bytes=32)
    gate.set()
    for f in first:
        f.result(3)
    rt.close()


def test_task_ordinals_do_not_restart_at_phase_change(tmp_path):
    rt = runtime(tmp_path)
    frames = disk_frames(rt, tmp_path, 2)
    rt.demand.enter_phase("calibration")
    rt.demand.needed_next(frames)
    first = rt.store._catalog[frames[0].key].next_use
    rt.demand.enter_phase("registration")
    rt.demand.needed_next(frames)
    assert rt.store._catalog[frames[0].key].next_use > first
    assert rt.store.status(frames[0])["discarded"] is False
    rt.close()


def test_expired_production_hint_does_not_evict_imminent_registered_pixels(tmp_path):
    rt = runtime(tmp_path, gpu=32, ram=64)
    source = device_frame(rt.store, "post_cc", np.ones((2, 2), np.float32))
    rt.demand.produced(source)
    rt.demand.declare((source,), consumers=("drizzle",))
    rt.demand.enter_phase("registration")
    registered = device_frame(rt.store, "registered", np.full((2, 2), 2, np.float32))
    rt.demand.produced(registered)
    rt.demand.needed_next((registered,))
    with rt.store.workspace(16, "next-warp"):
        assert not rt.store.status(source)["device_resident"]
        assert rt.store.status(registered)["device_resident"]
        assert not rt.store.status(source)["discarded"]
        assert rt.store.status(source)["host_resident"]
    # A scheduling hint is not a last-use declaration: Drizzle still gets
    # the exact source and remains its only declared consumer.
    with rt.store.acquire_host(source) as pixels:
        np.testing.assert_array_equal(pixels, np.ones((2, 2), np.float32))
    rt.demand.consume(source, "drizzle")
    assert rt.demand.stats()["expired_next_use_hints"] == 1
    rt.close()


def test_explicit_future_hint_survives_until_its_phase_has_passed(tmp_path):
    rt = runtime(tmp_path)
    source = device_frame(rt.store, "drizzle", np.ones((2, 2), np.float32))
    rt.demand.postpone((source,), 3)
    future = rt.store._catalog[source.key].next_use
    for phase in ("registration", "LN", "drizzle"):
        rt.demand.enter_phase(phase)
        assert rt.store._catalog[source.key].next_use == future
    rt.demand.enter_phase("after_drizzle")
    assert rt.store._catalog[source.key].next_use is None
    assert not rt.store.status(source)["discarded"]
    rt.close()


def test_phase_headroom_reset_preserves_pending_retirement_charges(tmp_path):
    rt = runtime(tmp_path, gpu=80, ram=0)
    gate = threading.Event()
    source = device_frame(rt.store, "pending", np.ones((2, 2), np.float32))
    tensor = rt.store._backend.last
    tensor.consumer_gate = gate
    frames = disk_frames(rt, tmp_path, 3)
    rt.demand.reserve_working_set(64)
    try:
        with rt.store.workspace(32, "old-phase") as lease:
            lease.track(tensor)
        assert rt.store.budget_info()["gpu_pending_workspace_bytes"] == 32
        before = rt.store.capacity_snapshot()
        rt.demand.enter_phase("smaller-next-phase")
        after = rt.store.capacity_snapshot()
        assert after["gpu_available_bytes"] == before["gpu_available_bytes"] == 32
        assert after["workspace_bytes"] == before["workspace_bytes"] == 32
        assert after["prefetch_compute_reserve_bytes"] == 0
        assert rt.demand.stats()["workspace_reserve_bytes"] == 0
        futures = rt.demand.lookahead(frames, 0)
        assert len(futures) == 2
        for future in futures:
            future.result(3)
        assert rt.store.capacity_snapshot()["gpu_available_bytes"] == 0
        assert rt.store.status(source)["device_resident"]
    finally:
        gate.set()
        rt.close()


def test_gpu_then_ram_then_original_disk_and_ram_promotion_avoids_reread(tmp_path):
    rt = runtime(tmp_path, gpu=64, ram=32)
    frames = disk_frames(rt, tmp_path, 8)
    futures = rt.demand.lookahead(frames, 0, working_bytes=32)
    assert len(futures) == 4  # Two GPU, two RAM; remaining sources stay on disk.
    for f in futures:
        f.result(3)
    assert sum(rt.store.status(h)["device_resident"] for h in frames) == 2
    assert sum(rt.store.status(h)["host_resident"] for h in frames) == 2
    before = rt.store.stats()["bytes_disk_read"]
    rt.discard(frames[0])
    with rt.store.acquire_device(frames[2]):
        pass
    assert rt.store.stats()["bytes_disk_read"] == before
    assert all((tmp_path / f"raw{i}.npy").is_file() for i in range(8))
    rt.close()


def test_version_survives_until_its_last_declared_consumer(tmp_path):
    rt = runtime(tmp_path)
    h = device_frame(rt.store, "pre_sa", np.ones((2, 2), np.float32))
    rt.demand.declare((h,), consumers=("registration", "drizzle"))
    rt.demand.consume(h, "registration")
    assert not rt.store.status(h)["discarded"]
    rt.demand.enter_phase("integration")
    rt.demand.consume(h, "drizzle")
    assert rt.store.status(h)["discarded"]
    with pytest.raises(ValueError):
        rt.demand.consume(h, "undeclared")
    rt.close()


def test_reader_views_shared_only_for_same_immutable_version_and_profile(tmp_path):
    rt = runtime(tmp_path)
    source = device_frame(rt.store, "source", np.ones((2, 2), np.float32))
    view = device_frame(rt.store, "read", np.ones((2, 2), np.float32))
    rt.demand.publish_reader_view(source, "xisf", view)
    assert rt.demand.reader_view(source, "xisf") is view
    assert rt.demand.reader_view(source, "another-profile") is None
    rt.discard(view)
    assert rt.demand.reader_view(source, "xisf") is None
    rt.close()


def test_final_policy_omits_middle_bytes_but_always_drains_final(tmp_path):
    rt = runtime(tmp_path, mode="final")
    h = device_frame(rt.store, "image", np.ones((2, 2), np.float32))
    middle = rt.checkpoint(h, rt.output_dir / "calibrated/middle.npy")
    final = rt.checkpoint(h, rt.output_dir / "integration/final.npy", retention="final")
    assert middle["persistence"] == "omitted" and not middle["materialized"]
    rt.complete_required()
    assert final["persistence"] == "complete" and Path(final["path"]).is_file()
    assert not Path(middle["path"]).exists()
    assert len(rt.completed_artifacts()) == 1
    assert rt.stats()["demand"]["checkpoint_payload_bytes_avoided"] == 16
    rt.close()


def test_explicit_checkpoint_selection_is_materialized(tmp_path):
    rt = runtime(tmp_path, mode="final", selected=("registered",))
    h = device_frame(rt.store, "image", np.ones((2, 2), np.float32))
    a = rt.checkpoint(h, rt.output_dir / "registered/a.npy")
    b = rt.checkpoint(h, rt.output_dir / "calibrated/b.npy")
    rt.complete_required()
    assert a["persistence"] == "complete" and b["persistence"] == "omitted"
    rt.close()


def test_omitted_image_does_not_prevent_required_metadata_directory(tmp_path):
    rt = runtime(tmp_path, mode="final")
    h = device_frame(rt.store, "reference", np.ones((2, 2), np.float32))
    omitted = rt.checkpoint(h, rt.output_dir / "linear_pattern_reference" / "master.npy")
    metadata = rt.output_dir / "linear_pattern_reference" / "result.json"
    rt.defer_json(metadata, {"outputs": omitted})
    rt.complete_required()
    assert metadata.is_file()
    assert not Path(omitted["path"]).exists()
    rt.close()


def test_write_is_independent_of_next_device_consumer(tmp_path):
    entered = threading.Event()
    release = threading.Event()
    backend = FakeBackend()
    old = backend.download_bytes

    def slow(*args):
        entered.set()
        release.wait(3)
        return old(*args)

    backend.download_bytes = slow
    rt = runtime(tmp_path, backend=backend)
    h = device_frame(rt.store, "image", np.ones((2, 2), np.float32))
    ticket = rt.checkpoint(h, rt.output_dir / "final.npy", retention="final")
    assert entered.wait(1)
    with rt.store.acquire_device(h) as image:
        assert image.published and ticket["persistence"] == "pending"
    release.set()
    rt.complete_required()
    waits = rt.store.stats()["wait_seconds_by_owner"]
    assert set(waits) == {"compute", "background"}
    assert sum(waits.values()) == pytest.approx(rt.store.stats()["wait_seconds"])
    rt.close()


def test_failed_background_prefetch_propagates_and_retires_reservation(tmp_path):
    backend = FakeBackend()
    backend.fail_upload = True
    rt = runtime(tmp_path, backend=backend)
    frames = disk_frames(rt, tmp_path, 1)
    with pytest.raises(OSError):
        rt.demand.lookahead(frames, 0)[0].result(3)
    with pytest.raises(FrameStoreError):
        rt.close(cancel=True)
    assert rt.store.stats()["gpu_live_bytes"] == 0


def test_copy_ahead_failure_drains_owned_buffers_and_preserves_original(tmp_path):
    backend = FakeBackend()
    original_download = backend.download_bytes
    calls = 0
    lock = threading.Lock()

    def failing_copy(*args):
        nonlocal calls
        with lock:
            calls += 1
            current = calls
        if current == 2:
            raise OSError("injected second copy failure")
        return original_download(*args)

    backend.download_bytes = failing_copy
    rt = runtime(tmp_path, backend=backend)
    h = device_frame(rt.store, "large", np.ones((4, 4), np.float32))
    rt.checkpoint(h, rt.output_dir / "large.npy", retention="final")
    with pytest.raises((OSError, FrameStoreError)):
        rt.close()
    assert rt.store.stats()["transient_live_bytes"] == 0
    assert rt.store.stats()["queued_write_bytes"] == 0
    assert not (rt.output_dir / "large.npy").exists()


def test_cancel_drains_running_copy_before_releasing_source(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    entered = threading.Event()
    release = threading.Event()
    backend = FakeBackend()
    original = backend.download_bytes

    def paused_copy(*args):
        entered.set()
        release.wait(3)
        return original(*args)

    backend.download_bytes = paused_copy
    rt = runtime(tmp_path, backend=backend)
    h = device_frame(rt.store, "large", np.ones((4, 4), np.float32))
    rt.checkpoint(h, rt.output_dir / "large.npy", retention="final")
    assert entered.wait(1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        close = pool.submit(rt.store.close, cancel=True, timeout=3)
        assert not close.done()
        assert rt.store.stats()["transient_live_bytes"] > 0
        release.set()
        try:
            close.result(3)
        except FrameStoreError:
            pass  # Cancellation of a required pending save is reported.
    assert rt.store.stats()["transient_live_bytes"] == 0
    assert rt.store.stats()["gpu_live_bytes"] == 0


@pytest.mark.parametrize("mode,selected", [("invalid", ()), ("final", ("unknown",))])
def test_closed_persistence_policy_rejects_invalid_values(mode, selected):
    with pytest.raises(ValueError):
        PersistencePolicy(mode, selected)


def test_public_set_next_use_declares_and_updates_store_sequence(tmp_path):
    rt = runtime(tmp_path)
    frame = device_frame(rt.store, "public_hint", np.ones((2, 2), np.float32))
    rt.demand.set_next_use(frame, (rt.demand.phase << 32) + 42)
    assert rt.store._catalog[frame.key].next_use == (rt.demand.phase << 32) + 42
    rt.close()
