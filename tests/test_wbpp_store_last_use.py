"""Last-use retirement preserves dependencies, writers and original files."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest

from glass.engine.wbpp_frame_store import FrameHandle, FrameKey, FrameStore, FrameStoreError
from glass.engine.wbpp_job_runtime import PROCESS_F32, XISF_F32
from glass import wbpp_independent_drizzle as original_driver
from glass import wbpp_independent_integration_store as original_integration
from glass.engine import wbpp_drizzle_integration as engine, wbpp_final_integration as ii
from tests.test_wbpp_independent_integration_store import graph as _graph_fixture, Tensor, Transfers

candidate = original_integration
driver = original_driver

@pytest.fixture(name="graph")
def graph_fixture(tmp_path, monkeypatch):
    yield from _graph_fixture.__wrapped__(tmp_path, monkeypatch)

def run(module, graph, params):
    return module.normalize_integrate_store(graph.ids, graph.paths, {}, graph.document,
        params, graph.request, graph.output, lambda *event: graph.events.append(event), {}, [], context=graph.context)

def enable_di(graph, monkeypatch, *, expect_cleanup=True):
    graph.context["group_parameters"] = {"drizzleData.enabled": True, "drizzleData.scale": 2}
    graph.context["drizzle_source_handles"] = {
        sid: graph.store.publish_host(FrameKey(sid, "post_cc.pre_sa.read", XISF_F32),
                                     np.full((256, 256), .2, np.float32)) for sid in graph.ids}
    graph.context["registration_products"] = {sid: {"matrix": np.eye(3)} for sid in graph.ids}
    seen = []
    def integrate(sources, matrices, *, models, rejection_masks, **options):
        assert all(graph.store.status(handle)["discarded"] is expect_cleanup
                   for handle in graph.context["registered_handles"].values())
        ii_pixels = next(entry.handle for key, entry in graph.store._catalog.items()
                         if key.version == "final_integration")
        assert graph.store.status(ii_pixels)["discarded"] is expect_cleanup
        for index in range(len(sources)):
            with ExitStack() as leases:
                source = leases.enter_context(sources.acquire(index))
                model = leases.enter_context(models.acquire(index))
                mask = leases.enter_context(rejection_masks.acquire(index))
                assert source.data.shape == (256, 256) and mask.dtype == np.uint8
                if model is not None:
                    assert isinstance(model.scaling, Tensor)
                source = model = mask = None
            handle = sources.handles[index]
            if expect_cleanup:
                assert graph.store.status(handle)["discarded"]
            seen.append(handle)
        if expect_cleanup:
            count = sources.info()["last_use_discarded_frames"]
            assert type(count) is int and count == len(sources)
        return SimpleNamespace(pixels=Tensor(np.ones((512, 512), np.float32), graph.context["job_transfer_context"]),
            weights=Tensor(np.ones((512, 512), np.float32), graph.context["job_transfer_context"]), audit={"frames": len(sources)})
    monkeypatch.setattr(engine, "integrate_drizzle_gpu", integrate)
    monkeypatch.setattr(engine, "drizzle_memory_requirements", lambda *args, **options: {
        "transient_workspace_bytes": 1024,
        "workspace_bytes_excluding_borrowed_source": 2 * 512 * 512 * 4 + 1024})
    if expect_cleanup:
        monkeypatch.setattr(original_driver, "run_drizzle_integration", driver.run_drizzle_integration)
    return seen

@pytest.mark.parametrize("ln", [False, True])
def test_candidate_retires_dead_ii_inputs_and_preserves_actual_di_consumers(graph, monkeypatch, ln):
    seen = enable_di(graph, monkeypatch)
    result = run(candidate, graph, {"localNormalization": ln, "subframeWeightingEnabled": False,
                                   "imageRegistration": True})
    assert len(seen) == 3 and result["primary_output"] == "drizzle_pixels"
    assert all(graph.store.status(h)["discarded"] for h in graph.context["drizzle_source_handles"].values())
    graph.runtime.complete_required()
    assert all(Path(path).exists() for path in result["outputs"].values())

def test_no_registration_read_versions_retire_after_ii_without_di(graph):
    reads = {sid: graph.store.publish_host(FrameKey(sid, "post_cc.pre_sa.read", XISF_F32),
                        np.full((256, 256), .2, np.float32)) for sid in graph.ids}
    graph.context["registered_read_handles"] = reads
    graph.context["drizzle_source_handles"] = {}
    graph.context["group_parameters"] = {"drizzleData.enabled": True}
    result = run(candidate, graph, {"localNormalization": False, "subframeWeightingEnabled": False,
                                   "imageRegistration": False})
    assert result["primary_output"] == "pixels"
    assert all(graph.store.status(h)["discarded"] for h in reads.values())
    assert all(graph.store.status(h)["discarded"] for h in graph.context["registered_handles"].values())

def test_stage_only_path_keeps_established_registered_handle_behavior(graph):
    result = run(candidate, graph, {"integrate": False, "subframeWeightingEnabled": False,
                                   "localNormalizationGenerateImages": True})
    assert result["last_requested_stage"] == "local_normalization"
    assert not any(call[0] == "integrate" for call in graph.calls)
    assert all(not graph.store.status(h)["discarded"] for h in graph.context["registered_handles"].values())
    graph.runtime.complete_required()

def test_failed_final_ii_has_no_premature_last_use_cleanup(graph, monkeypatch):
    def fail(*args, **options):
        raise ii.IntegrationDataError("mock final integration failure")
    monkeypatch.setattr(ii, "integrate_store_gpu", fail)
    with pytest.raises(ii.IntegrationDataError):
        run(candidate, graph, {"localNormalization": False, "subframeWeightingEnabled": False})
    assert all(not graph.store.status(h)["discarded"] for h in graph.context["registered_handles"].values())

def test_external_ln_original_preserved_and_imported_process_retired_after_ii(graph, tmp_path):
    external = tmp_path / "external.npy"
    np.save(external, np.full((256, 256), .1, np.float32))
    before = external.read_bytes()  # Only this test-created payload, never live SCI data.
    graph.chosen["references"] = [{"path": str(external)}]
    run(candidate, graph, {"subframeWeightingEnabled": False})
    imported = next(entry.handle for key, entry in graph.store._catalog.items() if key.version == "external_ln.process")
    assert graph.store.status(imported)["discarded"]
    decoded = next(entry.handle for key, entry in graph.store._catalog.items() if key.version == "external_ln.decode")
    assert graph.store.status(decoded)["discarded"]
    graph.runtime.complete_required()
    assert external.read_bytes() == before

def test_external_decode_with_another_declared_owner_remains_available(graph, tmp_path):
    external = tmp_path / "shared_reference.npy"
    np.save(external, np.full((256, 256), .1, np.float32))
    retained = []
    def loader(path, source_id, version, **options):
        handle = graph.store.publish_host(FrameKey(source_id, version, "explicit-reference-f32"),
                                         np.full((256, 256), .1, np.float32))
        graph.store.retain(handle)
        retained.append(handle)
        return handle, {"path": str(path), "source": "explicit_user_reference"}
    graph.context["external_handle_loader"] = loader
    graph.chosen["references"] = [{"path": str(external)}]
    run(candidate, graph, {"subframeWeightingEnabled": False})
    assert len(retained) == 1
    handle = retained[0]
    assert not graph.store.status(handle)["discarded"]
    assert graph.store.status(handle)["logical_references"] == 1
    with graph.store.acquire_device(handle) as pixels:
        np.testing.assert_array_equal(pixels.data, np.full((256, 256), .1, np.float32))
    graph.store.release(handle)
    graph.store.discard(handle)

def test_external_decode_is_not_discarded_when_clone_fails(graph, tmp_path, monkeypatch):
    external = tmp_path / "failed_reference.npy"
    np.save(external, np.full((256, 256), .1, np.float32))
    graph.chosen["references"] = [{"path": str(external)}]
    def fail_clone(*args):
        raise RuntimeError("clone copy submission failed")
    monkeypatch.setattr(graph.context["job_transfer_context"], "clone", fail_clone)
    with pytest.raises(RuntimeError, match="copy submission failed"):
        run(candidate, graph, {"subframeWeightingEnabled": False})
    decoded = next(entry.handle for key, entry in graph.store._catalog.items() if key.version == "external_ln.decode")
    assert not graph.store.status(decoded)["discarded"]
    assert external.exists()

def small_store(tmp_path):
    backend = Transfers()
    return FrameStore(gpu_budget_bytes=256, ram_budget_bytes=128, write_queue_bytes=64,
        transient_budget_bytes=16, chunk_bytes=16, backend=backend, temp_root=tmp_path / "owned")

def source(store, sid):
    return store.publish_device(FrameKey(sid, "post_cc.pre_sa.read", XISF_F32),
        Tensor(np.arange(8, dtype=np.float32).reshape(2, 4), store.transfer_context))

def eventually(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(.005)

def test_per_frame_native_consumer_event_keeps_retirement_bytes_charged(tmp_path):
    store = small_store(tmp_path)
    gate, second_gate, first_done = threading.Event(), threading.Event(), threading.Event()
    try:
        a, b = source(store, "a"), source(store, "b")
        tensor = store._lookup(a).device
        def synchronize():
            assert gate.wait(3)
            first_done.set()
            assert second_gate.wait(3)
        tensor.synchronize = synchronize
        tensor = None
        with driver.LeasedDrizzleSources(store, ["a", "b"], {"a": a, "b": b}, retire_after_use=True) as sources:
            with sources.acquire(0) as image:
                assert image.dtype == np.float32
                del image
            assert store.status(a)["discarded"] and not store.status(b)["discarded"]
            assert store.budget_info()["gpu_pending_retirement_bytes"] == a.spec.nbytes
            assert store.budget_info()["gpu_live_bytes"] == a.spec.nbytes + b.spec.nbytes
            gate.set()
            assert first_done.wait(3)
            assert store.budget_info()["gpu_live_bytes"] == a.spec.nbytes + b.spec.nbytes
            second_gate.set()
            eventually(lambda: store.budget_info()["gpu_live_bytes"] == b.spec.nbytes)
            with sources.acquire(1) as image:
                assert image.dtype == np.float32
                del image
        eventually(lambda: store.budget_info()["gpu_live_bytes"] == 0)
    finally:
        gate.set()
        second_gate.set()
        store.close()

def test_duplicate_and_external_logical_owners_protect_source_aliases(tmp_path):
    with small_store(tmp_path) as store:
        a, b = source(store, "a"), source(store, "b")
        store.retain(b)  # Another future consumer's owner.
        with driver.LeasedDrizzleSources(store, ["a", "a", "b"], {"a": a, "b": b}, retire_after_use=True) as sources:
            with sources.acquire(0):
                pass
            assert not store.status(a)["discarded"]
            with sources.acquire(1):
                pass
            assert store.status(a)["discarded"]
            with pytest.raises(ValueError, match="single-pass"):
                with sources.acquire(1):
                    pass
            with sources.acquire(2):
                pass
            assert not store.status(b)["discarded"] and store.status(b)["logical_references"] == 1
            count = sources.info()["last_use_discarded_frames"]
            assert type(count) is int and count == 1  # One immutable alias, not two submissions.
        store.release(b)
        store.discard(b)  # Stage-level fallback after all aliased owners finish.

def test_prequeued_checkpoint_finishes_after_per_frame_discard(tmp_path, monkeypatch):
    store = small_store(tmp_path)
    gate, started = threading.Event(), threading.Event()
    original = store._write_npy
    def blocked(*args, **options):
        started.set()
        assert gate.wait(3)
        return original(*args, **options)
    monkeypatch.setattr(store, "_write_npy", blocked)
    try:
        a = source(store, "a")
        path = tmp_path / "checkpoint.npy"
        ticket = store.request_save(a, path)
        assert started.wait(3)
        with driver.LeasedDrizzleSources(store, ["a"], {"a": a}, retire_after_use=True) as sources:
            with sources.acquire(0) as image:
                assert image.dtype == np.float32
                del image
        assert store.status(a)["discarded"] and not ticket.future.done()
        assert store.status(a)["leases"] >= 1
        with pytest.raises(FrameStoreError, match="discarded"):
            with store.acquire_device(a):
                pass
        gate.set()
        ticket.result(3)
        np.testing.assert_array_equal(np.load(path), np.arange(8, dtype=np.float32).reshape(2, 4))
        eventually(lambda: store.budget_info()["gpu_live_bytes"] == 0)
        assert path.exists()
    finally:
        gate.set()
        store.close()

def test_disabled_per_frame_policy_preserves_original_provider_lifetime(tmp_path):
    with small_store(tmp_path) as store:
        a = source(store, "a")
        with driver.LeasedDrizzleSources(store, ["a"], {"a": a}) as sources:
            with sources.acquire(0):
                pass
            with sources.acquire(0):
                pass
        assert not store.status(a)["discarded"] and store.status(a)["logical_references"] == 0
        assert sources.info() == {"policy": "shared_job_frame_store_device_lease", "frames": 1,
            "acquisitions": 2, "normalization_repeated": False,
            "version": "post_cc.pre_sa.read", "reader_profile": "xisf-default-f32"}

def test_registered_identity_alias_of_di_source_is_protected_until_di(graph, monkeypatch):
    graph.context["group_parameters"] = {"drizzleData.enabled": True, "drizzleData.scale": 2}
    aliases = {sid: graph.store.publish_host(FrameKey(sid, "post_cc.pre_sa.read", XISF_F32),
                   np.full((256, 256), .2, np.float32)) for sid in graph.ids}
    graph.context["drizzle_source_handles"] = aliases
    graph.context["registered_handles"] = aliases
    original_ii = ii.integrate_store_gpu
    def fake_ii(store, inputs, *args, **options):
        # The CPU science stub expects PROCESS labels; proxy headers never
        # enter the real catalog or materialize pixels. The caller retains the
        # original alias identities whose last-use protection is under test.
        proxies = [FrameHandle(h.job_id, FrameKey(h.key.source_id, h.key.version, PROCESS_F32),
                               h.spec, h._token) for h in inputs]
        return original_ii(store, proxies, *args, **options)
    monkeypatch.setattr(ii, "integrate_store_gpu", fake_ii)
    def dispatch(metadata, masks, models, shape, context, output, progress, **options):
        assert all(not graph.store.status(h)["discarded"] for h in aliases.values())
        return SimpleNamespace(pixels=Tensor(np.ones((512, 512), np.float32), graph.context["job_transfer_context"]),
            weights=Tensor(np.ones((512, 512), np.float32), graph.context["job_transfer_context"]), audit={})
    monkeypatch.setattr(original_driver, "run_drizzle_integration", dispatch)
    monkeypatch.setattr(engine, "drizzle_memory_requirements", lambda *args, **options: {
        "transient_workspace_bytes": 1024,
        "workspace_bytes_excluding_borrowed_source": 2 * 512 * 512 * 4 + 1024})
    run(candidate, graph, {"localNormalization": False, "subframeWeightingEnabled": False,
                          "imageRegistration": True})
    assert all(graph.store.status(h)["discarded"] for h in aliases.values())

def test_post_ii_discard_drains_registered_checkpoint_and_native_consumer(graph, monkeypatch):
    writer_gate, started, gpu_gate = threading.Event(), threading.Event(), threading.Event()
    a = graph.context["registered_handles"]["a"]
    original = graph.store._write_npy
    path = graph.output / "registered_a.npy"
    def blocked(entry, target, **options):
        if Path(target) == path:
            started.set()
            assert writer_gate.wait(3)
        return original(entry, target, **options)
    monkeypatch.setattr(graph.store, "_write_npy", blocked)
    try:
        with graph.store.acquire_device(a) as tensor:
            tensor.synchronize = lambda: gpu_gate.wait(3)
            tensor = None
        artifact = graph.runtime.checkpoint(a, path)
        assert started.wait(3)
        run(candidate, graph, {"localNormalization": False, "subframeWeightingEnabled": False})
        assert graph.store.status(a)["discarded"] and graph.store.status(a)["leases"] >= 1
        assert artifact["persistence"] == "pending"
        writer_gate.set()
        graph.runtime.complete_required()
        assert artifact["persistence"] == "complete"
        np.testing.assert_array_equal(np.load(path), np.full((256, 256), .1, np.float32))
        assert graph.store.budget_info()["gpu_pending_retirement_bytes"] >= a.spec.nbytes
        gpu_gate.set()
        eventually(lambda: graph.store.budget_info()["gpu_pending_retirement_bytes"] == 0)
    finally:
        writer_gate.set()
        gpu_gate.set()

def test_inactive_di_source_retires_before_di_and_active_alias_stays_protected(graph, monkeypatch):
    seen = enable_di(graph, monkeypatch)
    active = list(graph.ids)
    extra = "inactive"
    graph.ids.append(extra)
    process = graph.store.publish_host(FrameKey(extra, "registered.process", PROCESS_F32),
                                      np.full((256, 256), .2, np.float32))
    presource = graph.store.publish_host(FrameKey(extra, "post_cc.pre_sa.read", XISF_F32),
                                        np.full((256, 256), .2, np.float32))
    graph.context["registered_handles"][extra] = process
    graph.context["drizzle_source_handles"][extra] = presource
    graph.paths[extra] = str(graph.output / "unused_registered.npy")
    original_ii = ii.integrate_store_gpu
    def filtered(*args, **options):
        result = original_ii(*args, **options)
        result.audit["active_frame_ids"] = active
        result.drizzle_metadata["source_ids"] = active
        for key in ("weights", "locations", "reference_locations", "scales", "pedestals"):
            result.drizzle_metadata[key] = result.drizzle_metadata[key][:len(active)]
        return result
    monkeypatch.setattr(ii, "integrate_store_gpu", filtered)
    original_dispatch = original_driver.run_drizzle_integration
    def checked(*args, **options):
        assert graph.store.status(presource)["discarded"]
        return original_dispatch(*args, **options)
    monkeypatch.setattr(original_driver, "run_drizzle_integration", checked)
    run(candidate, graph, {"localNormalization": False, "subframeWeightingEnabled": False,
                          "imageRegistration": True})
    assert len(seen) == 3 and graph.store.status(process)["discarded"]
