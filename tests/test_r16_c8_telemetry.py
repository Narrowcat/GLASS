"""CPU regression tests for R16 c8 telemetry (zero behavioral change)."""
from __future__ import annotations

import numpy as np

from glass.engine import wbpp_final_integration as final, wbpp_gpu
from glass.engine.wbpp_frame_store import FrameKey, FrameStore
from tests import test_wbpp_final_integration_store as protocol
from tests.test_wbpp_final_integration_arena_c7 import _ArenaFakeTransfer, _publish_inputs, _read_outputs
from tests.test_wbpp_independent_store import prepared, run, science  # noqa: F401


def test_integration_input_transports_all_device_telemetry(monkeypatch, tmp_path):
    protocol.backend(monkeypatch)
    native = wbpp_gpu._backend()
    images = np.arange(3 * 8 * 6, dtype=np.float32).reshape(3, 8, 6) / np.float32(250)
    settings = {"rejection": "gesd", "generateRejectionMaps": False}

    ctx = _ArenaFakeTransfer()
    native.final_integration_allocate_plane = lambda c, w, h, dt: c.allocate((h, w), dt)
    with FrameStore(
        gpu_budget_bytes=8 * 1024**2,
        ram_budget_bytes=2 * 1024**2,
        write_queue_bytes=65536,
        transient_budget_bytes=65536,
        chunk_bytes=16384,
        backend=ctx,
        temp_root=tmp_path / "all_dev",
    ) as store:
        handles = _publish_inputs(store, ctx, images, device=True)
        res = final.integrate_store_gpu(
            store,
            handles,
            [None] * 3,
            [1.0] * 3,
            output_key=FrameKey("master", 1, "process_pixels"),
            tile_rows=4,
            normalization="none",
            wbpp_parameters=settings,
        )
        tr = res.audit["input_transports"]
        assert tr["device_stripes"] == 6
        assert tr["host_or_disk_stripes"] == 0
        assert tr["host_from"] == {"ram": 0, "device": 0, "disk": 0}
        assert tr["host_read_s"] == 0.0
        assert tr["mask_host_read_s"] == 0.0
        assert tr["tile_loop_s"] >= 0.0


def test_integration_input_transports_mixed_ram_disk_and_mask_stripes(monkeypatch, tmp_path):
    protocol.backend(monkeypatch)
    native = wbpp_gpu._backend()
    images = np.arange(3 * 8 * 6, dtype=np.float32).reshape(3, 8, 6) / np.float32(250)
    images[0, 1, 1] = 0.0
    settings = {
        "rejection": "gesd",
        "generateRejectionMaps": True,
        "largeScaleClipLow": False,
        "largeScaleClipHigh": True,
        "largeScaleClipHighProtectedLayers": 1,
        "largeScaleClipHighGrowth": 1,
        "evaluateSNR": False,
    }

    ref_ctx = _ArenaFakeTransfer()
    native.final_integration_allocate_plane = lambda c, w, h, dt: c.allocate((h, w), dt)

    def expand_and_copy_ref(src, **kw):
        out = ref_ctx.allocate(src.shape, src.dtype)
        out.array[:] = src.array
        out.published = True
        return out

    native.final_expand_rejection_tensor = expand_and_copy_ref
    with FrameStore(
        gpu_budget_bytes=8 * 1024**2,
        ram_budget_bytes=2 * 1024**2,
        write_queue_bytes=65536,
        transient_budget_bytes=65536,
        chunk_bytes=16384,
        backend=ref_ctx,
        temp_root=tmp_path / "ref",
    ) as ref_store:
        ref_handles = _publish_inputs(ref_store, ref_ctx, images, device=True)
        ref_res = final.integrate_store_gpu(
            ref_store,
            ref_handles,
            [None] * 3,
            [1.0] * 3,
            output_key=FrameKey("master", 1, "process_pixels"),
            tile_rows=4,
            normalization="none",
            return_rejection_masks=True,
            wbpp_parameters=settings,
        )
        ref_outs, _ = _read_outputs(ref_store, ref_res)

    # Mixed run: demote frames 1 (RAM) & 2 (disk) right at begin_tile(0, ...) so they are
    # guaranteed non-resident during the tile loop, and demote expanded masks before pass 1.
    ctx = _ArenaFakeTransfer()
    native.final_integration_allocate_plane = lambda c, w, h, dt: c.allocate((h, w), dt)

    def expand_and_copy(src, **kw):
        out = ctx.allocate(src.shape, src.dtype)
        out.array[:] = src.array
        out.published = True
        return out

    native.final_expand_rejection_tensor = expand_and_copy
    with FrameStore(
        gpu_budget_bytes=8 * 1024**2,
        ram_budget_bytes=images[0].nbytes + 32,  # holds exactly 1 float32 frame in RAM
        write_queue_bytes=65536,
        transient_budget_bytes=65536,
        chunk_bytes=16384,
        backend=ctx,
        temp_root=tmp_path / "mixed",
    ) as store:
        handles = _publish_inputs(store, ctx, images, device=True)
        # Demote handles[2] then handles[1]: handles[1] evicts handles[2] from RAM -> disk!
        assert store.demote_to_host(handles[2])
        assert store.demote_to_host(handles[1])

        orig_discard = store.discard

        def discard_and_demote_expanded(handle):
            orig_discard(handle)
            for entry in list(store._catalog.values()):
                if ":ii:mask" in str(entry.handle.key.version) and entry.device is not None:
                    store.demote_to_host(entry.handle)

        monkeypatch.setattr(store, "discard", discard_and_demote_expanded)

        # Prevent reference statistics pass from leaving h1/h2 on GPU: re-demote right after workspace creation
        orig_create_ws = native.create_final_integration_workspace

        def create_ws_and_demote(*a, **kw):
            ws = orig_create_ws(*a, **kw)
            store.demote_to_host(handles[2])
            store.demote_to_host(handles[1])
            return ws

        native.create_final_integration_workspace = create_ws_and_demote

        res = final.integrate_store_gpu(
            store,
            handles,
            [None] * 3,
            [1.0] * 3,
            output_key=FrameKey("master", 1, "process_pixels"),
            tile_rows=4,
            normalization="none",
            return_rejection_masks=True,
            wbpp_parameters=settings,
        )
        outs, _ = _read_outputs(store, res)

    tr = res.audit["input_transports"]
    assert tr["device_stripes"] == 4
    assert tr["host_or_disk_stripes"] == 8
    assert tr["host_from"]["ram"] >= 2
    assert tr["host_from"]["disk"] >= 2
    assert tr["host_from"]["device"] == 0
    assert sum(tr["host_from"].values()) == tr["host_or_disk_stripes"]
    assert tr["host_read_s"] >= 0.0
    assert tr["mask_host_read_s"] >= 0.0
    assert tr["tile_loop_s"] >= 0.0
    for name in ref_outs:
        np.testing.assert_array_equal(outs[name].view(np.uint8), ref_outs[name].view(np.uint8))


def test_registration_progress_reports_drizzle_grid_nbytes_once(tmp_path, science):  # noqa: F811
    _, events, _ = run(tmp_path, science)
    grid_events = [e for e in events if e[0] == "drizzle_grid_nbytes"]
    assert len(grid_events) == 1
    stage, status, detail = grid_events[0]
    assert stage == "drizzle_grid_nbytes"
    assert status == "succeeded"
    assert detail["drizzle_grid_nbytes"] == 3 * 3 * 2 * 8
    assert detail["drizzle_grid_nbytes"] >= 0
    assert detail["shape"] == [3, 3, 2]
