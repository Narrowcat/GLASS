"""CPU protocol tests for globally budgeted ordinary ImageIntegration."""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_final_integration as final, wbpp_gpu
from glass.engine.wbpp_frame_store import FrameKey, FrameSpec, FrameHandle, CapacityError


class Tensor:
    def __init__(self, array):
        self.array = array
        self.shape, self.dtype, self.nbytes = array.shape, array.dtype, array.nbytes
        self.published = False

    def __array__(self, *args, **kwargs):
        raise AssertionError("device tensors must never be implicitly materialized")


class Store:
    job_id = "global-ii-test"
    device_id = 0
    transient_budget_bytes = 1024**2
    gpu_budget_bytes = 1024**3

    def __init__(self, mask_tier="device"):
        self.transfer_context = object()
        self.mask_tier = mask_tier
        self.entries, self.reservations, self.labels, self.reads, self.discarded = {}, [], [], [], []
        self.pins = self.peak_pins = self.workspaces = 0

    def add(self, key, array, device=True):
        handle = FrameHandle(self.job_id, key, FrameSpec(tuple(array.shape), array.dtype), str(len(self.entries)))
        tensor = Tensor(array.copy()) if device else None
        if tensor: tensor.published = True
        self.entries[handle] = dict(array=array.copy(), tensor=tensor)
        return handle

    @contextmanager
    def acquire_device(self, handle):
        entry = self.entries[handle]
        if entry["tensor"] is None:
            entry["tensor"] = Tensor(entry["array"])
            entry["tensor"].published = True
        self.pins += 1
        self.peak_pins = max(self.peak_pins, self.pins)
        try: yield entry["tensor"]
        finally: self.pins -= 1

    @contextmanager
    def try_acquire_device(self, handle):
        if self.entries[handle]["tensor"] is None:
            yield None
        else:
            with self.acquire_device(handle) as tensor: yield tensor

    def read_rows(self, handle, first, rows, target):
        assert target.nbytes <= self.transient_budget_bytes
        self.reads.append((handle, first, rows))
        target[:] = self.entries[handle]["array"][first:first + rows]

    def budget_info(self):
        return dict(gpu_budget_bytes=self.gpu_budget_bytes, gpu_available_bytes=self.gpu_budget_bytes // 2,
                    gpu_producer_bytes=0, gpu_workspace_bytes=self.workspaces)

    @contextmanager
    def workspace(self, nbytes, label=""):
        self.workspaces += nbytes
        self.labels.append((label, nbytes))
        try: yield SimpleNamespace(track=lambda tensor: None)
        finally: self.workspaces -= nbytes

    def reserve_producer(self, key, spec, *, device=True):
        is_mask = "mask" in key.reader_profile
        if is_mask and (device and self.mask_tier != "device" or not device and self.mask_tier == "disk"):
            raise CapacityError("injected tier exhaustion")
        return Producer(self, key, spec, "device" if device else "host")

    def reserve_disk_producer(self, key, spec):
        return Producer(self, key, spec, "disk")

    def discard(self, handle):
        if handle not in self.discarded: self.discarded.append(handle)


class Producer:
    def __init__(self, store, key, spec, kind):
        self.store, self.key, self.spec, self.kind = store, key, spec, kind
        self.array = np.empty(spec.shape, spec.dtype)
        self.done, self.aborted, self.next_row = False, False, 0
        store.reservations.append(self)

    def __enter__(self): return self

    def __exit__(self, *_):
        if not self.done: self.aborted = True

    def write_rows(self, row, stripe):
        assert row == self.next_row and stripe.nbytes <= self.store.transient_budget_bytes
        self.array[row:row + len(stripe)] = stripe
        self.next_row += len(stripe)

    def publish(self, tensor=None, retain=0):
        if self.kind == "disk": assert self.next_row == self.spec.shape[0]
        self.done = True
        array = self.array if tensor is None else tensor.array
        return self.store.add(self.key, array, device=self.kind == "device")


def backend(monkeypatch, fail=False):
    workspaces = []

    class Workspace:
        def __init__(self, models, weights, thresholds, iterations, width, height, rows, options, **kwargs):
            self.count, self.width, self.height, self.options = len(weights), width, height, options
            self.closed, self.calls = False, 0
            self.weights = weights
            workspaces.append(self)

        def begin_tile(self, y, rows, override):
            self.y, self.rows, self.override = y, rows, override
            self.planes, self.masks = {}, {}

        def stage_frame(self, index, source, rejection=False):
            if isinstance(source, Tensor): source = source.array[self.y:self.y + self.rows]
            (self.masks if rejection else self.planes)[index] = source.copy()

        def finish_tile(self, destinations, masks):
            if fail is True or self.calls + 1 == fail: raise RuntimeError("injected integration failure")
            assert len(self.planes) == self.count
            if self.override: assert len(self.masks) == self.count
            source = np.stack([self.planes[i] for i in range(self.count)])
            master = np.float32(np.mean(source, axis=0, dtype=np.float64))
            for name, tensor in destinations.items():
                tensor.array[self.y:self.y + self.rows] = self.count if name == "coverage" else master if name == "pixels" else 0
            self.result_masks = np.zeros(source.shape, np.uint8)
            self.result_masks[source == 0] = 4
            for i, tensor in enumerate(masks):
                if tensor is not None: tensor.array[self.y:self.y + self.rows] = self.result_masks[i]
            self.calls += 1
            return {"minimum": float(master.min()), "maximum": float(master.max()), "counts": {"fallback_pixels": 0}}

        def mask_rows(self, index): return self.result_masks[index].copy()
        def info(self): return {"tile_calls": self.calls, "closed": self.closed, "allocated_bytes": 1000}
        def close(self): self.closed = True

    def publish(tensor, minimum=0, maximum=1, normalize=False):
        tensor.published = True

    def weights(raw, minimum, pedestals, dn, **kwargs):
        values = raw * (1. / raw.max())
        return {"normalized_weights": values, "selected": (values > 0) & (values >= minimum),
                "normalized_pedestals": pedestals / 65535 if dn else pedestals}

    def statistics(tensor, usable=True):
        return np.array([.2, .01, .01, .02, .02, tensor.array.size])

    native = SimpleNamespace(
        final_integration_weights=weights,
        final_integration_tensor_statistics=statistics,
        final_integration_metadata=lambda statistics, weights, *args, **kwargs: {"statistics": statistics,
            "drizzle_table": np.column_stack([statistics[:, 0], statistics[:, 0], np.ones(len(weights)), np.zeros(len(weights)), weights])},
        final_integration_workspace_requirements=lambda models, weights, thresholds, iterations, width, height, rows, options, **kwargs:
            {"reserve_bytes": 4096 + rows * width * len(weights) * 80, "allocated_bytes": rows * width * len(weights) * 64},
        final_integration_memory_info=lambda device: {"free_bytes": 24 * 1024**3, "total_bytes": 32 * 1024**3},
        final_integration_allocate_plane=lambda context, width, height, dtype: Tensor(np.empty((height, width), dtype)),
        final_integration_publish_plane=publish,
        create_final_integration_workspace=Workspace,
        final_large_scale_workspace_bytes=lambda width, height, layers: width * height * 16,
        final_expand_rejection_tensor=lambda source, **kwargs: Tensor(source.array.copy()),
    )
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: native)
    return workspaces


@pytest.mark.parametrize("mask_tier", ["device", "host", "disk"])
def test_mixed_store_inputs_outputs_and_budgeted_masks(monkeypatch, mask_tier):
    workspaces = backend(monkeypatch)
    store = Store(mask_tier)
    images = np.arange(3 * 9 * 7, dtype=np.float32).reshape(3, 9, 7) / np.float32(300)
    handles = [store.add(FrameKey(str(i), "registered", "process_pixels"), image, device=i != 1)
               for i, image in enumerate(images)]
    result = final.integrate_store_gpu(store, handles, [None] * 3, [1.] * 3,
        output_key=FrameKey("master", 1, "process_pixels"), tile_rows=4,
        normalization="none", return_rejection_masks=True, wbpp_parameters={"rejection": "none"})
    np.testing.assert_array_equal(store.entries[result.pixel_handle]["array"], np.float32(images.astype(np.float64).mean(axis=0)))
    np.testing.assert_array_equal(store.entries[result.outputs["coverage"]]["array"], 3)
    assert store.entries[result.outputs["coverage"]]["array"].dtype == np.uint32
    assert set(result.mask_handles) == {"0", "1", "2"}
    for i, handle in result.mask_handles.items():
        np.testing.assert_array_equal(store.entries[handle]["array"], np.uint8(images[int(i)] == 0) * 4)
    assert store.peak_pins == 1 and store.pins == store.workspaces == 0
    assert all(p.done for p in store.reservations) and workspaces[0].closed
    assert result.audit["mask_storage"][mask_tier] == 3


def test_large_scale_keeps_two_passes_and_discards_only_internal_masks(monkeypatch):
    workspaces = backend(monkeypatch)
    store = Store()
    images = np.full((3, 9, 7), .2, np.float32)
    handles = [store.add(FrameKey(str(i), "registered", "process_pixels"), image, device=i != 1)
               for i, image in enumerate(images)]
    result = final.integrate_store_gpu(store, handles, [None] * 3, [1.] * 3,
        output_key=FrameKey("master", 1, "process_pixels"), tile_rows=4, normalization="none",
        wbpp_parameters={"rejection": "gesd", "largeScaleClipHigh": True})
    assert workspaces[0].calls == 6 and workspaces[0].closed
    assert len(store.discarded) == 6 and not result.mask_handles
    assert all(handle not in store.discarded for handle in handles)
    assert store.peak_pins == 1 and store.workspaces == 0


@pytest.mark.parametrize("preserve", [False, True])
def test_validation_reference_masks_do_not_enable_drizzle_metadata(monkeypatch, preserve):
    workspaces = backend(monkeypatch)
    store = Store()
    images = np.full((3, 9, 7), .2, np.float32)
    images[1, 0, 0] = 0
    handles = [store.add(FrameKey(str(i), "registered", "process_pixels"), image)
               for i, image in enumerate(images)]
    result = final.integrate_store_gpu(store, handles, [None] * 3, [.25, .5, 1.],
        output_key=FrameKey("reference", 1, "process_pixels"), tile_rows=4,
        reference_mode=True, preserve_validation_masks=preserve,
        wbpp_parameters={"rejection": "gesd", "largeScaleClipHigh": True})

    assert result.drizzle_metadata is None
    assert result.normalization_statistics.shape == (3, 6)
    assert result.audit["normalized_weights"] == [.25, .5, 1.]
    assert result.audit["preserve_validation_masks"] is preserve
    assert "preserve_validation_masks" not in result.audit["parameters"]
    assert workspaces[0].options["output_normalization"] == 1
    assert workspaces[0].options["rejection_normalization"] == 0
    assert workspaces[0].options["return_rejection_masks"] is True  # LS already exports masks.
    assert workspaces[0].calls == 6
    assert len(store.discarded) == (3 if preserve else 6)
    assert set(result.mask_handles) == ({"0", "1", "2"} if preserve else set())
    for source_id, handle in result.mask_handles.items():
        assert handle not in store.discarded
        np.testing.assert_array_equal(store.entries[handle]["array"], np.uint8(images[int(source_id)] == 0) * 4)


@pytest.mark.parametrize("preserve", [False, True])
def test_validation_masks_do_not_enable_nonaverage_weights_or_statistics(monkeypatch, preserve):
    workspaces = backend(monkeypatch)
    store = Store()
    images = np.full((3, 9, 7), .2, np.float32)
    images[0, 1, 2] = 0
    handles = [store.add(FrameKey(str(i), "registered", "process_pixels"), image)
               for i, image in enumerate(images)]
    # Drizzle would need measured weights and exclude two frames at minWeight=.5;
    # retaining masks only must keep the existing non-Average unit-weight policy.
    result = final.integrate_store_gpu(store, handles, [None] * 3, [.01, .1, 1.],
        output_key=FrameKey("master", 1, "process_pixels"), normalization="none",
        preserve_validation_masks=preserve,
        wbpp_parameters={"rejection": "none", "combination": "median", "minWeight": .5})

    assert result.drizzle_metadata is None and result.normalization_statistics is None
    assert result.audit["active_frame_ids"] == ["0", "1", "2"]
    assert result.audit["normalized_weights"] == [1., 1., 1.]
    assert workspaces[0].options["combination"] == 1
    assert workspaces[0].options["return_rejection_masks"] is preserve
    assert len([p for p in store.reservations if "mask" in p.key.reader_profile]) == (3 if preserve else 0)
    assert set(result.mask_handles) == ({"0", "1", "2"} if preserve else set())
    assert not store.discarded
    for source_id, handle in result.mask_handles.items():
        np.testing.assert_array_equal(store.entries[handle]["array"], np.uint8(images[int(source_id)] == 0) * 4)


def test_validation_mask_flag_requires_bool_before_cuda(monkeypatch):
    store = Store()
    handles = [store.add(FrameKey(str(i), "registered", "process_pixels"), np.full((3, 4), .2, np.float32))
               for i in range(3)]
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("invalid flags must not initialize CUDA"))
    with pytest.raises(final.FinalIntegrationError, match="flags must be booleans"):
        final.integrate_store_gpu(store, handles, [None] * 3, [1.] * 3,
            output_key=FrameKey("master", 1, "process_pixels"), preserve_validation_masks=1)


def test_failed_store_integration_releases_reservations_and_workspace(monkeypatch):
    workspaces = backend(monkeypatch, fail=True)
    store = Store()
    handles = [store.add(FrameKey(str(i), "registered", "process_pixels"), np.full((9, 7), .2, np.float32)) for i in range(3)]
    with pytest.raises(RuntimeError, match="injected integration failure"):
        final.integrate_store_gpu(store, handles, [None] * 3, [1.] * 3,
            output_key=FrameKey("master", 1, "process_pixels"), normalization="none")
    assert store.pins == store.workspaces == 0 and workspaces[0].closed
    assert all(p.aborted for p in store.reservations)


def test_second_pass_failure_discards_published_internal_masks(monkeypatch):
    workspaces = backend(monkeypatch, fail=4)
    store = Store()
    handles = [store.add(FrameKey(str(i), "registered", "process_pixels"), np.full((9, 7), .2, np.float32)) for i in range(3)]
    with pytest.raises(RuntimeError, match="injected integration failure"):
        final.integrate_store_gpu(store, handles, [None] * 3, [1.] * 3,
            output_key=FrameKey("master", 1, "process_pixels"), normalization="none", tile_rows=4,
            wbpp_parameters={"rejection": "gesd", "largeScaleClipHigh": True})
    assert len(store.discarded) == 6
    assert all(handle not in store.discarded for handle in handles)
    assert store.pins == store.workspaces == 0 and workspaces[0].closed


def test_too_few_reference_frames_is_data_failure_for_native_best_frame_fallback(monkeypatch):
    store = Store()
    handles = [store.add(FrameKey(str(i), "registered", "process_pixels"), np.full((9, 7), .2, np.float32)) for i in range(2)]
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("preflight must precede CUDA"))
    with pytest.raises(final.IntegrationDataError):
        final.integrate_store_gpu(store, handles, [None] * 2, [1.] * 2,
            output_key=FrameKey("reference", 1, "process_pixels"), reference_mode=True)


def test_store_rejects_cross_job_or_wrong_sample_type_before_cuda(monkeypatch):
    store = Store()
    handles = [store.add(FrameKey(str(i), "registered", "process_pixels"), np.full((9, 7), 2, np.uint16)) for i in range(3)]
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("invalid store inputs must not initialize CUDA"))
    with pytest.raises(final.FinalIntegrationError, match="Float32"):
        final.integrate_store_gpu(store, handles, [None] * 3, [1.] * 3, output_key=FrameKey("master", 1, "process_pixels"))


def test_final_diagnostics_keep_required_measurements_inside_small_quota(monkeypatch):
    from glass.engine import wbpp_measurement_gpu as measurement
    backend(monkeypatch)
    store = Store()
    store.gpu_budget_bytes = 4 * 1024**2
    images = np.full((3, 37, 41), .2, np.float32)
    handles = [store.add(FrameKey(str(i), "registered", "process_pixels"), image) for i, image in enumerate(images)]
    class MeasurementReached(Exception):
        pass
    captured = []
    def inspect_measurement(image, *, workspace_limits, clamp_domain=False):
        assert image.published
        assert max(workspace_limits.values()) + image.nbytes <= store.gpu_budget_bytes
        assert workspace_limits["detector_candidates"] <= workspace_limits["detector"]
        assert workspace_limits["psf_candidates"] <= workspace_limits["psf"]
        assert store.labels[-1][0] == "II final signal/noise diagnostics"
        assert store.labels[-1][1] + image.nbytes == store.gpu_budget_bytes
        captured.append(workspace_limits)
        raise MeasurementReached
    monkeypatch.setattr(measurement, "evaluate_integration_image_device_gpu", inspect_measurement)
    with pytest.raises(MeasurementReached):
        final.integrate_store_gpu(store, handles, [None]*3, [1.]*3,
            output_key=FrameKey("master", 1, "process_pixels"), normalization="none",
            wbpp_parameters={"rejection":"none", "evaluateSNR":True})
    assert len(captured) == 1
    assert store.pins == store.workspaces == 0


@pytest.fixture
def native():
    module = wbpp_gpu._backend()
    if not hasattr(module, "final_integration_allocate_plane"):
        pytest.skip("global ordinary ImageIntegration API is not built")
    return module


def test_gpu_store_mixed_device_ram_disk_matches_legacy(native, tmp_path):
    from glass.engine.wbpp_frame_store import FrameStore
    images = np.random.default_rng(5362).uniform(.05, .4, (3, 37, 41)).astype(np.float32)
    images[:, :2, :2] = 0
    weights = [1., 2., 3.]
    settings = {"rejection": "none"}
    expected = final.integrate_gpu(images, [None] * 3, weights, normalization="none", tile_rows=7,
                                   wbpp_parameters=settings, device_cache_bytes=0, host_cache_bytes=0)
    transfer = native.create_job_transfer_context(pinned_slot_bytes=4096)
    with FrameStore(gpu_budget_bytes=32 * 1024**2, ram_budget_bytes=4 * 1024**2,
                    transient_budget_bytes=4096, write_queue_bytes=1024**2,
                    temp_root=tmp_path / "scratch", backend=transfer) as store:
        handles = [store.publish_device(FrameKey("0", "registered", "process_pixels"), transfer.upload(images[0]))]
        handles.append(store.publish_host(FrameKey("1", "registered", "process_pixels"), images[1]))
        path = tmp_path / "source.npy"
        np.save(path, np.asfortranarray(images[2]))
        handles.append(store.register_source(FrameKey("2", "registered", "process_pixels"), path, FrameSpec((37, 41), np.float32)))
        result = final.integrate_store_gpu(store, handles, [None] * 3, weights,
            output_key=FrameKey("master", 1, "process_pixels"), normalization="none", tile_rows=7, wbpp_parameters=settings)
        assert result.audit["input_transports"]["device_stripes"] and result.audit["input_transports"]["host_or_disk_stripes"]
        for name, handle in result.outputs.items():
            with store.acquire_host(handle) as actual:
                np.testing.assert_array_equal(actual, getattr(expected, name), err_msg=name)


@pytest.mark.parametrize("reference_mode,large_scale", [(False, True), (True, False)])
def test_gpu_device_ln_coefficients_and_global_masks_match_legacy(native, tmp_path, reference_mode, large_scale):
    from glass.engine.wbpp_frame_store import FrameStore
    from glass.engine.wbpp_local_normalization import WBPPNormalizationData, WBPPDeviceNormalizationData
    images = np.random.default_rng(72813).uniform(.1, .8, (8, 37, 41)).astype(np.float32)
    images[:3, 0, 0] = 0
    images[-1, 8:11, 9:12] = .99
    models = [WBPPNormalizationData(reference_width=41, reference_height=37, scale=16, data_version=2, valid=True,
        scaling=np.full((1, 2, 3), 1.01 + i / 100, np.float32),
        zero_offset=np.full((1, 2, 3), .07 + i / 100, np.float32), bias=np.zeros(1)) for i in range(8)]
    weights = np.linspace(.3, 1., 8)
    settings = {"rejection": "gesd", "largeScaleClipHigh": large_scale}
    expected = final.integrate_gpu(images, models, weights, tile_rows=7, wbpp_parameters=settings,
        reference_mode=reference_mode, return_rejection_masks=True, device_cache_bytes=0, host_cache_bytes=0)
    transfer = native.create_job_transfer_context(pinned_slot_bytes=4096)
    with FrameStore(gpu_budget_bytes=64 * 1024**2, ram_budget_bytes=8 * 1024**2,
                    transient_budget_bytes=4096, write_queue_bytes=1024**2,
                    temp_root=tmp_path / "scratch", backend=transfer) as store:
        handles, device_models = [], []
        for i, image in enumerate(images):
            handles.append(store.publish_device(FrameKey(str(i), "registered", "process_pixels"), transfer.upload(image)))
            scale = store.publish_device(FrameKey(str(i), "LN-A", "coefficients"), transfer.upload(models[i].scaling))
            offset = store.publish_device(FrameKey(str(i), "LN-B", "coefficients"), transfer.upload(models[i].zero_offset))
            device_models.append(WBPPDeviceNormalizationData(41, 37, 16, 2, True, scale, offset, np.zeros(1)))
        result = final.integrate_store_gpu(store, handles, device_models, weights,
            output_key=FrameKey("master", 1, "process_pixels"), reference_mode=reference_mode,
            tile_rows=7, return_rejection_masks=True, wbpp_parameters=settings)
        for name, handle in result.outputs.items():
            with store.acquire_host(handle) as actual:
                np.testing.assert_array_equal(actual, getattr(expected, name), err_msg=name)
        for i, handle in enumerate(result.mask_handles.values()):
            with store.acquire_host(handle) as actual:
                np.testing.assert_array_equal(actual, expected.rejection_masks[i])
        np.testing.assert_array_equal(result.normalization_statistics, expected.normalization_statistics)
        assert result.audit["workspace"]["coefficient_uploads"] == 0
