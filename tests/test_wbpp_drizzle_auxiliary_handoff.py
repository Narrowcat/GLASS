"""Per-frame mask/LN leasing and exact device coefficient promotion."""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_drizzle_integration as di
from glass.engine.wbpp_frame_store import FrameHandle, FrameKey, FrameSpec
from glass.engine.wbpp_local_normalization import WBPPDeviceNormalizationData, WBPPNormalizationData
from glass.wbpp_independent_drizzle import LeasedDrizzleMasks, LeasedDrizzleModels, LeasedDrizzleSources


class Tensor:
    def __init__(self, handle):
        self.shape, self.dtype, self.key = handle.spec.shape, handle.spec.dtype, handle.key
        self.device_id = 0

    def __array__(self, *args, **kwargs):
        raise AssertionError("device mask/model may not materialize on the host")


class Store:
    job_id = "bounded-job"

    def __init__(self):
        self.pins, self.refs, self.events = {}, {}, []
        self.peak = 0

    def retain(self, handle):
        self.refs[handle] = self.refs.get(handle, 0) + 1

    def release(self, handle):
        self.refs[handle] -= 1

    def status(self, handle):
        return {"logical_references": self.refs.get(handle, 0)}

    def discard(self, handle):
        assert self.refs.get(handle, 0) == 0
        assert self.pins.get(handle, 0) == 0
        self.events.append(("discard", handle.key.source_id, handle.key.version))

    @contextmanager
    def acquire_device(self, handle):
        self.pins[handle] = self.pins.get(handle, 0) + 1
        self.peak = max(self.peak, sum(self.pins.values()))
        self.events.append(("acquire", handle.key.source_id, handle.key.version))
        try:
            yield Tensor(handle)
        finally:
            self.pins[handle] -= 1
            self.events.append(("release", handle.key.source_id, handle.key.version))


def handle(source, version, profile, shape, dtype):
    return FrameHandle("bounded-job", FrameKey(source, version, profile), FrameSpec(shape, dtype), source + version)


def fixtures(dtype=np.float32, count=3):
    ids = [str(i) for i in range(count)]
    sources = {s: handle(s, "post_cc.pre_sa.read", "xisf-default-f32", (5, 7), np.float32) for s in ids}
    masks = {s: handle(s, "ordinary:ii:rejection_mask", "rejection-mask-u8", (5, 7), np.uint8) for s in ids}
    models = [WBPPDeviceNormalizationData(reference_width=7, reference_height=5, scale=16,
              data_version=2, valid=True,
              scaling=handle(s, "ln.scaling", "coefficient", (1, 2, 3), dtype),
              zero_offset=handle(s, "ln.offset", "coefficient", (1, 2, 3), dtype), bias=np.array([0.01])) for s in ids]
    return ids, sources, masks, models


class Workspace:
    def __init__(self, store, fail=False):
        self.store, self.fail, self.closed = store, fail, False
        self.frames = 0

    def begin_frame(self, source, matrix, norm, mask, cfa, a, b, options):
        assert all(isinstance(x, Tensor) for x in (source, mask, a, b))
        assert mask.dtype == np.uint8 and a.shape == b.shape == (1, 2, 3)
        assert sum(self.store.pins.values()) == 4
        assert {h.key.source_id for h, n in self.store.pins.items() if n} == {source.key.source_id}
        assert norm[0, 4] == 0.01

    def accumulate_rows(self, *args):
        assert sum(self.store.pins.values()) == 4
        if self.fail:
            raise RuntimeError("injected row failure")

    def end_frame(self):
        assert sum(self.store.pins.values()) == 4
        self.frames += 1

    def finalize(self, *args):
        return {key: np.zeros((1, 5, 7), np.float32) for key in ("pixels", "weights")}

    def info(self):
        return {"frames": self.frames}

    def close(self):
        self.closed = True


@pytest.mark.parametrize("dtype,expected", [(np.float32, 96), (np.float64, 0)])
def test_model_budget_uses_only_metadata_and_exact_promotion_size(dtype, expected):
    _, _, _, models = fixtures(dtype)
    assert di.drizzle_ln_workspace_bytes(models[0]) == expected
    plan = di.drizzle_memory_requirements((5, 7), (5, 7), borrowed_rejection=True, ln_workspace_bytes=expected)
    assert plan["transient_workspace_bytes"] + plan["persistent_output_bytes"] == plan["workspace_bytes_excluding_borrowed_source"]
    assert plan["ln_workspace_bytes"] == expected


@pytest.mark.parametrize("fail", [False, True])
def test_current_frame_alone_pins_mask_and_both_ln_fields(monkeypatch, fail):
    store = Store()
    ids, sources, masks, model_values = fixtures(count=20)
    workspace = Workspace(store, fail=fail)
    native = SimpleNamespace(DeviceTensor=Tensor, drizzle_accumulate=lambda: None, drizzle_finalize=lambda: None,
                             create_drizzle_workspace=lambda *a, **k: workspace)
    monkeypatch.setattr(di, "_backend", lambda: native)
    with LeasedDrizzleSources(store, ids, sources) as source_seq, \
         LeasedDrizzleMasks(store, ids, masks, (5, 7)) as mask_seq, \
         LeasedDrizzleModels(store, model_values) as model_seq:
        assert not store.pins  # Logical retain does not make GPU residency mandatory.
        def run():
            return di.integrate_drizzle_gpu(source_seq, np.repeat(np.eye(3)[None], len(ids), axis=0),
                                           rejection_masks=mask_seq, models=model_seq, geometry_rows=2)
        if fail:
            with pytest.raises(RuntimeError, match="injected"):
                run()
        else:
            assert run().pixels.shape == (5, 7)
            assert workspace.frames == len(ids)
    assert workspace.closed
    assert store.peak == 4 and not any(store.pins.values()) and not any(store.refs.values())


def test_mask_handles_reject_wrong_job_dtype_and_geometry():
    store = Store()
    ids, _, masks, _ = fixtures()
    for replacement in [
        FrameHandle("other", masks["0"].key, masks["0"].spec, "other"),
        handle("0", "mask", "mask", (5, 7), np.float32),
        handle("0", "mask", "mask", (6, 7), np.uint8),
    ]:
        with pytest.raises(ValueError):
            LeasedDrizzleMasks(store, ids, {**masks, "0": replacement}, (5, 7))


def test_device_model_handle_from_another_job_fails_before_acquisition():
    from dataclasses import replace
    store = Store()
    _, _, _, models = fixtures()
    original = models[0].scaling
    foreign = FrameHandle("other", original.key, original.spec, "foreign")
    with pytest.raises(ValueError, match="another job"):
        LeasedDrizzleModels(store, [replace(models[0], scaling=foreign)])
    assert not store.pins and not store.refs


def test_driver_returns_device_products_without_persistence_or_normalization(monkeypatch, tmp_path):
    from contextlib import ExitStack
    from glass import api, wbpp_independent
    from glass.engine import wbpp_measurement_gpu
    from glass.wbpp_independent_drizzle import run_drizzle_integration
    store = Store()
    ids, source_handles, masks, models = fixtures()
    products = di.DrizzleResult(
        Tensor(handle("master", "pixels", "output", (5, 7), np.float32)),
        Tensor(handle("master", "weights", "output", (5, 7), np.float32)), {},
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("device-return driver must not normalize, save, or hash images")

    def integrate(sources, matrices, **kwargs):
        assert kwargs["return_device"] is True
        assert isinstance(kwargs["rejection_masks"], LeasedDrizzleMasks)
        assert isinstance(kwargs["models"], LeasedDrizzleModels)
        for index in range(len(sources)):
            with ExitStack() as leases:
                leases.enter_context(sources.acquire(index))
                leases.enter_context(kwargs["rejection_masks"].acquire(index))
                leases.enter_context(kwargs["models"].acquire(index))
                assert sum(store.pins.values()) == 4
        return products

    monkeypatch.setattr(di, "integrate_drizzle_gpu", integrate)
    monkeypatch.setattr(wbpp_measurement_gpu, "normalize_xisf_input_gpu", forbidden)
    monkeypatch.setattr(wbpp_independent, "_save_array", forbidden)
    monkeypatch.setattr(api, "_atomic_json", forbidden)
    metadata = {"source_ids": ids, **{key: np.ones(3) for key in ("weights", "locations", "scales", "reference_locations", "pedestals")}}
    context = {"registration_products": {s: {"matrix": np.eye(3)} for s in ids}, "group_parameters": {}}
    returned = run_drizzle_integration(metadata, masks, dict(zip(ids, models)), (5, 7), context,
        tmp_path / "no-files", lambda *args: None, frame_store=store, source_handles=source_handles,
        transfer_context=object(), workspace_reserved=True, return_device=True)
    assert returned is products and returned.pixels.shape == returned.weights.shape == (5, 7)
    assert not (tmp_path / "no-files").exists()
    assert not any(store.pins.values()) and not any(store.refs.values())
    assert sorted(event[1] for event in store.events if event[0] == "discard") == ids


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("fast", [False, True])
def test_gpu_mask_and_ln_device_grids_are_bit_exact_to_host(dtype, fast):
    """Root executes this after rebuilding; this task runs CPU tests only."""
    from glass.engine.wbpp_gpu import _backend
    native = _backend()
    context = native.create_job_transfer_context()
    rng = np.random.default_rng(423197)
    images = [rng.uniform(0.03, 0.65, (17, 19)).astype(np.float32) for _ in range(3)]
    masks = [np.zeros((17, 19), np.uint8) for _ in images]
    for i, mask in enumerate(masks):
        mask[3+i:7+i, 6:11] = 1 << i
    host_models, device_models, coefficients = [], [], []
    try:
        for i in range(3):
            a = (np.linspace(0.7, 1.1, 16).reshape(1, 4, 4) + i * 0.03).astype(dtype)
            b = (np.linspace(-0.003, 0.004, 16).reshape(1, 4, 4) + i * 0.001).astype(dtype)
            metadata = dict(reference_width=19, reference_height=17, scale=16, data_version=2, valid=True,
                            bias=np.array([0.002 * i]), global_scale=np.array([1.13]),
                            global_reference_location=np.array([0.15]), global_target_location=np.array([0.13]))
            host_models.append(WBPPNormalizationData(scaling=a, zero_offset=b, **metadata))
            ad, bd = context.upload(a), context.upload(b)
            coefficients.extend((ad, bd))
            device_models.append(WBPPDeviceNormalizationData(scaling=ad, zero_offset=bd, **metadata))
        matrices = np.repeat(np.eye(3)[None], 3, axis=0)
        matrices[1, :2, 2] = [0.23, -0.37]
        config = di.DrizzleConfig(scale=3, use_lut=fast, drop_shrink=0.73, kernel=1)
        expected = di.integrate_drizzle_gpu(images, matrices, resident=False, config=config,
                                           models=host_models, rejection_masks=masks, weights=[1, 1.2, 0.8])
        source_tensors = [context.upload(image) for image in images]
        mask_tensors = [context.upload(mask) for mask in masks]
        before = context.info()
        actual = di.integrate_drizzle_gpu(source_tensors, matrices, config=config, transfer_context=context,
                                         return_device=True, models=device_models, rejection_masks=mask_tensors,
                                         weights=[1, 1.2, 0.8], geometry_rows=7)
        after, audit = context.info(), actual.audit["memory"]
        assert audit["borrowed_mask_bytes"] == sum(m.nbytes for m in masks)
        assert audit["borrowed_ln_bytes"] == sum(c.nbytes for c in coefficients)
        assert audit["ln_promoted_bytes"] == (3 * 2 * 16 * 8 if dtype == np.float32 else 0)
        assert after["h2d_bytes"] - before["h2d_bytes"] == audit["uploaded_bytes"]
        assert after["d2h_bytes"] - before["d2h_bytes"] == audit["validation_scalar_d2h_bytes"]
        np.testing.assert_array_equal(context.download(actual.pixels).view(np.uint32), expected.pixels.view(np.uint32))
        np.testing.assert_array_equal(context.download(actual.weights).view(np.uint32), expected.weights.view(np.uint32))
        for tensor in [*mask_tensors, *coefficients]:
            tensor.synchronize()
            assert tensor.info()["active_read_leases"] == 0
    finally:
        context.close()
