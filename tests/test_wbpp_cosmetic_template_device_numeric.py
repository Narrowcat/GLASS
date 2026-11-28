"""Bounded seeded CUDA acceptance of the resident CC adapter.

No external WBPP fixture tree is required. Root runs this file serially after
the shared CUDA build; writing these cases does not constitute GPU acceptance.
"""
from __future__ import annotations

import gc

import numpy as np
import pytest

from glass.engine import wbpp_cosmetic_template as cc
from glass.engine import wbpp_gpu


_COUNTS = (
    "dark_hot_count", "dark_cold_count", "auto_hot_count", "auto_cold_count",
    "defect_list_count", "input_clipped_low_count", "input_clipped_high_count",
)
_TRANSFER_KEYS = ("allocations", "h2d_bytes", "d2h_bytes", "d2d_bytes")


@pytest.fixture
def gpu():
    # This is an explicit CUDA acceptance file, not an optional external-oracle
    # suite: a missing adapter must fail rather than silently skip its coverage.
    native = wbpp_gpu._backend()
    assert native.cuda_available(), "CC device numeric acceptance requires CUDA"
    assert getattr(native, "cuda_device_tensor", False), "DeviceTensor rebuild required"
    assert getattr(native, "cuda_cosmetic_template_device", False), "CC device context rebuild required"
    return native


def _seeded(seed: int, *, rgb: bool = False):
    rng = np.random.default_rng(seed)
    height, width = 37, 53
    y, x = np.indices((height, width), dtype=np.float64)
    planes = []
    for channel in range(3 if rgb else 1):
        image = (.17 + .065*channel + .0007*y + .0003*x
                 + .018*(x % 2) + .011*(y % 2)
                 + rng.normal(0, .002, (height, width))).astype(np.float32)
        image[0, 0] = np.float32(-0.0)
        image[0, 1], image[-1, -1] = -.125, -.25
        image[0, 2], image[1, -1] = 1.25, 1.125
        for py, px in ((6, 7), (10, 10), (11, 11), (12, 12), (20, 31)):
            image[py, px] = np.float32(.94-.02*channel)
        for py, px in ((8, 19), (21, 32), (24, 31)):
            image[py, px] = np.float32(.0001*(channel+1))
        planes.append(image)
    dark = rng.uniform(.19, .21, (height, width)).astype(np.float32)
    for py, px in ((6, 7), (10, 10), (11, 11), (12, 12), (20, 31)):
        dark[py, px] = .91
    for py, px in ((8, 19), (21, 32), (24, 31)):
        dark[py, px] = .002
    dark[15, 15], dark[17, 17] = 0, 1e-8
    dark[0, 4], dark[0, 5] = -.2, 1.3
    raw = np.stack(planes) if rgb else planes[0]
    assert raw.dtype == dark.dtype == np.dtype(np.float32)
    assert np.isfinite(raw).all() and np.isfinite(dark).all()
    assert (raw.view(np.uint32) == 0x80000000).any()
    return raw, dark


def _config(name):
    master = {"useMasterDark": True, "hotDarkCheck": True, "coldDarkCheck": True,
              "hotDarkLevel": .7, "coldDarkLevel": .04}
    automatic = {"useAutoDetect": True, "hotAutoCheck": True, "coldAutoCheck": True,
                 "hotAutoValue": 2.1, "coldAutoValue": 1.6}
    column = {"useDefectList": True, "defects": [
        {"defectEnabled": True, "defectAddress": 7}]}
    row = {"useDefectList": True, "defects": [
        {"defectEnabled": True, "defectIsRow": True, "defectAddress": 12,
         "defectIsRange": True, "defectBegin": 24, "defectEnd": 4}]}
    return {
        "reader_only": {},
        "automatic": {**automatic, "amount": .7},
        "master_hot_cold": {**master, "amount": .3},
        "defect_column": {**column, "amount": .65},
        "defined_row_range": {**row, "amount": .7},
        "cfa_combined": {**master, **automatic, **row, "cfa": True, "amount": .3},
        "rgb_mono_master": {**master, **automatic, **column, "amount": .65},
        "rgb_cfa_mono_master": {**master, **automatic, **row, "cfa": True, "amount": .3},
    }[name]


def _bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def _channel_audit(actual, expected):
    for key in _COUNTS:
        assert actual[key] == expected[key], key
    for key in ("auto_median", "auto_avgdev"):
        a = np.asarray(actual[key], dtype=np.float64)
        b = np.asarray(expected[key], dtype=np.float64)
        np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64), err_msg=key)


def _scientific_audit(actual, expected):
    _channel_audit(actual, expected)
    for key in ("operation", "backend", "native_runtime_required", "sample_units",
                "input_reader_policy", "parameters", "correction_order", "wbpp_equivalence"):
        assert actual[key] == expected[key], key
    if "channel_audits" in expected:
        assert actual["channels"] == expected["channels"] == 3
        assert actual["channel_axis"] == expected["channel_axis"] == 0
        assert actual["master_channel_mapping"] == expected["master_channel_mapping"] == [0, 0, 0]
        for a, b in zip(actual["channel_audits"], expected["channel_audits"], strict=True):
            _channel_audit(a, b)


def _leases_complete(tensor):
    tensor.synchronize()
    info = tensor.info()
    assert info["active_read_leases"] == 0
    assert info["pending_consumer_events"] == 0
    assert info["consumers_complete"]
    assert info["pending_release_bytes"] == 0


def _process_transfer_contract(before, after, source_bytes, channels, automatic):
    assert after["h2d_bytes"]-before["h2d_bytes"] == 0
    assert after["d2h_bytes"]-before["d2h_bytes"] == 8+80*channels
    assert after["d2d_bytes"]-before["d2d_bytes"] == source_bytes*(2 if automatic else 1)
    # A frame allocates exactly one independently owned output. Scratch,
    # compact maps and defect metadata were allocated in context construction.
    assert after["allocations"]-before["allocations"] == 1
    assert after["live_device_bytes"]-before["live_device_bytes"] == source_bytes


@pytest.mark.parametrize("name", [
    "reader_only", "automatic", "master_hot_cold", "defect_column", "defined_row_range",
    "cfa_combined", "rgb_mono_master", "rgb_cfa_mono_master",
])
def test_gpu_seeded_template_device_pixels_audits_transfers_and_bounds(gpu, name):
    raw, dark = _seeded(843571+len(name), rgb=name.startswith("rgb_"))
    config = _config(name)
    use_dark = config.get("useMasterDark", False)
    channels = 3 if raw.ndim == 3 else 1
    expected = cc.cosmetic_correct(raw, config, dark if use_dark else None,
                                   channel_axis=0 if channels == 3 else None)
    transfer = gpu.create_job_transfer_context(pinned_slot_bytes=4096)
    context = target = master = result = None
    try:
        target = transfer.upload(raw)
        master = transfer.upload(dark) if use_dark else None
        before_query = transfer.info()
        plan = cc.query_device_context_memory(target, config, master)
        after_query = transfer.info()
        assert {key: before_query[key] for key in _TRANSFER_KEYS} == {
            key: after_query[key] for key in _TRANSFER_KEYS}
        assert plan["output_bytes"] == raw.nbytes
        assert plan["audit_d2h_bytes_per_frame"] == 8+80*channels
        assert plan["workspace_includes_algorithm_scratch"]
        assert not plan["input_and_master_bytes_included"]

        context = cc.prepare_device_context(target, config, master)
        prepared = context.info()
        assert prepared["persistent_device_bytes"] == prepared["workspace_bytes"]+prepared["template_device_bytes"]
        assert prepared["workspace_bytes"] == plan["workspace_bytes"]
        assert prepared["persistent_device_bytes"] <= plan["persistent_upper_bound_bytes"]
        assert transfer.info()["peak_device_bytes"] <= (
            before_query["live_device_bytes"]+plan["peak_construction_upper_bound_bytes"])

        before = transfer.info()
        result = context.process(target)
        after = transfer.info()  # Measure BEFORE the explicit test download.
        _process_transfer_contract(before, after, raw.nbytes, channels, config.get("useAutoDetect", False))
        current = context.info()
        assert current["frames_processed"] == 1
        assert current["workspace_bytes"] == prepared["workspace_bytes"]
        assert current["persistent_device_bytes"] == prepared["persistent_device_bytes"]
        assert current["whole_image_h2d_bytes"] == current["whole_image_d2h_bytes"] == 0
        assert result.pixels.info()["published"]
        assert result.pixels is not target
        _bits(transfer.download(result.pixels), expected.pixels)
        _scientific_audit(result.audit, expected.audit)
        assert result.audit["input_clipped_low_count"] == 2*channels
        assert result.audit["input_clipped_high_count"] == 2*channels
        _bits(transfer.download(target), raw)  # Includes original negative zero and unclipped input.
        _leases_complete(target)
        if master is not None:
            _leases_complete(master)
        _leases_complete(result.pixels)

        context.close()
        assert context.info()["closed"] and context.info()["persistent_device_bytes"] == 0
        _bits(transfer.download(result.pixels), expected.pixels)
        with pytest.raises(RuntimeError, match="closed"):
            context.process(target)
        result = target = master = None
        gc.collect()
        assert transfer.info()["live_device_bytes"] == 0
        assert transfer.info()["leaked_device_bytes"] == 0
    finally:
        if context is not None:
            context.close()
        result = target = master = None
        gc.collect()
        transfer.close()
    assert transfer.info()["live_events"] == 0
    assert transfer.info()["leaked_device_bytes"] == 0


def test_gpu_template_context_reuse_does_not_pin_anchor_master_or_old_output(gpu):
    first, dark = _seeded(843799)
    second, _ = _seeded(843800)
    config = {"useMasterDark": True, "hotDarkCheck": True, "coldDarkCheck": True,
              "hotDarkLevel": .7, "coldDarkLevel": .04, "useAutoDetect": True,
              "hotAutoCheck": True, "coldAutoCheck": True, "amount": .65}
    expected = [cc.cosmetic_correct(x, config, dark) for x in (first, second)]
    transfer = gpu.create_job_transfer_context(pinned_slot_bytes=4096)
    context = anchor = master = source = first_result = second_result = None
    try:
        anchor, master = transfer.upload(first), transfer.upload(dark)
        context = cc.prepare_device_context(anchor, config, master)
        persistent = context.info()["persistent_device_bytes"]
        _leases_complete(anchor)
        _leases_complete(master)
        anchor = master = None
        gc.collect()
        assert transfer.info()["live_device_bytes"] == persistent

        source = transfer.upload(first)
        before = transfer.info()
        first_result = context.process(source)
        _process_transfer_contract(before, transfer.info(), first.nbytes, 1, True)
        _leases_complete(source)
        source = None
        gc.collect()
        assert transfer.info()["live_device_bytes"] == persistent+first.nbytes
        first_bits = transfer.download(first_result.pixels)
        _bits(first_bits, expected[0].pixels)

        source = transfer.upload(second)
        before = transfer.info()
        second_result = context.process(source)
        _process_transfer_contract(before, transfer.info(), second.nbytes, 1, True)
        assert first_result.pixels is not second_result.pixels
        assert context.info()["frames_processed"] == 2
        assert context.info()["persistent_device_bytes"] == persistent
        _bits(transfer.download(first_result.pixels), first_bits)
        _bits(transfer.download(second_result.pixels), expected[1].pixels)
        _scientific_audit(first_result.audit, expected[0].audit)
        _scientific_audit(second_result.audit, expected[1].audit)
        _leases_complete(source)
        source = None
        context.close()
        context.close()
        gc.collect()
        assert transfer.info()["live_device_bytes"] == first.nbytes+second.nbytes
        _bits(transfer.download(first_result.pixels), expected[0].pixels)
        _bits(transfer.download(second_result.pixels), expected[1].pixels)
        first_result = second_result = None
        gc.collect()
        assert transfer.info()["live_device_bytes"] == 0
    finally:
        if context is not None:
            context.close()
        anchor = master = source = first_result = second_result = None
        gc.collect()
        transfer.close()
    assert transfer.info()["live_events"] == transfer.info()["leaked_device_bytes"] == 0


def test_gpu_template_rejects_cross_job_input_and_master_without_transfer_or_lease(gpu):
    raw, dark = _seeded(843901)
    first = gpu.create_job_transfer_context(pinned_slot_bytes=4096)
    second = gpu.create_job_transfer_context(pinned_slot_bytes=4096)
    context = anchor = foreign = foreign_master = None
    try:
        anchor, foreign = first.upload(raw), second.upload(raw)
        foreign_master = second.upload(dark)
        config = {"useMasterDark": True, "hotDarkCheck": True, "hotDarkLevel": .7}
        before = first.info()
        with pytest.raises(ValueError, match="different job accounting domain"):
            cc.query_device_context_memory(anchor, config, foreign_master)
        with pytest.raises(ValueError, match="different job accounting domain"):
            cc.prepare_device_context(anchor, config, foreign_master)
        assert {key: first.info()[key] for key in _TRANSFER_KEYS} == {
            key: before[key] for key in _TRANSFER_KEYS}

        context = cc.prepare_device_context(anchor, {"useAutoDetect": True, "hotAutoCheck": True})
        before_first, before_second = first.info(), second.info()
        with pytest.raises(ValueError, match="different job accounting domain"):
            context.process(foreign)
        for runtime, snapshot in ((first, before_first), (second, before_second)):
            assert {key: runtime.info()[key] for key in _TRANSFER_KEYS} == {
                key: snapshot[key] for key in _TRANSFER_KEYS}
        assert context.info()["frames_processed"] == 0
        for tensor in (anchor, foreign, foreign_master):
            _leases_complete(tensor)
        del tensor
        context.close()
        assert first.info()["live_device_bytes"] == anchor.nbytes
        assert second.info()["live_device_bytes"] == foreign.nbytes+foreign_master.nbytes
    finally:
        if context is not None:
            context.close()
        anchor = foreign = foreign_master = None
        gc.collect()
        first.close()
        second.close()
    for runtime in (first, second):
        assert runtime.info()["live_device_bytes"] == 0
        assert runtime.info()["live_events"] == 0
        assert runtime.info()["leaked_device_bytes"] == 0
