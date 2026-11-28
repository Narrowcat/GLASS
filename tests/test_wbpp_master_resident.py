"""Master decoder-to-CUDA routing, resource fallback and exact tile parity."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_gpu, wbpp_masters as masters


class _Workspace:
    def __init__(self, *, enabled=True, failure=None):
        self.enabled, self.failure = enabled, failure
        self.closed, self.sealed, self.frames = False, False, []

    def info(self):
        return {"enabled": self.enabled, "closed": self.closed, "sealed": self.sealed,
                "uploaded_frames": len(self.frames),
                "fallback_reason": None if self.enabled else "insufficient_device_budget"}

    def enqueue_frame(self, index, frame):
        assert index == len(self.frames)
        if self.failure and index == 1:
            raise self.failure
        self.frames.append(frame.copy())

    def seal(self):
        self.sealed = True

    def close(self):
        self.closed = True


def _result(shape=(3, 5)):
    return SimpleNamespace(pixels=np.zeros(shape, np.float32), audit={})


def _backend(monkeypatch, workspace):
    calls = []

    def create(*args, **kwargs):
        calls.append((args, kwargs))
        return workspace

    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: SimpleNamespace(
        cuda_masters_resident_input=True, create_master_input_workspace=create))
    return calls


def test_resident_cpu_zero_budget_does_not_decode_or_query_cuda(monkeypatch):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("CUDA queried"))
    result, audit = masters.try_build_master_resident(["a", "b", "c"],
        lambda key: pytest.fail("raw decoded"), frame_type="bias", shape=(3, 5), device_cache_bytes=0)
    assert result is None
    assert audit["fallback_reason"] == "disabled_by_budget"


def test_resident_cpu_budget_denial_closes_without_decoding(monkeypatch):
    workspace = _Workspace(enabled=False)
    calls = _backend(monkeypatch, workspace)
    result, audit = masters.try_build_master_resident(["a", "b", "c"],
        lambda key: pytest.fail("raw decoded"), frame_type="bias", shape=(3, 5), device_cache_bytes=17)
    assert result is None and workspace.closed
    assert calls[0][1]["budget_bytes"] == 17
    assert audit["released_before_next_master_group"] is True


def test_resident_cpu_backend_unavailable_does_not_decode(monkeypatch):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: SimpleNamespace())
    result, audit = masters.try_build_master_resident(["a", "b", "c"],
        lambda key: pytest.fail("raw decoded"), frame_type="bias", shape=(3, 5))
    assert result is None
    assert audit["fallback_reason"] == "master_input_cache_backend_unavailable"


def test_resident_cpu_upload_order_lifetime_and_precalibrated_contract(monkeypatch, tmp_path):
    workspace = _Workspace()
    _backend(monkeypatch, workspace)
    seen = []
    shared = np.empty((3, 5), np.float32)

    def reader(key):
        seen.append(key)
        shared.fill(float(key))
        return shared

    def build(source, **kwargs):
        assert source.workspace is workspace and workspace.sealed and not workspace.closed
        assert kwargs["precalibrated"] is True
        np.testing.assert_array_equal([frame[0, 0] for frame in workspace.frames], [3, 1, 2])
        return _result()

    monkeypatch.setattr(masters, "build_master", build)
    result, audit = masters.try_build_master_resident(["3", "1", "2"], reader,
        frame_type="flat", shape=(3, 5), precalibrated=True, work_dir=tmp_path)
    assert seen == ["3", "1", "2"]
    assert workspace.closed
    assert audit["tier"] == "gpu" and audit["temporary_input_npy_count"] == 0
    assert result.audit["input_cache"]["released_before_next_master_group"] is True
    assert list(tmp_path.iterdir()) == []


def test_resident_cpu_partial_upload_oom_releases_before_fallback(monkeypatch):
    workspace = _Workspace(failure=RuntimeError("master cudaMalloc: out of memory"))
    _backend(monkeypatch, workspace)
    seen = []

    def reader(key):
        seen.append(key)
        return np.ones((3, 5), np.float32)

    result, audit = masters.try_build_master_resident(["a", "b", "c"], reader,
        frame_type="bias", shape=(3, 5))
    assert result is None and workspace.closed
    assert seen == ["a", "b"]
    assert audit["uploaded_frames"] == 1
    assert audit["fallback_reason"] == "resident_master_resource_allocation_failed"


def test_resident_cpu_workspace_oom_after_seal_releases_before_fallback(monkeypatch):
    workspace = _Workspace()
    _backend(monkeypatch, workspace)

    def fail(source, **kwargs):
        assert workspace.sealed
        raise RuntimeError("master cudaMalloc: out of memory")

    monkeypatch.setattr(masters, "build_master", fail)
    result, audit = masters.try_build_master_resident(["a", "b", "c"],
        lambda key: np.ones((3, 5), np.float32), frame_type="bias", shape=(3, 5))
    assert result is None and workspace.closed
    assert audit["uploaded_frames"] == 3
    assert audit["released_before_next_master_group"] is True


@pytest.mark.parametrize("error", [ValueError("input changed"), RuntimeError("rejection failed to converge")])
def test_resident_cpu_scientific_or_source_errors_are_not_silent_fallback(monkeypatch, error):
    workspace = _Workspace()
    _backend(monkeypatch, workspace)

    def reader(key):
        raise error

    with pytest.raises(type(error), match=str(error)):
        masters.try_build_master_resident(["a", "b", "c"], reader, frame_type="bias", shape=(3, 5))
    assert workspace.closed


@pytest.mark.parametrize("budget", [-1, True, 1.2, 2**63])
def test_resident_cpu_invalid_budget_fails_before_backend(monkeypatch, budget):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("CUDA queried"))
    with pytest.raises(ValueError, match="device_cache_bytes"):
        masters.try_build_master_resident(["a", "b", "c"], lambda key: None,
            frame_type="bias", shape=(3, 5), device_cache_bytes=budget)


@pytest.mark.parametrize("resident", [False, True])
def test_pipeline_master_resident_cpu_routes_without_unconditional_input_npy(tmp_path, monkeypatch, resident):
    from glass import wbpp_independent as pipeline

    ids = [f"B{i:03}" for i in range(65)]
    seen = []
    group = {"id": "bias", "group_type": "bias", "frame_ids": ids, "shape": [3, 5],
             "parameters": {}, "master_config": {"rejection": "none"},
             "calibration": {"master_bias": None, "master_dark": None, "master_flat": None}}
    prepared = {"groups": [group], "light_groups": [],
                "manifest": {"frames": [{"id": key, "path": key} for key in ids]},
                "request": {"wbpp_parameters": {}, "options": {"device_cache_bytes": None if resident else 0}}}
    monkeypatch.setattr(pipeline, "_read_frame", lambda row: np.full((3, 5), int(row["id"][1:]) / 100, np.float32))

    def product():
        return SimpleNamespace(pixels=np.full((3, 5), .2, np.float32), coverage=np.full((3, 5), 65, np.uint32),
            rejection_low=np.zeros((3, 5), np.uint32), rejection_high=np.zeros((3, 5), np.uint32), audit={})

    def original_build(stack, **kwargs):
        assert not resident
        assert all(Path(path).is_file() for path in stack)
        return product()

    monkeypatch.setattr(masters, "build_master", original_build)
    if resident:
        def cached_build(frame_ids, reader, **kwargs):
            assert kwargs["device_cache_bytes"] is None
            for source_id in frame_ids:
                seen.append(source_id)
                np.testing.assert_array_equal(reader(source_id), np.full((3, 5), int(source_id[1:]) / 100, np.float32))
            result = product()
            result.audit["input_cache"] = {"tier": "gpu", "temporary_input_npy_count": 0}
            return result, result.audit["input_cache"]

        monkeypatch.setattr(masters, "try_build_master_resident", cached_build)
    else:
        monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("disabled cache queried GPU"))
    events = []
    result = pipeline._execute(prepared, tmp_path, lambda *event: events.append(event))
    assert result["last_requested_stage"] == "masters"
    folder = tmp_path / "master_bias/inputs"
    assert folder.exists() is not resident
    assert len(list(folder.glob("*.npy"))) == (0 if resident else 65)
    if resident:
        assert seen == ids
    else:
        audit = events[-1][2]["audit"]["input_cache"]
        assert audit["temporary_input_npy_count"] == 65
        assert audit["fallback_reason"] == "disabled_by_budget"


@pytest.fixture
def gpu():
    if not wbpp_gpu.available_cuda() or not getattr(wbpp_gpu._backend(), "cuda_masters_resident_input", False):
        pytest.skip("master resident CUDA entry point unavailable")


@pytest.mark.parametrize("kind", ["bias", "flat"])
@pytest.mark.parametrize("combination", ["average", "median", "minimum", "maximum"])
@pytest.mark.parametrize("rejection", ["none", "percentile", "sigma", "winsorized", "linear_fit", "gesd", "rcr"])
def test_gpu_resident_matches_all_original_master_branches(gpu, tmp_path, kind, combination, rejection):
    data = np.random.default_rng(195312).uniform(.08, .7, (20, 17, 33)).astype(np.float32)
    data[:, 0, 0] = 0
    data[:, 0, 1] = 1
    bias = np.full((17, 33), .025, np.float32) if kind == "flat" else None
    config = masters.MasterConfig(combination=combination, rejection=rejection)
    expected = masters.build_master(list(data), frame_type=kind, master_bias=bias, config=config)
    actual, audit = masters.try_build_master_resident(range(len(data)), lambda i: data[i],
        frame_type=kind, shape=data.shape[1:], master_bias=bias, config=config, work_dir=tmp_path)
    if actual is None:
        pytest.skip("device budget unavailable: " + audit["fallback_reason"])
    for name in ("pixels", "rejection_low", "rejection_high", "coverage", "normalization_scales"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    if kind == "flat":
        np.testing.assert_array_equal(actual.frame_locations, expected.frame_locations)
    assert actual.audit["resident_input"] is True
    assert audit["uploaded_frames"] == len(data)
    assert audit["released_before_next_master_group"] is True
    assert not list(tmp_path.rglob("*.npy"))


@pytest.mark.parametrize("kind", ["bias", "flat"])
def test_gpu_cached_whole_rows_match_original_flattened_and_short_tiles(gpu, tmp_path, kind):
    data = np.random.default_rng(4096).uniform(.1, .9, (65, 257, 259)).astype(np.float32)
    config = masters.MasterConfig(rejection="none")
    expected = masters.build_master(list(data), frame_type=kind, config=config)
    actual, audit = masters.try_build_master_resident(range(65), lambda i: data[i],
        frame_type=kind, shape=data.shape[1:], config=config, work_dir=tmp_path)
    if actual is None:
        pytest.skip("device budget unavailable: " + audit["fallback_reason"])
    assert actual.audit["tile_pixels"] % 259 == 0
    assert actual.audit["tile_pixels"] < 257 * 259
    assert actual.audit["tile_pixels"] != expected.audit["tile_pixels"]
    np.testing.assert_array_equal(actual.pixels.view(np.uint32), expected.pixels.view(np.uint32))
    np.testing.assert_array_equal(actual.coverage, expected.coverage)
    np.testing.assert_array_equal(actual.normalization_scales, expected.normalization_scales)


def test_gpu_cached_precalibrated_large_scale_reuses_same_two_pass_arithmetic(gpu, tmp_path):
    data = np.random.default_rng(4097).normal(.3, .003, (20, 65, 67)).astype(np.float32)
    data[0, 11:42, 10:40] += .3
    cfg = masters.MasterConfig(large_scale_rejection=True, large_scale_layers=1)
    expected = masters.build_master(list(data), frame_type="flat", config=cfg,
                                    precalibrated=True, work_dir=tmp_path)
    actual, audit = masters.try_build_master_resident(range(20), lambda i: data[i],
        frame_type="flat", shape=data.shape[1:], config=cfg, precalibrated=True, work_dir=tmp_path)
    if actual is None:
        pytest.skip("device budget unavailable: " + audit["fallback_reason"])
    for name in ("pixels", "rejection_low", "rejection_high", "coverage", "normalization_scales"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    assert actual.audit["large_scale_added"] == expected.audit["large_scale_added"]
    assert list(Path(tmp_path).iterdir()) == []
