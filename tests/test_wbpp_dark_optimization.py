from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from glass.engine.wbpp_dark_optimization import (
    UnsupportedDarkOptimization, optimize_dark, validate_parameters,
)
from glass.engine.wbpp_gpu import available_cuda


def _cuda():
    if not available_cuda():
        pytest.skip("optional WBPP CUDA module/device unavailable")


@pytest.mark.parametrize("kwargs", [
    {"low": -1}, {"low": 11}, {"low": float("nan")}, {"low": True},
    {"threshold": -1}, {"threshold": 2}, {"threshold": 10**1000},
    {"window": -1}, {"window": 3.5}, {"window": True},
    {"cfa_bin": 4}, {"cfa_bin": True}, {"parallel_rows": 1},
])
def test_invalid_controls_fail_before_cuda(kwargs):
    with pytest.raises(UnsupportedDarkOptimization):
        optimize_dark(np.ones((8, 8)), np.ones((8, 8)), **kwargs)


@pytest.mark.parametrize("target,dark", [
    (np.ones(8), np.ones(8)),
    (np.ones((8, 8)), np.ones((7, 8))),
    (np.ones((4, 8, 8)), np.ones((4, 8, 8))),
    (np.ones((8, 8)), np.ones((2, 8, 8))),
    (np.full((8, 8), np.inf), np.ones((8, 8))),
    (np.ones((8, 8)), np.full((8, 8), 1e300)),
    (np.ones((8, 8), complex), np.ones((8, 8))),
])
def test_invalid_samples_fail_before_cuda(target, dark):
    with pytest.raises(UnsupportedDarkOptimization):
        optimize_dark(target, dark)


def test_missing_cuda_entry_point_has_no_cpu_fallback(monkeypatch):
    from types import SimpleNamespace
    from glass.engine import wbpp_gpu

    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: SimpleNamespace())
    with pytest.raises(wbpp_gpu.CUDAUnavailableError, match="lacks dark optimization"):
        optimize_dark(np.ones((8, 8)), np.ones((8, 8)))


def test_parameter_validation_is_pure_and_uses_native_field_names(monkeypatch):
    from glass.engine import wbpp_gpu
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("pure validation touched CUDA"))
    assert validate_parameters() == {"darkOptimizationLow": 3.0, "darkOptimizationThreshold": 0.0,
                                      "darkOptimizationWindow": 1024}
    result = validate_parameters({"darkOptimizationThreshold": .01, "darkOptimizationWindow": np.int64(65535)})
    assert result == {"darkOptimizationLow": 3.0, "darkOptimizationThreshold": float(np.float32(.01)),
                      "darkOptimizationWindow": 65535}


@pytest.mark.parametrize("config", [[], {"unknown": 0}, {"darkOptimizationWindow": 2.1},
                                    {"darkOptimizationLow": -1}, {"darkOptimizationThreshold": None}])
def test_pure_validation_rejects_invalid_fields(config):
    with pytest.raises(UnsupportedDarkOptimization):
        validate_parameters(config)


def test_sparse_dark_disables_optimization_globally():
    _cuda()
    dark = np.random.default_rng(823).uniform(.01, .02, (2, 16, 16)).astype(np.float32)
    dark[0].ravel()[:20] = .1
    dark[1].ravel()[:15] = .1
    result = optimize_dark(dark + np.float32(.2), dark, low=10, window=0)
    np.testing.assert_array_equal(result.factors, np.ones(2, np.float32))
    assert result.audit["disabled"] is True
    assert result.audit["evaluations"] == [0, 0]
    assert result.audit["retained"][0] == 20


@pytest.mark.parametrize("binning", [1, 2, 3])
def test_threshold_statistics_and_geometry_are_independently_checkable(binning):
    _cuda()
    rng = np.random.default_rng(8712)
    dark = rng.uniform(.01, .09, (45, 57)).astype(np.float32)
    target = np.float32(.1) + np.float32(1.71) * dark
    result = optimize_dark(target, dark, low=0, window=9, cfa_bin=binning)
    h, w = dark.shape[0] // binning, dark.shape[1] // binning
    down = np.empty((h, w), np.float32)
    for y in range(h):
        for x in range(w):
            down[y, x] = np.sum(dark[y*binning:(y+1)*binning,
                                    x*binning:(x+1)*binning], dtype=np.float64) / (binning**2)
    center = float(np.median(down.astype(np.float64)))
    mad = float(np.median(np.abs(down.astype(np.float64) - center)))
    assert result.audit["medians"] == [center]
    assert result.audit["mads"] == [mad]
    assert result.audit["thresholds"] == [center]
    assert result.audit["retained"] == [int(np.count_nonzero(down >= center))]
    assert tuple(result.audit["rectangle_xywh"]) == ((w-9)//2, (h-9)//2, 9, 9)
    assert result.audit["evaluations"][0] > 10
    assert np.all(np.isfinite(result.factors))
    assert result.audit["native_runtime_required"] is False


def test_known_perfect_correlation_and_negative_correlation():
    _cuda()
    rng = np.random.default_rng(4932)
    dark = np.zeros((64, 64), np.float32)
    dark[::3, ::5] = rng.uniform(.005, .08, dark[::3, ::5].shape)
    for coefficient in (0, .73, 1.9, 4.3):
        target = np.asarray(.2 + coefficient*dark.astype(np.float64), np.float32)
        result = optimize_dark(target, dark, low=0, window=0)
        assert abs(float(result.factors[0]) - coefficient) < .0006
    result = optimize_dark(.2-dark, dark, low=0, window=0)
    assert result.factors[0] == 0


@pytest.mark.parametrize("name", ["low0", "low3", "window", "threshold", "sparse"])
def test_native_dark_factor_bit_patterns(name):
    _cuda()
    root = Path(os.environ.get("GLASS_WBPP_PARITY_ROOT", "C:/wbpp195_benchmark_20261008"))
    root /= "expansion_v2/calibration/dark_optimization_v2"
    if not (root / "native_report.json").exists():
        pytest.skip("external native dark optimization oracle not installed")
    config = json.loads((root / "config.json").read_text())
    native = json.loads((root / "native_report.json").read_text())
    parameters = next(c for c in config["cases"] if c["name"] == name)["parameters"]
    row = next(c for c in native["cases"] if c["name"] == name)
    assert row["ok"] is True
    target = np.load(root / "target_native.npy")
    dark = np.load(root / ("sparse_native.npy" if name == "sparse" else "dark_native.npy"))
    expected = np.asarray(row["result_fields"]["outputData"][0][1:2], np.float32)
    result = optimize_dark(target, dark, low=parameters["darkOptimizationLow"],
                           threshold=parameters["darkOptimizationThreshold"],
                           window=parameters["darkOptimizationWindow"])
    np.testing.assert_array_equal(result.factors.view(np.uint32), expected.view(np.uint32))


def _parallel_matches_serial(target, dark, **parameters):
    """Compare scheduling changes against the retained CUDA implementation."""
    _cuda()
    from glass.engine.wbpp_gpu import _backend
    native = _backend()
    if not getattr(native, "cuda_dark_optimization_parallel", False):
        pytest.skip("parallel dark-objective CUDA entry point unavailable")
    serial = native.dark_optimization(target, dark, **parameters)
    parallel = native.dark_optimization_parallel(target, dark, **parameters)
    np.testing.assert_array_equal(np.asarray(parallel["factors"]).view(np.uint32),
                                  np.asarray(serial["factors"]).view(np.uint32))
    for key in ("medians", "mads", "thresholds"):
        np.testing.assert_array_equal(np.asarray(parallel[key], np.float64).view(np.uint64),
                                      np.asarray(serial[key], np.float64).view(np.uint64))
    for key in ("retained", "evaluations", "rectangle_xywh"):
        np.testing.assert_array_equal(parallel[key], serial[key])
    assert parallel["disabled"] is serial["disabled"]
    assert serial["row_combination"] == "device_serial"
    return parallel


def _search_fixture(shape, coefficient=1.71):
    rng = np.random.default_rng(194958 + int(np.prod(shape)))
    dark = rng.uniform(.001, .01, shape).astype(np.float32)
    dark.reshape(-1)[::5] = rng.uniform(.1, .3, dark.reshape(-1)[::5].size)
    target = (.32 + coefficient * dark.astype(np.float64)
              + rng.normal(0, .003, shape)).astype(np.float32)
    return target, dark


@pytest.mark.parametrize("shape,window", [
    ((17, 31), 0), ((19, 32), 0), ((23, 33), 0), ((257, 259), 0),
    ((45, 57), 9), ((45, 57), 1), ((45, 57), 65535),
])
def test_parallel_objective_preserves_row_lane_and_window_boundaries(shape, window):
    target, dark = _search_fixture(shape)
    result = _parallel_matches_serial(target, dark, low=3, window=window)
    assert result["disabled"] is False
    assert result["evaluations"][0] > 10


@pytest.mark.parametrize("coefficient", [-2., 0., .13, .5, 1.9, 4.3, 25.])
def test_parallel_gpu_search_preserves_bracketing_and_golden_decisions(coefficient):
    target, dark = _search_fixture((47, 61), coefficient)
    result = _parallel_matches_serial(target, dark, low=0, window=0)
    assert result["disabled"] is False


@pytest.mark.parametrize("binning", [2, 3])
def test_parallel_search_preserves_cfa_binning_and_remainder(binning):
    target, dark = _search_fixture((95, 113))
    result = _parallel_matches_serial(target, dark, low=0, window=17, cfa_bin=binning)
    assert result["disabled"] is False


@pytest.mark.parametrize("dark_channels,threshold", [(1, 0.), (3, 0.), (3, .02)])
def test_parallel_channels_keep_independent_search_states(dark_channels, threshold):
    _, dark = _search_fixture((dark_channels, 37, 53))
    matched = np.repeat(dark, 3, axis=0) if dark_channels == 1 else dark
    coefficients = np.asarray([.2, 1.9, 7.3], np.float32)[:, None, None]
    target = (np.float32(.2) + coefficients * matched).astype(np.float32)
    result = _parallel_matches_serial(target, dark, low=0, threshold=threshold, window=0)
    assert result["disabled"] is False
    assert len(result["evaluations"]) == 3


def test_parallel_sparse_dark_preserves_global_disable():
    dark = np.random.default_rng(823).uniform(.01, .02, (2, 16, 16)).astype(np.float32)
    dark[0].reshape(-1)[:20] = .1
    dark[1].reshape(-1)[:15] = .1
    result = _parallel_matches_serial(dark + np.float32(.2), dark,
                                      low=10, threshold=0, window=0)
    assert result["disabled"] is True
    assert result["evaluations"] == [0, 0]
    assert result["row_combination"] == "none"


@pytest.mark.parametrize("channels", [1, 3])
def test_parallel_search_reports_row_combination_and_transfers(channels):
    shape = (45, 57) if channels == 1 else (channels, 45, 57)
    target, dark = _search_fixture(shape)
    result = _parallel_matches_serial(target, dark, low=3, window=0)
    # Each loop round evaluates one candidate per running channel; the
    # longest search sets the number of rounds.
    rounds = max(result["evaluations"])
    status, rows = 4 * (1 + channels), 8 * 2 * 45 * channels
    assert result["row_combination"] in ("host", "device")
    if result["row_combination"] == "host":
        assert result["host_row_buffer_bytes"] == rows
        assert result["synchronizations"] == 2 * rounds + 1
        assert result["readback_bytes"] == (rounds + 1) * (status + rows) + rounds * rows
        assert result["host_value_argument_bytes"] == rounds * (16 * 8 + 16 * 4)
    else:
        assert result["host_row_buffer_bytes"] == result["host_value_argument_bytes"] == 0
        assert result["synchronizations"] == rounds + 1
        assert result["readback_bytes"] == (rounds + 1) * status


@pytest.mark.parametrize("name", ["low0", "low3", "window", "threshold", "sparse"])
def test_parallel_search_preserves_saved_native_factors(name):
    root = Path(os.environ.get("GLASS_WBPP_PARITY_ROOT", "C:/wbpp195_benchmark_20261008"))
    root /= "expansion_v2/calibration/dark_optimization_v2"
    if not (root / "native_report.json").exists():
        pytest.skip("external native dark optimization oracle not installed")
    config = json.loads((root / "config.json").read_text())
    report = json.loads((root / "native_report.json").read_text())
    parameters = next(c for c in config["cases"] if c["name"] == name)["parameters"]
    row = next(c for c in report["cases"] if c["name"] == name)
    target = np.load(root / "target_native.npy")
    dark = np.load(root / ("sparse_native.npy" if name == "sparse" else "dark_native.npy"))
    result = _parallel_matches_serial(target, dark, low=parameters["darkOptimizationLow"],
        threshold=parameters["darkOptimizationThreshold"], window=parameters["darkOptimizationWindow"])
    expected = np.asarray(row["result_fields"]["outputData"][0][1:2], np.float32)
    np.testing.assert_array_equal(result["factors"].view(np.uint32), expected.view(np.uint32))
