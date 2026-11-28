"""Native-derived control-flow regressions for GPU Linear Fit and RCR.

The repeated-value fixtures are columns 11/12 of the recorded 32-case native
ImageIntegration oracle. In particular, zero robust scale terminates RCR even
when a visually obvious outlier remains; substituting ordinary sigma clipping
would fail these tests.
"""
from __future__ import annotations

import numpy as np
import pytest

from glass.engine import wbpp_gpu


@pytest.fixture(scope="module")
def native():
    try:
        module = wbpp_gpu._backend()
    except wbpp_gpu.CUDAUnavailableError as exc:
        pytest.skip(str(exc))
    if not hasattr(module, "rejection_mask"):
        pytest.skip("Rebuild independent CUDA extension with generic rejection ABI")
    return module


def run(native, data, mode, *, valid=None, **controls):
    values = np.ascontiguousarray(data, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None, None]
    if valid is None:
        valid = np.ones(values.shape, dtype=np.uint8)
    settings = {"linear_fit_low": 2.3, "linear_fit_high": 1.7,
                "rcr_limit": .5, "clip_low": True, "clip_high": True}
    settings.update(controls)
    result = native.rejection_mask(values, np.ascontiguousarray(valid, dtype=np.uint8),
                                   mode, controls=settings, thresholds=None, iterations=None)
    assert result["failures"] == 0
    return result


@pytest.mark.parametrize("side", ["low", "high"])
def test_native_repeated_plateau_distinguishes_linear_fit_and_rcr(native, side):
    data = np.full(20, .3, dtype=np.float32)
    outlier = 0 if side == "high" else 19
    data[outlier] = .9 if side == "high" else .01
    linear = run(native, data, 5)
    expected = np.zeros((20, 1, 1), dtype=np.uint8)
    expected[outlier] = 2 if side == "high" else 1
    np.testing.assert_array_equal(linear["flags"], expected)
    rcr = run(native, data, 6)
    np.testing.assert_array_equal(rcr["flags"], np.zeros_like(expected))


@pytest.mark.parametrize("mode", [5, 6])
def test_disabled_tails_do_not_fit_or_reject(native, mode):
    rng = np.random.default_rng(312195)
    data = rng.uniform(.1, .9, (20, 3, 5)).astype(np.float32)
    result = run(native, data, mode, clip_low=False, clip_high=False)
    assert not result["flags"].any()
    assert not result["slope"].any()


@pytest.mark.parametrize("side", ["low", "high"])
def test_linear_fit_disabled_tail_preserves_native_plateau_outlier(native, side):
    data = np.full(20, .3, dtype=np.float32)
    data[0] = .9 if side == "high" else .01
    result = run(native, data, 5, clip_low=side != "low", clip_high=side != "high")
    assert not result["flags"].any()


def test_linear_fit_minimum_population_and_original_frame_mapping(native):
    data = np.full((23, 1, 2), .3, dtype=np.float32)
    data[21, 0, :] = .9
    valid = np.ones(data.shape, dtype=np.uint8)
    valid[[0, 7, 19], 0, 0] = 0
    valid[:, 0, 1] = 0
    valid[[1, 3, 8, 21], 0, 1] = 1
    result = run(native, data, 5, valid=valid)
    expected = np.zeros_like(valid)
    expected[21, 0, 0] = 2
    np.testing.assert_array_equal(result["flags"], expected)


def test_native_rcr_inverse_erf_rounding_boundary(native):
    # Actual ImageIntegration oracle: combination_matrix_v1 bias[:,15,8].
    # Generic CUDA erfinv changes quantiles by 1--3 ULP, moving the medfit
    # optimum enough to reject sample 8. Native retains all twenty samples.
    samples = np.array([
        .1983400136232376, .17859132587909698, .1911083310842514,
        .18201524019241333, .22483715415000916, .19404999911785126,
        .22043681144714355, .20022526383399963, .23419663310050964,
        .20420494675636292, .2155383974313736, .19955115020275116,
        .20171289145946503, .20569439232349396, .21806728839874268,
        .19798362255096436, .2083066701889038, .20251339673995972,
        .22315238416194916, .2021639049053192,
    ], dtype=np.float32)
    result = run(native, samples, 6, rcr_limit=.1)
    np.testing.assert_array_equal(result["flags"], np.zeros((20, 1, 1), np.uint8))


@pytest.mark.parametrize("mode", [5, 6])
@pytest.mark.parametrize("frames", [513, 4096])
def test_population_above_legacy_local_array_caps(native, mode, frames):
    # Equal values make this a quick capacity/memory-mapping regression.
    data = np.full((frames, 1, 2), .375, dtype=np.float32)
    result = run(native, data, mode)
    assert result["flags"].shape == data.shape
    assert not result["flags"].any()
    assert not result["slope"].any()
