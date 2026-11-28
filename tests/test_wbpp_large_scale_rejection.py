"""Spatial rejection policies against independent morphology and native fixtures."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import maximum_filter, median_filter

from glass.engine import wbpp_gpu, wbpp_large_scale_rejection as ls


@pytest.fixture
def gpu():
    if not wbpp_gpu.available_cuda():
        pytest.skip("optional CUDA device/module unavailable")
    if not hasattr(wbpp_gpu._backend(), "large_scale_rejection"):
        pytest.skip("large-scale rejection native extension requires rebuilding")


def _spatial_reference(mask, layers, growth):
    values = mask.astype(np.float32)
    for layer in range(layers):
        radius = 1 << layer
        y, x = np.mgrid[-radius:radius+1, -radius:radius+1]
        wide = 4 * (x*x + y*y) <= (2*radius+1)**2
        narrow = x*x + y*y <= radius**2
        values = (median_filter(values, footprint=wide, mode="reflect")
                  + median_filter(values, footprint=narrow, mode="reflect")) * np.float32(.5)
    y, x = np.mgrid[-growth:growth+1, -growth:growth+1]
    footprint = 4 * (x*x+y*y) <= (2*growth+1)**2
    support = maximum_filter(np.rint(values * 255).astype(np.uint8), footprint=footprint, mode="reflect") != 0
    return mask | support, support


@pytest.mark.parametrize("layers", [1, 2, 3])
@pytest.mark.parametrize("growth", [1, 2, 5, 20])
def test_cuda_matches_independent_full_spatial_reference(layers, growth, gpu):
    rng = np.random.default_rng(8041)
    y, x = np.mgrid[:53, :67]
    mask = rng.random((53, 67)) < .31
    mask |= (x < 9) & (y < 14)
    mask |= (x-49)**2 + (y-36)**2 < 60
    before = mask.copy()
    result = ls.expand_rejection_gpu(mask, protected_layers=layers, growth=growth)
    expected, support = _spatial_reference(mask, layers, growth)
    np.testing.assert_array_equal(result.expanded, expected)
    np.testing.assert_array_equal(result.support, support)
    np.testing.assert_array_equal(mask, before)
    assert result.audit["initial_rejections"] == mask.sum()
    assert result.audit["expanded_rejections"] == expected.sum()


@pytest.mark.parametrize("layers", [1, 2, 3, 4, 5, 6])
def test_cuda_uniform_and_isolated_masks_across_all_scales(layers, gpu):
    masks = np.zeros((3, 97, 99), np.uint8)
    masks[1] = 1
    masks[2, 47, 49] = 1
    result = ls.expand_rejection_gpu(masks, protected_layers=layers)
    np.testing.assert_array_equal(result.expanded, masks)
    assert not result.support[0].any()
    assert result.support[1].all()
    assert not result.support[2].any()


def test_sides_use_separate_controls_and_leave_range_masks_to_caller(gpu):
    low = np.zeros((45, 47), np.uint8)
    high = low.copy()
    low[4:20, 4:20] = 1
    high[21:40, 24:43] = 1
    result = ls.apply_large_scale_rejection_gpu(
        low, high, largeScaleClipHigh=True, largeScaleClipHighGrowth=5)
    assert result["low"] is low
    assert result["audit"]["low"] == {"enabled": False}
    np.testing.assert_array_equal(result["high"], ls.expand_rejection_gpu(high, growth=5).expanded)
    assert result["audit"]["high"]["added_rejections"] > 0


@pytest.mark.parametrize("kwargs", [
    {"protected_layers": 0}, {"protected_layers": 7}, {"protected_layers": True},
    {"growth": 0}, {"growth": 21}, {"growth": 2.0},
])
def test_rejects_invalid_native_controls_before_cuda(monkeypatch, kwargs):
    monkeypatch.setattr(ls, "_backend", lambda: pytest.fail("invalid request initialized CUDA"))
    with pytest.raises(ValueError):
        ls.expand_rejection_gpu(np.zeros((50, 50), np.uint8), **kwargs)


@pytest.mark.parametrize("mask", [np.zeros((3,), np.uint8), np.zeros((0, 4), np.uint8),
                                  np.zeros((4, 4), np.float32), np.zeros((2, 3, 4, 5), np.uint8)])
def test_rejects_invalid_masks_before_cuda(monkeypatch, mask):
    monkeypatch.setattr(ls, "_backend", lambda: pytest.fail("invalid request initialized CUDA"))
    with pytest.raises(ValueError):
        ls.expand_rejection_gpu(mask)


def test_reports_missing_native_component_without_cpu_fallback(monkeypatch):
    monkeypatch.setattr(ls, "_backend", lambda: SimpleNamespace())
    with pytest.raises(RuntimeError, match="lacks large-scale rejection"):
        ls.expand_rejection_gpu(np.zeros((5, 5), np.uint8))
