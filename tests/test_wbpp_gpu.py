"""Numerical CUDA/reference checks, skipped explicitly without the optional module."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from glass.engine import wbpp_gpu
from glass.engine.wbpp_integration import generalized_esd
from glass.engine.wbpp_local_normalization import WBPPNormalizationData, XNMLError, read_xnml


@pytest.fixture
def gpu():
    if not wbpp_gpu.available_cuda():
        pytest.skip("optional WBPP CUDA primitives/device unavailable")
    return wbpp_gpu


def _model(channels=1, grid_shape=(4, 5), global_normalization=False):
    rng = np.random.default_rng(101)
    shape = (channels, *grid_shape)
    options = {}
    if global_normalization:
        options = {
            "global_scale": np.linspace(0.7, 1.3, channels),
            "global_target_location": np.linspace(0.02, 0.1, channels),
            "global_reference_location": np.linspace(0.08, 0.03, channels),
            "relative_scale_factors": np.full(channels, 17.0),
        }
    return WBPPNormalizationData(
        reference_width=53, reference_height=37, scale=16, data_version=2,
        valid=True, scaling=rng.uniform(0.4, 1.4, shape).astype(np.float32),
        zero_offset=rng.uniform(-0.1, 0.1, shape).astype(np.float32),
        bias=np.linspace(0.001, 0.013, channels), **options,
    )


@pytest.mark.parametrize("grid_shape", [(1, 1), (1, 5), (4, 1), (4, 5)])
@pytest.mark.parametrize("global_normalization", [False, True])
@pytest.mark.parametrize("arithmetic", ["pcl_xy", "imageintegration"])
def test_ln_all_pixels_including_asymmetric_boundaries(
    gpu, grid_shape, global_normalization, arithmetic,
):
    model = _model(grid_shape=grid_shape, global_normalization=global_normalization)
    image = np.random.default_rng(4).normal(0.3, 0.1, (37, 53))
    actual = gpu.apply_ln(image, model, arithmetic=arithmetic)
    expected = model.apply(image)
    np.testing.assert_allclose(actual, expected, rtol=3e-15, atol=5e-16)


def test_ln_tile_origin_multichannel_dtype_and_nonfinite(gpu):
    model = _model(channels=3, global_normalization=True)
    image = np.random.default_rng(5).random((7, 9, 3)).astype(np.float32)
    image[0, 0] = [np.nan, np.inf, -np.inf]
    options = dict(origin=(44, 30), channel_axis=-1, dtype=np.float32)
    actual = gpu.apply_ln(image, model, **options)
    expected = model.apply(image, **options)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32


def test_ln_native_imageintegration_fma_golden_samples(gpu):
    # Recovered from independent Float64 native integrations of three duplicate
    # inputs; these Float32 samples distinguish arithmetic order from merely
    # mathematically equivalent spline formulas (327680-sample native fixture).
    model = WBPPNormalizationData(
        reference_width=128, reference_height=128, scale=32, data_version=2,
        valid=True, scaling=np.ones((1, 4, 4), dtype=np.float32),
        zero_offset=np.array([[[-100, 0, 0, 0], [0, 0, 0, 0],
                               [-1, 0, 0, 0], [0, 0, 0, 0]]], dtype=np.float32),
        bias=np.zeros(1),
    )
    goldens = [
        (10, 55, 1045220570, 3172367634),
        (10, 55, 1045220551, 3172367710),
        (24, 49, 1045220557, 3199300653),
        (25, 40, 1045220556, 3220304409),
        (48, 16, 1045220564, 3213518437),
        (32, 46, 1045220555, 3197714842),
        (35, 40, 1045220562, 3207594205),
        (36, 43, 1045220550, 3198980519),
    ]
    for y, x, raw_bits, native_bits in goldens:
        raw = np.array([[raw_bits]], dtype=np.uint32).view(np.float32)
        actual = gpu.apply_ln(
            raw, model, origin=(x, y), dtype=np.float32, arithmetic="imageintegration",
        )
        assert actual.view(np.uint32)[0, 0] == native_bits


def test_ln_native_bias_and_global_scale_fusion_golden(gpu):
    model = WBPPNormalizationData(
        reference_width=128, reference_height=128, scale=32, data_version=2,
        valid=True,
        scaling=np.array([[[.75, 1.5, 2, .5], [1, 2, .75, 1.25],
                           [3, .5, 1, 2], [.25, 1.75, 2.5, .75]]], dtype=np.float32),
        zero_offset=np.array([[[-100, 0, 0, 0], [0, 0, 0, 0],
                               [-1, 0, 0, 0], [0, 0, 0, 0]]], dtype=np.float32),
        bias=np.array([.125]), global_scale=np.array([.75]),
        global_target_location=np.array([.25]), global_reference_location=np.array([.0625]),
    )
    raw = np.array([[1045220559]], dtype=np.uint32).view(np.float32)
    actual = gpu.apply_ln(
        raw, model, origin=(64, 96), dtype=np.float32, arithmetic="imageintegration",
    )
    # Native order multiplies A by global S before the final FMA; separately
    # evaluating local then global normalization rounds one Float32 ULP upward.
    assert actual.view(np.uint32)[0, 0] == 3163344052


def test_ln_real_wbpp_compressed_coefficients(gpu):
    path = Path(
        "C:/wbpp195_benchmark_20261008/wbpp/registered/"
        "Light_BIN-1_9600x6422_EXPOSURE-600.00s_FILTER-H_mono/LIGHT_H_0001_c_r.xnml"
    )
    if not path.exists():
        pytest.skip("local WBPP benchmark XNML unavailable")
    model = read_xnml(path)
    rng = np.random.default_rng(40)
    for origin in ((0, 0), (4700, 3100), (9581, 6405)):
        image = rng.uniform(0.0, 0.9, (17, 19))
        np.testing.assert_allclose(
            gpu.apply_ln(image, model, origin=origin),
            model.apply(image, origin=origin), rtol=3e-15, atol=5e-16,
        )


@pytest.mark.parametrize("frames", [1, 2, 3, 20, 200])
@pytest.mark.parametrize("rule", ["imageintegration", "pcl_tail"])
def test_esd_matches_reference_with_variable_populations(gpu, frames, rule):
    rng = np.random.default_rng(302)
    samples = rng.normal(0.2, 0.015, (frames, 5, 7))
    valid = rng.random(samples.shape) > 0.13
    if frames >= 20:
        samples[-3:] += 0.6
        samples[:2] -= 0.5
    valid[:, 0, 0] = False
    samples[~valid] = np.nan
    expected = np.zeros(samples.shape, dtype=bool)
    for y in range(5):
        for x in range(7):
            selected = valid[:, y, x]
            expected[selected, y, x] = generalized_esd(
                samples[selected, y, x], rule=rule
            ).rejected
    actual = gpu.generalized_esd_mask(samples, valid=valid, rule=rule)
    np.testing.assert_array_equal(actual, expected)


def test_esd_distinguishes_native_candidate_selection_from_pcl_tail(gpu):
    # Noncontiguous significant candidate iterations cannot become a tail mask.
    samples = np.array([0.2] * 14 + [0.4, 0.45, 0.5, 0.55, 0.6, 0.8])
    native = gpu.generalized_esd_mask(samples)
    helper = gpu.generalized_esd_mask(samples, rule="pcl_tail")
    np.testing.assert_array_equal(native, generalized_esd(samples).rejected)
    np.testing.assert_array_equal(helper, generalized_esd(samples, rule="pcl_tail").rejected)
    assert native.sum() == 3
    assert helper.sum() == 6


def test_esd_native_float32_threshold_boundary(gpu):
    # Independent native n=3/alpha=.001 probe at pixel (99,114). A double
    # lambda incorrectly rejects the third sample; the native float lambda
    # accepts it. Keep this scientific counterexample in the portable suite.
    values = [0.3106802999973297, 0.310977578163147, 0.8111913800239563]
    options = dict(outliers_fraction=0.1, alpha=0.001)
    assert not gpu.generalized_esd_mask(values, **options).any()
    assert gpu.generalized_esd_mask(values, rule="pcl_tail", **options)[2]


def test_esd_native_probability_stopping_boundary(gpu):
    # Native real-image pixel (2818,6), 170 range-valid samples after the
    # Float32 whole-row LN shift. At candidate iteration35, R=3.4834525569124.
    # An accurate inverse CDF rounds lambda to3.4834525585 and accepts it;
    # native's probability stopping tolerance gives3.4834518433 and rejects it.
    samples = np.frombuffer(bytes.fromhex(
        "4daf4d3b434a3b3b9c487e3bcf915d3bb0eb563b2eb45e3bc3124a3b40924c3b"
        "22157f3bb867593bc2e15e3b3dbb4a3b24435a3b1912453b9af5603bb455533b"
        "081f603bab45413b01583e3b1ada453b0a95203b75d36e3bbcc52e3b222ea43b"
        "f941673bd4f7303b502f5d3b6ea4683b0dc34b3b3e7d323bc0ce733bd3d55d3b"
        "1ac4553beb44523baad6433b14172e3b9ad1543b548b613b6a6b5e3ba294433b"
        "9486043bfb68603b8211463ba4e66b3bb57b123ba10b433bdea0303b6f60583b"
        "34f3423b9f40823b6260613ba00f4f3b7270663b6ad15a3b02c64c3b82f1323b"
        "7fae443b75262e3bb99e603b3d3a553b509c463b7739233b74404f3b2f54443b"
        "b0e74a3b84c2623b63218b3b5b4df13e8f35603efb70693e8d1c203f2b95a23d"
        "d1f7c03e2af8433bbc1e8b3b3a12713b231e463b4f54643bd0934d3b240e313b"
        "5666013b356c173fffc0b13c6f28293e39f5ac3cad22d93d941f5e3b2f823e3b"
        "f43a523bb84e573bb0328d3bfab2753caedb0c3de448f83d3cce0d3f3a50fc3c"
        "8a22e93e4d6d423c6052523b7fcc7c3bdc9b3f3bcbf3e53a24f6423b22a8743b"
        "ea6d1a3b31c6503b4e0b2d3bc4f6353b8fef213bfcbaee3a80026f3b18ce4f3b"
        "85c15b3b48596d3b37763f3f0683523d6c6a5e3e2731fd3ea0021d3fab39773d"
        "dc66833bfd3b5c3b31b68e3b2a956d3b03a9983be631463bbac9503b74b5a13b"
        "4c25283f7f930a3ec2d7e03dccc5213fcde29f3e26ce033f162e703b0163613b"
        "1a23493b535d683c57f13f3d54a0dc3ec79b443b12e63c3bba50493b1ee1723b"
        "6c82563ba2ab803bac95223b0c39723b40b14c3bbb3e5f3b76a05f3b0a60583b"
        "3e63133f5235483b570c393b222a443bd1555e3b77f7423b915e603b621a3c3b"
        "897f393b1c015c3b634d583b49f1613b2645693b7cc24e3b4aae383b2d1d4c3b"
        "28bc7b3bf89f593b"
    ), dtype="<f4")
    assert len(samples) == 170
    masks = gpu.generalized_esd_masks(samples)
    assert masks["high"].sum() == 35
    assert masks["low"].sum() == 0
    assert masks["rejected"][127]


def test_esd_direction_masks_use_eligible_median_on_gpu(gpu):
    rng = np.random.default_rng(86)
    values = rng.normal(0.2, 0.01, (30, 3, 7))
    values[:3] -= 0.4
    values[-4:] += 0.4
    valid = rng.random(values.shape) > 0.1
    actual = gpu.generalized_esd_masks(values, valid=valid)
    for y in range(3):
        for x in range(7):
            selected = valid[:, y, x]
            reference = generalized_esd(values[selected, y, x])
            for name in ("rejected", "low", "high"):
                expected = np.zeros(len(values), dtype=bool)
                expected[selected] = getattr(reference, name)
                np.testing.assert_array_equal(actual[name][:, y, x], expected)


@pytest.mark.parametrize("rule", ["imageintegration", "pcl_tail"])
def test_esd_constant_and_tied_samples(gpu, rule):
    samples = np.array([
        [1, 1, 1, 1, 1, 1, 1, 1],
        [-1, 1, -1, 1, 0, 0, -9, 9],
        [0, 0, 0, 0, 0, 0, 0, 1e-20],
    ], dtype=float).T
    expected = np.column_stack([
        generalized_esd(samples[:, i], rule=rule).rejected for i in range(samples.shape[1])
    ])
    np.testing.assert_array_equal(gpu.generalized_esd_mask(samples, rule=rule), expected)


def test_weighted_average_and_empty_populations(gpu):
    rng = np.random.default_rng(304)
    samples = rng.random((29, 5, 7))
    weights = rng.random(29)
    weights[0] = 0.0
    accepted = rng.random(samples.shape) > 0.2
    accepted[:, 0, 0] = False
    samples[~accepted] = np.nan
    samples[0] = np.inf  # zero-weight frames must never contaminate the sum
    active = accepted & (weights[:, None, None] > 0)
    products = np.where(active, samples, 0.0) * weights[:, None, None]
    denominator = np.sum(np.where(active, weights[:, None, None], 0.0), axis=0)
    expected = np.full((5, 7), np.nan)
    np.divide(products.sum(axis=0), denominator, out=expected, where=denominator > 0)
    actual = gpu.weighted_average(samples, weights, accepted)
    np.testing.assert_allclose(actual["image"], expected, rtol=3e-15)
    np.testing.assert_array_equal(actual["coverage"], active.sum(axis=0))
    np.testing.assert_allclose(actual["weight_sum"], denominator, rtol=3e-15)
    assert actual["coverage"].dtype == np.uint32


def test_gpu_api_never_falls_back_to_cpu(monkeypatch):
    def unavailable():
        raise wbpp_gpu.CUDAUnavailableError("test missing module")

    monkeypatch.setattr(wbpp_gpu, "_load_native", unavailable)
    assert not wbpp_gpu.available_cuda()
    assert wbpp_gpu.backend_status()["cpu_fallback"] is False
    with pytest.raises(wbpp_gpu.CUDAUnavailableError):
        wbpp_gpu.apply_ln(np.ones((2, 3)), _model())
    with pytest.raises(wbpp_gpu.CUDAUnavailableError):
        wbpp_gpu.generalized_esd_mask(np.ones((3, 2)))
    with pytest.raises(wbpp_gpu.CUDAUnavailableError):
        wbpp_gpu.weighted_average(np.ones((3, 2)), np.ones(3), np.ones((3, 2), dtype=bool))


def test_gpu_input_validation():
    with pytest.raises(XNMLError, match="arithmetic"):
        wbpp_gpu.apply_ln(np.ones((2, 3)), _model(), arithmetic="fastmath")
    with pytest.raises(XNMLError, match="rectangle"):
        wbpp_gpu.apply_ln(np.ones((2, 3)), _model(), origin=(52, 36))
    with pytest.raises(XNMLError, match="invalid"):
        wbpp_gpu.apply_ln(np.ones((2, 3)), replace(_model(), valid=False))
    with pytest.raises(ValueError, match="finite"):
        wbpp_gpu.generalized_esd_mask([1, 2, np.nan])
    with pytest.raises(ValueError, match="boolean"):
        wbpp_gpu.generalized_esd_mask([1, 2, 3], valid=[1, 1, 1])
    with pytest.raises(ValueError, match="rule"):
        wbpp_gpu.generalized_esd_mask([1, 2, 3], rule="rosner")
    with pytest.raises(ValueError, match="nonnegative"):
        wbpp_gpu.weighted_average([1, 2, 3], [1, -1, 1], [True, True, True])
    with pytest.raises(ValueError, match="sum of weights"):
        wbpp_gpu.weighted_average([0.2, 0.3], [1e308, 1e308], [True, True])


def test_native_binding_rejects_malformed_thresholds(gpu):
    native = gpu._load_native()
    with pytest.raises(ValueError, match="iteration"):
        native.generalized_esd_mask(
            np.ones((3, 2)), np.ones((3, 2), dtype=np.uint8),
            np.ones((4, 1)), np.array([0, 0, 0, 2], dtype=np.int32), True,
        )
