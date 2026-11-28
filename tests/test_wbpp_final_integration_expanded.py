"""Expanded ordinary II policy and public CUDA component acceptance tests."""
import numpy as np
import pytest

from glass.engine import wbpp_final_integration as final
from glass.engine import wbpp_gpu


@pytest.fixture
def native():
    backend = wbpp_gpu._backend()
    if not getattr(backend, "cuda_expanded_integration", False):
        pytest.skip("expanded ImageIntegration CUDA extension is not built")
    return backend


@pytest.mark.parametrize("fraction", [0., 1.])
@pytest.mark.parametrize("alpha", [0., .05, 1.])
def test_esd_closed_interval_is_a_real_test_not_disabled(fraction, alpha):
    values = final.integration_esd_critical_values(20, outliers_fraction=fraction, alpha=alpha)
    assert len(values) == (1 if fraction == 0 else 18)
    assert np.isfinite(values).all()
    assert (values > 0).all()


@pytest.mark.parametrize("value", [True, -1., 1.001, float("nan"), float("inf"), 10 ** 999])
def test_esd_bad_scalar_fails_consistently(value):
    with pytest.raises(final.FinalIntegrationError):
        final.integration_esd_critical_values(20, alpha=value)


@pytest.mark.parametrize("combination", ["average", "median", "minimum", "maximum"])
def test_four_combinations_use_normalized_pixel_population(native, combination):
    source = np.array([.10, .15, .25, .50, .90], np.float32)[:, None, None]
    source = np.broadcast_to(source, (5, 4, 7)).copy()
    result = final.integrate_gpu(source, [None] * 5, [1] * 5, normalization="none", weight_mode="DontCare",
                                 wbpp_parameters={"rejection": "none", "combination": combination})
    expected = {"average": np.float32(source[:, 0, 0].astype(np.float64).sum() / 5),
                "median": np.float32(.25), "minimum": np.float32(.1), "maximum": np.float32(.9)}[combination]
    np.testing.assert_array_equal(result.pixels, np.full((4, 7), expected))
    np.testing.assert_array_equal(result.coverage, np.full((4, 7), 5))


def test_even_median_preserves_native_float32_addition(native):
    # Float32 median addition differs from computing an exact Double midpoint.
    source = np.array([.01, .03, .1, .2, .8, .9], np.float32)[:, None, None]
    result = final.integrate_gpu(source, [None] * 6, [1] * 6, normalization="none", weight_mode="DontCare",
                                 wbpp_parameters={"rejection": "none", "combination": "median"})
    expected = np.float32(np.float32(source[2, 0, 0] + source[3, 0, 0]) * np.float32(.5))
    assert result.pixels[0, 0].view("u4") == expected.view("u4")


@pytest.mark.parametrize("combination", ["median", "minimum", "maximum"])
def test_nonaverage_ignores_frame_weights_and_minimum_without_drizzle(native, combination):
    source = np.array([.1, .2, .4, .6, .9], np.float32)[:, None, None]
    result = final.integrate_gpu(source, [None] * 5, [0, 0, 0, 0, 0], normalization="none",
        wbpp_parameters={"rejection": "none", "combination": combination, "minWeight": 1})
    assert result.audit["active_frames"] == 5
    assert result.audit["frame_weighting_required"] is False


def test_disabled_rejection_maps_are_absent_products(native, tmp_path):
    source = np.full((5, 3, 4), .25, np.float32)
    result = final.integrate_gpu(source, [None] * 5, [1] * 5, output_dir=tmp_path / "integration",
                                 wbpp_parameters={"rejection": "none", "generateRejectionMaps": False})
    assert result.rejection_low is None and result.rejection_high is None
    assert "rejection_low" not in result.outputs and "rejection_high" not in result.outputs
    np.testing.assert_array_equal(result.pixels, source[0])


def test_linear_fit_requires_five_selected_images_before_cuda(monkeypatch):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("preflight must run before CUDA"))
    source = np.full((4, 2, 2), .3, np.float32)
    with pytest.raises(final.IntegrationDataError, match="five"):
        final.integrate_gpu(source, [None] * 4, [1, 1, 1, 1],
                             wbpp_parameters={"rejection": "linear_fit", "minWeight": .5})


def test_rejection_masks_preserve_frame_identity_and_range_reason(native):
    rng = np.random.default_rng(901)
    source = rng.normal(.25, .02, (5, 33, 35)).astype(np.float32)
    source[0, 3, 4] = 0
    result = final.integrate_gpu(source, [None] * 5, [1] * 5, normalization="none", weight_mode="DontCare",
                                 return_rejection_masks=True, wbpp_parameters={"rejection": "none"})
    assert result.rejection_masks.dtype == np.uint8
    assert result.rejection_masks.shape == source.shape
    assert result.rejection_masks[0, 3, 4] == 4
    assert np.count_nonzero(result.rejection_masks) == 1
    assert result.normalization_statistics.shape == (5, 6)
    assert result.drizzle_metadata["source_ids"] == [str(i) for i in range(5)]
    assert result.drizzle_metadata["backend"] == "cuda"
    np.testing.assert_array_equal(result.drizzle_metadata["weights"], np.ones(5))
    np.testing.assert_array_equal(result.drizzle_metadata["pedestals"], np.zeros(5))


def test_final_diagnostic_domain_retains_zero_and_saturated_samples(native):
    image = np.array([[0, .2, .4, .6, 1]], np.float32)
    statistics = native.final_integration_diagnostic_statistics(image)
    assert statistics[0] == float(image[0, 2])
    assert statistics[5] == image.size
    # A fully empty final image is reportable; unlike an input normalization
    # estimate, its zero BWMV scale must not abort integration.
    zero = native.final_integration_diagnostic_statistics(np.zeros((3, 7), np.float32))
    np.testing.assert_array_equal(zero, [0, 0, 0, 0, 0, 21])


def test_no_rejection_ignores_large_scale_checkbox_and_double_second_pass(native):
    rng = np.random.default_rng(5021)
    source = rng.normal(.23, .02, (7, 17, 23)).astype(np.float32)
    args = (source, [None] * 7, [1, 2, 3, 4, 5, 6, 7])
    plain = final.integrate_gpu(*args, normalization="additive_with_scaling",
                               wbpp_parameters={"rejection": "none"})
    checked = final.integrate_gpu(*args, normalization="additive_with_scaling", wbpp_parameters={
        "rejection": "none", "largeScaleClipLow": True, "largeScaleClipHigh": True})
    np.testing.assert_array_equal(checked.pixels.view("u4"), plain.pixels.view("u4"))
    assert checked.audit["large_scale_rejection_executed"] is False
    assert "rejection_pass_counts" not in checked.audit


def test_gpu_drizzle_metadata_keeps_active_order_and_pedestal_location(native):
    rng = np.random.default_rng(1245)
    source = rng.normal(.23, .02, (5, 17, 23)).astype(np.float32)
    pedestal = np.array([.001, .002, .003, .004, .005])
    weights = [.25, .125, 1., .875, .375]
    result = final.integrate_gpu(source, [None] * 5, weights, source_ids=list("abcde"),
        normalization="additive_with_scaling", pedestals=pedestal, subtract_pedestals=True,
        return_rejection_masks=True, wbpp_parameters={"rejection": "none", "minWeight": .25})
    metadata = result.drizzle_metadata
    assert metadata["source_ids"] == list("acde")
    np.testing.assert_array_equal(metadata["weights"], [1., 4., 3.5, 1.5])
    np.testing.assert_array_equal(metadata["pedestals"], pedestal[[0, 2, 3, 4]])
    assert metadata["scales"][0] == 1.
    for position, index in enumerate([0, 2, 3, 4]):
        original = native.final_integration_reference_statistics(source[index])
        assert metadata["locations"][position] == original[0] - pedestal[index]
        assert metadata["reference_locations"][position] == result.normalization_statistics[0, 0]
    assert result.audit["drizzle_metadata"]["weights"] == [1., 4., 3.5, 1.5]


def test_minimum_weight_selection_is_gpu_data_failure(native):
    with pytest.raises(final.IntegrationDataError, match="minWeight"):
        final.integrate_gpu(np.ones((3, 4, 5), np.float32), [None] * 3, [.1, .2, 1],
                             wbpp_parameters={"minWeight": .5})


def test_dn16_metadata_keeps_native_fused_location_subtraction(native):
    # Real native II/XDRZ regression: rounding the normalized pedestal before
    # subtracting it from the median loses one Double ULP for this sample.
    stats = np.array([[.0028443196788430214, .0003, .0004, .0006, .0008, 100]], np.float64)
    metadata = native.final_integration_metadata(stats, np.array([1.]), np.array([126.]), True)
    assert metadata["drizzle_table"][0, 0] == .0009216829198592723
    assert metadata["drizzle_table"][0, 3] == .0019226367589837492


def test_dn16_pixel_subtraction_preserves_fused_zero_boundary(native):
    source = np.full((3, 2, 3), .125, np.float32)
    result = final.integrate_gpu(source, [None] * 3, [1] * 3,
        normalization="none", weight_mode="DontCare", pedestals_dn16=[8191.875] * 3,
        subtract_pedestals=True, wbpp_parameters={"rejection": "none"})
    np.testing.assert_array_equal(result.pixels, np.full((2, 3), 6.776263578034403e-21, np.float32))
    np.testing.assert_array_equal(result.coverage, np.full((2, 3), 3))
    np.testing.assert_array_equal(result.rejection_low, np.zeros((2, 3), np.float32))


@pytest.mark.parametrize("low,high,expected", [(0., .5, .4955), (.5, 0., .4955), (0., 0., 0.)])
def test_diagnostic_two_sided_scalar_uses_nonzero_side(native, low, high, expected):
    values = native.final_integration_diagnostic_scalars(np.array([.2, .1, .1, low, high, 100.]), low, high)
    assert values[0] == expected
    assert values[1] == max(low, high)


@pytest.mark.parametrize("key,value", [("clipLow", 1), ("combination", "mode"), ("rcrLimit_4", 1.1),
    ("largeScaleClipHighGrowth", 0), ("largeScaleClipLowProtectedLayers", 6.5)])
def test_expanded_controls_reject_unsupported_values_before_cuda(key, value):
    with pytest.raises(final.FinalIntegrationError):
        final.validate_integration_parameters({key: value})
