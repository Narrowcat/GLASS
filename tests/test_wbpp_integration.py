"""Math and native-probe regressions, without a PixInsight test dependency."""

import numpy as np
import pytest

from glass.engine.wbpp_integration import (
    AffineNormalization,
    IntegrationConfig,
    IntegrationSemanticsError,
    apply_normalization,
    esd_critical_values,
    generalized_esd,
    imageintegration_esd_critical_values,
    integrate_stack,
    sn_scale,
    winsorized_sigma_clip,
)


def test_rosner_published_example_and_distinct_native_rule():
    # NIST/Rosner example: https://itl.nist.gov/div898/handbook/eda/section3/eda35h3.htm
    values = [
        -.25, .68, .94, 1.15, 1.2, 1.26, 1.26, 1.34, 1.38, 1.43, 1.49, 1.49,
        1.55, 1.56, 1.58, 1.65, 1.69, 1.7, 1.76, 1.77, 1.81, 1.91, 1.94, 1.96,
        1.99, 2.06, 2.09, 2.1, 2.14, 2.15, 2.23, 2.24, 2.26, 2.35, 2.37, 2.4,
        2.47, 2.54, 2.62, 2.64, 2.9, 2.92, 2.92, 2.93, 3.21, 3.26, 3.3, 3.59,
        3.68, 4.3, 4.64, 5.34, 5.42, 6.01,
    ]
    result = generalized_esd(values, outliers_fraction=10 / len(values), rule="rosner")
    np.testing.assert_array_equal(np.flatnonzero(result.rejected), [51, 52, 53])
    # The published table truncates its statistics to three decimal places.
    np.testing.assert_allclose(result.statistics[:3], [3.118, 2.942, 3.179], atol=.001)
    np.testing.assert_allclose(result.critical_values[:3], [3.158, 3.151, 3.143], atol=.001)
    native = generalized_esd(values, outliers_fraction=10 / len(values))
    np.testing.assert_array_equal(np.flatnonzero(native.rejected), [51])


def test_native_noncontiguous_rejection_does_not_restore_or_expand_candidates():
    # PI 1.9.5 build1706 native_v2 pixel(64,15), esd .30/.05.
    vector = np.array([*np.linspace(.19, .21, 14), .4, .45, .5, .55, .6, .8], np.float32)
    result = generalized_esd(vector)
    np.testing.assert_array_equal(np.flatnonzero(result.rejected), [14, 15, 19])
    pcl = generalized_esd(vector, rule="pcl_tail")
    assert pcl.rejected.sum() == 6
    stack = integrate_stack(vector[:, None], config=IntegrationConfig(range_low=None))
    assert np.float32(stack.image[0]) == np.float32(.2617647051811218)
    assert stack.reasons["statistical_high"].sum() == 3
    assert stack.coverage[0] == 17
    assert stack.candidate_rejected.sum() == 6


def test_native_single_precision_critical_boundary():
    # Independent native integration_v2 n=3 alpha=.001 pixel(99,114).
    vector = np.array([.3106803, .31097758, .8111914], np.float32)
    native = generalized_esd(vector, outliers_fraction=.1, alpha=.001)
    assert not native.rejected.any()
    assert native.critical_values[0] == float(np.float32(native.critical_values[0]))
    # Using a higher-precision boundary changes an actual rejection decision.
    raw_lambda = esd_critical_values(3, outliers_fraction=.1, alpha=.001)[0]
    assert native.statistics[0] > raw_lambda
    assert native.statistics[0] < native.critical_values[0]


def test_native_probability_stopping_rule_resolves_real_registered_boundary():
    # Native 193-frame replay pixel(x2818,y6) has170validsamples; candidate35
    # straddles the accurate quantile and the native probability-stop cache.
    native = imageintegration_esd_critical_values(170).astype(np.float32)
    accurate = esd_critical_values(170).astype(np.float32)
    observed_statistic = 3.4834525569124084
    assert native[35] == np.float32(3.4834518432617188)
    assert float(native[35]) < observed_statistic < float(accurate[35])
    # This is a stopping-contract difference, not Float32 cache conversion
    # alone: both boundaries above are already Float32.
    assert np.count_nonzero(native != accurate) > 1


def test_native_incomplete_beta_convergence_also_affects_threshold_cache():
    # Independent installed-PCL-header oracle, 84samples alpha=.2. Using an
    # exact incomplete beta with the native outer tolerance still misses this.
    values = imageintegration_esd_critical_values(84, alpha=.2).astype(np.float32)
    assert values[0] == np.float32(2.963209358723295)


@pytest.mark.parametrize("n", [0, 1, 2, 20])
def test_constant_and_short_vectors(n):
    result = generalized_esd(np.full(n, .2))
    assert not result.rejected.any()
    assert len(result.candidate_indices) == 0


@pytest.mark.parametrize("parameters", [
    {"alpha": 0}, {"alpha": 1}, {"alpha": np.nan}, {"outliers_fraction": True},
    {"outliers_fraction": 1}, {"outliers_fraction": 0},
])
def test_esd_rejects_invalid_probability(parameters):
    with pytest.raises(ValueError):
        generalized_esd([1, 2, 3], **parameters)


def test_esd_ties_are_deterministic_and_input_is_unchanged():
    vector = np.array([.8, .2, .2, -.4, .2, .2, .2, .2])
    original = vector.copy()
    first = generalized_esd(vector)
    second = generalized_esd(vector)
    np.testing.assert_array_equal(first.candidate_indices, second.candidate_indices)
    np.testing.assert_array_equal(vector, original)
    with pytest.raises(ValueError):
        generalized_esd([0, np.nan, 1])


def test_native_winsorized_sn_regression():
    # PI integration_v2 ii_n15_winsor pixel(0,2), sigma4/3 cutoff5.
    vector = np.array([
        .29846903681755066, .3080976903438568, .30339816212654114, .3723420202732086,
        .04522272199392319, .31674912571907043, .33601847290992737, .6360788345336914,
        .26490944623947144, .2921314835548401, .2764989137649536, .3002202808856964,
        .27759379148483276, .24283406138420105, .3411566913127899,
    ], np.float32)
    result = winsorized_sigma_clip(vector)
    np.testing.assert_array_equal(np.flatnonzero(result.low), [4])
    np.testing.assert_array_equal(np.flatnonzero(result.high), [7])
    integrated = integrate_stack(vector[:, None],
                                 config=IntegrationConfig(rejection="winsorized", range_low=None))
    assert np.float32(integrated.image[0]) == np.float32(.30233994126319885)
    assert integrated.coverage[0] == 13
    assert result.iterations >= 2


def test_sn_scale_translation_scale_invariance_and_small_samples():
    vector = np.array([0, 1, 1.5, 2, 3, 10])
    assert sn_scale(vector + 42) == pytest.approx(sn_scale(vector))
    assert sn_scale(vector * 3) == pytest.approx(3 * sn_scale(vector))
    assert sn_scale([]) == 0
    assert sn_scale([1]) == 0
    assert sn_scale([1, 1, 1, 1]) == 0


def test_distinct_output_and_rejection_normalizations():
    raw = np.array([.2] * 19 + [.8])[:, None]
    # Output scaling is intentionally unrelated to the rejection distribution.
    result = integrate_stack(
        raw,
        output_normalization=AffineNormalization("multiplicative", 2, source="injected-output"),
        rejection_normalization=AffineNormalization("none"),
    )
    assert result.image[0] == pytest.approx(.4)
    assert result.coverage[0] == 19
    np.testing.assert_allclose(result.output_samples[:, 0], raw[:, 0] * 2)
    np.testing.assert_allclose(result.rejection_samples, raw)
    assert result.metadata["native_equivalence"] == "not_certified"


def test_perframe_and_perpixel_injected_coefficients():
    raw = np.array([[[.1, .2]], [[.2, .3]]])
    norm = AffineNormalization("local", [2, 3], [[[.1, .2]], [[.3, .4]]], "xnml-fixture")
    result = apply_normalization(raw, norm)
    np.testing.assert_allclose(result, [[[.3, .6]], [[.9, 1.3]]])


def test_native_zero_sentinel_in_local_normalization():
    norm = AffineNormalization("local", 2, .1, "xnml-fixture")
    np.testing.assert_allclose(apply_normalization([[0, .2]], norm), [[0, .5]])
    mathematical = AffineNormalization("local", 2, .1, "explicit-affine", preserve_zero=False)
    np.testing.assert_allclose(apply_normalization([[0, .2]], mathematical), [[.1, .5]])


def test_range_rejection_is_inclusive_before_normalization_after_pedestal():
    result = integrate_stack(
        np.array([.1, .2, .3, .4])[:, None],
        config=IntegrationConfig(rejection="none", range_low=0, range_high=.2,
                                 subtract_pedestals=True, sample_precision="float64"),
        pedestals=[.1] * 4,
        output_normalization=AffineNormalization("additive", offset=10, source="injected"),
    )
    # .3-.1 rounds just below .2 in binary64: avoid hiding that boundary.
    assert result.reasons["range_low"][0, 0]
    assert result.reasons["range_high"][3, 0]
    assert result.image[0] == pytest.approx(10.15)


def test_weights_are_used_for_average_and_do_not_change_rejection_statistics():
    vector = np.array([.2] * 19 + [.8])[:, None]
    result = integrate_stack(vector, weights=[1] * 19 + [1000], weights_source="PSF-probe")
    assert result.reasons["statistical_high"][-1, 0]
    assert result.image[0] == pytest.approx(.2)
    mean = integrate_stack([[.1], [.2], [.3]], weights=[1, 2, 3], weights_source="injected",
                           config=IntegrationConfig(rejection="none"))
    assert mean.image[0] == pytest.approx(1.4 / 6)


def test_min_relative_weight_and_zero_weight_frame_exclusion():
    result = integrate_stack([[.1], [.2], [.8]], weights=[1, 10, 0], weights_source="injected",
                             config=IntegrationConfig(rejection="none", min_relative_weight=.2))
    np.testing.assert_array_equal(result.effective_weights, [0, 10, 0])
    assert result.image[0] == pytest.approx(.2)
    assert result.reasons["excluded_weight"].sum() == 2


def test_native_weighting_omits_output_normalized_zeros_after_rejection():
    # Native ln_rejection_v1 KeywordWeight with LN offset=-.25.
    raw = np.array([[.25, .25], [.5, .25], [.75, .25]])
    result = integrate_stack(
        raw, weights=[1, 1, 1], weights_source="native-keyword-probe",
        output_normalization=AffineNormalization("local", offset=-.25, source="probe-xnml"),
        config=IntegrationConfig(rejection="none", range_low=None, empty_pixel="raise"),
    )
    np.testing.assert_array_equal(result.image, [.375, 0])
    np.testing.assert_array_equal(result.coverage, [2, 0])
    np.testing.assert_array_equal(result.weight_sum, [2, 0])
    assert result.reasons["zero_weighted_sample"].sum() == 4
    assert result.metadata["weighted_zero_only_pixel_count"] == 1
    assert not result.fallback_used.any()


def test_normalized_weighting_zero_is_still_in_rejection_population():
    raw = np.array([.25] + [.5] * 19)[:, None]
    result = integrate_stack(
        raw, weights=np.ones(20), weights_source="native-keyword-probe",
        output_normalization=AffineNormalization("local", offset=-.25, source="probe-xnml"),
    )
    assert result.reasons["statistical_low"][0, 0]
    assert result.reasons["zero_weighted_sample"][0, 0]


def test_local_rejection_negative_shift_uses_complete_row_and_preserves_output():
    # Row0 has a negative LN sample at its left edge; the positive right edge
    # receives the same pedestal. Row1 needs a different pedestal. A range-
    # invalid input with an extreme LN value must not control either minimum.
    raw = np.full((3, 2, 2), .5)
    raw[0, 0, 0] = 0
    offsets = np.array([[[-100, 0], [-1, 0]], [[-2, 0], [-1, 0]], [[0, 0], [0, 0]]])
    result = integrate_stack(
        raw,
        rejection_normalization=AffineNormalization("local", offset=offsets, source="native-row-probe"),
    )
    np.testing.assert_array_equal(result.rejection_samples[:, 0, 1], [2, 2, 2])
    np.testing.assert_array_equal(result.rejection_samples[:, 1, 1], [1, 1, 1])
    np.testing.assert_array_equal(result.output_samples, raw)
    assert result.metadata["local_rejection_shifted_rows"] == 2


def test_finite_weights_cannot_silently_overflow_the_denominator():
    with pytest.raises(ValueError, match="weight sum exceeds"):
        integrate_stack([[.2], [.3]], weights=[1e308, 1e308], weights_source="injected",
                        config=IntegrationConfig(rejection="none"))


def test_range_geometry_nonfinite_and_weight_reasons_remain_separate():
    raw = np.array([[np.nan, .1], [.2, .2], [.3, .3]])
    mask = np.ones(raw.shape, dtype=bool)
    mask[1, 0] = False
    result = integrate_stack(raw, valid_mask=mask, config=IntegrationConfig(rejection="none"))
    assert result.reasons["nonfinite_input"][0, 0]
    assert result.reasons["invalid_geometry"][1, 0]
    np.testing.assert_allclose(result.image, [.3, .2])
    assert result.coverage.tolist() == [1, 3]


def test_injected_rejection_for_stage_isolation():
    raw = np.array([[.1], [.2], [.9]])
    result = integrate_stack(raw, config=IntegrationConfig(rejection="injected"),
                             injected_rejection=np.array([[False], [False], [True]]))
    assert result.image[0] == pytest.approx(.15)
    assert result.reasons["injected_rejection"][-1, 0]


def test_empty_pixels_have_explicit_policy_and_native_median_fallback():
    raw = np.array([[.1], [.3], [.9]])
    mask = np.ones(raw.shape, bool)
    nan = integrate_stack(raw, config=IntegrationConfig(rejection="injected"),
                          injected_rejection=mask)
    assert np.isnan(nan.image[0])
    median = integrate_stack(raw, config=IntegrationConfig(rejection="injected", empty_pixel="median"),
                             injected_rejection=mask)
    assert median.image[0] == pytest.approx(.3)
    assert median.coverage[0] == 0
    assert median.weight_sum[0] == 0
    assert median.fallback_used[0]
    with pytest.raises(ValueError, match="no accepted"):
        integrate_stack(raw, config=IntegrationConfig(rejection="injected", empty_pixel="raise"),
                        injected_rejection=mask)


def test_native_output_range_uses_division_for_positive_overflow_and_affine_for_negative():
    positive = integrate_stack([[1.0, 2.0], [1.0, 2.0]],
                               config=IntegrationConfig(rejection="none", output_range="imageintegration"))
    np.testing.assert_allclose(positive.image, [.5, 1])
    negative = integrate_stack([[-1.0, 2.0], [-1.0, 2.0]],
                               config=IntegrationConfig(rejection="none", range_low=None,
                                                        output_range="imageintegration"))
    np.testing.assert_allclose(negative.image, [0, 1])


def test_native_output_range_quantizes_result_before_deciding_to_rescale():
    # The first mean is exactly halfway between 1 and the next Float32 value.
    # Native default output storage rounds it to 1 before global range tests.
    result = integrate_stack(
        [[1.0, .5], [1.0000001192092896, .5]],
        config=IntegrationConfig(rejection="none", output_range="imageintegration"),
    )
    np.testing.assert_array_equal(result.image, [1, .5])
    assert result.metadata["output_range_transform"] is None


def test_native_output_range_clamps_constant_negative_image():
    result = integrate_stack(
        [[-2, -2], [-2, -2]],
        config=IntegrationConfig(rejection="none", range_low=None,
                                 output_range="imageintegration"),
    )
    np.testing.assert_array_equal(result.image, [0, 0])


@pytest.mark.parametrize("kwargs,match", [
    ({"config": IntegrationConfig(esd_low_relaxation=1.5)}, "esdLowRelaxation"),
    ({"config": IntegrationConfig(rejection="linearfit")}, "rejection"),
    ({"config": IntegrationConfig(subtract_pedestals=True)}, "requires explicit"),
    ({"pedestals": [0, 0]}, "subtract_pedestals is false"),
    ({"weights": [1, -1], "weights_source": "injected"}, "nonnegative"),
    ({"weights": [1, 1]}, "weights_source"),
    ({"valid_mask": [[1], [1]]}, "boolean"),
    ({"config": IntegrationConfig(rejection="injected")}, "requires a rejection"),
])
def test_unsupported_or_ambiguous_semantics_fail(kwargs, match):
    with pytest.raises(ValueError, match=match):
        integrate_stack([[.1], [.2]], **kwargs)


def test_ln_cannot_subtract_pedestal_again():
    with pytest.raises(IntegrationSemanticsError, match="preserve"):
        integrate_stack([[.1], [.2]], config=IntegrationConfig(subtract_pedestals=True),
                        pedestals=[.01, .01],
                        output_normalization=AffineNormalization("local", source="xnml"))


def test_parameter_names_do_not_silently_override_coefficients():
    with pytest.raises(ValueError, match="scale=1"):
        apply_normalization([[.2]], AffineNormalization("none", scale=2))
    with pytest.raises(ValueError, match="source provenance"):
        apply_normalization([[.2]], AffineNormalization("local"))
    with pytest.raises(ValueError, match="finite"):
        apply_normalization([[.2]], AffineNormalization("local", offset=np.nan, source="xnml"))
