"""Independent stage products, literal numerical checks and real CUDA execution."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_final_integration as final, wbpp_gpu
from glass.engine.wbpp_integration import generalized_esd
from glass.engine.wbpp_local_normalization import WBPPNormalizationData


@pytest.fixture
def gpu():
    if not wbpp_gpu.available_cuda():
        pytest.skip("optional WBPP CUDA module/device unavailable")
    if not getattr(wbpp_gpu._backend(), "cuda_final_integration", False):
        pytest.skip("WBPP CUDA module requires independent final integration rebuild")


def _model(shape, offset, scale=1.0):
    return WBPPNormalizationData(
        reference_width=shape[1], reference_height=shape[0], scale=16, data_version=2,
        valid=True, scaling=np.full((1, 2, 3), scale, dtype=np.float32),
        zero_offset=np.full((1, 2, 3), offset, dtype=np.float32), bias=np.zeros(1),
        reference_image="independent-reference", target_image="independent-target")


def _positive_range_reference(image, maximum):
    """II DLL's scalar division: refined x86 reciprocal, then scalar tail."""
    maximum = np.float32(maximum)
    bits = int(maximum.view(np.uint32))
    exponent = bits >> 23
    if exponent >= 253:
        vector_reciprocal = np.float32(0)
    else:
        divisor = 4097 + 2 * ((bits & 0x7fffff) >> 12)
        q = (33554432 + divisor // 2) // divisor
        seed = np.uint32(((253 - exponent) << 23) | ((q - 4096) << 11)).view(np.float32)
        square, twice = np.float32(seed * seed), np.float32(seed + seed)
        # These Float32 products/same-scale sums fit exactly in Float64.
        vector_reciprocal = np.float32(-float(square) * float(maximum) + float(twice))
    result = image.copy()
    flat = result.reshape(-1)
    stop = len(flat) // 16 * 16
    flat[:stop] *= vector_reciprocal
    flat[stop:] *= np.float32(1) / maximum
    return result


def _reference(samples, models, weights):
    raw = np.clip(samples, 0, 1)
    normalized = np.stack([plane if model is None else model.apply(
        plane, dtype=np.float32, arithmetic="imageintegration")
        for plane, model in zip(raw, models, strict=True)])
    normalized[raw == 0] = 0
    eligible = raw > 0
    row_minimum = np.minimum(0, np.min(np.where(eligible, normalized, np.inf), axis=(0, 2)))
    rejection_samples = (normalized - row_minimum[None, :, None]).astype(np.float32)
    result = {name: np.zeros(raw.shape[1:], dtype=np.uint32 if name == "coverage" else np.float32)
              for name in ("pixels", "coverage", "rejection_low", "rejection_high")}
    weights = np.asarray(weights, dtype=np.float64) * (1. / max(weights))
    for y in range(raw.shape[1]):
        for x in range(raw.shape[2]):
            ids = np.flatnonzero(eligible[:, y, x])
            rejection = generalized_esd(rejection_samples[ids, y, x])
            accepted = ids[~rejection.rejected]
            accepted = accepted[normalized[accepted, y, x] != 0]
            result["coverage"][y, x] = len(accepted)
            result["rejection_low"][y, x] = (len(raw) - len(ids) + rejection.low.sum()) / len(raw)
            result["rejection_high"][y, x] = rejection.high.sum() / len(raw)
            if len(accepted):
                # Keep the specified input-order Float64 accumulation.
                total, norm = 0.0, 0.0
                for i in accepted:
                    total += float(normalized[i, y, x]) * weights[i]
                    norm += weights[i]
                result["pixels"][y, x] = total / norm
    minimum, maximum = float(result["pixels"].min()), float(result["pixels"].max())
    if minimum < 0:
        if maximum == minimum:
            result["pixels"].fill(np.clip(minimum, 0, 1))
        else:
            delta = (result["pixels"] - np.float32(minimum)).astype(np.float32)
            result["pixels"] = (delta.astype(np.float64) * (1.0 / (maximum - minimum))).astype(np.float32)
    elif maximum > 1:
        result["pixels"] = _positive_range_reference(result["pixels"], maximum)
    return result


def test_positive_overflow_cpu_counterexample_from_native_build24():
    # Saved native LN reference output plus the independently audited scalar
    # division instruction sequence (II DLL RVA 0x3fc09..0x3fcd5).
    samples = np.array([0x3b8d008d, 0x3b870087, 0x3b8c008c, 0x3b7500f5], np.uint32).view(np.float32)
    maximum = np.uint32(0x3f8fd373).view(np.float32)
    expected = np.array([0x3b7af94a, 0x3b704b47, 0x3b79319f, 0x3b5a0b6b], np.uint32)
    actual = _positive_range_reference(samples, maximum)
    np.testing.assert_array_equal(actual.view(np.uint32), expected)
    np.testing.assert_array_equal((samples / maximum).view(np.uint32), expected + 1)


def test_positive_overflow_cpu_vector_tail_counterexample():
    maximum = np.uint32(0x3f800001).view(np.float32)
    actual = _positive_range_reference(np.full(33, .7, np.float32), maximum)
    # The native FMA-refined RCPPS result is 0x3f7ffffd, whereas ordinary
    # RN32(1/maximum) is 0x3f7ffffe. They cannot share one reciprocal.
    np.testing.assert_array_equal(actual[:32].view(np.uint32), 0x3f333331)
    assert actual[-1].view(np.uint32) == 0x3f333332


@pytest.mark.parametrize("size", [1, 15, 16, 17, 31, 32, 33, 47, 51])
def test_gpu_positive_overflow_rescale_native_vector_tail(size, gpu):
    maximum = np.uint32(0x3f800001).view(np.float32)
    samples = np.full((1, size), .7, np.float32)
    samples[0, -1] = maximum
    expected = _positive_range_reference(samples, maximum)
    actual = wbpp_gpu._backend().final_integration_rescale(samples, 0., float(maximum))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("size", [15, 16, 17, 35])
def test_gpu_negative_minimum_keeps_separate_rescale_primitive(size, gpu):
    samples = np.linspace(-.12345678, 1.234567, size, dtype=np.float32)[None, :]
    minimum, maximum = float(samples.min()), float(samples.max())
    delta = samples - np.float32(minimum)
    expected = np.float32(delta.astype(np.float64) * (1. / (maximum - minimum)))
    actual = wbpp_gpu._backend().final_integration_rescale(samples, minimum, maximum)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("rows", [1, 2, 3, 5])
def test_gpu_positive_rescale_tail_is_global_not_per_tile(rows, gpu):
    plane = np.linspace(.21, .99, 85, dtype=np.float32).reshape(17, 5)
    samples = np.stack([plane] * 3)
    models = [_model(plane.shape, .2)] * 3
    options = {"rejection": "none"}
    whole = final.integrate_gpu(samples, models, [1.] * 3, wbpp_parameters=options, tile_rows=64)
    tiled = final.integrate_gpu(samples, models, [1.] * 3, wbpp_parameters=options, tile_rows=rows)
    assert whole.audit["output_range"]["transform"] == "divide_maximum"
    np.testing.assert_array_equal(tiled.pixels, whole.pixels)


@pytest.mark.parametrize("offset", [None, 0.02, -0.3, 1.2])
def test_gpu_independent_models_weights_range_and_rejection(offset, gpu):
    rng = np.random.default_rng(10091)
    samples = rng.normal(0.2, 0.01, (8, 7, 13)).astype(np.float32)
    samples[:, 0, 0] = 0
    samples[0, 1, 1] = -0.5
    samples[1, 2, 2] = 1.5
    samples[-1, 3, 3] = 0.9
    models = [None if offset is None else _model(samples.shape[1:], offset)] * len(samples)
    weights = [1, 3, 2, 5, 6, 4, 8, 7]
    before = samples.copy()
    result = final.integrate_gpu(samples, models, weights, tile_rows=2)
    expected = _reference(samples, models, weights)
    for name, value in expected.items():
        np.testing.assert_array_equal(getattr(result, name), value)
    np.testing.assert_array_equal(samples, before)
    assert result.audit["counts"]["clipped_low_samples"] == 1
    assert result.audit["counts"]["clipped_high_samples"] == 1
    assert result.audit["counts"]["fallback_pixels"] == 1
    assert result.audit["native_metadata_read"] is False
    assert result.audit["actual_backend"] == "cuda"


def test_streamed_npy_and_whole_image_agree_with_varying_ln_surface(tmp_path, gpu):
    rng = np.random.default_rng(91)
    samples = rng.uniform(0.01, 0.03, (5, 11, 17)).astype(np.float32)
    model = _model(samples.shape[1:], 0)
    model.zero_offset[0] = [[-.03, 0.01, .02], [.04, .03, -.07]]
    models, weights = [model] * 5, [2, 4, 5, 7, 11]
    paths = []
    for i, plane in enumerate(samples):
        path = tmp_path / f"plane{i}.npy"
        np.save(path, plane)
        paths.append(path)
    expected = final.integrate_gpu(samples, models, weights, tile_rows=100)
    actual = final.integrate_gpu(paths, models, weights, tile_rows=1, output_dir=tmp_path / "output")
    for name in ("pixels", "coverage", "rejection_low", "rejection_high"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
        np.testing.assert_array_equal(np.load(actual.outputs[name]), getattr(actual, name))
    assert actual.coverage.dtype == np.uint32
    report = json.loads((tmp_path / "output/result.json").read_text())
    assert report["status"] == "succeeded"
    assert report["output_range"]["transform"] == "rescale"
    assert actual.audit["counts"] == expected.audit["counts"]
    with pytest.raises(FileExistsError):
        final.integrate_gpu(paths, models, weights, output_dir=tmp_path / "output")


def test_zero_normalized_samples_remain_in_rejection_population(gpu):
    samples = np.array([.25, .25, .5], dtype=np.float32)[:, None, None]
    result = final.integrate_gpu(samples, [_model((1, 1), -.25)] * 3, [1, 1, 1])
    # [0,0,.25] is the rejection population: the high sample is rejected,
    # then the two surviving zeros contribute no integration weight.
    np.testing.assert_array_equal(result.pixels, [[0]])
    np.testing.assert_array_equal(result.coverage, [[0]])
    np.testing.assert_array_equal(result.rejection_low, [[0]])
    np.testing.assert_array_equal(result.rejection_high, [[np.float32(1 / 3)]])
    assert result.audit["counts"]["normalized_zero_weight_samples"] == 2


def test_positive_tiny_weight_keeps_single_eligible_sample(gpu):
    samples = np.array([.125, 0, 0], dtype=np.float32)[:, None, None]
    result = final.integrate_gpu(samples, [None] * 3, [1e-30, 1, 1])
    np.testing.assert_array_equal(result.pixels, [[.125]])
    np.testing.assert_array_equal(result.coverage, [[1]])
    assert result.rejection_low[0, 0] == np.float32(2 / 3)


def test_weight_selection_filters_entire_frames(gpu):
    samples = np.full((5, 3, 4), .125, dtype=np.float32)
    result = final.integrate_gpu(samples, [None] * 5, [1, 2, 3, 4, 5],
                                 wbpp_parameters={"minWeight": .6})
    assert result.audit["active_frames"] == 3
    assert [i["selected"] for i in result.audit["inputs"]] == [False, False, True, True, True]
    np.testing.assert_array_equal(result.coverage, 3)


def test_explicit_no_rejection_includes_outliers(gpu):
    samples = np.full((20, 3, 4), .125, dtype=np.float32)
    samples[-1, 1, 2] = .95
    result = final.integrate_gpu(samples, [None] * 20, [1] * 20,
                                 wbpp_parameters={"rejection": "none"})
    np.testing.assert_array_equal(result.coverage, 20)
    np.testing.assert_array_equal(result.rejection_high, 0)
    assert result.pixels[1, 2] == np.float32((19 * .125 + float(samples[-1, 1, 2])) / 20)


def test_reference_additive_output_and_ln_rejection_are_independent(gpu):
    plane = np.linspace(.1, .4, 300, dtype=np.float32).reshape(15, 20)
    plane[:, 0] = 0
    samples = np.stack([plane] * 3)
    models = [_model(plane.shape, .2), _model(plane.shape, .3), _model(plane.shape, .4)]
    actual = final.integrate_gpu(samples, models, [1, 2, 3], reference_mode=True,
                                 wbpp_parameters={"rejection": "none"}, tile_rows=2)
    np.testing.assert_array_equal(actual.pixels, plane)
    assert actual.audit["output_normalization"] == "AdditiveWithScaling"
    assert actual.audit["rejection_normalization"] == "LocalRejectionNormalization"
    assert actual.audit["subtract_pedestals"] is False
    assert len(actual.audit["reference_statistics"]) == 3
    local = final.integrate_gpu(samples, models, [1, 2, 3], wbpp_parameters={"rejection": "none"})
    assert not np.array_equal(local.pixels, actual.pixels)


def test_reference_statistics_use_clipped_domain_and_two_sided_bwmv(gpu):
    rng = np.random.default_rng(5101)
    image = (.2 + rng.normal(0, .02, (19, 31)) + rng.exponential(.007, (19, 31))).astype(np.float32)
    image[0, :4] = [0, 1, 1 / 65535, 1 - 1 / 65535]
    values = image[(image > np.float32(1 / 65535)) & (image < np.float32(1 - 1 / 65535))].astype(np.float64)
    center = np.median(values)
    sides = [center - values[values <= center], values[values > center] - center]
    mads = [np.median(side) for side in sides]
    expected_sigmas = []
    for side, mad in zip(sides, mads, strict=True):
        z = side / (9 * mad)
        retain = z < 1
        q = 1 - z[retain] ** 2
        numerator = np.sum((side[retain] * q**2) ** 2)
        denominator = np.sum(q * (1 - 5 * z[retain] ** 2)) ** 2
        expected_sigmas.append(np.sqrt(len(side) * numerator / denominator))
    statistics = wbpp_gpu._backend().final_integration_reference_statistics(image)
    np.testing.assert_allclose(statistics[:5], [center, *mads, *expected_sigmas], rtol=2e-14, atol=1e-17)
    assert statistics[5] == len(values)


def test_reference_constant_scale_is_explicit_error(gpu):
    image = np.full((3, 10, 10), .2, dtype=np.float32)
    with pytest.raises(ValueError, match="BWMV scale"):
        final.integrate_gpu(image, [None] * 3, [1] * 3, reference_mode=True)


def test_percentile_all_rejected_uses_all_sample_median(gpu):
    samples = np.array([.1, .5, 0], dtype=np.float32)[:, None, None]
    result = final.integrate_gpu(samples, [None] * 3, [1] * 3,
                                 wbpp_parameters={"rejection": "percentile"})
    np.testing.assert_array_equal(result.pixels, [[np.float32(.1)]])
    np.testing.assert_array_equal(result.coverage, [[0]])
    np.testing.assert_array_equal(result.rejection_low, [[np.float32(2 / 3)]])
    np.testing.assert_array_equal(result.rejection_high, [[np.float32(1 / 3)]])


@pytest.mark.parametrize("count,expected", [(3, "percentile"), (6, "percentile"),
                                           (7, "winsorized"), (14, "winsorized"), (15, "gesd")])
def test_auto_rejection_uses_supplied_group_count(count, expected, gpu):
    samples = np.full((count, 2, 3), .2, dtype=np.float32)
    result = final.integrate_gpu(samples, [None] * count, [1] * count,
                                 wbpp_parameters={"rejection": "auto"})
    assert result.audit["parameters"]["rejection"] == expected
    np.testing.assert_array_equal(result.pixels, samples[0])


def test_auto_rejection_is_selected_before_minimum_weight_filter(gpu):
    samples = np.full((15, 2, 3), .2, dtype=np.float32)
    result = final.integrate_gpu(samples, [None] * 15, [.1] * 12 + [1] * 3,
                                 wbpp_parameters={"rejection": "auto", "minWeight": .5})
    assert result.audit["parameters"]["rejection"] == "gesd"
    assert result.audit["active_frames"] == 3


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_device_rejects_nonfinite_source_samples(bad, gpu):
    samples = np.full((3, 4, 5), .2, dtype=np.float32)
    samples[1, 2, 3] = bad
    with pytest.raises(ValueError, match="nonfinite integration input"):
        final.integrate_gpu(samples, [None] * 3, [1] * 3)


@pytest.mark.parametrize("reference_mode", [False, True])
def test_no_numpy_pixel_statistics_or_native_metadata_reads(monkeypatch, gpu, reference_mode):
    plane = np.linspace(.1, .2, 20, dtype=np.float32).reshape(4, 5)
    samples = np.stack([plane] * 3)
    final._thresholds(3, .3, .05, "gesd")

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU pixel statistics or native preparation must not execute")

    from glass.engine import wbpp_replay, wbpp_measurements
    monkeypatch.setattr(wbpp_replay, "execute", forbidden)
    monkeypatch.setattr(wbpp_measurements, "integration_weights_from_xisf", forbidden)
    with monkeypatch.context() as context:
        for name in ("sort", "partition", "mean", "median", "sum", "count_nonzero", "isfinite", "min", "max", "clip"):
            context.setattr(np, name, forbidden)
        result = final.integrate_gpu(samples, [None] * 3, [1] * 3, reference_mode=reference_mode)
    np.testing.assert_array_equal(result.pixels, samples[0])
    assert result.audit["cpu_fallback"] is False


def test_contract_rejects_unimplemented_or_ambiguous_requests_before_cuda(monkeypatch):
    samples = np.ones((3, 4, 5), dtype=np.float32)

    def unexpected():
        pytest.fail("invalid request must fail before loading CUDA")

    monkeypatch.setattr(wbpp_gpu, "_backend", unexpected)
    for kwargs in ({"wbpp_parameters": {"rejection": "ccd"}}, {"tile_rows": True},
                   {"source_ids": ["same"] * 3}, {"wbpp_parameters": {"minWeight": 1.1}}):
        with pytest.raises(final.FinalIntegrationError):
                final.integrate_gpu(samples, [None] * 3, [1] * 3, **kwargs)
    with pytest.raises(final.FinalIntegrationError, match="Float32"):
        final.integrate_gpu(samples.astype(np.float64), [None] * 3, [1] * 3)
    with pytest.raises(final.FinalIntegrationError, match="three"):
        final.integrate_gpu(samples, [None] * 3, [0, 1, 1])
    with pytest.raises(final.FinalIntegrationError, match="geometry"):
        final.integrate_gpu(samples, [_model((4, 6), 0)] * 3, [1] * 3)


@pytest.mark.parametrize("weights,parameters", [([0, 0, 0], None), ([0, 1, 1], None)])
def test_insufficient_weight_is_data_failure_before_loading_cuda(monkeypatch, weights, parameters):
    def unexpected():
        pytest.fail("insufficient input data must fail before loading CUDA")

    monkeypatch.setattr(wbpp_gpu, "_backend", unexpected)
    with pytest.raises(final.IntegrationDataError) as error:
        final.integrate_gpu(np.ones((3, 4, 5), np.float32), [None] * 3, weights,
                             wbpp_parameters=parameters)
    assert error.value.code == "integration_data_failed"
    assert isinstance(error.value, final.FinalIntegrationError)


@pytest.mark.parametrize("statistics", [None, [], [.2, .01, .01, 0, .02, 100],
                                        [.2, .01, .01, .02, float("nan"), 100],
                                        [.2, .01, .01, .02, .02, 1]])
def test_empty_or_invalid_actual_reference_statistics_are_data_failure(monkeypatch, statistics):
    native = SimpleNamespace(cuda_final_integration=True,
                             final_integration_weights=lambda weights, minimum, pedestals, dn16: {
                                 "normalized_weights": np.ones(3), "selected": np.ones(3, np.uint8),
                                 "normalized_pedestals": np.zeros(3)},
                             final_integration_reference_statistics=lambda image: statistics)
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: native)
    with pytest.raises(final.IntegrationDataError, match="reference statistics"):
        final.integrate_gpu(np.ones((3, 4, 5), np.float32), [None] * 3, [1] * 3,
                             reference_mode=True)


@pytest.mark.parametrize("message", sorted(final._NATIVE_DATA_FAILURES))
def test_explicit_native_data_failures_are_translated(message):
    def fail():
        raise ValueError(message)

    with pytest.raises(final.IntegrationDataError, match=message) as error:
        final._native_data_call(fail)
    assert isinstance(error.value.__cause__, ValueError)


@pytest.mark.parametrize("exception", [RuntimeError("CUDA out of memory"),
                                       ValueError("invalid ESD iteration table"),
                                       RuntimeError("an unexpected device failure")])
def test_runtime_and_schema_failures_remain_fatal(exception):
    def fail():
        raise exception

    with pytest.raises(type(exception)) as caught:
        final._native_data_call(fail)
    assert caught.value is exception
    assert not isinstance(caught.value, final.IntegrationDataError)


def test_bad_configuration_is_not_classified_as_integration_data():
    samples = np.ones((3, 4, 5), dtype=np.float32)
    for kwargs in ({"wbpp_parameters": {"rejection": "unsupported"}}, {"tile_rows": 0},
                   {"wbpp_parameters": {"minWeight": .5}, "reference_mode": True}):
        with pytest.raises(final.FinalIntegrationError) as error:
            final.integrate_gpu(samples, [None] * 3, [0] * 3, **kwargs)
        assert not isinstance(error.value, final.IntegrationDataError)
    with pytest.raises(final.FinalIntegrationError) as error:
        final.integrate_gpu(samples.astype(np.float64), [None] * 3, [0] * 3)
    assert not isinstance(error.value, final.IntegrationDataError)


def test_too_few_input_frames_is_data_failure_but_mismatched_table_is_not():
    samples = np.ones((2, 4, 5), np.float32)
    with pytest.raises(final.IntegrationDataError, match="three"):
        final.integrate_gpu(samples, [None] * 2, [1] * 2)
    with pytest.raises(final.FinalIntegrationError) as error:
        final.integrate_gpu(samples, [None] * 3, [1] * 2)
    assert not isinstance(error.value, final.IntegrationDataError)
