"""FI-specific arithmetic, scheduling, and recorded native comparisons."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from glass.engine.wbpp_fast_integration import (
    FastIntegrationError, fit_local_alignment_gpu, integrate_fast_gpu, integrate_registered_batches_gpu,
    reference_catalog_gpu, track_local_stars_gpu,
    drizzle_metadata_gpu, source_statistics_gpu, validate_fast_integration_parameters, wbpp_batch_plan,
)
from glass.engine.wbpp_gpu import _load_native


def _cuda():
    try:
        native = _load_native()
        if not native.cuda_available() or not getattr(native, "cuda_fast_integration", False):
            pytest.skip("independent FI CUDA extension is unavailable")
        return native
    except (ImportError, OSError, RuntimeError):
        pytest.skip("CUDA is unavailable")


@pytest.mark.parametrize("settings", [
    {"enabled": 1}, {"saveRegisteredImages": "false"}, {"weightingScheme": True},
    {"weightingScheme": 3}, {"weightingScheme": 1.0}, {"rejection": "gesd"},
])
def test_wbpp_group_controls_reject_wrong_types_and_unrelated_ii_controls(settings):
    with pytest.raises(FastIntegrationError):
        validate_fast_integration_parameters(settings)


def test_wbpp_memory_plan_boundaries():
    # Exactly representable quantities avoid testing a decimal boundary artifact.
    assert wbpp_batch_plan(4000, 10000)["integrationBatchSize"] == 10
    assert wbpp_batch_plan(4000, 300000)["integrationBatchSize"] == 20
    assert wbpp_batch_plan(4000, 600000)["integrationBatchSize"] == 29
    assert wbpp_batch_plan(4000, 10000000)["integrationBatchSize"] == 100
    assert wbpp_batch_plan(4000, 10000000)["integrationPrefetchSize"] == 100


def test_double_median_does_not_round_even_float_pair_to_float():
    _cuda()
    a = np.float32(.1)
    b = np.nextafter(a, np.float32(1))
    values = np.asarray([[a, b]], np.float32)
    statistics = source_statistics_gpu(values)
    assert statistics[0] == (float(a) + float(b)) * .5
    assert statistics[0] != float(np.float32((float(a)+float(b))*.5))
    assert statistics[1] == (float(b)-float(a))*.5
    np.testing.assert_array_equal(source_statistics_gpu(np.ones((3, 5), np.float32)), [1., 1.])


def test_recorded_native_double_winsor_sample():
    native = _cuda()
    values = np.array([
        0., .09969575396534436, .10561464345429988, .10036155021371915,
        .09976552833552117, .09876018140851359, .10332886164953273,
        .09839971278218732, .09642825513451281, 1.,
    ])[:, None]
    result = native.fast_integration_reject_samples(values)
    np.testing.assert_array_equal(result["indices"][:, 0], [0, 8, 7, 5, 1, 4, 3, 6, 2, 9])
    np.testing.assert_array_equal(result["masks"][:, 0], [2, 0, 0, 0, 0, 0, 0, 0, 0, 1])


def test_small_batch_bypasses_winsor_and_preserves_input_order():
    native = _cuda()
    samples = np.asarray([[1.], [.1], [.2], [0.]])
    result = native.fast_integration_reject_samples(samples)
    np.testing.assert_array_equal(result["indices"][:, 0], np.arange(4))
    np.testing.assert_array_equal(result["masks"], 0)


def test_invalid_pixels_have_bit_eight_without_low_map_increment():
    _cuda()
    planes = [np.asarray([[0., .1], [.2, .3]], np.float32)] * 3
    result = integrate_registered_batches_gpu(
        planes, reference_image=planes[0], return_rejection_masks=True)
    assert result.pixels.dtype == np.float64
    np.testing.assert_array_equal(result.rejection_masks[:, 0, 0], 8)
    assert result.coverage[0, 0] == 0
    assert result.rejection_low[0, 0] == 0
    assert result.rejection_high[0, 0] == 0
    assert result.audit["complete_fast_integration"] is False


def test_row_tiles_preserve_scientific_batch_boundaries():
    _cuda()
    rng = np.random.default_rng(912)
    planes = [rng.uniform(.1, .2, (17, 19)).astype(np.float32) for _ in range(15)]
    first = integrate_registered_batches_gpu(planes, reference_image=planes[0], batch_size=10, tile_rows=1)
    second = integrate_registered_batches_gpu(planes, reference_image=planes[0], batch_size=10, tile_rows=17)
    for name in ("pixels", "coverage", "rejection_low", "rejection_high"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    assert first.audit["batch_boundaries"] == [[0, 10], [10, 15]]


def test_accumulator_rejects_incomplete_or_repeated_rows_and_wrong_frame_count():
    native = _cuda()
    accumulator = native.FastIntegrationAccumulator(2, 3)
    tile = np.full((2, 1, 3), .2, np.float32)
    stats = np.array([[.1, .1], [.1, .1]])
    accumulator.add_tile(tile, stats, np.array([.1, .1]), np.ones(2), 0)
    with pytest.raises(ValueError, match="row order"):
        accumulator.add_tile(tile, stats, np.array([.1, .1]), np.ones(2), 0)
    with pytest.raises(ValueError):
        accumulator.finish(2)
    accumulator.add_tile(tile, stats, np.array([.1, .1]), np.ones(2), 1)
    with pytest.raises(ValueError):
        accumulator.finish(3)
    np.testing.assert_array_equal(accumulator.finish(2)["pixels"], np.float64(np.float32(.2)))


def test_accumulator_execution_failure_invalidates_partial_state():
    native = _cuda()
    accumulator = native.FastIntegrationAccumulator(1, 2)
    tile = np.asarray([[[.1, np.nan]]], np.float32)
    with pytest.raises(RuntimeError, match="nonfinite"):
        accumulator.add_tile(tile, np.array([[.1, .1]]), np.array([.1, .1]), np.ones(1), 0)
    with pytest.raises(ValueError):
        accumulator.finish(1)
    with pytest.raises(ValueError, match="failed"):
        accumulator.add_tile(np.nan_to_num(tile), np.array([[.1, .1]]), np.array([.1, .1]), np.ones(1), 0)


def test_unverified_standalone_sigma_does_not_silently_use_ii_algorithm():
    native = _cuda()
    with pytest.raises(ValueError):
        native.fast_integration_reject_samples(np.ones((10, 2)), 1)


def _oracle():
    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    if not root:
        pytest.skip("set GLASS_WBPP_PARITY_ROOT for native FI oracle")
    return Path(root) / "expansion_v2/fast"


def test_recorded_native_reference_star_order():
    native = _cuda()
    if not hasattr(native, "fast_integration_reference_stars"):
        pytest.skip("FI CUDA reference selection is not built")
    cases = json.loads((_oracle() / "reference_selection_oracle.json").read_text())["cases"]
    for case in cases:
        actual = native.fast_integration_reference_stars(
            np.asarray(case["stars"]), case["width"], case["height"],
            case["maximum"], case["separation"], case["ratio"])
        np.testing.assert_array_equal(actual, case["indices"])


def test_recorded_native_twenty_frame_float64_integration_and_rejection_maps():
    _cuda()
    root = _oracle()
    registered = [np.load(root / "native_v3/weight_0" / f"frame_{i:02d}_r.npy") for i in range(20)]
    reference = np.load(root / "input_v3/frame_00.npy")
    result = integrate_registered_batches_gpu(
        registered, reference_image=reference, batch_size=10, tile_rows=32)
    for actual, name in ((result.pixels, "FastIntegrationMaster_20"),
                         (result.rejection_low, "rejectionLow"),
                         (result.rejection_high, "rejectionHigh")):
        np.testing.assert_array_equal(actual, np.load(root / "native_v3/weight_0" / f"{name}.npy"))


def test_recorded_native_local_tracking_and_independent_homography_chain():
    _cuda()
    root = _oracle()
    reference = reference_catalog_gpu(np.load(root / "input_v3/frame_00.npy"))["stars"]
    rows = json.loads((root / "native_v3/native_report.json").read_text())["cases"][0]["result_fields"]["outputData"]
    previous = None
    for index in range(3):
        tracked = track_local_stars_gpu(np.load(root / f"input_v3/frame_{index:02d}.npy"),
                                        reference, previous_matrix=previous)
        expected = np.column_stack([rows[index][17], rows[index][18], rows[index][19]])
        np.testing.assert_array_equal(tracked["target_stars"][:, [0, 1, 11]], expected)
        fitted = fit_local_alignment_gpu(tracked)
        np.testing.assert_array_equal(fitted["matrix"].ravel(), rows[index][6:15])
        np.testing.assert_array_equal([fitted["median_error"], fitted["peak_error"]], rows[index][4:6])
        previous = fitted["matrix"]


def test_recorded_native_weight_search_centers_and_rectangles():
    native = _cuda()
    cases = json.loads((_oracle() / "weight_search_oracle.json").read_text())["cases"]
    crops = np.stack([np.load(row["path"]) for row in cases])
    expected = np.asarray([[row["status"], *row["center"], *row["rect"]] for row in cases])
    np.testing.assert_array_equal(native.fast_integration_weight_search(crops), expected)


def test_recorded_native_b3_noise_and_psf_weight_model_selection():
    native = _cuda()
    root = _oracle()
    noise = json.loads((root / "noise_vector_oracle.json").read_text())
    crops = np.stack([np.load(root / "weight_crops" / f"frame_{r['frame']:02d}_star_{r['star']:02d}.npy")
                      for r in noise])
    np.testing.assert_array_equal(native.fast_integration_weight_noise(crops),
                                  [[r["noise"], r["retained"]] for r in noise])
    records = np.load(root / "weight_records_oracle.npz")
    chosen = native.fast_integration_weight_select(records["candidates"])
    np.testing.assert_array_equal(chosen, records["selected"])
    expected = json.loads((root / "frame_weight_oracle.json").read_text())["cases"]
    for frame in range(3):
        psfs = chosen[records["frames"] == frame]
        sigma = next(r["noise"] for r in noise if r["frame"] == frame and r["star"] == 1)
        assert native.fast_integration_weight_reduce(psfs, sigma, 0) == expected[frame]["0"]
        assert native.fast_integration_weight_reduce(psfs, 0., 1) == expected[frame]["1"]


def test_drizzle_reporting_uses_division_and_does_not_mutate_integration_weights():
    _cuda()
    # Native first-batch frame 3 differs by one ULP from reciprocal multiplication.
    weights = np.array([11340444.800993107, 12140862.203471705])
    original = weights.copy()
    statistics = np.array([[.2, .03], [.4, .06]])
    normalized = drizzle_metadata_gpu(statistics, np.array([.3, .02]), weights,
                                     normalize_weights=True)
    np.testing.assert_array_equal(normalized["weights"], [0.9340724415561098, 1.])
    np.testing.assert_array_equal(weights, original)
    raw = drizzle_metadata_gpu(statistics, np.array([.3, .02]), weights)
    np.testing.assert_array_equal(raw["weights"], weights)
    np.testing.assert_array_equal(raw["location"], statistics[:, 0])
    np.testing.assert_array_equal(raw["scale"], [.02/.03, .02/.06])
    assert raw["alignment_origin"] == (.5, .5)


def test_recorded_native_complete_global_recovery_pipeline():
    _cuda()
    root = _oracle()
    inputs = [np.load(root / "input_fallback" / f"frame_{i:02d}.npy") for i in range(4)]
    native_rows = json.loads((root / "native_fallback_v2/native_report.json").read_text())["cases"][0]["result_fields"]["outputData"]
    seen = []

    def save(source_id, pixels, solution, audit):
        index = int(source_id)
        np.testing.assert_array_equal(pixels, np.load(root / "native_fallback_v2/fallback" / f"frame_{index:02d}_r.npy"))
        np.testing.assert_array_equal(solution["matrix"].ravel(), native_rows[index][6:15])
        np.testing.assert_array_equal(solution["rejection_mask"], np.load(root / "native_fallback_v2/fallback" / f"frame_{index:02d}_r_mask.npy"))
        seen.append((index, audit["alignment"]))

    result = integrate_fast_gpu(inputs, reference_image=inputs[0], source_ids=[str(i) for i in range(4)],
                                registration_seeds={"1": [12345], "3": [12345]},
                                include_rejection_masks=True, registered_callback=save)
    assert seen == [(0, "local"), (1, "full_recovery"), (2, "local"), (3, "full_recovery")]
    for actual, name in ((result.pixels, "FastIntegrationMaster_4"),
                         (result.rejection_low, "rejectionLow"),
                         (result.rejection_high, "rejectionHigh")):
        np.testing.assert_array_equal(actual, np.load(root / "native_fallback_v2/fallback" / f"{name}.npy"))
    assert result.frames[2]["previous_source_id"] == "1"
    assert result.frames[2]["reference_framework"]["source_id"] == "1"
