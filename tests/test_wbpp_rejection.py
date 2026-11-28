"""Small-population Light rejection through the actual CUDA final stage."""
from pathlib import Path

import numpy as np
import pytest

from glass.engine import wbpp_final_integration as final, wbpp_gpu
from glass.engine.wbpp_local_normalization import WBPPNormalizationData


@pytest.fixture
def gpu():
    if not wbpp_gpu.available_cuda() or not getattr(wbpp_gpu._backend(), "cuda_light_rejection", False):
        pytest.skip("independent CUDA Percentile/Winsorized integration module unavailable")


def _run(samples, rejection="auto", **parameters):
    return final.integrate_gpu(samples, [None] * len(samples), [1] * len(samples),
                               wbpp_parameters={"rejection": rejection, **parameters})


@pytest.mark.parametrize("count,algorithm", [
    (3, "percentile"), (6, "percentile"), (7, "winsorized"),
    (14, "winsorized"), (15, "gesd"),
])
def test_light_auto_population_boundaries(gpu, count, algorithm):
    samples = np.full((count, 2, 3), .25, dtype=np.float32)
    actual = _run(samples)
    assert actual.audit["parameters"]["rejection"] == algorithm
    assert actual.audit["rejection_requested"] == "auto"
    np.testing.assert_array_equal(actual.pixels, .25)
    np.testing.assert_array_equal(actual.coverage, count)


def test_auto_selects_before_imageintegration_weight_filtering(gpu):
    samples = np.full((15, 2, 3), .25, dtype=np.float32)
    actual = final.integrate_gpu(samples, [None] * 15, [0] * 9 + [1] * 6,
                                 wbpp_parameters={"rejection": "auto"})
    assert actual.audit["active_frames"] == 6
    # The caller's 15 files already represent the active WBPP group. WBPP
    # selects rejection before ImageIntegration excludes frames by weight.
    assert actual.audit["parameters"]["rejection"] == "gesd"
    np.testing.assert_array_equal(actual.coverage, 6)


def test_percentile_is_relative_median_threshold_not_sorted_rank_trimming(gpu):
    samples = np.array([.399, .5, .551], dtype=np.float32).reshape(3, 1, 1)
    actual = _run(samples)
    np.testing.assert_array_equal(actual.pixels, .5)
    np.testing.assert_array_equal(actual.coverage, 1)
    np.testing.assert_array_equal(actual.rejection_low, np.float32(1 / 3))
    np.testing.assert_array_equal(actual.rejection_high, np.float32(1 / 3))
    relaxed = _run(samples, percentileLow_4=.5, percentileHigh_4=.5)
    np.testing.assert_array_equal(relaxed.coverage, 3)
    assert relaxed.pixels[0, 0] == np.float32(samples.astype(np.float64).mean())


def test_percentile_validity_compaction_keeps_original_frame_identity(gpu):
    samples = np.array([0, .399, 0, .5, .551, 0], dtype=np.float32).reshape(6, 1, 1)
    actual = _run(samples)
    np.testing.assert_array_equal(actual.pixels, .5)
    np.testing.assert_array_equal(actual.coverage, 1)
    np.testing.assert_array_equal(actual.rejection_low, np.float32(4 / 6))
    np.testing.assert_array_equal(actual.rejection_high, np.float32(1 / 6))


def test_percentile_zero_median_does_not_turn_into_esd(gpu):
    samples = np.array([.25, .25, .5], dtype=np.float32).reshape(3, 1, 1)
    model = WBPPNormalizationData(
        reference_width=1, reference_height=1, scale=16, data_version=2,
        valid=True, scaling=np.ones((1, 1, 1), dtype=np.float32),
        zero_offset=np.full((1, 1, 1), -.25, dtype=np.float32), bias=np.zeros(1))
    actual = final.integrate_gpu(samples, [model] * 3, [1] * 3,
                                 wbpp_parameters={"rejection": "auto"})
    # Eligible rejection samples [0,0,.25] have zero median. Percentile skips
    # rejection, then final integration drops the two zero weighted samples.
    np.testing.assert_array_equal(actual.pixels, .25)
    np.testing.assert_array_equal(actual.coverage, 1)
    np.testing.assert_array_equal(actual.rejection_high, 0)


def test_winsorized_reuses_verified_native_float_median_boundary(gpu):
    dn = np.array([180, 198, 205, 213, 193, 184, 190, 202, 204, 197,
                   190, 190, 182, 198, 195, 193, 227, 203, 196, 174])
    samples = (dn.astype(np.float64) / 65535).astype(np.float32).reshape(20, 1, 1)
    actual = _run(samples, "winsorized")
    assert actual.pixels.view(np.uint32)[0, 0] == np.float32(.002961053280159831).view(np.uint32)
    np.testing.assert_array_equal(actual.coverage, 19)
    np.testing.assert_array_equal(actual.rejection_high, np.float32(1 / 20))


@pytest.mark.parametrize("count,algorithm", [
    (3, "percentile"), (6, "percentile"), (7, "winsorized"),
    (14, "winsorized"), (15, "gesd"),
])
def test_native_small_light_auto_oracles_all_pixels_and_maps(gpu, count, algorithm):
    root = Path("C:/wbpp195_benchmark_20261008/native_probes/light_rejection_auto_v1")
    output = root / f"n{count}_auto"
    if not (output / "integration.npy").is_file():
        pytest.skip("captured native small-Light rejection oracle unavailable")
    actual = _run(np.load(root / "input" / f"n{count}.npy"))
    assert actual.audit["parameters"]["rejection"] == algorithm
    for name, native in (("pixels", "integration"), ("rejection_low", "rejection_low"),
                         ("rejection_high", "rejection_high")):
        expected = np.load(output / f"{native}.npy").squeeze()
        np.testing.assert_array_equal(getattr(actual, name).view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("count", [3, 6])
def test_percentile_all_statistically_rejected_native_fallback(gpu, count):
    root = Path("C:/wbpp195_benchmark_20261008/native_probes/light_percentile_fallback_v1")
    output = root / f"n{count}_auto"
    if not (output / "integration.npy").is_file():
        pytest.skip("captured native Percentile fallback oracle unavailable")
    actual = _run(np.load(root / "input" / f"n{count}.npy"))
    for name, native in (("pixels", "integration"), ("rejection_low", "rejection_low"),
                         ("rejection_high", "rejection_high")):
        expected = np.load(output / f"{native}.npy").squeeze()
        np.testing.assert_array_equal(getattr(actual, name).view(np.uint32), expected.view(np.uint32))
    assert actual.coverage[0, 1] == 0  # Native median fallback does not invent retained samples.
