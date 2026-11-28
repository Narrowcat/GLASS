"""Independent CUDA master construction, with optional captured native oracles."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_gpu, wbpp_masters as masters
from glass.engine.wbpp_calibration import calibrate_flat, flat_normalization_coefficients
from glass.engine.wbpp_integration import (
    AffineNormalization, IntegrationConfig, integrate_stack,
)


@pytest.fixture
def gpu():
    if not wbpp_gpu.available_cuda() or not getattr(wbpp_gpu._backend(), "cuda_masters", False):
        pytest.skip("independent master CUDA module/device unavailable")


def _stack(n=20):
    data = np.random.default_rng(920).normal(.2, .01, (n, 5, 7)).astype(np.float32)
    data[0, 2, 2] = .9
    data[:, 1, 1] = .2
    data[-1, 1, 1] = .8
    data[:, 0, 0] = 0
    data[:, 0, 1] = 1
    return data


@pytest.mark.parametrize("config", [
    masters.MasterConfig(combination="weighted_median"),
    masters.MasterConfig(rejection="not_an_algorithm"),
    masters.MasterConfig(sigma_low=True),
    masters.MasterConfig(sigma_high=float("nan")),
    masters.MasterConfig(winsorization_cutoff=.99),
    masters.MasterConfig(esd_alpha=10**999),
    masters.MasterConfig(esd_outliers_fraction=-.01),
    masters.MasterConfig(percentile_high=1.01),
    masters.MasterConfig(sigma_low=10.01),
    masters.MasterConfig(linear_fit_low=True),
    masters.MasterConfig(rcr_limit=-.01),
    masters.MasterConfig(large_scale_rejection=True),
    masters.MasterConfig(large_scale_layers=7),
    masters.MasterConfig(large_scale_growth=0),
])
def test_invalid_configuration_fails_before_gpu(monkeypatch, config):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("GPU called before validation"))
    with pytest.raises(ValueError):
        masters.build_master(_stack(), frame_type="bias", config=config)


@pytest.mark.parametrize("data,kind,kwargs", [
    (np.ones((20, 2, 2), dtype=np.float64), "bias", {}),
    (np.ones((4097, 2, 2), dtype=np.float32), "bias", {}),
    (np.ones((2, 2, 2), dtype=np.float32), "bias", {}),
    (np.ones((20, 2, 2), dtype=np.float32), "light", {}),
    (np.ones((20, 2, 2), dtype=np.float32), "dark", {"master_bias": np.ones((2, 2), dtype=np.float32)}),
    (np.ones((20, 2, 2), dtype=np.float32), "flat", {"master_dark": np.ones((2, 3), dtype=np.float32)}),
    (np.ones((20, 2, 2), dtype=np.float32), "bias", {"precalibrated": True}),
    (np.ones((20, 2, 2), dtype=np.float32), "flat", {"precalibrated": True, "master_bias": np.ones((2, 2), dtype=np.float32)}),
])
def test_invalid_geometry_or_unimplemented_branch_fails_before_gpu(monkeypatch, data, kind, kwargs):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("GPU called before validation"))
    with pytest.raises(ValueError):
        masters.build_master(data, frame_type=kind, **kwargs)


def test_missing_module_never_falls_back(monkeypatch):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: SimpleNamespace(cuda_masters=False))
    with pytest.raises(wbpp_gpu.CUDAUnavailableError):
        masters.build_master(_stack(), frame_type="bias")


def test_all_groups_preflight_before_first_gpu_call(monkeypatch):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("GPU called before validation"))
    with pytest.raises(ValueError, match="geometry"):
        masters.build_masters(bias_frames=_stack(), flat_frames=_stack()[:, :, :3])
    with pytest.raises(ValueError, match="geometry"):
        masters.build_masters(flat_frames=_stack(), flat_dark=np.ones((3, 3), dtype=np.float32))


@pytest.mark.parametrize("n", [3, 8, 20, 50, 64])
@pytest.mark.parametrize("rejection", ["none", "winsorized", "gesd"])
def test_cuda_rejection_and_average_match_independent_cpu_reference(gpu, n, rejection):
    data = _stack(n)
    result = masters.build_master(data, frame_type="dark", config=masters.MasterConfig(rejection=rejection))
    expected = integrate_stack(data, config=IntegrationConfig(
        rejection=rejection, range_low=None, empty_pixel="median", output_range="clip"))
    np.testing.assert_array_equal(result.pixels.view(np.uint32), expected.image.astype(np.float32).view(np.uint32))
    np.testing.assert_array_equal(result.rejection_low, expected.reasons["statistical_low"].sum(axis=0))
    np.testing.assert_array_equal(result.rejection_high, expected.reasons["statistical_high"].sum(axis=0))
    np.testing.assert_array_equal(result.coverage, expected.coverage)
    assert result.audit["native_process_executed"] is False
    assert result.audit["statistics_backend"] == "cuda"
    assert result.frame_locations is None


def test_cuda_one_frame_no_rejection(gpu):
    data = _stack(1)
    result = masters.build_master(data, frame_type="bias", config=masters.MasterConfig(rejection="none"))
    np.testing.assert_array_equal(result.pixels, data[0])


@pytest.mark.parametrize("streamed", [False, True])
def test_native_real_dark_sigma_boundary_uses_float32_initial_median(gpu, streamed):
    # Real 20-frame WBPP dark oracle, pixel y2535/x3844. A double initial
    # median produces z=2.9999997589 and retains DN227; native float addition
    # gives z=3.0000000062 and rejects it. No widened tolerance is involved.
    dn = np.array([180, 198, 205, 213, 193, 184, 190, 202, 204, 197,
                   190, 190, 182, 198, 195, 193, 227, 203, 196, 174])
    frames = (dn.astype(np.float64) / 65535).astype(np.float32).reshape(20, 1, 1)
    actual = masters.build_master(list(frames) if streamed else frames, frame_type="dark")
    expected = np.float32(0.002961053280159831)
    assert actual.rejection_high[0, 0] == 1
    assert actual.rejection_low[0, 0] == 0
    assert actual.pixels.view(np.uint32)[0, 0] == expected.view(np.uint32)


@pytest.mark.parametrize("streamed", [False, True])
def test_native_median_rounding_boundary_grid(gpu, streamed):
    root = Path("C:/wbpp195_benchmark_20261008/native_probes/independent_masters_median_v1")
    if not (root / "dark/integration.npy").is_file():
        pytest.skip("captured native median-boundary oracle unavailable")
    frames = np.load(root / "input/stack.npy")
    actual = masters.build_master(list(frames) if streamed else frames, frame_type="dark")
    np.testing.assert_array_equal(actual.pixels.view(np.uint32),
                                  np.load(root / "dark/integration.npy").squeeze().view(np.uint32))
    for tail in ("low", "high"):
        expected = np.load(root / "dark" / f"rejection_{tail}.npy").squeeze()
        np.testing.assert_array_equal(
            (getattr(actual, f"rejection_{tail}") / 20).astype(np.float32).view(np.uint32),
            expected.view(np.uint32))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -.001, 1.001])
def test_gpu_input_validation_rejects_invalid_normalized_samples(gpu, bad):
    data = _stack()
    data[-1, -1, -1] = bad
    with pytest.raises(ValueError, match="normalized"):
        masters.build_master(data, frame_type="bias")


@pytest.mark.parametrize("use_dark", [False, True])
def test_flat_calibration_precedes_location_and_separate_normalizations(gpu, use_dark):
    rng = np.random.default_rng(116)
    data = rng.uniform(.25, .7, (20, 5, 7)).astype(np.float32)
    bias = rng.uniform(.03, .04, (5, 7)).astype(np.float32)
    data[:, 0, 0] = 0
    kwargs = {"master_dark" if use_dark else "master_bias": bias}
    expected_flats = np.stack([calibrate_flat(frame, **kwargs).pixels for frame in data])
    coeff = flat_normalization_coefficients(expected_flats)
    out_norm = AffineNormalization(mode="multiplicative", scale=coeff.output_scale, source="flat_location")
    rej_norm = AffineNormalization(mode="equalize_fluxes", scale=coeff.rejection_scale, source="flat_location")
    expected = integrate_stack(expected_flats, output_normalization=out_norm,
                               rejection_normalization=rej_norm,
                               config=IntegrationConfig(range_low=None, output_range="clip", empty_pixel="median"))
    actual = masters.build_master(data, frame_type="flat", **kwargs)
    np.testing.assert_array_equal(actual.frame_locations, coeff.locations)
    np.testing.assert_array_equal(actual.normalization_scales, coeff.output_scale)
    np.testing.assert_array_equal(actual.pixels.view(np.uint32), expected.image.astype(np.float32).view(np.uint32))
    np.testing.assert_array_equal(actual.rejection_low, expected.reasons["statistical_low"].sum(axis=0))
    np.testing.assert_array_equal(actual.rejection_high, expected.reasons["statistical_high"].sum(axis=0))


def test_flats_with_no_location_samples_fail(gpu):
    with pytest.raises(ValueError, match="location"):
        masters.build_master(np.zeros((20, 4, 4), dtype=np.float32), frame_type="flat")


@pytest.mark.parametrize("use_flat_dark", [False, True])
def test_orchestration_never_uses_light_dark_for_flats(monkeypatch, use_flat_dark):
    calls = []
    bias, dark, flat = _stack(), _stack() + np.float32(.01), _stack() + np.float32(.02)
    matched_flat_dark = np.full((5, 7), .07, dtype=np.float32) if use_flat_dark else None
    def fake(frames, *, frame_type, **kwargs):
        calls.append((frame_type, kwargs))
        return SimpleNamespace(pixels=frames[0])
    monkeypatch.setattr(masters, "build_master", fake)
    masters.build_masters(bias_frames=bias, dark_frames=dark, flat_frames=flat, flat_dark=matched_flat_dark)
    assert [kind for kind, _ in calls] == ["bias", "dark", "flat"]
    assert calls[-1][1]["master_dark"] is matched_flat_dark
    if use_flat_dark:
        assert calls[-1][1]["master_bias"] is None
    else:
        np.testing.assert_array_equal(calls[-1][1]["master_bias"], bias[0])


ORACLE_ROOT = Path("C:/wbpp195_benchmark_20261008/native_probes/independent_masters_v1")


@pytest.mark.parametrize("kind", ["bias", "dark", "flat", "flat_norejection"])
@pytest.mark.parametrize("streamed", [False, True])
def test_native_20_frame_master_oracle_bitwise(gpu, kind, streamed):
    oracle = ORACLE_ROOT / kind / "integration.npy"
    if not oracle.is_file():
        pytest.skip("captured native master oracle unavailable")
    flat = kind.startswith("flat")
    frames = np.load(ORACLE_ROOT / "input" / f"{'flat' if flat else kind}.npy")
    kwargs = {"master_bias": np.load(ORACLE_ROOT / "bias/integration.npy").squeeze()} if flat else {}
    cfg = masters.MasterConfig()
    if kind == "flat_norejection":
        cfg = replace(cfg, rejection="none")
    actual = masters.build_master(list(frames) if streamed else frames,
                                  frame_type="flat" if flat else kind, config=cfg, **kwargs)
    np.testing.assert_array_equal(actual.pixels.view(np.uint32), np.load(oracle).squeeze().view(np.uint32))
    if kind != "flat_norejection":
        for direction in ("low", "high"):
            native = np.load(ORACLE_ROOT / kind / f"rejection_{direction}.npy").squeeze()
            counts = getattr(actual, f"rejection_{direction}")
            np.testing.assert_array_equal((counts / 20).astype(np.float32).view(np.uint32), native.view(np.uint32))


def test_native_full_chain_20_bias_dark_flat(gpu):
    if not (ORACLE_ROOT / "flat/integration.npy").is_file():
        pytest.skip("captured native master oracle unavailable")
    result = masters.build_masters(**{
        f"{kind}_frames": np.load(ORACLE_ROOT / "input" / f"{kind}.npy")
        for kind in ("bias", "dark", "flat")
    })
    for kind, master in result.items():
        expected = np.load(ORACLE_ROOT / kind / "integration.npy").squeeze()
        np.testing.assert_array_equal(master.pixels.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("count", [3, 8, 15, 50])
@pytest.mark.parametrize("rejection,suffix", [("winsorized", "winsor"), ("gesd", "esd")])
def test_previous_native_rejection_populations(gpu, count, rejection, suffix):
    from glass.io.xisf_io import read_xisf_data

    root = ORACLE_ROOT.parent / "integration_v2"
    folder = root / f"ii_n{count}_{suffix}"
    if not (folder / "integration.npy").is_file():
        pytest.skip("captured population-rejection oracle unavailable")
    # Native II file reads truncate normalized Float32 XISF before its sample
    # buffer. The public master primitive accepts those normalized samples.
    stack = np.stack([np.clip(read_xisf_data(root / "input" / f"n{count}_{i:03}.xisf"), 0, 1)
                      for i in range(count)]).astype(np.float32)
    actual = masters.build_master(stack, frame_type="bias", config=masters.MasterConfig(rejection=rejection))
    np.testing.assert_array_equal(actual.pixels.view(np.uint32),
                                  np.load(folder / "integration.npy").squeeze().view(np.uint32))
    for direction in ("low", "high"):
        expected = np.load(folder / f"rejection_{direction}.npy").squeeze()
        np.testing.assert_array_equal(
            (getattr(actual, f"rejection_{direction}") / count).astype(np.float32).view(np.uint32),
            expected.view(np.uint32))


@pytest.mark.parametrize("count,flat,bias", [(3, "percentile", "percentile"),
    (6, "percentile", "percentile"), (7, "winsorized", "winsorized"),
    (14, "winsorized", "winsorized"), (15, "gesd", "winsorized"),
    (65, "gesd", "winsorized"), (4096, "gesd", "winsorized")])
def test_native_auto_population_dispatch_without_cuda(monkeypatch, count, flat, bias):
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: pytest.fail("validation loaded CUDA"))
    assert masters.validate_master_config(masters.MasterConfig(), "flat", count) == flat
    assert masters.validate_master_config(masters.MasterConfig(), "bias", count) == bias
    assert masters.validate_master_config(masters.MasterConfig(), "dark", count) == bias


@pytest.mark.parametrize("kind", ["bias", "flat"])
@pytest.mark.parametrize("combination", ["average", "median", "minimum", "maximum"])
@pytest.mark.parametrize("rejection", ["none", "percentile", "sigma", "winsorized", "linear_fit", "gesd", "rcr"])
def test_native_combination_rejection_matrix(gpu, kind, combination, rejection):
    root = Path("C:/wbpp195_benchmark_20261008/expansion_v2/masters/combination_matrix_v1")
    folder = root / f"{kind}_{combination}_{rejection}"
    if not (folder / "integration.npy").is_file():
        pytest.skip("captured expanded master oracle unavailable")
    data = np.load(root / "input" / f"{kind}.npy")
    # A list forces the bounded implementation, even for <=64 frame baselines.
    actual = masters.build_master(list(data), frame_type=kind,
                                  config=masters.MasterConfig(combination=combination, rejection=rejection))
    np.testing.assert_array_equal(actual.pixels.view(np.uint32),
                                  np.load(folder / "integration.npy").squeeze().view(np.uint32))
    for side in ("low", "high"):
        expected = (np.zeros(data.shape[1:], dtype=np.float32) if rejection == "none" else
                    np.load(folder / f"rejection_{side}.npy").squeeze())
        np.testing.assert_array_equal(
            (getattr(actual, f"rejection_{side}") / len(data)).astype(np.float32).view(np.uint32),
            expected.view(np.uint32))
    assert actual.audit["streamed"] is True
    assert actual.audit["native_process_executed"] is False


def test_precalibrated_flat_sequence_matches_in_primitive_calibration(gpu, tmp_path):
    data = _stack()
    bias = np.full(data.shape[1:], .03, np.float32)
    processed = [calibrate_flat(frame, master_bias=bias).pixels for frame in data]
    paths = []
    for index, frame in enumerate(processed):
        path = tmp_path / f"flat-{index}.npy"
        np.save(path, frame)
        paths.append(path)
    actual = masters.build_master(paths, frame_type="flat", precalibrated=True)
    expected = masters.build_master(data, frame_type="flat", master_bias=bias)
    for name in ("pixels", "rejection_low", "rejection_high", "coverage",
                 "frame_locations", "normalization_scales"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def test_npy_inputs_never_stack_or_estimate_on_cpu(gpu, monkeypatch, tmp_path):
    data = _stack(65)
    paths = []
    for index, frame in enumerate(data):
        path = tmp_path / f"bias-{index}.npy"
        np.save(path, frame)
        paths.append(path)
    expected = data.astype(np.float64).mean(axis=0).astype(np.float32)
    monkeypatch.setattr(np, "stack", lambda *a, **k: pytest.fail("host stacking used"))
    monkeypatch.setattr(np, "median", lambda *a, **k: pytest.fail("CPU location estimation used"))
    actual = masters.build_master(paths, frame_type="bias", config=masters.MasterConfig(rejection="none"))
    np.testing.assert_array_equal(actual.pixels, expected)
    assert actual.audit["frame_count"] == 65
    assert np.all(actual.coverage == 65)


def test_streamed_tile_boundary_and_final_short_tile(gpu):
    data = np.random.default_rng(9841).uniform(0, 1, (65, 257, 259)).astype(np.float32)
    actual = masters.build_master(list(data), frame_type="bias", config=masters.MasterConfig(rejection="none"))
    expected = data.astype(np.float64).mean(axis=0).astype(np.float32)
    np.testing.assert_array_equal(actual.pixels.view(np.uint32), expected.view(np.uint32))
    assert actual.audit["tile_pixels"] < data.shape[1] * data.shape[2]
    assert np.all(actual.coverage == 65)


@pytest.mark.parametrize("combination", ["average", "median", "minimum", "maximum"])
def test_4096_frames_bounded_gpu_combination(gpu, combination):
    data = np.random.default_rng(986).uniform(0, 1, (4096, 1, 1)).astype(np.float32)
    actual = masters.build_master(list(data), frame_type="bias",
                                  config=masters.MasterConfig(rejection="none", combination=combination))
    if combination == "average":
        expected = data.astype(np.float64).mean(axis=0).astype(np.float32)
    elif combination == "median":
        ordered = np.sort(data[:, 0, 0])
        expected = np.float32(np.float64(np.float32(ordered[2047] + ordered[2048])) * .5)
    else:
        expected = getattr(data, "min" if combination == "minimum" else "max")(axis=0)
    np.testing.assert_array_equal(actual.pixels, np.asarray(expected).reshape(1, 1))
    assert actual.coverage[0, 0] == 4096


@pytest.mark.parametrize("count", [3, 6, 65, 129])
@pytest.mark.parametrize("rejection", ["none", "percentile", "sigma", "winsorized", "linear_fit", "gesd", "rcr"])
def test_native_population_and_large_group_oracle(gpu, count, rejection):
    root = Path("C:/wbpp195_benchmark_20261008/expansion_v2/masters/population_v1")
    folder = root / f"n{count}_{rejection}"
    if count == 3 and rejection == "linear_fit":
        with pytest.raises(ValueError, match="at least five"):
            masters.build_master(_stack(3), frame_type="bias", config=masters.MasterConfig(rejection=rejection))
        return
    if not (folder / "integration.npy").is_file():
        pytest.skip("captured native population oracle unavailable or unsupported natively")
    data = np.load(root / "input" / f"n{count}.npy")
    actual = masters.build_master(list(data), frame_type="bias", config=masters.MasterConfig(rejection=rejection))
    np.testing.assert_array_equal(actual.pixels.view(np.uint32),
                                  np.load(folder / "integration.npy").squeeze().view(np.uint32))
    for side in ("low", "high"):
        expected = (np.zeros(data.shape[1:], dtype=np.float32) if rejection == "none" else
                    np.load(folder / f"rejection_{side}.npy").squeeze())
        np.testing.assert_array_equal(
            (getattr(actual, f"rejection_{side}") / count).astype(np.float32).view(np.uint32),
            expected.view(np.uint32))


@pytest.mark.parametrize("layers,growth", [(0, 1), (1, 1), (3, 5), (4, 2), (6, 20)])
def test_native_flat_large_scale_full_plane_then_combination(gpu, tmp_path, layers, growth):
    root = Path("C:/wbpp195_benchmark_20261008/expansion_v2/masters/large_scale_v1")
    folder = root / f"layers{layers}_growth{growth}"
    if not (folder / "integration.npy").is_file():
        pytest.skip("captured native flat large-scale oracle unavailable")
    data = np.load(root / "input/flat.npy", mmap_mode="r")
    actual = masters.build_master(list(data), frame_type="flat", work_dir=tmp_path,
        config=masters.MasterConfig(rejection="gesd", large_scale_rejection=bool(layers),
                                    large_scale_layers=max(1, layers), large_scale_growth=growth))
    np.testing.assert_array_equal(actual.pixels.view(np.uint32),
                                  np.load(folder / "integration.npy").squeeze().view(np.uint32))
    for side in ("low", "high"):
        expected = np.load(folder / f"rejection_{side}.npy").squeeze()
        np.testing.assert_array_equal(
            (getattr(actual, f"rejection_{side}") / len(data)).astype(np.float32).view(np.uint32),
            expected.view(np.uint32))
    assert list(tmp_path.iterdir()) == []
    if layers:
        original = np.load(root / "layers0_growth1/rejection_high.npy").squeeze()
        expected = np.load(folder / "rejection_high.npy").squeeze()
        expected_added = int(np.rint(expected * len(data)).sum() - np.rint(original * len(data)).sum())
        assert actual.audit["large_scale_added"] == expected_added


@pytest.mark.parametrize("name", ["median", "minimum", "maximum", "none_large_scale_ignored"])
def test_native_large_scale_double_output_all_combinations(gpu, tmp_path, name):
    base = Path("C:/wbpp195_benchmark_20261008/expansion_v2/masters")
    folder = base / "large_scale_combinations_v1" / name
    if not (folder / "integration.npy").is_file():
        pytest.skip("captured native map-integration combination oracle unavailable")
    none = name == "none_large_scale_ignored"
    data = np.load(base / "large_scale_v1/input/flat.npy", mmap_mode="r")
    result = masters.build_master(list(data), frame_type="flat", work_dir=tmp_path,
        config=masters.MasterConfig(combination="average" if none else name,
            rejection="none" if none else "gesd", large_scale_rejection=True,
            large_scale_layers=1, large_scale_growth=1))
    np.testing.assert_array_equal(result.pixels.view(np.uint32),
                                  np.load(folder / "integration.npy").squeeze().view(np.uint32))
    for side in ("low", "high"):
        expected = (np.zeros(data.shape[1:], dtype=np.float32) if none else
                    np.load(folder / f"rejection_{side}.npy").squeeze())
        np.testing.assert_array_equal(
            (getattr(result, f"rejection_{side}") / len(data)).astype(np.float32).view(np.uint32),
            expected.view(np.uint32))
    assert result.audit["large_scale_executed"] is not none
    assert result.audit["output_sample_precision"] == ("float32" if none else "float64")
    assert list(tmp_path.iterdir()) == []


def test_large_scale_disk_scratch_is_removed_on_cuda_validation_error(gpu, tmp_path):
    data = _stack()
    data[0, 1, 1] = np.nan
    with pytest.raises(ValueError, match="normalized"):
        masters.build_master(list(data), frame_type="flat", work_dir=tmp_path,
                             config=masters.MasterConfig(large_scale_rejection=True))
    assert list(tmp_path.iterdir()) == []


# One pixel of a real 30-frame QHY600 High Gain bias, in ADU. Most samples sit
# on the median, so ImageIntegration's uncapped Winsorization needs about 22,000
# sigma updates before it settles. The former 10,000-step cap failed the master.
_SLOW_WINSORIZED_BIAS_ADU = [158, 162, 163, 163, 164, 168, 193, 199, 200, 200, 201, 202, 202, 202, 202,
                             202, 202, 202, 202, 203, 203, 204, 205, 208, 232, 235, 239, 240, 246, 247]


def test_winsorized_master_converges_like_imageintegration_on_tied_bias(gpu):
    values = np.asarray(_SLOW_WINSORIZED_BIAS_ADU, np.float32) / np.float32(65535)
    frames = [np.full((4, 3), value, np.float32) for value in values]
    result = masters.build_master(frames, frame_type="bias", config=masters.MasterConfig(rejection="winsorized"))
    assert np.all(result.rejection_low + result.rejection_high == 22)
    assert np.all(result.pixels == values[_SLOW_WINSORIZED_BIAS_ADU.index(202)])
