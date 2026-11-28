"""Contract, adversarial geometry, and recorded native detector comparisons."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine.wbpp_gpu import _load_native
from glass.engine import wbpp_star_detector as detector
from glass.engine.wbpp_star_detector import (
    CATALOG_COLUMNS, StarDetectorOptions, _validated_options, detect_stars_gpu,
)


def _cuda():
    try:
        native = _load_native()
        if not native.cuda_available() or not hasattr(native, "detect_stars"):
            pytest.skip("independent CUDA detector is not built")
    except (ImportError, OSError, RuntimeError):
        pytest.skip("CUDA is unavailable")


@pytest.mark.parametrize("options", [
    {"structure_layers": 0}, {"structure_layers": 9}, {"structure_layers": True},
    {"noise_layers": 5}, {"hot_pixel_filter_radius": 4},
    {"noise_reduction_filter_radius": 65}, {"min_structure_size": -1},
    {"local_detection_filter_radius": 0}, {"sensitivity": float("nan")},
    {"peak_response": 1.1}, {"bright_threshold": 0}, {"max_distortion": -1},
    {"local_maxima_detection_limit": .09}, {"upper_limit": 2},
    {"min_snr": float("inf")}, {"max_candidates": 0},
    {"max_candidate_pixels": 128}, {"separable_filter_size": 258},
    {"invert": 1}, {"allow_clustered_sources": "false"}, {"fit_psf": True},
])
def test_invalid_control_rejected_before_cuda(options):
    with pytest.raises(ValueError):
        detect_stars_gpu(np.zeros((8, 8)), options=options)


def test_options_and_catalog_contract():
    assert _validated_options(None) == _validated_options(StarDetectorOptions())
    assert CATALOG_COLUMNS[:6] == ("x", "y", "x0", "y0", "x1", "y1")
    assert CATALOG_COLUMNS[11:14] == ("flux", "background", "background_sigma")
    assert len(CATALOG_COLUMNS) == 24


def test_zero_background_convergence_matches_native_build1706():
    """Native oracle keeps this source after two zero background medians.

    The expected catalog was captured from the built-in StarDetector in PI
    1.9.5 build 1706. An ordered CUDA 0/0 comparison previously rejected the
    source as background_not_converged instead of accepting it.
    """
    _cuda()
    image = np.zeros((64, 64), dtype=np.float32)
    image[31:36, 28:33] = np.float32(.25)
    image[32:35, 29:32] = np.float32(.5)
    image[33, 30] = np.float32(.75)
    result = detect_stars_gpu(image, options={"min_structure_size": 1})
    expected = np.array([[
        30.00000006128483, 33.00000015321208,
        26, 29, 35, 38, 23, 26, 38, 41, 21, 7.75, 0,
    ]], dtype=np.float64)
    np.testing.assert_array_equal(result["stars"][:, :13], expected)


def _workspace_result(status):
    catalog = np.arange(24, dtype=np.float64).reshape(1, 24)
    return {
        "catalog": catalog, "stars": catalog.copy() if status == 0 else catalog[:0],
        "status": np.array([status], dtype=np.int32),
        "valid": np.array([status == 0]), "min_star_size": 1,
        "structure_median": .1, "threshold": .2, "noise": .01,
        "effective_upper_limit": 1.0,
    }


@pytest.mark.parametrize("options", [None, {}, StarDetectorOptions()])
def test_automatic_workspace_retries_only_capacity_failure(monkeypatch, options):
    calls = []
    def call(image, controls, mask, maps):
        calls.append(dict(controls))
        return _workspace_result(9 if controls["max_candidate_pixels"] < 2097152 else 0)
    monkeypatch.setattr(detector, "_backend", lambda: SimpleNamespace(detect_stars=call))
    result = detect_stars_gpu(np.zeros((8, 8)), options=options)
    expected = [65536, 131072, 262144, 524288, 1048576, 2097152]
    assert [c["max_candidate_pixels"] for c in calls] == expected
    # Retrying can change allocation capacity, never a detection parameter.
    assert all({k: v for k, v in c.items() if k != "max_candidate_pixels"}
               == {k: v for k, v in calls[0].items() if k != "max_candidate_pixels"}
               for c in calls)
    assert result["audit"]["candidate_workspace"]["attempt_capacities"] == expected
    assert result["audit"]["candidate_workspace"]["exceeded_candidate_counts"] == [1] * 5 + [0]
    np.testing.assert_array_equal(result["stars"], _workspace_result(0)["stars"])


@pytest.mark.parametrize("options", [
    {"max_candidate_pixels": 65536}, StarDetectorOptions(max_candidate_pixels=65536),
])
def test_explicit_workspace_limit_does_not_retry(monkeypatch, options):
    calls = []
    def call(*args):
        calls.append(args[1]["max_candidate_pixels"])
        return _workspace_result(9)
    monkeypatch.setattr(detector, "_backend", lambda: SimpleNamespace(detect_stars=call))
    with pytest.raises(RuntimeError, match="explicit capacity"):
        detect_stars_gpu(np.zeros((8, 8)), options=options)
    assert calls == [65536]


def test_automatic_workspace_limit_excludes_oversized_structures(monkeypatch):
    calls = []
    def call(*args):
        calls.append(args[1]["max_candidate_pixels"])
        return _workspace_result(9)
    monkeypatch.setattr(detector, "_backend", lambda: SimpleNamespace(detect_stars=call))
    result = detect_stars_gpu(np.zeros((8, 8)))
    assert calls == [65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]
    assert result["status"].tolist() == [9]
    assert result["audit"]["candidate_workspace"]["oversized_structures_excluded"] == 1


def test_scientific_rejection_does_not_retry(monkeypatch):
    calls = []
    def call(*args):
        calls.append(1)
        return _workspace_result(7)
    monkeypatch.setattr(detector, "_backend", lambda: SimpleNamespace(detect_stars=call))
    result = detect_stars_gpu(np.zeros((8, 8)))
    assert calls == [1]
    assert result["status"].tolist() == [7]


def test_cuda_failure_does_not_retry(monkeypatch):
    calls = []
    def call(*args):
        calls.append(1)
        raise RuntimeError("CUDA allocation failed")
    monkeypatch.setattr(detector, "_backend", lambda: SimpleNamespace(detect_stars=call))
    with pytest.raises(RuntimeError, match="CUDA allocation failed"):
        detect_stars_gpu(np.zeros((8, 8)))
    assert calls == [1]


@pytest.mark.parametrize("shape", [(0, 3), (2, 10), (5,), (3, 3, 1)])
def test_wrong_image_geometry(shape):
    with pytest.raises(ValueError):
        detect_stars_gpu(np.zeros(shape))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -.01, 1.01])
def test_invalid_pixels_detected_on_gpu(value):
    _cuda()
    image = np.zeros((32, 32), dtype=np.float32)
    image[9, 12] = value
    with pytest.raises((RuntimeError, ValueError), match="finite normalized"):
        detect_stars_gpu(image)


@pytest.mark.parametrize("level", [0.0, -0.0, .025, 1])
def test_constant_image_has_no_stars(level):
    _cuda()
    result = detect_stars_gpu(np.full((63, 65), level, np.float32), return_maps=True)
    assert result["stars"].shape == (0, 24)
    assert result["xy"].shape == (0, 2)
    assert result["audit"]["backend"] == "cuda"
    assert result["audit"]["cpu_fallback"] is False
    assert result["structure_map"].shape == (63, 65)
    assert np.isfinite(result["highpass_map"]).all()


def test_signed_zero_extrema_match_positive_zero_maps():
    _cuda()
    positive = np.zeros((63, 65), dtype=np.float32)
    signed = positive.copy()
    signed[::2, ::2] = np.float32(-0.0)
    reference = detect_stars_gpu(positive, return_maps=True)
    actual = detect_stars_gpu(signed, return_maps=True)
    for key in ("highpass_map", "structure_map", "local_maxima_map"):
        np.testing.assert_array_equal(actual[key].view(np.uint32), reference[key].view(np.uint32))
    # A constant map can retain a rejected candidate in the full diagnostic
    # catalog; the accepted star list is empty in both cases.
    assert actual["stars"].shape == reference["stars"].shape == (0, 24)
    np.testing.assert_array_equal(actual["catalog"].view(np.uint64), reference["catalog"].view(np.uint64))
    np.testing.assert_array_equal(actual["status"], reference["status"])
    for key in ("threshold", "structure_median", "noise"):
        assert actual[key] == reference[key]


def test_candidate_batches_and_partial_tail_preserve_all_fields():
    _cuda()
    # 65 disjoint sources span both the former 32-candidate batches and the
    # new 16-candidate budget at maximum explicit capacity, leaving a final tail.
    image = np.full((240, 560), .02, np.float32)
    yy, xx = np.indices((9, 9))
    patch = (.2 * np.exp(-((xx-4)**2+(yy-4)**2)/(2*1.5**2))).astype(np.float32)
    for y in range(40, 201, 40):
        for x in range(40, 521, 40):
            image[y-4:y+5, x-4:x+5] += patch
    common = {"min_structure_size": 1}
    small = detect_stars_gpu(image, options={**common, "max_candidate_pixels": 65536})
    large = detect_stars_gpu(image, options={**common, "max_candidate_pixels": 4194304})
    assert len(small["catalog"]) == len(small["stars"]) == 65
    for key in ("catalog", "stars"):
        np.testing.assert_array_equal(large[key].view(np.uint64), small[key].view(np.uint64))
    for key in ("valid", "status", "sorted_indices"):
        np.testing.assert_array_equal(large[key], small[key])
    scheduling = large["audit"]["candidate_scheduling"]
    batch = scheduling["batch_size"]
    assert 1 <= batch <= 16
    assert scheduling["batch_count"] == (65+batch-1)//batch
    assert scheduling["workspace_bytes"] == batch * 4194304 * 8
    assert large["audit"]["candidate_workspace"]["retry_count"] == 0


def test_filter_larger_than_image_uses_native_zero_result():
    _cuda()
    image = np.random.default_rng(211).uniform(.01, .03, (9, 11)).astype(np.float32)
    result = detect_stars_gpu(image, options={"structure_layers": 4}, return_maps=True)
    np.testing.assert_array_equal(result["smoothed_background"], np.zeros_like(image))
    filtered = detect_stars_gpu(image, options={
        "noise_reduction_filter_radius": 6,
    }, return_maps=True)
    np.testing.assert_array_equal(filtered["detection_image"], np.zeros_like(image))
    assert len(filtered["stars"]) == 0


def _field():
    yy, xx = np.indices((129, 157), dtype=np.float64)
    image = np.full(xx.shape, .02)
    stars = [(30.25, 35.7, .3), (115.4, 84.2, .45), (80.1, 56.3, .22)]
    for x, y, amplitude in stars:
        image += amplitude * np.exp(-((xx-x)**2+(yy-y)**2)/(2*1.8**2))
    image += np.random.default_rng(171).normal(0, .00005, image.shape)
    return image.astype(np.float32), stars


def test_full_structure_detection_and_brightness_order():
    _cuda()
    image, truth = _field()
    result = detect_stars_gpu(image, options={"min_structure_size": 1}, return_maps=True)
    assert len(result["stars"]) == len(truth)
    assert np.all(np.diff(result["flux"]) < 0)
    assert result["stars"].flags.c_contiguous
    for x, y, _ in truth:
        assert np.min(np.linalg.norm(result["xy"] - [x, y], axis=1)) < .12
    assert np.all(result["stars"][:, 10] > 9)  # Extended structures, not just maxima.
    assert np.all(np.isin(result["structure_map"], [0, 1]))


def test_hot_pixels_and_centroid_mask():
    _cuda()
    image, _ = _field()
    image[20, 75] = 1
    options = {"min_structure_size": 1}
    reference = detect_stars_gpu(image, options=options)
    assert len(reference["stars"]) == 3
    mask = np.ones(image.shape, np.uint8)
    x, y = np.floor(reference["xy"][0] + .5).astype(int)
    mask[y, x] = 0
    result = detect_stars_gpu(image, options=options, mask=mask)
    assert len(result["stars"]) == 2
    assert 8 in result["status"]


def test_ic_mode_disables_local_maxima_and_preserves_independent_options():
    _cuda()
    image, _ = _field()
    result = detect_stars_gpu(image, options={
        "min_structure_size": 1, "no_local_maxima_detection": True,
        "allow_clustered_sources": True,
    }, return_maps=True)
    assert len(result["stars"]) == 3
    assert np.count_nonzero(result["local_maxima_map"]) == 0
    assert np.count_nonzero(result["catalog"][:, 19]) == 0


def test_upper_limit_rejects_saturated_source():
    _cuda()
    image, _ = _field()
    result = detect_stars_gpu(image, options={"min_structure_size": 1, "upper_limit": .3})
    assert 6 in result["status"]
    assert np.all(result["stars"][:, 15] <= np.float32(.3))


def test_relative_saturation_uses_gpu_image_maximum():
    _cuda()
    image, _ = _field()
    relative = detect_stars_gpu(image, options={
        "min_structure_size": 1, "upper_limit": .75, "upper_limit_relative": True,
    })
    expected = float(np.float32(.75) * image.max())
    literal = detect_stars_gpu(image, options={"min_structure_size": 1, "upper_limit": expected})
    assert relative["effective_upper_limit"] == expected
    np.testing.assert_array_equal(relative["stars"], literal["stars"])


def test_equal_flux_order_matches_native_nonstable_quicksort():
    _cuda()
    image = np.full((208, 208), .02, np.float32)
    yy, xx = np.indices((9, 9))
    patch = (.2 * np.exp(-((xx-4)**2+(yy-4)**2)/(2*1.5**2))).astype(np.float32)
    for y in (40, 80, 120, 160):
        for x in (40, 80, 120, 160):
            image[y-4:y+5, x-4:x+5] += patch
    result = detect_stars_gpu(image, options={"min_structure_size": 1})
    assert len(result["catalog"]) == len(result["stars"]) == 16
    assert len(np.unique(result["flux"])) == 1
    # Direct native ImageRegistration DLL sorter RVA 0xb1640, 16 equal f32
    # values with original IDs in pos.x. This differs from stable/ID tie order.
    expected = np.array([0, 9, 14, 13, 12, 11, 10, 7, 8, 1, 6, 5, 4, 3, 2, 15])
    np.testing.assert_array_equal(result["sorted_indices"], expected)
    np.testing.assert_array_equal(result["stars"][:, 20], expected)


def test_recorded_native_structure_map_and_catalog():
    _cuda()
    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    if not root:
        pytest.skip("set GLASS_WBPP_PARITY_ROOT for recorded native oracle")
    base = Path(root) / "native_probes/independent_measurement_v1"
    report = base / "native_report.json"
    if not report.exists():
        pytest.skip("recorded native detector oracle is absent")
    native = next(c for c in json.loads(report.read_text())["cases"] if c["name"] == "star_detector")
    result = detect_stars_gpu(np.load(base / "input/noise_moffat4.npy"), return_maps=True)
    np.testing.assert_array_equal(result["structure_map"], np.load(base / "star_detector/structure_map.npy"))
    expected = np.array([
        [s["x"], s["y"], *(s["rect"][k] for k in ("x0", "y0", "x1", "y1")),
         *(s["srect"][k] for k in ("x0", "y0", "x1", "y1")), s["size"], s["flux"], s["bkg"]]
        for s in native["stars"]
    ])
    np.testing.assert_array_equal(result["stars"][:, 2:13], expected[:, 2:13])
    np.testing.assert_array_equal(result["stars"][:, :2], expected[:, :2])


def test_recorded_native_real_frame_structure_and_catalog():
    _cuda()
    from glass.io.xisf_io import read_xisf_data

    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    if not root:
        pytest.skip("set GLASS_WBPP_PARITY_ROOT for recorded native oracle")
    base = Path(root) / "native_probes/independent_real_stars_v1"
    if not (base / "native_report.json").exists():
        pytest.skip("recorded real detector oracle is absent")
    config = json.loads((base / "config.json").read_text())
    native = json.loads((base / "native_report.json").read_text())["cases"][0]
    result = detect_stars_gpu(read_xisf_data(config["cases"][0]["image"]), return_maps=True)
    np.testing.assert_array_equal(result["structure_map"], np.load(base / "native_catalog/structure_map.npy"))
    expected = np.array([
        [s["x"], s["y"], *(s["rect"][k] for k in ("x0", "y0", "x1", "y1")),
         *(s["srect"][k] for k in ("x0", "y0", "x1", "y1")), s["size"], s["flux"], s["bkg"]]
        for s in native["stars"]
    ])
    np.testing.assert_array_equal(result["stars"][:, :13], expected)


@pytest.mark.parametrize("layers", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("crossover", [5, 17])
@pytest.mark.parametrize("fixture", ["independent_gaussian_float_v2", "independent_detector_odd_v1"])
def test_recorded_native_gaussian_arithmetic(layers, crossover, fixture):
    _cuda()
    from glass.io.xisf_io import read_xisf_data

    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    if not root:
        pytest.skip("set GLASS_WBPP_PARITY_ROOT for recorded native oracle")
    base = Path(root) / "native_probes" / fixture
    if not (base / "config.json").exists():
        pytest.skip("recorded native float-kernel Gaussian oracle is absent")
    config = json.loads((base / "config.json").read_text())
    for case in config["cases"]:
        if case["kind"] != "GaussianConvolution":
            continue
        result = detect_stars_gpu(read_xisf_data(case["image"]), options={
            "structure_layers": layers, "min_structure_size": 1,
            "separable_filter_size": crossover,
        }, return_maps=True)
        kernel_size = 1 + (1 << layers)
        branch = "full" if kernel_size < crossover else "separable"
        expected = np.load(base / case["name"] / f"smooth_{kernel_size}_{branch}.npy")
        np.testing.assert_array_equal(result["filtered_structure_image"], np.load(base / case["name"] / "median3.npy"))
        np.testing.assert_array_equal(result["smoothed_background"], expected)


@pytest.mark.parametrize("fixture", ["independent_detector_edges_v1", "independent_detector_odd_v1"])
def test_recorded_native_adversarial_catalogs_and_maps(fixture):
    _cuda()
    from glass.io.xisf_io import read_xisf_data

    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    if not root:
        pytest.skip("set GLASS_WBPP_PARITY_ROOT for recorded native oracle")
    base = Path(root) / "native_probes" / fixture
    if not (base / "config.json").exists():
        pytest.skip("recorded adversarial detector oracle is absent")
    config = json.loads((base / "config.json").read_text())
    report = json.loads((base / "native_report.json").read_text())
    names = {
        "minStructureSize": "min_structure_size", "allowClusteredSources": "allow_clustered_sources",
        "sensitivity": "sensitivity", "structureLayers": "structure_layers",
        "noiseReductionFilterRadius": "noise_reduction_filter_radius",
        "hotPixelFilterRadius": "hot_pixel_filter_radius",
    }
    for case in config["cases"]:
        if case["kind"] != "StarDetector":
            continue
        native = next(c for c in report["cases"] if c["name"] == case["name"])
        options = {names[k]: v for k, v in case["parameters"].items() if k != "fitPSF"}
        image = read_xisf_data(case["image"])
        result = detect_stars_gpu(image, options=options, return_maps=True)
        expected = np.array([
            [s["x"], s["y"], *(s["rect"][k] for k in ("x0", "y0", "x1", "y1")),
             *(s["srect"][k] for k in ("x0", "y0", "x1", "y1")), s["size"], s["flux"], s["bkg"]]
            for s in native["stars"]
        ]).reshape(-1, 13)
        np.testing.assert_array_equal(result["stars"][:, :13], expected, err_msg=case["name"])
        # PCL's public structureMap() intentionally ignores the detection-image
        # denoising radius, while stars() first smooths its private input copy.
        if options.get("noise_reduction_filter_radius", 0):
            result = detect_stars_gpu(image, options={
                **options, "noise_reduction_filter_radius": 0,
            }, return_maps=True)
        np.testing.assert_array_equal(result["structure_map"], np.load(base / case["name"] / "structure_map.npy"), err_msg=case["name"])
