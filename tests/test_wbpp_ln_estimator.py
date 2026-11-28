"""Independent LN stages: native fixtures and bounded mathematical contracts."""

import json
from pathlib import Path

import numpy as np
import pytest

from glass.engine import wbpp_ln_estimator as ln
from glass.engine.wbpp_local_normalization import read_xnml


@pytest.fixture
def gpu():
    try:
        return ln._native()
    except ln.CUDAUnavailableError:
        pytest.skip("independent LN CUDA module/device unavailable")


@pytest.mark.parametrize("requested,expected", [
    (32, 32), (48, 32), (49, 64), (96, 64), (97, 128),
    (160, 128), (161, 192), (1605.5, 1536), (8192, 8192),
])
def test_native_scale_midpoints(requested, expected):
    assert ln.effective_scale(requested) == expected


@pytest.mark.parametrize("invalid", [False, np.nan, np.inf, 31, 8193])
def test_invalid_scale(invalid):
    with pytest.raises(ValueError):
        ln.effective_scale(invalid)


def test_wbpp_candidate_and_final_use_distinct_reference_rejection():
    pre = ln.config_from_wbpp((6422, 9600), reference_integration=True)
    final = ln.config_from_wbpp((6422, 9600))
    assert pre.scale == 1605.5 and final.scale == 1605.5
    assert pre.reference_rejection and not final.reference_rejection
    assert pre.psf_model == "auto"
    assert ln.config_from_wbpp((1024, 1536), {"localNormalizationPsfType": 5}).psf_model == "moffat10"


def test_cpu_fallback_is_not_available(monkeypatch):
    def unavailable():
        raise ln.CUDAUnavailableError("fixture unavailable")
    monkeypatch.setattr(ln, "_backend", unavailable)
    with pytest.raises(ln.CUDAUnavailableError):
        ln.robust_chauvenet_gpu([1, 2, 3])


def test_ln_scientific_failure_type_does_not_swallow_cuda_runtime_errors():
    from types import SimpleNamespace

    class NativeDataError(RuntimeError):
        pass

    native = SimpleNamespace(LNDataError=NativeDataError)

    def data_failure():
        raise NativeDataError("too few background nodes")

    with pytest.raises(ln.LNDataError, match="too few background nodes"):
        ln._background_call(native, data_failure)

    def cuda_failure():
        raise RuntimeError("LN allocation: out of memory")

    with pytest.raises(RuntimeError, match="out of memory") as caught:
        ln._background_call(native, cuda_failure)
    assert not isinstance(caught.value, ln.LNDataError)


@pytest.mark.parametrize("large", [0, 1, 20000])
def test_rcr_retained_interval_and_original_order(gpu, large):
    core = np.linspace(.99, 1.01, 31)
    samples = np.r_[.3, core, 4.0][::-1].copy()
    result = ln.robust_chauvenet_gpu(samples, large_sample_size=large)
    assert (result["retained_begin"], result["retained_end"]) == (1, 32)
    np.testing.assert_array_equal(result["sorted_values"], samples[result["sorted_indices"]])
    assert result["mean"] == pytest.approx(1, abs=2e-15)
    assert result["sigma"] == pytest.approx(np.std(core, ddof=1), rel=3e-15)
    assert result["audit"]["cpu_fallback"] is False


def test_rcr_zero_dispersion_stop_does_not_invent_outlier_rejection(gpu):
    result = ln.robust_chauvenet_gpu([1, 1, 1, 1, 100])
    assert result["mean"] == 1 and result["sigma"] == 0
    assert result["retained_begin"] == 0 and result["retained_end"] == 5


def test_rcr_nonfinite_values_fail_explicitly(gpu):
    with pytest.raises(ValueError, match="finite"):
        ln.robust_chauvenet_gpu([1, np.nan, 2])


def _catalog(n=31):
    x = np.arange(n) * 10 + 20
    y = np.full(n, 50)
    return np.column_stack((x, y, x + .1, y + .1, np.arange(n) + 100.)).astype(np.float64)


def test_registered_pair_direction_and_barycenter_retry(gpu):
    target = _catalog()
    reference = target.copy()
    reference[:, 4] *= 1.5
    direct = ln.estimate_relative_scale_gpu(reference, target, search_tolerance=.5)
    assert direct["valid"] and direct["count"] == len(target)
    assert direct["scale"] == 1.5
    assert direct["matching_coordinates"] == "fitted_center"
    target[:, 0] += 10000
    retry = ln.estimate_relative_scale_gpu(reference, target, search_tolerance=.5)
    assert retry["scale"] == 1.5
    assert retry["fitted_match_count"] == 0
    assert retry["matching_coordinates"] == "barycenter"
    np.testing.assert_array_equal(retry["target_indices"], np.arange(len(target)))


def test_unmatched_catalog_returns_invalid_not_identity(gpu):
    ref = _catalog()
    target = _catalog()
    target[:, :4] += 100000
    result = ln.estimate_relative_scale_gpu(ref, target)
    assert result["valid"] is False
    assert result["count"] == 0


def test_constant_background_model_uses_gpu_and_original_units(gpu):
    if not hasattr(gpu, "ln_build_model"):
        pytest.skip("coefficient builder absent from optional CUDA binary")
    ref = np.full((256, 320), .25, dtype=np.float32)
    target = np.full_like(ref, .125)
    estimate = ln.build_model_from_backgrounds_gpu(ref, target, scale=64, relative_scale=1.5)
    np.testing.assert_array_equal(estimate.model.scaling, np.full((1, 32, 40), 1.5, dtype=np.float32))
    np.testing.assert_array_equal(estimate.model.zero_offset, np.full((1, 32, 40), .0625, dtype=np.float32))
    assert estimate.model.bias[0] == 0 and not estimate.model.has_global_normalization
    assert estimate.audit["producer"] == "glass"


def test_ln_relative_metadata_matches_xnml_decimal_boundary(gpu):
    # Native .16g XNML serialization differs by one Float64 ULP from the
    # unrounded CUDA estimate. The latter still constructs Float32 A/B.
    raw_scale = 1.3698830911422781
    reference = np.full((256, 256), .25, np.float32)
    target = np.full_like(reference, .125)
    estimate = ln.build_model_from_backgrounds_gpu(reference, target, scale=64, relative_scale=raw_scale)
    assert estimate.model.relative_scale_factors.view(np.uint64).tolist() == [0x3FF5EB0A883CCAA2]
    assert estimate.audit["relative_scale"] == raw_scale
    np.testing.assert_array_equal(estimate.model.scaling.view(np.uint32), 0x3FAF5854)
    assert estimate.audit["relative_scale_metadata_encoding"] == "xnml_16_significant_decimal"


@pytest.mark.parametrize("scale", [32, 64, 128, 192])
def test_native_background_to_all_coefficient_bits(gpu, scale):
    if not hasattr(gpu, "ln_build_model"):
        pytest.skip("coefficient builder absent from optional CUDA binary")
    folder = Path("C:/wbpp195_benchmark_20261008/native_probes/independent_ln_geometry_v2") / f"linear_scale_{scale}"
    if not folder.is_dir():
        pytest.skip("independent native LN geometry fixture unavailable")
    reference = np.load(folder / "LN_background_r.npy")
    target = np.load(folder / "LN_background_t.npy")
    truth = read_xnml(next(folder.glob("*.xnml")))
    result = ln.build_model_from_backgrounds_gpu(reference, target, scale=scale, no_scale=True).model
    np.testing.assert_array_equal(result.scaling.view(np.uint32), truth.scaling.view(np.uint32))
    np.testing.assert_array_equal(result.zero_offset.view(np.uint32), truth.zero_offset.view(np.uint32))


def test_model_estimator_rejects_unimplemented_branches_before_running(gpu):
    image = np.full((256, 256), .2, dtype=np.float32)
    with pytest.raises(ln.LNUnsupportedError, match="local PSF"):
        ln.estimate_ln_model_gpu(image, image, config=ln.LNConfig(scale=64, local_scale_corrections=True))


def test_equal_distance_uses_native_quadtree_leaf_traversal(gpu):
    # The first target is NE. With >40 points the native root subdivides and
    # searches the equidistant NW target first; with <=40 it preserves input.
    points = [(1., -1.)]
    points.extend((float(x), float(y)) for x in (-20, -10, 10, 20)
                  for y in np.linspace(-20, 20, 10))
    points.append((-1., -1.))
    xy = np.asarray(points)
    target = np.column_stack((xy, xy, np.full(len(xy), 100.)))
    reference = np.array([[0., 0., 0., 0., 100.]])
    result = ln.estimate_relative_scale_gpu(reference, target, search_tolerance=2)
    assert result["target_indices"].tolist() == [len(target)-1]
    leaf = ln.estimate_relative_scale_gpu(reference, target[[0, -1]], search_tolerance=2)
    assert leaf["target_indices"].tolist() == [0]


@pytest.mark.parametrize("name", ["ties_513x385", "ties_523x387"])
def test_native_ln_process_diagnostic_rounding(gpu, name):
    root = Path("C:/wbpp195_benchmark_20261008/native_probes/independent_ln_apply_ties_v1")
    if not root.is_dir():
        pytest.skip("native LN application tie fixture unavailable")
    from glass.io.xisf_io import read_xisf_data
    config = json.loads((root / "config.json").read_text())
    case = next(c for c in config["cases"] if c["name"] == name)
    image = read_xisf_data(case["target"])
    model = read_xnml(next((root / name).glob("*.xnml")))
    truth = np.load(root / name / "ln_probe_target.npy")
    result = ln.apply_ln_process_gpu(image, model, truncate=False)
    np.testing.assert_array_equal(result.view(np.uint32), truth.view(np.uint32))


def test_ln_process_diagnostic_zero_sentinel_and_truncation(gpu):
    from glass.engine.wbpp_local_normalization import WBPPNormalizationData
    model = WBPPNormalizationData(
        reference_width=256, reference_height=256, scale=64, data_version=2,
        valid=True, scaling=np.full((1, 32, 32), 2, np.float32),
        zero_offset=np.full((1, 32, 32), -.25, np.float32), bias=np.zeros(1),
    )
    image = np.tile(np.asarray([0, .125, .5, 1], np.float32), (256, 64))
    unbounded = ln.apply_ln_process_gpu(image, model, truncate=False)
    bounded = ln.apply_ln_process_gpu(image, model)
    np.testing.assert_array_equal(unbounded[:, 0::4], 0)
    np.testing.assert_array_equal(bounded, np.clip(unbounded, 0, 1))
    assert unbounded[:, 3::4].min() > 1


@pytest.mark.parametrize("name", [
    "negative_truncate0", "negative_truncate1", "positive_truncate0", "positive_truncate1",
])
def test_native_ln_process_range_and_spline_coefficients(gpu, name):
    # Generic equivalent B-spline polynomials changed 146 Float32 outputs in
    # positive_truncate0. Preserve native x/y coefficient arithmetic as well
    # as the row-vector/tail and final affine FMA sequences.
    root = Path("C:/wbpp195_benchmark_20261008/expansion_v2/ln/diagnostic_v1")
    if not (root / "config.json").is_file():
        pytest.skip("native LN process range fixture unavailable")
    from glass.io.xisf_io import read_xisf_data
    case = next(c for c in json.loads((root / "config.json").read_text())["cases"]
                if c["name"] == name)
    raw = read_xisf_data(case["target"])
    model = read_xnml(next((root / name).glob("*.xnml")))
    actual = ln.apply_ln_process_gpu(raw, model, truncate=case["parameters"]["truncate"])
    expected = np.load(root / name / "ln_probe_target.npy")
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_multiscale_featureless_input_is_invalid_not_identity(gpu):
    image = np.full((256, 256), .2, np.float32)
    result = ln.estimate_ln_model_gpu(
        image, image, config=ln.LNConfig(scale=64, method="multiscale", rejection=False,
                                        hot_pixel_filter_radius=0, low_clipping=0, high_clipping=1),
    )
    assert not result.valid
    assert result.reason == "insufficient_multiscale_structure_samples"
    assert result.model.scaling is None and result.model.zero_offset is None


@pytest.mark.parametrize("name", ["affine_clean", "masked_rejection", "varying_gain"])
def test_native_multiscale_model_and_structures(gpu, name):
    root = Path("C:/wbpp195_benchmark_20261008/expansion_v2/ln/multiscale_analysis/native_v2")
    if not root.is_dir():
        pytest.skip("native multiscale LN fixture unavailable")
    from glass.io.xisf_io import read_xisf_data
    case = next(c for c in json.loads((root / "config.json").read_text())["cases"] if c["name"] == name)
    reference, target = read_xisf_data(case["reference"]), read_xisf_data(case["target"])
    p = case["parameters"]
    options = ln.LNConfig(
        scale=p["scale"], method="multiscale", rejection=p["rejection"],
        reference_rejection=p["referenceRejection"], hot_pixel_filter_radius=p["hotPixelFilterRadius"],
        noise_reduction_filter_radius=p["noiseReductionFilterRadius"],
        low_clipping=p["lowClippingLevel"], high_clipping=p["highClippingLevel"],
        saturation_threshold=p["saturationThreshold"], saturation_relative=p["saturationRelative"],
    )
    result = ln.estimate_ln_model_gpu(reference, target, config=options, return_maps=True)
    expected = read_xnml(root / name / (Path(case["target"]).stem + ".xnml"))
    assert result.valid
    np.testing.assert_array_equal(result.model.scaling.view(np.uint32), expected.scaling.view(np.uint32))
    np.testing.assert_array_equal(result.model.zero_offset.view(np.uint32), expected.zero_offset.view(np.uint32))
    np.testing.assert_array_equal(result.model.relative_scale_factors.view(np.uint64),
                                  expected.relative_scale_factors.view(np.uint64))
    for side, letter in (("reference", "r"), ("target", "t")):
        expected_map = (np.load(root / name / f"LN_structures_{letter}.npy") != 0).astype(np.uint8)*255
        np.testing.assert_array_equal(result.audit["maps"][side + "_structure"], expected_map)


def test_no_scale_end_to_end_self_model(gpu):
    if not hasattr(gpu, "ln_reference_background"):
        pytest.skip("complete background estimator absent from optional CUDA binary")
    image = np.full((256, 256), .2, dtype=np.float32)
    config = ln.LNConfig(scale=64, no_scale=True, rejection=False, hot_pixel_filter_radius=0)
    state = ln.prepare_ln_reference_gpu(image, config=config)
    result = ln.estimate_ln_model_gpu(image, image, reference_state=state)
    assert result.valid and result.audit["input_background_provenance"] == "self_generated_cuda"
    np.testing.assert_array_equal(result.model.scaling, 1)
    np.testing.assert_array_equal(result.model.zero_offset, 0)
    assert result.model.relative_scale_factors is None
    changed = image.copy()
    changed[0, 0] += .001
    with pytest.raises(ValueError, match="content"):
        ln.estimate_ln_model_gpu(changed, image, reference_state=state)


def test_independent_psf_background_and_model_native_fixture(gpu):
    """Only raw pixels enter production; native model is read after estimation."""
    from glass.io.xisf_io import read_xisf_data

    folder = Path("C:/wbpp195_benchmark_20261008/native_probes/independent_ln_fields_v1")
    if not (folder / "psf_no_reject/target.xnml").is_file():
        pytest.skip("independent native PSF LN fixture unavailable")
    reference = read_xisf_data(folder / "input/reference.xisf").squeeze()
    target = read_xisf_data(folder / "input/target.xisf").squeeze()
    config = ln.LNConfig(scale=64, rejection=False, hot_pixel_filter_radius=0,
                         low_clipping=0, high_clipping=1)
    result = ln.estimate_ln_model_gpu(reference, target, config=config)
    truth = read_xnml(folder / "psf_no_reject/target.xnml")
    assert result.valid
    assert result.audit["psf_input"] == "self_detected_and_fitted"
    assert result.audit["input_background_provenance"] == "self_generated_cuda"
    assert result.audit["relative_scale_estimate"]["count"] > 16
    np.testing.assert_array_equal(result.model.scaling.view(np.uint32), truth.scaling.view(np.uint32))
    np.testing.assert_array_equal(result.model.zero_offset.view(np.uint32), truth.zero_offset.view(np.uint32))


@pytest.mark.parametrize("name", ["reference_artifact", "target_clean", "target_matching", "target_outlier"])
def test_ln_private_wavelet_layer_native_fixture(gpu, name):
    from glass.io.xisf_io import read_xisf_data

    folder = Path("C:/wbpp195_benchmark_20261008/native_probes/independent_ln_wavelet_v1")
    if not hasattr(gpu, "ln_wavelet_detail") or not (folder / "config.json").is_file():
        pytest.skip("LN wavelet diagnostic or native fixture unavailable")
    case = next(case for case in json.loads((folder / "config.json").read_text())['cases']
                if case["name"] == name)
    result = gpu.ln_wavelet_detail(read_xisf_data(case["image"]).squeeze())
    truth = np.load(folder / name / "layer_1.npy").squeeze()
    np.testing.assert_array_equal(result.view(np.uint32), truth.view(np.uint32))


def test_sparse_valid_support_repairs_beyond_normalized_radius_ten(gpu):
    image = np.zeros((385, 513), dtype=np.float32)
    image[:32, :32] = .25
    result = gpu.ln_clip_fill(image, 0, 1, 8, False)
    assert result["valid_nodes"] == 16
    np.testing.assert_array_equal(result["image"], np.full_like(image, .25))


@pytest.mark.parametrize("reference_failure", [True, False])
def test_insufficient_ln_background_nodes_are_scientific_failures(gpu, reference_failure):
    if not hasattr(gpu, "LNDataError"):
        pytest.skip("typed LN scientific failures require the updated CUDA module")
    options = ln.LNConfig(scale=64, no_scale=True, rejection=False, hot_pixel_filter_radius=0)
    empty = np.zeros((256, 256), np.float32)
    if reference_failure:
        with pytest.raises(ln.LNDataError, match="16 valid background nodes"):
            ln.prepare_ln_reference_gpu(empty, config=options)
    else:
        reference = np.full_like(empty, .2)
        state = ln.prepare_ln_reference_gpu(reference, config=options)
        with pytest.raises(ln.LNDataError, match="16 valid background nodes"):
            ln.estimate_ln_model_gpu(reference, empty, reference_state=state)


@pytest.mark.parametrize("values,expected", [
    ([0, 1, -.1, 1.1, .1, .2, .3, .4, .5], float(np.float32(.3))),
    ([0, 1, -.1, 1.1, .1, .2, .3, .4, 0], (float(np.float32(.2)) + float(np.float32(.3))) / 2),
    ([0, 1, -1, 2, 0, 1, 0, 1, 0], 0),
])
def test_global_median_strict_range_on_gpu(gpu, values, expected):
    if not hasattr(gpu, "ln_range_median"):
        pytest.skip("LN range median CUDA primitive unavailable")
    image = np.asarray(values, dtype=np.float32).reshape(3, 3)
    assert gpu.ln_range_median(image) == expected


@pytest.mark.parametrize("suite,name", [
    ("independent_ln_fields_v1", "clipped_no_scale"),
    ("independent_ln_fields_v1", "clipped_delta16"),
    ("independent_ln_fields_v1", "clipped_delta64"),
    ("independent_ln_fields_v1", "rejected"),
    ("independent_ln_fields_v1", "rejected_ref_off"),
    ("independent_ln_rejection_v3", "clean"),
    ("independent_ln_rejection_v3", "matching"),
    ("independent_ln_rejection_v3", "outlier"),
    ("independent_ln_rejection_v3", "disabled"),
])
def test_independent_fill_rejection_and_model_native_fixture(gpu, suite, name):
    from glass.io.xisf_io import read_xisf_data

    folder = Path("C:/wbpp195_benchmark_20261008/native_probes") / suite
    if not (folder / "config.json").is_file():
        pytest.skip("independent native LN rejection fixture unavailable")
    case = next(case for case in json.loads((folder / "config.json").read_text())['cases']
                if case["name"] == name)
    parameters = case["parameters"]
    config = ln.LNConfig(scale=64, no_scale=True, rejection=parameters["rejection"],
                         reference_rejection=parameters.get("referenceRejection", False),
                         hot_pixel_filter_radius=0, low_clipping=0, high_clipping=1,
                         background_sampling_delta=parameters.get("backgroundSamplingDelta", 32))
    reference = read_xisf_data(case["reference"]).squeeze()
    target = read_xisf_data(case["target"]).squeeze()
    result = ln.estimate_ln_model_gpu(reference, target, config=config, return_maps=True)
    truth = read_xnml(folder / name / (Path(case["target"]).stem + ".xnml"))
    assert result.valid
    np.testing.assert_array_equal(result.model.scaling.view(np.uint32), truth.scaling.view(np.uint32))
    np.testing.assert_array_equal(result.model.zero_offset.view(np.uint32), truth.zero_offset.view(np.uint32))
    for side, letter in (("reference", "r"), ("target", "t")):
        mask_path = folder / name / f"LN_rmap_{letter}.npy"
        if mask_path.is_file():
            expected = np.load(mask_path).squeeze().astype(np.uint8)
            np.testing.assert_array_equal(result.audit["maps"][f"{side}_rejection"], expected)


@pytest.mark.parametrize("name", ["hot2_ref_off", "hot2_ref_on", "hot1_noise1", "hot2_noise2", "hot3_noise0"])
def test_native_filter_backgrounds_and_coefficients(gpu, name):
    from glass.io.xisf_io import read_xisf_data
    folder = Path("C:/wbpp195_benchmark_20261008/native_probes/independent_ln_default_filters_v1")
    if not (folder / "config.json").is_file():
        pytest.skip("independent native LN filter fixture unavailable")
    case = next(row for row in json.loads((folder / "config.json").read_text())["cases"] if row["name"] == name)
    fields = {
        "scale": "scale", "noScale": "no_scale", "rejection": "rejection",
        "referenceRejection": "reference_rejection", "referenceThreshold": "reference_threshold",
        "targetThreshold": "target_threshold", "hotPixelFilterRadius": "hot_pixel_filter_radius",
        "noiseReductionFilterRadius": "noise_reduction_filter_radius",
        "lowClippingLevel": "low_clipping", "highClippingLevel": "high_clipping",
        "backgroundSamplingDelta": "background_sampling_delta", "modelScalingFactor": "model_scaling_factor",
    }
    config = ln.LNConfig(**{fields[key]: value for key, value in case["parameters"].items()})
    reference, target = (read_xisf_data(case[key]).squeeze() for key in ("reference", "target"))
    result = ln.estimate_ln_model_gpu(reference, target, config=config, return_maps=True)
    expected = read_xnml(folder / name / (Path(case["target"]).stem + ".xnml"))
    assert result.valid
    for field in ("scaling", "zero_offset"):
        np.testing.assert_array_equal(getattr(result.model, field).view("u4"), getattr(expected, field).view("u4"))
    for side, letter, raw in (("reference", "r", reference), ("target", "t", target)):
        expected = np.load(folder / name / f"LN_background_{letter}.npy").squeeze()
        # Native diagnostic exports replace rejected-reference/original-zero
        # target pixels with zero; those positions do not expose background data.
        visible = expected != 0 if side == "reference" else raw != 0
        actual = result.audit["maps"][f"{side}_background"]
        np.testing.assert_array_equal(actual.view("u4")[visible], expected.view("u4")[visible])
