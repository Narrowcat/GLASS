"""Independent numerical contracts; native measurements are oracle fixtures only."""
from __future__ import annotations

import numpy as np
import pytest

from glass.engine import wbpp_measurement_gpu as measurement


@pytest.fixture
def gpu():
    try:
        return measurement._native()
    except (RuntimeError, ImportError) as error:
        pytest.skip(str(error))


def _sn_pairwise(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return 0.
    distances = np.sort(np.abs(values[:, None] - values[None, :]), axis=1)[:, n//2]
    coefficient = (0, 0, .743, 1.851, .954, 1.351, .993, 1.198, 1.005, 1.131)[n] if n < 10 else n/(n-.9) if n % 2 else 1
    return coefficient * np.sort(distances)[(n+1)//2-1]


@pytest.mark.parametrize("values", [[], [1], [0, 1], [1, 2, 100], [2, 2, 2, 10],
                                    [1, 1, 1, 5, 6, 20, 30], list(range(10)), list(range(11))])
def test_sn_finite_sample_and_ties(gpu, values):
    assert measurement.robust_sn_gpu(values) == pytest.approx(_sn_pairwise(values), abs=0, rel=1e-15)


def test_sn_matches_pairwise_random_asymmetric_distributions(gpu):
    rng = np.random.default_rng(9812)
    for n in (9, 16, 31, 120):
        values = rng.lognormal(0, 2, n)
        assert measurement.robust_sn_gpu(values) == pytest.approx(_sn_pairwise(values), abs=0, rel=1e-14)


def test_vector_statistics_are_not_snr_proxy(gpu):
    samples = np.array([.1, .13, .09, .16, .17, 3.2], dtype=float)
    actual = measurement.vector_statistics_gpu(samples)
    assert actual["median"] == np.median(samples)
    assert actual["mad"] == np.median(np.abs(samples-np.median(samples)))
    assert actual["stddev"] == pytest.approx(np.std(samples, ddof=1), rel=2e-15)
    assert actual["sum"] == pytest.approx(float(np.sum(samples)), rel=2e-15)


def test_nonfinite_statistics_rejected_on_gpu(gpu):
    with pytest.raises(ValueError, match="finite"):
        measurement.vector_statistics_gpu([1, float("nan")])


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -.01, 1.01])
def test_normalized_pixel_contract_on_gpu(gpu, value):
    image = np.full((32, 32), .1, dtype=np.float32)
    image[5, 7] = value
    with pytest.raises(ValueError, match="finite and normalized"):
        measurement.background_statistics_gpu(image, background=False)


def test_constant_image_noise_is_zero(gpu):
    actual = measurement.background_statistics_gpu(np.full((256, 256), .125, np.float32))
    assert actual["noise"] == 0
    assert actual["noiseScaleLow"] == actual["noiseScaleHigh"] == 0
    assert actual["MStar"] == actual["NStar"] == 0
    assert actual["audit"]["pixel_statistics_backend"] == "cuda"


def test_basic_image_stats_include_zero_and_saturation(gpu):
    image = np.resize(np.array([0, 0, .25, .5, 1], np.float32), (32, 40))
    actual = measurement.background_statistics_gpu(image, background=False)
    assert actual["median"] == .25
    assert actual["mean"] == .35
    assert actual["MAD"] == .25


def test_small_image_mmt_collapses_as_native(gpu):
    image = np.random.default_rng(284).uniform(.02, .03, (192, 256)).astype(np.float32)
    actual = measurement.background_statistics_gpu(image)
    assert actual["MStar"] == actual["NStar"] == actual["residualCount"] == 0


def test_zero_border_fewer_than_sixteen_nodes_is_supported(gpu):
    image = np.full((64, 64), .125, np.float32)
    image[:, :4] = 0
    actual = measurement.background_statistics_gpu(image, scale=32)
    assert actual["MStar"] >= 0
    assert actual["NStar"] >= 0


@pytest.mark.parametrize("parameters", [{"max_stars": True}, {"background_scale": 333},
                                        {"noise_algorithm": "snr"}, {"trimming_factor": 2},
                                        {"native_cache": "not-allowed"}, {"psf_growth": float("nan")},
                                        {"ss_psf_model": "auto"}, {"psf_model": "unknown"}])
def test_reject_unsupported_parameters_before_gpu(parameters):
    with pytest.raises(ValueError):
        measurement._parameters(parameters)


def test_wbpp_sa_controls_do_not_modify_ss_detection():
    config = measurement.config_from_wbpp({"structureLayers": 7, "sensitivity": .8,
                                           "pedestal": 50}, pedestal_dn=1)
    assert config.ic_detector_options is None
    assert config.ss_detector_options is None
    assert config.pedestal_dn == 1


def test_wbpp_adapter_rejects_unknown_controls():
    with pytest.raises(ValueError):
        measurement.config_from_wbpp({"unrecognizedControl": True})


def test_no_usable_psfs_is_a_typed_frame_failure():
    with pytest.raises(measurement.MeasurementError) as caught:
        measurement._signal_metrics({"valid": np.array([False]), "signal": np.array([0.])}, {}, 1.)
    assert caught.value.code == "measurement_failed"


def test_pedestal_location_uses_native_single_rounding(gpu):
    # Real F000077: division and separate multiply/subtract each differ from
    # this native descriptor. The binary uses vfnmadd213sd at RVA 0x15132.
    assert measurement.pedestal_corrected_median(.0028384989127516747, 126) == .0009158621537679255


def _native_oracle_image():
    """Recreate the exact Float32 source measured by native build 1706."""
    sources = [
        (36.3, 35.8, .25, 2.8, 2.3, .1), (88.7, 43.2, .38, 3.1, 2.2, .5),
        (143.2, 31.7, .16, 2.5, 2., 1.), (211.5, 48.8, .29, 3., 2.6, -.4),
        (48.7, 117.3, .33, 3.5, 2.7, .8), (111.6, 134.8, .2, 2.9, 2.2, -.7),
        (181.2, 119.4, .4, 3.6, 2.9, .2), (219.3, 164.2, .23, 3., 2.5, .4),
    ]
    yy, xx = np.mgrid[:192, :256].astype(float)
    xx += .5
    yy += .5
    image = .025 + .000004*xx + .000003*yy
    image += np.random.default_rng(8675309).normal(0, .0005, image.shape)
    for cx, cy, amplitude, sx, sy, theta in sources:
        u = (xx-cx)*np.cos(theta)+(yy-cy)*np.sin(theta)
        v = -(xx-cx)*np.sin(theta)+(yy-cy)*np.cos(theta)
        image += amplitude*(1+(u/sx)**2+(v/sy)**2)**-4
    return image.astype(np.float32)


def test_native_1706_image_statistics_oracle(gpu):
    # Actual PixInsight ImageStats + SubframeSelector process output, captured
    # independently before running this implementation. No native runtime is
    # needed by this test, and the fixture is generated from its source recipe.
    actual = measurement.background_statistics_gpu(_native_oracle_image())
    assert actual["median"] == .025819099508225918
    assert actual["MAD"] == .00041828863322734833
    assert actual["ssMedian"] == .025819099508225918
    assert actual["ssMedianMeanDev"] == .0008410753758896267
    assert actual["stdDev"] == .007116698925377433
    assert actual["noiseKSigma"] == .0004980128775436041
    assert actual["noise"] == .000505055086366252
    assert actual["noiseFraction"] == 30900/49152
    assert actual["MStar"] == actual["NStar"] == 0


def test_native_1706_ic_noise_oracle(gpu):
    # IC's normalized rounded 25-tap kernel and reciprocal correction are
    # distinct from Image.noiseMRS, despite both processes calling it MRS.
    actual = measurement.background_statistics_gpu(_native_oracle_image(),
        noise_convolution="nonseparable_rounded_fma", ic_arithmetic=True)
    assert actual["noise"] == .0005050550890894154
    assert actual["noiseFraction"] == 30900/49152
    assert actual["noiseScaleLow"] == .00032159140052675513
    assert actual["noiseScaleHigh"] == .0004591570691685459


def test_native_1706_ic_ksigma_oracle(gpu):
    actual = measurement.background_statistics_gpu(_native_oracle_image(),
        noise_algorithm="ksigma", noise_convolution="nonseparable_rounded_fma", ic_arithmetic=True)
    assert actual["noise"] == .0004980129373637586
    assert actual["noiseFraction"] == .98577880859375
    assert actual["noiseAlgorithm"] == "K-Sigma"


def test_nstar_fraction_is_unity_even_when_tiny_background_collapses(gpu):
    actual = measurement.background_statistics_gpu(_native_oracle_image(), noise_algorithm="nstar")
    assert actual["noise"] == 0
    assert actual["noiseFraction"] == 1
    assert actual["noiseAlgorithm"] == "N-star"


@pytest.mark.parametrize("parameters", [{"max_stars": 10}, {"noise_algorithm": "ksigma"},
                                        {"ic_detector_options": {"noise_layers": 0}}])
def test_standalone_ss_rejects_ignored_ic_controls(parameters):
    with pytest.raises(ValueError, match="configures IC"):
        measurement.measure_calibrated_frame_gpu(np.zeros((1, 1)), "raw",
            parameters=parameters, inherited_ic_metadata=False)


def test_metadata_inheritance_is_explicit_boolean():
    with pytest.raises(ValueError, match="inherited_ic_metadata must be boolean"):
        measurement.measure_calibrated_frame_gpu(np.zeros((1, 1)), "raw", inherited_ic_metadata=1)


def test_native_1706_standalone_ss_oracle(gpu):
    result = measurement.measure_calibrated_frame_gpu(_native_oracle_image(), "synthetic",
        inherited_ic_metadata=False)
    assert result["ic"] is None
    assert result["catalogs"]["ic"] is None
    assert result["audit"]["ss_signal_source"] == "standalone_ss_recomputation"
    assert result["audit"]["signal_detector_options"]["noise_layers"] == 0
    expected = {
        "FWHM": 2.2990381204630443, "eccentricity": .6001735461117839,
        "SNR": 2.389707710862191, "median": .025819099508225918,
        "mad": .0008410753758896267, "noise": .000505055086366252,
        "noiseFraction": .628662109375, "numberOfStars": 7,
        "starResidual": .0003854231878473245,
        "FWHMMeanDev": .08608028511636823, "eccentricityMeanDev": .03477498489742044,
        "starResidualMeanDev": .000003534252275005448,
        "PSFTotalFlux": 16.45079840908825, "PSFTotalPowerFlux": 44.335830807123905,
        "PSFTotalMeanFlux": .8354623686258296, "PSFTotalMeanPowerFlux": .10512672028671335,
        "PSFCount": 7, "PSFSNR": .00002799709581521993, "MStar": 0, "NStar": 0,
    }
    for name, value in expected.items():
        assert result["ss"][name] == value, name
    assert result["ss"]["PSFSignalWeight"] is None
    assert result["ss"]["signal_weight_error"] == "zero_background_or_noise"


def test_morphology_axes_validation():
    for sx, sy in (([1], [2]), ([0], [0]), ([1], [float("nan")]), ([[1]], [[1]])):
        with pytest.raises(ValueError):
            measurement.morphology_vectors_gpu(sx, sy)


def test_ic_metadata_survives_later_pixel_processing(gpu):
    image = _native_oracle_image()
    ic = measurement.measure_ic_frame_gpu(image, "source")
    processed = (image * np.float32(1.25)).astype(np.float32)
    ss = measurement.measure_calibrated_frame_gpu(processed, "source", inherited_metadata=ic)
    assert ss["ic"] == ic["ic"]
    for name in ("noise", "PSFSNR", "PSFTotalFlux", "MStar", "NStar"):
        assert ss["ss"][name] == ic["ic"][name]
    assert ss["ss"]["median"] != ic["statistics"]["ssMedian"]
    assert ss["audit"]["ic_metadata_inherited_from_prior_stage"] is True
    assert ss["audit"]["signal_weight_and_ss_summary_backend"] == "cuda"


def test_inherited_metadata_cannot_relabel_a_native_or_other_frame_document():
    for document in ({"frame_id": "wrong", "audit": {"producer": "glass", "native_measurements_imported": False}, "ic": {}},
                     {"frame_id": "source", "audit": {"producer": "pixinsight", "native_measurements_imported": True}, "ic": {}}):
        with pytest.raises(ValueError, match="independently computed"):
            measurement.measure_calibrated_frame_gpu(np.ones((1, 1)), "source", inherited_metadata=document)


@pytest.mark.parametrize("parameters", [{"noise_algorithm": "magic"}, {"psf_structure_layers": True},
                                        {"mrs_min_data_fraction": .5}, {"ignore_noise_metadata": "yes"},
                                        {"psf_model": "bad"}, {"source_native_cache": "foo"}])
def test_integration_measurement_controls_are_explicit(parameters):
    with pytest.raises(ValueError):
        measurement.integration_measurement_parameters(parameters)


def test_registered_measurement_rejects_missing_scale_before_cuda():
    with pytest.raises(ValueError, match="relative_scale"):
        measurement.measure_integration_frame_gpu(np.zeros((1, 1)), "frame", weighting="PSFScaleSNR")


def test_current_ii_weight_formula_binary_oracles(gpu):
    # Current DLL operands are Double; PSFScaleSNR squares two independent
    # reciprocals. This deliberately differs from sequential 1/s/s/noise/noise.
    scale, noise = .938471923721, .0004618524599229366
    out = gpu.measurement_integration_weights(24.313280584612073, .03629244144762209,
        noise, .0003129879478365183, .00045307749388092804,
        .00024068684398558177, .00029657511913291684, scale)
    expected_scale = ((1/scale)*(1/scale))*((1/noise)*(1/noise))
    assert out[3] == expected_scale
    zero_side = gpu.measurement_integration_weights(1., 1., .1, .1, .1, 0., .3, 1.)
    assert zero_side[2] == (.3/.1)**2


@pytest.mark.parametrize("count,pixels,ii_accept,ss_accept", [
    (99, 10001, False, False), (100, 10001, True, False),
    (101, 10001, True, True), (491, 49152, True, False),
    (167772, 16777217, True, False), (21474836, 2147483647, True, False),
])
def test_current_ii_mrs_integer_threshold_binary_oracle(gpu, count, pixels, ii_accept, ss_accept):
    # Current II RVAs 6b2939/6b2955/6b297f/6b298b: convert pixel count
    # to Float32, multiply Float32 fraction, truncate to integer, compare >=.
    # IC/SS's ratio test has a different result exactly at these boundaries.
    assert gpu.measurement_mrs_accept(count, pixels, True) is ii_accept
    assert gpu.measurement_mrs_accept(count, pixels, False) is ss_accept


def test_final_diagnostics_report_actual_fallback_without_requiring_psfs(gpu):
    actual = measurement.evaluate_integration_image_gpu(np.full((256, 256), .125, np.float32))
    assert actual["context"] == "ImageIntegration_final_diagnostics"
    assert actual["metrics"]["noiseAlgorithm"] == "K-Sigma"
    assert actual["metrics"]["noise"] == 0
    assert actual["metrics"]["PSFCount"] == 0
    assert actual["weight"]["value"] is None


def test_default_xisf_reader_repair_is_not_numpy_clip(gpu):
    source = np.array([[-.2, 1.3, np.nan, np.inf, -np.inf, -0., 0., 1.]], np.float32)
    original_bits = source.view(np.uint32).copy()
    actual = measurement.normalize_xisf_input_gpu(source)
    expected = np.array([[0, 1, 0, 0, 0, 0, 0, 1]], np.float32)
    assert np.array_equal(actual.view(np.uint32), expected.view(np.uint32))
    assert np.array_equal(source.view(np.uint32), original_bits)
    # Positive subnormal samples are preserved, not flushed to zero.
    tiny = np.array([[1, 0x007fffff]], np.uint32).view(np.float32)
    assert np.array_equal(measurement.normalize_xisf_input_gpu(tiny).view(np.uint32), tiny.view(np.uint32))


@pytest.mark.parametrize("shape", [(4096, 4096), (6422, 9600)])
def test_xisf_reader_initializes_all_pixels_above_capped_launch(gpu, shape):
    # The launch caps at 65535*256 samples; both shapes cross that boundary.
    # Include repair/rounding cases throughout the tail, not only the prefix.
    source_pattern = np.array([0, 0x80000000, 0x7F800000, 0xFF800000,
                              0x7FC00123, 0xBF800000, 0x40000000,
                              0x00000001, 0x007FFFFF, 0x3EAAAAAB], np.uint32)
    expected_pattern = np.array([0, 0, 0, 0, 0, 0, 0x3F800000,
                                0x00000001, 0x007FFFFF, 0x3EAAAAAB], np.uint32)
    bits = np.resize(source_pattern, shape)
    source = bits.view(np.float32)
    original_bits = bits.copy()
    expected = np.resize(expected_pattern, shape)
    actual = measurement.normalize_xisf_input_gpu(source)
    np.testing.assert_array_equal(actual.view(np.uint32), expected)
    np.testing.assert_array_equal(source.view(np.uint32), original_bits)
    context = gpu.create_job_transfer_context(pinned_slot_bytes=1024**2)
    tensor = output = None
    try:
        tensor = context.upload(source)
        output = measurement.normalize_xisf_device_gpu(tensor)
        actual = context.download(output)
        np.testing.assert_array_equal(actual.view(np.uint32), expected)
        np.testing.assert_array_equal(context.download(tensor).view(np.uint32), original_bits)
    finally:
        tensor = output = None
        context.close()


def _xisf_boundary_images():
    dirty = _native_oracle_image()
    dirty[0, :6] = [-.2, 1.3, np.nan, np.inf, -np.inf, -0.]
    clean = dirty.copy()
    clean[0, :6] = [0, 1, 0, 0, 0, 0]
    return dirty, clean


def test_ss_file_read_repair_preserves_original_ic_metadata(gpu):
    ic = measurement.measure_ic_frame_gpu(_native_oracle_image(), "source")
    dirty, clean = _xisf_boundary_images()
    actual = measurement.measure_calibrated_frame_gpu(dirty, "source",
        inherited_metadata=ic, input_is_xisf=True)
    expected = measurement.measure_calibrated_frame_gpu(clean, "source", inherited_metadata=ic)
    assert actual["ss"] == expected["ss"]
    assert actual["ic"] == ic["ic"]
    assert actual["audit"]["input_reader_normalization"] == "xisf_default_cuda"


def test_ii_file_read_repair_precedes_signal_noise_measurements(gpu):
    dirty, clean = _xisf_boundary_images()
    actual = measurement.measure_integration_frame_gpu(dirty, "source", weighting="SNREstimate",
        input_is_xisf=True)
    expected = measurement.measure_integration_frame_gpu(clean, "source", weighting="SNREstimate")
    assert actual["metrics"] == expected["metrics"]
    assert actual["audit"]["input_reader_normalization"] == "xisf_default_cuda"


def test_process_internal_ic_pixels_do_not_implicitly_apply_file_reader(gpu):
    dirty, _ = _xisf_boundary_images()
    with pytest.raises(ValueError, match="finite and normalized"):
        measurement.measure_ic_frame_gpu(dirty, "source")


@pytest.mark.parametrize("trimming", [0., .1, 1.])
def test_required_ss_statistics_are_exact_full_packet_subset(gpu, trimming):
    if not getattr(gpu, "cuda_measurement_subframe_statistics", False):
        pytest.skip("required SS device statistics extension unavailable")
    image = np.random.default_rng(98351).uniform(.01, .3, (96, 129)).astype(np.float32)
    image[::5, ::7] = 0.; image[::9, ::13] = 1.
    context = gpu.create_job_transfer_context(pinned_slot_bytes=4096)
    device = context.upload(image)
    before = context.info()
    full = measurement.background_statistics_device_gpu(device, trimming_factor=trimming)
    lean = measurement.subframe_statistics_device_gpu(device, trimming_factor=trimming)
    a = np.array([full[k] for k in measurement.STAT_COLUMNS[19:]], np.float64)
    b = np.array([lean[k] for k in measurement.STAT_COLUMNS[19:]], np.float64)
    assert a.tobytes() == b.tobytes()
    assert lean["audit"]["device_workspace"]["live_bytes_after_call"] == 0
    assert context.info()["live_device_bytes"] == before["live_device_bytes"]
    with pytest.raises(RuntimeError, match="measurement_workspace_budget_exceeded"):
        measurement.subframe_statistics_device_gpu(device, workspace_limit_bytes=1)
    assert context.info()["live_device_bytes"] == before["live_device_bytes"]
    recovered = measurement.subframe_statistics_device_gpu(device, trimming_factor=trimming)
    assert np.array([recovered[k] for k in measurement.STAT_COLUMNS[19:]], np.float64).tobytes() == b.tobytes()
    del device
    context.close()
    assert all(context.info()[k] == 0 for k in ("live_tensors", "live_device_bytes", "live_events", "leaked_device_bytes", "pinned_bytes"))


@pytest.mark.parametrize("kind", ["holes", "constant", "zeros"])
def test_background_geometry_and_component_sums_preserve_preport_packet(gpu, kind):
    import json
    from pathlib import Path
    reference = json.loads((Path(__file__).parent/"fixtures/wbpp_measurement_geometry_legacy.json").read_text(encoding="utf-8"))
    yy, xx = np.mgrid[:513, :512]
    image = np.asarray(.05 + ((xx%37)+(yy%29))*2.**-18, np.float32)
    if kind == "holes":
        image[:33] = 0; image[-31:] = 0; image[:, :33] = 0; image[:, -31:] = 0
        image[128:192, 160:224] = 0; image[::19, ::17] = 1
    elif kind == "constant":
        image.fill(.125)
    else:
        image.fill(0)
    actual = measurement.background_statistics_gpu(image)
    values = np.array([actual[k] for k in reference["columns"]], np.float64)
    assert [f"{int(v):016x}" for v in values.view(np.uint64)] == reference["bits"][kind]
