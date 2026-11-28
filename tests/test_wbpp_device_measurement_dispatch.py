"""CPU-only transport contract checks: fake tensors forbid array conversion."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from glass.engine import wbpp_measurement_gpu as measurement
from glass.engine import wbpp_psf as psf
from glass.engine import wbpp_star_detector as detector


class DeviceTensorSentinel:
    def __init__(self, shape=(8, 8), dtype=np.float32, label="input"):
        self.shape, self.dtype, self.label = shape, np.dtype(dtype), label
        self.nbytes, self.device_id = int(np.prod(shape)) * self.dtype.itemsize, 0

    def __array__(self, *args, **kwargs):
        raise AssertionError("A device image was implicitly materialized on CPU")


@pytest.fixture
def fake_native(monkeypatch):
    calls = []
    workspace = {"limit_bytes": 2**30, "peak_bytes": 2048, "live_bytes_after_call": 0,
                 "allocations": 3, "h2d_bytes": 96, "d2h_bytes": 32, "d2d_bytes": 0,
                 "unclassified_default_copy_bytes": 0}
    native = SimpleNamespace(DeviceTensor=DeviceTensorSentinel, cuda_measurement_statistics=True,
        cuda_measurement_device_inputs=True, cuda_star_detector_device_inputs=True,
        cuda_psf_fitting=True, cuda_psf_cooperative=True, cuda_psf_device_inputs=True,
        cuda_sa_psf_device_inputs=True)

    def packet(name, image, value, args, kwargs):
        calls.append((name, image, args, kwargs))
        if kwargs.get("workspace_limit_bytes") == 1:
            raise RuntimeError("measurement_workspace_budget_exceeded")
        return {"values": value, "workspace": dict(workspace)}

    stats = np.ones(len(measurement.STAT_COLUMNS), dtype=np.float64) * .1
    stats[measurement.STAT_COLUMNS.index("mrsLayers")] = 4
    stats[measurement.STAT_COLUMNS.index("residualCount")] = 12
    native.measurement_statistics_device = lambda image, *args, **kwargs: packet("statistics_device", image, stats.copy(), args, kwargs)
    native.cuda_measurement_subframe_statistics = True
    native.measurement_subframe_statistics_device = lambda image, *args, **kwargs: packet("subframe_statistics_device", image, stats[19:].copy(), args, kwargs)
    def normalize(image):
        calls.append(("normalize_device", image, (), {}))
        return DeviceTensorSentinel(image.shape, label="reader-normalized")
    native.measurement_normalize_xisf_device = normalize

    stars = np.zeros((2, 24), dtype=np.float64)
    stars[:, :6] = [[2, 2, 0, 0, 4, 4], [5, 5, 3, 3, 7, 7]]
    def detect_device(image, options, mask, return_maps, **kwargs):
        packet("detector_device", image, None, (options.copy(), mask, return_maps), kwargs)
        return {"stars": stars.copy(), "catalog": stars.copy(), "status": np.zeros(2, dtype=np.int32),
                "valid": np.ones(2, dtype=bool), "sorted_indices": np.arange(2), "min_star_size": 1,
                "structure_median": .02, "threshold": .01, "noise": .001, "effective_upper_limit": 1.,
                "candidate_batch_size": 2, "candidate_batch_count": 1, "candidate_workspace_bytes": 1024,
                "device_workspace": dict(workspace)}
    native.detect_stars_device = detect_device

    records = np.zeros((2, len(psf.PSF_COLUMNS)), dtype=np.float64)
    for name, value in (("sx", 2.), ("sy", 1.), ("signal", 1.), ("fwtmx", 2.), ("fwtmy", 2.), ("mad", .01)):
        records[:, psf.PSF_COLUMNS.index(name)] = value
    def fit_device(image, catalog, *args, **kwargs):
        packet("psf_device", image, None, (catalog.copy(), *args), kwargs)
        return {"catalog": records.copy(), "workspace": dict(workspace)}
    native.fit_psf_catalog_device = fit_device
    def refine_device(image, catalog, statuses, *args, **kwargs):
        packet("sa_refine_device", image, None, (catalog.copy(), statuses.copy(), *args), kwargs)
        return {"stars": catalog.copy(), "catalog": catalog.copy(), "psf": records.copy(),
                "sampling_regions": catalog[:, 2:6].astype(np.int32), "status": np.zeros(len(catalog), np.int32),
                "valid": np.ones(len(catalog), np.uint8), "sorted_indices": np.arange(len(catalog), dtype=np.int32),
                "min_star_size": 1, "successful_fits": len(catalog), "device_workspace": dict(workspace)}
    native.refine_sa_psf_device = refine_device
    native.measurement_signal_metrics_device = lambda image, rows, *args, **kwargs: packet("signal_device", image, [2., 2., 2., 2., 2., 1., 1., 0., 2.], args, kwargs)
    native.measurement_morphology_device = lambda image, axes, *args, **kwargs: packet("morphology_device", image, np.array([[2., .2], [2., .2]]), args, kwargs)
    native.measurement_rcr_summary_device = lambda image, values, **kwargs: packet("rcr_device", image, [2., .1, len(values), .2], (), kwargs)
    def probe_device(image, values, **kwargs):
        result = packet("rcr_probe_device", image, [2., .1, len(values), .2], (), kwargs)
        result.update(robust={"location": 2., "scale": .2, "begin": 0, "end": len(values), "iterations": 3, "status": 0},
                      retained_mask=np.ones(len(values), np.uint8), cooperative_used=kwargs["cooperative"],
                      implementation="cooperative" if kwargs["cooperative"] else "serial_requested")
        return result
    native.measurement_rcr_probe_device = probe_device
    native.cuda_measurement_rcr_cooperative = True
    native.measurement_location_snr_device = lambda image, *args, **kwargs: packet("location_device", image, [.1, 2.], args, kwargs)
    native.measurement_integration_weights_device = lambda image, *args, **kwargs: packet("weights_device", image, [1., 1., 1., 1.], args, kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("A device call fell back to the host API")
    for name in ("measurement_statistics", "measurement_normalize_xisf", "fit_psf_catalog", "detect_stars", "refine_sa_psf"):
        setattr(native, name, forbidden)
    monkeypatch.setitem(sys.modules, "_glass_wbpp_native", native)
    monkeypatch.setattr(measurement, "_backend", lambda: native)
    monkeypatch.setattr(detector, "_backend", lambda: native)
    monkeypatch.setattr(psf, "_backend", lambda: native)
    return native, calls


def test_same_device_frame_routes_statistics_detection_and_psf(fake_native):
    _, calls = fake_native
    image = DeviceTensorSentinel()
    statistics = measurement.background_statistics_device_gpu(image, workspace_limit_bytes=100000)
    detected = detector.detect_stars_gpu(image, workspace_bytes=2**20, workspace_limit_bytes=100000)
    fitted = psf.fit_psf_catalog_gpu(image, detected["stars"], center_offset=0., tolerance=1e-8,
                                    centroid_filter=False, reject_duplicates=False, workspace_limit_bytes=100000)
    assert [call[0] for call in calls] == ["statistics_device", "detector_device", "psf_device"]
    assert all(call[1] is image for call in calls)
    assert statistics["audit"]["device_workspace"]["peak_bytes"] == 2048
    assert detected["stars"].dtype == np.float64 and fitted["catalog"].dtype == np.float64
    assert calls[2][2][4] == 1e-8  # native positional tolerance, unchanged
    assert fitted["center_offset"] == 0. and fitted["duplicates_rejected"] is False


def test_legacy_host_api_keeps_float32_boundary_and_scientific_arguments(fake_native):
    native, calls = fake_native
    image = np.full((8, 8), .1, dtype=np.float64)
    def host_statistics(pixels, *args):
        calls.append(("statistics_host", pixels, args, {}))
        return np.zeros(len(measurement.STAT_COLUMNS), dtype=np.float64)
    def host_fit(pixels, stars, *args, **kwargs):
        calls.append(("psf_host", pixels, (stars, *args), kwargs))
        return np.zeros((len(stars), len(psf.PSF_COLUMNS)), dtype=np.float64)
    native.measurement_statistics = host_statistics
    native.fit_psf_catalog = host_fit
    measurement.background_statistics_gpu(image)
    psf.fit_psf_catalog_gpu(image, np.array([[2., 2., 0., 0., 4., 4.]]), growth=.3)
    assert all(call[1].dtype == np.float32 for call in calls)
    assert calls[0][2] == (256, 1, True, .1, 1, False, False)
    assert calls[1][2][3] == float(np.float32(.3))
    assert calls[1][3] == {"cooperative": True}


def test_sa_refiner_borrows_device_image_and_retains_recoverable_candidate_rows(fake_native):
    _, calls = fake_native
    image = DeviceTensorSentinel()
    detected = detector.detect_stars_device_gpu(image, options={"invert": True, "noise_reduction_filter_radius": 1})
    detected["status"][:] = [13, 14]
    calls.clear()
    refined = psf.refine_star_alignment_psf_gpu(image, detected, centroid_tolerance=.3, workspace_limit_bytes=1000000)
    assert len(calls) == 1 and calls[0][0] == "sa_refine_device" and calls[0][1] is image
    np.testing.assert_array_equal(calls[0][2][1], [13, 14])
    assert calls[0][2][2:] == (float(np.float32(.3)), 32768, True, True, 1, 1, 17, True)
    assert refined["audit"]["fit_tolerance"] == 1e-8
    assert refined["audit"]["device_workspace"]["peak_bytes"] == 2048
    assert refined["valid"].dtype == bool and len(refined["catalog"]) == 2


def test_sa_refiner_capability_and_budget_are_explicit(fake_native):
    native, calls = fake_native
    image = DeviceTensorSentinel()
    detected = detector.detect_stars_device_gpu(image)
    calls.clear()
    native.cuda_sa_psf_device_inputs = False
    with pytest.raises(measurement.CUDAUnavailableError, match="device-input"):
        psf.refine_star_alignment_psf_device_gpu(image, detected)
    assert not calls
    native.cuda_sa_psf_device_inputs = True
    with pytest.raises(RuntimeError, match="measurement_workspace_budget_exceeded"):
        psf.refine_star_alignment_psf_device_gpu(image, detected, workspace_limit_bytes=1)


def test_sa_parallel_finalizer_flags_keep_original_fit_arguments(fake_native):
    native, calls = fake_native
    image = DeviceTensorSentinel()
    detected = detector.detect_stars_device_gpu(image)
    calls.clear()
    native.cuda_sa_psf_parallel_finalize = True
    psf.refine_star_alignment_psf_device_gpu(image, detected, parallel_finalize=True, gpu_timing=True,
        workspace_bytes=512 * 1024**2)
    assert calls[-1][3]["parallel_finalize"] is True
    assert calls[-1][3]["gpu_timing"] is True
    assert calls[-1][2][2:] == (float(np.float32(.5)), 32768, True, False, 0, 1, 17, True)
    calls.clear()
    native.cuda_sa_psf_parallel_finalize = False
    with pytest.raises(measurement.CUDAUnavailableError, match="admitted SA"):
        psf.refine_star_alignment_psf_device_gpu(image, detected, parallel_finalize=True)
    assert not calls


def test_sa_circular_cooperation_is_opt_in_and_requires_capability(fake_native):
    native, calls = fake_native
    image = DeviceTensorSentinel()
    detected = detector.detect_stars_device_gpu(image)
    calls.clear()
    with pytest.raises(measurement.CUDAUnavailableError, match="circular cooperative"):
        psf.refine_star_alignment_psf_device_gpu(image, detected, cooperative_circular=True)
    assert not calls
    native.cuda_sa_psf_circular_cooperative = True
    psf.refine_star_alignment_psf_device_gpu(image, detected, cooperative_circular=True)
    assert calls[-1][3]["cooperative_circular"] is True
    assert calls[-1][2][2:] == (float(np.float32(.5)), 32768, True, False, 0, 1, 17, True)


@pytest.mark.parametrize("flags", [{"parallel_finalize": 1}, {"gpu_timing": "yes"}])
def test_sa_scheduler_flags_are_boolean(fake_native, flags):
    image = DeviceTensorSentinel()
    detected = detector.detect_stars_device_gpu(image)
    with pytest.raises(ValueError, match="boolean"):
        psf.refine_star_alignment_psf_device_gpu(image, detected, **flags)


def test_sa_refiner_admission_includes_required_private_filter_plane():
    base = psf.sa_refine_workspace_estimate((2048, 2048), 3000)
    filtered = psf.sa_refine_workspace_estimate((2048, 2048), 3000,
        options={"invert": True, "noise_reduction_filter_radius": 1})
    assert base["maximum_batch_size"] == 128
    assert base["fixed_catalog_result_bytes"] == 653 * 3000 + 12
    assert filtered["suggested_limit_bytes"] - base["suggested_limit_bytes"] == 16 * 2048**2


def test_sa_refiner_larger_admission_keeps_all_sources_and_sample_capacity():
    old = psf.sa_refine_workspace_estimate((6422, 9600), 3000)
    larger = psf.sa_refine_workspace_estimate((6422, 9600), 3000, workspace_bytes=512 * 1024**2)
    assert old["maximum_batch_size"] == 128
    assert larger["maximum_batch_size"] == 1024
    assert old["fixed_catalog_result_bytes"] == larger["fixed_catalog_result_bytes"] == 653 * 3000 + 12
    assert larger["suggested_limit_bytes"] - old["suggested_limit_bytes"] == (1024-128) * 32768 * 16
    partial = psf.sa_refine_workspace_estimate((8, 8), 3000, workspace_bytes=3 * 32768 * 16 + 7)
    assert partial["maximum_batch_size"] == 3
    assert partial["suggested_limit_bytes"] == partial["fixed_catalog_result_bytes"] + 3 * 32768 * 16 + 64 * 1024


def test_rcr_cooperative_is_opt_in_and_diagnostics_return_original_vector_mask(fake_native):
    _, calls = fake_native
    anchor = DeviceTensorSentinel()
    values = np.array([1., 2.])
    measurement._rcr_mean_deviation(values, workspace_anchor=anchor)
    assert "cooperative" not in calls[-1][3]
    measurement._rcr_mean_deviation(values, workspace_anchor=anchor, cooperative=True)
    assert calls[-1][3]["cooperative"] is True
    result = measurement.rcr_probe_device_gpu(anchor, values, cooperative=True)
    assert result["cooperative_used"] and result["robust"]["iterations"] == 3
    np.testing.assert_array_equal(result["retained_mask"], [1, 1])


def test_triplet_rejects_complex_metadata_without_native_calls(fake_native):
    with pytest.raises(ValueError, match="real metadata"):
        measurement.rcr_triplet_device_gpu(DeviceTensorSentinel(), np.ones((3, 2), np.complex128),
                                           rcr_context=object())
    assert not fake_native[1]


def test_rcr_opt_in_capability_never_changes_serial_default(fake_native):
    native, calls = fake_native
    native.cuda_measurement_rcr_cooperative = False
    measurement._rcr_mean_deviation(np.array([1., 2.]), workspace_anchor=DeviceTensorSentinel())
    assert "cooperative" not in calls[-1][3]
    with pytest.raises(measurement.CUDAUnavailableError, match="cooperative"):
        measurement._rcr_mean_deviation(np.array([1., 2.]), workspace_anchor=DeviceTensorSentinel(), cooperative=True)


def test_normalized_device_version_and_inherited_ic_remain_separate(fake_native):
    _, calls = fake_native
    image = DeviceTensorSentinel(label="calibration-output")
    ic = measurement.measure_ic_frame_device_gpu(image, "same-frame")
    calls.clear()
    ss = measurement.measure_calibrated_frame_device_gpu(image, "same-frame", inherited_metadata=ic, input_is_xisf=True)
    names = [call[0] for call in calls]
    assert names == ["normalize_device", "statistics_device", "detector_device", "psf_device",
                     "morphology_device", "rcr_device", "rcr_device", "rcr_device", "location_device"]
    assert ss["ic"] == ic["ic"]
    assert ss["catalogs"]["ic"] == ic["catalogs"]["ic"]
    assert ss["audit"]["ic_metadata_inherited_from_prior_stage"] is True
    assert all(call[1].label == "reader-normalized" for call in calls[1:])
    assert calls[2][2][0]["noise_layers"] == 0
    assert calls[2][2][0]["allow_clustered_sources"] is False
    assert len(ss["audit"]["device_workspace_records"]["rcr"]) == 3
    rcr_calls = [call for call in calls if call[0] == "rcr_device"]
    assert len(rcr_calls) == 3 and all(call[3]["cooperative"] is True for call in rcr_calls)
    assert all(record["cooperative_requested"] is True for record in ss["audit"]["device_workspace_records"]["rcr"])
    assert ss["audit"]["parameters"]["ss_max_psf_fits"] == 8000
    assert ss["ss"]["numberOfStars"] == 2 and ss["ss"]["numberOfPSFFits"] == 2
    assert all(call[2][4] == 1e-8 for call in calls if call[0] == "psf_device")


def test_legacy_host_morphology_rcr_keeps_original_route(fake_native):
    native, calls = fake_native
    def host_rcr(values):
        calls.append(("rcr_host", None, (values.copy(),), {}))
        return np.array([2., .1, len(values), .2], np.float64)
    native.measurement_rcr_summary = host_rcr
    result = measurement._rcr_mean_deviation(np.array([1., 2.]))
    assert [call[0] for call in calls] == ["rcr_host"] and not calls[0][3]
    assert result == (2., .1, {"retained": 2, "total": 2, "sigma": .2})


def test_device_final_diagnostics_use_final_image_and_preserve_metric_fields(fake_native):
    _, calls = fake_native
    final = DeviceTensorSentinel(label="final-master")
    result = measurement.evaluate_integration_image_device_gpu(final)
    assert all(call[1] is final for call in calls)
    assert result["context"] == "ImageIntegration_final_diagnostics"
    assert set(("MStar", "NStar", "noiseAlgorithm", "PSFTotalFlux", "PSFCount")) <= result["metrics"].keys()
    assert result["audit"]["signal_source"] == "registered_pixels"
    assert not any(call[0] == "rcr_device" for call in calls)
    assert not any("cooperative" in call[3] for call in calls if call[0] == "signal_device")


def test_actual_budget_error_propagates_without_host_fallback(fake_native):
    _, calls = fake_native
    with pytest.raises(RuntimeError, match="measurement_workspace_budget_exceeded"):
        measurement.background_statistics_device_gpu(DeviceTensorSentinel(), workspace_limit_bytes=1)
    assert [call[0] for call in calls] == ["statistics_device"]


@pytest.mark.parametrize("dtype,shape", [(np.float64, (8, 8)), (np.uint16, (8, 8)), (np.float32, (8,)), (np.float32, (0, 8))])
def test_invalid_device_representation_is_rejected_without_conversion(fake_native, dtype, shape):
    with pytest.raises(ValueError):
        measurement.background_statistics_device_gpu(DeviceTensorSentinel(shape, dtype))
    assert not fake_native[1]


def test_device_capability_missing_is_explicit(fake_native):
    native, calls = fake_native
    native.cuda_measurement_device_inputs = False
    with pytest.raises(measurement.CUDAUnavailableError, match="device-input"):
        measurement.normalize_xisf_device_gpu(DeviceTensorSentinel())
    assert not calls


@pytest.mark.parametrize("limit", [True, 0, -1, 1.5])
def test_resource_limit_requires_positive_integer(fake_native, limit):
    with pytest.raises(ValueError, match="positive integer"):
        measurement.background_statistics_device_gpu(DeviceTensorSentinel(), workspace_limit_bytes=limit)
    assert not fake_native[1]


def test_workspace_plan_counts_sequential_caps_and_reader_output_once():
    plan = measurement.measurement_pipeline_workspace_estimate((2048, 2048), context="integration", input_is_xisf=True)
    caps = plan["workspace_limits"]
    assert plan["reserve_bytes"] == max(caps[name] for name in ("statistics", "detector", "psf", "summary")) + 2048**2 * 4
    # Integration admission follows the default detector candidate capacity (1M since 2026-10-17).
    assert plan["maximum_fits_for_admission"] == 1000000
    assert psf.psf_workspace_estimate((8, 8), 2000)["suggested_limit_bytes"] == 2000 * 284 + 1024 * 32768 * 16


def test_other_frame_ic_metadata_is_not_reused(fake_native):
    image = DeviceTensorSentinel()
    ic = measurement.measure_ic_frame_device_gpu(image, "first")
    fake_native[1].clear()
    with pytest.raises(ValueError, match="independently computed"):
        measurement.measure_calibrated_frame_device_gpu(image, "second", inherited_metadata=ic)
    assert not fake_native[1]


def test_required_ss_statistics_reuses_validated_ic_and_preserves_default_packet(fake_native):
    _, calls = fake_native
    image = DeviceTensorSentinel(label="post-CC")
    ic = measurement.measure_ic_frame_device_gpu(image, "same-frame")
    full = measurement.measure_calibrated_frame_device_gpu(image, "same-frame", inherited_metadata=ic)
    calls.clear()
    lean = measurement.measure_calibrated_frame_device_gpu(image, "same-frame", inherited_metadata=ic,
        include_statistics_diagnostics=False)
    assert [c[0] for c in calls] == ["subframe_statistics_device", "detector_device", "psf_device",
        "morphology_device", "rcr_device", "rcr_device", "rcr_device", "location_device"]
    for key in ("ic", "signal", "ss", "catalogs"):
        assert lean[key] == full[key]
    assert set(lean["statistics"]) == set(measurement.STAT_COLUMNS[19:]) | {"audit"}
    assert all(lean["statistics"][k] == full["statistics"][k] for k in measurement.STAT_COLUMNS[19:])
    assert "noise" in full["statistics"]
    assert full["audit"]["statistics_diagnostics_included"] is True
    assert lean["audit"]["statistics_diagnostics_included"] is False
    assert all(c[1] is image for c in calls)


def test_required_ss_statistics_cannot_skip_missing_or_foreign_ic(fake_native):
    _, calls = fake_native
    image = DeviceTensorSentinel()
    ic = measurement.measure_ic_frame_device_gpu(image, "first")
    calls.clear()
    for kwargs in ({}, {"inherited_ic_metadata": False}, {"inherited_metadata": ic}):
        with pytest.raises(ValueError):
            measurement.measure_calibrated_frame_device_gpu(image, "second",
                include_statistics_diagnostics=False, **kwargs)
    assert calls == []


@pytest.mark.parametrize("value", [1, None, "false"])
def test_required_ss_diagnostic_policy_is_boolean(fake_native, value):
    _, calls = fake_native
    with pytest.raises(ValueError, match="include_statistics_diagnostics"):
        measurement.measure_calibrated_frame_device_gpu(DeviceTensorSentinel(), "frame",
            include_statistics_diagnostics=value)
    assert calls == []


def test_required_ss_admission_excludes_diagnostic_headroom_without_changing_fit_bounds():
    shape = (6422, 9600)
    full = measurement.measurement_pipeline_workspace_estimate(shape, psf_workspace_bytes=2**30)
    lean = measurement.measurement_pipeline_workspace_estimate(shape, psf_workspace_bytes=2**30,
        include_statistics_diagnostics=False)
    assert lean["workspace_limits"]["statistics"] < full["workspace_limits"]["statistics"]
    assert lean["reserve_bytes"] < full["reserve_bytes"]
    assert lean["maximum_fits_for_admission"] == full["maximum_fits_for_admission"]
    for key in full["workspace_limits"]:
        if key != "statistics":
            assert lean["workspace_limits"][key] == full["workspace_limits"][key]
    for context in ("ic", "integration"):
        with pytest.raises(ValueError, match="only for SS"):
            measurement.measurement_pipeline_workspace_estimate(shape, context=context,
                include_statistics_diagnostics=False)
