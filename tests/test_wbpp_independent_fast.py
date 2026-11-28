"""Stage handoff tests for WBPP's separate FastIntegration branch."""
from types import SimpleNamespace

import numpy as np
import pytest

from glass import wbpp_independent_fast as runner


@pytest.mark.parametrize("save_registered", [False, True])
def test_fi_single_frame_batch_memory_and_registered_output_policy(tmp_path, monkeypatch, save_registered):
    from glass.engine import wbpp_fast_integration as fi, wbpp_measurement_gpu as measurement
    image = np.full((8, 8), .2, np.float32)
    source_path = tmp_path / "calibrated.npy"
    np.save(source_path, image)
    ids = ["L1"]
    context = {"group_parameters": {"fastIntegrationData.saveRegisteredImages": save_registered,
                                   "fastIntegrationData.weightingScheme": 2}, "registration_products": {}}
    monkeypatch.setattr(runner, "available_host_memory_bytes", lambda: 4096)
    monkeypatch.setattr(measurement, "normalize_xisf_input_gpu", lambda image: image)
    events = []

    def integrate(inputs, **kwargs):
        assert inputs == [str(source_path)]
        assert kwargs["source_ids"] == ids and kwargs["reference_source_id"] == "L1"
        assert kwargs["batch_size"] == fi.wbpp_batch_plan(image.size * 4, 4096)["integrationBatchSize"]
        assert kwargs["weighting_scheme"] == 2 and kwargs["generate_rejection_maps"] is False
        np.testing.assert_array_equal(kwargs["loader"](inputs[0]), image)
        assert kwargs["loader"](kwargs["reference_image"]) is image
        solution = {"matrix": np.eye(3), "weight": 1.}
        kwargs["registered_callback"]("L1", image, solution, {"alignment": "local"})
        return SimpleNamespace(pixels=image.astype(np.float64), coverage=np.ones((8, 8), np.uint32),
                               weight_sums=np.ones((8, 8)), rejection_low=None, rejection_high=None,
                               frames=[{"source_id": "L1", "status": "integrated", **solution}], audit={})

    monkeypatch.setattr(fi, "integrate_fast_gpu", integrate)
    result = runner.run_fast_integration(ids, {"L1": str(source_path)}, image, "L1",
        {"generateRejectionMaps": False}, {"options": {"tile_rows": 8}}, tmp_path,
        lambda *args: events.append(args), {}, context=context)
    assert result["included_source_ids"] == ids and result["ln_failed_source_ids"] == []
    assert set(result["outputs"]) == {"pixels", "coverage", "weight_sums"}
    assert list(result["registered_images"]) == (ids if save_registered else [])
    assert list(context["registration_products"]) == ids
    assert any(event[:2] == ("fast_register:L1", "succeeded") for event in events)


def test_host_memory_quantity_is_positive():
    assert runner.available_host_memory_bytes() > 0


def test_fi_drizzle_uses_successful_frame_order_and_persisted_masks(tmp_path, monkeypatch):
    from glass import wbpp_independent_drizzle as drizzle
    from glass.engine import wbpp_fast_integration as fi

    image = np.full((8, 8), .2, np.float32)
    ids = ["L1", "bad", "L2", "L3"]
    active = ["L1", "L2", "L3"]
    context = {"group_parameters": {"drizzleData.enabled": True}, "registration_products": {}}
    monkeypatch.setattr(runner, "available_host_memory_bytes", lambda: 4096)

    def integrate(inputs, **kwargs):
        assert kwargs["include_rejection_masks"] is True
        for index, source_id in enumerate(active):
            kwargs["registered_callback"](source_id, image, {
                "matrix": np.eye(3), "weight": index + 4., "alignment_origin": (.5, .5),
                "rejection_mask": np.full(image.shape, index, np.uint8),
                "drizzle_metadata": {"location": index + .1, "reference_location": .2,
                                     "scale": index + 1., "weight": index + .5}}, {})
        return SimpleNamespace(pixels=image.astype(np.float64), coverage=np.ones(image.shape, np.uint32),
            weight_sums=np.ones(image.shape), rejection_low=None, rejection_high=None,
            frames=[{"source_id": sid, "status": "failed" if sid == "bad" else "integrated"}
                    for sid in ids], audit={})

    def run_drizzle(metadata, masks, models, shape, actual_context, output, progress):
        assert metadata["source_ids"] == active
        assert actual_context is context and shape == image.shape
        np.testing.assert_array_equal(metadata["locations"], [.1, 1.1, 2.1])
        np.testing.assert_array_equal(metadata["reference_locations"], [.2] * 3)
        np.testing.assert_array_equal(metadata["scales"], [1., 2., 3.])
        np.testing.assert_array_equal(metadata["weights"], [.5, 1.5, 2.5])
        np.testing.assert_array_equal(metadata["pedestals"], [0.] * 3)
        assert models == dict.fromkeys(active)
        for index, mask in enumerate(masks):
            np.testing.assert_array_equal(mask, np.full(image.shape, index, np.uint8))
            solution = context["registration_products"][active[index]]
            assert "rejection_mask" not in solution
            assert solution["alignment_origin"] == (.5, .5)
        return {"drizzle_pixels": "drizzled", "drizzle_weights": "weights"}, {"audit": "checked"}

    monkeypatch.setattr(fi, "integrate_fast_gpu", integrate)
    monkeypatch.setattr(drizzle, "run_drizzle_integration", run_drizzle)
    result = runner.run_fast_integration(ids, {sid: sid for sid in ids}, image, "L1",
        {"generateRejectionMaps": False}, {"options": {"tile_rows": 8}}, tmp_path,
        lambda *args: None, {}, context=context)
    assert result["included_source_ids"] == active
    assert result["registration_failed_source_ids"] == ["bad"]
    assert result["primary_output"] == "drizzle_pixels"
    assert result["registered_images"] == {}
    assert result["outputs"]["drizzle_pixels"] == "drizzled"
    assert not (tmp_path / "registered").exists()


@pytest.mark.parametrize("integrate", [False, True])
def test_fast_group_skips_ordinary_stages_but_global_ln_still_requests_measurements(tmp_path, monkeypatch, integrate):
    from glass import wbpp_independent as pipeline
    from glass.wbpp_independent_contract import validate_request
    from glass.engine import wbpp_measurement_gpu as measurement, wbpp_registration_gpu as registration
    request = validate_request({"api_version": "1", "input_root": str(tmp_path / "input"),
        "output_dir": str(tmp_path / "output"), "wbpp_parameters": {"autocrop": False, "platesolve": False,
        "fitsCoordinateConvention": 1, "pixelInterpolation": 4, "minWeight": 0, "integrate": integrate,
        "imageRegistration": False, "localNormalization": True, "subframeWeightingEnabled": False}})
    group = {"id": "L", "group_type": "light", "frame_ids": ["L1"], "binning": 1, "shape": [8, 8],
             "calibration_required": False,
             "calibration": {"master_bias": None, "master_dark": None, "master_flat": None},
             "parameters": {"fastIntegrationData.enabled": True, "ccData.enabled": False,
                            "ccData.highSigma": 3., "lightOutputPedestalMode": 1,
                            "lightOutputPedestal": 0, "lightOutputPedestalLimit": .0001}}
    prepared = {"request": request, "groups": [group], "light_groups": [group], "post_groups": [group],
                "manifest": {"frames": [{"id": "L1", "path": "raw"}]}}
    calls = []
    monkeypatch.setattr(pipeline, "_read_frame", lambda row: np.full((8, 8), .2, np.float32))
    monkeypatch.setattr(measurement, "normalize_xisf_input_gpu", lambda image: image)
    def measure(image, source_id, **kwargs):
        calls.append("measure")
        assert kwargs["input_is_xisf"] is True and kwargs["inherited_ic_metadata"] is False
        return {"ss": {key: 1. for key in ("FWHM", "eccentricity", "numberOfStars", "PSFSignalWeight",
                    "PSFSNR", "SNR", "median", "mad", "Mstar")}, "ic": None, "audit": {}}

    def unexpected(*args, **kwargs):
        pytest.fail("FI group must not execute ordinary SA, LN, or ImageIntegration")

    monkeypatch.setattr(measurement, "measure_calibrated_frame_gpu", measure)
    monkeypatch.setattr(registration, "match_catalogs", unexpected)
    monkeypatch.setattr(pipeline, "_normalize_integrate", unexpected)
    def fast(eligible, calibrated, reference, reference_id, *args, **kwargs):
        calls.append("fast")
        assert eligible == ["L1"] and reference_id == "L1"
        assert reference.shape == (8, 8)
        return {"outputs": {}, "included_source_ids": eligible}

    monkeypatch.setattr(runner, "run_fast_integration", fast)
    result = pipeline._execute(prepared, tmp_path, lambda *args: None)
    assert calls == (["measure", "fast"] if integrate else ["measure"])
    assert result["measurement_failed_source_ids"] == []
