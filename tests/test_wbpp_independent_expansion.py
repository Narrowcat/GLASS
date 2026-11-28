"""Stage-boundary regressions for the independent WBPP runner."""
from types import SimpleNamespace

import numpy as np
import pytest

from glass.wbpp_independent_integration import integration_settings, normalize_integrate


def test_reference_overrides_preserve_large_scale_and_use_native_rcr_name():
    parameters = {"combination_4": 3, "rejection_4": 9, "RCR_Limit_4": .37,
                  "minWeight": .2, "lightsLargeScaleRejectionHigh": True,
                  "lightsLargeScaleRejectionLayersHigh": 4, "generateRejectionMaps": True}
    final = integration_settings(parameters)
    assert (final["combination"], final["rejection"], final["rcrLimit_4"]) == ("maximum", "rcr", .37)
    reference = integration_settings(parameters, reference_build=True)
    assert reference["combination"] == "average" and reference["rejection"] == "auto"
    assert reference["minWeight"] == 0 and reference["generateRejectionMaps"] is False
    assert reference["largeScaleClipHigh"] is True
    assert reference["largeScaleClipHighProtectedLayers"] == 4


@pytest.mark.parametrize("weighting", [False, True])
def test_no_ln_uses_registered_ii_measurements_and_subtracts_real_pedestals(tmp_path, monkeypatch, weighting):
    from glass.engine import wbpp_final_integration as integration, wbpp_measurement_gpu as measurement
    ids = ["L1", "L2", "L3"]
    paths = {}
    for index, source_id in enumerate(ids):
        path = tmp_path / (source_id + ".npy")
        np.save(path, np.full((8, 8), .1 * (index + 1), np.float32))
        paths[source_id] = str(path)
    measurements = []

    def measure(image, source_id, *, weighting, inherited_metadata, relative_scale, input_is_xisf):
        assert weighting == "PSFSNR"
        assert input_is_xisf is True
        assert inherited_metadata is None and relative_scale is None
        measurements.append(source_id)
        return {"metrics": {"PSFSNR": float(ids.index(source_id) + 1)}}

    def integrate(images, models, weights, **kwargs):
        assert images == list(paths.values()) and models == [None, None, None]
        assert weights == ([1., 2., 3.] if weighting else [1., 1., 1.])
        assert kwargs["normalization"] == "additive_with_scaling"
        assert kwargs["subtract_pedestals"] is True
        assert kwargs["pedestals_dn16"] == [0., 10., 20.]
        assert kwargs["weight_mode"] == ("PSFSNR" if weighting else "DontCare")
        return SimpleNamespace(outputs={}, audit={"active_frame_ids": ids}, pixels=None)

    monkeypatch.setattr(measurement, "measure_integration_frame_gpu", measure)
    monkeypatch.setattr(integration, "integrate_gpu", integrate)
    parameters = {"localNormalization": False, "integrate": True, "subframeWeightingEnabled": weighting,
                  "subframesWeightsMethod": 1, "minWeight": 0}
    result = normalize_integrate(ids, paths, {x: {"ic": None} for x in ids},
        {"rows": [{"source_id": x, "metrics": {}} for x in ids]}, parameters,
        {"options": {"tile_rows": 8}}, tmp_path, lambda *args: None, {}, [],
        context={"calibration_audits": {x: {"output_pedestal_dn": i * 10} for i, x in enumerate(ids)}})
    assert measurements == (ids if weighting else [])
    assert result["included_source_ids"] == ids


def test_external_reference_rejects_change_since_job_snapshot(tmp_path):
    from glass.api import GlassAPIError
    from glass.wbpp_independent import _read_reference, _snapshot_inputs
    path = tmp_path / "reference.npy"
    np.save(path, np.ones((8, 8), np.float32))
    prepared = {"manifest": {"frames": []}, "external_inputs": [{"path": str(path), "role": "ln_reference"}]}
    prepared['request']={'options':{'hash_inputs':True}}
    _snapshot_inputs(prepared)
    np.save(path, np.zeros((8, 8), np.float32))
    with pytest.raises(GlassAPIError, match="changed"):
        _read_reference(str(path), expected=prepared["external_inputs"][0])


def test_drizzle_consumes_original_sources_with_ii_active_order_and_separate_output_geometry(tmp_path, monkeypatch):
    from glass.engine import (
        wbpp_final_integration as integration, wbpp_drizzle_integration as drizzle, wbpp_measurement_gpu as measurement,
    )
    ids = ["A", "B", "C", "D"]
    active = ["A", "C", "D"]
    registered, calibrated, solutions = {}, {}, {}
    for i, source_id in enumerate(ids):
        for paths, prefix, value in ((registered, "reg_", .25), (calibrated, "cal_", .05 * (i + 1))):
            path = tmp_path / (prefix + source_id + ".npy")
            np.save(path, np.full((8, 8), value, np.float32))
            paths[source_id] = str(path)
        solutions[source_id] = {"matrix": np.eye(3), "distortion_model": {"id": source_id}}
    table = {name: np.arange(3, dtype=np.float64) for name in
             ("weights", "locations", "reference_locations", "scales", "pedestals")}
    masks = np.zeros((3, 8, 8), np.uint8)
    masks[1, 2, 3] = 1

    def ordinary(images, models, weights, **kwargs):
        assert kwargs["return_rejection_masks"] is True
        assert kwargs["wbpp_parameters"]["evaluateSNR"] is True
        return SimpleNamespace(pixels=np.ones((8, 8), np.float32),
                               outputs={"pixels": "ordinary.npy", "rejection_low": "low.npy"},
                               audit={"active_frame_ids": active}, rejection_masks=masks,
                               drizzle_metadata={"source_ids": active, "backend": "cuda", **table})

    def drops(images, matrices, **kwargs):
        np.testing.assert_array_equal([image[0, 0] for image in images], np.array([.05, .15, .2], np.float32))
        assert matrices.shape == (3, 3, 3)
        assert kwargs["reference_shape"] == (8, 8)
        assert kwargs["models"] == [None, None, None]
        assert kwargs["distortion_models"] == [{"id": x} for x in active]
        assert kwargs["rejection_masks"] is masks
        assert kwargs["config"].scale == 2 and kwargs["config"].grid_size == 16
        for key, values in table.items():
            assert kwargs[key] is values
        return SimpleNamespace(pixels=np.ones((16, 16), np.float32),
                               weights=np.ones((16, 16), np.float32), audit={})

    monkeypatch.setattr(integration, "integrate_gpu", ordinary)
    monkeypatch.setattr(drizzle, "integrate_drizzle_gpu", drops)
    monkeypatch.setattr(measurement, "normalize_xisf_input_gpu", lambda image: image)
    result = normalize_integrate(ids, registered, {}, {"rows": []},
        {"localNormalization": False, "integrate": True, "imageRegistration": True, "subframeWeightingEnabled": False},
        {"options": {"tile_rows": 8}}, tmp_path, lambda *args: None, {}, [], context={
            "calibrated": calibrated, "registration_products": solutions,
            "group_parameters": {"drizzleData.enabled": True, "drizzleData.scale": 2, "drizzleData.gridSize": 27}})
    assert result["included_source_ids"] == active
    assert result["outputs"]["pixels"] == "ordinary.npy" and result["outputs"]["rejection_low"] == "low.npy"
    assert result["primary_output"] == "drizzle_pixels"
    assert np.load(result["outputs"]["drizzle_pixels"]).shape == (16, 16)


@pytest.mark.parametrize("relative", [None, np.array([])])
def test_psf_scale_snr_rejects_ln_without_relative_metadata_before_measurement(tmp_path, monkeypatch, relative):
    from glass.engine import wbpp_ln_estimator as ln, wbpp_frame_selection as selection
    from glass.engine import wbpp_measurement_gpu as measurement, wbpp_final_integration as integration
    from glass import wbpp_independent as pipeline
    ids = ["A", "B", "C"]
    paths = {}
    for name in ids:
        path = tmp_path / (name + ".npy")
        np.save(path, np.ones((16, 16), np.float32))
        paths[name] = str(path)
    monkeypatch.setattr(selection, "select_ln_reference", lambda *args, **kwargs: {"reference_source_ids": ["A"]})
    monkeypatch.setattr(ln, "config_from_wbpp", lambda *args, **kwargs: object())
    monkeypatch.setattr(ln, "prepare_ln_reference_gpu", lambda *args, **kwargs: object())
    monkeypatch.setattr(ln, "estimate_ln_model_gpu", lambda *args, **kwargs: SimpleNamespace(
        valid=True, model=SimpleNamespace(relative_scale_factors=relative), audit={}))
    monkeypatch.setattr(pipeline, "_save_model", lambda *args, **kwargs: {})
    def unexpected_measurement(*args, **kwargs):
        pytest.fail("missing relative scale metadata must fail before any image measurement")

    monkeypatch.setattr(measurement, "measure_integration_frame_gpu", unexpected_measurement)
    monkeypatch.setattr(measurement, "normalize_xisf_input_gpu", lambda image: image)
    with pytest.raises(integration.IntegrationDataError, match="relative scale factors"):
        normalize_integrate(ids, paths, {}, {"rows": []}, {"subframesWeightsMethod": 2},
                            {"options": {"tile_rows": 8}}, tmp_path, lambda *args: None, {}, [])


def test_ln_reopens_all_file_inputs_through_native_reader_boundary(tmp_path, monkeypatch):
    from glass.engine import wbpp_ln_estimator as ln, wbpp_frame_selection as selection
    from glass.engine import wbpp_measurement_gpu as measurement, wbpp_final_integration as integration
    from glass import wbpp_independent as pipeline
    ids = ["A", "B", "C"]
    paths = {}
    raw = np.array([[-.2, .3], [.7, 1.2]], np.float32)
    expected = np.clip(raw, 0, 1)
    for name in ids:
        path = tmp_path / (name + ".npy")
        np.save(path, raw)
        paths[name] = str(path)
    normalized = []
    def reader(image):
        normalized.append(image.copy())
        return np.clip(image, 0, 1)
    def prepare(reference, *, config, auxiliary_target=None):
        np.testing.assert_array_equal(reference, expected)
        if auxiliary_target is not None:
            np.testing.assert_array_equal(auxiliary_target, expected)
        return object()
    def estimate(reference, target, **kwargs):
        np.testing.assert_array_equal(reference, expected)
        np.testing.assert_array_equal(target, expected)
        return SimpleNamespace(valid=True, model=object(), audit={})
    monkeypatch.setattr(measurement, "normalize_xisf_input_gpu", reader)
    monkeypatch.setattr(measurement, "measure_integration_frame_gpu", lambda *a, **kw: {"metrics": {"PSFSignalWeight": 1.}})
    monkeypatch.setattr(selection, "select_ln_reference", lambda *a, **kw: {"reference_source_ids": ids[:2]})
    monkeypatch.setattr(ln, "config_from_wbpp", lambda *a, **kw: object())
    monkeypatch.setattr(ln, "prepare_ln_reference_gpu", prepare)
    monkeypatch.setattr(ln, "estimate_ln_model_gpu", estimate)
    monkeypatch.setattr(pipeline, "_save_model", lambda *a, **kw: {})
    monkeypatch.setattr(integration, "integrate_gpu", lambda *a, **kw: SimpleNamespace(pixels=raw, audit={}))
    result = normalize_integrate(ids, paths, {}, {"rows": []},
        {"imageRegistration": False, "integrate": False, "localNormalization": True},
        {"options": {"tile_rows": 8}}, tmp_path, lambda *a: None, {}, [])
    assert len(normalized) == 8  # best, auxiliary, two candidates, composite, three targets
    assert result["ln_failed_source_ids"] == []
