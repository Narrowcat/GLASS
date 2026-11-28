"""Assembly invariants; numerical acceptance belongs to the component oracles."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from glass import wbpp_independent as pipeline
from glass.engine.wbpp_calibration import CalibrationResult


def test_normalized_fits_decoding_preserves_unsigned_range_and_row_order(tmp_path):
    from astropy.io import fits
    path = tmp_path / "raw.fits"
    source = np.array([[0, 65535, 1234], [60000, 11, 100]], dtype=np.uint16)
    fits.writeto(path, source)
    expected = (source.astype(np.float64) / 65535).astype(np.float32)
    np.testing.assert_array_equal(pipeline._read_image(str(path)).view("u4"), expected.view("u4"))


def test_raw_star_alignment_reader_has_its_own_uint16_rounding_and_provenance(tmp_path):
    from astropy.io import fits
    source = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    path = tmp_path / "raw.fits"
    fits.writeto(path, source)
    frame = {"id": "F1", "path": str(path)}
    pipeline._snapshot_inputs({"manifest": {"frames": [frame]}})
    generic = pipeline._read_frame(frame)
    alignment = pipeline._read_frame(frame, star_alignment=True)
    original = pipeline._read_frame(frame, raw_uint16=True)
    assert original.dtype == np.uint16
    np.testing.assert_array_equal(original, source)
    assert np.count_nonzero(generic.view("u4") != alignment.view("u4")) == 512
    np.testing.assert_array_equal(alignment.view("u4"),
                                  (source.astype(np.float32) * np.float32(1 / 65535)).view("u4"))
    external, provenance = pipeline._read_reference(str(path), expected=frame, star_alignment=True)
    np.testing.assert_array_equal(external.view("u4"), alignment.view("u4"))
    assert provenance["sha256"] == frame["checksum_optional"]
    fits_path = tmp_path / "float.fits"
    fits.writeto(fits_path, generic)
    np.testing.assert_array_equal(pipeline._read_image(str(fits_path), star_alignment=True).view("u4"),
                                  generic.view("u4"))
    with pytest.raises(ValueError, match="original UInt16"):
        pipeline._read_image(str(fits_path), raw_uint16=True)
    with pytest.raises(ValueError, match="choose detector"):
        pipeline._read_frame(frame, raw_uint16=True, star_alignment=True)
    with path.open("ab") as stream:
        stream.write(b"changed")
    from glass.api import GlassAPIError
    with pytest.raises(GlassAPIError, match="changed"):
        pipeline._read_frame(frame, star_alignment=True)
    with pytest.raises(GlassAPIError, match="changed"):
        pipeline._read_frame(frame, raw_uint16=True)


@pytest.mark.parametrize("dtype", [np.int16, np.int32])
def test_signed_fits_units_are_not_guessed(tmp_path, dtype):
    from astropy.io import fits
    path = tmp_path / "signed.fits"
    fits.writeto(path, np.ones((3, 4), dtype=dtype))
    with pytest.raises(ValueError, match="signed integer"):
        pipeline._read_image(str(path))


def test_input_provenance_detects_a_changed_raw_file(tmp_path):
    from glass.api import GlassAPIError
    from astropy.io import fits
    path = tmp_path / "raw.fits"
    fits.writeto(path, np.zeros((4, 4), dtype=np.uint16))
    frame = {"id": "F1", "path": str(path)}
    pipeline._snapshot_inputs({"manifest": {"frames": [frame]}, 'request':{'options':{'hash_inputs':True}}})
    assert frame["checksum_optional"] == pipeline._hash(path)
    assert pipeline._read_frame(frame).shape == (4, 4)
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(GlassAPIError) as caught:
        pipeline._read_frame(frame)
    assert caught.value.code == "input_changed"


def test_model_artifact_contains_own_coefficients_without_native_provenance(tmp_path):
    from glass.engine.wbpp_local_normalization import WBPPNormalizationData
    model = WBPPNormalizationData(16, 12, 32, 2, True,
        np.ones((1, 2, 3), np.float32), np.zeros((1, 2, 3), np.float32), np.zeros(1))
    metadata = pipeline._save_model(tmp_path, "independent", model)
    assert metadata["producer"] == "glass"
    assert metadata["source_path"] is None
    with np.load(metadata["coefficients_path"], allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["scaling"], model.scaling)
    assert metadata["sha256"] == pipeline._hash(Path(metadata["coefficients_path"]))


def _prepared(tmp_path):
    return {"request": {"output_dir": str(tmp_path / "result"),
                        "options": {"timeout_seconds": 30, "tile_rows": 8}}}


def test_worker_is_our_module_and_does_not_launch_native_application(tmp_path, monkeypatch):
    from glass import wbpp_independent_contract as contract
    prepared = _prepared(tmp_path)
    monkeypatch.setattr(contract, "prepare_inputs", lambda request: prepared)
    calls = []

    def launch(command, **kwargs):
        calls.append((command, kwargs))
        root = Path(prepared["request"]["output_dir"])
        job = json.loads((root / "job.json").read_text())
        job.update(status="succeeded", result={"scientific_test": False})
        (root / "job.json").write_text(json.dumps(job))
        return SimpleNamespace(returncode=0, pid=12345, wait=lambda **kwargs: 0)

    monkeypatch.setattr(subprocess, "Popen", launch)
    result = pipeline.run_job({})
    assert result["status"] == "succeeded"
    assert result["wbpp_equivalence"] == "not_certified"
    assert result["native_runtime_required"] is False
    assert calls[0][0][1:3] == ["-m", "glass.wbpp_independent"]
    assert len(calls) == 1
    assert "pixinsight" not in " ".join(calls[0][0]).lower()


def test_timeout_preserves_last_atomic_progress(tmp_path, monkeypatch):
    from glass import wbpp_independent_contract as contract
    prepared = _prepared(tmp_path)
    monkeypatch.setattr(contract, "prepare_inputs", lambda request: prepared)

    def launch(command, **kwargs):
        root = Path(prepared["request"]["output_dir"])
        job = json.loads((root / "job.json").read_text())
        job.update(phase="ln:F003", stages=[{"stage": "ln:F002", "status": "succeeded"}])
        (root / "job.json").write_text(json.dumps(job))
        def wait(*, timeout):
            raise subprocess.TimeoutExpired(command, timeout)
        return SimpleNamespace(returncode=None, pid=12345, wait=wait)

    stopped = []
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(pipeline, "_terminate_owned_worker", lambda child: stopped.append(child.pid))
    result = pipeline.run_job({})
    assert result["status"] == "timed_out"
    assert result["phase"] == "ln:F003"
    assert result["stages"][0]["stage"] == "ln:F002"
    assert stopped == [12345]


@pytest.mark.parametrize("measurement_failure", [None, "no_psf", "invalid_descriptor", "cuda"])
@pytest.mark.parametrize("distortion", [False, True])
def test_assembly_uses_own_masters_cc_order_and_resamples_reference(tmp_path, monkeypatch, measurement_failure, distortion):
    from glass.engine import (
        wbpp_masters, wbpp_cosmetic, wbpp_measurement_gpu, wbpp_star_detector,
        wbpp_registration_gpu, wbpp_warp_gpu, wbpp_psf,
    )
    events, calls = [], []
    light_ids = ["L1", "L2", "L3"] + (["L4"] if measurement_failure else [])
    frames = [{"id": key, "path": key} for key in ["B1", "D1", "F1", *light_ids]]
    bindings = {"master_bias": None, "master_dark": None, "master_flat": None}

    def group(name, kind, ids, calibration):
        return {"id": name, "group_type": kind, "frame_ids": ids, "calibration": calibration,
                "master_config": {"rejection": "none"}, "shape": [8, 8], "parameters": {}}

    groups = [group("B", "bias", ["B1"], dict(bindings)),
              group("D", "dark", ["D1"], dict(bindings)),
              group("F", "flat", ["F1"], {**bindings, "master_bias": "B"})]
    light = group("L", "light", light_ids,
                  {**bindings, "master_dark": "D", "master_flat": "F"})
    light.update(binning=1, calibration_required=True, parameters={
        "ccData.enabled": True, "ccData.highSigma": 17,
        "lightOutputPedestalMode": 1, "lightOutputPedestal": 0,
        "lightOutputPedestalLimit": .0002,
    })
    params = {"minWeight": 0, "structureLayers": 5, "hotPixelFilterRadius": 1,
              "noiseReductionFilterRadius": 0, "minStructureSize": 0, "sensitivity": .5,
              "peakResponse": .5, "brightThreshold": 3., "maxStarDistortion": .6,
              "allowClusteredSources": False, "clampingThreshold": .17, "maxStars": 150,
              "distortionCorrection": distortion, "generateRejectionMaps": not distortion}
    prepared = {"request": {"wbpp_parameters": params}, "manifest": {"frames": frames},
                "groups": groups + [light], "light_groups": [light]}
    monkeypatch.setattr(pipeline, "_read_image", lambda path: np.full((8, 8), .1, np.float32))

    def build(stack, *, frame_type, master_bias, master_dark, config):
        calls.append(("master", frame_type, master_bias is not None, master_dark is not None))
        pixels = np.full((8, 8), {"bias": .01, "dark": .02, "flat": .7}[frame_type], np.float32)
        return SimpleNamespace(pixels=pixels, coverage=np.ones_like(pixels, np.uint32),
                               rejection_low=np.zeros_like(pixels, np.uint32),
                               rejection_high=np.zeros_like(pixels, np.uint32), audit={})

    monkeypatch.setattr(wbpp_masters, "build_master", build)

    def calibrate(raw, **options):
        assert options["master_bias"] is None  # The unoptimized dark contains its own bias.
        assert options["master_dark"][0, 0] == np.float32(.02)
        assert options["master_flat"][0, 0] == np.float32(.7)
        assert options["cosmetic_high_sigma"] == 17
        assert options["auto_pedestal_limit"] == .0002
        calls.append(("calibration_with_cosmetic_before_pedestal",))
        return CalibrationResult(raw, {"output_pedestal_dn": 11})

    monkeypatch.setattr(wbpp_cosmetic, "calibrate_light", calibrate)
    monkeypatch.setattr(wbpp_measurement_gpu, "config_from_wbpp", lambda p, pedestal_dn: pedestal_dn)

    def measure(image, frame_id, *, parameters, input_is_xisf):
        assert parameters == 11
        assert input_is_xisf is True
        calls.append(("measure", frame_id))
        if frame_id == "L4" and measurement_failure == "no_psf":
            raise wbpp_measurement_gpu.MeasurementError("No valid fitted sources")
        if frame_id == "L4" and measurement_failure == "cuda":
            from glass.engine.wbpp_gpu import CUDAUnavailableError
            raise CUDAUnavailableError("test backend failure")
        return {"ss": {"numberOfStars": {"L1": 12, "L2": 21, "L3": 15, "L4": 0}[frame_id],
                       "PSFSignalWeight": 1, "PSFSNR": None if frame_id == "L4" else 1, "SNR": 1, "FWHM": 4,
                       "eccentricity": .4, "median": .01, "mad": .001, "Mstar": .1},
                "ic": {"PSFSignalWeight": 1}, "audit": {}}

    monkeypatch.setattr(wbpp_measurement_gpu, "measure_calibrated_frame_gpu", measure)
    monkeypatch.setattr(wbpp_measurement_gpu, "normalize_xisf_input_gpu", lambda image: image)
    monkeypatch.setattr(wbpp_star_detector, "detect_stars_gpu",
                        lambda image, options: {"xy": np.zeros((30, 2))})
    def refine(image, detected):
        calls.append(("sa_psf",))
        return {"xy": detected["xy"] + 1, "stars": np.ones((30, 24))}

    monkeypatch.setattr(wbpp_psf, "refine_star_alignment_psf_gpu", refine)
    def match(a, b, *, settings, **kwargs):
        assert settings.max_stars == 150
        assert settings.distortion_correction is distortion
        assert np.all(a == int(distortion)) and np.all(b == int(distortion))
        if distortion:
            assert kwargs["source_star_bounds"].shape == (30, 4)
        else:
            assert kwargs == {}
        return {"matrix": np.eye(3), "audit": {}, "distortion_model": {"x": np.ones(5000)}}

    monkeypatch.setattr(wbpp_registration_gpu, "match_catalogs", match)

    def warp(image, matrix, **kwargs):
        assert kwargs["clamping_threshold"] == .17
        calls.append(("warp",))
        return SimpleNamespace(pixels=image, audit={})

    monkeypatch.setattr(wbpp_warp_gpu, "warp", warp)
    monkeypatch.setattr(wbpp_registration_gpu, "distortion_grid", lambda model, **kwargs: np.ones((2, 2, 2)))
    monkeypatch.setattr(wbpp_warp_gpu, "interpolate_coordinate_grid", lambda grid, **kwargs: np.ones((8, 8, 2)))
    def warp_coordinates(image, coordinates, *, global_matrix, **kwargs):
        assert coordinates.shape == (8, 8, 2)
        return warp(image, global_matrix, **kwargs)

    monkeypatch.setattr(wbpp_warp_gpu, "warp_coordinates", warp_coordinates)
    monkeypatch.setattr(pipeline, "_normalize_integrate", lambda *args, **kwargs: {"eligible": args[0]})
    if measurement_failure == "cuda":
        from glass.engine.wbpp_gpu import CUDAUnavailableError
        with pytest.raises(CUDAUnavailableError):
            pipeline._execute(prepared, tmp_path, lambda *args: events.append(args))
        return
    result = pipeline._execute(prepared, tmp_path, lambda *args: events.append(args))
    assert calls[:3] == [("master", "bias", False, False), ("master", "dark", False, False),
                          ("master", "flat", True, False)]
    assert (tmp_path / "master_B/rejection_low.npy").exists() is (not distortion)
    assert sum(call[0] == "warp" for call in calls) == 3
    assert sum(call[0] == "sa_psf" for call in calls) == (3 if distortion else 0)
    if distortion:
        with np.load(tmp_path / "registered/L1_distortion.npz") as model:
            np.testing.assert_array_equal(model["model/x"], np.ones(5000))
    reference_event = next(event for event in events if event[:2] == ("registration_reference", "succeeded"))
    assert reference_event[2]["source_id"] == "L2"
    assert reference_event[2]["by_group"]["L"]["source_id"] == "L2"
    assert result["eligible"] == ["L1", "L2", "L3"]
    assert result["measurement_failed_source_ids"] == (["L4"] if measurement_failure else [])
    if measurement_failure:
        assert any(event[:2] == ("measure:L4", "failed") for event in events)


def test_large_arrays_cannot_be_hidden_in_json_metadata():
    with pytest.raises(ValueError, match="artifact files"):
        pipeline._json_value({"pixels": np.zeros((100, 100))})


def test_partial_cuda_installation_fails_before_scientific_processing():
    from glass.api import GlassAPIError
    with pytest.raises(GlassAPIError, match="Missing CUDA components") as caught:
        pipeline._require_independent_backend({"available": True,
                                               "independent_components": {"calibration": True}})
    assert caught.value.code == "incomplete_installation"


def test_public_cli_schema_is_machine_readable_and_explicitly_experimental(capsys):
    from glass.agent_cli import main
    assert main(["wbpp-independent-schema"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert schema["properties"]["api_version"]["const"] == "1"
    assert schema["x-wbpp-equivalence"] == "not_certified"
    assert schema["x-profile"] == pipeline.PROFILE


def test_public_cli_rejects_missing_controls_before_output_or_cuda(tmp_path, capsys):
    from glass.agent_cli import main
    request = tmp_path / "request.json"
    output = tmp_path / "output"
    request.write_text(json.dumps({"api_version": "1", "input_root": str(tmp_path / "input"),
                                   "output_dir": str(output)}))
    assert main(["wbpp-independent-run", "--request", str(request)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "rejected"
    assert result["error"]["code"] == "explicit_parameter_required"
    assert not output.exists()


@pytest.mark.parametrize("reference_failure", [None, "integration_data", "unsupported"])
def test_candidate_ln_caches_reference_and_uses_distinct_reference_output_normalization(
        tmp_path, monkeypatch, reference_failure):
    from glass.engine import wbpp_ln_estimator as ln, wbpp_final_integration as integration
    from glass.engine import wbpp_measurement_gpu as measurement
    from glass.wbpp_independent_contract import validate_request
    request = validate_request({
        "api_version": "1", "input_root": str(tmp_path / "raw"),
        "output_dir": str(tmp_path / "output"),
        "wbpp_parameters": {"autocrop": False, "platesolve": False,
                            "fitsCoordinateConvention": 1, "pixelInterpolation": 4, "minWeight": 0},
    })
    ids = [f"L{i:03d}" for i in range(24)]
    paths, measured = {}, {}
    for index, source_id in enumerate(ids):
        path = tmp_path / (source_id + ".npy")
        np.save(path, np.full((256, 256), index / 100, np.float32), allow_pickle=False)
        paths[source_id] = str(path)
        measured[source_id] = {"ic": {"PSFSignalWeight": 24-index},
                               "ss": {"PSFSignalWeight": 24-index}}
    document = {"kind": "wbpp_subframe_measurements", "rows": [
        {"source_id": source_id, "metrics": row["ss"]} for source_id, row in measured.items()
    ]}
    calls, states = [], []

    def prepare(reference, *, config, auxiliary_target=None):
        if not config.reference_rejection:
            assert reference[0, 0] == (0 if reference_failure else .5)
        state = SimpleNamespace(index=len(states))
        states.append(state)
        calls.append(("reference", config.reference_rejection,
                      None if auxiliary_target is None else float(auxiliary_target[0, 0])))
        return state

    def estimate(reference, target, *, config, reference_state):
        calls.append(("estimate", reference_state.index, float(target[0, 0])))
        return SimpleNamespace(valid=True, reason=None, model=object(), audit={})

    monkeypatch.setattr(ln, "prepare_ln_reference_gpu", prepare)
    monkeypatch.setattr(ln, "estimate_ln_model_gpu", estimate)
    monkeypatch.setattr(pipeline, "_save_model", lambda directory, name, model: {"producer": "glass"})

    def ii_measure(image, source_id, *, weighting, inherited_metadata, relative_scale, input_is_xisf):
        assert weighting == "PSFSignalWeight"
        assert input_is_xisf is True
        assert inherited_metadata is measured[source_id]
        return {"metrics": {"PSFSignalWeight": measured[source_id]["ic"]["PSFSignalWeight"]}}

    monkeypatch.setattr(measurement, "measure_integration_frame_gpu", ii_measure)
    monkeypatch.setattr(measurement, "normalize_xisf_input_gpu", lambda image: image)

    def integrate(images, models, weights, **kwargs):
        assert len(images) == len(models) == len(weights)
        assert all(model is not None for model in models)  # No self-reference identity shortcut.
        assert kwargs["wbpp_parameters"]["rejection"] == "auto"
        calls.append(("integrate", len(images), kwargs["reference_mode"]))
        if kwargs["reference_mode"] and reference_failure == "integration_data":
            raise integration.IntegrationDataError("reference statistics undefined")
        if kwargs["reference_mode"] and reference_failure == "unsupported":
            raise integration.FinalIntegrationError("unsupported reference configuration")
        return SimpleNamespace(pixels=np.full((256, 256), .5, np.float32), audit={}, outputs={})

    monkeypatch.setattr(integration, "integrate_gpu", integrate)
    if reference_failure == "unsupported":
        with pytest.raises(integration.FinalIntegrationError, match="unsupported"):
            pipeline._normalize_integrate(ids, paths, measured, document,
                request["wbpp_parameters"], request, tmp_path, lambda *args: None, {}, [])
        assert ("integrate", 24, False) not in calls
        return
    events = []
    result = pipeline._normalize_integrate(ids, paths, measured, document,
        request["wbpp_parameters"], request, tmp_path, lambda *args: events.append(args), {}, [])
    if reference_failure:
        assert any(event[:2] == ("ln_reference", "failed") for event in events)
    assert calls[0][0:2] == ("reference", True)
    assert calls[0][2] == float(np.float32(.01))  # First non-reference target, in ranked order.
    assert ("integrate", 8, True) in calls  # Native max(3,min(20,floor(24/3))).
    assert ("integrate", 24, False) in calls
    assert len([call for call in calls if call[0] == "estimate" and call[1] == 0]) == 8
    assert len([call for call in calls if call[0] == "estimate" and call[1] == 1]) == 24
    assert ("estimate", 0, 0.0) in calls
    assert ("estimate", 1, 0.0) in calls
    assert result["included_source_ids"] == ids
