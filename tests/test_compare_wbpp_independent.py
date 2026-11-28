"""Literal comparator fixtures exercise both native export schemas without CUDA."""
from __future__ import annotations

import importlib.util
import base64
import copy
import hashlib
import json
from pathlib import Path
import struct
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import zlib

import numpy as np
import pytest
from astropy.io import fits


_SPEC = importlib.util.spec_from_file_location(
    "compare_wbpp_independent", Path(__file__).parents[1] / "benchmarks/compare_wbpp_independent.py"
)
comparator = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(comparator)

METRICS = ("FWHM", "eccentricity", "noise", "numberOfStars", "PSFSignalWeight",
           "PSFSNR", "SNR", "median", "mad", "Mstar")


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, value)
    return str(path)


def _fixture(tmp_path, monkeypatch, *, old_schema=False, ln=True, raw=False):
    independent = tmp_path / "independent"
    native = tmp_path / "native"
    native.mkdir()
    raw_pixels = np.array([[0, 1, 7], [1023, 32768, 65535]], dtype=np.uint16)
    pixels = (raw_pixels.astype(np.float64) / 65535.0).astype(np.float32)
    models = {name: np.full((2, 3), i + .25, np.float64)
              for i, name in enumerate(("scaling", "zero_offset", "bias"))}
    monkeypatch.setattr(comparator, "read_xnml", lambda path: SimpleNamespace(**models))
    monkeypatch.setattr(comparator, "read_xdrz_alignment",
                        lambda path: SimpleNamespace(matrix=np.eye(3, dtype=np.float64)))

    def master(name):
        images = []
        for index, image_id in enumerate(("integration", "rejection_low", "rejection_high")):
            value = pixels if image_id == "integration" else np.full(pixels.shape, .5, np.float32)
            file = _save(native / name / (image_id + ".npy"), value)
            images.append({"image_index": index, "id": image_id, "npy": file} if old_schema
                          else {"index": index, "image_id": image_id, "path": file})
        return {"path": str(native / (name + ".xisf")), "images": images}

    light_group = {"id": "light", "group_type": "light", "frame_ids": ["L1", "L2"],
                   "calibration_required": not raw}
    prepared = {"request": {"wbpp_parameters": {"localNormalization": ln,
                                               "fitsCoordinateConvention": 1}},
                "groups": [light_group], "light_groups": [light_group],
                "manifest": {"frames": []}}
    job = {"status": "succeeded", "native_runtime_required": False, "stages": [],
           "result": {"included_source_ids": ["L1", "L2"], "masters": {}, "outputs": {},
                      "registration_failed_source_ids": [], "ln_failed_source_ids": []}}
    evidence = {"masters": []}
    if not raw:
        evidence["masters"].append(master("masterBias_fixture"))
        prepared["groups"].insert(0, {"id": "bias", "group_type": "bias", "frame_ids": ["B1", "B2"]})
        job["result"]["masters"]["bias"] = {
            name: {"path": _save(independent / "masters" / (name + ".npy"),
                                pixels if name == "pixels" else np.ones(pixels.shape, np.uint32))}
            for name in ("pixels", "rejection_low", "rejection_high")
        }
    native_frames = []
    for index, source_id in enumerate(light_group["frame_ids"]):
        raw_path = native / (source_id + ".fits")
        fits.PrimaryHDU(raw_pixels).writeto(raw_path)
        prepared["manifest"]["frames"].append({"id": source_id, "path": str(raw_path)})
        native_pixels = str(raw_path) if raw else _save(native / (source_id + "_cal.npy"), pixels)
        metrics = {name: index + i / 8 for i, name in enumerate(METRICS)}
        frame = {"source_path": str(raw_path), "registered_path": _save(native / (source_id + "_r.npy"), pixels),
                 "descriptor": {"filePath": native_pixels, **metrics},
                 "xnml_path": str(native / (source_id + ".xnml")) if ln else None,
                 "drizzle_path": str(native / (source_id + ".xdrz"))}
        if not old_schema:
            frame["alignment_matrix"] = np.eye(3).ravel().tolist()
        native_frames.append(frame)
        _save(independent / "calibrated" / (source_id + ".npy"), pixels)
        _save(independent / "registered" / (source_id + ".npy"), pixels)
        _write_json(independent / "calibrated" / (source_id + "_measurement.json"), {"ss": metrics})
        job["stages"].append({"stage": "register:" + source_id, "status": "succeeded",
                              "detail": {"audit": {"matrix": np.eye(3).tolist()}}})
        if ln:
            (independent / "local_normalization").mkdir(exist_ok=True)
            np.savez(independent / "local_normalization" / (source_id + ".npz"), **models)
            np.savez(independent / "local_normalization" / ("candidate_" + source_id + ".npz"), **models)
    if not old_schema:
        evidence["active_frames"] = native_frames
    manifest = {"groups": [{"is_post_light": True, "active_frames": native_frames}]}
    if ln:
        evidence["masters"].append(master("LN_Reference_fixture"))
        _save(independent / "ln_reference" / "master.npy", pixels)
        job["stages"].append({"stage": "ln_reference", "status": "running",
                              "detail": {"reference_source_ids": ["L2", "L1"]}})
        rows = [{"enabled": "true", "path": row["registered_path"],
                 "localNormalizationDataPath": str(native / "ln_reference_frame_data" / (source_id + ".xnml"))}
                for row, source_id in zip(reversed(native_frames), ["L2", "L1"], strict=True)]
        if old_schema:
            evidence["ln_reference_inputs"] = rows
        else:
            root = ET.Element("xpsm", {"xmlns": "http://www.pixinsight.com/xpsm"})
            instance = ET.SubElement(root, "instance", {"class": "ImageIntegration", "enabled": "true"})
            table = ET.SubElement(instance, "table", {"id": "images"})
            for row in rows:
                tr = ET.SubElement(table, "tr")
                for key, value in row.items():
                    ET.SubElement(tr, "td", {"id": key}).text = value
            container = native / "ProcessContainer.xpsm"
            ET.ElementTree(root).write(container, encoding="utf-8")
            evidence["process_containers"] = [{"path": str(container)}]
    final = master("masterLight_fixture")
    if old_schema:
        evidence["final_outputs"] = str(native / "masterLight_fixture")
    else:
        evidence["masters"].append(final)
    for name, image_id in (("pixels", "integration"), ("rejection_low", "rejection_low"),
                           ("rejection_high", "rejection_high")):
        value = pixels if name == "pixels" else np.full(pixels.shape, .5, np.float32)
        job["result"]["outputs"][name] = _save(independent / "integration" / (image_id + ".npy"), value)
    fixture = SimpleNamespace(independent=independent, evidence=native / "native_evidence.json",
                              manifest=native / "manifest.json", prepared=prepared, job=job,
                              native_evidence=evidence, native_manifest=manifest)
    _persist(fixture)
    return fixture


def _persist(fixture):
    _write_json(fixture.independent / "prepared_request.json", fixture.prepared)
    _write_json(fixture.independent / "job.json", fixture.job)
    _write_json(fixture.evidence, fixture.native_evidence)
    _write_json(fixture.manifest, fixture.native_manifest)


def _compare(fixture):
    return comparator.compare(fixture.independent, fixture.evidence, fixture.manifest)


def _add_drizzle(fixture, *, distortion=False):
    fixture.prepared["post_groups"] = [{"parameters": {"drizzleData.enabled": True,
                                          "drizzleData.scale": 1, "drizzleData.function": 0,
                                          "drizzleData.dropShrink": .9, "drizzleData.fast": True}}]
    fixture.prepared["request"]["wbpp_parameters"]["distortionCorrection"] = distortion
    fixture.native_manifest["groups"][0]["drizzle_enabled"] = True
    fixture.job["result"]["primary_output"] = "drizzle_pixels"
    fixture.job["stages"].append({"stage": "drizzle_integration", "status": "succeeded"})
    images = []
    for name, native_name in (("pixels", "drizzle_integration"), ("weights", "drizzle_weights")):
        pixels = np.full((2, 3), .25 if name == "pixels" else .75, np.float32)
        actual = _save(fixture.independent / "drizzle" / (name + ".npy"), pixels)
        native = _save(fixture.evidence.parent / "drizzle" / (name + ".npy"), pixels)
        fixture.job["result"]["outputs"]["drizzle_" + name] = actual
        images.append({"image_id": native_name, "path": native})
    fixture.native_evidence["masters"].append({"path": "masterLight_fixture_drizzle.xisf", "images": images})
    ids = fixture.job["result"]["included_source_ids"]
    metadata = {"source_ids": ids, "locations": [.1, .2], "reference_locations": [.1, .1],
                "scales": [1., 1.5], "pedestals": [0., .001], "weights": [1., .5]}
    _write_json(fixture.independent / "drizzle" / "result.json", {"source_ids": ids, "metadata": metadata})
    smoothing = float(np.float32(.005))
    for index, frame in enumerate(fixture.native_evidence["active_frames"]):
        root = ET.Element("xdrz", {"version": "1.1", "xmlns": "http://www.pixinsight.com/xdrz"})
        ET.SubElement(root, "SourceImage").text = frame["descriptor"]["filePath"]
        ET.SubElement(root, "AlignmentTargetImage").text = frame["registered_path"]
        ET.SubElement(root, "ReferenceGeometry", {"width": "3", "height": "2"})
        ET.SubElement(root, "AlignmentOrigin", {"x": "0.5", "y": "0.5"})
        ET.SubElement(root, "AlignmentMatrix").text = ",".join(map(str, np.eye(3).ravel()))
        for name, native_name in (("locations", "LocationEstimates"),
                                  ("reference_locations", "ReferenceLocation"),
                                  ("scales", "ScaleFactors"), ("pedestals", "Pedestal"),
                                  ("weights", "Weights")):
            ET.SubElement(root, native_name).text = str(metadata[name][index])
        if distortion:
            model = {"format": "glass_tps_ddm_v1", "matrix": np.eye(3).tolist(),
                     "inverse_matrix": np.eye(3).tolist()}
            for key, tag in (("matrix", "AlignmentReferenceMatrix"),
                             ("inverse_matrix", "AlignmentInverseReferenceMatrix")):
                ET.SubElement(root, tag).text = ",".join(map(str, np.asarray(model[key]).ravel()))
            for axis, (key, tag) in enumerate((("x", "AlignmentSplineX"), ("y", "AlignmentSplineY"),
                                              ("inverse_x", "AlignmentInverseSplineX"),
                                              ("inverse_y", "AlignmentInverseSplineY"))):
                nodes = np.arange(6, dtype=np.float64) / 8
                coefficients = np.arange(6, dtype=np.float64) / 16 + axis
                model[key] = {"count": 3, "normalization": [10., 20., .5],
                              "values": np.concatenate((nodes, coefficients)).tolist()}
                payload = (b"PCLSSPLB" + struct.pack("<q", 1)
                           + struct.pack("<qqdq5dq", 101, 2, smoothing, 1, 0., 0., 10., 20., .5, 3)
                           + nodes.tobytes() + np.zeros(3, np.float64).tobytes()
                           + struct.pack("<qq", 0, 6) + coefficients.tobytes())
                spline = ET.SubElement(root, tag)
                serialization = ET.SubElement(spline, "Serialization", {"format": "binary"})
                if axis % 2:
                    serialization.set("compression", "zlib+sh")
                    serialization.set("itemSize", "8")
                    shuffled = np.frombuffer(payload, np.uint8).reshape(-1, 8).T.tobytes()
                    block = ET.SubElement(serialization, "Subblock", {"uncompressedSize": str(len(payload))})
                    block.text = base64.b64encode(zlib.compress(shuffled)).decode("ascii")
                else:
                    serialization.text = base64.b64encode(payload).decode("ascii")
            _write_json(fixture.independent / "registered" / (ids[index] + "_distortion.json"), model)
            fixture.job["stages"][index]["detail"]["audit"]["matching"] = {"distortion": {"smoothing": smoothing}}
        ET.ElementTree(root).write(frame["drizzle_path"], encoding="utf-8")
    _persist(fixture)


@pytest.mark.parametrize("old_schema,ln,raw", [(True, True, False), (False, True, False),
                                             (False, False, False), (False, True, True),
                                             (False, False, True)])
def test_supported_pipeline_schemas(tmp_path, monkeypatch, old_schema, ln, raw):
    fixture = _fixture(tmp_path, monkeypatch, old_schema=old_schema, ln=ln, raw=raw)
    report = _compare(fixture)
    assert report["pipeline_literal_match"] is True
    assert report["final_literal_match"] is True
    assert len(report["calibration"]) == len(report["registration"]) == 2
    assert len(report["normalization_models"]) == len(report["candidate_models"]) == (2 if ln else 0)
    assert report["alignment_or_intensity_fitting"] is report["border_pixels_excluded"] is False
    if ln:
        assert report["reference"]["native_source_ids"] == ["L2", "L1"]
    if raw:
        assert report["masters"] == {}
        assert report["calibration"]["L1"]["stage"] == "raw_passthrough"
        assert report["calibration"]["L1"]["representation_conversion"] == "uint16_fits_to_normalized_float32"


def test_lightweight_progress_sidecars_keep_scientific_comparison_strict(tmp_path, monkeypatch):
    from glass.api import GlassAPIError
    from glass.wbpp_independent import _ProgressWriter
    fixture = _fixture(tmp_path, monkeypatch)
    writer = _ProgressWriter(fixture.independent / "job.json", fixture.job)
    writer.write()
    assert all("detail" not in event for event in fixture.job["stages"])
    assert _compare(fixture)["pipeline_literal_match"] is True
    event = next(e for e in fixture.job["stages"] if e["stage"].startswith("register:"))
    path = fixture.independent / event["detail_path"]
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(GlassAPIError, match="byte count"):
        _compare(fixture)


@pytest.mark.parametrize("artifact", ["registered/L1.npy", "local_normalization/L1.npz",
                                     "local_normalization/candidate_L1.npz", "ln_reference/master.npy"])
def test_missing_required_artifacts_cannot_pass(tmp_path, monkeypatch, artifact):
    fixture = _fixture(tmp_path, monkeypatch)
    (fixture.independent / artifact).unlink()
    with pytest.raises(FileNotFoundError):
        _compare(fixture)


@pytest.mark.parametrize("artifact", ["native_reference", "native_model", "independent_model",
                                     "native_operation", "independent_operation"])
def test_disabled_ln_cannot_hide_existing_artifacts(tmp_path, monkeypatch, artifact):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    if artifact == "native_reference":
        fixture.native_evidence["masters"].append({"path": "LN_Reference_unexpected.xisf", "images": []})
    elif artifact == "native_model":
        fixture.native_evidence["active_frames"][0]["xnml_path"] = "unexpected.xnml"
    elif artifact == "native_operation":
        fixture.native_evidence["operations"] = [{"name": "Local Normalization", "status": 2}]
    elif artifact == "independent_operation":
        fixture.job["stages"].append({"stage": "local_normalization", "status": "succeeded"})
    else:
        path = fixture.independent / "local_normalization"
        path.mkdir()
        np.savez(path / "L1.npz", scaling=np.ones(1))
    _persist(fixture)
    with pytest.raises(ValueError, match="disabled.*artifacts"):
        _compare(fixture)


def test_ln_enabled_requires_native_reference(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch)
    fixture.native_evidence["masters"] = [row for row in fixture.native_evidence["masters"]
                                          if not Path(row["path"]).name.startswith("LN_Reference")]
    _persist(fixture)
    with pytest.raises(ValueError, match="LN_Reference"):
        _compare(fixture)


def test_disabled_ln_is_compatible_with_explicit_skipped_event(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    fixture.job["stages"].append({"stage": "local_normalization", "status": "skipped"})
    _persist(fixture)
    assert _compare(fixture)["pipeline_literal_match"] is True


def test_same_count_different_source_selection_cannot_pass(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    fixture.job["result"]["included_source_ids"] = ["L1", "other"]
    _persist(fixture)
    assert _compare(fixture)["pipeline_literal_match"] is False


def test_light_only_cannot_skip_native_calibration_masters(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch, raw=True)
    fixture.native_evidence["masters"].append({"path": "masterBias_unexpected.xisf", "images": []})
    _persist(fixture)
    with pytest.raises(ValueError, match="master stages differ"):
        _compare(fixture)


def test_missing_ln_table_cannot_be_inferred_from_candidate_files(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch)
    fixture.native_evidence.pop("process_containers")
    _persist(fixture)
    with pytest.raises(ValueError, match="input table.*missing"):
        _compare(fixture)


@pytest.mark.parametrize("artifact", ["calibrated/L1.npy", "registered/L1.npy", "integration/integration.npy"])
def test_one_ulp_at_border_fails_full_pipeline(tmp_path, monkeypatch, artifact):
    fixture = _fixture(tmp_path, monkeypatch, raw=True, ln=False)
    path = fixture.independent / artifact
    data = np.load(path)
    data[0, 0] = np.nextafter(data[0, 0], np.float32(1))
    np.save(path, data)
    report = _compare(fixture)
    assert report["pipeline_literal_match"] is False
    assert report["pipeline_with_measurement_roundoff"] is False
    if artifact.startswith("integration"):
        assert report["final_literal_match"] is False


@pytest.mark.parametrize("ulps", [1, 8, 9])
def test_measurement_roundoff_is_separate_from_literal_gate(tmp_path, monkeypatch, ulps):
    fixture = _fixture(tmp_path, monkeypatch)
    metrics = fixture.native_evidence["active_frames"][0]["descriptor"]
    for _ in range(ulps):
        metrics["noise"] = float(np.nextafter(metrics["noise"], np.inf))
    _persist(fixture)
    report = _compare(fixture)
    assert report["pipeline_literal_match"] is False
    assert report["final_literal_match"] is True
    assert report["pipeline_with_measurement_roundoff"] is (ulps <= 8)
    assert report["measurement_roundoff"]["changed_metrics"]["L1"]["noise"]["float64_ulps"] == ulps


@pytest.mark.parametrize("name,actual,native", [
    ("numberOfStars", 100., float(np.nextafter(100., np.inf))),
    ("noise", None, 1.), ("noise", True, 1.), ("noise", 1., float("inf")),
    ("noise", float("nan"), 1.), ("noise", "1", 1.),
])
def test_measurement_roundoff_rejects_discrete_missing_or_nonfinite_values(name, actual, native):
    result = comparator.assess_measurement_roundoff({"L1": {name: {"actual": actual, "native": native}}})
    assert result["all_within_bound"] is False


@pytest.mark.parametrize("actual,native,ulps", [(-1., np.nextafter(-1., 0), 1),
                                               (-0., 0., 0),
                                               (-5e-324, 5e-324, 2)])
def test_measurement_roundoff_signed_values(actual, native, ulps):
    result = comparator.assess_measurement_roundoff({"L1": {"noise": {"actual": actual, "native": native}}})
    assert result["all_within_bound"] is True
    if ulps:
        assert result["changed_metrics"]["L1"]["noise"]["float64_ulps"] == ulps
    else:
        assert result["exact_metric_count"] == 1


def test_measurement_roundoff_cannot_hide_selection_change(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    fixture.job["result"]["included_source_ids"] = ["L1", "other"]
    _persist(fixture)
    report = _compare(fixture)
    assert report["measurement_roundoff"]["all_within_bound"] is True
    assert report["pipeline_with_measurement_roundoff"] is False


def test_measurements_and_matrix_require_exact_values(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    fixture.native_evidence["active_frames"][0]["descriptor"]["FWHM"] = 1e-30
    fixture.job["stages"][0]["detail"]["audit"]["matrix"][0][2] = 1e-30
    _persist(fixture)
    report = _compare(fixture)
    assert report["measurements"]["L1"]["FWHM"]["equal"] is False
    assert report["registration"]["L1"]["matrix"]["literal_match"] is False
    assert report["pipeline_literal_match"] is False


def test_ln_candidate_order_is_not_sorted_to_match(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch)
    fixture.job["stages"][-1]["detail"]["reference_source_ids"] = ["L1", "L2"]
    _persist(fixture)
    report = _compare(fixture)
    assert report["reference"]["same_selection"] is False
    assert report["pipeline_literal_match"] is False


def test_raw_descriptor_must_bind_same_source(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch, raw=True)
    fixture.native_evidence["active_frames"][0]["descriptor"]["filePath"] = "another.fits"
    _persist(fixture)
    with pytest.raises(ValueError, match="original input"):
        _compare(fixture)


def test_final_master_binding_must_be_unique(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    fixture.native_evidence["masters"].append(fixture.native_evidence["masters"][-1])
    _persist(fixture)
    with pytest.raises(ValueError, match="masterLight.*ambiguous"):
        _compare(fixture)


@pytest.mark.parametrize("actual,expected", [
    (np.array([0.], np.float32), np.array([-0.], np.float32)),
    (np.array([np.nan], np.float32), np.array([np.nan], np.float32)),
    (np.array([1.], np.float32), np.array([1.], np.float64)),
])
def test_literal_comparison_preserves_signed_zero_nonfinite_and_dtype(actual, expected):
    assert comparator.compare_arrays(actual, expected)["literal_match"] is False


@pytest.mark.parametrize("ln,distortion", [(False, False), (True, True)])
def test_complete_drizzle_and_tps_products_are_exact(tmp_path, monkeypatch, ln, distortion):
    fixture = _fixture(tmp_path, monkeypatch, ln=ln)
    _add_drizzle(fixture, distortion=distortion)
    report = _compare(fixture)
    assert report["pipeline_literal_match"] is True
    assert report["final_literal_match"] is True
    assert set(report["drizzle"]) == {"pixels", "weights"}
    assert set(report["drizzle_metadata"]) == {"locations", "reference_locations", "scales", "pedestals", "weights"}
    if distortion:
        tps = report["registration"]["L1"]["distortion"]
        for name in ("x", "y", "inverse_x", "inverse_y"):
            assert tps[name]["nodes"]["samples"] == 6
            assert tps[name]["coefficients"]["samples"] == 6
            assert tps[name]["normalization"]["samples"] == 3
            assert tps[name]["count"]["literal_match"] is True


@pytest.mark.parametrize("corrupt", [False, True])
def test_complete_tps_npz_artifact_is_verified_and_compared(tmp_path, monkeypatch, corrupt):
    from glass.wbpp_independent import _save_distortion_model
    fixture = _fixture(tmp_path, monkeypatch, ln=True)
    _add_drizzle(fixture, distortion=True)

    def arrays(value):
        if isinstance(value, dict):
            return {key: arrays(item) for key, item in value.items()}
        return np.asarray(value, dtype=np.float64) if isinstance(value, list) else value

    directory = fixture.independent / "registered"
    for path in directory.glob("*_distortion.json"):
        model = arrays(json.loads(path.read_text()))
        _save_distortion_model(directory, path.stem, model)
    if corrupt:
        with (directory / "L1_distortion.npz").open("ab") as stream:
            stream.write(b"changed")
        with pytest.raises(ValueError, match="artifact hash mismatch"):
            _compare(fixture)
    else:
        report = _compare(fixture)
        assert report["pipeline_literal_match"] is True
        assert report["registration"]["L1"]["distortion"]["coefficients_sha256"]


@pytest.mark.parametrize("product", ["pixels", "weights"])
def test_drizzle_border_difference_fails_final_comparison(tmp_path, monkeypatch, product):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    _add_drizzle(fixture)
    path = fixture.independent / "drizzle" / (product + ".npy")
    pixels = np.load(path)
    pixels[-1, -1] = np.nextafter(pixels[-1, -1], np.float32(1))
    np.save(path, pixels)
    report = _compare(fixture)
    assert report["drizzle"][product]["different"] == 1
    assert report["pipeline_literal_match"] is report["final_literal_match"] is False


@pytest.mark.parametrize("axis", ["x", "y", "inverse_x", "inverse_y"])
@pytest.mark.parametrize("position", [0, 11])
def test_every_tps_node_and_coefficient_direction_is_compared(tmp_path, monkeypatch, axis, position):
    fixture = _fixture(tmp_path, monkeypatch)
    _add_drizzle(fixture, distortion=True)
    path = fixture.independent / "registered" / "L1_distortion.json"
    model = json.loads(path.read_text())
    model[axis]["values"][position] = float(np.nextafter(model[axis]["values"][position], np.inf))
    _write_json(path, model)
    report = _compare(fixture)
    key = "nodes" if position == 0 else "coefficients"
    assert report["registration"]["L1"]["distortion"][axis][key]["different"] == 1
    assert report["pipeline_literal_match"] is False
    assert report["final_literal_match"] is True


@pytest.mark.parametrize("matrix", ["matrix", "inverse_matrix"])
def test_tps_reference_matrices_are_compared(tmp_path, monkeypatch, matrix):
    fixture = _fixture(tmp_path, monkeypatch)
    _add_drizzle(fixture, distortion=True)
    path = fixture.independent / "registered" / "L1_distortion.json"
    model = json.loads(path.read_text())
    model[matrix][0][0] = float(np.nextafter(model[matrix][0][0], np.inf))
    _write_json(path, model)
    report = _compare(fixture)
    assert report["registration"]["L1"]["distortion"][matrix]["literal_match"] is False
    assert report["pipeline_literal_match"] is False


def test_drizzle_xdrz_matrix_takes_precedence_over_export_summary(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    _add_drizzle(fixture)
    frame = fixture.native_evidence["active_frames"][0]
    root = ET.parse(frame["drizzle_path"])
    matrix = next(row for row in root.getroot() if row.tag.endswith("AlignmentMatrix"))
    matrix.text = "1,0,1e-30,0,1,0,0,0,1"
    root.write(frame["drizzle_path"])
    report = _compare(fixture)
    assert report["registration"]["L1"]["matrix"]["literal_match"] is False
    assert report["pipeline_literal_match"] is False


@pytest.mark.parametrize("missing", ["native_weights", "independent_weights", "tps_model", "xdrz"])
def test_drizzle_cannot_skip_required_geometry_or_products(tmp_path, monkeypatch, missing):
    fixture = _fixture(tmp_path, monkeypatch)
    _add_drizzle(fixture, distortion=True)
    if missing == "native_weights":
        fixture.native_evidence["masters"][-1]["images"].pop()
        _persist(fixture)
    else:
        path = {"independent_weights": fixture.independent / "drizzle" / "weights.npy",
                "tps_model": fixture.independent / "registered" / "L1_distortion.json",
                "xdrz": Path(fixture.native_evidence["active_frames"][0]["drizzle_path"])}[missing]
        path.unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        _compare(fixture)


def test_disabled_distortion_cannot_hide_tps_geometry(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch)
    _add_drizzle(fixture, distortion=True)
    fixture.prepared["request"]["wbpp_parameters"]["distortionCorrection"] = False
    _persist(fixture)
    with pytest.raises(ValueError, match="disabled.*TPS"):
        _compare(fixture)


def test_disabled_drizzle_cannot_hide_products(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch)
    _add_drizzle(fixture)
    fixture.prepared["post_groups"][0]["parameters"]["drizzleData.enabled"] = False
    fixture.native_manifest["groups"][0]["drizzle_enabled"] = False
    _persist(fixture)
    with pytest.raises(ValueError, match="disabled.*products"):
        _compare(fixture)


@pytest.mark.parametrize("name", ["locations", "reference_locations", "scales", "pedestals", "weights"])
def test_drizzle_metadata_requires_literal_equality(tmp_path, monkeypatch, name):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    _add_drizzle(fixture)
    path = fixture.independent / "drizzle" / "result.json"
    result = json.loads(path.read_text())
    result["metadata"][name][0] = float(np.nextafter(result["metadata"][name][0], np.inf))
    _write_json(path, result)
    report = _compare(fixture)
    assert report["drizzle_metadata"][name]["different"] == 1
    assert report["pipeline_literal_match"] is False


@pytest.mark.parametrize("index,expected_match", [(0, True), (1, False)])
def test_omitted_xdrz_pedestal_means_exactly_zero(tmp_path, monkeypatch, index, expected_match):
    fixture = _fixture(tmp_path, monkeypatch)
    _add_drizzle(fixture)
    path = fixture.native_evidence["active_frames"][index]["drizzle_path"]
    tree = ET.parse(path)
    root = tree.getroot()
    root.remove(next(row for row in root if row.tag.endswith("Pedestal")))
    tree.write(path)
    report = _compare(fixture)
    assert report["drizzle_metadata"]["pedestals"]["literal_match"] is expected_match
    assert report["pipeline_literal_match"] is expected_match


def test_tps_binary_truncation_cannot_hide_coefficients(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch)
    _add_drizzle(fixture, distortion=True)
    path = fixture.native_evidence["active_frames"][0]["drizzle_path"]
    tree = ET.parse(path)
    spline = next(row for row in tree.getroot() if row.tag.endswith("AlignmentSplineX"))
    serialization = spline[0]
    serialization.text = base64.b64encode(base64.b64decode(serialization.text)[:-8]).decode("ascii")
    tree.write(path)
    with pytest.raises(ValueError, match="incomplete native TPS coefficients"):
        _compare(fixture)


def _digest_record(path):
    return {"path": str(path), "storage": "canonical_pixel_digest", "sha256": comparator._hash(path),
            **comparator.pixel_digest(path, rows_per_chunk=1)}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pixel_and_npy_digests_match_full_canonical_bytes(tmp_path, dtype):
    pixels = np.arange(35, dtype=dtype).reshape(7, 5) / dtype(17)
    pixels[0, 0] = dtype(-0.)
    path = tmp_path / "actual.npy"
    np.save(path, pixels)
    result = comparator.pixel_digest(path, rows_per_chunk=2)
    assert result["pixel_sha256"] == hashlib.sha256(pixels.astype(pixels.dtype.newbyteorder("<")).tobytes()).hexdigest()
    assert result["npy_sha256"] == comparator._hash(path)
    assert result["shape"] == [7, 5]
    assert result["samples"] == 35 and result["nonfinite"] == 0


def test_streaming_comparison_includes_every_row_and_border(tmp_path, monkeypatch):
    actual = np.arange(35, dtype=np.float64).reshape(7, 5)
    expected = actual.copy()
    actual[-1, -1] = np.nextafter(actual[-1, -1], np.inf)
    actual[2, 0] = -3
    _save(tmp_path / "actual.npy", actual)
    _save(tmp_path / "native.npy", expected)
    rows_seen = []
    compare_arrays = comparator.compare_arrays

    def compare_chunk(left, right):
        rows_seen.append(left.shape[0])
        return compare_arrays(left, right)

    monkeypatch.setattr(comparator, "compare_arrays", compare_chunk)
    result = comparator.compare_files(tmp_path / "actual.npy", tmp_path / "native.npy", rows_per_chunk=2)
    assert sum(rows_seen) == 7 and max(rows_seen) <= 2
    assert result["different"] == 2 and result["samples"] == 35
    assert result["max_abs_error"] == 13
    assert result["literal_match"] is False


@pytest.mark.parametrize("mutation", [None, "border", "signed_zero", "nan"])
def test_deleted_native_digest_evidence_remains_strict(tmp_path, mutation):
    pixels = np.ones((5, 3), dtype=np.float32)
    pixels[0, 0] = 0.
    actual = tmp_path / "actual.npy"
    native = tmp_path / "native.npy"
    np.save(native, pixels)
    record = _digest_record(native)
    native.unlink()
    if mutation == "border":
        pixels[-1, -1] = np.nextafter(pixels[-1, -1], np.float32(2))
    elif mutation == "signed_zero":
        pixels[0, 0] = -0.
    elif mutation == "nan":
        pixels[0, 0] = np.nan
    np.save(actual, pixels)
    report = comparator.compare_files(actual, record, rows_per_chunk=2)
    assert report["literal_match"] is (mutation is None)
    if mutation is not None:
        assert report["reason"] == "pixel_digest_mismatch"
        assert report["different"] is report["max_abs_error"] is None
    else:
        assert report["different"] == 0


def test_matching_nonfinite_digest_cannot_pass(tmp_path):
    path = tmp_path / "nonfinite.npy"
    np.save(path, np.array([[1., np.nan, np.inf]], np.float32))
    record = _digest_record(path)
    result = comparator.compare_files(path, record)
    assert result["different"] == 0
    assert result["native_nonfinite"] == result["nonfinite"] == 2
    assert result["literal_match"] is False
    record.pop("nonfinite")
    with pytest.raises(ValueError, match="incomplete"):
        comparator.compare_files(path, record)


def _write_multi_xisf(path, images):
    root = ET.Element("xisf", {"xmlns": "http://www.pixinsight.com/xisf"})
    offset = 4096
    for name, pixels in images:
        ET.SubElement(root, "Image", {"id": name, "geometry": f"{pixels.shape[1]}:{pixels.shape[0]}:1",
                      "sampleFormat": "Float32" if pixels.dtype.itemsize == 4 else "Float64",
                      "location": f"attachment:{offset}:{pixels.nbytes}"})
        offset += pixels.nbytes
    header = ET.tostring(root, encoding="utf-8")
    with path.open("wb") as stream:
        stream.write(b"XISF0100" + struct.pack("<Q", len(header)) + header)
        stream.write(bytes(4096 - stream.tell()))
        for name, pixels in images:
            stream.write(pixels.astype(pixels.dtype.newbyteorder("<")).tobytes())


def test_multi_image_xisf_reads_correct_plane_without_export(tmp_path):
    pixels = np.arange(15, dtype=np.float32).reshape(3, 5)
    path = tmp_path / "master.xisf"
    _write_multi_xisf(path, [("integration", pixels + 1), ("rejection_low", pixels)])
    actual = tmp_path / "actual.npy"
    np.save(actual, pixels)
    record = {"path": str(path), "image_index": 1, "image_id": "rejection_low"}
    report = comparator.compare_files(actual, record, rows_per_chunk=1)
    assert report["literal_match"] is True
    assert comparator.pixel_digest(record)["npy_sha256"] == comparator._hash(actual)
    record["image_index"] = 0
    with pytest.raises(ValueError, match="ID"):
        comparator.compare_files(actual, record)


def _add_preprocessing(fixture, *, digest=False):
    fixture.prepared["request"]["wbpp_parameters"]["linearPatternSubtraction"] = True
    fixture.prepared["light_groups"][0]["parameters"] = {"ccData.CCTemplate": "full200_cc"}
    for index, frame in enumerate(fixture.native_evidence["active_frames"]):
        source_id = "L" + str(index + 1)
        original = frame["descriptor"]["filePath"]
        paths = {"calibration": original, "registration": frame["registered_path"]}
        pixels = np.load(original)
        for stage, directory, shift in (("linear_pattern", "linear_pattern_corrected", .03125),
                                         ("cosmetic_template", "cosmetic_corrected", .0625)):
            value = pixels + np.float32(shift)
            native_path = fixture.evidence.parent / (source_id + "_" + stage + ".npy")
            _save(native_path, value)
            _save(fixture.independent / directory / (source_id + ".npy"), value)
            paths[stage] = str(native_path)
        frame["descriptor"]["filePath"] = paths["cosmetic_template"]
        frame["processed_paths"] = {key: _digest_record(Path(path)) if digest else path
                                     for key, path in paths.items()}
    reference = np.full((2, 3), .25, np.float32)
    native_reference = fixture.evidence.parent / "lps_reference.npy"
    _save(native_reference, reference)
    _save(fixture.independent / "linear_pattern_reference" / "master.npy", reference)
    fixture.native_evidence["linear_pattern_reference"] = {"images": [
        {"image_id": "integration", "path": str(native_reference)}]}
    fixture.native_evidence["all_frames"] = copy.deepcopy(fixture.native_evidence["active_frames"])
    fixture.native_evidence["frame_outcomes"] = {key: [] for key in (
        "measurement_failed", "frame_selection_rejected", "registration_failed", "normalization_failed")}
    _persist(fixture)


@pytest.mark.parametrize("digest", [False, True])
def test_ic_lps_and_cc_are_compared_as_distinct_complete_images(tmp_path, monkeypatch, digest):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    _add_preprocessing(fixture, digest=digest)
    if digest:
        for frame in fixture.native_evidence["all_frames"]:
            for record in frame["processed_paths"].values():
                Path(record["path"]).unlink()
    report = _compare(fixture)
    assert report["pipeline_literal_match"] is True
    assert len(report["calibration"]) == len(report["linear_pattern"]) == len(report["cosmetic_template"]) == 2
    assert report["linear_pattern_reference"]["integration"]["literal_match"] is True
    assert report["calibration"]["L1"]["native_path"] != report["cosmetic_template"]["L1"]["native_path"]


@pytest.mark.parametrize("stage", ["calibration", "linear_pattern", "cosmetic_template"])
def test_postprocessing_cannot_hide_a_mismatching_intermediate(tmp_path, monkeypatch, stage):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    _add_preprocessing(fixture)
    directory = {"calibration": "calibrated", "linear_pattern": "linear_pattern_corrected",
                 "cosmetic_template": "cosmetic_corrected"}[stage]
    path = fixture.independent / directory / "L1.npy"
    pixels = np.load(path)
    pixels[-1, -1] = np.nextafter(pixels[-1, -1], np.float32(2))
    np.save(path, pixels)
    report = _compare(fixture)
    assert report[stage]["L1"]["different"] == 1
    assert report["pipeline_literal_match"] is False


def test_cc_descriptor_cannot_stand_in_for_missing_ic_evidence(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    _add_preprocessing(fixture)
    for frame in fixture.native_evidence["all_frames"]:
        frame["processed_paths"].pop("calibration")
    _persist(fixture)
    with pytest.raises(ValueError, match="ImageCalibration intermediate"):
        _compare(fixture)


def _exclude_first_frame(fixture, reason):
    source_path = fixture.native_evidence["all_frames"][0]["source_path"]
    outcomes = fixture.native_evidence["frame_outcomes"]
    outcomes[reason] = [source_path]
    native_frame = fixture.native_evidence["all_frames"][0]
    if reason in ("measurement_failed", "frame_selection_rejected"):
        outcomes["frame_selection_rejected"] = [source_path]
        fixture.job["result"]["frame_selection_rejected_source_ids"] = ["L1"]
    if reason == "measurement_failed":
        fixture.job["result"]["measurement_failed_source_ids"] = ["L1"]
        native_frame["descriptor"] = {"filePath": native_frame["descriptor"]["filePath"], "failed": True}
        _write_json(fixture.independent / "calibrated" / "L1_measurement.json", {"failed": True, "ss": {}})
    if reason == "registration_failed":
        fixture.job["result"]["registration_failed_source_ids"] = ["L1"]
    if reason == "normalization_failed":
        fixture.job["result"]["ln_failed_source_ids"] = ["L1"]
        (fixture.independent / "local_normalization" / "L1.npz").unlink()
        native_frame["xnml_path"] = None
    else:
        (fixture.independent / "registered" / "L1.npy").unlink()
        fixture.job["stages"] = [row for row in fixture.job["stages"] if row["stage"] != "register:L1"]
        native_frame["registered_path"] = None
        native_frame["processed_paths"].pop("registration")
    fixture.native_evidence["active_frames"] = fixture.native_evidence["active_frames"][1:]
    fixture.native_manifest["groups"][0]["active_frames"] = fixture.native_evidence["active_frames"]
    fixture.job["result"]["included_source_ids"] = ["L2"]
    _persist(fixture)


@pytest.mark.parametrize("reason", ["measurement_failed", "frame_selection_rejected",
                                    "registration_failed", "normalization_failed"])
def test_scientific_exclusions_match_by_stage_and_keep_all_preprocessing(tmp_path, monkeypatch, reason):
    fixture = _fixture(tmp_path, monkeypatch, ln=reason == "normalization_failed")
    _add_preprocessing(fixture)
    _exclude_first_frame(fixture, reason)
    report = _compare(fixture)
    assert report["pipeline_literal_match"] is True
    assert report["frame_outcomes"][reason]["actual_source_ids"] == ["L1"]
    assert report["frame_outcomes"][reason]["native_source_ids"] == ["L1"]
    assert len(report["calibration"]) == len(report["linear_pattern"]) == len(report["cosmetic_template"]) == 2
    assert report["native_active_count"] == 1
    assert len(report["registration"]) == (2 if reason == "normalization_failed" else 1)


def test_same_final_selection_different_failure_stage_cannot_pass(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    _add_preprocessing(fixture)
    _exclude_first_frame(fixture, "measurement_failed")
    fixture.native_evidence["frame_outcomes"]["measurement_failed"] = []
    fixture.native_evidence["all_frames"][0]["descriptor"]["failed"] = False
    _persist(fixture)
    report = _compare(fixture)
    assert report["frame_outcomes"]["included"]["literal_match"] is True
    assert report["frame_outcomes"]["measurement_failed"]["literal_match"] is False
    assert report["pipeline_literal_match"] is False


def test_excluded_frames_require_explicit_native_outcome_evidence(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    _add_preprocessing(fixture)
    _exclude_first_frame(fixture, "frame_selection_rejected")
    fixture.native_evidence.pop("frame_outcomes")
    _persist(fixture)
    with pytest.raises(ValueError, match="explicit native frame_outcomes"):
        _compare(fixture)


def test_lps_reference_unrequested_maps_require_explicit_native_control(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    _add_preprocessing(fixture)
    path = fixture.independent / "linear_pattern_reference" / "rejection_low.npy"
    _save(path, np.zeros((2, 3), np.float32))
    with pytest.raises(KeyError, match="rejection_low"):
        _compare(fixture)
    fixture.native_evidence["linear_pattern_reference"]["generate_rejection_maps"] = False
    _persist(fixture)
    report = _compare(fixture)
    assert report["pipeline_literal_match"] is True
    assert report["linear_pattern_reference"]["rejection_low"] == {
        "native_requested": False, "comparison": "native_product_not_requested", "independent_path": str(path)}


def test_existing_lps_reference_map_is_always_compared(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch, ln=False)
    _add_preprocessing(fixture)
    evidence = fixture.native_evidence["linear_pattern_reference"]
    evidence["generate_rejection_maps"] = False
    path = fixture.independent / "linear_pattern_reference" / "rejection_low.npy"
    _save(path, np.zeros((2, 3), np.float32))
    native_path = fixture.evidence.parent / "reference_rejection_low.npy"
    _save(native_path, np.ones((2, 3), np.float32))
    evidence["images"].append({"image_id": "rejection_low", "path": str(native_path)})
    _persist(fixture)
    report = _compare(fixture)
    assert report["linear_pattern_reference"]["rejection_low"]["different"] == 6
    assert report["pipeline_literal_match"] is False


def _add_normalized_images(fixture):
    fixture.prepared["request"]["wbpp_parameters"]["localNormalizationGenerateImages"] = True
    for index, frame in enumerate(fixture.native_evidence["active_frames"]):
        source_id = "L" + str(index + 1)
        pixels = np.load(frame["registered_path"]) + np.float32(.125)
        native_path = fixture.evidence.parent / (source_id + "_normalized.npy")
        _save(native_path, pixels)
        _save(fixture.independent / "local_normalization" / (source_id + "_normalized.npy"), pixels)
        frame["processed_paths"] = {"normalization": str(native_path)}
    _persist(fixture)


@pytest.mark.parametrize("changed", [False, True])
def test_requested_normalized_images_are_compared(tmp_path, monkeypatch, changed):
    fixture = _fixture(tmp_path, monkeypatch)
    _add_normalized_images(fixture)
    if changed:
        path = fixture.independent / "local_normalization" / "L1_normalized.npy"
        pixels = np.load(path)
        pixels[-1, -1] = np.nextafter(pixels[-1, -1], np.float32(2))
        _save(path, pixels)
    report = _compare(fixture)
    assert len(report["normalized_images"]) == 2
    assert report["pipeline_literal_match"] is not changed
    assert report["normalized_images"]["L1"]["different"] == int(changed)


def test_requested_normalized_images_require_native_evidence(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch)
    fixture.prepared["request"]["wbpp_parameters"]["localNormalizationGenerateImages"] = True
    _persist(fixture)
    with pytest.raises(ValueError, match="native normalized image evidence"):
        _compare(fixture)


def test_disabled_normalized_images_cannot_have_image_artifacts(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch)
    _add_normalized_images(fixture)
    fixture.prepared["request"]["wbpp_parameters"]["localNormalizationGenerateImages"] = False
    _persist(fixture)
    with pytest.raises(ValueError, match="normalized image generation is disabled"):
        _compare(fixture)
