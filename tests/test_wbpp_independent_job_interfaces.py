import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import uuid

from astropy.io import fits
import numpy as np
import pytest

from glass import api
from glass.agent_cli import main
from glass.wbpp_independent import PROFILE, _main
from tests.test_wbpp_independent_contract import frames, request


def _job(tmp_path, *, status="running", result=None):
    identity = str(uuid.uuid4())
    job = {"api_version": "1", "profile": PROFILE, "job_id": identity, "status": status,
           "output_dir": str(tmp_path), "phase": "starting", "stages": [], "result": result,
           "error": None}
    api._atomic_json(tmp_path / "job.json", job)
    return job


def test_cli_preflight_describes_actual_plan_without_opening_an_output_job(tmp_path, capsys):
    source = tmp_path / "input"
    source.mkdir()
    for i in range(3):
        header = fits.Header({"IMAGETYP": "Light", "EXPTIME": 60., "FILTER": "L",
                              "XBINNING": 1, "YBINNING": 1, "INSTRUME": "synthetic",
                              "GAIN": 100, "OFFSET": 10})
        fits.PrimaryHDU(np.zeros((320, 384), dtype=np.uint16), header=header).writeto(source / f"L{i}.fits")
    output = tmp_path / "output"
    request = {"api_version": "1", "input_root": str(source), "output_dir": str(output),
               "wbpp_parameters": {"autocrop": False, "platesolve": False, "fitsCoordinateConvention": 1,
                                   "pixelInterpolation": 4, "localNormalization": False}}
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    assert main(["wbpp-independent-preflight", "--request", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "planned"
    assert result["execution_plan"]["stages"]["integration"]
    assert not result["execution_plan"]["stages"]["local_normalization"]
    assert len(result["manifest"]["frames"]) == 3
    assert not output.exists()


def test_cancel_requires_matching_job_and_is_idempotent(tmp_path):
    job = _job(tmp_path)
    with pytest.raises(api.GlassAPIError) as error:
        api.cancel_wbpp_independent_job(tmp_path, str(uuid.uuid4()))
    assert error.value.code == "job_identity_mismatch"
    assert list(tmp_path.glob(".glass-cancel-*")) == []
    first = api.cancel_wbpp_independent_job(tmp_path, job["job_id"])
    assert first["cancellation_requested"]
    assert api.cancel_wbpp_independent_job(tmp_path, job["job_id"]) == first
    assert api.inspect_job(tmp_path)["cancellation_requested"]


def test_early_cancel_worker_publishes_terminal_state(tmp_path, monkeypatch):
    job = _job(tmp_path)
    prepared = tmp_path / "prepared.json"
    api._atomic_json(prepared, {"request": {"output_dir": str(tmp_path)}})
    api.cancel_wbpp_independent_job(tmp_path, job["job_id"])
    monkeypatch.setattr(sys, "argv", ["worker", str(prepared)])
    assert _main() == 1
    result = api.inspect_job(tmp_path)
    assert result["status"] == "cancelled" and result["error"]["code"] == "cancelled"
    assert result["stages"] == []


@pytest.mark.parametrize("during_preflight", (False, True))
def test_panel_controller_cancels_before_worker_or_output_reservation(tmp_path, monkeypatch, during_preflight):
    from glass import wbpp_independent_contract

    marker = tmp_path / "call.cancel"
    output = tmp_path / "job"
    if not during_preflight:
        marker.touch()

    def prepare(request):
        assert during_preflight
        marker.touch()
        return {"request": request}

    monkeypatch.setattr(wbpp_independent_contract, "prepare_inputs", prepare)
    result = api.run_wbpp_independent_job({"output_dir": str(output)}, controller_cancel=marker)
    assert result["status"] == "cancelled" and result["cancellation_cleanup"] == {"worker_started": False}
    assert not output.exists()


def test_worker_cancels_at_processing_boundary_and_unwinds(tmp_path, monkeypatch):
    from glass import wbpp_independent as pipeline
    from glass.engine import wbpp_gpu

    job = _job(tmp_path)
    prepared = tmp_path / "prepared.json"
    api._atomic_json(prepared, {"request": {"output_dir": str(tmp_path)}, "manifest": {"frames": []}})
    module = tmp_path / "backend.bin"
    module.write_bytes(b"test backend")
    retired = []

    def execute(plan, output, progress):
        try:
            progress("calibrate", "running")
            api.cancel_wbpp_independent_job(output, job["job_id"])
            progress("registration", "running")
        finally:
            retired.append(True)

    monkeypatch.setattr(sys, "argv", ["worker", str(prepared)])
    monkeypatch.setattr(wbpp_gpu, "backend_status", lambda: {"module_path": str(module)})
    monkeypatch.setattr(pipeline, "_require_independent_backend", lambda status: None)
    monkeypatch.setattr(pipeline, "_snapshot_inputs", lambda plan: None)
    monkeypatch.setattr(pipeline, "_execute", execute)
    assert _main() == 1
    result = api.inspect_job(tmp_path)
    assert result["status"] == "cancelled" and retired == [True]
    assert result["phase"] == "calibrate"


def test_explicit_frame_metadata_does_not_rewrite_source_fits(tmp_path):
    source, output = tmp_path / "input", tmp_path / "output"
    source.mkdir()
    paths = []
    for i in range(3):
        path = source / f"raw{i}.fits"
        header = fits.Header({"INSTRUME": "synthetic", "GAIN": 100, "OFFSET": 10})
        fits.PrimaryHDU(np.zeros((320, 384), dtype=np.uint16), header=header).writeto(path)
        paths.append(path)
    original = [path.read_bytes() for path in paths]
    request = {"api_version": "1", "input_root": str(source), "output_dir": str(output),
               "wbpp_parameters": {"autocrop": False, "platesolve": False, "fitsCoordinateConvention": 1,
                                   "pixelInterpolation": 4, "localNormalization": False},
               "processing": {"frames": [{"source_id": f"my{i}", "path": str(path), "metadata": {
                   "image_type": "light", "filter": "R", "binning": 1, "exposure_s": 30,
               }} for i, path in enumerate(paths)]}}
    prepared = api.preflight_wbpp_independent_job(request)
    assert prepared["light_groups"][0]["filter"] == "R"
    assert prepared["light_groups"][0]["exposure_s"] == 30
    assert [f["id"] for f in prepared["manifest"]["frames"]] == ["my0", "my1", "my2"]
    assert [path.read_bytes() for path in paths] == original
    assert not output.exists()


def test_products_export_preserves_float_bits_and_reuses_export(tmp_path, capsys):
    path = tmp_path / "master.npy"
    image = np.arange(16, dtype=np.float32).reshape(4, 4) / 16
    np.save(path, image)
    _job(tmp_path, status="succeeded", result={"outputs": {"pixels": str(path)}, "primary_output": "pixels"})
    assert main(["wbpp-independent-products", "--out", str(tmp_path), "--export-fits"]) == 0
    result = json.loads(capsys.readouterr().out)
    product = result["products"]["pixels"]
    assert product["shape"] == [4, 4]
    with fits.open(product["fits_path"]) as hdus:
        np.testing.assert_array_equal(np.asarray(hdus[0].data, dtype=np.float32).view(np.uint32), image.view(np.uint32))
    repeat = api.wbpp_independent_job_products(tmp_path, export_fits="primary")
    assert repeat["products"]["pixels"]["fits_path"] == product["fits_path"]
    assert len(list((tmp_path / "fits_products").glob("*.fits"))) == 1


def test_bulk_export_covers_finished_groups_and_reuses_the_correct_rgb_companions(tmp_path, capsys):
    image = np.arange(16, dtype=np.float32).reshape(4, 4) / 16
    cube = np.stack([image] * 3)
    outputs, aliases = {}, {}
    for prefix in ("RGB-1", "Osc:POST"):
        for leaf, companion in (("pixels", "rgb_fits"), ("drizzle_pixels", "drizzle_rgb_fits")):
            stem = prefix.replace(":", "_") + "_" + leaf
            native, delivered = tmp_path / (stem + ".npy"), tmp_path / (stem + ".fits")
            np.save(native, cube)
            fits.writeto(delivered, cube)
            key = f"{prefix}:{leaf}"
            outputs[key], outputs[f"{prefix}:{companion}"] = str(native), str(delivered)
            aliases[key] = delivered
    for channel in "LRGB":
        path = tmp_path / (channel + ".npy")
        np.save(path, image)
        outputs[f"Group-{channel}:POST:pixels"] = str(path)
    outputs["Osc:POST:r_drizzle_pixels"] = str(tmp_path / "R.npy")
    outputs["Osc:POST:coverage"] = str(tmp_path / "L.npy")
    bias = tmp_path / "bias.npy"
    np.save(bias, image)
    _job(tmp_path, status="partial", result={"outputs": outputs, "primary_output": "RGB-1:drizzle_pixels",
            "masters": {"bias": {"pixels": {"path": str(bias)}, "fits_metadata": {"IMAGETYP": "Master Bias"}}}})
    command = ["wbpp-independent-products", "--out", str(tmp_path), "--export-final-fits"]
    assert main(command) == 3  # The observed processing status remains partial.
    catalogue = json.loads(capsys.readouterr().out)
    assert catalogue["export_errors"] == {}
    assert set(catalogue["final_products"]) == set(aliases) | {"master:bias", "Osc:POST:r_drizzle_pixels",
            *(f"Group-{channel}:POST:pixels" for channel in "LRGB")}
    for key, existing in aliases.items():
        assert Path(catalogue["products"][key]["fits_path"]) == existing
        assert api.wbpp_independent_job_products(tmp_path, export_fits=key)["products"][key]["fits_path"] == str(existing)
    assert "fits_path" not in catalogue["products"]["Osc:POST:coverage"]
    assert len(list((tmp_path / "fits_products").glob("*.fits"))) == 6
    assert fits.getheader(catalogue["products"]["master:bias"]["fits_path"])["IMAGETYP"] == "Master Bias"
    assert api.wbpp_independent_job_products(tmp_path, export_final_fits=True) == catalogue


def test_schema_exposes_current_color_and_input_capabilities():
    interface = api.wbpp_independent_job_schema()["x-glass-interface"]
    capabilities = interface["independent_engine_limits"]
    assert {"rgb_float32_fits", "rgb_xisf", "bayer_float32_fits"} <= set(capabilities["raw_input"])
    assert set(capabilities["cfa_debayer_methods"]) == {"bilinear", "vng", "superpixel"}
    assert all(capabilities[key] for key in ("cfa_fast_integration", "cfa_drizzle", "cfa_camera_white_balance"))
    assert not capabilities["arbitrary_pipeline_hooks"]
    assert not capabilities["rgb_calibration"]["raw_rgb_calibration_frames"]
    assert "final_masters" in interface["optional_export"]["selection"]


def test_products_never_export_an_outside_path(tmp_path):
    root = tmp_path / "job"
    root.mkdir()
    outside = tmp_path / "outside.npy"
    np.save(outside, np.ones((3, 3), dtype=np.float32))
    _job(root, status="succeeded", result={"outputs": {"pixels": "../outside.npy"}, "primary_output": "pixels"})
    assert api.wbpp_independent_job_products(root)["products"] == {}
    with pytest.raises(api.GlassAPIError, match="not available"):
        api.wbpp_independent_job_products(root, export_fits="primary")
    assert not (root / "fits_products").exists()
    assert Path(outside).is_file()


def test_concurrent_fits_export_and_damaged_reuse(tmp_path):
    source = tmp_path / "rgb.npy"
    image = np.arange(48, dtype=np.float32).reshape(3, 4, 4) / 48
    np.save(source, image)
    _job(tmp_path, status="succeeded", result={"outputs": {"pixels": str(source)}, "primary_output": "pixels"})

    def export():
        return api.wbpp_independent_job_products(tmp_path, export_fits="primary")["products"]["pixels"]["fits_path"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = tuple(pool.map(lambda _: export(), range(2)))
    assert first == second and list((tmp_path / "fits_products").iterdir()) == [Path(first)]
    with fits.open(first) as hdus:
        assert hdus[0].verify_checksum() == 1
        assert hdus[0].header["COLORSPC"] == "RGB"
        assert np.asarray(hdus[0].data, dtype=np.float32).tobytes() == image.tobytes()
    corrupt = bytearray(Path(first).read_bytes())
    corrupt[2880] ^= 1
    Path(first).write_bytes(corrupt)
    with pytest.raises(api.GlassAPIError, match="checksum changed"):
        export()
    assert Path(first).read_bytes() == corrupt


def test_stop_after_registration_retains_requested_screening_and_later_controls(tmp_path):
    req = request(tmp_path, integrate=True, localNormalization=True, subframeWeightingEnabled=True)
    frames(Path(req["input_root"]), "light", count=3, shape=(320, 384))
    req["processing"] = {"mode": "raw", "stop_after": "registration"}
    result = api.preflight_wbpp_independent_job(req)
    assert result["request"]["wbpp_parameters"]["integrate"]
    assert result["request"]["wbpp_parameters"]["localNormalization"]
    plan = result["execution_plan"]
    assert plan["stop_after"] == "registration"
    assert plan["stages"]["bad_frame_rejection"] and plan["stages"]["measurements"] and plan["stages"]["registration"]
    assert not plan["stages"]["integration"] and not plan["stages"]["local_normalization"]
    assert not Path(req["output_dir"]).exists()
    req["wbpp_parameters"]["imageRegistration"] = False
    with pytest.raises(ValueError, match="requires the registration stage"):
        api.preflight_wbpp_independent_job(req)


def test_cfa_preflight_rejects_an_external_bayer_mosaic_as_a_guide(tmp_path):
    external = frames(tmp_path / "external", "light", count=1, BAYERPAT="RGGB")[0]
    req = request(tmp_path, referenceImage=str(external), bestFrameReferenceMethod=0, localNormalization=False)
    originals = frames(Path(req["input_root"]), "light", count=3, BAYERPAT="RGGB")
    req["processing"] = {"cfa": {}}
    with pytest.raises(ValueError, match="monochrome guide plane"):
        api.preflight_wbpp_independent_job(req)
    req["wbpp_parameters"]["referenceImage"] = str(originals[0])
    assert api.preflight_wbpp_independent_job(req)["status"] == "planned"


def _batch_request(tmp_path):
    child = request(tmp_path, localNormalization=False)
    frames(Path(child["input_root"]), "light", count=3)
    directory = child.pop("output_dir")
    return {"api_version": "1", "output_dir": directory, "processing": {"mode": "batch",
        "groups": [{"id": "first", "request": child}, {"id": "second", "request": deepcopy(child)}]}}


@pytest.mark.parametrize("invalid_id", ["../escape", "FIRST", "first.", "CON"])
def test_batch_rejects_aliased_and_escaping_group_ids(tmp_path, invalid_id):
    req = _batch_request(tmp_path)
    req["processing"]["groups"][1]["id"] = invalid_id
    with pytest.raises(api.GlassAPIError):
        api.preflight_wbpp_independent_job(req)
    assert not Path(req["output_dir"]).exists()


def test_ordered_batch_preserves_child_mode_and_reports_partial_failure(tmp_path, monkeypatch):
    from glass import wbpp_batch

    req = _batch_request(tmp_path)
    plan = api.preflight_wbpp_independent_job(req)
    assert [row["id"] for row in plan["groups"]] == ["first", "second"]
    assert all("processing" not in row["request"] for row in plan["groups"])
    assert not Path(req["output_dir"]).exists()
    seen = []

    def run_group(child, *, controller_cancel):
        directory = Path(child["output_dir"])
        seen.append(directory.name)
        assert controller_cancel.parent == Path(req["output_dir"])
        if directory.name == "second":
            raise api.GlassAPIError("input_changed", "Test input changed after preparation")
        directory.mkdir(parents=True)
        return _job(directory, status="succeeded", result={"outputs": {}})

    monkeypatch.setattr(wbpp_batch, "run_group", run_group)
    result = api.run_wbpp_independent_job(req)
    assert result["status"] == "partial" and seen == ["first", "second"]
    assert result["groups"][1]["error"]["code"] == "input_changed"
    response = api.wbpp_independent_job_products(req["output_dir"], group="first")
    assert response["batch_job_id"] == result["job_id"] and response["status"] == "succeeded"
    schema = api.wbpp_independent_job_schema(kind="batch")
    child = schema["properties"]["processing"]["properties"]["groups"]["items"]["properties"]["request"]
    assert "output_dir" not in child["properties"]
    assert "post_normalized" in child["properties"]["processing"]["properties"]["mode"]["enum"]


def test_registered_manifest_requires_committed_producer_and_retains_exact_geometry(tmp_path):
    from glass.wbpp_registration_handoff import publish_registered

    req = request(tmp_path, localNormalization=False)
    frames(Path(req["input_root"]), "light", count=3)
    req["options"] = {"scheduler": "global", "hash_inputs": True}
    prepared = api.preflight_wbpp_independent_job(req)
    producer = Path(req["output_dir"])
    producer.mkdir()
    result = {"frames": {}}
    for entry in prepared["manifest"]["frames"]:
        path = producer / (entry["id"] + ".npy")
        np.save(path, np.zeros((256, 320), dtype=np.float32))
        result["frames"][entry["id"]] = str(path)
    publish_registered(prepared, result, producer, {"reference": None, "measured": {},
        "measurement_document": {"rows": []}, "calibration_audits": {}})
    job = _job(producer, status="succeeded", result=result)
    new = deepcopy(req)
    new.pop("input_root")
    new["output_dir"] = str(tmp_path / "continuation")
    product = result["stage_manifest"]
    entry = {"path": product["path"], "sha256": product["sha256"], "producer_job_id": job["job_id"]}
    new["processing"] = {"mode": "post_registered", "producer_manifests": [entry]}
    plan = api.preflight_wbpp_independent_job(new)
    assert plan["execution_plan"]["reused_stages"] == ["frame_selection", "registration"]
    assert list(plan["registered_input"]["paths"]) == list(result["frames"])
    original = prepared["manifest"]["frames"][0]
    assert plan["execution_plan"]["reference_path_source_ids"][original["path"]] == original["id"]
    entry["producer_job_id"] = str(uuid.uuid4())
    with pytest.raises(ValueError, match="did not publish"):
        api.preflight_wbpp_independent_job(new)
    entry["producer_job_id"] = job["job_id"]
    foreign = producer / "foreign.json"
    foreign.write_bytes(Path(product["path"]).read_bytes())
    entry.update(path=str(foreign), sha256=sha256(foreign.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="did not publish"):
        api.preflight_wbpp_independent_job(new)
    entry["path"] = product["path"]
    target = next(iter(result["frames"].values()))
    np.save(target, np.ones((256, 320), dtype=np.float32))
    with pytest.raises(ValueError, match="checksum mismatch"):
        api.preflight_wbpp_independent_job(new)
    assert not Path(new["output_dir"]).exists()
