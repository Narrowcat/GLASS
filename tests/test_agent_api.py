from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from astropy.io import fits
import numpy as np
import pytest

from glass.api import GlassAPIError, inspect_job, run_job, validate_request
from glass.synthetic.generator import generate_synthetic_dataset


def _request(tmp_path: Path, *, populated: bool = False) -> dict:
    source = tmp_path / "input space 数据"
    source.mkdir()
    if populated:
        generate_synthetic_dataset(source, frames=4, width=128, height=128, known_shift=True)
    return {
        "api_version": "1", "input_root": str(source),
        "output_dir": str(tmp_path / "output space 数据"), "backend": "cpu",
        "options": {"timeout_seconds": 60},
    }


def _call(args: list[str], *, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "glass.agent_cli", *args],
        input=stdin, capture_output=True, text=True, encoding="utf-8", timeout=90,
    )


@pytest.mark.parametrize("change,code", [
    ({"api_version": 1}, "unsupported_api_version"),
    ({"backend": "auto"}, "invalid_request"),
    ({"options": {"tile_size": True}}, "invalid_request"),
    ({"options": {"timeout_seconds": float("nan")}}, "invalid_request"),
    ({"options": {"timeout_seconds": -1}}, "invalid_request"),
    ({"options": {"timeout_seconds": 10**1000}}, "invalid_request"),
    ({"options": {"vram_budget_gb": 10**1000}}, "invalid_request"),
    ({"options": {"local_normalization": "off"}}, "invalid_request"),
    ({"options": {"extra_args": ["--allow-partial"]}}, "invalid_request"),
    ({"extra_args": "--help"}, "invalid_request"),
])
def test_rejects_invalid_request_before_writing(tmp_path, change, code):
    request = _request(tmp_path)
    request.update(change)
    with pytest.raises(GlassAPIError) as error:
        run_job(request)
    assert error.value.code == code
    assert not Path(request["output_dir"]).exists()


def test_overlapping_or_existing_output_is_never_reused(tmp_path):
    request = _request(tmp_path)
    request["output_dir"] = str(Path(request["input_root"]) / "nested")
    with pytest.raises(GlassAPIError, match="disjoint"):
        run_job(request)
    request["output_dir"] = str(tmp_path)
    with pytest.raises(GlassAPIError, match="disjoint"):
        run_job(request)
    target = tmp_path / "existing"
    target.mkdir()
    (target / "keep.txt").write_text("user output")
    request["output_dir"] = str(target)
    with pytest.raises(GlassAPIError) as error:
        run_job(request)
    assert error.value.code == "output_exists"
    assert (target / "keep.txt").read_text() == "user output"


def test_external_cli_runs_complete_stack_with_clean_json_and_readonly_inputs(tmp_path):
    request = _request(tmp_path, populated=True)
    source = Path(request["input_root"])
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*.fits")}
    response = _call(["run", "--request", "-"], stdin=json.dumps(request))
    result = json.loads(response.stdout)
    assert response.returncode == 0, result
    assert result["status"] == "succeeded"
    assert result["result"]["checks"]["pipeline_contract"]["passed"] is True
    assert result["result"]["wbpp_equivalence"] == "not_certified"
    output = result["result"]["outputs"][0]
    data = fits.getdata(output["files"]["master"])
    assert data.shape == (128, 128)
    assert np.isfinite(data).mean() > 0.9
    assert float(np.nanmax(data) - np.nanmedian(data)) > 100
    assert Path(result["result"]["report_path"]).is_file()
    execution = json.loads(Path(result["result"]["execution_manifest_path"]).read_text(encoding="utf-8"))
    assert execution["effective"]["local_normalization"]["enabled"] is True
    plan = json.loads(Path(result["result"]["plan_path"]).read_text(encoding="utf-8"))
    assert plan["local_normalization_policy"]["enabled"] is True
    assert plan["integration_policy"]["rejection"] == "winsorized_sigma"
    assert plan["calibration_plan"]["calibration_policy"]["flat_floor"] == 0.05
    assert plan["registration_policy"]["transform_model"] == "translation"
    assert execution["effective"]["registration"]["warp_interpolation"] == "lanczos3"
    assert inspect_job(request["output_dir"])["job_id"] == result["job_id"]
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*.fits")}
    assert before == after


def test_empty_dataset_does_not_claim_success(tmp_path):
    request = _request(tmp_path)
    result = run_job(request)
    assert result["status"] == "failed"
    assert result["error"]["code"] == "no_light_frames"
    assert result["result"] is None
    assert Path(result["log_path"]).is_file()
    assert inspect_job(request["output_dir"])["status"] == "failed"


def test_missing_calibration_is_actionable(tmp_path):
    request = _request(tmp_path, populated=True)
    for file in (Path(request["input_root"]) / "flat").glob("*.fits"):
        file.unlink()
    result = run_job(request)
    assert result["status"] == "failed"
    assert result["error"]["code"] == "missing_calibration"


def test_temperature_jitter_with_same_calibration_set_is_supported(tmp_path):
    request = _request(tmp_path, populated=True)
    file = next((Path(request["input_root"]) / "light").glob("*.fits"))
    with fits.open(file, mode="update") as hdus:
        hdus[0].header["CCD-TEMP"] = -9.9
    result = run_job(request)
    assert result["status"] == "succeeded", result


def test_incompatible_exposure_sets_are_rejected(tmp_path):
    request = _request(tmp_path, populated=True)
    file = next((Path(request["input_root"]) / "light").glob("*.fits"))
    with fits.open(file, mode="update") as hdus:
        hdus[0].header["EXPTIME"] = 120
    result = run_job(request)
    assert result["status"] == "failed"
    assert result["error"]["code"] == "unsupported_input"


def test_large_generated_plan_preserves_accepted_coverage_guard(tmp_path):
    request = _request(tmp_path)
    generate_synthetic_dataset(request["input_root"], frames=65, width=96, height=96)
    result = run_job(request)
    assert result["status"] == "succeeded", result
    plan = json.loads(Path(result["result"]["plan_path"]).read_text())
    assert plan["integration_policy"]["rejection_max_fraction"] == 0.015
    integration = json.loads((Path(request["output_dir"])/"run/integration_results.json").read_text())
    assert integration["outputs"][0]["frame_count"] == 65


def test_cfa_input_is_rejected_instead_of_silently_stacked(tmp_path):
    request = _request(tmp_path, populated=True)
    file = next((Path(request["input_root"]) / "light").glob("*.fits"))
    with fits.open(file, mode="update") as hdus:
        hdus[0].header["BAYERPAT"] = "RGGB"
    result = run_job(request)
    assert result["error"]["code"] == "unsupported_input"


def test_timeout_kills_child_and_persists_terminal_status(tmp_path):
    request = _request(tmp_path, populated=True)
    request["options"]["timeout_seconds"] = 0.001
    result = run_job(request)
    assert result["status"] == "timed_out"
    assert result["error"]["code"] == "timeout"
    assert result["elapsed_seconds"] < 10
    assert inspect_job(request["output_dir"])["status"] == "timed_out"


@pytest.mark.parametrize("args,stdin,code", [
    (["run", "--request", "-"], "{broken", "invalid_request"),
    (["run"], None, "invalid_arguments"),
    (["unknown-command"], None, "invalid_arguments"),
    (["status", "--out", "nonexistent-job-dir"], None, "job_not_found"),
])
def test_cli_failures_are_json(args, stdin, code):
    response = _call(args, stdin=stdin)
    assert response.returncode == 2
    assert json.loads(response.stdout)["error"]["code"] == code


def test_schema_and_validation_agree_on_defaults(tmp_path):
    request = _request(tmp_path)
    request.pop("backend")
    request.pop("options")
    normalized = validate_request(request)
    schema = json.loads(_call(["schema"]).stdout)
    assert normalized["backend"] == schema["properties"]["backend"]["default"] == "cuda"
    assert normalized["options"]["rejection"] == "winsorized_sigma"


def test_native_wbpp_parameters_reject_approximation_and_conflicting_alias(tmp_path):
    request = _request(tmp_path)
    request["wbpp_parameters"] = {"localNormalization": True}
    with pytest.raises(GlassAPIError) as error:
        run_job(request)
    assert error.value.code == "unsupported_parameter"
    assert not Path(request["output_dir"]).exists()
    request["wbpp_parameters"] = {"localNormalization": False}
    assert validate_request(request)["options"]["local_normalization"] is False
    request["options"]["local_normalization"] = True
    with pytest.raises(GlassAPIError) as error:
        validate_request(request)
    assert error.value.code == "conflicting_parameters"


def test_native_wbpp_json_queries_do_not_execute_processing():
    response = _call(["wbpp-parameters", "--request", "-", "--target", "wbpp"],
                     stdin=json.dumps({"localNormalization": True, "sigmaLow_1": 4.0}))
    result = json.loads(response.stdout)
    assert response.returncode == 0
    assert result["executed"] is False
    assert "localNormalization=true" in result["runtime_arguments"]
    rejected = _call(["wbpp-parameters", "--request", "-", "--target", "glass"],
                     stdin=json.dumps({"localNormalization": True}))
    assert rejected.returncode == 2
    assert json.loads(rejected.stdout)["error"]["code"] == "unsupported_parameter"


def test_wbpp_audit_malformed_artifacts_return_json_error(tmp_path):
    (tmp_path / "processing_plan.json").write_text('{"frames": [{"path": "bad.fits"}]}')
    log = tmp_path / "wbpp.log"
    log.write_text("var II = new ImageIntegration;\n", encoding="utf-8")
    result = _call(["wbpp-audit", "--run", str(tmp_path), "--log", str(log)])
    assert result.returncode == 2
    assert json.loads(result.stdout)["error"]["code"] == "invalid_evidence"


@pytest.mark.parametrize("progress_file", [None, "../outside.json", {"invalid": True}])
def test_hybrid_status_ignores_unusable_progress_location(tmp_path, progress_file):
    job = {"api_version": "1", "status": "running",
           "profile": "wbpp-3.1.2-native-assisted-cuda", "progress_file": progress_file}
    (tmp_path / "job.json").write_text(json.dumps(job))
    assert inspect_job(tmp_path) == job


def test_hybrid_status_reports_real_stage_rows(tmp_path):
    job = {"api_version": "1", "status": "running",
           "profile": "wbpp-3.1.2-native-assisted-cuda", "progress_file": "integration/products/progress.json"}
    (tmp_path / "job.json").write_text(json.dumps(job))
    progress = tmp_path / job["progress_file"]
    progress.parent.mkdir(parents=True)
    progress.write_text(json.dumps({"phase": "integrate", "completed_rows": 28, "total_rows": 100}))
    assert inspect_job(tmp_path)["progress"]["completed_rows"] == 28


def test_explicit_wbpp_grouping_consumes_temperature_split_calibration(tmp_path):
    request = _request(tmp_path, populated=True)
    for kind in ("bias", "dark", "flat"):
        for index, file in enumerate((Path(request["input_root"]) / kind).glob("*.fits")):
            with fits.open(file, mode="update") as hdus:
                hdus[0].header["CCD-TEMP"] = -10 + index * 0.1
    request["options"]["grouping_profile"] = "wbpp-3.1.2"
    request["wbpp_parameters"] = {"darkExposureTolerance": 10.0, "lightExposureTolerance": 2.0}
    result = run_job(request)
    assert result["status"] == "succeeded", result
    plan = json.loads(Path(result["result"]["plan_path"]).read_text(encoding="utf-8"))
    assert len(plan["groups"]) == 4
    for kind in ("bias", "dark", "flat"):
        frames = [f["id"] for f in plan["frames"] if f["frame_type"] == kind]
        group = next(g for g in plan["groups"] if g["group_type"] == kind)
        assert set(group["frames"]) == set(frames)
