"""Independent calibration jobs, parameter failures and actual device execution."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from glass.api import GlassAPIError, run_wbpp_stage
from glass.wbpp_stages import _execute, _validate, stage_schema


def calibration_request(tmp_path, *, stage="calibrate_light", backend="cpu", parameters=None):
    paths = {}
    for name, array in {
        "image": np.array([[0.01, 0.3, 0.9], [0.2, 0.5, 1]], dtype=np.float32),
        "master_bias": np.full((2, 3), 0.02, dtype=np.float32),
        "master_dark": np.full((2, 3), 0.01, dtype=np.float32),
    }.items():
        path = tmp_path / f"{name}.npy"
        np.save(path, array)
        paths[name] = str(path)
    return {"api_version": "1", "stage": stage, "backend": backend,
            "inputs": paths, "parameters": parameters or {}, "sample_units": "normalized",
            "output_dir": str(tmp_path / "output")}


@pytest.mark.parametrize("stage", ["calibrate_light", "calibrate_flat"])
def test_independent_calibration_child_runs_without_native_preparation(tmp_path, stage):
    request = calibration_request(tmp_path, stage=stage, parameters={"output_pedestal_dn": 100})
    result = run_wbpp_stage(request)
    assert result["status"] == "succeeded", result
    raw = np.load(request["inputs"]["image"])
    masters = np.add(np.float32(0.02), np.float32(0.01), dtype=np.float32)
    expected = np.clip(raw - masters + np.float32(100 / 65535), 0, 1)
    output = np.load(result["outputs"]["calibrated"]["path"])
    np.testing.assert_array_equal(output.view(np.uint32), expected.view(np.uint32))
    assert result["metadata"]["output_pedestal_dn"] == 100
    assert result["metadata"]["native_process_executed"] is False
    assert result["metadata"]["master_generation_executed"] is False
    assert result["metadata"]["cosmetic_correction_executed"] is False
    assert all(len(record["sha256"]) == 64 for record in result["inputs"].values())


@pytest.mark.parametrize("params,code", [
    ({"output_pedestal_dn": 10**1000}, "invalid_request"),
    ({"input_pedestal_dn": float("inf")}, "invalid_request"),
    ({"flat_scale_clipping_factor": 0.5}, "invalid_request"),
    ({"flat_scale_clipping_factor": 0.250001}, "invalid_request"),
    ({"flat_scale_clipping_factor": True}, "invalid_request"),
    ({"auto_pedestal_limit": 0}, "invalid_request"),
    ({"auto_pedestal_limit": 0.02}, "invalid_request"),
    ({"calibrate_dark": 1}, "invalid_request"),
    ({"optimize_darks": True}, "unsupported_parameter"),
    ({"output_pedestal_mode": "auto", "output_pedestal_dn": 100}, "conflicting_parameters"),
    ({"output_pedestal_mode": "unknown"}, "invalid_request"),
    ({"overscan": True}, "unsupported_parameter"),
])
def test_invalid_calibration_controls_fail_before_output(tmp_path, params, code):
    request = calibration_request(tmp_path, parameters=params)
    with pytest.raises(GlassAPIError) as exc:
        run_wbpp_stage(request)
    assert exc.value.code == code
    assert not Path(request["output_dir"]).exists()


def test_requested_master_calibration_requires_its_inputs(tmp_path):
    request = calibration_request(tmp_path, parameters={"calibrate_dark": True})
    del request["inputs"]["master_bias"]
    with pytest.raises(GlassAPIError, match="both master_bias and master_dark"):
        _validate(request)


def test_master_pedestal_cannot_be_silently_unused(tmp_path):
    request = calibration_request(tmp_path, parameters={"flat_pedestal_dn": 2})
    with pytest.raises(GlassAPIError, match="requires master_flat"):
        _validate(request)


@pytest.mark.parametrize("params", [
    {"flat_scale_clipping_factor": 0.05}, {"auto_pedestal_limit": 0.001},
])
def test_inactive_stage_controls_are_rejected(tmp_path, params):
    with pytest.raises(GlassAPIError, match="requires"):
        _validate(calibration_request(tmp_path, parameters=params))


def test_mismatched_master_geometry_fails_in_worker(tmp_path):
    request = calibration_request(tmp_path)
    np.save(request["inputs"]["master_dark"], np.ones((3, 2), dtype=np.float32))
    result = run_wbpp_stage(request)
    assert result["status"] == "failed"
    assert "shape" in result["error"]["message"]
    assert not list(Path(request["output_dir"]).glob("*.npy"))


def test_calibration_json_cli_preserves_machine_only_stdout(tmp_path):
    request = calibration_request(tmp_path)
    result = subprocess.run([sys.executable, "-m", "glass.agent_cli", "wbpp-stage", "--request", "-"],
                            input=json.dumps(request), text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(result.stdout.splitlines()) == 1
    assert json.loads(result.stdout)["metadata"]["native_process_executed"] is False


def test_schema_distinguishes_flat_and_light_calibration():
    stages = stage_schema()["stages"]
    assert "master_flat" not in stages["calibrate_flat"]["optional_inputs"]
    assert "output_pedestal_mode" not in stages["calibrate_flat"]["parameters"]
    assert stages["calibrate_light"]["native_dependency"] is False


def require_cuda_calibration():
    from glass.engine import wbpp_gpu
    if not wbpp_gpu.backend_status().get("cuda_calibration"):
        pytest.skip("optional independent CUDA calibration module not built")
    return wbpp_gpu


def test_cuda_calibration_does_not_call_cpu_statistics_or_native_preparation(tmp_path, monkeypatch):
    require_cuda_calibration()
    from glass.engine import wbpp_calibration
    from glass import wbpp_native
    request = calibration_request(tmp_path, backend="cuda")
    rng = np.random.default_rng(195)
    for name, values in {
        "image": rng.uniform(0.01, 0.8, (128, 128)).astype(np.float32),
        "master_bias": np.full((128, 128), 0.02, dtype=np.float32),
        "master_dark": np.full((128, 128), 0.01, dtype=np.float32),
        "master_flat": rng.uniform(0.2, 0.8, (128, 128)).astype(np.float32),
    }.items():
        path = tmp_path / f"{name}.npy"
        np.save(path, values)
        request["inputs"][name] = str(path)
    request["parameters"] = {"output_pedestal_mode": "auto", "auto_pedestal_limit": 0.001}
    request = _validate(request)
    Path(request["output_dir"]).mkdir()

    def forbidden(*args, **kwargs):
        raise AssertionError("CUDA calibration may not call the CPU reference or PixInsight")

    for name in ("calibrate_light", "flat_scale", "automatic_pedestal_dn"):
        monkeypatch.setattr(wbpp_calibration, name, forbidden)
    monkeypatch.setattr(wbpp_native, "launch_prepare", forbidden)
    result = _execute(request)
    assert result["status"] == "succeeded"
    assert result["actual_backend"] == "cuda"
    assert result["metadata"]["native_process_executed"] is False


def test_cuda_calibration_failure_does_not_fall_back_to_cpu(tmp_path, monkeypatch):
    wbpp_gpu = require_cuda_calibration()
    request = _validate(calibration_request(tmp_path, backend="cuda"))
    Path(request["output_dir"]).mkdir()

    def unavailable():
        raise wbpp_gpu.CUDAUnavailableError("device intentionally unavailable")

    monkeypatch.setattr(wbpp_gpu, "_backend", unavailable)
    with pytest.raises(wbpp_gpu.CUDAUnavailableError, match="intentionally unavailable"):
        _execute(request)
    assert not list(Path(request["output_dir"]).glob("*.npy"))
