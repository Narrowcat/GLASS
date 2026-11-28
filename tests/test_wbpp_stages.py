from __future__ import annotations

import base64
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from glass.api import GlassAPIError, run_wbpp_stage


def request(tmp_path, stage="gesd_rejection", **kwargs):
    path = tmp_path / "stack.npy"
    np.save(path, np.array([[1.0], [1.0], [1.0], [1.0], [20.0]]))
    return {"api_version": "1", "stage": stage, "backend": "cpu",
            "inputs": {"stack": str(path)}, "sample_units": "normalized",
            "output_dir": str(tmp_path / "output"), **kwargs}


def test_rejection_is_executed_in_child_and_has_evidence(tmp_path):
    result = run_wbpp_stage(request(tmp_path))
    assert result["status"] == "succeeded"
    mask = np.load(result["outputs"]["rejected"]["path"])
    assert mask[:, 0].tolist() == [False, False, False, False, True]
    assert len(result["inputs"]["stack"]["sha256"]) == 64
    assert result["wbpp_equivalence"] == "not_certified"
    assert Path(result["output_dir"], "result.json").is_file()


def test_stage_requires_explicit_units_before_creating_output(tmp_path):
    value = request(tmp_path)
    del value["sample_units"]
    with pytest.raises(GlassAPIError, match="sample_units"):
        run_wbpp_stage(value)
    assert not (tmp_path / "output").exists()


def test_huge_timeout_is_rejected_as_json(tmp_path):
    value = request(tmp_path, timeout_seconds=10**1000)
    result = subprocess.run([sys.executable, "-m", "glass.agent_cli", "wbpp-stage", "--request", "-"],
                            input=json.dumps(value), text=True, capture_output=True, timeout=30)
    assert result.returncode == 2
    assert json.loads(result.stdout)["error"]["code"] == "invalid_request"
    assert not (tmp_path / "output").exists()


def test_existing_stage_output_is_preserved(tmp_path):
    value = request(tmp_path)
    output = Path(value["output_dir"])
    output.mkdir()
    (output / "precious.txt").write_text("preserve")
    with pytest.raises(GlassAPIError) as exc:
        run_wbpp_stage(value)
    assert exc.value.code == "output_exists"
    assert (output / "precious.txt").read_text() == "preserve"


def test_bad_array_returns_failed_machine_result(tmp_path):
    value = request(tmp_path)
    np.save(value["inputs"]["stack"], np.array({"not": "numeric"}, dtype=object))
    result = run_wbpp_stage(value)
    assert result["status"] == "failed"
    assert result["error"]["code"] == "stage_failed"


@pytest.mark.parametrize("arithmetic", ["pcl_xy", "imageintegration"])
@pytest.mark.parametrize("output_dtype", ["float32", "float64"])
def test_ln_application_from_external_model_is_not_model_estimation(tmp_path, arithmetic, output_dtype):
    image = tmp_path / "image.npy"
    np.save(image, np.full((4, 5), 0.2))
    fields = []
    for name, scalar in (("Scale", 2), ("ZeroOffset", 0.1)):
        encoded = base64.b64encode(np.full((4, 4), scalar, dtype="<f4").tobytes()).decode()
        fields.append(f'<{name} width="4" height="4" numberOfChannels="1" sampleFormat="Float32">'
                      f'<ChannelData>{encoded}</ChannelData></{name}>')
    model = tmp_path / "model.xnml"
    model.write_text('<xnml version="1.0"><ReferenceImage>ref</ReferenceImage>'
                     '<TargetImage>target</TargetImage>'
                     '<ReferenceGeometry width="20" height="30" numberOfChannels="1"/>'
                     '<LocalNormalization scale="16" version="1">'
                     + ''.join(fields) + '<Bias>0</Bias></LocalNormalization></xnml>')
    result = run_wbpp_stage({"api_version": "1", "stage": "ln_apply", "backend": "cpu",
                            "inputs": {"image": str(image), "xnml": str(model)},
                            "sample_units": "normalized", "parameters": {
                                "origin": [10, 2], "arithmetic": arithmetic,
                                "output_dtype": output_dtype,
                            },
                            "output_dir": str(tmp_path / "ln")})
    assert result["status"] == "succeeded"
    pixels = np.load(result["outputs"]["normalized"]["path"])
    np.testing.assert_allclose(pixels, 0.5)
    assert pixels.dtype == np.dtype(output_dtype)
    assert result["metadata"]["arithmetic"] == arithmetic
    assert result["metadata"]["estimator_executed"] is False
    assert result["metadata"]["origin"] == [10, 2]


def test_json_cli_stage_keeps_stdout_machine_only(tmp_path):
    value = request(tmp_path)
    child = subprocess.run([sys.executable, "-m", "glass.agent_cli", "wbpp-stage", "--request", "-"],
                           input=json.dumps(value), capture_output=True, text=True)
    assert child.returncode == 0, child.stderr + child.stdout
    assert len(child.stdout.splitlines()) == 1
    assert json.loads(child.stdout)["status"] == "succeeded"


def test_integration_records_range_and_weights_separately(tmp_path):
    value = request(tmp_path, stage="integration")
    np.save(value["inputs"]["stack"], np.array([[0.0, 0.2], [0.5, 0.4], [-0.1, 0.6]]))
    weights = tmp_path / "weights.npy"
    np.save(weights, np.array([1.0, 2.0, 1.0]))
    value["inputs"]["weights"] = str(weights)
    result = run_wbpp_stage(value)
    assert result["status"] == "succeeded"
    np.testing.assert_allclose(np.load(result["outputs"]["image"]["path"]), [0.5, 0.4])
    np.testing.assert_array_equal(np.load(result["outputs"]["coverage"]["path"]), [1, 3])


def test_gpu_stage_no_cpu_fallback(tmp_path, monkeypatch):
    from glass.wbpp_stages import _execute
    from glass.engine import wbpp_gpu
    value = request(tmp_path, backend="cuda")
    value["parameters"] = {}
    Path(value["output_dir"]).mkdir()

    def unavailable(*args, **kwargs):
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(wbpp_gpu, "generalized_esd_mask", unavailable)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        _execute(value)
    assert not list(Path(value["output_dir"]).glob("*.npy"))


def test_integration_cpu_cuda_share_native_sample_precision(tmp_path):
    from glass.engine.wbpp_gpu import available_cuda
    if not available_cuda():
        pytest.skip("optional WBPP CUDA module unavailable")
    value = request(tmp_path, stage="integration")
    rng = np.random.default_rng(1925)
    samples = rng.uniform(0.1, 0.2, (20, 7, 9))
    samples[0, 0, 0] = 0
    samples[1, 0, 1] = np.nan
    samples[5, 3, 3] = 0.95
    np.save(value["inputs"]["stack"], samples)
    cpu = run_wbpp_stage(value)
    value.update(backend="cuda", output_dir=str(tmp_path / "gpu"))
    gpu = run_wbpp_stage(value)
    assert cpu["status"] == gpu["status"] == "succeeded"
    for name in ("accepted", "statistical_rejected", "coverage"):
        np.testing.assert_array_equal(np.load(cpu["outputs"][name]["path"]),
                                      np.load(gpu["outputs"][name]["path"]))
    np.testing.assert_allclose(np.load(cpu["outputs"]["image"]["path"]),
                               np.load(gpu["outputs"]["image"]["path"]), rtol=0, atol=1e-15)
