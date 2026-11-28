"""Orchestration checks with no PixInsight launch or CUDA device requirement."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from glass.api import GlassAPIError, JOB_FILE
from glass import wbpp_hybrid as hybrid
from glass.wbpp_hybrid_contract import NATIVE_ENUMS


@pytest.fixture
def hybrid_request(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    executable = tmp_path / "native.exe"
    executable.write_bytes(b"not executed")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "BPP-Main.js").write_text("not executed")
    return {
        "api_version": "1",
        "input_root": str(source),
        "output_dir": str(tmp_path / "output"),
        "wbpp_parameters": {"rejection_4": 8},
        "options": {
            "pixinsight_executable": str(executable),
            "wbpp_source_root": str(scripts),
            "tile_rows": 17,
            "timeout_seconds": 90,
        },
    }


def _group(source, group_id="H"):
    return {
        "id": group_id,
        "filter": group_id,
        "is_post_light": True,
        "is_active": True,
        "is_hidden": False,
        "image_type": 4,
        "mode": 2,
        "is_cfa": False,
        "fast_integration_enabled": False,
        "drizzle_enabled": False,
        "active_frames": [
            {
                "source_path": str(source / f"{group_id}_{index}.fits"),
                "registered_path": str(source.parent / f"{group_id}_{index}_r.xisf"),
                "registered_exists": True,
                "xnml_path": str(source.parent / f"{group_id}_{index}.xnml"),
                "xnml_exists": True,
            }
            for index in range(3)
        ],
        "effective_final_integration": {
            "combination": 0,
            "requested_rejection": 8,
            "resolved_rejection": 8,
            "active_frame_count": 3,
            "subframes_weights_method": 0,
            "subframe_weighting_enabled": True,
            "min_weight": 0.05,
            "esd_outliers_fraction": 0.3,
            "esd_alpha": 0.05,
        },
    }


@pytest.fixture
def runtime(hybrid_request, monkeypatch):
    from astropy.io import fits
    from glass.engine import wbpp_local_normalization, wbpp_measurements
    from glass.metadata import scanner
    from glass import wbpp_native, wbpp_stages

    group = _group(Path(hybrid_request["input_root"]))
    observed = {
        "status": "prepared",
        "pixinsight_version": "1.9.5",
        "pixinsight_build": 1706,
        "wbpp_version": "3.1.2",
        "native_enums": dict(NATIVE_ENUMS),
        "final_integration_executed": False,
        "groups": [group],
        "operations": [
            {"name": "Measurements", "status": 2},
            {"name": "Bad frames rejection", "status": 2},
            {"name": "Registration", "status": 2, "group_id": "H"},
            {"name": "Local Normalization", "status": 2, "group_id": "H"},
        ],
        "deferred_final_integration": [{"name": "Integration", "group_id": "H"}],
    }
    state = SimpleNamespace(
        probe=SimpleNamespace(returncode=0, stdout='{"available": true}'),
        observed=observed,
        launch_status="succeeded",
        calls=[],
        stage_results=[],
        invalid_xnml=False,
        prepared_path=str(Path(hybrid_request["output_dir"]) / "native" / "prepared_manifest.json"),
        clock=100.0,
    )
    state.scan = {
        "frames": [
            {"path": frame["source_path"], "file_format": "fits", "frame_type": "light"}
            for frame in group["active_frames"]
        ],
        "warnings": [],
        "skipped": [],
    }

    def probe(*args, **kwargs):
        state.calls.append(("probe", args, kwargs))
        if isinstance(state.probe, BaseException):
            raise state.probe
        return state.probe

    def prepare(*args, **kwargs):
        state.calls.append(("prepare", args, kwargs))

    def launch(*args, **kwargs):
        state.calls.append(("launch", args, kwargs))
        return {
            "manifest": state.observed,
            "manifest_path": state.prepared_path,
            "launch": {"status": state.launch_status},
        }

    def stage(value):
        state.calls.append(("stage", value))
        result = state.stage_results.pop(0) if state.stage_results else {"status": "succeeded"}
        if isinstance(result, BaseException):
            raise result
        return {"output_dir": value["output_dir"], **result}

    monkeypatch.setattr(hybrid.subprocess, "run", probe)
    monkeypatch.setattr(scanner, "scan_tree", lambda _: deepcopy(state.scan))
    monkeypatch.setattr(fits, "getheader", lambda _: {"NAXIS": 2})
    monkeypatch.setattr(wbpp_native, "prepare_config", prepare)
    monkeypatch.setattr(wbpp_native, "launch_prepare", launch)
    monkeypatch.setattr(wbpp_stages, "run_stage", stage)
    monkeypatch.setattr(
        wbpp_local_normalization,
        "read_xnml",
        lambda _: SimpleNamespace(valid=not state.invalid_xnml),
    )
    monkeypatch.setattr(
        wbpp_measurements,
        "integration_weights_from_xisf",
        lambda paths: {"rows": [{"source_id": identity, "weight": 1.0} for identity in paths]},
    )
    return state


def _on_disk(hybrid_request):
    return json.loads((Path(hybrid_request["output_dir"]) / JOB_FILE).read_text())


@pytest.mark.parametrize(
    "update,code",
    [
        ({"unexpected": 1}, "invalid_request"),
        ({"api_version": "2"}, "unsupported_api_version"),
        ({"input_root": ""}, "invalid_request"),
        ({"output_dir": "bad\0path"}, "invalid_request"),
        ({"options": {"unknown": True}}, "invalid_request"),
    ],
)
def test_invalid_request_fails_before_probe_or_output(hybrid_request, runtime, update, code):
    hybrid_request.update(update)
    with pytest.raises(GlassAPIError) as error:
        hybrid.run_job(hybrid_request)
    assert error.value.code == code
    assert not runtime.calls


@pytest.mark.parametrize(
    "option,value",
    [
        ("tile_rows", True),
        ("tile_rows", 0),
        ("tile_rows", 257),
        ("tile_rows", 1.5),
        ("timeout_seconds", False),
        ("timeout_seconds", 0),
        ("timeout_seconds", float("inf")),
        ("timeout_seconds", float("nan")),
        ("timeout_seconds", 10**1000),
    ],
)
def test_invalid_execution_controls_fail_before_output(hybrid_request, runtime, option, value):
    hybrid_request["options"][option] = value
    with pytest.raises(GlassAPIError) as error:
        hybrid.run_job(hybrid_request)
    assert error.value.code == "invalid_request"
    assert not runtime.calls
    assert not Path(hybrid_request["output_dir"]).exists()


@pytest.mark.parametrize("relation", ["same", "inside_input", "contains_input"])
def test_overlapping_input_output_paths_are_rejected(hybrid_request, runtime, relation):
    source = Path(hybrid_request["input_root"])
    output = {"same": source, "inside_input": source / "output", "contains_input": source.parent}
    hybrid_request["output_dir"] = str(output[relation])
    with pytest.raises(GlassAPIError) as error:
        hybrid.run_job(hybrid_request)
    assert error.value.code == "overlapping_paths"
    assert not runtime.calls


def test_existing_output_is_preserved(hybrid_request, runtime):
    output = Path(hybrid_request["output_dir"])
    output.mkdir()
    sentinel = output / "valuable.txt"
    sentinel.write_text("preserve")
    with pytest.raises(GlassAPIError) as error:
        hybrid.run_job(hybrid_request)
    assert error.value.code == "output_exists"
    assert sentinel.read_text() == "preserve"
    assert not runtime.calls


@pytest.mark.parametrize("key", ["pixinsight_executable", "wbpp_source_root"])
def test_missing_native_dependency_fails_before_probe(hybrid_request, runtime, key):
    hybrid_request["options"][key] += ".missing"
    with pytest.raises(GlassAPIError) as error:
        hybrid.run_job(hybrid_request)
    assert error.value.code == "native_dependency_missing"
    assert not runtime.calls


@pytest.mark.parametrize(
    "probe,code",
    [
        (SimpleNamespace(returncode=1, stdout=""), "cuda_unavailable"),
        (SimpleNamespace(returncode=0, stdout='{"available": false}'), "cuda_unavailable"),
        (SimpleNamespace(returncode=0, stdout="not json"), "cuda_unavailable"),
        (subprocess.TimeoutExpired("cuda probe", 1), "timeout"),
    ],
)
def test_unavailable_cuda_fails_before_native_or_output(hybrid_request, runtime, probe, code):
    runtime.probe = probe
    with pytest.raises(GlassAPIError) as error:
        hybrid.run_job(hybrid_request)
    assert error.value.code == code
    assert [call[0] for call in runtime.calls] == ["probe"]
    assert not Path(hybrid_request["output_dir"]).exists()


@pytest.mark.parametrize(
    "key,value", [("warnings", ["bad header"]), ("skipped", ["bad.fits"]), ("frames", [])]
)
def test_incomplete_input_scan_is_rejected_before_native(hybrid_request, runtime, key, value):
    runtime.scan[key] = value
    with pytest.raises(GlassAPIError) as error:
        hybrid.run_job(hybrid_request)
    assert error.value.code == "invalid_input"
    assert [call[0] for call in runtime.calls] == ["probe"]
    assert not Path(hybrid_request["output_dir"]).exists()


def test_success_routes_effective_controls_and_preserves_source_identity(hybrid_request, runtime):
    before = deepcopy(hybrid_request)
    result = hybrid.run_job(hybrid_request)
    assert hybrid_request == before
    assert result == _on_disk(hybrid_request)
    assert result["status"] == "succeeded"
    assert result["phase"] == "complete"
    assert result["completed_groups"] == 1
    assert result["completed_outputs"] == result["result"]["outputs"]
    assert result["error"] is None
    assert result["standalone"] is False
    assert result["wbpp_equivalence"] == "not_certified"
    assert result["finished_at"]
    assert result["elapsed_seconds"] >= 0
    prepare = next(call for call in runtime.calls if call[0] == "prepare")
    assert prepare[2]["files"] == [row["path"] for row in runtime.scan["frames"]]
    assert prepare[2]["directories"] == []
    assert prepare[2]["group_overrides"] == []
    assert "group_override_verification" not in result
    assert prepare[2]["parameters"]["rejection_4"] == 8
    assert "integrate" not in prepare[2]["parameters"]
    stage = next(call[1] for call in runtime.calls if call[0] == "stage")
    assert stage["backend"] == "cuda"
    assert stage["stage"] == "prepared_integration"
    assert stage["sample_units"] == "normalized"
    assert stage["options"] == {"tile_rows": 17}
    assert stage["parameters"] == {
        "ESD_Outliers_4": 0.3,
        "ESD_Significance_4": 0.05,
        "minWeight": 0.05,
    }
    assert 0 < stage["timeout_seconds"] <= 90
    prepared = json.loads(Path(stage["inputs"]["manifest"]).read_text())
    actual = prepared["input_images"]
    assert len(actual) == 3
    for original, exported in zip(runtime.observed["groups"][0]["active_frames"], actual):
        path = str(Path(original["source_path"]).resolve())
        identity = "L-" + hashlib.sha256(path.casefold().encode()).hexdigest()[:24]
        assert exported["source_id"] == identity
        assert exported["source_path"] == path
        assert exported["image_path"] == original["registered_path"]
        assert exported["local_normalization_path"] == original["xnml_path"]


@pytest.mark.parametrize(
    "native_status,launch_status,expected,code",
    [
        ("failed", "failed", "failed", "native_preparation_failed"),
        ("prepared", "timed_out", "timed_out", "timeout"),
    ],
)
def test_native_failure_and_timeout_persist_terminal_job(
    hybrid_request, runtime, native_status, launch_status, expected, code
):
    runtime.observed.update(status=native_status, error="native failure detail")
    runtime.launch_status = launch_status
    result = hybrid.run_job(hybrid_request)
    assert result == _on_disk(hybrid_request)
    assert result["status"] == expected
    assert result["error"]["code"] == code
    assert result["phase"] == "native_prepare"
    assert result["result"] is None
    assert result["finished_at"]
    assert Path(result["native_manifest_path"]).name == "native_prepare.json"
    assert Path(result["native_launch_path"]).name == "launch.json"
    assert not any(call[0] == "stage" for call in runtime.calls)


@pytest.mark.parametrize(
    "stage_result,expected,code",
    [
        (
            {"status": "failed", "error": {"message": "kernel failure"}},
            "failed",
            "cuda_integration_failed",
        ),
        ({"status": "timed_out"}, "timed_out", "timeout"),
        (RuntimeError("read failed"), "failed", "pipeline_failed"),
    ],
)
def test_cuda_failure_and_timeout_persist_terminal_job(
    hybrid_request, runtime, stage_result, expected, code
):
    runtime.stage_results = [stage_result]
    result = hybrid.run_job(hybrid_request)
    assert result == _on_disk(hybrid_request)
    assert result["status"] == expected
    assert result["error"]["code"] == code
    assert result["phase"] == "cuda_integration"
    assert result["current_group"] == "H"
    assert result["completed_groups"] == 0
    assert result["native_manifest_path"] == runtime.prepared_path
    assert result["finished_at"]


def test_interruption_records_cancelled_and_propagates(hybrid_request, runtime):
    runtime.stage_results = [KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        hybrid.run_job(hybrid_request)
    result = _on_disk(hybrid_request)
    assert result["status"] == "cancelled"
    assert result["error"]["code"] == "cancelled"
    assert result["finished_at"]
    assert result["completed_groups"] == 0


@pytest.mark.parametrize("failure", ["stage", "validation"])
def test_second_group_failure_keeps_completed_group_outputs_and_identity(
    hybrid_request, runtime, failure
):
    second = _group(Path(hybrid_request["input_root"]), "O")
    if failure == "validation":
        second["effective_final_integration"]["resolved_rejection"] = 4
    runtime.observed["groups"].append(second)
    runtime.observed["operations"].extend(
        [
            {"name": "Registration", "status": 2, "group_id": "O"},
            {"name": "Local Normalization", "status": 2, "group_id": "O"},
        ]
    )
    runtime.observed["deferred_final_integration"].append({"group_id": "O", "name": "Integration"})
    runtime.stage_results = [{"status": "succeeded"}, {"status": "failed", "error": "second group"}]
    result = hybrid.run_job(hybrid_request)
    assert result == _on_disk(hybrid_request)
    assert result["status"] == "failed"
    assert result["completed_groups"] == 1
    assert result["current_group"] == "O"
    assert result["phase"] == ("cuda_integration" if failure == "stage" else "validate_prepared")
    assert len([call for call in runtime.calls if call[0] == "stage"]) == (
        2 if failure == "stage" else 1
    )
    outputs = result["completed_outputs"]
    assert len(outputs) == 1
    assert outputs[0]["group_id"] == "H"
    assert outputs[0]["stage_result"]["status"] == "succeeded"
    assert Path(outputs[0]["prepared_manifest"]).is_file()
    assert Path(outputs[0]["stage_result"]["output_dir"]).name == "integration_000"
    assert Path(hybrid_request["output_dir"], "prepared_group_000.json").is_file()


@pytest.mark.parametrize(
    "change", ["no_group", "invalid_xnml", "duplicate_source", "wrong_native_build"]
)
def test_incomplete_or_inconsistent_native_output_never_runs_cuda(hybrid_request, runtime, change):
    if change == "no_group":
        runtime.observed["groups"] = []
    elif change == "invalid_xnml":
        runtime.invalid_xnml = True
    elif change == "duplicate_source":
        frames = runtime.observed["groups"][0]["active_frames"]
        frames[1]["source_path"] = frames[0]["source_path"].upper()
    else:
        runtime.observed["pixinsight_build"] = 1705
    result = hybrid.run_job(hybrid_request)
    assert result == _on_disk(hybrid_request)
    assert result["status"] == "failed"
    code = {
        "no_group": "incomplete_native_output",
        "invalid_xnml": "incomplete_native_output",
        "duplicate_source": "ambiguous_input",
        "wrong_native_build": "prepared_contract_mismatch",
    }[change]
    assert result["error"]["code"] == code
    assert not any(call[0] == "stage" for call in runtime.calls)


def test_whole_processing_deadline_is_checked_between_phases(hybrid_request, runtime, monkeypatch):
    from glass import wbpp_native

    original = wbpp_native.launch_prepare

    def elapsed_native(*args, **kwargs):
        result = original(*args, **kwargs)
        runtime.clock += 91
        return result

    monkeypatch.setattr(hybrid.time, "monotonic", lambda: runtime.clock)
    monkeypatch.setattr(wbpp_native, "launch_prepare", elapsed_native)
    result = hybrid.run_job(hybrid_request)
    assert result == _on_disk(hybrid_request)
    assert result["status"] == "timed_out"
    assert result["error"]["code"] == "timeout"
    assert result["elapsed_seconds"] == 91
    assert not any(call[0] == "stage" for call in runtime.calls)


@pytest.mark.parametrize(
    "parameters,code",
    [
        ({"unknown_control": 1}, "unknown_parameter"),
        ({"localNormalization": False}, "unsupported_parameter"),
        ({"minWeight": float("nan")}, "invalid_parameter"),
    ],
)
def test_parameter_contract_rejects_before_probe(hybrid_request, runtime, parameters, code):
    hybrid_request["wbpp_parameters"] = parameters
    with pytest.raises(ValueError) as error:
        hybrid.run_job(hybrid_request)
    assert error.value.code == code
    assert not runtime.calls
    assert not Path(hybrid_request["output_dir"]).exists()


@pytest.mark.parametrize("header", [{"NAXIS": 3}, {"NAXIS": 2, "BAYERPAT": "RGGB"}])
def test_nonmono_inputs_are_rejected_before_native(hybrid_request, runtime, monkeypatch, header):
    from astropy.io import fits

    monkeypatch.setattr(fits, "getheader", lambda _: header)
    with pytest.raises(GlassAPIError) as error:
        hybrid.run_job(hybrid_request)
    assert error.value.code == "unsupported_input"
    assert [call[0] for call in runtime.calls] == ["probe"]
    assert not Path(hybrid_request["output_dir"]).exists()


def test_cuda_probe_consumes_the_shared_deadline(hybrid_request, runtime, monkeypatch):
    original = hybrid.subprocess.run

    def slow_probe(*args, **kwargs):
        result = original(*args, **kwargs)
        runtime.clock += 12
        return result

    monkeypatch.setattr(hybrid.time, "monotonic", lambda: runtime.clock)
    monkeypatch.setattr(hybrid.subprocess, "run", slow_probe)
    result = hybrid.run_job(hybrid_request)
    assert result["status"] == "succeeded"
    launch = next(call for call in runtime.calls if call[0] == "launch")
    stage = next(call for call in runtime.calls if call[0] == "stage")
    assert launch[1][2] == 78
    assert stage[1]["timeout_seconds"] == 78
    assert result["elapsed_seconds"] == 12


def test_input_scan_deadline_expires_before_native_or_output(hybrid_request, runtime, monkeypatch):
    from glass.metadata import scanner

    def slow_scan(_):
        runtime.clock += 91
        return deepcopy(runtime.scan)

    monkeypatch.setattr(hybrid.time, "monotonic", lambda: runtime.clock)
    monkeypatch.setattr(scanner, "scan_tree", slow_scan)
    with pytest.raises(GlassAPIError) as error:
        hybrid.run_job(hybrid_request)
    assert error.value.code == "timeout"
    assert [call[0] for call in runtime.calls] == ["probe"]
    assert not Path(hybrid_request["output_dir"]).exists()


def test_group_override_schema_is_discoverable_and_uses_native_calibration_names():
    schema = hybrid.request_schema()
    assert schema["additionalProperties"] is False
    assert "group_overrides" in schema["optional"]
    overrides = schema["properties"]["group_overrides"]
    assert overrides["type"] == "array"
    item = overrides["items"]
    assert item["additionalProperties"] is False
    assert set(item["required"]) == {"selector", "parameters"}
    selector = item["properties"]["selector"]
    assert selector["additionalProperties"] is False
    assert selector["properties"]["image_type"]["enum"] == [3, 4]
    controls = item["properties"]["parameters"]["properties"]
    assert controls["lightOutputPedestal"]["maximum"] == 999
    assert controls["lightOutputPedestalLimit"]["maximum"] == 0.01
    assert controls["ccData.CCTemplate"]["const"] == ""
    assert "pedestal" not in controls
    assert controls["overrideDark"]["anyOf"][1]["properties"]["image_type"]["enum"] == [2]


@pytest.mark.parametrize(
    "overrides,code",
    [
        (None, "invalid_group_parameter"),
        ({}, "invalid_group_parameter"),
        (
            [{"selector": {"image_type": 4}, "parameters": {"pedestal": 100}}],
            "unsupported_group_parameter",
        ),
        (
            [{"selector": {"image_type": 4}, "parameters": {"ccData.CCTemplate": "icon"}}],
            "unsupported_group_parameter",
        ),
        (
            [{"selector": {"image_type": 3}, "parameters": {"lightOutputPedestal": 100}}],
            "invalid_group_parameter",
        ),
        (
            [
                {
                    "selector": {"image_type": 4},
                    "parameters": {"forceNoDark": True, "optimizeMasterDark": True},
                }
            ],
            "invalid_group_parameter",
        ),
    ],
)
def test_invalid_group_overrides_fail_before_probe_or_output(
    hybrid_request, runtime, overrides, code
):
    hybrid_request["group_overrides"] = overrides
    with pytest.raises(ValueError) as error:
        hybrid.run_job(hybrid_request)
    assert error.value.code == code
    assert not runtime.calls
    assert not Path(hybrid_request["output_dir"]).exists()


@pytest.fixture
def group_override_evidence(hybrid_request, runtime):
    parameters = {
        "lightOutputPedestalMode": 0,
        "lightOutputPedestal": 100,
        "lightOutputPedestalLimit": 0.001,
        "ccData.enabled": False,
        "forceNoDark": True,
    }
    hybrid_request["group_overrides"] = [
        {
            "selector": {"image_type": 4, "filter": "H"},
            "parameters": deepcopy(parameters),
        }
    ]
    # Native GUI's dependent-control update must survive request normalization.
    parameters["optimizeMasterDark"] = False
    normalized = [
        {
            "selector": {"image_type": 4, "filter": "H"},
            "parameters": parameters,
            "expected_matches": 1,
        }
    ]
    before = {"id": "H-pre", "mode": 1, "image_type": 4, "filter": "H", "has_master": False}
    after = {**before, "calibration_parameters": deepcopy(parameters)}
    runtime.observed.update(
        group_override_evidence={
            "requested": deepcopy(normalized),
            "before_groups": [deepcopy(before)],
            "applied": [
                {
                    "override_index": 0,
                    "group_id": "H-pre",
                    "parameters": deepcopy(parameters),
                    "after": deepcopy(parameters),
                }
            ],
        },
        input_groups=[after],
    )
    return normalized


def test_group_overrides_are_transported_verified_and_retained_in_job(
    hybrid_request, runtime, group_override_evidence
):
    before = deepcopy(hybrid_request)
    result = hybrid.run_job(hybrid_request)
    assert result == _on_disk(hybrid_request)
    assert result["status"] == "succeeded"
    assert hybrid_request == before
    assert result["group_override_verification"] == {
        "verified": True,
        "applied_group_count": 1,
        "applied_parameter_count": 6,
    }
    assert result["request"]["group_overrides"] == group_override_evidence
    prepare = next(call for call in runtime.calls if call[0] == "prepare")
    assert prepare[2]["group_overrides"] == group_override_evidence
    assert "lightOutputPedestal" not in prepare[2]["parameters"]
    stage = next(call[1] for call in runtime.calls if call[0] == "stage")
    assert "lightOutputPedestal" not in stage["parameters"]
    assert "group_overrides" not in stage


@pytest.mark.parametrize(
    "change", ["missing_evidence", "wrong_request", "wrong_binding", "wrong_after", "lost_limit"]
)
def test_group_overrides_require_actual_matching_native_evidence_before_cuda(
    hybrid_request, runtime, group_override_evidence, change
):
    evidence = runtime.observed["group_override_evidence"]
    if change == "missing_evidence":
        del runtime.observed["group_override_evidence"]
    elif change == "wrong_request":
        evidence["requested"][0]["parameters"]["lightOutputPedestal"] = 50
    elif change == "wrong_binding":
        evidence["applied"][0]["group_id"] = "OTHER"
    elif change == "wrong_after":
        evidence["applied"][0]["after"]["ccData.enabled"] = True
    else:
        runtime.observed["input_groups"][0]["calibration_parameters"][
            "lightOutputPedestalLimit"
        ] = 0.0001
    result = hybrid.run_job(hybrid_request)
    assert result == _on_disk(hybrid_request)
    assert result["status"] == "failed"
    assert result["error"]["code"] == "invalid_group_parameter"
    assert result["completed_groups"] == 0
    assert result["completed_outputs"] == []
    assert "group_override_verification" not in result
    assert not any(call[0] == "stage" for call in runtime.calls)
