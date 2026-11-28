from __future__ import annotations

import json
from pathlib import Path

from glass.execution import execution_manifest
from glass.wbpp_audit import audit_wbpp_run, parse_wbpp_log


def _write(root: Path, name: str, value: dict) -> None:
    (root / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")


def test_log_parser_preserves_types_rows_enums_and_provenance(tmp_path):
    log = tmp_path / "wbpp.log"
    log.write_text('''[2026-10-08 10:00:00] Weighted Batch Preprocessing 3.1.2
[2026-10-08 10:00:00] var II = new ImageIntegration;
[2026-10-08 10:00:00] II.images = [ // enabled, path
[2026-10-08 10:00:00] [true, "C:/space dir/a.fits"], // row 1
[2026-10-08 10:00:00] [false, "C:/b.fits"]
[2026-10-08 10:00:00] ];
[2026-10-08 10:00:00] II.imageType = 1;
[2026-10-08 10:00:00] II.rejection = ImageIntegration.WinsorizedSigmaClip;
[2026-10-08 10:00:00] II.sigmaLow = 4.000;
[2026-10-08 10:00:00] II.rangeClipLow = false;
''', encoding="utf-8")
    result = parse_wbpp_log(log)
    process = result["processes"][0]
    assert result["parse_issues"] == []
    assert result["versions"]["wbpp"] == "3.1.2"
    assert process["tables"]["images"][0] == [True, "C:/space dir/a.fits"]
    assert process["parameters"]["sigmaLow"] == 4
    assert process["parameters"]["rangeClipLow"] is False
    assert process["parameter_lines"]["imageType"] == 7
    assert len(result["sha256"]) == 64


def test_parser_does_not_execute_or_accept_expressions(tmp_path):
    log = tmp_path / "unsafe.log"
    log.write_text("var II = new ImageIntegration;\nII.foo = doSomething();\n", encoding="utf-8")
    result = parse_wbpp_log(log)
    assert result["processes"][0]["parameters"] == {}
    assert result["parse_issues"][0]["line"] == 2


def test_builder_stats_override_false_surface_summary_and_expose_unused_frames(tmp_path):
    _write(tmp_path, "processing_plan", {
        "frames": [{"id": "F1", "path": "bias1.fits", "frame_type": "bias"},
                   {"id": "F2", "path": "bias2.fits", "frame_type": "bias"}],
        "local_normalization_policy": {"enabled": False},
    })
    _write(tmp_path, "calibration_artifacts", {"masters": {"flat": {"normalization_stage": "per_flat"}}})
    _write(tmp_path, "resident_artifacts", {"policy": {}, "artifacts": [{"master_stats": {"sets": {
        "S": {"bias_count": 1, "bias_frame_ids": ["F1"], "flat_count": 1,
              "flat_frame_ids": ["X"], "flat_normalization": {
                  "normalization_stage": "master_after_stack", "normalization_scalar": 100,
              }}
    }}}]})
    _write(tmp_path, "local_norm_results", {"enabled": True, "mode": "resident_grid_mean_std"})
    result = execution_manifest(tmp_path)
    flat = next(m for m in result["effective"]["masters"] if m["kind"] == "flat")
    assert flat["normalization"]["normalization_stage"] == "master_after_stack"
    assert result["calibration_input_accounting"]["not_proven_used_frames"][0]["id"] == "F2"
    assert result["calibration_input_accounting"]["unused_scanned_frames"] is None
    assert result["calibration_input_accounting"]["source_identity_complete"] is False
    assert result["plan_execution_differences"] == [{
        "field": "local_normalization.enabled", "planned": False, "executed": True,
    }]
    assert "integration_results" in result["missing_evidence"]


def test_cpu_uses_warp_artifact_not_placeholder_resident_timing(tmp_path):
    _write(tmp_path, "run_timing", {"resident_warp_interpolation": "bilinear"})
    _write(tmp_path, "warp_results", {"interpolation": "lanczos3"})
    assert execution_manifest(tmp_path)["effective"]["registration"]["warp_interpolation"] == "lanczos3"


def test_incomplete_resident_stats_are_missing_evidence(tmp_path):
    _write(tmp_path, "resident_artifacts", {"artifacts": []})
    assert "resident_artifacts.master_stats.sets" in execution_manifest(tmp_path)["missing_evidence"]


def test_missing_processes_never_pass_and_reference_pre_ln_is_separate(tmp_path):
    log = tmp_path / "wbpp.log"
    log.write_text('''var LN = new LocalNormalization;
LN.referenceRejection = true;
LN.scale = 1605;
var II = new ImageIntegration;
II.imageType = 4;
II.normalization = ImageIntegration.AdditiveWithScaling;
II.images = [
[true, "a.fits", "", "ln_reference_frame_data/a.xnml"]
];
var LN = new LocalNormalization;
LN.referenceRejection = false;
LN.scale = 1605;
''', encoding="utf-8")
    result = audit_wbpp_run(tmp_path, [log])
    assert result["passed"] is False
    assert len(result["unresolved_steps"]) == len(result["steps"])
    stages = [p["stage"] for p in result["reference_logs"][0]["processes"]]
    assert stages == ["ln_reference_normalization", "ln_reference_integration", "local_normalization"]
    rows = {s["step"]: s for s in result["steps"]}
    assert rows["master_bias"]["status"] == "missing_reference_evidence"
    assert rows["ln_reference_pre_normalization"]["evidence"]["line"] == 1
