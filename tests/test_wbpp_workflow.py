from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from glass.wbpp_parameters import WBPPParameterError
from glass.wbpp_workflow import (
    LNExecutionOutcome, WorkflowFrame, WorkflowGroup, WorkflowPlanError,
    auto_rejection, build_workflow_plan, integration_settings, select_ln_reference,
    workflow_from_request,
)


def _group(count=20, *, group_id="H", image_type="light", active=None):
    frames = [WorkflowFrame(
        id=f"f{i}", path=f"C:/images/f{i}.xisf", width=9600, height=6422,
        measurements={"PSFSignalWeight": float(i), "PSFSNR": float(i), "Mstar": float(i),
                      "median": float(i), "numberOfStars": i},
        active=active[i] if active is not None else True,
    ) for i in range(count)]
    return WorkflowGroup(group_id, image_type, frames,
                         input_stage="registered" if image_type == "light" else "prepared",
                         registration_reference="common_ref")


def _params(**extra):
    return {"autocrop": False, "platesolve": False, **extra}


def _stage(plan, kind):
    return next(stage for stage in plan["stages"] if stage["kind"] == kind)


@pytest.mark.parametrize("count,expected", [(1, 1), (2, 1), (3, 3), (6, 3), (7, 3), (20, 6), (59, 19), (60, 20), (193, 20)])
def test_reference_count_matches_wbpp_floor_third_cap_and_minimum(count, expected):
    selection = select_ln_reference(_group(count))
    assert selection["selected_count"] == expected
    assert selection["fallback_frame_id"] == f"f{count - 1}"


def test_reference_cap_single_mode_and_inactive_frames():
    assert select_ln_reference(_group(100), {"localNormalizationMaxIntegratedFrames": 10})["selected_count"] == 10
    assert select_ln_reference(_group(10), {"localNormalizationMaxIntegratedFrames": 1})["selected_count"] == 3
    assert select_ln_reference(_group(100), {"localNormalizationReferenceFrameGenerationMethod": 0})["selected_count"] == 1
    selection = select_ln_reference(_group(4, active=[True, False, False, True]))
    assert selection["eligible_count"] == 2
    assert selection["selected_frame_ids"] == ["f3"]


@pytest.mark.parametrize("metric_index,expected", [(0, "f9"), (1, "f9"), (2, "f0"), (3, "f0"), (4, "f9")])
def test_reference_ranking_direction_is_metric_specific(metric_index, expected):
    selection = select_ln_reference(_group(10), {"localNormalizationBestReferenceSelectionMethod": metric_index})
    assert selection["fallback_frame_id"] == expected


def test_equal_reference_measurements_preserve_input_order():
    frames = [WorkflowFrame(name, name, 128, 128, {"PSFSignalWeight": 1}) for name in ("b", "a", "c")]
    assert select_ln_reference(WorkflowGroup("H", "light", frames))["ranked_frame_ids"] == ["b", "a", "c"]


def test_missing_reference_measurements_are_never_replaced_by_equal_weights():
    group = WorkflowGroup("H", "light", [WorkflowFrame("f", "file", 100, 100)])
    with pytest.raises(WorkflowPlanError) as exc:
        select_ln_reference(group)
    assert exc.value.code == "missing_measurements"
    plan = build_workflow_plan([group])
    assert any(item["code"] == "missing_measurements" for item in plan["unsupported"])
    assert plan["dispatch_ready"] is False


@pytest.mark.parametrize("kind,count,expected", [
    ("light", 6, "PercentileClip"), ("light", 7, "WinsorizedSigmaClip"),
    ("light", 14, "WinsorizedSigmaClip"), ("light", 15, "Rejection_ESD"),
    ("flat", 20, "Rejection_ESD"), ("bias", 100, "WinsorizedSigmaClip"),
    ("dark", 100, "WinsorizedSigmaClip"), ("bias", 3, "PercentileClip"),
])
def test_auto_rejection_boundaries(kind, count, expected):
    assert auto_rejection(kind, count) == expected


def test_ln_reference_and_final_integration_have_different_output_normalizations():
    params = {"minWeight": 0.2, "subframeWeightingEnabled": False}
    reference = integration_settings("light", 20, params, use_ln=True, reference_integration=True)
    final = integration_settings("light", 193, params, use_ln=True)
    assert reference["normalization"] == "AdditiveWithScaling"
    assert final["normalization"] == "LocalNormalization"
    assert reference["rejectionNormalization"] == final["rejectionNormalization"] == "LocalRejectionNormalization"
    assert reference["weightMode"] == "PSFSignalWeight"
    assert final["weightMode"] == "DontCare"
    assert reference["minWeight"] == 0
    assert final["minWeight"] == 0.2
    assert reference["subtractPedestals"] is final["subtractPedestals"] is False
    assert reference["generateRejectionMaps"] is False


def test_ln_reference_rejection_is_enabled_only_for_candidate_process():
    from glass.wbpp_workflow import _ln_settings, _parameters
    params, _ = _parameters({})
    frame = WorkflowFrame("source", "source.fits", 1024, 1024)
    assert _ln_settings(params, frame, candidate=True)["referenceRejection"] is True
    assert _ln_settings(params, frame, candidate=False)["referenceRejection"] is False


def test_light_without_ln_and_calibration_stacks_keep_distinct_pedestal_range_policies():
    light = integration_settings("light", 193)
    flat = integration_settings("flat", 20)
    dark = integration_settings("dark", 20)
    assert light["normalization"] == "AdditiveWithScaling"
    assert light["rejectionNormalization"] == "Scale"
    assert light["subtractPedestals"] is True
    assert light["rangeClipLow"] is True and light["rangeLow"] == 0
    assert light["truncateOnOutOfRange"] is False
    assert flat["normalization"] == "Multiplicative"
    assert flat["rejectionNormalization"] == "EqualizeFluxes"
    assert dark["normalization"] == "NoNormalization"
    assert dark["rejectionNormalization"] == "NoRejectionNormalization"
    assert flat["subtractPedestals"] is dark["subtractPedestals"] is False
    assert flat["rangeClipLow"] is dark["rangeClipLow"] is False
    assert flat["truncateOnOutOfRange"] is dark["truncateOnOutOfRange"] is True
    assert light["sigmaLow"] == 4 and light["sigmaHigh"] == 3
    assert light["esdOutliersFraction"] == 0.3 and light["esdAlpha"] == 0.05
    assert light["esdLowRelaxation"] == 1 and light["weightScale"] == "WeightScale_BWMV"


def test_drizzle_metadata_requires_all_active_artifacts_and_does_not_enable_drizzle_integration():
    group = _group()
    group = replace(group, frames=[replace(f, drizzle_path=f.path + ".xdrz") for f in group.frames])
    plan = build_workflow_plan([group], wbpp_parameters=_params())
    assert _stage(plan, "reference_integration")["effective_settings"]["generateDrizzleData"] is False
    assert _stage(plan, "final_integration")["effective_settings"]["generateDrizzleData"] is True
    assert "wbpp.image_integration.drizzle_metadata_update" in plan["required_capabilities"]
    group = replace(group, frames=[replace(group.frames[0], drizzle_path=None), *group.frames[1:]])
    partial = build_workflow_plan([group], wbpp_parameters=_params())
    assert _stage(partial, "final_integration")["effective_settings"]["generateDrizzleData"] is False
    actual_drizzle = build_workflow_plan([replace(group, drizzle_integration_enabled=True)], wbpp_parameters=_params())
    assert any(item["code"] == "unsupported_drizzle_integration" for item in actual_drizzle["unsupported"])


def test_effective_integration_settings_against_observed_native_export_when_available():
    path = Path("C:/wbpp195_benchmark_20261008/wbpp/logs/20261008134030_ProcessContainer.xpsm")
    if not path.exists():
        pytest.skip("Optional check uses this workstation's native WBPP benchmark export.")
    instances = [node for node in ET.parse(path).getroot().iter() if node.attrib.get("class") == "ImageIntegration"]
    assert len(instances) == 2
    for index, instance in enumerate(instances):
        reference = index == 0
        expected = integration_settings("light", 20 if reference else 193, {"minWeight": 0},
                                        use_ln=True, reference_integration=reference, generate_drizzle=not reference)
        actual = {child.attrib["id"]: child.attrib.get("value", "".join(child.itertext()).strip())
                  for child in instance if child.tag.endswith("parameter")}
        for name, value in expected.items():
            if isinstance(value, (str, bool)):
                assert actual[name].lower() == str(value).lower(), name
            else:
                assert float(actual[name]) == value, name


def test_multiple_groups_follow_reference_then_full_ln_then_integration_phase_order():
    plan = build_workflow_plan([_group(group_id="H"), _group(group_id="O")], wbpp_parameters=_params())
    assert [s["kind"] for s in plan["stages"]] == [
        "ln_reference_selection", "candidate_ln", "reference_integration",
        "ln_reference_selection", "candidate_ln", "reference_integration",
        "full_ln", "full_ln", "final_integration", "final_integration",
    ]
    assert plan["execution_order"] == [s["id"] for s in plan["stages"]]
    assert plan["execution"] is False and plan["equivalence"] == "not_certified"
    assert plan["required_capabilities"]
    assert all(v["code"] == "missing_capability" for v in plan["unsupported"])
    asserted = build_workflow_plan([_group(group_id="H"), _group(group_id="O")],
                                   wbpp_parameters=_params(), available_capabilities=plan["required_capabilities"])
    assert asserted["dispatch_ready"] is True
    assert asserted["execution"] is False and asserted["equivalence"] == "not_certified"


def test_requested_assigned_and_xnml_scales_remain_distinct():
    plan = build_workflow_plan([_group(193)], wbpp_parameters=_params(), ln_outcomes={
        "H": LNExecutionOutcome(candidate_process_scale=1605, candidate_model_scale=1536,
                                 full_process_scale=1605, full_model_scale=1536),
    })
    scale = _stage(plan, "full_ln")["effective_settings"]["scale"]
    assert scale == {"script_requested": 1605.5, "process_assigned": 1605, "model_effective": 1536}
    assert _stage(plan, "candidate_ln")["effective_settings"]["generateInvalidData"] is False
    assert _stage(plan, "full_ln")["effective_settings"]["generateInvalidData"] is True
    unobserved = build_workflow_plan([_group()], wbpp_parameters=_params())
    assert _stage(unobserved, "full_ln")["effective_settings"]["scale"]["model_effective"] is None


@pytest.mark.parametrize("outcome", [
    LNExecutionOutcome(candidate_normalization="failed"),
    LNExecutionOutcome(candidate_normalization="succeeded", reference_integration="failed"),
])
def test_reference_failures_fall_back_without_silently_disabling_final_ln(outcome):
    plan = build_workflow_plan([_group()], wbpp_parameters=_params(), ln_outcomes={"H": outcome})
    assert plan["groups"][0]["ln_reference"]["resolution"] == "fallback"
    assert _stage(plan, "full_ln")["effective_settings"]["referencePathOrViewId"] == "C:/images/f19.xisf"
    assert _stage(plan, "final_integration")["effective_settings"]["normalization"] == "LocalNormalization"


def test_final_ln_failure_blocks_integration_but_individual_invalid_models_remove_frames():
    failed = build_workflow_plan([_group()], wbpp_parameters=_params(), ln_outcomes={
        "H": LNExecutionOutcome(full_normalization="failed"),
    })
    assert not any(stage["kind"] == "final_integration" for stage in failed["stages"])
    partial = build_workflow_plan([_group(15)], wbpp_parameters=_params(), ln_outcomes={
        "H": LNExecutionOutcome(full_normalization="succeeded", failed_frame_ids=["f0", "f1"]),
    })
    integration = _stage(partial, "final_integration")
    assert len(integration["input_frame_ids"]) == 13
    assert integration["effective_settings"]["rejection"] == "WinsorizedSigmaClip"


def test_default_postprocessing_is_visible_and_raw_groups_do_not_become_prepared():
    plan = build_workflow_plan([_group()])
    assert [s["kind"] for s in plan["stages"]][-2:] == ["autocrop", "plate_solve"]
    assert _stage(plan, "autocrop")["effective_settings"]["accepted_maximum"] == 0.25
    assert any(item["code"] == "unresolved_plate_solve_settings" for item in plan["unsupported"])
    raw = _group()
    raw = WorkflowGroup(raw.id, raw.image_type, raw.frames, input_stage="raw")
    unsupported = build_workflow_plan([raw])
    assert unsupported["stages"] == []
    assert unsupported["unsupported"][0]["code"] == "unsupported_group_preparation"


def test_unresolved_native_enum_and_unaudited_parameters_never_claim_dispatch_ready():
    plan = build_workflow_plan([_group()], wbpp_parameters=_params(rejection_4=3, outputDirectory="C:/out"))
    assert plan["dispatch_ready"] is False
    assert {x.get("parameter") for x in plan["unsupported"]} >= {"rejection_4", "outputDirectory"}
    with pytest.raises(WorkflowPlanError, match="Average"):
        integration_settings("light", 20, {"combination_4": 0})


def _request():
    return {"api_version": "1", "groups": [{"id": "H", "image_type": "light", "frames": [
        {"id": f"f{i}", "path": f"C:/f{i}.fits", "width": 100, "height": 80,
         "measurements": {"PSFSignalWeight": i}} for i in range(10)
    ]}], "wbpp_parameters": _params()}


def test_json_adapter_is_pure_and_roundtrips_all_observed_scale_evidence():
    request = _request()
    request["ln_outcomes"] = {"H": {"full_process_scale": 20, "full_model_scale": 16}}
    before = deepcopy(request)
    plan = workflow_from_request(request)
    assert request == before
    assert json.loads(json.dumps(plan))["execution"] is False
    assert _stage(plan, "full_ln")["effective_settings"]["scale"]["model_effective"] == 16


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(api_version=1),
    lambda r: r.update(extra=True),
    lambda r: r.update(groups={}),
    lambda r: r["groups"][0].update(unknown=True),
    lambda r: r["groups"][0].update(id=[]),
    lambda r: r["groups"][0].update(image_type=[]),
    lambda r: r["groups"][0]["frames"][0].update(path=10),
    lambda r: r["groups"][0]["frames"][0].update(width=True),
    lambda r: r["groups"][0]["frames"][0].update(width=10**500),
    lambda r: r["groups"][0]["frames"][0].update(active=1),
    lambda r: r["groups"][0]["frames"][0].update(typo=0),
    lambda r: r["groups"][0]["frames"][0].update(measurements={"PSFSignalWeight": float("nan")}),
    lambda r: r.update(available_capabilities="all"),
    lambda r: r.update(ln_outcomes={"H": {"failed_frame_ids": "f1"}}),
    lambda r: r.update(ln_outcomes={"H": {"full_model_scale": -1}}),
    lambda r: r.update(wbpp_parameters=[]),
    lambda r: r.update(wbpp_parameters=None),
])
def test_json_adapter_rejects_unknown_or_malformed_fields(mutate):
    request = _request()
    mutate(request)
    with pytest.raises((WorkflowPlanError, WBPPParameterError)):
        workflow_from_request(request)
