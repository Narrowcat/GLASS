from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from glass.wbpp_hybrid_contract import (
    HybridContractError, NATIVE_ENUMS, hybrid_parameter_schema,
    validate_hybrid_parameters, validate_prepared_group,
)
from glass.wbpp_parameters import WBPPParameterError


def _group(count=15, rejection=999, minimum=0.05):
    return {
        "id": "H", "is_post_light": True, "is_active": True, "is_hidden": False,
        "image_type": 4, "mode": 2, "is_cfa": False,
        "fast_integration_enabled": False, "drizzle_enabled": False,
        "active_frames": [{"registered_path": f"C:/f{i}.xisf", "registered_exists": True,
                           "xnml_path": f"C:/f{i}.xnml", "xnml_exists": True} for i in range(count)],
        "effective_final_integration": {
            "combination": 0, "requested_rejection": rejection, "resolved_rejection": 8,
            "active_frame_count": count, "subframes_weights_method": 0,
            "subframe_weighting_enabled": True, "min_weight": minimum,
            "esd_outliers_fraction": 0.3, "esd_alpha": 0.05,
        },
    }


def _manifest():
    return {
        "status": "prepared", "pixinsight_version": "1.9.5", "pixinsight_build": 1706,
        "wbpp_version": "3.1.2", "native_enums": dict(NATIVE_ENUMS),
        "final_integration_executed": False,
        "operations": [{"name": "Measurements", "status": 2}, {"name": "Bad frames rejection", "status": 2},
                       {"name": "Registration", "status": 2, "group_id": "H"},
                       {"name": "Local Normalization", "status": 2, "group_id": "H"}],
        "deferred_final_integration": [{"name": "Integration", "group_id": "H"}],
    }


def test_same_shared_parameters_route_to_every_stage_where_they_matter():
    params = {"rejection_4": 8, "minWeight": 0.2, "ESD_Outliers_4": 0.25,
              "ESD_Significance_4": 0.02, "sigmaLow_4": 5, "percentileHigh_4": 0.15,
              "localNormalizationMaxIntegratedFrames": 10, "combination_2": 1}
    before = deepcopy(params)
    contract = validate_hybrid_parameters(params)
    assert params == before
    assert contract["gpu_parameters"] == {"minWeight": 0.2, "ESD_Outliers_4": 0.25, "ESD_Significance_4": 0.02}
    native = contract["native_parameters"]
    assert all(native[k] == v for k, v in params.items())
    assert native["sigmaLow_4"] == 5  # LN-reference Auto can still choose Winsorized.
    assert native["percentileHigh_4"] == 0.15  # A small LN-reference subset can use percentile.
    assert contract["effective_controls"]["native_ln_reference_integration"].endswith("minWeight=0")


def test_native_profile_owned_controls_are_validated_then_removed_from_prepare_arguments():
    contract = validate_hybrid_parameters({"localNormalization": True, "integrate": True, "autocrop": False})
    for name in ("localNormalization", "integrate", "autocrop", "platesolve", "recombineRGB",
                 "usePipelineScript", "frameSelectionInteractive", "imageRegistration"):
        assert name not in contract["native_parameters"]
        assert name in contract["effective_parameters"]
    assert contract["native_parameters"]["subframesWeightsMethod"] == 0
    assert contract["native_parameters"]["generateRejectionMaps"] is True
    assert contract["gpu_parameters"]["minWeight"] == 0.05


@pytest.mark.parametrize("params", [
    {"localNormalization": False}, {"integrate": False}, {"imageRegistration": False},
    {"subframesWeightsMethod": 1}, {"subframeWeightingEnabled": False}, {"combination_4": 1},
    {"rejection_4": 3}, {"rejection_4": 7}, {"rejection_4": 4},
    {"lightsLargeScaleRejectionHigh": True}, {"lightsLargeScaleRejectionGrowthHigh": 3},
    {"generateRejectionMaps": False}, {"autocrop": True}, {"platesolve": True},
    {"recombineRGB": True}, {"usePipelineScript": True}, {"usePipelineBuilderScript": True},
    {"pipelineScriptFile": "C:/script.js"}, {"pipelineBuilderScriptFile": "C:/builder.js"},
    {"localNormalizationInteractiveMode": True}, {"frameSelectionInteractive": True},
    {"reuseLastLNReferenceFrames": True}, {"outputDirectory": "C:/out"},
    {"FWHMWeight": 20}, {"RCR_Limit_4": 0.1}, {"linearFitHigh_4": 3.5},
    {"debayerOutputMethod": 0},
])
def test_unsupported_and_ignored_final_controls_fail_before_launch(params):
    with pytest.raises((HybridContractError, WBPPParameterError)):
        validate_hybrid_parameters(params)


@pytest.mark.parametrize("params", [
    {"ESD_Outliers_4": 0}, {"ESD_Outliers_4": 1}, {"ESD_Significance_4": -0.1},
    {"minWeight": 1.1}, {"minWeight": float("nan")}, {"minWeight": True},
])
def test_gpu_controls_have_strict_finite_domains(params):
    with pytest.raises((HybridContractError, WBPPParameterError)):
        validate_hybrid_parameters(params)


def test_auto_resolution_uses_post_preparation_count_not_original_raw_light_count():
    assert validate_prepared_group(_group(), {}, _manifest())["frame_count"] == 15
    with pytest.raises(HybridContractError) as error:
        validate_prepared_group(_group(14), {}, _manifest())
    assert error.value.code == "unsupported_prepared_frame_count"
    assert validate_prepared_group(_group(3, rejection=8), {"rejection_4": 8}, _manifest())["frame_count"] == 3
    with pytest.raises(HybridContractError):
        validate_prepared_group(_group(2, rejection=8), {"rejection_4": 8}, _manifest())


def test_min_weight_and_esd_parameters_cannot_be_changed_after_native_preparation():
    for params in ({"minWeight": 0}, {"ESD_Outliers_4": 0.4}, {"ESD_Significance_4": 0.1}):
        with pytest.raises(HybridContractError, match="differs"):
            validate_prepared_group(_group(), params, _manifest())
    contract = validate_hybrid_parameters({})
    checked = validate_prepared_group(_group(), contract["effective_parameters"], _manifest())
    assert checked["native_baseline_verified"] is True
    assert checked["equivalence"] == "not_certified"
    assert checked["remaining_checks"]  # File hashes/model/mono evidence are not invented.


def test_integrate_false_preparation_hazard_is_rejected_even_with_valid_images_and_ln():
    manifest = _manifest()
    manifest["operations"] = [op for op in manifest["operations"] if op["name"] != "Bad frames rejection"]
    with pytest.raises(HybridContractError, match="bad-frame screening"):
        validate_prepared_group(_group(), {}, manifest)


def test_native_screening_must_precede_reference_selection_registration_and_ln():
    manifest = _manifest()
    manifest["operations"].append(manifest["operations"].pop(1))
    with pytest.raises(HybridContractError, match="must precede"):
        validate_prepared_group(_group(), {}, manifest)


def test_native_preparation_operations_must_belong_to_the_validated_group():
    manifest = _manifest()
    manifest["operations"][-1]["group_id"] = "OTHER"
    with pytest.raises(HybridContractError, match="for this group"):
        validate_prepared_group(_group(), {}, manifest)


def test_malformed_large_native_number_fails_with_contract_error():
    group = _group()
    group["effective_final_integration"]["active_frame_count"] = 10 ** 1000
    with pytest.raises(HybridContractError, match="differs"):
        validate_prepared_group(group, {}, _manifest())


@pytest.mark.parametrize("mutate", [
    lambda g: g.update(is_cfa=True), lambda g: g.update(is_post_light=False),
    lambda g: g.update(fast_integration_enabled=True), lambda g: g.update(drizzle_enabled=True),
    lambda g: g["active_frames"][0].update(xnml_exists=False),
    lambda g: g["active_frames"][0].update(registered_path=g["active_frames"][1]["registered_path"]),
    lambda g: g["effective_final_integration"].update(resolved_rejection=4),
    lambda g: g["effective_final_integration"].update(subframe_weighting_enabled=False),
    lambda g: g.update(id=""),
    lambda g: g["active_frames"][0].update(registered_path=g["active_frames"][1]["registered_path"].upper().replace("/", "\\")),
])
def test_runtime_group_contract_requires_actual_matching_native_state(mutate):
    group = _group()
    mutate(group)
    with pytest.raises(HybridContractError):
        validate_prepared_group(group, {}, _manifest())


@pytest.mark.parametrize("mutate", [
    lambda m: m.update(status="failed"), lambda m: m.update(pixinsight_build=1705),
    lambda m: m["native_enums"].update({"ImageIntegration.Rejection_ESD": 7}),
    lambda m: m.update(final_integration_executed=True),
    lambda m: m.update(deferred_final_integration=[]),
    lambda m: m["operations"][0].update(status=3),
])
def test_runtime_manifest_provenance_is_checked(mutate):
    manifest = _manifest()
    mutate(manifest)
    with pytest.raises(HybridContractError):
        validate_prepared_group(_group(), {}, manifest)


def test_schema_advertises_profile_restrictions_in_the_same_native_namespace():
    schema = hybrid_parameter_schema()
    assert schema["additionalProperties"] is False
    assert schema["properties"]["rejection_4"]["enum"] == [999, 8]
    assert schema["properties"]["combination_4"]["const"] == 0
    assert schema["properties"]["localNormalization"]["const"] is True
    assert "outputDirectory" not in schema["properties"]
    assert "sigmaLow_4" in schema["properties"]
    assert "pipelineScriptFile" not in schema["properties"]
    assert "sigmaLow_1" in schema["properties"]


def test_verified_numeric_enums_match_actual_native_probe_when_present():
    path = Path("C:/wbpp195_benchmark_20261008/native_probes/native_enums_v1/native_report.json")
    if not path.is_file():
        pytest.skip("Optional workstation-native enum evidence is absent.")
    observed = json.loads(path.read_text(encoding="utf-8"))["native_enums"]
    for name, value in NATIVE_ENUMS.items():
        if name != "BPP.REJECTION_AUTO":
            assert observed[name] == value
