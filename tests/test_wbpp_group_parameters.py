from copy import deepcopy

import pytest

from glass.wbpp_group_parameters import (
    WBPPGroupParameterError, group_parameter_catalog, group_override_schema,
    resolve_group_overrides, validate_group_overrides, verify_group_overrides,
)


@pytest.fixture
def native_groups():
    common = {"mode": 1, "binning": 1, "size": {"width": 2048, "height": 2048},
              "is_cfa": False, "has_master": False}
    return [
        {**common, "id": "dark5", "image_type": 2, "exposure_s": 5, "filter": "",
         "source_frames": [{"source_path": "C:/input/dark5.fits"}]},
        {**common, "id": "dark600", "image_type": 2, "exposure_s": 600, "filter": ""},
        {**common, "id": "flatH", "image_type": 3, "exposure_s": 5, "filter": "H"},
        {**common, "id": "lightH", "image_type": 4, "exposure_s": 600, "filter": "H",
         "source_frames": [{"source_path": "C:/input/light.fits"}]},
        {**common, "id": "lightHpost", "mode": 2, "image_type": 4,
         "exposure_s": 600, "filter": "H"},
    ]


def test_flat_dark_assignment_resolves_real_dark_group_without_mutation(native_groups):
    request = [{"selector": {"image_type": 3, "filter": "H"}, "parameters": {
        "overrideDark": {"image_type": 2, "exposure_s": 5}, "optimizeMasterDark": False}}]
    before = deepcopy(native_groups)
    bindings = resolve_group_overrides(request, native_groups)
    assert bindings == [{"override_index": 0, "group_id": "flatH", "parameters": {
        "overrideDark": {"group_id": "dark5"}, "optimizeMasterDark": False}}]
    assert native_groups == before
    assert request[0]["parameters"]["overrideDark"]["exposure_s"] == 5


def test_light_pedestal_and_automatic_cc_select_only_pre_groups(native_groups):
    binding = resolve_group_overrides([{
        "selector": {"image_type": 4, "source_path": "c:\\INPUT\\LIGHT.FITS"},
        "parameters": {"lightOutputPedestalMode": 0, "lightOutputPedestal": 100,
                       "lightOutputPedestalLimit": 0.001, "ccData.enabled": False,
                       "ccData.highSigma": 5}}], native_groups)[0]
    assert binding["group_id"] == "lightH"
    assert binding["parameters"]["lightOutputPedestal"] == 100


@pytest.mark.parametrize("parameters", [
    {"pedestal": 100}, {"lightOutputPedestal": True}, {"lightOutputPedestal": 1000},
    {"lightOutputPedestalLimit": float("nan")}, {"lightOutputPedestalLimit": 0.02},
    {"ccData.highSigma": 1.5}, {"ccData.highSigma": 0}, {"ccData.CCTemplate": "user_icon"},
    {"forceNoDark": True, "optimizeMasterDark": True},
])
def test_invalid_or_unavailable_group_controls_fail_before_native_launch(parameters):
    with pytest.raises(WBPPGroupParameterError):
        validate_group_overrides([{"selector": {"image_type": 4}, "parameters": parameters}])


def test_disable_dark_retains_native_gui_dependent_control_behavior():
    request = validate_group_overrides([{
        "selector": {"image_type": 3}, "parameters": {"forceNoDark": True}}])
    assert request[0]["parameters"] == {"forceNoDark": True, "optimizeMasterDark": False}


def test_flat_group_cannot_override_light_only_output_pedestal():
    with pytest.raises(WBPPGroupParameterError, match="not a GUI calibration control"):
        validate_group_overrides([{"selector": {"image_type": 3}, "parameters": {
            "lightOutputPedestal": 100}}])


def test_ambiguous_master_and_missing_target_fail(native_groups):
    with pytest.raises(WBPPGroupParameterError, match="2 reference PRE groups"):
        resolve_group_overrides([{"selector": {"image_type": 4}, "parameters": {
            "overrideDark": {"image_type": 2}}}], native_groups)
    with pytest.raises(WBPPGroupParameterError, match="matched 0 PRE groups"):
        resolve_group_overrides([{"selector": {"image_type": 4, "filter": "O"},
                                 "parameters": {"ccData.enabled": False}}], native_groups)


def test_incompatible_size_and_overlapping_settings_fail(native_groups):
    native_groups[0]["size"] = {"width": 1024, "height": 1024}
    with pytest.raises(WBPPGroupParameterError, match="matching binning and image size"):
        resolve_group_overrides([{"selector": {"image_type": 3}, "parameters": {
            "overrideDark": {"image_type": 2, "exposure_s": 5}}}], native_groups)
    entry = {"selector": {"image_type": 4}, "parameters": {"ccData.enabled": False}}
    with pytest.raises(WBPPGroupParameterError, match="overlapping"):
        resolve_group_overrides([entry, entry], native_groups)


def test_catalog_preserves_native_names_and_warns_about_rebuild_limit_loss():
    catalog = group_parameter_catalog()
    assert catalog["parameters"]["lightOutputPedestalLimit"]["default"] == 0.0001
    assert "pedestal" not in catalog["parameters"]
    assert any("cache omits it" in text for text in catalog["limitations"])


def test_huge_integer_is_rejected_as_validation_error():
    with pytest.raises(WBPPGroupParameterError) as caught:
        validate_group_overrides([{"selector": {"image_type": 4},
                                   "parameters": {"lightOutputPedestal": 10**1000}}])
    assert caught.value.code == "invalid_group_parameter"


def test_schema_is_strict_and_uses_native_reference_selectors():
    schema = group_override_schema()
    assert schema["items"]["additionalProperties"] is False
    properties = schema["items"]["properties"]["parameters"]["properties"]
    assert properties["overrideDark"]["anyOf"][1]["properties"]["image_type"]["enum"] == [2]
    assert properties["ccData.CCTemplate"]["const"] == ""


def test_native_verifier_detects_lost_auto_pedestal_limit(native_groups):
    request = validate_group_overrides([{"selector": {"image_type": 4},
        "parameters": {"lightOutputPedestalLimit": 0.001}}])
    bindings = resolve_group_overrides(request, native_groups)
    bindings[0]["after"] = {"lightOutputPedestalLimit": 0.001}
    final_groups = deepcopy(native_groups)
    final_groups[3]["calibration_parameters"] = {"lightOutputPedestalLimit": 0.001}
    manifest = {"group_override_evidence": {"requested": request, "before_groups": native_groups,
                "applied": bindings}, "input_groups": final_groups}
    assert verify_group_overrides(request, manifest)["applied_parameter_count"] == 1
    final_groups[3]["calibration_parameters"]["lightOutputPedestalLimit"] = 0.0001
    with pytest.raises(WBPPGroupParameterError, match="not retained"):
        verify_group_overrides(request, manifest)
    assert verify_group_overrides([], {})["verified"]


def test_independent_template_identifier_disables_builtin_ic_correction(native_groups):
    request = [{"selector": {"image_type": 4}, "parameters": {"ccData.CCTemplate": "camera_cc"}}]
    result = resolve_group_overrides(request, native_groups, target="independent")
    assert result[0]["parameters"] == {"ccData.CCTemplate": "camera_cc", "ccData.enabled": False}
    assert "const" not in group_override_schema(target="independent")["items"]["properties"]["parameters"]["properties"]["ccData.CCTemplate"]
    with pytest.raises(WBPPGroupParameterError, match="process-icon import"):
        validate_group_overrides(request)


def test_independent_template_conflicting_ic_checkbox_is_rejected():
    request = [{"selector": {"image_type": 4}, "parameters": {
        "ccData.CCTemplate": "camera_cc", "ccData.enabled": True,
    }}]
    with pytest.raises(WBPPGroupParameterError, match="conflicts"):
        validate_group_overrides(request, target="independent")


def test_independent_post_selector_cannot_write_pre_controls(native_groups):
    request = [{"selector": {"image_type": 4, "mode": 2}, "parameters": {
        "drizzleData.scale": 2, "fastIntegrationData.weightingScheme": 1,
    }}]
    result = resolve_group_overrides(request, native_groups, target="independent")
    assert result[0]["group_id"] == "lightHpost"
    assert result[0]["parameters"]["drizzleData.scale"] == 2
    request[0]["parameters"] = {"ccData.enabled": False}
    with pytest.raises(WBPPGroupParameterError, match="mode=2"):
        validate_group_overrides(request, target="independent")
    with pytest.raises(WBPPGroupParameterError, match="unknown selector"):
        validate_group_overrides(request)


def test_post_controls_require_explicit_mode():
    request = [{"selector": {"image_type": 4}, "parameters": {"drizzleData.scale": 2}}]
    with pytest.raises(WBPPGroupParameterError, match="mode=1"):
        validate_group_overrides(request, target="independent")
