from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from astropy.io import fits
import numpy as np
import pytest

from glass.wbpp_independent_contract import (
    IndependentContractError, prepare_inputs, request_schema, validate_request,
)


def request(tmp_path, **parameters):
    return {
        "api_version": "1",
        "input_root": str(tmp_path / "input"), "output_dir": str(tmp_path / "output"),
        "wbpp_parameters": {
            "autocrop": False, "platesolve": False, "fitsCoordinateConvention": 1,
            "pixelInterpolation": 4,
            **parameters,
        },
    }


def frames(root, kind, count=7, *, exposure=600, filter_name="H", label=None, shape=(256, 320), **headers):
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(count):
        hdu = fits.PrimaryHDU(np.full(shape, 100, dtype=np.uint16))
        for key, value in {
            "IMAGETYP": kind, "EXPTIME": exposure, "XBINNING": 1, "YBINNING": 1,
            "INSTRUME": "camera", "GAIN": 56, "OFFSET": 12, "FILTER": filter_name,
            **headers,
        }.items():
            hdu.header[key] = value
        path = root / f"{label or kind}_{i:02}.fits"
        hdu.writeto(path)
        paths.append(path)
    return paths


def raw_dataset(tmp_path, *, with_bias=True, dark_exposures=(600,), flat_exposure=2):
    req = request(tmp_path)
    root = Path(req["input_root"])
    if with_bias:
        frames(root, "bias", exposure=0)
    for exposure in dark_exposures:
        frames(root, "dark", exposure=exposure, label=f"dark{exposure:05}")
    frames(root, "flat", exposure=flat_exposure)
    frames(root, "light", count=15)
    return req


def group(prepared, kind):
    return next(g for g in prepared["groups"] if g["group_type"] == kind)


def test_cfa_raw_uses_the_sensor_phase_at_the_cropped_origin(tmp_path):
    req = request(tmp_path, overscanEnabled=True, overscanImageX0=1, overscanImageY0=0,
                  overscanImageX1=319, overscanImageY1=256, localNormalization=False)
    req["processing"] = {"cfa": {"output": "both"}}
    root = Path(req["input_root"])
    frames(root, "light", count=3, BAYERPAT="RGGB", XBAYROFF=1)
    prepared = prepare_inputs(req)
    assert prepared["manifest"]["frames"][0]["header_summary"]["cfa_pattern"] == "GRBG"
    assert prepared["cfa_color"] == {"pattern": "RGGB", "output": "both"}
    assert group(prepared, "light")["cfa_pattern"] == "RGGB"
    assert prepared["request"]["options"]["scheduler"] == "global"
    assert prepared["execution_plan"]["stages"]["debayer"]


def test_cfa_rejects_mixed_sensor_phases(tmp_path):
    req = request(tmp_path)
    req["processing"] = {"cfa": {}}
    root = Path(req["input_root"])
    frames(root, "light", count=2, BAYERPAT="RGGB")
    frames(root, "flat", count=3, exposure=2, BAYERPAT="BGGR")
    with pytest.raises(IndependentContractError, match="one Bayer phase"):
        prepare_inputs(req)


def test_request_normalizes_without_loading_native_modules_or_mutating_input(tmp_path):
    req = request(tmp_path)
    before = deepcopy(req)
    normalized = validate_request(req)
    assert req == before
    assert not Path(req["input_root"]).exists()
    assert normalized["options"] == {"tile_rows": 32}
    assert normalized["wbpp_parameters"]["sigmaHigh_1"] == 3
    assert validate_request(normalized) == normalized


def test_schema_exposes_shared_protocol_and_every_required_explicit_control(tmp_path):
    schema = request_schema()
    properties = schema["properties"]
    assert properties["api_version"] == {"type": "string", "const": "1"}
    native = properties["wbpp_parameters"]
    assert set(native["required"]) == {"autocrop", "platesolve", "fitsCoordinateConvention", "pixelInterpolation"}
    assert {name for name, spec in native["properties"].items() if spec["default"] is not None} == set(
        validate_request(request(tmp_path))["wbpp_parameters"])
    assert native["properties"]["pixelInterpolation"]["enum"] == list(range(11))
    assert "const" not in native["properties"]["pixelInterpolation"]
    assert "const" not in native["properties"]["maxStars"]
    assert native["properties"]["maxStars"]["maximum"] == 262144
    assert native["properties"]["rejection_4"]["enum"] == [0, 2, 3, 4, 6, 8, 9, 999]
    assert native["properties"]["sigmaLow_4"]["maximum"] == 10
    assert native["properties"]["sigmaLow_1"]["maximum"] == 10
    assert native["properties"]["ESD_Outliers_1"]["maximum"] == 1
    assert native["properties"]["linearFitLow_4"]["maximum"] == 10
    assert schema["x-status"] == "experimental"
    assert schema["x-wbpp-equivalence"] == "not_certified"
    overrides = properties["group_overrides"]["items"]["properties"]["parameters"]["properties"]
    assert "const" not in overrides["optimizeMasterDark"]
    assert overrides["lightOutputPedestalLimit"]["exclusiveMinimum"] == 0


@pytest.mark.parametrize("value", [None, 0, 48*1024**3])
def test_cache_caps_are_optional_normalized_transport_controls(tmp_path, value):
    req = request(tmp_path)
    req["options"] = {"device_cache_bytes": value, "host_cache_bytes": value}
    normalized = validate_request(req)
    assert normalized["options"]["device_cache_bytes"] == value
    assert normalized["options"]["host_cache_bytes"] == value
    assert validate_request(normalized) == normalized


@pytest.mark.parametrize("name", ["device_cache_bytes", "host_cache_bytes"])
@pytest.mark.parametrize("value", [-1, True, 1.5, 2**63, "auto"])
def test_invalid_cache_caps_fail_before_loading_images(tmp_path, name, value):
    req = request(tmp_path)
    req["options"] = {name: value}
    with pytest.raises(IndependentContractError, match=name):
        validate_request(req)


def test_schema_result_can_be_mutated_without_changing_validation(tmp_path):
    schema = request_schema()
    schema["properties"]["wbpp_parameters"]["properties"]["pixelInterpolation"]["enum"].append(123)
    with pytest.raises(IndependentContractError):
        validate_request(request(tmp_path, pixelInterpolation=123))


@pytest.mark.parametrize("name", ["autocrop", "platesolve", "fitsCoordinateConvention", "pixelInterpolation"])
def test_native_default_on_or_external_preference_requires_explicit_setting(tmp_path, name):
    req = request(tmp_path)
    del req["wbpp_parameters"][name]
    with pytest.raises(IndependentContractError, match="Explicit settings required") as error:
        validate_request(req)
    assert error.value.code == "explicit_parameter_required"


@pytest.mark.parametrize("parameters", [
    {"autocrop": True}, {"platesolve": True}, {"overscanEnabled": True},
    {"fitsCoordinateConvention": 0}, {"fitsCoordinateConvention": 2},
    {"localNormalizationMethod": 2},
    {"groupingKeywordsEnabled": True}, {"keywords": "NIGHT pre"},
    {"combination_1": 4}, {"rejection_4": 1}, {"rejection_3": 5},
    {"subframesWeightsMethod": 5},
    {"referenceImage": "C:/ref.fits"}, {"bestFrameReferenceMethod": 0},
    {"usePipelineScript": True},
    {"recombineRGB": True}, {"pixelInterpolation": 123},
    {"percentileLow_1": 1.01},
    {"minWeight": 1.01}, {"ESD_Outliers_1": -0.01}, {"ESD_Significance_4": 1.01},
    {"ESD_Outliers_4": -1e-50}, {"ESD_Significance_4": float("inf")},
    {"sigmaLow_4": 10.01}, {"sigmaHigh_2": 101}, {"brightThreshold": 0.9},
    {"localNormalizationLowClippingLevel": 0.9}, {"maxStars": -1}, {"maxStars": 262145},
])
def test_unsupported_or_invalid_controls_are_rejected(tmp_path, parameters):
    with pytest.raises(IndependentContractError):
        validate_request(request(tmp_path, **parameters))


@pytest.mark.parametrize("changes", [
    {"api_version": True}, {"api_version": 1}, {"unknown": 1},
    {"input_root": "relative"}, {"output_dir": "relative"},
    {"options": {"tile_rows": True}}, {"options": {"tile_rows": 0}},
    {"options": {"timeout_seconds": float("nan")}}, {"options": {"cpu_fallback": True}},
    {"options": {"timeout_seconds": 10**1000}},
])
def test_malformed_requests(tmp_path, changes):
    with pytest.raises(IndependentContractError):
        validate_request({**request(tmp_path), **changes})


def test_input_and_output_trees_must_be_disjoint(tmp_path):
    req = request(tmp_path)
    req["output_dir"] = str(Path(req["input_root"]) / "results")
    with pytest.raises(IndependentContractError, match="disjoint"):
        validate_request(req)


def test_match_bias_for_flat_but_raw_dark_for_light_without_double_subtraction(tmp_path):
    req = raw_dataset(tmp_path)
    prepared = prepare_inputs(req)
    bias, dark, flat, light = [group(prepared, kind) for kind in ("bias", "dark", "flat", "light")]
    assert flat["calibration"] == {"master_bias": bias["id"], "master_dark": None, "master_flat": None}
    assert light["calibration"] == {"master_bias": None, "master_dark": dark["id"], "master_flat": flat["id"]}
    assert dark["calibration"] == {"master_bias": None, "master_dark": None, "master_flat": None}
    assert light["parameters"]["ccData.enabled"] is True
    assert light["parameters"]["lightOutputPedestalMode"] == 1
    assert light["shape"] == [256, 320]
    assert all(Path(row["path"]).is_absolute() for row in prepared["manifest"]["frames"])
    assert not Path(req["output_dir"]).exists()
    assert prepared["runtime_dependencies"]["pixinsight"] is False


@pytest.mark.parametrize("dark_exposure, uses_dark", [(2, True), (2.499, True), (2.5, False)])
def test_flat_dark_exact_match_uses_native_strict_half_second_tolerance(tmp_path, dark_exposure, uses_dark):
    prepared = prepare_inputs(raw_dataset(tmp_path, dark_exposures=(dark_exposure,)))
    calibration = group(prepared, "flat")["calibration"]
    assert (calibration["master_dark"] is not None) is uses_dark
    assert (calibration["master_bias"] is not None) is not uses_dark


def test_flat_without_bias_uses_nearest_dark_and_never_exposure_scaling(tmp_path):
    prepared = prepare_inputs(raw_dataset(tmp_path, with_bias=False))
    assert group(prepared, "flat")["calibration"]["master_dark"] == group(prepared, "dark")["id"]
    assert group(prepared, "flat")["parameters"]["optimizeMasterDark"] is False


def test_nearest_dark_ties_retain_import_order(tmp_path):
    prepared = prepare_inputs(raw_dataset(tmp_path, dark_exposures=(590, 610)))
    darks = [g for g in prepared["groups"] if g["group_type"] == "dark"]
    assert len(darks) == 2
    assert group(prepared, "light")["calibration"]["master_dark"] == darks[0]["id"]


def test_group_override_binds_actual_flat_dark_and_changes_pedestal(tmp_path):
    req = raw_dataset(tmp_path)
    req["group_overrides"] = [
        {"selector": {"image_type": 3}, "parameters": {"overrideDark": {"image_type": 2}}},
        {"selector": {"image_type": 4}, "parameters": {
            "forceNoDark": True, "ccData.enabled": False,
            "lightOutputPedestalMode": 0, "lightOutputPedestal": 100,
        }},
    ]
    prepared = prepare_inputs(req)
    assert group(prepared, "flat")["calibration"]["master_dark"] == group(prepared, "dark")["id"]
    assert group(prepared, "flat")["calibration"]["master_bias"] is None
    light = group(prepared, "light")
    assert light["calibration"]["master_bias"] == group(prepared, "bias")["id"]
    assert light["calibration"]["master_dark"] is None
    assert light["parameters"]["lightOutputPedestal"] == 100
    assert len(prepared["resolved_group_overrides"]) == 2


def test_dark_optimization_retains_bias_for_independent_dark_preparation(tmp_path):
    req = raw_dataset(tmp_path)
    req["group_overrides"] = [{"selector": {"image_type": 4}, "parameters": {"optimizeMasterDark": True}}]
    prepared = prepare_inputs(req)
    light = group(prepared, "light")
    assert light["parameters"]["optimizeMasterDark"] is True
    assert light["calibration"]["master_bias"] == group(prepared, "bias")["id"]
    assert light["calibration"]["master_dark"] == group(prepared, "dark")["id"]


def test_no_calibration_dependencies_use_independent_ii_measurement_path(tmp_path):
    req = request(tmp_path)
    frames(Path(req["input_root"]), "light", 15)
    prepared = prepare_inputs(req)
    assert group(prepared, "light")["calibration_required"] is False
    assert prepared["execution_plan"]["calibration"][0]["inherited_ic_metadata"] is False
    assert not Path(req["output_dir"]).exists()


@pytest.mark.parametrize("kind", ["bias", "dark", "flat"])
def test_one_actually_matched_calibration_master_is_sufficient(tmp_path, kind):
    req = request(tmp_path)
    root = Path(req["input_root"])
    frames(root, kind, exposure=0 if kind == "bias" else 600)
    frames(root, "light", 3)
    prepared = prepare_inputs(req)
    light = group(prepared, "light")
    assert light["calibration_required"] is True
    assert light["calibration"][f"master_{kind}"] == group(prepared, kind)["id"]
    assert sum(value is not None for value in light["calibration"].values()) == 1


def test_unmatched_master_files_do_not_create_artificial_ic_inheritance(tmp_path):
    req = request(tmp_path)
    root = Path(req["input_root"])
    frames(root, "flat", filter_name="O")
    frames(root, "light", 3, filter_name="H")
    prepared = prepare_inputs(req)
    assert group(prepared, "light")["calibration_required"] is False


def test_disabling_every_matching_master_preserves_no_ic_path(tmp_path):
    req = raw_dataset(tmp_path, with_bias=False)
    req["group_overrides"] = [{"selector": {"image_type": 4}, "parameters": {
        "forceNoDark": True, "forceNoFlat": True,
    }}]
    assert group(prepare_inputs(req), "light")["calibration_required"] is False


def test_multiple_light_pre_groups_cannot_silently_be_merged(tmp_path):
    req = raw_dataset(tmp_path)
    frames(Path(req["input_root"]), "light", 15, filter_name="O", label="lightO")
    with pytest.raises(IndependentContractError, match="POST merging"):
        prepare_inputs(req)


@pytest.mark.parametrize("metadata", [{"BAYERPAT": "RGGB"}, {"CFAPATTERN": "RGGB"}, {"PEDESTAL": 100}])
def test_raw_metadata_rejects_unsupported_scientific_semantics(tmp_path, metadata):
    req = request(tmp_path)
    frames(Path(req["input_root"]), "light", 15, **metadata)
    with pytest.raises(IndependentContractError, match="CFA|PEDESTAL"):
        prepare_inputs(req)


def test_header_read_errors_fail_whole_request_instead_of_silent_skip(tmp_path):
    req = raw_dataset(tmp_path)
    (Path(req["input_root"]) / "corrupted.fits").write_bytes(b"broken")
    with pytest.raises(IndependentContractError, match="Cannot read raw FITS metadata"):
        prepare_inputs(req)


def test_existing_nonempty_output_is_never_reused(tmp_path):
    req = raw_dataset(tmp_path)
    output = Path(req["output_dir"])
    output.mkdir()
    (output / "previous.txt").write_text("keep")
    with pytest.raises(IndependentContractError, match="empty directory"):
        prepare_inputs(req)
    assert (output / "previous.txt").read_text() == "keep"


def test_small_auto_master_preserves_native_percentile_selection(tmp_path):
    req = request(tmp_path)
    root = Path(req["input_root"])
    frames(root, "bias", 6, exposure=0)
    frames(root, "light", 15)
    prepared = prepare_inputs(req)
    from glass.engine.wbpp_masters import MasterConfig, validate_master_config
    cfg = MasterConfig(**group(prepared, "bias")["master_config"])
    assert validate_master_config(cfg, "bias", 6) == "percentile"
    req["wbpp_parameters"]["rejection_1"] = 4
    assert group(prepare_inputs(req), "bias")["master_config"]["rejection"] == "winsorized"


def test_auto_master_config_preserves_type_sensitive_resolution(tmp_path):
    req = raw_dataset(tmp_path)
    prepared = prepare_inputs(req)
    for g in prepared["groups"]:
        assert g["master_config"]["rejection"] == "auto"
        assert g["master_config"]["sigma_low"] == 4
        assert g["master_config"]["sigma_high"] == 3


def test_explicit_final_gesd_supports_three_lights(tmp_path):
    req = request(tmp_path, rejection_4=8)
    frames(Path(req["input_root"]), "bias", exposure=0)
    frames(Path(req["input_root"]), "light", 3)
    assert group(prepare_inputs(req), "light")["master_config"]["rejection"] == "gesd"


@pytest.mark.parametrize("count", [3, 6, 7, 14, 15])
def test_final_auto_accepts_small_sample_native_algorithm_selection(tmp_path, count):
    req = request(tmp_path)
    frames(Path(req["input_root"]), "bias", exposure=0)
    frames(Path(req["input_root"]), "light", count)
    assert group(prepare_inputs(req), "light")["master_config"]["rejection"] == "auto"


def test_final_auto_rejects_fewer_than_three_inputs(tmp_path):
    req = request(tmp_path)
    frames(Path(req["input_root"]), "light", 2)
    with pytest.raises(IndependentContractError, match="3..4096"):
        prepare_inputs(req)


def test_single_pre_group_does_not_silently_ignore_post_exposure_tolerance(tmp_path):
    req = request(tmp_path, lightExposureTolerance=10)
    root = Path(req["input_root"])
    frames(root, "bias", exposure=0)
    frames(root, "light", 7, exposure=600, label="lightA")
    frames(root, "light", 8, exposure=605, label="lightB")
    with pytest.raises(IndependentContractError, match="POST splitting"):
        prepare_inputs(req)
    req["wbpp_parameters"]["lightExposureTolerancePost"] = 10
    assert len(prepare_inputs(req)["light_groups"]) == 1


def test_ln_geometry_is_checked_before_any_scientific_work(tmp_path):
    req = request(tmp_path, localNormalizationGridSize=32)
    frames(Path(req["input_root"]), "bias", exposure=0)
    frames(Path(req["input_root"]), "light", 3, shape=(256, 320))
    with pytest.raises(IndependentContractError, match="localNormalizationGridSize"):
        prepare_inputs(req)
    req["wbpp_parameters"]["localNormalizationGridSize"] = 8
    assert len(prepare_inputs(req)["light_groups"]) == 1


@pytest.mark.parametrize("shape", [(128, 128), (255, 320)])
def test_ln_native_minimum_geometry_rejected_even_when_scale_is_supported(tmp_path, shape):
    req = request(tmp_path)
    frames(Path(req["input_root"]), "light", 3, shape=shape)
    with pytest.raises(IndependentContractError, match=r"max\(256,2\*effective_scale\)") as error:
        prepare_inputs(req)
    assert error.value.code == "unsupported_group"
    assert not Path(req["output_dir"]).exists()


def test_ln_geometry_exact_boundary_uses_pure_scalar_contract_without_cuda(tmp_path, monkeypatch):
    from glass.engine import wbpp_gpu

    def native_must_not_load():
        pytest.fail("metadata preparation loaded the CUDA module")

    monkeypatch.setattr(wbpp_gpu, "_load_native", native_must_not_load)
    req = request(tmp_path)
    frames(Path(req["input_root"]), "bias", exposure=0, shape=(256, 256))
    frames(Path(req["input_root"]), "light", 3, shape=(256, 256))
    assert group(prepare_inputs(req), "light")["shape"] == [256, 256]


@pytest.mark.parametrize("maximum", [0, 1, 7, 250, 262144])
def test_native_explicit_star_limits_are_preserved_without_clamping(tmp_path, maximum):
    normalized = validate_request(request(tmp_path, maxStars=maximum))
    assert normalized["wbpp_parameters"]["maxStars"] == maximum


def test_parameter_boundary_values_agree_with_component_numeric_domains(tmp_path):
    result = validate_request(request(
        tmp_path, sigmaLow_4=0, sigmaHigh_4=10, sigmaLow_1=0, sigmaHigh_3=10,
        ESD_Outliers_1=0.5, ESD_Significance_3=0.5, brightThreshold=1,
    ))
    assert result["wbpp_parameters"]["sigmaHigh_4"] == 10


def test_empty_existing_output_directory_is_allowed_without_writing_it(tmp_path):
    req = raw_dataset(tmp_path)
    directory = Path(req["output_dir"])
    directory.mkdir()
    prepare_inputs(req)
    assert list(directory.iterdir()) == []


def test_master_only_request_has_no_light_stage_or_ln_size_requirement(tmp_path):
    req = request(tmp_path)
    frames(Path(req["input_root"]), "bias", 7, exposure=0, shape=(32, 32))
    prepared = prepare_inputs(req)
    assert prepared["light_groups"] == []
    assert prepared["execution_plan"]["master_only"] is True
    assert prepared["execution_plan"]["stages"]["masters"] is True
    assert all(not value for name, value in prepared["execution_plan"]["stages"].items() if name != "masters")


def test_stage_only_single_light_can_skip_measurement_registration_ln_and_integration(tmp_path):
    req = request(tmp_path, imageRegistration=False, localNormalization=False,
                  integrate=False, subframeWeightingEnabled=False)
    frames(Path(req["input_root"]), "light", 1, shape=(32, 32))
    prepared = prepare_inputs(req)
    assert len(prepared["light_groups"]) == 1
    assert not any(prepared["execution_plan"]["stages"].values())
    assert prepared["execution_plan"]["calibration"][0]["inherited_ic_metadata"] is False


def test_enabled_interactive_selection_requires_explicit_json_decision(tmp_path):
    req = request(tmp_path, frameSelectionEnabled=True, frameSelectionInteractive=True)
    with pytest.raises(IndependentContractError, match="decisions.frame_selection"):
        validate_request(req)
    req["decisions"] = {"frame_selection": {"accepted_source_ids": []}}
    assert validate_request(req)["decisions"] == req["decisions"]


def test_frame_filter_formula_is_validated_by_executable_selection_component(tmp_path):
    req = request(tmp_path, frameSelectionEnabled=True, **{
        "frameSelection.custom.enabled": True,
        "frameSelection.custom.formula": "fwhm < 3 && stars > 30",
        "frameSelection.custom.value": 0.5,
    })
    assert validate_request(req)["wbpp_parameters"]["frameSelection.custom.enabled"] is True
    req["wbpp_parameters"]["frameSelection.custom.formula"] = "process.exit()"
    with pytest.raises(IndependentContractError):
        validate_request(req)


def test_manual_external_reference_is_snapshotted_as_explicit_dependency(tmp_path):
    req = raw_dataset(tmp_path)
    ref = tmp_path / "reference.npy"
    np.save(ref, np.zeros((256, 320), dtype=np.float32))
    req["wbpp_parameters"].update(bestFrameReferenceMethod=0, referenceImage=str(ref))
    prepared = prepare_inputs(req)
    assert prepared["request"]["decisions"]["registration_reference"] == {"path": str(ref)}
    assert prepared["external_inputs"] == [{"role": "registration_reference", "path": str(ref)}]
    assert prepared["execution_plan"]["decisions"] == prepared["request"]["decisions"]


def test_explicit_reference_source_id_must_belong_to_actual_light_input(tmp_path):
    req = raw_dataset(tmp_path)
    req["wbpp_parameters"]["bestFrameReferenceMethod"] = 0
    req["decisions"] = {"registration_reference": {"source_id": "not-a-light"}}
    with pytest.raises(IndependentContractError, match="outside the Light"):
        prepare_inputs(req)


def test_cached_invalid_reference_is_not_an_external_runtime_dependency(tmp_path):
    req = raw_dataset(tmp_path)
    initial = prepare_inputs(req)
    group_id = initial["light_groups"][0]["id"]
    req["wbpp_parameters"]["reuseLastReferenceFrames"] = True
    req["decisions"] = {"registration_reference": {"by_group": {
        group_id: {"path": str(tmp_path / "deleted.npy"), "valid": False},
    }}}
    assert prepare_inputs(req)["external_inputs"] == []


@pytest.mark.parametrize("decision", [
    {"registration_reference": {"source_id": "a", "path": "C:/a.npy"}},
    {"ln_reference": {"source_ids": ["a", "a"]}},
    {"registration_reference": {"path": "relative.npy"}},
    {"registration_reference": {"path": "C:/reference.exe"}},
    {"frame_selection": {"accepted_source_ids": [True]}},
    {"unknown": {}},
])
def test_malformed_explicit_decisions_fail_before_input_scan(tmp_path, decision):
    req = request(tmp_path)
    req["decisions"] = decision
    with pytest.raises(IndependentContractError):
        validate_request(req)


def template_request(tmp_path, **config):
    req = raw_dataset(tmp_path)
    req["process_templates"] = {"camera_cc": {"process": "CosmeticCorrection", "parameters": config}}
    req["group_overrides"] = [{"selector": {"image_type": 4}, "parameters": {"ccData.CCTemplate": "camera_cc"}}]
    return req


def test_template_master_dark_is_explicit_external_dependency(tmp_path):
    path = tmp_path / "cc_master.npy"
    np.save(path, np.zeros((256, 320), dtype=np.float32))
    req = template_request(tmp_path, useMasterDark=True, hotDarkCheck=True, masterDarkPath=str(path))
    prepared = prepare_inputs(req)
    assert group(prepared, "light")["parameters"]["ccData.enabled"] is False
    assert prepared["execution_plan"]["stages"]["cosmetic_correction"] is True
    assert prepared["external_inputs"] == [{"role": "cosmetic_template:camera_cc:master_dark", "path": str(path)}]
    assert prepared["request"]["process_templates"]["camera_cc"]["parameters"]["amount"] == 1


def test_unused_template_and_missing_binding_are_errors(tmp_path):
    req = template_request(tmp_path, useAutoDetect=True, hotAutoCheck=True)
    req["process_templates"]["unused"] = {"process": "CosmeticCorrection", "parameters": {}}
    with pytest.raises(IndependentContractError, match="Unreferenced"):
        prepare_inputs(req)
    req["process_templates"] = {}
    with pytest.raises(IndependentContractError, match="Unknown CosmeticCorrection"):
        prepare_inputs(req)


def test_template_row_geometry_accepts_defined_nonsquare_native_stencil(tmp_path):
    req = template_request(tmp_path, useDefectList=True, defects=[{
        "defectEnabled": True, "defectIsRow": True, "defectAddress": 10,
    }])
    assert prepare_inputs(req)["execution_plan"]["stages"]["cosmetic_correction"] is True


def test_template_native_out_of_allocation_row_stencil_fails_early(tmp_path):
    req = template_request(tmp_path, useDefectList=True, defects=[{
        "defectEnabled": True, "defectIsRow": True, "defectAddress": 255,
    }])
    with pytest.raises(IndependentContractError) as error:
        prepare_inputs(req)
    assert error.value.code == "native_cosmetic_undefined_geometry"


def test_inactive_template_dark_path_is_not_read(tmp_path):
    req = template_request(tmp_path, masterDarkPath=str(tmp_path / "unused.npy"))
    assert prepare_inputs(req)["external_inputs"] == []


def test_overscan_can_require_ic_without_any_master_and_defines_output_shape(tmp_path):
    req = request(tmp_path, overscanEnabled=True, overscanImageX0=4, overscanImageY0=2,
                  overscanImageX1=260, overscanImageY1=258)
    frames(Path(req["input_root"]), "light", 3, shape=(260, 270))
    prepared = prepare_inputs(req)
    light = group(prepared, "light")
    assert light["shape"] == [260, 270]
    assert light["output_shape"] == [256, 256]
    assert light["calibration_required"] is True
    assert all(value is None for value in light["calibration"].values())
    assert len(light["overscan"]["overscanRegions"]) == 4


def test_overscan_ln_checks_cropped_geometry_not_raw_shape(tmp_path):
    req = raw_dataset(tmp_path)
    req["wbpp_parameters"].update(overscanEnabled=True, overscanImageX1=128, overscanImageY1=128)
    with pytest.raises(IndependentContractError, match=r"max\(256"):
        prepare_inputs(req)


def test_lps_size_requirement_applies_when_final_integration_disabled(tmp_path):
    req = request(tmp_path, integrate=False, localNormalization=False,
                  linearPatternSubtraction=True)
    frames(Path(req["input_root"]), "light", 3, shape=(256, 320))
    with pytest.raises(IndependentContractError, match=">257"):
        prepare_inputs(req)


@pytest.mark.parametrize("triangles,rigid", [(False, True), (True, False), (True, True)])
def test_registration_geometry_controls_preserve_native_boolean_choices(tmp_path, triangles, rigid):
    req = request(tmp_path, useTriangleSimilarity=triangles, rigidTransformations=rigid)
    p = validate_request(req)["wbpp_parameters"]
    assert p["useTriangleSimilarity"] is triangles
    assert p["rigidTransformations"] is rigid


@pytest.mark.parametrize("combination", [0, 1, 2, 3])
@pytest.mark.parametrize("rejection", [0, 2, 3, 4, 6, 8, 9, 999])
def test_master_controls_are_directly_compatible_with_component_validator(tmp_path, combination, rejection):
    from glass.engine.wbpp_masters import MasterConfig, validate_master_config
    req = request(tmp_path, combination_1=combination, rejection_1=rejection,
                  ESD_Outliers_1=0, ESD_Significance_1=1, linearFitLow_1=2,
                  RCR_Limit_1=0.25, percentileLow_1=0.3)
    frames(Path(req["input_root"]), "bias", 5, exposure=0, shape=(32, 32))
    prepared = prepare_inputs(req)
    cfg = MasterConfig(**group(prepared, "bias")["master_config"])
    assert validate_master_config(cfg, "bias", 5)
    assert cfg.linear_fit_low == 2
    assert cfg.rcr_limit == 0.25
    assert cfg.esd_outliers_fraction == 0
    assert cfg.esd_alpha == 1


def test_linear_fit_master_requires_native_minimum_five_frames(tmp_path):
    req = request(tmp_path, rejection_1=6)
    frames(Path(req["input_root"]), "bias", 4, exposure=0, shape=(32, 32))
    with pytest.raises(IndependentContractError, match="at least five"):
        prepare_inputs(req)


def test_flat_large_scale_controls_are_only_applied_to_flat_master(tmp_path):
    req = raw_dataset(tmp_path)
    req["wbpp_parameters"].update(flatsLargeScaleRejection=True, flatsLargeScaleRejectionLayers=3,
                                   flatsLargeScaleRejectionGrowth=4)
    prepared = prepare_inputs(req)
    assert group(prepared, "flat")["master_config"]["large_scale_rejection"] is True
    assert group(prepared, "flat")["master_config"]["large_scale_layers"] == 3
    assert group(prepared, "bias")["master_config"]["large_scale_rejection"] is False


def test_post_group_descriptor_and_overrides_are_separate_from_pre_calibration(tmp_path):
    req = raw_dataset(tmp_path)
    req["group_overrides"] = [{"selector": {"image_type": 4, "mode": 2}, "parameters": {
        "fastIntegrationData.manuallyChanged": True, "drizzleData.scale": 2,
    }}]
    prepared = prepare_inputs(req)
    pre = group(prepared, "light")
    post = prepared["post_groups"][0]
    assert post["id"] == pre["id"] + ":POST"
    assert post["mode"] == 2
    assert post["source_pre_group_ids"] == [pre["id"]]
    assert post["parameters"]["drizzleData.scale"] == 2
    assert post["parameters"]["fastIntegrationData.enabled"] is False
    assert "drizzleData.scale" not in pre["parameters"]
    assert "ccData.enabled" not in post["parameters"]


def test_fast_integration_post_enabled_is_advertised_and_preserved(tmp_path):
    req = request(tmp_path)
    req["group_overrides"] = [{"selector": {"image_type": 4, "mode": 2}, "parameters": {"fastIntegrationData.enabled": True}}]
    assert validate_request(req)["group_overrides"][0]["parameters"]["fastIntegrationData.enabled"] is True


@pytest.mark.parametrize("interpolation", range(11))
def test_all_native_interpolation_enums_remain_explicit_and_unmodified(tmp_path, interpolation):
    assert validate_request(request(tmp_path, pixelInterpolation=interpolation))["wbpp_parameters"]["pixelInterpolation"] == interpolation


def test_pre_reference_bindings_are_canonicalized_to_actual_post_scope(tmp_path):
    req = raw_dataset(tmp_path)
    initial = prepare_inputs(req)
    pre = initial["light_groups"][0]
    post_id = initial["post_groups"][0]["id"]
    req["wbpp_parameters"]["reuseLastReferenceFrames"] = True
    req["decisions"] = {"registration_reference": {"by_group": {
        pre["id"]: {"source_id": pre["frame_ids"][0], "valid": True},
    }}}
    prepared = prepare_inputs(req)
    assert set(prepared["request"]["decisions"]["registration_reference"]["by_group"]) == {post_id}
    assert set(prepared["requested_decisions"]["registration_reference"]["by_group"]) == {pre["id"]}
    req["decisions"]["registration_reference"]["by_group"][post_id] = {"source_id": pre["frame_ids"][0]}
    with pytest.raises(IndependentContractError, match="duplicate PRE/POST"):
        prepare_inputs(req)


@pytest.mark.parametrize("method", [0, 1, 2, 3, 4])
def test_native_weighting_methods_remain_explicit_with_no_calibration(tmp_path, method):
    req = request(tmp_path, subframesWeightsMethod=method, localNormalizationGenerateImages=True)
    frames(Path(req["input_root"]), "light", 3)
    prepared = prepare_inputs(req)
    assert prepared["request"]["wbpp_parameters"]["subframesWeightsMethod"] == method
    assert prepared["execution_plan"]["calibration"][0]["inherited_ic_metadata"] is False
    assert prepared["execution_plan"]["stages"]["formula_weights"] is (method == 4)


@pytest.mark.parametrize("weight_enabled", [False, True])
def test_scale_snr_without_ln_matches_native_diagnostic_condition(tmp_path, weight_enabled):
    req = request(tmp_path, subframesWeightsMethod=2, localNormalization=False,
                  subframeWeightingEnabled=weight_enabled)
    with pytest.raises(IndependentContractError, match="PSF Scale SNR"):
        validate_request(req)


def test_native_stored_spline_limit_is_reported_without_changing_execution(tmp_path):
    req = raw_dataset(tmp_path)
    req["wbpp_parameters"]["maxSplinePoints"] = 25000
    prepared = prepare_inputs(req)
    effect = prepared["execution_plan"]["parameter_effects"]["maxSplinePoints"]
    assert effect["requested"] == 25000
    assert effect["native_process_assignment"] == 4000
    assert effect["effective"] is None


def test_reuse_with_no_cached_bindings_reselects_instead_of_inventing_state(tmp_path):
    req = raw_dataset(tmp_path)
    req["wbpp_parameters"].update(reuseLastReferenceFrames=True, reuseLastLNReferenceFrames=True)
    prepared = prepare_inputs(req)
    assert prepared["request"]["decisions"] == {}
    assert prepared["execution_plan"]["stages"]["measurements"] is True


@pytest.mark.parametrize("combination", [0, 1, 2, 3])
@pytest.mark.parametrize("rejection", [0, 2, 3, 4, 6, 8, 9, 999])
def test_complete_final_controls_share_runner_translation_and_component_validator(tmp_path, combination, rejection):
    from glass.engine.wbpp_final_integration import validate_integration_parameters
    from glass.wbpp_independent_integration import integration_settings
    req = request(tmp_path, combination_4=combination, rejection_4=rejection,
                  localNormalization=False, imageRegistration=False, subframeWeightingEnabled=False,
                  generateRejectionMaps=False, ESD_Outliers_4=0, ESD_Significance_4=1,
                  linearFitHigh_4=3.5, RCR_Limit_4=0.25, lightsLargeScaleRejectionHigh=True)
    frames(Path(req["input_root"]), "light", 5, shape=(32, 32))
    prepared = prepare_inputs(req)
    controls = validate_integration_parameters(integration_settings(prepared["request"]["wbpp_parameters"]))
    assert controls["combination"] == ("average", "median", "minimum", "maximum")[combination]
    assert controls["linearFitHigh_4"] == 3.5
    assert controls["rcrLimit_4"] == 0.25
    assert controls["generateRejectionMaps"] is False
    assert controls["ESD_Outliers_4"] == 0
    assert controls["ESD_Significance_4"] == 1
    assert prepared["execution_plan"]["stages"]["local_normalization"] is False


def test_final_linear_fit_requires_five_frames_before_gpu(tmp_path):
    req = request(tmp_path, rejection_4=6, localNormalization=False)
    frames(Path(req["input_root"]), "light", 4, shape=(32, 32))
    with pytest.raises(IndependentContractError, match="at least five Light"):
        prepare_inputs(req)


def test_verified_distortion_and_drizzle_schema_opens_only_verified_branches():
    properties = request_schema()["properties"]
    native = properties["wbpp_parameters"]["properties"]
    group_controls = properties["group_overrides"]["items"]["properties"]["parameters"]["properties"]
    assert "const" not in native["distortionCorrection"]
    assert "const" not in group_controls["drizzleData.enabled"]
    assert "const" not in group_controls["fastIntegrationData.enabled"]
    assert "const" not in native["localNormalizationMethod"]
    assert native["localNormalizationMethod"]["enum"] == [0, 1]


@pytest.mark.parametrize("register", [False, True])
@pytest.mark.parametrize("distortion", [False, True])
def test_distortion_plan_reports_requested_and_native_effective_limits(tmp_path, register, distortion, monkeypatch):
    from glass.engine import wbpp_gpu

    def no_cuda_load():
        pytest.fail("metadata-only preparation must not load CUDA")

    monkeypatch.setattr(wbpp_gpu, "_load_native", no_cuda_load)
    req = request(tmp_path, imageRegistration=register, distortionCorrection=distortion,
                  localNormalization=False, integrate=False, maxStars=123, maxSplinePoints=25000)
    frames(Path(req["input_root"]), "light", 1, shape=(32, 32))
    prepared = prepare_inputs(req)
    p = prepared["request"]["wbpp_parameters"]
    assert p["maxStars"] == 123
    assert p["maxSplinePoints"] == 25000
    effects = prepared["execution_plan"]["parameter_effects"]
    assert effects["distortionCorrection"] == {"requested": distortion, "effective": register and distortion}
    assert effects["maxStars"]["effective"] == ((0 if distortion else 123) if register else None)
    assert effects["maxSplinePoints"]["effective"] == (4000 if register and distortion else None)


@pytest.mark.parametrize("register", [False, True])
@pytest.mark.parametrize("integrate", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_drizzle_native_requested_state_and_effective_stage_are_distinct(tmp_path, register, integrate, enabled):
    req = request(tmp_path, imageRegistration=register, integrate=integrate, localNormalization=False)
    frames(Path(req["input_root"]), "light", 3, shape=(32, 32))
    req["group_overrides"] = [{"selector": {"image_type": 4, "mode": 2}, "parameters": {
        "drizzleData.enabled": enabled, "drizzleData.gridSize": 37,
        "drizzleData.scale": 4, "drizzleData.dropShrink": 0.73, "drizzleData.function": 8,
    }}]
    if enabled and integrate and not register:
        with pytest.raises(IndependentContractError, match="native execution would fail without registration data"):
            prepare_inputs(req)
        return
    prepared = prepare_inputs(req)
    stage = prepared["execution_plan"]
    item = stage["drizzle"][0]
    effective = register and integrate and enabled
    assert prepared["post_groups"][0]["parameters"]["drizzleData.enabled"] is enabled
    assert item["requested"] is enabled
    assert item["effective"] is effective
    assert stage["stages"]["drizzle"] is effective
    assert item["requested_grid_size"] == 37
    assert item["effective_grid_size"] == 16
    if effective:
        assert item["config"]["scale"] == 4
        assert item["config"]["kernel"] == 8
        assert item["config"]["grid_size"] == 16
        assert item["config"]["use_lut"] is True
    else:
        assert item["config"] is None
    if enabled and not effective:
        assert item["skip_reason"] == "Drizzle requires integrate=true"
        assert stage["warnings"] == [{"code": "inactive_drizzle", "group_id": item["group_id"],
                                      "reason": item["skip_reason"]}]
    else:
        assert item["skip_reason"] is None
        assert stage["warnings"] == []


@pytest.mark.parametrize("drop", [0, 1e-50])
def test_active_drizzle_rejects_zero_native_float32_drop_before_gpu(tmp_path, drop):
    req = request(tmp_path, localNormalization=False)
    frames(Path(req["input_root"]), "light", 3, shape=(32, 32))
    req["group_overrides"] = [{"selector": {"image_type": 4, "mode": 2}, "parameters": {
        "drizzleData.enabled": True, "drizzleData.dropShrink": drop,
    }}]
    with pytest.raises(IndependentContractError, match="undefined native normalization"):
        prepare_inputs(req)
    req["wbpp_parameters"]["integrate"] = False
    prepared = prepare_inputs(req)
    assert prepared["post_groups"][0]["parameters"]["drizzleData.dropShrink"] == drop
    assert prepared["execution_plan"]["stages"]["drizzle"] is False


@pytest.mark.parametrize("fast", [False, True])
def test_drizzle_and_distortion_can_be_requested_together_without_native_sidecars(tmp_path, fast):
    req = request(tmp_path, distortionCorrection=True)
    frames(Path(req["input_root"]), "light", 3)
    req["group_overrides"] = [{"selector": {"image_type": 4, "mode": 2}, "parameters": {
        "drizzleData.enabled": True, "drizzleData.fast": fast,
    }}]
    prepared = prepare_inputs(req)
    assert prepared["execution_plan"]["drizzle"][0]["config"]["use_lut"] is fast
    assert prepared["execution_plan"]["parameter_effects"]["distortionCorrection"]["effective"] is True
    assert prepared["external_inputs"] == []
    assert prepared["runtime_dependencies"]["pixinsight"] is False


def fast_request(tmp_path, count=1, **parameters):
    req = request(tmp_path, **parameters)
    frames(Path(req["input_root"]), "light", count, shape=(32, 32))
    req["group_overrides"] = [{"selector": {"image_type": 4, "mode": 2}, "parameters": {
        "fastIntegrationData.enabled": True,
    }}]
    return req


@pytest.mark.parametrize("register", [False, True])
@pytest.mark.parametrize("integrate", [False, True])
@pytest.mark.parametrize("ln", [False, True])
def test_fi_phase_switches_and_global_ln_measurement_follow_native_pipeline(tmp_path, register, integrate, ln):
    req = fast_request(tmp_path, imageRegistration=register, integrate=integrate,
                       localNormalization=ln, subframeWeightingEnabled=False)
    prepared = prepare_inputs(req)
    plan = prepared["execution_plan"]
    stages = plan["stages"]
    assert stages["registration"] is False
    assert stages["local_normalization"] is False
    assert stages["image_integration"] is False
    assert stages["fast_integration"] is integrate
    assert stages["integration"] is integrate
    assert stages["reference_selection"] is integrate
    assert stages["measurements"] is (register or ln)
    assert stages["bad_frame_rejection"] is False
    assert plan["measurement_triggers"]["global_local_normalization"] is ln
    assert plan["native_engine"] == {"fastMode": False, "autoIntegrationMode": False}
    fast = plan["fast_integration"][0]
    assert fast["requested"] is True
    assert fast["effective"] is integrate
    assert fast["ordinary_registration_suppressed"] is register
    assert fast["ordinary_ln_suppressed"] is ln
    assert bool(fast["skip_reason"]) is not integrate


@pytest.mark.parametrize("scheme", [0, 1, 2])
def test_fi_weighting_saving_and_low_count_do_not_use_ordinary_ii_controls(tmp_path, scheme):
    req = fast_request(tmp_path, rejection_4=6, combination_4=3)
    req["group_overrides"][0]["parameters"].update({
        "fastIntegrationData.weightingScheme": scheme,
        "fastIntegrationData.saveRegisteredImages": True,
        "fastIntegrationData.manuallyChanged": True,
    })
    plan = prepare_inputs(req)["execution_plan"]
    assert plan["fast_integration"][0]["config"] == {
        "enabled": True, "saveRegisteredImages": True, "weightingScheme": scheme,
    }
    assert plan["stages"]["fast_integration"] is True
    assert plan["stages"]["image_integration"] is False


def test_fi_can_supply_drizzle_without_global_registration(tmp_path):
    req = fast_request(tmp_path, count=3, imageRegistration=False)
    req["group_overrides"][0]["parameters"]["drizzleData.enabled"] = True
    plan = prepare_inputs(req)["execution_plan"]
    assert plan["stages"]["registration"] is False
    assert plan["stages"]["fast_integration"] is True
    assert plan["stages"]["drizzle"] is True
    assert plan["fast_integration"][0]["generate_drizzle_data"] is True
    assert plan["warnings"] == []


@pytest.mark.parametrize("count", [1, 2])
def test_fi_drizzle_still_requires_three_inputs(tmp_path, count):
    req = fast_request(tmp_path, count=count, imageRegistration=False)
    req["group_overrides"][0]["parameters"]["drizzleData.enabled"] = True
    with pytest.raises(IndependentContractError, match="Drizzle integration requires at least three"):
        prepare_inputs(req)


def test_fi_skipped_ln_does_not_require_interactive_ln_decision(tmp_path):
    req = fast_request(tmp_path, integrate=False, localNormalizationInteractiveMode=True,
                       bestFrameReferenceMethod=0)
    plan = prepare_inputs(req)["execution_plan"]
    assert plan["stages"]["measurements"] is True
    assert plan["stages"]["local_normalization"] is False
    assert plan["stages"]["reference_selection"] is False


def test_active_fi_manual_reference_required_even_with_registration_disabled(tmp_path):
    req = fast_request(tmp_path, imageRegistration=False, bestFrameReferenceMethod=0)
    with pytest.raises(IndependentContractError, match="Manual registration requires"):
        validate_request(req)


def test_fi_formula_and_frame_selection_survive_skipped_ordinary_processing(tmp_path):
    req = fast_request(tmp_path, integrate=False, subframesWeightsMethod=4, frameSelectionEnabled=True)
    plan = prepare_inputs(req)["execution_plan"]
    assert plan["stages"]["formula_weights"] is True
    assert plan["stages"]["frame_selection"] is True
    assert plan["stages"]["fast_integration"] is False
    assert plan["stages"]["registration"] is False
    assert plan["stages"]["bad_frame_rejection"] is False


def test_multiscale_ln_contract_uses_existing_component_mapping(tmp_path):
    from glass.engine.wbpp_ln_estimator import config_from_wbpp
    req = raw_dataset(tmp_path)
    req["wbpp_parameters"]["localNormalizationMethod"] = 1
    prepared = prepare_inputs(req)
    config = config_from_wbpp(group(prepared, "light")["output_shape"], prepared["request"]["wbpp_parameters"])
    assert config.method == "multiscale"
    assert prepared["execution_plan"]["stages"]["local_normalization"] is True
