from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from glass.wbpp_parameters import (
    WBPPParameterError,
    build_wbpp_arguments,
    glass_option_overrides,
    inspect_local_catalog,
    parameter_catalog,
    parameter_schema,
    validate_parameters,
)


def test_native_names_and_one_based_indices_are_preserved():
    parameters = {"rejection_4": 999, "sigmaLow_1": 4.0, "overscanRegionEnabled_2": False}
    assert validate_parameters(parameters) == parameters
    catalog = parameter_catalog()["parameters"]
    assert catalog["sigmaLow_1"]["image_type"] == "Bias"
    assert catalog["sigmaLow_4"]["image_type"] == "Light"
    assert catalog["overscanRegionEnabled_2"]["scope"] == "overscan_region"
    assert catalog["rejection_4"]["verified_enum_values"]["BPP.REJECTION_AUTO"] == 999
    assert catalog["rejection_4"]["verified_enum_values"]["ImageIntegration.Rejection_ESD"] == 8
    assert catalog["rejection_4"]["enum"] == [*range(10), 999]


@pytest.mark.parametrize("index", [1, 2, 3, 4])
def test_verified_integration_enums_validate_all_image_type_indices(index):
    catalog = parameter_catalog()
    assert catalog["catalog_version"] == "2"
    assert catalog["pixinsight_build"] == 1706
    for base, values in (("combination", list(range(4))), ("rejection", [*range(10), 999])):
        name = f"{base}_{index}"
        for value in values:
            assert validate_parameters({name: value}) == {name: value}
        spec = catalog["parameters"][name]
        assert spec["enum"] == parameter_schema()["properties"][name]["enum"] == values
        assert spec["enum_validation"] == "verified_native_values"
        assert spec["enum_provenance"]["pixinsight_build"] == 1706
    assert catalog["parameters"]["rejection_4"]["enum_labels"][5] == "ImageIntegration.AveragedSigmaClip"
    interpolation = catalog["parameters"]["pixelInterpolation"]
    assert interpolation["enum"] == list(range(11))
    assert interpolation["enum_validation"] == "verified_native_values"
    assert interpolation["verified_enum_values"]["StarAlignment.Auto"] == 10
    assert interpolation["verified_enum_values"]["StarAlignment.Lanczos3"] == 4
    assert interpolation["enum_provenance"]["pixinsight_build"] == 1706


@pytest.mark.parametrize("parameters", [
    {"combination_1": -1}, {"combination_2": 4}, {"combination_4": 999},
    {"rejection_1": -1}, {"rejection_2": 10}, {"rejection_3": 998},
    {"rejection_4": 1000}, {"rejection_4": True}, {"combination_4": 0.0},
])
def test_unknown_native_integration_enum_values_fail_validation_and_transport(parameters):
    for validate in (validate_parameters, build_wbpp_arguments):
        with pytest.raises(WBPPParameterError) as error:
            validate(parameters)
        assert error.value.code == "invalid_parameter"


def test_integration_enum_metadata_matches_native_runtime_probe_when_present():
    path = Path("C:/wbpp195_benchmark_20261008/native_probes/native_enums_v1/native_report.json")
    if not path.is_file():
        pytest.skip("Optional workstation-native enum evidence is absent.")
    raw = path.read_bytes()
    evidence = json.loads(raw)
    assert evidence["completed"] is True
    for base in ("combination", "rejection"):
        spec = parameter_catalog()["parameters"][f"{base}_4"]
        assert hashlib.sha256(raw).hexdigest() == spec["enum_provenance"]["evidence_sha256"]
        for symbol, value in spec["verified_enum_values"].items():
            if symbol != "BPP.REJECTION_AUTO":
                assert evidence["native_enums"][symbol] == value


def test_ln_choice_indices_and_executed_scale_are_not_guessed_from_tooltips():
    catalog = parameter_catalog()["parameters"]
    psf = catalog["localNormalizationPsfType"]
    assert psf["value_representation"] == "wbpp_choice_index"
    assert psf["process_symbols_by_value"][5] == "LocalNormalization.PSFType_MoffatA"
    assert psf["process_symbols_by_value"][6] == "LocalNormalization.PSFType_Auto"
    assert validate_parameters({"localNormalizationPsfType": 6}) == {"localNormalizationPsfType": 6}
    with pytest.raises(WBPPParameterError):
        validate_parameters({"localNormalizationPsfType": 7})
    scales = catalog["localNormalizationGridSize"]["effective_scale"]
    assert scales["reference_pre_normalization"] == scales["light_normalization"]
    assert scales["light_normalization"] == "min(reference_width, reference_height) / grid_size"


@pytest.mark.parametrize("parameters", [
    {"rejection_0": 1}, {"rejection_5": 1}, {"rejection_04": 1},
    {"rejection": 1}, {"sigma_low_4": 3}, {"optimizeMasterDark": True},
    {"lightOutputPedestal": 100}, {"local_normalization": False},
    {"frameSelection.SNR.enabled": True}, {"automationMode": False},
])
def test_unknown_group_payload_and_misleading_help_parameters_fail(parameters):
    with pytest.raises(WBPPParameterError) as error:
        validate_parameters(parameters)
    assert error.value.code == "unknown_parameter"


@pytest.mark.parametrize("parameters", [
    {"localNormalization": "false"}, {"localNormalization": 0},
    {"localNormalizationMethod": True}, {"localNormalizationMethod": 0.0},
    {"localNormalizationMethod": 2}, {"localNormalizationGridSize": 2**53},
    {"sigmaLow_4": float("nan")}, {"sigmaLow_4": float("inf")},
    {"sigmaLow_4": True}, {"sigmaLow_4": 10**400},
    {"frameSelection.FWHM.compareMode": 2}, {"referenceImage": "bad\0path"},
])
def test_types_nonfinite_values_and_verified_enums_are_rejected(parameters):
    with pytest.raises(WBPPParameterError) as error:
        validate_parameters(parameters)
    assert error.value.code == "invalid_parameter"


def test_glass_can_disable_ln_but_cannot_claim_a_matching_ln_algorithm():
    assert validate_parameters({"localNormalization": False}, target="glass") == {
        "localNormalization": False,
    }
    assert glass_option_overrides({"localNormalization": False}) == {"local_normalization": False}
    for parameters in (
        {"localNormalization": True}, {"localNormalizationMethod": 0},
        {"localNormalizationGridSize": 4}, {"rejection_4": 999},
        {"subframesWeightsMethod": 0}, {"imageRegistration": False},
    ):
        with pytest.raises(WBPPParameterError) as error:
            glass_option_overrides(parameters)
        assert error.value.code == "unsupported_parameter"


def test_shared_exposure_tolerances_require_the_verified_grouping_profile():
    parameters = {"darkExposureTolerance": 10, "lightExposureTolerance": 0.25}
    assert glass_option_overrides(parameters, grouping_profile="wbpp-3.1.2") == {
        "dark_exposure_tolerance_s": 10, "light_exposure_tolerance_s": 0.25,
    }
    assert glass_option_overrides(
        {"darkExposureTolerance": 0}, grouping_profile="wbpp-3.1.2",
    ) == {"dark_exposure_tolerance_s": 0}
    for context in (None, "legacy", "unknown"):
        with pytest.raises(WBPPParameterError) as error:
            glass_option_overrides(parameters, grouping_profile=context)
        assert error.value.code == "unsupported_parameter"
    with pytest.raises(WBPPParameterError) as error:
        glass_option_overrides({"darkExposureTolerance": -1}, grouping_profile="wbpp-3.1.2")
    assert error.value.code == "invalid_parameter"
    with pytest.raises(WBPPParameterError):
        glass_option_overrides({"lightExposureTolerance": float("nan")}, grouping_profile="wbpp-3.1.2")
    prop = parameter_schema(target="glass")["properties"]["darkExposureTolerance"]
    assert prop["minimum"] == 0
    assert prop["x-wbpp"]["requires_grouping_profile"] == "wbpp-3.1.2"


def test_transport_preserves_repeated_paths_unicode_boolean_and_dotted_values():
    result = build_wbpp_arguments(
        {"localNormalization": False, "frameSelection.FWHM.value": 3.5,
         "outputDirectory": "C:/work with space/结果"},
        files=["C:/input/a.fits", "C:/input/b.fits"], directories=["C:/bias"], load_only=True,
    )
    assert result == [
        "automationMode=true", "frameSelection.FWHM.value=3.5", "localNormalization=false",
        "outputDirectory=C:/work with space/结果", "file=C:/input/a.fits", "file=C:/input/b.fits",
        "dir=C:/bias", "loadOnly",
    ]


@pytest.mark.parametrize("text", ["a,b", "a=b", "a\nb", "a\rb", "a\0b"])
def test_ambiguous_transport_is_rejected_for_parameters_and_paths(text):
    for build in (
        lambda: build_wbpp_arguments({"referenceImage": text}),
        lambda: build_wbpp_arguments({}, files=[text]),
        lambda: build_wbpp_arguments({}, directories=[text]),
    ):
        with pytest.raises(WBPPParameterError):
            build()


def test_transport_does_not_silently_iterate_a_path_string():
    with pytest.raises(WBPPParameterError):
        build_wbpp_arguments({}, files="C:/input/file.fits")
    with pytest.raises(WBPPParameterError):
        build_wbpp_arguments({}, directories=[""])
    with pytest.raises(WBPPParameterError):
        build_wbpp_arguments({}, load_only="false")


def test_schema_reports_bounded_support_and_does_not_inject_defaults():
    schema = parameter_schema(target="glass")
    assert schema["additionalProperties"] is False
    assert schema["properties"]["localNormalization"]["enum"] == [False]
    assert "localNormalizationMethod" not in schema["properties"]
    assert validate_parameters({}) == {}
    assert build_wbpp_arguments({}) == ["automationMode=true"]
    catalog = parameter_catalog()
    catalog["parameters"]["localNormalizationMethod"]["enum"].append(999)
    assert 999 not in parameter_catalog()["parameters"]["localNormalizationMethod"]["enum"]


def test_local_source_inspection_reports_facts_without_vendor_source():
    root = Path("C:/Program Files/PixInsight/src/scripts/BatchPreprocessing")
    if not root.is_dir():
        pytest.skip("Optional consistency check requires the local licensed WBPP installation.")
    facts = inspect_local_catalog(root)
    if facts["observed_wbpp_version"] != "3.1.2":
        pytest.skip("Catalog baseline is WBPP 3.1.2, review a newer version separately.")
    assert facts["literal_getters"]["localNormalizationMethod"]["type"] == "integer"
    assert facts["literal_getters"]["localNormalizationPsfGrowth"]["type"] == "number"
    assert facts["indexed_bases"]["rejection"] == "integer"
    for filename, provenance in facts["source_files"].items():
        assert filename.endswith(".js")
        assert len(provenance["sha256"]) == 64
        assert set(provenance) == {"sha256", "bytes"}
    for name, spec in parameter_catalog()["parameters"].items():
        if spec["scope"] == "global":
            assert name in facts["literal_getters"] or name in {
                "bestFrameReferenceMethod", "imageSolverObservationTime",
                "localNormalizationReferenceFrameGenerationMethod",
            }  # These three are imported through the installed alias helper.
        if name in facts["literal_getters"]:
            assert spec["type"] == facts["literal_getters"][name]["type"]
        if "base_name" in spec:
            assert spec["type"] == facts["indexed_bases"][spec["base_name"]]
