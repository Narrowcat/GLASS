import copy
import math

import pytest

from glass.engine.wbpp_frame_selection import (
    evaluate_custom_formula,
    export_csv_weights,
    import_csv_weights,
    integration_weights_from_measurements,
    resolve_registration_references,
    select_frames,
    select_ln_reference,
    select_registration_reference,
    weighting_preset_parameters,
)


def _document(weights=(1, 2, 3)):
    return {"rows": [{"source_id": f"F{i}", "metrics": {
        "PSFSignalWeight": value, "PSFSNR": 2 * value, "SNR": 3 * value,
        "FWHM": 10 - i, "eccentricity": 0.5 - 0.01 * i, "numberOfStars": 10 + i,
        "median": 0.1 + i * 0.01, "Mstar": 0.01 + i * 0.001,
    }} for i, value in enumerate(weights)]}


def test_bad_frames_boundary_is_strict_and_order_is_preserved():
    document = _document((1, 0.05, math.nextafter(0.05, 0), 0, 0.06))
    original = copy.deepcopy(document)
    result = select_frames(document)
    assert result["accepted_source_ids"] == ["F0", "F1", "F4"]
    assert result["rejected_source_ids"] == ["F2", "F3"]
    assert result["rows"][1]["normalized_weight"] == 0.05
    assert document == original


def test_normalization_is_per_post_group():
    document = _document((100, 1, 0.05))
    document["rows"][0]["post_group_id"] = "A"
    for row in document["rows"][1:]:
        row["post_group_id"] = "B"
    assert select_frames(document)["accepted_source_ids"] == ["F0", "F1", "F2"]


@pytest.mark.parametrize("parameters", [{"integrate": False}, {"subframesWeightsMethod": 2}])
def test_native_queue_skips_bad_frame_rejection(parameters):
    result = select_frames(_document((1, 0)), parameters=parameters)
    assert result["accepted_source_ids"] == ["F0", "F1"]
    assert result["audit"]["groups"][0]["bad_frames_operation"] is False


def test_zero_maximum_skips_rejection_and_missing_weight_is_zero_when_maximum_positive():
    document = _document((0, 0))
    del document["rows"][0]["metrics"]["PSFSignalWeight"]
    result = select_frames(document)
    assert result["accepted_source_ids"] == ["F0", "F1"]
    assert result["audit"]["groups"][0]["skip_reason"] == "zero_maximum"
    document["rows"][1]["metrics"]["PSFSignalWeight"] = 1
    assert select_frames(document)["rejected_source_ids"] == ["F0"]


def test_min_weight_zero_keeps_zero_weights_at_this_stage():
    result = select_frames(_document((1, 0)), parameters={"minWeight": 0})
    assert result["accepted_source_ids"] == ["F0", "F1"]


def test_bad_frames_still_runs_when_weighting_is_disabled():
    result = select_frames(_document((1, 0)), parameters={"subframeWeightingEnabled": False})
    assert result["rejected_source_ids"] == ["F1"]


@pytest.mark.parametrize(("method", "metric"), [(0, "PSFSignalWeight"), (1, "PSFSNR"), (3, "SNR")])
def test_weight_method_selects_the_requested_descriptor(method, metric):
    document = _document((1, 1))
    document["rows"][1]["metrics"][metric] = 0
    result = select_frames(document, parameters={"subframesWeightsMethod": method})
    assert result["rejected_source_ids"] == ["F1"]


def test_filter_strict_comparison_and_normalization_precede_bad_frames():
    document = _document((100, 1, 0.04))
    parameters = {"frameSelectionEnabled": True, "frameSelectionInteractive": False,
                  "frameSelectionDefaultConfig": [
                      {"enabled": True, "key": "FWHM", "value": 10, "compareMode": 0}]}
    result = select_frames(document, parameters=parameters)
    assert result["accepted_source_ids"] == ["F1"]
    assert result["rows"][0]["reason"] == "frame_filter:FWHM"
    assert result["rows"][1]["normalized_weight"] == 1
    assert result["rows"][2]["reason"] == "below_minWeight"


def test_psf_filter_uses_group_normalized_values_and_rejects_equality():
    parameters = {"frameSelectionEnabled": True, "frameSelectionInteractive": False,
                  "frameSelectionDefaultConfig": [
                      {"enabled": True, "key": "PSFSignalWeight", "value": 0.5, "compareMode": 1}]}
    assert select_frames(_document((10, 5, 6)), parameters=parameters)["accepted_source_ids"] == ["F0", "F2"]


def test_missing_non_psf_filter_metric_is_not_rejected():
    document = _document((1,))
    del document["rows"][0]["metrics"]["FWHM"]
    parameters = {"frameSelectionEnabled": True, "frameSelectionInteractive": False,
                  "frameSelectionDefaultConfig": [
                      {"enabled": True, "key": "FWHM", "value": 1, "compareMode": 0}]}
    assert select_frames(document, parameters=parameters)["accepted_source_ids"] == ["F0"]


def test_formula_uses_group_ranges_and_zero_range_contributes_zero():
    document = _document((1, 2, 3))
    parameters = {"subframesWeightsMethod": 4}
    result = select_frames(document, parameters=parameters)
    metrics = [row["metrics"] for row in result["measurements"]["rows"]]
    # Default formula: 65 + 5*FWHM + 10*eccentricity + 20*SNR.
    assert [row["imageWeight"] for row in metrics] == pytest.approx([0.65, 0.825, 1])
    result = select_frames(_document((1,)), parameters=parameters)
    assert result["measurements"]["rows"][0]["metrics"]["imageWeight"] == 1


def test_formula_psf_terms_use_maximum_not_range():
    parameters = {"subframesWeightsMethod": 4, "pedestal": 0, "FWHMWeight": 0,
                  "eccentricityWeight": 0, "SNRWeight": 0, "PSFSignalWeight": 1}
    result = select_frames(_document((1, 2)), parameters=parameters)
    assert [row["metrics"]["imageWeight"] for row in result["measurements"]["rows"]] == [0.5, 1]


def test_failed_and_disabled_inputs_do_not_affect_group_maximum():
    document = _document((100, 200, 1, 0.1))
    document["rows"][0]["failed"] = True
    document["rows"][1]["disabled"] = True
    result = select_frames(document)
    assert result["accepted_source_ids"] == ["F2", "F3"]
    assert [row["reason"] for row in result["rows"][:2]] == ["measurement_failed", "disabled"]


@pytest.mark.parametrize("parameters", [
    {"unknown": 1}, {"minWeight": -1}, {"minWeight": math.nan},
    {"minWeight": True}, {"subframesWeightsMethod": True}, {"subframesWeightsMethod": 5},
    {"frameSelectionEnabled": True}, {"integrate": 1},
    {"localNormalizationMaxIntegratedFrames": 2},
    {"frameSelectionEnabled": True, "frameSelectionInteractive": False,
     "frameSelectionDefaultConfig": [{"enabled": True, "key": "custom", "value": 1,
                                      "compareMode": 0, "formula": "eval(FWHM)"}]},
])
def test_unsupported_or_ambiguous_parameters_fail(parameters):
    with pytest.raises(ValueError):
        select_frames(_document(), parameters=parameters)


def test_duplicate_identity_and_nonfinite_active_metric_fail():
    document = _document()
    document["rows"][1]["source_id"] = "F0"
    with pytest.raises(ValueError, match="unique"):
        select_frames(document)
    document = _document((1, math.inf))
    with pytest.raises(ValueError, match="finite"):
        select_frames(document)


def test_automatic_registration_prefers_lower_binning_and_stable_star_ties():
    document = _document()
    document["rows"][0]["metrics"]["numberOfStars"] = 1000
    document["rows"][2]["metrics"]["numberOfStars"] = 11
    ids = ["F0", "F2", "F1"]
    assert select_registration_reference(document, ids, {"F0": 2, "F1": 1, "F2": 1}) == "F2"
    assert select_registration_reference(document, ids, {}, manual_source_id="F0") == "F0"


@pytest.mark.parametrize(("count", "expected"), [(1, 1), (2, 1), (3, 3), (8, 3), (12, 4), (100, 20)])
def test_ln_reference_count_matches_wbpp(count, expected):
    document = _document(range(1, count + 1))
    ids = [row["source_id"] for row in document["rows"]]
    result = select_ln_reference(document, ids)
    assert result["reference_count"] == expected
    assert result["best_source_id"] == ids[-1]


@pytest.mark.parametrize(("method", "best"), [(0, "F2"), (1, "F2"), (2, "F0"), (3, "F0"), (4, "F2")])
def test_ln_metric_direction_and_single_best(method, best):
    result = select_ln_reference(_document(), ["F0", "F1", "F2"], parameters={
        "localNormalizationBestReferenceSelectionMethod": method,
        "localNormalizationReferenceFrameGenerationMethod": 0,
    })
    assert result["reference_source_ids"] == [best]


def test_integration_weights_use_explicit_ic_document_and_exact_float64():
    ic = _document((0.26738136281921515, 1.23456789012345, 0))
    result = integration_weights_from_measurements(ic, ["F1", "F0", "F2"])
    assert result["rows"][0]["normalized_weights"] == [1]
    assert result["rows"][1]["normalized_weights"] == [0.26738136281921515 / 1.23456789012345]
    assert result["rows"][2]["normalized_weights"] == [0]
    unity = integration_weights_from_measurements({"rows": [{"source_id": "F", "metrics": {}}]},
                                                 ["F"], weighting_enabled=False)
    assert unity["rows"][0]["normalized_weights"] == [1]


def test_unknown_or_empty_eligible_sets_do_not_choose_a_reference():
    with pytest.raises(ValueError, match="Eligible"):
        select_ln_reference(_document(), ["missing"])
    with pytest.raises(ValueError, match="No eligible"):
        select_registration_reference(_document(), [], {})
    assert select_frames(_document(), eligible_ids=[])["accepted_source_ids"] == []


@pytest.mark.parametrize(("expression", "expected"), [
    ("fwhm + SNR / Stars", 10.3), ("Math.pow(Stars,2)", 100),
    ("2 ** 3 ** 2", 512), ("(-2) ** 2", 4), ("2 ** -2", 0.25),
    ("-3 % 2", -1), ("0 && 1/0", 0), ("2 || 1/0", 2),
    ("null ?? 5", 5), ("undefined ?? 9", 9), ("0 ?? 5", 0),
    ("true ? Stars : 1/0", 10), ("(true === 1) ? 4 : 5", 5),
    ("(true == 1) ? 4 : 5", 4), ("(null == undefined) ? 4 : 5", 4),
    ("(null === undefined) ? 4 : 5", 5), ("(null == 0) ? 4 : 5", 5),
    ("-1 >>> 0", 4294967295), ("2147483648 >> 0", -2147483648),
    ("1 << 33", 2), ("~1", -2), ("2 ^ 3", 1), ("1,2,3", 3),
    ("Math.imul(4294967295,4294967295)", 1), ("Math.clz32(0)", 32),
    ("Math.round(0.49999999999999994)", 0), ("Math.round(-1.5)", -1),
    ("isNaN(0/0) ? 1 : 2", 1), ("Math.hypot(3,4)", 5),
    ("/* comment */ Math.max(1,2,3,)", 3),
    ("(null ?? 2) || 3", 2), ("Math.cbrt(-27)", -3),
])
def test_numeric_javascript_expression_semantics(expression, expected):
    assert evaluate_custom_formula(expression, _document()["rows"][0]["metrics"]) == expected


@pytest.mark.parametrize("expression", ["1/0", "0/0", "Math.sqrt(-1)", "true", "null", "undefined",
                                      "Math.max()", "Math.min()", "Math.pow(-1,Infinity)"])
def test_invalid_per_frame_formula_results_are_missing_values(expression):
    assert evaluate_custom_formula(expression, {}) is None


@pytest.mark.parametrize("expression", ["Math.round(-0.5)", "Math.ceil(-0.1)", "Math.trunc(-0.1)",
                                      "Math.sign(-0)", "Math.min(0,-0)"])
def test_expression_preserves_javascript_negative_zero(expression):
    value = evaluate_custom_formula(expression, {})
    assert value == 0 and math.copysign(1, value) < 0


@pytest.mark.parametrize("expression", ["-2 ** 2", "null ?? 2 || 3", "Math.random()", "Math.constructor(1)",
                                      "FWHM=0", "eval(1)", "File.readTextFile(1)", "(()=>1)()",
                                      "[1][0]", "'1' + 2", "globalThis.x", "Math[0]", "while(true){}"])
def test_unsafe_or_unsupported_expression_syntax_is_never_executed(expression):
    with pytest.raises(ValueError):
        evaluate_custom_formula(expression, {})


def test_flat_filter_fields_custom_formula_and_nan_do_not_mutate_the_document():
    document = _document((1, 2, 3))
    original = copy.deepcopy(document)
    parameters = {"frameSelectionEnabled": True, "frameSelectionInteractive": False,
                  "frameSelection.custom.enabled": True, "frameSelection.custom.formula": "FWHM > 9 ? NaN : Stars",
                  "frameSelection.custom.compareMode": 1, "frameSelection.custom.value": 11}
    result = select_frames(document, parameters=parameters)
    assert result["accepted_source_ids"] == ["F0", "F2"]
    assert result["measurements"]["rows"][0]["metrics"]["custom"] is None
    assert document == original


def test_interactive_selection_requires_and_applies_explicit_decisions_before_bad_frames():
    parameters = {"frameSelectionEnabled": True, "frameSelectionInteractive": True}
    document = _document((100, 1, 0.1))
    result = select_frames(document, parameters=parameters,
                           decisions={"accepted_source_ids": ["F1", "F2"]})
    assert result["accepted_source_ids"] == ["F1", "F2"]
    assert result["rows"][0]["reason"] == "interactive_decision"
    with pytest.raises(ValueError, match="Interactive"):
        select_frames(document, parameters=parameters)
    with pytest.raises(ValueError, match="require"):
        select_frames(document, decisions={"accepted_source_ids": ["F1"]})


def test_fast_integration_group_skips_bad_frames_and_formula_generation():
    document = _document((1, 0))
    for row in document["rows"]:
        row["fast_integration"] = True
    result = select_frames(document, parameters={"subframesWeightsMethod": 4})
    assert result["accepted_source_ids"] == ["F0", "F1"]
    assert result["audit"]["groups"][0]["skip_reason"] == "fast_integration"
    assert "imageWeight" not in result["measurements"]["rows"][0]["metrics"]


@pytest.mark.parametrize(("preset", "first"), [(1, .65), (2, .4), (3, .1), (4, .6),
                                               (5, .33333333333333326), (6, .33333333333333326)])
def test_gui_weighting_presets_and_parameter_load_are_distinct(preset, first):
    parameters = {"subframesWeightsMethod": 4, **weighting_preset_parameters(preset)}
    result = select_frames(_document(), parameters=parameters)
    assert result["measurements"]["rows"][0]["metrics"]["imageWeight"] == first
    loaded = select_frames(_document(), parameters={"subframesWeightsMethod": 4,
                                                    "subframeWeightingPreset": preset})
    assert loaded["measurements"]["rows"][0]["metrics"]["imageWeight"] == .65


def _reference_groups():
    return [{"group_id": "A", "source_ids": ["F0"], "binning": 1, "keywords": {"TARGET": "M31"}},
            {"group_id": "B", "source_ids": ["F1"], "binning": 1, "keywords": {"TARGET": "M31"}},
            {"group_id": "C", "source_ids": ["F2"], "binning": 1, "keywords": {"TARGET": "M42"}}]


def test_keyword_reference_scopes_and_missing_keyword_group():
    groups = _reference_groups()
    result = resolve_registration_references(_document(), groups, parameters={
        "bestFrameReferenceMethod": 2, "bestFrameReferenceKeyword": "TARGET"})
    assert result["by_group"] == {"A": {"source_id": "F1"}, "B": {"source_id": "F1"},
                                   "C": {"source_id": "F2"}}
    groups[0]["keywords"] = {}
    groups[1]["keywords"] = {"TARGET": ""}
    result = resolve_registration_references(_document(), groups, parameters={
        "bestFrameReferenceMethod": 2, "bestFrameReferenceKeyword": "TARGET"})
    assert result["rows"][0]["scope"] == "__undefined__"
    assert result["rows"][1]["scope"] == "__undefined__"


def test_cached_reference_reuse_and_sibling_propagation_preserve_existing_differences():
    cache = {"A": {"path": "C:/old_A.npy", "valid": True},
             "C": {"path": "C:/old_C.npy", "valid": True}}
    result = resolve_registration_references(_document(), _reference_groups(),
                                             parameters={"reuseLastReferenceFrames": True},
                                             cached_references=cache)
    assert result["by_group"] == {"A": {"path": "C:/old_A.npy"}, "B": {"path": "C:/old_A.npy"},
                                   "C": {"path": "C:/old_C.npy"}}
    assert [row["selection"] for row in result["rows"]] == ["reused", "propagated", "reused"]


def test_invalid_cached_reference_reselects_within_keyword_scope():
    result = resolve_registration_references(_document(), _reference_groups(), parameters={
        "reuseLastReferenceFrames": True, "bestFrameReferenceMethod": 2,
        "bestFrameReferenceKeyword": "TARGET"}, cached_references={
            "A": {"path": "deleted.npy", "valid": False}, "C": {"path": "external.npy"}})
    assert result["by_group"]["A"] == {"source_id": "F1"}
    assert result["by_group"]["C"] == {"path": "external.npy"}


def test_manual_reference_resolves_to_current_green_channel_and_reuse_still_wins():
    result = resolve_registration_references(_document(), _reference_groups(), parameters={
        "bestFrameReferenceMethod": 0, "referenceImage": "C:/original.fit",
        "reuseLastReferenceFrames": True}, reference_bindings={
            "C:/original.fit": {"source_id": "F0", "current_paths": {
                "_G": "C:/green.npy", "default": "C:/default.npy"}}},
        cached_references={"A": {"path": "C:/old.npy"}})
    assert result["by_group"]["A"] == {"path": "C:/old.npy"}
    assert result["by_group"]["B"] == {"source_id": "F0", "path": "C:/green.npy"}


def test_reference_external_manual_decision_needs_no_star_catalog():
    result = resolve_registration_references({"rows": []}, [{"group_id": "G", "source_ids": [],
                                                             "binning": 1}],
                                             parameters={"bestFrameReferenceMethod": 0},
                                             decision={"path": "C:/external.npy"})
    assert result["by_group"]["G"] == {"path": "C:/external.npy"}


def test_manual_mode_can_reuse_group_reference_without_unused_global_fallback():
    groups = [{"group_id": "G", "source_ids": [], "binning": 1}]
    result = resolve_registration_references({"rows": []}, groups, parameters={
        "bestFrameReferenceMethod": 0, "reuseLastReferenceFrames": True},
        decision={"by_group": {"G": {"path": "C:/cached.npy", "valid": True}}})
    assert result["by_group"] == {"G": {"path": "C:/cached.npy"}}
    assert result["rows"][0]["selection"] == "reused"
    with pytest.raises(ValueError, match="nonempty"):
        resolve_registration_references({"rows": []}, groups, parameters={
            "bestFrameReferenceMethod": 0, "reuseLastReferenceFrames": True},
            decision={"by_group": {"G": {"valid": False}}})


def test_ln_interactive_and_reused_reference_inputs_are_explicit():
    document = _document()
    result = select_ln_reference(document, ["F0", "F1", "F2"], parameters={
        "localNormalizationInteractiveMode": True}, decision={"source_ids": ["F1"]})
    assert result["reference_source_ids"] == ["F1"]
    result = select_ln_reference(document, ["F0", "F1", "F2"], parameters={
        "reuseLastLNReferenceFrames": True}, decision={"paths": ["C:/previous.npy"]})
    assert result["selection"] == "reused" and result["reference_paths"] == ["C:/previous.npy"]
    with pytest.raises(ValueError, match="Interactive LN"):
        select_ln_reference(document, ["F0", "F1", "F2"], parameters={
            "localNormalizationInteractiveMode": True})
    with pytest.raises(ValueError, match="one reference"):
        select_ln_reference(document, ["F0", "F1", "F2"], parameters={
            "localNormalizationInteractiveMode": True}, decision={"source_ids": ["F0", "F1"]})


@pytest.mark.parametrize(("method", "metric", "mode"), [(0, "PSFSignalWeight", "PSFSignalWeight"),
    (1, "PSFSNR", "PSFSNR"), (2, "PSFScaleSNR", "PSFScaleSNR"), (3, "SNREstimate", "SNREstimate")])
def test_final_weight_modes_consume_actual_registered_ii_measurements(method, metric, mode):
    document = {"channels": 1, "producer": "independent_II_GPU", "rows": [
        {"source_id": "A", "metrics": {metric: 2}}, {"source_id": "B", "metrics": {metric: 8}}]}
    result = integration_weights_from_measurements(document, ["A", "B"], parameters={
        "subframesWeightsMethod": method})
    assert result["raw_weights"] == [2, 8] and result["normalized_weights"] == [.25, 1]
    assert result["weight_mode"] == mode and result["producer"] == "independent_II_GPU"
    assert result["context"] == "ImageIntegration_registered"


def test_three_channel_formula_weights_csv_roundtrip_and_equal_weight_mode():
    document = _document()
    document["channels"] = 3
    values = {"F0": [1, 2, 3], "F1": [4, 3, 2], "F2": [2, 4, 1]}
    result = integration_weights_from_measurements(document, ["F0", "F1", "F2"],
        parameters={"subframesWeightsMethod": 4}, csv_weights=values)
    assert result["normalized_weights"] == [[.25, .5, 1], [1, .75, 2/3], [.5, 1, 1/3]]
    paths = {"F0": "C:/a,comma.fit", "F1": 'C:/has"quote.fit', "F2": "C:/spaces name.fit"}
    text = export_csv_weights(result, paths)
    assert import_csv_weights(text, paths, channels=3) == values
    result = integration_weights_from_measurements(document, ["F0", "F1", "F2"],
                                                    parameters={"subframeWeightingEnabled": False})
    assert result["weight_mode"] == "DontCare" and result["normalized_weights"] == [[1, 1, 1]] * 3


def test_formula_weight_generation_is_not_recomputed_after_subset_rejection():
    selected = select_frames(_document(), parameters={"subframesWeightsMethod": 4})
    result = integration_weights_from_measurements(_document(), ["F0", "F1"],
        parameters={"subframesWeightsMethod": 4}, formula_document=selected["measurements"])
    assert result["raw_weights"] == [.65, .825]
    assert result["normalized_weights"] == [.65/.825, 1]
