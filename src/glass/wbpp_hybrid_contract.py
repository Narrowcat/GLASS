"""Fail-closed parameter contract for native WBPP preparation + CUDA ESD.

Native WBPP performs calibration, measurements, bad-frame screening, registration
and both LN reference construction and model estimation. The bounded GPU stage
consumes registered mono images, native XNML models and native PSF weights. This
is neither the complete WBPP UI nor a certificate of numerical equivalence.
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping

from glass.wbpp_parameters import parameter_catalog, parameter_schema, validate_parameters

PROFILE = "wbpp-3.1.2-native-cuda-esd-v1"

# Measured on PI 1.9.5 build 1706, native_probes/native_enums_v1/native_report.json.
# These are process enum values, not the misleading automation help's UI order.
NATIVE_ENUMS = {
    "ImageIntegration.Average": 0, "ImageIntegration.Rejection_ESD": 8,
    "ImageIntegration.PSFSignalWeight": 7, "ImageIntegration.LocalNormalization": 5,
    "ImageIntegration.LocalRejectionNormalization": 3, "BPP.REJECTION_AUTO": 999,
}

_FIXED_PARAMETERS = {
    "combination_4": 0,
    "integrate": True, "imageRegistration": True, "localNormalization": True,
    "subframeWeightingEnabled": True, "subframesWeightsMethod": 0,
    "generateRejectionMaps": True,
    "lightsLargeScaleRejectionHigh": False, "lightsLargeScaleRejectionLow": False,
    "lightsLargeScaleRejectionLayersHigh": 2, "lightsLargeScaleRejectionLayersLow": 2,
    "lightsLargeScaleRejectionGrowthHigh": 2, "lightsLargeScaleRejectionGrowthLow": 2,
    "autocrop": False, "platesolve": False, "recombineRGB": False,
    "usePipelineScript": False, "usePipelineBuilderScript": False,
    "frameSelectionInteractive": False, "localNormalizationInteractiveMode": False,
    "platesolveFallbackManual": False,
    "reuseLastReferenceFrames": False, "reuseLastLNReferenceFrames": False,
}
_GPU_DEFAULTS = {"ESD_Outliers_4": 0.3, "ESD_Significance_4": 0.05, "minWeight": 0.05}

# prepare_config owns these values and rejects their presence even when equal.
# Other fixed values must be passed explicitly to the native importer.
_PREPARER_OWNED = {
    "integrate", "localNormalization", "imageRegistration", "usePipelineScript",
    "usePipelineBuilderScript", "frameSelectionInteractive", "localNormalizationInteractiveMode",
    "platesolveFallbackManual", "platesolve", "autocrop", "recombineRGB", "outputDirectory",
}

_UPSTREAM_SCALARS = set("""
    smartNamingOverride detectMasterIncludingFullPath preserveWhiteBalance
    groupingKeywordsEnabled keywords fitsCoordinateConvention darkOptimizationLow
    darkExposureTolerance lightExposureTolerance lightExposureTolerancePost
    overscanEnabled overscanImageX0 overscanImageY0 overscanImageX1 overscanImageY1
    flatsLargeScaleRejection flatsLargeScaleRejectionLayers flatsLargeScaleRejectionGrowth
    linearPatternSubtraction linearPatternSubtractionRejectionLimit linearPatternSubtractionMode
    frameSelectionEnabled pixelInterpolation clampingThreshold maxStars distortionCorrection
    maxSplinePoints rigidTransformations structureLayers hotPixelFilterRadius
    noiseReductionFilterRadius minStructureSize sensitivity peakResponse brightThreshold
    maxStarDistortion allowClusteredSources useTriangleSimilarity referenceImage
    bestFrameReferenceMethod bestFrameReferenceKeyword localNormalizationGenerateImages
    localNormalizationMethod localNormalizationMaxIntegratedFrames
    localNormalizationBestReferenceSelectionMethod localNormalizationGridSize
    localNormalizationReferenceFrameGenerationMethod localNormalizationPsfType
    localNormalizationPsfGrowth localNormalizationPsfMaxStars localNormalizationPsfMinSNR
    localNormalizationPsfAllowClusteredSources localNormalizationLowClippingLevel
    localNormalizationHighClippingLevel percentileLow_4 percentileHigh_4 sigmaLow_4 sigmaHigh_4
""".split())


class HybridContractError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _upstream_names() -> set[str]:
    names = set(_UPSTREAM_SCALARS)
    for name, spec in parameter_catalog()["parameters"].items():
        if spec["scope"] in ("overscan_region", "frame_selection"):
            names.add(name)
        elif spec["scope"] == "image_type" and spec["index"] in (1, 2, 3):
            names.add(name)
    return names


def hybrid_parameter_schema() -> dict[str, Any]:
    """Return the bounded shared-name schema; runtime group checks are additional."""
    properties = parameter_schema(target="wbpp")["properties"]
    allowed = _upstream_names() | set(_FIXED_PARAMETERS) | set(_GPU_DEFAULTS) | {"rejection_4"}
    selected = {key: properties[key] for key in sorted(allowed)}
    for key, value in _FIXED_PARAMETERS.items():
        selected[key]["const"] = value
    selected["rejection_4"]["enum"] = [999, 8]
    for key in ("ESD_Outliers_4", "ESD_Significance_4"):
        selected[key].update(exclusiveMinimum=0, exclusiveMaximum=1)
    selected["minWeight"].update(minimum=0, maximum=1)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
        "additionalProperties": False, "properties": selected, "x-profile": PROFILE,
        "x-runtime-constraints": {"rejection_4=999": "prepared active count >=15",
                                  "rejection_4=8": "prepared active count >=3"},
        "x-wbpp-equivalence": "not_certified",
    }


def validate_hybrid_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Validate before starting PixInsight; return separate native/GPU controls.

    The same ESD/minWeight values go to both phases. Altering them after native
    preparation would change LN-reference integration or earlier frame screening.
    Caller must subsequently verify every prepared POST group with the runtime
    manifest, since failed registrations/LN can change Auto's selected algorithm.
    """
    provided = validate_parameters(parameters, target="wbpp")
    allowed = _upstream_names() | set(_FIXED_PARAMETERS) | set(_GPU_DEFAULTS) | {"rejection_4"}
    unsupported = sorted(set(provided) - allowed)
    if unsupported:
        raise HybridContractError("unsupported_parameter", f"Parameters outside the hybrid profile: {unsupported}")
    for name, expected in _FIXED_PARAMETERS.items():
        if name in provided and provided[name] != expected:
            raise HybridContractError("unsupported_parameter", f"{PROFILE} requires {name}={expected!r}.")
    effective = {**_FIXED_PARAMETERS, **_GPU_DEFAULTS, "rejection_4": 999, **provided}
    if effective["rejection_4"] not in (999, 8):
        raise HybridContractError("unsupported_parameter", "rejection_4 must be Auto (999) or native ESD (8).")
    for name in ("ESD_Outliers_4", "ESD_Significance_4"):
        if not 0 < effective[name] < 1:
            raise HybridContractError("invalid_parameter", f"{name} must be strictly between 0 and 1.")
    if not 0 <= effective["minWeight"] <= 1:
        raise HybridContractError("invalid_parameter", "minWeight must be in [0,1].")
    gpu = {key: effective[key] for key in _GPU_DEFAULTS}
    native = {key: value for key, value in effective.items() if key not in _PREPARER_OWNED}
    return {
        "profile": PROFILE, "equivalence": "not_certified",
        "requested_parameters": dict(provided), "effective_parameters": effective,
        "native_parameters": native, "gpu_parameters": gpu,
        "effective_controls": {
            "native_baseline": {"pixinsight": "1.9.5", "build": 1706, "wbpp": "3.1.2"},
            "native_pipeline_integrate_intent": True,
            "native_final_light_integration": "deferred_after_normal_pipeline_construction",
            "native_bad_frame_screening": "required_before_reference_selection_registration_and_LN",
            "native_ln_reference_integration": "preserved_with_WBPP_overrides_including_minWeight=0",
            "final_combination": "Average", "final_rejection": "Rejection_ESD",
            "final_output_normalization": "LocalNormalization",
            "final_rejection_normalization": "LocalRejectionNormalization",
            "final_weights": "native_PSFSignalWeight", "final_weight_scale": "BWMV",
            "subtractPedestals": False, "rangeClipLow": True, "rangeLow": 0,
            "rangeClipHigh": False, "clipLow": True, "clipHigh": True,
            "generateRejectionMaps": True, "generateCoverageMap": True,
            "final_low_weight_test": "normalized_native_weight >= minWeight, positive weight required",
            "autocrop": False, "platesolve": False, "recombineRGB": False,
            "drizzle_integration": False, "drizzle_metadata_update": False,
            "unsupported_native_final_diagnostics": ["native final-master MRS/SNR report", "complete PixInsight keyword/history output"],
        },
        "runtime_requirements": [
            "verify pinned native versions and enum values", "native bad-frame screening completed",
            "all POST groups are mono and regular; no drizzle integration",
            "Auto resolves to ESD after native registration/LN failures, or explicit ESD was requested",
            "native final settings match requested ESD and minWeight controls",
            "registered XISF are one-channel Float32 and every XNML/weight row matches an input hash",
        ],
    }


def _require(condition: bool, message: str, code: str = "prepared_contract_mismatch") -> None:
    if not condition:
        raise HybridContractError(code, message)


def _equal_number(value: Any, expected: float | int) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value) and math.isclose(
            value, expected, rel_tol=1e-12, abs_tol=1e-15,
        )
    except OverflowError:
        return False


def validate_prepared_group(
    group: Mapping[str, Any], params: Mapping[str, Any], manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify native runtime routing and settings before weight export/CUDA.

    ``params`` is the original WBPP parameter object or the contract's
    ``effective_parameters`` object. This function performs no filesystem I/O;
    replay must verify hashes, one-channel Float32 images, XNMLs and weight rows.
    A manifest is optional for unit-level group checks; production must provide
    it to verify the native baseline and the skipped-bad-frame-screening hazard.
    """
    contract = validate_hybrid_parameters(params)
    effective = contract["effective_parameters"]
    _require(isinstance(group, Mapping), "group must be an object.")
    _require(isinstance(group.get("id"), str) and bool(group["id"].strip()), "Missing native group id.")
    _require(group.get("is_post_light") is True and group.get("is_active") is True
             and group.get("is_hidden") is False, "Expected a visible active POST light group.")
    _require(group.get("image_type") == 4 and group.get("mode") == 2, "Unexpected native group type/mode.")
    _require(group.get("is_cfa") is False, "CFA groups are outside the mono profile.")
    _require(group.get("fast_integration_enabled") is False, "FastIntegration groups are unsupported.")
    _require(group.get("drizzle_enabled") is False, "DrizzleIntegration groups are unsupported.")
    frames = group.get("active_frames")
    _require(isinstance(frames, list), "active_frames must be a list.")
    minimum = 15 if effective["rejection_4"] == 999 else 3
    _require(len(frames) >= minimum,
             f"rejection_4={effective['rejection_4']} requires at least {minimum} prepared active frames; got {len(frames)}.",
             "unsupported_prepared_frame_count")
    paths = []
    for frame in frames:
        _require(isinstance(frame, Mapping), "Invalid native frame entry.")
        for key, exists in (("registered_path", "registered_exists"), ("xnml_path", "xnml_exists")):
            _require(isinstance(frame.get(key), str) and bool(frame[key]) and frame.get(exists) is True,
                     f"Native frame lacks verified {key}.")
        paths.append(frame["registered_path"].replace("\\", "/").casefold())
    _require(len(set(paths)) == len(paths), "Duplicate prepared image paths.")
    actual = group.get("effective_final_integration")
    _require(isinstance(actual, Mapping), "Missing native effective_final_integration evidence.")
    checks = {
        "combination": 0, "requested_rejection": effective["rejection_4"], "resolved_rejection": 8,
        "active_frame_count": len(frames), "subframes_weights_method": 0,
        "min_weight": effective["minWeight"], "esd_outliers_fraction": effective["ESD_Outliers_4"],
        "esd_alpha": effective["ESD_Significance_4"],
    }
    for name, expected in checks.items():
        _require(_equal_number(actual.get(name), expected), f"Native {name} differs from the hybrid request.")
    _require(actual.get("subframe_weighting_enabled") is True, "Native PSF weighting was disabled.")
    if manifest is not None:
        _require(isinstance(manifest, Mapping) and manifest.get("status") == "prepared", "Native preparation did not succeed.")
        _require(manifest.get("pixinsight_version") == "1.9.5" and manifest.get("pixinsight_build") == 1706
                 and manifest.get("wbpp_version") == "3.1.2", "Native version differs from the audited baseline.")
        observed = manifest.get("native_enums", {})
        _require(isinstance(observed, Mapping), "Missing native enum evidence.")
        for name, expected in NATIVE_ENUMS.items():
            _require(type(observed.get(name)) is int and observed[name] == expected, f"Native enum mismatch: {name}.")
        _require(manifest.get("final_integration_executed") is False, "Native final integration unexpectedly ran.")
        operations = manifest.get("operations")
        _require(isinstance(operations, list) and all(isinstance(op, Mapping) for op in operations), "Missing native operation evidence.")
        _require(all(op.get("status") == 2 for op in operations), "Native operation failed or was unfinished.")
        screening = [i for i, op in enumerate(operations) if op.get("name") == "Bad frames rejection"]
        _require(len(screening) == 1, "Native bad-frame screening is missing or ambiguous.")
        downstream = {"Reference frame selection", "Registration", "LN reference generation",
                      "LN reference [interactive]", "Local Normalization"}
        _require(all(i > screening[0] for i, op in enumerate(operations) if op.get("name") in downstream),
                 "Native bad-frame screening must precede reference selection, registration and LN.")
        for name in ("Registration", "Local Normalization"):
            _require(any(op.get("name") == name and op.get("group_id") == group["id"] for op in operations),
                     f"Missing native {name} operation for this group.")
        deferred = manifest.get("deferred_final_integration")
        _require(isinstance(deferred, list) and any(isinstance(op, Mapping) and op.get("group_id") == group.get("id")
                                                   for op in deferred), "Final integration was not explicitly deferred for this group.")
    return {
        "profile": PROFILE, "group_id": group.get("id"), "frame_count": len(frames),
        "resolved_rejection": "Rejection_ESD", "native_baseline_verified": manifest is not None,
        "effective_controls": deepcopy(contract["effective_controls"]),
        "remaining_checks": ["one-channel Float32 XISF", "XNML geometry and hashes", "native PSF weight provenance and per-frame correspondence"],
        "equivalence": "not_certified",
    }
