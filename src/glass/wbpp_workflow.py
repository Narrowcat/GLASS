"""Pure, audited WBPP 3.1.2 scheduling semantics for prepared monochrome groups.

This is a plan compiler, not an image processor. It never certifies a numerical
implementation. Native process settings are symbolic, separate from the WBPP
external parameter namespace. The baseline is regular ImageIntegration, not
the per-group FastIntegration branch. Raw preparation remains an explicit
upstream requirement rather than an invented equivalent calibration pipeline.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, fields
import math
from typing import Any, Mapping, Sequence

from glass.wbpp_parameters import validate_parameters


class WorkflowPlanError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class WorkflowFrame:
    """A caller-provided current image; measurements use WBPP descriptor names."""

    id: str
    path: str
    width: int
    height: int
    measurements: Mapping[str, float] = field(default_factory=dict)
    active: bool = True
    drizzle_path: str | None = None


@dataclass(frozen=True)
class WorkflowGroup:
    """Already grouped inputs. Input stage is an explicit caller attestation.

    Lights require ``registered`` and calibration stacks require ``prepared``.
    ``raw`` and other earlier stages are reported as unsupported preparation.
    The grouping/matching algorithm itself is outside this compiler's scope.
    """

    id: str
    image_type: str
    frames: Sequence[WorkflowFrame]
    input_stage: str = "registered"
    is_cfa: bool = False
    integration_mode: str = "regular"
    registration_reference: str | None = None
    drizzle_integration_enabled: bool = False


@dataclass(frozen=True)
class LNExecutionOutcome:
    """Observed outcomes only; missing numerical evidence stays None.

    Outcome status is pending/succeeded/failed. The selected first frame is
    retained as fallback if candidate LN or reference integration fails.
    Invalid/missing full-LN models remove frames before final integration.
    """

    candidate_normalization: str = "pending"
    reference_integration: str = "pending"
    full_normalization: str = "pending"
    failed_frame_ids: Sequence[str] = ()
    reference_path: str | None = None
    candidate_process_scale: float | None = None
    candidate_model_scale: float | None = None
    full_process_scale: float | None = None
    full_model_scale: float | None = None


_IMAGE_INDEX = {"bias": 1, "dark": 2, "flat": 3, "light": 4}
_REFERENCE_METRICS = {
    0: ("PSFSignalWeight", True), 1: ("PSFSNR", True), 2: ("Mstar", False),
    3: ("median", False), 4: ("numberOfStars", True),
}
_PSF_SYMBOLS = (
    "PSFType_Gaussian", "PSFType_Moffat15", "PSFType_Moffat4", "PSFType_Moffat6",
    "PSFType_Moffat8", "PSFType_MoffatA", "PSFType_Auto",
)
_WEIGHT_SYMBOLS = ("PSFSignalWeight", "PSFSNR", "PSFScaleSNR", "SNREstimate", "CSVWeightsFile")

# Interface/default facts checked against BPP-Global and StackEngine. Defaults
# whose numeric native enum value is unresolved are represented separately.
_DEFAULTS = {
    "localNormalization": True,
    "localNormalizationInteractiveMode": False,
    "localNormalizationGenerateImages": False,
    "localNormalizationMethod": 0,
    "localNormalizationMaxIntegratedFrames": 20,
    "localNormalizationBestReferenceSelectionMethod": 0,
    "localNormalizationGridSize": 4,
    "localNormalizationReferenceFrameGenerationMethod": 1,
    "localNormalizationPsfGrowth": 1.0,
    "localNormalizationPsfMaxStars": 24576,
    "localNormalizationPsfMinSNR": 40.0,
    "localNormalizationPsfAllowClusteredSources": True,
    "localNormalizationLowClippingLevel": 0.000045,
    "localNormalizationHighClippingLevel": 0.85,
    "reuseLastLNReferenceFrames": False,
    "subframeWeightingEnabled": True,
    "subframesWeightsMethod": 0,
    "minWeight": 0.05,
    "generateRejectionMaps": True,
    "integrate": True,
    "autocrop": True,
    "platesolve": True,
    "flatsLargeScaleRejection": False,
    "flatsLargeScaleRejectionLayers": 2,
    "flatsLargeScaleRejectionGrowth": 2,
    "lightsLargeScaleRejectionHigh": False,
    "lightsLargeScaleRejectionLayersHigh": 2,
    "lightsLargeScaleRejectionGrowthHigh": 2,
    "lightsLargeScaleRejectionLow": False,
    "lightsLargeScaleRejectionLayersLow": 2,
    "lightsLargeScaleRejectionGrowthLow": 2,
}
for _index in _IMAGE_INDEX.values():
    for _base, _value in {
        "rejection": 999, "percentileLow": 0.2, "percentileHigh": 0.1,
        "sigmaLow": 4.0, "sigmaHigh": 3.0, "linearFitLow": 5.0,
        "linearFitHigh": 3.5, "ESD_Outliers": 0.3, "ESD_Significance": 0.05,
        "RCR_Limit": 0.1,
    }.items():
        _DEFAULTS[f"{_base}_{_index}"] = _value

_SUPPORTED_PLAN_PARAMETERS = set(_DEFAULTS) | {"localNormalizationPsfType"}
# These declarations are required for omitted native symbols to be transparent;
# they are not values accepted by the external JSON parameter validator.
_SYMBOLIC_DEFAULTS = {
    **{f"combination_{index}": "ImageIntegration.Average" for index in range(1, 5)},
    "localNormalizationPsfType": "LocalNormalization.PSFType_Auto",
}


def _parameters(parameters: Mapping[str, Any] | None) -> tuple[dict[str, Any], list[str]]:
    provided = validate_parameters({} if parameters is None else parameters, target="wbpp")
    values = deepcopy(_DEFAULTS)
    values.update(provided)
    unsupported = sorted(set(provided) - _SUPPORTED_PLAN_PARAMETERS)
    for name in ("localNormalizationInteractiveMode", "reuseLastLNReferenceFrames"):
        if values[name]:
            unsupported.append(name)
    for name in (f"rejection_{index}" for index in range(1, 5)):
        if values[name] != 999:
            unsupported.append(name)  # No guessed native integer-to-enum conversion.
    if values["localNormalizationGridSize"] <= 0:
        raise WorkflowPlanError("invalid_parameter", "localNormalizationGridSize must be positive.")
    if values["localNormalizationMaxIntegratedFrames"] < 1:
        raise WorkflowPlanError("invalid_parameter", "localNormalizationMaxIntegratedFrames must be positive.")
    return values, sorted(set(unsupported))


def _validate_group(group: WorkflowGroup) -> list[WorkflowFrame]:
    if not isinstance(group, WorkflowGroup):
        raise WorkflowPlanError("invalid_group", "groups must contain WorkflowGroup objects.")
    if not isinstance(group.id, str) or not group.id or not isinstance(group.image_type, str) or (
        group.image_type not in _IMAGE_INDEX
    ):
        raise WorkflowPlanError("invalid_group", "Group requires an id and bias/dark/flat/light image_type.")
    if type(group.is_cfa) is not bool or type(group.drizzle_integration_enabled) is not bool or (
        not isinstance(group.integration_mode, str)
    ):
        raise WorkflowPlanError("invalid_group", "is_cfa must be boolean and integration_mode a string.")
    if not isinstance(group.input_stage, str):
        raise WorkflowPlanError("invalid_group", "input_stage must be a string.")
    if group.registration_reference is not None and (
        not isinstance(group.registration_reference, str) or not group.registration_reference
    ):
        raise WorkflowPlanError("invalid_group", "registration_reference must be nonempty or null.")
    if not isinstance(group.frames, Sequence) or isinstance(group.frames, (str, bytes)):
        raise WorkflowPlanError("invalid_group", "frames must be a sequence.")
    ids = set()
    active = []
    for frame in group.frames:
        if not isinstance(frame, WorkflowFrame):
            raise WorkflowPlanError("invalid_frame", "frames must contain WorkflowFrame objects.")
        if not isinstance(frame.id, str) or not frame.id or frame.id in ids or (
            not isinstance(frame.path, str) or not frame.path
        ):
            raise WorkflowPlanError("invalid_frame", "Frame IDs must be unique and paths nonempty.")
        ids.add(frame.id)
        if type(frame.active) is not bool:
            raise WorkflowPlanError("invalid_frame", "active must be boolean.")
        if frame.drizzle_path is not None and (not isinstance(frame.drizzle_path, str) or not frame.drizzle_path):
            raise WorkflowPlanError("invalid_frame", "drizzle_path must be nonempty or null.")
        if any(type(n) is not int or not 0 < n <= 2**53 - 1 for n in (frame.width, frame.height)):
            raise WorkflowPlanError("invalid_frame", "Frame dimensions must be positive integers.")
        if not isinstance(frame.measurements, Mapping):
            raise WorkflowPlanError("invalid_frame", "measurements must be a mapping.")
        if any(not isinstance(k, str) or not _finite(v) for k, v in frame.measurements.items()):
            raise WorkflowPlanError("invalid_measurements", "Measurement names must be strings and values finite numbers.")
        if frame.active:
            active.append(frame)
    if len({(f.width, f.height) for f in active}) > 1:
        raise WorkflowPlanError("shape_mismatch", "Prepared images in one group must share dimensions.")
    return active


def _finite(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def select_ln_reference(
    group: WorkflowGroup, wbpp_parameters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve automatic LN reference candidates without inventing measurements.

    Ties preserve input order, matching the stable numerical sort. The default
    noninteractive branch has no synthetic already-integrated reference frame.
    """
    frames = _validate_group(group)
    params, _ = _parameters(wbpp_parameters)
    if group.image_type != "light" or not frames:
        raise WorkflowPlanError("no_ln_candidates", "LN selection requires active light frames.")
    if params["localNormalizationInteractiveMode"] or params["reuseLastLNReferenceFrames"]:
        raise WorkflowPlanError("unsupported_selection", "Interactive/cached reference selection is not compiled.")
    metric, descending = _REFERENCE_METRICS[params["localNormalizationBestReferenceSelectionMethod"]]
    missing = [f.id for f in frames if not _finite(f.measurements.get(metric))]
    if missing:
        raise WorkflowPlanError("missing_measurements", f"Finite {metric} required for frames: {missing}")
    ranked = sorted(frames, key=lambda f: f.measurements[metric], reverse=descending)
    single = params["localNormalizationReferenceFrameGenerationMethod"] == 0
    count = 1 if single or len(ranked) < 3 else max(
        3, min(params["localNormalizationMaxIntegratedFrames"], len(ranked) // 3),
    )
    chosen = ranked[:count]
    return {
        "metric": metric, "direction": "descending" if descending else "ascending",
        "tie_break": "input_order", "eligible_count": len(frames),
        "ranked_frame_ids": [f.id for f in ranked],
        "selected_frame_ids": [f.id for f in chosen],
        "selected_paths": [f.path for f in chosen],
        "selected_count": len(chosen),
        "method": "single_best" if len(chosen) < 3 else "integrate_best_frames",
        "fallback_frame_id": ranked[0].id, "fallback_path": ranked[0].path,
        "fallback_on": ["candidate_ln_failure", "missing_candidate_ln_data", "reference_integration_failure"],
        "source": "BPP-SubframeAnalyzer.js:671-718; BPP-Processing.js:479-743",
    }


def auto_rejection(image_type: str, frame_count: int) -> str:
    """Return the process symbol used by WBPP's Auto selection."""
    if not isinstance(image_type, str) or image_type not in _IMAGE_INDEX or (
        type(frame_count) is not int or frame_count < 0
    ):
        raise WorkflowPlanError("invalid_group", "Invalid image type or frame count.")
    if frame_count <= 6:
        return "PercentileClip"
    if frame_count <= 14 or image_type in ("bias", "dark"):
        return "WinsorizedSigmaClip"
    return "Rejection_ESD"


def integration_settings(
    image_type: str, frame_count: int, wbpp_parameters: Mapping[str, Any] | None = None,
    *, use_ln: bool = False, reference_integration: bool = False, generate_drizzle: bool = False,
) -> dict[str, Any]:
    """Resolve image-affecting II controls for the audited regular/Auto branch.

    Values are native ImageIntegration symbolic names, not UI indices. These
    settings do not execute any kernel and do not assert implementation parity.
    """
    rejection = auto_rejection(image_type, frame_count)
    if any(type(value) is not bool for value in (use_ln, reference_integration, generate_drizzle)):
        raise WorkflowPlanError("invalid_parameter", "Integration stage flags must be boolean.")
    params, unsupported = _parameters(wbpp_parameters)
    index = _IMAGE_INDEX[image_type]
    if f"rejection_{index}" in unsupported or f"combination_{index}" in params:
        raise WorkflowPlanError("unresolved_native_enum", "Only default Average and Auto rejection are audited.")
    if reference_integration and (image_type != "light" or not use_ln):
        raise WorkflowPlanError("invalid_reference_integration", "Composite reference integration requires LN light inputs.")
    if use_ln and image_type != "light":
        raise WorkflowPlanError("unsupported_calibration_ln", "Calibration-stack LN is outside this workflow.")
    light = image_type == "light"
    settings = {
        "overrideImageType": True, "imageType": index, "combination": "Average",
        "rejection": rejection,
        "pcClipLow": params[f"percentileLow_{index}"],
        "pcClipHigh": params[f"percentileHigh_{index}"],
        "sigmaLow": params[f"sigmaLow_{index}"], "sigmaHigh": params[f"sigmaHigh_{index}"],
        "winsorizationCutoff": 5.0,
        "linearFitLow": params[f"linearFitLow_{index}"],
        "linearFitHigh": params[f"linearFitHigh_{index}"],
        "esdOutliersFraction": params[f"ESD_Outliers_{index}"],
        "esdAlpha": params[f"ESD_Significance_{index}"], "esdLowRelaxation": 1.0,
        "rcrLimit": params[f"RCR_Limit_{index}"],
        "clipLow": True, "clipHigh": True,
        "weightMode": _WEIGHT_SYMBOLS[params["subframesWeightsMethod"]]
        if light and params["subframeWeightingEnabled"] else "DontCare",
        "weightKeyword": "WBPPWGHT" if light and params["subframeWeightingEnabled"] else "",
        "weightScale": "WeightScale_BWMV", "weightOvershootProtection": False,
        "normalization": "AdditiveWithScaling" if light else (
            "Multiplicative" if image_type == "flat" else "NoNormalization"
        ),
        "rejectionNormalization": "Scale" if light else (
            "EqualizeFluxes" if image_type == "flat" else "NoRejectionNormalization"
        ),
        "rangeClipLow": light, "rangeLow": 0.0, "rangeClipHigh": False,
        "rangeHigh": 0.98, "mapRangeRejection": True, "reportRangeRejection": False,
        "subtractPedestals": light, "truncateOnOutOfRange": not light,
        "generate64BitResult": False,
        "generateRejectionMaps": params["generateRejectionMaps"] or params["autocrop"],
        "generateDrizzleData": light and generate_drizzle and not reference_integration,
        "generateIntegratedImage": True, "generateSlopeMaps": False,
        "evaluateSNR": light, "noiseEvaluationAlgorithm": "NoiseEvaluation_MRS",
        "mrsMinDataFraction": 0.01, "psfStructureLayers": 5, "psfType": "PSFType_Moffat4",
        "ignoreNoiseMetadata": False, "useROI": False,
        "largeScaleClipLow": params["lightsLargeScaleRejectionLow"] if light else False,
        "largeScaleClipLowProtectedLayers": params["lightsLargeScaleRejectionLayersLow"] if light else 2,
        "largeScaleClipLowGrowth": params["lightsLargeScaleRejectionGrowthLow"] if light else 2,
        "largeScaleClipHigh": params["lightsLargeScaleRejectionHigh"] if light else (
            params["flatsLargeScaleRejection"] if image_type == "flat" else False
        ),
        "largeScaleClipHighProtectedLayers": params["lightsLargeScaleRejectionLayersHigh"] if light
        else params["flatsLargeScaleRejectionLayers"] if image_type == "flat" else 2,
        "largeScaleClipHighGrowth": params["lightsLargeScaleRejectionGrowthHigh"] if light
        else params["flatsLargeScaleRejectionGrowth"] if image_type == "flat" else 2,
        "bufferSizeMB": 16, "stackSizeMB": 1024, "autoMemorySize": True,
        "autoMemoryLimit": 0.75, "useCache": light, "useFileThreads": True,
        "fileThreadOverload": 1.0, "useLowLevelAcceleration": True,
    }
    if light:
        settings["minWeight"] = params["minWeight"]
    if use_ln:
        settings.update(normalization="LocalNormalization", rejectionNormalization="LocalRejectionNormalization",
                        subtractPedestals=False)
    if reference_integration:
        # These overrides occur after the general useLN branch in WBPP.
        settings.update(normalization="AdditiveWithScaling", rejectionNormalization="LocalRejectionNormalization",
                        weightMode="PSFSignalWeight", rangeClipLow=True, rangeLow=0,
                        generateRejectionMaps=False, minWeight=0)
    return settings


def _ln_settings(params: Mapping[str, Any], frame: WorkflowFrame, *, candidate: bool) -> dict[str, Any]:
    # Additional fixed process defaults were read from the PI 1.9.5 / WBPP 3.1.2
    # exported ProcessContainer on 2026-10-08. Source assignments override them.
    return {
        "scale": {"script_requested": min(frame.width, frame.height) / params["localNormalizationGridSize"],
                  "process_assigned": None, "model_effective": None},
        "noScale": False, "globalLocationNormalization": False, "truncate": True,
        "backgroundSamplingDelta": 32, "rejection": True, "referenceRejection": candidate,
        "lowClippingLevel": params["localNormalizationLowClippingLevel"],
        "highClippingLevel": params["localNormalizationHighClippingLevel"],
        "referenceRejectionThreshold": 3.0, "targetRejectionThreshold": 3.2,
        "hotPixelFilterRadius": 2, "noiseReductionFilterRadius": 0, "modelScalingFactor": 8.0,
        "scaleEvaluationMethod": "ScaleEvaluationMethod_PSFSignal"
        if params["localNormalizationMethod"] == 0 else "ScaleEvaluationMethod_MultiscaleAnalysis",
        "localScaleCorrections": False, "psfStructureLayers": 5, "saturationThreshold": 0.75,
        "saturationRelative": True, "rejectionLimit": 0.3, "psfNoiseLayers": 1,
        "psfHotPixelFilterRadius": 1, "psfNoiseReductionFilterRadius": 0, "psfMinStructureSize": 0,
        "psfMinSNR": params["localNormalizationPsfMinSNR"],
        "psfAllowClusteredSources": params["localNormalizationPsfAllowClusteredSources"],
        "psfType": _PSF_SYMBOLS[params["localNormalizationPsfType"]]
        if "localNormalizationPsfType" in params else "PSFType_Auto",
        "psfGrowth": params["localNormalizationPsfGrowth"],
        "psfMaxStars": params["localNormalizationPsfMaxStars"], "referenceIsView": False,
        "generateNormalizedImages": "GenerateNormalizedImages_Always"
        if not candidate and params["localNormalizationGenerateImages"]
        else "GenerateNormalizedImages_ViewExecutionOnly",
        "generateNormalizationData": True, "generateInvalidData": not candidate,
        "generateHistoryProperties": True, "overwriteExistingFiles": not candidate,
        "onError": "OnError_Continue", "autoMemoryLimit": 0.85,
        "useFileThreads": True, "fileThreadOverload": 1.0,
    }


def _integration_capabilities(settings: Mapping[str, Any]) -> list[str]:
    capabilities = {
        "wbpp.image_integration.average",
        "wbpp.image_integration.rejection." + settings["rejection"],
        "wbpp.image_integration.output_normalization." + settings["normalization"],
        "wbpp.image_integration.rejection_normalization." + settings["rejectionNormalization"],
        "wbpp.image_integration.weights." + settings["weightMode"],
        "wbpp.image_integration.range_and_pedestal",
        "wbpp.image_integration.scale.BWMV",
    }
    if settings["evaluateSNR"]:
        capabilities.add("wbpp.image_integration.noise.MRS")
    if settings["generateRejectionMaps"]:
        capabilities.add("wbpp.image_integration.rejection_maps")
    if settings["generateDrizzleData"]:
        capabilities.add("wbpp.image_integration.drizzle_metadata_update")
    if settings["largeScaleClipLow"] or settings["largeScaleClipHigh"]:
        capabilities.add("wbpp.image_integration.large_scale_rejection")
    return sorted(capabilities)


def _stage(stage_id: str, kind: str, group_id: str | None, inputs: Sequence[str],
           dependencies: Sequence[str], settings: Mapping[str, Any], capabilities: Sequence[str],
           *, status: str = "pending", failure_policy: str = "fail_group") -> dict[str, Any]:
    return {
        "id": stage_id, "kind": kind, "group_id": group_id, "input_frame_ids": list(inputs),
        "depends_on": list(dependencies), "effective_settings": deepcopy(dict(settings)),
        "required_capabilities": list(capabilities), "status": status, "failure_policy": failure_policy,
    }


def build_workflow_plan(
    groups: Sequence[WorkflowGroup], *, wbpp_parameters: Mapping[str, Any] | None = None,
    available_capabilities: Sequence[str] = (),
    ln_outcomes: Mapping[str, LNExecutionOutcome] | None = None,
) -> dict[str, Any]:
    """Compile ordered stages and missing capabilities; no I/O or execution.

    A dispatch-ready plan is still not an algorithm-equivalence certificate.
    Process-assigned LN scale and the quantized XNML scale are evidence supplied
    by the runner, never inferred from the script's requested scale.
    """
    params, unaudited_parameters = _parameters(wbpp_parameters)
    if isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence):
        raise WorkflowPlanError("invalid_groups", "groups must be a sequence.")
    if not isinstance(available_capabilities, Sequence) or isinstance(available_capabilities, (str, bytes)) or any(
        not isinstance(c, str) or not c for c in available_capabilities
    ):
        raise WorkflowPlanError("invalid_capabilities", "available_capabilities must be strings in a sequence.")
    outcomes = {} if ln_outcomes is None else ln_outcomes
    if not isinstance(outcomes, Mapping):
        raise WorkflowPlanError("invalid_outcome", "ln_outcomes must be a mapping.")
    validated_frames = [_validate_group(group) for group in groups]
    group_ids = [g.id for g in groups]
    if len(set(group_ids)) != len(group_ids):
        raise WorkflowPlanError("duplicate_group", "Group IDs must be unique.")
    if set(outcomes) - set(group_ids):
        raise WorkflowPlanError("unknown_outcome_group", "LN outcome refers to an unknown group.")
    if outcomes and not params["localNormalization"]:
        raise WorkflowPlanError("invalid_outcome", "LN outcomes cannot be applied while LN is disabled.")
    if any(g.id in outcomes and g.image_type != "light" for g in groups):
        raise WorkflowPlanError("invalid_outcome", "LN outcomes apply only to light groups.")
    unsupported = [{"code": "unaudited_parameter", "parameter": name} for name in unaudited_parameters]
    prepared_stages = []
    reference_stages = []
    full_ln_stages = []
    integration_stages = []
    group_plans = []
    for group, frames in zip(groups, validated_frames):
        group_plan = {"group_id": group.id, "image_type": group.image_type,
                      "input_stage": group.input_stage, "active_frame_ids": [f.id for f in frames],
                      "integration_mode": group.integration_mode, "ln_reference": None,
                      "frames": [{"id": f.id, "path": f.path, "width": f.width, "height": f.height,
                                  "measurements": dict(f.measurements), "active": f.active,
                                  "drizzle_path": f.drizzle_path} for f in group.frames]}
        group_plans.append(group_plan)
        expected_stage = "registered" if group.image_type == "light" else "prepared"
        if group.is_cfa or group.integration_mode != "regular" or group.input_stage != expected_stage:
            unsupported.append({"code": "unsupported_group_preparation", "group_id": group.id,
                                "required_input_stage": expected_stage, "requires_mono_regular": True})
            continue
        if group.drizzle_integration_enabled:
            unsupported.append({"code": "unsupported_drizzle_integration", "group_id": group.id})
        if not frames:
            unsupported.append({"code": "no_active_frames", "group_id": group.id})
            continue
        if group.image_type != "light":
            if len(frames) < 3:
                unsupported.append({"code": "insufficient_integration_frames", "group_id": group.id})
                continue
            try:
                settings = integration_settings(group.image_type, len(frames), wbpp_parameters)
            except WorkflowPlanError as exc:
                unsupported.append({"code": exc.code, "group_id": group.id, "detail": str(exc)})
                continue
            prepared_stages.append(_stage(f"{group.id}:master_integration", "master_integration", group.id,
                                         [f.id for f in frames], [], settings, _integration_capabilities(settings)))
            continue

        outcome = outcomes.get(group.id, LNExecutionOutcome())
        if not isinstance(outcome, LNExecutionOutcome) or any(
            value not in ("pending", "succeeded", "failed") for value in
            (outcome.candidate_normalization, outcome.reference_integration, outcome.full_normalization)
        ):
            raise WorkflowPlanError("invalid_outcome", "Invalid LN execution outcome.")
        for scale in (outcome.candidate_process_scale, outcome.candidate_model_scale,
                      outcome.full_process_scale, outcome.full_model_scale):
            if scale is not None and (not _finite(scale) or scale <= 0):
                raise WorkflowPlanError("invalid_outcome", "Observed scales must be finite positive values.")
        if outcome.reference_path is not None and (
            not isinstance(outcome.reference_path, str) or not outcome.reference_path
        ):
            raise WorkflowPlanError("invalid_outcome", "Observed reference_path must be nonempty or null.")
        if isinstance(outcome.failed_frame_ids, (str, bytes)) or not isinstance(outcome.failed_frame_ids, Sequence):
            raise WorkflowPlanError("invalid_outcome", "Failed frame IDs must be a sequence.")
        if any(not isinstance(v, str) for v in outcome.failed_frame_ids):
            raise WorkflowPlanError("invalid_outcome", "Failed frame IDs must be strings.")
        if set(outcome.failed_frame_ids) - {f.id for f in frames}:
            raise WorkflowPlanError("invalid_outcome", "Failed LN frame not in active group.")
        dependency = []
        if params["localNormalization"]:
            try:
                selection = select_ln_reference(group, wbpp_parameters)
            except WorkflowPlanError as exc:
                unsupported.append({"code": exc.code, "group_id": group.id, "detail": str(exc)})
                continue
            group_plan["ln_reference"] = selection
            by_id = {f.id: f for f in frames}
            reference_frame = by_id[selection["fallback_frame_id"]]
            reference_path = selection["fallback_path"]
            selection_id = f"{group.id}:ln_reference_selection"
            reference_stages.append(_stage(selection_id, "ln_reference_selection", group.id,
                                           selection["ranked_frame_ids"], [], selection, []))
            dependency = [selection_id]
            if selection["method"] == "integrate_best_frames":
                pre_id = f"{group.id}:candidate_ln"
                pre_settings = _ln_settings(params, reference_frame, candidate=True)
                pre_settings["referencePathOrViewId"] = reference_path
                pre_settings["scale"].update(process_assigned=outcome.candidate_process_scale,
                                              model_effective=outcome.candidate_model_scale)
                ln_caps = ["wbpp.local_normalization." + pre_settings["scaleEvaluationMethod"],
                           "wbpp.local_normalization.background_model",
                           "wbpp.local_normalization.model_application"]
                reference_stages.append(_stage(pre_id, "candidate_ln", group.id,
                                               selection["selected_frame_ids"], dependency, pre_settings, ln_caps,
                                               status=outcome.candidate_normalization,
                                               failure_policy="fallback_to_best_frame"))
                dependency = [pre_id]
                if outcome.candidate_normalization != "failed":
                    ref_id = f"{group.id}:reference_integration"
                    try:
                        ref_settings = integration_settings("light", selection["selected_count"], wbpp_parameters,
                                                            use_ln=True, reference_integration=True)
                    except WorkflowPlanError as exc:
                        unsupported.append({"code": exc.code, "group_id": group.id, "detail": str(exc)})
                        continue
                    reference_stages.append(_stage(ref_id, "reference_integration", group.id,
                                                   selection["selected_frame_ids"], dependency, ref_settings,
                                                   _integration_capabilities(ref_settings),
                                                   status=outcome.reference_integration,
                                                   failure_policy="fallback_to_best_frame"))
                    dependency = [ref_id]
                    if outcome.reference_integration != "failed":
                        reference_path = outcome.reference_path or f"artifact:{ref_id}:master"
            selection["resolved_reference"] = reference_path
            selection["resolution"] = "fallback" if (
                outcome.candidate_normalization == "failed" or outcome.reference_integration == "failed"
            ) else "planned_composite" if selection["method"] == "integrate_best_frames" else "single_best"
            full_settings = _ln_settings(params, reference_frame, candidate=False)
            full_settings["referencePathOrViewId"] = reference_path
            full_settings["scale"].update(process_assigned=outcome.full_process_scale,
                                           model_effective=outcome.full_model_scale)
            full_id = f"{group.id}:full_ln"
            full_ln_stages.append(_stage(full_id, "full_ln", group.id, [f.id for f in frames], dependency,
                                         full_settings, ["wbpp.local_normalization." + full_settings["scaleEvaluationMethod"],
                                                         "wbpp.local_normalization.background_model",
                                                         "wbpp.local_normalization.model_application",
                                                         "wbpp.local_normalization.invalid_data"],
                                         status=outcome.full_normalization))
            full_ln_stages[-1]["dependency_failure_policy"] = "continue_with_best_frame_after_reference_build_failure"
            dependency = [full_id]
            if outcome.full_normalization == "failed":
                unsupported.append({"code": "full_ln_failed", "group_id": group.id})
                continue
            frames = [f for f in frames if f.id not in outcome.failed_frame_ids]
        group_plan["integration_frame_ids"] = [f.id for f in frames]
        if params["integrate"]:
            if len(frames) < 3:
                unsupported.append({"code": "insufficient_integration_frames", "group_id": group.id})
                continue
            try:
                settings = integration_settings("light", len(frames), wbpp_parameters,
                                                use_ln=params["localNormalization"],
                                                generate_drizzle=all(f.drizzle_path is not None for f in frames))
            except WorkflowPlanError as exc:
                unsupported.append({"code": exc.code, "group_id": group.id, "detail": str(exc)})
                continue
            integration_stages.append(_stage(f"{group.id}:final_integration", "final_integration", group.id,
                                             [f.id for f in frames], dependency, settings,
                                             _integration_capabilities(settings)))
            integration_stages[-1]["replan_after"] = "full_ln_invalid_frame_removal" if params["localNormalization"] else None
            if settings["weightMode"] == "CSVWeightsFile":
                if any(not _finite(f.measurements.get("imageWeight")) for f in frames):
                    unsupported.append({"code": "missing_formula_weights", "group_id": group.id})
                else:
                    integration_stages[-1]["effective_settings"]["csv_weights_by_frame"] = {
                        f.id: f.measurements["imageWeight"] for f in frames
                    }

    # WBPP performs all reference selection before all full LN, then integration.
    stages = prepared_stages + reference_stages + full_ln_stages + integration_stages
    if integration_stages and params["autocrop"]:
        crop_groups: dict[str, list[str]] = {}
        for group in groups:
            if any(s["group_id"] == group.id for s in integration_stages):
                if group.registration_reference is None:
                    unsupported.append({"code": "missing_registration_reference", "group_id": group.id,
                                        "detail": "Autocrop intersects crop rectangles grouped by registration reference."})
                else:
                    crop_groups.setdefault(group.registration_reference, []).append(group.id)
        stages.append(_stage("global:autocrop", "autocrop", None, [], [s["id"] for s in integration_stages],
                             {"rejection_map": "low", "accepted_maximum": 0.25,
                              "group_by": "registration_reference", "group_ids_by_reference": crop_groups,
                              "combine_rectangles": "intersection_of_successful_rectangles",
                              "preserve_uncropped_master": True}, ["wbpp.autocrop.rejection_map_rectangle"]))
    if integration_stages and params["platesolve"]:
        stages.append(_stage("global:plate_solve", "plate_solve", None, [], [stages[-1]["id"]],
                             {"settings_resolution": "requires_upstream_astrometric_context"},
                             ["wbpp.astrometric_solution"]))
        unsupported.append({"code": "unresolved_plate_solve_settings"})
    required = sorted({c for stage in stages for c in stage["required_capabilities"]})
    available = set(available_capabilities)
    for capability in required:
        if capability not in available:
            unsupported.append({"code": "missing_capability", "capability": capability})
    if not groups:
        unsupported.append({"code": "no_groups"})
    return {
        "schema_version": "1", "kind": "workflow_plan", "status": "planned",
        "baseline": {"pixinsight": "1.9.5", "wbpp": "3.1.2"},
        "scope": "prepared_monochrome_regular_integration_no_drizzle_integration",
        "execution": False, "equivalence": "not_certified", "dispatch_ready": not unsupported,
        "capability_evidence": "caller_asserted; not an implementation certification",
        "artifact_evidence": "caller_attests supplied current image and drizzle paths exist; no filesystem access",
        "effective_parameters": params,
        "native_symbolic_defaults": {k: v for k, v in _SYMBOLIC_DEFAULTS.items() if k not in params},
        "groups": group_plans, "stages": stages,
        "execution_order": [stage["id"] for stage in stages],
        "required_capabilities": required, "unsupported": unsupported,
        "upstream_requirements": ["grouping_and_master_matching", "calibration_and_pedestal_metadata",
                                  "measurements_with_native_descriptor_semantics", "registration"],
        "settings_scope": "image-affecting numerical controls and WBPP stage overrides; UI/transport defaults excluded",
        "evidence": ["BPP-Global.js", "BPP-StackEngine.js:1337", "BPP-FrameGroup.js:1411",
                     "BPP-SubframeAnalyzer.js:671", "BPP-Processing.js:479", "BPP-Processing.js:763",
                     "BPP-Operations.js:2386", "BPP-Pipeline.js:623",
                     "20261008134030_ProcessContainer.xpsm (observed native defaults)"],
    }


def _request_object(value: Any, allowed: set[str], required: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise WorkflowPlanError("invalid_request", f"{label} must be an object with string keys.")
    unknown, missing = set(value) - allowed, required - set(value)
    if unknown or missing:
        raise WorkflowPlanError("invalid_request", f"{label}: unknown fields {sorted(unknown)}; missing fields {sorted(missing)}.")
    return dict(value)


def workflow_from_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Strict JSON adapter. Returned plans always have execution=false.

    Shape: {api_version:'1', groups:[{id,image_type,frames:[{id,path,width,
    height,measurements?,active?}],input_stage?,...}], wbpp_parameters?:{},
    available_capabilities?:[], ln_outcomes?:{group_id:{...}}}.
    Native measurements are caller-supplied evidence, never recomputed here.
    """
    root = _request_object(request,
                           {"api_version", "groups", "wbpp_parameters", "available_capabilities", "ln_outcomes"},
                           {"api_version", "groups"}, "request")
    if root["api_version"] != "1":
        raise WorkflowPlanError("unsupported_api_version", 'api_version must be "1".')
    if not isinstance(root["groups"], list):
        raise WorkflowPlanError("invalid_request", "groups must be a JSON array.")
    groups = []
    for raw_group in root["groups"]:
        group = _request_object(raw_group, {f.name for f in fields(WorkflowGroup)},
                                {"id", "image_type", "frames"}, "group")
        if not isinstance(group["frames"], list):
            raise WorkflowPlanError("invalid_request", "group.frames must be a JSON array.")
        parsed_frames = []
        for raw_frame in group["frames"]:
            frame = _request_object(raw_frame, {f.name for f in fields(WorkflowFrame)},
                                    {"id", "path", "width", "height"}, "frame")
            parsed_frames.append(WorkflowFrame(**frame))
        group["frames"] = parsed_frames
        groups.append(WorkflowGroup(**group))
    raw_outcomes = root.get("ln_outcomes", {})
    if not isinstance(raw_outcomes, Mapping) or any(not isinstance(k, str) for k in raw_outcomes):
        raise WorkflowPlanError("invalid_request", "ln_outcomes must be an object keyed by group id.")
    outcomes = {}
    for group_id, raw_outcome in raw_outcomes.items():
        outcome = _request_object(raw_outcome, {f.name for f in fields(LNExecutionOutcome)}, set(), "ln_outcome")
        if "failed_frame_ids" in outcome and (
            not isinstance(outcome["failed_frame_ids"], list)
            or any(not isinstance(v, str) for v in outcome["failed_frame_ids"])
        ):
            raise WorkflowPlanError("invalid_request", "failed_frame_ids must be a string array.")
        if outcome.get("reference_path") is not None and (
            not isinstance(outcome["reference_path"], str) or not outcome["reference_path"]
        ):
            raise WorkflowPlanError("invalid_request", "reference_path must be nonempty or null.")
        outcomes[group_id] = LNExecutionOutcome(**outcome)
    if "available_capabilities" in root and not isinstance(root["available_capabilities"], list):
        raise WorkflowPlanError("invalid_request", "available_capabilities must be a JSON array.")
    if "wbpp_parameters" in root and not isinstance(root["wbpp_parameters"], Mapping):
        raise WorkflowPlanError("invalid_request", "wbpp_parameters must be a JSON object.")
    return build_workflow_plan(groups, wbpp_parameters=root.get("wbpp_parameters"),
                               available_capabilities=root.get("available_capabilities", []),
                               ln_outcomes=outcomes)
