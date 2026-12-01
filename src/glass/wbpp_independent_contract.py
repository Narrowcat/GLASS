"""Independent raw WBPP request validation and metadata-only preparation.

The contract preserves WBPP names, but accepts only the explicitly bounded
monochrome profile. It neither imports PixInsight nor certifies GPU algorithms.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import math
from pathlib import Path
import re
from typing import Any, Mapping

from astropy.io import fits

from glass.metadata.fits_reader import read_fits_metadata
from glass.models import FrameRecord, to_jsonable
from glass.planner.grouping import WBPP_GROUPING_PROFILE, group_frames
from glass.wbpp_group_parameters import (
    group_override_schema, group_parameter_catalog, resolve_group_overrides,
    validate_group_overrides,
)
from glass.wbpp_parameters import WBPPParameterError, parameter_schema, validate_parameters


PROFILE = "wbpp-3.1.2-independent-cuda-raw-v1"
_IMAGE_TYPES = {"bias": 1, "dark": 2, "flat": 3, "light": 4}
_FITS_SUFFIXES = {".fits", ".fit", ".fts"}
_REJECTION_NAMES = {0: "none", 2: "percentile", 3: "sigma", 4: "winsorized", 6: "linear_fit", 8: "gesd", 9: "rcr", 999: "auto"}
_COMBINATION_NAMES = {0: "average", 1: "median", 2: "minimum", 3: "maximum"}

# Default-on native features must be deliberately disabled by the caller.
# A global FITS preference cannot be reproduced without importing PI settings.
_REQUIRED = {
    "autocrop": False, "platesolve": False, "fitsCoordinateConvention": 1,
    "pixelInterpolation": 4,
}
_FIXED = {
    **{name: value for name, value in _REQUIRED.items() if name != "pixelInterpolation"},
    "groupingKeywordsEnabled": False, "keywords": "",
    "autoIntegrationMode": False, "detectMasterIncludingFullPath": False,
    "platesolveFallbackManual": False, "recombineRGB": False,
    "usePipelineScript": False, "usePipelineBuilderScript": False,
    "preserveWhiteBalance": False,
    "imageSolverForceDefaults": False,
}
_DEFAULTS = {
    **_FIXED,
    "pixelInterpolation": 4,
    "imageRegistration": True, "integrate": True, "localNormalization": True,
    "subframeWeightingEnabled": True,
    "subframesWeightsMethod": 0, "localNormalizationGenerateImages": False,
    "localNormalizationMethod": 0,
    "overscanEnabled": False, "linearPatternSubtraction": False,
    "linearPatternSubtractionMode": 1, "linearPatternSubtractionRejectionLimit": 5,
    "darkOptimizationLow": 3.0, "rigidTransformations": False, "useTriangleSimilarity": False,
    "distortionCorrection": False,
    "flatsLargeScaleRejection": False, "flatsLargeScaleRejectionLayers": 2, "flatsLargeScaleRejectionGrowth": 2,
    "lightsLargeScaleRejectionHigh": False, "lightsLargeScaleRejectionLow": False,
    "lightsLargeScaleRejectionLayersHigh": 2, "lightsLargeScaleRejectionGrowthHigh": 2,
    "lightsLargeScaleRejectionLayersLow": 2, "lightsLargeScaleRejectionGrowthLow": 2,
    "generateRejectionMaps": True,
    "overscanImageX0": 0, "overscanImageY0": 0, "overscanImageX1": 0, "overscanImageY1": 0,
    "frameSelectionEnabled": False, "frameSelectionInteractive": False,
    "localNormalizationInteractiveMode": False,
    "reuseLastReferenceFrames": False, "reuseLastLNReferenceFrames": False,
    "bestFrameReferenceMethod": 1, "referenceImage": "", "bestFrameReferenceKeyword": "",
    "subframeWeightingPreset": 1, "FWHMWeight": 5, "eccentricityWeight": 10,
    "SNRWeight": 20, "starsWeight": 0, "PSFSignalWeight": 0, "PSFSNRWeight": 0,
    "pedestal": 65,
    "imageSolverRa": None, "imageSolverDec": None, "imageSolverObservationTime": None,
    "imageSolverFocalLength": None, "imageSolverPixelSize": None,
    "darkExposureTolerance": 10.0, "lightExposureTolerance": 2.0,
    "lightExposureTolerancePost": 2.0,
    "minWeight": 0.05,
    "clampingThreshold": 0.3, "maxStars": 0, "maxSplinePoints": 4000, "structureLayers": 5,
    "hotPixelFilterRadius": 1, "noiseReductionFilterRadius": 0,
    "minStructureSize": 0, "sensitivity": 0.5, "peakResponse": 0.5,
    "brightThreshold": 3.0, "maxStarDistortion": 0.6, "allowClusteredSources": False,
    "localNormalizationMaxIntegratedFrames": 20,
    "localNormalizationBestReferenceSelectionMethod": 0,
    "localNormalizationGridSize": 4,
    "localNormalizationReferenceFrameGenerationMethod": 1,
    "localNormalizationPsfType": 6, "localNormalizationPsfGrowth": 1.0,
    "localNormalizationPsfMaxStars": 24576, "localNormalizationPsfMinSNR": 40.0,
    "localNormalizationPsfAllowClusteredSources": True,
    "localNormalizationLowClippingLevel": 4.5e-5,
    "localNormalizationHighClippingLevel": 0.85,
}
for _image_type in range(1, 5):
    for _name, _value in {
        "combination": 0, "rejection": 999, "sigmaLow": 4.0, "sigmaHigh": 3.0,
        "percentileLow": 0.2, "percentileHigh": 0.1,
        "ESD_Outliers": 0.3, "ESD_Significance": 0.05,
    }.items():
        _DEFAULTS[f"{_name}_{_image_type}"] = _value
    for _name, _value in {"linearFitLow": 5.0, "linearFitHigh": 3.5, "RCR_Limit": 0.1}.items():
        _DEFAULTS[f"{_name}_{_image_type}"] = _value
for _metric in ("FWHM", "eccentricity", "PSFSignalWeight", "median", "numberOfStars", "custom"):
    _DEFAULTS[f"frameSelection.{_metric}.enabled"] = False
    _DEFAULTS[f"frameSelection.{_metric}.value"] = 0
    _DEFAULTS[f"frameSelection.{_metric}.compareMode"] = 0 if _metric in ("FWHM", "eccentricity") else 1
_DEFAULTS["frameSelection.custom.formula"] = ""
for _region in range(1, 5):
    _DEFAULTS[f"overscanRegionEnabled_{_region}"] = False
    for _rectangle in ("Source", "Target"):
        for _coordinate in ("X0", "Y0", "X1", "Y1"):
            _DEFAULTS[f"overscan{_rectangle}{_coordinate}_{_region}"] = 0

_BOUNDS = {
    "darkExposureTolerance": (0, 1e12), "lightExposureTolerance": (0, 1e12),
    "lightExposureTolerancePost": (0, 1e12), "minWeight": (0, 1),
    "clampingThreshold": (0, 1), "maxStars": (0, 262144),
    "maxSplinePoints": (1000, 25000),
    "structureLayers": (1, 8), "hotPixelFilterRadius": (0, 2),
    "noiseReductionFilterRadius": (0, 10), "minStructureSize": (0, 1000),
    "sensitivity": (0, 1), "peakResponse": (0, 1), "brightThreshold": (1, 100),
    "maxStarDistortion": (0, 1), "localNormalizationMaxIntegratedFrames": (3, 1024),
    "localNormalizationGridSize": (3, 32), "localNormalizationPsfGrowth": (0.5, 4),
    "localNormalizationPsfMaxStars": (256, 24576),
    "localNormalizationPsfMinSNR": (0, 1000),
    "localNormalizationLowClippingLevel": (0, 0.45),
    "localNormalizationHighClippingLevel": (0.5, 1),
    "darkOptimizationLow": (0, 10), "linearPatternSubtractionRejectionLimit": (0, 15),
    "subframeWeightingPreset": (0, 6),
    "flatsLargeScaleRejectionLayers": (1, 6), "flatsLargeScaleRejectionGrowth": (1, 20),
    "lightsLargeScaleRejectionLayersHigh": (1, 6), "lightsLargeScaleRejectionGrowthHigh": (1, 20),
    "lightsLargeScaleRejectionLayersLow": (1, 6), "lightsLargeScaleRejectionGrowthLow": (1, 20),
}
for _coefficient in ("FWHMWeight", "eccentricityWeight", "SNRWeight", "starsWeight", "PSFSignalWeight", "PSFSNRWeight", "pedestal"):
    _BOUNDS[_coefficient] = (0, 2**53 - 1)
for _name in _DEFAULTS:
    if _name.startswith("overscan") and _name not in {"overscanEnabled", *(f"overscanRegionEnabled_{index}" for index in range(1, 5))}:
        _BOUNDS[_name] = (0, 2**31 - 1)


class IndependentContractError(ValueError):
    """Invalid or unsupported request, with a stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def _fail(message: str, code: str = "invalid_request") -> None:
    raise IndependentContractError(code, message)


def _absolute_path(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        _fail(f"{name} must be a nonempty path string")
    path = Path(value).expanduser()
    if not path.is_absolute():
        _fail(f"{name} must be absolute")
    return str(path.resolve(strict=False))


def _range(name: str, value: Any, low: float, high: float, *, strict: bool = False) -> None:
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        _fail(f"{name} must be finite", "invalid_parameter")
    valid = low < value < high if strict else low <= value <= high
    if not valid:
        _fail(f"{name} is outside the supported range {low}..{high}", "invalid_parameter")


def _source_ids(value: Any, name: str) -> list[str]:
    if (not isinstance(value, list) or not value
            or any(not isinstance(item, str) or not item or "\x00" in item for item in value)
            or len(set(value)) != len(value)):
        _fail(f"{name} must contain unique nonempty source IDs", "invalid_decision")
    return list(value)


def _reference(value: Any, name: str, *, multiple: bool, cached: bool = False) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(f"{name} must be an object", "invalid_decision")
    id_key, path_key = ("source_ids", "paths") if multiple else ("source_id", "path")
    allowed = {id_key, path_key, "valid" if cached else "by_group"}
    if set(value) - allowed or (id_key in value and path_key in value):
        _fail(f"{name} accepts one of {id_key}/{path_key} and {'valid' if cached else 'by_group'}", "invalid_decision")
    result = {}
    if "valid" in value:
        if type(value["valid"]) is not bool:
            _fail(f"{name}.valid must be boolean", "invalid_decision")
        result["valid"] = value["valid"]
    if id_key in value:
        ids = _source_ids(value[id_key] if multiple else [value[id_key]], f"{name}.{id_key}")
        result[id_key] = ids if multiple else ids[0]
    if path_key in value:
        paths = value[path_key] if multiple else [value[path_key]]
        if not isinstance(paths, list) or not paths:
            _fail(f"{name}.{path_key} requires reference paths", "invalid_decision")
        normalized = [_absolute_path(path, f"{name}.{path_key}") for path in paths]
        if len(set(normalized)) != len(normalized):
            _fail(f"{name} contains duplicate reference paths", "invalid_decision")
        if any(Path(path).suffix.lower() not in _FITS_SUFFIXES | {".npy", ".xisf"} for path in normalized):
            _fail(f"{name} supports NPY, FITS and XISF reference images", "unsupported_reference")
        result[path_key] = normalized if multiple else normalized[0]
    if "by_group" in value:
        entries = value["by_group"]
        if not isinstance(entries, dict) or any(not isinstance(key, str) or not key for key in entries):
            _fail(f"{name}.by_group must map group IDs to reference decisions", "invalid_decision")
        result["by_group"] = {
            key: _reference(binding, f"{name}.by_group.{key}", multiple=multiple, cached=True)
            for key, binding in entries.items()
        }
    if cached:
        result.setdefault("valid", True)
    if id_key not in result and path_key not in result and not result.get("by_group") and result.get("valid", True):
        _fail(f"{name} needs a reference or explicit valid=false", "invalid_decision")
    return result


def _decisions(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) - {
        "frame_selection", "registration_reference", "ln_reference", "integration_weights",
    }:
        _fail("Unknown or malformed decisions object", "invalid_decision")
    result = {}
    if "frame_selection" in value:
        decision = value["frame_selection"]
        if not isinstance(decision, dict) or set(decision) != {"accepted_source_ids"}:
            _fail("frame_selection requires accepted_source_ids", "invalid_decision")
        ids = decision["accepted_source_ids"]
        # An explicit empty accepted list is a legitimate user decision; the
        # runner reports no active frames instead of re-enabling rejected ones.
        result["frame_selection"] = {"accepted_source_ids": [] if ids == [] else _source_ids(ids, "accepted_source_ids")}
    for name, multiple in (("registration_reference", False), ("ln_reference", True)):
        if name in value:
            result[name] = _reference(value[name], name, multiple=multiple)
    if "integration_weights" in value:
        decision = value["integration_weights"]
        if not isinstance(decision, dict) or set(decision) != {"weights_by_source_id"}:
            _fail("integration_weights requires weights_by_source_id", "invalid_decision")
        weights = decision["weights_by_source_id"]
        if not isinstance(weights, dict) or not weights:
            _fail("weights_by_source_id must be a nonempty object", "invalid_decision")
        normalized = {}
        for source_id, weight in weights.items():
            if not isinstance(source_id, str) or not source_id:
                _fail("weights_by_source_id keys must be source IDs", "invalid_decision")
            _range("integration weight", weight, 0, 1e308)
            normalized[source_id] = float(weight)
        result["integration_weights"] = {"weights_by_source_id": normalized}
    return result


def _decisions_schema() -> dict[str, Any]:
    ids = {"type": "array", "items": {"type": "string", "minLength": 1}, "uniqueItems": True, "minItems": 1}
    paths = deepcopy(ids)

    def reference(multiple, cached=False):
        id_key, path_key = ("source_ids", "paths") if multiple else ("source_id", "path")
        string = {"type": "string", "minLength": 1}
        properties = {id_key: deepcopy(ids if multiple else string), path_key: deepcopy(paths if multiple else string)}
        if cached:
            properties["valid"] = {"type": "boolean", "default": True}
        else:
            properties["by_group"] = {"type": "object", "additionalProperties": reference(multiple, True)}
        return {"type": "object", "additionalProperties": False, "properties": properties,
                "not": {"required": [id_key, path_key]}}

    return {"type": "object", "additionalProperties": False, "default": {}, "properties": {
        "frame_selection": {"type": "object", "additionalProperties": False, "required": ["accepted_source_ids"],
                            "properties": {"accepted_source_ids": {**deepcopy(ids), "minItems": 0}}},
        "registration_reference": reference(False), "ln_reference": reference(True),
        "integration_weights": {"type": "object", "additionalProperties": False, "required": ["weights_by_source_id"],
                                "properties": {"weights_by_source_id": {"type": "object", "minProperties": 1,
                                    "additionalProperties": {"type": "number", "minimum": 0, "maximum": 1e308}}}},
    }}


def _templates(value: Any) -> dict[str, Any]:
    from glass.engine.wbpp_cosmetic_template import validate_config
    if not isinstance(value, dict):
        _fail("process_templates must map identifiers to process configurations", "invalid_template")
    result = {}
    for identifier, template in value.items():
        if not isinstance(identifier, str) or not identifier or "\x00" in identifier:
            _fail("process_templates identifiers must be nonempty strings", "invalid_template")
        if not isinstance(template, dict) or set(template) != {"process", "parameters"} or template["process"] != "CosmeticCorrection":
            _fail("Only explicit CosmeticCorrection process templates are supported", "unsupported_template")
        try:
            config = validate_config(template["parameters"])
        except ValueError as error:
            _fail(str(error), "invalid_template")
        if config["masterDarkPath"]:
            config["masterDarkPath"] = _absolute_path(config["masterDarkPath"], "template.masterDarkPath")
            if Path(config["masterDarkPath"]).suffix.lower() not in _FITS_SUFFIXES | {".npy"}:
                _fail("Template masterDarkPath supports NPY or FITS", "unsupported_template")
        if config["useMasterDark"] and (config["hotDarkCheck"] or config["coldDarkCheck"]) and not config["masterDarkPath"]:
            _fail("An active template master-dark correction requires masterDarkPath", "invalid_template")
        result[identifier] = {"process": "CosmeticCorrection", "parameters": config}
    return result


def _overscan_parameters(parameters: dict[str, Any], shape=None) -> dict[str, Any]:
    from glass.engine.wbpp_calibration_extensions import validate_overscan_config
    config = {name: parameters[name] for name in ("overscanEnabled", "overscanImageX0", "overscanImageY0", "overscanImageX1", "overscanImageY1")}
    config["overscanRegions"] = [
        [parameters[f"overscanRegionEnabled_{index}"], *(parameters[f"overscan{kind}{coordinate}_{index}"]
          for kind in ("Source", "Target") for coordinate in ("X0", "Y0", "X1", "Y1"))]
        for index in range(1, 5)
    ]
    try:
        return validate_overscan_config(config, input_shape=shape)
    except ValueError as error:
        _fail(str(error), "invalid_parameter")


def _parameters(value: Any, *, multi_group: bool = False) -> dict[str, Any]:
    try:
        provided = validate_parameters(value, target="wbpp")
    except WBPPParameterError as error:
        _fail(str(error), error.code)
    missing = [name for name in _REQUIRED if name not in provided]
    if missing:
        _fail(
            f"Explicit settings required: {missing}; set the crop and plate-solving flags, "
            "resolve the FITS orientation, and specify pixelInterpolation (native enum 0..10)",
            "explicit_parameter_required",
        )
    unsupported = sorted(set(provided) - set(_DEFAULTS))
    if unsupported:
        _fail(f"Unsupported independent WBPP parameters: {unsupported}", "unsupported_parameter")
    for name, expected in _FIXED.items():
        if multi_group and name in ("autocrop", "groupingKeywordsEnabled", "keywords",
                                    "autoIntegrationMode", "detectMasterIncludingFullPath",
                                    "recombineRGB", "preserveWhiteBalance", "platesolve", "platesolveFallbackManual",
                                    "imageSolverForceDefaults"):
            continue
        if multi_group and name == "fitsCoordinateConvention":
            if provided.get(name) not in (1, 2):
                _fail("The PixInsight host must resolve its global FITS orientation before launching GLASS",
                      "input_orientation_required")
            continue
        if name in provided and provided[name] != expected:
            _fail(f"Independent profile requires {name}={expected!r}", "unsupported_parameter")
    parameters = {**{name: deepcopy(default) for name, default in _DEFAULTS.items() if default is not None},
                  **provided}
    # This is a native WBPP diagnostic condition, even with weighting disabled.
    if parameters["integrate"] and parameters["subframesWeightsMethod"] == 2 and not parameters["localNormalization"]:
        _fail("PSF Scale SNR integration requires Local Normalization", "invalid_parameter")
    for index in range(1, 5):
        if parameters[f"combination_{index}"] not in _COMBINATION_NAMES:
            _fail(f"Unknown combination_{index}", "unsupported_parameter")
        allowed = tuple(_REJECTION_NAMES)
        if parameters[f"rejection_{index}"] not in allowed:
            _fail(f"rejection_{index} must be one of {allowed}", "unsupported_parameter")
        for prefix in ("ESD_Outliers", "ESD_Significance"):
            name = f"{prefix}_{index}"
            value = parameters[name]
            _range(name, value, 0, 1)
        for prefix in ("sigmaLow", "sigmaHigh"):
            _range(f"{prefix}_{index}", parameters[f"{prefix}_{index}"], 0, 10)
        for prefix in ("percentileLow", "percentileHigh"):
            _range(f"{prefix}_{index}", parameters[f"{prefix}_{index}"], 0, 1)
        for prefix in ("linearFitLow", "linearFitHigh"):
            _range(f"{prefix}_{index}", parameters[f"{prefix}_{index}"], 0, 10)
        _range(f"RCR_Limit_{index}", parameters[f"RCR_Limit_{index}"], 0, 1)
    for name, (low, high) in _BOUNDS.items():
        _range(name, parameters[name], low, high)
    _overscan_parameters(parameters)
    if parameters["localNormalizationLowClippingLevel"] >= parameters["localNormalizationHighClippingLevel"]:
        _fail("LN low clipping level must be below high clipping level", "invalid_parameter")
    from glass.engine.wbpp_frame_selection import PARAMETER_NAMES, validate_parameters as validate_selection
    try:
        validate_selection({name: val for name, val in parameters.items() if name in PARAMETER_NAMES})
    except ValueError as error:
        _fail(str(error), "invalid_parameter")
    from glass.engine.wbpp_final_integration import validate_integration_parameters
    from glass.wbpp_independent_integration import integration_settings
    try:
        validate_integration_parameters(integration_settings(parameters))
    except ValueError as error:
        _fail(str(error), "invalid_parameter")
    return parameters


def _decision_controls(parameters: dict[str, Any], decisions: dict[str, Any], *,
                       fast_requested: bool = False, stop_after: str | None = None, allow_wait: bool = False) -> dict[str, Any]:
    result = deepcopy(decisions)
    p = parameters
    selection = p["frameSelectionEnabled"] and p["frameSelectionInteractive"]
    if selection != ("frame_selection" in result) and not (selection and allow_wait):
        _fail("Enabled interactive frame selection requires decisions.frame_selection; other modes cannot consume it", "invalid_decision")
    if p["referenceImage"]:
        explicit = {"path": _absolute_path(p["referenceImage"], "referenceImage")}
        if "registration_reference" in result and result["registration_reference"] != explicit:
            _fail("referenceImage conflicts with decisions.registration_reference", "invalid_reference")
        result.setdefault("registration_reference", _reference(explicit, "registration_reference", multiple=False))
    registration = result.get("registration_reference")
    manual = p["bestFrameReferenceMethod"] == 0
    reference_required = (p["imageRegistration"] and not fast_requested) or (fast_requested and p["integrate"])
    if stop_after != "frame_selection" and reference_required and manual and not registration:
        _fail("Manual registration requires referenceImage or decisions.registration_reference", "invalid_reference")
    if registration and not (manual or p["reuseLastReferenceFrames"]):
        _fail("An explicit registration reference requires Manual mode or reuseLastReferenceFrames", "invalid_reference")
    if p["bestFrameReferenceMethod"] == 2 and not p["bestFrameReferenceKeyword"]:
        _fail("AutoByKeyword requires bestFrameReferenceKeyword", "invalid_reference")
    normalization = result.get("ln_reference")
    explicit_ln = p["localNormalizationInteractiveMode"] or p["reuseLastLNReferenceFrames"]
    if (stop_after not in ("frame_selection", "registration") and p["localNormalization"] and not fast_requested
            and p["localNormalizationInteractiveMode"] and not normalization and not allow_wait):
        _fail("Interactive LN references require decisions.ln_reference", "invalid_reference")
    if normalization and not explicit_ln:
        _fail("Explicit LN references require interactive mode or reuseLastLNReferenceFrames", "invalid_reference")
    if "integration_weights" in result and not (p["subframeWeightingEnabled"] and p["subframesWeightsMethod"] == 4):
        _fail("Explicit CSV-equivalent weights require enabled formula/CSV weighting mode 4", "invalid_decision")
    return result


def request_schema() -> dict[str, Any]:
    """Return the experimental request schema using the shared native names.

    Dataset-dependent limits and cross-field conditions are enforced by
    ``prepare_inputs`` and documented in ``x-runtime-constraints``.
    """
    from glass.engine.wbpp_cosmetic_template import config_schema
    from glass.wbpp_staged import CONTINUATIONS, MULTI_GROUP, processing_schema
    catalog = parameter_schema(target="wbpp")["properties"]
    properties = {}
    for name, default in _DEFAULTS.items():
        prop = {key: deepcopy(value) for key, value in catalog[name].items() if key != "x-wbpp"}
        prop["default"] = deepcopy(default)
        if name in _FIXED and name not in ("autocrop", "groupingKeywordsEnabled", "keywords",
                                            "autoIntegrationMode", "detectMasterIncludingFullPath",
                                            "recombineRGB", "preserveWhiteBalance",
                                            "platesolve", "platesolveFallbackManual", "fitsCoordinateConvention",
                                            "imageSolverForceDefaults"):
            prop["const"] = _FIXED[name]
        if name in _BOUNDS:
            prop["minimum"], prop["maximum"] = _BOUNDS[name]
        properties[name] = prop
    properties["localNormalization"]["description"] = (
        "Enable independent GPU LocalNormalization model estimation and application; "
        "component capability and numerical validation checks remain mandatory."
    )
    properties["pixelInterpolation"]["enum"] = list(range(11))
    properties["pixelInterpolation"]["description"] = "Verified native StarAlignment interpolation enum; Lanczos3=4 and Auto=10."
    properties["maxSplinePoints"]["description"] = (
        "Stored native GUI parameter. WBPP sets the process maximum to 4000 when distortion is enabled; "
        "the requested GUI value does not change that assignment."
    )
    for index in range(1, 5):
        properties[f"combination_{index}"]["enum"] = list(_COMBINATION_NAMES)
        properties[f"rejection_{index}"]["enum"] = list(_REJECTION_NAMES)
        for prefix in ("ESD_Outliers", "ESD_Significance"):
            properties[f"{prefix}_{index}"].update(minimum=0, maximum=1)
        for prefix in ("sigmaLow", "sigmaHigh"):
            properties[f"{prefix}_{index}"].update(minimum=0, maximum=10)
        for prefix in ("percentileLow", "percentileHigh"):
            prop = properties[f"{prefix}_{index}"]
            prop.update(minimum=0, maximum=1)
        for prefix in ("linearFitLow", "linearFitHigh"):
            properties[f"{prefix}_{index}"].update(minimum=0, maximum=10)
        properties[f"RCR_Limit_{index}"].update(minimum=0, maximum=1)
    overrides = group_override_schema(target="independent")
    group_properties = overrides["items"]["properties"]["parameters"]["properties"]
    group_properties["lightOutputPedestalLimit"]["exclusiveMinimum"] = 0
    # Transport POST choices without advertising unfinished execution branches.
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Independent CUDA raw WBPP request (experimental)",
        "type": "object", "additionalProperties": False,
        "required": ["api_version", "output_dir", "wbpp_parameters"],
        "allOf": [
            {"if": {"not": {"properties": {"processing": {"anyOf": [
                {"properties": {"mode": {"enum": list(CONTINUATIONS)}}, "required": ["mode"]},
                {"properties": {"mode": {"const": MULTI_GROUP}, "frames": {"minItems": 1}}, "required": ["mode", "frames"]},
            ]}}, "required": ["processing"]}},
             "then": {"required": ["input_root"]}},
            {"if": {"not": {"properties": {"processing": {"properties": {"mode": {"const": MULTI_GROUP}}, "required": ["mode"]}}, "required": ["processing"]}},
             "then": {"properties": {"wbpp_parameters": {"properties": {
                 "autocrop": {"const": False}, "groupingKeywordsEnabled": {"const": False}, "keywords": {"const": ""},
                 "autoIntegrationMode": {"const": False}, "detectMasterIncludingFullPath": {"const": False},
                 "recombineRGB": {"const": False}, "preserveWhiteBalance": {"const": False},
                 "platesolve": {"const": False}, "imageSolverForceDefaults": {"const": False},
                 "platesolveFallbackManual": {"const": False}, "fitsCoordinateConvention": {"const": 1}}}}}},
            {"if": {"properties": {"processing": {"properties": {"mode": {"const": MULTI_GROUP}}, "required": ["mode"]}}, "required": ["processing"]},
             "then": {"properties": {"wbpp_parameters": {"properties": {"fitsCoordinateConvention": {"enum": [1, 2]}}}}}},
        ],
        "properties": {
            "api_version": {"type": "string", "const": "1"},
            "input_root": {"type": "string", "minLength": 1, "description": "Absolute raw FITS input directory."},
            "output_dir": {"type": "string", "minLength": 1, "description": "Absolute absent or empty output directory, disjoint from input."},
            "wbpp_parameters": {"type": "object", "additionalProperties": False,
                                "required": list(_REQUIRED), "properties": properties},
            "group_overrides": overrides,
            "decisions": _decisions_schema(),
            "process_templates": {"type": "object", "default": {}, "additionalProperties": {
                "type": "object", "additionalProperties": False, "required": ["process", "parameters"],
                "properties": {"process": {"const": "CosmeticCorrection"},
                               "parameters": config_schema()},
            }},
            "processing": processing_schema(),
            "options": {"type": "object", "additionalProperties": False, "properties": {
                "scheduler": {"type": "string", "enum": ["legacy", "global"], "default": "legacy",
                    "description": "Explicit global scheduler acceptance profile; legacy remains the default until complete fresh-input validation."},
                "validation_internal_masks": {"type": "boolean", "default": False,
                    "description": "Acceptance-only hashes of computed masks; adds bounded readback. Default production does no extra mask download/hash."},
                "tile_rows": {"type": "integer", "minimum": 1, "maximum": 4096, "default": 32},
                "timeout_seconds": {"type": "number", "exclusiveMinimum": 0},
                "device_cache_bytes": {"type": ["integer", "null"], "minimum": 0, "maximum": 2**63-1,
                    "default": None, "description": "Current master-group or ImageIntegration input VRAM cache cap; null auto, 0 disables. Working memory and device safety headroom are reserved separately."},
                "host_cache_bytes": {"type": ["integer", "null"], "minimum": 0, "maximum": 2**63-1,
                    "default": None, "description": "ImageIntegration RAM fallback cache cap; null auto, 0 disables. Physical memory headroom is always protected."},
                "gpu_memory_budget_bytes": {"type": ["integer", "null"], "minimum": 0, "maximum": 2**63-1,
                    "default": None, "description": "Global scheduler GPU budget for frames, outputs and workspaces; null uses current free capacity after safety headroom."},
                "ram_memory_budget_bytes": {"type": ["integer", "null"], "minimum": 0, "maximum": 2**63-1,
                    "default": None, "description": "Global scheduler RAM cache budget; null adapts to current available RAM. Decoder and transfer scratch are separate bounded reservations."},
                "write_queue_bytes": {"type": ["integer", "null"], "minimum": 1, "maximum": 2**63-1,
                    "default": None, "description": "Shared image/model persistence queue budget; null adapts to memory capacity. Required writes drain before overall success."},
                "checkpoint_policy": {"type": "string", "enum": ["all", "final"], "default": "all",
                    "description": "Global scheduler persistence: all intermediates, or required final products plus explicitly selected checkpoints. Science is unchanged."},
                "checkpoint_stages": {"type": "array", "items": {"type": "string"}, "uniqueItems": True,
                    "description": "Explicit intermediate checkpoints to keep in final mode."},
                "prefetch_workers": {"type": "integer", "minimum": 1, "maximum": 16, "default": 4},
                "writer_workers": {"type": "integer", "minimum": 1, "maximum": 16, "default": 2},
                "mover": {"type": "boolean", "default": False,
                    "description": "Move all pixels on a background thread so compute never reads, writes or evicts."},
                "hash_inputs": {"type": "boolean", "default": False,
                    "description": "Optional data-array SHA computation, disabled by default. Off avoids full-file scans and payload hashing while retaining ordinary file metadata checks."},
                "per_frame": {"type": "boolean", "default": False,
                    "description": "Measure and detect one frame at a time instead of in cohorts."},
                "adaptive_batches": {"type": "boolean", "default": False,
                    "description": "R21: phase-local, capacity-bounded compute batches with R20 mover and release semantics. Science is unchanged."},
                "adaptive_transfers": {"type": "boolean", "default": False,
                    "description": "R21: background bounded decode/upload when the admitted device working set fits; staged RAM transport otherwise. Requires no pixel conversion changes."},
                "rolling_measurements": {"type": "boolean", "default": False,
                    "description": "R21 research: bounded IC/SS compute windows under adaptive_batches, preserving whole-group scalar finalization and frame selection."},
                "interactive_decisions": {"type": "boolean", "default": False,
                    "description": "A local controller will answer job-owned selection requests during a multi_group run."},
                "pixinsight_plate_solver": {"type": "boolean", "default": False,
                    "description": "The PixInsight host will solve the completed FITS products."},
                "far_future_writeback": {"type": "string", "enum": ["auto", "on", "off"], "default": "auto",
                    "description": "Persist far-future Drizzle source views asynchronously after registration so RAM and VRAM remain available for LN and II."},
            }},
        },
        "x-profile": PROFILE, "x-status": "experimental",
        "x-wbpp-equivalence": "not_certified",
        "x-runtime-constraints": [
            "Paths must be absolute and disjoint; output absent or empty.",
            "Raw uint16 primary-HDU FITS; monochrome by default or Bayer with processing.cfa. At most one Light PRE group, or a master-only job.",
            "FastIntegration execution requires the legacy raw scheduler. CFA and typed continuation modes use the global FrameStore.",
            "No-IC final weighting requires a separately supported registered-frame measurement path.",
            "Master groups contain 3..4096 frames; LinearFit requires at least five.",
            "Ordinary Light integration requires 3..4096 frames, LinearFit at least five; FastIntegration requires 1..4096 and Drizzle at least three.",
            "Light PRE grouping must also remain a single group with the requested POST tolerance.",
            "LN min(height,width)/localNormalizationGridSize must be in [32,8192].",
            "LN min(height,width) must be at least max(256,2*effective_scale).",
            "Images must contain no more than 2^31-1 pixels for independent LN indexing.",
            "ESD probabilities use native Float32 assignments in [0,1], including endpoint critical values.",
            "PSF Scale SNR weighting with integration requires LN, as in native WBPP diagnostics.",
            "LN low clipping level must be below high clipping level.",
            "Group selectors must resolve uniquely with compatible geometry and no overlapping writes.",
            "Independent components may reject additional unverified numerical branches.",
            "Drizzle requires integrate and either ordinary registration or FastIntegration; ordinary Drizzle without registration is rejected because registration data would be absent.",
            "Active Drizzle dropShrink must be positive after native Float32 assignment; gridSize is stored but the native process uses 16.",
            "Distortion correction uses native effective maxStars=0 and maxSplinePoints=4000, preserving separately requested GUI values.",
            "A FastIntegration group skips ordinary SA/LN even when integrate=false; enabled global LN can still require measurements.",
            "The shared automation profile disables automatic FI group switching; choose FI explicitly with its POST group controls.",
            "FI uses deterministic input-order alignment predecessors; native parallel readers may select a different predecessor order.",
            "Multiscale LN has finite bit-exact validation but its recorded diffuse case took 1090.887 seconds; no speedup is promised.",
            "maxStars=0 selects native automatic limits; positive values cap each flux-ranked catalog and can cause scientific matching failure.",
        ],
    }


def validate_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a request without opening input images, GPU work, or PI imports.

    Unsupported native features are errors, never approximate fallbacks. Paths
    are made canonical; their existence and FITS contents are checked later.
    """
    if not isinstance(request, Mapping) or any(not isinstance(k, str) for k in request):
        _fail("request must be an object with string keys")
    unknown = set(request) - {
        "api_version", "input_root", "output_dir", "wbpp_parameters", "group_overrides", "options", "decisions", "process_templates", "processing",
    }
    if unknown:
        _fail(f"Unknown request fields: {sorted(unknown)}")
    if request.get("api_version") != "1":
        _fail("api_version must be the string '1'")
    from glass.wbpp_staged import CONTINUATIONS, MULTI_GROUP, normalize_processing
    processing = normalize_processing(request["processing"]) if "processing" in request else None
    post = processing is not None and processing["mode"] in CONTINUATIONS
    explicit_multi = bool(processing and processing["mode"] == MULTI_GROUP and processing.get("frames"))
    input_value = request.get("input_root")
    if input_value is None and post:
        input_value = str(Path(processing["producer_manifests"][0]["path"]).parent)
    if input_value is None and explicit_multi:
        input_value = str(Path(processing["frames"][0]["path"]).parent)
    input_root = _absolute_path(input_value, "input_root")
    output_dir = _absolute_path(request.get("output_dir"), "output_dir")
    if not (post or explicit_multi) and (Path(output_dir).is_relative_to(Path(input_root)) or Path(input_root).is_relative_to(Path(output_dir))):
        _fail("input_root and output_dir must be disjoint directories")
    parameters = _parameters(request.get("wbpp_parameters", {}),
                             multi_group=bool(processing and processing["mode"] == MULTI_GROUP))
    stop_after = (processing or {}).get("stop_after")
    if stop_after == "registration" and not parameters["imageRegistration"]:
        _fail("stop_after=registration requires the registration stage", "invalid_stage_input")
    if stop_after == "local_normalization" and not parameters["localNormalization"]:
        _fail("stop_after=local_normalization requires the local_normalization stage", "invalid_stage_input")
    if processing and processing["mode"] in ("post_registered", "post_normalized"):
        supplied = request.get("wbpp_parameters", {})
        if supplied.get("imageRegistration") is True or supplied.get("frameSelectionEnabled") is True:
            _fail("Registered continuation reuses fixed geometry and selected frames", "invalid_stage_input")
        parameters.update(imageRegistration=False, frameSelectionEnabled=False, frameSelectionInteractive=False)
        if processing["mode"] == "post_normalized":
            if not (parameters["localNormalization"] and parameters["integrate"]):
                _fail("Normalized continuation integrates using its completed LN models", "invalid_stage_input")
            if parameters["localNormalizationGenerateImages"]:
                _fail("Request normalized preview images on the LN producer job", "invalid_stage_input")
    templates = _templates(request.get("process_templates", {}))
    overrides = validate_group_overrides(request.get("group_overrides", []), target="independent")
    fast_requested = any(override["parameters"].get("fastIntegrationData.enabled", False) for override in overrides)
    options = deepcopy(request.get("options", {}))
    if not isinstance(options, dict):
        _fail("options must be an object")
    if "interactive_decisions" in options and (type(options["interactive_decisions"]) is not bool
            or not processing or processing["mode"] != MULTI_GROUP):
        _fail("Interactive decision transport requires a boolean option on a multi_group request")
    if "pixinsight_plate_solver" in options and (type(options["pixinsight_plate_solver"]) is not bool
            or not processing or processing["mode"] != MULTI_GROUP):
        _fail("PixInsight plate solving requires a boolean host flag on a multi_group request")
    if parameters["platesolve"] and not options.get("pixinsight_plate_solver", False):
        _fail("Plate solving requires the PixInsight host controller", "pixinsight_host_required")
    from glass.wbpp_staged import stage_parameters
    decisions = _decision_controls(stage_parameters(parameters, processing or {}), _decisions(request.get("decisions", {})),
                                  fast_requested=fast_requested, stop_after=stop_after,
                                  allow_wait=options.get("interactive_decisions", False))
    for override in overrides:
        group_parameters = override["parameters"]
        if group_parameters.get("lightOutputPedestalLimit") == 0:
            _fail("Automatic pedestal limit must be greater than zero", "invalid_group_parameter")
    if processing is not None:
        options.setdefault("scheduler", "global")
        if options["scheduler"] != "global":
            _fail("Explicit staged processing requires the global scheduler")
    if not isinstance(options, dict) or set(options) - {
            "tile_rows", "timeout_seconds", "device_cache_bytes", "host_cache_bytes",
            "gpu_memory_budget_bytes", "ram_memory_budget_bytes", "write_queue_bytes", "scheduler", "validation_internal_masks",
            "checkpoint_policy", "checkpoint_stages", "prefetch_workers", "writer_workers",
            "far_future_writeback", "mover", "per_frame", "hash_inputs", "adaptive_batches", "adaptive_transfers",
            "rolling_measurements", "interactive_decisions", "pixinsight_plate_solver"}:
        _fail("options accepts only tile_rows, timeout_seconds, device_cache_bytes, host_cache_bytes, "
              "gpu_memory_budget_bytes, ram_memory_budget_bytes, write_queue_bytes, scheduler and validation_internal_masks")
    tile_rows = options.get("tile_rows", 32)
    if type(tile_rows) is not int or not 1 <= tile_rows <= 4096:
        _fail("options.tile_rows must be an integer in [1, 4096]")
    timeout = options.get("timeout_seconds")
    if timeout is not None:
        try:
            valid_timeout = type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0
        except OverflowError:
            valid_timeout = False
        if not valid_timeout:
            _fail("options.timeout_seconds must be finite and positive")
    cache_options = {}
    if "interactive_decisions" in options:
        cache_options["interactive_decisions"] = options["interactive_decisions"]
    if "pixinsight_plate_solver" in options:
        cache_options["pixinsight_plate_solver"] = options["pixinsight_plate_solver"]
    from glass.engine.wbpp_demand_scheduler import CHECKPOINT_STAGES
    global_only = {"checkpoint_policy", "checkpoint_stages", "prefetch_workers", "writer_workers", "far_future_writeback",
                   "mover", "per_frame", "hash_inputs", "adaptive_batches", "adaptive_transfers", "rolling_measurements"}
    if global_only.intersection(options) and options.get("scheduler", "legacy") != "global":
        _fail("Demand scheduling options require scheduler=global")
    if "far_future_writeback" in options:
        if options["far_future_writeback"] not in ("auto", "on", "off"):
            _fail("options.far_future_writeback must be auto, on or off")
        cache_options["far_future_writeback"] = options["far_future_writeback"]
    for name in ("mover", "per_frame", "hash_inputs", "adaptive_batches", "adaptive_transfers", "rolling_measurements"):
        if name in options:
            if type(options[name]) is not bool:
                _fail(f"options.{name} must be boolean")
            cache_options[name] = options[name]
    if "checkpoint_policy" in options:
        if options["checkpoint_policy"] not in ("all", "final"):
            _fail("options.checkpoint_policy must be all or final")
        cache_options["checkpoint_policy"] = options["checkpoint_policy"]
    if "checkpoint_stages" in options:
        stages = options["checkpoint_stages"]
        if (type(stages) is not list or any(type(s) is not str or s not in CHECKPOINT_STAGES for s in stages)
                or len(set(stages)) != len(stages)):
            _fail("options.checkpoint_stages must contain unique supported stage names")
        cache_options["checkpoint_stages"] = list(stages)
    for name in ("prefetch_workers", "writer_workers"):
        if name in options:
            if type(options[name]) is not int or not 1 <= options[name] <= 16:
                _fail(f"options.{name} must be an integer in [1,16]")
            cache_options[name] = options[name]
    if "validation_internal_masks" in options:
        if type(options["validation_internal_masks"]) is not bool:
            _fail("options.validation_internal_masks must be boolean")
        cache_options["validation_internal_masks"] = options["validation_internal_masks"]
    if "scheduler" in options:
        if options["scheduler"] not in ("legacy", "global"):
            _fail("options.scheduler must be legacy or global")
        cache_options["scheduler"] = options["scheduler"]
    for name in ("device_cache_bytes", "host_cache_bytes", "gpu_memory_budget_bytes", "ram_memory_budget_bytes", "write_queue_bytes"):
        if name in options:
            value = options[name]
            minimum = 1 if name == "write_queue_bytes" else 0
            if value is not None and (type(value) is not int or not minimum <= value <= 2**63-1):
                adjective = "positive" if minimum else "nonnegative"
                _fail(f"options.{name} must be null or a {adjective} Int64 byte cap")
            cache_options[name] = value
    return {
        "api_version": "1", "input_root": input_root, "output_dir": output_dir,
        "wbpp_parameters": parameters, "group_overrides": overrides,
        "decisions": decisions,
        "process_templates": templates,
        "options": {"tile_rows": tile_rows, **({"timeout_seconds": timeout} if timeout is not None else {}), **cache_options},
        **({"processing": processing} if processing is not None else {}),
    }


def _apply_frame_metadata(frame, metadata):
    if not metadata:
        return
    if "image_type" in metadata:
        frame.frame_type = metadata["image_type"]
        frame.warnings = [warning for warning in frame.warnings if warning != "unknown frame type"]
    if "filter" in metadata:
        frame.filter = metadata["filter"].strip()
    if "binning" in metadata:
        frame.binning_x = frame.binning_y = metadata["binning"]
    if "exposure_s" in metadata:
        frame.exposure_s = float(metadata["exposure_s"])
    frame.header_summary["explicit_wbpp_metadata"] = deepcopy(metadata)


def _infer_panel_frame_type(frame):
    if frame.frame_type == "unknown":
        inferred = re.findall(r"(?<![a-z0-9])(?:master[-_ ]*)?(bias|dark|flat|light)s?(?![a-z0-9])",
                              str(frame.path), re.IGNORECASE)
        frame.frame_type = inferred[-1].casefold() if inferred else "light"
        frame.warnings = [warning for warning in frame.warnings if warning != "unknown frame type"]


def _master_metadata(frame, master, metadata, dark_bias_subtracted):
    if not master:
        return
    from glass.wbpp_staged import MASTER_STATES

    if frame.frame_type not in ("bias", "dark", "flat"):
        _fail(f"An imported calibration Master must be Bias, Dark or Flat: {frame.path}", "invalid_input")
    state = (metadata or {}).get("master_state") or {
        "bias": "integrated", "dark": "bias_subtracted" if dark_bias_subtracted else "bias_included",
        "flat": "calibrated"}[frame.frame_type]
    if state not in MASTER_STATES[frame.frame_type]:
        _fail(f"Invalid imported Master state for {frame.frame_type}: {state}", "invalid_input")
    frame.header_summary["glass_master_state"] = state


def _master_path_name(path, full_path):
    return "master" in str(path if full_path else Path(path).name).casefold()


def _cfa_settings(value, tags, *, autodetect=False, preserve_white_balance=False):
    if value is False:
        return None
    if value is None and autodetect and tags:
        value = {"pattern": "auto", "output": "rgb", "method": "vng"}
    if value and preserve_white_balance and "preserve_white_balance" not in value:
        return {**value, "preserve_white_balance": True}
    return value


def _record_cfa_settings(frame, config, header):
    if config and frame.frame_type in ("flat", "light") and "cfa_pattern" in frame.header_summary:
        frame.header_summary["glass_cfa"] = {**config, "pattern": frame.header_summary["cfa_pattern"]}
        fields = [header.get("WB_" + channel) for channel in "RGB"]
        if config.get("preserve_white_balance") and any(value is not None for value in fields):
            try:
                scales = [float(value) for value in fields]
            except (TypeError, ValueError):
                _fail(f"Incomplete camera white balance in {frame.path}", "invalid_input")
            if not all(math.isfinite(scale) and 0 < scale <= 1024 for scale in scales):
                _fail(f"Invalid camera white balance in {frame.path}", "invalid_input")
            frame.header_summary["camera_white_balance"] = scales


def _raw_xisf_frame(path, frame_id, *, cfa, metadata, detect_master_from_path, preserve_white_balance):
    from glass.cpu.debayer import BAYER_PATTERNS, shift_bayer_pattern
    from glass.metadata.header_map import as_int
    from glass.metadata.xisf_reader import read_xisf_metadata

    frame = read_xisf_metadata(path, frame_id, validate_extent=True)
    header = frame.header_summary
    rgb = header["XISF_CHANNELS"] == 3 and str(header["XISF_COLOR_SPACE"]).casefold() == "rgb"
    if (header["XISF_CHANNELS"] != 1 and not rgb
            or header["XISF_SAMPLE_FORMAT"] not in ("UInt8", "UInt16", "UInt32", "Float32", "Float64")):
        _fail(f"Raw XISF requires real monochrome or RGB samples: {path}", "unsupported_input")
    frame.path = str(path.resolve())
    frame.warnings = [warning for warning in frame.warnings if warning == "unknown frame type"]
    _apply_frame_metadata(frame, metadata)
    _infer_panel_frame_type(frame)
    if frame.warnings:
        _fail(f"Invalid metadata in {path}: {frame.warnings}", "invalid_input")
    tags = {str(header.get(key, "")).strip().upper()
            for key in ("BAYERPAT", "CFAPATTERN", "PROPERTY:PCL:CFASourcePattern")} - {""}
    if rgb and cfa:
        _fail(f"An RGB XISF image cannot be demosaiced again: {path}", "invalid_input")
    cfa = None if rgb else _cfa_settings(cfa, tags, autodetect=True, preserve_white_balance=preserve_white_balance)
    if cfa:
        if len(tags) > 1 or any(tag not in BAYER_PATTERNS for tag in tags):
            _fail(f"Expected a single 2x2 Bayer pattern in {path}", "unsupported_input")
        pattern = next(iter(tags), None) if cfa["pattern"] == "auto" else cfa["pattern"]
        if tags and cfa["pattern"] != "auto" and tags != {pattern}:
            _fail(f"Explicit Bayer pattern disagrees with the XISF header in {path}", "invalid_input")
        if pattern is None and frame.frame_type in ("light", "flat"):
            _fail(f"CFA light and flat frames require a Bayer header or an explicit pattern: {path}", "invalid_input")
        if pattern is not None:
            offsets = tuple(as_int(header.get(key, 0)) for key in ("XBAYROFF", "YBAYROFF"))
            if any(value is None for value in offsets):
                _fail(f"Bayer offsets must be integers in {path}", "invalid_input")
            header["cfa_pattern"] = shift_bayer_pattern(pattern, *offsets)
    master_header = any("master" in str(header.get(key, "")).casefold()
                        for key in ("XISF_IMAGE_TYPE", "IMAGETYP", "FRAME", "OBSTYPE"))
    master = (metadata or {}).get("is_master", frame.frame_type != "light"
                                and (master_header or _master_path_name(path, detect_master_from_path)))
    _master_metadata(frame, master, metadata, "B" in str(header.get("CALSTAT", "")).upper())
    header["glass_pixel_format"] = "xisf_" + header["XISF_SAMPLE_FORMAT"].lower()
    if rgb:
        if frame.frame_type != "light" and not master:
            _fail(f"RGB calibration inputs must be integrated Master images: {path}", "unsupported_input")
        header["glass_rgb"] = True
    _record_cfa_settings(frame, cfa, header)
    return frame


def _raw_frame(path: Path, frame_id: str, *, cfa=None, metadata=None, row_order=None,
               detect_master_from_path=False, preserve_white_balance=False) -> FrameRecord:
    if path.suffix.lower() == ".xisf" and row_order is not None:
        return _raw_xisf_frame(path, frame_id, cfa=cfa, metadata=metadata, detect_master_from_path=detect_master_from_path,
                               preserve_white_balance=preserve_white_balance)
    pattern = None
    reverse = False
    # Inspect the entire HDU structure, but never read pixel arrays here.
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdus:
        if not isinstance(hdus[0], fits.PrimaryHDU) or row_order is None and len(hdus) != 1:
            _fail(f"Only single-primary-HDU raw FITS is supported: {path}", "unsupported_input")
        header = hdus[0].header
        from glass.engine.wbpp_raw_reader import fits_reverse_rows, is_rgb_fits

        rgb = row_order is not None and is_rgb_fits(header)
        if header.get("NAXIS") != 2 and not rgb:
            _fail(f"Only two-dimensional mono raw FITS is supported: {path}", "unsupported_input")
        if row_order is not None:
            reverse = fits_reverse_rows(header, row_order == 2, use_roworder=True)
        tags = {str(header.get(key, "")).strip().upper() for key in ("BAYERPAT", "CFAPATTERN")} - {""}
        if rgb and cfa:
            _fail(f"An RGB FITS image cannot be demosaiced again: {path}", "invalid_input")
        cfa = None if rgb else _cfa_settings(cfa, tags, autodetect=row_order is not None, preserve_white_balance=preserve_white_balance)
        if tags and cfa is None and row_order is None:
            _fail(f"CFA raw FITS is not supported: {path}", "unsupported_input")
        if cfa is not None:
            from glass.cpu.debayer import BAYER_PATTERNS, shift_bayer_pattern
            if len(tags) > 1 or any(tag not in BAYER_PATTERNS for tag in tags):
                _fail(f"Expected a single 2x2 Bayer pattern in {path}", "unsupported_input")
            requested = cfa["pattern"]
            pattern = next(iter(tags), None) if requested == "auto" else requested
            if tags and requested != "auto" and tags != {requested}:
                _fail(f"Explicit Bayer pattern disagrees with the FITS header in {path}", "invalid_input")
            offsets = (header.get("XBAYROFF", 0), header.get("YBAYROFF", 0))
            if any(type(offset) is not int for offset in offsets):
                _fail(f"Bayer offsets must be integers in {path}", "invalid_input")
            if pattern is not None:
                pattern = shift_bayer_pattern(pattern, *offsets)
                if reverse:
                    pattern = shift_bayer_pattern(pattern, 0, int(header["NAXIS2"]) - 1)
        unsigned = header.get("BITPIX") == 16 and header.get("BSCALE", 1) == 1 and header.get("BZERO", 0) == 32768
        floating = header.get("BITPIX") in (-32, -64) and header.get("BSCALE", 1) == 1 and header.get("BZERO", 0) == 0
        if not unsigned and not (row_order is not None and floating):
            _fail(f"Raw FITS must encode unsigned 16-bit samples: {path}", "unsupported_input")
        master_keyword = any("master" in str(header.get(key, "")).casefold() for key in ("IMAGETYP", "FRAME", "OBSTYPE"))
        master_name = ("master" in path.name.casefold() if row_order is None else
                       _master_path_name(path, detect_master_from_path))
        if master_keyword and row_order is None:
            _fail(f"Already-master inputs are outside this raw profile: {path}", "unsupported_input")
        dark_bias_subtracted = "B" in str(header.get("CALSTAT", "")).upper()
    frame = read_fits_metadata(path, frame_id)
    _apply_frame_metadata(frame, metadata)
    if row_order is not None:
        _infer_panel_frame_type(frame)
    master = (metadata or {}).get("is_master", frame.frame_type != "light" and (master_keyword or master_name))
    if row_order is None and master_name or not master and header.get("PEDESTAL", 0) != 0:
        _fail(f"Raw input has a master name or nonzero PEDESTAL: {path}", "unsupported_input")
    if frame.warnings:
        _fail(f"Invalid metadata in {path}: {frame.warnings}", "invalid_input")
    frame.path = str(path.resolve())
    if row_order is not None:
        frame.header_summary["glass_reversed_fits_rows"] = reverse
        frame.header_summary["glass_pixel_format"] = "fits_uint16" if unsigned else f"fits_float{-header['BITPIX']}"
        if rgb:
            if frame.frame_type != "light" and not master:
                _fail(f"RGB calibration inputs must be integrated Master images: {path}", "unsupported_input")
            frame.header_summary["glass_rgb"] = True
        frame.header_summary.update((key, header[key]) for key in ("PREOVSCW", "PREOVSCH") if key in header)
        _master_metadata(frame, master, metadata, dark_bias_subtracted)
    if cfa is not None:
        if pattern is None and frame.frame_type in ("light", "flat"):
            _fail(f"CFA light and flat frames require a Bayer header or an explicit pattern: {path}", "invalid_input")
        if pattern is not None:
            frame.header_summary["cfa_pattern"] = pattern
        if row_order is not None:
            _record_cfa_settings(frame, cfa, header)
    return frame


def _master_config(group: dict[str, Any], parameters: dict[str, Any], *, fast_enabled: bool = False) -> dict[str, Any]:
    index = group["image_type"]
    rejection = parameters[f"rejection_{index}"]
    count = len(group["frame_ids"])
    if index != 4:
        if not 3 <= count <= 4096:
            _fail(f"Master group {group['id']} requires 3..4096 raw frames", "unsupported_group")
    elif parameters["integrate"] and not (1 if fast_enabled else 3) <= count <= 4096:
        _fail("FastIntegration requires 1..4096 frames" if fast_enabled else "Light integration requires 3..4096 frames", "unsupported_group")
    if index == 4 and parameters["integrate"] and not fast_enabled and rejection == 6 and count < 5:
        _fail("Native linear-fit rejection requires at least five Light frames", "unsupported_group")
    config = {
        "combination": _COMBINATION_NAMES[parameters[f"combination_{index}"]], "rejection": _REJECTION_NAMES[rejection],
        "sigma_low": parameters[f"sigmaLow_{index}"], "sigma_high": parameters[f"sigmaHigh_{index}"],
        "winsorization_cutoff": 5.0,
        "esd_outliers_fraction": parameters[f"ESD_Outliers_{index}"],
        "esd_alpha": parameters[f"ESD_Significance_{index}"],
    }
    if index != 4:
        config.update(
            percentile_low=parameters[f"percentileLow_{index}"], percentile_high=parameters[f"percentileHigh_{index}"],
            linear_fit_low=parameters[f"linearFitLow_{index}"], linear_fit_high=parameters[f"linearFitHigh_{index}"],
            rcr_limit=parameters[f"RCR_Limit_{index}"],
            large_scale_rejection=index == 3 and parameters["flatsLargeScaleRejection"],
            large_scale_layers=parameters["flatsLargeScaleRejectionLayers"], large_scale_growth=parameters["flatsLargeScaleRejectionGrowth"],
        )
        from glass.engine.wbpp_masters import MasterConfig, validate_master_config
        try:
            validate_master_config(MasterConfig(**config), group["group_type"], count)
        except ValueError as error:
            _fail(str(error), "unsupported_group")
    return config


def _matching_calibration(group: dict[str, Any], groups: list[dict[str, Any]], *,
                          keyword_order: tuple[str, ...] = ()) -> dict[str, str | None]:
    result: dict[str, str | None] = {"master_bias": None, "master_dark": None, "master_flat": None}
    if group["image_type"] not in (3, 4):
        return result  # WBPP never calibrates raw bias or dark frames.
    def same_size(item):
        if "pre_overscan_size" in item and group.get("overscan", {}).get("overscanEnabled"):
            return item["pre_overscan_size"] == group["size"] and item["shape"][-2:] == group["output_shape"]
        return item["size"] == group["size"]

    candidates = [item for item in groups if same_size(item) and item["binning"] == group["binning"]
                  and (not item.get("rgb_input") or group.get("rgb_input"))]
    candidates.sort(key=lambda item: not item.get("detected_master", False))
    if keyword_order:
        values = group["keywords"]
        candidates = [item for item in candidates if all(values.get(key) == value
                      for key, value in item.get("keywords", {}).items())]
        candidates.sort(key=lambda item: (len(item["keywords"]), tuple(key in item["keywords"] for key in keyword_order)),
                        reverse=True)
    bias = next((item for item in candidates if item["image_type"] == 1), None)
    p = group["parameters"]
    dark = None
    if not p["forceNoDark"]:
        override = p["overrideDark"]
        role = "dark" if group["image_type"] == 4 else "dark_flat"
        explicit = next((item for item in candidates if item.get("explicit_role") == role), None)
        if explicit is not None:
            if override is not None:
                _fail(f"Group {group['id']} has both an explicit Master {role} binding and overrideDark", "invalid_stage_input")
            dark = explicit
        elif override is not None:
            dark = next((item for item in candidates if item["id"] == override["group_id"]), None)
            if dark is None:
                _fail(f"Group {group['id']} has an incompatible Dark override", "invalid_group_parameter")
        else:
            # A Flat-only Master Dark is never matched to Lights.
            darks = [item for item in candidates if item["image_type"] == 2
                     and not (group["image_type"] == 4 and item.get("explicit_role") == "dark_flat")]
            if group["image_type"] == 3 and bias is not None:
                # The native FLAT_DARK_TOLERANCE is strict 0.5 seconds.
                darks = [item for item in darks if abs(item["exposure_s"] - group["exposure_s"]) < 0.5]
            dark = min(darks, key=lambda item: abs(item["exposure_s"] - group["exposure_s"]), default=None)
    if dark is not None:
        result["master_dark"] = dark["id"]
    if bias is not None and (dark is None or p["optimizeMasterDark"] or dark.get("external_master", {}).get("state") == "bias_subtracted"):
        result["master_bias"] = bias["id"]
    if group["image_type"] == 4 and not p["forceNoFlat"]:
        override = p["overrideFlat"]
        flat = next((item for item in candidates if item["id"] == override["group_id"]), None) if override else next(
            (item for item in candidates if item["image_type"] == 3 and item["filter"] == group["filter"]
             and item.get("is_cfa") == group.get("is_cfa")), None,
        )
        if override and flat is None:
            _fail(f"Group {group['id']} has an incompatible Flat override", "invalid_group_parameter")
        if flat is not None:
            result["master_flat"] = flat["id"]
    return result


def _validate_rgb_calibration(group, masters_by_id, parameters):
    """Check actual bound master geometry before the CUDA calibration context."""
    bindings = group["calibration"]
    bound = {name: masters_by_id[identifier] for name, identifier in bindings.items() if identifier is not None}
    overscan = parameters["overscanEnabled"]
    crop = {"master_bias"} if overscan else set()
    if overscan and not group.get("external_dark_bias_subtracted"):
        crop.add("master_dark")
    for name, master in bound.items():
        expected = group["shape"] if name in crop else group["output_shape"]
        if master["output_shape"][-2:] != expected:
            _fail(f"RGB group {group['id']} requires {name} geometry {expected}, "
                  f"got {master['output_shape'][-2:]}", "invalid_stage_input")
    bias, dark = bound.get("master_bias"), bound.get("master_dark")
    if (bias and dark and bias.get("rgb_input") and not dark.get("rgb_input")
            and not group.get("external_dark_bias_subtracted")
            and (overscan or group["parameters"]["optimizeMasterDark"])):
        _fail(f"RGB group {group['id']} cannot subtract an RGB Master Bias from a mono Master Dark",
              "invalid_stage_input")


def _resolve_decisions(decisions: dict[str, Any], groups: list[dict[str, Any]], frames: list[FrameRecord],
                       *, bound_paths=(), ambiguous_paths=()) -> list[dict[str, str]]:
    """Check binding identities while preserving the caller's ID/path choices."""
    ids = {frame.id for frame in frames if frame.frame_type == "light"}
    group_ids = {group["id"] for group in groups if group["image_type"] == 4}
    external = []
    selected = decisions.get("frame_selection", {}).get("accepted_source_ids", [])
    if set(selected) - ids:
        _fail("frame_selection contains IDs outside the Light input group", "invalid_decision")
    weights = decisions.get("integration_weights", {}).get("weights_by_source_id", {})
    if set(weights) - ids:
        _fail("integration_weights contains IDs outside the Light input group", "invalid_decision")

    def reference(binding, role, multiple):
        if binding.get("valid") is False:
            return  # A rejected cache entry is not a runtime dependency.
        supplied_ids = binding.get("source_ids", []) if multiple else ([binding["source_id"]] if "source_id" in binding else [])
        if set(supplied_ids) - ids:
            _fail(f"{role} references IDs outside the Light input group", "invalid_reference")
        paths = binding.get("paths", []) if multiple else ([binding["path"]] if "path" in binding else [])
        for path in paths:
            if path in ambiguous_paths:
                _fail(f"{role} path identifies multiple retained frames; select a source_id: {path}", "invalid_reference")
            if path in bound_paths:
                continue
            if not Path(path).is_file():
                _fail(f"Missing external {role} image: {path}", "invalid_reference")
            external.append({"role": role, "path": path})

    for name, multiple in (("registration_reference", False), ("ln_reference", True)):
        if name not in decisions:
            continue
        binding = decisions[name]
        reference(binding, name, multiple)
        for group_id, cached in binding.get("by_group", {}).items():
            if group_id not in group_ids:
                _fail(f"{name}.by_group contains an unknown Light group: {group_id}", "invalid_reference")
            reference(cached, name + ":" + group_id, multiple)
    return external


def _check_cfa_references(external: list[dict[str, Any]]) -> None:
    for item in external:
        role = item["role"].partition(":")[0]
        if role == "ln_reference":
            _fail("CFA LocalNormalization references must identify frames in the job", "unsupported_reference")
        if role == "registration_reference" and Path(item["path"]).suffix.lower() in _FITS_SUFFIXES:
            header = fits.getheader(item["path"])
            if any(str(header.get(key, "")).strip() for key in ("BAYERPAT", "CFAPATTERN")):
                _fail("An external CFA registration reference must be a monochrome guide plane", "unsupported_reference")


def _post_reference_bindings(decisions: dict[str, Any], post_groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Unify reference scope while accepting older PRE IDs unambiguously."""
    aliases = {}
    for group in post_groups:
        for pre in group["source_pre_group_ids"]:
            aliases.setdefault(pre, []).append(group["id"])
    result = deepcopy(decisions)
    for name in ("registration_reference", "ln_reference"):
        reference = result.get(name, {})
        if "by_group" not in reference:
            continue
        canonical = {}
        for group_id, binding in reference["by_group"].items():
            destinations = aliases.get(group_id, [group_id])
            if len(destinations) != 1:
                _fail(f"{name}.by_group requires a POST ID when PRE group {group_id} splits", "invalid_reference")
            destination = destinations[0]
            if destination in canonical:
                _fail(f"{name}.by_group has duplicate PRE/POST bindings for {destination}", "invalid_reference")
            canonical[destination] = binding
        reference["by_group"] = canonical
    return result


def _detected_masters(frames, keywords, catalog):
    from glass.metadata.header_map import as_int
    from glass.wbpp_staged import image_spec

    rows = []
    for frame in frames:
        if not (state := frame.header_summary.get("glass_master_state")):
            continue
        kind = frame.frame_type
        image_type = _IMAGE_TYPES[kind]
        spec = image_spec(frame.path, native_samples=True)
        original_width, original_height = (as_int(frame.header_summary.get(key)) for key in ("PREOVSCW", "PREOVSCH"))
        original_size = ({"pre_overscan_size": {"width": original_width, "height": original_height}}
                         if kind == "flat" and original_width and original_height else {})
        rows.append({"id": "M-" + frame.id, "mode": 1, "image_type": image_type, "group_type": kind,
                     "filter": frame.filter or "", "binning": frame.binning_x,
                     "size": {"width": frame.width, "height": frame.height}, "shape": spec["shape"],
                     "output_shape": spec["shape"], "exposure_s": frame.exposure_s,
                     "frame_ids": [], "source_frames": [{"id": frame.id, "source_path": frame.path}],
                     "has_master": True, "detected_master": True, "is_cfa": "cfa_pattern" in frame.header_summary,
                     "rgb_input": bool(frame.header_summary.get("glass_rgb")),
                     "keywords": keywords.get(frame.id, {}), "warnings": list(frame.warnings),
                     "parameters": {name: deepcopy(value["default"]) for name, value in catalog.items()
                                    if image_type in value["image_types"] and 1 in value.get("group_modes", (1,))},
                     "calibration_required": False,
                     **original_size, "external_master": {"path": frame.path, "state": state, "spec": spec,
                                         "exposure_s": frame.exposure_s}})
    return rows


def _calibration_identity(group):
    shape = group["pre_overscan_size"] if "pre_overscan_size" in group else group["size"]
    return (group["group_type"], group["binning"], (shape["height"], shape["width"]),
            group["filter"] if group["image_type"] == 3 else None,
            group["exposure_s"] if group["image_type"] == 2 else None,
            tuple(sorted(group["keywords"].items())), bool(group.get("rgb_input")))


def _cfa_partitions(frames):
    partitions = {
        frame.id: (settings["pattern"], settings.get("method", "bilinear"), settings["output"],
                   tuple(settings.get("channels", "RGB")), settings.get("preserve_white_balance", False))
        for frame in frames if (settings := frame.header_summary.get("glass_cfa"))
    }
    partitions.update((frame.id, ("RGB",)) for frame in frames if frame.header_summary.get("glass_rgb"))
    return partitions


def _cfa_group(frame, parameters, overscan):
    from glass.cpu.debayer import shift_bayer_pattern

    config = frame.header_summary.get("glass_cfa")
    if config is None:
        return None
    config = deepcopy(config)
    if overscan and parameters["overscanEnabled"]:
        config["pattern"] = shift_bayer_pattern(config["pattern"], parameters["overscanImageX0"],
                                                parameters["overscanImageY0"])
    return config


def _resolve_templates(templates: dict[str, Any], light_groups: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Bind process identifiers without interpreting them as PI GUI icons."""
    from glass.engine.wbpp_cosmetic_template import validate_geometry
    used = set()
    external = []
    for group in light_groups:
        identifier = group["parameters"]["ccData.CCTemplate"]
        if not identifier:
            continue
        if identifier not in templates:
            _fail(f"Unknown CosmeticCorrection process template: {identifier}", "invalid_template")
        used.add(identifier)
        config = templates[identifier]["parameters"]
        shape = group["output_shape"]
        try:
            validate_geometry(shape, config)
        except ValueError as error:
            _fail(str(error), getattr(error, "code", "unsupported_template"))
        if config["useMasterDark"] and (config["hotDarkCheck"] or config["coldDarkCheck"]):
            path = config["masterDarkPath"]
            if not Path(path).is_file():
                _fail(f"Missing CosmeticCorrection template master dark: {path}", "invalid_template")
            dependency = {"role": f"cosmetic_template:{identifier}:master_dark", "path": path}
            if dependency not in external:
                external.append(dependency)
    if unused := set(templates) - used:
        _fail(f"Unreferenced process_templates: {sorted(unused)}", "invalid_template")
    return external


def _execution_plan(parameters: dict[str, Any], groups: list[dict[str, Any]], light_groups: list[dict[str, Any]], decisions: dict[str, Any], post_groups: list[dict[str, Any]], *, stop_after: str | None = None) -> dict[str, Any]:
    """Metadata-only native stage decisions; science remains in the runner."""
    has_lights = bool(light_groups)
    regular = any(not group["parameters"]["fastIntegrationData.enabled"] for group in post_groups)
    register = regular and parameters["imageRegistration"]
    normalize = regular and parameters["localNormalization"]
    integrate = has_lights and parameters["integrate"]
    method = parameters["subframesWeightsMethod"]
    weights = has_lights and parameters["subframeWeightingEnabled"] and (method == 4 or integrate)
    # WBPP.js passes fastMode=false. Group FI does not change this engine flag.
    best_reference = has_lights and parameters["imageRegistration"] and parameters["bestFrameReferenceMethod"] != 0
    # Reuse validity is checked against the actual images by the runner; the
    # conservative plan retains measurements until that check can be made.
    global_ln_measurement = has_lights and parameters["localNormalization"]
    measure = weights or best_reference or global_ln_measurement or (
        has_lights and (parameters["frameSelectionEnabled"] or stop_after == "frame_selection"))
    calibration = [{"group_id": group["id"], "enabled": group["calibration_required"],
                    "inherited_ic_metadata": group["calibration_required"] and parameters["subframeWeightingEnabled"]}
                   for group in light_groups]
    fast = []
    from glass.engine.wbpp_fast_integration import validate_fast_integration_parameters
    for group in post_groups:
        control = group["parameters"]
        config = validate_fast_integration_parameters({
            key: control["fastIntegrationData." + key] for key in ("enabled", "saveRegisteredImages", "weightingScheme")
        })
        requested = config["enabled"]
        fast.append({"group_id": group["id"], "requested": requested,
                     "effective": bool(requested and integrate), "config": config,
                     "generate_rejection_maps": parameters["generateRejectionMaps"] or parameters["autocrop"],
                     "generate_drizzle_data": bool(requested and integrate and control["drizzleData.enabled"]),
                     "ordinary_registration_suppressed": bool(requested and parameters["imageRegistration"]),
                     "ordinary_ln_suppressed": bool(requested and parameters["localNormalization"]),
                     "skip_reason": "FastIntegration requires integrate=true; this group still skips ordinary SA/LN"
                                    if requested and not integrate else None})
    fast_active = any(item["effective"] for item in fast)
    drizzle = [{"group_id": group["id"], "requested": group["parameters"]["drizzleData.enabled"],
                "effective": bool(integrate and not stop_after and group["parameters"]["drizzleData.enabled"]),
                "requested_grid_size": group["parameters"]["drizzleData.gridSize"],
                "effective_grid_size": 16}
               for group in post_groups]
    for item, group in zip(drizzle, post_groups, strict=True):
        item["skip_reason"] = (
            (f"Stops after {stop_after}" if stop_after else "Drizzle requires integrate=true")
            if item["requested"] and not item["effective"] else None
        )
        item["config"] = None
        if item["effective"]:
            if not parameters["imageRegistration"] and not group["parameters"]["fastIntegrationData.enabled"]:
                _fail("Ordinary Drizzle requires imageRegistration=true; native execution would fail without registration data", "invalid_group_parameter")
            if len(group["frame_ids"]) < 3:
                _fail("Drizzle integration requires at least three Light frames, including FastIntegration groups", "unsupported_group")
            from glass.engine.wbpp_drizzle_integration import config_from_wbpp
            try:
                item["config"] = asdict(config_from_wbpp({
                    name.removeprefix("drizzleData."): value
                    for name, value in group["parameters"].items() if name.startswith("drizzleData.")
                }))
            except ValueError as error:
                _fail(str(error), getattr(error, "code", "invalid_group_parameter"))
    warnings = [{"code": "inactive_drizzle", "group_id": item["group_id"],
                 "reason": item["skip_reason"]}
                for item in drizzle if item["requested"] and not item["effective"]]
    warnings.extend({"code": "inactive_fast_integration", "group_id": item["group_id"], "reason": item["skip_reason"]}
                    for item in fast if item["requested"] and not item["effective"])
    return {
        "schema_version": 1, "master_only": not has_lights,
        "native_engine": {"fastMode": False, "autoIntegrationMode": parameters.get("autoIntegrationMode", False)},
        "stages": {
            "masters": any(group["image_type"] != 4 for group in groups),
            "calibration": any(item["enabled"] for item in calibration),
            "cosmetic_correction": any(group["parameters"]["ccData.CCTemplate"] for group in light_groups),
            "linear_pattern_subtraction": has_lights and parameters["linearPatternSubtraction"],
            "measurements": bool(measure),
            "formula_weights": bool(measure and parameters["subframeWeightingEnabled"] and method == 4),
            "frame_selection": bool(measure and parameters["frameSelectionEnabled"]),
            "bad_frame_rejection": bool(measure and method != 2 and integrate and regular),
            "reference_selection": bool(register or fast_active),
            "registration": register, "local_normalization": normalize, "integration": integrate,
            "image_integration": bool(integrate and regular), "fast_integration": fast_active,
            "drizzle": any(item["effective"] for item in drizzle),
            "autocrop": integrate and parameters["autocrop"],
            "platesolve": integrate and parameters["platesolve"],
        },
        "calibration": calibration,
        "drizzle": drizzle, "fast_integration": fast, "warnings": warnings,
        "measurement_triggers": {"weights": bool(weights), "reference_selection": bool(best_reference),
                                 "global_local_normalization": bool(global_ln_measurement),
                                 "frame_selection": bool(has_lights and parameters["frameSelectionEnabled"])},
        "parameter_effects": {
            "distortionCorrection": {"requested": parameters["distortionCorrection"],
                                     "effective": bool(register and parameters["distortionCorrection"])},
            "maxSplinePoints": {
                "requested": parameters["maxSplinePoints"],
                "effective": 4000 if register and parameters["distortionCorrection"] else None,
                "native_process_assignment": 4000,
                "reason": "BPP-Operations.js fixes maxSplinePoints=4000 on its distortion branch",
            },
            "maxStars": {
                "requested": parameters["maxStars"],
                "effective": (0 if parameters["distortionCorrection"] else parameters["maxStars"]) if register else None,
                "reason": "WBPP omits maxStars on its distortion branch, leaving native automatic selection",
            },
        },
        "decisions": deepcopy(decisions),
        "reference_path_source_ids": {frame["source_path"]: frame["id"] for group in light_groups for frame in group["source_frames"]},
    }


def prepare_inputs(request: Mapping[str, Any], *, inventory: bool = False) -> dict[str, Any]:
    """Read raw FITS headers, group them, and bind exact calibration dependencies.

    No output directory is created and no image pixels are loaded. Deterministic
    lexicographic absolute-path order defines the import order and tie breaks.
    The multi_group mode explicitly enables a job-wide PRE and POST plan.
    """
    normalized = validate_request(request)
    processing = normalized.get("processing", {})
    cfa = processing.get("cfa")
    if processing.get("mode") == "post_calibrated":
        from glass.wbpp_staged import prepare_post_inputs
        return prepare_post_inputs(normalized)
    if processing.get("mode") in ("post_registered", "post_normalized"):
        from glass.wbpp_registration_handoff import prepare_registered
        return prepare_registered(normalized)
    from glass.wbpp_staged import MULTI_GROUP
    from glass.planner.wbpp_keywords import grouping_keyword_values, parse_grouping_keywords
    multi_group = processing.get("mode") == MULTI_GROUP
    calibration_only = processing.get("mode") == "calibrate_only" or processing.get("stop_after") == "calibration"
    root = Path(normalized["input_root"])
    if not root.is_dir():
        _fail(f"input_root is not a directory: {root}", "invalid_input")
    output = Path(normalized["output_dir"])
    if not inventory and output.exists() and (not output.is_dir() or any(output.iterdir())):
        _fail("output_dir must not exist or must be an empty directory", "output_exists")
    explicit = processing.get("frames", [])
    paths = ([Path(row["path"]) for row in explicit] if explicit else
             sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in (_FITS_SUFFIXES | {".xisf"})))
    if not paths:
        _fail("input_root contains no raw FITS images", "invalid_input")
    allowed_suffixes = _FITS_SUFFIXES | {".xisf"} if multi_group else _FITS_SUFFIXES
    if not inventory and any(path.suffix.lower() not in allowed_suffixes for path in paths):
        _fail("The selected processing mode does not accept one of the input formats", "unsupported_input")
    resolved = [path.resolve() for path in paths]
    if (not explicit and any(not path.is_relative_to(root) for path in resolved)) or len(set(resolved)) != len(resolved):
        _fail("Input links must remain inside input_root and may not duplicate frames", "invalid_input")
    if any(path.is_relative_to(output) for path in resolved):
        _fail("Explicit inputs cannot be inside the output directory", "invalid_input")
    parameters = normalized["wbpp_parameters"]
    frames, rejected = [], []
    for index, path in enumerate(resolved, start=1):
        item = explicit[index - 1] if explicit else {}
        source_id = item.get("source_id", f"F{index:06d}")
        try:
            if path.suffix.lower() not in allowed_suffixes:
                _fail("The file is not a supported FITS or XISF image", "unsupported_input")
            frames.append(_raw_frame(path, source_id, cfa=item.get("cfa", cfa),
                row_order=parameters["fitsCoordinateConvention"] if multi_group else None,
                detect_master_from_path=parameters["detectMasterIncludingFullPath"],
                preserve_white_balance=parameters["preserveWhiteBalance"], metadata=item.get("metadata")))
        except (OSError, TypeError, ValueError) as error:
            if not inventory:
                if isinstance(error, IndependentContractError):
                    raise
                kind = "XISF" if path.suffix.lower() == ".xisf" else "raw FITS"
                _fail(f"Cannot read {kind} metadata: {error}", "invalid_input")
            rejected.append({"source_id": source_id, "path": str(path), "message": str(error),
                             "code": getattr(error, "code", "invalid_input")})
    keyword_modes = {}
    if multi_group and parameters["groupingKeywordsEnabled"]:
        try:
            keyword_modes = parse_grouping_keywords(parameters["keywords"])
        except ValueError as error:
            _fail(str(error), "invalid_grouping_keywords")
    pre_keywords, post_keywords = grouping_keyword_values(frames, keyword_modes) if keyword_modes else ({}, {})
    cfa_pattern = None
    if cfa is not None and not multi_group:
        from glass.cpu.debayer import shift_bayer_pattern
        tiles = {f.header_summary["cfa_pattern"] for f in frames if "cfa_pattern" in f.header_summary}
        if len(tiles) != 1:
            _fail("CFA calibration requires one Bayer phase in the input images", "invalid_input")
        cfa_pattern = tiles.pop()
        if parameters["overscanEnabled"]:
            cfa_pattern = shift_bayer_pattern(cfa_pattern, parameters["overscanImageX0"], parameters["overscanImageY0"])
    cfa_partitions = _cfa_partitions(frames) if multi_group else None
    try:
        raw_groups = group_frames(
            [frame for frame in frames if "glass_master_state" not in frame.header_summary],
            grouping_profile=WBPP_GROUPING_PROFILE,
            dark_exposure_tolerance_s=parameters["darkExposureTolerance"],
            light_exposure_tolerance_s=parameters["lightExposureTolerance"],
            keyword_values=pre_keywords if multi_group else None,
            partitions=cfa_partitions,
        )
    except ValueError as exc:
        _fail(str(exc), "unsupported_input")
    by_id = {frame.id: frame for frame in frames}
    from glass.wbpp_staged import applicable_master_roles, replaced_raw_types
    active_masters, ignored_masters = applicable_master_roles(processing.get("master_inputs", {}), {raw.group_type for raw in raw_groups})
    replaced_types = replaced_raw_types(active_masters, {raw.group_type for raw in raw_groups})
    catalog = group_parameter_catalog(target="independent")["parameters"]
    groups = []
    for raw in raw_groups:
        image_type = _IMAGE_TYPES[raw.group_type]
        descriptor = {
            "id": raw.group_id, "mode": 1, "image_type": image_type, "group_type": raw.group_type,
            "filter": raw.filter or "", "binning": raw.binning[0],
            "size": {"width": raw.shape[0], "height": raw.shape[1]},
            "shape": [raw.shape[1], raw.shape[0]], "exposure_s": raw.exposure_s,
            "frame_ids": list(raw.frames),
            "source_frames": [{"id": fid, "source_path": by_id[fid].path} for fid in raw.frames],
            "has_master": False, "is_cfa": cfa is not None and image_type in (3, 4), "warnings": list(raw.warnings),
            "parameters": {name: deepcopy(spec["default"]) for name, spec in catalog.items()
                           if image_type in spec["image_types"] and 1 in spec.get("group_modes", (1,))},
        }
        if image_type != 4 and raw.group_type not in replaced_types and not (inventory or multi_group):
            descriptor["master_config"] = _master_config(descriptor, parameters)
        descriptor["overscan"] = _overscan_parameters(parameters, descriptor["shape"])
        descriptor["output_shape"] = (
            [parameters["overscanImageY1"] - parameters["overscanImageY0"], parameters["overscanImageX1"] - parameters["overscanImageX0"]]
            if parameters["overscanEnabled"] and image_type in (3, 4) else list(descriptor["shape"])
        )
        if multi_group:
            descriptor["rgb_input"] = bool(by_id[raw.frames[0]].header_summary.get("glass_rgb"))
            config = _cfa_group(by_id[raw.frames[0]], parameters, descriptor["overscan"])
            descriptor["is_cfa"] = config is not None
            if config is not None:
                descriptor.update(cfa_pattern=config["pattern"], cfa_color=config)
        if descriptor["is_cfa"]:
            if min(descriptor["output_shape"]) < 2:
                _fail("CFA processing requires an image at least 2x2 after cropping", "invalid_input")
            if descriptor.get("cfa_color", {}).get("method") == "vng" and min(descriptor["output_shape"]) < 5:
                _fail("VNG requires a 5x5 neighborhood after cropping", "invalid_input")
            if not multi_group:
                descriptor["cfa_pattern"] = cfa_pattern
        descriptor["keywords"] = pre_keywords.get(raw.frames[0], {})
        groups.append(descriptor)
    if multi_group:
        groups.extend(_detected_masters(frames, pre_keywords, catalog))
    light_groups = [group for group in groups if group["image_type"] == 4]
    if calibration_only and (not light_groups or not 1 <= len(light_groups[0]["frame_ids"]) <= 4096):
        _fail("calibrate_only requires 1..4096 Light frames")
    if len(light_groups) > 1 and not multi_group:
        _fail("At most one Light PRE group is supported; independent POST merging is not implemented", "unsupported_group")
    if processing.get("master_inputs"):
        from glass.wbpp_staged import prepare_masters
        if not light_groups:
            _fail("Explicit Masters currently require a Light calibration batch")
        if multi_group and (len({tuple(group["shape"]) for group in light_groups}) != 1
                or len({group["binning"] for group in light_groups}) != 1
                or "flat" in active_masters and len({group["filter"] for group in light_groups}) != 1):
            _fail("Shared external Master roles require compatible geometry, binning and Flat filter; "
                  "use raw calibration groups for heterogeneous inputs", "invalid_stage_input")
        explicit_groups = prepare_masters({**processing, "master_inputs": active_masters}, light_groups[0], groups,
            hash_inputs=normalized.get('options', {}).get('hash_inputs', False))
        groups = [g for g in groups if g["group_type"] not in replaced_types] + explicit_groups
    pre_by_source = {sid: group for group in light_groups for sid in group["frame_ids"]}
    from dataclasses import replace
    post_frames = []
    for frame in frames:
        if frame.frame_type != "light":
            continue
        if multi_group:
            source_group = pre_by_source[frame.id]
            height, width = source_group["output_shape"]
            if source_group.get("cfa_color", {}).get("method") == "superpixel":
                height, width = height // 2, width // 2
            frame = replace(frame, width=width, height=height)
        post_frames.append(frame)
    post_grouping = group_frames(
        post_frames,
        grouping_profile=WBPP_GROUPING_PROFILE,
        light_exposure_tolerance_s=parameters["lightExposureTolerancePost"],
        keyword_values=post_keywords if multi_group else None,
        partitions=cfa_partitions,
        match_geometry=not (multi_group and parameters["imageRegistration"]),
    )
    if len(post_grouping) > 1 and not multi_group:
        _fail("Light PRE group would split into multiple POST groups; independent POST splitting is not implemented", "unsupported_group")
    post_groups = []
    post_partitions = [(pre_by_source[row.frames[0]], row) for row in post_grouping] if multi_group else [
        (group, None) for group in light_groups]
    for light, bucket in post_partitions:
        post = {key: deepcopy(value) for key, value in light.items()
                if key not in {"parameters", "master_config", "overscan"}}
        post.update(id=light["id"] + ":POST", mode=2, source_pre_group_ids=[light["id"]])
        if bucket is not None:
            post.update(id=bucket.group_id + ":POST", frame_ids=list(bucket.frames), exposure_s=bucket.exposure_s,
                        shape=[bucket.shape[1], bucket.shape[0]], output_shape=[bucket.shape[1], bucket.shape[0]],
                        size={"width": bucket.shape[0], "height": bucket.shape[1]},
                        source_frames=[{"id": sid, "source_path": by_id[sid].path} for sid in bucket.frames],
                        source_pre_group_ids=list(dict.fromkeys(pre_by_source[sid]["id"] for sid in bucket.frames)),
                        keywords=post_keywords.get(bucket.frames[0], {}))
        post["parameters"] = {name: deepcopy(spec["default"]) for name, spec in catalog.items()
                              if 2 in spec.get("group_modes", (1,))}
        post_groups.append(post)
    disabled_post = set(processing.get("disabled_post_source_ids", []))
    if disabled_post:
        if disabled_post - set(pre_by_source):
            _fail("Disabled POST groups contain unknown Light frame IDs", "invalid_group_parameter")
        for post in post_groups:
            disabled_count = sum(sid in disabled_post for sid in post["frame_ids"])
            if 0 < disabled_count < len(post["frame_ids"]):
                _fail("The disabled group changed when rebuilding POST groups", "invalid_group_parameter")
        post_groups = [post for post in post_groups if not set(post["frame_ids"]).issubset(disabled_post)]
        if not post_groups and parameters["integrate"] and not calibration_only:
            _fail("Enable at least one POST group for integration", "no_active_post_groups")
    applied = resolve_group_overrides(normalized["group_overrides"], groups + post_groups, target="independent")
    by_group = {group["id"]: group for group in groups + post_groups}
    for item in applied:
        by_group[item["group_id"]]["parameters"].update(item["parameters"])
    if multi_group and parameters["autoIntegrationMode"]:
        for post in post_groups:
            controls = post["parameters"]
            if len(post["frame_ids"]) >= 150 and not controls["fastIntegrationData.manuallyChanged"]:
                controls["fastIntegrationData.enabled"] = True
                post["automatic_fast_integration"] = True
    fast_requested = any(post["parameters"]["fastIntegrationData.enabled"] for post in post_groups)
    if cfa is not None and post_groups and not multi_group:
        if fast_requested or any(post["parameters"]["drizzleData.enabled"] for post in post_groups):
            _fail("CFA processing currently uses ordinary integration, without FI or Drizzle", "unsupported_parameter")
    if (fast_requested and not multi_group and normalized["options"].get("scheduler", "legacy") == "global"
            and parameters["integrate"] and not calibration_only):
        _fail("Active FastIntegration requires the legacy raw scheduler", "unsupported_store_stage")
    stop = processing.get("stop_after")
    for group in post_groups if multi_group else light_groups:
        operation = {**parameters, "integrate": False} if calibration_only or stop else parameters
        group["master_config"] = _master_config(group, operation, fast_enabled=(
            group["parameters"]["fastIntegrationData.enabled"] if multi_group else fast_requested))
    from glass.wbpp_staged import apply_stop_after, stage_parameters
    normalized["decisions"] = _decision_controls(stage_parameters(parameters, processing), normalized["decisions"],
                                                 fast_requested=fast_requested, stop_after=stop,
                                                 allow_wait=normalized["options"].get("interactive_decisions", False))
    ln_groups = post_groups if multi_group else light_groups
    for group in ln_groups if parameters["localNormalization"] and not fast_requested and not calibration_only else ():
        shape = group["output_shape"]
        ln_scale = min(shape) / parameters["localNormalizationGridSize"]
        if not 32 <= ln_scale <= 8192:
            _fail("LN min(height,width)/localNormalizationGridSize must be in [32,8192]", "unsupported_group")
        # Reuse the estimator's pure scalar scale conversion without CUDA load.
        from glass.engine.wbpp_ln_estimator import effective_scale
        if min(shape) < max(256, 2 * effective_scale(ln_scale)):
            _fail("LN min(height,width) must be at least max(256,2*effective_scale)", "unsupported_group")
        if shape[0] * shape[1] > 2**31 - 1:
            _fail("LN requires images with no more than 2^31-1 pixels", "unsupported_group")
    for group in light_groups if parameters["linearPatternSubtraction"] and not calibration_only else ():
        if min(group["output_shape"]) <= 257:
            _fail("Linear pattern subtraction requires each output dimension >257", "unsupported_group")
        if len(group["frame_ids"]) < 3:
            _fail("Linear pattern subtraction requires at least three frames for its integration reference", "unsupported_group")
    masters_by_id = {group["id"]: group for group in groups if group["image_type"] != 4}
    for group in groups:
        if group.get("external_master"):
            continue
        group["calibration"] = _matching_calibration(
            group, groups, keyword_order=tuple(name for name, mode in keyword_modes.items() if "pre" in mode))
        dark = next((g for g in groups if g["id"] == group["calibration"]["master_dark"]), {})
        if dark.get("external_master", {}).get("state") == "bias_subtracted":
            group["external_dark_bias_subtracted"] = True
            if group["calibration"]["master_bias"] is None and not parameters["overscanEnabled"]:
                _fail("A bias-subtracted Master Dark requires a Bias binding or explicit overscan correction")
        if group["image_type"] in (3, 4):
            group["calibration_required"] = parameters["overscanEnabled"] or any(group["calibration"].values())
            # No calibration dependencies means native IC is skipped entirely,
            # including pedestal and its built-in cosmetic correction.
        if group.get("rgb_input"):
            _validate_rgb_calibration(group, masters_by_id, parameters)
    if multi_group and not inventory:
        imported = {_calibration_identity(group) for group in groups if group.get("detected_master")}
        used_masters = {identifier for group in groups for identifier in group.get("calibration", {}).values()}
        groups = [group for group in groups if group["image_type"] == 4 or group.get("external_master")
                  or _calibration_identity(group) not in imported or group["id"] in used_masters]
        for group in groups:
            if group["image_type"] != 4 and not group.get("external_master"):
                group["master_config"] = _master_config(group, parameters)
    requested_decisions = deepcopy(normalized["decisions"])
    from glass.wbpp_staged import master_bindings
    bindings = master_bindings(groups, ignored_masters) if processing.get("master_inputs") else None
    normalized["decisions"] = _post_reference_bindings(normalized["decisions"], post_groups)
    external = _resolve_decisions(normalized["decisions"], groups + post_groups, frames)
    if cfa is not None or any(group["is_cfa"] for group in post_groups):
        light_paths = {frame.path for frame in frames if frame.frame_type == "light"}
        _check_cfa_references([entry for entry in external if entry["path"] not in light_paths])
    external.extend(_resolve_templates(normalized["process_templates"], light_groups))
    external.extend({"role": g.get("explicit_role", g["group_type"]), "path": g["external_master"]["path"],
                     "expected_sha256": g["external_master"].get("sha256")} for g in groups if g.get("external_master"))
    execution_plan = _execution_plan(stage_parameters(parameters, processing), groups, light_groups, normalized["decisions"], post_groups, stop_after=stop)
    apply_stop_after(execution_plan, stop)
    if cfa is not None or any(group["is_cfa"] for group in post_groups):
        execution_plan["stages"]["debayer"] = bool(light_groups) and not calibration_only
    if calibration_only:
        for name in ("measurements", "formula_weights", "frame_selection", "bad_frame_rejection", "reference_selection", "registration", "local_normalization", "integration", "image_integration", "drizzle", "linear_pattern_subtraction", "cosmetic_correction"):
            execution_plan["stages"][name] = False
        execution_plan["stages"]["ic_measurements"] = bool(cfa is None and
            any(group["calibration_required"] for group in light_groups) and parameters["subframeWeightingEnabled"])
    manifest = {"schema_version": 1, "root": str(root), "frames": [to_jsonable(frame) for frame in frames]}
    return {
        "profile": PROFILE, "request": normalized, "manifest": manifest,
        "groups": groups, "light_groups": light_groups, "post_groups": post_groups,
        "calibration_jobs": [group for group in groups if group["image_type"] in (3, 4)],
        "resolved_group_overrides": applied,
        **({"cfa_color": {**cfa, "pattern": cfa_pattern}} if cfa is not None and not multi_group else {}),
        "requested_decisions": requested_decisions, "master_bindings": bindings,
        "execution_plan": execution_plan, "external_inputs": external,
        "input_sample_encoding": {"dtype": "metadata-defined" if multi_group else "uint16",
                                  "normalization_divisor": None if multi_group else 65535,
                                  "fits_coordinate_convention": "bottom-up" if parameters["fitsCoordinateConvention"] == 2 else "top-down",
                                  **({"respect_fits_roworder_keyword": True} if multi_group else {})},
        "runtime_dependencies": {"pixinsight": False},
        **({"rejected_frames": rejected} if inventory else {}),
        "limitations": [
            *([] if multi_group else ["one Light PRE group", "no custom grouping keywords"]),
            *(["standard mono FITS and XISF sample encodings"] if multi_group else
              ["raw Bayer uint16 FITS" if cfa is not None else "raw mono uint16 FITS"]),
            "No-IC weighting uses independent registered-frame ImageIntegration measurements",
            "automatic FI switching at 150 frames is disabled by the shared automation profile",
            "FI alignment predecessor order is deterministic; native parallel-reader schedules can differ",
            "recorded multiscale LN diffuse validation took 1090.887 seconds",
            "algorithm parity requires separate numerical validation",
        ],
    }
