"""Audited WBPP 3.1.2 parameter names and conservative transport adapters.

The catalog describes the installed script's external parameter contract, not
algorithm equivalence.  No PixInsight code is executed or redistributed here.
In particular, native process enum values are not UI combo-box indices.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

WBPP_VERSION = "3.1.2"
PIXINSIGHT_VERSION = "1.9.5"
PIXINSIGHT_BUILD = 1706
CATALOG_VERSION = "2"
IMAGE_TYPE_INDEX = {"Bias": 1, "Dark": 2, "Flat": 3, "Light": 4}


class WBPPParameterError(ValueError):
    """A malformed, unverified, or unsupported external parameter."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# Names and getter types were checked against BPP-ParametersManager.js. These
# are interface facts, not a copy of the vendor's import implementation.
_SCALAR_NAMES = {
    "boolean": """
        smartNamingOverride detectMasterIncludingFullPath generateRejectionMaps
        preserveWhiteBalance groupingKeywordsEnabled overscanEnabled
        autoIntegrationMode detectMasterIncludingFullPath
        flatsLargeScaleRejection lightsLargeScaleRejectionHigh
        lightsLargeScaleRejectionLow imageRegistration linearPatternSubtraction
        subframeWeightingEnabled localNormalization localNormalizationInteractiveMode
        localNormalizationGenerateImages localNormalizationPsfAllowClusteredSources
        reuseLastLNReferenceFrames frameSelectionEnabled frameSelectionInteractive
        platesolve platesolveFallbackManual imageSolverForceDefaults distortionCorrection
        rigidTransformations allowClusteredSources useTriangleSimilarity
        reuseLastReferenceFrames integrate autocrop recombineRGB
        debayerActiveChannelR debayerActiveChannelG debayerActiveChannelB
        usePipelineScript usePipelineBuilderScript
    """,
    "integer": """
        fitsCoordinateConvention overscanImageX0 overscanImageY0 overscanImageX1
        overscanImageY1 flatsLargeScaleRejectionLayers flatsLargeScaleRejectionGrowth
        lightsLargeScaleRejectionLayersHigh lightsLargeScaleRejectionGrowthHigh
        lightsLargeScaleRejectionLayersLow lightsLargeScaleRejectionGrowthLow
        linearPatternSubtractionRejectionLimit linearPatternSubtractionMode
        subframeWeightingPreset FWHMWeight eccentricityWeight SNRWeight starsWeight
        PSFSignalWeight PSFSNRWeight pedestal localNormalizationMethod
        localNormalizationMaxIntegratedFrames localNormalizationBestReferenceSelectionMethod
        localNormalizationGridSize localNormalizationReferenceFrameGenerationMethod
        localNormalizationPsfType localNormalizationPsfMaxStars subframesWeightsMethod
        pixelInterpolation maxStars maxSplinePoints structureLayers hotPixelFilterRadius
        noiseReductionFilterRadius minStructureSize bestFrameReferenceMethod debayerOutputMethod
    """,
    "number": """
        darkOptimizationLow darkExposureTolerance lightExposureTolerance
        lightExposureTolerancePost minWeight localNormalizationPsfGrowth
        localNormalizationPsfMinSNR localNormalizationLowClippingLevel
        localNormalizationHighClippingLevel imageSolverRa imageSolverDec
        imageSolverObservationTime imageSolverFocalLength imageSolverPixelSize
        clampingThreshold sensitivity peakResponse brightThreshold maxStarDistortion
    """,
    "string": """
        outputDirectory referenceImage bestFrameReferenceKeyword
        pipelineScriptFile pipelineBuilderScriptFile keywords
    """,
}

_INDEXED_NAMES = {
    "boolean": "overscanRegionEnabled",
    "integer": """
        overscanSourceX0 overscanSourceY0 overscanSourceX1 overscanSourceY1
        overscanTargetX0 overscanTargetY0 overscanTargetX1 overscanTargetY1
        combination rejection
    """,
    "number": """
        percentileLow percentileHigh sigmaLow sigmaHigh linearFitLow linearFitHigh
        ESD_Outliers ESD_Significance RCR_Limit
    """,
}

# Script enums and explicit script-to-process mappings can be verified without
# loading a native module. Native process values remain symbolic unless verified.
_ENUMS = {
    "bestFrameReferenceMethod": {0: "Manual", 1: "AutoSingle", 2: "AutoByKeyword"},
    "debayerOutputMethod": {0: "CombinedRGB", 1: "SeparateChannels", 2: "Both"},
    "subframesWeightsMethod": {
        0: "PSFSignal", 1: "PSFSNR", 2: "PSFScaleSNR", 3: "SNREstimate", 4: "Formula",
    },
    "localNormalizationMethod": {0: "PSFFlux", 1: "MultiscaleAnalysis"},
    "localNormalizationReferenceFrameGenerationMethod": {
        0: "SingleBest", 1: "IntegrationBestFrames",
    },
    "localNormalizationBestReferenceSelectionMethod": {
        0: "PSFSW", 1: "PSFSNR", 2: "MSTAR", 3: "MEDIAN", 4: "STARS",
    },
    "localNormalizationPsfType": {
        0: "Gaussian", 1: "Moffat1.5", 2: "Moffat4", 3: "Moffat6",
        4: "Moffat8", 5: "Moffat10", 6: "Auto",
    },
    "linearPatternSubtractionMode": {0: "Columns", 1: "Rows", 2: "ColumnsAndRows"},
    "fitsCoordinateConvention": {0: "GlobalPreference", 1: "TopDown", 2: "BottomUp"},
    "pixelInterpolation": {
        0: "NearestNeighbor", 1: "Bilinear", 2: "BicubicSpline", 3: "BicubicBSpline",
        4: "Lanczos3", 5: "Lanczos4", 6: "Lanczos5", 7: "MitchellNetravali",
        8: "CatmullRom", 9: "CubicBSplineFilter", 10: "Auto",
    },
}

_LN_PSF_SYMBOLS = {
    0: "LocalNormalization.PSFType_Gaussian",
    1: "LocalNormalization.PSFType_Moffat15",
    2: "LocalNormalization.PSFType_Moffat4",
    3: "LocalNormalization.PSFType_Moffat6",
    4: "LocalNormalization.PSFType_Moffat8",
    5: "LocalNormalization.PSFType_MoffatA",
    6: "LocalNormalization.PSFType_Auto",
}

# Queried from the installed ImageIntegration process, not inferred from UI
# order or XPSM symbolic names. Auto is the script-defined BPP sentinel.
_NATIVE_INTEGRATION_ENUMS = {
    "combination": {
        "ImageIntegration.Average": 0, "ImageIntegration.Median": 1,
        "ImageIntegration.Minimum": 2, "ImageIntegration.Maximum": 3,
    },
    "rejection": {
        "ImageIntegration.NoRejection": 0, "ImageIntegration.MinMax": 1,
        "ImageIntegration.PercentileClip": 2, "ImageIntegration.SigmaClip": 3,
        "ImageIntegration.WinsorizedSigmaClip": 4, "ImageIntegration.AveragedSigmaClip": 5,
        "ImageIntegration.LinearFit": 6, "ImageIntegration.CCDClip": 7,
        "ImageIntegration.Rejection_ESD": 8, "ImageIntegration.Rejection_RCR": 9,
        "BPP.REJECTION_AUTO": 999,
    },
}
_NATIVE_ENUM_PROVENANCE = {
    "pixinsight_version": PIXINSIGHT_VERSION, "pixinsight_build": PIXINSIGHT_BUILD,
    "wbpp_version": WBPP_VERSION, "method": "runtime_process_enum_query",
    "evidence": "native_probes/native_enums_v1/native_report.json",
    "evidence_sha256": "86346ee4adf2d013d791d2d193658b72fcdde3a9b1307fbd5ebe114abb61daea",
    "auto_evidence": "BPP-Global.js:100",
}

_DESCRIPTIONS = {
    "outputDirectory": "WBPP output directory; path existence is not checked by this module.",
    "minWeight": "Minimum light integration weight, after the chosen weighting method.",
    "localNormalization": (
        "Enable PixInsight LocalNormalization. GLASS mean/std normalization is not equivalent; "
        "only false has an exact stage-disable mapping."
    ),
    "localNormalizationGridSize": (
        "Both composite-reference pre-normalization and final light normalization set "
        "LN.scale = min(reference_width, reference_height) / grid_size (UI 3..32). "
        "The GUI tooltip's major-dimension wording conflicts with execution. "
        "This is not GLASS's tile size in pixels."
    ),
    "localNormalizationMaxIntegratedFrames": (
        "Requested cap for the composite LN reference. With at least three eligible frames, "
        "selection uses max(3, min(cap, floor(eligible_count/3))); otherwise a single frame. "
        "This is not the number of output lights."
    ),
    "localNormalizationBestReferenceSelectionMethod": (
        "Highest PSFSW, PSFSNR or star count; lowest MSTAR or median, depending on the selected metric."
    ),
    "localNormalizationMethod": "PSF flux or multiscale scale estimation; neither is GLASS mean/std.",
    "pedestal": "Subframe formula weight pedestal; not the calibration output pedestal.",
    "darkExposureTolerance": "Dark grouping and matching exposure tolerance in seconds.",
    "lightExposureTolerance": "Pre-calibration light grouping exposure tolerance in seconds.",
    "keywords": "Automation grouping syntax: NAME[ pre|post|prepost];NAME2... .",
    "pixelInterpolation": "Native StarAlignment pixel interpolation enum, not a GLASS alias.",
    "localNormalizationPsfType": (
        "WBPP choice index 0..6, explicitly mapped to native LocalNormalization PSF symbols; "
        "not a native process enum value. Index 5 is labeled Moffat beta=10 and maps to PSFType_MoffatA."
    ),
}

_FRAME_METRICS = ("FWHM", "eccentricity", "PSFSignalWeight", "median", "numberOfStars", "custom")
_TYPE_MAP = {"Boolean": "boolean", "Integer": "integer", "Real": "number", "String": "string"}


def _catalog() -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    for kind, names in _SCALAR_NAMES.items():
        for name in names.split():
            catalog[name] = {"type": kind, "scope": "global"}
    for kind, names in _INDEXED_NAMES.items():
        for base in names.split():
            for index in range(1, 5):
                spec: dict[str, Any] = {
                    "type": kind, "scope": "overscan_region" if base.startswith("overscan")
                    else "image_type", "index": index, "base_name": base,
                }
                if spec["scope"] == "image_type":
                    spec["image_type"] = next(k for k, v in IMAGE_TYPE_INDEX.items() if v == index)
                if base in _NATIVE_INTEGRATION_ENUMS:
                    values = _NATIVE_INTEGRATION_ENUMS[base]
                    spec.update(
                        enum=list(values.values()),
                        enum_labels={value: name for name, value in values.items()},
                        native_enum_symbols=list(values), verified_enum_values=dict(values),
                        enum_validation="verified_native_values",
                        enum_provenance=deepcopy(_NATIVE_ENUM_PROVENANCE),
                        value_representation="native_process_enum",
                    )
                if base == "rejection":
                    spec.update({
                        "description": (
                            "Native ImageIntegration rejection enum or 999 for Auto. "
                            "The automation help's 0..5 list is a UI ordering, not this enum."
                        ),
                    })
                catalog[f"{base}_{index}"] = spec
    for metric in _FRAME_METRICS:
        for suffix, kind in (("enabled", "boolean"), ("value", "number"), ("compareMode", "integer")):
            spec = {"type": kind, "scope": "frame_selection", "metric": metric}
            if suffix == "compareMode":
                spec.update(enum=[0, 1], enum_labels={0: "LessThan", 1: "GreaterThan"})
            catalog[f"frameSelection.{metric}.{suffix}"] = spec
    catalog["frameSelection.custom.formula"] = {"type": "string", "scope": "frame_selection"}
    for name, spec in catalog.items():
        spec["wbpp_support"] = "audited_transport"
        spec["glass_support"] = "unsupported"
        if name in _DESCRIPTIONS:
            spec["description"] = _DESCRIPTIONS[name]
        if name in _ENUMS:
            spec.update(enum=list(_ENUMS[name]), enum_labels=_ENUMS[name])
    catalog["localNormalization"].update(
        glass_support="disabled_only", glass_values=[False], glass_option="local_normalization",
    )
    for name, option in (
        ("darkExposureTolerance", "dark_exposure_tolerance_s"),
        ("lightExposureTolerance", "light_exposure_tolerance_s"),
    ):
        catalog[name].update(
            glass_support="conditional", glass_option=option, minimum=0,
            requires_grouping_profile="wbpp-3.1.2",
        )
    catalog["localNormalizationPsfType"].update(
        value_representation="wbpp_choice_index",
        process_symbols_by_value=deepcopy(_LN_PSF_SYMBOLS),
    )
    catalog["pixelInterpolation"].update(
        enum_validation="verified_native_values", value_representation="native_process_enum",
        verified_enum_values={"StarAlignment." + label: value for value, label in _ENUMS["pixelInterpolation"].items()},
        enum_provenance={"pixinsight_version": PIXINSIGHT_VERSION, "pixinsight_build": PIXINSIGHT_BUILD,
                         "wbpp_version": WBPP_VERSION, "method": "runtime_process_enum_query",
                         "evidence": "native_probes/independent_detector_edges_v1/native_report.json",
                         "evidence_sha256": "d1decd72f23dd1ed69c8053d78234a9000197e39daf95e67ebc46f30b3ad818b"},
    )
    catalog["localNormalizationGridSize"]["effective_scale"] = {
        "reference_pre_normalization": "min(reference_width, reference_height) / grid_size",
        "light_normalization": "min(reference_width, reference_height) / grid_size",
        "process_integer_coercion": "native process assignment; inspect exported effective scale",
    }
    return catalog


def parameter_catalog() -> dict[str, Any]:
    """Return audited metadata; this deliberately is not a claim of full UI coverage."""
    return deepcopy({
        "catalog_version": CATALOG_VERSION,
        "pixinsight_version": PIXINSIGHT_VERSION,
        "pixinsight_build": PIXINSIGHT_BUILD,
        "wbpp_version": WBPP_VERSION,
        "coverage": "audited_automation_subset",
        "wbpp_equivalence": "not_certified",
        "image_type_index": IMAGE_TYPE_INDEX,
        "parameters": _catalog(),
        "excluded_scopes": ["per_group_overrides", "saved_execution_cache", "process_icon_payloads"],
        "defaults": "not_injected; require explicit reproducibility settings",
    })


def _check_target(target: str) -> None:
    if target not in ("wbpp", "glass"):
        raise WBPPParameterError("invalid_target", "target must be wbpp or glass.")


def parameter_schema(*, target: str = "wbpp") -> dict[str, Any]:
    """Return JSON Schema using identical native names for both targets."""
    _check_target(target)
    properties = {}
    for name, spec in _catalog().items():
        if target == "glass" and spec["glass_support"] == "unsupported":
            continue
        prop: dict[str, Any] = {"type": spec["type"]}
        if spec["type"] == "integer":
            prop.update(minimum=-(2**53 - 1), maximum=2**53 - 1)
        if "description" in spec:
            prop["description"] = spec["description"]
        if "enum" in spec:
            prop["enum"] = spec["enum"]
        if "minimum" in spec:
            prop["minimum"] = spec["minimum"]
        if target == "glass" and "glass_values" in spec:
            prop["enum"] = spec["glass_values"]
        prop["x-wbpp"] = deepcopy(spec)
        properties[name] = prop
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"WBPP {WBPP_VERSION} shared parameters ({target})",
        "type": "object", "additionalProperties": False, "properties": properties,
        "x-coverage": "audited_automation_subset",
        "x-wbpp-equivalence": "not_certified",
    }


def validate_parameters(
    parameters: Mapping[str, Any], *, target: str = "wbpp", grouping_profile: str | None = None,
) -> dict[str, Any]:
    """Validate names/types/verified enums, without defaults, I/O, or execution.

    Numeric process enums not yet resolved are type-checked only. The catalog
    identifies these limitations; this is not full PixInsight diagnostic validation.
    """
    _check_target(target)
    if not isinstance(parameters, Mapping) or any(not isinstance(k, str) for k in parameters):
        raise WBPPParameterError("invalid_parameters", "parameters must be an object with string keys.")
    catalog = _catalog()
    unknown = sorted(set(parameters) - set(catalog))
    if unknown:
        raise WBPPParameterError("unknown_parameter", f"Unaudited or unknown WBPP parameters: {unknown}")
    result = {}
    for name, value in parameters.items():
        spec = catalog[name]
        kind = spec["type"]
        valid = (
            (kind == "boolean" and type(value) is bool)
            or (kind == "integer" and type(value) is int and abs(value) <= 2**53 - 1)
            or (kind == "number" and type(value) in (int, float) and _finite(value))
            or (kind == "string" and isinstance(value, str) and "\x00" not in value)
        )
        if not valid:
            raise WBPPParameterError("invalid_parameter", f"{name} must be a finite JSON {kind}.")
        if "enum" in spec and value not in spec["enum"]:
            raise WBPPParameterError("invalid_parameter", f"{name} must be one of {spec['enum']}.")
        if "minimum" in spec and value < spec["minimum"]:
            raise WBPPParameterError("invalid_parameter", f"{name} must be >= {spec['minimum']}.")
        if target == "glass" and (
            spec["glass_support"] == "unsupported"
            or ("glass_values" in spec and value not in spec["glass_values"])
            or ("requires_grouping_profile" in spec
                and grouping_profile != spec["requires_grouping_profile"])
        ):
            condition = (
                f" Required grouping_profile={spec['requires_grouping_profile']!r}."
                if "requires_grouping_profile" in spec else ""
            )
            raise WBPPParameterError(
                "unsupported_parameter",
                f"GLASS cannot faithfully apply {name}={value!r}; no approximate fallback is allowed."
                + condition,
            )
        result[name] = value
    return result


def _finite(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def glass_option_overrides(
    parameters: Mapping[str, Any], *, grouping_profile: str | None = None,
) -> dict[str, Any]:
    """Translate verified controls only; caller must apply the returned options."""
    validated = validate_parameters(parameters, target="glass", grouping_profile=grouping_profile)
    catalog = _catalog()
    return {catalog[name]["glass_option"]: value for name, value in validated.items()}


def _transport_string(value: str, name: str) -> str:
    # PI's -r argument uses commas, and WBPP calls split('=') without escaping.
    # Reject ambiguous strings rather than promise a quoting rule it lacks.
    if any(char in value for char in (",", "=", "\x00", "\r", "\n")):
        raise WBPPParameterError(
            "unrepresentable_argument", f"{name} contains an unescaped WBPP argument delimiter.",
        )
    return value


def build_wbpp_arguments(
    parameters: Mapping[str, Any], *, files: Sequence[str] = (),
    directories: Sequence[str] = (), load_only: bool = False,
) -> list[str]:
    """Build Runtime.jsArguments tokens, not a shell command or executable argv.

    The caller must choose the script/executable and process lifetime. File/dir
    tokens may repeat; frame classification is WBPP's metadata-based behavior.
    This function neither touches paths nor launches PixInsight.
    """
    validated = validate_parameters(parameters)
    if type(load_only) is not bool:
        raise WBPPParameterError("invalid_parameter", "load_only must be boolean.")
    arguments = ["automationMode=true"]
    for name in sorted(validated):
        value = validated[name]
        text = str(value).lower() if type(value) is bool else str(value)
        arguments.append(f"{name}={_transport_string(text, name)}")
    for name, paths in (("file", files), ("dir", directories)):
        if not isinstance(paths, (list, tuple)):
            raise WBPPParameterError("invalid_parameter", f"{name} paths must be a list or tuple.")
        for path in paths:
            if not isinstance(path, str) or not path.strip():
                raise WBPPParameterError("invalid_parameter", f"{name} paths must be nonempty strings.")
            arguments.append(f"{name}={_transport_string(path, name)}")
    if load_only:
        arguments.append("loadOnly")
    return arguments


def inspect_local_catalog(source_root: str | Path) -> dict[str, Any]:
    """Read an installed script directory and return names/types/hashes, not code.

    This lexical inspection is evidence for review, not an automatic allowlist
    update. It excludes dynamic aliases, conditional semantics, and UI controls.
    Source changes require review before adding supported external parameters.
    """
    root = Path(source_root)
    names = (
        "BPP-Automation.js", "BPP-ParametersManager.js", "BPP-Global.js", "BPP-FrameGroup.js",
        "BPP-Processing.js", "BPP-Operations.js", "BPP-GUI.js", "BPP-SubframeAnalyzer.js",
    )
    sources = {}
    provenance = {}
    for name in names:
        raw = (root / name).read_bytes()
        sources[name] = raw.decode("utf-8-sig")
        provenance[name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    manager = sources["BPP-ParametersManager.js"].split("   exportParameters(", 1)[0]
    observed = {}
    for match in re.finditer(r'P\.get(Boolean|Integer|Real|String)\(\s*"([A-Za-z][A-Za-z0-9]+)"\s*\)', manager):
        kind, name = match.groups()
        observed[name] = {"type": _TYPE_MAP[kind], "line": manager.count("\n", 0, match.start()) + 1}
    automation = sources["BPP-Automation.js"]
    indexed = re.search(r"var AUTOMATION_INDEXED_PARAMS\s*=\s*\[(.*?)\];", automation, re.S)
    if indexed is None:
        raise WBPPParameterError("source_layout_changed", "Indexed parameter declaration not found.")
    observed_indexed = {
        name: _TYPE_MAP[kind]
        for name, kind in re.findall(r'\[\s*"(\w+)"\s*,\s*"(Boolean|Integer|Real)"\s*\]', indexed[1])
    }
    version = re.search(r"WeightedBatchPreprocessing script version ([\d.]+)", automation)
    return {
        "source_root": str(root.resolve()), "source_files": provenance,
        "observed_wbpp_version": version[1] if version else None,
        "literal_getters": observed, "indexed_bases": observed_indexed,
        "coverage": "lexical_evidence_only_not_full_UI_or_semantic_validation",
    }
