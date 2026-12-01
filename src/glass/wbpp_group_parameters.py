"""Bounded WBPP 3.1.2 PRE-group calibration parameter transport.

These are FrameGroup properties, not aliases of WBPP automation globals.
Validation/resolution does not execute PixInsight or claim that an adapter has
applied the values. Native execution must report and verify applied properties.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any


class WBPPGroupParameterError(ValueError):
    """An unknown, ambiguous, or unsupported group calibration request."""

    def __init__(self, message: str, code: str = "invalid_group_parameter") -> None:
        self.code = code
        super().__init__(message)


_COMMON = (3, 4)  # Native ImageType.Flat, ImageType.Light.
_LIGHT = (4,)
_PARAMETERS = {
    "optimizeMasterDark": {"type": "boolean", "default": False, "image_types": _COMMON,
                           "native_process_parameter": "ImageCalibration.optimizeDarks"},
    "forceNoDark": {"type": "boolean", "default": False, "image_types": _COMMON,
                    "native_process_parameter": "calibrationMatcher master-dark selection"},
    "forceNoFlat": {"type": "boolean", "default": False, "image_types": _LIGHT,
                    "native_process_parameter": "calibrationMatcher master-flat selection"},
    "overrideDark": {"type": "group_reference", "default": None, "image_types": _COMMON,
                     "reference_image_type": 2},
    "overrideFlat": {"type": "group_reference", "default": None, "image_types": _LIGHT,
                     "reference_image_type": 3},
    "lightOutputPedestalMode": {"type": "integer", "default": 1, "image_types": _LIGHT,
                                "minimum": 0, "maximum": 1,
                                "enum_names": {0: "OutputPedestal_Literal", 1: "OutputPedestal_Auto"},
                                "native_process_parameter": "ImageCalibration.outputPedestalMode"},
    "lightOutputPedestal": {"type": "integer", "default": 0, "image_types": _LIGHT,
                            "minimum": 0, "maximum": 999, "units": "16-bit DN",
                            "native_process_parameter": "ImageCalibration.outputPedestal"},
    "lightOutputPedestalLimit": {"type": "number", "default": 0.0001, "image_types": _LIGHT,
                                 "minimum": 0, "maximum": 0.01,
                                 "native_process_parameter": "ImageCalibration.autoPedestalLimit"},
    "ccData.enabled": {"type": "boolean", "default": True, "image_types": _LIGHT,
                       "native_process_parameter": "ImageCalibration.cosmeticCorrectionHigh"},
    "ccData.highSigma": {"type": "integer", "default": 10, "image_types": _LIGHT,
                         "minimum": 1, "maximum": 100,
                         "native_process_parameter": "ImageCalibration.cosmeticHighSigma"},
    "ccData.CCTemplate": {"type": "empty_template", "default": "", "image_types": _LIGHT,
                          "native_process_parameter": "separate CosmeticCorrection operation"},
}
_SELECTOR_FIELDS = {"image_type", "group_id", "filter", "binning", "exposure_s",
                    "width", "height", "source_path", "has_master"}
_POST_PARAMETERS = {
    "frameFilterConfig": {"type": "frame_filter_config", "default": None},
    "fastIntegrationData.enabled": {"type": "boolean", "default": False},
    "fastIntegrationData.manuallyChanged": {"type": "boolean", "default": False},
    "fastIntegrationData.saveRegisteredImages": {"type": "boolean", "default": False},
    "fastIntegrationData.weightingScheme": {"type": "integer", "default": 0, "minimum": 0, "maximum": 2,
                                            "enum_names": {0: "NONE", 1: "PSFSNR", 2: "RESOLUTION"}},
    "drizzleData.enabled": {"type": "boolean", "default": False},
    "drizzleData.fast": {"type": "boolean", "default": True},
    "drizzleData.scale": {"type": "integer", "default": 1, "minimum": 1, "maximum": 4},
    "drizzleData.dropShrink": {"type": "number", "default": 0.9, "minimum": 0, "maximum": 1},
    "drizzleData.function": {"type": "integer", "default": 0, "minimum": 0, "maximum": 8,
                              "enum_names": {0: "Square", 1: "Circular", 2: "Gaussian", 3: "Variable10",
                                             4: "Variable15", 5: "Variable30", 6: "Variable40",
                                             7: "Variable50", 8: "Variable60"}},
    "drizzleData.gridSize": {"type": "integer", "default": 16, "minimum": 4, "maximum": 100,
                              "native_effective_value": 16,
                              "description": "Stored GUI value; WBPP does not assign kernelGridSize, so its native effective value is 16."},
}


def _parameter_specs(target: str = "native") -> dict[str, Any]:
    if target not in ("native", "independent"):
        _fail("group parameter target must be native or independent")
    specifications = deepcopy(_PARAMETERS)
    if target == "independent":
        for spec in specifications.values():
            spec["group_modes"] = (1,)
        specifications["ccData.CCTemplate"]["type"] = "template_id"
        specifications["ccData.CCTemplate"]["binding"] = "request.process_templates identifier"
        for name, spec in _POST_PARAMETERS.items():
            specifications[name] = {**deepcopy(spec), "image_types": _LIGHT, "group_modes": (2,),
                                    "native_process_parameter": name}
    return specifications


def group_parameter_catalog(*, target: str = "native") -> dict[str, Any]:
    """Return native names, GUI ranges, defaults and deliberate scope limits."""
    return {"schema_version": 1, "baseline": {"wbpp": "3.1.2", "pixinsight": "1.9.5",
                                               "pixinsight_build": 1706},
            "scope": ("PRE calibration and Light POST integration groups; GroupingMode.PRE=1, POST=2"
                      if target == "independent" else "PRE calibration groups; native GroupingMode.PRE=1"),
            "selector_fields": sorted(_SELECTOR_FIELDS | ({"mode"} if target == "independent" else set())),
            "parameters": _parameter_specs(target),
            "limitations": [
                ("Nonempty CCTemplate binds an explicit request.process_templates identifier."
                 if target == "independent" else
                 "Nonempty CCTemplate needs explicit native process-icon import; not supported here."),
                "Global pedestal is a subframe-weight formula term, not calibration pedestal.",
                "Flat-dark is a dark-group assignment to a Flat PRE group, not a separate image type.",
                "Reapply lightOutputPedestalLimit after rebuild: native group cache omits it.",
                "Apply before pipeline construction, verify native resolved values before execution.",
            ],
            "sources": ["BPP-FrameGroup.js:179-226,965-1048",
                        "BPP-GUI.js:1137-1206,1374-1447,1550-1617",
                        "BPP-Processing.js:1928-1959", "BPP-CalibrationMatcher.js:118-153",
                        "BPP-FrameGroupsManager.js:340-392"]}


def group_override_schema(*, target: str = "native") -> dict[str, Any]:
    """Strict JSON Schema for the top-level group_overrides request field."""
    def selector(types, allow_mode=False):
        schema = {"type": "object", "additionalProperties": False, "required": ["image_type"],
                "properties": {
                    "image_type": {"type": "integer", "enum": list(types)},
                    "group_id": {"type": "string", "minLength": 1},
                    "filter": {"type": "string"},
                    "binning": {"type": "integer", "minimum": 1, "maximum": 2**31 - 1},
                    "width": {"type": "integer", "minimum": 1, "maximum": 2**31 - 1},
                    "height": {"type": "integer", "minimum": 1, "maximum": 2**31 - 1},
                    "exposure_s": {"type": "number", "minimum": 0, "maximum": 1e12},
                    "source_path": {"type": "string", "minLength": 1},
                    "has_master": {"type": "boolean"}}}
        if allow_mode:
            schema["properties"]["mode"] = {"type": "integer", "enum": [1, 2], "default": 1}
        return schema
    properties = {}
    for name, spec in _parameter_specs(target).items():
        if spec["type"] == "group_reference":
            properties[name] = {"anyOf": [{"type": "null"}, selector((spec["reference_image_type"],))]}
        elif spec["type"] == "empty_template":
            properties[name] = {"type": "string", "const": ""}
        elif spec["type"] == "template_id":
            properties[name] = {"type": "string", "description": "Explicit process_templates identifier, or empty to disable."}
        elif spec["type"] == "frame_filter_config":
            properties[name] = {"type": ["array", "null"], "maxItems": 6, "items": {
                "type": "object", "additionalProperties": False, "required": ["key", "enabled", "value", "compareMode"],
                "properties": {"key": {"enum": ["FWHM", "eccentricity", "PSFSignalWeight", "median", "numberOfStars", "custom"]},
                    "enabled": {"type": "boolean"}, "value": {"type": "number"}, "compareMode": {"enum": [0, 1]},
                    "formula": {"type": "string"}, "isCustomFormula": {"type": "boolean"}}}}
        else:
            properties[name] = {key: spec[key] for key in ("type", "minimum", "maximum") if key in spec}
        if "description" in spec:
            properties[name]["description"] = spec["description"]
        if "enum_names" in spec:
            properties[name]["enum"] = list(spec["enum_names"])
            properties[name]["x-native-enum-names"] = deepcopy(spec["enum_names"])
    return {"type": "array", "items": {"type": "object", "additionalProperties": False,
            "required": ["selector", "parameters"], "properties": {
                "selector": selector(_COMMON, target == "independent"),
                "expected_matches": {"type": "integer", "minimum": 1, "maximum": 100000, "default": 1},
                "parameters": {"type": "object", "additionalProperties": False,
                               "minProperties": 1, "properties": properties}}}}


def _fail(message: str, code: str = "invalid_group_parameter") -> None:
    raise WBPPGroupParameterError(message, code)


def _number(value: Any, name: str, low: float, high: float, integer: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{name} must be {'an integer' if integer else 'a number'}")
    if not low <= value <= high or not math.isfinite(value) or (integer and not isinstance(value, int)):
        _fail(f"{name} must be {'an integer ' if integer else ''}in [{low}, {high}]")


def _selector(value: Any, allowed_types: tuple[int, ...], *, allow_mode: bool = False) -> dict[str, Any]:
    if not isinstance(value, dict) or not value:
        _fail("selector must be a nonempty object")
    unknown = set(value) - (_SELECTOR_FIELDS | ({"mode"} if allow_mode else set()))
    if unknown:
        _fail(f"unknown selector fields: {sorted(unknown)}")
    if type(value.get("image_type")) is not int or value["image_type"] not in allowed_types:
        _fail(f"selector image_type must be one of {allowed_types}")
    if "mode" in value and (type(value["mode"]) is not int or value["mode"] not in (1, 2)):
        _fail("selector mode must be native PRE=1 or POST=2")
    if value.get("mode", 1) == 2 and value["image_type"] != 4:
        _fail("POST parameter overrides apply only to Light groups")
    for name, item in value.items():
        if name in {"group_id", "source_path", "filter"}:
            if not isinstance(item, str) or (name != "filter" and not item):
                _fail(f"selector {name} must be a {'nonempty ' if name != 'filter' else ''}string")
        elif name in {"binning", "width", "height"}:
            _number(item, name, 1, 2**31 - 1, integer=True)
        elif name == "exposure_s":
            _number(item, name, 0, 1e12)
        elif name == "has_master" and type(item) is not bool:
            _fail("selector has_master must be boolean")
    if "source_path" in value and not (PureWindowsPath(value["source_path"]).is_absolute()
                                       or PurePosixPath(value["source_path"]).is_absolute()):
        _fail("selector source_path must be absolute")
    return deepcopy(value)


def frame_filter_parameters(config):
    """Translate the original FrameGroup table to the existing filter evaluator."""
    from glass.engine.wbpp_frame_selection import validate_parameters

    if config is None:
        return {}
    allowed = {"FWHM", "eccentricity", "PSFSignalWeight", "median", "numberOfStars", "custom"}
    if not isinstance(config, list) or len(config) > len(allowed):
        _fail("frameFilterConfig must be a list of distinct frame metrics")
    values = {}
    for row in config:
        if not isinstance(row, dict) or set(row) - {"key", "enabled", "value", "compareMode", "formula", "isCustomFormula"}:
            _fail("Unknown frameFilterConfig row fields")
        metric = row.get("key")
        if not isinstance(metric, str) or metric not in allowed or not {"enabled", "value", "compareMode"} <= row.keys():
            _fail("frameFilterConfig requires distinct metrics with enabled, value and compareMode")
        allowed.remove(metric)
        for field in ("enabled", "value", "compareMode"):
            values[f"frameSelection.{metric}.{field}"] = row[field]
        if metric == "custom":
            values["frameSelection.custom.formula"] = row.get("formula", "")
    try:
        validate_parameters(values)
    except ValueError as error:
        _fail(str(error))
    return values


def validate_group_overrides(value: Any, *, target: str = "native") -> list[dict[str, Any]]:
    """Validate a JSON list without changing native names or coercing values.

    Each item contains selector, parameters and an optional expected_matches
    (default 1). CC properties use their exact dotted native property paths.
    References use selectors and resolve to real FrameGroup objects at runtime.
    """
    if value is None:
        return []
    specifications = _parameter_specs(target)
    if not isinstance(value, list):
        _fail("group_overrides must be a list")
    output = []
    for index, item in enumerate(value):
        if not isinstance(item, dict) or set(item) - {"selector", "parameters", "expected_matches"}:
            _fail(f"group_overrides[{index}] has unknown fields or is not an object")
        selector = _selector(item.get("selector"), _COMMON, allow_mode=target == "independent")
        count = item.get("expected_matches", 1)
        _number(count, "expected_matches", 1, 100000, integer=True)
        parameters = item.get("parameters")
        if not isinstance(parameters, dict) or not parameters:
            _fail("parameters must be a nonempty object")
        normalized = {}
        for name, val in parameters.items():
            if name not in specifications:
                _fail(f"unknown native group parameter: {name}", "unsupported_group_parameter")
            spec = specifications[name]
            if selector["image_type"] not in spec["image_types"]:
                _fail(f"{name} is not a GUI calibration control for image_type={selector['image_type']}")
            if selector.get("mode", 1) not in spec.get("group_modes", (1,)):
                _fail(f"{name} cannot be applied in selector mode={selector.get('mode', 1)}")
            kind = spec["type"]
            if kind == "boolean" and type(val) is not bool:
                _fail(f"{name} must be boolean")
            if kind in {"integer", "number"}:
                _number(val, name, spec["minimum"], spec["maximum"], kind == "integer")
            if kind == "group_reference" and val is not None:
                val = _selector(val, (spec["reference_image_type"],))
            if kind == "empty_template" and val != "":
                _fail("nonempty ccData.CCTemplate requires explicit native process-icon import",
                      "unsupported_group_parameter")
            if kind == "template_id" and (not isinstance(val, str) or "\x00" in val):
                _fail("ccData.CCTemplate must be a process_templates identifier")
            if kind == "frame_filter_config":
                frame_filter_parameters(val)
            normalized[name] = deepcopy(val)
        if normalized.get("forceNoDark") is True:
            if normalized.get("optimizeMasterDark") is True or normalized.get("overrideDark") is not None:
                _fail("forceNoDark=true conflicts with optimization or explicit dark assignment")
            # Same dependent control update as the native GUI Dark checkbox.
            normalized["optimizeMasterDark"] = False
        if normalized.get("forceNoFlat") is True and normalized.get("overrideFlat") is not None:
            _fail("forceNoFlat=true conflicts with explicit flat assignment")
        if target == "independent" and normalized.get("ccData.CCTemplate"):
            if normalized.get("ccData.enabled") is True:
                _fail("A separate CosmeticCorrection template conflicts with built-in IC cosmetic correction")
            normalized["ccData.enabled"] = False
        output.append({"selector": selector, "parameters": normalized, "expected_matches": count})
    return output


def _path_key(value: str) -> str:
    return value.replace("\\", "/").casefold()


def _matches(selector: dict, group: dict) -> bool:
    if group.get("mode") != selector.get("mode", 1):
        return False
    for key, expected in selector.items():
        if key == "group_id":
            actual = group.get("id")
        elif key in {"width", "height"}:
            actual = group.get("size", {}).get(key)
        elif key == "source_path":
            frames = group.get("source_frames", group.get("all_frames", []))
            if not any(_path_key(row["source_path"]) == _path_key(expected) for row in frames):
                return False
            continue
        else:
            actual = group.get(key)
        if actual != expected:
            return False
    return True


def resolve_group_overrides(value: Any, groups: list[dict[str, Any]], *, target: str = "native") -> list[dict[str, Any]]:
    """Resolve against native pre-execution group descriptors, without mutation.

    Unknown/unmatched/ambiguous selections and overlapping writes are errors.
    Output is suitable for verification/planning; native JS must resolve each
    reference group ID to the actual object, not assign the ID as a string.
    """
    overrides = validate_group_overrides(value, target=target)
    specifications = _parameter_specs(target)
    output = []
    written: set[tuple[str, str]] = set()
    for index, item in enumerate(overrides):
        selected = [g for g in groups if _matches(item["selector"], g)]
        if len(selected) != item["expected_matches"]:
            mode_name = "POST" if item["selector"].get("mode", 1) == 2 else "PRE"
            _fail(f"override {index} matched {len(selected)} {mode_name} groups; expected {item['expected_matches']}")
        for group in selected:
            if group.get("has_master"):
                _fail("calibration overrides cannot target an already-master group")
            parameters = deepcopy(item["parameters"])
            for name, val in list(parameters.items()):
                if (group["id"], name) in written:
                    _fail(f"overlapping overrides for {group['id']}.{name}")
                written.add((group["id"], name))
                if specifications[name]["type"] != "group_reference" or val is None:
                    continue
                refs = [g for g in groups if _matches(val, g)]
                if len(refs) != 1:
                    _fail(f"{name} matched {len(refs)} reference PRE groups; expected 1")
                reference = refs[0]
                if reference.get("binning") != group.get("binning") or reference.get("size") != group.get("size"):
                    _fail(f"{name} reference must have matching binning and image size")
                if name == "overrideFlat" and reference.get("is_cfa") != group.get("is_cfa"):
                    _fail("overrideFlat reference must have matching CFA status")
                parameters[name] = {"group_id": reference["id"]}
            output.append({"override_index": index, "group_id": group["id"], "parameters": parameters})
    return output


def verify_group_overrides(value: Any, manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify requested fields against native snapshots captured before execution.

    Empty requests preserve the previous native adapter contract. For nonempty
    requests, require the exact intended bindings and final input-group values.
    """
    requests = validate_group_overrides(value)
    if not requests:
        return {"verified": True, "applied_group_count": 0, "applied_parameter_count": 0}
    evidence = manifest.get("group_override_evidence")
    if not isinstance(evidence, dict) or evidence.get("requested") != requests:
        _fail("native manifest lacks matching group override request evidence")
    expected = resolve_group_overrides(requests, evidence.get("before_groups", []))
    actual = evidence.get("applied")
    if not isinstance(actual, list) or len(actual) != len(expected):
        _fail("native group override binding count differs from request")
    groups = {g["id"]: g for g in manifest.get("input_groups", [])}
    count = 0
    for wanted, observed in zip(expected, actual):
        for key in ("override_index", "group_id", "parameters"):
            if wanted[key] != observed.get(key):
                _fail(f"native group override binding {key} differs from request")
        group = groups.get(wanted["group_id"], {})
        snapshot = group.get("calibration_parameters", {})
        for name, val in wanted["parameters"].items():
            if name not in snapshot or snapshot[name] != val or observed.get("after", {}).get(name) != val:
                _fail(f"native group override was not retained: {wanted['group_id']}.{name}")
            count += 1
    return {"verified": True, "applied_group_count": len(expected), "applied_parameter_count": count}
