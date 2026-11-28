"""Independent WBPP 3.1.2 frame-level selection and reference policies.

Only frame metadata is processed here. Pixel measurements must already have
been produced by the independent image measurement pipeline. No native cache,
PixInsight process, or image file is read by this module.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import io
import math
import re
import statistics
import struct
from typing import Any


DEFAULT_PARAMETERS = {
    "subframesWeightsMethod": 0,
    "subframeWeightingEnabled": True,
    "minWeight": 0.05,
    "integrate": True,
    "frameSelectionEnabled": False,
    "frameSelectionInteractive": True,
    "frameSelectionDefaultConfig": [],
    "subframeWeightingPreset": 1,
    "FWHMWeight": 5,
    "eccentricityWeight": 10,
    "SNRWeight": 20,
    "starsWeight": 0,
    "PSFSignalWeight": 0,
    "PSFSNRWeight": 0,
    "pedestal": 65,
    "localNormalizationBestReferenceSelectionMethod": 0,
    "localNormalizationReferenceFrameGenerationMethod": 1,
    "localNormalizationMaxIntegratedFrames": 20,
    "localNormalizationInteractiveMode": False,
    "reuseLastLNReferenceFrames": False,
    "bestFrameReferenceMethod": 1,
    "bestFrameReferenceKeyword": "",
    "referenceImage": "",
    "reuseLastReferenceFrames": False,
}
_WEIGHT_METRICS = {0: "PSFSignalWeight", 1: "PSFSNR", 3: "SNR", 4: "imageWeight"}
_FILTER_METRICS = {"FWHM", "eccentricity", "PSFSignalWeight", "median", "numberOfStars", "custom"}
_FORMULA_TERMS = (
    ("FWHM", "FWHMWeight", True),
    ("eccentricity", "eccentricityWeight", True),
    ("SNR", "SNRWeight", False),
    ("numberOfStars", "starsWeight", False),
    ("PSFSignalWeight", "PSFSignalWeight", False),
    ("PSFSNR", "PSFSNRWeight", False),
)
_FORMULA_VARIABLES = {"fwhm": "FWHM", "eccentricity": "eccentricity", "snr": "SNR",
                      "psfsignalweight": "PSFSignalWeight", "median": "median",
                      "stars": "numberOfStars"}
_FLAT_FILTER_PARAMETERS = {
    f"frameSelection.{key}.{field}" for key in _FILTER_METRICS
    for field in ("enabled", "value", "compareMode", *(("formula",) if key == "custom" else ()))
}
PARAMETER_NAMES = frozenset(DEFAULT_PARAMETERS) | _FLAT_FILTER_PARAMETERS


def weighting_preset_parameters(preset: int) -> dict:
    """Return the coefficient changes made by a WBPP GUI preset selection.

    Loading ``subframeWeightingPreset`` alone does not apply these coefficients
    in the native parameter importer either. This explicit helper represents the
    GUI event, while normal parameter imports preserve all supplied coefficients.
    """
    if isinstance(preset, bool) or not isinstance(preset, int) or not 0 <= preset <= 6:
        raise ValueError("subframeWeightingPreset must be an integer in [0, 6]")
    if preset == 0:
        return {"subframeWeightingPreset": 0}
    coefficients = ((5, 10, 20, 0, 0, 0, 65), (20, 15, 25, 0, 0, 0, 40),
                    (35, 35, 20, 0, 0, 0, 10), (0, 0, 0, 40, 0, 0, 60),
                    (0, 0, 0, 0, 100, 0, 0), (0, 0, 0, 0, 0, 100, 0))[preset - 1]
    names = ("FWHMWeight", "eccentricityWeight", "SNRWeight", "starsWeight",
             "PSFSignalWeight", "PSFSNRWeight", "pedestal")
    return {"subframeWeightingPreset": preset, **dict(zip(names, coefficients))}


_UNDEFINED = object()
_MATH_CONSTANTS = {"E": math.e, "PI": math.pi, "LN2": math.log(2), "LN10": math.log(10),
                   "LOG2E": math.log2(math.e), "LOG10E": math.log10(math.e),
                   "SQRT1_2": math.sqrt(0.5), "SQRT2": math.sqrt(2)}
_MATH_FUNCTIONS = frozenset((
    "abs", "acos", "acosh", "asin", "asinh", "atan", "atanh", "atan2", "cbrt", "ceil",
    "clz32", "cos", "cosh", "exp", "expm1", "floor", "fround", "hypot", "imul", "log",
    "log10", "log1p", "log2", "max", "min", "pow", "round", "sign", "sin", "sinh",
    "sqrt", "tan", "tanh", "trunc",
))
_TOKEN = re.compile(
    r"\s+|/\*[^*]*\*+(?:[^/*][^*]*\*+)*/|//[^\r\n]*|"
    r"0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO][0-7]+|"
    r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|"
    r"[A-Za-z_$][A-Za-z0-9_$]*|===|!==|>>>|\*\*|&&|\|\||\?\?|==|!=|<=|>=|<<|>>|"
    r"[()+\-*/%!,?:.~<>&|^]"
)
_PRECEDENCE = {",": 1, "??": 3, "||": 3, "&&": 4, "|": 5, "^": 6, "&": 7,
               "==": 8, "!=": 8, "===": 8, "!==": 8,
               "<": 9, "<=": 9, ">": 9, ">=": 9,
               "<<": 10, ">>": 10, ">>>": 10, "+": 11, "-": 11,
               "*": 12, "/": 12, "%": 12, "**": 14}


def _js_number(value: Any) -> float:
    if value is _UNDEFINED:
        return math.nan
    return 0.0 if value is None else float(value)


def _js_truth(value: Any) -> bool:
    if value is None or value is _UNDEFINED:
        return False
    number = float(value)
    return number != 0 and not math.isnan(number)


def _js_uint32(value: Any) -> int:
    value = _js_number(value)
    return math.trunc(value) % (1 << 32) if math.isfinite(value) else 0


def _js_int32(value: Any) -> int:
    unsigned = _js_uint32(value)
    return unsigned - (1 << 32) if unsigned >= (1 << 31) else unsigned


def _js_divide(a: float, b: float) -> float:
    if b == 0:
        if a == 0 or math.isnan(a):
            return math.nan
        return math.copysign(math.inf, math.copysign(1, a) * math.copysign(1, b))
    return a / b


def _js_power(a: float, b: float) -> float:
    if b == 0:
        return 1.0
    if math.isnan(a) or math.isnan(b) or (abs(a) == 1 and math.isinf(b)):
        return math.nan
    if a == 0 and b < 0:
        negative = math.copysign(1, a) < 0 and math.isfinite(b) and b.is_integer() and int(b) % 2
        return -math.inf if negative else math.inf
    try:
        return math.pow(a, b)
    except ValueError:
        return math.nan
    except OverflowError:
        negative = a < 0 and math.isfinite(b) and b.is_integer() and int(b) % 2
        return -math.inf if negative else math.inf


def _js_math(name: str, values: list[Any]) -> float | bool:
    args = [_js_number(value) for value in values]
    if name in ("isFinite", "isNaN"):
        x = args[0] if args else math.nan
        return math.isfinite(x) if name == "isFinite" else math.isnan(x)
    if name == "hypot":
        return math.hypot(*args)
    if name in ("min", "max"):
        if any(math.isnan(value) for value in args):
            return math.nan
        if not args:
            return math.inf if name == "min" else -math.inf
        result = min(args) if name == "min" else max(args)
        if result == 0:
            signs = [math.copysign(1, value) for value in args if value == 0]
            return math.copysign(0.0, min(signs) if name == "min" else max(signs))
        return result
    x = args[0] if args else math.nan
    y = args[1] if len(args) > 1 else math.nan
    if name == "pow":
        return _js_power(x, y)
    if name == "imul":
        return float(_js_int32((_js_uint32(x) * _js_uint32(y)) & 0xffffffff))
    if name == "clz32":
        return float(32 - _js_uint32(x).bit_length())
    if name == "atan2":
        return math.atan2(x, y)
    if name == "sign":
        return x if x == 0 or math.isnan(x) else math.copysign(1, x)
    if name == "fround":
        try:
            return struct.unpack("<f", struct.pack("<f", x))[0]
        except OverflowError:
            return math.copysign(math.inf, x)
    if name in ("ceil", "floor", "round", "trunc"):
        if not math.isfinite(x) or x == 0:
            return x
        if name == "round":
            # Adding .5 first is wrong for the largest double below .5.
            lower = math.floor(x)
            result = float(lower + (1 if x - lower >= 0.5 else 0))
        else:
            result = float(getattr(math, name)(x))
        return math.copysign(result, x) if result == 0 else result
    if name == "abs":
        return abs(x)
    if name in ("log", "log2", "log10") and x == 0:
        return -math.inf
    if name == "log1p" and x == -1:
        return -math.inf
    if name == "atanh" and abs(x) == 1:
        return math.copysign(math.inf, x)
    try:
        return getattr(math, name)(x)
    except ValueError:
        return math.nan
    except OverflowError:
        return math.copysign(math.inf, x) if name == "sinh" else math.inf


class _Expression:
    """Bounded, side-effect-free JavaScript numeric expression parser.

    No Python/JavaScript eval, attribute lookup on user objects, arbitrary calls,
    function definitions, assignments, or filesystem access are possible.
    """

    def __init__(self, expression: str):
        if not isinstance(expression, str) or not expression.strip() or len(expression) > 16384:
            raise ValueError("Custom formula must be a nonempty expression of at most 16384 characters")
        tokens = []
        position = 0
        while position < len(expression):
            match = _TOKEN.match(expression, position)
            if not match:
                raise ValueError(f"Unsupported formula syntax at character {position}")
            token = match.group()
            position = match.end()
            if not token.isspace() and not token.startswith(("//", "/*")):
                tokens.append(token)
            if len(tokens) > 2048:
                raise ValueError("Custom formula exceeds the 2048-token limit")
        self.tokens = tokens + ["<end>"]
        self.position = 0
        try:
            self.tree = self._parse(1)
        except RecursionError:
            raise ValueError("Custom formula nesting is too deep") from None
        if self._peek() != "<end>":
            raise ValueError(f"Unexpected formula token: {self._peek()}")

    def _peek(self) -> str:
        return self.tokens[self.position]

    def _take(self, expected: str | None = None) -> str:
        token = self._peek()
        if expected is not None and token != expected:
            raise ValueError(f"Expected {expected!r} in custom formula")
        if token == "<end>":
            raise ValueError("Incomplete custom formula")
        self.position += 1
        return token

    def _parse(self, minimum: int):
        token = self._take()
        if token in ("+", "-", "!", "~"):
            left = ("unary", token, self._parse(15))
        elif token == "(":
            left = ("group", self._parse(1))
            self._take(")")
        elif token[0].isdigit() or token.startswith(".") and len(token) > 1:
            if token[:2].lower() in ("0x", "0o", "0b"):
                value = float(int(token, 0))
            else:
                if len(token) > 1 and token[0] == "0" and token[1].isdigit():
                    raise ValueError("Legacy octal literals are unsupported; use 0o notation")
                value = float(token)
            left = ("literal", value)
        elif token.lower() in _FORMULA_VARIABLES:
            left = ("variable", _FORMULA_VARIABLES[token.lower()])
        elif token in ("true", "false", "null", "undefined", "Infinity", "NaN"):
            left = ("literal", {"true": True, "false": False, "null": None,
                                "undefined": _UNDEFINED, "Infinity": math.inf, "NaN": math.nan}[token])
        elif token in ("Math", "isNaN", "isFinite"):
            if token == "Math":
                self._take(".")
                name = self._take()
                if name in _MATH_CONSTANTS:
                    left = ("literal", _MATH_CONSTANTS[name])
                    name = None
                elif name not in _MATH_FUNCTIONS:
                    raise ValueError(f"Unsupported or nondeterministic Math function: {name}")
            else:
                name = token
            if name is not None:
                self._take("(")
                arguments = []
                if self._peek() != ")":
                    while True:
                        arguments.append(self._parse(2))
                        if self._peek() != ",":
                            break
                        self._take(",")
                        if self._peek() == ")":
                            break
                self._take(")")
                left = ("call", name, arguments)
        else:
            raise ValueError(f"Unknown custom formula variable or token: {token}")
        while True:
            operator = self._peek()
            if operator == "?" and minimum <= 2:
                self._take()
                when_true = self._parse(2)
                self._take(":")
                left = ("conditional", left, when_true, self._parse(2))
                continue
            precedence = _PRECEDENCE.get(operator, 0)
            if precedence < minimum:
                return left
            self._take()
            if operator == "**" and left[0] == "unary":
                raise ValueError("JavaScript requires parentheses around a unary exponent base")
            right = self._parse(precedence if operator == "**" else precedence + 1)
            if operator in ("??", "&&", "||"):
                for child in (left, right):
                    if child[0] == "binary" and ((operator == "??" and child[1] in ("&&", "||"))
                                                 or (operator != "??" and child[1] == "??")):
                        raise ValueError("JavaScript requires parentheses when mixing ?? and &&/||")
            left = ("binary", operator, left, right)

    def evaluate(self, metrics: Mapping) -> Any:
        def visit(node):
            kind = node[0]
            if kind == "literal":
                return node[1]
            if kind == "variable":
                value = metrics.get(node[1], 0)
                if value is None:
                    return 0.0
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return 0.0 if math.isnan(float(value)) else float(value)
                raise ValueError(f"Formula metric {node[1]} must be numeric")
            if kind == "group":
                return visit(node[1])
            if kind == "call":
                return _js_math(node[1], [visit(argument) for argument in node[2]])
            if kind == "conditional":
                return visit(node[2] if _js_truth(visit(node[1])) else node[3])
            if kind == "unary":
                value = visit(node[2])
                if node[1] == "!":
                    return not _js_truth(value)
                if node[1] == "~":
                    return float(~_js_int32(value))
                return _js_number(value) if node[1] == "+" else -_js_number(value)
            operator = node[1]
            lhs = visit(node[2])
            if operator == "&&":
                return visit(node[3]) if _js_truth(lhs) else lhs
            if operator == "||":
                return lhs if _js_truth(lhs) else visit(node[3])
            if operator == "??":
                return visit(node[3]) if lhs is None or lhs is _UNDEFINED else lhs
            rhs = visit(node[3])
            if operator == ",":
                return rhs
            if operator in ("===", "!==", "==", "!="):
                if lhs is None or lhs is _UNDEFINED or rhs is None or rhs is _UNDEFINED:
                    equal = lhs is rhs or operator in ("==", "!=") and (
                        lhs in (None, _UNDEFINED) and rhs in (None, _UNDEFINED))
                elif operator in ("===", "!==") and isinstance(lhs, bool) != isinstance(rhs, bool):
                    equal = False
                else:
                    equal = _js_number(lhs) == _js_number(rhs)
                return not equal if operator in ("!=", "!==") else equal
            a, b = _js_number(lhs), _js_number(rhs)
            if operator == "+":
                return a + b
            if operator == "-":
                return a - b
            if operator == "*":
                return a * b
            if operator == "/":
                return _js_divide(a, b)
            if operator == "**":
                return _js_power(a, b)
            if operator == "%":
                try:
                    return math.fmod(a, b)
                except ValueError:
                    return math.nan
            if operator == "<":
                return a < b
            if operator == "<=":
                return a <= b
            if operator == ">":
                return a > b
            if operator == ">=":
                return a >= b
            if operator in ("&", "|", "^"):
                x, y = _js_int32(a), _js_int32(b)
                return float(x & y if operator == "&" else x | y if operator == "|" else x ^ y)
            shift = _js_uint32(b) & 31
            if operator == ">>>":
                return float(_js_uint32(a) >> shift)
            if operator == ">>":
                return float(_js_int32(a) >> shift)
            return float(_js_int32((_js_uint32(a) << shift) & 0xffffffff))
        return visit(self.tree)


def evaluate_custom_formula(expression: str, metrics: Mapping) -> float | None:
    """Evaluate a deterministic numeric JS expression with WBPP variable rules.

    A boolean, null, NaN, or infinite final result becomes None, as in WBPP's
    per-frame evaluator. Unsafe/unsupported syntax is a configuration error.
    Short-circuit expressions and ternaries do not evaluate inactive branches.
    """
    result = _Expression(expression).evaluate(metrics)
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        return None
    return float(result) if math.isfinite(result) else None


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _parameters(parameters: Mapping | None) -> dict:
    if parameters is not None and not isinstance(parameters, Mapping):
        raise ValueError("parameters must be a mapping")
    supplied = dict(parameters or {})
    extra = supplied.keys() - PARAMETER_NAMES
    if extra:
        raise ValueError(f"Unsupported frame-selection parameters: {sorted(extra)}")
    result = {**DEFAULT_PARAMETERS, **supplied}
    for key, default in DEFAULT_PARAMETERS.items():
        if isinstance(default, bool) and not isinstance(result[key], bool):
            raise ValueError(f"{key} must be boolean")
    for key, low, high in (
        ("subframesWeightsMethod", 0, 4),
        ("subframeWeightingPreset", 0, 6),
        ("bestFrameReferenceMethod", 0, 2),
        ("localNormalizationBestReferenceSelectionMethod", 0, 4),
        ("localNormalizationReferenceFrameGenerationMethod", 0, 1),
        ("localNormalizationMaxIntegratedFrames", 3, 1024),
    ):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{key} must be an integer in [{low}, {high}]")
    value = _finite(result["minWeight"], "minWeight")
    if not 0 <= value <= 1:
        raise ValueError("minWeight must be in [0, 1]")
    for key in ("pedestal", *(term[1] for term in _FORMULA_TERMS)):
        if _finite(result[key], key) < 0:
            raise ValueError(f"{key} must be nonnegative")
    for key in ("referenceImage", "bestFrameReferenceKeyword"):
        if not isinstance(result[key], str):
            raise ValueError(f"{key} must be a string")
    if any(key in supplied for key in _FLAT_FILTER_PARAMETERS):
        if not isinstance(result["frameSelectionDefaultConfig"], list) or any(
                not isinstance(item, Mapping) or item.get("key") not in _FILTER_METRICS
                for item in result["frameSelectionDefaultConfig"]):
            raise ValueError("frameSelectionDefaultConfig must contain known filter objects")
        configs = {item["key"]: dict(item) for item in result["frameSelectionDefaultConfig"]}
        for key in ("FWHM", "eccentricity", "PSFSignalWeight", "median", "numberOfStars", "custom"):
            item = configs.setdefault(key, {"key": key, "enabled": False, "value": 0,
                                           "compareMode": 0 if key in ("FWHM", "eccentricity") else 1})
            for field in ("enabled", "value", "compareMode", "formula"):
                name = f"frameSelection.{key}.{field}"
                if name in supplied:
                    item[field] = supplied[name]
        result["frameSelectionDefaultConfig"] = list(configs.values())
    return result


def _rows(document: Mapping, eligible_ids: Sequence[str] | None = None) -> list[dict]:
    if not isinstance(document, Mapping) or not isinstance(document.get("rows"), list):
        raise ValueError("Expected a measurements document with rows")
    rows = []
    seen = set()
    for row in document["rows"]:
        if not isinstance(row, Mapping):
            raise ValueError("Measurement rows must be mappings")
        source_id = row.get("source_id")
        if not isinstance(source_id, str) or not source_id or source_id in seen:
            raise ValueError("Measurement source IDs must be nonempty and unique")
        if not isinstance(row.get("metrics"), Mapping):
            raise ValueError(f"Missing metrics for {source_id}")
        seen.add(source_id)
        rows.append({**row, "metrics": dict(row["metrics"])})
    if eligible_ids is None:
        return rows
    if (isinstance(eligible_ids, (str, bytes)) or not isinstance(eligible_ids, Sequence)
            or any(not isinstance(s, str) for s in eligible_ids)
            or len(set(eligible_ids)) != len(eligible_ids)):
        raise ValueError("eligible_ids must contain unique source IDs")
    by_id = {row["source_id"]: row for row in rows}
    if set(eligible_ids) - by_id.keys():
        raise ValueError("Eligible source ID has no measurement")
    return [by_id[source_id] for source_id in eligible_ids]


def _metric(row: Mapping, key: str, *, optional: bool = False) -> float | None:
    value = row["metrics"].get(key)
    if value is None and optional:
        return None
    return _finite(value, f"{row['source_id']}.{key}")


def _filters(value: Any) -> list[dict]:
    if not isinstance(value, list):
        raise ValueError("frameSelectionDefaultConfig must be a list")
    result = []
    for item in value:
        if not isinstance(item, Mapping) or not isinstance(item.get("enabled"), bool):
            raise ValueError("Each frame filter requires boolean enabled")
        extra = item.keys() - {"enabled", "key", "value", "compareMode", "formula", "isCustomFormula"}
        if extra:
            raise ValueError(f"Unknown frame-filter keys: {sorted(extra)}")
        if not item["enabled"]:
            continue
        if item.get("key") not in _FILTER_METRICS:
            raise ValueError("Unknown frame filter metric")
        if item.get("key") == "custom":
            _Expression(item.get("formula", ""))
        mode = item.get("compareMode")
        if isinstance(mode, bool) or not isinstance(mode, int) or mode not in (0, 1):
            raise ValueError("Frame filter compareMode must be 0 (<) or 1 (>)")
        result.append({**item, "value": _finite(item.get("value"), "filter threshold")})
    return result


def validate_parameters(parameters: Mapping | None = None) -> dict:
    """Validate domains and safe formulas; return resolved native control values.

    Interactive decisions are validated by execution functions, because their
    available identities are not known at this parameter-validation step.
    """
    result = _parameters(parameters)
    _filters(result["frameSelectionDefaultConfig"])
    return result


def _formula_weights(rows: list[dict], parameters: dict) -> None:
    if not rows:
        return
    ranges = {}
    for key, _, _ in _FORMULA_TERMS:
        values = [_metric(row, key) for row in rows]
        ranges[key] = (min(values), max(values))
    scores = []
    for row in rows:
        score = float(parameters["pedestal"])
        for key, coefficient, invert in _FORMULA_TERMS:
            lo, hi = ranges[key]
            value = _metric(row, key)
            if key in ("PSFSignalWeight", "PSFSNR"):
                normalized = value / hi if hi != 0 else 0.0
            elif hi == lo:
                normalized = 0.0
            else:
                normalized = (value - lo) / (hi - lo)
                if invert:
                    normalized = 1.0 - normalized
            score += normalized * parameters[coefficient]
        scores.append(_finite(score, "formula score"))
    maximum = max(scores)
    # The script substitutes 1 for a zero normalization factor.
    denominator = maximum or 1.0
    for row, score in zip(rows, scores):
        row["metrics"]["imageWeight"] = score / denominator
        row["metrics"]["formulaWeight"] = row["metrics"]["imageWeight"] * maximum


def select_frames(
    document: Mapping, *, parameters: Mapping | None = None,
    eligible_ids: Sequence[str] | None = None,
    decisions: Mapping | None = None,
) -> dict:
    """Apply WBPP metadata filters and bad-frame rejection in pipeline order.

    ``metrics`` contains SubframeSelector descriptors. ``post_group_id`` (or
    ``group_id``) identifies independent POST groups; omission means one group.
    A supplied ``failed`` or ``disabled`` flag excludes that input before these
    operations. Unknown/nonfinite controls fail instead of altering semantics.
    """
    config = _parameters(parameters)
    filters = _filters(config["frameSelectionDefaultConfig"])
    rows = _rows(document, eligible_ids)
    interactive_accepted = None
    if config["frameSelectionEnabled"] and config["frameSelectionInteractive"]:
        if not isinstance(decisions, Mapping) or set(decisions) != {"accepted_source_ids"}:
            raise ValueError("Interactive frame selection requires decisions.accepted_source_ids")
        interactive_accepted = {row["source_id"] for row in _rows(document, decisions["accepted_source_ids"])}
        if interactive_accepted - {row["source_id"] for row in rows}:
            raise ValueError("Interactive decisions contain an ineligible frame")
    elif decisions is not None:
        raise ValueError("Frame-selection decisions require enabled interactive frame selection")
    groups: dict[str, list[dict]] = {}
    outcomes = {}
    for row in rows:
        source_id = row["source_id"]
        group_id = row.get("post_group_id", row.get("group_id", "default"))
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("post_group_id must be a nonempty string")
        for flag in ("failed", "disabled", "fast_integration"):
            if flag in row and not isinstance(row[flag], bool):
                raise ValueError(f"{source_id}.{flag} must be boolean")
        reason = "measurement_failed" if row.get("failed") else (
            "disabled" if row.get("disabled") else None)
        outcomes[source_id] = {"source_id": source_id, "post_group_id": group_id,
                               "accepted": reason is None, "reason": reason,
                               "normalized_weight": None}
        if reason is None:
            groups.setdefault(group_id, []).append(row)
        elif interactive_accepted is not None and source_id in interactive_accepted:
            raise ValueError("Interactive decisions cannot accept failed or disabled input frames")
    group_audits = []
    method = config["subframesWeightsMethod"]
    for group_id, group_rows in groups.items():
        fast_modes = {row.get("fast_integration", False) for row in group_rows}
        if len(fast_modes) != 1:
            raise ValueError("A POST group must have one consistent fast_integration setting")
        fast_integration = fast_modes.pop()
        if method == 4 and config["subframeWeightingEnabled"] and not fast_integration:
            _formula_weights(group_rows, config)
        if interactive_accepted is not None:
            for row in group_rows:
                if row["source_id"] not in interactive_accepted:
                    outcomes[row["source_id"]].update(accepted=False, reason="interactive_decision")
        elif config["frameSelectionEnabled"]:
            weights = [_metric(row, "PSFSignalWeight", optional=True) for row in group_rows]
            psf_maximum = max([0.0, *(w for w in weights if w is not None)])
            custom = next((item for item in filters if item["key"] == "custom"), None)
            expression = _Expression(custom["formula"]) if custom is not None else None
            for row in group_rows:
                if expression is not None:
                    value = expression.evaluate(row["metrics"])
                    row["metrics"]["custom"] = float(value) if (
                        isinstance(value, (int, float)) and not isinstance(value, bool)
                        and math.isfinite(value)) else None
                for item in filters:
                    value = _metric(row, item["key"], optional=True)
                    if item["key"] == "PSFSignalWeight":
                        value = (value or 0.0) / psf_maximum if psf_maximum > 0 else 0.0
                    if value is None:
                        continue  # WBPP leaves missing descriptor values unfiltered.
                    passes = value < item["value"] if item["compareMode"] == 0 else value > item["value"]
                    if not passes:
                        outcomes[row["source_id"]].update(
                            accepted=False, reason=f"frame_filter:{item['key']}")
                        break
        active = [row for row in group_rows if outcomes[row["source_id"]]["accepted"]]
        run_bad_frames = config["integrate"] and method != 2 and not fast_integration
        maximum = None
        if run_bad_frames:
            key = _WEIGHT_METRICS[method]
            weights = [_metric(row, key, optional=True) for row in active]
            maximum = max([0.0, *(w for w in weights if w is not None)])
            if maximum > 0:
                for row, weight in zip(active, weights):
                    normalized = (weight or 0.0) / maximum
                    outcome = outcomes[row["source_id"]]
                    outcome["normalized_weight"] = normalized
                    if normalized < config["minWeight"]:
                        outcome.update(accepted=False, reason="below_minWeight")
        group_audits.append({"post_group_id": group_id,
                             "bad_frames_operation": run_bad_frames,
                             "maximum_weight": maximum,
                             "skip_reason": "fast_integration" if fast_integration else (
                                 "zero_maximum" if maximum == 0 else (
                                 "PSFScaleSNR" if method == 2 else (
                                     "integration_disabled" if not config["integrate"] else None)))})
    output_rows = [outcomes[row["source_id"]] for row in rows]
    return {"schema_version": 1, "kind": "wbpp_independent_frame_selection",
            "accepted_source_ids": [row["source_id"] for row in output_rows if row["accepted"]],
            "rejected_source_ids": [row["source_id"] for row in output_rows if not row["accepted"]],
            "rows": output_rows, "measurements": {"rows": rows},
            "audit": {"native_runtime_required": False, "metadata_backend": "python_float64",
                      "weight_descriptor": _WEIGHT_METRICS.get(method),
                      "minimum_weight": config["minWeight"], "groups": group_audits,
                      "comparison": "normalized_weight < minWeight rejects; equality accepts"}}


def screen_degenerate_frames(
    document: Mapping, *, weight_ratio: float = 20.0, min_eccentricity: float = 0.95,
) -> tuple[dict, list[dict]]:
    """Disable degenerate measurements before any cross-frame operation.

    A frame is degenerate when its PSFSignalWeight is at least ``weight_ratio``
    times the median over the run's frames that have one (at least three) and
    its eccentricity is at least ``min_eccentricity``: hot pixels or streaks
    fitted as stars. Such a frame alone pushes every real frame below
    minWeight. Flagged rows get ``disabled=True``, so select_frames removes them
    before weighting, minWeight and reference selection; the outcome equals
    WBPP on the remaining frames. Same rule as the website quarantine scan.
    """
    rows = list(document.get("rows", []))
    measured = [row for row in rows if not row.get("failed") and not row.get("disabled")
                and (row.get("metrics") or {}).get("PSFSignalWeight") is not None]
    if len(measured) < 3:
        return dict(document), []
    median = statistics.median(float(row["metrics"]["PSFSignalWeight"]) for row in measured)
    if not median > 0:
        return dict(document), []
    flagged = {}
    for row in measured:
        metrics = row["metrics"]
        weight = float(metrics["PSFSignalWeight"])
        if weight >= weight_ratio * median and float(metrics.get("eccentricity") or 0.0) >= min_eccentricity:
            flagged[row["source_id"]] = {
                "source_id": row["source_id"], "reason": "measurement_degenerate",
                "rule": f"PSFSignalWeight >= {weight_ratio:g}x run median and eccentricity >= {min_eccentricity:g}",
                "weight_ratio": weight / median, "run_median_weight": median, "run_frames": len(measured),
                "metrics": {key: metrics.get(key) for key in
                            ("PSFSignalWeight", "eccentricity", "FWHM", "PSFCount", "noise", "median")}}
    screened = dict(document)
    screened["rows"] = [dict(row, disabled=True) if row["source_id"] in flagged else row for row in rows]
    return screened, [flagged[row["source_id"]] for row in rows if row["source_id"] in flagged]


def weight_outlier_rescue(
    document: Mapping, selection: Mapping, *, weight_ratio: float = 20.0, minimum_frames: int = 3,
) -> tuple[dict, list[dict]]:
    """Fail-only rescue after frame selection.

    When selection keeps fewer than ``minimum_frames`` frames and every kept
    frame's PSFSignalWeight is at least ``weight_ratio`` times the run median
    (over measured frames, at least ``minimum_frames``), those few frames alone
    pushed every other frame below minWeight and the channel cannot be
    integrated. Return the document with them disabled, so frame selection can
    run again on the remaining frames, plus their records. Otherwise return the
    document unchanged and no records: a channel WBPP can integrate is never
    touched.
    """
    kept = list(selection.get("accepted_source_ids", []))
    rows = list(document.get("rows", []))
    measured = {row["source_id"]: row for row in rows if not row.get("failed")
                and (row.get("metrics") or {}).get("PSFSignalWeight") is not None}
    if not kept or len(kept) >= minimum_frames or len(measured) < minimum_frames:
        return dict(document), []
    median = statistics.median(float(row["metrics"]["PSFSignalWeight"]) for row in measured.values())
    if not median > 0 or any(sid not in measured or float(measured[sid]["metrics"]["PSFSignalWeight"]) < weight_ratio * median
                             for sid in kept):
        return dict(document), []
    records = []
    for sid in kept:
        metrics = measured[sid]["metrics"]
        records.append({"source_id": sid, "reason": "weight_outlier",
                        "rule": f"frame selection kept {len(kept)} < {minimum_frames} frames, each with PSFSignalWeight >= {weight_ratio:g}x run median",
                        "weight_ratio": float(metrics["PSFSignalWeight"]) / median, "run_median_weight": median, "run_frames": len(measured),
                        "metrics": {key: metrics.get(key) for key in
                                    ("PSFSignalWeight", "eccentricity", "FWHM", "PSFCount", "noise", "median")}})
    rescued = dict(document)
    rescued["rows"] = [dict(row, disabled=True) if row["source_id"] in kept else row for row in rows]
    return rescued, records


def select_registration_reference(
    document: Mapping, eligible_ids: Sequence[str], binning_by_id: Mapping[str, int],
    *, manual_source_id: str | None = None,
) -> str:
    """Choose the first highest-star-count frame at the lowest binning."""
    rows = _rows(document, eligible_ids)
    if not rows:
        raise ValueError("No eligible registration reference frames")
    if manual_source_id is not None:
        if manual_source_id not in {row["source_id"] for row in rows}:
            raise ValueError("Manual source reference is not eligible")
        return manual_source_id
    for row in rows:
        value = binning_by_id.get(row["source_id"])
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 256:
            raise ValueError("Every eligible frame requires binning in [1, 256]")
    minimum = min(binning_by_id[row["source_id"]] for row in rows)
    candidates = [row for row in rows if binning_by_id[row["source_id"]] == minimum]
    return max(candidates, key=lambda row: _metric(row, "numberOfStars"))["source_id"]


def _reference(value: Mapping, bindings: Mapping[str, Mapping] | None = None) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError("A reference must be an object with source_id or path")
    if value.get("valid", True) is not True:
        raise ValueError("Reference binding has not been validated")
    source_id, path = value.get("source_id"), value.get("path")
    if (source_id is None) == (path is None):
        raise ValueError("A reference requires exactly one of source_id or path")
    key = source_id if source_id is not None else path
    if not isinstance(key, str) or not key:
        raise ValueError("Reference source_id/path must be a nonempty string")
    binding = (bindings or {}).get(key)
    if binding is not None:
        if not isinstance(binding, Mapping) or binding.get("valid", True) is not True:
            raise ValueError("Resolved reference binding is invalid")
        # Manual CFA references prefer the generated green channel, then default.
        current = binding.get("current_paths", {})
        current_path = current.get("_G", current.get("default", binding.get("path")))
        result = {"source_id": binding.get("source_id", source_id)}
        if current_path:
            result["path"] = current_path
        if result.get("source_id") is None:
            result.pop("source_id", None)
        if result:
            return result
    return {"source_id": source_id} if source_id is not None else {"path": path}


def resolve_registration_references(
    document: Mapping, groups: Sequence[Mapping], *, parameters: Mapping | None = None,
    reference_bindings: Mapping[str, Mapping] | None = None,
    cached_references: Mapping[str, Mapping] | None = None,
    decision: Mapping | None = None,
) -> dict:
    """Resolve manual, global-auto, keyword-auto, and reusable group references.

    Each group supplies ``group_id``, ordered ``source_ids``, ``binning``, and
    optional ``keywords``. The runner validates external file identities and
    passes bindings; this metadata function performs no filesystem reads.
    ``decision`` follows the JSON registration_reference object contract.
    """
    config = _parameters(parameters)
    if isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence):
        raise ValueError("groups must be an ordered sequence")
    group_ids = set()
    scopes: dict[str, list[Mapping]] = {}
    mode = config["bestFrameReferenceMethod"]
    if decision is not None and not isinstance(decision, Mapping):
        raise ValueError("Registration reference decision must be an object")
    decision = dict(decision or {})
    if decision.keys() - {"source_id", "path", "by_group"}:
        raise ValueError("Unknown registration reference decision fields")
    cache = dict(cached_references or {})
    cache.update(decision.get("by_group", {}))
    manual_decision = {key: value for key, value in decision.items() if key != "by_group"}
    if manual_decision and mode != 0:
        if not config["reuseLastReferenceFrames"]:
            raise ValueError("Explicit reference decision requires manual mode or reuseLastReferenceFrames")
        for group in groups:
            cache.setdefault(group.get("group_id"), manual_decision)
    if cache and not config["reuseLastReferenceFrames"]:
        raise ValueError("Cached registration references require reuseLastReferenceFrames")
    for group in groups:
        group_id = group.get("group_id")
        if not isinstance(group_id, str) or not group_id or group_id in group_ids:
            raise ValueError("Groups require unique nonempty group_id values")
        group_ids.add(group_id)
        _rows(document, group.get("source_ids"))
        if not isinstance(group.get("source_ids"), list):
            raise ValueError("Every group requires an ordered source_ids list")
        keywords = group.get("keywords", {})
        if not isinstance(keywords, Mapping):
            raise ValueError("Group keywords must be an object")
        value = keywords.get(config["bestFrameReferenceKeyword"]) if mode == 2 else "__single__"
        scope = str(value) if value else "__undefined__"
        scopes.setdefault(scope, []).append(group)
    if cache.keys() - group_ids:
        raise ValueError("Cached reference contains an unknown group_id")
    assignments = {}
    for scope, members in scopes.items():
        reused = {}
        missing = []
        for group in members:
            group_id = group["group_id"]
            previous = cache.get(group_id)
            if config["reuseLastReferenceFrames"] and previous is not None:
                if not isinstance(previous, Mapping) or not isinstance(previous.get("valid", True), bool):
                    raise ValueError("Cached reference valid must be boolean")
                if previous.get("valid", True):
                    reused[group_id] = _reference(previous, reference_bindings)
                    assignments[group_id] = {"group_id": group_id, "reference": reused[group_id],
                                             "selection": "reused", "scope": scope}
                    continue
            missing.append(group)
        if not missing:
            continue
        if mode == 0:
            # A valid per-group cache takes precedence even when no global
            # manual reference is supplied. Resolve the fallback only if used.
            manual = manual_decision or {"path": config["referenceImage"]}
            chosen, reason = _reference(manual, reference_bindings), "manual"
        elif reused:
            chosen, reason = next(iter(reused.values())), "propagated"
        else:
            ids, bins = [], {}
            for group in members:
                for source_id in group["source_ids"]:
                    if source_id not in bins:
                        ids.append(source_id)
                        bins[source_id] = group["binning"]
            if not ids:
                for group in missing:
                    assignments[group["group_id"]] = {"group_id": group["group_id"],
                                                       "reference": None,
                                                       "selection": "failed_no_eligible_frames", "scope": scope}
                continue
            selected = select_registration_reference(document, ids, bins)
            chosen, reason = _reference({"source_id": selected}, reference_bindings), "automatic"
        for group in missing:
            assignments[group["group_id"]] = {"group_id": group["group_id"], "reference": dict(chosen),
                                              "selection": reason, "scope": scope}
    ordered = [assignments[group["group_id"]] for group in groups]
    return {"rows": ordered, "by_group": {row["group_id"]: row["reference"] for row in ordered},
            "failed_group_ids": [row["group_id"] for row in ordered if row["reference"] is None],
            "audit": {"native_runtime_required": False, "reference_mode": mode,
                      "validity_source": "caller_verified_bindings"}}


def select_ln_reference(
    document: Mapping, eligible_ids: Sequence[str], *, parameters: Mapping | None = None,
    decision: Mapping | None = None, cached_reference: Mapping | None = None,
    reference_bindings: Mapping[str, Mapping] | None = None,
) -> dict:
    """Rank successfully registered frames and select the WBPP LN reference set."""
    config = _parameters(parameters)
    rows = _rows(document, eligible_ids)
    if not rows:
        raise ValueError("No eligible LN reference frames")
    if decision is not None and not isinstance(decision, Mapping):
        raise ValueError("LN reference decision must be an object")
    if config["localNormalizationInteractiveMode"]:
        if not isinstance(decision, Mapping) or set(decision) not in ({"source_ids"}, {"paths"}):
            raise ValueError("Interactive LN requires decision.source_ids or decision.paths")
        key = next(iter(decision))
        values = decision[key]
        if (not isinstance(values, list) or not values or any(not isinstance(v, str) or not v for v in values)
                or len(set(values)) != len(values)):
            raise ValueError("LN reference decisions require ordered unique nonempty identities")
        if len(values) == 2:
            raise ValueError("WBPP interactive LN requires one reference or at least three integration inputs")
        if key == "source_ids":
            _rows(document, values)
            if set(values) - set(eligible_ids):
                raise ValueError("Interactive LN selection contains unregistered source IDs")
        references = [_reference({"source_id" if key == "source_ids" else "path": value},
                                 reference_bindings) for value in values]
        return {"metric": "interactive", "ranked_source_ids": list(eligible_ids),
                "reference_source_ids": values if key == "source_ids" else [],
                "reference_paths": values if key == "paths" else [], "references": references,
                "best_source_id": values[0] if key == "source_ids" else None,
                "reference_count": len(values), "selection": "interactive"}
    if decision is not None:
        if not config["reuseLastLNReferenceFrames"] or set(decision) not in ({"source_ids"}, {"paths"}):
            raise ValueError("Explicit LN reference decision requires interactive mode or reference reuse")
        key = next(iter(decision))
        values = decision[key]
        if not isinstance(values, list) or len(values) != 1:
            raise ValueError("A reused LN reference must identify one previously generated image")
        cached_reference = {"source_id" if key == "source_ids" else "path": values[0]}
    if cached_reference is not None:
        if not config["reuseLastLNReferenceFrames"]:
            raise ValueError("Cached LN reference requires reuseLastLNReferenceFrames")
        if not isinstance(cached_reference, Mapping) or not isinstance(cached_reference.get("valid", True), bool):
            raise ValueError("Cached LN reference valid must be boolean")
        if cached_reference.get("valid", True):
            reference = _reference(cached_reference, reference_bindings)
            return {"metric": "reused", "ranked_source_ids": list(eligible_ids),
                    "reference_source_ids": [reference["source_id"]] if "source_id" in reference else [],
                    "reference_paths": [reference["path"]] if "path" in reference else [],
                    "references": [reference], "best_source_id": reference.get("source_id"),
                    "reference_count": 1, "selection": "reused"}
    metric, descending = (("PSFSignalWeight", True), ("PSFSNR", True),
                          ("Mstar", False), ("median", False), ("numberOfStars", True))[
        config["localNormalizationBestReferenceSelectionMethod"]]
    ranked = sorted(rows, key=lambda row: _metric(row, metric), reverse=descending)
    count = 1
    original_count = sum("__integrated__" not in row for row in rows)
    if original_count >= 3 and config["localNormalizationReferenceFrameGenerationMethod"] == 1:
        count = max(3, min(config["localNormalizationMaxIntegratedFrames"], original_count // 3))
    ids = [row["source_id"] for row in ranked]
    return {"metric": metric, "ranked_source_ids": ids, "reference_source_ids": ids[:count],
            "best_source_id": ids[0], "reference_count": count}


def integration_weights_from_measurements(
    document: Mapping, eligible_ids: Sequence[str], *, weighting_enabled: bool | None = None,
    parameters: Mapping | None = None, formula_document: Mapping | None = None,
    csv_weights: Mapping[str, Any] | None = None,
) -> dict:
    """Select and normalize actual ImageIntegration weights for all WBPP modes.

    Pixel-derived modes require the corresponding actual II measurements. This
    function does not manufacture PSFScaleSNR or substitute SS SNR estimates.
    Method 4 consumes previously generated formula ``imageWeight`` values or
    explicit CSV-equivalent weights. Minimum-weight filtering belongs to II.
    """
    config = _parameters(parameters)
    if weighting_enabled is None:
        weighting_enabled = config["subframeWeightingEnabled"]
    if not isinstance(weighting_enabled, bool):
        raise ValueError("weighting_enabled must be boolean")
    rows = _rows(document, eligible_ids)
    if not rows:
        raise ValueError("No eligible integration frames")
    method = config["subframesWeightsMethod"]
    mode = ("PSFSignalWeight", "PSFSNR", "PSFScaleSNR", "SNREstimate", "CSVWeightsFile")[method]
    if csv_weights is not None and (not weighting_enabled or method != 4):
        raise ValueError("Explicit CSV weights require enabled FORMULA weighting")
    if formula_document is not None and (not weighting_enabled or method != 4):
        raise ValueError("Formula descriptors require enabled FORMULA weighting")
    channels = document.get("channels", 1)
    if isinstance(channels, bool) or not isinstance(channels, int) or channels not in (1, 3):
        raise ValueError("Integration weights require one or three channels")
    if not weighting_enabled:
        values, mode, producer = [1.0] * len(rows), "DontCare", "equal_weights"
    elif method == 4:
        if csv_weights is not None:
            if not isinstance(csv_weights, Mapping) or set(eligible_ids) - csv_weights.keys():
                raise ValueError("CSV weights require all eligible source identities")
            values = [csv_weights[source_id] for source_id in eligible_ids]
            producer = "explicit_csv_weights"
        else:
            formula_rows = _rows(formula_document or document, eligible_ids)
            values = [_metric(row, "imageWeight") for row in formula_rows]
            producer = "WBPP_custom_formula"
    else:
        values = []
        for row in rows:
            key = "SNR" if mode == "SNREstimate" and "SNREstimate" not in row["metrics"] else mode
            if key not in row["metrics"]:
                raise ValueError(f"Actual ImageIntegration {mode} weight missing for {row['source_id']}")
            values.append(row["metrics"][key])
        producer = document.get("producer", document.get("origin", "caller_supplied_II_measurements"))
    weights = []
    for row, value in zip(rows, values):
        # WBPP replicates scalar formula weights to all CFA channels.
        vector = value if isinstance(value, (list, tuple)) else [value] * channels
        if len(vector) != channels:
            raise ValueError("Weight channel count does not match the integration document")
        vector = [_finite(item, f"{row['source_id']}.weight") for item in vector]
        if min(vector) < 0:
            raise ValueError("Integration weights must be nonnegative")
        weights.append(vector)
    maximum = [max(vector[channel] for vector in weights) for channel in range(channels)]
    if min(maximum) <= 0:
        raise ValueError("Integration weights require a positive maximum in each channel")
    normalized = [[value / maximum[channel] for channel, value in enumerate(vector)] for vector in weights]
    return {"schema_version": 1, "kind": "wbpp_independent_integration_weights",
            "weight_mode": mode, "normalization": "maximum_per_channel", "channels": channels,
            "source_ids": list(eligible_ids), "producer": producer,
            "context": "ImageIntegration_registered",
            "raw_weights": [w[0] for w in weights] if channels == 1 else weights,
            "normalized_weights": [w[0] for w in normalized] if channels == 1 else normalized,
            "rows": [{"source_id": row["source_id"], "raw_weights": raw,
                      "normalized_weights": norm} for row, raw, norm in zip(rows, weights, normalized)],
            "audit": {"native_runtime_required": False,
                      "metrics_stage": document.get("measurement_stage", "caller_supplied"),
                      "maximum_weight": maximum[0] if channels == 1 else maximum,
                      "minimum_weight_filter": "deferred_to_ImageIntegration"}}


def export_csv_weights(weight_document: Mapping, paths_by_source_id: Mapping[str, str]) -> str:
    """Serialize exact double weights and explicit paths for II CSV transport."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    rows = weight_document.get("rows", [])
    if not rows:
        raise ValueError("A nonempty weight document is required")
    for row in rows:
        path = paths_by_source_id.get(row["source_id"])
        if not isinstance(path, str) or not path or "\n" in path or "\r" in path:
            raise ValueError("Each CSV source requires an explicit single-line path")
        writer.writerow([path, *(repr(_finite(value, "CSV weight")) for value in row["raw_weights"])])
    return stream.getvalue()


def import_csv_weights(text: str, paths_by_source_id: Mapping[str, str], *, channels: int = 1) -> dict:
    """Parse CSV into explicitly bound identities without basename inference."""
    if not isinstance(text, str) or channels not in (1, 3) or isinstance(channels, bool):
        raise ValueError("CSV text and channels 1 or 3 are required")
    path_to_id = {path: source_id for source_id, path in paths_by_source_id.items()}
    if len(path_to_id) != len(paths_by_source_id):
        raise ValueError("Two CSV source IDs cannot bind to the same path")
    result = {}
    for row in csv.reader(io.StringIO(text), skipinitialspace=True):
        if not row or len(row) == 1 and not row[0].strip():
            continue
        if len(row) != channels + 1 or row[0] not in path_to_id:
            raise ValueError("CSV row has an unknown path or wrong channel count")
        source_id = path_to_id[row[0]]
        if source_id in result:
            raise ValueError("Duplicate CSV weight source identity")
        try:
            values = [_finite(float(value), "CSV weight") for value in row[1:]]
        except (TypeError, ValueError):
            raise ValueError("CSV weights must be finite nonnegative numbers") from None
        if min(values) < 0:
            raise ValueError("CSV weights must be finite nonnegative numbers")
        result[source_id] = values[0] if channels == 1 else values
    if result.keys() != paths_by_source_id.keys():
        raise ValueError("CSV weights must cover every bound source identity")
    return result
