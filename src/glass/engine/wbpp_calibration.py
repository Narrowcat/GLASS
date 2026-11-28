"""Executable monochrome calibration primitives with explicit intensity units.

Inputs and outputs use PixInsight's normalized floating-point intensity units,
not GLASS's legacy 16-bit DN arrays. Nothing here changes a legacy engine policy.
Current WBPP source establishes operation order. Public PCL source, read-only
build-1706 binary inspection and native image oracles establish the implemented
arithmetic. This bounded reference does not certify all ImageCalibration modes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np


PCL_SOURCE_REVISION = "def4aea37a7b8214ae0a68645ff6d72192c8cfc6"
DN16_MAX = 65535.0
FLAT_DIVISOR_MINIMUM = np.float32(1.0e-15)
AUTO_PEDESTAL_MAX_DN = 1000


class UnsupportedCalibration(ValueError):
    """Requested native behavior has not been implemented or verified."""


@dataclass(frozen=True)
class CalibrationResult:
    pixels: np.ndarray
    audit: dict[str, Any]


@dataclass(frozen=True)
class FlatNormalization:
    locations: np.ndarray
    output_scale: np.ndarray
    rejection_scale: np.ndarray
    audit: dict[str, Any]


def _image(value: np.ndarray, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 2 or not raw.size or raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a nonempty two-dimensional real monochrome array")
    data = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(data).all():
        raise UnsupportedCalibration(f"{name}: nonfinite input samples are unsupported")
    return data


def _finite(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def resolve_input_pedestal_dn(
    headers: Mapping[str, Any],
    *,
    mode: str = "keyword",
    literal_dn: float = 0,
    keyword: str = "PEDESTAL",
) -> float:
    """Resolve IC's input pedestal; default PEDESTAL accepts negative acquisition values.

    The default keyword mode uses its absolute value. A custom keyword retains
    its sign. Missing keywords mean zero; malformed present values are rejected.
    This function does not mutate headers or subtract anything.
    """
    if mode == "literal":
        value = _finite(literal_dn, "literal_dn")
        if not 0 <= value <= DN16_MAX:
            raise ValueError("literal input pedestal must be in [0, 65535] DN")
        return value
    if mode not in {"keyword", "custom_keyword"}:
        raise UnsupportedCalibration(f"unsupported input pedestal mode: {mode}")
    key = "PEDESTAL" if mode == "keyword" else keyword
    if not isinstance(key, str) or not key.strip():
        raise ValueError("custom pedestal keyword must be a nonempty string")
    values = {str(k).upper(): v for k, v in headers.items()}
    raw = values.get(key.upper(), 0)
    if isinstance(raw, str):
        try:
            raw = float(raw)
        except ValueError:
            raise ValueError(f"invalid numeric pedestal keyword {key}") from None
    value = _finite(raw, key)
    return abs(value) if mode == "keyword" else value


def remove_input_pedestal(image: np.ndarray, pedestal_dn: float = 0) -> np.ndarray:
    """Subtract a resolved pedestal before calibration, without clipping negatives."""
    data = _image(image, "image")
    pedestal = np.float32(_finite(pedestal_dn, "pedestal_dn") / DN16_MAX)
    return np.subtract(data, pedestal, dtype=np.float32)


def flat_scale(master_flat: np.ndarray, *, clipping_fraction: float = 0.05) -> float:
    """Robust mean of a calibrated master flat, trimming each distribution tail.

    `clipping_fraction` is a fraction of samples discarded at EACH end, not a
    lower bound on the flat response. PCL's minimum trimming count is one sample.
    Native 1.9.5 includes every tie at the selected boundaries in the numerator,
    but divides by the nominal N-2*trim count. This surprising constant/stepped
    image behavior is retained because it is directly observed in native probes.
    """
    data = _image(master_flat, "master_flat")
    fraction = _finite(clipping_fraction, "clipping_fraction")
    if not 0 <= fraction <= 0.25:
        raise ValueError("clipping_fraction must be in [0, 0.25]")
    # Current IC converts the pixel count and clipping parameter to float32
    # before multiplying, then truncates the product to an integer.
    trim = max(1, int(np.float32(fraction) * np.float32(data.size)))
    if 2 * trim >= data.size:
        raise UnsupportedCalibration("master flat has too few pixels for symmetric trimming")
    ordered = np.partition(data.ravel(), (trim, data.size - trim - 1))
    low, high = ordered[trim], ordered[data.size - trim - 1]
    kept = data[(data >= low) & (data <= high)]
    scale = float(np.sum(kept, dtype=np.float64) / (data.size - 2 * trim))
    if scale <= np.finfo(np.float64).eps:
        raise ValueError("flat scaling factor is zero, negative or insignificant")
    return scale


def flat_reciprocal_coefficients(scale: float) -> tuple[np.float32, np.float32]:
    """Return native build-1706 vector and scalar-tail flat reciprocals.

    The vector loop uses an x86 approximate reciprocal followed by a particular
    float32 FMA refinement. Its estimate on the audited Intel host can be
    reconstructed with integer midpoint arithmetic; no CPU instruction, native
    module or PixInsight installation is required. The integer model has been
    exhaustively checked against all 2**23 mantissas in [1,2).

    The scalar remainder uses a correctly rounded float32 reciprocal instead.
    This models the audited binary/host combination, not every CPU's RCPPS.
    """
    value = _finite(scale, "flat scale")
    if value <= np.finfo(np.float64).eps or value >= 2.0**63:
        raise UnsupportedCalibration("flat scale is outside the verified reciprocal domain")
    scalar = np.float32(value)
    bits = int(scalar.view(np.uint32))
    exponent = (bits >> 23) & 255
    if exponent >= 190:
        raise UnsupportedCalibration(
            "flat reciprocal square would enter unverified subnormal arithmetic"
        )
    index = (bits & 0x7FFFFF) >> 12
    denominator = 4097 + 2 * index
    numerator = ((1 << 25) + denominator // 2) // denominator
    seed_bits = ((253 - exponent) << 23) | ((numerator - 4096) << 11)
    seed = np.array(seed_bits, dtype=np.uint32).view(np.float32)[()]
    square = np.float32(seed * seed)
    twice = np.float32(seed + seed)
    # Each operand is float32 and the seed has 13 significant bits. This
    # product and subtraction fit exactly in float64, so the one final cast
    # reproduces FMA32(-square, scalar, twice), without intermediate rounding.
    vector = np.float32(float(twice) - float(square) * float(scalar))
    tail = np.float32(1) / scalar
    return vector, tail


def normalize_master_flat(
    master_flat: np.ndarray, *, clipping_fraction: float = 0.05
) -> np.ndarray:
    """Apply the audited native flat-scaling vector/tail arithmetic.

    Full-image native thread partitions are aligned to 64 samples. Thus the
    16-sample vector boundary and final remainder are independent of thread count.
    """
    data = _image(master_flat, "master_flat")
    scale = flat_scale(data, clipping_fraction=clipping_fraction)
    return _normalize_master_flat(data, scale)


def _normalize_master_flat(data: np.ndarray, scale: float) -> np.ndarray:
    vector, tail = flat_reciprocal_coefficients(scale)
    count = data.size // 16 * 16
    normalized = np.empty(data.shape, dtype=np.float32)
    source, destination = data.ravel(), normalized.ravel()
    np.multiply(source[:count], vector, out=destination[:count])
    np.multiply(source[count:], tail, out=destination[count:])
    return normalized


def automatic_pedestal_dn(calibrated: np.ndarray, *, limit: float = 0.0001) -> int:
    """Native build-1706 order statistic and float32-to-int32 pedestal conversion.

    The float32 limit is promoted to double before multiplying by the pixel
    count. Pedestal conversion rounds the float32 DN product to nearest even;
    native int32 overflow produces 1 DN after clamping, not the 1000-DN cap.
    Small-image n=0 tail access is undefined in the native implementation and
    fails explicitly here instead of guessing a percentile.
    """
    data = _image(calibrated, "calibrated")
    fraction = _finite(limit, "limit")
    if not 0 < fraction <= 0.01:
        raise ValueError("auto pedestal limit must be in (0, 0.01]")
    tail = data.ravel()[data.ravel() < 2 * np.finfo(np.float32).eps]
    if not tail.size:
        return 0
    rank = int(float(np.float32(fraction)) * data.size)
    if rank < 1:
        raise UnsupportedCalibration("auto pedestal tail rank is zero; native arithmetic is undefined")
    if tail.size < rank:
        return 0
    sample = np.partition(tail, rank - 1)[rank - 1]
    with np.errstate(over="ignore"):
        dn_sample = np.float32(np.abs(sample) * np.float32(DN16_MAX))
    # VCVTSS2SI returns INT_MIN on overflow, then native Max(1, ...) selects 1.
    if not np.isfinite(dn_sample) or dn_sample >= 2.0**31:
        return 1
    dn = max(1, int(np.rint(dn_sample)))
    return min(dn, AUTO_PEDESTAL_MAX_DN)


def apply_output_pedestal(
    calibrated: np.ndarray,
    *,
    mode: str = "literal",
    literal_dn: float = 0,
    auto_limit: float = 0.0001,
) -> CalibrationResult:
    """Add the output pedestal and then truncate to [0,1], in that order."""
    data = _image(calibrated, "calibrated")
    if mode == "literal":
        requested = _finite(literal_dn, "literal_dn")
        if requested != int(requested) or not 0 <= requested <= DN16_MAX:
            raise ValueError("literal output pedestal must be an integer in [0, 65535] DN")
        pedestal = int(requested)
        model = "literal_dn16"
    elif mode == "auto":
        pedestal = automatic_pedestal_dn(data, limit=auto_limit)
        model = "build1706_order_statistic_float32_int32"
    else:
        raise UnsupportedCalibration(f"unsupported output pedestal mode: {mode}")
    # Native f32 Image::Apply rounds the scalar before the per-pixel addition.
    shifted = np.add(data, np.float32(pedestal / DN16_MAX), dtype=np.float32)
    low = int(np.count_nonzero(shifted < 0))
    high = int(np.count_nonzero(shifted > 1))
    return CalibrationResult(
        pixels=np.clip(shifted, 0, 1).astype(np.float32),
        audit={
            "intensity_units": "normalized_0_1",
            "output_pedestal_dn": pedestal,
            "output_pedestal_normalized": pedestal / DN16_MAX,
            "output_pedestal_model": model,
            "auto_pedestal_limit": auto_limit if mode == "auto" else None,
            "truncation_stage": "after_output_pedestal",
            "clipped_low_count": low,
            "clipped_high_count": high,
            "keywords": {"PEDESTAL": pedestal} if pedestal else {},
            "native_1_9_5_numerical_parity": "not_certified",
        },
    )


def _calibrate(
    target: np.ndarray,
    *,
    master_bias: np.ndarray | None,
    master_dark: np.ndarray | None,
    master_flat: np.ndarray | None,
    calibrate_dark: bool,
    optimize_darks: bool,
    input_pedestal_dn: float,
    bias_pedestal_dn: float,
    dark_pedestal_dn: float,
    flat_pedestal_dn: float,
    flat_scale_clipping_factor: float,
    output_pedestal_mode: str,
    output_pedestal_dn: float,
    auto_pedestal_limit: float,
) -> CalibrationResult:
    if optimize_darks:
        raise UnsupportedCalibration(
            "native dark optimization is not implemented; no exposure-ratio fallback"
        )
    if type(calibrate_dark) is not bool or type(optimize_darks) is not bool:
        raise ValueError("calibrate_dark and optimize_darks must be booleans")
    data = remove_input_pedestal(target, input_pedestal_dn)

    def prepare(array: np.ndarray | None, pedestal: float, name: str) -> np.ndarray | None:
        if array is None:
            return None
        result = remove_input_pedestal(array, pedestal)
        if result.shape != data.shape:
            raise ValueError(f"{name} shape does not match target")
        return result

    bias = prepare(master_bias, bias_pedestal_dn, "master_bias")
    dark = prepare(master_dark, dark_pedestal_dn, "master_dark")
    flat = prepare(master_flat, flat_pedestal_dn, "master_flat")
    if calibrate_dark and dark is not None and bias is not None:
        dark = np.subtract(dark, bias, dtype=np.float32)
    scale = None
    tiny = 0
    if flat is None:
        if bias is not None and dark is not None:
            data = np.subtract(data, np.add(bias, dark, dtype=np.float32), dtype=np.float32)
        elif bias is not None:
            data = np.subtract(data, bias, dtype=np.float32)
        elif dark is not None:
            data = np.subtract(data, dark, dtype=np.float32)
    else:
        scale = flat_scale(flat, clipping_fraction=flat_scale_clipping_factor)
        normalized_flat = _normalize_master_flat(flat, scale)
        tiny = int(np.count_nonzero(normalized_flat < FLAT_DIVISOR_MINIMUM))
        divisor = np.maximum(normalized_flat, FLAT_DIVISOR_MINIMUM)
        if bias is not None:
            data = np.subtract(data, bias, dtype=np.float32)
        if dark is not None:
            data = np.subtract(data, dark, dtype=np.float32)
        data = np.divide(data, divisor, dtype=np.float32)
    result = apply_output_pedestal(
        data,
        mode=output_pedestal_mode,
        literal_dn=output_pedestal_dn,
        auto_limit=auto_pedestal_limit,
    )
    result.audit.update(
        {
            "input_pedestal_dn": float(input_pedestal_dn),
            "bias_enabled": bias is not None,
            "dark_enabled": dark is not None,
            "calibrate_dark": calibrate_dark,
            "dark_scale_factor": 1.0 if dark is not None else None,
            "flat_enabled": flat is not None,
            "flat_scale": scale,
            "flat_reciprocal_model": "build1706_intel_rcpps_fma_bulk16_exact_tail"
            if flat is not None
            else None,
            "flat_scale_clipping_factor": flat_scale_clipping_factor if flat is not None else None,
            "flat_divisor_minimum": float(FLAT_DIVISOR_MINIMUM) if flat is not None else None,
            "flat_divisor_guarded_pixels": tiny,
            "operation_order": [
                "input_pedestal",
                "bias_dark_subtraction",
                "flat_division",
                "output_pedestal",
                "truncate_0_1",
            ],
            "arithmetic_evidence_revision": PCL_SOURCE_REVISION,
        }
    )
    return result


def calibrate_flat(
    raw: np.ndarray,
    *,
    master_bias: np.ndarray | None = None,
    master_dark: np.ndarray | None = None,
    calibrate_dark: bool = False,
    optimize_darks: bool = False,
    input_pedestal_dn: float = 0,
    bias_pedestal_dn: float = 0,
    dark_pedestal_dn: float = 0,
    output_pedestal_dn: float = 0,
) -> CalibrationResult:
    """Calibrate ONE raw flat before integration; no flat normalization yet.

    Pass the masters selected by WBPP's matching rules. A supplied bias is always
    enabled; when an unoptimized raw dark includes bias, omit master_bias. Setting
    calibrate_dark=True first subtracts the supplied bias from the master dark.
    WBPP uses literal zero output pedestal for its flat-calibration stage.
    """
    return _calibrate(
        raw,
        master_bias=master_bias,
        master_dark=master_dark,
        master_flat=None,
        calibrate_dark=calibrate_dark,
        optimize_darks=optimize_darks,
        input_pedestal_dn=input_pedestal_dn,
        bias_pedestal_dn=bias_pedestal_dn,
        dark_pedestal_dn=dark_pedestal_dn,
        flat_pedestal_dn=0,
        flat_scale_clipping_factor=0.05,
        output_pedestal_mode="literal",
        output_pedestal_dn=output_pedestal_dn,
        auto_pedestal_limit=0.0001,
    )


def calibrate_light(
    raw: np.ndarray,
    *,
    master_bias: np.ndarray | None = None,
    master_dark: np.ndarray | None = None,
    master_flat: np.ndarray | None = None,
    calibrate_dark: bool = False,
    optimize_darks: bool = False,
    input_pedestal_dn: float = 0,
    bias_pedestal_dn: float = 0,
    dark_pedestal_dn: float = 0,
    flat_pedestal_dn: float = 0,
    flat_scale_clipping_factor: float = 0.05,
    output_pedestal_mode: str = "literal",
    output_pedestal_dn: float = 0,
    auto_pedestal_limit: float = 0.0001,
) -> CalibrationResult:
    """Execute mono IC arithmetic, flat robust scaling, pedestal and truncation.

    Supplied master_flat must already be calibrated. Dark optimization, overscan,
    CFA and cosmetic correction are outside this primitive; none is approximated.
    Exposure duration does not implicitly scale an unoptimized master dark.
    """
    return _calibrate(
        raw,
        master_bias=master_bias,
        master_dark=master_dark,
        master_flat=master_flat,
        calibrate_dark=calibrate_dark,
        optimize_darks=optimize_darks,
        input_pedestal_dn=input_pedestal_dn,
        bias_pedestal_dn=bias_pedestal_dn,
        dark_pedestal_dn=dark_pedestal_dn,
        flat_pedestal_dn=flat_pedestal_dn,
        flat_scale_clipping_factor=flat_scale_clipping_factor,
        output_pedestal_mode=output_pedestal_mode,
        output_pedestal_dn=output_pedestal_dn,
        auto_pedestal_limit=auto_pedestal_limit,
    )


def flat_normalization_coefficients(
    calibrated_flats: Sequence[np.ndarray],
    *,
    reference_index: int = 0,
    location_estimates: Sequence[float] | None = None,
) -> FlatNormalization:
    """Build separate II Multiplicative and EqualizeFluxes coefficients.

    Normalize every calibrated flat to the selected reference's brightness, not
    to unity. Supplied location estimates can come directly from a native oracle.
    Otherwise use the public-PCL median with one-DN clipping at both range ends.
    Apply output and rejection coefficients independently in the integration
    engine; do not normalize twice or average before applying these coefficients.
    """
    if len(calibrated_flats) == 0:
        raise ValueError("at least one calibrated flat is required")
    if type(reference_index) is not int or not 0 <= reference_index < len(calibrated_flats):
        raise ValueError("reference_index is outside the flat stack")
    shape = None
    estimated = []
    counts = []
    for index, image in enumerate(calibrated_flats):
        data = _image(image, f"calibrated_flats[{index}]")
        if shape is not None and data.shape != shape:
            raise ValueError("all calibrated flats must have the same geometry")
        shape = data.shape
        if location_estimates is None:
            samples = data[(data > 1 / DN16_MAX) & (data < 1 - 1 / DN16_MAX)]
            if not samples.size:
                raise ValueError(f"flat {index} has no samples inside location-estimation range")
            estimated.append(float(np.median(samples.astype(np.float64))))
            counts.append(int(samples.size))
    values = estimated if location_estimates is None else list(location_estimates)
    if len(values) != len(calibrated_flats):
        raise ValueError("location_estimates count must match the flat count")
    locations = np.asarray([_finite(x, "location estimate") for x in values], dtype=np.float64)
    if np.any(locations <= np.finfo(np.float64).eps):
        raise ValueError("flat location estimates must be positive and significant")
    scales = locations[reference_index] / locations
    return FlatNormalization(
        locations=locations,
        output_scale=scales.copy(),
        rejection_scale=scales.copy(),
        audit={
            "output_normalization": "Multiplicative",
            "rejection_normalization": "EqualizeFluxes",
            "reference_index": reference_index,
            "reference_location": float(locations[reference_index]),
            "location_estimator": "provided"
            if location_estimates is not None
            else "range_clipped_median",
            "location_sample_counts": counts if location_estimates is None else None,
            "location_range": [1 / DN16_MAX, 1 - 1 / DN16_MAX]
            if location_estimates is None
            else None,
            "normalization_stage": "per_calibrated_flat_before_rejection_and_combination",
            "arithmetic_evidence_revision": PCL_SOURCE_REVISION,
            "native_1_9_5_numerical_parity": "not_certified",
        },
    )
