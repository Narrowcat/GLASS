"""Inspectable integration primitives for WBPP parity experiments.

This module does not estimate PixInsight normalizations or PSF weights. Callers
inject those stage outputs. Statistical kernels are independently expressed in
NumPy; native ImageIntegration equivalence must be established with probes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


class IntegrationSemanticsError(ValueError):
    """A requested native behavior has no established implementation."""

    code = "unsupported_integration_semantics"


@dataclass(frozen=True)
class ESDResult:
    rejected: NDArray[np.bool_]
    low: NDArray[np.bool_]
    high: NDArray[np.bool_]
    candidate_indices: NDArray[np.int64]
    statistics: NDArray[np.float64]
    critical_values: NDArray[np.float64]
    rule: str


@dataclass(frozen=True)
class SigmaRejectionResult:
    rejected: NDArray[np.bool_]
    low: NDArray[np.bool_]
    high: NDArray[np.bool_]
    center: float
    sigma: float
    iterations: int


def _finite_vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite one-dimensional array")
    return result


def _probability(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or not 0 < value < 1:
        raise ValueError(f"{name} must be finite and strictly between zero and one")
    return float(value)


def _beta_fraction(a: float, b: float, x: float) -> float:
    """Evaluate the incomplete-beta continued fraction with modified Lentz."""
    tiny = 1.0e-280
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    value = d
    for m in range(1, 10001):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 + numerator * d
            c = 1.0 + numerator / c
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = c if abs(c) > tiny else tiny
            change = c * d
            value *= change
        if abs(change - 1.0) <= 4 * np.finfo(np.float64).eps:
            return value
    raise ArithmeticError("incomplete beta failed to converge")


def _regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    factor = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1) / (a + b + 2):
        return factor * _beta_fraction(a, b, x) / a
    return 1.0 - factor * _beta_fraction(b, a, 1.0 - x) / b


@lru_cache(maxsize=8192)
def _student_t_upper_quantile(probability: float, degrees: int) -> float:
    """Positive Student-t quantile; no optional SciPy dependency."""
    def survival(value: float) -> float:
        x = degrees / (degrees + value * value)
        return 0.5 * _regularized_beta(x, degrees / 2, 0.5)

    lower, upper = 0.0, 1.0
    while survival(upper) > probability:
        upper *= 2
        if not math.isfinite(upper):
            raise ArithmeticError("Student-t quantile is outside float64 range")
    for _ in range(100):
        midpoint = (lower + upper) / 2
        if survival(midpoint) > probability:
            lower = midpoint
        else:
            upper = midpoint
        if upper - lower <= 2.0e-13 * max(1.0, midpoint):
            return (lower + upper) / 2
    return (lower + upper) / 2


@lru_cache(maxsize=8192)
def _imageintegration_student_t_quantile(probability: float, degrees: int) -> float:
    """Match the native probability-error stopping contract, not an exact root.

    Native thresholds stop when the tail probability differs by less than
    1e-9. A more accurate inverse CDF changes actual rejection decisions; the
    193-frame registered-data oracle isolates this at pixel (x2818,y6).
    """
    lower, upper = 0.0, 50.0
    for _ in range(4096):
        midpoint = (lower + upper) / 2
        beta = _imageintegration_regularized_beta(
            degrees / (degrees + midpoint * midpoint), degrees / 2, .5)
        tail = 1.0 - (1.0 - .5 * beta)
        if abs(tail - probability) < 1e-9:
            return midpoint
        if tail < probability:
            upper = midpoint
            if upper - lower < 2 * np.finfo(np.float64).eps:
                return 0.0
        else:
            lower = midpoint
            if upper - lower < 1e-8:
                upper *= 2
    raise ArithmeticError("native Student-t probability stopping rule failed to converge")


def _imageintegration_regularized_beta(x: float, a: float, b: float) -> float:
    """Incomplete beta with native convergence precision, independently evaluated.

    Advance numerator/denominator convergents of the standard beta continued
    fraction. The native CDF stops on the relative change of (1 + fraction)
    at 1e-8; stopping on the fraction alone or using an exact CDF can change
    the outer inverse-CDF stopping point. No vendor Lentz implementation is
    used here. Common rescaling keeps the four recurrence values bounded.
    """
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _imageintegration_regularized_beta(1.0 - x, b, a)
    factor = math.exp(math.log(x) * a + math.log(1.0 - x) * b
                      - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))) / a
    previous_numerator, numerator = 1.0, 1.0
    previous_denominator, denominator = 0.0, 1.0
    previous_fraction = 1.0
    for index in range(201):
        if index % 2 == 0:
            m = index // 2
            term = -(a + m) * (a + b + m) * x / ((a + 2*m) * (a + 2*m + 1))
        else:
            m = (index + 1) // 2
            term = m * (b - m) * x / ((a + 2*m - 1) * (a + 2*m))
        previous_numerator, numerator = numerator, numerator + term * previous_numerator
        previous_denominator, denominator = denominator, denominator + term * previous_denominator
        fraction = denominator / numerator
        if abs((1.0 + fraction) / (1.0 + previous_fraction) - 1.0) < 1e-8:
            return factor * fraction
        previous_fraction = fraction
        magnitude = max(abs(numerator), abs(previous_numerator),
                        abs(denominator), abs(previous_denominator))
        if magnitude > 1e100 or magnitude < 1e-100:
            previous_numerator /= magnitude
            numerator /= magnitude
            previous_denominator /= magnitude
            denominator /= magnitude
    raise ArithmeticError("native incomplete-beta convergence criterion was not reached")


@lru_cache(maxsize=4096)
def _critical_values(
    n: int, fraction: float, alpha: float, native_stop: bool = False,
) -> tuple[float, ...]:
    if n < 3:
        return ()
    count = min(n - 2, max(1, math.floor(fraction * n)))
    result = []
    for removed in range(count):
        remaining = n - removed
        quantile = _imageintegration_student_t_quantile if native_stop else _student_t_upper_quantile
        t = quantile(alpha / (2 * remaining), remaining - 2)
        result.append(t * (remaining - 1) / math.sqrt(remaining * (remaining - 2 + t * t)))
    return tuple(result)


def _esd_parameters(n: int, outliers_fraction: float, alpha: float) -> tuple[int, float, float]:
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    fraction = float(np.float32(_probability(outliers_fraction, "outliers_fraction")))
    significance = float(np.float32(_probability(alpha, "alpha")))
    if not 0 < fraction < 1 or not 0 < significance < 1:
        raise ValueError("ESD parameters must remain inside (0,1) after float32 conversion")
    return int(n), fraction, significance


def esd_critical_values(
    n: int, *, outliers_fraction: float = 0.3, alpha: float = 0.05,
) -> NDArray[np.float64]:
    """Accurate Rosner thresholds using Float32 parameter storage.

    At least one candidate is tested for n >= 3, even when fraction*n < 1.
    Use :func:`imageintegration_esd_critical_values` for native execution:
    its probability-error stopping rule differs from this accurate inverse.
    """
    return np.array(_critical_values(*_esd_parameters(n, outliers_fraction, alpha)), dtype=np.float64)


def imageintegration_esd_critical_values(
    n: int, *, outliers_fraction: float = 0.3, alpha: float = 0.05,
) -> NDArray[np.float64]:
    """Native ESD threshold approximation, before its Float32 cache conversion.

    Parameter storage and iteration count match :func:`esd_critical_values`,
    but the Student-t inverse uses the native absolute probability tolerance.
    The accurate Rosner reference remains available separately.
    """
    return np.array(_critical_values(*_esd_parameters(n, outliers_fraction, alpha), True), dtype=np.float64)


def generalized_esd(
    values: ArrayLike, *, outliers_fraction: float = 0.3, alpha: float = 0.05,
    rule: Literal["imageintegration", "pcl_tail", "rosner"] = "imageintegration",
    low_relaxation: float = 1.0,
) -> ESDResult:
    """Return ESD candidates and final masks in the original sample order.

    ``imageintegration`` rejects significant candidates individually, as
    established by probes of PixInsight 1.9.5 build 1706 ImageIntegration.
    ``pcl_tail`` models the different sorted-tail selection in installed PCL.
    ``rosner`` uses the published largest-significant-iteration prefix rule.
    They are deliberately distinct; neither name certifies ImageIntegration.
    """
    data = _finite_vector(values, "values")
    if rule not in {"imageintegration", "pcl_tail", "rosner"}:
        raise IntegrationSemanticsError(f"unsupported ESD selection rule: {rule}")
    if low_relaxation != 1:
        raise IntegrationSemanticsError("esdLowRelaxation other than 1 is not validated")
    thresholds = esd_critical_values if rule == "rosner" else imageintegration_esd_critical_values
    critical = thresholds(len(data), outliers_fraction=outliers_fraction, alpha=alpha)
    if rule == "imageintegration":
        # Native ImageIntegration caches these boundaries as single precision.
        critical = critical.astype(np.float32).astype(np.float64)
    order = np.argsort(data, kind="stable")
    active = order.copy()
    candidates: list[int] = []
    statistics: list[float] = []
    for _ in critical:
        sample = data[active]
        center = float(np.mean(sample))
        sigma = float(np.std(sample, ddof=1))
        if 1.0 + sigma == 1.0:
            break
        deviations = np.abs(sample - center) / sigma
        position = int(np.argmax(deviations))
        candidates.append(int(active[position]))
        statistics.append(float(deviations[position]))
        active = np.delete(active, position)
    candidate_ids = np.array(candidates, dtype=np.int64)
    statistic_array = np.array(statistics, dtype=np.float64)
    significant = statistic_array > critical[:len(statistics)]
    low = np.zeros(len(data), dtype=bool)
    high = np.zeros(len(data), dtype=bool)
    if np.any(significant):
        median = float(np.median(data))
        if rule in {"rosner", "imageintegration"}:
            if rule == "rosner":
                count = int(np.flatnonzero(significant)[-1]) + 1
                selected = candidate_ids[:count]
            else:
                selected = candidate_ids[significant]
            low[selected[data[selected] <= median]] = True
            high[selected[data[selected] > median]] = True
        else:
            rank = np.empty(len(data), dtype=np.int64)
            rank[order] = np.arange(len(data))
            significant_ids = candidate_ids[significant]
            lower = significant_ids[data[significant_ids] <= median]
            upper = significant_ids[data[significant_ids] > median]
            if len(lower):
                low[order[:int(np.max(rank[lower])) + 1]] = True
            if len(upper):
                high[order[int(np.min(rank[upper])):]] = True
    return ESDResult(low | high, low, high, candidate_ids, statistic_array, critical, rule)


def sn_scale(values: ArrayLike) -> float:
    """Gaussian-consistent Rousseeuw-Croux Sn using explicit order statistics.

    This quadratic reference formulation is intended for short pixel stacks.
    Inner distances use the high median; the outer statistic uses low median.
    """
    data = _finite_vector(values, "values")
    n = len(data)
    if n < 2:
        return 0.0
    distances = np.abs(data[:, None] - data[None, :])
    inner = np.partition(distances, n // 2, axis=1)[:, n // 2]
    outer = float(np.partition(inner, (n - 1) // 2)[(n - 1) // 2])
    corrections = (0, 0, 0.743, 1.851, 0.954, 1.351, 0.993, 1.198, 1.005, 1.131)
    correction = corrections[n] if n < 10 else n / (n - 0.9) if n % 2 else 1.0
    return 1.1926 * correction * outer


def _winsorized_parameters(data: NDArray, cutoff: float) -> tuple[float, float]:
    if len(data) < 2:
        return 0.0, 0.0
    center, sigma = float(np.median(data)), sn_scale(data)
    work = np.array(data, dtype=np.float64, copy=True)
    for iteration in range(10000):
        if 1.0 + sigma == 1.0:
            return center, sigma
        lower, upper = center - 1.5 * sigma, center + 1.5 * sigma
        if cutoff:
            extreme = (((work < lower) & (work <= center - cutoff * sigma))
                       | ((work > upper) & (work >= center + cutoff * sigma)))
            work = np.where(extreme, center, np.clip(work, lower, upper))
        else:
            work = np.clip(work, lower, upper)
        previous = sigma
        center = float(np.mean(work))
        sigma = 1.134 * float(np.std(work, ddof=1))
        if iteration >= 1 and abs(previous - sigma) / previous < 0.0005:
            return center, sigma
    raise ArithmeticError("Winsorized parameter estimation did not converge")


def winsorized_sigma_clip(
    values: ArrayLike, *, sigma_low: float = 4.0, sigma_high: float = 3.0,
    cutoff: float = 5.0, clip_low: bool = True, clip_high: bool = True,
) -> SigmaRejectionResult:
    """Sn-initialized, iterative Winsorized rejection with auditable masks.

    Scientific semantics follow the installed PCL description; separate native
    probes are necessary because ImageIntegration need not use that helper.
    """
    data = _finite_vector(values, "values")
    for name, value in (("sigma_low", sigma_low), ("sigma_high", sigma_high), ("cutoff", cutoff)):
        if isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number")
    if cutoff < 1:
        raise ValueError("winsorization cutoff must be at least one sigma")
    low, high = np.zeros(len(data), dtype=bool), np.zeros(len(data), dtype=bool)
    center = sigma = 0.0
    for iteration in range(len(data) + 1):
        retained = ~(low | high)
        sample = data[retained]
        center, sigma = _winsorized_parameters(sample, cutoff if iteration == 0 else 0.0)
        if len(sample) < 3 or 1.0 + sigma == 1.0:
            break
        new_low = retained & ((center - data) / sigma > sigma_low) if clip_low else low
        new_high = retained & ((data - center) / sigma > sigma_high) if clip_high else high
        changed = np.any(new_low & ~low) or np.any(new_high & ~high)
        low |= new_low
        high |= new_high
        if not changed:
            break
    return SigmaRejectionResult(low | high, low, high, center, sigma, iteration + 1)


@dataclass(frozen=True)
class AffineNormalization:
    """An injected normalization, never an implicit statistics estimator.

    ``scale`` and ``offset`` may be scalars, one value per frame, or arrays
    broadcastable to (frames, height, width). Local coefficient fields must
    already have been evaluated on the target pixel coordinates.
    """

    mode: str = "none"
    scale: ArrayLike = 1.0
    offset: ArrayLike = 0.0
    source: str = "identity"
    preserve_zero: bool = True


def _frame_broadcast(value: ArrayLike, shape: tuple[int, ...], name: str) -> NDArray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1 and array.shape == (shape[0],):
        array = array.reshape((shape[0],) + (1,) * (len(shape) - 1))
    try:
        return np.broadcast_to(array, shape)
    except ValueError as exc:
        raise ValueError(f"{name} does not broadcast to stack shape {shape}") from exc


def apply_normalization(stack: ArrayLike, normalization: AffineNormalization) -> NDArray:
    """Apply separate, explicit output or rejection affine coefficients."""
    data = np.asarray(stack, dtype=np.float64)
    modes = {"none", "additive", "multiplicative", "additive_with_scaling", "scale",
             "equalize_fluxes", "local"}
    if normalization.mode not in modes:
        raise IntegrationSemanticsError(f"unsupported normalization: {normalization.mode}")
    if data.ndim < 1:
        raise ValueError("stack must have a frame axis")
    scale = _frame_broadcast(normalization.scale, data.shape, "normalization scale")
    offset = _frame_broadcast(normalization.offset, data.shape, "normalization offset")
    if not np.all(np.isfinite(scale)) or not np.all(np.isfinite(offset)):
        raise ValueError("normalization coefficients must be finite")
    if np.any(scale <= 0):
        raise ValueError("normalization scales must be positive")
    if normalization.mode in {"none", "additive"} and np.any(scale != 1):
        raise ValueError(f"{normalization.mode} normalization requires scale=1")
    if normalization.mode in {"none", "multiplicative", "equalize_fluxes"}:
        if np.any(offset != 0):
            raise ValueError(f"{normalization.mode} normalization requires offset=0")
    if normalization.mode != "none" and normalization.source == "identity":
        raise ValueError("nonidentity normalization requires coefficient source provenance")
    with np.errstate(invalid="ignore", over="ignore"):
        result = data * scale + offset
    if normalization.preserve_zero and normalization.mode in {
        "additive", "additive_with_scaling", "scale", "local",
    }:
        result = np.where(data == 0, 0.0, result)
    return result


@dataclass(frozen=True)
class IntegrationConfig:
    """Explicit reference semantics; no hidden native algorithm substitutions."""

    rejection: Literal["none", "gesd", "winsorized", "injected"] = "gesd"
    esd_outliers_fraction: float = 0.3
    esd_alpha: float = 0.05
    esd_rule: Literal["imageintegration", "pcl_tail", "rosner"] = "imageintegration"
    esd_low_relaxation: float = 1.0
    sigma_low: float = 4.0
    sigma_high: float = 3.0
    winsorization_cutoff: float = 5.0
    clip_low: bool = True
    clip_high: bool = True
    range_low: float | None = 0.0
    range_high: float | None = None
    min_relative_weight: float = 0.0
    subtract_pedestals: bool = False
    empty_pixel: Literal["nan", "raise", "median"] = "nan"
    output_range: Literal["preserve", "clip", "rescale", "imageintegration"] = "preserve"
    sample_precision: Literal["float32", "float64"] = "float32"


@dataclass(frozen=True)
class IntegrationResult:
    image: NDArray[np.float64]
    accepted: NDArray[np.bool_]
    candidate_rejected: NDArray[np.bool_]
    reasons: dict[str, NDArray[np.bool_]]
    coverage: NDArray[np.int64]
    weight_sum: NDArray[np.float64]
    effective_weights: NDArray[np.float64]
    output_samples: NDArray[np.float64]
    rejection_samples: NDArray[np.float64]
    fallback_used: NDArray[np.bool_]
    metadata: dict[str, Any] = field(default_factory=dict)


def integrate_stack(
    stack: ArrayLike, *, config: IntegrationConfig | None = None,
    output_normalization: AffineNormalization | None = None,
    rejection_normalization: AffineNormalization | None = None,
    weights: ArrayLike | None = None, weights_source: str = "equal",
    pedestals: ArrayLike | None = None, valid_mask: ArrayLike | None = None,
    injected_rejection: ArrayLike | None = None,
) -> IntegrationResult:
    """Integrate a finite-sized probe/tile with inspectable sample decisions.

    Range clipping operates after injected pedestal subtraction (inclusive
    endpoints), before normalization. Weights determine frame
    participation and the final mean, not the ESD statistic. Output arrays use
    float64. Pass tiles to bound memory; this is a reference, not the resident
    whole-sensor execution path.
    """
    cfg = config or IntegrationConfig()
    raw = np.asarray(stack, dtype=np.float64)
    if raw.ndim < 2 or raw.shape[0] == 0 or any(size == 0 for size in raw.shape[1:]):
        raise ValueError("stack must contain frames and nonempty pixel dimensions")
    if cfg.rejection not in {"none", "gesd", "winsorized", "injected"}:
        raise IntegrationSemanticsError(f"unsupported rejection: {cfg.rejection}")
    if cfg.esd_low_relaxation != 1:
        raise IntegrationSemanticsError("native esdLowRelaxation other than 1 is not established")
    if cfg.empty_pixel not in {"nan", "raise", "median"}:
        raise ValueError("empty_pixel must be nan, raise, or median")
    if cfg.output_range not in {"preserve", "clip", "rescale", "imageintegration"}:
        raise IntegrationSemanticsError(f"unsupported output range policy: {cfg.output_range}")
    if cfg.sample_precision not in {"float32", "float64"}:
        raise ValueError("sample_precision must be float32 or float64")
    if cfg.sample_precision == "float32":
        with np.errstate(over="ignore", invalid="ignore"):
            raw = raw.astype(np.float32).astype(np.float64)
    if not math.isfinite(cfg.min_relative_weight) or not 0 <= cfg.min_relative_weight <= 1:
        raise ValueError("min_relative_weight must lie in [0,1]")
    for name in ("range_low", "range_high"):
        value = getattr(cfg, name)
        if value is not None and not math.isfinite(value):
            raise ValueError(f"{name} must be finite or None")
    if cfg.range_low is not None and cfg.range_high is not None:
        if cfg.range_low >= cfg.range_high:
            raise ValueError("range_low must be smaller than range_high")
    out_norm = output_normalization or AffineNormalization()
    rej_norm = rejection_normalization or AffineNormalization()
    if cfg.subtract_pedestals and "local" in {out_norm.mode, rej_norm.mode}:
        raise IntegrationSemanticsError("LN coefficients were computed with pedestal; preserve it")
    if cfg.subtract_pedestals and pedestals is None:
        raise ValueError("subtract_pedestals requires explicit values in sample units")
    if not cfg.subtract_pedestals and pedestals is not None:
        raise ValueError("pedestals supplied while subtract_pedestals is false")
    if cfg.rejection != "injected" and injected_rejection is not None:
        raise ValueError("injected_rejection requires rejection='injected'")
    if cfg.rejection == "injected" and injected_rejection is None:
        raise ValueError("rejection='injected' requires a rejection mask")

    frame_weights = np.ones(raw.shape[0]) if weights is None else _finite_vector(weights, "weights")
    if frame_weights.shape != (raw.shape[0],) or np.any(frame_weights < 0):
        raise ValueError("weights must be one nonnegative finite value per frame")
    try:
        math.fsum(float(value) for value in frame_weights)
    except OverflowError as exc:
        raise ValueError("weight sum exceeds float64 range; normalize weights before integration") from exc
    if weights is not None and weights_source == "equal":
        raise ValueError("injected weights require weights_source provenance")
    maximum = float(np.max(frame_weights))
    relative = frame_weights / maximum if maximum else np.zeros_like(frame_weights)
    frame_active = (frame_weights > 0) & (relative >= cfg.min_relative_weight)
    effective = np.where(frame_active, frame_weights, 0.0)
    shape = raw.shape
    zero = np.zeros(shape, dtype=bool)
    mask = np.ones(shape, dtype=bool)
    if valid_mask is not None:
        provided = np.asarray(valid_mask)
        if provided.dtype != bool or provided.shape != shape:
            raise ValueError("valid_mask must be boolean with exactly the stack shape")
        mask &= provided
    reasons = {
        "invalid_geometry": ~mask,
        "nonfinite_input": ~np.isfinite(raw),
        "excluded_weight": np.broadcast_to(
            (~frame_active).reshape((shape[0],) + (1,) * (raw.ndim - 1)), shape).copy(),
    }
    data = raw
    if cfg.subtract_pedestals:
        pedestal = _frame_broadcast(pedestals, shape, "pedestals")
        if not np.all(np.isfinite(pedestal)) or np.any(pedestal < 0):
            raise ValueError("pedestals must be finite and nonnegative")
        data = raw - pedestal
        if cfg.sample_precision == "float32":
            data = data.astype(np.float32).astype(np.float64)
    reasons["range_low"] = data <= cfg.range_low if cfg.range_low is not None else zero.copy()
    reasons["range_high"] = data >= cfg.range_high if cfg.range_high is not None else zero.copy()
    output = apply_normalization(data, out_norm)
    rejection = apply_normalization(data, rej_norm)
    if cfg.sample_precision == "float32":
        with np.errstate(over="ignore", invalid="ignore"):
            output = output.astype(np.float32).astype(np.float64)
            rejection = rejection.astype(np.float32).astype(np.float64)
    reasons["nonfinite_normalization"] = ~np.isfinite(output) | ~np.isfinite(rejection)
    eligible = ~np.logical_or.reduce(tuple(reasons.values()))
    shifted_rows = 0
    if rej_norm.mode == "local" and cfg.rejection in {"gesd", "winsorized"}:
        if raw.ndim not in {2, 3}:
            raise IntegrationSemanticsError("local rejection requires frames x [rows x] full-width pixels")
        # Native II computes one minimum over all eligible frames/pixels of
        # each complete image row. Translation occurs in its Float32 sample
        # buffer, so omitting this can change rejection through quantization.
        row_minimum = np.minimum(0.0, np.min(
            np.where(eligible, rejection, np.inf), axis=(0, raw.ndim - 1), keepdims=True))
        shifted_rows = int(np.count_nonzero(row_minimum < 0))
        rejection = np.where(eligible, rejection - row_minimum, rejection)
        if cfg.sample_precision == "float32":
            rejection = rejection.astype(np.float32).astype(np.float64)
    low, high, candidates = zero.copy(), zero.copy(), zero.copy()
    if cfg.rejection in {"gesd", "winsorized"}:
        # Validate even if every pixel has zero coverage.
        esd_critical_values(shape[0], outliers_fraction=cfg.esd_outliers_fraction, alpha=cfg.esd_alpha)
        if cfg.esd_rule not in {"imageintegration", "pcl_tail", "rosner"}:
            raise IntegrationSemanticsError(f"unsupported ESD selection rule: {cfg.esd_rule}")
        if cfg.rejection == "winsorized":
            winsorized_sigma_clip([], sigma_low=cfg.sigma_low, sigma_high=cfg.sigma_high,
                                  cutoff=cfg.winsorization_cutoff)
        flattened = rejection.reshape(shape[0], -1)
        valid = eligible.reshape(shape[0], -1)
        low_view, high_view = low.reshape(shape[0], -1), high.reshape(shape[0], -1)
        candidate_view = candidates.reshape(shape[0], -1)
        for pixel in range(flattened.shape[1]):
            ids = np.flatnonzero(valid[:, pixel])
            if cfg.rejection == "gesd":
                result = generalized_esd(flattened[ids, pixel],
                                         outliers_fraction=cfg.esd_outliers_fraction,
                                         alpha=cfg.esd_alpha, rule=cfg.esd_rule)
                candidate_view[ids[result.candidate_indices], pixel] = True
            else:
                result = winsorized_sigma_clip(
                    flattened[ids, pixel], sigma_low=cfg.sigma_low, sigma_high=cfg.sigma_high,
                    cutoff=cfg.winsorization_cutoff, clip_low=cfg.clip_low, clip_high=cfg.clip_high)
                candidate_view[ids[result.rejected], pixel] = True
            low_view[ids[result.low], pixel] = cfg.clip_low
            high_view[ids[result.high], pixel] = cfg.clip_high
    elif cfg.rejection == "injected":
        injected = np.asarray(injected_rejection)
        if injected.dtype != bool or injected.shape != shape:
            raise ValueError("injected_rejection must be boolean with exactly the stack shape")
        candidates = injected & eligible
        reasons["injected_rejection"] = candidates.copy()
    reasons["statistical_low"], reasons["statistical_high"] = low, high
    statistical_survivors = ~np.logical_or.reduce(tuple(reasons.values()))
    reasons["zero_weighted_sample"] = output == 0 if weights is not None else zero.copy()
    accepted = ~np.logical_or.reduce(tuple(reasons.values()))
    expanded_weights = _frame_broadcast(effective, shape, "weights")
    sample_weights = np.where(accepted, expanded_weights, 0.0)
    weight_sum = np.sum(sample_weights, axis=0)
    coverage = np.sum(accepted, axis=0, dtype=np.int64)
    total = np.sum(np.where(accepted, output, 0.0) * sample_weights, axis=0)
    image = np.full(shape[1:], np.nan, dtype=np.float64)
    np.divide(total, weight_sum, out=image, where=weight_sum > 0)
    weighted_zero_only = ((coverage == 0) & np.any(statistical_survivors, axis=0)
                          if weights is not None else np.zeros(shape[1:], dtype=bool))
    image[weighted_zero_only] = 0.0
    fallback_used = np.zeros(shape[1:], dtype=bool)
    empty = (coverage == 0) & ~weighted_zero_only
    if cfg.empty_pixel == "raise" and np.any(empty):
        raise ValueError("integration produced pixels with no accepted samples")
    if cfg.empty_pixel == "median":
        fallback_valid = ~(reasons["invalid_geometry"] | reasons["nonfinite_input"]
                           | reasons["nonfinite_normalization"] | reasons["excluded_weight"])
        flat_output = output.reshape(shape[0], -1)
        flat_valid = fallback_valid.reshape(shape[0], -1)
        for pixel in np.flatnonzero(empty.ravel()):
            samples = flat_output[flat_valid[:, pixel], pixel]
            if len(samples):
                image.ravel()[pixel] = np.median(samples)
                fallback_used.ravel()[pixel] = True
    range_transform: dict[str, float] | None = None
    if cfg.output_range == "imageintegration":
        # The native default result image is Float32 before its global range
        # operation. Preserve those arithmetic boundaries, including the
        # single-precision subtraction used by PCL FloatImage::Rescale.
        image = image.astype(np.float32).astype(np.float64)
    if cfg.output_range == "clip":
        image = np.clip(image, 0.0, 1.0)
    elif cfg.output_range in {"rescale", "imageintegration"} and np.any(np.isfinite(image)):
        lo, hi = float(np.nanmin(image)), float(np.nanmax(image))
        if lo < 0 or hi > 1:
            if cfg.output_range == "imageintegration" and lo >= 0:
                image = (image.astype(np.float32) / np.float32(hi)).astype(np.float64)
                range_transform = {"offset": 0.0, "scale": 1.0 / hi}
            elif hi == lo:
                if cfg.output_range == "imageintegration":
                    image = np.clip(image, 0.0, 1.0)
                    range_transform = {"offset": 0.0, "scale": 0.0}
                else:
                    raise IntegrationSemanticsError("constant out-of-range image rescaling is undefined")
            else:
                if cfg.output_range == "imageintegration":
                    differences = image.astype(np.float32) - np.float32(lo)
                    image = (differences.astype(np.float64) * (1.0 / (hi - lo))).astype(
                        np.float32).astype(np.float64)
                else:
                    image = (image - lo) / (hi - lo)
                range_transform = {"offset": lo, "scale": 1.0 / (hi - lo)}
    return IntegrationResult(
        image, accepted, candidates, reasons, coverage, weight_sum, effective, output, rejection,
        fallback_used,
        {
            "implementation": "numpy_injected_integration_v1",
            "native_equivalence": "not_certified",
            "rejection": cfg.rejection,
            "esd_rule": cfg.esd_rule if cfg.rejection == "gesd" else None,
            "output_normalization": {"mode": out_norm.mode, "source": out_norm.source},
            "rejection_normalization": {"mode": rej_norm.mode, "source": rej_norm.source},
            "local_rejection_shifted_rows": shifted_rows,
            "local_rejection_shift_scope": "eligible_frames_and_complete_image_row",
            "weights_source": weights_source,
            "range_space": "after_pedestal_subtraction_before_normalization",
            "range_endpoints": "inclusive_rejection",
            "pedestal_subtracted": cfg.subtract_pedestals,
            "output_range": cfg.output_range,
            "output_range_transform": range_transform,
            "empty_pixel": cfg.empty_pixel,
            "fallback_pixel_count": int(np.count_nonzero(fallback_used)),
            "weighted_zero_only_pixel_count": int(np.count_nonzero(weighted_zero_only)),
            "candidate_mask_meaning": ("all_sequential_ESD_candidates_before_significance"
                                       if cfg.rejection == "gesd" else "rejection_candidates"),
            "precision": "float64",
            "sample_precision": cfg.sample_precision,
        },
    )
