"""CPU-only regression for the measurement RCR Double-sort padding sentinel.

No CUDA import, compilation, or device execution. Finite deviation samples are
held identical in both variants, so all observed rank changes come from padding.
The compare-exchange stages match sort_deviations; exchanges within a stage are
disjoint, so vectorized CPU execution has the same effect as the 128 CUDA lanes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def bitonic_rows(values: np.ndarray) -> np.ndarray:
    """Execute the original Double comparison/swap network on independent rows."""
    result = values.copy()
    padded = result.shape[1]
    assert padded > 0 and padded & (padded - 1) == 0
    indices = np.arange(padded)
    span = 2
    while span <= padded:
        distance = span // 2
        while distance:
            other = indices ^ distance
            left = indices[other > indices]
            right = other[other > indices]
            a, b = result[:, left].copy(), result[:, right].copy()
            ascending = (left & span) == 0
            exchange = np.where(ascending, a > b, a < b)
            result[:, left] = np.where(exchange, b, a)
            result[:, right] = np.where(exchange, a, b)
            distance //= 2
        span *= 2
    return result


def legacy_df64_padding() -> tuple[float, float, float]:
    """Reproduce the pre-fix shared df64(double) constructor and to_double."""
    with np.errstate(invalid="ignore"):
        high = np.float32(np.inf)
        low = np.float32(np.float64(np.inf) - np.float64(high))
        stored = np.float64(high) + np.float64(low)
    assert np.isposinf(high) and np.isnan(low) and np.isnan(stored)
    return float(high), float(low), float(stored)


def finite_samples(counts: np.ndarray, padded: int, pattern: str) -> np.ndarray:
    indices = np.arange(padded, dtype=np.int64)[None, :]
    if pattern == "v_shaped":
        # Deviations from the median of a sorted, evenly spaced [0,1] row.
        return np.abs(indices / (counts[:, None] - 1) - 0.5)
    # Odd-multiplier permutation of a power-of-two domain, with exact positive
    # integer Double values. These stand for already-computed finite deviations.
    values = ((37 * indices + 17 * counts[:, None]) & (padded - 1)) + 1
    if pattern == "ties":
        values //= 16
    return values.astype(np.float64)


def regression(counts: list[int], pattern: str, batch_rows: int = 64) -> dict:
    bad_padding = legacy_df64_padding()[2]
    stats = {
        "pattern": pattern,
        "cases": 0,
        "non_power_of_two_cases": 0,
        "bad_sort_mismatch_cases": 0,
        "bad_rank_mismatch_cases": 0,
        "bad_fit_prefix_mismatch_cases": 0,
        "bad_nan_in_active_prefix_cases": 0,
        "fixed_sort_mismatch_cases": 0,
        "fixed_rank_mismatch_cases": 0,
        "power_of_two_sort_mismatch_cases": 0,
        "counterexamples": [],
    }
    for padded in (1 << k for k in range(6, 14)):
        group = [n for n in counts if (1 << (n - 1).bit_length()) == padded]
        for offset in range(0, len(group), batch_rows):
            ns = np.asarray(group[offset:offset + batch_rows], dtype=np.int64)
            samples = finite_samples(ns, padded, pattern)
            active = np.arange(padded)[None, :] < ns[:, None]
            reference_input = np.where(active, samples, np.inf)
            reference = np.sort(reference_input, axis=1)
            bad = bitonic_rows(np.where(active, samples, bad_padding))
            fixed = bitonic_rows(reference_input)
            for row, n64 in enumerate(ns):
                n = int(n64)
                rank = int(0.683 * n)
                fit_count = int(0.683 * n + 0.317)
                bad_sort = not np.array_equal(bad[row, :n], reference[row, :n])
                bad_rank = bad[row, rank] != reference[row, rank]
                bad_fit = not np.array_equal(bad[row, :fit_count], reference[row, :fit_count])
                fixed_sort = not np.array_equal(fixed[row, :n], reference[row, :n])
                fixed_rank = fixed[row, rank] != reference[row, rank]
                stats["cases"] += 1
                stats["non_power_of_two_cases"] += bool(n & (n - 1))
                stats["bad_sort_mismatch_cases"] += bad_sort
                stats["bad_rank_mismatch_cases"] += bool(bad_rank)
                stats["bad_fit_prefix_mismatch_cases"] += bad_fit
                stats["bad_nan_in_active_prefix_cases"] += bool(np.isnan(bad[row, :n]).any())
                stats["fixed_sort_mismatch_cases"] += fixed_sort
                stats["fixed_rank_mismatch_cases"] += bool(fixed_rank)
                if n & (n - 1) == 0:
                    stats["power_of_two_sort_mismatch_cases"] += bad_sort
                if bad_rank and (len(stats["counterexamples"]) < 8 or n == 4969):
                    stats["counterexamples"].append({
                        "n": n, "padded": padded, "rank": rank,
                        "expected": float(reference[row, rank]),
                        "bad": float(bad[row, rank]), "fixed": float(fixed[row, rank]),
                        "bad_prefix_mismatched_positions": int(np.count_nonzero(bad[row, :n] != reference[row, :n])),
                    })
                assert not fixed_sort and not fixed_rank, (n, pattern, "fixed padding")
    assert stats["cases"] == len(counts)
    assert stats["bad_nan_in_active_prefix_cases"] == 0
    assert stats["power_of_two_sort_mismatch_cases"] == 0
    assert stats["bad_sort_mismatch_cases"] > 0 and stats["bad_rank_mismatch_cases"] > 0
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--exhaustive", action="store_true", help="Cover every count in [64,8192].")
    args = parser.parse_args()
    precision_path = ROOT / "cpp/include/wbpp_measurement_rcr_precision.cuh"
    precision = precision_path.read_bytes()
    assert b"Real(CUDART_INF)" not in precision
    assert b"deviations[k]=CUDART_INF;" in precision
    counts = list(range(64, 8193)) if args.exhaustive else [64, 65, 100, 127, 128, 129, 255, 256, 257, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097, 4969, 8191, 8192]
    # Repeated values exercise equality comparisons without changing selection.
    tie_counts = [65, 100, 127, 129, 257, 513, 1025, 2049, 4097, 4969, 8191]
    report = {
        "gpu_execution": False, "compilation": False,
        "finite_input_variant": "identical Double deviation values; only padding changes",
        "legacy_df64_inf_conversion": {"high": "+inf", "low": "NaN", "to_double": "NaN"},
        "mechanism": "NaN comparisons are false, freezing padding slots and skipping required descending-stage exchanges; finite active values remain finite but incorrectly ordered.",
        "source": str(precision_path), "source_sha256": hashlib.sha256(precision).hexdigest(),
        "original_sort_source": str(ROOT / "cpp/include/wbpp_measurement_rcr_cooperative.cuh"),
        "distinct": regression(counts, "distinct"), "ties": regression(tie_counts, "ties"),
        "v_shaped": regression(tie_counts, "v_shaped"),
        "limitation": "CPU proof of sort/rank corruption only; fullR1 scientific changes and timing attribution require root-run GPU A/B.",
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
