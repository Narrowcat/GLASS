"""Independent FastIntegration global matching and its dedicated CUDA RANSAC.

This module preserves FI catalog/score/random ordering. StarAlignment's robust
estimator is a different algorithm and is not used here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import secrets
from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike

from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend
from glass.engine.wbpp_registration_gpu import RegistrationError, _catalog


@dataclass(frozen=True)
class FastRegistrationSettings:
    max_stars: int = 100
    descriptors_per_star: int = 20
    descriptor_tolerance: float = .05
    ransac_tolerance: float = 2.
    ransac_max_iterations: int = 2000
    maximize_inliers: float = 1.
    maximize_overlap: float = 1.
    maximize_regularity: float = 1.
    minimize_error: float = 1.
    # WBPP FI's outer frame concurrency normally disables nested RANSAC workers.
    worker_count: int = 1

    def validate(self) -> None:
        for name, maximum, minimum in (("max_stars", 262144, 0),
                                       ("descriptors_per_star", 200, 1),
                                       ("ransac_max_iterations", 10000, 1),
                                       ("worker_count", 1024, 0)):
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
        for name, maximum, positive in (("descriptor_tolerance", .5, True),
                                        ("ransac_tolerance", 100., True),
                                        ("maximize_inliers", 1e6, False),
                                        ("maximize_overlap", 1e6, False),
                                        ("maximize_regularity", 1e6, False),
                                        ("minimize_error", 1e6, False)):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value > maximum
                    or (value <= 0 if positive else value < 0)):
                raise ValueError(f"invalid {name}")


def _workers(settings: FastRegistrationSettings, seeds: Sequence[int] | None):
    if seeds is not None:
        values = tuple(seeds)
        if not 1 <= len(values) <= 1024 or any(type(v) is not int or not 0 < v < 2**64 for v in values):
            raise ValueError("worker_seeds must contain 1..1024 nonzero uint64 integers")
        if settings.worker_count and settings.worker_count != len(values):
            raise ValueError("worker_count must match worker_seeds length")
        return np.asarray(values, dtype=np.uint64), "explicit_replay"
    available = max(1, os.cpu_count() or 1)
    count = settings.worker_count
    if not count:
        n = settings.ransac_max_iterations
        count = 1 if n <= 35 or available <= 1 else (min(available, n) if n // available >= 35 else max(1, n // 35))
    return np.asarray([secrets.randbelow(2**64 - 1) + 1 for _ in range(count)], dtype=np.uint64), "host_entropy"


def _match(reference_xy: ArrayLike, source_xy: ArrayLike, settings: FastRegistrationSettings,
           seeds: Sequence[int] | None, paired: bool) -> dict[str, Any]:
    settings.validate()
    minimum = 8 if paired else 5
    r = _catalog(reference_xy, "reference", minimum)
    s = _catalog(source_xy, "source", minimum)
    if paired and r.shape != s.shape:
        raise ValueError("paired catalogs must have equal shapes")
    input_counts = [len(r), len(s)]
    effective_limit = settings.max_stars or 2000
    if not paired:
        r, s = r[:effective_limit], s[:effective_limit]
        if min(len(r), len(s)) < 5:
            raise RegistrationError("fewer than five retained FI stars", {"success": False, "failure_code": 1})
        if len(r) * len(s) > 100_000_000:
            raise ValueError("FI vote matrix exceeds 100 million entries")
    worker_seeds, seed_source = _workers(settings, seeds)
    native = _backend()
    if not getattr(native, "cuda_fast_registration", False):
        raise CUDAUnavailableError("installed CUDA module lacks FastIntegration registration")
    weights = [settings.maximize_inliers, settings.maximize_overlap,
               settings.maximize_regularity, settings.minimize_error]
    raw = dict(native.fast_registration(r, s, worker_seeds, weights,
        settings.descriptors_per_star, settings.descriptor_tolerance,
        settings.ransac_tolerance, settings.ransac_max_iterations, paired))
    audit = dict(raw["summary"])
    audit.update(backend="cuda", native_runtime_required=False, cpu_numerical_fallback=False,
        matrix_direction="reference_to_source", settings=asdict(settings),
        algorithm="FI_xorshift1024_four_point_DLT_weighted_quality",
        catalog_input_counts=input_counts, catalog_retained_counts=[len(r), len(s)],
        effective_max_stars=effective_limit if not paired else None,
        worker_count=len(worker_seeds), worker_seeds=[int(v) for v in worker_seeds],
        seed_source=seed_source,
        automatic_workers="independent_host_cpu_count; native_PI_running_thread_state_is_not_read",
        wbpp_equivalence="not_certified")
    if not audit["success"]:
        raise RegistrationError("FI global point matching failed", audit)
    pairs = np.asarray(raw["pair_indices"], dtype=np.int32)
    ids = np.asarray(raw["inlier_indices"], dtype=np.int32)
    return {"matrix": np.asarray(raw["matrix"], dtype=np.float64),
            "inverse_matrix": np.asarray(raw["inverse_matrix"], dtype=np.float64),
            "pair_indices": pairs, "inlier_indices": ids,
            "inlier_pair_indices": pairs[ids].copy(),
            "residuals": np.asarray(raw["residuals"], dtype=np.float64), "audit": audit}


def match_fast_catalogs(reference_xy: ArrayLike, source_xy: ArrayLike, *,
        settings: FastRegistrationSettings | None = None,
        worker_seeds: Sequence[int] | None = None) -> dict[str, Any]:
    """Match complete flux-ranked FI catalogs, with independent prefix limits."""
    return _match(reference_xy, source_xy, settings or FastRegistrationSettings(), worker_seeds, False)


def fit_fast_correspondences(reference_xy: ArrayLike, source_xy: ArrayLike, *,
        settings: FastRegistrationSettings | None = None,
        worker_seeds: Sequence[int] | None = None) -> dict[str, Any]:
    """Run the dedicated FI robust engine on at least eight ordered point pairs."""
    return _match(reference_xy, source_xy, settings or FastRegistrationSettings(), worker_seeds, True)
