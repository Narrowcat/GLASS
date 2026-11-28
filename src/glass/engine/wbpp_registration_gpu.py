"""Independent CUDA polygon matching and robust projective registration.

Coordinate direction is always reference/output -> source, suitable for inverse
resampling. Native models/XDRZ files and PixInsight executables are never read.
The audit exposes the still-unverified differences; this is not a certification
of complete StarAlignment equivalence.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
import math
import os
import threading
import time
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend


def decode_star_alignment_uint16(image: ArrayLike) -> np.ndarray:
    """Decode original unsigned 16-bit samples at StarAlignment's input boundary.

    PCL FloatPixelTraits::ToSample(uint16) rounds the reciprocal to Float32
    before multiplying. Float64 division followed by a cast differs for 512
    possible codes and changes measured centroids on real raw FITS images.
    This host operation is file-sample decoding, not a numerical CPU fallback.

    Use only when native SA receives the original UInt16 image. Calibrated,
    LPS/CC-produced and other floating-point intermediate images already have
    their own sample values and must not pass through this conversion.
    The FITS reader must first apply its unsigned BZERO convention.
    """
    source = np.asarray(image)
    if source.ndim != 2 or min(source.shape) == 0:
        raise ValueError("StarAlignment UInt16 decoding requires a nonempty 2D plane")
    if source.dtype.kind != "u" or source.dtype.itemsize != 2:
        raise ValueError("StarAlignment UInt16 decoding requires original uint16 samples")
    pixels = np.ascontiguousarray(source, dtype=np.float32)
    pixels *= np.float32(1) / np.float32(65535)
    return pixels


class RegistrationError(RuntimeError):
    """An explicit scientific failure, with no identity/similarity fallback."""

    code = "registration_failed"

    def __init__(self, message: str, audit: dict[str, Any]):
        super().__init__(message)
        self.audit = audit


class RegistrationWorkspaceError(RuntimeError):
    """An admission/context failure, never a scientific retry trigger."""

    def __init__(self, message: str, code: str, audit: dict[str, Any]):
        super().__init__(message)
        self.code = code
        self.audit = audit


@dataclass(frozen=True)
class RegistrationSettings:
    polygon_sides: int = 5
    max_stars: int = 0
    descriptors_per_star: int = 20
    descriptor_tolerance: float = 0.05
    ransac_tolerance: float = 1.9
    ransac_max_iterations: int = 2000
    seed: int = 0x5A20260921
    use_scale_differences: bool = False
    scale_tolerance: float = 0.1
    rigid_transformations: bool = False
    use_triangles: bool = False
    distortion_correction: bool = False

    def validate(self) -> None:
        if type(self.polygon_sides) is not int or self.polygon_sides != 5:
            raise ValueError("this audited descriptor implementation supports pentagons only")
        for name, value, minimum, maximum in (
            ("max_stars", self.max_stars, 0, 262144),
            ("descriptors_per_star", self.descriptors_per_star, 1, 200),
            ("ransac_max_iterations", self.ransac_max_iterations, 1, 10000),
            ("seed", self.seed, 1, 2**64 - 1),
        ):
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
        for name, value, maximum in (
            ("descriptor_tolerance", self.descriptor_tolerance, 0.5),
            ("ransac_tolerance", self.ransac_tolerance, 100),
            ("scale_tolerance", self.scale_tolerance, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite positive number")
            if not 0 < value <= maximum or not math.isfinite(value):
                raise ValueError(f"{name} must lie in (0, {maximum}]")
        if type(self.use_scale_differences) is not bool:
            raise ValueError("use_scale_differences must be boolean")
        if type(self.rigid_transformations) is not bool:
            raise ValueError("rigid_transformations must be boolean")
        if type(self.use_triangles) is not bool:
            raise ValueError("use_triangles must be boolean")
        if type(self.distortion_correction) is not bool:
            raise ValueError("distortion_correction must be boolean")


def _catalog(xy: ArrayLike, role: str = "catalog", minimum: int = 5) -> np.ndarray:
    a = np.asarray(xy, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or a.shape[0] > 262144:
        raise ValueError("catalog must have shape (N, 2), with 0 <= N <= 262144")
    if not np.isfinite(a).all() or np.any(np.abs(a) > 1e7):
        raise ValueError("catalog coordinates must be finite with absolute value <= 1e7")
    if a.shape[0] < minimum:
        raise RegistrationError(f"fewer than {minimum} detected stars", {
            "backend": "cuda", "gpu_executed": False,
            "native_runtime_required": False, "cpu_numerical_fallback": False,
            "wbpp_equivalence": "not_certified", "catalog_role": role,
            "detected_stars": int(a.shape[0]),
            "failure_reason": "insufficient_detected_stars",
            "summary": {"success": False, "pairs": 0, "failure_code": 1},
        })
    return np.ascontiguousarray(a)


def _native():
    native = _backend()
    if not getattr(native, "cuda_registration", False):
        raise CUDAUnavailableError("installed CUDA module lacks independent registration kernels")
    return native


def polygon_descriptors(xy: ArrayLike, *, descriptors_per_star: int = 20, deduplicate: bool = False) -> dict[str, Any]:
    """Return audited Float32 six-coordinate pentagons and original vertex IDs."""
    settings = RegistrationSettings(descriptors_per_star=descriptors_per_star)
    settings.validate()
    if type(deduplicate) is not bool:
        raise ValueError("deduplicate must be boolean")
    return dict(_native().registration_descriptors(_catalog(xy), descriptors_per_star, deduplicate))


def triangle_descriptors(xy: ArrayLike, *, descriptors_per_star: int = 20,
                         use_scale_differences: bool = False, deduplicate: bool = False) -> dict[str, Any]:
    """Native canonical triangles: two Float64 ratios and ordered vertex IDs."""
    settings = RegistrationSettings(descriptors_per_star=descriptors_per_star,
                                    use_triangles=True, use_scale_differences=use_scale_differences)
    settings.validate()
    if type(deduplicate) is not bool:
        raise ValueError("deduplicate must be boolean")
    return dict(_native().registration_triangle_descriptors(
        _catalog(xy, minimum=3), descriptors_per_star, use_scale_differences, deduplicate))


def _finish(raw: dict[str, Any], settings: RegistrationSettings, *, paired: bool) -> dict[str, Any]:
    summary = dict(raw["summary"])
    for key, value in summary.items():
        if isinstance(value, float) and not math.isfinite(value):
            summary[key] = None
    count = int(summary["pairs"])
    audit = {
        "backend": "cuda",
        "native_runtime_required": False,
        "cpu_numerical_fallback": False,
        "matrix_direction": "reference_to_source",
        "matrix_dtype": "float64",
        "settings": asdict(settings),
        "candidate_input": "paired_catalog" if paired else ("independent_triangle_descriptor_votes" if settings.use_triangles else "independent_polygon_descriptor_votes"),
        "descriptor_evidence": "ImageRegistration-1.5.4.0 RVA 0x8301b0/0x251270" if settings.use_triangles else "ImageRegistration-1.5.4.0 RVA 0x37a70/0x7f79e0",
        "effective_descriptor_tolerance": float(np.float32(0.003 if settings.use_triangles else settings.descriptor_tolerance)),
        "fit": "rigid_covariance_2x2_svd" if settings.rigid_transformations else "normalized_householder_qr_dlt_adaptive_bidiagonal_jacobi_svd",
        "search": "local_rigid_growth_prosac_msac" if settings.rigid_transformations else "local_similarity_growth_prosac_msac_projective_fallback",
        "wbpp_equivalence": "not_certified",
        "remaining_native_differences": [
            "inputs and combinations outside recorded native validation remain uncertified",
        ],
        "reported_inlier_criterion": "absolute residual in each axis <= ransac_tolerance",
        "fit_inlier_criterion": "squared Euclidean residual <= ransac_tolerance squared",
        "summary": summary,
    }
    if not summary["success"]:
        minimum = 3 if settings.rigid_transformations else 8
        model = "rigid" if settings.rigid_transformations else "projective"
        reason = f"fewer than {minimum} usable point pairs" if summary["failure_code"] == 1 else f"no significant, well-conditioned {model} model"
        raise RegistrationError(reason, audit)
    return {
        "matrix": np.asarray(raw["matrix"], dtype=np.float64),
        "pair_indices": np.asarray(raw["pair_indices"], dtype=np.int32)[:count].copy(),
        "votes": np.asarray(raw["votes"], dtype=np.int32)[:count].copy(),
        "inlier_mask": np.asarray(raw["inlier_mask"], dtype=bool)[:count].copy(),
        "residuals": np.asarray(raw["residuals"], dtype=np.float64)[:count].copy(),
        "audit": audit,
    }


def _catalog_limit(reference_count: int, source_count: int, max_stars: int, slot: int = 2000, *, distortion: bool = False) -> int:
    """Native non-distortion catalog selection (RVA 0x8174c0..0x817620)."""
    if max_stars:
        return max_stars
    smaller, larger = min(reference_count, source_count), max(reference_count, source_count)
    if smaller >= slot:
        return slot
    return min(larger, (5 * smaller) // 4) if smaller > (24 if distortion else 9) else larger


_NATIVE_AUTO_STAR_LIMITS = (2000, 250, 125, 60, 30, 15, 8, 500, 1000,
                            3000, 5000, 8000, 12000, 18000, 24000, 32000)


def _catalog_attempts(nr: int, ns: int, maximum: int, *, distortion: bool = False):
    """Exact non-distortion native retry schedule; no repeated prefix pairs."""
    slots = (maximum,) if maximum else _NATIVE_AUTO_STAR_LIMITS
    seen = set()
    for index, slot in enumerate(slots):
        if index and slot > max(nr, ns):
            continue
        limit = _catalog_limit(nr, ns, maximum, slot, distortion=distortion)
        counts = min(nr, limit), min(ns, limit)
        if counts in seen:
            continue
        seen.add(counts)
        yield limit, *counts


def registration_workspace_estimate(
    reference_count: int, source_count: int, settings: RegistrationSettings | None = None,
    *, cooperative_sort: bool = False,
) -> dict[str, Any]:
    """Pure conservative reservation covering native retries and TPS/DDM.

    Counts precede the unchanged star-selection schedule. The native allocator
    enforces the actual cap; this estimate is not a measured peak or a promise
    about CUDA driver storage or future Thrust versions. Includes descriptors,
    dense/sparse votes, QR, Thrust scratch allowance, and up to 4000 TPS nodes.
    """
    for name, count in (("reference_count", reference_count), ("source_count", source_count)):
        if type(count) is not int or not 0 <= count <= 262144:
            raise ValueError(f"{name} must be an integer in [0,262144]")
    if type(cooperative_sort) is not bool:
        raise ValueError("cooperative_sort must be boolean")
    settings = settings or RegistrationSettings()
    settings.validate()
    effective_max_stars = 0 if settings.distortion_correction else settings.max_stars
    attempts, vote_guarded = [], []
    minimum = 3 if settings.use_triangles else 5
    for limit, nr, ns in _catalog_attempts(reference_count, source_count, effective_max_stars,
                                          distortion=settings.distortion_correction):
        if min(nr, ns) < minimum:
            continue
        if nr * ns > 100_000_000:
            vote_guarded.append({"limit": limit, "reference_retained": nr, "source_retained": ns})
            break  # Execution likewise raises here; it does not alter maxStars.
        per = settings.descriptors_per_star
        rp = min(per, (nr-1)//2 if settings.use_triangles else nr-4)
        sp = min(per, (ns-1)//2 if settings.use_triangles else ns-4)
        rd, sd, votes = nr*rp, ns*sp, nr*ns
        descriptors = 96*(rd+sd) + 4*max(nr*(rp+3), ns*(sp+3))
        vote_storage = 20*votes + 16*(nr+ns)  # dense4 + index4 + sparse12
        # Two queues of 16-byte partitions. Only ranges longer than 256
        # elements enter the frontier; their slices are disjoint. Metadata
        # sorting is sequential with descriptor/Thrust scratch scopes.
        vote_sort = 2 * (votes // 257 + 1) * 16 + 8 if votes > 256 else 0
        descriptor_count = max(rd, sd)
        descriptor_sort = 2 * (descriptor_count // 257 + 1) * 16 + 8 if descriptor_count > 256 else 0
        if cooperative_sort:
            # Two int64 stop-index arrays. Sorting scopes finish before the
            # next metadata sort, so only their maximum is simultaneously live.
            if votes > 256:
                vote_sort += 16 * votes
            if descriptor_count > 256:
                descriptor_sort += 16 * descriptor_count
        catalog_and_qr = 512*(nr+ns) + 4096
        # The solver retains fixed-24 neighbor lists and prepares only the
        # first 50 local-search requests. Counts key immutable p/n/query state.
        neighbor_cache = 4 * (75 * nr + 52)  # extra beyond original 3*nr work
        temporary = 32*(votes+rd+sd) + 4*1024**2
        attempts.append({"limit": limit, "reference_retained": nr, "source_retained": ns,
                         "descriptor_bytes": descriptors, "vote_bytes": vote_storage,
                         "vote_sort_workspace_bytes": vote_sort,
                         "descriptor_sort_workspace_bytes": descriptor_sort,
                         "catalog_and_qr_bytes": catalog_and_qr,
                         "neighbor_cache_workspace_bytes": neighbor_cache,
                         "thrust_temporary_allowance_bytes": temporary,
                         "workspace_bytes": descriptors+vote_storage+max(vote_sort, descriptor_sort)+catalog_and_qr+neighbor_cache+temporary})
    distortion = 0
    nodes = min(source_count, 4000) if settings.distortion_correction else 0
    if settings.distortion_correction and source_count >= 3 and reference_count >= 3:
        # 2048/catalog point bounds simultaneous outer/QR/simplifier/node data;
        # four final splines remain live during construction of the final one.
        distortion = 2048*(reference_count+source_count) + 4*(3*nodes+3)*8 + 4096
        # Simplifier private r/ar/s/inlier slices are packed by node length.
        # Catalog coordinates are bounded by 1e7 and subdivision stops at
        # 1e-8; 64 visits per point conservatively cover every tree level.
        distortion += (3 * 8 + 4) * 64 * source_count + 4 * (2 * source_count + 3)
        if nodes < 2000:
            distortion += 8*(nodes*nodes+8*nodes+4)
        else:
            batches = (nodes+15)//16  # balanced KD groups <=32 and >=16
            coarse = min(nodes, 4096, int(.16*nodes+10))
            distortion += (17*batches*nodes + 24*nodes*(nodes+3) + 24*nodes*nodes
                           + 8*min(nodes, 1000)*nodes + 8*(coarse*coarse+8*coarse+4)
                           + 8*32*(3*nodes+3) + 2048*nodes + 65536)
            # Terms: neighborhood arrays; CSR+transpose; local factor/K/dense
            # fallback; LU groups; coarse factor; cardinal and GMRES storage.
    matching = max((a["workspace_bytes"] for a in attempts), default=0)
    workspace = max(matching, distortion, 4096)
    return {"workspace_bytes": workspace, "workspace_limit_bytes": workspace,
            "matching_workspace_bytes": matching, "distortion_workspace_bytes": distortion,
            "bound_kind": "conservative_reservation_with_native_allocation_cap",
            "measured_peak": False, "includes_driver_context_storage": False,
            "required_cuda_stack_bytes_per_thread": 32768 if settings.distortion_correction else 0,
            "effective_max_stars": effective_max_stars, "max_spline_nodes": nodes,
            "catalog_attempts": attempts, "vote_guarded_attempts": vote_guarded,
            "metadata_only": True, "image_transfer_bytes": 0,
            "cooperative_sort_planned": cooperative_sort}


def _workspace_summary(calls: list[dict[str, Any]], limit: int) -> dict[str, Any]:
    return {"limit_bytes": limit, "peak_bytes": max((c["peak_bytes"] for c in calls), default=0),
            "allocations": sum(c["allocations"] for c in calls),
            "live_bytes_after_call": sum(c["live_bytes_after_call"] for c in calls),
            **{k: sum(c[k] for c in calls) for k in
               ("h2d_bytes", "d2h_bytes", "d2d_bytes", "unclassified_default_copy_bytes")},
            "compute_stream": "default", "accounting_domain": "workspace_anchor",
            "allocation_cap_enforced": True, "image_transfer_bytes": 0, "calls": calls.copy()}


def _match_catalogs_impl(
    reference_xy: ArrayLike, source_xy: ArrayLike, *, settings: RegistrationSettings | None = None,
    source_star_bounds: ArrayLike | None = None,
    workspace_anchor=None, workspace_limit_bytes: int | None = None, build_distortion: bool = True,
) -> dict[str, Any]:
    """Match flux-ranked catalogs with native automatic or explicit star limits.

    Catalogs must arrive in descending flux order, as supplied by the GPU star
    detector. The audit records all attempted limits and retained sizes; pair
    indices refer to the original inputs. All geometric work runs on CUDA.
    """
    settings = settings or RegistrationSettings()
    settings.validate()
    if workspace_limit_bytes is not None and (type(workspace_limit_bytes) is not int or not 1 <= workspace_limit_bytes < 2**63):
        raise ValueError("workspace_limit_bytes must be a positive Int64 or None")
    if workspace_anchor is None and workspace_limit_bytes is not None:
        raise ValueError("workspace_limit_bytes requires workspace_anchor")
    minimum = 3 if settings.use_triangles else 5
    r, s = _catalog(reference_xy, "reference", minimum), _catalog(source_xy, "source", minimum)
    bounds = None
    if settings.distortion_correction:
        if source_star_bounds is None:
            raise ValueError("distortion correction requires the complete PSF source star bounds")
        bounds = np.asarray(source_star_bounds, dtype=np.float64)
        if bounds.shape != (len(s), 4) or not np.isfinite(bounds).all():
            raise ValueError("source_star_bounds must have finite shape (N,4)")
        if np.any(bounds[:, 2:] <= bounds[:, :2]):
            raise ValueError("source star bounds must have positive width and height")
        bounds = np.ascontiguousarray(bounds)
    native = _native()
    workspace_calls: list[dict[str, Any]] = []
    workspace_kwargs = {}
    if workspace_anchor is not None:
        if not getattr(native, "cuda_registration_workspace", False):
            raise CUDAUnavailableError("installed CUDA module must be rebuilt for registration metadata workspaces")
        if not isinstance(workspace_anchor, native.DeviceTensor):
            raise TypeError("workspace_anchor must be a job-owned DeviceTensor")
        if workspace_limit_bytes is None:
            workspace_limit_bytes = registration_workspace_estimate(len(r), len(s), settings,
                cooperative_sort=bool(getattr(native, "cuda_registration_cooperative_sort", False)))["workspace_bytes"]
        workspace_kwargs = {"workspace_anchor": workspace_anchor, "workspace_limit_bytes": workspace_limit_bytes}

    def call_with_workspace(function, *args):
        try:
            return dict(function(*args, **workspace_kwargs))
        except RuntimeError as exc:
            if workspace_anchor is None or not hasattr(exc, "audit"):
                raise
            workspace_calls.append(dict(exc.audit))
            raise RegistrationWorkspaceError(str(exc), getattr(exc, "code", "registration_workspace_execution_failed"),
                                             _workspace_summary(workspace_calls, workspace_limit_bytes)) from exc

    attempts = []
    last_error = None
    effective_max_stars = 0 if settings.distortion_correction else settings.max_stars
    for limit, nr, ns in _catalog_attempts(len(r), len(s), effective_max_stars, distortion=settings.distortion_correction):
        if nr * ns > 100_000_000:
            raise ValueError("catalog vote matrix exceeds 100 million entries; lower max_stars")
        if min(nr, ns) < minimum:
            raw = {"summary": {"pairs": 0, "success": False, "failure_code": 1}}
        else:
            raw = call_with_workspace(native.registration_catalogs,
                r[:nr], s[:ns], settings.descriptors_per_star, settings.descriptor_tolerance,
                settings.ransac_tolerance, settings.ransac_max_iterations, settings.seed,
                settings.use_scale_differences, settings.scale_tolerance,
                settings.rigid_transformations,
                settings.use_triangles,
            )
            if "device_workspace" in raw:
                workspace_calls.append(dict(raw["device_workspace"]))
        selection = {"max_stars": settings.max_stars, "limit": limit,
                     "effective_max_stars": effective_max_stars,
                     "reference_input": len(r), "source_input": len(s),
                     "reference_retained": nr, "source_retained": ns}
        try:
            result = _finish(raw, settings, paired=False)
        except RegistrationError as exc:
            attempts.append({**selection, "summary": exc.audit["summary"]})
            exc.audit["catalog_selection"] = selection
            exc.audit["catalog_attempts"] = attempts.copy()
            if workspace_anchor is not None:
                exc.audit["device_workspace"] = _workspace_summary(workspace_calls, workspace_limit_bytes)
            last_error = exc
            continue
        attempts.append({**selection, "summary": result["audit"]["summary"]})
        result["audit"]["catalog_selection"] = selection
        result["audit"]["catalog_attempts"] = attempts
        if workspace_anchor is not None:
            result["audit"]["device_workspace"] = _workspace_summary(workspace_calls, workspace_limit_bytes)
        if settings.distortion_correction and build_distortion:
            distortion = call_with_workspace(native.registration_distortion, r, s, bounds, result["matrix"])
            result["audit"]["distortion"] = distortion["audit"]
            if workspace_anchor is not None:
                workspace_calls.append(dict(distortion["audit"]["device_workspace"]))
                result["audit"]["device_workspace"] = _workspace_summary(workspace_calls, workspace_limit_bytes)
            if not distortion["audit"]["success"]:
                raise RegistrationError("distortion model construction failed", result["audit"])
            result["distortion_model"] = distortion["model"]
            result["distortion_pair_indices"] = np.asarray(distortion["pair_indices"], dtype=np.int32)
        return result
    assert last_error is not None
    raise last_error


def match_catalogs(
    reference_xy: ArrayLike, source_xy: ArrayLike, *, settings: RegistrationSettings | None = None,
    source_star_bounds: ArrayLike | None = None,
    workspace_anchor=None, workspace_limit_bytes: int | None = None,
) -> dict[str, Any]:
    """Match complete flux-ranked catalogs with the original native retry schedule."""
    return _match_catalogs_impl(reference_xy, source_xy, settings=settings,
        source_star_bounds=source_star_bounds, workspace_anchor=workspace_anchor,
        workspace_limit_bytes=workspace_limit_bytes)


INITIAL_THREADS_ENV = "GLASS_WBPP_REG_INITIAL_THREADS"
INITIAL_THREADS_DEFAULT = 4


def _initial_threads() -> int:
    """Concurrent per-frame initial matches; 0 and 1 keep the original serial loop.

    Independent of GLASS_WBPP_REG_THREADS, which the native distortion cohort reads.
    """
    text = os.environ.get(INITIAL_THREADS_ENV)
    if text is None:
        return INITIAL_THREADS_DEFAULT
    if not (text.isascii() and text.isdigit()) or int(text) > 64:
        raise ValueError(INITIAL_THREADS_ENV + " must be an integer in [0, 64]")
    return int(text)


def _initial_serial_reason(native, anchor, threads: int, frames: int) -> str | None:
    if threads <= 1:
        return "requested_serial"
    if frames == 1:
        return "single_frame"
    if anchor is None:
        return "no_workspace_anchor"
    # Concurrent native calls are only stream-independent in PTDS builds.
    if getattr(native, "cuda_compute_stream_mode", None) != "per_thread":
        return "stream_mode_not_per_thread"
    try:
        if not anchor.info().get("published", False):
            return "workspace_anchor_not_published"
    except (AttributeError, RuntimeError):
        return "workspace_anchor_publication_unavailable"
    return None


def _retirement_confirmed(audit) -> bool:
    """Every native call of one frame returned its scratch to the shared domain."""
    workspace = audit.get("device_workspace") if isinstance(audit, dict) else None
    calls = workspace.get("calls") if isinstance(workspace, dict) else None
    return isinstance(calls, list) and all(isinstance(c, dict) and c.get("live_bytes_after_call") == 0
        and c.get("retained_bytes_after_call") == 0 and not c.get("cleanup_error") for c in calls)


def _initial_fifo(task, charges: list[int], cap: int, width: int):
    """Run task(i) for every frame under FIFO admission and a shared byte budget.

    Outcomes are ("ok", result), ("scientific", RegistrationError) or
    ("critical", exception), collected by frame index. A charge is refunded only
    after the frame's retirement is confirmed. The first critical outcome stops
    admission; every admitted frame is joined before this returns, and frames
    never admitted keep a None outcome. No exception crosses a Future.
    """
    n = len(charges)
    outcomes: list[Any] = [None] * n
    seconds: list[float | None] = [None] * n
    stop = threading.Event()
    admission_lock = threading.Lock()

    def worker(index):
        start = time.perf_counter()
        try:
            value = task(index)
            outcome = ("ok", value) if _retirement_confirmed(value["audit"]) else ("critical",
                RegistrationWorkspaceError("initial match returned without confirmed workspace retirement",
                    "registration_initial_retirement_unconfirmed", value["audit"]))
        except RegistrationError as error:
            # Same transport as the serial loop: failure data only, no execution frames.
            row = RegistrationError(str(error), error.audit)
            error.__traceback__ = error.__context__ = error.__cause__ = None
            outcome = ("scientific", row) if _retirement_confirmed(row.audit) else ("critical",
                RegistrationWorkspaceError("scientific failure without confirmed workspace retirement",
                    "registration_initial_retirement_unconfirmed", row.audit))
        except BaseException as error:
            outcome = ("critical", error)
        if outcome[0] == "critical":
            with admission_lock:
                stop.set()
        seconds[index] = time.perf_counter() - start
        return outcome

    reserved = reserved_peak = in_flight_peak = 0
    pending: dict[Any, int] = {}
    next_index = 0
    with ThreadPoolExecutor(max_workers=width, thread_name_prefix="glass-reg-initial") as pool:
        while True:
            while next_index < n and len(pending) < width:
                # Stop publication and admission form one ordered decision:
                # no task can be submitted after a critical stop is published.
                with admission_lock:
                    if stop.is_set() or reserved + charges[next_index] > cap:
                        break
                    reserved += charges[next_index]
                    reserved_peak = max(reserved_peak, reserved)
                    pending[pool.submit(worker, next_index)] = next_index
                    in_flight_peak = max(in_flight_peak, len(pending))
                    next_index += 1
            if not pending:
                break
            done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                outcomes[index] = future.result()
                if outcomes[index][0] != "critical":
                    reserved -= charges[index]
            done = future = None
    if next_index < n and not stop.is_set():
        raise RuntimeError("initial admission stalled below the shared workspace budget")
    return outcomes, {"threads": width, "maximum_in_flight": in_flight_peak,
        "reservation_limit_bytes": cap, "reservation_peak_bytes": reserved_peak,
        "reservation_peak_kind": "reserved_upper_bound_not_measured_usage",
        "per_call_workspace_peaks_are_not_concurrent_peak": True,
        "reservation_bytes_after_join": reserved, "frame_seconds": seconds}


def match_catalogs_cohort(reference_xy, source_catalogs, *, source_star_bounds,
        settings=None, workspace_anchor=None, workspace_limit_bytes=None):
    """Keep source-catalog scientific failures in their original result slots."""
    settings = settings or RegistrationSettings()
    settings.validate()
    sources, bounds = list(source_catalogs), list(source_star_bounds)
    if not 1 <= len(sources) <= 64 or len(sources) != len(bounds):
        raise ValueError("cohort requires 1..64 matching source and bounds entries")
    if workspace_limit_bytes is not None and (type(workspace_limit_bytes) is not int or not 1 <= workspace_limit_bytes < 2**63):
        raise ValueError("workspace_limit_bytes must be a positive Int64 or None")
    if workspace_anchor is None and workspace_limit_bytes is not None:
        raise ValueError("workspace_limit_bytes requires workspace_anchor")
    minimum = 3 if settings.use_triangles else 5
    reference = _catalog(reference_xy, "reference", minimum)
    outcomes, active, valid = [None] * len(sources), [], []
    for index, source in enumerate(sources):
        try:
            catalog = _catalog(source, "source", minimum)
        except RegistrationError as error:
            outcomes[index] = RegistrationError(str(error), {**error.audit, "cohort_input_index": index})
            error.__traceback__ = error.__context__ = error.__cause__ = None
            continue
        active.append(index)
        valid.append(catalog)
    # Invalid settings/geometry are never scientific exclusions, including in
    # source rows that have too few stars to match.
    if settings.distortion_correction:
        for source, box in zip(sources, bounds, strict=True):
            box = np.asarray(box, dtype=np.float64)
            if box.shape != (len(source), 4) or not np.isfinite(box).all():
                raise ValueError("source_star_bounds must have finite shape (N,4)")
            if np.any(box[:, 2:] <= box[:, :2]):
                raise ValueError("source star bounds must have positive width and height")
    if not active:
        return outcomes, {"frames": len(sources), "distortion_frames": 0,
            "shared_workspace_accounting": True, "catalog_excluded_indices": list(range(len(sources))),
            "initial_scheduler": {"route": "no_valid_source_catalogs", "gpu_executed": False}}
    rows, cohort = _match_catalogs_cohort_active(reference, valid,
        source_star_bounds=[bounds[i] for i in active], settings=settings,
        workspace_anchor=workspace_anchor, workspace_limit_bytes=workspace_limit_bytes)
    for index, row in zip(active, rows, strict=True):
        outcomes[index] = row
    if len(active) != len(sources):
        cohort = {**cohort, "frames": len(sources), "matched_input_indices": active,
            "catalog_excluded_indices": [i for i in range(len(sources)) if i not in active]}
    return outcomes, cohort


def _match_catalogs_cohort_active(reference_xy, source_catalogs, *, source_star_bounds,
        settings=None, workspace_anchor=None, workspace_limit_bytes=None):
    """Keep frame-specific retries/results, then batch independent distortions.

    Shared workspace traffic is returned once in the cohort audit. Per-frame
    scientific failures remain separate; capacity/context failures abort the
    call and never trigger reduced-star scientific retries.
    """
    settings = settings or RegistrationSettings()
    settings.validate()
    sources, bounds = list(source_catalogs), list(source_star_bounds)
    if not 1 <= len(sources) <= 64 or len(sources) != len(bounds):
        raise ValueError("cohort requires 1..64 matching source and bounds entries")
    r = _catalog(reference_xy, "reference", 3 if settings.use_triangles else 5)
    sources = [_catalog(s, "source", 3 if settings.use_triangles else 5) for s in sources]
    if settings.distortion_correction:
        validated_bounds = []
        for s, b in zip(sources, bounds, strict=True):
            box = np.asarray(b, dtype=np.float64)
            if box.shape != (len(s), 4) or not np.isfinite(box).all():
                raise ValueError("source_star_bounds must have finite shape (N,4)")
            if np.any(box[:, 2:] <= box[:, :2]):
                raise ValueError("source star bounds must have positive width and height")
            validated_bounds.append(np.ascontiguousarray(box))
        bounds = validated_bounds
    native = _native()
    plans = [registration_workspace_estimate(len(r), len(s), settings,
        cooperative_sort=bool(getattr(native, "cuda_registration_cooperative_sort", False)))["workspace_bytes"] for s in sources]
    if workspace_limit_bytes is not None and (type(workspace_limit_bytes) is not int or not 1 <= workspace_limit_bytes < 2**63):
        raise ValueError("workspace_limit_bytes must be a positive Int64 or None")
    if workspace_anchor is None and workspace_limit_bytes is not None:
        raise ValueError("workspace_limit_bytes requires workspace_anchor")
    cap = sum(plans) if workspace_limit_bytes is None else workspace_limit_bytes
    if settings.distortion_correction and not hasattr(_native(), "registration_distortion_cohort"):
        raise CUDAUnavailableError("native module must be rebuilt for distortion cohorts")
    results, active, calls = [], [], []
    threads = _initial_threads()
    serial_reason = _initial_serial_reason(native, workspace_anchor, threads, len(sources))
    scheduler = {"requested_threads": threads, "serial_reason": serial_reason}
    started = time.perf_counter()
    if serial_reason is not None:
        for index, (s, b, plan) in enumerate(zip(sources, bounds, plans, strict=True)):
            try:
                row = _match_catalogs_impl(r, s, settings=settings, source_star_bounds=b,
                    workspace_anchor=workspace_anchor, workspace_limit_bytes=min(plan, cap) if workspace_anchor is not None else None,
                    build_distortion=False)
            except RegistrationError as error:
                # A traceback retains this call's ancestors, including the native
                # producer's borrowed image dictionary. Transport only scientific
                # failure data across the cohort boundary, never execution frames.
                row = RegistrationError(str(error), error.audit)
                error.__traceback__ = error.__context__ = error.__cause__ = None
            results.append(row)
            audit = row.audit if isinstance(row, RegistrationError) else row["audit"]
            if workspace_anchor is not None:
                calls.extend(audit["device_workspace"]["calls"])
            if not isinstance(row, RegistrationError):
                active.append(index)
    else:
        # Frames are independent; results, calls and distortion inputs keep frame order.
        charges = [min(plan, cap) for plan in plans]
        def task(index):
            return _match_catalogs_impl(r, sources[index], settings=settings, source_star_bounds=bounds[index],
                workspace_anchor=workspace_anchor, workspace_limit_bytes=charges[index], build_distortion=False)
        outcomes, telemetry = _initial_fifo(task, charges, cap, min(threads, len(sources)))
        scheduler.update(telemetry)
        critical = [outcome[1] for outcome in outcomes if outcome is not None and outcome[0] == "critical"]
        if critical:
            # Serial order would have raised the lowest failing frame first.
            for other in critical[1:]:
                other.__traceback__ = other.__context__ = other.__cause__ = None
            error, critical, outcomes = critical[0], None, None
            raise error
        for index, (kind, row) in enumerate(outcomes):
            results.append(row)
            calls.extend((row.audit if kind == "scientific" else row["audit"])["device_workspace"]["calls"])
            if kind == "ok":
                active.append(index)
        outcomes = None
    scheduler["wall_seconds"] = time.perf_counter() - started
    cohort = {"frames": len(sources), "distortion_frames": len(active), "shared_workspace_accounting": True,
              "initial_scheduler": scheduler}
    if active and settings.distortion_correction:
        kwargs = {"workspace_anchor": workspace_anchor, "workspace_limit_bytes": cap} if workspace_anchor is not None else {}
        try:
            batch = dict(_native().registration_distortion_cohort(r,
                [sources[i] for i in active], [np.ascontiguousarray(bounds[i], dtype=np.float64) for i in active],
                [results[i]["matrix"] for i in active], **kwargs))
        except RuntimeError as error:
            if workspace_anchor is None or not hasattr(error, "audit"):
                raise
            calls.append(dict(error.audit))
            raise RegistrationWorkspaceError(str(error), getattr(error, "code", "registration_workspace_execution_failed"),
                _workspace_summary(calls, cap)) from error
        cohort.update(batch["cohort"])
        cohort["native_distortion_frames"] = batch["cohort"]["frames"]
        cohort["frames"] = len(sources)
        if workspace_anchor is not None:
            calls.append(dict(batch["cohort"]["device_workspace"]))
        for index, distortion in zip(active, batch["results"], strict=True):
            row = results[index]
            row["audit"]["distortion"] = distortion["audit"]
            row["audit"]["distortion_workspace_accounting"] = "shared_cohort"
            if not distortion["audit"]["success"]:
                results[index] = RegistrationError("distortion model construction failed", row["audit"])
            else:
                row["distortion_model"] = distortion["model"]
                row["distortion_pair_indices"] = np.asarray(distortion["pair_indices"], dtype=np.int32)
    if workspace_anchor is not None:
        cohort["device_workspace"] = _workspace_summary(calls, cap)
    return results, cohort


def fit_correspondences(
    reference_xy: ArrayLike, source_xy: ArrayLike, *, settings: RegistrationSettings | None = None,
) -> dict[str, Any]:
    """Robust CUDA projective fitting of explicitly paired, quality-ranked stars."""
    settings = settings or RegistrationSettings()
    settings.validate()
    if settings.distortion_correction:
        raise ValueError("distortion correction requires complete unpaired catalogs; use match_catalogs")
    minimum = 3 if settings.rigid_transformations else 5
    r, s = _catalog(reference_xy, "reference", minimum), _catalog(source_xy, "source", minimum)
    if r.shape != s.shape:
        raise ValueError("paired catalogs must have equal shapes")
    raw = dict(_native().registration_pairs(
        r, s, settings.ransac_tolerance, settings.ransac_max_iterations, settings.seed,
        settings.rigid_transformations,
    ))
    return _finish(raw, settings, paired=True)


def fit_homography(reference_xy: ArrayLike, source_xy: ArrayLike) -> dict[str, Any]:
    """Direct normalized DLT on paired points, without RANSAC or outlier removal.

    Residuals are Euclidean distances after the projected coordinates are
    rounded, as used by the native fast registration tracker.
    """
    r, s = _catalog(reference_xy, "reference", 4), _catalog(source_xy, "source", 4)
    if r.shape != s.shape:
        raise ValueError("paired catalogs must have equal shapes")
    raw = dict(_native().registration_homography(r, s))
    audit = {"backend": "cuda", "native_runtime_required": False,
             "cpu_numerical_fallback": False, "matrix_direction": "reference_to_source",
             "fit": "normalized_householder_qr_dlt_adaptive_bidiagonal_jacobi_svd",
             "robust_search": False, "points": len(r), "success": bool(raw["success"])}
    if not raw["success"]:
        raise RegistrationError("degenerate homography point configuration", audit)
    return {"matrix": np.asarray(raw["matrix"], dtype=np.float64),
            "inverse_matrix": np.asarray(raw["inverse_matrix"], dtype=np.float64),
            "residuals": np.asarray(raw["residuals"], dtype=np.float64), "audit": audit}


def distortion_grid(model: dict[str, Any], *, reference_shape: tuple[int, int], reverse: bool = False) -> np.ndarray:
    """Evaluate an independent model on the native 8-pixel interpolation grid.

    The returned nodes are unpadded. Use ``interpolate_coordinate_grid`` for
    registered image rows or ``interpolate_grid_points`` for drizzle coordinates.
    For a reverse model, supply the original source image shape as the domain.
    """
    if (len(reference_shape) != 2 or any(type(v) is not int or not 1 <= v <= 1048576 for v in reference_shape)):
        raise ValueError("reference_shape must contain positive integer height and width")
    if type(reverse) is not bool:
        raise ValueError("reverse must be boolean")
    h, w = reference_shape
    return np.asarray(_native().registration_distortion_grid(model, w, h, reverse), dtype=np.float64)


def distortion_grid_device(model: dict[str, Any], anchor, *,
                           reference_shape: tuple[int, int], reverse: bool = False):
    """Publish original Float64 TPS nodes directly in the anchor's job domain.

    The caller reserves the output and the coefficient scratch reported by
    ``distortion_grid_device_requirements`` before invoking this producer.
    Only small immutable TPS coefficients cross the host boundary.
    """
    if (len(reference_shape) != 2 or any(type(v) is not int or not 1 <= v <= 1048576 for v in reference_shape)):
        raise ValueError("reference_shape must contain positive integer height and width")
    if type(reverse) is not bool:
        raise ValueError("reverse must be boolean")
    native = _native()
    if not isinstance(anchor, native.DeviceTensor):
        raise TypeError("anchor must be a job-owned DeviceTensor")
    h, w = reference_shape
    return native.registration_distortion_grid_device(model, w, h, anchor, reverse)


def distortion_grid_device_requirements(model: dict[str, Any], *,
                                        reference_shape: tuple[int, int], reverse: bool = False) -> dict:
    """Exact output and coefficient-workspace bytes; no CUDA allocation."""
    if (len(reference_shape) != 2 or any(type(v) is not int or not 1 <= v <= 1048576 for v in reference_shape)):
        raise ValueError("reference_shape must contain positive integer height and width")
    if type(reverse) is not bool:
        raise ValueError("reverse must be boolean")
    h, w = reference_shape
    return dict(_native().registration_distortion_grid_requirements(model, w, h, reverse))


def evaluate_distortion(model: dict[str, Any], xy: ArrayLike, *, reference_shape: tuple[int, int],
                        reverse: bool = False, grid: ArrayLike | None = None) -> np.ndarray:
    """GPU native PointGridInterpolation at arbitrary (also fractional) points."""
    from glass.engine.wbpp_warp_gpu import interpolate_grid_points
    nodes = distortion_grid(model, reference_shape=reference_shape, reverse=reverse) if grid is None else grid
    return interpolate_grid_points(nodes, xy, delta=8)
