from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from glass.io.fits_fast import (
    FastFitsUnsupported,
    SIMPLE_FITS_SPEC_SUMMARY_KEY,
    SimpleFitsImageSpec,
    native_u16_gpu_fits_eligibility_from_spec,
    native_u16_gpu_fits_eligibility_with_spec,
    simple_fits_spec_from_summary,
)
from glass.io.json_io import read_json, write_json
from glass.models import now_iso


DEFAULT_RESIDENT_NATIVE_READ_HANDOFF = "auto"
RESIDENT_NATIVE_READ_HANDOFF_FILENAME = "resident_native_read_handoff.json"
RESIDENT_NATIVE_COMPLETION_RAM_BUDGET_FRACTION = 0.25

_REQUIRED_STACK_METHODS = (
    "calibrate_frames_host_async_multistream_timed",
    "calibrate_frames_fits_u16be_bzero_host_async_multistream_callback_release_timed",
    "calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed",
    "begin_fits_u16be_bzero_paths_completion_queue_read_timed",
    "finish_fits_u16be_bzero_paths_completion_queue_calibration_timed",
    "cancel_fits_u16be_bzero_paths_completion_queue_read",
)
_REQUIRED_DEFERRED_STACK_METHODS = (
    "prepare_fits_u16be_bzero_paths_completion_queue_read_timed",
    "start_fits_u16be_bzero_paths_completion_queue_read_timed",
)


def plan_native_completion_queue_buffers(
    *,
    frame_count: int,
    height: int,
    width: int,
    prefetch_frames: int,
    calibration_batch_frames: int,
    calibration_streams: int,
    requested_frames: int | None,
    ram_budget_gb: float | None,
) -> dict[str, Any]:
    base_frames = max(
        int(prefetch_frames),
        int(calibration_batch_frames),
        int(calibration_streams) * 2,
    )
    raw_frame_bytes = int(height) * int(width) * 2
    ram_budget_bytes = None if ram_budget_gb is None else int(float(ram_budget_gb) * (1024**3))
    ram_budget_cap_bytes = (
        None
        if ram_budget_bytes is None
        else int(ram_budget_bytes * RESIDENT_NATIVE_COMPLETION_RAM_BUDGET_FRACTION)
    )
    ram_budget_cap_frames = None
    if ram_budget_cap_bytes is not None and raw_frame_bytes > 0:
        ram_budget_cap_frames = min(
            int(frame_count),
            max(1, int(ram_budget_cap_bytes // raw_frame_bytes)),
        )
    if requested_frames is not None:
        source = "explicit_cli"
        reason = "explicit_override"
        planned_frames = max(base_frames, int(requested_frames))
    elif ram_budget_cap_frames is not None and ram_budget_cap_frames > base_frames:
        source = "ram_budget_auto"
        reason = "ram_budget_expanded"
        planned_frames = int(ram_budget_cap_frames)
    else:
        source = "runtime_auto_base"
        reason = "ram_budget_not_above_base" if ram_budget_cap_frames is not None else "ram_budget_not_provided"
        planned_frames = int(base_frames)
    return {
        "schema_version": 1,
        "base_frames": int(base_frames),
        "requested_frames": None if requested_frames is None else int(requested_frames),
        "planned_frames": int(planned_frames),
        "raw_frame_bytes": int(raw_frame_bytes),
        "estimated_bytes": int(planned_frames * raw_frame_bytes),
        "ram_budget_gb": None if ram_budget_gb is None else float(ram_budget_gb),
        "ram_budget_fraction": RESIDENT_NATIVE_COMPLETION_RAM_BUDGET_FRACTION,
        "ram_budget_bytes": ram_budget_bytes,
        "ram_budget_cap_bytes": ram_budget_cap_bytes,
        "ram_budget_cap_frames": ram_budget_cap_frames,
        "policy_source": source,
        "budget_reason": reason,
    }


@dataclass
class ResidentNativeReadHandoff:
    requested: str
    status: str
    reason: str
    group_filter: str | None = None
    height: int = 0
    width: int = 0
    frame_ids: tuple[str, ...] = ()
    prestart_indices: tuple[int, ...] = ()
    queue_plan: dict[str, Any] = field(default_factory=dict)
    prepare_timing: dict[str, Any] = field(default_factory=dict)
    launch_timing: dict[str, Any] = field(default_factory=dict)
    begin_timing: dict[str, Any] = field(default_factory=dict)
    allocation_elapsed_s: float = 0.0
    prepare_wall_s: float = 0.0
    parallel_prepare_worker_s: float = 0.0
    preparation_wait_after_samples_s: float | None = None
    preparation_overlap_s: float | None = None
    source_stage: str = "resident_reference_scout_parallel_prepare_then_post_sample_launch"
    created_at: str = field(default_factory=now_iso)
    started_at: str | None = None
    transfer_wait_s: float | None = None
    finish_timing: dict[str, Any] = field(default_factory=dict)
    cancel_timing: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    memory_admission_preflight: dict[str, Any] = field(default_factory=dict)
    _stack: Any = field(default=None, repr=False)
    _started_perf: float | None = field(default=None, repr=False)

    @property
    def started(self) -> bool:
        return self.status == "started" and self._stack is not None

    @property
    def prepared(self) -> bool:
        return self.status == "prepared" and self._stack is not None

    @property
    def prestart_launched(self) -> bool:
        return bool(
            self.launch_timing.get("prestart_started")
            or self.begin_timing.get("prestart_started")
            or self.status in {"started", "transferred", "consumed"}
        )

    def launch(self, *, reason: str = "reference_scout_catalog_overlap_started") -> bool:
        if self.started:
            return True
        if not self.prepared:
            return False
        native_stack = getattr(self._stack, "_impl", self._stack)
        launch = getattr(
            native_stack,
            "start_fits_u16be_bzero_paths_completion_queue_read_timed",
            None,
        )
        if not callable(launch):
            self.cancel("handoff_launch_method_unavailable")
            self.status = "failed"
            self.reason = "handoff_launch_method_unavailable"
            return False
        try:
            launch_timing = launch()
        except Exception as exc:
            self.cancel("handoff_launch_failed_cleanup")
            self.status = "failed"
            self.reason = "handoff_launch_failed"
            self.error = str(exc)
            return False
        self.launch_timing = dict(launch_timing)
        self.begin_timing = {**self.prepare_timing, **self.launch_timing}
        self.status = "started"
        self.reason = str(reason)
        self.started_at = now_iso()
        self._started_perf = perf_counter()
        return True

    def acquire(
        self,
        *,
        filter_name: str | None,
        height: int,
        width: int,
        frame_ids: list[str],
    ) -> Any | None:
        if not self.started:
            return None
        if (
            self.group_filter != (None if filter_name is None else str(filter_name))
            or self.height != int(height)
            or self.width != int(width)
            or self.frame_ids != tuple(str(item) for item in frame_ids)
        ):
            self.cancel("resident_engine_group_or_frame_mismatch")
            if self.requested == "on":
                raise RuntimeError("required resident native read handoff does not match the resident engine group")
            return None
        stack = self._stack
        self._stack = None
        self.status = "transferred"
        if self._started_perf is not None:
            self.transfer_wait_s = float(perf_counter() - self._started_perf)
        return stack

    def mark_consumed(self, timing: dict[str, Any]) -> None:
        self.status = "consumed"
        self.reason = "consumed_by_resident_calibration"
        self.finish_timing = dict(timing)

    def mark_cancelled_after_transfer(self, reason: str) -> None:
        self.status = "cancelled"
        self.reason = str(reason)

    def mark_failed_after_transfer(self, reason: str, error: str | None = None) -> None:
        self.status = "failed"
        self.reason = str(reason)
        self.error = None if error is None else str(error)

    def cancel(self, reason: str) -> None:
        if self._stack is not None:
            native_stack = getattr(self._stack, "_impl", self._stack)
            cancel = getattr(native_stack, "cancel_fits_u16be_bzero_paths_completion_queue_read", None)
            if callable(cancel):
                try:
                    result = cancel()
                    self.cancel_timing = dict(result) if isinstance(result, dict) else {"result": result}
                except Exception as exc:  # pragma: no cover - cleanup remains best effort
                    self.cancel_timing = {"error": str(exc)}
            self._stack = None
        self.status = "cancelled"
        self.reason = str(reason)

    def callback_summary(self) -> dict[str, Any]:
        return {
            "artifact": RESIDENT_NATIVE_READ_HANDOFF_FILENAME,
            "requested": self.requested,
            "status": self.status,
            "reason": self.reason,
            "frame_count": len(self.frame_ids),
            "prestarted_frame_count": len(self.prestart_indices) if self.prestart_launched else 0,
            "queue_buffer_planned_frames": self.queue_plan.get("planned_frames"),
            "queue_buffer_estimated_bytes": self.queue_plan.get("estimated_bytes"),
            "allocation_elapsed_s": float(self.allocation_elapsed_s),
            "prepare_wall_s": float(self.prepare_wall_s),
            "parallel_prepare_worker_s": float(self.parallel_prepare_worker_s),
            "preparation_wait_after_samples_s": self.preparation_wait_after_samples_s,
            "preparation_overlap_s": self.preparation_overlap_s,
            "host_buffer_allocation_s": float(
                self.prepare_timing.get("host_buffer_allocation_s", 0.0) or 0.0
            ),
            "begin_submit_s": float(self.begin_timing.get("begin_submit_s", 0.0) or 0.0),
        }

    def to_payload(self) -> dict[str, Any]:
        finish_begin_wait = self.finish_timing.get("native_completion_prestart_begin_to_finish_start_s")
        return {
            "schema_version": 1,
            "artifact_type": "resident_native_read_handoff",
            "created_at": self.created_at,
            "requested": self.requested,
            "status": self.status,
            "reason": self.reason,
            "error": self.error,
            "ownership_model": "single_owner_resident_stack_and_native_completion_queue",
            "source_stage": self.source_stage,
            "target_stage": "resident_calibration_integration",
            "duplicate_full_frame_reads": False,
            "group": {
                "filter": self.group_filter,
                "height": int(self.height),
                "width": int(self.width),
                "frame_count": len(self.frame_ids),
                "frame_ids": list(self.frame_ids),
                "prestart_indices": list(self.prestart_indices),
                "planned_prestart_frame_count": len(self.prestart_indices),
                "prestarted_frame_count": len(self.prestart_indices) if self.prestart_launched else 0,
            },
            "memory": {
                "resident_stack_bytes": int(len(self.frame_ids) * self.height * self.width * 4),
                "queue_plan": self.queue_plan,
                "native_host_buffer_bytes": int(
                    self.begin_timing.get(
                        "native_path_host_buffer_bytes",
                        self.prepare_timing.get("native_path_host_buffer_bytes", 0),
                    )
                    or 0
                ),
                "native_host_buffer_pinned": bool(
                    self.begin_timing.get(
                        "native_path_host_buffer_pinned",
                        self.prepare_timing.get("native_path_host_buffer_pinned", False),
                    )
                ),
                "admission_preflight": self.memory_admission_preflight,
            },
            "timing_s": {
                "resident_stack_allocation": float(self.allocation_elapsed_s),
                "queue_prepare_wall": float(self.prepare_wall_s),
                "parallel_prepare_worker": float(self.parallel_prepare_worker_s),
                "preparation_wait_after_samples": self.preparation_wait_after_samples_s,
                "preparation_overlap": self.preparation_overlap_s,
                "host_buffer_allocation": float(
                    self.prepare_timing.get("host_buffer_allocation_s", 0.0) or 0.0
                ),
                "begin_submit": float(self.begin_timing.get("begin_submit_s", 0.0) or 0.0),
                "transfer_wait": self.transfer_wait_s,
                "begin_to_calibration_finish_start": (
                    None if finish_begin_wait is None else float(finish_begin_wait)
                ),
            },
            "prepare_timing": self.prepare_timing,
            "launch_timing": self.launch_timing,
            "begin_timing": self.begin_timing,
            "finish_timing": self.finish_timing,
            "cancel_timing": self.cancel_timing,
            "clean_room_note": (
                "Project-defined cross-stage ownership over GLASS native FITS readers and resident CUDA stack."
            ),
        }

    def __del__(self) -> None:  # pragma: no cover - explicit callers own normal cleanup
        try:
            if self._stack is not None:
                self.cancel("owner_destroyed_before_transfer")
        except Exception:
            pass


def _not_started(
    requested: str,
    reason: str,
    *,
    status: str = "not_started",
    error: str | None = None,
    memory_admission_preflight: dict[str, Any] | None = None,
):
    return ResidentNativeReadHandoff(
        requested=requested,
        status=status,
        reason=reason,
        error=error,
        memory_admission_preflight=dict(memory_admission_preflight or {}),
    )


def _light_master_groups(plan: dict[str, Any]) -> dict[str, tuple[str | None, str | None, str | None]]:
    result: dict[str, tuple[str | None, str | None, str | None]] = {}
    for light_plan in plan.get("light_plans", []):
        master_key = (
            light_plan.get("matching_bias_group"),
            light_plan.get("matching_dark_group"),
            light_plan.get("matching_flat_group"),
        )
        for frame_id in light_plan.get("frames", []):
            result[str(frame_id)] = master_key
    return result


def _eligible_specs(
    light_frames: list[dict[str, Any]],
    *,
    height: int,
    width: int,
) -> tuple[dict[str, SimpleFitsImageSpec], str | None]:
    specs: dict[str, SimpleFitsImageSpec] = {}
    for frame in light_frames:
        spec = None
        header_summary = frame.get("header_summary", {})
        cached_summary = (
            header_summary.get(SIMPLE_FITS_SPEC_SUMMARY_KEY)
            if isinstance(header_summary, dict)
            else None
        )
        if isinstance(cached_summary, dict):
            try:
                spec = simple_fits_spec_from_summary(frame["path"], cached_summary)
                probe = native_u16_gpu_fits_eligibility_from_spec(
                    spec,
                    expected_shape=(int(height), int(width)),
                )
            except (FastFitsUnsupported, TypeError, ValueError):
                spec = None
        if spec is None:
            probe, spec = native_u16_gpu_fits_eligibility_with_spec(
                frame["path"],
                expected_shape=(int(height), int(width)),
            )
        if not probe.get("eligible") or spec is None:
            return {}, f"fits_ineligible:{probe.get('reason') or 'unknown'}"
        specs[str(frame["path"])] = spec
    return specs, None


def prepare_resident_native_read_handoff(
    plan_path: str | Path,
    *,
    requested: str = DEFAULT_RESIDENT_NATIVE_READ_HANDOFF,
    run_dir: str | Path | None = None,
    ram_budget_gb: float | None = None,
    resident_fits_read_mode: str = "auto",
    resident_h2d_mode: str = "pageable",
    resident_calibration_batch_frames: int = 1,
    resident_calibration_streams: int = 1,
    resident_calibration_release_mode: str = "sync",
    resident_native_completion_calibration: str = "off",
    resident_native_completion_queue_buffer_frames: int | None = None,
    resident_prefetch_frames: int = 0,
    resident_prefetch_workers: int = 1,
    resident_native_read_backend: str = "auto",
    resident_inline_source_dq: str = "off",
    resident_source_dq_cache: str = "off",
    memory_admission_preflight: dict[str, Any] | None = None,
    cuda_module: Any | None = None,
    defer_start: bool = False,
) -> ResidentNativeReadHandoff:
    stack: Any | None = None
    requested = str(requested)
    if requested not in {"auto", "on", "off"}:
        raise ValueError("resident native read handoff must be auto, on, or off")
    if requested == "off":
        return _not_started(
            requested,
            "explicitly_disabled",
            memory_admission_preflight=memory_admission_preflight,
        )
    if isinstance(memory_admission_preflight, dict) and memory_admission_preflight.get("blocking"):
        return _not_started(
            requested,
            "resident_memory_admission_preflight_blocked",
            memory_admission_preflight=memory_admission_preflight,
        )
    if resident_native_completion_calibration != "on":
        return _not_started(requested, "requires_native_completion_calibration")
    if resident_h2d_mode != "pinned_ring":
        return _not_started(requested, "requires_pinned_ring_h2d")
    if resident_calibration_batch_frames <= 1 or resident_calibration_streams <= 1:
        return _not_started(requested, "requires_multistream_batch_calibration")
    if resident_calibration_release_mode != "callback_queue":
        return _not_started(requested, "requires_callback_queue_release")
    if resident_fits_read_mode not in {"auto", "native_u16_gpu"}:
        return _not_started(requested, "requires_native_u16_gpu_read_mode")
    if resident_inline_source_dq != "off" or resident_source_dq_cache != "off":
        return _not_started(requested, "source_dq_route_requires_engine_owned_read")
    prestart_env = str(os.environ.get("GLASS_RESIDENT_NATIVE_COMPLETION_PRESTART", "")).strip().lower()
    if prestart_env in {"0", "false", "no", "off"}:
        return _not_started(requested, "native_completion_prestart_env_disabled")
    if run_dir is not None and (Path(run_dir) / "calibration_artifacts.json").exists():
        return _not_started(requested, "existing_calibration_artifacts_require_engine_validation")

    plan = read_json(plan_path)
    if not isinstance(plan, dict):
        return _not_started(requested, "processing_plan_not_object")
    all_lights = [frame for frame in plan.get("frames", []) if frame.get("frame_type") == "light"]
    if not all_lights:
        return _not_started(requested, "no_light_frames")
    grouped: dict[tuple[str | None, int, int], list[dict[str, Any]]] = {}
    for frame in all_lights:
        key = (
            frame.get("filter"),
            int(frame.get("height") or 0),
            int(frame.get("width") or 0),
        )
        grouped.setdefault(key, []).append(frame)
    (filter_name, height, width), light_frames = next(iter(grouped.items()))
    if height <= 0 or width <= 0:
        return _not_started(requested, "invalid_light_shape")

    master_groups = _light_master_groups(plan)
    first_master = master_groups.get(str(light_frames[0].get("id")), (None, None, None))
    prestart_indices: list[int] = []
    for index, frame in enumerate(light_frames):
        if master_groups.get(str(frame.get("id")), (None, None, None)) != first_master:
            break
        prestart_indices.append(index)
    if not prestart_indices:
        return _not_started(requested, "no_contiguous_first_master_group")

    specs, ineligible_reason = _eligible_specs(light_frames, height=height, width=width)
    if ineligible_reason is not None:
        return _not_started(requested, ineligible_reason)
    try:
        module = cuda_module
        if module is None:
            import glass_cuda as module  # type: ignore[import-not-found,no-redef]
        if not module.cuda_available():
            return _not_started(requested, "cuda_unavailable")
        stack_cls = getattr(module, "ResidentCalibratedStack", None)
        if stack_cls is None:
            return _not_started(requested, "resident_stack_unavailable")
        missing = [name for name in _REQUIRED_STACK_METHODS if not hasattr(stack_cls, name)]
        if defer_start:
            missing.extend(
                name for name in _REQUIRED_DEFERRED_STACK_METHODS if not hasattr(stack_cls, name)
            )
        if missing:
            return _not_started(requested, f"native_methods_unavailable:{','.join(missing)}")

        queue_plan = plan_native_completion_queue_buffers(
            frame_count=len(prestart_indices),
            height=height,
            width=width,
            prefetch_frames=resident_prefetch_frames,
            calibration_batch_frames=resident_calibration_batch_frames,
            calibration_streams=resident_calibration_streams,
            requested_frames=resident_native_completion_queue_buffer_frames,
            ram_budget_gb=ram_budget_gb,
        )
        allocation_start = perf_counter()
        stack = stack_cls(len(light_frames), height, width)
        allocation_elapsed_s = perf_counter() - allocation_start
        native_stack = getattr(stack, "_impl", stack)
        selected_frames = [light_frames[index] for index in prestart_indices]
        selected_specs = [specs[str(frame["path"])] for frame in selected_frames]
        prepare_start = perf_counter()
        prepare_method = (
            native_stack.prepare_fits_u16be_bzero_paths_completion_queue_read_timed
            if defer_start
            else native_stack.begin_fits_u16be_bzero_paths_completion_queue_read_timed
        )
        prepare_timing = prepare_method(
            prestart_indices,
            [str(spec.path) for spec in selected_specs],
            [int(spec.data_offset) for spec in selected_specs],
            [int(spec.width) * int(spec.height) * 2 for spec in selected_specs],
            int(resident_calibration_streams),
            int(queue_plan["planned_frames"]),
            max(int(resident_prefetch_workers), int(resident_calibration_streams)),
            {"native_completion_read_backend": str(resident_native_read_backend)},
        )
        prepare_wall_s = perf_counter() - prepare_start
        status = "prepared" if defer_start else "started"
        reason = (
            "reference_scout_sample_load_overlap_prepared"
            if defer_start
            else "reference_scout_catalog_overlap_started"
        )
        return ResidentNativeReadHandoff(
            requested=requested,
            status=status,
            reason=reason,
            group_filter=None if filter_name is None else str(filter_name),
            height=int(height),
            width=int(width),
            frame_ids=tuple(str(frame.get("id")) for frame in light_frames),
            prestart_indices=tuple(int(index) for index in prestart_indices),
            queue_plan=queue_plan,
            prepare_timing=dict(prepare_timing) if defer_start else {},
            launch_timing={} if defer_start else dict(prepare_timing),
            begin_timing={} if defer_start else dict(prepare_timing),
            allocation_elapsed_s=float(allocation_elapsed_s),
            prepare_wall_s=float(prepare_wall_s),
            started_at=None if defer_start else now_iso(),
            memory_admission_preflight=dict(memory_admission_preflight or {}),
            _stack=stack,
            _started_perf=None if defer_start else perf_counter(),
        )
    except Exception as exc:
        cancel_timing: dict[str, Any] = {}
        if stack is not None:
            native_stack = getattr(stack, "_impl", stack)
            cancel = getattr(
                native_stack,
                "cancel_fits_u16be_bzero_paths_completion_queue_read",
                None,
            )
            if callable(cancel):
                try:
                    result = cancel()
                    cancel_timing = dict(result) if isinstance(result, dict) else {"result": result}
                except Exception as cancel_exc:  # pragma: no cover - cleanup remains best effort
                    cancel_timing = {"error": str(cancel_exc)}
        failed = _not_started(
            requested,
            "handoff_prepare_failed" if defer_start else "handoff_start_failed",
            status="failed",
            error=str(exc),
            memory_admission_preflight=memory_admission_preflight,
        )
        failed.cancel_timing = cancel_timing
        return failed


def write_resident_native_read_handoff(
    run_dir: str | Path,
    handoff: ResidentNativeReadHandoff,
) -> Path:
    path = Path(run_dir) / RESIDENT_NATIVE_READ_HANDOFF_FILENAME
    write_json(path, handoff.to_payload())
    return path
