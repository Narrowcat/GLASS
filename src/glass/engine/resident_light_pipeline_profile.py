from __future__ import annotations

from typing import Any, Mapping


def _float_value(mapping: Mapping[str, Any], key: str) -> float:
    try:
        return float(mapping.get(key) or 0.0)
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _optional_float_value(mapping: Mapping[str, Any], key: str) -> float | None:
    if key not in mapping or mapping.get(key) is None:
        return None
    try:
        return float(mapping.get(key))
    except (TypeError, ValueError, OverflowError):
        return None


def _int_value(mapping: Mapping[str, Any], key: str) -> int:
    try:
        return int(mapping.get(key) or 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def _fraction(value: float, total: float) -> float:
    return float(value / total) if total > 0.0 else 0.0


def _none_if_nonpositive(value: float) -> float | None:
    return float(value) if value > 0.0 else None


def build_resident_light_pipeline_profile(
    *,
    timing_s: Mapping[str, Any],
    resident_io_pipeline: Mapping[str, Any],
    resident_io_overlap: Mapping[str, Any],
) -> dict[str, Any]:
    """Summarize the resident light read/upload/calibration wall-time profile."""

    wall = _float_value(timing_s, "light_read_upload_calibrate")
    read_wait = _float_value(timing_s, "light_read_wait_wall")
    master_build_or_load = _float_value(timing_s, "light_master_build_or_load_in_loop")
    native = _float_value(timing_s, "light_calibration_batch_native_total")
    calibrate_store = _float_value(timing_s, "light_calibrate_store")
    sync = _float_value(timing_s, "light_calibration_batch_sync")
    cache_write_wait = _float_value(timing_s, "master_cache_async_write_wait")
    cache_write_total = _float_value(timing_s, "master_cache_async_write_total")
    unaccounted = _float_value(timing_s, "light_loop_unaccounted")
    unaccounted_without_master = _float_value(timing_s, "light_loop_unaccounted_without_master")
    overlap_saved = _float_value(timing_s, "light_read_overlap_saved")
    components = {
        "master_build_or_load": master_build_or_load,
        "consumer_read_wait": read_wait,
        "native_h2d_calibrate_store": native,
        "native_calibrate_store": calibrate_store,
        "native_sync": sync,
        "python_orchestration_unaccounted": unaccounted,
    }
    ranked = sorted(
        (
            {
                "component": name,
                "seconds": seconds,
                "fraction_of_wall": _fraction(seconds, wall),
            }
            for name, seconds in components.items()
        ),
        key=lambda item: item["seconds"],
        reverse=True,
    )
    dominant = ranked[0]["component"] if ranked else "unknown"
    master_fraction = _fraction(master_build_or_load, wall)
    read_wait_fraction = _fraction(read_wait, wall)
    native_fraction = _fraction(native, wall)
    unaccounted_fraction = _fraction(unaccounted, wall)
    read_supply_overlap_saved = _optional_float_value(
        resident_io_overlap,
        "read_supply_overlap_saved_s",
    )
    if read_supply_overlap_saved is None:
        read_supply_overlap_saved = overlap_saved
    read_supply_overlap_efficiency = _optional_float_value(
        resident_io_overlap,
        "read_supply_overlap_efficiency",
    )
    if read_supply_overlap_efficiency is None:
        read_supply_overlap_efficiency = _float_value(
            resident_io_overlap,
            "overlap_efficiency",
        )
    read_supply_consumer_wait_fraction = _optional_float_value(
        resident_io_overlap,
        "read_supply_consumer_wait_fraction_of_wall",
    )
    if read_supply_consumer_wait_fraction is None:
        read_supply_consumer_wait_fraction = _float_value(
            resident_io_overlap,
            "consumer_wait_fraction_of_wall",
        )
    read_supply_worker_to_wall_ratio = _optional_float_value(
        resident_io_overlap,
        "read_supply_worker_to_wall_ratio",
    )
    if read_supply_worker_to_wall_ratio is None:
        read_supply_worker_to_wall_ratio = _float_value(
            resident_io_overlap,
            "worker_cumulative_to_wall_ratio",
        )
    requested_streams = _int_value(resident_io_pipeline, "calibration_batch_requested_streams")
    native_completion_enabled = bool(
        resident_io_pipeline.get("native_completion_calibration_enabled", False)
    )
    native_completion_count = _int_value(
        resident_io_pipeline,
        "native_completion_calibration_completion_count",
    )
    native_completion_consumer_wave_count = _int_value(
        resident_io_pipeline,
        "native_completion_calibration_consumer_wave_count",
    )
    native_completion_lane_slots = native_completion_consumer_wave_count * max(
        1,
        requested_streams,
    )
    native_completion_lane_fill_ratio = _fraction(
        float(native_completion_count),
        float(native_completion_lane_slots),
    )
    native_completion_multi_frame_wave_count = _int_value(
        resident_io_pipeline,
        "native_completion_calibration_consumer_multi_frame_wave_count",
    )
    native_completion_multi_frame_wave_fraction = _fraction(
        float(native_completion_multi_frame_wave_count),
        float(native_completion_consumer_wave_count),
    )
    if master_fraction >= 0.45:
        recommendation = "reuse_or_prebuild_master_calibration_cache"
    elif (
        native_completion_enabled
        and native_fraction >= 0.45
        and 0.0 < native_completion_lane_fill_ratio < 0.70
    ):
        recommendation = "improve_native_completion_wave_fill_before_adding_lanes"
    elif read_wait_fraction >= 0.45 and native_fraction < 0.40:
        recommendation = "increase_prefetch_supply_or_reduce_decode_cost"
    elif read_wait_fraction >= 0.30 and native_fraction >= 0.30:
        recommendation = "balance_prefetch_supply_against_native_contention"
    elif native_fraction >= 0.45:
        recommendation = "optimize_native_h2d_calibration_or_memory_contention"
    elif unaccounted_fraction >= 0.20:
        recommendation = "profile_python_orchestration"
    else:
        recommendation = "balanced_pipeline_no_single_dominant_component"

    return {
        "schema_version": 1,
        "stage": "resident_light_read_upload_calibrate",
        "wall_s": wall,
        "dominant_component": dominant,
        "recommendation": recommendation,
        "components_s": components,
        "components_ranked": ranked,
        "fractions": {
            "master_build_or_load": master_fraction,
            "consumer_read_wait": read_wait_fraction,
            "native_h2d_calibrate_store": native_fraction,
            "python_orchestration_unaccounted": unaccounted_fraction,
            "python_orchestration_unaccounted_without_master": _fraction(
                unaccounted_without_master,
                wall,
            ),
        },
        "overlap": {
            "model": resident_io_overlap.get("read_supply_model") or "legacy_prefetch_worker",
            "saved_s": read_supply_overlap_saved,
            "efficiency": read_supply_overlap_efficiency,
            "consumer_wait_fraction_of_wall": read_supply_consumer_wait_fraction,
            "worker_cumulative_to_wall_ratio": read_supply_worker_to_wall_ratio,
            "worker_cumulative_s": _float_value(
                resident_io_overlap,
                "read_supply_worker_cumulative_s",
            ),
            "file_read_cumulative_s": _float_value(
                resident_io_overlap,
                "read_supply_file_read_cumulative_s",
            ),
            "consumer_wait_wall_s": _float_value(
                resident_io_overlap,
                "read_supply_consumer_wait_wall_s",
            ),
            "legacy_saved_s": overlap_saved,
            "legacy_worker_cumulative_to_wall_ratio": _float_value(
                resident_io_overlap,
                "worker_cumulative_to_wall_ratio",
            ),
        },
        "background_cache_write": {
            "mode": (resident_io_pipeline.get("master_cache_async_write") or {}).get("mode")
            if isinstance(resident_io_pipeline.get("master_cache_async_write"), Mapping)
            else None,
            "wait_s": cache_write_wait,
            "write_elapsed_s_total": cache_write_total,
            "hidden_write_s": max(0.0, cache_write_total - cache_write_wait),
            "written_bytes": _int_value(
                resident_io_pipeline.get("master_cache_async_write")
                if isinstance(resident_io_pipeline.get("master_cache_async_write"), Mapping)
                else {},
                "written_bytes",
            ),
        },
        "native_completion": {
            "enabled": native_completion_enabled,
            "read_backend_policy": resident_io_pipeline.get(
                "native_path_calibration_read_backend_policy"
            ),
            "read_backend": resident_io_pipeline.get("native_path_calibration_read_backend"),
            "worker_cumulative_s": _float_value(
                resident_io_overlap,
                "native_completion_worker_cumulative_s",
            )
            or _float_value(resident_io_pipeline, "native_path_calibration_total_s"),
            "file_open_cumulative_s": _float_value(
                resident_io_overlap,
                "native_completion_file_open_cumulative_s",
            )
            or _float_value(resident_io_pipeline, "native_path_calibration_file_open_s"),
            "file_read_cumulative_s": _float_value(
                resident_io_overlap,
                "native_completion_file_read_cumulative_s",
            )
            or _float_value(resident_io_pipeline, "native_path_calibration_file_read_s"),
            "consumer_wait_wall_s": _float_value(
                resident_io_overlap,
                "native_completion_consumer_wait_wall_s",
            ),
            "hidden_by_stage_s": _float_value(
                resident_io_overlap,
                "native_completion_hidden_by_stage_s",
            ),
            "worker_to_wall_ratio": _float_value(
                resident_io_overlap,
                "native_completion_worker_to_wall_ratio",
            ),
            "submit_count": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_submit_count",
            ),
            "completion_count": native_completion_count,
            "out_of_order_count": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_out_of_order_count",
            ),
            "worker_count": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_worker_count",
            ),
            "queue_buffer_count": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_queue_buffer_count",
            ),
            "queue_buffer_policy_source": resident_io_pipeline.get(
                "native_completion_queue_buffer_policy_source"
            ),
            "queue_buffer_base_frames": _int_value(
                resident_io_pipeline,
                "native_completion_queue_buffer_base_frames",
            ),
            "queue_buffer_requested_frames": resident_io_pipeline.get(
                "native_completion_queue_buffer_requested_frames"
            ),
            "queue_buffer_planned_frames": _int_value(
                resident_io_pipeline,
                "native_completion_queue_buffer_planned_frames",
            ),
            "queue_buffer_raw_frame_bytes": _int_value(
                resident_io_pipeline,
                "native_completion_queue_buffer_raw_frame_bytes",
            ),
            "queue_buffer_ram_budget_gb": resident_io_pipeline.get(
                "native_completion_queue_buffer_ram_budget_gb"
            ),
            "queue_buffer_ram_budget_fraction": resident_io_pipeline.get(
                "native_completion_queue_buffer_ram_budget_fraction"
            ),
            "queue_buffer_ram_budget_bytes": resident_io_pipeline.get(
                "native_completion_queue_buffer_ram_budget_bytes"
            ),
            "queue_buffer_ram_budget_cap_bytes": resident_io_pipeline.get(
                "native_completion_queue_buffer_ram_budget_cap_bytes"
            ),
            "queue_buffer_ram_budget_cap_frames": resident_io_pipeline.get(
                "native_completion_queue_buffer_ram_budget_cap_frames"
            ),
            "queue_buffer_budget_reason": resident_io_pipeline.get(
                "native_completion_queue_buffer_budget_reason"
            ),
            "queue_buffer_estimated_bytes": _int_value(
                resident_io_pipeline,
                "native_completion_queue_buffer_estimated_bytes",
            ),
            "queue_buffer_effective_bytes": _int_value(
                resident_io_pipeline,
                "native_completion_queue_buffer_effective_bytes",
            ),
            "queue_buffers_per_stream": _none_if_nonpositive(
                _fraction(
                    float(
                        _int_value(
                            resident_io_pipeline,
                            "native_completion_calibration_queue_buffer_count",
                        )
                    ),
                    float(requested_streams),
                )
            ),
            "slot_release_mode": resident_io_pipeline.get(
                "native_completion_calibration_slot_release_mode"
            ),
            "slot_reuse_count": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_slot_reuse_count",
            ),
            "slot_reuse_wait_count": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_slot_reuse_wait_count",
            ),
            "slot_reuse_wait_s": _float_value(
                resident_io_pipeline,
                "native_completion_calibration_slot_reuse_wait_s",
            ),
            "h2d_elapsed_collection_policy": resident_io_pipeline.get(
                "native_completion_h2d_elapsed_collection_policy"
            ),
            "h2d_elapsed_collection_enabled": bool(
                resident_io_pipeline.get("native_completion_h2d_elapsed_collection_enabled", False)
            ),
            "h2d_elapsed_sample_count": _int_value(
                resident_io_pipeline,
                "native_completion_h2d_elapsed_sample_count",
            ),
            "h2d_elapsed_skipped_count": _int_value(
                resident_io_pipeline,
                "native_completion_h2d_elapsed_skipped_count",
            ),
            "consumer_schedule_mode": resident_io_pipeline.get(
                "native_completion_calibration_consumer_schedule_mode"
            ),
            "consumer_wave_count": native_completion_consumer_wave_count,
            "consumer_max_wave_frames": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_consumer_max_wave_frames",
            ),
            "consumer_multi_frame_wave_count": native_completion_multi_frame_wave_count,
            "consumer_multi_frame_wave_fraction": native_completion_multi_frame_wave_fraction,
            "consumer_lane_fill_ratio": native_completion_lane_fill_ratio,
            "consumer_wave_fill_policy": resident_io_pipeline.get(
                "native_completion_calibration_consumer_wave_fill_policy"
            ),
            "consumer_wave_fill_wait_strategy": resident_io_pipeline.get(
                "native_completion_calibration_consumer_wave_fill_wait_strategy"
            ),
            "consumer_wave_fill_wait_strategy_requested": resident_io_pipeline.get(
                "native_completion_calibration_consumer_wave_fill_wait_strategy_requested"
            ),
            "consumer_wave_fill_wait_strategy_source": resident_io_pipeline.get(
                "native_completion_calibration_consumer_wave_fill_wait_strategy_source"
            ),
            "consumer_wave_fill_auto_micro_poll_max_wait_us": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_consumer_wave_fill_auto_micro_poll_max_wait_us",
            ),
            "consumer_wave_fill_mode": resident_io_pipeline.get(
                "native_completion_calibration_consumer_wave_fill_mode"
            ),
            "consumer_wave_fill_mode_requested": resident_io_pipeline.get(
                "native_completion_calibration_consumer_wave_fill_mode_requested"
            ),
            "consumer_wave_fill_mode_source": resident_io_pipeline.get(
                "native_completion_calibration_consumer_wave_fill_mode_source"
            ),
            "consumer_wave_fill_source": resident_io_pipeline.get(
                "native_completion_calibration_consumer_wave_fill_source"
            ),
            "consumer_wave_fill_wait_us": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_consumer_wave_fill_wait_us",
            ),
            "consumer_wave_fill_requested_wait_us": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_consumer_wave_fill_requested_wait_us",
            ),
            "consumer_wave_fill_wait_count": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_consumer_wave_fill_wait_count",
            ),
            "consumer_wave_fill_timeout_count": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_consumer_wave_fill_timeout_count",
            ),
            "consumer_wave_fill_wait_s": _float_value(
                resident_io_pipeline,
                "native_completion_calibration_consumer_wave_fill_wait_s",
            ),
            "consumer_wave_fill_wait_budget_s": _float_value(
                resident_io_pipeline,
                "native_completion_calibration_consumer_wave_fill_wait_budget_s",
            ),
            "consumer_wave_fill_wait_overshoot_s": _float_value(
                resident_io_pipeline,
                "native_completion_calibration_consumer_wave_fill_wait_overshoot_s",
            ),
        },
        "knobs": {
            "prefetch_frames": _int_value(resident_io_pipeline, "prefetch_frames"),
            "prefetch_workers": _int_value(resident_io_pipeline, "prefetch_workers"),
            "prefetch_refill_mode": resident_io_pipeline.get("prefetch_refill_mode"),
            "h2d_mode": resident_io_pipeline.get("h2d_mode"),
            "calibration_batch_requested_frames": _int_value(
                resident_io_pipeline,
                "calibration_batch_requested_frames",
            ),
            "calibration_batch_requested_streams": _int_value(
                resident_io_pipeline,
                "calibration_batch_requested_streams",
            ),
            "calibration_wave_requested_frames": _int_value(
                resident_io_pipeline,
                "calibration_wave_requested_frames",
            ),
            "calibration_wave_effective_frames": _int_value(
                resident_io_pipeline,
                "calibration_wave_effective_frames",
            ),
            "calibration_wave_lane_guard_applied": bool(
                resident_io_pipeline.get("calibration_wave_lane_guard_applied", False)
            ),
            "calibration_fetch_batch_requested_frames": _int_value(
                resident_io_pipeline,
                "calibration_fetch_batch_requested_frames",
            ),
            "calibration_fetch_batch_frames": _int_value(
                resident_io_pipeline,
                "calibration_fetch_batch_frames",
            ),
            "calibration_fetch_batch_limit_source": resident_io_pipeline.get(
                "calibration_fetch_batch_limit_source"
            ),
            "calibration_fetch_batch_clamped_to_prefetch_depth": bool(
                resident_io_pipeline.get("calibration_fetch_batch_clamped_to_prefetch_depth", False)
            ),
            "calibration_order_mode": resident_io_pipeline.get("calibration_order_mode"),
            "calibration_ready_order_enabled": bool(
                resident_io_pipeline.get("calibration_ready_order_enabled", False)
            ),
            "calibration_ready_order_reason": resident_io_pipeline.get(
                "calibration_ready_order_reason"
            ),
            "calibration_ready_order_master_group_count": _int_value(
                resident_io_pipeline,
                "calibration_ready_order_master_group_count",
            ),
            "calibration_ready_order_out_of_order_count": _int_value(
                resident_io_pipeline,
                "calibration_ready_order_out_of_order_count",
            ),
            "calibration_ready_order_select_wait_s": _float_value(
                resident_io_pipeline,
                "calibration_ready_order_select_wait_s",
            ),
            "calibration_remaining_index_model": resident_io_pipeline.get(
                "calibration_remaining_index_model"
            ),
            "calibration_remaining_index_set_discard_count": _int_value(
                resident_io_pipeline,
                "calibration_remaining_index_set_discard_count",
            ),
            "calibration_remaining_index_cursor_advance_count": _int_value(
                resident_io_pipeline,
                "calibration_remaining_index_cursor_advance_count",
            ),
            "calibration_release_mode_effective": resident_io_pipeline.get(
                "calibration_release_mode_effective"
            ),
            "native_completion_calibration_enabled": native_completion_enabled,
            "native_completion_calibration_worker_count": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_worker_count",
            ),
            "native_completion_calibration_queue_buffer_count": _int_value(
                resident_io_pipeline,
                "native_completion_calibration_queue_buffer_count",
            ),
            "native_completion_consumer_lane_fill_ratio": native_completion_lane_fill_ratio,
            "native_completion_consumer_wave_fill_mode": resident_io_pipeline.get(
                "native_completion_calibration_consumer_wave_fill_mode"
            ),
            "prefetch_ready_queue_callback_count": _int_value(
                resident_io_pipeline,
                "prefetch_ready_queue_callback_count",
            ),
            "prefetch_ready_queue_wait_count": _int_value(
                resident_io_pipeline,
                "prefetch_ready_queue_wait_count",
            ),
            "prefetch_ready_queue_wait_s": _float_value(
                resident_io_pipeline,
                "prefetch_ready_queue_wait_s",
            ),
            "prefetch_ready_candidate_probe_mode": resident_io_pipeline.get(
                "prefetch_ready_candidate_probe_mode"
            ),
            "prefetch_ready_index_candidate_set_reuse_count": _int_value(
                resident_io_pipeline,
                "prefetch_ready_index_candidate_set_reuse_count",
            ),
            "prefetch_ready_batch_select_policy": resident_io_pipeline.get(
                "prefetch_ready_batch_select_policy"
            ),
            "prefetch_ready_batch_select_enabled": bool(
                resident_io_pipeline.get("prefetch_ready_batch_select_enabled", False)
            ),
            "prefetch_ready_batch_select_count": _int_value(
                resident_io_pipeline,
                "prefetch_ready_batch_select_count",
            ),
            "prefetch_ready_batch_selected_count": _int_value(
                resident_io_pipeline,
                "prefetch_ready_batch_selected_count",
            ),
            "native_batch_read_candidate": bool(
                resident_io_pipeline.get("native_batch_read_candidate", False)
            ),
            "native_batch_read_policy": resident_io_pipeline.get("native_batch_read_policy"),
            "native_batch_read_requested": bool(
                resident_io_pipeline.get("native_batch_read_requested", False)
            ),
            "native_batch_read_available": bool(
                resident_io_pipeline.get("native_batch_read_available", False)
            ),
            "native_batch_read_enabled": bool(
                resident_io_pipeline.get("native_batch_read_enabled", False)
            ),
            "native_batch_read_submit_count": _int_value(
                resident_io_pipeline,
                "native_batch_read_submit_count",
            ),
            "native_batch_read_frame_count": _int_value(
                resident_io_pipeline,
                "native_batch_read_frame_count",
            ),
            "native_batch_read_max_frame_count": _int_value(
                resident_io_pipeline,
                "native_batch_read_max_frame_count",
            ),
            "native_batch_read_worker_count": _int_value(
                resident_io_pipeline,
                "native_batch_read_worker_count",
            ),
            "native_batch_read_wall_s": _float_value(
                resident_io_pipeline,
                "native_batch_read_wall_s",
            ),
            "native_batch_read_cumulative_s": _float_value(
                resident_io_pipeline,
                "native_batch_read_cumulative_s",
            ),
            "native_queue_read_candidate": bool(
                resident_io_pipeline.get("native_queue_read_candidate", False)
            ),
            "native_queue_read_policy": resident_io_pipeline.get("native_queue_read_policy"),
            "native_queue_read_requested": bool(
                resident_io_pipeline.get("native_queue_read_requested", False)
            ),
            "native_queue_read_available": bool(
                resident_io_pipeline.get("native_queue_read_available", False)
            ),
            "native_queue_read_enabled": bool(
                resident_io_pipeline.get("native_queue_read_enabled", False)
            ),
            "native_queue_read_drain_mode": resident_io_pipeline.get(
                "native_queue_read_drain_mode"
            ),
            "native_queue_read_submit_count": _int_value(
                resident_io_pipeline,
                "native_queue_read_submit_count",
            ),
            "native_queue_read_completion_count": _int_value(
                resident_io_pipeline,
                "native_queue_read_completion_count",
            ),
            "native_queue_read_worker_count": _int_value(
                resident_io_pipeline,
                "native_queue_read_worker_count",
            ),
            "native_queue_read_cumulative_s": _float_value(
                resident_io_pipeline,
                "native_queue_read_cumulative_s",
            ),
            "native_queue_read_completion_wait_s": _float_value(
                resident_io_pipeline,
                "native_queue_read_completion_wait_s",
            ),
            "native_queue_read_inline_wait_count": _int_value(
                resident_io_pipeline,
                "native_queue_read_inline_wait_count",
            ),
            "native_queue_read_thread_wait_count": _int_value(
                resident_io_pipeline,
                "native_queue_read_thread_wait_count",
            ),
            "prefetch_fill_blocked_no_slot_count": _int_value(
                resident_io_pipeline,
                "prefetch_fill_blocked_no_slot_count",
            ),
            "host_pinned_bytes": _int_value(resident_io_pipeline, "host_pinned_bytes"),
        },
        "semantics": (
            "This profile decomposes resident light loading into consumer "
            "read/decode wait, master calibration build/load performed inside "
            "the light loop, native H2D+calibration/store time, and remaining "
            "Python orchestration. It is diagnostic only and does not change "
            "image math or scheduling by itself."
        ),
    }
