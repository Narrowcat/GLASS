from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from glass.engine.resident_read_handoff import (
    plan_native_completion_queue_buffers,
    prepare_resident_native_read_handoff,
)
from glass.io.json_io import write_json


class _FakeResidentStack:
    required_placeholder = None

    def __init__(self, frame_count: int, height: int, width: int) -> None:
        self.frame_count = frame_count
        self.height = height
        self.width = width
        self.begin_args = None
        self.prepare_args = None
        self.start_count = 0
        self.cancel_count = 0

    def calibrate_frames_host_async_batch_timed(self):
        return None

    def calibrate_frames_host_async_multistream_timed(self):
        return None

    def calibrate_frames_fits_u16be_bzero_host_async_multistream_callback_release_timed(self):
        return None

    def calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed(self):
        return None

    def finish_fits_u16be_bzero_paths_completion_queue_calibration_timed(self):
        return None

    def begin_fits_u16be_bzero_paths_completion_queue_read_timed(self, *args):
        self.begin_args = args
        return {
            "prestart_started": True,
            "initial_submit_count": 2,
            "begin_submit_s": 0.01,
            "native_path_host_buffer_bytes": 4 * 32 * 32 * 2,
            "native_path_host_buffer_pinned": True,
        }

    def prepare_fits_u16be_bzero_paths_completion_queue_read_timed(self, *args):
        self.prepare_args = args
        return {
            "queue_prepared": True,
            "prestart_started": False,
            "initial_submit_count": 0,
            "prepare_total_s": 0.02,
            "host_buffer_allocation_s": 0.015,
            "native_path_host_buffer_bytes": 4 * 32 * 32 * 2,
            "native_path_host_buffer_pinned": True,
        }

    def start_fits_u16be_bzero_paths_completion_queue_read_timed(self):
        self.start_count += 1
        return {
            "queue_prepared": True,
            "prestart_started": True,
            "initial_submit_count": 2,
            "prepared_to_start_s": 0.1,
            "begin_submit_s": 0.01,
            "native_path_host_buffer_bytes": 4 * 32 * 32 * 2,
            "native_path_host_buffer_pinned": True,
        }

    def cancel_fits_u16be_bzero_paths_completion_queue_read(self):
        self.cancel_count += 1
        return {"cancelled": True}


class _FakeCudaModule:
    ResidentCalibratedStack = _FakeResidentStack

    @staticmethod
    def cuda_available() -> bool:
        return True


class _FailingBeginStack(_FakeResidentStack):
    last_instance = None

    def __init__(self, frame_count: int, height: int, width: int) -> None:
        super().__init__(frame_count, height, width)
        type(self).last_instance = self

    def begin_fits_u16be_bzero_paths_completion_queue_read_timed(self, *args):
        self.begin_args = args
        raise RuntimeError("synthetic begin failure")


class _FailingBeginCudaModule:
    ResidentCalibratedStack = _FailingBeginStack

    @staticmethod
    def cuda_available() -> bool:
        return True


class _FailingStartStack(_FakeResidentStack):
    last_instance = None

    def __init__(self, frame_count: int, height: int, width: int) -> None:
        super().__init__(frame_count, height, width)
        type(self).last_instance = self

    def start_fits_u16be_bzero_paths_completion_queue_read_timed(self):
        self.start_count += 1
        raise RuntimeError("synthetic start failure")


class _FailingStartCudaModule:
    ResidentCalibratedStack = _FailingStartStack

    @staticmethod
    def cuda_available() -> bool:
        return True


def _write_plan(root: Path, frame_count: int = 4) -> Path:
    frames: list[dict[str, object]] = []
    frame_ids: list[str] = []
    for index in range(frame_count):
        frame_id = f"L{index:02d}"
        path = root / f"light_{index:02d}.fits"
        fits.PrimaryHDU(np.full((32, 32), 1000 + index, dtype=np.uint16)).writeto(path)
        frame_ids.append(frame_id)
        frames.append(
            {
                "id": frame_id,
                "path": str(path),
                "frame_type": "light",
                "filter": "H",
                "height": 32,
                "width": 32,
                "header_summary": {},
            }
        )
    plan = root / "processing_plan.json"
    write_json(
        plan,
        {
            "frames": frames,
            "light_plans": [
                {
                    "frames": frame_ids,
                    "matching_bias_group": "B1",
                    "matching_dark_group": "D1",
                    "matching_flat_group": "F1",
                }
            ],
        },
    )
    return plan


def _prepare(
    plan: Path,
    *,
    defer_start: bool = False,
    cuda_module=_FakeCudaModule,
):
    return prepare_resident_native_read_handoff(
        plan,
        requested="auto",
        resident_fits_read_mode="native_u16_gpu",
        resident_h2d_mode="pinned_ring",
        resident_calibration_batch_frames=4,
        resident_calibration_streams=2,
        resident_calibration_release_mode="callback_queue",
        resident_native_completion_calibration="on",
        resident_prefetch_frames=4,
        resident_prefetch_workers=2,
        cuda_module=cuda_module,
        defer_start=defer_start,
    )


def test_native_read_handoff_transfers_single_stack_owner(tmp_path: Path) -> None:
    handoff = _prepare(_write_plan(tmp_path))

    assert handoff.status == "started"
    assert handoff.callback_summary()["prestarted_frame_count"] == 4
    assert handoff.to_payload()["duplicate_full_frame_reads"] is False

    stack = handoff.acquire(
        filter_name="H",
        height=32,
        width=32,
        frame_ids=list(handoff.frame_ids),
    )
    assert isinstance(stack, _FakeResidentStack)
    assert handoff.status == "transferred"
    assert handoff.acquire(filter_name="H", height=32, width=32, frame_ids=list(handoff.frame_ids)) is None

    handoff.mark_consumed({"native_completion_prestart_begin_to_finish_start_s": 0.25})
    payload = handoff.to_payload()
    assert payload["status"] == "consumed"
    assert payload["timing_s"]["begin_to_calibration_finish_start"] == 0.25


def test_native_read_handoff_mismatch_cancels_before_engine_allocation(tmp_path: Path) -> None:
    handoff = _prepare(_write_plan(tmp_path))
    stack = handoff._stack

    assert handoff.acquire(
        filter_name="other",
        height=32,
        width=32,
        frame_ids=list(handoff.frame_ids),
    ) is None
    assert handoff.status == "cancelled"
    assert handoff.reason == "resident_engine_group_or_frame_mismatch"
    assert stack.cancel_count == 1


def test_native_read_handoff_cancel_releases_owned_queue(tmp_path: Path) -> None:
    handoff = _prepare(_write_plan(tmp_path))
    stack = handoff._stack
    handoff.cancel("unit_test_cancel")

    assert handoff.status == "cancelled"
    assert handoff.reason == "unit_test_cancel"
    assert stack.cancel_count == 1
    assert handoff.to_payload()["cancel_timing"]["cancelled"] is True


def test_native_read_handoff_prepares_then_launches_single_owner(tmp_path: Path) -> None:
    handoff = _prepare(_write_plan(tmp_path), defer_start=True)
    stack = handoff._stack

    assert handoff.status == "prepared"
    assert handoff.prepared is True
    assert handoff.started is False
    assert stack.prepare_args is not None
    assert stack.begin_args is None
    assert handoff.callback_summary()["prestarted_frame_count"] == 0
    prepared_payload = handoff.to_payload()
    assert prepared_payload["memory"]["native_host_buffer_bytes"] == 4 * 32 * 32 * 2
    assert prepared_payload["memory"]["native_host_buffer_pinned"] is True
    assert handoff.launch() is True
    assert handoff.status == "started"
    assert handoff.started is True
    assert stack.start_count == 1
    assert handoff.callback_summary()["prestarted_frame_count"] == 4
    assert handoff.begin_timing["host_buffer_allocation_s"] == 0.015
    assert handoff.begin_timing["begin_submit_s"] == 0.01
    assert handoff.launch() is True
    assert stack.start_count == 1


def test_native_read_handoff_start_failure_cancels_prepared_owner(tmp_path: Path) -> None:
    handoff = _prepare(
        _write_plan(tmp_path),
        defer_start=True,
        cuda_module=_FailingStartCudaModule,
    )

    assert handoff.status == "prepared"
    assert handoff.launch() is False
    assert handoff.status == "failed"
    assert handoff.reason == "handoff_launch_failed"
    assert handoff.error == "synthetic start failure"
    assert handoff._stack is None
    assert _FailingStartStack.last_instance.start_count == 1
    assert _FailingStartStack.last_instance.cancel_count == 1


def test_native_read_handoff_begin_failure_explicitly_cancels_queue(tmp_path: Path) -> None:
    plan = _write_plan(tmp_path)
    handoff = prepare_resident_native_read_handoff(
        plan,
        requested="auto",
        resident_fits_read_mode="native_u16_gpu",
        resident_h2d_mode="pinned_ring",
        resident_calibration_batch_frames=4,
        resident_calibration_streams=2,
        resident_calibration_release_mode="callback_queue",
        resident_native_completion_calibration="on",
        resident_prefetch_frames=4,
        resident_prefetch_workers=2,
        cuda_module=_FailingBeginCudaModule,
    )

    assert handoff.status == "failed"
    assert handoff.reason == "handoff_start_failed"
    assert handoff.error == "synthetic begin failure"
    assert _FailingBeginStack.last_instance.cancel_count == 1
    assert handoff.cancel_timing["cancelled"] is True


def test_native_read_handoff_preserves_existing_calibration_checkpoint(tmp_path: Path) -> None:
    plan = _write_plan(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "calibration_artifacts.json", {"schema_version": 1})

    handoff = prepare_resident_native_read_handoff(
        plan,
        requested="auto",
        run_dir=run,
        resident_fits_read_mode="native_u16_gpu",
        resident_h2d_mode="pinned_ring",
        resident_calibration_batch_frames=4,
        resident_calibration_streams=2,
        resident_calibration_release_mode="callback_queue",
        resident_native_completion_calibration="on",
        cuda_module=_FakeCudaModule,
    )

    assert handoff.status == "not_started"
    assert handoff.reason == "existing_calibration_artifacts_require_engine_validation"
    assert handoff._stack is None


def test_native_completion_queue_plan_honors_ram_budget() -> None:
    plan = plan_native_completion_queue_buffers(
        frame_count=200,
        height=6422,
        width=9600,
        prefetch_frames=32,
        calibration_batch_frames=16,
        calibration_streams=4,
        requested_frames=None,
        ram_budget_gb=24.0,
    )

    assert plan["base_frames"] == 32
    assert plan["planned_frames"] > 32
    assert plan["planned_frames"] <= 200
    assert plan["policy_source"] == "ram_budget_auto"
    assert plan["estimated_bytes"] == plan["planned_frames"] * 6422 * 9600 * 2
