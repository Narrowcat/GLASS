from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from glass.cpu.calibration import calibrate_light
from glass.cpu.cosmetic import detect_isolated_cosmetic_defects, detect_star_protected_cosmetic_defects
from glass.cpu.star_detect import Star
from glass.cpu.integration import weighted_integrate_stack
from glass.cpu.warp import warp_translation
from glass.engine.contracts import DQFlag, DQMask, OutputMapPolicy, StackRequest, TileWindow
from glass.engine.resident_cuda import _output_diagnostics
from glass.engine.resident_source_dq import (
    apply_resident_source_invalid_mask,
    build_resident_source_dq_summary,
    source_invalid_mask_from_dq_mask,
)
from glass.engine.stack_engine import CPUStackEngine
from glass.io.fits_fast import simple_fits_image_spec
from glass.io.fits_io import FitsImageReader
from glass.models import CalibrationPolicy
from tests.conftest import cuda_module_or_skip


def _shift_image(data: np.ndarray, dx: int, dy: int) -> np.ndarray:
    output = np.zeros_like(data, dtype=np.float32)
    h, w = data.shape
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    if src_x0 < src_x1 and src_y0 < src_y1:
        output[dst_y0:dst_y1, dst_x0:dst_x1] = data[src_y0:src_y1, src_x0:src_x1]
    return output


def _resident_star_field() -> np.ndarray:
    image = np.zeros((96, 112), dtype=np.float32)
    yy, xx = np.indices(image.shape, dtype=np.float32)
    for x, y, flux in [
        (12, 17, 100.0),
        (30, 42, 220.0),
        (71, 15, 160.0),
        (88, 63, 180.0),
        (45, 79, 250.0),
        (19, 86, 130.0),
        (101, 33, 145.0),
    ]:
        image += flux * np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * 1.4**2)))
    image += 10.0 + 0.01 * xx + 0.02 * yy
    return image.astype(np.float32)


@dataclass(slots=True)
class _ArrayImageSource:
    data: np.ndarray
    dq: np.ndarray | None = None
    path: Path | None = None

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    channels: int = 1
    dtype: str = "float32"
    metadata: dict[str, object] | None = None

    def __post_init__(self) -> None:
        if self.dq is None:
            self.dq = np.zeros(self.data.shape, dtype=np.uint32)
        if self.metadata is None:
            self.metadata = {}

    def read_tile(self, window: TileWindow, dtype: object = np.float32) -> np.ndarray:
        return np.asarray(self.data[window.as_slices()], dtype=dtype)

    def read_mask_tile(self, window: TileWindow) -> DQMask:
        return DQMask(np.asarray(self.dq[window.as_slices()], dtype=np.uint32).copy())


def test_resident_output_diagnostics_reports_range_and_clipping():
    data = np.array([[-1.0, 0.0, 0.5], [1.5, 70000.0, np.nan]], dtype=np.float32)
    weight = np.array([[1, 1, 1], [1, 1, 0]], dtype=np.float32)

    diagnostics = _output_diagnostics(data, weight)

    assert diagnostics["total_pixels"] == 6
    assert diagnostics["finite_pixels"] == 5
    assert diagnostics["nonfinite_pixels"] == 1
    assert diagnostics["statistics"]["min"] == -1.0
    assert diagnostics["statistics"]["max"] == 70000.0
    assert diagnostics["statistics"]["percentile_method"] == "exact"
    assert diagnostics["statistics"]["percentile_approximation"] is False
    assert diagnostics["normalization_probe"]["method"] == "diagnostic_only_p0_1_to_p99_9"
    assert diagnostics["normalization_probe"]["percentile_method"] == "exact"
    assert diagnostics["clipping_probe"]["lt_0_count"] == 1
    assert diagnostics["clipping_probe"]["gt_1_count"] == 2
    assert diagnostics["clipping_probe"]["gt_65535_count"] == 1
    assert diagnostics["clipping_probe"]["zero_weight_pixels"] == 1


def test_resident_output_diagnostics_large_array_uses_deterministic_percentile_sample():
    data = np.linspace(-1.0, 2.0, 2_000_001, dtype=np.float32)

    diagnostics = _output_diagnostics(data)

    assert diagnostics["total_pixels"] == data.size
    assert diagnostics["finite_pixels"] == data.size
    assert diagnostics["nonfinite_pixels"] == 0
    assert diagnostics["statistics"]["min"] == pytest.approx(float(data.min()))
    assert diagnostics["statistics"]["max"] == pytest.approx(float(data.max()))
    assert diagnostics["statistics"]["percentile_method"] == "deterministic_stride_sample"
    assert diagnostics["statistics"]["percentile_approximation"] is True
    assert diagnostics["statistics"]["percentile_sample_pixels"] < data.size
    assert diagnostics["statistics"]["percentile_stride"] > 1
    assert diagnostics["normalization_probe"]["percentile_method"] == "deterministic_stride_sample"
    assert diagnostics["normalization_probe"]["percentile_approximation"] is True
    assert diagnostics["clipping_probe"]["lt_0_count"] == int(np.count_nonzero(data < 0.0))
    assert diagnostics["clipping_probe"]["gt_1_count"] == int(np.count_nonzero(data > 1.0))
    assert diagnostics["clipping_probe"]["gt_65535_count"] == 0


def test_resident_stack_calibrates_and_integrates_like_cpu():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")

    lights = [
        np.full((4, 5), 1000 + index * 10, dtype=np.float32)
        for index in range(3)
    ]
    bias = np.full((4, 5), 100, dtype=np.float32)
    dark = np.full((4, 5), 120, dtype=np.float32)
    flat = np.full((4, 5), 2, dtype=np.float32)
    policy = CalibrationPolicy(master_dark_includes_bias=True, dark_scaling_enabled=False)

    stack = module.ResidentCalibratedStack(len(lights), 4, 5)
    stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    for index, light in enumerate(lights):
        stack.calibrate_frame(index, light, 60.0, 60.0, asdict(policy))

    cpu_frames = [
        calibrate_light(light, bias, dark, flat, 60.0, 60.0, policy)
        for light in lights
    ]
    cpu_master = np.mean(np.stack(cpu_frames, axis=0), axis=0).astype(np.float32)
    master, weight_map = stack.integrate_mean()

    assert stack.loaded_count == len(lights)
    assert stack.bytes_allocated >= len(lights) * 4 * 5 * 4
    assert np.allclose(master, cpu_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, np.full((4, 5), len(lights), dtype=np.float32))


def test_resident_stack_calibrates_u16be_raw_on_gpu_like_cpu():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")
    if not hasattr(module, "host_pinned_empty_u8"):
        raise AssertionError("uint8 pinned host staging is missing from glass_cuda")

    physical = [
        (np.arange(20, dtype=np.uint16).reshape(4, 5) + np.uint16(1000)),
        (np.arange(20, dtype=np.uint16).reshape(4, 5) + np.uint16(1100)),
    ]
    raw_lights = []
    for frame in physical:
        stored = (frame.astype(np.int32) - 32768).astype(">i2", copy=False)
        raw = module.host_pinned_empty_u8(frame.size * 2)
        raw[:] = stored.view(np.uint8).reshape(-1)
        raw_lights.append(raw)

    bias = np.full((4, 5), 10, dtype=np.float32)
    dark = np.full((4, 5), 20, dtype=np.float32)
    flat = np.full((4, 5), 2, dtype=np.float32)
    policy = CalibrationPolicy(master_dark_includes_bias=True, dark_scaling_enabled=False, flat_floor=0.05)

    stack = module.ResidentCalibratedStack(len(raw_lights), 4, 5)
    stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    released: list[int] = []
    timing = stack.calibrate_frames_fits_u16be_bzero_host_async_multistream_callback_release_timed(
        [0, 1],
        raw_lights,
        [60.0, 60.0],
        [60.0, 60.0],
        2,
        2,
        lambda indices: released.extend(int(item) for item in indices),
        asdict(policy),
    )

    cpu_frames = [
        calibrate_light(frame.astype(np.float32), bias, dark, flat, 60.0, 60.0, policy)
        for frame in physical
    ]
    cpu_master = np.mean(np.stack(cpu_frames, axis=0), axis=0).astype(np.float32)
    master, weight_map = stack.integrate_mean()

    assert released == [0, 1]
    assert timing["h2d_mode"] == "fits_u16be_bzero_gpu_decode_callback_release_batch"
    assert timing["source_sample_format"] == "fits_bitpix16_bzero32768_big_endian"
    assert timing["raw_h2d_bytes"] == 2 * 4 * 5 * 2
    assert timing["float32_host_bytes_avoided"] == 2 * 4 * 5 * 4
    assert np.allclose(master, cpu_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, np.full((4, 5), len(raw_lights), dtype=np.float32))


def test_resident_stack_calibrates_u16be_paths_on_gpu_like_cpu(tmp_path: Path):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")
    if not hasattr(
        module.ResidentCalibratedStack,
        "calibrate_frames_fits_u16be_bzero_paths_multistream_timed",
    ):
        pytest.skip("native path-read FITS u16 calibration is not available")

    physical = [
        (np.arange(20, dtype=np.uint16).reshape(4, 5) + np.uint16(1200)),
        (np.arange(20, dtype=np.uint16).reshape(4, 5) + np.uint16(1300)),
    ]
    paths = []
    specs = []
    for index, frame in enumerate(physical):
        path = tmp_path / f"resident_path_read_u16_{index}.fits"
        stored = (frame.astype(np.int32) - 32768).astype(np.int16)
        hdu = fits.PrimaryHDU(stored)
        hdu.header["BSCALE"] = 1.0
        hdu.header["BZERO"] = 32768.0
        hdu.writeto(path)
        spec = simple_fits_image_spec(path)
        paths.append(path)
        specs.append(spec)

    bias = np.full((4, 5), 10, dtype=np.float32)
    dark = np.full((4, 5), 20, dtype=np.float32)
    flat = np.full((4, 5), 2, dtype=np.float32)
    policy = CalibrationPolicy(master_dark_includes_bias=True, dark_scaling_enabled=False, flat_floor=0.05)

    stack = module.ResidentCalibratedStack(len(paths), 4, 5)
    stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    timing = stack.calibrate_frames_fits_u16be_bzero_paths_multistream_timed(
        [0, 1],
        paths,
        [spec.data_offset for spec in specs],
        [spec.width * spec.height * 2 for spec in specs],
        [60.0, 60.0],
        [60.0, 60.0],
        2,
        2,
        asdict(policy),
    )

    cpu_frames = [
        calibrate_light(frame.astype(np.float32), bias, dark, flat, 60.0, 60.0, policy)
        for frame in physical
    ]
    cpu_master = np.mean(np.stack(cpu_frames, axis=0), axis=0).astype(np.float32)
    master, weight_map = stack.integrate_mean()

    assert timing["h2d_mode"] == "fits_u16be_bzero_native_path_read_calibration_batch"
    assert timing["source_sample_format"] == "fits_bitpix16_bzero32768_big_endian"
    assert timing["raw_h2d_bytes"] == 2 * 4 * 5 * 2
    assert timing["native_path_read_bytes"] == 2 * 4 * 5 * 2
    assert timing["native_path_host_buffer_bytes"] == 2 * 4 * 5 * 2
    assert timing["native_path_host_buffer_model"] == "cuda_host_alloc_portable_pinned_lane_buffers"
    assert timing["native_path_host_buffer_pinned"] is True
    assert np.allclose(master, cpu_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, np.full((4, 5), len(paths), dtype=np.float32))


def test_resident_stack_calibrates_u16be_paths_completion_queue_on_gpu_like_cpu(tmp_path: Path):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")
    if not hasattr(
        module.ResidentCalibratedStack,
        "calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed",
    ):
        pytest.skip("native completion FITS u16 calibration is not available")

    physical = [
        (np.arange(20, dtype=np.uint16).reshape(4, 5) + np.uint16(1400)),
        (np.arange(20, dtype=np.uint16).reshape(4, 5) + np.uint16(1500)),
    ]
    paths = []
    specs = []
    for index, frame in enumerate(physical):
        path = tmp_path / f"resident_completion_read_u16_{index}.fits"
        stored = (frame.astype(np.int32) - 32768).astype(np.int16)
        hdu = fits.PrimaryHDU(stored)
        hdu.header["BSCALE"] = 1.0
        hdu.header["BZERO"] = 32768.0
        hdu.writeto(path)
        spec = simple_fits_image_spec(path)
        paths.append(path)
        specs.append(spec)

    bias = np.full((4, 5), 10, dtype=np.float32)
    dark = np.full((4, 5), 20, dtype=np.float32)
    flat = np.full((4, 5), 2, dtype=np.float32)
    policy = CalibrationPolicy(master_dark_includes_bias=True, dark_scaling_enabled=False, flat_floor=0.05)

    stack = module.ResidentCalibratedStack(len(paths), 4, 5)
    stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    timing = stack.calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed(
        [0, 1],
        paths,
        [spec.data_offset for spec in specs],
        [spec.width * spec.height * 2 for spec in specs],
        [60.0, 60.0],
        [60.0, 60.0],
        2,
        4,
        2,
        asdict(policy),
    )

    cpu_frames = [
        calibrate_light(frame.astype(np.float32), bias, dark, flat, 60.0, 60.0, policy)
        for frame in physical
    ]
    cpu_master = np.mean(np.stack(cpu_frames, axis=0), axis=0).astype(np.float32)
    master, weight_map = stack.integrate_mean()

    assert timing["h2d_mode"] == "fits_u16be_bzero_native_completion_calibration_batch"
    assert timing["event_mode"] == "native_completion_queue_buffer_reuse_events"
    assert timing["native_completion_submit_count"] == 2
    assert timing["native_completion_count"] == 2
    assert timing["queue_buffer_count"] == 2
    assert timing["worker_count"] == 2
    assert timing["native_completion_slot_release_mode"] == "event_query_deferred_reuse"
    assert timing["native_completion_consumer_schedule_mode"] == "completion_lane_wave_drain"
    assert timing["native_completion_consumer_wave_fill_mode"] == "multi_wait"
    assert timing["native_completion_consumer_wave_fill_policy"] == "disabled"
    assert timing["native_completion_consumer_wave_fill_wait_strategy"] == "disabled"
    assert timing["native_completion_consumer_wave_fill_wait_strategy_requested"] == "auto"
    assert timing["native_completion_consumer_wave_fill_wait_us"] == 0
    assert timing["native_completion_consumer_wave_count"] >= 1
    assert timing["native_completion_consumer_max_wave_frames"] >= 1
    assert timing["native_completion_slot_reuse_count"] == 0
    assert timing["native_completion_final_h2d_collect_count"] == 2
    assert timing["native_path_host_buffer_model"] == "cuda_host_alloc_portable_pinned_completion_ring"
    assert timing["native_path_host_buffer_pinned"] is True
    assert timing["raw_h2d_bytes"] == 2 * 4 * 5 * 2
    assert timing["native_path_read_bytes"] == 2 * 4 * 5 * 2
    assert timing["native_path_read_backend_policy"] == "auto"
    assert timing["native_completion_read_backend_policy"] == "auto"
    expected_auto_backend = "win32_sequential_scan" if os.name == "nt" else "std_ifstream"
    assert timing["native_path_read_backend"] == expected_auto_backend
    assert timing["native_completion_read_backend"] == expected_auto_backend
    assert np.allclose(master, cpu_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, np.full((4, 5), len(paths), dtype=np.float32))

    std_policy = asdict(policy)
    std_policy["native_completion_read_backend"] = "std_ifstream"
    std_stack = module.ResidentCalibratedStack(len(paths), 4, 5)
    std_stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    std_timing = std_stack.calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed(
        [0, 1],
        paths,
        [spec.data_offset for spec in specs],
        [spec.width * spec.height * 2 for spec in specs],
        [60.0, 60.0],
        [60.0, 60.0],
        2,
        4,
        2,
        std_policy,
    )
    std_master, std_weight_map = std_stack.integrate_mean()
    assert std_timing["native_path_read_backend_policy"] == "std_ifstream"
    assert std_timing["native_completion_read_backend_policy"] == "std_ifstream"
    assert std_timing["native_path_read_backend"] == "std_ifstream"
    assert std_timing["native_completion_read_backend"] == "std_ifstream"
    assert np.allclose(std_master, cpu_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(std_weight_map, np.full((4, 5), len(paths), dtype=np.float32))

    wait_policy = asdict(policy)
    wait_policy["native_completion_consumer_wave_fill_wait_us"] = 1000
    wait_stack = module.ResidentCalibratedStack(len(paths), 4, 5)
    wait_stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    wait_timing = wait_stack.calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed(
        [0, 1],
        paths,
        [spec.data_offset for spec in specs],
        [spec.width * spec.height * 2 for spec in specs],
        [60.0, 60.0],
        [60.0, 60.0],
        2,
        4,
        2,
        wait_policy,
    )
    wait_master, wait_weight_map = wait_stack.integrate_mean()
    assert wait_timing["native_completion_consumer_wave_fill_wait_strategy_requested"] == "auto"
    expected_wait_strategy = "micro_poll_yield" if os.name == "nt" else "condition_variable_wait_for"
    assert wait_timing["native_completion_consumer_wave_fill_wait_strategy"] == expected_wait_strategy
    assert wait_timing["native_completion_consumer_wave_fill_auto_micro_poll_max_wait_us"] == (
        1000 if os.name == "nt" else 500
    )
    assert np.allclose(wait_master, cpu_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(wait_weight_map, np.full((4, 5), len(paths), dtype=np.float32))

    condition_policy = dict(wait_policy)
    condition_policy["native_completion_consumer_wave_fill_wait_strategy"] = "condition_variable"
    condition_stack = module.ResidentCalibratedStack(len(paths), 4, 5)
    condition_stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    condition_timing = condition_stack.calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed(
        [0, 1],
        paths,
        [spec.data_offset for spec in specs],
        [spec.width * spec.height * 2 for spec in specs],
        [60.0, 60.0],
        [60.0, 60.0],
        2,
        4,
        2,
        condition_policy,
    )
    condition_master, condition_weight_map = condition_stack.integrate_mean()
    assert condition_timing["native_completion_consumer_wave_fill_wait_strategy_requested"] == (
        "condition_variable"
    )
    assert condition_timing["native_completion_consumer_wave_fill_wait_strategy"] == (
        "condition_variable_wait_for"
    )
    np.testing.assert_array_equal(condition_master, wait_master)
    np.testing.assert_array_equal(condition_weight_map, wait_weight_map)

    invalid_micro_poll_policy = dict(wait_policy)
    invalid_micro_poll_policy["native_completion_consumer_wave_fill_wait_us"] = 1001
    invalid_micro_poll_policy["native_completion_consumer_wave_fill_wait_strategy"] = "micro_poll"
    invalid_stack = module.ResidentCalibratedStack(len(paths), 4, 5)
    invalid_stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    with pytest.raises(ValueError, match="must not exceed 1000 microseconds"):
        invalid_stack.calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed(
            [0, 1],
            paths,
            [spec.data_offset for spec in specs],
            [spec.width * spec.height * 2 for spec in specs],
            [60.0, 60.0],
            [60.0, 60.0],
            2,
            4,
            2,
            invalid_micro_poll_policy,
        )

    if os.name == "nt":
        win32_policy = asdict(policy)
        win32_policy["native_completion_read_backend"] = "win32_sequential_scan"
        win32_stack = module.ResidentCalibratedStack(len(paths), 4, 5)
        win32_stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
        win32_timing = win32_stack.calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed(
            [0, 1],
            paths,
            [spec.data_offset for spec in specs],
            [spec.width * spec.height * 2 for spec in specs],
            [60.0, 60.0],
            [60.0, 60.0],
            2,
            4,
            2,
            win32_policy,
        )
        win32_master, win32_weight_map = win32_stack.integrate_mean()
        assert win32_timing["native_path_read_backend_policy"] == "win32_sequential_scan"
        assert win32_timing["native_completion_read_backend_policy"] == "win32_sequential_scan"
        assert win32_timing["native_path_read_backend"] == "win32_sequential_scan"
        assert win32_timing["native_completion_read_backend"] == "win32_sequential_scan"
        assert np.allclose(win32_master, cpu_master, rtol=1e-5, atol=1e-5)
        assert np.allclose(win32_weight_map, np.full((4, 5), len(paths), dtype=np.float32))

        unbuffered_policy = asdict(policy)
        unbuffered_policy["native_completion_read_backend"] = "win32_unbuffered"
        unbuffered_stack = module.ResidentCalibratedStack(len(paths), 4, 5)
        unbuffered_stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
        unbuffered_timing = (
            unbuffered_stack.calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed(
                [0, 1],
                paths,
                [spec.data_offset for spec in specs],
                [spec.width * spec.height * 2 for spec in specs],
                [60.0, 60.0],
                [60.0, 60.0],
                2,
                4,
                2,
                unbuffered_policy,
            )
        )
        unbuffered_master, unbuffered_weight_map = unbuffered_stack.integrate_mean()
        payload_bytes = specs[0].width * specs[0].height * 2
        payload_offsets = [spec.data_offset % 4096 for spec in specs]
        storage_bytes = [((offset + payload_bytes + 4095) // 4096) * 4096 for offset in payload_offsets]

        assert unbuffered_timing["native_path_read_backend_policy"] == "win32_unbuffered"
        assert unbuffered_timing["native_completion_read_backend_policy"] == "win32_unbuffered"
        assert unbuffered_timing["native_path_read_backend"] == "win32_unbuffered"
        assert unbuffered_timing["native_completion_read_backend"] == "win32_unbuffered"
        assert unbuffered_timing["native_path_read_alignment_bytes"] == 4096
        assert unbuffered_timing["native_completion_read_alignment_bytes"] == 4096
        assert unbuffered_timing["native_completion_payload_buffer_offset_min"] == min(
            payload_offsets
        )
        assert unbuffered_timing["native_completion_payload_buffer_offset_max"] == max(
            payload_offsets
        )
        assert unbuffered_timing["native_path_storage_request_bytes"] == sum(storage_bytes)
        assert unbuffered_timing["native_path_storage_read_bytes"] == sum(storage_bytes)
        assert unbuffered_timing["native_completion_storage_request_bytes"] == sum(storage_bytes)
        assert unbuffered_timing["native_completion_storage_read_bytes"] == sum(storage_bytes)
        assert unbuffered_timing["native_path_host_buffer_bytes_per_slot"] == max(storage_bytes)
        np.testing.assert_array_equal(unbuffered_master, win32_master)
        np.testing.assert_array_equal(unbuffered_weight_map, win32_weight_map)


def test_resident_stack_prestarts_u16be_completion_read_before_master_upload(tmp_path: Path):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")
    required = (
        "begin_fits_u16be_bzero_paths_completion_queue_read_timed",
        "finish_fits_u16be_bzero_paths_completion_queue_calibration_timed",
        "cancel_fits_u16be_bzero_paths_completion_queue_read",
    )
    if not all(hasattr(module.ResidentCalibratedStack, name) for name in required):
        pytest.skip("native completion prestart FITS u16 calibration is not available")

    physical = [
        (np.arange(20, dtype=np.uint16).reshape(4, 5) + np.uint16(2100)),
        (np.arange(20, dtype=np.uint16).reshape(4, 5) + np.uint16(2200)),
        (np.arange(20, dtype=np.uint16).reshape(4, 5) + np.uint16(2300)),
    ]
    paths = []
    specs = []
    for index, frame in enumerate(physical):
        path = tmp_path / f"resident_completion_prestart_u16_{index}.fits"
        stored = (frame.astype(np.int32) - 32768).astype(np.int16)
        hdu = fits.PrimaryHDU(stored)
        hdu.header["BSCALE"] = 1.0
        hdu.header["BZERO"] = 32768.0
        hdu.writeto(path)
        spec = simple_fits_image_spec(path)
        paths.append(path)
        specs.append(spec)

    bias = np.full((4, 5), 11, dtype=np.float32)
    dark = np.full((4, 5), 19, dtype=np.float32)
    flat = np.full((4, 5), 2, dtype=np.float32)
    policy = CalibrationPolicy(master_dark_includes_bias=True, dark_scaling_enabled=False, flat_floor=0.05)

    stack = module.ResidentCalibratedStack(len(paths), 4, 5)
    begin = stack.begin_fits_u16be_bzero_paths_completion_queue_read_timed(
        [0, 1, 2],
        paths,
        [spec.data_offset for spec in specs],
        [spec.width * spec.height * 2 for spec in specs],
        2,
        4,
        2,
        asdict(policy),
    )
    stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    finish_policy = asdict(policy)
    finish_policy["native_completion_consumer_wave_fill_wait_us"] = 1000
    timing = stack.finish_fits_u16be_bzero_paths_completion_queue_calibration_timed(
        [60.0, 60.0, 60.0],
        [60.0, 60.0, 60.0],
        2,
        finish_policy,
    )

    cpu_frames = [
        calibrate_light(frame.astype(np.float32), bias, dark, flat, 60.0, 60.0, policy)
        for frame in physical
    ]
    cpu_master = np.mean(np.stack(cpu_frames, axis=0), axis=0).astype(np.float32)
    master, weight_map = stack.integrate_mean()

    assert begin["prestart_started"] is True
    assert begin["initial_submit_count"] == 3
    assert begin["native_path_host_buffer_model"] == (
        "cuda_host_alloc_portable_pinned_completion_prestart_ring"
    )
    assert timing["native_completion_consumer_wave_fill_wait_strategy_requested"] == "auto"
    assert timing["native_completion_consumer_wave_fill_wait_strategy"] == (
        "micro_poll_yield" if os.name == "nt" else "condition_variable_wait_for"
    )
    assert timing["h2d_mode"] == "fits_u16be_bzero_native_completion_prestart_calibration_batch"
    assert timing["timing_model"] == "native_completion_prestarted_queue_read_overlap_then_h2d_gpu_decode_calibration"
    assert timing["native_completion_prestart_enabled"] is True
    assert timing["native_completion_submit_count"] == 3
    assert timing["native_completion_count"] == 3
    assert timing["native_completion_consumer_schedule_mode"] == "completion_prestart_lane_wave_drain"
    assert timing["native_path_host_buffer_model"] == (
        "cuda_host_alloc_portable_pinned_completion_prestart_ring"
    )
    assert timing["raw_h2d_bytes"] == 3 * 4 * 5 * 2
    assert timing["native_path_read_bytes"] == 3 * 4 * 5 * 2
    assert np.allclose(master, cpu_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, np.full((4, 5), len(paths), dtype=np.float32))

    if os.name == "nt":
        unbuffered_policy = asdict(policy)
        unbuffered_policy["native_completion_read_backend"] = "win32_unbuffered"
        unbuffered_stack = module.ResidentCalibratedStack(len(paths), 4, 5)
        unbuffered_begin = (
            unbuffered_stack.begin_fits_u16be_bzero_paths_completion_queue_read_timed(
                [0, 1, 2],
                paths,
                [spec.data_offset for spec in specs],
                [spec.width * spec.height * 2 for spec in specs],
                2,
                4,
                2,
                unbuffered_policy,
            )
        )
        unbuffered_stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
        unbuffered_timing = (
            unbuffered_stack.finish_fits_u16be_bzero_paths_completion_queue_calibration_timed(
                [60.0, 60.0, 60.0],
                [60.0, 60.0, 60.0],
                2,
                unbuffered_policy,
            )
        )
        unbuffered_master, unbuffered_weight_map = unbuffered_stack.integrate_mean()

        assert unbuffered_begin["native_completion_read_backend_policy"] == "win32_unbuffered"
        assert unbuffered_begin["native_path_read_alignment_bytes"] == 4096
        assert unbuffered_begin["native_path_host_buffer_bytes_per_slot"] == 4096
        assert unbuffered_timing["native_completion_read_backend"] == "win32_unbuffered"
        assert unbuffered_timing["native_completion_storage_read_bytes"] == 3 * 4096
        np.testing.assert_array_equal(unbuffered_master, master)
        np.testing.assert_array_equal(unbuffered_weight_map, weight_map)


def test_resident_stack_native_completion_captures_centered_raw_reference_samples(tmp_path: Path):
    module = cuda_module_or_skip()
    required = (
        "begin_fits_u16be_bzero_paths_completion_queue_read_timed",
        "finish_fits_u16be_bzero_paths_completion_queue_calibration_timed",
        "cancel_fits_u16be_bzero_paths_completion_queue_read",
    )
    if not all(hasattr(module.ResidentCalibratedStack, name) for name in required):
        pytest.skip("native completion prestart FITS u16 calibration is not available")

    height = 9
    width = 11
    frame_count = 8
    sample_side = 7
    sample_stride = 3
    crop_x0 = 2
    crop_y0 = 1
    sample_ys = np.array([1, 4, 7])
    sample_xs = np.array([2, 5, 8])
    probe_values = np.array(
        [[0, 1, 32767], [32768, 32769, 65535], [17, 4096, 61234]],
        dtype=np.uint16,
    )
    paths: list[Path] = []
    specs = []
    for frame_offset in range(frame_count):
        values = (
            np.arange(height * width, dtype=np.uint32).reshape(height, width) * 137
            + frame_offset * 7919
        ) % 65536
        frame = values.astype(np.uint16)
        frame[np.ix_(sample_ys, sample_xs)] = (probe_values.astype(np.uint32) + frame_offset) % 65536
        path = tmp_path / f"resident_completion_reference_capture_{frame_offset}.fits"
        hdu = fits.PrimaryHDU((frame.astype(np.int32) - 32768).astype(np.int16))
        hdu.header["BSCALE"] = 1.0
        hdu.header["BZERO"] = 32768.0
        hdu.writeto(path)
        paths.append(path)
        specs.append(simple_fits_image_spec(path))

    policy = CalibrationPolicy(
        master_dark_includes_bias=True,
        dark_scaling_enabled=False,
        flat_floor=0.05,
    )
    base_policy = asdict(policy)
    queue_indices = [6, 2, 7, 0, 5, 1, 4, 3]
    bias = np.zeros((height, width), dtype=np.float32)
    dark = np.zeros((height, width), dtype=np.float32)
    flat = np.ones((height, width), dtype=np.float32)

    def execute(
        finish_policy: dict[str, object],
        *,
        read_backend: str | None = None,
    ) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
        stack = module.ResidentCalibratedStack(frame_count, height, width)
        begin_policy = dict(base_policy)
        if read_backend is not None:
            begin_policy["native_completion_read_backend"] = read_backend
        stack.begin_fits_u16be_bzero_paths_completion_queue_read_timed(
            queue_indices,
            paths,
            [spec.data_offset for spec in specs],
            [spec.width * spec.height * 2 for spec in specs],
            2,
            4,
            4,
            begin_policy,
        )
        stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
        timing = stack.finish_fits_u16be_bzero_paths_completion_queue_calibration_timed(
            [60.0] * frame_count,
            [60.0] * frame_count,
            2,
            finish_policy,
        )
        master, weight_map = stack.integrate_mean()
        return timing, master, weight_map

    requested_offsets = [7, 1, 5, 0]
    capture_policy: dict[str, object] = {
        **base_policy,
        "native_completion_reference_scout_frame_offsets": requested_offsets,
        "native_completion_reference_scout_sample_side": sample_side,
        "native_completion_reference_scout_sample_stride": sample_stride,
    }
    timing, capture_master, capture_weight = execute(capture_policy)

    expected_samples = []
    for frame_offset in requested_offsets:
        with FitsImageReader(paths[frame_offset]) as reader:
            crop = reader.read_tile(
                crop_y0,
                crop_y0 + sample_side,
                crop_x0,
                crop_x0 + sample_side,
            )
        expected_samples.append(
            np.ascontiguousarray(crop[::sample_stride, ::sample_stride], dtype=np.float32)
        )
    expected = np.stack(expected_samples)
    captured = timing["native_completion_reference_scout_samples"]

    assert isinstance(captured, np.ndarray)
    assert captured.dtype == np.float32
    assert captured.flags.c_contiguous
    np.testing.assert_array_equal(captured, expected)
    assert timing["native_completion_reference_scout_requested_frame_offsets"] == requested_offsets
    assert timing["native_completion_reference_scout_captured_frame_offsets"] == requested_offsets
    assert timing["native_completion_reference_scout_requested_count"] == len(requested_offsets)
    assert timing["native_completion_reference_scout_captured_count"] == len(requested_offsets)
    assert timing["native_completion_reference_scout_sample_side"] == sample_side
    assert timing["native_completion_reference_scout_sample_stride"] == sample_stride
    assert timing["native_completion_reference_scout_crop_origin_xy"] == [crop_x0, crop_y0]
    assert timing["native_completion_reference_scout_crop_shape"] == [sample_side, sample_side]
    assert timing["native_completion_reference_scout_sample_shape"] == list(expected.shape[1:])
    assert timing["native_completion_reference_scout_bytes"] == expected.nbytes
    assert timing["native_completion_reference_scout_decode_s"] >= 0.0
    assert timing["native_completion_reference_scout_capture_model"] == (
        "centered_strided_fits_u16be_bzero32768_bits_xor_0x8000_v1"
    )
    assert timing["native_completion_reference_scout_bytes"] < (
        len(requested_offsets) * height * width * np.dtype(np.float32).itemsize
    )
    assert timing["native_completion_read_bytes"] == frame_count * height * width * 2
    assert sorted(timing["native_completion_order_sample"]) == list(range(frame_count))

    baseline_timing, baseline_master, baseline_weight = execute(base_policy)
    assert not any(key.startswith("native_completion_reference_scout_") for key in baseline_timing)
    np.testing.assert_array_equal(capture_master, baseline_master)
    np.testing.assert_array_equal(capture_weight, baseline_weight)

    if os.name == "nt":
        unbuffered_timing, unbuffered_master, unbuffered_weight = execute(
            capture_policy,
            read_backend="win32_unbuffered",
        )
        assert unbuffered_timing["native_completion_read_backend"] == "win32_unbuffered"
        assert unbuffered_timing["native_completion_payload_buffer_offset_min"] == 2880
        assert unbuffered_timing["native_completion_payload_buffer_offset_max"] == 2880
        np.testing.assert_array_equal(
            unbuffered_timing["native_completion_reference_scout_samples"],
            expected,
        )
        np.testing.assert_array_equal(unbuffered_master, capture_master)
        np.testing.assert_array_equal(unbuffered_weight, capture_weight)

    validation_stack = module.ResidentCalibratedStack(frame_count, height, width)
    validation_stack.begin_fits_u16be_bzero_paths_completion_queue_read_timed(
        queue_indices,
        paths,
        [spec.data_offset for spec in specs],
        [spec.width * spec.height * 2 for spec in specs],
        2,
        4,
        4,
        base_policy,
    )
    invalid_capture_policies = [
        ({"native_completion_reference_scout_frame_offsets": [0]}, "requires sample_side"),
        (
            {
                "native_completion_reference_scout_frame_offsets": [],
                "native_completion_reference_scout_sample_side": 7,
                "native_completion_reference_scout_sample_stride": 3,
            },
            "must not be empty",
        ),
        (
            {
                "native_completion_reference_scout_frame_offsets": [1, 1],
                "native_completion_reference_scout_sample_side": 7,
                "native_completion_reference_scout_sample_stride": 3,
            },
            "duplicate",
        ),
        (
            {
                "native_completion_reference_scout_frame_offsets": [frame_count],
                "native_completion_reference_scout_sample_side": 7,
                "native_completion_reference_scout_sample_stride": 3,
            },
            "out-of-range",
        ),
        (
            {
                "native_completion_reference_scout_frame_offsets": [1.5],
                "native_completion_reference_scout_sample_side": 7,
                "native_completion_reference_scout_sample_stride": 3,
            },
            "only integers",
        ),
        (
            {
                "native_completion_reference_scout_frame_offsets": [0],
                "native_completion_reference_scout_sample_side": 0,
                "native_completion_reference_scout_sample_stride": 3,
            },
            "positive integer",
        ),
        (
            {
                "native_completion_reference_scout_frame_offsets": [0],
                "native_completion_reference_scout_sample_side": 7,
                "native_completion_reference_scout_sample_stride": 0,
            },
            "positive integer",
        ),
    ]
    for extension, message in invalid_capture_policies:
        with pytest.raises(ValueError, match=message):
            validation_stack.finish_fits_u16be_bzero_paths_completion_queue_calibration_timed(
                [60.0] * frame_count,
                [60.0] * frame_count,
                2,
                {**base_policy, **extension},
            )
    cancelled = validation_stack.cancel_fits_u16be_bzero_paths_completion_queue_read()
    assert cancelled["cancelled"] is True


def test_resident_stack_prepares_completion_queue_without_reading_then_starts(tmp_path: Path):
    module = cuda_module_or_skip()
    required = (
        "prepare_fits_u16be_bzero_paths_completion_queue_read_timed",
        "start_fits_u16be_bzero_paths_completion_queue_read_timed",
        "finish_fits_u16be_bzero_paths_completion_queue_calibration_timed",
        "cancel_fits_u16be_bzero_paths_completion_queue_read",
    )
    if not all(hasattr(module.ResidentCalibratedStack, name) for name in required):
        pytest.skip("prepared native completion FITS u16 calibration is not available")

    physical = [
        np.arange(20, dtype=np.uint16).reshape(4, 5) + np.uint16(3100),
        np.arange(20, dtype=np.uint16).reshape(4, 5) + np.uint16(3200),
    ]
    paths: list[Path] = []
    specs = []
    for index, frame in enumerate(physical):
        path = tmp_path / f"resident_completion_prepare_u16_{index}.fits"
        hdu = fits.PrimaryHDU((frame.astype(np.int32) - 32768).astype(np.int16))
        hdu.header["BSCALE"] = 1.0
        hdu.header["BZERO"] = 32768.0
        hdu.writeto(path)
        paths.append(path)
        specs.append(simple_fits_image_spec(path))

    bias = np.full((4, 5), 7, dtype=np.float32)
    dark = np.full((4, 5), 13, dtype=np.float32)
    flat = np.full((4, 5), 2, dtype=np.float32)
    policy = CalibrationPolicy(master_dark_includes_bias=True, dark_scaling_enabled=False, flat_floor=0.05)
    stack = module.ResidentCalibratedStack(len(paths), 4, 5)
    prepared = stack.prepare_fits_u16be_bzero_paths_completion_queue_read_timed(
        [0, 1],
        paths,
        [spec.data_offset for spec in specs],
        [spec.width * spec.height * 2 for spec in specs],
        2,
        4,
        2,
        asdict(policy),
    )

    assert prepared["queue_prepared"] is True
    assert prepared["prestart_started"] is False
    assert prepared["submit_count"] == 0
    assert prepared["initial_submit_count"] == 0
    assert prepared["prepare_total_s"] >= prepared["host_buffer_allocation_s"] >= 0.0
    with pytest.raises(RuntimeError, match="prepared but not started"):
        stack.finish_fits_u16be_bzero_paths_completion_queue_calibration_timed(
            [60.0, 60.0],
            [60.0, 60.0],
            2,
            asdict(policy),
        )

    stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    started = stack.start_fits_u16be_bzero_paths_completion_queue_read_timed()
    assert started["queue_prepared"] is True
    assert started["prestart_started"] is True
    assert started["initial_submit_count"] == 2
    assert started["prepared_to_start_s"] >= 0.0
    with pytest.raises(RuntimeError, match="already started"):
        stack.start_fits_u16be_bzero_paths_completion_queue_read_timed()
    timing = stack.finish_fits_u16be_bzero_paths_completion_queue_calibration_timed(
        [60.0, 60.0],
        [60.0, 60.0],
        2,
        asdict(policy),
    )

    cpu_frames = [
        calibrate_light(frame.astype(np.float32), bias, dark, flat, 60.0, 60.0, policy)
        for frame in physical
    ]
    master, weight_map = stack.integrate_mean()
    assert timing["native_completion_submit_count"] == 2
    assert timing["native_completion_count"] == 2
    assert np.allclose(master, np.mean(np.stack(cpu_frames), axis=0), rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, np.full((4, 5), 2, dtype=np.float32))

    no_read_stack = module.ResidentCalibratedStack(1, 4, 5)
    missing = tmp_path / "missing_but_not_read_during_prepare.fits"
    no_read = no_read_stack.prepare_fits_u16be_bzero_paths_completion_queue_read_timed(
        [0],
        [missing],
        [2880],
        [4 * 5 * 2],
        1,
        2,
        1,
        asdict(policy),
    )
    assert no_read["queue_prepared"] is True
    cancelled = no_read_stack.cancel_fits_u16be_bzero_paths_completion_queue_read()
    assert cancelled["cancelled"] is True
    assert cancelled["queue_prepared"] is True
    assert cancelled["prestart_started"] is False

    empty_stack = module.ResidentCalibratedStack(1, 4, 5)
    empty = empty_stack.begin_fits_u16be_bzero_paths_completion_queue_read_timed(
        [],
        [],
        [],
        [],
        1,
        2,
        1,
        asdict(policy),
    )
    assert empty == {
        "schema_version": 1,
        "backend": "native_completion_prestart_read_queue",
        "prestart_started": False,
        "frame_count": 0,
        "queue_buffer_count": 0,
        "worker_count": 0,
        "submit_count": 0,
        "native_path_host_buffer_bytes": 0,
        "native_path_host_buffer_bytes_per_slot": 0,
        "native_path_read_alignment_bytes": 1,
        "native_path_host_buffer_model": "none",
        "native_path_host_buffer_pinned": False,
        "native_completion_read_alignment_bytes": 1,
        "native_completion_payload_buffer_offset_min": 0,
        "native_completion_payload_buffer_offset_max": 0,
        "native_completion_read_backend_policy": "auto",
        "begin_submit_s": 0.0,
    }


def test_resident_stack_tile_local_mean_matches_cpu_reference():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")

    yy, xx = np.indices((5, 6), dtype=np.float32)
    frames = [
        (10.0 + xx).astype(np.float32),
        (20.0 + yy * 2.0).astype(np.float32),
        (30.0 + xx * 0.25 + yy * 0.5).astype(np.float32),
    ]
    frames[1][2, 3] = np.nan
    weights = np.array([1.0, 1.0, 0.5], dtype=np.float32)
    target_mask = np.array([0, 1, 0], dtype=np.uint8)
    tile_extents = np.array([[1, 1, 5, 4]], dtype=np.int32)
    tile_multipliers = np.array([2.0], dtype=np.float32)

    stack = module.ResidentCalibratedStack(len(frames), 5, 6)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    master, weight_map, timing = stack.integrate_tile_local_mean(
        target_mask,
        tile_extents,
        tile_multipliers,
        weights,
    )

    expected_sum = np.zeros((5, 6), dtype=np.float32)
    expected_weight = np.zeros((5, 6), dtype=np.float32)
    for frame_index, frame in enumerate(frames):
        effective = np.full((5, 6), weights[frame_index], dtype=np.float32)
        if target_mask[frame_index]:
            effective[1:4, 1:5] *= tile_multipliers[0]
        valid = np.isfinite(frame) & np.isfinite(effective) & (effective > 0.0)
        expected_sum[valid] += frame[valid] * effective[valid]
        expected_weight[valid] += effective[valid]
    expected_master = np.zeros((5, 6), dtype=np.float32)
    valid_weight = expected_weight > 0.0
    expected_master[valid_weight] = expected_sum[valid_weight] / expected_weight[valid_weight]
    unweighted_master, unweighted_weight = stack.integrate_mean(weights)

    assert timing["timing_model"] == "native_resident_tile_local_weighted_mean_one_sync"
    assert timing["rejection"] == "none"
    assert timing["modifies_resident_stack"] is False
    assert timing["target_frame_count"] == 1
    assert timing["tile_count"] == 1
    assert np.allclose(master, expected_master, rtol=1e-6, atol=1e-6)
    assert np.allclose(weight_map, expected_weight, rtol=1e-6, atol=1e-6)
    assert not np.allclose(master[1:4, 1:5], unweighted_master[1:4, 1:5])
    assert np.allclose(weight_map[0, 0], unweighted_weight[0, 0], rtol=1e-6, atol=1e-6)


def _expected_tile_local_sigma(
    frames: list[np.ndarray],
    weights: np.ndarray,
    target_mask: np.ndarray,
    tile_extents: np.ndarray,
    tile_multipliers: np.ndarray,
    low_sigma: float,
    high_sigma: float,
    winsorize: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    height, width = frames[0].shape
    master = np.zeros((height, width), dtype=np.float32)
    weight_map = np.zeros((height, width), dtype=np.float32)
    coverage = np.zeros((height, width), dtype=np.float32)
    low_reject = np.zeros((height, width), dtype=np.float32)
    high_reject = np.zeros((height, width), dtype=np.float32)
    stack = np.stack(frames, axis=0).astype(np.float32)
    for y in range(height):
        for x in range(width):
            tile_multiplier = 1.0
            for tile, extent in enumerate(tile_extents):
                x0, y0, x1, y1 = [int(value) for value in extent]
                if x0 <= x < x1 and y0 <= y < y1:
                    tile_multiplier = float(tile_multipliers[tile])
                    break
            effective_weights = weights.astype(np.float32).copy()
            effective_weights[target_mask.astype(bool)] *= np.float32(tile_multiplier)
            values = stack[:, y, x]
            valid = np.isfinite(values) & np.isfinite(effective_weights) & (effective_weights > 0.0)
            if not np.any(valid):
                continue
            valid_values = values[valid]
            mean = np.float32(np.mean(valid_values, dtype=np.float32))
            std = np.float32(np.sqrt(np.mean((valid_values - mean) ** 2, dtype=np.float32)))
            low_threshold = np.float32(mean - low_sigma * std)
            high_threshold = np.float32(mean + high_sigma * std)
            if winsorize:
                clipped = np.clip(valid_values, low_threshold, high_threshold).astype(np.float32)
                center = np.float32(np.mean(clipped, dtype=np.float32))
                scale = np.float32(np.sqrt(np.mean((clipped - center) ** 2, dtype=np.float32)))
                low_threshold = np.float32(center - low_sigma * scale)
                high_threshold = np.float32(center + high_sigma * scale)
            accepted_sum = np.float32(0.0)
            accepted_weight = np.float32(0.0)
            for value, weight in zip(values, effective_weights, strict=True):
                if not np.isfinite(value) or not np.isfinite(weight) or weight <= 0.0:
                    continue
                if value < low_threshold:
                    low_reject[y, x] += 1.0
                    continue
                if value > high_threshold:
                    high_reject[y, x] += 1.0
                    continue
                accepted_sum += np.float32(value * weight)
                accepted_weight += np.float32(weight)
                coverage[y, x] += 1.0
            weight_map[y, x] = accepted_weight
            if accepted_weight > 0.0:
                master[y, x] = np.float32(accepted_sum / accepted_weight)
    return master, weight_map, coverage, low_reject, high_reject


def test_resident_stack_tile_local_sigma_clip_matches_cpu_reference():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")

    yy, xx = np.indices((5, 6), dtype=np.float32)
    frames = [
        (10.0 + xx * 0.1).astype(np.float32),
        (12.0 + yy * 0.2).astype(np.float32),
        (50.0 + xx * 0.05).astype(np.float32),
    ]
    frames[2][0, 0] = 11.0
    frames[1][2, 3] = np.nan
    weights = np.array([1.0, 1.0, 0.5], dtype=np.float32)
    target_mask = np.array([0, 1, 0], dtype=np.uint8)
    tile_extents = np.array([[1, 1, 5, 4]], dtype=np.int32)
    tile_multipliers = np.array([2.0], dtype=np.float32)

    stack = module.ResidentCalibratedStack(len(frames), 5, 6)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    result = stack.integrate_tile_local_sigma_clip(
        target_mask,
        tile_extents,
        tile_multipliers,
        weights,
        low_sigma=3.0,
        high_sigma=1.0,
        winsorize=True,
    )
    master, weight_map, coverage, low_reject, high_reject, timing = result
    expected = _expected_tile_local_sigma(
        frames,
        weights,
        target_mask,
        tile_extents,
        tile_multipliers,
        low_sigma=3.0,
        high_sigma=1.0,
        winsorize=True,
    )

    assert timing["timing_model"] == "native_resident_tile_local_sigma_clip_one_sync"
    assert timing["rejection"] == "winsorized_sigma"
    assert timing["target_frame_count"] == 1
    assert timing["tile_count"] == 1
    assert timing["modifies_resident_stack"] is False
    for actual, expected_map in zip(
        (master, weight_map, coverage, low_reject, high_reject),
        expected,
        strict=True,
    ):
        assert np.allclose(actual, expected_map, rtol=2e-5, atol=2e-5)


def _matrix_translation(dx: float, dy: float) -> np.ndarray:
    return np.array(
        [[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def _expected_matrix_warped_mean(
    module: object,
    frames: list[np.ndarray],
    matrices: np.ndarray,
    weights: np.ndarray,
    interpolation: str,
    clamping_threshold: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    height, width = frames[0].shape
    sums = np.zeros((height, width), dtype=np.float32)
    weight_map = np.zeros((height, width), dtype=np.float32)
    coverage = np.zeros((height, width), dtype=np.float32)
    geometric = np.zeros((height, width), dtype=np.float32)
    for frame, matrix, weight in zip(frames, matrices, weights, strict=True):
        if weight <= 0.0 or not np.isfinite(weight):
            continue
        if interpolation == "lanczos3":
            warped, footprint = module.warp_matrix_lanczos3_f32(
                frame,
                matrix,
                np.nan,
                clamping_threshold,
            )
        else:
            warped, footprint = module.warp_matrix_bilinear_f32(frame, matrix, np.nan)
        finite = np.isfinite(warped)
        geometric += (footprint > 0.5).astype(np.float32)
        coverage += finite.astype(np.float32)
        sums[finite] += warped[finite] * weight
        weight_map[finite] += weight
    master = np.zeros((height, width), dtype=np.float32)
    valid = weight_map > 0.0
    master[valid] = sums[valid] / weight_map[valid]
    return master, weight_map, coverage, geometric


def test_resident_stack_fused_matrix_warped_mean_bilinear_matches_warp_then_integrate():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")

    yy, xx = np.indices((12, 14), dtype=np.float32)
    frames = [
        (10.0 + xx + yy * 0.25).astype(np.float32),
        (20.0 + xx * 0.5 + yy).astype(np.float32),
        (30.0 + xx * 0.1 - yy * 0.2).astype(np.float32),
    ]
    frames[1][3, 4] = np.nan
    matrices = np.stack(
        [
            _matrix_translation(0.0, 0.0),
            _matrix_translation(1.25, -0.5),
            _matrix_translation(-2.0, 1.0),
        ],
        axis=0,
    )
    weights = np.array([1.0, 0.5, 0.0], dtype=np.float32)

    stack = module.ResidentCalibratedStack(len(frames), 12, 14)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, geometric, timing = stack.integrate_matrix_warped_mean(
        matrices,
        weights,
        interpolation="bilinear",
    )
    expected_master, expected_weight, expected_coverage, expected_geometric = _expected_matrix_warped_mean(
        module,
        frames,
        matrices,
        weights,
        "bilinear",
    )
    unwarped_master, _ = stack.integrate_mean(weights)

    assert timing["timing_model"] == "native_fused_matrix_warp_weighted_mean_one_sync"
    assert timing["interpolation"] == "bilinear"
    assert timing["rejection"] == "none"
    assert timing["avoids_stack_scatter"] is True
    assert timing["modifies_resident_stack"] is False
    assert timing["frame_count"] == len(frames)
    assert timing["output_bytes"] == 12 * 14 * 4 * 4
    assert np.allclose(master, expected_master, rtol=2e-5, atol=2e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-6, atol=1e-6)
    assert np.allclose(coverage, expected_coverage, rtol=1e-6, atol=1e-6)
    assert np.allclose(geometric, expected_geometric, rtol=1e-6, atol=1e-6)
    assert not np.allclose(master, unwarped_master)


def test_resident_stack_fused_matrix_warped_mean_lanczos3_matches_warp_then_integrate():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")

    yy, xx = np.indices((20, 22), dtype=np.float32)
    frames = [
        (100.0 + np.sin(xx * 0.2) * 5.0 + yy * 0.3).astype(np.float32),
        (90.0 + np.cos(yy * 0.25) * 3.0 + xx * 0.2).astype(np.float32),
        (80.0 + xx * 0.4 - yy * 0.1).astype(np.float32),
    ]
    matrices = np.stack(
        [
            _matrix_translation(0.0, 0.0),
            _matrix_translation(0.4, -0.3),
            _matrix_translation(-0.75, 0.6),
        ],
        axis=0,
    )
    weights = np.array([1.0, 0.75, 0.25], dtype=np.float32)

    stack = module.ResidentCalibratedStack(len(frames), 20, 22)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, geometric, timing = stack.integrate_matrix_warped_mean(
        matrices,
        weights,
        interpolation="lanczos3",
        clamping_threshold=0.3,
    )
    expected_master, expected_weight, expected_coverage, expected_geometric = _expected_matrix_warped_mean(
        module,
        frames,
        matrices,
        weights,
        "lanczos3",
        clamping_threshold=0.3,
    )

    assert timing["interpolation"] == "lanczos3"
    assert timing["inverse_batch_bytes"] == len(frames) * 9 * 4
    assert timing["weights_bytes"] == len(frames) * 4
    assert np.allclose(master, expected_master, rtol=2e-5, atol=2e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-6, atol=1e-6)
    assert np.allclose(coverage, expected_coverage, rtol=1e-6, atol=1e-6)
    assert np.allclose(geometric, expected_geometric, rtol=1e-6, atol=1e-6)


def test_resident_stack_fused_and_batch_lanczos3_unclamped_skip_nan_footprint():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")

    yy, xx = np.indices((20, 22), dtype=np.float32)
    frames = [
        (100.0 + np.sin(xx * 0.2) * 5.0 + yy * 0.3).astype(np.float32),
        (90.0 + np.cos(yy * 0.25) * 3.0 + xx * 0.2).astype(np.float32),
        (80.0 + xx * 0.4 - yy * 0.1).astype(np.float32),
    ]
    frames[1][8:13, 9:14] = np.nan
    matrices = np.stack(
        [
            _matrix_translation(0.0, 0.0),
            _matrix_translation(0.4, -0.3),
            _matrix_translation(-0.75, 0.6),
        ],
        axis=0,
    )
    weights = np.array([1.0, 0.75, 0.25], dtype=np.float32)

    stack = module.ResidentCalibratedStack(len(frames), 20, 22)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, geometric, timing = stack.integrate_matrix_warped_mean(
        matrices,
        weights,
        interpolation="lanczos3",
        clamping_threshold=-1.0,
    )
    expected_master, expected_weight, expected_coverage, expected_geometric = _expected_matrix_warped_mean(
        module,
        frames,
        matrices,
        weights,
        "lanczos3",
        clamping_threshold=-1.0,
    )

    assert timing["interpolation"] == "lanczos3"
    assert timing["clamping_threshold"] == -1.0
    assert np.allclose(master, expected_master, rtol=2e-5, atol=2e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-6, atol=1e-6)
    assert np.allclose(coverage, expected_coverage, rtol=1e-6, atol=1e-6)
    assert np.allclose(geometric, expected_geometric, rtol=1e-6, atol=1e-6)

    batch_stack = module.ResidentCalibratedStack(len(frames), 20, 22)
    for index, frame in enumerate(frames):
        batch_stack.upload_calibrated_frame(index, frame)
    batch_timing = batch_stack.apply_matrix_lanczos3_frames(
        list(range(len(frames))),
        matrices,
        np.nan,
        -1.0,
        dispatch="chunked",
        max_chunk_capacity_frames=2,
        track_coverage=False,
    )
    batch_master, batch_weight = batch_stack.integrate_mean(weights)

    assert batch_timing["lanczos3_clamp_path"] == "unclamped_specialized"
    assert np.allclose(batch_master, expected_master, rtol=2e-5, atol=2e-5)
    assert np.allclose(batch_weight, expected_weight, rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError, match="requires track_coverage=False"):
        batch_stack.apply_matrix_lanczos3_frames(
            list(range(len(frames))),
            matrices,
            np.nan,
            -1.0,
            dispatch="pipelined",
            max_chunk_capacity_frames=2,
            track_coverage=True,
        )

    pipelined_stack = module.ResidentCalibratedStack(len(frames), 20, 22)
    for index, frame in enumerate(frames):
        pipelined_stack.upload_calibrated_frame(index, frame)
    pipelined_timing = pipelined_stack.apply_matrix_lanczos3_frames(
        list(range(len(frames))),
        matrices,
        np.nan,
        -1.0,
        dispatch="pipelined",
        max_chunk_capacity_frames=2,
        track_coverage=False,
    )
    pipelined_master, pipelined_weight = pipelined_stack.integrate_mean(weights)

    assert pipelined_timing["timing_model"] == "native_pipelined_batch_warp_serial_coverage"
    assert pipelined_timing["inverse_upload_mode"] == "pipelined_chunk_device_batch"
    assert pipelined_timing["coverage_reduce_serialized"] is False
    assert pipelined_timing["batch_lane_count"] >= 1
    assert np.allclose(pipelined_master, expected_master, rtol=2e-5, atol=2e-5)
    assert np.allclose(pipelined_weight, expected_weight, rtol=1e-6, atol=1e-6)


def test_resident_stack_pinned_async_calibration_matches_pageable_and_cpu():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")

    light = np.arange(20, dtype=np.float32).reshape(4, 5) + 1000.0
    bias = np.full((4, 5), 100, dtype=np.float32)
    dark = np.full((4, 5), 120, dtype=np.float32)
    flat = np.full((4, 5), 2, dtype=np.float32)
    policy = CalibrationPolicy(master_dark_includes_bias=True, dark_scaling_enabled=False)

    pageable = module.ResidentCalibratedStack(1, 4, 5)
    pageable.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    pageable_timing = pageable.calibrate_frame_timed(0, light, 60.0, 60.0, asdict(policy))
    pageable_master, _ = pageable.integrate_mean()

    pinned = module.ResidentCalibratedStack(1, 4, 5)
    pinned.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    pinned_timing = pinned.calibrate_frame_pinned_async_timed(0, light, 60.0, 60.0, asdict(policy))
    pinned_master, pinned_weight = pinned.integrate_mean()

    expected = calibrate_light(light, bias, dark, flat, 60.0, 60.0, policy)
    assert pageable_timing["h2d_mode"] == "pageable"
    assert pageable_timing["event_mode"] == "none"
    assert pinned_timing["h2d_mode"] == "pinned_async"
    assert pinned_timing["event_mode"] == "reused_stack_events"
    assert pinned_timing["host_pinned_bytes"] >= light.nbytes
    assert pinned_timing["h2d_s"] >= 0.0
    assert pinned_timing["calibrate_store_s"] >= 0.0
    assert np.allclose(pageable_master, expected, rtol=1e-5, atol=1e-5)
    assert np.allclose(pinned_master, expected, rtol=1e-5, atol=1e-5)
    assert np.allclose(pinned_master, pageable_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(pinned_weight, np.ones((4, 5), dtype=np.float32))


def test_resident_stack_host_async_calibration_accepts_pinned_host_array():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")

    pinned_light = module.host_pinned_empty_f32(4, 5)
    pinned_light[...] = np.arange(20, dtype=np.float32).reshape(4, 5) + 1000.0
    bias = np.full((4, 5), 100, dtype=np.float32)
    dark = np.full((4, 5), 120, dtype=np.float32)
    flat = np.full((4, 5), 2, dtype=np.float32)
    policy = CalibrationPolicy(master_dark_includes_bias=True, dark_scaling_enabled=False)

    stack = module.ResidentCalibratedStack(1, 4, 5)
    stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    timing = stack.calibrate_frame_host_async_timed(0, pinned_light, 60.0, 60.0, asdict(policy))
    master, weight = stack.integrate_mean()

    expected = calibrate_light(pinned_light, bias, dark, flat, 60.0, 60.0, policy)
    assert pinned_light.flags.c_contiguous
    assert timing["h2d_mode"] == "host_async"
    assert timing["event_mode"] == "reused_stack_events"
    assert timing["host_copy_s"] == 0.0
    assert timing["h2d_s"] >= 0.0
    assert timing["calibrate_store_s"] >= 0.0
    assert np.allclose(master, expected, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight, np.ones((4, 5), dtype=np.float32))


def test_resident_stack_host_async_batch_calibration_matches_cpu():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "calibrate_frames_host_async_timed"):
        raise AssertionError("ResidentCalibratedStack.calibrate_frames_host_async_timed is missing")

    light0 = module.host_pinned_empty_f32(4, 5)
    light1 = module.host_pinned_empty_f32(4, 5)
    light0[...] = np.arange(20, dtype=np.float32).reshape(4, 5) + 1000.0
    light1[...] = np.flipud(np.asarray(light0)) + 12.0
    bias = np.full((4, 5), 100, dtype=np.float32)
    dark = np.full((4, 5), 120, dtype=np.float32)
    flat = np.full((4, 5), 2, dtype=np.float32)
    policy = CalibrationPolicy(master_dark_includes_bias=True, dark_scaling_enabled=False)

    stack = module.ResidentCalibratedStack(2, 4, 5)
    stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    timing = stack.calibrate_frames_host_async_timed(
        [0, 1],
        [light0, light1],
        [60.0, 60.0],
        [60.0, 60.0],
        asdict(policy),
    )
    master, weight = stack.integrate_mean()

    expected0 = calibrate_light(light0, bias, dark, flat, 60.0, 60.0, policy)
    expected1 = calibrate_light(light1, bias, dark, flat, 60.0, 60.0, policy)
    expected = np.mean(np.stack([expected0, expected1], axis=0), axis=0)
    assert timing["h2d_mode"] == "host_async_batch"
    assert timing["event_mode"] == "reused_stack_events"
    assert timing["timing_model"] == "single_stream_sequential_h2d_kernel_one_sync"
    assert timing["frame_count"] == 2
    assert timing["stream_h2d_calibrate_store_s"] >= 0.0
    assert timing["sync_s"] >= 0.0
    assert timing["total_s"] >= timing["sync_s"]
    assert np.allclose(master, expected, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight, np.full((4, 5), 2.0, dtype=np.float32))


def test_resident_stack_host_async_multistream_batch_calibration_matches_cpu():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "calibrate_frames_host_async_multistream_timed"):
        raise AssertionError("ResidentCalibratedStack.calibrate_frames_host_async_multistream_timed is missing")

    lights = []
    for offset in (1000.0, 1010.0, 1020.0):
        light = module.host_pinned_empty_f32(4, 5)
        light[...] = np.arange(20, dtype=np.float32).reshape(4, 5) + offset
        lights.append(light)
    bias = np.full((4, 5), 100, dtype=np.float32)
    dark = np.full((4, 5), 120, dtype=np.float32)
    flat = np.full((4, 5), 2, dtype=np.float32)
    policy = CalibrationPolicy(master_dark_includes_bias=True, dark_scaling_enabled=False)

    stack = module.ResidentCalibratedStack(3, 4, 5)
    stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    timing = stack.calibrate_frames_host_async_multistream_timed(
        [0, 1, 2],
        lights,
        [60.0, 60.0, 60.0],
        [60.0, 60.0, 60.0],
        2,
        asdict(policy),
    )
    master, weight = stack.integrate_mean()

    expected_frames = [calibrate_light(light, bias, dark, flat, 60.0, 60.0, policy) for light in lights]
    expected = np.mean(np.stack(expected_frames, axis=0), axis=0)
    assert timing["h2d_mode"] == "host_async_multistream_batch"
    assert timing["event_mode"] == "reused_stack_lane_events"
    assert timing["timing_model"] == "multi_stream_lanes_one_sync"
    assert timing["requested_stream_count"] == 2
    assert timing["stream_count"] == 2
    assert timing["frame_count"] == 3
    assert timing["calibration_lane_buffer_bytes"] >= 2 * 4 * 5 * 4
    assert len(timing["lane_stream_elapsed_s"]) == 2
    assert timing["stream_h2d_calibrate_store_s"] >= 0.0
    assert timing["sync_s"] >= 0.0
    assert stack.calibration_lane_count >= 2
    assert stack.calibration_lane_buffer_bytes >= 2 * 4 * 5 * 4
    assert np.allclose(master, expected, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight, np.full((4, 5), 3.0, dtype=np.float32))


def test_resident_stack_h2d_release_batch_calibration_matches_cpu():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "calibrate_frames_host_async_multistream_h2d_release_timed"):
        raise AssertionError(
            "ResidentCalibratedStack.calibrate_frames_host_async_multistream_h2d_release_timed is missing"
        )
    if not hasattr(module.ResidentCalibratedStack, "finish_pending_calibration_timed"):
        raise AssertionError("ResidentCalibratedStack.finish_pending_calibration_timed is missing")

    lights = []
    for offset in (1000.0, 1010.0):
        light = module.host_pinned_empty_f32(4, 5)
        light[...] = np.arange(20, dtype=np.float32).reshape(4, 5) + offset
        lights.append(light)
    bias = np.full((4, 5), 100, dtype=np.float32)
    dark = np.full((4, 5), 120, dtype=np.float32)
    flat = np.full((4, 5), 2, dtype=np.float32)
    policy = CalibrationPolicy(master_dark_includes_bias=True, dark_scaling_enabled=False)

    stack = module.ResidentCalibratedStack(2, 4, 5)
    stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    release_timing = stack.calibrate_frames_host_async_multistream_h2d_release_timed(
        [0, 1],
        lights,
        [60.0, 60.0],
        [60.0, 60.0],
        2,
        asdict(policy),
    )
    assert release_timing["h2d_mode"] == "host_async_multistream_h2d_release_batch"
    assert release_timing["event_mode"] == "reused_stack_lane_h2d_events"
    assert release_timing["timing_model"] == "multi_stream_one_frame_per_lane_h2d_release_then_wait"
    assert release_timing["host_release_safe"] is True
    assert release_timing["pending"] is True
    assert release_timing["stream_count"] == 2
    assert release_timing["frame_count"] == 2
    assert release_timing["h2d_event_sync_s"] >= 0.0
    assert release_timing["h2d_event_elapsed_s"] >= 0.0

    finish_timing = stack.finish_pending_calibration_timed()
    master, weight = stack.integrate_mean()

    expected_frames = [calibrate_light(light, bias, dark, flat, 60.0, 60.0, policy) for light in lights]
    expected = np.mean(np.stack(expected_frames, axis=0), axis=0)
    assert finish_timing["pending"] is False
    assert finish_timing["event_mode"] == "reused_stack_lane_h2d_events"
    assert finish_timing["timing_model"] == "multi_stream_one_frame_per_lane_h2d_release_then_wait"
    assert finish_timing["wait_sync_s"] >= 0.0
    assert finish_timing["stream_h2d_calibrate_store_s"] >= 0.0
    assert finish_timing["h2d_release_s"] == release_timing["h2d_release_s"]
    assert np.allclose(master, expected, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight, np.full((4, 5), 2.0, dtype=np.float32))


def test_resident_stack_callback_release_queue_calibration_matches_cpu():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "calibrate_frames_host_async_multistream_callback_release_timed"):
        raise AssertionError(
            "ResidentCalibratedStack.calibrate_frames_host_async_multistream_callback_release_timed is missing"
        )

    lights = []
    for offset in (1000.0, 1010.0, 1020.0, 1030.0):
        light = module.host_pinned_empty_f32(4, 5)
        light[...] = np.arange(20, dtype=np.float32).reshape(4, 5) + offset
        lights.append(light)
    bias = np.full((4, 5), 100, dtype=np.float32)
    dark = np.full((4, 5), 120, dtype=np.float32)
    flat = np.full((4, 5), 2, dtype=np.float32)
    policy = CalibrationPolicy(master_dark_includes_bias=True, dark_scaling_enabled=False)
    released: list[list[int]] = []

    def release_callback(indices):
        released.append([int(index) for index in indices])

    stack = module.ResidentCalibratedStack(4, 4, 5)
    stack.set_calibration_masters(bias=bias, dark=dark, flat=flat)
    timing = stack.calibrate_frames_host_async_multistream_callback_release_timed(
        [0, 1, 2, 3],
        lights,
        [60.0, 60.0, 60.0, 60.0],
        [60.0, 60.0, 60.0, 60.0],
        2,
        2,
        release_callback,
        asdict(policy),
    )
    master, weight = stack.integrate_mean()

    expected_frames = [calibrate_light(light, bias, dark, flat, 60.0, 60.0, policy) for light in lights]
    expected = np.mean(np.stack(expected_frames, axis=0), axis=0)
    assert released == [[0, 1], [2, 3]]
    assert timing["h2d_mode"] == "host_async_multistream_callback_release_batch"
    assert timing["event_mode"] == "reused_stack_lane_h2d_callback_events"
    assert timing["timing_model"] == "multi_stream_callback_release_waves_one_final_sync"
    assert timing["requested_stream_count"] == 2
    assert timing["stream_count"] == 2
    assert timing["requested_wave_frames"] == 2
    assert timing["wave_frames"] == 2
    assert timing["wave_count"] == 2
    assert timing["frame_count"] == 4
    assert timing["callback_release_count"] == 4
    assert timing["host_release_safe"] is True
    assert timing["h2d_event_sync_s"] >= 0.0
    assert timing["h2d_event_elapsed_s"] >= 0.0
    assert timing["callback_s"] >= 0.0
    assert timing["stream_h2d_calibrate_store_s"] >= 0.0
    assert timing["sync_s"] >= 0.0
    assert len(timing["lane_stream_elapsed_s"]) == 2
    assert len(timing["wave_h2d_elapsed_s"]) == 2
    assert np.allclose(master, expected, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight, np.full((4, 5), 4.0, dtype=np.float32))


def test_resident_stack_weighted_mean_matches_cpu():
    module = cuda_module_or_skip()
    frames = [
        np.full((3, 3), 1, dtype=np.float32),
        np.full((3, 3), 3, dtype=np.float32),
        np.full((3, 3), 10, dtype=np.float32),
    ]
    weights = np.array([1, 2, 0.5], dtype=np.float32)

    stack = module.ResidentCalibratedStack(len(frames), 3, 3)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)
    master, weight_map = stack.integrate_mean(weights)

    expected = np.average(np.stack(frames, axis=0), axis=0, weights=weights).astype(np.float32)
    assert np.allclose(master, expected, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, np.full((3, 3), np.sum(weights), dtype=np.float32))


def test_resident_stack_global_stats_ignore_nonfinite_pixels():
    module = cuda_module_or_skip()
    frame = np.array([[1, 2, np.nan], [4, np.inf, 6]], dtype=np.float32)
    finite = frame[np.isfinite(frame)]

    stack = module.ResidentCalibratedStack(1, 2, 3)
    stack.upload_calibrated_frame(0, frame)
    stats = stack.frame_global_stats(0)

    assert stats["model"] == "resident_global_mean_std"
    assert stats["valid_pixels"] == int(finite.size)
    assert stats["nonfinite_pixels"] == 2
    assert np.isclose(stats["mean"], float(np.mean(finite)))
    assert np.isclose(stats["std"], float(np.std(finite)))


def test_resident_stack_sampled_robust_stats_matches_cpu_when_all_pixels_sampled():
    module = cuda_module_or_skip()
    frame = np.array(
        [
            [10.0, 11.0, 12.0, 13.0, 999.0],
            [9.0, 10.0, 11.0, 12.0, 13.0],
            [8.0, 9.0, np.nan, 11.0, 12.0],
            [-200.0, 8.0, 9.0, 10.0, np.inf],
        ],
        dtype=np.float32,
    )
    finite = frame[np.isfinite(frame)]
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - np.float32(median))))
    sigma = 1.4826 * mad if mad > 0 else float(np.std(finite))

    stack = module.ResidentCalibratedStack(1, frame.shape[0], frame.shape[1])
    stack.upload_calibrated_frame(0, frame)
    stats = stack.frame_sampled_robust_stats(0, 10_000, 2.0, 3.0)

    assert stats["native_method"] == "ResidentCalibratedStack.frame_sampled_robust_stats"
    assert stats["threshold_source"] == "cuda_resident_sampled_median_mad_scalar"
    assert stats["stats_domain"] == "resident_calibrated_frame"
    assert stats["robust_stats_execution"] == "cuda_even_sample_then_host_median_mad_scalar"
    assert stats["all_pixels_sampled"] is True
    assert stats["materializes_host_frame"] is False
    assert stats["sample_count"] == frame.size
    assert stats["finite_sample_count"] == int(finite.size)
    assert stats["nonfinite_sample_count"] == 2
    assert stats["sample_download_bytes"] == frame.size * 4
    assert np.isclose(stats["median"], median)
    assert np.isclose(stats["mad"], mad)
    assert np.isclose(stats["sigma"], sigma)
    assert np.isclose(stats["low_threshold"], float(np.float32(median - 3.0 * sigma)))
    assert np.isclose(stats["high_threshold"], float(np.float32(median + 2.0 * sigma)))


def test_resident_stack_histogram_robust_stats_approximates_cpu_thresholds():
    module = cuda_module_or_skip()
    frame = np.array(
        [
            [10.0, 11.0, 12.0, 13.0, 999.0],
            [9.0, 10.0, 11.0, 12.0, 13.0],
            [8.0, 9.0, np.nan, 11.0, 12.0],
            [-200.0, 8.0, 9.0, 10.0, np.inf],
        ],
        dtype=np.float32,
    )
    finite = frame[np.isfinite(frame)]
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - np.float32(median))))
    sigma = 1.4826 * mad

    stack = module.ResidentCalibratedStack(1, frame.shape[0], frame.shape[1])
    stack.upload_calibrated_frame(0, frame)
    stats = stack.frame_histogram_robust_stats(0, 4096, 2.0, 3.0)

    assert stats["native_method"] == "ResidentCalibratedStack.frame_histogram_robust_stats"
    assert stats["threshold_source"] == "cuda_resident_histogram_median_mad_scalar"
    assert stats["stats_domain"] == "resident_calibrated_frame"
    assert stats["robust_stats_execution"] == "cuda_histogram_quantile_then_host_bin_scan_scalar"
    assert stats["histogram_approximation"] is True
    assert stats["materializes_host_frame"] is False
    assert stats["bin_count"] == 4096
    assert stats["valid_pixels"] == int(finite.size)
    assert stats["nonfinite_pixels"] == 2
    assert stats["histogram_download_bytes"] == 4096 * 8 * 2
    assert stats["minmax_partial_download_bytes"] > 0
    assert stats["finite_min"] == pytest.approx(float(np.min(finite)))
    assert stats["finite_max"] == pytest.approx(float(np.max(finite)))
    value_tol = stats["value_bin_width"] * 1.5
    mad_tol = max(stats["absdev_bin_width"] * 1.5, value_tol)
    assert stats["median"] == pytest.approx(median, abs=value_tol)
    assert stats["mad"] == pytest.approx(mad, abs=mad_tol)
    assert stats["sigma"] == pytest.approx(sigma, abs=1.4826 * mad_tol)
    assert stats["low_threshold"] == pytest.approx(median - 3.0 * sigma, abs=4.0 * mad_tol)
    assert stats["high_threshold"] == pytest.approx(median + 2.0 * sigma, abs=4.0 * mad_tol)


def test_resident_stack_batch_histogram_robust_stats_reuses_work_buffers():
    module = cuda_module_or_skip()
    frames = np.array(
        [
            [
                [10.0, 11.0, 12.0, 13.0, 999.0],
                [9.0, 10.0, 11.0, 12.0, 13.0],
                [8.0, 9.0, np.nan, 11.0, 12.0],
                [-200.0, 8.0, 9.0, 10.0, np.inf],
            ],
            [
                [30.0, 31.0, 32.0, 33.0, 1200.0],
                [29.0, 30.0, 31.0, 32.0, 33.0],
                [28.0, 29.0, np.nan, 31.0, 32.0],
                [-100.0, 28.0, 29.0, 30.0, np.inf],
            ],
        ],
        dtype=np.float32,
    )

    stack = module.ResidentCalibratedStack(2, frames.shape[1], frames.shape[2])
    stack.upload_calibrated_frame(0, frames[0])
    stack.upload_calibrated_frame(1, frames[1])
    batch = stack.frames_histogram_robust_stats([0, 1], 4096, 2.0, 3.0)

    assert batch["native_method"] == "ResidentCalibratedStack.frames_histogram_robust_stats"
    assert batch["threshold_source"] == "cuda_resident_histogram_median_mad_scalar"
    assert batch["robust_stats_execution"] == (
        "cuda_histogram_quantile_batch_reused_buffers_then_host_bin_scan_scalar"
    )
    assert batch["materializes_host_frame"] is False
    assert batch["batch_reuses_device_work_buffers"] is True
    assert batch["frame_count"] == 2
    assert batch["bin_count"] == 4096
    assert batch["histogram_download_bytes"] == 2 * 4096 * 8 * 2
    assert batch["device_alloc_s"] >= 0.0
    assert len(batch["frames"]) == 2

    for index, stats in enumerate(batch["frames"]):
        finite = frames[index][np.isfinite(frames[index])]
        median = float(np.median(finite))
        mad = float(np.median(np.abs(finite - np.float32(median))))
        sigma = 1.4826 * mad
        assert stats["native_method"] == "ResidentCalibratedStack.frames_histogram_robust_stats"
        assert stats["per_frame_native_method"] == "ResidentCalibratedStack.frame_histogram_robust_stats"
        assert stats["frame_index"] == index
        assert stats["batch_reuses_device_work_buffers"] is True
        assert stats["device_alloc_s"] == 0.0
        assert stats["batch_device_alloc_s"] == pytest.approx(batch["device_alloc_s"])
        assert stats["histogram_download_bytes"] == 4096 * 8 * 2
        value_tol = stats["value_bin_width"] * 1.5
        mad_tol = max(stats["absdev_bin_width"] * 1.5, value_tol)
        assert stats["median"] == pytest.approx(median, abs=value_tol)
        assert stats["mad"] == pytest.approx(mad, abs=mad_tol)
        assert stats["sigma"] == pytest.approx(sigma, abs=1.4826 * mad_tol)


def test_resident_stack_global_normalization_matches_reference_stats():
    module = cuda_module_or_skip()
    reference = np.array([[10, 20], [30, 40]], dtype=np.float32)
    moving = reference * np.float32(2.0) + np.float32(5.0)

    stack = module.ResidentCalibratedStack(2, 2, 2)
    stack.upload_calibrated_frame(0, reference)
    stack.upload_calibrated_frame(1, moving)
    ref_stats = stack.frame_global_stats(0)
    mov_stats = stack.frame_global_stats(1)
    scale = ref_stats["std"] / mov_stats["std"]
    offset = ref_stats["mean"] - mov_stats["mean"] * scale
    profile = stack.apply_global_normalization_frame(1, scale, offset)
    normalized, weight_map = stack.integrate_mean(np.array([0.0, 1.0], dtype=np.float32))

    assert profile["mode"] == "in_place_device_update"
    assert profile["temporary_output_bytes"] == 0
    assert profile["device_to_device_copy_s"] == 0.0
    assert np.allclose(normalized, reference, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, np.ones_like(reference, dtype=np.float32))


def test_resident_stack_grid_normalization_matches_standalone_cuda():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "apply_grid_normalization_frame"):
        raise AssertionError("ResidentCalibratedStack.apply_grid_normalization_frame is missing from glass_cuda")

    frame = np.arange(35, dtype=np.float32).reshape(5, 7)
    scales = np.array([[1.0, 2.0], [0.5, 1.25]], dtype=np.float32)
    offsets = np.array([[0.0, -3.0], [4.0, 10.0]], dtype=np.float32)
    expected = module.local_norm_apply_grid_f32(frame, scales, offsets, 3, 4)

    stack = module.ResidentCalibratedStack(1, frame.shape[0], frame.shape[1])
    stack.upload_calibrated_frame(0, frame)
    profile = stack.apply_grid_normalization_frame(0, scales, offsets, 3, 4)
    normalized, weight_map = stack.integrate_mean()

    assert profile["mode"] == "in_place_device_update"
    assert profile["temporary_output_bytes"] == 0
    assert profile["coefficient_count"] == scales.size
    assert profile["device_to_device_copy_s"] == 0.0
    assert np.allclose(normalized, expected, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, np.ones_like(frame, dtype=np.float32))


def test_resident_stack_batch_grid_normalization_matches_per_frame_apply():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "apply_grid_normalization_frames"):
        raise AssertionError("ResidentCalibratedStack.apply_grid_normalization_frames is missing from glass_cuda")

    frame_a = np.arange(35, dtype=np.float32).reshape(5, 7)
    frame_b = frame_a + np.float32(100.0)
    scales_a = np.array([[1.0, 2.0], [0.5, 1.25]], dtype=np.float32)
    offsets_a = np.array([[0.0, -3.0], [4.0, 10.0]], dtype=np.float32)
    scales_b = np.array([[0.75, 1.5], [2.0, 0.25]], dtype=np.float32)
    offsets_b = np.array([[5.0, -8.0], [2.0, 1.0]], dtype=np.float32)
    expected_a = module.local_norm_apply_grid_f32(frame_a, scales_a, offsets_a, 3, 4)
    expected_b = module.local_norm_apply_grid_f32(frame_b, scales_b, offsets_b, 3, 4)

    stack = module.ResidentCalibratedStack(2, frame_a.shape[0], frame_a.shape[1])
    stack.upload_calibrated_frame(0, frame_a)
    stack.upload_calibrated_frame(1, frame_b)
    profile = stack.apply_grid_normalization_frames(
        np.array([0, 1], dtype=np.int32),
        np.stack([scales_a, scales_b]).astype(np.float32),
        np.stack([offsets_a, offsets_b]).astype(np.float32),
        3,
        4,
    )
    normalized, weight_map = stack.integrate_mean(np.array([1.0, 1.0], dtype=np.float32))

    assert profile["mode"] == "in_place_device_update_batch"
    assert profile["model"] == "resident_grid_mean_std_batch_apply"
    assert profile["frame_count"] == 2
    assert profile["temporary_output_bytes"] == 0
    assert profile["coefficient_count"] == scales_a.size * 2
    assert profile["coefficient_bytes"] == (scales_a.nbytes + offsets_a.nbytes) * 2
    assert profile["sync_s"] >= 0.0
    assert len(profile["frames"]) == 2
    assert [item["frame_index"] for item in profile["frames"]] == [0, 1]
    assert all(item["mode"] == "in_place_device_update_batch" for item in profile["frames"])
    expected_mean = (expected_a + expected_b) / np.float32(2.0)
    assert np.allclose(normalized, expected_mean, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, np.full_like(frame_a, 2.0, dtype=np.float32))


def test_resident_stack_grid_stats_can_drive_in_vram_normalization():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "frame_pair_grid_stats"):
        raise AssertionError("ResidentCalibratedStack.frame_pair_grid_stats is missing from glass_cuda")

    reference = np.arange(16, dtype=np.float32).reshape(4, 4) + np.float32(10.0)
    scales_true = np.array([[2.0, 0.5], [1.5, 3.0]], dtype=np.float32)
    offsets_true = np.array([[5.0, -2.0], [8.0, 1.0]], dtype=np.float32)
    moving = np.empty_like(reference)
    for row in range(2):
        for col in range(2):
            y0 = row * 2
            x0 = col * 2
            moving[y0 : y0 + 2, x0 : x0 + 2] = (
                reference[y0 : y0 + 2, x0 : x0 + 2] * scales_true[row, col] + offsets_true[row, col]
            )

    stack = module.ResidentCalibratedStack(2, 4, 4)
    stack.upload_calibrated_frame(0, reference)
    stack.upload_calibrated_frame(1, moving)
    stats = stack.frame_pair_grid_stats(0, 1, 2, 2)

    assert stats["model"] == "resident_grid_pair_mean_std"
    assert stats["grid_rows"] == 2
    assert stats["grid_cols"] == 2
    assert np.all(stats["valid_pixels"] == 4)

    normalization_scales = stats["reference_std"] / stats["source_std"]
    normalization_offsets = stats["reference_mean"] - stats["source_mean"] * normalization_scales
    profile = stack.apply_grid_normalization_frame(1, normalization_scales, normalization_offsets, 2, 2)
    normalized, weight_map = stack.integrate_mean(np.array([0.0, 1.0], dtype=np.float32))

    assert profile["mode"] == "in_place_device_update"
    assert profile["temporary_output_bytes"] == 0
    assert np.allclose(normalized, reference, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, np.ones_like(reference, dtype=np.float32))


def test_resident_stack_batch_grid_stats_matches_per_frame_stats():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "frame_pair_grid_stats_batch"):
        raise AssertionError("ResidentCalibratedStack.frame_pair_grid_stats_batch is missing from glass_cuda")

    reference = (np.arange(36, dtype=np.float32).reshape(6, 6) + np.float32(25.0)) / np.float32(3.0)
    moving_a = reference * np.float32(1.5) + np.float32(4.0)
    moving_b = reference * np.float32(0.75) - np.float32(2.0)
    moving_b[0, 0] = np.nan
    moving_b[5, 5] = np.nan

    stack = module.ResidentCalibratedStack(3, 6, 6)
    stack.upload_calibrated_frame(0, reference)
    stack.upload_calibrated_frame(1, moving_a)
    stack.upload_calibrated_frame(2, moving_b)

    batch = stack.frame_pair_grid_stats_batch(0, np.array([1, 2], dtype=np.int32), 3, 2)

    assert batch["model"] == "resident_grid_pair_mean_std_batch"
    assert batch["batch_model"] == "single_kernel_source_frame_tile_grid"
    assert batch["source_count"] == 2
    assert batch["grid_rows"] == 2
    assert batch["grid_cols"] == 3
    assert batch["grid_count"] == 6
    assert batch["download_bytes"] > 0
    assert batch["index_bytes"] == 8
    assert batch["frames"][0]["source_index"] == 1
    assert batch["frames"][1]["source_index"] == 2

    for frame_stats in batch["frames"]:
        single = stack.frame_pair_grid_stats(0, frame_stats["source_index"], 3, 2)
        assert np.allclose(frame_stats["source_mean"], single["source_mean"], rtol=0, atol=0)
        assert np.allclose(frame_stats["source_std"], single["source_std"], rtol=0, atol=0)
        assert np.allclose(frame_stats["reference_mean"], single["reference_mean"], rtol=0, atol=0)
        assert np.allclose(frame_stats["reference_std"], single["reference_std"], rtol=0, atol=0)
        assert np.array_equal(frame_stats["valid_pixels"], single["valid_pixels"])
        assert frame_stats["valid_pixel_total"] == single["valid_pixel_total"]


def test_resident_stack_translation_warp_uses_nan_coverage():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "apply_translation_frame"):
        raise AssertionError("ResidentCalibratedStack.apply_translation_frame is missing from glass_cuda")

    frame = np.arange(20, dtype=np.float32).reshape(4, 5)
    stack = module.ResidentCalibratedStack(1, 4, 5)
    stack.upload_calibrated_frame(0, frame)
    stack.apply_translation_frame(0, 1, -1, np.nan)
    master, weight_map = stack.integrate_mean()

    expected = warp_translation(frame, 1, -1, fill=np.nan)
    valid = np.isfinite(expected)
    assert np.allclose(master[valid], expected[valid], rtol=1e-5, atol=1e-5)
    assert np.all(master[~valid] == 0.0)
    assert np.allclose(weight_map, valid.astype(np.float32))


def test_resident_stack_accumulates_geometric_warp_coverage():
    module = cuda_module_or_skip()
    required = [
        "reset_warp_coverage",
        "accumulate_full_warp_coverage_frame",
        "warp_coverage_map",
        "apply_translation_frame",
    ]
    missing = [name for name in required if not hasattr(module.ResidentCalibratedStack, name)]
    if missing:
        raise AssertionError(f"ResidentCalibratedStack is missing {missing}")

    frame = np.arange(20, dtype=np.float32).reshape(4, 5)
    stack = module.ResidentCalibratedStack(2, 4, 5)
    stack.upload_calibrated_frame(0, frame)
    stack.upload_calibrated_frame(1, frame)

    stack.reset_warp_coverage()
    stack.accumulate_full_warp_coverage_frame()
    stack.apply_translation_frame(1, 1, 0, np.nan)
    coverage = stack.warp_coverage_map()

    expected = np.full_like(frame, 2.0, dtype=np.float32)
    expected[:, 0] = 1.0
    assert stack.warp_coverage_frame_count == 2
    assert np.allclose(coverage, expected)


def test_resident_stack_reuses_warp_scratch_buffers():
    module = cuda_module_or_skip()
    required = [
        "apply_translation_frame",
        "apply_matrix_bilinear_frame",
        "warp_scratch_bytes",
        "warp_copy_mode",
    ]
    missing = [name for name in required if not hasattr(module.ResidentCalibratedStack, name)]
    if missing:
        raise AssertionError(f"ResidentCalibratedStack is missing {missing}")

    frame = np.arange(30, dtype=np.float32).reshape(5, 6)
    stack = module.ResidentCalibratedStack(2, 5, 6)
    stack.upload_calibrated_frame(0, frame)
    stack.upload_calibrated_frame(1, frame)

    assert stack.warp_copy_mode == "default_stream_async_device_to_device"
    assert stack.warp_scratch_bytes == 0
    before = stack.bytes_allocated
    stack.apply_translation_frame(0, 1, 0, np.nan)
    translation_scratch = stack.warp_scratch_bytes
    after_translation = stack.bytes_allocated

    assert translation_scratch == 2 * frame.nbytes
    assert after_translation == before + translation_scratch + frame.nbytes
    stack.apply_translation_frame(1, -1, 0, np.nan)
    assert stack.warp_scratch_bytes == translation_scratch
    assert stack.bytes_allocated == after_translation

    matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]
    stack.apply_matrix_bilinear_frame(1, matrix, np.nan)
    matrix_scratch = stack.warp_scratch_bytes

    assert matrix_scratch == translation_scratch + 9 * np.dtype(np.float32).itemsize
    assert stack.bytes_allocated == after_translation + 9 * np.dtype(np.float32).itemsize
    stack.apply_matrix_bilinear_frame(0, matrix, np.nan)
    assert stack.warp_scratch_bytes == matrix_scratch
    assert stack.bytes_allocated == after_translation + 9 * np.dtype(np.float32).itemsize


def test_resident_stack_grid_star_catalog_batch_reports_native_timing():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "star_grid_top_nms_candidates_batch"):
        raise AssertionError("ResidentCalibratedStack.star_grid_top_nms_candidates_batch is missing")

    reference = _resident_star_field()
    frames = [
        reference,
        _shift_image(reference, 4, -3),
        _shift_image(reference, -2, 5),
    ]
    stack = module.ResidentCalibratedStack(len(frames), reference.shape[0], reference.shape[1])
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    batch = stack.star_grid_top_nms_candidates_batch([0, 1, 2], 30.0, 4, 4, 2, 8, 4.0)
    repeat_batch = stack.star_grid_top_nms_candidates_batch([0, 1, 2], 30.0, 4, 4, 2, 8, 4.0)
    singles = [
        stack.star_grid_top_nms_candidates(index, 30.0, 4, 4, 2, 8, 4.0)
        for index in [0, 1, 2]
    ]

    assert [item["frame_index"] for item in batch] == [0, 1, 2]
    for batch_item, repeat_item, single_item in zip(batch, repeat_batch, singles, strict=True):
        assert batch_item["catalog_timing_model"] == "batch_multistream_bulk_download"
        assert batch_item["catalog_batch_size"] == 3
        assert batch_item["catalog_stream_limit"] == 8
        assert batch_item["catalog_stream_count"] == 3
        assert batch_item["catalog_batch_sync_count"] == 3
        assert batch_item["catalog_sync_phase_count"] == 1
        assert batch_item["catalog_download_mode"] == "bulk_full_capacity"
        assert batch_item["catalog_workspace_layout"] == "contiguous_soa"
        assert batch_item["catalog_grid_workspace_allocation_count"] == 1
        assert batch_item["catalog_output_workspace_allocation_count"] == 1
        assert batch_item["catalog_output_download_copy_count"] == 1
        assert batch_item["catalog_centroid_before_download_copy_count"] == 0
        assert batch_item["catalog_output_download_bytes"] == 3 * 3 * 8 * 4
        assert batch_item["catalog_centroid_mean_sync_mode"] == "off"
        assert batch_item["catalog_centroid_mean_blocks"] == 0
        assert batch_item["catalog_sort_mode"] == "shared_bitonic_power2"
        assert batch_item["catalog_topk_mode"] == "strict_flux_precheck_per_cell_lock"
        assert batch_item["catalog_native_s"] >= 0.0
        assert batch_item["catalog_sync_s"] >= 0.0
        assert batch_item["catalog_output_download_s"] >= 0.0
        assert batch_item["count"] == repeat_item["count"]
        assert batch_item["stored_count"] == repeat_item["stored_count"]
        assert np.array_equal(batch_item["x"], repeat_item["x"])
        assert np.array_equal(batch_item["y"], repeat_item["y"])
        assert np.array_equal(batch_item["flux"], repeat_item["flux"])
        assert batch_item["count"] == single_item["count"]
        assert batch_item["stored_count"] == single_item["stored_count"]
        assert batch_item["catalog_sort_mode"] == single_item["catalog_sort_mode"]
        assert batch_item["catalog_topk_mode"] == single_item["catalog_topk_mode"]
        assert np.allclose(batch_item["x"], single_item["x"])
        assert np.allclose(batch_item["y"], single_item["y"])
        assert np.allclose(batch_item["flux"], single_item["flux"])

    deterministic_batch = stack.star_grid_top_nms_candidates_batch(
        [0, 1, 2],
        30.0,
        4,
        4,
        2,
        8,
        4.0,
        deterministic=True,
    )
    deterministic_repeat = stack.star_grid_top_nms_candidates_batch(
        [0, 1, 2],
        30.0,
        4,
        4,
        2,
        8,
        4.0,
        deterministic=True,
    )
    deterministic_singles = [
        stack.star_grid_top_nms_candidates(index, 30.0, 4, 4, 2, 8, 4.0, deterministic=True)
        for index in [0, 1, 2]
    ]
    for batch_item, repeat_item, single_item in zip(
        deterministic_batch,
        deterministic_repeat,
        deterministic_singles,
        strict=True,
    ):
        assert batch_item["catalog_timing_model"] == "batch_multistream_bulk_download"
        assert batch_item["catalog_batch_size"] == 3
        assert batch_item["catalog_stream_limit"] == 8
        assert batch_item["catalog_stream_count"] == 3
        assert batch_item["catalog_batch_sync_count"] == 3
        assert batch_item["catalog_sync_phase_count"] == 1
        assert batch_item["catalog_download_mode"] == "bulk_full_capacity"
        assert batch_item["catalog_workspace_layout"] == "contiguous_soa"
        assert batch_item["catalog_grid_workspace_allocation_count"] == 1
        assert batch_item["catalog_output_workspace_allocation_count"] == 1
        assert batch_item["catalog_output_download_copy_count"] == 1
        assert batch_item["catalog_centroid_before_download_copy_count"] == 0
        assert batch_item["catalog_output_download_bytes"] == 3 * 3 * 8 * 4
        assert batch_item["catalog_centroid_mean_sync_mode"] == "off"
        assert batch_item["catalog_centroid_mean_blocks"] == 0
        assert batch_item["catalog_topk_mode"] == "deterministic_parallel_per_cell"
        assert batch_item["count"] == repeat_item["count"]
        assert batch_item["stored_count"] == repeat_item["stored_count"]
        assert np.array_equal(batch_item["x"], repeat_item["x"])
        assert np.array_equal(batch_item["y"], repeat_item["y"])
        assert np.array_equal(batch_item["flux"], repeat_item["flux"])
        assert batch_item["count"] == single_item["count"]
        assert batch_item["stored_count"] == single_item["stored_count"]
        assert np.array_equal(batch_item["x"], single_item["x"])
        assert np.array_equal(batch_item["y"], single_item["y"])
        assert np.array_equal(batch_item["flux"], single_item["flux"])


def test_resident_stack_estimates_and_warps_subpixel_translation_on_device():
    module = cuda_module_or_skip()
    required = [
        "estimate_translation_to_reference",
        "estimate_translation_subpixel_to_reference",
        "apply_translation_bilinear_frame",
    ]
    missing = [name for name in required if not hasattr(module.ResidentCalibratedStack, name)]
    if missing:
        raise AssertionError(f"ResidentCalibratedStack is missing {missing}")

    image = np.zeros((64, 64), dtype=np.float32)
    yy, xx = np.indices(image.shape, dtype=np.float32)
    for x, y, flux in [
        (12.25, 14.50, 150.0),
        (24.00, 20.75, 230.0),
        (41.50, 18.25, 180.0),
        (16.75, 42.00, 130.0),
        (49.25, 45.50, 210.0),
        (35.50, 33.25, 170.0),
    ]:
        image += flux * np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * 1.2**2)))
    reference = (image + 10.0 + 0.01 * xx + 0.02 * yy).astype(np.float32)
    true_delta = np.array([2.25, -1.5], dtype=np.float32)
    moving, _coverage = module.warp_translation_bilinear_f32(
        reference,
        -float(true_delta[0]),
        -float(true_delta[1]),
        0.0,
    )

    stack = module.ResidentCalibratedStack(2, reference.shape[0], reference.shape[1])
    stack.upload_calibrated_frame(0, reference)
    stack.upload_calibrated_frame(1, moving)

    coarse = stack.estimate_translation_to_reference(0, 1, 4, 4)
    refined = stack.estimate_translation_subpixel_to_reference(
        0,
        1,
        float(coarse["dx"]),
        float(coarse["dy"]),
        3,
        0.25,
    )
    stack.apply_translation_bilinear_frame(1, refined["dx"], refined["dy"], np.nan)
    aligned, weight_map = stack.integrate_mean(np.array([0.0, 1.0], dtype=np.float32))

    valid = weight_map > 0.0
    valid &= (xx >= 8) & (xx < reference.shape[1] - 8) & (yy >= 8) & (yy < reference.shape[0] - 8)
    rms = float(np.sqrt(np.mean((aligned[valid] - reference[valid]) ** 2)))

    assert coarse["model"] == "resident_translation_integer_ncc"
    assert refined["model"] == "resident_translation_subpixel_ncc"
    assert abs(refined["dx"] - float(true_delta[0])) <= 0.25
    assert abs(refined["dy"] - float(true_delta[1])) <= 0.25
    assert refined["candidate_count"] == 49
    assert refined["score"] > 0.98
    assert rms < 4.0


def test_resident_stack_matrix_alignment_metrics_match_standalone_cuda():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "matrix_alignment_metrics_to_reference"):
        raise AssertionError("ResidentCalibratedStack.matrix_alignment_metrics_to_reference is missing")

    reference = _resident_star_field()
    matrix = np.asarray([[1.0, 0.0, 2.25], [0.0, 1.0, -1.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    moving, _ = module.warp_matrix_bilinear_f32(reference, np.linalg.inv(matrix).astype(np.float32), 0.0)
    stack = module.ResidentCalibratedStack(2, reference.shape[0], reference.shape[1])
    stack.upload_calibrated_frame(0, reference)
    stack.upload_calibrated_frame(1, moving)

    resident = stack.matrix_alignment_metrics_to_reference(0, 1, matrix, sample_stride=2)
    standalone = module.matrix_alignment_metrics_f32(reference, moving, matrix, sample_stride=2)
    bad = stack.matrix_alignment_metrics_to_reference(
        0,
        1,
        np.asarray([[1.0, 0.0, -1.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        sample_stride=2,
    )

    assert resident["model"] == "resident_matrix_alignment_metrics_cuda"
    assert resident["reference_index"] == 0
    assert resident["moving_index"] == 1
    assert resident["valid_pixels"] == standalone["valid_pixels"]
    assert resident["sampled_pixels"] == standalone["sampled_pixels"]
    assert resident["sample_stride"] == 2
    assert abs(resident["rms"] - standalone["rms"]) < 1.0e-5
    assert abs(resident["mean_abs_diff"] - standalone["mean_abs_diff"]) < 1.0e-5
    assert abs(resident["ncc"] - standalone["ncc"]) < 1.0e-6
    assert resident["rms"] < bad["rms"] * 0.5
    assert resident["ncc"] > bad["ncc"]


def test_resident_stack_batches_matrix_translation_refine():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "refine_matrix_translation_candidates_batch_to_reference"):
        raise AssertionError(
            "ResidentCalibratedStack.refine_matrix_translation_candidates_batch_to_reference is missing"
        )

    reference = _resident_star_field()
    matrices = np.asarray(
        [
            [[1.0, 0.0, 2.25], [0.0, 1.0, -1.5], [0.0, 0.0, 1.0]],
            [[1.0, 0.0, -1.75], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]],
        ],
        dtype=np.float32,
    )
    moving_frames = [
        module.warp_matrix_bilinear_f32(reference, np.linalg.inv(matrix).astype(np.float32), 0.0)[0]
        for matrix in matrices
    ]
    stack = module.ResidentCalibratedStack(3, reference.shape[0], reference.shape[1])
    stack.upload_calibrated_frame(0, reference)
    for offset, frame in enumerate(moving_frames, start=1):
        stack.upload_calibrated_frame(offset, frame)

    batch = stack.refine_matrix_translation_candidates_batch_to_reference(
        0,
        [1, 2],
        matrices,
        search_radius_px=0.5,
        coarse_step_px=0.25,
        fine_radius_px=0.25,
        fine_step_px=0.125,
        coarse_sample_stride=2,
        final_sample_stride=2,
    )
    singles = [
        stack.refine_matrix_translation_candidates_to_reference(
            0,
            index,
            np.asarray([matrix], dtype=np.float32),
            search_radius_px=0.5,
            coarse_step_px=0.25,
            fine_radius_px=0.25,
            fine_step_px=0.125,
            coarse_sample_stride=2,
            final_sample_stride=2,
        )
        for index, matrix in zip([1, 2], matrices, strict=True)
    ]

    assert [item["moving_index"] for item in batch] == [1, 2]
    assert batch[0]["batch_model"] == "resident_cuda_matrix_metric_translation_batch_refine_grid"
    assert batch[0]["batch_count"] == 2
    assert batch[0]["batch_metric_mode"] == "flattened_frame_candidate_grid"
    assert batch[0]["batch_metric_kernel_launches"] == 2
    assert batch[0]["metric_workload_model"] == "candidate_count_x_sampled_pixels"
    assert batch[0]["coarse_total_candidates"] == batch[0]["batch_count"] * batch[0]["coarse_candidates_per_seed"]
    assert batch[0]["fine_total_candidates"] > 0
    assert batch[0]["coarse_sampled_pixels_per_candidate"] > 0
    assert batch[0]["fine_sampled_pixels_per_candidate"] > 0
    assert batch[0]["coarse_metric_sample_evaluations"] == (
        batch[0]["coarse_total_candidates"] * batch[0]["coarse_sampled_pixels_per_candidate"]
    )
    assert batch[0]["fine_metric_sample_evaluations"] == (
        batch[0]["fine_total_candidates"] * batch[0]["fine_sampled_pixels_per_candidate"]
    )
    assert batch[0]["coarse_metric_megasamples_per_s"] >= 0.0
    assert batch[0]["fine_metric_megasamples_per_s"] >= 0.0
    assert batch[0]["workspace_mode"] == "shared_flattened_candidate_metric_buffers"
    assert batch[0]["workspace_candidate_capacity"] >= batch[0]["coarse_candidates_per_seed"]
    assert batch[0]["workspace_bytes"] > 0
    for batch_result, single_result in zip(batch, singles, strict=True):
        assert batch_result["model"] == single_result["model"]
        assert batch_result["batch_metric_mode"] == "flattened_frame_candidate_grid"
        assert batch_result["batch_metric_kernel_launches"] == 2
        assert batch_result["metric_workload_model"] == "candidate_count_x_sampled_pixels"
        assert batch_result["workspace_mode"] == "shared_flattened_candidate_metric_buffers"
        assert batch_result["workspace_candidate_capacity"] >= batch_result["coarse_candidates_per_seed"]
        assert batch_result["workspace_bytes"] == batch[0]["workspace_bytes"]
        assert batch_result["coarse_metric_s"] >= 0.0
        assert batch_result["fine_metric_s"] >= 0.0
        assert batch_result["native_coarse_total_s"] >= batch_result["coarse_metric_s"]
        assert batch_result["native_fine_total_s"] >= batch_result["fine_metric_s"]
        assert np.allclose(batch_result["matrix"], single_result["matrix"], rtol=1e-6, atol=1e-6)
        assert abs(batch_result["metrics"]["ncc"] - single_result["metrics"]["ncc"]) < 1.0e-6
        assert abs(batch_result["metrics"]["rms"] - single_result["metrics"]["rms"]) < 1.0e-5


def test_resident_stack_star_catalog_registration_stays_on_device():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "estimate_translation_from_stars_to_reference"):
        raise AssertionError("ResidentCalibratedStack.estimate_translation_from_stars_to_reference is missing")

    reference = _resident_star_field()
    moving = _shift_image(reference, 4, -3)
    stack = module.ResidentCalibratedStack(2, reference.shape[0], reference.shape[1])
    stack.upload_calibrated_frame(0, reference)
    stack.upload_calibrated_frame(1, moving)

    result = stack.estimate_translation_from_stars_to_reference(0, 1, 30.0, 16, 0.25, 8.0, 8.0)
    stack.apply_translation_bilinear_frame(1, result["refined_dx"], result["refined_dy"], np.nan)
    aligned, weight_map = stack.integrate_mean(np.array([0.0, 1.0], dtype=np.float32))

    valid = weight_map > 0.0
    rms = float(np.sqrt(np.mean((aligned[valid] - reference[valid]) ** 2)))

    assert result["model"] == "resident_star_catalog_pair_offset_translation"
    assert result["dx"] == -4.0
    assert result["dy"] == 3.0
    assert abs(result["refined_dx"] + 4.0) < 1.0e-5
    assert abs(result["refined_dy"] - 3.0) < 1.0e-5
    assert result["mutual_inliers"] >= 6
    assert result["rms_px"] == 0.0
    assert rms < 1.0e-4


def test_resident_stack_star_catalog_registration_can_use_grid_candidates():
    module = cuda_module_or_skip()
    reference = _resident_star_field()
    moving = _shift_image(reference, 4, -3)
    stack = module.ResidentCalibratedStack(2, reference.shape[0], reference.shape[1])
    stack.upload_calibrated_frame(0, reference)
    stack.upload_calibrated_frame(1, moving)

    result = stack.estimate_translation_from_stars_to_reference(
        0,
        1,
        30.0,
        16,
        0.25,
        8.0,
        8.0,
        grid_cols=4,
        grid_rows=4,
    )

    assert result["candidate_selection"] == "grid_brightest_per_cell"
    assert result["catalog_capacity"] == 16
    assert result["grid_cols"] == 4
    assert result["grid_rows"] == 4
    assert abs(result["refined_dx"] + 4.0) < 1.0e-5
    assert abs(result["refined_dy"] - 3.0) < 1.0e-5
    assert result["mutual_inliers"] >= 6


def test_resident_stack_weighted_mean_skips_zero_weight_and_nan_frames():
    module = cuda_module_or_skip()
    frames = [
        np.full((2, 2), 1, dtype=np.float32),
        np.full((2, 2), 100, dtype=np.float32),
        np.array([[3, np.nan], [3, 3]], dtype=np.float32),
    ]
    weights = np.array([1, 0, 1], dtype=np.float32)

    stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)
    master, weight_map = stack.integrate_mean(weights)

    assert np.allclose(master, np.array([[2, 1], [2, 2]], dtype=np.float32))
    assert np.allclose(weight_map, np.array([[2, 1], [2, 2]], dtype=np.float32))


def test_resident_stack_apply_invalid_mask_frame_excludes_finite_source_dq_samples():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "apply_invalid_mask_frame"):
        raise AssertionError("ResidentCalibratedStack.apply_invalid_mask_frame is missing")

    frames = [
        np.array([[1, 1], [1, 1]], dtype=np.float32),
        np.array([[100, 100], [100, 100]], dtype=np.float32),
        np.array([[3, 3], [3, 3]], dtype=np.float32),
    ]
    invalid_mask = np.array([[0, 1], [0, 0]], dtype=np.uint8)

    stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)
    result = stack.apply_invalid_mask_frame(1, invalid_mask)
    master, weight_map = stack.integrate_mean()

    assert result["native_method"] == "ResidentCalibratedStack.apply_invalid_mask_frame"
    assert result["invalid_samples"] == 1
    assert result["applied"] is True
    assert np.allclose(master, np.array([[104 / 3, 2], [104 / 3, 104 / 3]], dtype=np.float32))
    assert np.allclose(weight_map, np.array([[3, 2], [3, 3]], dtype=np.float32))


def test_resident_stack_apply_cosmetic_threshold_mask_frame_excludes_hot_cold_nonfinite_samples():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "apply_cosmetic_threshold_mask_frame"):
        raise AssertionError("ResidentCalibratedStack.apply_cosmetic_threshold_mask_frame is missing")

    frames = [
        np.full((2, 3), 10.0, dtype=np.float32),
        np.array([[20.0, 999.0, -999.0], [np.nan, 20.0, 20.0]], dtype=np.float32),
        np.full((2, 3), 30.0, dtype=np.float32),
    ]
    stack = module.ResidentCalibratedStack(len(frames), 2, 3)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    result = stack.apply_cosmetic_threshold_mask_frame(1, 0.0, 100.0)
    master, weight_map = stack.integrate_mean()

    assert result["native_method"] == "ResidentCalibratedStack.apply_cosmetic_threshold_mask_frame"
    assert result["hot_samples"] == 1
    assert result["cold_samples"] == 1
    assert result["nonfinite_samples"] == 1
    assert result["cosmetic_corrected_samples"] == 2
    assert result["invalid_samples"] == 3
    assert result["applied"] is True
    assert result["mask_upload_s"] == 0.0
    assert result["detector_execution"] == "cuda_threshold_apply"
    assert np.allclose(master, np.full((2, 3), 20.0, dtype=np.float32), rtol=1e-6, atol=1e-6)
    assert np.allclose(
        weight_map,
        np.array([[3.0, 2.0, 2.0], [2.0, 3.0, 3.0]], dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_resident_stack_count_cosmetic_threshold_mask_frame_does_not_modify_pixels():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "count_cosmetic_threshold_mask_frame"):
        raise AssertionError("ResidentCalibratedStack.count_cosmetic_threshold_mask_frame is missing")

    frames = [
        np.full((2, 3), 10.0, dtype=np.float32),
        np.array([[20.0, 999.0, -999.0], [np.nan, 20.0, 20.0]], dtype=np.float32),
        np.full((2, 3), 30.0, dtype=np.float32),
    ]
    stack = module.ResidentCalibratedStack(len(frames), 2, 3)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    result = stack.count_cosmetic_threshold_mask_frame(1, 0.0, 100.0)
    master, weight_map = stack.integrate_mean()

    assert result["native_method"] == "ResidentCalibratedStack.count_cosmetic_threshold_mask_frame"
    assert result["hot_samples"] == 1
    assert result["cold_samples"] == 1
    assert result["nonfinite_samples"] == 1
    assert result["cosmetic_corrected_samples"] == 2
    assert result["invalid_samples"] == 3
    assert result["applied"] is False
    assert result["detector_execution"] == "cuda_threshold_count"
    assert np.isfinite(master[0, 1])
    assert np.allclose(
        master,
        np.array(
            [
                [20.0, (10.0 + 999.0 + 30.0) / 3.0, (10.0 - 999.0 + 30.0) / 3.0],
                [20.0, 20.0, 20.0],
            ],
            dtype=np.float32,
        ),
        rtol=1e-6,
        atol=1e-6,
    )
    assert np.allclose(
        weight_map,
        np.array([[3.0, 3.0, 3.0], [2.0, 3.0, 3.0]], dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_resident_stack_apply_cosmetic_threshold_mask_frames_batches_counts_and_sync():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "apply_cosmetic_threshold_mask_frames"):
        raise AssertionError("ResidentCalibratedStack.apply_cosmetic_threshold_mask_frames is missing")

    frames = [
        np.full((2, 3), 10.0, dtype=np.float32),
        np.array([[20.0, 999.0, -999.0], [np.nan, 20.0, 20.0]], dtype=np.float32),
        np.array([[30.0, 30.0, 777.0], [30.0, -5.0, 30.0]], dtype=np.float32),
    ]
    stack = module.ResidentCalibratedStack(len(frames), 2, 3)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    result = stack.apply_cosmetic_threshold_mask_frames([1, 2], [0.0, 0.0], [100.0, 100.0])
    master, weight_map = stack.integrate_mean()

    assert result["native_method"] == "ResidentCalibratedStack.apply_cosmetic_threshold_mask_frames"
    assert result["frame_count"] == 2
    assert result["hot_samples"] == 2
    assert result["cold_samples"] == 2
    assert result["nonfinite_samples"] == 1
    assert result["cosmetic_corrected_samples"] == 4
    assert result["invalid_samples"] == 5
    assert result["applied"] is True
    assert result["mask_upload_s"] == 0.0
    assert result["batch_single_kernel_launch"] is True
    assert result["batch_single_sync"] is True
    assert result["detector_execution"] == "cuda_threshold_apply_batch"
    assert len(result["frames"]) == 2
    assert result["frames"][0]["native_method"] == "ResidentCalibratedStack.apply_cosmetic_threshold_mask_frames"
    assert result["frames"][0]["per_frame_native_method"] == (
        "ResidentCalibratedStack.apply_cosmetic_threshold_mask_frame"
    )
    assert result["frames"][0]["frame_index"] == 1
    assert result["frames"][0]["hot_samples"] == 1
    assert result["frames"][0]["cold_samples"] == 1
    assert result["frames"][0]["nonfinite_samples"] == 1
    assert result["frames"][1]["frame_index"] == 2
    assert result["frames"][1]["hot_samples"] == 1
    assert result["frames"][1]["cold_samples"] == 1
    assert result["frames"][1]["nonfinite_samples"] == 0
    assert np.allclose(
        master,
        np.array([[20.0, 20.0, 10.0], [20.0, 15.0, 20.0]], dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )
    assert np.allclose(
        weight_map,
        np.array([[3.0, 2.0, 1.0], [2.0, 2.0, 3.0]], dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_resident_stack_count_cosmetic_threshold_mask_frames_batches_without_modifying_pixels():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "count_cosmetic_threshold_mask_frames"):
        raise AssertionError("ResidentCalibratedStack.count_cosmetic_threshold_mask_frames is missing")

    frames = [
        np.full((2, 3), 10.0, dtype=np.float32),
        np.array([[20.0, 999.0, -999.0], [np.nan, 20.0, 20.0]], dtype=np.float32),
        np.array([[30.0, 30.0, 777.0], [30.0, -5.0, 30.0]], dtype=np.float32),
    ]
    stack = module.ResidentCalibratedStack(len(frames), 2, 3)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    result = stack.count_cosmetic_threshold_mask_frames([1, 2], [0.0, 0.0], [100.0, 100.0])
    master, weight_map = stack.integrate_mean()

    assert result["native_method"] == "ResidentCalibratedStack.count_cosmetic_threshold_mask_frames"
    assert result["frame_count"] == 2
    assert result["hot_samples"] == 2
    assert result["cold_samples"] == 2
    assert result["nonfinite_samples"] == 1
    assert result["cosmetic_corrected_samples"] == 4
    assert result["invalid_samples"] == 5
    assert result["applied"] is False
    assert result["detector_execution"] == "cuda_threshold_count_batch"
    assert result["frames"][0]["frame_index"] == 1
    assert result["frames"][1]["frame_index"] == 2
    assert np.allclose(
        master,
        np.array(
            [
                [20.0, (10.0 + 999.0 + 30.0) / 3.0, (-212.0) / 3.0],
                [20.0, 25.0 / 3.0, 20.0],
            ],
            dtype=np.float32,
        ),
        rtol=1e-6,
        atol=1e-6,
    )
    assert np.allclose(
        weight_map,
        np.array([[3.0, 3.0, 3.0], [2.0, 3.0, 3.0]], dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def _isolated_cosmetic_fixture() -> np.ndarray:
    data = np.full((9, 9), 100.0, dtype=np.float32)
    data[1, 1] = 1000.0
    data[7, 7] = -1000.0
    data[4, 4] = 1000.0
    for y in range(3, 6):
        for x in range(3, 6):
            if (y, x) != (4, 4):
                data[y, x] = 650.0
    data[0, 8] = np.nan
    return data


def _star_protected_cosmetic_fixture() -> np.ndarray:
    data = np.full((15, 15), 100.0, dtype=np.float32)
    data[2, 2] = 900.0
    data[7, 7] = 700.0
    data[7, 6] = 180.0
    data[7, 8] = 180.0
    data[6, 7] = 180.0
    data[8, 7] = 180.0
    return data


def test_resident_stack_isolated_cosmetic_threshold_count_matches_cpu_without_modifying_pixels():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "count_isolated_cosmetic_threshold_mask_frame"):
        raise AssertionError("ResidentCalibratedStack.count_isolated_cosmetic_threshold_mask_frame is missing")

    frame = _isolated_cosmetic_fixture()
    cpu = detect_isolated_cosmetic_defects(
        frame,
        hot_sigma=2.0,
        cold_sigma=2.0,
        structure_sigma=1.5,
        min_neighbor_support=2,
    )
    stack = module.ResidentCalibratedStack(2, 9, 9)
    stack.upload_calibrated_frame(0, np.full((9, 9), 50.0, dtype=np.float32))
    stack.upload_calibrated_frame(1, frame)

    result = stack.count_isolated_cosmetic_threshold_mask_frame(
        1,
        97.0,
        103.0,
        100.0,
        1.5,
        1.5,
        2,
    )
    master, weight = stack.integrate_mean()

    assert result["native_method"] == "ResidentCalibratedStack.count_isolated_cosmetic_threshold_mask_frame"
    assert result["detector_execution"] == "cuda_isolated_threshold_count"
    assert result["hot_samples"] == cpu.metrics["hot_pixels"]
    assert result["cold_samples"] == cpu.metrics["cold_pixels"]
    assert result["nonfinite_samples"] == 1
    assert result["candidate_hot_samples"] >= 2
    assert result["protected_hot_samples"] >= 1
    assert result["cosmetic_corrected_samples"] == 2
    assert result["invalid_samples"] == 3
    assert result["applied"] is False
    assert weight[1, 1] == pytest.approx(2.0)
    assert master[1, 1] == pytest.approx((50.0 + 1000.0) / 2.0)
    assert weight[4, 4] == pytest.approx(2.0)


def test_resident_stack_star_protected_isolated_cosmetic_threshold_count_matches_cpu():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "count_star_protected_isolated_cosmetic_threshold_mask_frame"):
        raise AssertionError(
            "ResidentCalibratedStack.count_star_protected_isolated_cosmetic_threshold_mask_frame is missing"
        )

    frame = _star_protected_cosmetic_fixture()
    cpu = detect_star_protected_cosmetic_defects(
        frame,
        hot_sigma=2.0,
        cold_sigma=2.0,
        min_neighbor_support=6,
        star_threshold_sigma=2.0,
        star_protection_radius_px=2.2,
        stars=[Star(x=7.0, y=7.0, flux=1000.0, sharpness=0.5, npix=5)],
    )
    stack = module.ResidentCalibratedStack(2, 15, 15)
    stack.upload_calibrated_frame(0, np.full((15, 15), 50.0, dtype=np.float32))
    stack.upload_calibrated_frame(1, frame)

    result = stack.count_star_protected_isolated_cosmetic_threshold_mask_frame(
        1,
        0.0,
        200.0,
        100.0,
        50.0,
        np.array([7.0], dtype=np.float32),
        np.array([7.0], dtype=np.float32),
        2.2,
        1.5,
        6,
    )
    master, weight = stack.integrate_mean()

    assert result["native_method"] == (
        "ResidentCalibratedStack.count_star_protected_isolated_cosmetic_threshold_mask_frame"
    )
    assert result["detector_execution"] == "cuda_star_catalog_protected_isolated_threshold_count"
    assert result["star_catalog_source"] == "host_catalog_coordinates_device_applied"
    assert result["star_count"] == 1
    assert cpu.metrics["hot_pixels"] == 1
    assert cpu.metrics["star_protected_hot_pixels"] == 1
    assert result["hot_samples"] == 1
    assert result["cold_samples"] == 0
    assert result["star_protected_hot_samples"] == 1
    assert result["star_protected_cosmetic_samples"] == 1
    assert result["cosmetic_corrected_samples"] == 1
    assert result["invalid_samples"] == 1
    assert result["applied"] is False
    assert weight[2, 2] == pytest.approx(2.0)
    assert master[2, 2] == pytest.approx((50.0 + 900.0) / 2.0)
    assert weight[7, 7] == pytest.approx(2.0)
    assert master[7, 7] == pytest.approx((50.0 + 700.0) / 2.0)


def test_resident_stack_star_protected_isolated_cosmetic_threshold_apply_keeps_star_core():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "apply_star_protected_isolated_cosmetic_threshold_mask_frame"):
        raise AssertionError(
            "ResidentCalibratedStack.apply_star_protected_isolated_cosmetic_threshold_mask_frame is missing"
        )

    frame = _star_protected_cosmetic_fixture()
    stack = module.ResidentCalibratedStack(2, 15, 15)
    stack.upload_calibrated_frame(0, np.full((15, 15), 50.0, dtype=np.float32))
    stack.upload_calibrated_frame(1, frame)

    result = stack.apply_star_protected_isolated_cosmetic_threshold_mask_frame(
        1,
        0.0,
        200.0,
        100.0,
        50.0,
        np.array([7.0], dtype=np.float32),
        np.array([7.0], dtype=np.float32),
        2.2,
        1.5,
        6,
    )
    master, weight = stack.integrate_mean()

    assert result["native_method"] == (
        "ResidentCalibratedStack.apply_star_protected_isolated_cosmetic_threshold_mask_frame"
    )
    assert result["detector_execution"] == "cuda_star_catalog_protected_isolated_threshold_apply"
    assert result["star_count"] == 1
    assert result["hot_samples"] == 1
    assert result["cold_samples"] == 0
    assert result["star_protected_hot_samples"] == 1
    assert result["star_protected_cosmetic_samples"] == 1
    assert result["cosmetic_corrected_samples"] == 1
    assert result["invalid_samples"] == 1
    assert result["applied"] is True
    assert result["star_catalog_upload_bytes"] == 8
    assert result["mask_upload_s"] == 0.0
    assert weight[2, 2] == pytest.approx(1.0)
    assert master[2, 2] == pytest.approx(50.0)
    assert weight[7, 7] == pytest.approx(2.0)
    assert master[7, 7] == pytest.approx((50.0 + 700.0) / 2.0)


def test_resident_stack_star_protected_isolated_cosmetic_threshold_batch_count_matches_single():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "count_star_protected_isolated_cosmetic_threshold_mask_frames"):
        raise AssertionError(
            "ResidentCalibratedStack.count_star_protected_isolated_cosmetic_threshold_mask_frames is missing"
        )

    frame = _star_protected_cosmetic_fixture()
    stack = module.ResidentCalibratedStack(3, 15, 15)
    stack.upload_calibrated_frame(0, np.full((15, 15), 50.0, dtype=np.float32))
    stack.upload_calibrated_frame(1, frame)
    stack.upload_calibrated_frame(2, frame)

    result = stack.count_star_protected_isolated_cosmetic_threshold_mask_frames(
        [1, 2],
        [0.0, 0.0],
        [200.0, 200.0],
        [100.0, 100.0],
        [50.0, 50.0],
        [np.array([7.0], dtype=np.float32), np.array([7.0], dtype=np.float32)],
        [np.array([7.0], dtype=np.float32), np.array([7.0], dtype=np.float32)],
        [2.2, 2.2],
        1.5,
        6,
    )
    master, weight = stack.integrate_mean()

    assert result["native_method"] == (
        "ResidentCalibratedStack.count_star_protected_isolated_cosmetic_threshold_mask_frames"
    )
    assert result["detector_execution"] == "cuda_star_catalog_protected_isolated_threshold_count_batch"
    assert result["frame_count"] == 2
    assert result["batch_single_kernel_launch"] is True
    assert result["batch_single_sync"] is True
    assert result["star_count"] == 2
    assert result["hot_samples"] == 2
    assert result["cold_samples"] == 0
    assert result["star_protected_hot_samples"] == 2
    assert result["star_protected_cosmetic_samples"] == 2
    assert result["cosmetic_corrected_samples"] == 2
    assert result["invalid_samples"] == 2
    assert result["applied"] is False
    assert result["frames"][0]["per_frame_native_method"] == (
        "ResidentCalibratedStack.count_star_protected_isolated_cosmetic_threshold_mask_frame"
    )
    assert result["frames"][0]["star_protected_hot_samples"] == 1
    assert weight[2, 2] == pytest.approx(3.0)
    assert master[2, 2] == pytest.approx((50.0 + 900.0 + 900.0) / 3.0)
    assert weight[7, 7] == pytest.approx(3.0)
    assert master[7, 7] == pytest.approx((50.0 + 700.0 + 700.0) / 3.0)


def test_resident_stack_star_protected_isolated_cosmetic_threshold_batch_apply_keeps_star_core():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "apply_star_protected_isolated_cosmetic_threshold_mask_frames"):
        raise AssertionError(
            "ResidentCalibratedStack.apply_star_protected_isolated_cosmetic_threshold_mask_frames is missing"
        )

    frame = _star_protected_cosmetic_fixture()
    stack = module.ResidentCalibratedStack(3, 15, 15)
    stack.upload_calibrated_frame(0, np.full((15, 15), 50.0, dtype=np.float32))
    stack.upload_calibrated_frame(1, frame)
    stack.upload_calibrated_frame(2, frame)

    result = stack.apply_star_protected_isolated_cosmetic_threshold_mask_frames(
        [1, 2],
        [0.0, 0.0],
        [200.0, 200.0],
        [100.0, 100.0],
        [50.0, 50.0],
        [np.array([7.0], dtype=np.float32), np.array([7.0], dtype=np.float32)],
        [np.array([7.0], dtype=np.float32), np.array([7.0], dtype=np.float32)],
        [2.2, 2.2],
        1.5,
        6,
    )
    master, weight = stack.integrate_mean()

    assert result["native_method"] == (
        "ResidentCalibratedStack.apply_star_protected_isolated_cosmetic_threshold_mask_frames"
    )
    assert result["detector_execution"] == "cuda_star_catalog_protected_isolated_threshold_apply_batch"
    assert result["frame_count"] == 2
    assert result["batch_single_kernel_launch"] is True
    assert result["batch_single_sync"] is True
    assert result["star_count"] == 2
    assert result["hot_samples"] == 2
    assert result["cold_samples"] == 0
    assert result["star_protected_hot_samples"] == 2
    assert result["star_protected_cosmetic_samples"] == 2
    assert result["cosmetic_corrected_samples"] == 2
    assert result["invalid_samples"] == 2
    assert result["applied"] is True
    assert result["star_catalog_upload_bytes"] == 56
    assert result["mask_upload_s"] == 0.0
    assert result["frames"][0]["per_frame_native_method"] == (
        "ResidentCalibratedStack.apply_star_protected_isolated_cosmetic_threshold_mask_frame"
    )
    assert result["frames"][0]["star_protected_hot_samples"] == 1
    assert weight[2, 2] == pytest.approx(1.0)
    assert master[2, 2] == pytest.approx(50.0)
    assert weight[7, 7] == pytest.approx(3.0)
    assert master[7, 7] == pytest.approx((50.0 + 700.0 + 700.0) / 3.0)


def test_resident_stack_star_protected_isolated_cosmetic_threshold_batch_matches_single_fuzz():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "apply_star_protected_isolated_cosmetic_threshold_mask_frames"):
        raise AssertionError(
            "ResidentCalibratedStack.apply_star_protected_isolated_cosmetic_threshold_mask_frames is missing"
        )

    rng = np.random.default_rng(12345)
    frame_count = 6
    height = 23
    width = 29
    frames = [
        rng.normal(50.0, 4.0, size=(height, width)).astype(np.float32)
        for _ in range(frame_count)
    ]
    for frame_index, frame in enumerate(frames):
        frame[2 + frame_index, 3 + frame_index] = 140.0
        frame[height - 3 - frame_index, width - 4 - frame_index] = -40.0
        frame[10, 12 + frame_index] = 155.0

    lows: list[float] = []
    highs: list[float] = []
    medians: list[float] = []
    sigmas: list[float] = []
    star_xs: list[np.ndarray] = []
    star_ys: list[np.ndarray] = []
    radii: list[float] = []
    for frame_index, frame in enumerate(frames):
        finite = frame[np.isfinite(frame)]
        median = float(np.median(finite))
        sigma = float(np.std(finite))
        medians.append(median)
        sigmas.append(sigma)
        lows.append(float(np.float32(median - 4.0 * sigma)))
        highs.append(float(np.float32(median + 4.0 * sigma)))
        star_xs.append(np.asarray([12.0 + frame_index, 3.0 + frame_index], dtype=np.float32))
        star_ys.append(np.asarray([10.0, 2.0 + frame_index], dtype=np.float32))
        radii.append(2.25 if frame_index % 2 == 0 else 1.5)

    count_stack = module.ResidentCalibratedStack(frame_count, height, width)
    for index, frame in enumerate(frames):
        count_stack.upload_calibrated_frame(index, frame)
    batch_count = count_stack.count_star_protected_isolated_cosmetic_threshold_mask_frames(
        list(range(frame_count)),
        lows,
        highs,
        medians,
        sigmas,
        star_xs,
        star_ys,
        radii,
        1.5,
        2,
    )
    for index in range(frame_count):
        single = count_stack.count_star_protected_isolated_cosmetic_threshold_mask_frame(
            index,
            lows[index],
            highs[index],
            medians[index],
            sigmas[index],
            star_xs[index],
            star_ys[index],
            radii[index],
            1.5,
            2,
        )
        batch = batch_count["frames"][index]
        for key in (
            "hot_samples",
            "cold_samples",
            "nonfinite_samples",
            "candidate_hot_samples",
            "candidate_cold_samples",
            "protected_hot_samples",
            "protected_cold_samples",
            "star_protected_hot_samples",
            "star_protected_cold_samples",
            "star_protected_cosmetic_samples",
            "invalid_samples",
        ):
            assert batch[key] == single[key]

    single_stack = module.ResidentCalibratedStack(frame_count, height, width)
    batch_stack = module.ResidentCalibratedStack(frame_count, height, width)
    for index, frame in enumerate(frames):
        single_stack.upload_calibrated_frame(index, frame)
        batch_stack.upload_calibrated_frame(index, frame)
    for index in range(frame_count):
        single_stack.apply_star_protected_isolated_cosmetic_threshold_mask_frame(
            index,
            lows[index],
            highs[index],
            medians[index],
            sigmas[index],
            star_xs[index],
            star_ys[index],
            radii[index],
            1.5,
            2,
        )
    batch_stack.apply_star_protected_isolated_cosmetic_threshold_mask_frames(
        list(range(frame_count)),
        lows,
        highs,
        medians,
        sigmas,
        star_xs,
        star_ys,
        radii,
        1.5,
        2,
    )
    for index in range(frame_count):
        single_frame = single_stack.download_frame_tile(index, 0, 0, width, height)
        batch_frame = batch_stack.download_frame_tile(index, 0, 0, width, height)
        assert np.array_equal(np.isnan(batch_frame), np.isnan(single_frame))
        assert np.allclose(
            np.nan_to_num(batch_frame, nan=-9999.0),
            np.nan_to_num(single_frame, nan=-9999.0),
            rtol=0.0,
            atol=0.0,
        )


def test_resident_stack_isolated_cosmetic_threshold_apply_protects_star_core():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "apply_isolated_cosmetic_threshold_mask_frame"):
        raise AssertionError("ResidentCalibratedStack.apply_isolated_cosmetic_threshold_mask_frame is missing")

    frame = _isolated_cosmetic_fixture()
    stack = module.ResidentCalibratedStack(2, 9, 9)
    stack.upload_calibrated_frame(0, np.full((9, 9), 50.0, dtype=np.float32))
    stack.upload_calibrated_frame(1, frame)

    result = stack.apply_isolated_cosmetic_threshold_mask_frame(
        1,
        97.0,
        103.0,
        100.0,
        1.5,
        1.5,
        2,
    )
    master, weight = stack.integrate_mean()

    assert result["native_method"] == "ResidentCalibratedStack.apply_isolated_cosmetic_threshold_mask_frame"
    assert result["detector_execution"] == "cuda_isolated_threshold_apply"
    assert result["hot_samples"] == 1
    assert result["cold_samples"] == 1
    assert result["nonfinite_samples"] == 1
    assert result["candidate_hot_samples"] >= 2
    assert result["protected_hot_samples"] >= 1
    assert result["cosmetic_corrected_samples"] == 2
    assert result["invalid_samples"] == 3
    assert result["applied"] is True
    assert weight[1, 1] == pytest.approx(1.0)
    assert master[1, 1] == pytest.approx(50.0)
    assert weight[7, 7] == pytest.approx(1.0)
    assert master[7, 7] == pytest.approx(50.0)
    assert weight[4, 4] == pytest.approx(2.0)
    assert master[4, 4] == pytest.approx((50.0 + 1000.0) / 2.0)


def test_resident_stack_isolated_cosmetic_threshold_batch_apply():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "apply_isolated_cosmetic_threshold_mask_frames"):
        raise AssertionError("ResidentCalibratedStack.apply_isolated_cosmetic_threshold_mask_frames is missing")

    frame = _isolated_cosmetic_fixture()
    stack = module.ResidentCalibratedStack(3, 9, 9)
    stack.upload_calibrated_frame(0, np.full((9, 9), 50.0, dtype=np.float32))
    stack.upload_calibrated_frame(1, frame)
    stack.upload_calibrated_frame(2, frame)

    result = stack.apply_isolated_cosmetic_threshold_mask_frames(
        [1, 2],
        [97.0, 97.0],
        [103.0, 103.0],
        [100.0, 100.0],
        [1.5, 1.5],
        1.5,
        2,
    )
    master, weight = stack.integrate_mean()

    assert result["native_method"] == "ResidentCalibratedStack.apply_isolated_cosmetic_threshold_mask_frames"
    assert result["detector_execution"] == "cuda_isolated_threshold_apply_batch"
    assert result["frame_count"] == 2
    assert result["hot_samples"] == 2
    assert result["cold_samples"] == 2
    assert result["nonfinite_samples"] == 2
    assert result["cosmetic_corrected_samples"] == 4
    assert result["invalid_samples"] == 6
    assert result["protected_hot_samples"] >= 2
    assert result["frames"][0]["per_frame_native_method"] == (
        "ResidentCalibratedStack.apply_isolated_cosmetic_threshold_mask_frame"
    )
    assert weight[1, 1] == pytest.approx(1.0)
    assert master[1, 1] == pytest.approx(50.0)
    assert weight[4, 4] == pytest.approx(3.0)
    assert master[4, 4] == pytest.approx((50.0 + 1000.0 + 1000.0) / 3.0)


def test_resident_stack_source_dq_mask_matches_cpu_stack_engine_for_finite_flags():
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "apply_invalid_mask_frame"):
        raise AssertionError("ResidentCalibratedStack.apply_invalid_mask_frame is missing")

    frames = [
        np.array([[10, 10, 10], [10, 10, 10]], dtype=np.float32),
        np.array([[20, 999, 20], [20, 20, 20]], dtype=np.float32),
        np.array([[30, 30, 30], [777, 30, 30]], dtype=np.float32),
    ]
    dq0 = np.zeros((2, 3), dtype=np.uint32)
    dq1 = np.zeros((2, 3), dtype=np.uint32)
    dq2 = np.zeros((2, 3), dtype=np.uint32)
    dq1[0, 1] = np.uint32(int(DQFlag.HOT_PIXEL))
    dq2[1, 0] = np.uint32(int(DQFlag.NO_DATA))

    request = StackRequest(
        frame_ids=("f0", "f1", "f2"),
        source_kind="light",
        output_maps=OutputMapPolicy(coverage=True, weight=True, dq=True),
    )
    sources = {
        "f0": _ArrayImageSource(frames[0], dq0),
        "f1": _ArrayImageSource(frames[1], dq1),
        "f2": _ArrayImageSource(frames[2], dq2),
    }
    cpu = CPUStackEngine(tile_size=1).stack(request, sources)

    stack = module.ResidentCalibratedStack(len(frames), 2, 3)
    rows = []
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)
        mask, info = source_invalid_mask_from_dq_mask(
            [dq0, dq1, dq2][index],
            height=2,
            width=3,
        )
        rows.append(
            apply_resident_source_invalid_mask(
                stack,
                frame_index=index,
                frame_id=f"f{index}",
                invalid_mask=mask,
                mask_info=info,
                source="test_dq_bitmask",
            )
        )
    resident_master, resident_weight = stack.integrate_mean()
    summary = build_resident_source_dq_summary(rows, frame_count=len(frames), height=2, width=3)

    assert np.allclose(resident_master, cpu.master, rtol=1e-6, atol=1e-6)
    assert np.allclose(resident_weight, cpu.weight_map, rtol=1e-6, atol=1e-6)
    assert np.allclose(resident_weight, cpu.coverage_map, rtol=1e-6, atol=1e-6)
    assert summary["input_samples"] == cpu.dq_provenance["input_samples"]
    assert summary["input_valid_samples_before_rejection"] == cpu.dq_provenance[
        "input_valid_samples_before_rejection"
    ]
    assert summary["input_invalid_samples_before_rejection"] == cpu.dq_provenance[
        "input_invalid_samples_before_rejection"
    ]
    assert summary["input_flagged_samples"] == cpu.dq_provenance["input_flagged_samples"]
    assert summary["source_dq_flag_counts"]["hot_pixel"] == 1
    assert summary["source_dq_flag_counts"]["no_data"] == 1
    assert summary["passed"] is True


def _mean_std_sigma_reference(
    frames: list[np.ndarray],
    low_sigma: float,
    high_sigma: float,
    winsorize: bool,
    weights: np.ndarray | None = None,
):
    stack = np.stack(frames, axis=0).astype(np.float32)
    frame_weights = np.ones((stack.shape[0],), dtype=np.float32) if weights is None else weights.astype(np.float32)
    active = frame_weights[:, None, None] > 0
    finite = np.isfinite(stack)
    stats_valid = active & finite
    count = np.sum(stats_valid, axis=0)
    safe_count = np.where(count > 0, count, 1)
    mean = np.sum(np.where(stats_valid, stack, 0.0), axis=0) / safe_count
    std = np.sqrt(np.sum(np.where(stats_valid, (stack - mean[None, :, :]) ** 2, 0.0), axis=0) / safe_count)
    if winsorize:
        first_low = mean - np.float32(low_sigma) * std
        first_high = mean + np.float32(high_sigma) * std
        winsorized = np.where(stats_valid, np.clip(stack, first_low[None, :, :], first_high[None, :, :]), 0.0)
        winsor_mean = np.sum(np.where(stats_valid, winsorized, 0.0), axis=0) / safe_count
        winsor_std = np.sqrt(
            np.sum(np.where(stats_valid, (winsorized - winsor_mean[None, :, :]) ** 2, 0.0), axis=0) / safe_count
        )
        low_threshold = winsor_mean - np.float32(low_sigma) * winsor_std
        high_threshold = winsor_mean + np.float32(high_sigma) * winsor_std
    else:
        low_threshold = mean - np.float32(low_sigma) * std
        high_threshold = mean + np.float32(high_sigma) * std
    low = stats_valid & (stack < low_threshold[None, :, :])
    high = stats_valid & (stack > high_threshold[None, :, :])
    valid = stats_valid & ~(low | high)
    weight_cube = frame_weights[:, None, None]
    weight_sum = np.sum(np.where(valid, weight_cube, 0.0), axis=0)
    master = np.divide(
        np.sum(np.where(valid, stack * weight_cube, 0.0), axis=0),
        weight_sum,
        out=np.zeros_like(mean, dtype=np.float32),
        where=weight_sum > 0,
    )
    return (
        master.astype(np.float32),
        np.sum(valid, axis=0).astype(np.float32),
        np.sum(stats_valid & low, axis=0).astype(np.float32),
        np.sum(stats_valid & high, axis=0).astype(np.float32),
    )


def test_resident_stack_sigma_clip_maps_match_cpu_reference():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_sigma_clip"
    ):
        raise AssertionError("ResidentCalibratedStack.integrate_sigma_clip is missing from glass_cuda")

    frames = [
        np.array([[1, 5], [10, 2]], dtype=np.float32),
        np.array([[1, 6], [10, 2]], dtype=np.float32),
        np.array([[1, 7], [10, 2]], dtype=np.float32),
        np.array([[100, 8], [10, -50]], dtype=np.float32),
    ]
    stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject = stack.integrate_sigma_clip(None, 1.0, 1.0, False)
    expected_master, expected_coverage, expected_low, expected_high = _mean_std_sigma_reference(
        frames, 1.0, 1.0, False
    )

    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_coverage, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage, expected_coverage, rtol=1e-5, atol=1e-5)
    assert np.allclose(low_reject, expected_low, rtol=1e-5, atol=1e-5)
    assert np.allclose(high_reject, expected_high, rtol=1e-5, atol=1e-5)


def test_resident_stack_sigma_clip_ignores_zero_weight_frames():
    module = cuda_module_or_skip()
    frames = [
        np.full((2, 2), 1, dtype=np.float32),
        np.full((2, 2), 1, dtype=np.float32),
        np.full((2, 2), 100, dtype=np.float32),
    ]
    weights = np.array([1, 1, 0], dtype=np.float32)
    stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject = stack.integrate_sigma_clip(weights, 1.0, 1.0, False)
    expected_master, expected_coverage, expected_low, expected_high = _mean_std_sigma_reference(
        frames, 1.0, 1.0, False, weights
    )

    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_coverage, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage, expected_coverage, rtol=1e-5, atol=1e-5)
    assert np.allclose(low_reject, expected_low, rtol=1e-5, atol=1e-5)
    assert np.allclose(high_reject, expected_high, rtol=1e-5, atol=1e-5)


def test_resident_stack_winsorized_sigma_matches_mean_std_reference():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_sigma_clip"
    ):
        raise AssertionError("ResidentCalibratedStack.integrate_sigma_clip is missing from glass_cuda")

    frames = [
        np.full((2, 2), 1, dtype=np.float32),
        np.full((2, 2), 1, dtype=np.float32),
        np.full((2, 2), 1, dtype=np.float32),
        np.full((2, 2), 100, dtype=np.float32),
    ]
    stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject = stack.integrate_sigma_clip(None, 1.0, 1.0, True)
    expected_master, expected_coverage, expected_low, expected_high = _mean_std_sigma_reference(
        frames, 1.0, 1.0, True
    )

    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_coverage, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage, expected_coverage, rtol=1e-5, atol=1e-5)
    assert np.allclose(low_reject, expected_low, rtol=1e-5, atol=1e-5)
    assert np.allclose(high_reject, expected_high, rtol=1e-5, atol=1e-5)


def test_resident_stack_winsorized_sigma_master_only_matches_full_master():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_sigma_clip"
    ):
        raise AssertionError("ResidentCalibratedStack.integrate_sigma_clip is missing from glass_cuda")

    frames = [
        np.array([[1, 5, 9], [2, 6, 10]], dtype=np.float32),
        np.array([[1, 6, 9], [2, 7, 10]], dtype=np.float32),
        np.array([[1, 7, 9], [2, 8, 10]], dtype=np.float32),
        np.array([[80, 8, 9], [2, -40, 10]], dtype=np.float32),
    ]
    full_stack = module.ResidentCalibratedStack(len(frames), 2, 3)
    master_only_stack = module.ResidentCalibratedStack(len(frames), 2, 3)
    for index, frame in enumerate(frames):
        full_stack.upload_calibrated_frame(index, frame)
        master_only_stack.upload_calibrated_frame(index, frame)

    full_master, full_weight, full_coverage, full_low, full_high = full_stack.integrate_sigma_clip(
        None,
        1.0,
        1.0,
        True,
        download_mode="full",
    )
    master_only, weight_map, coverage, low_reject, high_reject = master_only_stack.integrate_sigma_clip(
        None,
        1.0,
        1.0,
        True,
        download_mode="master_only",
    )

    assert np.allclose(master_only, full_master, rtol=1e-5, atol=1e-5)
    assert full_weight is not None
    assert full_coverage is not None
    assert full_low is not None
    assert full_high is not None
    assert weight_map is None
    assert coverage is None
    assert low_reject is None
    assert high_reject is None


def test_resident_stack_hardened_winsorized_sigma_matches_cpu_baseline():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    frames = [
        np.array([[1, 1], [10, 4]], dtype=np.float32),
        np.array([[1, 2], [10, 4]], dtype=np.float32),
        np.array([[1, 3], [10, 4]], dtype=np.float32),
        np.array([[12, 4], [10, 40]], dtype=np.float32),
    ]
    weights = np.array([1.0, 2.0, 1.0, 1.0], dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(weights, 2.4, 2.4)
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(frames, axis=0),
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.4,
            high_sigma=2.4,
        )
    )

    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage, expected_coverage, rtol=1e-5, atol=1e-5)
    assert np.allclose(low_reject, expected_low, rtol=1e-5, atol=1e-5)
    assert np.allclose(high_reject, expected_high, rtol=1e-5, atol=1e-5)
    assert timing["native_method"] == "ResidentCalibratedStack.integrate_hardened_winsorized_sigma"
    assert timing["resident_winsorized_mode"] == "hardened_cpu_parity"
    assert timing["frame_count"] == len(frames)
    assert timing["native_kernel_frame_capacity"] == 256
    assert timing["native_kernel_capacity_selector"] == "small_256"
    assert timing["native_profile"]["schema_version"] == 1
    assert timing["native_profile"]["percentile_strategy"] == (
        "ascending_unique_quartile_quickselect_order_statistics"
    )
    assert timing["native_profile"]["winsorized_accumulation_order"] == "frame_axis_input_order"
    assert timing["native_profile"]["unit_positive_weights_fast_path"] is False
    assert timing["native_profile"]["unit_positive_active_frame_count"] == 0
    assert timing["native_profile"]["sample_reuse_strategy"] == "global_reread_weighted_samples"
    assert timing["native_profile"]["hardened_kernel_threads_per_block"] == 256
    assert timing["native_profile"]["kernel_sync_s"] >= 0.0
    assert timing["native_profile"]["download_s"] >= 0.0
    assert timing["native_profile"]["downloaded_arrays"] == 5
    assert timing["pixel_count"] == 4
    assert timing["count_map_dtype_requested"] == "float32"
    assert timing["count_map_dtype"] == "float32"
    assert timing["total_s"] >= 0.0
    assert high_reject[0, 0] == 1
    assert high_reject[1, 1] == 1


def test_resident_stack_hardened_winsorized_sigma_degenerate_iqr_matches_cpu():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    frames = [
        np.array([[10, 10, 10], [10, 10, 10]], dtype=np.float32),
        np.array([[10, 10, 10], [10, 10, 10]], dtype=np.float32),
        np.array([[10, 10, 10], [10, 10, 10]], dtype=np.float32),
        np.array([[10, 10, 10], [10, 10, 10]], dtype=np.float32),
        np.array([[100, 10, 10], [10, -50, 10]], dtype=np.float32),
    ]
    stack_np = np.stack(frames, axis=0)
    weights = np.ones((len(frames),), dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 3)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.0,
            2.0,
            min_samples=1,
            max_reject_fraction=1.0,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            stack_np,
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.0,
            high_sigma=2.0,
            min_samples=1,
            max_reject_fraction=1.0,
        )
    )

    assert timing["native_profile"]["fallback_scale_strategy"] == (
        "lazy_iqr_degenerate_frame_axis_rescan"
    )
    assert timing["native_profile"]["fallback_scale_default_path"] == (
        "median_iqr_scale_without_fallback_std"
    )
    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)
    assert int(high_reject[0, 0]) == 1
    assert int(low_reject[1, 1]) == 1


def test_resident_stack_hardened_winsorized_sigma_260_frames_matches_cpu_baseline():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    rng = np.random.default_rng(608)
    stack_np = rng.normal(1000.0, 4.0, size=(260, 4, 5)).astype(np.float32)
    stack_np[0, :, 0] -= np.float32(80.0)
    stack_np[1, :, 1] += np.float32(90.0)
    stack_np[2, 2, 3] = np.nan
    weights = rng.uniform(0.8, 1.2, size=(260,)).astype(np.float32)
    weights[5] = np.float32(0.0)

    resident_stack = module.ResidentCalibratedStack(
        stack_np.shape[0],
        stack_np.shape[1],
        stack_np.shape[2],
    )
    for index, frame in enumerate(stack_np):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.6,
            2.6,
            max_reject_fraction=0.5,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            stack_np,
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.6,
            high_sigma=2.6,
            max_reject_fraction=0.5,
        )
    )

    assert timing["native_method"] == "ResidentCalibratedStack.integrate_hardened_winsorized_sigma"
    assert timing["frame_count"] == 260
    assert timing["native_kernel_frame_capacity"] == 512
    assert timing["native_kernel_capacity_selector"] == "large_512"
    assert timing["native_profile"]["schema_version"] == 1
    assert timing["native_profile"]["percentile_strategy"] == (
        "ascending_unique_quartile_quickselect_order_statistics"
    )
    assert timing["native_profile"]["winsorized_accumulation_order"] == "frame_axis_input_order"
    assert timing["native_profile"]["hardened_kernel_threads_per_block"] == 256
    assert timing["native_profile"]["kernel_sync_s"] >= 0.0
    assert timing["native_profile"]["download_s"] >= 0.0
    assert timing["native_profile"]["downloaded_arrays"] == 5
    assert timing["count_map_dtype"] == "uint16"
    assert np.allclose(master, expected_master, rtol=2e-5, atol=2e-5)
    assert np.allclose(weight_map, expected_weight, rtol=2e-5, atol=2e-5)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)
    assert int(np.sum(low_reject)) > 0
    assert int(np.sum(high_reject)) > 0


def test_resident_stack_hardened_winsorized_sigma_over_limit_active_count_native(monkeypatch):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)

    rng = np.random.default_rng(624)
    stack_np = rng.normal(800.0, 3.0, size=(520, 3, 4)).astype(np.float32)
    stack_np[0, 0, :] -= np.float32(60.0)
    stack_np[1, 1, :] += np.float32(70.0)
    stack_np[7, 2, 3] = np.nan
    weights = np.ones((520,), dtype=np.float32)
    weights[500:] = np.float32(0.0)

    resident_stack = module.ResidentCalibratedStack(
        stack_np.shape[0],
        stack_np.shape[1],
        stack_np.shape[2],
    )
    for index, frame in enumerate(stack_np):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.7,
            2.7,
            max_reject_fraction=0.5,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            stack_np,
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.7,
            high_sigma=2.7,
            max_reject_fraction=0.5,
        )
    )

    profile = timing["native_profile"]
    assert timing["frame_count"] == 520
    assert timing["native_kernel_frame_capacity"] == 512
    assert timing["native_kernel_capacity_selector"] == "large_512"
    assert profile["native_frame_count_exceeds_limit"] is True
    assert profile["native_active_count_admission_enabled"] is True
    assert profile["native_admission_sample_count"] == 500
    assert profile["unit_positive_weights_detected"] is True
    assert profile["unit_positive_weights_fast_path"] is True
    assert profile["unit_positive_active_frame_count"] == 500
    assert profile["unit_positive_active_index_requested"] is False
    assert profile["unit_positive_active_index_reason"] == "native_active_count_admission_over_frame_limit"
    assert np.allclose(master, expected_master, rtol=2e-5, atol=2e-5)
    assert np.allclose(weight_map, expected_weight, rtol=2e-5, atol=2e-5)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_over_limit_nonunit_active_count_native():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    rng = np.random.default_rng(625)
    stack_np = rng.normal(500.0, 2.0, size=(520, 2, 3)).astype(np.float32)
    stack_np[2, 0, :] -= np.float32(40.0)
    stack_np[3, 1, :] += np.float32(50.0)
    weights = np.zeros((520,), dtype=np.float32)
    weights[:200] = rng.uniform(0.75, 1.25, size=(200,)).astype(np.float32)

    resident_stack = module.ResidentCalibratedStack(
        stack_np.shape[0],
        stack_np.shape[1],
        stack_np.shape[2],
    )
    for index, frame in enumerate(stack_np):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.5,
            2.5,
            max_reject_fraction=0.5,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            stack_np,
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.5,
            high_sigma=2.5,
            max_reject_fraction=0.5,
        )
    )

    profile = timing["native_profile"]
    assert timing["frame_count"] == 520
    assert timing["native_kernel_frame_capacity"] == 256
    assert timing["native_kernel_capacity_selector"] == "small_256"
    assert profile["native_frame_count_exceeds_limit"] is True
    assert profile["native_active_count_admission_enabled"] is True
    assert profile["native_admission_sample_count"] == 200
    assert profile["unit_positive_weights_detected"] is False
    assert profile["unit_positive_weights_fast_path"] is False
    assert profile["sample_reuse_strategy"] == "global_reread_weighted_samples"
    assert np.allclose(master, expected_master, rtol=2e-5, atol=2e-5)
    assert np.allclose(weight_map, expected_weight, rtol=2e-5, atol=2e-5)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_over_limit_active_count_rejects(monkeypatch):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )
    monkeypatch.delenv("GLASS_CUDA_RADIX_SELECT_WINSORIZED", raising=False)

    stack_np = np.ones((520, 2, 2), dtype=np.float32)
    weights = np.zeros((520,), dtype=np.float32)
    weights[:513] = np.float32(1.0)
    resident_stack = module.ResidentCalibratedStack(
        stack_np.shape[0],
        stack_np.shape[1],
        stack_np.shape[2],
    )
    for index, frame in enumerate(stack_np):
        resident_stack.upload_calibrated_frame(index, frame)

    with pytest.raises(ValueError, match="at most 512 positive-weight resident frames"):
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            3.0,
            3.0,
            count_map_dtype="uint16",
        )


def test_resident_stack_hardened_winsorized_sigma_radix_request_within_capacity_reports_bounded_reason(
    monkeypatch,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )
    monkeypatch.setenv("GLASS_CUDA_RADIX_SELECT_WINSORIZED", "1")

    frames = np.array(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[1.1, 1.9], [3.1, 4.1]],
            [[0.9, 2.1], [2.9, 3.9]],
            [[14.0, 2.0], [3.0, 41.0]],
        ],
        dtype=np.float32,
    )
    weights = np.ones((frames.shape[0],), dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(
        frames.shape[0],
        frames.shape[1],
        frames.shape[2],
    )
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.4,
            2.4,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            frames,
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.4,
            high_sigma=2.4,
        )
    )

    profile = timing["native_profile"]
    assert timing["native_kernel_frame_capacity"] == 256
    assert timing["native_kernel_capacity_selector"] == "small_256"
    assert profile["radix_select_requested"] is True
    assert profile["radix_select_enabled"] is False
    assert profile["radix_select_reason"] == (
        "disabled_positive_samples_within_bounded_kernel_capacity"
    )
    assert profile["radix_select_positive_sample_threshold"] == 512
    assert profile["radix_select_positive_sample_count"] == frames.shape[0]
    assert profile["percentile_strategy"] == (
        "ascending_unique_quartile_quickselect_order_statistics"
    )
    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_radix_select_over_512_matches_cpu(monkeypatch):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )
    monkeypatch.setenv("GLASS_CUDA_RADIX_SELECT_WINSORIZED", "1")
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)

    rng = np.random.default_rng(626)
    stack_np = rng.normal(1200.0, 5.0, size=(545, 3, 4)).astype(np.float32)
    stack_np[0, 0, :] -= np.float32(180.0)
    stack_np[1, 1, :] += np.float32(190.0)
    stack_np[2, :, 2] += np.float32(170.0)
    stack_np[8, 2, 3] = np.nan
    weights = rng.uniform(0.75, 1.25, size=(545,)).astype(np.float32)

    resident_stack = module.ResidentCalibratedStack(
        stack_np.shape[0],
        stack_np.shape[1],
        stack_np.shape[2],
    )
    for index, frame in enumerate(stack_np):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.45,
            2.45,
            max_reject_fraction=0.5,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            stack_np,
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.45,
            high_sigma=2.45,
            max_reject_fraction=0.5,
        )
    )

    profile = timing["native_profile"]
    assert timing["frame_count"] == 545
    assert timing["native_kernel_frame_capacity"] == 545
    assert timing["native_kernel_capacity_selector"] == "radix_select_unbounded_positive_samples"
    assert profile["radix_select_requested"] is True
    assert profile["radix_select_enabled"] is True
    assert profile["radix_select_reason"] == "enabled_positive_samples_exceed_threshold"
    assert profile["radix_select_positive_sample_threshold"] == 512
    assert profile["radix_select_positive_sample_count"] == 545
    assert profile["native_admission_frame_limit"] == 0
    assert profile["percentile_strategy"] == "radix_select_order_statistics_scan"
    assert profile["sample_reuse_strategy"] == "radix_select_global_rescan_weighted_samples"
    assert profile["rejection_candidate_bounds_fast_path_enabled"] is True
    assert (
        profile["rejection_candidate_bounds_fast_path_model"]
        == "skip_rejection_count_scan_when_sample_min_max_within_final_thresholds"
    )
    assert profile["no_rejection_initial_accumulation_fast_path_enabled"] is True
    assert np.allclose(master, expected_master, rtol=2e-5, atol=2e-4)
    assert np.allclose(weight_map, expected_weight, rtol=2e-5, atol=2e-4)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)
    assert int(np.sum(low_reject)) > 0
    assert int(np.sum(high_reject)) > 0


def test_resident_stack_hardened_winsorized_sigma_radix_select_mixed_valid_matches_cpu(
    monkeypatch,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )
    monkeypatch.setenv("GLASS_CUDA_RADIX_SELECT_WINSORIZED", "1")
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)

    rng = np.random.default_rng(625)
    stack_np = rng.normal(1000.0, 4.0, size=(545, 24, 24)).astype(np.float32)
    stack_np[0, :, 0] -= np.float32(130.0)
    stack_np[1, :, 1] += np.float32(135.0)
    stack_np[2, 10:14, 6:10] -= np.float32(120.0)
    stack_np[3, 9:13, 14:18] += np.float32(125.0)
    stack_np[8, 3, 4] = np.nan
    weights = rng.uniform(0.8, 1.2, size=(545,)).astype(np.float32)

    resident_stack = module.ResidentCalibratedStack(
        stack_np.shape[0],
        stack_np.shape[1],
        stack_np.shape[2],
    )
    for index, frame in enumerate(stack_np):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.5,
            2.5,
            max_reject_fraction=0.5,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            stack_np,
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.5,
            high_sigma=2.5,
            max_reject_fraction=0.5,
        )
    )

    assert timing["native_kernel_capacity_selector"] == "radix_select_unbounded_positive_samples"
    assert timing["native_profile"]["radix_select_enabled"] is True
    assert timing["native_profile"]["radix_select_reason"] == (
        "enabled_positive_samples_exceed_threshold"
    )
    assert timing["native_profile"]["radix_select_positive_sample_threshold"] == 512
    assert timing["native_profile"]["radix_select_positive_sample_count"] == 545
    assert np.allclose(master, expected_master, rtol=2e-5, atol=2e-4)
    assert np.allclose(weight_map, expected_weight, rtol=2e-5, atol=2e-4)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_quartile_rank_edge_counts_match_cpu():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    for frame_count in (2, 3, 5, 7, 8):
        stack_np = np.empty((frame_count, 2, 3), dtype=np.float32)
        base = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], dtype=np.float32)
        for index in range(frame_count):
            stack_np[index] = base + np.float32(index)
        stack_np[0, 0, 0] -= np.float32(60.0)
        stack_np[-1, 1, 2] += np.float32(80.0)
        weights = np.linspace(0.75, 1.25, frame_count, dtype=np.float32)

        resident_stack = module.ResidentCalibratedStack(frame_count, 2, 3)
        for index, frame in enumerate(stack_np):
            resident_stack.upload_calibrated_frame(index, frame)

        master, weight_map, coverage, low_reject, high_reject, timing = (
            resident_stack.integrate_hardened_winsorized_sigma_timed(
                weights,
                2.1,
                2.1,
                min_samples=1,
                max_reject_fraction=1.0,
                count_map_dtype="uint16",
            )
        )
        expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
            weighted_integrate_stack(
                stack_np,
                weights=weights,
                rejection="winsorized_sigma",
                low_sigma=2.1,
                high_sigma=2.1,
                min_samples=1,
                max_reject_fraction=1.0,
            )
        )

        assert timing["native_profile"]["percentile_strategy"] == (
            "ascending_unique_quartile_quickselect_order_statistics"
        )
        assert np.allclose(master, expected_master, rtol=2e-5, atol=2e-5)
        assert np.allclose(weight_map, expected_weight, rtol=2e-5, atol=2e-5)
        assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
        assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
        assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_unit_weight_active_index_matches_cpu(
    monkeypatch,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    monkeypatch.setenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", "1")
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)
    frames = [
        np.array([[1, 2], [3, 4]], dtype=np.float32),
        np.array([[90, 2], [3, 4]], dtype=np.float32),
        np.array([[1, 3], [3, 40]], dtype=np.float32),
        np.array([[1, 4], [-25, 4]], dtype=np.float32),
    ]
    weights = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.2,
            2.2,
            min_samples=1,
            max_reject_fraction=1.0,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(frames, axis=0),
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.2,
            high_sigma=2.2,
            min_samples=1,
            max_reject_fraction=1.0,
        )
    )

    assert timing["native_profile"]["unit_positive_weights_fast_path"] is True
    assert timing["native_profile"]["unit_positive_active_frame_count"] == 3
    assert (
        timing["native_profile"]["sample_reuse_strategy"]
        == "active_index_global_reread_unit_positive_weights"
    )
    assert timing["native_profile"]["native_weight_buffer_required"] is False
    assert timing["native_profile"]["native_weight_buffer_device_materialized"] is False
    assert timing["native_profile"]["native_weight_buffer_upload_skipped"] is True
    assert timing["native_profile"]["native_weight_buffer_uploaded_bytes"] == 0
    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_shared_quartile_default_rollback_and_cpu(
    monkeypatch,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    monkeypatch.setenv("GLASS_CUDA_HARDENED_SHARED_QUARTILE", "0")
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN", raising=False)
    frames = [
        np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
        np.array([[90, 2, 3], [4, 5, 6]], dtype=np.float32),
        np.array([[1, 3, 3], [4, 40, 6]], dtype=np.float32),
        np.array([[1, 4, 3], [-25, 5, 6]], dtype=np.float32),
        np.array([[2, 5, np.nan], [4, 5, 7]], dtype=np.float32),
    ]
    weights = np.array([1.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 3)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    rollback_result = resident_stack.integrate_hardened_winsorized_sigma_timed(
        weights,
        2.2,
        2.2,
        min_samples=1,
        max_reject_fraction=1.0,
        count_map_dtype="uint16",
    )
    monkeypatch.delenv("GLASS_CUDA_HARDENED_SHARED_QUARTILE", raising=False)
    default_result = resident_stack.integrate_hardened_winsorized_sigma_timed(
        weights,
        2.2,
        2.2,
        min_samples=1,
        max_reject_fraction=1.0,
        count_map_dtype="uint16",
    )
    monkeypatch.setenv("GLASS_CUDA_HARDENED_SHARED_QUARTILE", "1")
    explicit_result = resident_stack.integrate_hardened_winsorized_sigma_timed(
        weights,
        2.2,
        2.2,
        min_samples=1,
        max_reject_fraction=1.0,
        count_map_dtype="uint16",
    )
    expected = weighted_integrate_stack(
        np.stack(frames, axis=0),
        weights=weights,
        rejection="winsorized_sigma",
        low_sigma=2.2,
        high_sigma=2.2,
        min_samples=1,
        max_reject_fraction=1.0,
    )

    rollback_profile = rollback_result[-1]["native_profile"]
    default_profile = default_result[-1]["native_profile"]
    explicit_profile = explicit_result[-1]["native_profile"]
    assert rollback_profile["shared_quartile_requested"] is False
    assert rollback_profile["shared_quartile_enabled"] is False
    assert rollback_profile["shared_quartile_reason"] == "environment_disabled"
    assert rollback_profile["shared_quartile_scratch_model"] == "per_thread_local_array"
    assert default_profile["shared_quartile_requested"] is True
    assert default_profile["shared_quartile_enabled"] is True
    assert default_profile["shared_quartile_reason"] == "default_enabled"
    assert default_profile["shared_quartile_env_present"] is False
    assert default_profile["shared_quartile_default_enabled"] is True
    assert default_profile["shared_quartile_policy_source"] == "default_enabled"
    assert explicit_profile["shared_quartile_enabled"] is True
    assert explicit_profile["shared_quartile_reason"] == "environment_enabled"
    assert explicit_profile["shared_quartile_env_present"] is True
    assert explicit_profile["shared_quartile_env_enabled"] is True
    assert default_profile["shared_quartile_scratch_model"] == (
        "sample_major_thread_interleaved_dynamic_shared"
    )
    assert default_profile["shared_quartile_threads_per_block"] == 64
    assert default_profile["shared_quartile_device_supported"] is True
    assert (
        default_profile["shared_quartile_device_max_dynamic_shared_bytes"]
        >= default_profile["shared_quartile_requested_dynamic_shared_bytes"]
    )
    assert default_profile["shared_quartile_dynamic_shared_bytes"] == 4 * 64 * 4
    assert default_profile["native_kernel_capacity_selector"] == "small_256_shared_quartile"
    assert default_profile["percentile_strategy"] == (
        "shared_strided_ascending_unique_quartile_quickselect"
    )
    assert default_profile["winsorized_accumulation_order"] == "frame_axis_input_order"
    for rollback_array, default_array, explicit_array, expected_array in zip(
        rollback_result[:5], default_result[:5], explicit_result[:5], expected, strict=True
    ):
        np.testing.assert_array_equal(default_array, rollback_array)
        np.testing.assert_array_equal(explicit_array, rollback_array)
        assert np.allclose(
            default_array.astype(np.float32),
            expected_array,
            rtol=1e-5,
            atol=1e-5,
            equal_nan=True,
        )


@pytest.mark.parametrize(
    ("active_count", "count_map_dtype", "download_mode"),
    [
        (2, "float32", "full"),
        (3, "uint16", "full"),
        (5, "uint16", "master_only"),
        (7, "float32", "full"),
        (8, "uint16", "full"),
        (193, "uint16", "full"),
        (256, "uint16", "full"),
    ],
)
def test_resident_stack_hardened_winsorized_sigma_shared_quartile_edge_matrix(
    monkeypatch,
    active_count,
    count_map_dtype,
    download_mode,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    frame_count = active_count + 1
    sample_index = np.arange(frame_count, dtype=np.float32)
    frames = np.empty((frame_count, 2, 4), dtype=np.float32)
    frames[:, 0, 0] = 3.0
    frames[:, 0, 1] = (sample_index % 7.0) - 3.0
    frames[:, 0, 2] = np.where((sample_index.astype(np.int32) & 1) == 0, 0.0, -0.0)
    frames[:, 0, 3] = 10.0 + sample_index * np.float32(0.125)
    frames[:, 1, 0] = np.where(sample_index == active_count - 1, 1000.0, 2.0)
    frames[:, 1, 1] = np.where(sample_index == 0, -1000.0, 2.0)
    frames[:, 1, 2] = (sample_index % 3.0) * np.float32(0.25)
    frames[:, 1, 3] = 5.0
    if frame_count >= 5:
        frames[1, 0, 3] = np.nan
        frames[-2, 1, 2] = np.nan

    weights = np.ones((frame_count,), dtype=np.float32)
    weights[-1] = 0.0
    frames[-1] = np.nan
    resident_stack = module.ResidentCalibratedStack(frame_count, 2, 4)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    monkeypatch.setenv("GLASS_CUDA_HARDENED_SHARED_QUARTILE", "0")
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN", raising=False)
    rollback_result = resident_stack.integrate_hardened_winsorized_sigma_timed(
        weights,
        2.3,
        2.1,
        min_samples=1,
        max_reject_fraction=1.0,
        count_map_dtype=count_map_dtype,
        download_mode=download_mode,
    )
    monkeypatch.delenv("GLASS_CUDA_HARDENED_SHARED_QUARTILE", raising=False)
    default_result = resident_stack.integrate_hardened_winsorized_sigma_timed(
        weights,
        2.3,
        2.1,
        min_samples=1,
        max_reject_fraction=1.0,
        count_map_dtype=count_map_dtype,
        download_mode=download_mode,
    )

    default_profile = default_result[-1]["native_profile"]
    assert default_profile["shared_quartile_enabled"] is True
    assert default_profile["shared_quartile_reason"] == "default_enabled"
    assert default_profile["shared_quartile_dynamic_shared_bytes"] == active_count * 64 * 4
    assert default_profile["hardened_kernel_threads_per_block"] == 64
    for rollback_array, default_array in zip(rollback_result[:5], default_result[:5], strict=True):
        if rollback_array is None:
            assert default_array is None
        else:
            np.testing.assert_array_equal(default_array, rollback_array)

    if download_mode == "full":
        expected = weighted_integrate_stack(
            frames,
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.3,
            high_sigma=2.1,
            min_samples=1,
            max_reject_fraction=1.0,
        )
        for default_array, expected_array in zip(default_result[:5], expected, strict=True):
            assert np.allclose(
                default_array.astype(np.float32),
                expected_array,
                rtol=1e-5,
                atol=1e-5,
                equal_nan=True,
            )


def test_resident_stack_hardened_winsorized_sigma_unit_weight_default_compacts_active_indices(
    monkeypatch,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN", raising=False)
    frames = [
        np.array([[5, 7], [11, 13]], dtype=np.float32),
        np.array([[5, 9], [11, 30]], dtype=np.float32),
        np.array([[6, 7], [11, 13]], dtype=np.float32),
    ]
    weights = np.array([1.0, 0.0, 1.0], dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.2,
            2.2,
            min_samples=1,
            max_reject_fraction=1.0,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(frames, axis=0),
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.2,
            high_sigma=2.2,
            min_samples=1,
            max_reject_fraction=1.0,
        )
    )

    assert timing["native_profile"]["unit_positive_weights_detected"] is True
    assert timing["native_profile"]["unit_positive_weights_fast_path"] is True
    assert timing["native_profile"]["unit_positive_active_index_requested"] is False
    assert timing["native_profile"]["unit_positive_active_index_default_enabled"] is True
    assert timing["native_profile"]["unit_positive_active_index_env_present"] is False
    assert (
        timing["native_profile"]["unit_positive_active_index_reason"]
        == "default_compacted_unit_positive_weight_indices"
    )
    assert timing["native_profile"].get("unit_positive_local_reuse_enabled", False) is False
    assert timing["native_profile"].get("unit_positive_selected_reuse_enabled", False) is False
    assert timing["native_profile"]["unit_positive_weight_mask_requested"] is False
    assert timing["native_profile"]["unit_positive_weight_mask_enabled"] is False
    assert (
        timing["native_profile"]["unit_positive_weight_mask_reason"]
        == "disabled_by_precedence"
    )
    assert (
        timing["native_profile"]["unit_positive_weight_mask_policy_source"]
        == "default_unit_positive_weight_mask_scan"
    )
    assert timing["native_profile"]["unit_positive_weight_mask_default_enabled"] is True
    assert timing["native_profile"]["unit_positive_weight_mask_bytes"] == 0
    assert timing["native_profile"]["unit_positive_active_frame_count"] == 2
    assert timing["native_profile"].get("unit_positive_weight_frame_count", 2) == 2
    assert (
        timing["native_profile"]["sample_reuse_strategy"]
        == "active_index_global_reread_unit_positive_weights"
    )
    assert timing["native_profile"]["native_weight_buffer_required"] is False
    assert timing["native_profile"]["native_weight_buffer_device_materialized"] is False
    assert timing["native_profile"]["native_weight_buffer_upload_skipped"] is True
    assert timing["native_profile"]["native_weight_buffer_uploaded_bytes"] == 0
    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_unit_weight_active_index_env_can_disable_default(
    monkeypatch,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    monkeypatch.setenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", "0")
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN", raising=False)
    frames = [
        np.array([[5, 7], [11, 13]], dtype=np.float32),
        np.array([[5, 9], [11, 30]], dtype=np.float32),
        np.array([[6, 7], [11, 13]], dtype=np.float32),
    ]
    weights = np.array([1.0, 0.0, 1.0], dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.2,
            2.2,
            min_samples=1,
            max_reject_fraction=1.0,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(frames, axis=0),
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.2,
            high_sigma=2.2,
            min_samples=1,
            max_reject_fraction=1.0,
        )
    )

    profile = timing["native_profile"]
    assert profile["unit_positive_weights_detected"] is True
    assert profile["unit_positive_weights_fast_path"] is False
    assert profile["unit_positive_active_index_requested"] is False
    assert profile["unit_positive_active_index_default_enabled"] is False
    assert profile["unit_positive_active_index_env_present"] is True
    assert profile["unit_positive_active_index_env_enabled"] is False
    assert profile["unit_positive_active_index_reason"] == "disabled_by_environment_value"
    assert profile["unit_positive_weight_mask_enabled"] is True
    assert profile["unit_positive_active_frame_count"] == 0
    assert profile["unit_positive_weight_frame_count"] == 2
    assert profile["sample_reuse_strategy"] == "frame_mask_global_reread_unit_positive_weights"
    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_unit_weight_mask_scan_matches_cpu(
    monkeypatch,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)
    monkeypatch.setenv("GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN", "1")
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_INDEX_SELECT_REUSE", raising=False)
    frames = [
        np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
        np.array([[80, 2, 3], [4, 5, 6]], dtype=np.float32),
        np.array([[1, 4, 3], [4, np.nan, 6]], dtype=np.float32),
        np.array([[1, 5, -30], [4, 5, 6]], dtype=np.float32),
        np.array([[2, 6, 3], [5, 5, 7]], dtype=np.float32),
    ]
    weights = np.array([1.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 3)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.2,
            2.2,
            min_samples=1,
            max_reject_fraction=1.0,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(frames, axis=0),
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.2,
            high_sigma=2.2,
            min_samples=1,
            max_reject_fraction=1.0,
        )
    )

    profile = timing["native_profile"]
    assert profile["unit_positive_weights_detected"] is True
    assert profile["unit_positive_weights_fast_path"] is False
    assert profile["unit_positive_weight_mask_requested"] is True
    assert profile["unit_positive_weight_mask_enabled"] is True
    assert profile["unit_positive_weight_mask_reason"] == "environment_enabled"
    assert profile["unit_positive_weight_mask_policy_source"] == "environment_enabled"
    assert profile["unit_positive_weight_mask_default_enabled"] is False
    assert profile["unit_positive_weight_mask_bytes"] == len(frames)
    assert profile["unit_positive_active_frame_count"] == 0
    assert profile["unit_positive_weight_frame_count"] == 4
    assert profile["sample_reuse_strategy"] == "frame_mask_global_reread_unit_positive_weights"
    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5, equal_nan=True)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5, equal_nan=True)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_unit_weight_index_select_reuse_matches_cpu(
    monkeypatch,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_SELECTED_REUSE", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN", raising=False)
    monkeypatch.setenv("GLASS_CUDA_UNIT_WEIGHT_INDEX_SELECT_REUSE", "1")
    frames = [
        np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
        np.array([[80, 2, 3], [4, 5, 6]], dtype=np.float32),
        np.array([[1, 4, 3], [4, np.nan, 6]], dtype=np.float32),
        np.array([[1, 5, -30], [4, 5, 6]], dtype=np.float32),
        np.array([[2, 6, 3], [5, 5, 7]], dtype=np.float32),
    ]
    weights = np.array([1.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 3)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.2,
            2.2,
            min_samples=1,
            max_reject_fraction=1.0,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(frames, axis=0),
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.2,
            high_sigma=2.2,
            min_samples=1,
            max_reject_fraction=1.0,
        )
    )

    profile = timing["native_profile"]
    assert profile["unit_positive_weights_detected"] is True
    assert profile["unit_positive_weight_mask_enabled"] is True
    assert profile["unit_positive_index_select_reuse_requested"] is True
    assert profile["unit_positive_index_select_reuse_enabled"] is True
    assert profile["unit_positive_index_select_reuse_reason"] == "environment_enabled"
    assert (
        profile["percentile_strategy"]
        == "indexed_quartile_quickselect_preserve_frame_axis_samples"
    )
    assert (
        profile["sample_reuse_strategy"]
        == "index_select_original_order_reuse_unit_positive_weights"
    )
    assert profile["native_weight_buffer_required"] is False
    assert profile["native_weight_buffer_device_materialized"] is False
    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5, equal_nan=True)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5, equal_nan=True)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_no_reject_initial_sum_matches_cpu(
    monkeypatch,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_INDEX_SELECT_REUSE", raising=False)
    frames = [
        np.array([[1, 20], [4, 10]], dtype=np.float32),
        np.array([[1, 21], [4, 10]], dtype=np.float32),
        np.array([[1, 22], [4, 10]], dtype=np.float32),
        np.array([[90, 23], [4, np.nan]], dtype=np.float32),
        np.array([[1, 24], [4, 10]], dtype=np.float32),
    ]
    weights = np.array([1.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            1.0,
            1.0,
            min_samples=1,
            max_reject_fraction=0.0,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(frames, axis=0),
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=1.0,
            high_sigma=1.0,
            min_samples=1,
            max_reject_fraction=0.0,
        )
    )

    profile = timing["native_profile"]
    assert profile["unit_positive_weights_fast_path"] is True
    assert profile["unit_positive_active_index_default_enabled"] is True
    assert profile["unit_positive_active_index_reason"] == "default_compacted_unit_positive_weight_indices"
    assert profile["unit_positive_active_frame_count"] == 4
    assert profile["unit_positive_weight_mask_enabled"] is False
    assert profile["sample_reuse_strategy"] == "active_index_global_reread_unit_positive_weights"
    assert profile["no_rejection_initial_accumulation_fast_path_enabled"] is True
    assert (
        profile["no_rejection_initial_accumulation_model"]
        == "reuse_first_frame_axis_sum_when_rejection_is_not_allowed"
    )
    assert profile["rejection_candidate_bounds_fast_path_enabled"] is True
    assert (
        profile["rejection_candidate_bounds_fast_path_model"]
        == "skip_rejection_count_scan_when_sample_min_max_within_final_thresholds"
    )
    assert (
        profile["rejection_candidate_bounds_fast_path_counter"]
        == "not_materialized_to_avoid_default_atomic_overhead"
    )
    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5, equal_nan=True)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5, equal_nan=True)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_unit_weight_mask_scan_auto_is_not_enabled(
    monkeypatch,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)
    monkeypatch.setenv("GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN", "auto")
    frames = [
        np.array([[5, 7], [11, 13]], dtype=np.float32),
        np.array([[5, 9], [11, 30]], dtype=np.float32),
        np.array([[6, 7], [11, 13]], dtype=np.float32),
    ]
    weights = np.array([1.0, 0.0, 1.0], dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.2,
            2.2,
            min_samples=1,
            max_reject_fraction=1.0,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(frames, axis=0),
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.2,
            high_sigma=2.2,
            min_samples=1,
            max_reject_fraction=1.0,
        )
    )

    profile = timing["native_profile"]
    assert profile["unit_positive_weights_detected"] is True
    assert profile["unit_positive_weight_mask_requested"] is False
    assert profile["unit_positive_weight_mask_enabled"] is False
    assert profile["unit_positive_weight_mask_reason"] == "ignored_unrecognized_env_value"
    assert profile["unit_positive_weight_mask_policy_source"] == "ignored_unrecognized_env_value"
    assert profile["unit_positive_weight_mask_default_enabled"] is False
    assert profile["unit_positive_weight_mask_bytes"] == 0
    assert profile["sample_reuse_strategy"] == "global_reread_weighted_samples"
    assert profile["native_weight_buffer_required"] is True
    assert profile["native_weight_buffer_device_materialized"] is True
    assert profile["native_weight_buffer_upload_skipped"] is False
    assert profile["native_weight_buffer_uploaded_bytes"] == len(frames) * 4
    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_unit_weight_mask_scan_can_be_disabled(
    monkeypatch,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)
    monkeypatch.setenv("GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN", "0")
    frames = [
        np.array([[5, 7], [11, 13]], dtype=np.float32),
        np.array([[5, 9], [11, 30]], dtype=np.float32),
        np.array([[6, 7], [11, 13]], dtype=np.float32),
    ]
    weights = np.array([1.0, 0.0, 1.0], dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.2,
            2.2,
            min_samples=1,
            max_reject_fraction=1.0,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(frames, axis=0),
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.2,
            high_sigma=2.2,
            min_samples=1,
            max_reject_fraction=1.0,
        )
    )

    profile = timing["native_profile"]
    assert profile["unit_positive_weights_detected"] is True
    assert profile["unit_positive_weight_mask_requested"] is False
    assert profile["unit_positive_weight_mask_enabled"] is False
    assert profile["unit_positive_weight_mask_reason"] == "environment_disabled"
    assert profile["unit_positive_weight_mask_policy_source"] == "environment_disabled"
    assert profile["unit_positive_weight_mask_default_enabled"] is False
    assert profile["unit_positive_weight_mask_bytes"] == 0
    assert profile["sample_reuse_strategy"] == "global_reread_weighted_samples"
    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_unit_weight_local_reuse_matches_cpu(
    monkeypatch,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", raising=False)
    monkeypatch.setenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", "1")
    frames = [
        np.array([[1, 2], [3, 4]], dtype=np.float32),
        np.array([[90, 2], [3, 4]], dtype=np.float32),
        np.array([[1, 3], [3, 40]], dtype=np.float32),
        np.array([[1, 4], [-25, 4]], dtype=np.float32),
        np.array([[2, 4], [3, 5]], dtype=np.float32),
    ]
    weights = np.array([1.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.2,
            2.2,
            min_samples=1,
            max_reject_fraction=1.0,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(frames, axis=0),
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.2,
            high_sigma=2.2,
            min_samples=1,
            max_reject_fraction=1.0,
        )
    )

    assert timing["native_profile"]["unit_positive_weights_detected"] is True
    assert timing["native_profile"]["unit_positive_weights_fast_path"] is False
    assert timing["native_profile"]["unit_positive_local_reuse_requested"] is True
    assert timing["native_profile"]["unit_positive_local_reuse_enabled"] is True
    assert timing["native_profile"]["unit_positive_weight_frame_count"] == 4
    assert (
        timing["native_profile"]["sample_reuse_strategy"]
        == "local_ordered_reuse_unit_positive_weights"
    )
    assert timing["native_profile"]["native_weight_buffer_required"] is True
    assert timing["native_profile"]["native_weight_buffer_device_materialized"] is True
    assert timing["native_profile"]["native_weight_buffer_upload_skipped"] is False
    assert timing["native_profile"]["native_weight_buffer_uploaded_bytes"] == len(frames) * 4
    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_unit_weight_selected_reuse_matches_cpu(
    monkeypatch,
):
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE", raising=False)
    monkeypatch.delenv("GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN", raising=False)
    monkeypatch.setenv("GLASS_CUDA_UNIT_WEIGHT_SELECTED_REUSE", "1")
    frames = [
        np.array([[1, 2], [3, 4]], dtype=np.float32),
        np.array([[90, 2], [3, 4]], dtype=np.float32),
        np.array([[1, 3], [3, 40]], dtype=np.float32),
        np.array([[1, 4], [-25, 4]], dtype=np.float32),
        np.array([[2, 4], [3, 5]], dtype=np.float32),
    ]
    weights = np.array([1.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.2,
            2.2,
            min_samples=1,
            max_reject_fraction=1.0,
            count_map_dtype="uint16",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(frames, axis=0),
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.2,
            high_sigma=2.2,
            min_samples=1,
            max_reject_fraction=1.0,
        )
    )

    profile = timing["native_profile"]
    assert profile["unit_positive_weights_detected"] is True
    assert profile["unit_positive_weight_mask_enabled"] is True
    assert profile["unit_positive_local_reuse_enabled"] is False
    assert profile["unit_positive_selected_reuse_requested"] is True
    assert profile["unit_positive_selected_reuse_enabled"] is True
    assert profile["unit_positive_selected_reuse_reason"] == "environment_enabled"
    assert profile["unit_positive_weight_frame_count"] == 4
    assert profile["sample_reuse_strategy"] == "selected_buffer_reuse_unit_positive_weights"
    assert profile["native_weight_buffer_required"] is False
    assert profile["native_weight_buffer_device_materialized"] is False
    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_compact_count_maps_match_float_maps():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    frames = [
        np.array([[1, 1], [10, 4]], dtype=np.float32),
        np.array([[1, 2], [10, 4]], dtype=np.float32),
        np.array([[1, 3], [10, 4]], dtype=np.float32),
        np.array([[12, 4], [10, 40]], dtype=np.float32),
    ]
    weights = np.array([1.0, 2.0, 1.0, 1.0], dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    float_result = resident_stack.integrate_hardened_winsorized_sigma_timed(
        weights,
        2.4,
        2.4,
        count_map_dtype="float32",
    )
    compact_result = resident_stack.integrate_hardened_winsorized_sigma_timed(
        weights,
        2.4,
        2.4,
        count_map_dtype="uint16",
    )
    float_master, float_weight, float_coverage, float_low, float_high, _ = float_result
    compact_master, compact_weight, compact_coverage, compact_low, compact_high, timing = (
        compact_result
    )

    assert compact_coverage.dtype == np.uint16
    assert compact_low.dtype == np.uint16
    assert compact_high.dtype == np.uint16
    assert timing["count_map_dtype_requested"] == "uint16"
    assert timing["count_map_dtype"] == "uint16"
    assert np.allclose(compact_master, float_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(compact_weight, float_weight, rtol=1e-5, atol=1e-5)
    assert np.allclose(compact_coverage.astype(np.float32), float_coverage, rtol=1e-5, atol=1e-5)
    assert np.allclose(compact_low.astype(np.float32), float_low, rtol=1e-5, atol=1e-5)
    assert np.allclose(compact_high.astype(np.float32), float_high, rtol=1e-5, atol=1e-5)


def test_resident_stack_hardened_winsorized_sigma_unit_weight_map_from_coverage():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    frames = [
        np.array([[1, 1], [10, 4]], dtype=np.float32),
        np.array([[1, 2], [10, 4]], dtype=np.float32),
        np.array([[1, 3], [10, 4]], dtype=np.float32),
        np.array([[12, 4], [10, 40]], dtype=np.float32),
    ]
    weights = np.ones((len(frames),), dtype=np.float32)
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.4,
            2.4,
            count_map_dtype="uint16",
            download_mode="full",
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(frames, axis=0),
            weights=weights,
            rejection="winsorized_sigma",
            low_sigma=2.4,
            high_sigma=2.4,
        )
    )

    profile = timing["native_profile"]
    assert profile["unit_positive_weights_detected"] is True
    assert profile["unit_positive_weight_map_from_coverage"] is True
    assert profile["weight_map_device_materialized"] is False
    assert profile["weight_map_download_source"] == "coverage_map_uint16_host_expand"
    assert profile["returned_arrays"] == 5
    assert profile["device_downloaded_arrays"] == 4
    assert profile["downloaded_arrays"] == 4
    assert profile["downloaded_bytes"] == 4 * (4 + 3 * 2)
    assert profile["host_synthesized_bytes"] == 4 * 4
    assert profile["hardened_kernel_threads_per_block"] == 256
    assert profile["device_download_s"] >= 0.0
    assert profile["weight_map_host_synthesis_s"] >= 0.0
    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_weight, rtol=0.0, atol=0.0)
    assert np.allclose(weight_map, coverage.astype(np.float32), rtol=0.0, atol=0.0)
    assert np.allclose(coverage.astype(np.float32), expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject.astype(np.float32), expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject.astype(np.float32), expected_high, rtol=0.0, atol=0.0)


def test_resident_stack_hardened_winsorized_sigma_master_only_matches_full_master():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    frames = [
        np.array([[1, 1], [10, 4]], dtype=np.float32),
        np.array([[1, 2], [10, 4]], dtype=np.float32),
        np.array([[1, 3], [10, 4]], dtype=np.float32),
        np.array([[12, 4], [10, 40]], dtype=np.float32),
    ]
    weights = np.array([1.0, 2.0, 1.0, 1.0], dtype=np.float32)
    full_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    master_only_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        full_stack.upload_calibrated_frame(index, frame)
        master_only_stack.upload_calibrated_frame(index, frame)

    full_master, full_weight, full_coverage, full_low, full_high, full_timing = (
        full_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.4,
            2.4,
            count_map_dtype="uint16",
            download_mode="full",
        )
    )
    master_only, weight_map, coverage, low_reject, high_reject, timing = (
        master_only_stack.integrate_hardened_winsorized_sigma_timed(
            weights,
            2.4,
            2.4,
            count_map_dtype="uint16",
            download_mode="master_only",
        )
    )

    assert np.allclose(master_only, full_master, rtol=1e-5, atol=1e-5)
    assert full_weight is not None
    assert full_coverage is not None
    assert full_low is not None
    assert full_high is not None
    assert full_timing["download_mode"] == "full"
    assert full_timing["native_profile"]["downloaded_arrays"] == 5
    assert weight_map is None
    assert coverage is None
    assert low_reject is None
    assert high_reject is None
    assert timing["download_mode"] == "master_only"
    assert timing["count_map_dtype"] == "uint16"
    assert timing["native_profile"]["download_mode"] == "master_only"
    assert timing["native_profile"]["diagnostic_maps_downloaded"] is False
    assert timing["native_profile"]["weight_map_downloaded"] is False
    assert timing["native_profile"]["downloaded_arrays"] == 1
    assert timing["native_profile"]["downloaded_bytes"] == 4 * 4


def test_resident_stack_hardened_winsorized_sigma_honors_rejection_guard():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack") or not hasattr(
        module.ResidentCalibratedStack, "integrate_hardened_winsorized_sigma"
    ):
        raise AssertionError(
            "ResidentCalibratedStack.integrate_hardened_winsorized_sigma is missing from glass_cuda"
        )

    frames = [np.ones((2, 2), dtype=np.float32) for _ in range(3)] + [
        np.ones((2, 2), dtype=np.float32) * 12
    ]
    resident_stack = module.ResidentCalibratedStack(len(frames), 2, 2)
    for index, frame in enumerate(frames):
        resident_stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, timing = (
        resident_stack.integrate_hardened_winsorized_sigma_timed(
            None,
            2.4,
            2.4,
            max_reject_fraction=0.05,
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(frames, axis=0),
            rejection="winsorized_sigma",
            low_sigma=2.4,
            high_sigma=2.4,
            max_reject_fraction=0.05,
        )
    )

    assert np.allclose(master, expected_master, rtol=1e-5, atol=1e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-5, atol=1e-5)
    assert np.allclose(coverage, expected_coverage, rtol=1e-5, atol=1e-5)
    assert np.allclose(low_reject, expected_low, rtol=1e-5, atol=1e-5)
    assert np.allclose(high_reject, expected_high, rtol=1e-5, atol=1e-5)
    assert timing["min_samples"] == 3
    assert timing["max_reject_fraction"] == 0.05
    assert timing["native_profile"]["rejection_guard_early_disallow_enabled"] is True
    assert timing["native_profile"]["rejection_guard_early_disallow_model"] == (
        "break_reject_count_when_fraction_or_min_samples_already_fails"
    )
    assert timing["native_profile"]["rejection_guard_no_reject_accumulation_branch_enabled"] is True
    assert timing["native_profile"]["rejection_guard_no_reject_accumulation_model"] == (
        "skip_threshold_checks_when_rejection_guard_disallows_or_no_candidates"
    )
    assert np.all(coverage == 4)
    assert np.sum(high_reject) == 0


def _expected_matrix_warped_sigma(
    module: object,
    frames: list[np.ndarray],
    matrices: np.ndarray,
    low_sigma: float,
    high_sigma: float,
    winsorize: bool,
    interpolation: str,
    weights: np.ndarray | None = None,
    clamping_threshold: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    warped_frames: list[np.ndarray] = []
    geometric: np.ndarray | None = None
    frame_weights = (
        np.ones((len(frames),), dtype=np.float32)
        if weights is None
        else np.asarray(weights, dtype=np.float32)
    )
    for frame, matrix, weight in zip(frames, matrices, frame_weights, strict=True):
        if interpolation == "lanczos3":
            warped, footprint = module.warp_matrix_lanczos3_f32(
                frame,
                matrix,
                np.nan,
                clamping_threshold,
            )
        else:
            warped, footprint = module.warp_matrix_bilinear_f32(frame, matrix, np.nan)
        warped_frames.append(warped)
        footprint_count = ((footprint > 0.5) & (weight > 0.0) & np.isfinite(weight)).astype(np.float32)
        geometric = footprint_count if geometric is None else geometric + footprint_count
    warped_stack = module.ResidentCalibratedStack(len(warped_frames), *warped_frames[0].shape)
    for index, warped in enumerate(warped_frames):
        warped_stack.upload_calibrated_frame(index, warped)
    master, weight_map, coverage, low_reject, high_reject = warped_stack.integrate_sigma_clip(
        frame_weights,
        low_sigma,
        high_sigma,
        winsorize,
    )
    return (
        master,
        weight_map,
        coverage,
        low_reject,
        high_reject,
        np.zeros_like(master) if geometric is None else geometric,
    )


def test_resident_stack_fused_matrix_warped_sigma_bilinear_matches_warp_then_integrate():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")

    yy, xx = np.indices((16, 18), dtype=np.float32)
    base = (10.0 + xx * 0.7 + yy * 0.2).astype(np.float32)
    frames = [
        base,
        base + 1.0,
        base + 2.0,
        base + 80.0,
    ]
    matrices = np.stack(
        [
            _matrix_translation(0.0, 0.0),
            _matrix_translation(0.5, -0.25),
            _matrix_translation(-1.0, 0.75),
            _matrix_translation(0.25, 0.5),
        ],
        axis=0,
    )
    weights = np.ones((len(frames),), dtype=np.float32)
    stack = module.ResidentCalibratedStack(len(frames), 16, 18)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, geometric, timing = (
        stack.integrate_matrix_warped_sigma_clip(
            matrices,
            weights,
            interpolation="bilinear",
            low_sigma=1.0,
            high_sigma=1.0,
            winsorize=False,
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high, expected_geometric = (
        _expected_matrix_warped_sigma(
            module,
            frames,
            matrices,
            1.0,
            1.0,
            False,
            "bilinear",
            weights,
        )
    )
    unwarped_master, _ = stack.integrate_mean(weights)

    assert timing["timing_model"] == "native_fused_matrix_warp_sigma_clip_one_sync"
    assert timing["interpolation"] == "bilinear"
    assert timing["rejection"] == "sigma_clip"
    assert timing["winsorize"] is False
    assert timing["avoids_stack_scatter"] is True
    assert timing["modifies_resident_stack"] is False
    assert timing["output_bytes"] == 16 * 18 * 4 * 6
    assert np.max(high_reject) > 0.0
    assert np.allclose(master, expected_master, rtol=3e-5, atol=3e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-6, atol=1e-6)
    assert np.allclose(coverage, expected_coverage, rtol=1e-6, atol=1e-6)
    assert np.allclose(low_reject, expected_low, rtol=1e-6, atol=1e-6)
    assert np.allclose(high_reject, expected_high, rtol=1e-6, atol=1e-6)
    assert np.allclose(geometric, expected_geometric, rtol=1e-6, atol=1e-6)
    assert not np.allclose(master, unwarped_master)


def test_resident_stack_fused_matrix_warped_winsorized_lanczos3_matches_warp_then_integrate():
    module = cuda_module_or_skip()
    if not hasattr(module, "ResidentCalibratedStack"):
        raise AssertionError("ResidentCalibratedStack is missing from glass_cuda")

    yy, xx = np.indices((22, 24), dtype=np.float32)
    base = (25.0 + np.sin(xx * 0.15) * 2.0 + yy * 0.3).astype(np.float32)
    frames = [
        base,
        base + 0.5,
        base - 0.75,
        base + 60.0,
    ]
    matrices = np.stack(
        [
            _matrix_translation(0.0, 0.0),
            _matrix_translation(0.3, -0.2),
            _matrix_translation(-0.4, 0.35),
            _matrix_translation(0.2, 0.25),
        ],
        axis=0,
    )
    weights = np.ones((len(frames),), dtype=np.float32)
    stack = module.ResidentCalibratedStack(len(frames), 22, 24)
    for index, frame in enumerate(frames):
        stack.upload_calibrated_frame(index, frame)

    master, weight_map, coverage, low_reject, high_reject, geometric, timing = (
        stack.integrate_matrix_warped_sigma_clip(
            matrices,
            weights,
            interpolation="lanczos3",
            clamping_threshold=0.3,
            low_sigma=1.0,
            high_sigma=1.0,
            winsorize=True,
        )
    )
    expected_master, expected_weight, expected_coverage, expected_low, expected_high, expected_geometric = (
        _expected_matrix_warped_sigma(
            module,
            frames,
            matrices,
            1.0,
            1.0,
            True,
            "lanczos3",
            weights,
            clamping_threshold=0.3,
        )
    )

    assert timing["interpolation"] == "lanczos3"
    assert timing["rejection"] == "winsorized_sigma"
    assert timing["winsorize"] is True
    assert timing["inverse_batch_bytes"] == len(frames) * 9 * 4
    assert np.max(high_reject) > 0.0
    assert np.allclose(master, expected_master, rtol=3e-5, atol=3e-5)
    assert np.allclose(weight_map, expected_weight, rtol=1e-6, atol=1e-6)
    assert np.allclose(coverage, expected_coverage, rtol=1e-6, atol=1e-6)
    assert np.allclose(low_reject, expected_low, rtol=1e-6, atol=1e-6)
    assert np.allclose(high_reject, expected_high, rtol=1e-6, atol=1e-6)
    assert np.allclose(geometric, expected_geometric, rtol=1e-6, atol=1e-6)
