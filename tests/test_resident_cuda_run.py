from __future__ import annotations

import os
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from astropy.io import fits

from glass.cli import _resident_source_dq_cache_preflight, main
from glass.cpu.integration import weighted_integrate_stack
from glass.engine.contracts import (
    CombinePolicy,
    DQFlag,
    DQMask,
    OutputMapPolicy,
    RejectionPolicy,
    StackRequest,
)
from glass.engine.rejection import RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT
from glass.engine.stack_engine import CPUStackEngine
from glass.io.fits_io import read_fits_data, write_fits_data
from glass.io.json_io import read_json, write_json
from glass.report.pipeline_contract import build_pipeline_contract_audit
from glass.report.resident_result_contract import build_resident_output_contract
from glass.engine.resident_cuda import (
    _apply_resident_registration_matrix_batch,
    _LightPrefetcher,
    build_resident_memory_admission,
    _load_frame_weight_proposal,
    _load_tile_local_policy_replay,
    _matches_any_token,
    _memory_estimate,
    _resident_dq_coverage_provenance,
    _resident_dq_map,
    _resident_dq_map_python,
    _resident_catalog_signature,
    _resident_descriptor_signature,
    _resident_fit_signature,
    _integrate_resident_hardened_winsorized_with_cpu_stack_engine,
    _resident_output_map_selection,
    _resolve_resident_rejection_max_fraction,
    _resident_source_dq_calibration_artifact_candidates,
    _resident_refine_catalog_centroids_from_stack,
    _resident_registration_motion_weighting,
    _resident_triangle_agreement_policy,
    _resident_triangle_agreement_quality,
    _resident_triangle_determinism_summary,
    _resident_triangle_translation_refine,
    _resident_similarity_frame_dispatch,
    _resident_winsorized_contract_with_active_count,
    _resident_winsorized_runtime_contract,
    _validate_resident_result_contract_payload,
    _select_star_core_preselected_seed_indices,
    _select_star_guarded_seed,
    _tile_local_policy_application_arrays,
    _validate_resident_winsorized_runtime_contract,
    run_resident_calibration_integration,
)
from glass.cpu.registration import translation_matrix
from tests.conftest import cuda_module_or_skip


def test_resident_result_contract_payload_validation_accepts_passed() -> None:
    _validate_resident_result_contract_payload({"passed": True})


def test_resident_result_contract_payload_validation_raises_failed_checks() -> None:
    with pytest.raises(RuntimeError, match="H:required_maps_exist"):
        _validate_resident_result_contract_payload(
            {
                "passed": False,
                "outputs": [
                    {
                        "index": 0,
                        "filter": "H",
                        "status": "failed",
                        "checks": [
                            {"name": "required_maps_exist", "passed": False},
                            {"name": "dq_summary_matches_provenance", "passed": True},
                        ],
                    }
                ],
            }
        )


def test_resident_result_contract_payload_validation_allows_admission_only_failure() -> None:
    _validate_resident_result_contract_payload(
        {
            "passed": False,
            "checks": [
                {"name": "resident_outputs_pass_contract", "passed": False},
            ],
            "outputs": [
                {
                    "index": 0,
                    "filter": "H",
                    "status": "failed",
                    "checks": [
                        {"name": "active_frame_count_not_degenerate", "passed": False},
                    ],
                }
            ],
        }
    )


def _resident_contract_map_output(tmp_path: Path, *, sample_closure: dict | None = None) -> dict:
    integration = tmp_path / "integration"
    integration.mkdir()
    paths = {
        "master_path": integration / "resident_master_H.fits",
        "weight_map_path": integration / "resident_weight_map_H.fits",
        "coverage_map_path": integration / "resident_coverage_map_H.fits",
        "dq_map_path": integration / "resident_dq_map_H.fits",
    }
    for path in paths.values():
        path.write_bytes(b"placeholder")
    dq_provenance_summary = {
        "source_schema": "resident_dq_coverage_provenance",
        "engine": "cuda_resident_stack",
        "stage": "integration",
        "active_frame_count": 2,
        "source_terms": ["post_rejection_coverage", "geometric_warp_coverage"],
        "output_dq_summary": {"valid": 4},
    }
    if sample_closure is not None:
        dq_provenance_summary["sample_accounting_closure"] = sample_closure
    return {
        "filter": "H",
        "backend": "cuda_resident_stack",
        "memory_mode": "resident",
        "rejection": "none",
        "frame_count": 2,
        "dq_summary": {"valid": 4},
        "dq_coverage_provenance": {
            "available": True,
            "active_frame_count": 2,
            "geometric_frame_count_matches_active": True,
        },
        "dq_provenance_summary": dq_provenance_summary,
        "output_map_policy": {
            "available": ["master", "weight", "coverage", "dq"],
            "skipped": [],
        },
        **{key: str(path) for key, path in paths.items()},
    }


def test_resident_result_contract_requires_sample_closure_for_resident_dq_maps(tmp_path: Path):
    output = _resident_contract_map_output(tmp_path)

    contract = build_resident_output_contract(output, run_root=tmp_path, parent_rejection="none")
    checks = {item["name"]: item for item in contract["checks"]}
    sample_closure = contract["sample_accounting_closure"]

    assert contract["passed"] is False
    assert checks["sample_accounting_closure_valid"]["passed"] is False
    assert sample_closure["present"] is False
    assert sample_closure["required"] is True
    assert sample_closure["required_policy"]["reason"] == (
        "resident_dq_or_count_maps_require_sample_accounting_closure"
    )
    assert sample_closure["required_policy"]["required_maps"] == ["dq", "coverage"]


def test_resident_result_contract_accepts_missing_sample_closure_for_master_only_surface(
    tmp_path: Path,
):
    master = tmp_path / "resident_master_H.fits"
    master.write_bytes(b"placeholder")
    output = {
        "filter": "H",
        "backend": "cuda_resident_stack",
        "memory_mode": "resident",
        "rejection": "none",
        "frame_count": 2,
        "master_path": str(master),
        "output_map_policy": {"available": ["master"], "skipped": []},
        "dq_provenance_summary": {
            "source_schema": "resident_dq_coverage_provenance",
            "engine": "cuda_resident_stack",
            "stage": "integration",
            "active_frame_count": 2,
            "source_terms": [],
        },
    }

    contract = build_resident_output_contract(output, run_root=tmp_path, parent_rejection="none")
    sample_closure = contract["sample_accounting_closure"]
    checks = {item["name"]: item for item in contract["checks"]}

    assert checks["sample_accounting_closure_valid"]["passed"] is True
    assert sample_closure["present"] is False
    assert sample_closure["required"] is False
    assert sample_closure["required_policy"]["reason"] == "no_resident_dq_or_count_maps_required"


def test_pipeline_contract_requires_sample_closure_for_resident_dq_maps(tmp_path: Path):
    output = _resident_contract_map_output(tmp_path)
    write_json(
        tmp_path / "integration_results.json",
        {
            "rejection": "none",
            "outputs": [output],
            "engine_policy": {"default_engine": "stack_engine_cpu"},
        },
    )

    contract = build_pipeline_contract_audit(tmp_path)
    checks = {item["name"]: item for item in contract["checks"]}
    sample_check = checks["integration_sample_accounting_closure"]
    row = contract["integration"]["outputs"][0]["sample_accounting_closure"]

    assert sample_check["passed"] is False
    assert sample_check["evidence"]["required_count"] == 1
    assert sample_check["evidence"]["present_count"] == 0
    assert sample_check["evidence"]["failed"][0]["required"] is True
    assert row["required"] is True
    assert row["passed"] is False
    assert row["required_policy"]["reason"] == (
        "resident_dq_or_count_maps_require_sample_accounting_closure"
    )


def test_light_prefetcher_counts_pinned_ring_inflight_slots(monkeypatch) -> None:
    class FakeCuda:
        @staticmethod
        def host_pinned_empty_u8(byte_count: int) -> np.ndarray:
            return np.empty(byte_count, dtype=np.uint8)

    def fake_read_light_timed(
        path: str,
        slot: np.ndarray | None = None,
        fits_read_mode: str = "astropy",
        fits_spec: object | None = None,
    ):
        assert slot is not None
        slot[:] = int(Path(path).stem)
        return slot, {
            "total": 0.0,
            "fits_open": 0.0,
            "fits_materialize_decode": 0.0,
            "fits_reader_backend": "fake",
        }

    monkeypatch.setattr("glass.engine.resident_cuda._cuda_module_required", lambda: FakeCuda)
    monkeypatch.setattr("glass.engine.resident_cuda._read_light_timed", fake_read_light_timed)

    frames = [{"path": f"{index}.fits"} for index in range(3)]
    with _LightPrefetcher(
        frames,
        depth=2,
        workers=1,
        pinned_ring=True,
        height=1,
        width=1,
        release_refill_mode="immediate",
        fits_read_mode="native_u16_gpu",
    ) as prefetcher:
        assert prefetcher.fill_submit_count == 2
        prefetcher.result(0)

        prefetcher._fill()

        assert prefetcher.fill_blocked_no_slot_count == 0
        assert prefetcher.fill_submit_count == 2

        prefetcher.release_many([0])

        assert prefetcher.fill_submit_count == 3


def test_light_prefetcher_ready_index_selects_completed_candidate(monkeypatch) -> None:
    release_slow = Event()

    def fake_read_light_timed(
        path: str,
        slot: np.ndarray | None = None,
        fits_read_mode: str = "astropy",
        fits_spec: object | None = None,
    ):
        index = int(Path(path).stem)
        if index == 0:
            assert release_slow.wait(timeout=5.0)
        return np.asarray([index], dtype=np.float32), {
            "total": 0.0,
            "fits_open": 0.0,
            "fits_materialize_decode": 0.0,
            "fits_reader_backend": "fake",
        }

    monkeypatch.setattr("glass.engine.resident_cuda._read_light_timed", fake_read_light_timed)

    frames = [{"path": f"{index}.fits"} for index in range(2)]
    with _LightPrefetcher(frames, depth=2, workers=2) as prefetcher:
        assert prefetcher.ready_index({0, 1}) == 1
        assert prefetcher.ready_queue_callback_count >= 1
        assert prefetcher.ready_candidate_probe_mode == "ready_set_intersection"
        assert prefetcher.ready_index_candidate_set_reuse_count == 1
        data, _profile, _wait_s = prefetcher.result(1)
        assert data.tolist() == [1.0]

        release_slow.set()
        data, _profile, _wait_s = prefetcher.result(0)
        assert data.tolist() == [0.0]


def test_light_prefetcher_ready_indices_batch_selects_multiple_completed_candidates(monkeypatch) -> None:
    release_slow = Event()

    def fake_read_light_timed(
        path: str,
        slot: np.ndarray | None = None,
        fits_read_mode: str = "astropy",
        fits_spec: object | None = None,
    ):
        index = int(Path(path).stem)
        if index == 0:
            assert release_slow.wait(timeout=5.0)
        return np.asarray([index], dtype=np.float32), {
            "total": 0.0,
            "fits_open": 0.0,
            "fits_materialize_decode": 0.0,
            "fits_reader_backend": "fake",
        }

    monkeypatch.setattr("glass.engine.resident_cuda._read_light_timed", fake_read_light_timed)

    frames = [{"path": f"{index}.fits"} for index in range(4)]
    with _LightPrefetcher(frames, depth=4, workers=4) as prefetcher:
        selected = prefetcher.ready_indices_batch([0, 1, 2, 3], 2)
        assert len(selected) == 2
        assert 0 not in selected
        assert set(selected).issubset({1, 2, 3})
        assert prefetcher.ready_candidate_probe_mode == "ready_set_intersection"
        assert prefetcher.ready_batch_select_count == 1
        assert prefetcher.ready_batch_selected_count == 2

        for expected in selected:
            data, _profile, _wait_s = prefetcher.result(expected)
            assert data.tolist() == [float(expected)]

        release_slow.set()
        for expected in sorted({0, 1, 2, 3}.difference(selected)):
            data, _profile, _wait_s = prefetcher.result(expected)
            assert data.tolist() == [float(expected)]


def test_resident_memory_estimate_includes_chunked_warp_workspace() -> None:
    frame_bytes = 72 * 80 * 4
    base_peak_bytes = (2 + 1 + 3 + 2) * frame_bytes + 2 * 4
    workspace_bytes = frame_bytes + (72 * 80) + 9 * 4 + 8

    memory = _memory_estimate(
        2,
        72,
        80,
        resident_registration="similarity_cuda_triangle",
        resident_warp_batch_dispatch="chunked",
        chunked_warp_frame_count=1,
        observed_chunked_warp_chunk_frames=1,
        observed_chunked_warp_workspace_bytes=workspace_bytes,
        observed_chunked_warp_output_bytes=frame_bytes,
        observed_chunked_warp_coverage_bytes=72 * 80,
        observed_chunked_warp_inverse_bytes=9 * 4,
    )

    assert memory["estimated_peak_without_chunked_warp_bytes"] == base_peak_bytes
    assert memory["chunked_warp_planned_capacity_frames"] == 1
    assert memory["chunked_warp_planned_workspace_bytes"] == workspace_bytes
    assert memory["chunked_warp_observed_workspace_bytes"] == workspace_bytes
    assert memory["estimated_peak_includes_chunked_warp_workspace"] is True
    assert memory["estimated_peak_bytes"] == base_peak_bytes + workspace_bytes


def test_resident_memory_estimate_counts_full_chunk_metadata_workspace() -> None:
    frame_bytes = 10 * 12 * 4
    base_peak_bytes = (6 + 1 + 3 + 2) * frame_bytes + 6 * 4
    workspace_bytes = 2 * frame_bytes + 2 * (10 * 12) + 5 * 9 * 4 + 5 * 8

    memory = _memory_estimate(
        6,
        10,
        12,
        resident_registration="similarity_cuda_triangle",
        resident_warp_batch_dispatch="chunked",
        chunked_warp_frame_count=5,
        chunked_warp_capacity_frames=2,
    )

    assert memory["estimated_peak_without_chunked_warp_bytes"] == base_peak_bytes
    assert memory["chunked_warp_planned_frame_count"] == 5
    assert memory["chunked_warp_planned_capacity_frames"] == 2
    assert memory["chunked_warp_planned_output_bytes"] == 2 * frame_bytes
    assert memory["chunked_warp_planned_coverage_bytes"] == 2 * (10 * 12)
    assert memory["chunked_warp_planned_inverse_bytes"] == 5 * 9 * 4
    assert memory["chunked_warp_planned_index_bytes"] == 5 * 8
    assert memory["chunked_warp_planned_workspace_bytes"] == workspace_bytes
    assert memory["estimated_peak_bytes"] == base_peak_bytes + workspace_bytes


def test_resident_memory_admission_recommends_reduced_chunk_capacity() -> None:
    frames = [
        {"id": f"L{index:03d}", "frame_type": "light", "filter": "H", "height": 72, "width": 80}
        for index in range(10)
    ]
    full = build_resident_memory_admission(
        {"frames": frames},
        resident_registration="similarity_cuda_triangle",
        resident_warp_batch_dispatch="chunked",
        vram_budget_gb=1.0,
    )
    capacity4 = next(
        item
        for item in full["peak_group"]["capacity_options"]
        if item["chunked_warp_capacity_frames"] == 4
    )
    admission = build_resident_memory_admission(
        {"frames": frames},
        resident_registration="similarity_cuda_triangle",
        resident_warp_batch_dispatch="chunked",
        vram_budget_gb=float(capacity4["estimated_peak_bytes"] + 1024) / (1024**3),
    )

    assert admission["passed"] is True
    assert admission["blocking"] is False
    assert admission["status"] == "passed_reduced_chunk"
    assert admission["recommended_action"] == "resident_reduced_chunk_capacity"
    assert admission["recommended_chunk_capacity_frames"] == 4
    assert admission["selected_chunk_capacity_frames"] == 4
    assert admission["selected_warp_batch_dispatch"] == "chunked"
    assert admission["selected_estimated_peak_bytes"] == capacity4["estimated_peak_bytes"]
    assert admission["selected_fits_budget"] is True
    assert admission["preferred_fits_budget"] is False
    assert admission["peak_group"]["preferred_chunk_capacity_frames"] == 8
    assert admission["peak_group"]["planned_warp_frame_count"] == 9
    assert any(
        "passed to native chunked matrix-warp dispatch" in limitation
        for limitation in admission["limitations"]
    )
    assert not any("allocator-driven" in limitation for limitation in admission["limitations"])


def test_resident_memory_admission_accepts_explicit_chunk_capacity() -> None:
    frames = [
        {"id": f"L{index:03d}", "frame_type": "light", "filter": "H", "height": 72, "width": 80}
        for index in range(20)
    ]

    admission = build_resident_memory_admission(
        {"frames": frames},
        resident_registration="similarity_cuda_triangle",
        resident_warp_batch_dispatch="chunked",
        resident_warp_chunk_capacity_frames=16,
        vram_budget_gb=1.0,
    )

    assert admission["passed"] is True
    assert admission["blocking"] is False
    assert admission["recommended_action"] == "resident_full_frame"
    assert admission["selected_chunk_capacity_frames"] == 16
    assert admission["selected_chunk_capacity_source"] == "explicit"
    assert admission["selected_warp_batch_dispatch"] == "chunked"
    assert admission["peak_group"]["planned_warp_frame_count"] == 19
    assert admission["peak_group"]["preferred_chunk_capacity_frames"] == 16
    assert admission["peak_group"]["preferred_chunk_capacity_source"] == "explicit"
    assert admission["peak_group"]["requested_chunk_capacity_frames"] == 16
    assert [
        item["chunked_warp_capacity_frames"]
        for item in admission["peak_group"]["capacity_options"]
    ] == [16, 8, 4, 2, 1, 0]


def test_resident_memory_admission_accepts_pipelined_dispatch() -> None:
    frames = [
        {"id": f"L{index:03d}", "frame_type": "light", "filter": "H", "height": 72, "width": 80}
        for index in range(12)
    ]

    admission = build_resident_memory_admission(
        {"frames": frames},
        resident_registration="similarity_cuda_triangle",
        resident_warp_batch_dispatch="pipelined",
        resident_warp_chunk_capacity_frames=8,
        vram_budget_gb=1.0,
    )

    assert admission["passed"] is True
    assert admission["requested_warp_batch_dispatch"] == "pipelined"
    assert admission["selected_warp_batch_dispatch"] == "pipelined"
    assert admission["selected_chunk_capacity_frames"] == 8
    assert admission["peak_group"]["planned_warp_frame_count"] == 11
    assert admission["peak_group"]["chunked_warp_planned_workspace_bytes"] > 0


def test_resident_run_rejects_pipelined_dispatch_with_audit_maps(tmp_path: Path) -> None:
    plan = tmp_path / "processing_plan.json"
    write_json(plan, {"frames": [], "light_plans": [], "executable": True})

    with pytest.raises(ValueError, match="resident_output_maps=minimal"):
        run_resident_calibration_integration(
            plan,
            tmp_path / "run",
            resident_registration="similarity_cuda_triangle",
            resident_warp_batch_dispatch="pipelined",
            resident_output_maps="audit",
        )


def test_resident_memory_admission_counts_stem_excludes() -> None:
    frames = [
        {
            "id": "F000160",
            "frame_type": "light",
            "filter": "H",
            "height": 72,
            "width": 80,
            "path": r"C:\data\LIGHT_H_0100.fits",
        },
        {
            "id": "F000161",
            "frame_type": "light",
            "filter": "H",
            "height": 72,
            "width": 80,
            "path": r"C:\data\LIGHT_H_0101.fits",
        },
        {
            "id": "F000162",
            "frame_type": "light",
            "filter": "H",
            "height": 72,
            "width": 80,
            "path": r"C:\data\LIGHT_H_0102.fits",
        },
    ]

    admission = build_resident_memory_admission(
        {"frames": frames},
        resident_registration="similarity_cuda_triangle",
        resident_warp_batch_dispatch="chunked",
        exclude_frame_ids=["LIGHT_H_0100"],
        vram_budget_gb=1.0,
    )

    assert admission["peak_group"]["frame_count"] == 3
    assert admission["peak_group"]["planned_active_frame_count"] == 2
    assert admission["peak_group"]["planned_warp_frame_count"] == 1


def test_resident_memory_admission_auto_fused_skips_registered_stack_workspace() -> None:
    frames = [
        {"id": f"L{index:03d}", "frame_type": "light", "filter": "H", "height": 72, "width": 80}
        for index in range(10)
    ]
    stack = build_resident_memory_admission(
        {"frames": frames},
        resident_registration="similarity_cuda_triangle",
        resident_warp_batch_dispatch="chunked",
        resident_integration_dispatch="stack",
        resident_warp_interpolation="bilinear",
        local_normalization="off",
        integration_rejection="none",
        vram_budget_gb=1.0,
    )
    fused = build_resident_memory_admission(
        {"frames": frames},
        resident_registration="similarity_cuda_triangle",
        resident_warp_batch_dispatch="chunked",
        resident_integration_dispatch="auto",
        resident_warp_interpolation="bilinear",
        local_normalization="off",
        integration_rejection="none",
        vram_budget_gb=1.0,
    )

    assert fused["resident_integration_dispatch_requested"] == "auto"
    assert fused["resident_integration_dispatch_effective"] == "fused_matrix"
    assert fused["resident_integration_dispatch_reason"] == "auto_fused_bilinear_matrix_route"
    assert fused["fused_matrix_admission"] is True
    assert fused["peak_group"]["fused_matrix_admission"] is True
    assert fused["peak_group"]["planned_warp_frame_count"] == 0
    assert fused["peak_group"]["preferred_chunk_capacity_frames"] == 0
    assert fused["peak_group"]["chunked_warp_planned_workspace_bytes"] == 0
    assert fused["peak_group"]["estimated_peak_includes_chunked_warp_workspace"] is False
    assert fused["estimated_peak_bytes"] == fused["peak_group"]["estimated_peak_without_chunked_warp_bytes"]
    assert stack["peak_group"]["planned_warp_frame_count"] == 9
    assert stack["peak_group"]["chunked_warp_planned_workspace_bytes"] > 0
    assert fused["estimated_peak_bytes"] < stack["estimated_peak_bytes"]


def test_resident_memory_admission_auto_lanczos_keeps_stack_workspace() -> None:
    frames = [
        {"id": f"L{index:03d}", "frame_type": "light", "filter": "H", "height": 72, "width": 80}
        for index in range(10)
    ]

    admission = build_resident_memory_admission(
        {"frames": frames},
        resident_registration="similarity_cuda_triangle",
        resident_warp_batch_dispatch="chunked",
        resident_integration_dispatch="auto",
        resident_warp_interpolation="lanczos3",
        local_normalization="off",
        integration_rejection="none",
        vram_budget_gb=1.0,
    )

    assert admission["resident_integration_dispatch_requested"] == "auto"
    assert admission["resident_integration_dispatch_effective"] == "stack"
    assert admission["resident_integration_dispatch_reason"] == "auto_stack_non_bilinear_matrix_route"
    assert admission["fused_matrix_admission"] is False
    assert admission["peak_group"]["planned_warp_frame_count"] == 9
    assert admission["peak_group"]["chunked_warp_planned_workspace_bytes"] > 0
    assert admission["peak_group"]["estimated_peak_includes_chunked_warp_workspace"] is True


def test_resident_memory_admission_blocks_explicit_budget() -> None:
    frames = [
        {"id": f"L{index:03d}", "frame_type": "light", "filter": "H", "height": 72, "width": 80}
        for index in range(2)
    ]

    admission = build_resident_memory_admission(
        {"frames": frames},
        resident_registration="similarity_cuda_triangle",
        resident_warp_batch_dispatch="chunked",
        vram_budget_gb=0.000001,
    )

    assert admission["passed"] is False
    assert admission["blocking"] is True
    assert admission["status"] == "failed"
    assert admission["reason"] == "estimated_peak_exceeds_explicit_vram_budget"
    assert admission["recommended_action"] in {
        "resident_reduced_chunk_capacity",
        "resident_loop_dispatch_or_tile_fallback",
        "tile_fallback",
    }


def _write_test_frame(path: Path, frame_type: str, data: np.ndarray, exposure: float = 60.0) -> None:
    header = fits.Header()
    header["IMAGETYP"] = frame_type
    header["FILTER"] = "H"
    header["EXPTIME"] = exposure
    header["GAIN"] = 100.0
    header["OFFSET"] = 20.0
    header["CCD-TEMP"] = -10.0
    header["XBINNING"] = 1
    header["YBINNING"] = 1
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), header=header).writeto(path)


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


def test_resident_registration_matrix_batch_keeps_translation_matrices_batched() -> None:
    class FakeStack:
        def __init__(self) -> None:
            self.calls: list[tuple[str, object]] = []

        def apply_matrix_lanczos3_frames(
            self,
            indices: list[int],
            matrices: np.ndarray,
            fill: float,
            clamping_threshold: float,
            dispatch: str = "loop",
            track_coverage: bool = True,
        ) -> dict[str, object]:
            self.calls.append(
                ("batch", (indices, matrices.copy(), fill, clamping_threshold, dispatch, track_coverage))
            )
            return {
                "frame_count": len(indices),
                "fallback_frame_count": 0,
                "timing_model": "fake_batch_one_sync",
                "inverse_upload_mode": "fake_device_batch",
                "track_coverage": track_coverage,
                "total_s": 0.01,
            }

        def apply_matrix_lanczos3_frame(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("translation-like matrices should not bypass native batch warp")

        def apply_translation_bilinear_frame(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("translation-like matrices should not use per-frame translation when batch is available")

    stack = FakeStack()
    models, timing = _apply_resident_registration_matrix_batch(
        stack,
        [
            (1, translation_matrix(2.5, -1.25)),
            (2, translation_matrix(-0.5, 3.0)),
        ],
        interpolation="lanczos3",
        clamping_threshold=0.3,
    )

    assert models == ["matrix_lanczos3_batch", "matrix_lanczos3_batch"]
    assert timing["batched"] is True
    assert timing["frame_count"] == 2
    assert timing["fallback_frame_count"] == 0
    assert len(stack.calls) == 1
    indices, matrices, fill, clamping_threshold, dispatch, track_coverage = stack.calls[0][1]
    assert indices == [1, 2]
    assert matrices.shape == (2, 3, 3)
    assert np.isnan(fill)
    assert clamping_threshold == pytest.approx(0.3)
    assert dispatch == "loop"
    assert track_coverage is True


def test_resident_registration_matrix_batch_bypasses_identity_matrices() -> None:
    class FakeStack:
        def __init__(self) -> None:
            self.calls: list[tuple[list[int], np.ndarray]] = []

        def apply_matrix_lanczos3_frames(
            self,
            indices: list[int],
            matrices: np.ndarray,
            fill: float,
            clamping_threshold: float,
            dispatch: str = "loop",
            track_coverage: bool = True,
        ) -> dict[str, object]:
            self.calls.append((list(indices), matrices.copy()))
            assert indices == [11, 13]
            assert matrices.shape == (2, 3, 3)
            assert np.isnan(fill)
            assert clamping_threshold == pytest.approx(-1.0)
            assert dispatch == "chunked"
            assert track_coverage is True
            return {
                "batched": True,
                "frame_count": len(indices),
                "fallback_frame_count": 0,
                "timing_model": "fake_chunked_identity_filtered",
                "inverse_upload_mode": "chunked_device_batch",
                "track_coverage": track_coverage,
                "total_s": 0.01,
            }

        def apply_matrix_lanczos3_frame(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("identity matrices should not fall back to per-frame warp")

        def apply_translation_bilinear_frame(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("identity matrices should not use translation warp")

    stack = FakeStack()
    models, timing = _apply_resident_registration_matrix_batch(
        stack,
        [
            (10, translation_matrix(0.0, 0.0)),
            (11, translation_matrix(0.25, -0.5)),
            (12, translation_matrix(0.0, 0.0)),
            (13, translation_matrix(-1.0, 2.0)),
        ],
        interpolation="lanczos3",
        clamping_threshold=-1.0,
        batch_dispatch="chunked",
        track_coverage=True,
    )

    assert models == [
        "identity_bypass",
        "matrix_lanczos3_batch",
        "identity_bypass",
        "matrix_lanczos3_batch",
    ]
    assert [call[0] for call in stack.calls] == [[11, 13]]
    assert timing["batched"] is True
    assert timing["input_frame_count"] == 4
    assert timing["frame_count"] == 2
    assert timing["identity_bypass_frame_count"] == 2
    assert timing["identity_bypass_model"] == "skip_resampling_preserve_resident_frame"
    assert timing["fallback_frame_count"] == 0


def test_resident_registration_matrix_batch_all_identity_avoids_native_call() -> None:
    class FakeStack:
        def apply_matrix_bilinear_frames(self, *_args: object, **_kwargs: object) -> dict[str, object]:
            raise AssertionError("all-identity batch should not call native matrix warp")

        def apply_translation_bilinear_frame(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("all-identity batch should not call translation warp")

    models, timing = _apply_resident_registration_matrix_batch(
        FakeStack(),
        [
            (1, translation_matrix(0.0, 0.0)),
            (2, translation_matrix(0.0, 0.0)),
        ],
        interpolation="bilinear",
        batch_dispatch="chunked",
        track_coverage=False,
    )

    assert models == ["identity_bypass", "identity_bypass"]
    assert timing["batched"] is False
    assert timing["input_frame_count"] == 2
    assert timing["frame_count"] == 0
    assert timing["identity_bypass_frame_count"] == 2
    assert timing["fallback_frame_count"] == 0


def test_resident_registration_matrix_batch_honors_chunk_capacity() -> None:
    class FakeStack:
        def __init__(self) -> None:
            self.calls: list[list[int]] = []

        def apply_matrix_lanczos3_frames(
            self,
            indices: list[int],
            matrices: np.ndarray,
            fill: float,
            clamping_threshold: float,
            dispatch: str = "loop",
            max_chunk_capacity_frames: int | None = None,
            track_coverage: bool = True,
        ) -> dict[str, object]:
            self.calls.append(list(indices))
            assert dispatch == "chunked"
            assert max_chunk_capacity_frames == 2
            assert track_coverage is True
            assert matrices.shape[0] == len(indices)
            assert np.isnan(fill)
            assert clamping_threshold == pytest.approx(0.3)
            return {
                "batched": True,
                "frame_count": len(indices),
                "fallback_frame_count": 0,
                "timing_model": "fake_chunked_one_sync",
                "inverse_upload_mode": "chunked_device_batch",
                "inverse_prepare_s": 0.1,
                "inverse_batch_alloc_s": 0.2,
                "inverse_batch_bytes": len(indices) * 36,
                "index_upload_s": 0.3,
                "inverse_upload_s": 0.4,
                "kernel_enqueue_s": 0.5,
                "coverage_reduce_enqueue_s": 0.6,
                "scatter_enqueue_s": 0.7,
                "device_copy_enqueue_s": 0.8,
                "sync_s": 0.9,
                "total_s": 1.0,
                "batch_chunk_frames": 2,
                "batch_chunk_count": 3,
                "batch_max_chunk_capacity_frames": 2,
                "batch_capacity_source": "explicit_max_chunk_capacity",
                "batch_workspace_bytes": 200,
                "batch_output_bytes": 2000,
                "batch_coverage_bytes": 20,
                "warp_kernel_launches": 3,
                "coverage_reduce_kernel_launches": 3,
                "scatter_kernel_launches": 3,
                "track_coverage": track_coverage,
                "coverage_accumulator_updated": track_coverage,
            }

    stack = FakeStack()
    matrices = [
        (index, translation_matrix(float(index + 1), -float(index + 1)))
        for index in range(5)
    ]

    models, timing = _apply_resident_registration_matrix_batch(
        stack,
        matrices,
        interpolation="lanczos3",
        clamping_threshold=0.3,
        batch_dispatch="chunked",
        chunk_capacity_frames=2,
    )

    assert models == ["matrix_lanczos3_batch"] * 5
    assert stack.calls == [[0, 1, 2, 3, 4]]
    assert timing["batched"] is True
    assert timing["frame_count"] == 5
    assert timing["fallback_frame_count"] == 0
    assert timing["batch_max_chunk_capacity_frames"] == 2
    assert timing["batch_capacity_source"] == "explicit_max_chunk_capacity"
    assert timing["batch_chunk_frames"] == 2
    assert timing["batch_chunk_count"] == 3
    assert timing["batch_workspace_bytes"] == 200
    assert timing["batch_output_bytes"] == 2000
    assert timing["batch_coverage_bytes"] == 20
    assert timing["inverse_batch_bytes"] == 5 * 36
    assert timing["warp_kernel_launches"] == 3
    assert timing["coverage_reduce_kernel_launches"] == 3
    assert timing["scatter_kernel_launches"] == 3
    assert timing["total_s"] == pytest.approx(1.0)
    assert timing["timing_model"] == "fake_chunked_one_sync"


def test_resident_registration_matrix_batch_honors_pipelined_dispatch() -> None:
    class FakeStack:
        def __init__(self) -> None:
            self.calls: list[list[int]] = []

        def apply_matrix_lanczos3_frames(
            self,
            indices: list[int],
            matrices: np.ndarray,
            fill: float,
            clamping_threshold: float,
            dispatch: str = "loop",
            max_chunk_capacity_frames: int | None = None,
            track_coverage: bool = True,
        ) -> dict[str, object]:
            self.calls.append(list(indices))
            assert dispatch == "pipelined"
            assert max_chunk_capacity_frames == 8
            assert track_coverage is False
            assert matrices.shape[0] == len(indices)
            assert np.isnan(fill)
            assert clamping_threshold == pytest.approx(-1.0)
            return {
                "batched": True,
                "frame_count": len(indices),
                "fallback_frame_count": 0,
                "timing_model": "native_pipelined_batch_warp_serial_coverage",
                "inverse_upload_mode": "pipelined_chunk_device_batch",
                "batch_chunk_frames": 8,
                "batch_chunk_count": 2,
                "batch_lane_count": 2,
                "batch_stream_count": 2,
                "coverage_reduce_serialized": False,
                "track_coverage": track_coverage,
                "coverage_accumulator_updated": track_coverage,
                "total_s": 0.75,
            }

    stack = FakeStack()
    matrices = [
        (index, translation_matrix(float(index + 1), -float(index + 1)))
        for index in range(9)
    ]

    models, timing = _apply_resident_registration_matrix_batch(
        stack,
        matrices,
        interpolation="lanczos3",
        clamping_threshold=-1.0,
        batch_dispatch="pipelined",
        chunk_capacity_frames=8,
        track_coverage=False,
    )

    assert models == ["matrix_lanczos3_batch"] * 9
    assert stack.calls == [[0, 1, 2, 3, 4, 5, 6, 7, 8]]
    assert timing["timing_model"] == "native_pipelined_batch_warp_serial_coverage"
    assert timing["inverse_upload_mode"] == "pipelined_chunk_device_batch"
    assert timing["batch_lane_count"] == 2
    assert timing["coverage_reduce_serialized"] is False


def test_resident_registration_matrix_batch_can_skip_warp_coverage_tracking() -> None:
    class FakeStack:
        def __init__(self) -> None:
            self.track_values: list[bool] = []

        def apply_matrix_bilinear_frames(
            self,
            indices: list[int],
            matrices: np.ndarray,
            fill: float,
            dispatch: str = "loop",
            max_chunk_capacity_frames: int | None = None,
            track_coverage: bool = True,
        ) -> dict[str, object]:
            self.track_values.append(track_coverage)
            assert dispatch == "chunked"
            assert max_chunk_capacity_frames == 4
            assert indices == [3, 4]
            assert matrices.shape == (2, 3, 3)
            assert np.isnan(fill)
            return {
                "batched": True,
                "frame_count": len(indices),
                "fallback_frame_count": 0,
                "timing_model": "fake_scatter_only",
                "inverse_upload_mode": "chunked_device_batch",
                "postprocess_mode": "scatter_only_no_coverage_accumulator",
                "track_coverage": track_coverage,
                "coverage_accumulator_updated": False,
                "warp_coverage_frame_count_delta": 0,
            }

    stack = FakeStack()
    models, timing = _apply_resident_registration_matrix_batch(
        stack,
        [
            (3, translation_matrix(1.0, 2.0)),
            (4, translation_matrix(-2.0, 0.5)),
        ],
        interpolation="bilinear",
        batch_dispatch="chunked",
        chunk_capacity_frames=4,
        track_coverage=False,
    )

    assert models == ["matrix_bilinear_batch", "matrix_bilinear_batch"]
    assert stack.track_values == [False]
    assert timing["track_coverage"] is False
    assert timing["coverage_accumulator_updated"] is False
    assert timing["warp_coverage_frame_count_delta"] == 0
    assert timing["postprocess_mode"] == "scatter_only_no_coverage_accumulator"


def _two_light_star_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "star_dataset"
    shape = (72, 80)
    yy, xx = np.indices(shape, dtype=np.float32)
    reference = np.full(shape, 10.0, dtype=np.float32) + 0.01 * xx + 0.02 * yy
    for x, y, flux in [
        (12, 16, 120.0),
        (27, 38, 220.0),
        (55, 18, 160.0),
        (66, 49, 190.0),
        (42, 61, 250.0),
        (18, 57, 140.0),
        (70, 28, 170.0),
        (35, 24, 150.0),
    ]:
        reference += flux * np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * 1.35**2)))
    moving = _shift_image(reference.astype(np.float32), 3, -2)

    _write_test_frame(root / "bias" / "bias_001.fits", "bias", np.zeros(shape, dtype=np.float32), 0.0)
    _write_test_frame(root / "dark" / "dark_001.fits", "dark", np.zeros(shape, dtype=np.float32), 60.0)
    _write_test_frame(root / "flat" / "flat_001.fits", "flat", np.ones(shape, dtype=np.float32), 60.0)
    _write_test_frame(root / "light" / "light_001.fits", "light", reference, 60.0)
    _write_test_frame(root / "light" / "light_002.fits", "light", moving, 60.0)
    return root


def test_resident_dq_map_marks_no_data_and_rejections():
    master = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    weight = np.array([[2.0, 2.0], [0.0, 2.0]], dtype=np.float32)
    coverage = np.array([[2.0, 2.0], [2.0, 0.0]], dtype=np.float32)
    low = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    high = np.array([[0.0, 0.0], [2.0, 0.0]], dtype=np.float32)

    dq, summary = _resident_dq_map(master, weight, coverage, low, high)

    assert dq[0, 0] == 0
    assert dq[0, 1] & int(DQFlag.NO_DATA)
    assert dq[0, 1] & int(DQFlag.LOW_REJECTED)
    assert dq[1, 0] & int(DQFlag.NO_DATA)
    assert dq[1, 0] & int(DQFlag.HIGH_REJECTED)
    assert dq[1, 1] & int(DQFlag.NO_DATA)
    assert dq[1, 1] & int(DQFlag.WARP_EDGE)
    assert summary["valid"] == 1
    assert summary["no_data"] == 3
    assert summary["warp_edge"] == 1
    assert summary["low_rejected"] == 1
    assert summary["high_rejected"] == 1


def test_resident_dq_coverage_provenance_separates_rejection_from_pre_rejection():
    coverage = np.array([[3.0, 0.0], [2.0, 1.0]], dtype=np.float32)
    low = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    high = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    provenance = _resident_dq_coverage_provenance(coverage, low, high, active_frame_count=3)

    assert provenance["available"] is True
    assert provenance["active_frame_count"] == 3
    assert provenance["source_terms"] == [
        "post_rejection_coverage",
        "low_rejection",
        "high_rejection",
    ]
    assert provenance["post_rejection_zero_pixels"] == 1
    assert provenance["zero_pre_rejection_pixels"] == 1
    assert provenance["partial_pre_rejection_pixels"] == 1
    assert provenance["rejection_reduced_pixels"] == 2
    assert provenance["rejected_sample_count"] == 2.0
    assert provenance["rejected_sample_count_source"] == "low_high_rejection_maps"
    assert provenance["finite_pre_rejection_source"] == "post_rejection_coverage_plus_rejection_maps"
    assert provenance["finite_pre_rejection_coverage"]["max"] == 3.0
    assert provenance["partial_edge_inference"] == "deferred"


def test_resident_dq_map_marks_geometric_warp_edges_without_no_data():
    master = np.ones((2, 2), dtype=np.float32)
    weight = np.full((2, 2), 2.0, dtype=np.float32)
    coverage = np.full((2, 2), 2.0, dtype=np.float32)
    geometric = np.array([[2.0, 1.0], [0.0, 2.0]], dtype=np.float32)

    dq, summary = _resident_dq_map(
        master,
        weight,
        coverage,
        None,
        None,
        geometric_warp_coverage_map=geometric,
        active_frame_count=2,
    )

    assert dq[0, 0] == 0
    assert dq[0, 1] & int(DQFlag.WARP_EDGE)
    assert not (dq[0, 1] & int(DQFlag.NO_DATA))
    assert dq[1, 0] & int(DQFlag.WARP_EDGE)
    assert dq[1, 0] & int(DQFlag.NO_DATA)
    assert summary["valid"] == 2
    assert summary["warp_edge"] == 2
    assert summary["no_data"] == 1


def test_resident_dq_map_precomputed_stats_feed_geometric_provenance():
    master = np.ones((2, 2), dtype=np.float32)
    weight = np.full((2, 2), 2.0, dtype=np.float32)
    coverage = np.array([[2.0, 1.0], [2.0, 2.0]], dtype=np.float32)
    low = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    high = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    geometric = np.array([[2.0, 1.0], [0.0, 2.0]], dtype=np.float32)

    dq, summary, stats = _resident_dq_map(
        master,
        weight,
        coverage,
        low,
        high,
        geometric_warp_coverage_map=geometric,
        active_frame_count=2,
        return_stats=True,
    )
    provenance = _resident_dq_coverage_provenance(
        coverage,
        low,
        high,
        active_frame_count=2,
        geometric_warp_coverage_map=geometric,
        geometric_warp_coverage_frame_count=2,
        rejection_map_stats={
            "low_rejection": stats["low_rejection"],
            "high_rejection": stats["high_rejection"],
        },
        precomputed_dq_stats=stats,
    )

    assert dq.shape == master.shape
    assert summary["valid"] == 1
    assert stats["stats_source"] == "resident_dq_map_single_pass"
    assert stats["post_rejection_coverage"]["rounded_sum"] == 7
    assert stats["geometric_warp_coverage"]["rounded_sum"] == 5
    assert stats["low_rejection"]["rounded_sum"] == 1
    assert stats["high_rejection"]["rounded_sum"] == 1
    assert stats["rejection_reduced_pixels"] == 2
    assert provenance["precomputed_dq_stats_used"] is True
    assert provenance["finite_pre_rejection_source"] == "geometric_warp_coverage"
    assert provenance["geometric_partial_pixels"] == 1
    assert provenance["geometric_full_pixels"] == 2
    assert provenance["rejection_reduced_pixels"] == 2
    assert provenance["rejected_sample_count"] == 2.0


def test_resident_dq_map_native_host_matches_python_when_available():
    import glass_cuda

    if not glass_cuda.resident_dq_map_host_f32_available():
        pytest.skip("native resident_dq_map_host_f32 is not available")
    master = np.array(
        [[1.0, np.nan, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
        dtype=np.float32,
    )
    weight = np.array(
        [[2.0, 2.0, 0.0], [2.0, 2.0, 2.0], [np.nan, 2.0, 2.0]],
        dtype=np.float32,
    )
    coverage = np.array(
        [[3.0, 2.0, 1.0], [0.0, 3.0, 3.0], [3.0, 2.0, np.nan]],
        dtype=np.float32,
    )
    low = np.array(
        [[0.0, 1.0, 0.0], [2.0, 0.25, 0.0], [0.0, np.nan, 0.0]],
        dtype=np.float32,
    )
    high = np.array(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [3.0, 0.0, -1.0]],
        dtype=np.float32,
    )
    geometric = np.array(
        [[3.0, 2.0, 1.0], [0.0, 3.0, 3.0], [3.0, 2.0, 3.0]],
        dtype=np.float32,
    )

    expected_dq, expected_summary, expected_stats = _resident_dq_map_python(
        master,
        weight,
        coverage,
        low,
        high,
        geometric_warp_coverage_map=geometric,
        active_frame_count=3,
        return_stats=True,
    )
    dq, summary, stats = glass_cuda.resident_dq_map_host_f32(
        master,
        weight,
        coverage,
        low,
        high,
        geometric,
        3,
    )

    assert np.array_equal(dq, expected_dq)
    assert summary == expected_summary
    assert stats["stats_source"] == expected_stats["stats_source"]
    assert stats["stats_backend"] == "native_host"
    for key in (
        "post_rejection_coverage",
        "geometric_warp_coverage",
        "low_rejection",
        "high_rejection",
    ):
        for stat_key, expected_value in expected_stats[key].items():
            assert stats[key][stat_key] == expected_value
    assert stats["post_rejection_zero_pixels"] == expected_stats["post_rejection_zero_pixels"]
    assert stats["geometric_zero_pixels"] == expected_stats["geometric_zero_pixels"]
    assert stats["geometric_partial_pixels"] == expected_stats["geometric_partial_pixels"]
    assert stats["geometric_full_pixels"] == expected_stats["geometric_full_pixels"]
    assert stats["rejection_reduced_pixels"] == expected_stats["rejection_reduced_pixels"]
    assert stats["rejection_reduced_pixels_source"] == expected_stats["rejection_reduced_pixels_source"]


def test_resident_dq_map_count_maps_native_matches_fast_python_when_available():
    import glass_cuda

    if not glass_cuda.resident_dq_map_count_maps_i16_available():
        pytest.skip("native resident_dq_map_count_maps_i16 is not available")
    master = np.ones((3, 4), dtype=np.float32)
    weight = np.ones((3, 4), dtype=np.float32)
    coverage = np.array(
        [[3.0, 2.0, 1.0, 3.0], [0.0, 3.0, 3.0, 2.0], [3.0, 2.0, 3.0, 1.0]],
        dtype=np.float32,
    )
    low = np.array(
        [[0.0, 1.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    high = np.array(
        [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [3.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    geometric = np.array(
        [[3.0, 2.0, 1.0, 3.0], [0.0, 3.0, 3.0, 2.0], [3.0, 2.0, 3.0, 3.0]],
        dtype=np.float32,
    )

    expected_dq, expected_summary, expected_stats = _resident_dq_map_python(
        master,
        weight,
        coverage,
        low,
        high,
        geometric_warp_coverage_map=geometric,
        active_frame_count=3,
        return_stats=True,
        assume_finite_count_maps=True,
        assume_nonnegative_count_maps=True,
        assume_valid_master_weight=True,
        dq_dtype=np.int16,
    )
    dq, summary, stats = glass_cuda.resident_dq_map_count_maps_i16(
        master,
        coverage,
        low,
        high,
        geometric,
        3,
    )

    assert dq.dtype == np.int16
    assert np.array_equal(dq, expected_dq)
    assert summary == expected_summary
    assert stats["stats_source"] == expected_stats["stats_source"]
    assert stats["stats_backend"] == "native_host_fast_count_maps"
    assert stats["native_method"] == "resident_dq_map_count_maps_i16"
    assert stats["native_thread_count"] >= 1
    for key in (
        "post_rejection_coverage",
        "geometric_warp_coverage",
        "low_rejection",
        "high_rejection",
    ):
        for stat_key, expected_value in expected_stats[key].items():
            assert stats[key][stat_key] == expected_value
    assert stats["post_rejection_zero_pixels"] == expected_stats["post_rejection_zero_pixels"]
    assert stats["geometric_zero_pixels"] == expected_stats["geometric_zero_pixels"]
    assert stats["geometric_partial_pixels"] == expected_stats["geometric_partial_pixels"]
    assert stats["geometric_full_pixels"] == expected_stats["geometric_full_pixels"]
    assert stats["rejection_reduced_pixels"] == expected_stats["rejection_reduced_pixels"]
    assert stats["rejection_reduced_pixels_source"] == expected_stats["rejection_reduced_pixels_source"]


def test_resident_dq_map_count_maps_native_accepts_compact_uint16_maps():
    import glass_cuda

    if not glass_cuda.resident_dq_map_count_maps_i16_available():
        pytest.skip("native resident_dq_map_count_maps_i16 is not available")
    master = np.ones((3, 4), dtype=np.float32)
    weight = np.ones((3, 4), dtype=np.float32)
    coverage = np.array(
        [[3, 2, 1, 3], [0, 3, 3, 2], [3, 2, 3, 1]],
        dtype=np.uint16,
    )
    low = np.array(
        [[0, 1, 0, 0], [2, 0, 0, 0], [0, 1, 0, 0]],
        dtype=np.uint16,
    )
    high = np.array(
        [[0, 0, 1, 0], [0, 0, 0, 1], [3, 0, 0, 0]],
        dtype=np.uint16,
    )
    geometric = np.array(
        [[3, 2, 1, 3], [0, 3, 3, 2], [3, 2, 3, 3]],
        dtype=np.uint16,
    )

    expected_dq, expected_summary, expected_stats = _resident_dq_map_python(
        master,
        weight,
        coverage,
        low,
        high,
        geometric_warp_coverage_map=geometric,
        active_frame_count=3,
        return_stats=True,
        assume_finite_count_maps=True,
        assume_nonnegative_count_maps=True,
        assume_valid_master_weight=True,
        dq_dtype=np.int16,
    )
    dq, summary, stats = glass_cuda.resident_dq_map_count_maps_i16(
        master,
        coverage,
        low,
        high,
        geometric,
        3,
    )

    assert dq.dtype == np.int16
    assert np.array_equal(dq, expected_dq)
    assert summary == expected_summary
    assert stats["stats_backend"] == "native_host_fast_count_maps"
    assert stats["native_method"] == "resident_dq_map_count_maps_i16"
    assert stats["count_map_input_dtypes"] == {
        "coverage": "uint16",
        "low_rejection": "uint16",
        "high_rejection": "uint16",
        "geometric_warp_coverage": "uint16",
    }
    for key in ("post_rejection_coverage", "geometric_warp_coverage"):
        for stat_key, expected_value in expected_stats[key].items():
            assert stats[key][stat_key] == expected_value
    for key in ("low_rejection", "high_rejection"):
        expected = dict(expected_stats[key])
        expected["dtype"] = "uint16"
        for stat_key, expected_value in expected.items():
            assert stats[key][stat_key] == expected_value
    assert stats["post_rejection_zero_pixels"] == expected_stats["post_rejection_zero_pixels"]
    assert stats["geometric_zero_pixels"] == expected_stats["geometric_zero_pixels"]
    assert stats["geometric_partial_pixels"] == expected_stats["geometric_partial_pixels"]
    assert stats["geometric_full_pixels"] == expected_stats["geometric_full_pixels"]
    assert stats["rejection_reduced_pixels"] == expected_stats["rejection_reduced_pixels"]
    assert stats["rejection_reduced_pixels_source"] == expected_stats["rejection_reduced_pixels_source"]


def test_resident_dq_map_finite_count_map_fast_path_matches_strict_python(monkeypatch):
    import glass_cuda

    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32_preferred", lambda: False)

    master = np.array(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
        dtype=np.float32,
    )
    weight = np.array(
        [[2.0, 2.0, 0.0, 2.0], [2.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 2.0]],
        dtype=np.float32,
    )
    coverage = np.array(
        [[3.0, 2.0, 1.0, 0.0], [3.0, 3.0, 3.0, 2.0], [2.0, 1.0, 3.0, 3.0]],
        dtype=np.float32,
    )
    geometric = np.array(
        [[3.0, 2.0, 1.0, 0.0], [3.0, 3.0, 3.0, 3.0], [2.0, 1.0, 3.0, 3.0]],
        dtype=np.float32,
    )
    low = np.array(
        [[0.0, 1.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    high = np.array(
        [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    strict_dq, strict_summary, strict_stats = _resident_dq_map_python(
        master,
        weight,
        coverage,
        low,
        high,
        geometric_warp_coverage_map=geometric,
        active_frame_count=3,
        return_stats=True,
    )
    fast_dq, fast_summary, fast_stats = _resident_dq_map(
        master,
        weight,
        coverage,
        low,
        high,
        geometric_warp_coverage_map=geometric,
        active_frame_count=3,
        return_stats=True,
        assume_finite_count_maps=True,
    )

    assert np.array_equal(fast_dq, strict_dq)
    assert fast_summary == strict_summary
    assert fast_stats["post_rejection_coverage"] == strict_stats["post_rejection_coverage"]
    assert fast_stats["post_rejection_zero_pixels"] == strict_stats["post_rejection_zero_pixels"]
    assert fast_stats["geometric_warp_coverage"] == strict_stats["geometric_warp_coverage"]
    assert fast_stats["geometric_zero_pixels"] == strict_stats["geometric_zero_pixels"]
    assert fast_stats["geometric_partial_pixels"] == strict_stats["geometric_partial_pixels"]
    assert fast_stats["geometric_full_pixels"] == strict_stats["geometric_full_pixels"]
    assert fast_stats["rejection_reduced_pixels"] == strict_stats["rejection_reduced_pixels"]
    assert fast_stats["rejection_reduced_pixels_source"] == strict_stats["rejection_reduced_pixels_source"]
    for section in ("low_rejection", "high_rejection"):
        strict_section = dict(strict_stats[section])
        fast_section = dict(fast_stats[section])
        assert fast_section.pop("stats_profile") == "resident_finite_integer_count_map_fast_path"
        strict_section.pop("stats_profile")
        assert fast_section == strict_section


def test_resident_dq_map_valid_master_nonnegative_count_fast_path_matches_strict(monkeypatch):
    import glass_cuda

    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32_preferred", lambda: False)

    master = np.arange(12, dtype=np.float32).reshape(3, 4) + 1.0
    weight = np.full((3, 4), 2.0, dtype=np.float32)
    coverage = np.array(
        [[3.0, 2.0, 1.0, 1.0], [3.0, 3.0, 3.0, 2.0], [2.0, 1.0, 3.0, 3.0]],
        dtype=np.float32,
    )
    geometric = np.array(
        [[3.0, 2.0, 1.0, 1.0], [3.0, 3.0, 3.0, 3.0], [2.0, 1.0, 3.0, 3.0]],
        dtype=np.float32,
    )
    low = np.zeros((3, 4), dtype=np.float32)
    high = np.zeros((3, 4), dtype=np.float32)
    low[0, 1] = 1.0
    low[1, 0] = 2.0
    high[0, 2] = 1.0
    high[2, 0] = 3.0

    strict_dq, strict_summary, strict_stats = _resident_dq_map_python(
        master,
        weight,
        coverage,
        low,
        high,
        geometric_warp_coverage_map=geometric,
        active_frame_count=3,
        return_stats=True,
    )
    fast_dq, fast_summary, fast_stats = _resident_dq_map(
        master,
        weight,
        coverage,
        low,
        high,
        geometric_warp_coverage_map=geometric,
        active_frame_count=3,
        return_stats=True,
        assume_finite_count_maps=True,
        assume_nonnegative_count_maps=True,
        assume_valid_master_weight=True,
    )

    assert np.array_equal(fast_dq, strict_dq)
    assert fast_summary == strict_summary
    assert "no_data" not in fast_summary
    assert fast_stats["stats_profile"] == "resident_valid_master_nonnegative_count_map_fast_path"
    assert fast_stats["post_rejection_coverage"] == strict_stats["post_rejection_coverage"]
    assert fast_stats["post_rejection_zero_pixels"] == 0
    assert fast_stats["geometric_warp_coverage"] == strict_stats["geometric_warp_coverage"]
    assert fast_stats["geometric_zero_pixels"] == 0
    assert fast_stats["geometric_partial_pixels"] == strict_stats["geometric_partial_pixels"]
    assert fast_stats["geometric_full_pixels"] == strict_stats["geometric_full_pixels"]
    assert fast_stats["rejection_reduced_pixels"] == strict_stats["rejection_reduced_pixels"]
    for section in ("low_rejection", "high_rejection"):
        strict_section = dict(strict_stats[section])
        fast_section = dict(fast_stats[section])
        assert fast_section.pop("stats_profile") == "resident_finite_integer_count_map_fast_path"
        strict_section.pop("stats_profile")
        assert fast_section == strict_section


def test_resident_dq_map_int16_dtype_matches_default_uint32(monkeypatch):
    import glass_cuda

    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32_preferred", lambda: False)

    master = np.arange(12, dtype=np.float32).reshape(3, 4) + 1.0
    weight = np.ones((3, 4), dtype=np.float32)
    weight[0, 2] = 0.0
    coverage = np.array(
        [[3.0, 2.0, 1.0, 0.0], [3.0, 3.0, 3.0, 2.0], [2.0, 1.0, 3.0, 3.0]],
        dtype=np.float32,
    )
    low = np.zeros((3, 4), dtype=np.float32)
    high = np.zeros((3, 4), dtype=np.float32)
    low[0, 1] = 1.0
    high[2, 0] = 2.0

    default_dq, default_summary, default_stats = _resident_dq_map(
        master,
        weight,
        coverage,
        low,
        high,
        active_frame_count=3,
        return_stats=True,
        assume_finite_count_maps=True,
    )
    compact_dq, compact_summary, compact_stats = _resident_dq_map(
        master,
        weight,
        coverage,
        low,
        high,
        active_frame_count=3,
        return_stats=True,
        assume_finite_count_maps=True,
        dq_dtype=np.int16,
    )

    assert default_dq.dtype == np.uint32
    assert compact_dq.dtype == np.int16
    assert np.array_equal(compact_dq.astype(np.uint32), default_dq)
    assert compact_summary == default_summary
    assert compact_stats == default_stats


def test_resident_dq_map_rejects_too_small_dtype(monkeypatch):
    import glass_cuda

    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32_preferred", lambda: False)

    master = np.ones((2, 2), dtype=np.float32)
    weight = np.ones((2, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="cannot store DQFlag bits"):
        _resident_dq_map(
            master,
            weight,
            None,
            None,
            None,
            return_stats=True,
            dq_dtype=np.uint8,
        )


def test_resident_dq_map_dispatch_uses_python_when_native_not_preferred(monkeypatch):
    import glass_cuda

    master = np.ones((2, 2), dtype=np.float32)
    weight = np.ones((2, 2), dtype=np.float32)
    coverage = np.ones((2, 2), dtype=np.float32)

    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32_preferred", lambda: False)

    def fail_native(*_args, **_kwargs):
        raise AssertionError("native DQ path should not be called when it is not preferred")

    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32", fail_native)

    dq, summary, stats = _resident_dq_map(
        master,
        weight,
        coverage,
        None,
        None,
        active_frame_count=1,
        return_stats=True,
    )

    assert np.array_equal(dq, np.zeros((2, 2), dtype=np.uint32))
    assert summary == {"valid": 4}
    assert stats["stats_source"] == "resident_dq_map_single_pass"
    assert "stats_backend" not in stats


def test_resident_dq_map_native_preference_honors_build_and_env(monkeypatch):
    import glass_cuda

    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32_available", lambda: True)
    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32_optimized", lambda: False)
    monkeypatch.delenv("GLASS_RESIDENT_DQ_NATIVE_HOST", raising=False)

    assert glass_cuda.resident_dq_map_host_f32_preferred() is False

    monkeypatch.setenv("GLASS_RESIDENT_DQ_NATIVE_HOST", "native")
    assert glass_cuda.resident_dq_map_host_f32_preferred() is True

    monkeypatch.setenv("GLASS_RESIDENT_DQ_NATIVE_HOST", "python")
    assert glass_cuda.resident_dq_map_host_f32_preferred() is False

    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32_optimized", lambda: True)
    monkeypatch.delenv("GLASS_RESIDENT_DQ_NATIVE_HOST", raising=False)
    assert glass_cuda.resident_dq_map_host_f32_preferred() is False

    monkeypatch.setenv("GLASS_RESIDENT_DQ_NATIVE_HOST", "auto_native")
    assert glass_cuda.resident_dq_map_host_f32_preferred() is True

    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32_available", lambda: False)
    monkeypatch.setenv("GLASS_RESIDENT_DQ_NATIVE_HOST", "native")
    assert glass_cuda.resident_dq_map_host_f32_preferred() is False


def test_resident_dq_map_count_maps_native_preference_honors_env(monkeypatch):
    import glass_cuda

    monkeypatch.setattr(glass_cuda, "resident_dq_map_count_maps_i16_available", lambda: True)
    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32_optimized", lambda: True)
    monkeypatch.delenv("GLASS_RESIDENT_DQ_COUNT_MAPS_NATIVE", raising=False)

    assert glass_cuda.resident_dq_map_count_maps_i16_preferred() is True

    monkeypatch.setenv("GLASS_RESIDENT_DQ_COUNT_MAPS_NATIVE", "python")
    assert glass_cuda.resident_dq_map_count_maps_i16_preferred() is False

    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32_optimized", lambda: False)
    monkeypatch.setenv("GLASS_RESIDENT_DQ_COUNT_MAPS_NATIVE", "native")
    assert glass_cuda.resident_dq_map_count_maps_i16_preferred() is True

    monkeypatch.setattr(glass_cuda, "resident_dq_map_count_maps_i16_available", lambda: False)
    assert glass_cuda.resident_dq_map_count_maps_i16_preferred() is False


def test_resident_dq_map_dispatch_uses_native_when_preferred(monkeypatch):
    import glass_cuda

    master = np.ones((2, 2), dtype=np.float32)
    weight = np.ones((2, 2), dtype=np.float32)
    expected_dq = np.full((2, 2), int(DQFlag.WARP_EDGE), dtype=np.uint32)
    expected_summary = {"valid": 0, "warp_edge": 4}
    expected_stats = {
        "schema_version": 1,
        "stats_source": "resident_dq_map_single_pass",
        "stats_backend": "native_host",
    }

    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32_preferred", lambda: True)
    monkeypatch.setattr(
        glass_cuda,
        "resident_dq_map_host_f32",
        lambda *_args, **_kwargs: (expected_dq, expected_summary, expected_stats),
    )

    dq, summary, stats = _resident_dq_map(
        master,
        weight,
        None,
        None,
        None,
        active_frame_count=1,
        return_stats=True,
    )

    assert dq is expected_dq
    assert summary is expected_summary
    assert stats is expected_stats


def test_resident_dq_map_dispatch_uses_native_count_maps_fast_path(monkeypatch):
    import glass_cuda

    master = np.ones((2, 2), dtype=np.float32)
    weight = np.ones((2, 2), dtype=np.float32)
    coverage = np.ones((2, 2), dtype=np.float32)
    expected_dq = np.full((2, 2), int(DQFlag.LOW_REJECTED), dtype=np.int16)
    expected_summary = {"valid": 0, "low_rejected": 4}
    expected_stats = {
        "schema_version": 1,
        "stats_source": "resident_dq_map_single_pass",
        "stats_backend": "native_host_fast_count_maps",
    }

    monkeypatch.setattr(glass_cuda, "resident_dq_map_count_maps_i16_preferred", lambda: True)
    monkeypatch.setattr(glass_cuda, "resident_dq_map_host_f32_preferred", lambda: False)
    monkeypatch.setattr(
        glass_cuda,
        "resident_dq_map_count_maps_i16",
        lambda *_args, **_kwargs: (expected_dq, expected_summary, expected_stats),
    )

    dq, summary, stats = _resident_dq_map(
        master,
        weight,
        coverage,
        np.ones((2, 2), dtype=np.float32),
        None,
        active_frame_count=1,
        return_stats=True,
        assume_finite_count_maps=True,
        assume_nonnegative_count_maps=True,
        assume_valid_master_weight=True,
        dq_dtype=np.int16,
    )

    assert np.array_equal(dq, expected_dq)
    assert summary == expected_summary
    assert stats == expected_stats


def test_resident_dq_coverage_provenance_includes_geometric_warp_coverage():
    coverage = np.full((2, 2), 2.0, dtype=np.float32)
    geometric = np.array([[2.0, 1.0], [0.0, 2.0]], dtype=np.float32)

    provenance = _resident_dq_coverage_provenance(
        coverage,
        None,
        None,
        active_frame_count=2,
        geometric_warp_coverage_map=geometric,
        geometric_warp_coverage_frame_count=2,
    )

    assert provenance["available"] is True
    assert provenance["source_terms"] == ["post_rejection_coverage", "geometric_warp_coverage"]
    assert provenance["geometric_warp_coverage_frame_count"] == 2
    assert provenance["geometric_frame_count_matches_active"] is True
    assert provenance["finite_pre_rejection_source"] == "geometric_warp_coverage"
    assert provenance["geometric_zero_pixels"] == 1
    assert provenance["geometric_partial_pixels"] == 1
    assert provenance["geometric_full_pixels"] == 2
    assert provenance["partial_edge_inference"] == "available_from_geometric_warp_coverage"
    assert provenance["precomputed_dq_stats_used"] is False


def test_resident_dq_coverage_provenance_falls_back_when_source_dq_changes_samples():
    coverage = np.array([[3.0, 0.0], [2.0, 1.0]], dtype=np.float32)
    low = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    high = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    geometric = np.full((2, 2), 3.0, dtype=np.float32)

    provenance = _resident_dq_coverage_provenance(
        coverage,
        low,
        high,
        active_frame_count=3,
        geometric_warp_coverage_map=geometric,
        geometric_warp_coverage_frame_count=3,
        source_dq_summary={"applied_invalid_samples": 1, "input_invalid_samples_before_rejection": 1},
    )

    assert provenance["finite_pre_rejection_source"] == "post_rejection_coverage_plus_rejection_maps"
    assert provenance["finite_pre_rejection_coverage"]["rounded_sum"] == 8
    assert provenance["geometric_warp_coverage"]["rounded_sum"] == 12


def test_resident_output_map_selection_modes():
    assert _resident_output_map_selection("audit") == {
        "master": True,
        "weight": True,
        "coverage": True,
        "low_rejection": True,
        "high_rejection": True,
        "dq": True,
    }
    assert _resident_output_map_selection("science") == {
        "master": True,
        "weight": True,
        "coverage": True,
        "low_rejection": False,
        "high_rejection": False,
        "dq": True,
    }
    assert _resident_output_map_selection("minimal") == {
        "master": True,
        "weight": False,
        "coverage": False,
        "low_rejection": False,
        "high_rejection": False,
        "dq": False,
    }


def test_resident_source_dq_calibration_artifact_candidates_keep_relative_run_path():
    candidates = _resident_source_dq_calibration_artifact_candidates(
        {},
        run=Path("runs/example"),
        plan_root=Path("runs/example_plan"),
    )

    assert candidates[0] == Path("runs/example") / "calibration_artifacts.json"
    assert candidates[1] == Path("runs/example_plan") / "calibration_artifacts.json"


def test_resident_hardened_winsorized_contract_uses_segmented_cpu_over_native_limit():
    frame_count = RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT + 1
    contract = _resident_winsorized_runtime_contract(
        rejection_mode="winsorized_sigma",
        resident_winsorized_mode="hardened_cpu_parity",
        frame_count=frame_count,
        dispatch_mode="stack",
    )

    assert contract["hardened_requested"] is True
    assert contract["hardened_frame_limit"] == RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT
    assert contract["hardened_native_frame_limit"] == RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT
    assert contract["native_frame_limit_ok"] is False
    assert contract["frame_limit_ok"] is True
    assert contract["frame_limit_applies"] is False
    assert contract["segmented_cpu_fallback_used"] is True
    assert contract["hardened_execution_route"] == "cpu_stack_engine_segmented_resident_download"
    assert contract["implementation"] == "median_iqr_hardened_cpu_stack_engine_resident_tile_download"
    _validate_resident_winsorized_runtime_contract(contract)


def test_resident_hardened_winsorized_contract_late_promotes_active_count_native():
    frame_count = RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT + 32
    contract = _resident_winsorized_runtime_contract(
        rejection_mode="winsorized_sigma",
        resident_winsorized_mode="hardened_cpu_parity",
        frame_count=frame_count,
        dispatch_mode="stack",
    )

    promoted = _resident_winsorized_contract_with_active_count(
        contract,
        active_frame_count=RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT,
    )

    assert promoted["hardened_requested"] is True
    assert promoted["hardened_execution_route"] == "native_cuda_resident_stack"
    assert promoted["implementation"] == "median_iqr_hardened_cuda_resident_prototype"
    assert promoted["native_frame_limit_ok"] is False
    assert promoted["native_active_frame_limit_ok"] is True
    assert promoted["frame_limit_ok"] is True
    assert promoted["late_native_active_count_promotion"] is True
    assert promoted["segmented_cpu_fallback_used"] is False
    assert promoted["active_frame_count"] == RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT
    assert "late_native_active_count_within_limit" in promoted["resolution_reason"]
    _validate_resident_winsorized_runtime_contract(promoted)


def test_resident_hardened_winsorized_contract_keeps_segmented_when_active_count_over_limit(
    monkeypatch,
):
    monkeypatch.delenv("GLASS_CUDA_RADIX_SELECT_WINSORIZED", raising=False)
    frame_count = RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT + 32
    contract = _resident_winsorized_runtime_contract(
        rejection_mode="winsorized_sigma",
        resident_winsorized_mode="hardened_cpu_parity",
        frame_count=frame_count,
        dispatch_mode="stack",
    )

    promoted = _resident_winsorized_contract_with_active_count(
        contract,
        active_frame_count=RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT + 1,
    )

    assert promoted["hardened_execution_route"] == "cpu_stack_engine_segmented_resident_download"
    assert promoted["native_active_frame_limit_ok"] is False
    assert promoted["late_native_active_count_promotion"] is False
    assert promoted["segmented_cpu_fallback_used"] is True
    _validate_resident_winsorized_runtime_contract(promoted)


def test_resident_hardened_winsorized_contract_radix_select_promotes_over_limit_active_count(
    monkeypatch,
):
    monkeypatch.setenv("GLASS_CUDA_RADIX_SELECT_WINSORIZED", "1")
    frame_count = RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT + 32
    active_count = RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT + 1
    contract = _resident_winsorized_runtime_contract(
        rejection_mode="winsorized_sigma",
        resident_winsorized_mode="hardened_cpu_parity",
        frame_count=frame_count,
        dispatch_mode="stack",
    )

    promoted = _resident_winsorized_contract_with_active_count(
        contract,
        active_frame_count=active_count,
    )

    assert promoted["hardened_execution_route"] == "native_cuda_resident_stack"
    assert promoted["implementation"] == "median_iqr_hardened_cuda_resident_radix_select_prototype"
    assert promoted["native_active_frame_limit_ok"] is False
    assert promoted["native_radix_select_winsorized_enabled"] is True
    assert promoted["native_radix_select_admission_ok"] is True
    assert promoted["late_native_active_count_promotion"] is True
    assert promoted["segmented_cpu_fallback_used"] is False
    assert "late_native_radix_select_active_count" in promoted["resolution_reason"]
    _validate_resident_winsorized_runtime_contract(promoted)


def test_resident_hardened_winsorized_contract_rejects_over_limit_without_segmented_fallback():
    frame_count = RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT + 1
    contract = _resident_winsorized_runtime_contract(
        rejection_mode="winsorized_sigma",
        resident_winsorized_mode="hardened_cpu_parity",
        frame_count=frame_count,
        dispatch_mode="stack",
        segmented_cpu_fallback_available=False,
        segmented_cpu_fallback_unavailable_reason="test_disabled",
    )

    assert contract["hardened_requested"] is True
    assert contract["hardened_execution_route"] == "native_cuda_resident_stack"
    assert contract["frame_limit_ok"] is False
    with pytest.raises(
        ValueError,
        match=f"at most {RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT} resident frames",
    ):
        _validate_resident_winsorized_runtime_contract(contract)


def test_resident_fast_winsorized_contract_does_not_apply_hardened_limit():
    contract = _resident_winsorized_runtime_contract(
        rejection_mode="winsorized_sigma",
        resident_winsorized_mode="fast_approx",
        frame_count=512,
        dispatch_mode="fused_matrix",
    )

    _validate_resident_winsorized_runtime_contract(contract)
    assert contract["hardened_requested"] is False
    assert contract["frame_limit_applies"] is False
    assert contract["frame_limit_ok"] is True


def test_resident_auto_winsorized_contract_selects_hardened_within_limit():
    contract = _resident_winsorized_runtime_contract(
        rejection_mode="winsorized_sigma",
        resident_winsorized_mode="auto",
        frame_count=32,
        dispatch_mode="stack",
        hardened_available=True,
    )

    _validate_resident_winsorized_runtime_contract(contract)
    assert contract["requested_resident_winsorized_mode"] == "auto"
    assert contract["resident_winsorized_mode"] == "hardened_cpu_parity"
    assert contract["resolution_reason"] == "auto_hardened_frame_count_within_limit"
    assert contract["default_mode"] == "auto"
    assert contract["fast_approx_mode"] == "fast_approx"
    assert contract["auto_hardened_frame_limit"] == RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT
    assert contract["hardened_requested"] is True
    assert contract["frame_limit_ok"] is True
    assert contract["dispatch_ok"] is True


def test_resident_auto_winsorized_contract_selects_hardened_for_200_frame_default():
    contract = _resident_winsorized_runtime_contract(
        rejection_mode="winsorized_sigma",
        resident_winsorized_mode="auto",
        frame_count=200,
        dispatch_mode="stack",
        hardened_available=True,
        max_reject_fraction=0.015,
        max_reject_fraction_source="resident_auto_large_stack_coverage_guard",
    )

    _validate_resident_winsorized_runtime_contract(contract)
    assert contract["requested_resident_winsorized_mode"] == "auto"
    assert contract["resident_winsorized_mode"] == "hardened_cpu_parity"
    assert contract["resolution_reason"] == "auto_hardened_frame_count_within_limit"
    assert contract["auto_hardened_frame_limit"] == RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT
    assert contract["max_reject_fraction"] == pytest.approx(0.015)
    assert contract["max_reject_fraction_source"] == "resident_auto_large_stack_coverage_guard"
    assert contract["hardened_requested"] is True
    assert contract["frame_limit_applies"] is True
    assert contract["frame_limit_ok"] is True


def test_resident_auto_winsorized_contract_selects_segmented_cpu_over_native_limit():
    frame_count = RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT + 1
    contract = _resident_winsorized_runtime_contract(
        rejection_mode="winsorized_sigma",
        resident_winsorized_mode="auto",
        frame_count=frame_count,
        dispatch_mode="stack",
        hardened_available=True,
    )

    _validate_resident_winsorized_runtime_contract(contract)
    assert contract["requested_resident_winsorized_mode"] == "auto"
    assert contract["resident_winsorized_mode"] == "hardened_cpu_parity"
    assert (
        contract["resolution_reason"]
        == "auto_hardened_segmented_cpu_frame_count_exceeds_native_limit:"
        f"{frame_count}>{RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT}"
    )
    assert contract["hardened_requested"] is True
    assert contract["hardened_execution_route"] == "cpu_stack_engine_segmented_resident_download"
    assert contract["segmented_cpu_fallback_used"] is True
    assert contract["frame_limit_applies"] is False
    assert contract["frame_limit_ok"] is True


def test_resident_segmented_cpu_hardened_fallback_matches_stack_engine_baseline():
    rng = np.random.default_rng(606)
    frames = [
        (100.0 + rng.normal(0.0, 0.25, size=(5, 6))).astype(np.float32)
        for _index in range(260)
    ]
    frames[17][2, 3] = np.float32(150.0)
    frames[241][1, 4] = np.float32(40.0)
    weights = np.ones((260,), dtype=np.float32)
    weights[5] = 0.0

    class FakeResidentStack:
        width = 6
        height = 5

        def __init__(self, data: list[np.ndarray]):
            self.data = data
            self.download_calls: list[tuple[int, int, int, int, int]] = []
            self.batch_download_calls: list[tuple[tuple[int, ...], int, int, int, int]] = []

        def download_frame_tile(self, frame_index: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
            self.download_calls.append((frame_index, x0, y0, x1, y1))
            return self.data[frame_index][y0:y1, x0:x1]

        def download_frames_tile_native_available(self) -> bool:
            return True

        def download_frames_tile(self, frame_indices, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
            indices = tuple(int(index) for index in np.asarray(frame_indices, dtype=np.int64).reshape((-1,)))
            self.batch_download_calls.append((indices, x0, y0, x1, y1))
            return np.stack([self.data[index][y0:y1, x0:x1] for index in indices], axis=0)

    class ArraySource:
        path = None
        width = 6
        height = 5
        channels = 1
        dtype = "float32"
        metadata: dict[str, object] = {}

        def __init__(self, data: np.ndarray):
            self.data = data

        def read_tile(self, window, dtype=np.float32):
            y_slice, x_slice = window.as_slices()
            return np.asarray(self.data[y_slice, x_slice], dtype=dtype)

        def read_mask_tile(self, window) -> DQMask:
            return DQMask.empty(window.shape)

    frame_records = [{"id": f"f{index:03d}"} for index in range(len(frames))]
    frame_ids = tuple(str(frame["id"]) for frame in frame_records)
    active_indices = tuple(index for index, weight in enumerate(weights) if weight > 0.0)
    active_frame_ids = tuple(frame_ids[index] for index in active_indices)
    request = StackRequest(
        frame_ids=active_frame_ids,
        source_kind="light",
        combine=CombinePolicy(method="weighted_mean", accumulator_dtype="float32"),
        rejection=RejectionPolicy(
            method="winsorized_sigma",
            low_sigma=3.0,
            high_sigma=3.0,
            min_samples=3,
            max_reject_fraction=0.5,
        ),
        output_maps=OutputMapPolicy(
            coverage=True,
            weight=True,
            low_rejection=True,
            high_rejection=True,
        ),
        weights={
            frame_id: float(weights[active_indices[index]])
            for index, frame_id in enumerate(active_frame_ids)
        },
    )
    expected = CPUStackEngine(tile_size=2).stack(
        request,
        {
            frame_id: ArraySource(frames[active_indices[index]])
            for index, frame_id in enumerate(active_frame_ids)
        },
    )

    fake_stack = FakeResidentStack(frames)
    master, weight, coverage, low, high, timing = (
        _integrate_resident_hardened_winsorized_with_cpu_stack_engine(
            fake_stack,
            frame_records,
            weights,
            width=6,
            height=5,
            low_sigma=3.0,
            high_sigma=3.0,
            min_samples=3,
            max_reject_fraction=0.5,
            tile_size=2,
        )
    )

    assert np.allclose(master, expected.master, rtol=0.0, atol=0.0)
    assert np.allclose(weight, expected.weight_map, rtol=0.0, atol=0.0)
    assert np.allclose(coverage, expected.coverage_map, rtol=0.0, atol=0.0)
    assert np.allclose(low, expected.low_rejection_map, rtol=0.0, atol=0.0)
    assert np.allclose(high, expected.high_rejection_map, rtol=0.0, atol=0.0)
    assert timing["hardened_execution_route"] == "cpu_stack_engine_segmented_resident_download"
    assert timing["frame_count"] == 260
    assert timing["active_frame_count"] == 259
    assert timing["zero_weight_skipped_frame_count"] == 1
    assert timing["stack_engine_request_frame_count"] == 259
    assert timing["tile_size"] == 2
    assert timing["result_contract_passed"] is True
    assert timing["batch_tile_download_available"] is True
    assert timing["batch_tile_download_native_available"] is True
    assert timing["batch_tile_download_used"] is True
    assert timing["batch_tile_download_call_count"] == 9
    assert timing["single_frame_tile_download_call_count"] == 0
    assert len(fake_stack.batch_download_calls) == 9
    assert all(5 not in call[0] for call in fake_stack.batch_download_calls)
    assert all(len(call[0]) == 259 for call in fake_stack.batch_download_calls)
    assert not fake_stack.download_calls


def test_resident_segmented_cpu_hardened_fallback_keeps_single_frame_download_escape_hatch():
    frames = [
        np.full((4, 4), 10.0 + index, dtype=np.float32)
        for index in range(6)
    ]

    class FakeResidentStackWithoutBatch:
        width = 4
        height = 4

        def __init__(self, data: list[np.ndarray]):
            self.data = data
            self.download_calls: list[tuple[int, int, int, int, int]] = []

        def download_frame_tile(self, frame_index: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
            self.download_calls.append((frame_index, x0, y0, x1, y1))
            return self.data[frame_index][y0:y1, x0:x1]

    frame_records = [{"id": f"f{index:03d}"} for index in range(len(frames))]
    fake_stack = FakeResidentStackWithoutBatch(frames)
    master, weight, coverage, low, high, timing = (
        _integrate_resident_hardened_winsorized_with_cpu_stack_engine(
            fake_stack,
            frame_records,
            np.ones((len(frames),), dtype=np.float32),
            width=4,
            height=4,
            low_sigma=3.0,
            high_sigma=3.0,
            min_samples=3,
            max_reject_fraction=0.5,
            tile_size=2,
        )
    )

    assert np.all(np.isfinite(master))
    assert np.all(weight == 6.0)
    assert np.all(coverage == 6.0)
    assert np.count_nonzero(low) == 0
    assert np.count_nonzero(high) == 0
    assert timing["batch_tile_download_available"] is False
    assert timing["batch_tile_download_native_available"] is False
    assert timing["batch_tile_download_used"] is False
    assert timing["batch_tile_download_call_count"] == 0
    assert timing["single_frame_tile_download_call_count"] == 24
    assert len(fake_stack.download_calls) == 24


def test_resident_segmented_cpu_hardened_fallback_requires_positive_weight_frame():
    frames = [np.full((2, 2), 10.0 + index, dtype=np.float32) for index in range(3)]

    class FakeResidentStack:
        width = 2
        height = 2

        def __init__(self, data: list[np.ndarray]):
            self.data = data

        def download_frame_tile(self, frame_index: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
            return self.data[frame_index][y0:y1, x0:x1]

    with pytest.raises(ValueError, match="at least one positive-weight frame"):
        _integrate_resident_hardened_winsorized_with_cpu_stack_engine(
            FakeResidentStack(frames),
            [{"id": f"f{index:03d}"} for index in range(len(frames))],
            np.zeros((len(frames),), dtype=np.float32),
            width=2,
            height=2,
            low_sigma=3.0,
            high_sigma=3.0,
            min_samples=3,
            max_reject_fraction=0.5,
            tile_size=2,
        )


def test_resident_auto_large_stack_default_rejection_guard_is_coverage_preserving():
    value, source, details = _resolve_resident_rejection_max_fraction(
        rejection_mode="winsorized_sigma",
        requested_resident_winsorized_mode="auto",
        frame_count=200,
        dispatch_mode="stack",
        resident_output_maps="audit",
        tile_local_policy_mode="record",
        base_max_reject_fraction=0.5,
        base_source="implicit_default",
    )

    assert value == pytest.approx(0.015)
    assert source == "resident_auto_large_stack_coverage_guard"
    assert details["resident_auto_coverage_guard_applied"] is True
    assert details["base_max_reject_fraction"] == pytest.approx(0.5)
    assert details["effective_max_reject_fraction"] == pytest.approx(0.015)
    assert details["resident_auto_coverage_guard_frame_threshold"] == 64


def test_resident_auto_large_stack_preserves_explicit_rejection_guard():
    value, source, details = _resolve_resident_rejection_max_fraction(
        rejection_mode="winsorized_sigma",
        requested_resident_winsorized_mode="auto",
        frame_count=200,
        dispatch_mode="stack",
        resident_output_maps="audit",
        tile_local_policy_mode="record",
        base_max_reject_fraction=0.05,
        base_source="cli_override",
    )

    assert value == pytest.approx(0.05)
    assert source == "cli_override"
    assert details["resident_auto_coverage_guard_applied"] is False
    assert details["reason"] == "explicit_or_plan_rejection_guard_preserved"


def test_resident_auto_winsorized_contract_falls_back_for_minimal_maps():
    contract = _resident_winsorized_runtime_contract(
        rejection_mode="winsorized_sigma",
        resident_winsorized_mode="auto",
        frame_count=200,
        dispatch_mode="stack",
        hardened_available=True,
        resident_output_maps="minimal",
    )

    _validate_resident_winsorized_runtime_contract(contract)
    assert contract["requested_resident_winsorized_mode"] == "auto"
    assert contract["resident_winsorized_mode"] == "fast_approx"
    assert contract["resolution_reason"] == "auto_fast_minimal_output_maps_without_diagnostics"
    assert contract["resident_output_maps"] == "minimal"
    assert contract["hardened_requested"] is False


def test_resident_triangle_determinism_signatures_are_stable_and_sensitive():
    catalog = {
        "count": 3,
        "stored_count": 3,
        "grid_cols": 1,
        "grid_rows": 1,
        "candidates_per_cell": 3,
        "max_output_candidates": 3,
        "min_separation_px": 0.0,
        "catalog_sort_mode": "test_sort",
        "catalog_topk_mode": "test_topk",
        "x": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "y": np.array([4.0, 5.0, 6.0], dtype=np.float32),
        "flux": np.array([30.0, 20.0, 10.0], dtype=np.float32),
    }
    descriptor = {
        "count": 1,
        "raw_count": 1,
        "max_stars": 3,
        "neighbors": 3,
        "model": "test_descriptor",
        "descriptors": np.array([[0.1, 0.2]], dtype=np.float32),
        "indices": np.array([[0, 1, 2]], dtype=np.int32),
        "areas": np.array([4.0], dtype=np.float32),
    }
    fit = {
        "status": "ok",
        "model": "test_fit",
        "matrix": np.eye(3, dtype=np.float32),
        "inliers": 3,
        "rms_px": 0.25,
        "scale": 1.0,
        "rotation_rad": 0.0,
        "best_candidate_index": 7,
        "candidate_count": 11,
        "reference_descriptor_count": 1,
        "moving_descriptor_count": 1,
    }

    catalog_sig = _resident_catalog_signature(catalog)
    descriptor_sig = _resident_descriptor_signature(descriptor)
    fit_sig = _resident_fit_signature(fit)

    assert catalog_sig == _resident_catalog_signature(catalog)
    assert descriptor_sig == _resident_descriptor_signature(descriptor)
    assert fit_sig == _resident_fit_signature(fit)

    changed_catalog = dict(catalog)
    changed_catalog["flux"] = np.array([30.0, 19.0, 10.0], dtype=np.float32)
    assert catalog_sig["sha256"] != _resident_catalog_signature(changed_catalog)["sha256"]

    summary = _resident_triangle_determinism_summary(
        {
            "schema_version": 1,
            "signature_mode": "catalog_descriptor_fit_exact_float32_sha256",
            "thresholds": {
                "30.000000": {
                    "reference_catalog": catalog_sig,
                    "reference_descriptor": descriptor_sig,
                }
            },
            "moving": {
                "light_002": {
                    "moving_catalog": catalog_sig,
                    "selected_fit": fit_sig,
                    "trial_signature": {"sha256": "trial-a"},
                }
            },
        }
    )

    assert summary["signature_mode"] == "catalog_descriptor_fit_exact_float32_sha256"
    assert summary["moving_frame_count"] == 1
    assert summary["threshold_count"] == 1
    assert len(summary["moving_catalog_combined_sha256"]) == 64
    assert len(summary["selected_fit_combined_sha256"]) == 64


def test_resident_star_core_preselection_keeps_refit_seed_and_rejects_low_inlier_trap():
    seed_metrics = [
        {"seed_index": 0, "seed_inliers": 12, "seed_rms_px": 1.4, "star_core_metric": {"rms": 800.0}},
        {"seed_index": 1, "seed_inliers": 12, "seed_rms_px": 1.2, "star_core_metric": {"rms": 600.0}},
        {"seed_index": 2, "seed_inliers": 11, "seed_rms_px": 1.1, "star_core_metric": {"rms": 590.0}},
        {"seed_index": 3, "seed_inliers": 9, "seed_rms_px": 0.8, "star_core_metric": {"rms": 100.0}},
    ]

    selected, summary = _select_star_core_preselected_seed_indices(seed_metrics, max_count=3)

    assert selected == [0, 1, 2]
    assert summary["enabled"]
    assert summary["star_max_inliers"] == 12
    assert summary["star_min_inliers_for_core_metric"] == 10
    assert summary["selection_key"] == "pre_refine_star_core_rms_with_two_inlier_slack"


def test_resident_star_guarded_seed_prefers_star_core_metric_with_inlier_slack():
    seed_metrics = [
        {
            "seed_index": 0,
            "seed_rank": 0,
            "seed_inliers": 15,
            "seed_rms_px": 1.2,
            "metrics": {"rms": 82.0},
            "star_core_metric": {"rms": 640.0},
        },
        {
            "seed_index": 1,
            "seed_rank": 1,
            "seed_inliers": 13,
            "seed_rms_px": 1.3,
            "metrics": {"rms": 78.0},
            "star_core_metric": {"rms": 600.0},
        },
        {
            "seed_index": 2,
            "seed_rank": 2,
            "seed_inliers": 10,
            "seed_rms_px": 1.0,
            "metrics": {"rms": 76.0},
            "star_core_metric": {"rms": 590.0},
        },
    ]

    selected_index, guard = _select_star_guarded_seed(seed_metrics, pixel_selected_index=2)

    assert selected_index == 1
    assert guard["status"] == "replaced_pixel_metric_with_star_core_metric"
    assert guard["star_max_inliers"] == 15
    assert guard["star_min_inliers_for_core_metric"] == 13


def test_resident_similarity_auto_pierside_dispatches_prior_and_orientation():
    reference = {"path": "", "header_summary": {"PIERSIDE": "West"}}
    same_side = {"path": "", "header_summary": {"PIERSIDE": "W"}}
    flipped = {"path": "", "header_summary": {"PIERSIDE": "East"}}
    unknown = {"path": "", "header_summary": {}}

    same = _resident_similarity_frame_dispatch("auto_pierside", reference, same_side, {})
    flip = _resident_similarity_frame_dispatch("auto_pierside", reference, flipped, {})
    fallback = _resident_similarity_frame_dispatch("auto_pierside", reference, unknown, {})
    manual = _resident_similarity_frame_dispatch("ncc", reference, flipped, {})

    assert same["prior"] == "ncc"
    assert same["orientation_mode"] == "pierside_same"
    assert same["reference_pierside"] == "west"
    assert same["moving_pierside"] == "west"
    assert flip["prior"] == "none"
    assert flip["orientation_mode"] == "pierside_flipped"
    assert fallback["prior"] == "ncc"
    assert fallback["orientation_mode"] == "pierside_unknown"
    assert manual["prior"] == "ncc"
    assert manual["orientation_mode"] == "manual"


def test_resident_triangle_agreement_quality_scores_pixel_refinement():
    strong = _resident_triangle_agreement_quality(
        pixel_ncc=0.96,
        pixel_rms_adu=20.0,
        fit_rms_px=0.3,
        rms_scale_adu=200.0,
        min_score=0.5,
    )
    weak = _resident_triangle_agreement_quality(
        pixel_ncc=0.96,
        pixel_rms_adu=400.0,
        fit_rms_px=0.3,
        rms_scale_adu=200.0,
        min_score=0.5,
    )
    unavailable = _resident_triangle_agreement_quality(
        pixel_ncc=np.nan,
        pixel_rms_adu=20.0,
        fit_rms_px=0.3,
        rms_scale_adu=200.0,
        min_score=None,
    )

    assert strong["status"] == "ok"
    assert strong["score"] > weak["score"]
    assert weak["status"] == "failed"
    assert weak["reason"] == "below_min_score"
    assert unavailable["status"] == "unavailable"
    assert unavailable["reason"] == "pixel_ncc_unavailable"


def test_resident_triangle_agreement_policy_can_downweight_without_hard_failure():
    weak = _resident_triangle_agreement_quality(
        pixel_ncc=0.96,
        pixel_rms_adu=400.0,
        fit_rms_px=0.3,
        rms_scale_adu=200.0,
        min_score=0.5,
    )

    hard_fail = _resident_triangle_agreement_policy(weak, "fail")
    downweight = _resident_triangle_agreement_policy(weak, "downweight")
    flagged = _resident_triangle_agreement_policy(weak, "flag")

    assert hard_fail["hard_failure"] is True
    assert hard_fail["weight_multiplier"] == 1.0
    assert downweight["hard_failure"] is False
    assert downweight["status"] == "downweighted"
    assert downweight["weight_multiplier"] == weak["score"] / weak["min_score"]
    assert flagged["hard_failure"] is False
    assert flagged["status"] == "flagged"
    assert flagged["weight_multiplier"] == 1.0


def test_resident_registration_motion_weighting_downweights_translation_outlier():
    matrices = [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 48.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ]

    summary = _resident_registration_motion_weighting(
        ["F001", "F002", "F003", "F004"],
        matrices,
        [1.0, 1.0, 1.0, 1.0],
        mode="translation_mad",
        threshold_sigma=8.0,
        min_weight=0.05,
        power=2.0,
        scale_floor_px=1.0,
    )

    assert summary["enabled"] is True
    assert summary["eligible_frame_count"] == 4
    assert summary["downweighted_frame_count"] == 1
    assert summary["multipliers"][:3] == [1.0, 1.0, 1.0]
    assert 0.05 <= summary["multipliers"][3] < 1.0
    outlier = summary["frame_results"][3]
    assert outlier["threshold_exceeded"] is True
    assert outlier["weight_after_motion"] < outlier["weight_before_motion"]


def test_resident_registration_motion_weighting_off_preserves_weights():
    matrices = [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 48.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ]

    summary = _resident_registration_motion_weighting(
        ["F001", "F002"],
        matrices,
        [1.0, 1.0],
        mode="off",
    )

    assert summary["enabled"] is False
    assert summary["multipliers"] == [1.0, 1.0]
    assert summary["downweighted_frame_count"] == 0


def test_resident_triangle_translation_refine_uses_catalog_median_translation():
    reference = {
        "stored_count": 4,
        "x": np.asarray([10.0, 20.0, 30.0, 40.0], dtype=np.float32),
        "y": np.asarray([11.0, 22.0, 33.0, 44.0], dtype=np.float32),
    }
    moving = {
        "stored_count": 4,
        "x": np.asarray([7.0001, 17.0002, 27.0003, 37.0004], dtype=np.float32),
        "y": np.asarray([11.008, 22.010, 33.012, 44.014], dtype=np.float32),
    }
    seed = [[1.0, 0.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    result = _resident_triangle_translation_refine(
        reference,
        moving,
        seed,
        tolerance_px=0.1,
        min_inliers=3,
        max_correction_px=0.05,
    )

    assert result["applied"] is True
    assert result["status"] == "applied"
    assert result["inliers"] == 4
    assert abs(result["matrix"][0][2] - 2.99975) < 1e-4
    assert abs(result["matrix"][1][2] + 0.011) < 1e-4
    assert 0.010 < result["correction_px"] < 0.012
    assert result["rms_px"] < 0.003
    assert result["iterations"] >= 1
    assert result["initial_rms_px"] > result["rms_px"]


def test_resident_triangle_translation_refine_iterates_to_reduce_seed_rms():
    reference = {
        "stored_count": 4,
        "x": np.asarray([10.0, 20.0, 30.0, 40.0], dtype=np.float32),
        "y": np.asarray([12.0, 24.0, 36.0, 48.0], dtype=np.float32),
    }
    moving = {
        "stored_count": 4,
        "x": np.asarray([9.0, 19.0, 29.0, 39.0], dtype=np.float32),
        "y": np.asarray([12.0, 24.0, 36.0, 48.0], dtype=np.float32),
    }
    seed = [[1.0, 0.0, 0.72], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    result = _resident_triangle_translation_refine(
        reference,
        moving,
        seed,
        tolerance_px=0.31,
        min_inliers=4,
        max_correction_px=0.5,
        iterations=2,
    )

    assert result["applied"] is True
    assert result["inliers"] == 4
    assert result["iterations"] >= 1
    assert abs(result["matrix"][0][2] - 1.0) < 1e-6
    assert result["initial_rms_px"] > 0.25
    assert result["rms_px"] < 1e-6


def test_resident_triangle_translation_refine_rejects_large_correction():
    reference = {
        "stored_count": 3,
        "x": np.asarray([10.0, 20.0, 30.0], dtype=np.float32),
        "y": np.asarray([10.0, 20.0, 30.0], dtype=np.float32),
    }
    moving = {
        "stored_count": 3,
        "x": np.asarray([6.8, 16.8, 26.8], dtype=np.float32),
        "y": np.asarray([10.0, 20.0, 30.0], dtype=np.float32),
    }
    seed = [[1.0, 0.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    result = _resident_triangle_translation_refine(
        reference,
        moving,
        seed,
        tolerance_px=0.5,
        min_inliers=3,
        max_correction_px=0.05,
    )

    assert result["applied"] is False
    assert result["status"] == "correction_exceeds_limit"
    assert result["matrix"] == seed
    assert abs(result["correction_px"] - 0.2) < 1e-5


def test_resident_refine_catalog_centroids_uses_resident_tiles():
    yy, xx = np.mgrid[0:21, 0:21]
    image = np.full((21, 21), 10.0, dtype=np.float32)
    image += 100.0 * np.exp(-(((xx - 9.35) ** 2 + (yy - 11.65) ** 2) / (2.0 * 1.2**2))).astype(np.float32)

    class FakeStack:
        width = image.shape[1]
        height = image.shape[0]

        def download_frame_tile(self, _index, x0, y0, x1, y1):
            return image[y0:y1, x0:x1]

    catalog = {
        "stored_count": 1,
        "x": np.asarray([9.0], dtype=np.float32),
        "y": np.asarray([12.0], dtype=np.float32),
        "flux": np.asarray([110.0], dtype=np.float32),
    }

    refined, summary = _resident_refine_catalog_centroids_from_stack(FakeStack(), 0, catalog, radius=4)

    assert summary["status"] == "ok"
    assert summary["refined_count"] == 1
    assert abs(float(refined["x"][0]) - 9.35) < 0.05
    assert abs(float(refined["y"][0]) - 11.65) < 0.05
    assert summary["max_shift_px"] > 0.4


def test_frame_weight_proposal_loader_accepts_list_and_object(tmp_path: Path):
    list_path = tmp_path / "proposal_list.json"
    write_json(
        list_path,
        {
            "artifact_type": "frame_weight_proposal",
            "method": "control_ratio",
            "source_integration_audit": "audit.json",
            "frame_multipliers": [
                {"frame_id": "F001", "multiplier": 0.25, "reason": "localized contribution"},
                {"frame_id": "F002", "multiplier": 1.0},
            ],
        },
    )
    proposal = _load_frame_weight_proposal(list_path)

    assert proposal["enabled"] is True
    assert proposal["path"] == str(list_path)
    assert proposal["frame_count"] == 2
    assert proposal["frame_multipliers"] == {"F001": 0.25, "F002": 1.0}
    assert proposal["rows"][0]["reason"] == "localized contribution"

    object_path = tmp_path / "proposal_object.json"
    write_json(object_path, {"frame_multipliers": {"F003": 0.5}})
    object_proposal = _load_frame_weight_proposal(object_path)

    assert object_proposal["frame_count"] == 1
    assert object_proposal["rows"][0]["frame_id"] == "F003"
    assert object_proposal["rows"][0]["multiplier"] == 0.5


def test_tile_local_policy_replay_loader_validates_contract(tmp_path: Path):
    replay_path = tmp_path / "tile_local_replay.json"
    write_json(
        replay_path,
        {
            "artifact_type": "tile_local_policy_replay",
            "target_group": "focus",
            "residual_stat": "signed_mean",
            "target_frame_ids": ["F001", "F002"],
            "summary": {
                "recommendation": "tile_local_replay_promising",
                "known_direction_tiles": 1,
                "moves_toward_reference": 1,
                "boost_tiles": 1,
                "mean_abs_residual_before": 0.1,
                "mean_abs_residual_after": 0.02,
            },
            "tiles": [
                {
                    "tile_index": 3,
                    "extent": {"x0": 4, "y0": 5, "x1": 12, "y1": 16},
                    "target_group": "focus",
                    "action": "boost",
                    "multiplier": 2.0,
                    "clamped": True,
                    "selected_frame_row_count": 2,
                    "canonical_delta_contribution_adu": 5.0,
                    "signed_residual_reference_units_before": -0.1,
                    "signed_residual_reference_units_after": -0.02,
                    "moves_toward_reference": True,
                }
            ],
        },
    )

    contract = _load_tile_local_policy_replay(replay_path)

    assert contract["enabled"] is True
    assert contract["applied"] is False
    assert contract["application_status"] == "validated_not_applied"
    assert contract["target_group"] == "focus"
    assert contract["target_frame_count"] == 2
    assert contract["tile_count"] == 1
    assert contract["summary"]["recommendation"] == "tile_local_replay_promising"
    assert contract["tiles"][0]["extent"] == {"x0": 4, "y0": 5, "x1": 12, "y1": 16}
    assert contract["tiles"][0]["multiplier"] == 2.0


def test_tile_local_policy_application_arrays_build_apply_contract(tmp_path: Path):
    replay_path = tmp_path / "tile_local_replay.json"
    write_json(
        replay_path,
        {
            "artifact_type": "tile_local_policy_replay",
            "target_group": "focus",
            "residual_stat": "signed_mean",
            "target_frame_ids": ["F001", "F002"],
            "tiles": [
                {
                    "tile_index": 0,
                    "extent": {"x0": 1, "y0": 2, "x1": 6, "y1": 7},
                    "multiplier": 1.75,
                }
            ],
        },
    )
    contract = _load_tile_local_policy_replay(replay_path)

    target_mask, tile_extents, tile_multipliers, summary = _tile_local_policy_application_arrays(
        contract,
        [{"id": "F001"}, {"id": "F003"}],
        width=8,
        height=8,
    )

    assert target_mask.tolist() == [1, 0]
    assert tile_extents.tolist() == [[1, 2, 6, 7]]
    assert tile_multipliers.tolist() == [1.75]
    assert summary["native_method"] == "ResidentCalibratedStack.integrate_tile_local_mean"
    assert summary["target_frame_count_applied"] == 1
    assert summary["target_frame_ids_missing"] == ["F002"]
    assert summary["tile_count_applied"] == 1


def _two_dark_group_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "two_dark_groups"
    shape = (24, 24)
    _write_test_frame(root / "bias" / "bias_001.fits", "bias", np.zeros(shape, dtype=np.float32), 0.0)
    _write_test_frame(root / "dark" / "dark_060.fits", "dark", np.full(shape, 10.0, dtype=np.float32), 60.0)
    _write_test_frame(root / "dark" / "dark_120.fits", "dark", np.full(shape, 20.0, dtype=np.float32), 120.0)
    _write_test_frame(root / "flat" / "flat_001.fits", "flat", np.ones(shape, dtype=np.float32), 60.0)
    _write_test_frame(root / "light" / "light_060.fits", "light", np.full(shape, 100.0, dtype=np.float32), 60.0)
    _write_test_frame(root / "light" / "light_120.fits", "light", np.full(shape, 200.0, dtype=np.float32), 120.0)
    return root


def _write_u16_bzero_test_frame(path: Path, frame_type: str, data: np.ndarray, exposure: float = 60.0) -> None:
    header = fits.Header()
    header["IMAGETYP"] = frame_type
    header["FILTER"] = "H"
    header["EXPTIME"] = exposure
    header["GAIN"] = 100.0
    header["OFFSET"] = 20.0
    header["CCD-TEMP"] = -10.0
    header["XBINNING"] = 1
    header["YBINNING"] = 1
    physical = np.asarray(data, dtype=np.uint16)
    stored = (physical.astype(np.int32) - 32768).astype(np.int16)
    hdu = fits.PrimaryHDU(stored, header=header)
    hdu.header["BSCALE"] = 1.0
    hdu.header["BZERO"] = 32768.0
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu.writeto(path)


def _u16_gpu_decode_dataset(tmp_path: Path, *, light_count: int = 2) -> Path:
    root = tmp_path / "u16_gpu_decode"
    shape = (24, 24)
    yy, xx = np.indices(shape, dtype=np.uint16)
    _write_test_frame(root / "bias" / "bias_001.fits", "bias", np.zeros(shape, dtype=np.float32), 0.0)
    _write_test_frame(root / "dark" / "dark_001.fits", "dark", np.full(shape, 10.0, dtype=np.float32), 60.0)
    _write_test_frame(root / "flat" / "flat_001.fits", "flat", np.ones(shape, dtype=np.float32), 60.0)
    for index in range(light_count):
        _write_u16_bzero_test_frame(
            root / "light" / f"light_{index + 1:03d}.fits",
            "light",
            1000 + index * 5 + xx + yy,
            60.0,
        )
    return root


def _u16_gpu_reference_scout_dataset(tmp_path: Path, *, light_count: int = 3) -> Path:
    root = tmp_path / "u16_gpu_reference_scout"
    shape = (96, 96)
    yy, xx = np.indices(shape, dtype=np.float32)
    base = np.full(shape, 1200.0, dtype=np.float32) + 0.2 * xx + 0.1 * yy
    stars = (
        (12.0, 14.0, 4200.0),
        (27.0, 18.0, 5100.0),
        (44.0, 12.0, 4700.0),
        (70.0, 20.0, 5500.0),
        (84.0, 31.0, 4400.0),
        (17.0, 42.0, 4900.0),
        (37.0, 48.0, 5300.0),
        (61.0, 43.0, 4600.0),
        (79.0, 57.0, 5000.0),
        (23.0, 70.0, 5600.0),
        (50.0, 78.0, 4800.0),
        (76.0, 82.0, 5200.0),
    )
    for x, y, flux in stars:
        base += flux * np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * 1.4**2)))
    background = np.full(shape, 1200.0, dtype=np.float32) + 0.2 * xx + 0.1 * yy
    _write_test_frame(root / "bias" / "bias_001.fits", "bias", np.zeros(shape, dtype=np.float32), 0.0)
    _write_test_frame(root / "dark" / "dark_001.fits", "dark", np.full(shape, 10.0, dtype=np.float32), 60.0)
    _write_test_frame(root / "flat" / "flat_001.fits", "flat", np.ones(shape, dtype=np.float32), 60.0)
    for index in range(light_count):
        dy, dx = ((0, 0), (2, -1), (-2, 2))[index % 3]
        shifted = np.roll(base, shift=(dy, dx), axis=(0, 1))
        if dy > 0:
            shifted[:dy, :] = background[:dy, :]
        elif dy < 0:
            shifted[dy:, :] = background[dy:, :]
        if dx > 0:
            shifted[:, :dx] = background[:, :dx]
        elif dx < 0:
            shifted[:, dx:] = background[:, dx:]
        light = np.clip(np.rint(shifted + index), 0, 65535).astype(np.uint16)
        _write_u16_bzero_test_frame(
            root / "light" / f"light_{index + 1:03d}.fits",
            "light",
            light,
            60.0,
        )
    return root


def _two_light_weight_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "weight_dataset"
    shape = (16, 16)
    yy, xx = np.indices(shape, dtype=np.float32)
    low_noise = np.full(shape, 100.0, dtype=np.float32) + 0.05 * xx + 0.03 * yy
    high_noise = np.full(shape, 100.0, dtype=np.float32) + 3.0 * ((xx % 4) - 1.5) + 2.0 * ((yy % 4) - 1.5)
    _write_test_frame(root / "bias" / "bias_001.fits", "bias", np.zeros(shape, dtype=np.float32), 0.0)
    _write_test_frame(root / "dark" / "dark_001.fits", "dark", np.zeros(shape, dtype=np.float32), 60.0)
    _write_test_frame(root / "flat" / "flat_001.fits", "flat", np.ones(shape, dtype=np.float32), 60.0)
    _write_test_frame(root / "light" / "light_low_noise.fits", "light", low_noise, 60.0)
    _write_test_frame(root / "light" / "light_high_noise.fits", "light", high_noise, 60.0)
    return root


def _two_light_cosmetic_cache_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "cosmetic_cache_dataset"
    shape = (16, 16)
    normal = np.full(shape, 100.0, dtype=np.float32)
    hot = normal.copy()
    hot[4, 5] = np.float32(10000.0)
    _write_test_frame(root / "bias" / "bias_001.fits", "bias", np.zeros(shape, dtype=np.float32), 0.0)
    _write_test_frame(root / "dark" / "dark_001.fits", "dark", np.zeros(shape, dtype=np.float32), 60.0)
    _write_test_frame(root / "flat" / "flat_001.fits", "flat", np.ones(shape, dtype=np.float32), 60.0)
    _write_test_frame(root / "light" / "light_normal.fits", "light", normal, 60.0)
    _write_test_frame(root / "light" / "light_hot.fits", "light", hot, 60.0)
    return root


def _four_light_rejection_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "rejection_dataset"
    shape = (10, 12)
    yy, xx = np.indices(shape, dtype=np.float32)
    base = np.full(shape, 10.0, dtype=np.float32) + 0.05 * xx + 0.03 * yy
    frames = [
        base,
        base + np.float32(0.08),
        base - np.float32(0.06),
        base + np.float32(0.02),
    ]
    frames[3] = frames[3].copy()
    frames[3][2, 3] = 80.0
    frames[3][7, 8] = -120.0
    frames[2] = frames[2].copy()
    frames[2][1, 10] = 65.0

    _write_test_frame(root / "bias" / "bias_001.fits", "bias", np.zeros(shape, dtype=np.float32), 0.0)
    _write_test_frame(root / "dark" / "dark_001.fits", "dark", np.zeros(shape, dtype=np.float32), 60.0)
    _write_test_frame(root / "flat" / "flat_001.fits", "flat", np.ones(shape, dtype=np.float32), 60.0)
    for index, frame in enumerate(frames, start=1):
        _write_test_frame(root / "light" / f"light_{index:03d}.fits", "light", frame, 60.0)
    return root


def test_cli_resident_cuda_tile_local_policy_apply_mean_changes_target_tile(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    replay = tmp_path / "tile_local_replay.json"
    run = tmp_path / "resident_run_tile_local_apply"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    light_by_stem = {
        Path(frame["path"]).stem: frame for frame in plan_payload["frames"] if frame["frame_type"] == "light"
    }
    high_id = str(light_by_stem["light_high_noise"]["id"])
    write_json(
        replay,
        {
            "artifact_type": "tile_local_policy_replay",
            "target_group": "focus",
            "residual_stat": "signed_mean",
            "target_frame_ids": [high_id],
            "summary": {
                "recommendation": "tile_local_replay_promising",
                "known_direction_tiles": 1,
                "moves_toward_reference": 1,
                "boost_tiles": 1,
            },
            "tiles": [
                {
                    "tile_index": 0,
                    "extent": {"x0": 0, "y0": 0, "x1": 8, "y1": 8},
                    "target_group": "focus",
                    "action": "boost",
                    "multiplier": 2.0,
                    "selected_frame_row_count": 1,
                    "canonical_delta_contribution_adu": 1.0,
                    "signed_residual_reference_units_before": -0.2,
                    "signed_residual_reference_units_after": -0.1,
                    "moves_toward_reference": True,
                }
            ],
        },
    )

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-tile-local-policy-replay",
            str(replay),
            "--resident-tile-local-policy-mode",
            "apply_mean",
        ]
    ) == 0

    low = read_fits_data(dataset / "light" / "light_low_noise.fits", dtype=np.float32)
    high = read_fits_data(dataset / "light" / "light_high_noise.fits", dtype=np.float32)
    expected = ((low + high) / 2.0).astype(np.float32)
    expected[:8, :8] = ((low[:8, :8] + 2.0 * high[:8, :8]) / 3.0).astype(np.float32)
    master = read_fits_data(run / "integration" / "resident_master_H.fits", dtype=np.float32)
    resident = read_json(run / "resident_artifacts.json")
    integration = read_json(run / "integration_results.json")
    tile_local = resident["artifacts"][0]["resident_integration_weighting"]["tile_local_policy_replay"]

    assert tile_local["enabled"] is True
    assert tile_local["requested_mode"] == "apply_mean"
    assert tile_local["effective_mode"] == "apply_mean"
    assert tile_local["applied"] is True
    assert tile_local["application_status"] == "applied_mean_rejection_none"
    assert tile_local["target_frame_count_applied"] == 1
    assert tile_local["tile_count_applied"] == 1
    assert tile_local["native_timing_s"]["timing_model"] == "native_resident_tile_local_weighted_mean_one_sync"
    assert any("tile-local policy replay was applied" in warning for warning in integration["warnings"])
    assert np.allclose(master, expected, rtol=2e-5, atol=2e-5)


def test_cli_resident_cuda_tile_local_policy_apply_winsorized_sigma_records_rejection_maps(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    replay = tmp_path / "tile_local_replay.json"
    run = tmp_path / "resident_run_tile_local_apply_sigma"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    light_by_stem = {
        Path(frame["path"]).stem: frame for frame in plan_payload["frames"] if frame["frame_type"] == "light"
    }
    high_id = str(light_by_stem["light_high_noise"]["id"])
    write_json(
        replay,
        {
            "artifact_type": "tile_local_policy_replay",
            "target_group": "focus",
            "residual_stat": "signed_mean",
            "target_frame_ids": [high_id],
            "tiles": [
                {
                    "tile_index": 0,
                    "extent": {"x0": 0, "y0": 0, "x1": 8, "y1": 8},
                    "target_group": "focus",
                    "action": "boost",
                    "multiplier": 2.0,
                }
            ],
        },
    )

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "winsorized_sigma",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-tile-local-policy-replay",
            str(replay),
            "--resident-tile-local-policy-mode",
            "apply",
        ]
    ) == 0

    resident = read_json(run / "resident_artifacts.json")
    integration = read_json(run / "integration_results.json")
    output = integration["outputs"][0]
    tile_local = resident["artifacts"][0]["resident_integration_weighting"]["tile_local_policy_replay"]

    assert tile_local["enabled"] is True
    assert tile_local["requested_mode"] == "apply"
    assert tile_local["effective_mode"] == "apply"
    assert tile_local["applied"] is True
    assert tile_local["application_status"] == "applied_winsorized_sigma"
    assert tile_local["native_method"] == "ResidentCalibratedStack.integrate_tile_local_sigma_clip"
    assert tile_local["native_timing_s"]["timing_model"] == "native_resident_tile_local_sigma_clip_one_sync"
    assert tile_local["native_timing_s"]["rejection"] == "winsorized_sigma"
    assert output["coverage_map_path"] is not None
    assert output["low_rejection_map_path"] is not None
    assert output["high_rejection_map_path"] is not None
    assert Path(output["coverage_map_path"]).exists()
    assert Path(output["low_rejection_map_path"]).exists()
    assert Path(output["high_rejection_map_path"]).exists()
    assert any("tile-local policy replay was applied to winsorized_sigma" in warning for warning in integration["warnings"])


def test_cli_resident_cuda_hardened_winsorized_matches_cpu_baseline(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _four_light_rejection_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_hardened_winsorized"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "winsorized_sigma",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-integration-dispatch",
            "auto",
        ]
    ) == 0

    light_frames = [
        read_fits_data(path, dtype=np.float32)
        for path in sorted((dataset / "light").glob("light_*.fits"))
    ]
    expected_master, expected_weight, expected_coverage, expected_low, expected_high = (
        weighted_integrate_stack(
            np.stack(light_frames, axis=0),
            rejection="winsorized_sigma",
            low_sigma=3.0,
            high_sigma=3.0,
        )
    )

    integration = read_json(run / "integration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    contract = read_json(run / "resident_result_contract.json")
    output = integration["outputs"][0]
    artifact = resident["artifacts"][0]
    descriptor = output["integration_rejection"]
    dispatch = artifact["resident_integration_dispatch"]
    winsorized_contract = output["resident_winsorized_contract"]
    hardened_timing = output["hardened_winsorized_timing_s"]

    master = read_fits_data(Path(output["master_path"]), dtype=np.float32)
    weight = read_fits_data(Path(output["weight_map_path"]), dtype=np.float32)
    coverage = read_fits_data(Path(output["coverage_map_path"]), dtype=np.float32)
    low_reject = read_fits_data(Path(output["low_rejection_map_path"]), dtype=np.float32)
    high_reject = read_fits_data(Path(output["high_rejection_map_path"]), dtype=np.float32)

    assert descriptor["resident_winsorized_mode"] == "hardened_cpu_parity"
    assert descriptor["min_samples"] == 3
    assert descriptor["max_reject_fraction"] == 0.5
    assert descriptor["cpu_baseline_parity"] is True
    assert descriptor["approximation"] is False
    assert artifact["integration_rejection"] == descriptor
    assert integration["rejection_semantics"] == descriptor
    assert integration["requested_resident_winsorized_mode"] == "auto"
    assert integration["resident_winsorized_mode"] == "hardened_cpu_parity"
    assert integration["resident_winsorized_modes"] == ["hardened_cpu_parity"]
    assert dispatch["effective_mode"] == "stack"
    assert dispatch["selection_reason"] == "auto_stack_winsorized_auto_may_select_hardened"
    assert dispatch["requested_resident_winsorized_mode"] == "auto"
    assert dispatch["resident_winsorized_mode"] == "hardened_cpu_parity"
    assert dispatch["resident_winsorized_contract"] == winsorized_contract
    assert winsorized_contract["requested_resident_winsorized_mode"] == "auto"
    assert winsorized_contract["hardened_requested"] is True
    assert winsorized_contract["resolution_reason"] == "auto_hardened_frame_count_within_limit"
    assert winsorized_contract["frame_count"] == 4
    assert winsorized_contract["min_samples"] == 3
    assert winsorized_contract["max_reject_fraction"] == 0.5
    assert winsorized_contract["auto_hardened_frame_limit"] == (
        RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT
    )
    assert winsorized_contract["hardened_frame_limit"] == (
        RESIDENT_WINSORIZED_SIGMA_HARDENED_NATIVE_FRAME_LIMIT
    )
    assert winsorized_contract["frame_limit_ok"] is True
    assert winsorized_contract["dispatch_ok"] is True
    assert winsorized_contract["requires_stack_dispatch"] is True
    assert dispatch["hardened_winsorized_timing_s"] == hardened_timing
    assert hardened_timing["native_method"] == "ResidentCalibratedStack.integrate_hardened_winsorized_sigma"
    assert hardened_timing["resident_winsorized_mode"] == "hardened_cpu_parity"
    assert hardened_timing["min_samples"] == 3
    assert hardened_timing["max_reject_fraction"] == 0.5
    assert hardened_timing["count_map_dtype_requested"] == "uint16"
    assert hardened_timing["count_map_dtype"] == "uint16"
    assert hardened_timing["frame_count"] == 4
    assert hardened_timing["native_kernel_frame_capacity"] == 256
    assert hardened_timing["native_kernel_capacity_selector"] == "small_256"
    assert hardened_timing["native_profile"]["schema_version"] == 1
    assert hardened_timing["native_profile"]["percentile_strategy"] == (
        "ascending_unique_quartile_quickselect_order_statistics"
    )
    assert hardened_timing["native_profile"]["winsorized_accumulation_order"] == "frame_axis_input_order"
    assert hardened_timing["native_profile"]["kernel_sync_s"] >= 0.0
    assert hardened_timing["native_profile"]["download_s"] >= 0.0
    assert hardened_timing["native_profile"]["unit_positive_weight_map_from_coverage"] is True
    assert hardened_timing["native_profile"]["weight_map_device_materialized"] is False
    assert (
        hardened_timing["native_profile"]["weight_map_download_source"]
        == "coverage_map_uint16_host_expand"
    )
    assert hardened_timing["native_profile"]["returned_arrays"] == 5
    assert hardened_timing["native_profile"]["device_downloaded_arrays"] == 4
    assert hardened_timing["native_profile"]["downloaded_arrays"] == 4
    assert hardened_timing["native_profile"]["downloaded_bytes"] == expected_master.size * (4 + 3 * 2)
    assert hardened_timing["native_profile"]["host_synthesized_bytes"] == expected_master.size * 4
    assert hardened_timing["pixel_count"] == expected_master.size
    assert hardened_timing["total_s"] >= 0.0
    if output["dq_map_stats_native_method"] == "resident_dq_map_count_maps_i16":
        assert output["dq_map_count_input_dtypes"] == {
            "coverage": "uint16",
            "low_rejection": "uint16",
            "high_rejection": "uint16",
            "geometric_warp_coverage": "float32",
        }
        assert artifact["dq_map_count_input_dtypes"] == output["dq_map_count_input_dtypes"]
    assert contract["passed"] is True
    assert any("auto-selected hardened median/IQR" in warning for warning in integration["warnings"])
    assert np.allclose(master, expected_master, rtol=2e-5, atol=2e-5)
    assert np.allclose(weight, expected_weight, rtol=2e-5, atol=2e-5)
    assert np.allclose(coverage, expected_coverage, rtol=0.0, atol=0.0)
    assert np.allclose(low_reject, expected_low, rtol=0.0, atol=0.0)
    assert np.allclose(high_reject, expected_high, rtol=0.0, atol=0.0)
    assert float(np.max(high_reject)) > 0.0
    assert float(np.max(low_reject)) > 0.0


def test_cli_resident_cuda_hardened_winsorized_minimal_output_master_only(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _four_light_rejection_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_hardened_winsorized_minimal"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "winsorized_sigma",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-integration-dispatch",
            "auto",
            "--resident-winsorized-mode",
            "hardened_cpu_parity",
            "--resident-output-maps",
            "minimal",
        ]
    ) == 0

    light_frames = [
        read_fits_data(path, dtype=np.float32)
        for path in sorted((dataset / "light").glob("light_*.fits"))
    ]
    expected_master, *_ = weighted_integrate_stack(
        np.stack(light_frames, axis=0),
        rejection="winsorized_sigma",
        low_sigma=3.0,
        high_sigma=3.0,
    )

    integration = read_json(run / "integration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    contract = read_json(run / "resident_result_contract.json")
    output = integration["outputs"][0]
    artifact = resident["artifacts"][0]
    dispatch = artifact["resident_integration_dispatch"]
    hardened_timing = output["hardened_winsorized_timing_s"]
    native_profile = hardened_timing["native_profile"]
    master = read_fits_data(Path(output["master_path"]), dtype=np.float32)

    assert np.allclose(master, expected_master, rtol=2e-5, atol=2e-5)
    assert contract["passed"] is True
    assert output["output_map_policy"]["mode"] == "minimal"
    assert output["output_map_policy"]["available"] == ["master"]
    assert output["weight_map_path"] is None
    assert output["coverage_map_path"] is None
    assert output["low_rejection_map_path"] is None
    assert output["high_rejection_map_path"] is None
    assert output["dq_map_path"] is None
    assert output["dq_summary"] is None
    assert artifact["weight_map_path"] is None
    assert artifact["coverage_map_path"] is None
    assert artifact["low_rejection_map_path"] is None
    assert artifact["high_rejection_map_path"] is None
    assert dispatch["effective_mode"] == "stack"
    assert dispatch["resident_winsorized_mode"] == "hardened_cpu_parity"
    assert dispatch["download_mode"] == "master_only"
    assert (
        dispatch["native_map_workspace_mode"]
        == "master_only_no_weight_or_diagnostic_device_maps"
    )
    assert dispatch["diagnostic_maps_downloaded"] is False
    assert dispatch["weight_map_downloaded"] is False
    assert hardened_timing["download_mode"] == "master_only"
    assert hardened_timing["count_map_dtype_requested"] == "uint16"
    assert hardened_timing["count_map_dtype"] == "uint16"
    assert native_profile["download_mode"] == "master_only"
    assert native_profile["diagnostic_maps_downloaded"] is False
    assert native_profile["weight_map_downloaded"] is False
    assert native_profile["downloaded_arrays"] == 1
    assert native_profile["downloaded_bytes"] == expected_master.size * 4


def test_cli_resident_cuda_run_smoke(small_fits_dataset, tmp_path: Path):
    cuda_module_or_skip()
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run"

    assert main(["scan", "--root", str(small_fits_dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--flat-floor",
            "0.05",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-registration",
            "translation_preview",
            "--reference-frame-id",
            "light_001",
            "--exclude-frame-id",
            "does_not_exist",
        ]
    ) == 0

    integration = read_json(run / "integration_results.json")
    registration = read_json(run / "registration_results.json")
    state = read_json(run / "run_state.json")
    resident = read_json(run / "resident_artifacts.json")
    run_timing = read_json(run / "run_timing.json")
    calibration = read_json(run / "calibration_artifacts.json")
    frame_accounting = read_json(run / "frame_accounting.json")
    resident_dq_lifecycle = read_json(run / "resident_dq_lifecycle.json")
    resident_memory_lifecycle = read_json(run / "resident_memory_lifecycle.json")
    resident_result_contract = read_json(run / "resident_result_contract.json")
    resident_calibration_contract = read_json(run / "resident_calibration_contract.json")
    local_norm_contract = read_json(run / "local_norm_contract.json")
    pipeline_contract = read_json(run / "pipeline_contract.json")
    auto_stack_contract = read_json(run / "stack_engine_contract.json")
    auto_warp_quality_contract = read_json(run / "warp_quality_contract.json")
    assert integration["source_stage"] == "resident_calibrated_stack"
    assert integration["outputs"][0]["backend"] == "cuda_resident_stack"
    assert integration["outputs"][0]["resident_registration"] == "translation_preview"
    assert integration["excluded_frame_tokens"] == ["does_not_exist"]
    assert integration["outputs"][0]["output_diagnostics"]["normalization_probe"]["method"]
    assert Path(integration["outputs"][0]["dq_map_path"]).exists()
    assert integration["outputs"][0]["dq_map_path"] == resident["artifacts"][0]["dq_map_path"]
    assert integration["outputs"][0]["dq_summary"] == resident["artifacts"][0]["dq_summary"]
    assert integration["outputs"][0]["resident_dq_lifecycle"]["path"] == str(
        run / "resident_dq_lifecycle.json"
    )
    assert resident["artifacts"][0]["resident_dq_lifecycle"]["path"] == str(
        run / "resident_dq_lifecycle.json"
    )
    assert resident_dq_lifecycle["summary"]["passed"] is True
    assert integration["resident_dq_lifecycle_summary"] == resident_dq_lifecycle["summary"]
    assert any(item["stage"] == "resident_dq_lifecycle" for item in state["artifacts"])
    assert resident_memory_lifecycle["artifact_type"] == "resident_memory_lifecycle"
    assert resident_memory_lifecycle["passed"] is True
    assert resident_memory_lifecycle["summary"]["group_count"] == 1
    assert resident_memory_lifecycle["summary"]["raw_all_frames_resident"] is False
    assert resident_memory_lifecycle["summary"]["calibrated_stack_resident"] is True
    assert resident_memory_lifecycle["summary"]["registered_cache_materialized_on_disk"] is False
    assert resident_memory_lifecycle["summary"]["max_estimated_peak_bytes"] == resident["artifacts"][0][
        "memory_estimate"
    ]["estimated_peak_bytes"]
    assert run_timing["resident_memory_lifecycle_path"] == "resident_memory_lifecycle.json"
    assert run_timing["resident_memory_lifecycle_summary"]["max_estimated_peak_bytes"] == (
        resident_memory_lifecycle["summary"]["max_estimated_peak_bytes"]
    )
    lifecycle_group = resident_memory_lifecycle["groups"][0]
    assert lifecycle_group["frame_count"] == len(resident["artifacts"][0]["frame_ids"])
    lifecycle_surfaces = {row["name"]: row for row in lifecycle_group["surfaces"]}
    assert lifecycle_surfaces["source_light_decode_host_prefetch"]["residence"] == "transient"
    assert lifecycle_surfaces["raw_light_device_upload_buffer"]["release_after"] == "calibrated_frame_store"
    assert lifecycle_surfaces["calibrated_resident_stack"]["residence"] == "resident_until_integration"
    assert lifecycle_surfaces["calibrated_resident_stack"]["release_after"] == "resident_integration_complete"
    assert lifecycle_surfaces["integration_output_workspace"]["estimated_bytes"] > 0
    assert any(item["stage"] == "resident_memory_lifecycle" for item in state["artifacts"])
    assert frame_accounting["sources"]["resident_dq_lifecycle"] is True
    assert frame_accounting["summary"]["resident_dq_lifecycle_present"] is True
    assert frame_accounting["summary"]["resident_dq_lifecycle_rows"] == resident_dq_lifecycle["summary"]["frame_count"]
    assert frame_accounting["summary"]["resident_dq_lifecycle_active_frames"] == resident_dq_lifecycle["summary"][
        "active_frame_count"
    ]
    assert frame_accounting["summary"]["resident_dq_lifecycle_masked_frames"] == resident_dq_lifecycle["summary"][
        "masked_frame_count"
    ]
    assert integration["outputs"][0]["master_path"] == resident["artifacts"][0]["master_path"]
    assert integration["outputs"][0]["weight_map_path"] == resident["artifacts"][0]["weight_map_path"]
    assert integration["outputs"][0]["coverage_map_path"] == resident["artifacts"][0]["coverage_map_path"]
    assert integration["outputs"][0]["low_rejection_map_path"] == resident["artifacts"][0]["low_rejection_map_path"]
    assert integration["outputs"][0]["high_rejection_map_path"] == resident["artifacts"][0]["high_rejection_map_path"]
    assert integration["outputs"][0]["stack_engine_surface_contract"]["passed"] is True
    assert integration["outputs"][0]["stack_engine_surface_contract"] == resident["artifacts"][0][
        "stack_engine_surface_contract"
    ]
    assert integration["outputs"][0]["stack_engine_surface_contract"]["stack_request"]["frame_ids"] == resident[
        "artifacts"
    ][0]["frame_ids"]
    dq_data = read_fits_data(integration["outputs"][0]["dq_map_path"])
    shape = resident["artifacts"][0]["shape"]
    assert dq_data.shape == (shape["height"], shape["width"])
    assert np.all(np.isfinite(dq_data))
    assert np.nanmax(dq_data) <= int(
        DQFlag.NO_DATA | DQFlag.WARP_EDGE | DQFlag.LOW_REJECTED | DQFlag.HIGH_REJECTED
    )
    with fits.open(integration["outputs"][0]["dq_map_path"]) as hdul:
        assert "WARP_EDGE" in hdul[0].header["DQFLAGS"]
    assert resident["artifacts"][0]["dq_flag_bits"]["warp_edge"] == int(DQFlag.WARP_EDGE)
    assert "valid" in integration["outputs"][0]["dq_summary"]
    assert registration["source_stage"] == "resident_calibrated_stack"
    assert registration["results"][0]["status"] == "reference"
    assert state["current_stage"] == "integration"
    assert "resident_registration" in state["completed_stages"]
    assert "resident_integration" in state["completed_stages"]
    assert resident["backend"] == "cuda_resident_stack"
    assert resident["policy"]["flat_floor"] == 0.05
    assert calibration["artifact_type"] == "resident_cuda_calibration_artifacts"
    assert calibration["source_stage"] == "resident_calibrated_stack"
    assert calibration["backend"] == "cuda_resident_stack"
    assert len(calibration["masters"]) >= 3
    assert len(calibration["calibrated_lights"]) == len(resident["artifacts"][0]["frame_ids"])
    assert all(item["status"] == "resident_in_vram" for item in calibration["calibrated_lights"])
    assert all(item["resident_dq_mask_contract"]["passed"] for item in calibration["calibrated_lights"])
    assert {
        tuple(item["resident_dq_mask_contract"]["contract_sources"])
        for item in calibration["calibrated_lights"]
    } == {("resident_source_dq_execution",)}
    assert {
        tuple(item["resident_dq_mask_contract"]["frame_mask_sources"])
        for item in calibration["calibrated_lights"]
    } == {("resident_frame_masks",)}
    assert all(item["resident_calibration_contract"]["passed"] for item in calibration["masters"].values())
    assert all(item["stack_engine_surface_contract"]["passed"] for item in calibration["masters"].values())
    assert all(item["stack_engine_surface_contract"]["stack_request"]["frame_ids"] for item in calibration["masters"].values())
    assert all(Path(item["dq_mask_path"]).exists() for item in calibration["masters"].values())
    assert all(item["resident_master_dq_contract"]["passed"] for item in calibration["masters"].values())
    assert all(item["dq_summary"].get("valid", 0) > 0 for item in calibration["masters"].values())
    assert all(
        item["stack_engine_dq_provenance"]["output_dq_summary"] == item["dq_summary"]
        for item in calibration["masters"].values()
    )
    assert resident_calibration_contract["artifact_type"] == "resident_cuda_calibration_contract"
    assert resident_calibration_contract["passed"] is True
    assert resident_calibration_contract["outputs"][0]["filter"] == "H"
    assert resident_result_contract["artifact_type"] == "resident_cuda_result_contract"
    assert resident_result_contract["passed"] is True
    assert resident_result_contract["outputs"][0]["filter"] == "H"
    assert resident_result_contract["outputs"][0]["backend"] == "cuda_resident_stack"
    assert local_norm_contract["artifact_type"] == "local_norm_contract"
    assert local_norm_contract["contract_surface"] == "resident_in_vram"
    assert local_norm_contract["passed"] is True
    assert any(item["stage"] == "local_norm_contract" for item in state["artifacts"])
    assert pipeline_contract["audit_type"] == "pipeline_invariant_contract"
    assert pipeline_contract["passed"] is True
    pipeline_checks = {item["name"]: item for item in pipeline_contract["checks"]}
    assert pipeline_checks["integration_resident_result_contract"]["passed"] is True
    assert pipeline_checks["resident_calibrated_light_embedded_dq_mask_contract"]["passed"] is True
    assert pipeline_checks["frame_accounting_resident_dq_lifecycle_contract"]["passed"] is True
    assert pipeline_checks["local_normalization_continuous_contract_audit"]["passed"] is True
    assert pipeline_contract["artifacts"]["local_norm_contract"]["attached"] is True
    assert any(item["stage"] == "pipeline_contract" for item in state["artifacts"])
    assert auto_stack_contract["audit_type"] == "stack_engine_default_contract"
    assert auto_stack_contract["passed"] is True
    assert auto_stack_contract["pipeline_contract_attached"] is True
    assert auto_stack_contract["pipeline_contract_source"] == "run_default"
    assert auto_stack_contract["pipeline_contract_dq_ledger"]["ready"] is True
    assert auto_stack_contract["default_promotion"]["ready"] is True
    assert any(item["stage"] == "stack_engine_contract" for item in state["artifacts"])
    assert auto_warp_quality_contract["artifact_type"] == "warp_quality_contract"
    assert auto_warp_quality_contract["contract_surface"] == "resident_in_vram"
    assert auto_warp_quality_contract["passed"] is True
    assert auto_warp_quality_contract["thresholds"]["min_valid_fraction"] == 0.75
    assert auto_warp_quality_contract["thresholds"]["max_skipped_frames"] == 10
    assert auto_warp_quality_contract["thresholds"]["require_artifacts"] is False
    assert auto_warp_quality_contract["thresholds"]["require_all_registered"] is True
    assert auto_warp_quality_contract["thresholds"]["pixel_verify"] is False
    assert auto_warp_quality_contract["summary"]["resident_active_frame_count"] >= 1
    assert any(item["stage"] == "warp_quality_contract" for item in state["artifacts"])
    assert (run / "warp_quality_contract.md").exists()
    stack_contract_out = tmp_path / "stack_engine_contract.json"
    assert (
        main(
            [
                "stack-engine-contract",
                "--run",
                str(run),
                "--scope",
                "all",
                "--expected-integration-engine",
                "cuda_resident_stack",
                "--out",
                str(stack_contract_out),
                "--require-default-ready",
            ]
        )
        == 0
    )
    stack_contract = read_json(stack_contract_out)
    assert stack_contract["resident_calibration_contract_attached"] is True
    assert stack_contract["resident_calibration_contract_source"] == "run_default"
    assert stack_contract["default_promotion"]["ready"] is True
    assert any(item["stage"] == "resident_calibration_contract" for item in state["artifacts"])
    assert resident["artifacts"][0]["resident_registration"]["mode"] == "translation_preview"
    assert resident["artifacts"][0]["output_diagnostics"]["clipping_probe"]["nonfinite_count"] == 0
    timing = resident["artifacts"][0]["timing_s"]
    fine_timing = resident["artifacts"][0]["fine_timing"]
    io_pipeline = resident["artifacts"][0]["resident_io_pipeline"]
    io_overlap = resident["artifacts"][0]["resident_io_overlap"]
    assert fine_timing["schema_version"] == 1
    assert io_pipeline["prefetch_frames"] == 2
    assert io_pipeline["prefetch_workers"] == 2
    assert io_pipeline["h2d_mode"] == "pinned_ring"
    assert io_pipeline["calibration_event_mode"] == "reused_stack_events"
    assert io_pipeline["calibration_event_modes"] == ["reused_stack_events"]
    assert io_pipeline["calibration_event_reuse"] is True
    assert io_pipeline["host_pinned_bytes"] > 0
    assert io_pipeline["prefetch_host_pinned_bytes"] > 0
    assert io_pipeline["prefetch_host_allocation_mode"] == "single_slab"
    assert io_pipeline["prefetch_host_allocation_count"] == 1
    assert io_pipeline["prefetch_host_allocation_fallback_reason"] == ""
    assert io_pipeline["stack_host_pinned_bytes"] == 0
    assert resident["artifacts"][0]["resident_warp_scratch_bytes"] >= 0
    assert io_pipeline["warp_scratch_bytes"] == resident["artifacts"][0]["resident_warp_scratch_bytes"]
    assert resident["artifacts"][0]["resident_warp_copy_mode"] == "default_stream_async_device_to_device"
    assert io_pipeline["warp_copy_mode"] == "default_stream_async_device_to_device"
    assert timing["light_read_decode"] >= 0.0
    assert timing["light_read_wait_wall"] == timing["light_read_decode"]
    assert timing["light_read_decode_worker"] >= 0.0
    assert timing["light_read_worker_cumulative"] == timing["light_read_decode_worker"]
    assert timing["light_fits_open"] >= 0.0
    assert timing["light_fits_open_worker_cumulative"] == timing["light_fits_open"]
    assert timing["light_fits_materialize_decode"] >= 0.0
    assert (
        timing["light_fits_materialize_decode_worker_cumulative"]
        == timing["light_fits_materialize_decode"]
    )
    assert timing["light_read_overlap_saved"] >= 0.0
    assert timing["light_host_copy_to_pinned"] >= 0.0
    assert timing["light_host_copy_to_pinned"] == 0.0
    assert timing["light_h2d"] >= 0.0
    assert timing["light_calibrate_store"] >= 0.0
    assert timing["light_h2d_calibrate_store"] >= 0.0
    assert timing["light_master_build_or_load_in_loop"] == timing["master_build_or_load"]
    assert timing["resident_registration_warp"] >= 0.0
    assert timing["light_loop_unaccounted"] >= 0.0
    assert timing["light_loop_unaccounted_without_master"] >= timing["light_loop_unaccounted"]
    assert fine_timing["seconds"]["light_read_decode_total"] == timing["light_read_decode"]
    assert fine_timing["seconds"]["light_read_decode_worker_total"] == timing["light_read_decode_worker"]
    assert fine_timing["seconds"]["light_read_overlap_saved"] == timing["light_read_overlap_saved"]
    assert fine_timing["seconds"]["light_fits_open_total"] == timing["light_fits_open"]
    assert fine_timing["seconds"]["light_fits_materialize_decode_total"] == timing["light_fits_materialize_decode"]
    assert fine_timing["seconds"]["light_host_copy_to_pinned_total"] == timing["light_host_copy_to_pinned"]
    assert fine_timing["seconds"]["light_h2d_total"] == timing["light_h2d"]
    assert fine_timing["seconds"]["light_calibrate_store_total"] == timing["light_calibrate_store"]
    assert fine_timing["seconds"]["light_h2d_calibrate_store_total"] == timing["light_h2d_calibrate_store"]
    assert fine_timing["seconds"]["light_master_build_or_load_in_loop"] == timing[
        "light_master_build_or_load_in_loop"
    ]
    assert fine_timing["seconds"]["light_loop_accounted"] >= fine_timing["seconds"][
        "light_loop_accounted_without_master"
    ]
    assert fine_timing["seconds"]["light_loop_unaccounted_without_master"] >= fine_timing["seconds"][
        "light_loop_unaccounted"
    ]
    assert fine_timing["seconds"]["resident_registration_warp_total"] == timing["resident_registration_warp"]
    assert io_overlap["schema_version"] == 1
    assert io_overlap["prefetch_enabled"] is True
    assert io_overlap["wall_clock_stage_s"] == timing["light_read_upload_calibrate"]
    assert io_overlap["consumer_read_wait_wall_s"] == timing["light_read_wait_wall"]
    assert io_overlap["worker_read_cumulative_s"] == timing["light_read_worker_cumulative"]
    assert io_overlap["overlap_saved_s"] == timing["light_read_overlap_saved"]


def test_cli_resident_cuda_run_simple_snr_weighting(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_simple_snr"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "simple_snr",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
        ]
    ) == 0

    integration = read_json(run / "integration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    weights = integration["frame_weights"]
    assert integration["weighting"] == "simple_snr"
    assert integration["outputs"][0]["weighting"] == "simple_snr"
    assert not any("winsorized" in warning for warning in integration["warnings"])
    weighting = resident["artifacts"][0]["resident_integration_weighting"]
    io_pipeline = resident["artifacts"][0]["resident_io_pipeline"]
    assert io_pipeline["calibration_batch_enabled"] is True
    assert io_pipeline["calibration_batch_multistream_enabled"] is True
    assert io_pipeline["calibration_batch_mode"] == "host_async_multistream_batch"
    assert io_pipeline["calibration_batch_requested_frames"] == 2
    assert io_pipeline["calibration_batch_requested_streams"] == 2
    assert io_pipeline["calibration_wave_requested_frames"] == 0
    assert io_pipeline["calibration_wave_effective_frames"] == 2
    assert io_pipeline["calibration_wave_enabled"] is False
    assert io_pipeline["calibration_wave_release_mode"] == "after_native_batch_sync"
    assert io_pipeline["calibration_batch_actual_stream_count"] == 2
    assert io_pipeline["calibration_batch_lane_buffer_bytes"] > 0
    assert io_pipeline["calibration_batch_frame_count"] == 2
    assert io_pipeline["calibration_batch_count"] == 1
    assert io_pipeline["calibration_batch_timing_model"] == "multi_stream_lanes_one_sync"
    assert io_pipeline["calibration_batch_native_total_s"] >= 0.0
    assert io_pipeline["calibration_batch_sync_s"] >= 0.0
    assert io_pipeline["calibration_event_mode"] == "reused_stack_lane_events"
    assert weighting["mode"] == "simple_snr"
    assert len(weighting["frame_results"]) == 2
    assert all(item["source_std"] is not None for item in weighting["frame_results"])
    by_std = sorted(weighting["frame_results"], key=lambda item: item["source_std"])
    assert by_std[0]["weight"] > by_std[-1]["weight"]
    assert max(weights.values()) > min(weights.values())


def test_cli_resident_cuda_run_applies_plan_source_dq_sidecar(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_source_dq_sidecar"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0

    sidecar = tmp_path / "source_dq" / "light_high_noise_dq.fits"
    dq = np.zeros((16, 16), dtype=np.float32)
    dq[4, 5] = float(int(DQFlag.HOT_PIXEL))
    write_fits_data(sidecar, dq)
    source_dq_manifest = tmp_path / "source_dq_manifest.json"
    write_json(
        source_dq_manifest,
        {
            "schema_version": 1,
            "artifact_type": "test_source_dq_manifest",
            "bindings": [
                {
                    "frame_path": str(Path("light") / "light_high_noise.fits"),
                    "dq_mask_path": str(sidecar.relative_to(tmp_path)),
                    "flag": "hot_pixel",
                    "flag_value": int(DQFlag.HOT_PIXEL),
                    "pixel": [4, 5],
                }
            ],
        },
    )
    assert (
        main(
            [
                "plan",
                "--manifest",
                str(manifest),
                "--out",
                str(plan),
                "--source-dq-manifest",
                str(source_dq_manifest),
            ]
        )
        == 0
    )
    plan_payload = read_json(plan)
    bound = [frame for frame in plan_payload["frames"] if frame.get("source_dq_mask_path")]
    assert len(bound) == 1
    assert Path(bound[0]["source_dq_mask_path"]) == sidecar

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-output-maps",
            "audit",
        ]
    ) == 0

    low = read_fits_data(dataset / "light" / "light_low_noise.fits", dtype=np.float32)
    high = read_fits_data(dataset / "light" / "light_high_noise.fits", dtype=np.float32)
    expected = ((low + high) / 2.0).astype(np.float32)
    expected[4, 5] = low[4, 5]
    integration = read_json(run / "integration_results.json")
    output = integration["outputs"][0]
    master = read_fits_data(Path(output["master_path"]), dtype=np.float32)
    weight = read_fits_data(Path(output["weight_map_path"]), dtype=np.float32)
    resident = read_json(run / "resident_artifacts.json")
    source_dq = resident["artifacts"][0]["source_dq_summary"]
    source_dq_execution = read_json(run / "resident_source_dq_execution.json")
    source_dq_execution_summary = source_dq_execution["summary"]

    assert np.allclose(master, expected, rtol=2e-5, atol=2e-5)
    assert weight[4, 5] == pytest.approx(1.0)
    assert weight[0, 0] == pytest.approx(2.0)
    assert output["dq_coverage_provenance"]["input_valid_samples_before_rejection"] == 511
    assert source_dq["passed"] is True
    assert source_dq["input_invalid_samples_before_rejection"] == 1
    assert source_dq["input_flagged_samples"] == 1
    assert source_dq["source_dq_flag_counts"] == {"hot_pixel": 1}
    assert source_dq["status_counts"]["applied"] == 1
    assert source_dq["status_counts"]["no_invalid_samples"] == 1
    assert source_dq_execution_summary["passed"] is True
    assert source_dq_execution_summary["execution_routes"] == ["resident_in_memory_mask_streaming"]
    assert source_dq_execution_summary["materializes_calibrated_dq_cache"] is False
    assert source_dq_execution_summary["input_invalid_samples_before_rejection"] == 1
    assert source_dq_execution["groups"][0]["streaming_memory"]["estimated_batch_mask_bytes"] == 512
    assert integration["resident_source_dq_execution_summary"]["passed"] is True
    assert any(item["stage"] == "resident_source_dq_execution" for item in read_json(run / "run_state.json")["artifacts"])
    pipeline_contract = build_pipeline_contract_audit(run)
    pipeline_checks = {item["name"]: item for item in pipeline_contract["checks"]}
    source_dq_effect = pipeline_contract["resident_source_dq_integration_effect"]
    assert pipeline_checks["resident_source_dq_integration_effect_contract"]["passed"] is True
    assert source_dq_effect["required"] is True
    assert source_dq_effect["status"] == "passed"
    assert source_dq_effect["expected_applied_invalid_samples"] == 1
    assert source_dq_effect["observed_integration_invalid_samples"] >= 1
    applied_rows = [row for row in source_dq["rows"] if row["status"] == "applied"]
    assert applied_rows[0]["sidecar_paths"] == [str(sidecar)]


def test_cli_resident_cuda_triangle_source_dq_feeds_registration_runtime_contract(
    tmp_path: Path,
):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "triangle_source_dq"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    sidecar = tmp_path / "source_dq" / "light_002_dq.fits"
    dq = np.zeros((72, 80), dtype=np.float32)
    dq[20, 25] = float(int(DQFlag.HOT_PIXEL))
    write_fits_data(sidecar, dq)
    source_dq_manifest = tmp_path / "source_dq_manifest.json"
    write_json(
        source_dq_manifest,
        {
            "schema_version": 1,
            "artifact_type": "test_source_dq_manifest",
            "bindings": [
                {
                    "frame_path": str(Path("light") / "light_002.fits"),
                    "dq_mask_path": str(sidecar.relative_to(tmp_path)),
                    "flag": "hot_pixel",
                    "flag_value": int(DQFlag.HOT_PIXEL),
                    "pixel": [20, 25],
                }
            ],
        },
    )
    assert (
        main(
            [
                "plan",
                "--manifest",
                str(manifest),
                "--out",
                str(plan),
                "--source-dq-manifest",
                str(source_dq_manifest),
            ]
        )
        == 0
    )
    plan_payload = read_json(plan)
    moving_frame_id = next(
        str(frame["id"])
        for frame in plan_payload["frames"]
        if Path(str(frame["path"])).name == "light_002.fits"
    )
    plan_payload.setdefault("registration_policy", {}).update(
        {
            "cuda_triangle_tolerance_px": 1.5,
            "cuda_triangle_descriptor_radius": 0.08,
            "cuda_triangle_neighbors": 5,
            "cuda_triangle_max_descriptors": 256,
            "cuda_triangle_pixel_refine": True,
            "cuda_triangle_pixel_refine_coarse_stride": 1,
            "cuda_triangle_pixel_refine_final_stride": 1,
            "cuda_triangle_min_pixel_ncc": 0.1,
        }
    )
    write_json(plan, plan_payload)

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "similarity_cuda_triangle",
            "--resident-star-threshold",
            "30",
            "--resident-star-max-candidates",
            "16",
            "--resident-star-tolerance-px",
            "1.5",
            "--resident-star-grid-cols",
            "4",
            "--resident-star-grid-rows",
            "4",
            "--resident-star-catalog-deterministic",
            "--resident-triangle-pixel-refine-final-stride",
            "2",
            "--resident-triangle-pixel-refine-fast-coarse",
            "--resident-warp-interpolation",
            "bilinear",
            "--resident-output-maps",
            "audit",
            "--reference-frame-id",
            "light_001",
            "--resident-mainline-framework-gate",
            "strict",
            "--resident-mainline-framework-scope",
            "source_dq_positive",
            "--resident-mainline-min-source-dq-invalid-samples",
            "1",
            "--resident-mainline-min-source-dq-applied-samples",
            "1",
        ]
    ) == 0

    source_dq_execution = read_json(run / "resident_source_dq_execution.json")
    registration = read_json(run / "registration_results.json")
    contract = read_json(run / "resident_registration_runtime_contract.json")
    mainline = read_json(run / "resident_mainline_framework.json")
    contract_checks = {check["name"]: check for check in contract["checks"]}
    registration_source_dq = registration["source_dq_registration_input_summary"]
    registration_rows = {row["frame_id"]: row for row in registration["results"]}
    target_registration_input = registration_rows[moving_frame_id]["source_dq_registration_input"]

    assert source_dq_execution["summary"]["input_invalid_samples_before_rejection"] == 1
    assert source_dq_execution["summary"]["applied_invalid_samples"] == 1
    assert registration_source_dq["available"] is True
    assert registration_source_dq["invalid_samples"] == 1
    assert registration_source_dq["applied_invalid_samples"] == 1
    assert registration_source_dq["pre_registration_catalog_visible_invalid_samples"] == 1
    assert registration_source_dq["required_invalid_samples_not_visible_to_registration_catalog"] == 0
    assert target_registration_input["invalid_samples"] == 1
    assert target_registration_input["applied_invalid_samples"] == 1
    assert target_registration_input["pre_registration_catalog_visible_invalid_samples"] == 1
    assert target_registration_input["catalog_input_semantics"] == (
        "source_dq_applied_before_registration_catalog"
    )
    assert contract["passed"] is True
    assert contract["summary"]["source_dq_positive"] is True
    assert contract["summary"]["source_dq_input_invalid_samples_before_rejection"] == 1
    assert contract["summary"]["source_dq_applied_invalid_samples"] == 1
    assert contract["summary"]["source_dq_pre_registration_catalog_visible_invalid_samples"] == 1
    assert contract["summary"]["registration_source_dq_input_available"] is True
    assert contract["summary"]["registration_source_dq_input_invalid_samples"] == 1
    assert contract["summary"]["registration_source_dq_input_applied_invalid_samples"] == 1
    assert (
        contract["summary"][
            "source_dq_required_invalid_samples_not_visible_to_registration_catalog"
        ]
        == 0
    )
    assert contract_checks["source_dq_registration_visibility_closes"]["passed"] is True
    assert contract_checks["registration_results_carry_source_dq_input_if_positive"]["passed"] is True
    assert contract_checks["registration_source_dq_input_matches_execution"]["passed"] is True
    assert mainline["passed"] is True
    assert mainline["framework_scope"] == "source_dq_positive"


def test_cli_resident_cuda_run_applies_calibration_artifact_dq_sidecar(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "rdq_art"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    plan_payload = read_json(plan)
    light_by_stem = {
        Path(frame["path"]).stem: frame for frame in plan_payload["frames"] if frame["frame_type"] == "light"
    }
    high_frame_id = str(light_by_stem["light_high_noise"]["id"])
    sidecar_rel = Path("source_dq") / "light_high_noise_dq.fits"
    sidecar = run / sidecar_rel
    dq = np.zeros((16, 16), dtype=np.float32)
    dq[4, 5] = float(int(DQFlag.HOT_PIXEL))
    write_fits_data(sidecar, dq)
    run.mkdir(parents=True, exist_ok=True)
    write_json(
        run / "calibration_artifacts.json",
        {
            "artifact_type": "calibration_artifacts",
            "calibrated_lights": [
                {
                    "frame_id": high_frame_id,
                    "path": str(run / "calibrated" / f"calibrated_{high_frame_id}.fits"),
                    "dq_mask_path": str(sidecar_rel),
                    "dq_summary": {"hot_pixel": 1},
                    "cosmetic_correction": {"enabled": True, "hot_pixels": 1, "cold_pixels": 0},
                }
            ],
        },
    )

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-output-maps",
            "audit",
        ]
    ) == 0

    low = read_fits_data(dataset / "light" / "light_low_noise.fits", dtype=np.float32)
    high = read_fits_data(dataset / "light" / "light_high_noise.fits", dtype=np.float32)
    expected = ((low + high) / 2.0).astype(np.float32)
    expected[4, 5] = low[4, 5]
    integration = read_json(run / "integration_results.json")
    output = integration["outputs"][0]
    master = read_fits_data(Path(output["master_path"]), dtype=np.float32)
    weight = read_fits_data(Path(output["weight_map_path"]), dtype=np.float32)
    resident = read_json(run / "resident_artifacts.json")
    artifact = resident["artifacts"][0]
    source_dq = artifact["source_dq_summary"]

    assert np.allclose(master, expected, rtol=2e-5, atol=2e-5)
    assert weight[4, 5] == pytest.approx(1.0)
    assert weight[0, 0] == pytest.approx(2.0)
    assert source_dq["passed"] is True
    assert source_dq["input_invalid_samples_before_rejection"] == 1
    assert source_dq["input_flagged_samples"] == 1
    assert source_dq["source_dq_flag_counts"] == {"hot_pixel": 1}
    assert source_dq["sidecar_source_counts"] == {"calibration_artifacts": 1}
    assert source_dq["sidecar_artifact_paths"] == [str(run / "calibration_artifacts.json")]
    assert artifact["source_dq_calibration_artifact_index"]["available"] is True
    assert artifact["source_dq_calibration_artifact_index"]["sidecar_frame_count"] == 1
    applied_rows = [row for row in source_dq["rows"] if row["status"] == "applied"]
    assert applied_rows[0]["sidecar_paths"] == [str(sidecar)]
    assert applied_rows[0]["sidecar_sources"] == ["calibration_artifacts"]
    assert applied_rows[0]["sidecar_artifact_paths"] == [str(run / "calibration_artifacts.json")]


def test_cli_resident_cuda_run_applies_inline_cosmetic_source_dq_without_cache(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_cosmetic_cache_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "rdq_inline_cosmetic"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-inline-source-dq",
            "cosmetic",
            "--resident-inline-source-dq-hot-sigma",
            "2.0",
            "--resident-inline-source-dq-cold-sigma",
            "8.0",
            "--resident-inline-source-dq-max-invalid-fraction",
            "0.01",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-output-maps",
            "audit",
        ]
    ) == 0

    integration = read_json(run / "integration_results.json")
    output = integration["outputs"][0]
    master = read_fits_data(Path(output["master_path"]), dtype=np.float32)
    weight = read_fits_data(Path(output["weight_map_path"]), dtype=np.float32)
    resident = read_json(run / "resident_artifacts.json")
    artifact = resident["artifacts"][0]
    source_dq = artifact["source_dq_summary"]
    strategy = read_json(run / "resident_source_dq_strategy.json")
    execution = read_json(run / "resident_source_dq_execution.json")
    timing = read_json(run / "run_timing.json")

    assert master[4, 5] == pytest.approx(100.0)
    assert weight[4, 5] == pytest.approx(1.0)
    assert weight[0, 0] == pytest.approx(2.0)
    assert source_dq["passed"] is True
    assert source_dq["input_invalid_samples_before_rejection"] == 1
    assert source_dq["source_dq_flag_counts"] == {"cosmetic_corrected": 1, "hot_pixel": 1}
    assert source_dq["sidecar_source_counts"] == {}
    assert source_dq["status_counts"]["applied"] == 1
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq"] == "cosmetic"
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_materializes_cache"] is False
    assert strategy["inline_source_dq"]["enabled"] is True
    assert strategy["inline_source_dq"]["mode"] == "cosmetic"
    assert strategy["inline_source_dq"]["detector"] == "glass.cpu.cosmetic.detect_isolated_cosmetic_defects"
    assert execution["summary"]["passed"] is True
    assert execution["summary"]["materializes_calibrated_dq_cache"] is False
    assert timing["resident_inline_source_dq"] == "cosmetic"
    assert not (run / "resident_source_dq_cache_route.json").exists()
    applied_rows = [row for row in source_dq["rows"] if row["status"] == "applied"]
    assert applied_rows[0]["inline_source_dq"] is True
    assert any(
        item["source_model"] == "inline_structure_cosmetic_source_dq"
        for item in applied_rows[0]["component_summaries"]
    )
    assert applied_rows[0]["inline_source_dq_detector"] == (
        "glass.cpu.cosmetic.detect_isolated_cosmetic_defects"
    )


def test_cli_resident_cuda_run_applies_inline_star_protected_cosmetic_source_dq(
    tmp_path: Path,
):
    cuda_module_or_skip()
    dataset = _two_light_cosmetic_cache_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "rdq_inline_cosmetic_star"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-inline-source-dq",
            "cosmetic_star",
            "--resident-inline-source-dq-hot-sigma",
            "2.0",
            "--resident-inline-source-dq-cold-sigma",
            "8.0",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-output-maps",
            "audit",
        ]
    ) == 0

    resident = read_json(run / "resident_artifacts.json")
    artifact = resident["artifacts"][0]
    source_dq = artifact["source_dq_summary"]
    strategy = read_json(run / "resident_source_dq_strategy.json")
    timing = read_json(run / "run_timing.json")

    assert source_dq["passed"] is True
    assert source_dq["input_invalid_samples_before_rejection"] == 1
    assert source_dq["source_dq_flag_counts"] == {"cosmetic_corrected": 1, "hot_pixel": 1}
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq"] == "cosmetic_star"
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_detector"] == (
        "glass.cpu.cosmetic.detect_star_protected_cosmetic_defects"
    )
    assert strategy["inline_source_dq"]["enabled"] is True
    assert strategy["inline_source_dq"]["mode"] == "cosmetic_star"
    assert strategy["inline_source_dq"]["detector"] == (
        "glass.cpu.cosmetic.detect_star_protected_cosmetic_defects"
    )
    assert timing["resident_inline_source_dq"] == "cosmetic_star"
    applied_rows = [row for row in source_dq["rows"] if row["status"] == "applied"]
    assert applied_rows[0]["inline_source_dq_detector"] == (
        "glass.cpu.cosmetic.detect_star_protected_cosmetic_defects"
    )
    assert any(
        item["source_model"] == "inline_star_protected_cosmetic_source_dq"
        for item in applied_rows[0]["component_summaries"]
    )


def test_cli_resident_cuda_run_applies_inline_cosmetic_cuda_source_dq_without_mask_upload(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_cosmetic_cache_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "rdq_inline_cosmetic_cuda"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-inline-source-dq",
            "cosmetic_cuda",
            "--resident-inline-source-dq-hot-sigma",
            "2.0",
            "--resident-inline-source-dq-cold-sigma",
            "8.0",
            "--resident-inline-source-dq-max-invalid-fraction",
            "0.01",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-output-maps",
            "audit",
        ]
    ) == 0

    integration = read_json(run / "integration_results.json")
    output = integration["outputs"][0]
    master = read_fits_data(Path(output["master_path"]), dtype=np.float32)
    weight = read_fits_data(Path(output["weight_map_path"]), dtype=np.float32)
    resident = read_json(run / "resident_artifacts.json")
    artifact = resident["artifacts"][0]
    source_dq = artifact["source_dq_summary"]
    strategy = read_json(run / "resident_source_dq_strategy.json")
    timing = read_json(run / "run_timing.json")

    assert master[4, 5] == pytest.approx(100.0)
    assert weight[4, 5] == pytest.approx(1.0)
    assert weight[0, 0] == pytest.approx(2.0)
    assert source_dq["passed"] is True
    assert source_dq["input_invalid_samples_before_rejection"] == 1
    assert source_dq["source_dq_flag_counts"] == {"cosmetic_corrected": 1, "hot_pixel": 1}
    assert source_dq["native_method"] == "ResidentCalibratedStack.apply_isolated_cosmetic_threshold_mask_frames"
    assert source_dq["native_methods"] == [
        "ResidentCalibratedStack.apply_isolated_cosmetic_threshold_mask_frames"
    ]
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq"] == "cosmetic_cuda"
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_detector"] == (
        "ResidentCalibratedStack.apply_isolated_cosmetic_threshold_mask_frame"
    )
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_threshold_source"] == (
        "cuda_resident_histogram_median_mad_scalar"
    )
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_threshold_stats_domain"] == (
        "resident_calibrated_frame"
    )
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_detector_execution"] == (
        "cuda_isolated_threshold_apply"
    )
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_max_invalid_fraction"] == pytest.approx(0.01)
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_high_fraction_guard_enabled"] is True
    assert strategy["inline_source_dq"]["mode"] == "cosmetic_cuda"
    assert strategy["inline_source_dq"]["detector"] == (
        "ResidentCalibratedStack.apply_isolated_cosmetic_threshold_mask_frame"
    )
    assert strategy["inline_source_dq"]["threshold_source"] == "cuda_resident_histogram_median_mad_scalar"
    assert strategy["inline_source_dq"]["max_invalid_fraction"] == pytest.approx(0.01)
    assert strategy["inline_source_dq"]["high_fraction_guard_enabled"] is True
    assert timing["resident_inline_source_dq"] == "cosmetic_cuda"
    assert timing["resident_inline_source_dq_max_invalid_fraction"] == pytest.approx(0.01)
    assert not (run / "resident_source_dq_cache_route.json").exists()
    applied_rows = [row for row in source_dq["rows"] if row["status"] == "applied"]
    assert len(applied_rows) == 1
    assert applied_rows[0]["native_method"] == (
        "ResidentCalibratedStack.apply_isolated_cosmetic_threshold_mask_frames"
    )
    assert applied_rows[0]["native"]["mask_upload_s"] == 0.0
    assert applied_rows[0]["native"]["batch_single_kernel_launch"] is True
    assert applied_rows[0]["native"]["batch_single_sync"] is True
    assert applied_rows[0]["detector_execution"] == "cuda_isolated_threshold_apply_batch"
    assert applied_rows[0]["threshold_source"] == "cuda_resident_histogram_median_mad_scalar"
    assert applied_rows[0]["threshold_stats_native_method"] == (
        "ResidentCalibratedStack.frames_histogram_robust_stats"
    )
    assert applied_rows[0]["threshold_stats_execution"] == (
        "cuda_histogram_quantile_batch_reused_buffers_then_host_bin_scan_scalar"
    )
    assert applied_rows[0]["threshold_stats_domain"] == "resident_calibrated_frame"
    assert applied_rows[0]["threshold_stats_materializes_host_frame"] is False
    assert applied_rows[0]["threshold_stats_bin_count"] == 4096
    assert applied_rows[0]["threshold_stats_histogram_download_bytes"] == 4096 * 8 * 2
    assert applied_rows[0]["threshold_stats_histogram_approximation"] is True
    assert applied_rows[0]["threshold_stats_batch_native_method"] == (
        "ResidentCalibratedStack.frames_histogram_robust_stats"
    )
    assert applied_rows[0]["threshold_stats_batch_frame_count"] == 2
    assert applied_rows[0]["threshold_stats_batch_reuses_device_work_buffers"] is True
    assert applied_rows[0]["threshold_stats_batch_histogram_download_bytes"] == 2 * 4096 * 8 * 2
    assert applied_rows[0]["component_summaries"][0]["source_model"] == (
        "inline_structure_cosmetic_cuda_thresholds"
    )
    assert applied_rows[0]["component_summaries"][0]["inline_source_dq_detector"] == (
        "ResidentCalibratedStack.apply_isolated_cosmetic_threshold_mask_frame"
    )
    assert applied_rows[0]["component_summaries"][0]["threshold_stats_batch_reuses_device_work_buffers"] is True
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_application_order"] == (
        "calibration_pre_registration"
    )
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_deferred_frame_count"] == 0
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_deferred_applied_frame_count"] == 0


def test_cli_resident_cuda_run_accepts_inline_star_protected_cosmetic_cuda_source_dq(
    tmp_path: Path,
):
    cuda_module_or_skip()
    dataset = _two_light_cosmetic_cache_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "rdq_inline_cosmetic_star_cuda"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-inline-source-dq",
            "cosmetic_star_cuda",
            "--resident-inline-source-dq-hot-sigma",
            "2.0",
            "--resident-inline-source-dq-cold-sigma",
            "8.0",
            "--resident-inline-source-dq-max-invalid-fraction",
            "0.01",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-output-maps",
            "audit",
        ]
    ) == 0

    resident = read_json(run / "resident_artifacts.json")
    artifact = resident["artifacts"][0]
    source_dq = artifact["source_dq_summary"]
    strategy = read_json(run / "resident_source_dq_strategy.json")
    timing = read_json(run / "run_timing.json")

    assert source_dq["passed"] is True
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq"] == "cosmetic_star_cuda"
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_detector"] == (
        "ResidentCalibratedStack.apply_star_protected_isolated_cosmetic_threshold_mask_frame"
    )
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_threshold_source"] == (
        "cuda_resident_histogram_median_mad_scalar"
    )
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_detector_execution"] == (
        "cuda_star_catalog_protected_isolated_threshold_apply"
    )
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_admission"] == "active_registered"
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_admission_policy_source"] == (
        "cuda_inline_default"
    )
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_star_catalog_deterministic"] is True
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_star_catalog_policy_source"] == (
        "cosmetic_star_cuda_default"
    )
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_star_catalog_source"] == (
        "resident_cuda_star_grid_top_nms_candidates_deterministic"
    )
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_high_fraction_guard_enabled"] is True
    assert strategy["inline_source_dq"]["mode"] == "cosmetic_star_cuda"
    assert strategy["inline_source_dq"]["detector"] == (
        "ResidentCalibratedStack.apply_star_protected_isolated_cosmetic_threshold_mask_frame"
    )
    assert strategy["inline_source_dq"]["detector_execution"] == (
        "cuda_star_catalog_protected_isolated_threshold_apply"
    )
    assert strategy["inline_source_dq"]["admission"] == "active_registered"
    assert strategy["inline_source_dq"]["admission_policy_source"] == "cuda_inline_default"
    assert strategy["inline_source_dq"]["star_catalog_deterministic"] is True
    assert strategy["inline_source_dq"]["star_catalog_policy_source"] == "cosmetic_star_cuda_default"
    assert strategy["inline_source_dq"]["star_catalog_source"] == (
        "resident_cuda_star_grid_top_nms_candidates_deterministic"
    )
    assert timing["resident_inline_source_dq"] == "cosmetic_star_cuda"
    assert timing["resident_inline_source_dq_admission"] == "active_registered"
    assert timing["resident_inline_source_dq_admission_effective"]["source"] == "cuda_inline_default"
    assert timing["resident_source_dq_star_catalog_deterministic"] is True
    assert timing["resident_source_dq_star_catalog_policy"]["source"] == "cosmetic_star_cuda_default"
    rows = source_dq["rows"]
    assert rows
    assert any(
        row.get("inline_source_dq_detector")
        == "ResidentCalibratedStack.apply_star_protected_isolated_cosmetic_threshold_mask_frame"
        for row in rows
    )
    assert any(
        row.get("source_model") == "inline_star_protected_cosmetic_cuda_thresholds"
        for row in rows
    )
    assert all(row.get("star_catalog_source") for row in rows)
    assert all(row.get("star_catalog_deterministic") is True for row in rows)
    assert not (run / "resident_source_dq_cache_route.json").exists()


def test_cli_resident_cuda_run_skips_inline_cosmetic_cuda_high_fraction_guard(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_cosmetic_cache_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "rdq_inline_cosmetic_cuda_guard"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-inline-source-dq",
            "cosmetic_cuda",
            "--resident-inline-source-dq-hot-sigma",
            "2.0",
            "--resident-inline-source-dq-cold-sigma",
            "8.0",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-output-maps",
            "audit",
        ]
    ) == 0

    integration = read_json(run / "integration_results.json")
    output = integration["outputs"][0]
    master = read_fits_data(Path(output["master_path"]), dtype=np.float32)
    weight = read_fits_data(Path(output["weight_map_path"]), dtype=np.float32)
    resident = read_json(run / "resident_artifacts.json")
    artifact = resident["artifacts"][0]
    source_dq = artifact["source_dq_summary"]
    skipped_rows = [row for row in source_dq["rows"] if row["status"] == "skipped_high_invalid_fraction"]

    assert master[4, 5] == pytest.approx(5050.0)
    assert weight[4, 5] == pytest.approx(2.0)
    assert source_dq["passed"] is True
    assert source_dq["input_invalid_samples_before_rejection"] == 0
    assert source_dq["input_would_invalid_samples_before_guard"] == 1
    assert source_dq["input_guarded_invalid_samples_skipped"] == 1
    assert source_dq["status_counts"]["skipped_high_invalid_fraction"] == 1
    assert len(skipped_rows) == 1
    assert skipped_rows[0]["would_invalid_samples"] == 1
    assert skipped_rows[0]["would_invalid_fraction"] == pytest.approx(1.0 / 256.0)
    assert skipped_rows[0]["threshold_guard"]["max_invalid_fraction"] == pytest.approx(0.0001)
    assert skipped_rows[0]["native_method"] == (
        "ResidentCalibratedStack.count_isolated_cosmetic_threshold_mask_frames"
    )
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_max_invalid_fraction"] == pytest.approx(0.0001)
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_high_fraction_guard_enabled"] is True
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_high_fraction_skipped_frame_count"] == 1
    assert artifact["resident_io_pipeline"]["resident_inline_source_dq_high_fraction_would_invalid_samples"] == 1


def test_cli_resident_cuda_run_defers_inline_cosmetic_cuda_source_dq_until_after_registration(
    tmp_path: Path,
):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "rdq_inline_cosmetic_cuda_deferred_registration"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    plan_payload.setdefault("registration_policy", {}).update(
        {
            "cuda_triangle_tolerance_px": 1.5,
            "cuda_triangle_descriptor_radius": 0.08,
            "cuda_triangle_neighbors": 5,
            "cuda_triangle_max_descriptors": 256,
            "cuda_triangle_pixel_refine": True,
            "cuda_triangle_pixel_refine_coarse_stride": 1,
            "cuda_triangle_pixel_refine_final_stride": 1,
            "cuda_triangle_min_pixel_ncc": 0.1,
        }
    )
    write_json(plan, plan_payload)

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-inline-source-dq",
            "cosmetic_cuda",
            "--resident-inline-source-dq-hot-sigma",
            "2.0",
            "--resident-inline-source-dq-cold-sigma",
            "8.0",
            "--resident-inline-source-dq-max-invalid-fraction",
            "0",
            "--resident-inline-source-dq-admission",
            "active_registered",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "similarity_cuda_triangle",
            "--resident-star-threshold",
            "30",
            "--resident-star-max-candidates",
            "16",
            "--resident-star-tolerance-px",
            "1.5",
            "--resident-star-grid-cols",
            "4",
            "--resident-star-grid-rows",
            "4",
            "--resident-star-catalog-deterministic",
            "--resident-triangle-grid-top-per-cell",
            "2",
            "--resident-triangle-nms-scan-candidates",
            "96",
            "--resident-triangle-nms-min-separation-px",
            "2.0",
            "--resident-triangle-pixel-refine-final-stride",
            "2",
            "--resident-triangle-pixel-refine-fast-coarse",
            "--resident-triangle-min-agreement-score",
            "0.01",
            "--resident-triangle-agreement-rms-scale",
            "200",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--reference-frame-id",
            "light_001",
        ]
    ) == 0

    registration = read_json(run / "registration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    strategy = read_json(run / "resident_source_dq_strategy.json")
    timing = read_json(run / "run_timing.json")
    artifact = resident["artifacts"][0]
    source_dq = artifact["source_dq_summary"]
    pipeline = artifact["resident_io_pipeline"]
    moving = [item for item in registration["results"] if item["status"] != "reference"][0]
    rows = [row for row in source_dq["rows"] if row.get("inline_source_dq")]

    assert moving["status"] == "ok"
    assert moving["transform_model"] == "similarity_cuda_triangle"
    assert source_dq["passed"] is True
    assert pipeline["resident_inline_source_dq_application_order"] == "post_registration_pre_warp"
    assert pipeline["resident_inline_source_dq_admission"] == "active_registered"
    assert pipeline["resident_inline_source_dq_deferred_target_scope"] == (
        "registered_active_positive_weight"
    )
    assert pipeline["resident_inline_source_dq_deferred_until_stage"] == "resident_registration_complete"
    assert pipeline["resident_inline_source_dq_deferred_frame_count"] == 2
    assert pipeline["resident_inline_source_dq_deferred_candidate_frame_count"] == 2
    assert pipeline["resident_inline_source_dq_deferred_target_frame_count"] == 2
    assert pipeline["resident_inline_source_dq_deferred_skipped_admission_frame_count"] == 0
    assert pipeline["resident_inline_source_dq_deferred_applied_frame_count"] == 0
    assert pipeline["resident_inline_source_dq_deferred_pending_frame_count"] == 0
    assert strategy["inline_source_dq"]["admission"] == "active_registered"
    assert timing["resident_inline_source_dq_admission"] == "active_registered"
    assert source_dq["input_invalid_samples_before_rejection"] == 0
    assert source_dq["status_counts"]["no_invalid_samples"] == 2
    assert rows
    assert {row["application_order"] for row in rows} == {"post_registration_pre_warp"}
    assert {row["deferred_until_stage"] for row in rows} == {"resident_registration_complete"}
    assert {row["status"] for row in rows} == {"no_invalid_samples"}
    assert {row["native_method"] for row in rows} == {
        "ResidentCalibratedStack.apply_isolated_cosmetic_threshold_mask_frames"
    }
    assert {row["detector_execution"] for row in rows} == {"cuda_isolated_threshold_apply_batch"}
    assert all(str(row["source"]).startswith("resident_post_registration_pre_warp") for row in rows)


def test_cli_resident_cuda_run_active_registered_inline_cosmetic_cuda_skips_excluded_frame(
    tmp_path: Path,
):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "rdq_inline_cosmetic_cuda_active_registered_exclude"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    plan_payload.setdefault("registration_policy", {}).update(
        {
            "cuda_triangle_tolerance_px": 1.5,
            "cuda_triangle_descriptor_radius": 0.08,
            "cuda_triangle_neighbors": 5,
            "cuda_triangle_max_descriptors": 256,
            "cuda_triangle_pixel_refine": True,
            "cuda_triangle_pixel_refine_coarse_stride": 1,
            "cuda_triangle_pixel_refine_final_stride": 1,
            "cuda_triangle_min_pixel_ncc": 0.1,
        }
    )
    write_json(plan, plan_payload)

    state = run_resident_calibration_integration(
        plan,
        run,
        integration_weighting="none",
        integration_rejection="none",
        resident_registration="similarity_cuda_triangle",
        resident_star_threshold=30.0,
        resident_star_max_candidates=16,
        resident_star_tolerance_px=1.5,
        resident_star_grid_cols=4,
        resident_star_grid_rows=4,
        resident_star_catalog_deterministic=True,
        resident_triangle_grid_top_per_cell=2,
        resident_triangle_nms_scan_candidates=96,
        resident_triangle_nms_min_separation_px=2.0,
        resident_triangle_pixel_refine_final_stride=2,
        resident_triangle_pixel_refine_fast_coarse=True,
        resident_triangle_min_agreement_score=0.01,
        resident_triangle_agreement_rms_scale=200.0,
        reference_frame_id="light_001",
        exclude_frame_ids=["light_002"],
        local_normalization="off",
        resident_prefetch_frames=2,
        resident_prefetch_workers=2,
        resident_h2d_mode="pinned_ring",
        resident_calibration_batch_frames=2,
        resident_calibration_streams=2,
        resident_inline_source_dq="cosmetic_cuda",
        resident_inline_source_dq_hot_sigma=2.0,
        resident_inline_source_dq_cold_sigma=8.0,
        resident_inline_source_dq_max_invalid_fraction=0.0,
        resident_inline_source_dq_admission="active_registered",
    )
    assert state.failed_stage is None

    registration = read_json(run / "registration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    frame_masks = read_json(run / "resident_frame_masks.json")
    artifact = resident["artifacts"][0]
    source_dq = artifact["source_dq_summary"]
    pipeline = artifact["resident_io_pipeline"]
    rows = [row for row in source_dq["rows"] if row.get("inline_source_dq")]
    skipped = [row for row in rows if row["status"] == "skipped_admission_policy"]
    frame_mask_rows = {row["frame_id"]: row for row in frame_masks["groups"][0]["rows"]}
    alignment = frame_masks["summary"]["frame_index_alignment_contract"]

    assert {row["status"] for row in registration["results"]} == {"reference", "excluded"}
    assert frame_masks["summary"]["active_frame_count"] == 1
    assert frame_masks["summary"]["masked_frame_count"] == 1
    assert frame_masks["summary"]["active_frame_ids"] == ["F000004"]
    assert frame_masks["summary"]["masked_frame_ids"] == ["F000005"]
    assert alignment["checked"] is True
    assert alignment["passed"] is True
    assert alignment["weight_mismatch_frame_count"] == 0
    assert frame_mask_rows["F000004"]["frame_index"] == 0
    assert frame_mask_rows["F000004"]["mask_status"] == "active"
    assert frame_mask_rows["F000004"]["frame_weight_matches_map"] is True
    assert frame_mask_rows["F000005"]["frame_index"] == 1
    assert frame_mask_rows["F000005"]["mask_status"] == "masked"
    assert frame_mask_rows["F000005"]["manual_excluded"] is True
    assert frame_mask_rows["F000005"]["frame_weight_matches_map"] is True
    assert source_dq["passed"] is True
    assert source_dq["status_counts"]["skipped_admission_policy"] == 1
    assert source_dq["status_counts"]["no_invalid_samples"] == 1
    assert len(skipped) == 1
    assert skipped[0]["admission_policy"] == "active_registered"
    assert skipped[0]["admission_reason"] == "manual_exclude"
    assert skipped[0]["applied"] is False
    assert pipeline["resident_inline_source_dq_admission"] == "active_registered"
    assert pipeline["resident_inline_source_dq_deferred_candidate_frame_count"] == 2
    assert pipeline["resident_inline_source_dq_deferred_target_frame_count"] == 1
    assert pipeline["resident_inline_source_dq_deferred_skipped_admission_frame_count"] == 1
    assert pipeline["resident_inline_source_dq_deferred_pending_frame_count"] == 0


def test_cli_resident_cuda_run_consumes_two_phase_cosmetic_calibration_cache(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_cosmetic_cache_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "rdq_two_phase"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    policy = plan_payload["calibration_plan"]["calibration_policy"]
    policy["cosmetic_correction_enabled"] = True
    policy["cosmetic_hot_sigma"] = 2.0
    policy["cosmetic_cold_sigma"] = 8.0
    write_json(plan, plan_payload)

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cpu",
            "--memory-mode",
            "tile",
            "--until-stage",
            "calibration",
            "--tile-size",
            "16",
        ]
    ) == 0
    calibration = read_json(run / "calibration_artifacts.json")
    hot_rows = [
        item
        for item in calibration["calibrated_lights"]
        if int(item["dq_summary"].get("hot_pixel") or 0) > 0
    ]
    assert len(hot_rows) == 1
    assert hot_rows[0]["cosmetic_correction"]["enabled"] is True
    assert hot_rows[0]["cosmetic_correction"]["hot_pixels"] == 1
    assert Path(hot_rows[0]["dq_mask_path"]).exists()

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-output-maps",
            "audit",
        ]
    ) == 0

    integration = read_json(run / "integration_results.json")
    output = integration["outputs"][0]
    master = read_fits_data(Path(output["master_path"]), dtype=np.float32)
    weight = read_fits_data(Path(output["weight_map_path"]), dtype=np.float32)
    resident = read_json(run / "resident_artifacts.json")
    artifact = resident["artifacts"][0]
    source_dq = artifact["source_dq_summary"]

    assert master[4, 5] == pytest.approx(100.0)
    assert weight[4, 5] == pytest.approx(1.0)
    assert master[0, 0] == pytest.approx(100.0)
    assert weight[0, 0] == pytest.approx(2.0)
    assert source_dq["passed"] is True
    assert source_dq["input_invalid_samples_before_rejection"] == 1
    assert source_dq["input_flagged_samples"] == 1
    assert source_dq["source_dq_flag_counts"] == {"cosmetic_corrected": 1, "hot_pixel": 1}
    assert source_dq["sidecar_source_counts"] == {"calibration_artifacts": 2}
    assert artifact["source_dq_calibration_artifact_index"]["available"] is True
    assert artifact["source_dq_calibration_artifact_index"]["sidecar_frame_count"] == 2
    applied_rows = [row for row in source_dq["rows"] if row["status"] == "applied"]
    assert len(applied_rows) == 1
    assert applied_rows[0]["sidecar_sources"] == ["calibration_artifacts"]
    assert applied_rows[0]["sidecar_artifact_paths"] == [str(run / "calibration_artifacts.json")]


def test_cli_resident_cuda_run_generates_source_dq_cache_route(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_cosmetic_cache_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "rdq_cache_route"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    policy = plan_payload["calibration_plan"]["calibration_policy"]
    policy["cosmetic_correction_enabled"] = True
    policy["cosmetic_hot_sigma"] = 2.0
    policy["cosmetic_cold_sigma"] = 8.0
    write_json(plan, plan_payload)

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-source-dq-cache",
            "generate-calibration",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "translation_preview",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-output-maps",
            "audit",
            "--resident-mainline-framework-gate",
            "strict",
            "--resident-mainline-framework-scope",
            "source_dq_positive",
            "--resident-mainline-min-source-dq-invalid-samples",
            "1",
            "--resident-mainline-min-source-dq-applied-samples",
            "1",
            "--tile-size",
            "16",
        ]
    ) == 0

    route = read_json(run / "resident_source_dq_cache_route.json")
    strategy = read_json(run / "resident_source_dq_strategy.json")
    timing = read_json(run / "run_timing.json")
    state = read_json(run / "run_state.json")
    integration = read_json(run / "integration_results.json")
    warp_quality = read_json(run / "warp_quality_contract.json")
    mainline_framework = read_json(run / "resident_mainline_framework.json")
    output = integration["outputs"][0]
    master = read_fits_data(Path(output["master_path"]), dtype=np.float32)
    weight = read_fits_data(Path(output["weight_map_path"]), dtype=np.float32)
    resident = read_json(run / "resident_artifacts.json")
    artifact = resident["artifacts"][0]
    source_dq = artifact["source_dq_summary"]

    assert route["mode"] == "generate-calibration"
    assert route["preflight"]["passed"] is True
    assert route["preflight"]["ready_light_frame_count"] == 2
    assert route["preflight"]["estimated_output_bytes"] > 0
    assert strategy["recommended_route"] == "generate_calibration_cache_allowed"
    assert strategy["resident_mask_streaming"]["strategy"] == "stream_invalid_mask_to_resident_stack"
    assert strategy["resident_mask_streaming"]["estimated_batch_bytes"] > 0
    assert route["status"] == "ready"
    assert route["calibrated_light_count"] == 2
    assert route["dq_sidecar_count"] == 2
    assert route["existing_dq_sidecar_count"] == 2
    assert route["missing_dq_sidecar_count"] == 0
    assert route["cosmetic_correction_enabled_frame_count"] == 2
    assert route["dq_summary_totals"]["hot_pixel"] == 1
    assert route["dq_summary_totals"]["cosmetic_corrected"] == 1
    assert all(row["exists"] for row in route["dq_sidecars"])
    assert timing["resident_source_dq_cache"] == "generate-calibration"
    assert [row["stage"] for row in timing["stages"]] == [
        "resident_reference_admission",
        "resident_memory_admission",
        "resident_source_dq_cache_calibration",
        "resident_calibration_integration",
        "resident_reentry_boundary",
        "local_norm_contract",
            "pipeline_contract",
            "stack_engine_contract",
            "warp_quality_contract",
            "resident_registration_runtime_contract",
            "resident_mainline_framework",
        ]
    assert "resident_source_dq_cache_calibration" in state["completed_stages"]
    assert any(item["stage"] == "resident_source_dq_strategy" for item in state["artifacts"])
    assert any(item["stage"] == "resident_source_dq_cache" for item in state["artifacts"])
    assert any(item["stage"] == "stack_engine_contract" for item in state["artifacts"])
    assert any(item["stage"] == "warp_quality_contract" for item in state["artifacts"])
    assert any(item["stage"] == "resident_registration_runtime_contract" for item in state["artifacts"])
    assert any(item["stage"] == "resident_mainline_framework" for item in state["artifacts"])
    assert any(item["stage"] == "resident_reentry_boundary" for item in state["artifacts"])
    assert (run / "resident_reentry_boundary.json").exists()
    assert (run / "stack_engine_contract.json").exists()
    assert (run / "warp_quality_contract.json").exists()
    assert (run / "resident_registration_runtime_contract.json").exists()
    assert (run / "resident_mainline_framework.json").exists()
    assert warp_quality["passed"] is True
    assert warp_quality["contract_surface"] == "resident_in_vram"
    assert warp_quality["thresholds"]["require_artifacts"] is False
    assert warp_quality["thresholds"]["min_valid_fraction"] == 0.75
    assert warp_quality["thresholds"]["max_skipped_frames"] == 10
    assert warp_quality["summary"]["artifact_ready_count"] == 0
    assert master[4, 5] == pytest.approx(100.0)
    assert weight[4, 5] == pytest.approx(1.0)
    assert master[0, 0] == pytest.approx(100.0)
    assert weight[0, 0] == pytest.approx(2.0)
    assert source_dq["passed"] is True
    assert source_dq["input_invalid_samples_before_rejection"] == 1
    assert source_dq["sidecar_source_counts"] == {"calibration_artifacts": 2}
    assert artifact["source_dq_calibration_artifact_index"]["available"] is True
    assert artifact["source_dq_calibration_artifact_index"]["sidecar_frame_count"] == 2
    assert mainline_framework["passed"] is True
    assert mainline_framework["framework_scope"] == "source_dq_positive"
    assert mainline_framework["policy"]["min_source_dq_invalid_samples"] == 1
    assert mainline_framework["policy"]["min_source_dq_applied_samples"] == 1
    assert mainline_framework["stack_engine"]["default_promotion_ready"] is True
    assert mainline_framework["stack_engine"]["pipeline_contract_dq_ledger_ready"] is True
    assert mainline_framework["stack_engine"]["phase2_stack_engine_default_gap_count"] == 0
    assert mainline_framework["source_dq"]["input_invalid_samples_before_rejection"] == 1
    assert mainline_framework["source_dq"]["applied_invalid_samples"] == 1
    mainline_checks = {row["name"]: row for row in mainline_framework["checks"]}
    assert mainline_checks["stack_engine_default_promotion_ready"]["passed"] is True
    assert mainline_checks["stack_engine_pipeline_dq_ledger_ready"]["passed"] is True
    assert mainline_checks["resident_source_dq_invalid_threshold_met"]["passed"] is True
    assert mainline_checks["resident_source_dq_applied_threshold_met"]["passed"] is True


def test_resident_source_dq_cache_preflight_blocks_oversized_cache(tmp_path: Path):
    dataset = _two_light_cosmetic_cache_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "preflight_run"
    run.mkdir()

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    preflight = _resident_source_dq_cache_preflight(
        plan,
        run,
        max_disk_fraction=0.5,
        free_bytes=128,
    )

    assert preflight["passed"] is False
    assert preflight["reason"] == "estimated_cache_exceeds_disk_budget"
    assert preflight["recommended_route"] == "resident_in_vram_mask_streaming"
    assert preflight["ready_light_frame_count"] == 2
    assert preflight["estimated_output_bytes"] > preflight["max_allowed_bytes"]
    assert preflight["calibrated_bytes_per_pixel"] == 4
    assert preflight["dq_bytes_per_pixel"] == 2
    assert preflight["resident_mask_streaming"]["estimated_batch_bytes"] > 0


def test_resident_source_dq_cache_preflight_uses_parent_for_missing_run_dir(tmp_path: Path):
    dataset = _two_light_cosmetic_cache_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    missing_run = tmp_path / "missing" / "preflight_run"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    preflight = _resident_source_dq_cache_preflight(plan, missing_run, max_disk_fraction=1.0)

    assert preflight["ready_light_frame_count"] == 2
    assert preflight["disk_usage_path"] == str(tmp_path)
    assert preflight["free_bytes"] > 0


def test_cli_resident_cuda_batch_wave_releases_prefetch_slots(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_batch_wave"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-calibration-wave-frames",
            "1",
            "--resident-calibration-release-mode",
            "h2d_event",
        ]
    ) == 0

    resident = read_json(run / "resident_artifacts.json")
    io_pipeline = resident["artifacts"][0]["resident_io_pipeline"]
    assert io_pipeline["calibration_batch_enabled"] is True
    assert io_pipeline["calibration_batch_multistream_enabled"] is True
    assert io_pipeline["calibration_wave_enabled"] is True
    assert io_pipeline["calibration_wave_requested_frames"] == 1
    assert io_pipeline["calibration_wave_effective_frames"] == 1
    assert io_pipeline["calibration_wave_release_mode"] == "after_wave_sync"
    assert io_pipeline["calibration_release_mode_requested"] == "h2d_event"
    assert io_pipeline["calibration_release_mode_effective"] == "h2d_event"
    assert io_pipeline["calibration_h2d_release_supported"] is True
    assert io_pipeline["calibration_h2d_release_capable"] is True
    assert io_pipeline["calibration_h2d_release_enabled"] is True
    assert io_pipeline["calibration_h2d_release_recommended"] is False
    assert io_pipeline["calibration_h2d_release_reason"] == "explicit_h2d_event_requested"
    assert io_pipeline["calibration_h2d_release_count"] == 2
    assert io_pipeline["calibration_h2d_release_s"] >= 0.0
    assert io_pipeline["calibration_h2d_event_sync_s"] >= 0.0
    assert io_pipeline["calibration_h2d_event_elapsed_s"] >= 0.0
    assert io_pipeline["calibration_pending_wait_sync_s"] >= 0.0
    assert io_pipeline["calibration_batch_requested_frames"] == 2
    assert io_pipeline["calibration_batch_count"] == 2
    assert io_pipeline["calibration_batch_frame_count"] == 2
    assert io_pipeline["calibration_batch_actual_stream_count"] == 1
    assert io_pipeline["calibration_batch_mode"] == "host_async_multistream_h2d_release_batch"
    assert io_pipeline["calibration_batch_timing_model"] == (
        "multi_stream_one_frame_per_lane_h2d_release_then_wait"
    )
    assert io_pipeline["calibration_event_mode"] == "reused_stack_lane_h2d_events"
    assert io_pipeline["prefetch_release_count"] == 2
    assert io_pipeline["prefetch_release_batch_count"] == 2
    assert io_pipeline["prefetch_fill_call_count"] == 3
    assert io_pipeline["prefetch_fill_submit_count"] == 2
    assert io_pipeline["prefetch_release_fill_model"] == "batched_release_single_fill"
    assert io_pipeline["prefetch_max_inflight_slots"] == 2


def test_cli_resident_cuda_auto_release_policy_prefers_full_lanes(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    run_full = tmp_path / "resident_run_auto_full_lanes"
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run_full),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-calibration-wave-frames",
            "2",
            "--resident-calibration-release-mode",
            "auto",
        ]
    ) == 0
    resident = read_json(run_full / "resident_artifacts.json")
    io_pipeline = resident["artifacts"][0]["resident_io_pipeline"]
    assert io_pipeline["calibration_release_mode_requested"] == "auto"
    assert io_pipeline["calibration_release_mode_effective"] == "h2d_event"
    assert io_pipeline["calibration_h2d_release_capable"] is True
    assert io_pipeline["calibration_h2d_release_recommended"] is True
    assert io_pipeline["calibration_h2d_release_reason"] == "auto_h2d_event_wave_effective_matches_stream_count"
    assert io_pipeline["calibration_h2d_release_enabled"] is True
    assert io_pipeline["calibration_batch_mode"] == "host_async_multistream_h2d_release_batch"
    assert io_pipeline["calibration_h2d_release_count"] == 2

    run_underfilled = tmp_path / "resident_run_auto_underfilled_lanes"
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run_underfilled),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-calibration-wave-frames",
            "1",
            "--resident-calibration-release-mode",
            "auto",
        ]
    ) == 0
    resident = read_json(run_underfilled / "resident_artifacts.json")
    io_pipeline = resident["artifacts"][0]["resident_io_pipeline"]
    assert io_pipeline["calibration_release_mode_requested"] == "auto"
    assert io_pipeline["calibration_release_mode_effective"] == "sync"
    assert io_pipeline["calibration_h2d_release_capable"] is True
    assert io_pipeline["calibration_h2d_release_recommended"] is False
    assert io_pipeline["calibration_h2d_release_reason"] == "auto_sync:wave_effective_below_stream_count"
    assert io_pipeline["calibration_h2d_release_enabled"] is False
    assert io_pipeline["calibration_batch_mode"] == "host_async_multistream_batch"
    assert io_pipeline["calibration_h2d_release_count"] == 0


def test_cli_resident_cuda_callback_queue_releases_inside_native_batch(
    tmp_path: Path,
    monkeypatch,
):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_callback_queue"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.setenv("GLASS_RESIDENT_READY_BATCH_SELECT", "1")
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-calibration-wave-frames",
            "1",
            "--resident-calibration-release-mode",
            "callback_queue",
        ]
    ) == 0

    resident = read_json(run / "resident_artifacts.json")
    io_pipeline = resident["artifacts"][0]["resident_io_pipeline"]
    assert io_pipeline["calibration_release_mode_requested"] == "callback_queue"
    assert io_pipeline["calibration_release_mode_effective"] == "callback_queue"
    assert io_pipeline["calibration_callback_release_supported"] is True
    assert io_pipeline["calibration_callback_release_capable"] is True
    assert io_pipeline["calibration_callback_release_enabled"] is True
    assert io_pipeline["calibration_callback_release_recommended"] is False
    assert io_pipeline["calibration_h2d_release_reason"] == "explicit_callback_queue_requested"
    assert io_pipeline["calibration_fetch_batch_frames"] == 2
    assert io_pipeline["calibration_order_mode"] == "ready_first_single_master_group"
    assert io_pipeline["prefetch_ready_batch_select_policy"] == "env_enabled"
    assert io_pipeline["prefetch_ready_batch_select_enabled"] is True
    assert io_pipeline["prefetch_ready_batch_select_count"] >= 1
    assert io_pipeline["prefetch_ready_batch_selected_count"] == 2
    assert io_pipeline["prefetch_ready_candidate_probe_mode"] == "ready_set_intersection"
    assert io_pipeline["prefetch_ready_index_candidate_set_reuse_count"] == 0
    assert io_pipeline["calibration_remaining_index_model"] == "set_with_sequential_cursor"
    assert io_pipeline["calibration_remaining_index_set_discard_count"] == 2
    assert io_pipeline["calibration_wave_effective_frames"] == 1
    assert io_pipeline["calibration_wave_release_mode"] == "callback_after_h2d_event"
    assert io_pipeline["calibration_batch_count"] == 1
    assert io_pipeline["calibration_callback_wave_count"] == 2
    assert io_pipeline["calibration_callback_release_count"] == 2
    assert io_pipeline["calibration_h2d_release_count"] == 2
    assert io_pipeline["calibration_callback_release_s"] >= 0.0
    assert io_pipeline["calibration_batch_mode"] == "host_async_multistream_callback_release_batch"
    assert io_pipeline["calibration_batch_timing_model"] == "multi_stream_callback_release_waves_one_final_sync"
    assert io_pipeline["calibration_event_mode"] == "reused_stack_lane_h2d_callback_events"
    assert io_pipeline["prefetch_release_count"] == 2
    assert io_pipeline["prefetch_release_batch_count"] == 2
    assert io_pipeline["prefetch_fill_call_count"] == 3
    assert io_pipeline["prefetch_fill_submit_count"] == 2
    assert io_pipeline["prefetch_release_fill_model"] == "batched_release_single_fill"
    profile_knobs = resident["artifacts"][0]["resident_light_pipeline_profile"]["knobs"]
    assert profile_knobs["prefetch_ready_batch_select_policy"] == "env_enabled"
    assert profile_knobs["prefetch_ready_batch_select_enabled"] is True
    assert profile_knobs["prefetch_ready_batch_select_count"] == io_pipeline[
        "prefetch_ready_batch_select_count"
    ]
    assert profile_knobs["prefetch_ready_batch_selected_count"] == io_pipeline[
        "prefetch_ready_batch_selected_count"
    ]
    assert profile_knobs["prefetch_ready_candidate_probe_mode"] == "ready_set_intersection"
    assert profile_knobs["prefetch_ready_index_candidate_set_reuse_count"] == io_pipeline[
        "prefetch_ready_index_candidate_set_reuse_count"
    ]
    assert profile_knobs["calibration_remaining_index_model"] == "set_with_sequential_cursor"
    assert profile_knobs["calibration_remaining_index_set_discard_count"] == 2


def test_cli_resident_cuda_callback_queue_clamps_fetch_batch_to_prefetch_depth(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_callback_queue_fetch_guard"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "1",
            "--resident-prefetch-workers",
            "1",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-calibration-wave-frames",
            "1",
            "--resident-calibration-release-mode",
            "callback_queue",
        ]
    ) == 0

    resident = read_json(run / "resident_artifacts.json")
    artifact = resident["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]
    io_overlap = artifact["resident_io_overlap"]
    profile_knobs = artifact["resident_light_pipeline_profile"]["knobs"]

    assert io_pipeline["calibration_release_mode_effective"] == "callback_queue"
    assert io_pipeline["calibration_fetch_batch_requested_frames"] == 2
    assert io_pipeline["calibration_fetch_batch_frames"] == 1
    assert io_pipeline["calibration_fetch_batch_limit_source"] == "pinned_ring_prefetch_depth"
    assert io_pipeline["calibration_fetch_batch_clamped_to_prefetch_depth"] is True
    assert io_pipeline["calibration_batch_count"] == 2
    assert io_pipeline["prefetch_max_inflight_slots"] == 1
    assert io_pipeline["prefetch_release_count"] == 2
    assert io_pipeline["prefetch_ready_batch_select_policy"] == "env_disabled_default"
    assert io_pipeline["prefetch_ready_batch_select_enabled"] is False
    assert io_pipeline["prefetch_ready_batch_select_count"] == 0
    assert io_pipeline["prefetch_ready_batch_selected_count"] == 0
    assert io_pipeline["prefetch_ready_candidate_probe_mode"] == "ready_set_intersection"
    assert io_pipeline["prefetch_ready_index_candidate_set_reuse_count"] >= 1
    assert io_pipeline["calibration_remaining_index_model"] == "set_with_sequential_cursor"
    assert io_pipeline["calibration_remaining_index_set_discard_count"] == 2
    assert io_overlap["calibration_fetch_batch_frames"] == 1
    assert profile_knobs["calibration_fetch_batch_frames"] == 1
    assert profile_knobs["prefetch_ready_batch_select_policy"] == "env_disabled_default"
    assert profile_knobs["prefetch_ready_batch_select_enabled"] is False
    assert profile_knobs["prefetch_ready_candidate_probe_mode"] == "ready_set_intersection"
    assert profile_knobs["prefetch_ready_index_candidate_set_reuse_count"] == io_pipeline[
        "prefetch_ready_index_candidate_set_reuse_count"
    ]
    assert profile_knobs["calibration_remaining_index_model"] == "set_with_sequential_cursor"


def test_cli_resident_cuda_callback_queue_clamps_wave_to_stream_count(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_callback_queue_wave_guard"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "manual",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "4",
            "--resident-calibration-streams",
            "2",
            "--resident-calibration-wave-frames",
            "4",
            "--resident-calibration-release-mode",
            "callback_queue",
        ]
    ) == 0

    resident = read_json(run / "resident_artifacts.json")
    io_pipeline = resident["artifacts"][0]["resident_io_pipeline"]
    profile_knobs = resident["artifacts"][0]["resident_light_pipeline_profile"]["knobs"]
    assert io_pipeline["calibration_release_mode_requested"] == "callback_queue"
    assert io_pipeline["calibration_release_mode_effective"] == "callback_queue"
    assert io_pipeline["calibration_wave_requested_frames"] == 4
    assert io_pipeline["calibration_wave_requested_effective_frames"] == 4
    assert io_pipeline["calibration_wave_effective_frames"] == 2
    assert io_pipeline["calibration_wave_stream_count_limit"] == 2
    assert io_pipeline["calibration_wave_lane_guard_applied"] is True
    assert io_pipeline["calibration_wave_effective_source"] == "requested_wave_frames_clamped_to_stream_count"
    assert io_pipeline["calibration_callback_release_capable"] is True
    assert io_pipeline["calibration_callback_release_enabled"] is True
    assert io_pipeline["calibration_batch_actual_stream_count"] == 2
    assert io_pipeline["calibration_batch_timing_model"] == "multi_stream_callback_release_waves_one_final_sync"
    assert profile_knobs["calibration_wave_effective_frames"] == 2
    assert profile_knobs["calibration_wave_lane_guard_applied"] is True


def test_cli_resident_cuda_callback_queue_queued_prefetch_refill(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_callback_queue_queued_refill"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-prefetch-frames",
            "2",
            "--resident-prefetch-workers",
            "2",
            "--resident-prefetch-refill-mode",
            "queued",
            "--resident-h2d-mode",
            "pinned_ring",
            "--resident-calibration-batch-frames",
            "2",
            "--resident-calibration-streams",
            "2",
            "--resident-calibration-wave-frames",
            "1",
            "--resident-calibration-release-mode",
            "callback_queue",
        ]
    ) == 0

    resident = read_json(run / "resident_artifacts.json")
    io_pipeline = resident["artifacts"][0]["resident_io_pipeline"]
    assert io_pipeline["calibration_release_mode_effective"] == "callback_queue"
    assert io_pipeline["prefetch_refill_mode"] == "queued"
    assert io_pipeline["prefetch_release_fill_model"] == "queued_release_refill"
    assert io_pipeline["prefetch_release_count"] == 2
    assert io_pipeline["prefetch_release_batch_count"] == 2
    assert io_pipeline["prefetch_release_refill_request_count"] == 2
    assert io_pipeline["prefetch_release_refill_queued_submit_count"] >= 1
    assert io_pipeline["prefetch_release_refill_queued_execute_count"] == (
        io_pipeline["prefetch_release_refill_queued_submit_count"]
    )
    assert (
        io_pipeline["prefetch_release_refill_queued_submit_count"]
        + io_pipeline["prefetch_release_refill_queued_coalesced_count"]
        == io_pipeline["prefetch_release_refill_request_count"]
    )
    assert io_pipeline["prefetch_fill_call_count"] == (
        1 + io_pipeline["prefetch_release_refill_queued_execute_count"]
    )
    assert io_pipeline["prefetch_fill_submit_count"] == 2


def test_cli_resident_cuda_science_output_maps_skip_rejection_count_files(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_science_maps"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert (
        main(
            [
                "run",
                "--plan",
                str(plan),
                "--out",
                str(run),
                "--backend",
                "cuda",
                "--memory-mode",
                "resident",
                "--until-stage",
                "integration",
                "--local-normalization",
                "off",
                "--integration-rejection",
                "sigma_clip",
                "--integration-weighting",
                "none",
                "--resident-registration",
                "off",
                "--resident-output-maps",
                "science",
            ]
        )
        == 0
    )

    integration = read_json(run / "integration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    dq_closure = read_json(run / "resident_dq_pixel_closure.json")
    dq_lifecycle = read_json(run / "resident_dq_lifecycle.json")
    output = integration["outputs"][0]
    artifact = resident["artifacts"][0]
    assert output["output_map_policy"]["mode"] == "science"
    assert artifact["output_map_policy"]["mode"] == "science"
    assert Path(output["master_path"]).exists()
    assert Path(output["weight_map_path"]).exists()
    assert Path(output["coverage_map_path"]).exists()
    assert Path(output["dq_map_path"]).exists()
    assert output["master_path"] == artifact["master_path"]
    assert output["weight_map_path"] == artifact["weight_map_path"]
    assert output["coverage_map_path"] == artifact["coverage_map_path"]
    assert output["dq_map_path"] == artifact["dq_map_path"]
    assert output["output_write_storage"] == artifact["output_write_storage"]
    assert output["low_rejection_map_path"] is None
    assert output["high_rejection_map_path"] is None
    assert artifact["low_rejection_map_path"] is None
    assert artifact["high_rejection_map_path"] is None
    assert not list((run / "integration").glob("resident_low_rejection_map_*.fits"))
    assert not list((run / "integration").glob("resident_high_rejection_map_*.fits"))
    assert "low_rejection" in output["output_map_policy"]["skipped"]
    assert "high_rejection" in output["output_map_policy"]["skipped"]
    assert "dq" in output["output_map_policy"]["written"]
    assert "valid" in output["dq_summary"]
    assert output["dq_coverage_provenance"] == artifact["dq_coverage_provenance"]
    assert output["dq_provenance_summary"] == artifact["dq_provenance_summary"]
    assert output["resident_dq_pixel_closure"]["path"] == str(run / "resident_dq_pixel_closure.json")
    assert artifact["resident_dq_pixel_closure"]["path"] == str(run / "resident_dq_pixel_closure.json")
    assert output["resident_dq_lifecycle"]["path"] == str(run / "resident_dq_lifecycle.json")
    assert artifact["resident_dq_lifecycle"]["path"] == str(run / "resident_dq_lifecycle.json")
    assert dq_closure["summary"]["passed"] is True
    assert dq_lifecycle["summary"]["passed"] is True
    assert dq_lifecycle["summary"]["active_frame_count"] == 2
    assert dq_closure["summary"]["group_count"] == 1
    assert dq_closure["groups"][0]["frame_mask_active_frame_count"] == 2
    assert dq_closure["groups"][0]["geometric_warp_coverage_frame_count"] == 2
    assert output["resident_light_pipeline_profile"] == artifact["resident_light_pipeline_profile"]
    assert output["resident_light_pipeline_profile"]["stage"] == "resident_light_read_upload_calibrate"
    assert (
        output["resident_light_pipeline_profile"]["knobs"]["prefetch_frames"]
        == artifact["resident_io_pipeline"]["prefetch_frames"]
    )
    assert output["resident_light_pipeline_profile"]["dominant_component"] in {
        "master_build_or_load",
        "consumer_read_wait",
        "native_h2d_calibrate_store",
        "native_calibrate_store",
        "native_sync",
        "python_orchestration_unaccounted",
    }
    assert output["dq_provenance_summary"]["source_schema"] == "resident_dq_coverage_provenance"
    assert output["dq_provenance_summary"]["engine"] == "cuda_resident_stack"
    assert output["dq_provenance_summary"]["active_frame_count"] == 2
    provenance = output["dq_coverage_provenance"]
    assert provenance["available"] is True
    assert provenance["source_terms"][:3] == ["post_rejection_coverage", "low_rejection", "high_rejection"]
    assert "geometric_warp_coverage" in provenance["source_terms"]
    assert provenance["active_frame_count"] == 2
    assert provenance["geometric_warp_coverage_frame_count"] == 2
    assert provenance["geometric_frame_count_matches_active"] is True
    assert "finite_pre_rejection_coverage" in provenance
    assert output["geometric_warp_coverage"]["available"] is True
    assert artifact["resident_registration"]["warp_coverage"]["available"] is True


def test_cli_resident_cuda_fused_minimal_output_maps_skip_diagnostic_downloads(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    stack_run = tmp_path / "resident_run_minimal_stack"
    fused_run = tmp_path / "resident_run_minimal_fused"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    common_args = [
        "--plan",
        str(plan),
        "--backend",
        "cuda",
        "--memory-mode",
        "resident",
        "--until-stage",
        "integration",
        "--local-normalization",
        "off",
        "--integration-rejection",
        "winsorized_sigma",
        "--integration-weighting",
        "none",
        "--resident-registration",
        "off",
        "--resident-output-maps",
        "minimal",
    ]

    assert main(["run", "--out", str(stack_run), *common_args]) == 0
    assert main(
        [
            "run",
            "--out",
            str(fused_run),
            *common_args,
            "--resident-integration-dispatch",
            "fused_matrix",
        ]
    ) == 0

    stack_master = read_fits_data(stack_run / "integration" / "resident_master_H.fits", dtype=np.float32)
    fused_master = read_fits_data(fused_run / "integration" / "resident_master_H.fits", dtype=np.float32)
    stack_integration = read_json(stack_run / "integration_results.json")
    stack_resident = read_json(stack_run / "resident_artifacts.json")
    integration = read_json(fused_run / "integration_results.json")
    resident = read_json(fused_run / "resident_artifacts.json")
    stack_output = stack_integration["outputs"][0]
    stack_artifact = stack_resident["artifacts"][0]
    stack_dispatch = stack_artifact["resident_integration_dispatch"]
    output = integration["outputs"][0]
    artifact = resident["artifacts"][0]
    dispatch = artifact["resident_integration_dispatch"]
    timing = dispatch["native_timing_s"]

    assert np.allclose(stack_master, fused_master, rtol=2e-5, atol=2e-4, equal_nan=True)
    assert stack_output["output_map_policy"]["mode"] == "minimal"
    assert Path(stack_output["master_path"]).exists()
    assert stack_output["weight_map_path"] is None
    assert stack_output["coverage_map_path"] is None
    assert stack_output["low_rejection_map_path"] is None
    assert stack_output["high_rejection_map_path"] is None
    assert stack_output["dq_map_path"] is None
    assert stack_output["dq_summary"] is None
    assert stack_output["dq_coverage_provenance"]["available"] is False
    assert stack_output["geometric_warp_coverage"]["available"] is False
    assert stack_dispatch["mode"] == "stack"
    assert stack_dispatch["download_mode"] == "master_only"
    assert (
        stack_dispatch["native_map_workspace_mode"]
        == "master_only_no_weight_or_diagnostic_device_maps"
    )
    assert stack_dispatch["diagnostic_maps_downloaded"] is False
    assert stack_dispatch["weight_map_downloaded"] is False
    assert stack_output["output_map_policy"]["download_mode"] == "master_only"
    assert (
        stack_output["output_map_policy"]["native_map_workspace_mode"]
        == "master_only_no_weight_or_diagnostic_device_maps"
    )
    assert stack_output["output_map_policy"]["weight_map_downloaded"] is False
    assert stack_output["output_map_policy"]["available"] == ["master"]
    assert output["output_map_policy"]["mode"] == "minimal"
    assert Path(output["master_path"]).exists()
    assert output["weight_map_path"] is None
    assert output["coverage_map_path"] is None
    assert output["low_rejection_map_path"] is None
    assert output["high_rejection_map_path"] is None
    assert output["dq_map_path"] is None
    assert output["dq_summary"] is None
    assert output["dq_coverage_provenance"]["available"] is False
    assert output["geometric_warp_coverage"]["available"] is False
    assert dispatch["mode"] == "fused_matrix"
    assert dispatch["download_mode"] == "master_only"
    assert dispatch["native_map_workspace_mode"] == "not_applicable_fused_matrix_dispatch"
    assert dispatch["diagnostic_maps_downloaded"] is False
    assert dispatch["weight_map_downloaded"] is False
    assert output["output_map_policy"]["download_mode"] == "master_only"
    assert (
        output["output_map_policy"]["native_map_workspace_mode"]
        == "not_applicable_fused_matrix_dispatch"
    )
    assert output["output_map_policy"]["weight_map_downloaded"] is False
    assert output["output_map_policy"]["available"] == ["master"]
    assert timing["download_mode"] == "master_only"
    assert timing["diagnostic_maps_downloaded"] is False
    assert timing["weight_map_downloaded"] is False
    assert timing["output_bytes"] == 16 * 16 * 4


def test_cli_resident_cuda_audit_output_maps_mirror_paths(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_weight_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_audit_maps"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert (
        main(
            [
                "run",
                "--plan",
                str(plan),
                "--out",
                str(run),
                "--backend",
                "cuda",
                "--memory-mode",
                "resident",
                "--until-stage",
                "integration",
                "--local-normalization",
                "off",
                "--integration-rejection",
                "sigma_clip",
                "--integration-weighting",
                "none",
                "--resident-registration",
                "off",
                "--resident-output-maps",
                "audit",
            ]
        )
        == 0
    )

    integration = read_json(run / "integration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    output = integration["outputs"][0]
    artifact = resident["artifacts"][0]
    for key in [
        "master_path",
        "weight_map_path",
        "coverage_map_path",
        "low_rejection_map_path",
        "high_rejection_map_path",
        "dq_map_path",
    ]:
        assert output[key] == artifact[key]
        assert Path(artifact[key]).exists()
    assert output["output_write_storage"] == artifact["output_write_storage"]
    assert output["output_map_policy"]["written"] == artifact["output_map_policy"]["written"]
    assert "low_rejection" in artifact["output_map_policy"]["written"]
    assert "high_rejection" in artifact["output_map_policy"]["written"]


def test_cli_resident_cuda_run_ncc_subpixel_registration_smoke(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_ncc"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "on",
            "--resident-local-normalization-mode",
            "grid_mean_std",
            "--resident-local-normalization-tile-size",
            "8",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "translation_ncc_subpixel",
            "--resident-registration-max-shift",
            "4",
            "--resident-ncc-sample-stride",
            "2",
            "--resident-ncc-fallback-score-threshold",
            "1.0",
            "--resident-subpixel-radius-steps",
            "2",
            "--resident-subpixel-step",
            "0.5",
        ]
    ) == 0

    integration = read_json(run / "integration_results.json")
    registration = read_json(run / "registration_results.json")
    local_norm = read_json(run / "local_norm_results.json")
    local_norm_contract = read_json(run / "local_norm_contract.json")
    pipeline_contract = read_json(run / "pipeline_contract.json")
    resident = read_json(run / "resident_artifacts.json")
    resident_registration = resident["artifacts"][0]["resident_registration"]
    assert integration["outputs"][0]["resident_registration"] == "translation_ncc_subpixel"
    assert integration["outputs"][0]["resident_local_normalization"] == "resident_grid_mean_std"
    assert registration["transform_model"] == "translation_ncc_subpixel"
    assert local_norm["source_stage"] == "resident_calibrated_stack"
    assert local_norm["enabled"] is True
    assert local_norm["mode"] == "resident_grid_mean_std"
    assert local_norm["groups"][0]["frame_results"][0]["status"] == "reference"
    assert local_norm["groups"][0]["frame_results"][1]["grid_coefficients"]["tile_size"] == 8
    assert local_norm["groups"][0]["frame_results"][1]["grid_coefficients"]["valid_pixel_total"] > 0
    assert local_norm["groups"][0]["frame_results"][1]["grid_coefficients"]["stats_source"] == "batch"
    assert local_norm["groups"][0]["grid_stats"]["batched"] is True
    assert local_norm["groups"][0]["grid_stats"]["source_count"] == 1
    assert local_norm["groups"][0]["frame_results"][1]["application_profile"]["mode"] == (
        "in_place_device_update_batch"
    )
    assert local_norm["groups"][0]["application"]["mode_counts"] == {"in_place_device_update_batch": 1}
    assert local_norm["groups"][0]["application"]["batch_apply_frame_count"] == 1
    assert local_norm["groups"][0]["application"]["temporary_output_bytes"] == 0
    assert local_norm["groups"][0]["grid_apply"]["supported"] is True
    assert local_norm["groups"][0]["grid_apply"]["enabled"] is True
    assert local_norm["groups"][0]["grid_apply"]["batched"] is True
    assert local_norm["groups"][0]["grid_apply"]["profile"]["frame_count"] == 1
    assert local_norm_contract["contract_surface"] == "resident_in_vram"
    assert local_norm_contract["enabled"] is True
    assert local_norm_contract["passed"] is True
    assert local_norm_contract["summary"]["output_count"] == 2
    assert local_norm_contract["summary"]["status_counts"] == {"reference": 1, "ok": 1}
    pipeline_checks = {item["name"]: item for item in pipeline_contract["checks"]}
    assert pipeline_checks["local_normalization_continuous_contract_audit"]["passed"] is True
    assert registration["results"][0]["status"] == "reference"
    assert resident_registration["mode"] == "translation_ncc_subpixel"
    assert resident["artifacts"][0]["resident_local_normalization"]["enabled"] is True
    assert resident["artifacts"][0]["resident_local_normalization"]["mode"] == "resident_grid_mean_std"
    assert resident["artifacts"][0]["resident_local_normalization"]["tile_size"] == 8
    assert resident["artifacts"][0]["resident_local_normalization"]["grid_stats"]["batched"] is True
    assert resident["artifacts"][0]["resident_local_normalization"]["grid_stats"]["source_count"] == 1
    assert resident["artifacts"][0]["resident_local_normalization"]["application"]["mode_counts"] == {
        "in_place_device_update_batch": 1
    }
    assert resident["artifacts"][0]["resident_local_normalization"]["grid_apply"]["supported"] is True
    assert resident["artifacts"][0]["resident_local_normalization"]["grid_apply"]["enabled"] is True
    assert resident["artifacts"][0]["resident_local_normalization"]["grid_apply"]["batched"] is True
    assert resident_registration["max_shift"] == 4
    assert resident_registration["ncc_sample_stride"] == 2
    assert resident_registration["ncc_fallback_score_threshold"] == 1.0
    assert resident_registration["subpixel_radius_steps"] == 2
    assert resident_registration["subpixel_step"] == 0.5
    assert any("ncc_fallback_stride=1" == item for item in registration["results"][1]["warnings"])


def test_cli_resident_cuda_run_grid_ln_batch_apply_can_be_disabled(monkeypatch, tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_grid_ln_no_batch_apply"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    monkeypatch.setenv("GLASS_RESIDENT_LN_BATCH_APPLY", "0")
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--local-normalization",
            "on",
            "--resident-local-normalization-mode",
            "grid_mean_std",
            "--resident-local-normalization-tile-size",
            "8",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "translation_ncc_subpixel",
            "--resident-registration-max-shift",
            "4",
            "--resident-ncc-sample-stride",
            "2",
            "--resident-ncc-fallback-score-threshold",
            "1.0",
        ]
    ) == 0

    local_norm = read_json(run / "local_norm_results.json")
    resident = read_json(run / "resident_artifacts.json")
    group = local_norm["groups"][0]
    resident_group = resident["artifacts"][0]["resident_local_normalization"]
    assert group["frame_results"][1]["application_profile"]["mode"] == "in_place_device_update"
    assert group["application"]["mode_counts"] == {"in_place_device_update": 1}
    assert group["application"]["batch_apply_frame_count"] == 0
    assert group["grid_apply"]["supported"] is True
    assert group["grid_apply"]["enabled"] is False
    assert group["grid_apply"]["batched"] is False
    assert resident_group["grid_apply"]["enabled"] is False
    assert resident_group["application"]["mode_counts"] == {"in_place_device_update": 1}


def test_cli_resident_cuda_run_star_catalog_registration_smoke(small_fits_dataset, tmp_path: Path):
    cuda_module_or_skip()
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_star_catalog"

    assert main(["scan", "--root", str(small_fits_dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "translation_star_catalog",
            "--resident-star-threshold",
            "30",
            "--resident-star-max-candidates",
            "16",
            "--resident-star-tolerance-px",
            "0.5",
            "--resident-star-grid-cols",
            "4",
            "--resident-star-grid-rows",
            "4",
        ]
    ) == 0

    registration = read_json(run / "registration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    resident_registration = resident["artifacts"][0]["resident_registration"]

    assert registration["transform_model"] == "translation_star_catalog"
    assert registration["results"][0]["status"] == "reference"
    assert resident_registration["mode"] == "translation_star_catalog"
    assert resident_registration["star_threshold"] == 30.0
    assert resident_registration["star_max_candidates"] == 16
    assert resident_registration["star_tolerance_px"] == 0.5
    assert resident_registration["star_grid_cols"] == 4
    assert resident_registration["star_grid_rows"] == 4
    assert resident_registration["star_threshold_mode"] == "fixed"
    assert resident_registration["star_prior"] == "none"


def test_cli_resident_cuda_run_star_catalog_auto_threshold_aligns_shifted_pair(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_star_catalog_auto"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "translation_star_catalog",
            "--resident-star-threshold",
            "0",
            "--resident-star-max-candidates",
            "16",
            "--resident-star-tolerance-px",
            "0.5",
            "--resident-registration-max-shift",
            "8",
            "--resident-star-grid-cols",
            "4",
            "--resident-star-grid-rows",
            "4",
            "--resident-star-prior",
            "ncc",
            "--resident-star-prior-radius-px",
            "2",
            "--reference-frame-id",
            "light_001",
        ]
    ) == 0

    registration = read_json(run / "registration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    resident_registration = resident["artifacts"][0]["resident_registration"]
    moving = [item for item in registration["results"] if item["status"] != "reference"][0]

    assert resident_registration["star_threshold_mode"] == "auto_mean_std"
    assert resident_registration["star_threshold"] == 0.0
    assert resident_registration["star_prior"] == "ncc"
    assert resident_registration["star_prior_radius_px"] == 2.0
    assert moving["status"] == "ok"
    assert moving["matched_stars"] >= 6
    assert abs(moving["matrix"][0][2] + 3.0) < 1.0e-5
    assert abs(moving["matrix"][1][2] - 2.0) < 1.0e-5
    assert any("selected_star_threshold=" in warning for warning in moving["warnings"])
    assert any("star_prior_model=ncc" in warning for warning in moving["warnings"])


def test_cli_resident_cuda_run_similarity_catalog_aligns_shifted_pair(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_similarity_catalog"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    for frame in plan_payload["frames"]:
        if frame["frame_type"] == "light":
            frame.setdefault("header_summary", {})["PIERSIDE"] = "West"
    plan_payload.setdefault("registration_policy", {}).update(
        {
            "cuda_catalog_tolerance_px": 1.5,
            "cuda_catalog_min_pair_distance": 8.0,
            "cuda_catalog_similarity_top_k": 3,
            "cuda_catalog_min_scale": 0.99,
            "cuda_catalog_max_scale": 1.01,
            "cuda_catalog_max_abs_rotation_rad": 0.02,
            "cuda_catalog_pixel_refine_coarse_stride": 1,
            "cuda_catalog_pixel_refine_final_stride": 1,
            "cuda_catalog_min_pixel_ncc": 0.1,
            "cuda_catalog_min_selected_seed_inliers": 3,
        }
    )
    write_json(plan, plan_payload)

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "similarity_cuda_catalog",
            "--resident-star-threshold",
            "30",
            "--resident-star-max-candidates",
            "16",
            "--resident-star-tolerance-px",
            "1.5",
            "--resident-registration-max-shift",
            "8",
            "--resident-star-grid-cols",
            "4",
            "--resident-star-grid-rows",
            "4",
            "--resident-star-prior",
            "auto_pierside",
            "--resident-star-prior-radius-px",
            "2",
            "--resident-star-core-preselect-top-k",
            "2",
            "--reference-frame-id",
            "light_001",
        ]
    ) == 0

    registration = read_json(run / "registration_results.json")
    integration = read_json(run / "integration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    moving = [item for item in registration["results"] if item["status"] != "reference"][0]
    resident_registration = resident["artifacts"][0]["resident_registration"]

    assert registration["transform_model"] == "similarity_cuda_catalog"
    assert integration["outputs"][0]["resident_registration"] == "similarity_cuda_catalog"
    assert resident_registration["mode"] == "similarity_cuda_catalog"
    assert resident_registration["star_core_preselect_top_k"] == 2
    assert resident_registration["star_core_guard"] is True
    assert moving["status"] == "ok"
    assert moving["transform_model"] == "similarity_cuda_catalog"
    assert moving["matched_stars"] >= 3
    assert abs(moving["matrix"][0][2] + 3.0) < 0.5
    assert abs(moving["matrix"][1][2] - 2.0) < 0.5
    assert any("similarity_top_k=3" in warning for warning in moving["warnings"])
    assert any("similarity_prior_requested=auto_pierside" in warning for warning in moving["warnings"])
    assert any("similarity_prior_effective=ncc" in warning for warning in moving["warnings"])
    assert any("similarity_orientation_mode=pierside_same" in warning for warning in moving["warnings"])
    assert any("similarity_seed_count=2" in warning for warning in moving["warnings"])
    assert any("similarity_refined_seed_count=2" in warning for warning in moving["warnings"])
    assert any("similarity_catalog_selector=resident_grid_top_nms" in warning for warning in moving["warnings"])
    assert any("similarity_star_core_preselect_enabled=True" in warning for warning in moving["warnings"])
    assert any("similarity_star_core_guard_status=" in warning for warning in moving["warnings"])
    assert any("similarity_quality_gate_status=ok" in warning for warning in moving["warnings"])
    assert any("resident CUDA catalog similarity" in warning for warning in moving["warnings"])


def test_cli_resident_cuda_run_similarity_triangle_aligns_shifted_pair(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_similarity_triangle"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    plan_payload.setdefault("registration_policy", {}).update(
        {
            "cuda_triangle_tolerance_px": 1.5,
            "cuda_triangle_descriptor_radius": 0.08,
            "cuda_triangle_neighbors": 5,
            "cuda_triangle_max_descriptors": 256,
            "cuda_triangle_pixel_refine": True,
            "cuda_triangle_pixel_refine_coarse_stride": 1,
            "cuda_triangle_pixel_refine_final_stride": 1,
            "cuda_triangle_min_pixel_ncc": 0.1,
        }
    )
    write_json(plan, plan_payload)

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "similarity_cuda_triangle",
            "--resident-star-threshold",
            "30",
            "--resident-star-max-candidates",
            "16",
            "--resident-star-tolerance-px",
            "1.5",
            "--resident-star-grid-cols",
            "4",
            "--resident-star-grid-rows",
            "4",
            "--resident-star-catalog-deterministic",
            "--resident-triangle-grid-top-per-cell",
            "2",
            "--resident-triangle-nms-scan-candidates",
            "96",
            "--resident-triangle-nms-min-separation-px",
            "2.0",
            "--resident-triangle-pixel-refine-final-stride",
            "2",
            "--resident-triangle-pixel-refine-fast-coarse",
            "--resident-triangle-min-agreement-score",
            "0.01",
            "--resident-triangle-agreement-rms-scale",
            "200",
            "--reference-frame-id",
            "light_001",
        ]
    ) == 0

    registration = read_json(run / "registration_results.json")
    integration = read_json(run / "integration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    moving = [item for item in registration["results"] if item["status"] != "reference"][0]
    resident_registration = resident["artifacts"][0]["resident_registration"]
    memory_estimate = resident["artifacts"][0]["memory_estimate"]
    frame_bytes = 72 * 80 * 4
    base_peak_bytes = (2 + 1 + 3 + 2) * frame_bytes + 2 * 4
    expected_chunked_workspace_bytes = frame_bytes + (72 * 80) + 9 * 4 + 8

    assert registration["transform_model"] == "similarity_cuda_triangle"
    assert integration["outputs"][0]["resident_registration"] == "similarity_cuda_triangle"
    assert resident_registration["mode"] == "similarity_cuda_triangle"
    assert memory_estimate["chunked_warp_enabled"] is True
    assert memory_estimate["chunked_warp_workspace_model"] == (
        "native_preferred_min_frame_count_8_with_halving_fallback"
    )
    assert memory_estimate["chunked_warp_planned_frame_count"] == 1
    assert memory_estimate["chunked_warp_planned_capacity_frames"] == 1
    assert memory_estimate["chunked_warp_planned_workspace_bytes"] == expected_chunked_workspace_bytes
    assert memory_estimate["chunked_warp_observed_workspace_bytes"] == expected_chunked_workspace_bytes
    assert memory_estimate["estimated_peak_without_chunked_warp_bytes"] == base_peak_bytes
    assert memory_estimate["estimated_peak_includes_chunked_warp_workspace"] is True
    assert memory_estimate["estimated_peak_bytes"] == (
        base_peak_bytes + expected_chunked_workspace_bytes
    )
    assert integration["outputs"][0]["estimated_peak_gib"] == memory_estimate["estimated_peak_gib"]
    assert resident_registration["triangle_descriptor_radius"] == 0.08
    assert resident_registration["triangle_neighbors"] == 5
    assert resident_registration["triangle_max_descriptors"] == 256
    assert resident_registration["triangle_grid_top_per_cell"] == 2
    assert resident_registration["triangle_nms_scan_candidates"] == 96
    assert resident_registration["triangle_nms_min_separation_px"] == 2.0
    assert resident_registration["triangle_catalog_batch"] is True
    assert resident_registration["triangle_catalog_batch_mode"] == "grid_top_nms_fixed_threshold"
    assert resident_registration["triangle_catalog_timing_model"] == (
        "batch_multistream_bulk_download_centroid_global_mean_fused_sync"
    )
    assert resident_registration["triangle_catalog_batch_size"] == 1
    assert resident_registration["triangle_catalog_stream_count"] == 1
    assert resident_registration["triangle_catalog_batch_sync_count"] == 1
    assert resident_registration["triangle_catalog_sync_phase_count"] == 2
    assert resident_registration["triangle_catalog_download_mode"] == "bulk_full_capacity"
    assert resident_registration["triangle_catalog_workspace_layout"] == "contiguous_soa"
    assert resident_registration["triangle_catalog_grid_workspace_allocation_count"] == 1
    assert resident_registration["triangle_catalog_output_workspace_allocation_count"] == 1
    assert resident_registration["triangle_catalog_output_download_copy_count"] == 1
    assert resident_registration["triangle_catalog_centroid_before_download_copy_count"] == 1
    assert resident_registration["triangle_catalog_output_download_bytes"] > 0
    assert resident_registration["triangle_catalog_centroid_mean_sync_mode"] == "fused_with_catalog_sync"
    assert resident_registration["triangle_catalog_centroid_mean_blocks"] > 0
    assert resident_registration["triangle_catalog_sort_mode"] == "shared_bitonic_power2"
    assert resident_registration["star_catalog_deterministic"] is True
    assert resident_registration["triangle_catalog_topk_mode"] == "deterministic_parallel_per_cell"
    assert resident_registration["triangle_catalog_native_total_s"] >= 0.0
    assert resident_registration["triangle_catalog_native_sync_s"] >= 0.0
    assert resident_registration["triangle_catalog_native_output_download_s"] >= 0.0
    assert resident_registration["triangle_catalog_native_centroid_refine_s"] >= 0.0
    assert resident_registration["triangle_descriptor_fit_batch"] is True
    assert resident_registration["triangle_descriptor_fit_batch_mode"] == (
        "native_batch_shared_reference_device"
    )
    assert resident_registration["triangle_descriptor_fit_reference_device_reuse"] is True
    assert resident_registration["triangle_descriptor_fit_reference_device_bytes"] > 0
    assert resident_registration["triangle_descriptor_fit_moving_device_reuse"] is True
    assert resident_registration["triangle_descriptor_fit_moving_device_bytes"] > 0
    assert resident_registration["triangle_descriptor_fit_output_device_reuse"] is True
    assert resident_registration["triangle_descriptor_fit_output_device_bytes"] > 0
    assert resident_registration["triangle_descriptor_fit_best_reduction_mode"] == (
        "single_block_parallel_score_rms_index"
    )
    assert resident_registration["triangle_descriptor_fit_batch_timing_model"] == (
        "per_frame_reused_buffers_sync_timed"
    )
    assert resident_registration["triangle_descriptor_fit_native_host_prepare_s"] >= 0.0
    assert resident_registration["triangle_descriptor_fit_native_reference_alloc_s"] >= 0.0
    assert resident_registration["triangle_descriptor_fit_native_reference_upload_s"] >= 0.0
    assert resident_registration["triangle_descriptor_fit_native_workspace_alloc_s"] >= 0.0
    assert resident_registration["triangle_descriptor_fit_native_moving_upload_s"] >= 0.0
    assert resident_registration["triangle_descriptor_fit_native_kernel_sync_s"] >= 0.0
    assert resident_registration["triangle_descriptor_fit_native_output_download_s"] >= 0.0
    assert resident_registration["triangle_descriptor_fit_native_frame_total_s"] >= 0.0
    assert resident_registration["triangle_descriptor_fit_native_total_s"] >= (
        resident_registration["triangle_descriptor_fit_native_host_prepare_s"]
        + resident_registration["triangle_descriptor_fit_native_reference_alloc_s"]
        + resident_registration["triangle_descriptor_fit_native_reference_upload_s"]
        + resident_registration["triangle_descriptor_fit_native_workspace_alloc_s"]
    )
    assert resident_registration["triangle_warp_batch"] is True
    assert resident_registration["triangle_warp_batch_mode"] == "native_matrix_lanczos3_frames"
    assert resident_registration["triangle_warp_batch_dispatch"] == "chunked"
    assert resident_registration["triangle_warp_batch_requested_chunk_capacity_frames"] == 1
    assert resident_registration["triangle_warp_batch_effective_chunk_capacity_frames"] == 1
    assert resident_registration["triangle_warp_batch_capacity_source"] == "resident_memory_admission"
    assert resident_registration["triangle_warp_batch_native_capacity_source"] == "explicit_max_chunk_capacity"
    assert resident_registration["triangle_warp_batch_native_max_chunk_capacity_frames"] == 1
    assert resident_registration["triangle_warp_batch_timing_model"] == (
        "native_chunked_batch_warp_scatter_one_sync"
    )
    assert resident_registration["triangle_warp_batch_native_inverse_upload_mode"] == "chunked_device_batch"
    assert resident_registration["triangle_warp_batch_native_chunk_metadata_upload_mode"] == (
        "single_device_batch_reused_by_chunks"
    )
    assert resident_registration["triangle_warp_batch_frame_count"] == 1
    assert resident_registration["triangle_warp_batch_fallback_frame_count"] == 0
    assert resident_registration["triangle_warp_batch_native_inverse_prepare_s"] >= 0.0
    assert resident_registration["triangle_warp_batch_native_inverse_batch_alloc_s"] >= 0.0
    assert resident_registration["triangle_warp_batch_native_inverse_batch_bytes"] > 0
    assert resident_registration["triangle_warp_batch_native_index_upload_s"] >= 0.0
    assert resident_registration["triangle_warp_batch_native_index_upload_count"] == 1
    assert resident_registration["triangle_warp_batch_native_inverse_upload_s"] >= 0.0
    assert resident_registration["triangle_warp_batch_native_inverse_upload_count"] == 1
    assert resident_registration["triangle_warp_batch_native_kernel_enqueue_s"] >= 0.0
    assert resident_registration["triangle_warp_batch_native_coverage_reduce_enqueue_s"] >= 0.0
    assert resident_registration["triangle_warp_batch_native_scatter_enqueue_s"] >= 0.0
    assert resident_registration["triangle_warp_batch_native_postprocess_enqueue_s"] >= 0.0
    assert resident_registration["triangle_warp_batch_native_postprocess_mode"] == "fused_scatter_reduce"
    assert resident_registration["triangle_warp_batch_native_lanczos3_clamping_enabled"] is False
    assert resident_registration["triangle_warp_batch_native_lanczos3_clamp_path"] == "unclamped_specialized"
    assert resident_registration["triangle_warp_batch_native_device_copy_enqueue_s"] >= 0.0
    assert resident_registration["triangle_warp_batch_native_sync_s"] >= 0.0
    assert resident_registration["triangle_warp_batch_native_total_s"] >= 0.0
    assert resident_registration["triangle_warp_batch_native_chunk_frames"] >= 1
    assert resident_registration["triangle_warp_batch_native_chunk_count"] == 1
    assert resident_registration["triangle_warp_batch_native_workspace_bytes"] > 0
    assert resident_registration["triangle_warp_batch_native_warp_kernel_launches"] == 1
    assert resident_registration["triangle_warp_batch_native_coverage_reduce_kernel_launches"] == 0
    assert resident_registration["triangle_warp_batch_native_scatter_kernel_launches"] == 0
    assert resident_registration["triangle_warp_batch_native_postprocess_kernel_launches"] == 1
    assert resident_registration["triangle_pixel_refine_requested_coarse_stride"] == 1
    assert resident_registration["triangle_pixel_refine_requested_final_stride"] == 2
    assert resident_registration["triangle_pixel_refine_fast_coarse"] is True
    assert resident_registration["triangle_pixel_refine_fast_coarse_mode"] == "coarse_stride_floor_to_final"
    assert resident_registration["triangle_pixel_refine_coarse_stride_adjusted"] is True
    assert resident_registration["triangle_pixel_refine_coarse_stride"] == 2
    assert resident_registration["triangle_pixel_refine_final_stride"] == 2
    assert resident_registration["triangle_min_agreement_score"] == 0.01
    assert resident_registration["triangle_agreement_rms_scale"] == 200.0
    assert resident_registration["triangle_pixel_refine_batch"] is True
    assert resident_registration["triangle_pixel_refine_batch_mode"] == "native_batch_one_seed_per_frame"
    assert resident_registration["triangle_pixel_refine_batch_metric_mode"] == "flattened_frame_candidate_grid"
    assert resident_registration["triangle_pixel_refine_batch_metric_kernel_launches"] == 2
    assert resident_registration["triangle_pixel_refine_coarse_total_candidates"] > 0
    assert resident_registration["triangle_pixel_refine_fine_total_candidates"] > 0
    assert resident_registration["triangle_pixel_refine_metric_workload_model"] == (
        "candidate_count_x_sampled_pixels"
    )
    assert resident_registration["triangle_pixel_refine_coarse_sampled_pixels_per_candidate"] > 0
    assert resident_registration["triangle_pixel_refine_fine_sampled_pixels_per_candidate"] > 0
    assert resident_registration["triangle_pixel_refine_coarse_metric_sample_evaluations"] == (
        resident_registration["triangle_pixel_refine_coarse_total_candidates"]
        * resident_registration["triangle_pixel_refine_coarse_sampled_pixels_per_candidate"]
    )
    assert resident_registration["triangle_pixel_refine_fine_metric_sample_evaluations"] == (
        resident_registration["triangle_pixel_refine_fine_total_candidates"]
        * resident_registration["triangle_pixel_refine_fine_sampled_pixels_per_candidate"]
    )
    assert resident_registration["triangle_pixel_refine_coarse_metric_megasamples_per_s"] >= 0.0
    assert resident_registration["triangle_pixel_refine_fine_metric_megasamples_per_s"] >= 0.0
    assert resident_registration["triangle_pixel_refine_workspace_mode"] == "shared_flattened_candidate_metric_buffers"
    assert resident_registration["triangle_pixel_refine_workspace_bytes"] > 0
    assert resident_registration["triangle_pixel_refine_workspace_candidate_capacity"] > 0
    assert resident_registration["triangle_determinism_signature_mode"] == (
        "catalog_descriptor_fit_exact_float32_sha256"
    )
    assert resident_registration["triangle_determinism_moving_frame_count"] == 1
    assert resident_registration["triangle_determinism_threshold_count"] == 1
    assert len(resident_registration["triangle_determinism_reference_combined_sha256"]) == 64
    assert len(resident_registration["triangle_determinism_moving_catalog_combined_sha256"]) == 64
    assert len(resident_registration["triangle_determinism_selected_fit_combined_sha256"]) == 64
    determinism = resident_registration["triangle_determinism"]
    assert determinism["signature_mode"] == "catalog_descriptor_fit_exact_float32_sha256"
    assert set(determinism["moving"]) == {moving["frame_id"]}
    moving_signature = determinism["moving"][moving["frame_id"]]
    assert moving_signature["moving_catalog"]["stored_count"] >= 3
    assert moving_signature["moving_descriptor"]["count"] > 0
    assert moving_signature["selected_fit"]["status"] == "ok"
    timing = resident["artifacts"][0]["timing_s"]
    registration_components = resident["artifacts"][0]["fine_timing"]["registration_component_seconds"]
    assert timing["resident_registration_component_accounted"] >= 0.0
    assert timing["resident_registration_orchestration"] >= 0.0
    assert registration_components["triangle_moving_catalog_batch"] >= 0.0
    assert registration_components["triangle_moving_catalog"] >= 0.0
    assert registration_components["triangle_moving_descriptors"] >= 0.0
    assert registration_components["triangle_descriptor_fit"] >= 0.0
    assert registration_components["triangle_descriptor_fit_batch"] >= 0.0
    assert registration_components["triangle_descriptor_fit_native_moving_upload"] >= 0.0
    assert registration_components["triangle_descriptor_fit_native_kernel_sync"] >= 0.0
    assert registration_components["triangle_descriptor_fit_native_output_download"] >= 0.0
    assert registration_components["triangle_moving_catalog_native_centroid_refine"] >= 0.0
    assert registration_components["triangle_warp"] >= 0.0
    assert registration_components["triangle_warp_native_batch"] >= 0.0
    assert registration_components["triangle_warp_native_sync"] >= 0.0
    assert registration_components["triangle_pixel_refine_batch"] >= 0.0
    assert registration_components["triangle_pixel_refine_native_coarse"] >= 0.0
    assert registration_components["triangle_pixel_refine_native_fine"] >= 0.0
    assert resident["artifacts"][0]["resident_warp_scratch_bytes"] == 0
    assert resident_registration["triangle_warp_batch_native_workspace_bytes"] > 0
    assert resident_registration["triangle_warp_batch_native_output_bytes"] > 0
    assert resident_registration["triangle_warp_batch_native_coverage_bytes"] > 0
    assert resident["artifacts"][0]["resident_io_pipeline"]["warp_scratch_bytes"] == 0
    assert resident["artifacts"][0]["resident_warp_copy_mode"] == "default_stream_async_device_to_device"
    assert moving["status"] == "ok"
    assert moving["transform_model"] == "similarity_cuda_triangle"
    assert moving["matched_stars"] >= 3
    assert abs(moving["matrix"][0][2] + 3.0) < 0.5
    assert abs(moving["matrix"][1][2] - 2.0) < 0.5
    assert any("reference_descriptors=" in warning for warning in moving["warnings"])
    assert any("moving_descriptors=" in warning for warning in moving["warnings"])
    assert any("triangle_catalog_selector=resident_grid_top_nms" in warning for warning in moving["warnings"])
    assert any(
        "triangle_catalog_timing_model=batch_multistream_bulk_download_centroid_global_mean_fused_sync"
        in warning
        for warning in moving["warnings"]
    )
    assert any("triangle_catalog_batch_size=1" in warning for warning in moving["warnings"])
    assert any("triangle_catalog_stream_count=1" in warning for warning in moving["warnings"])
    assert any("triangle_catalog_batch_sync_count=1" in warning for warning in moving["warnings"])
    assert any("triangle_catalog_sync_phase_count=" in warning for warning in moving["warnings"])
    assert any("triangle_catalog_download_mode=bulk_full_capacity" in warning for warning in moving["warnings"])
    assert any("triangle_catalog_workspace_layout=contiguous_soa" in warning for warning in moving["warnings"])
    assert any("triangle_catalog_output_download_copy_count=1" in warning for warning in moving["warnings"])
    assert any(
        "triangle_catalog_centroid_mean_sync_mode=fused_with_catalog_sync" in warning
        for warning in moving["warnings"]
    )
    assert any("triangle_catalog_sort_mode=shared_bitonic_power2" in warning for warning in moving["warnings"])
    assert any("triangle_catalog_topk_mode=deterministic_parallel_per_cell" in warning for warning in moving["warnings"])
    assert any("triangle_grid_top_per_cell=2" in warning for warning in moving["warnings"])
    assert any("triangle_nms_scan_candidates=96" in warning for warning in moving["warnings"])
    assert any("triangle_nms_min_separation_px=2" in warning for warning in moving["warnings"])
    assert any("triangle_quality_gate_status=ok" in warning for warning in moving["warnings"])
    assert any("triangle_agreement_score=" in warning for warning in moving["warnings"])
    assert any("triangle_agreement_status=ok" in warning for warning in moving["warnings"])
    assert any("triangle_min_agreement_score=0.01" in warning for warning in moving["warnings"])
    assert any("triangle_descriptor_fit_batch=true" in warning for warning in moving["warnings"])
    assert any(
        "triangle_descriptor_fit_best_reduction_mode=single_block_parallel_score_rms_index" in warning
        for warning in moving["warnings"]
    )
    assert any(
        "triangle_descriptor_fit_batch_timing_model=per_frame_reused_buffers_sync_timed" in warning
        for warning in moving["warnings"]
    )
    assert any(
        "triangle_descriptor_fit_reference_device_reuse=true" in warning
        for warning in moving["warnings"]
    )
    assert any("triangle_descriptor_fit_frame_kernel_sync_s=" in warning for warning in moving["warnings"])
    assert any("triangle_determinism_moving_catalog_signature=" in warning for warning in moving["warnings"])
    assert any("triangle_determinism_selected_fit_signature=" in warning for warning in moving["warnings"])
    assert any("triangle_pixel_refine_mode=native_batch" in warning for warning in moving["warnings"])
    assert any("triangle_pixel_refine_fast_coarse=true" in warning for warning in moving["warnings"])
    assert any(
        "triangle_pixel_refine_fast_coarse_mode=coarse_stride_floor_to_final" in warning
        for warning in moving["warnings"]
    )
    assert any("triangle_pixel_refine_coarse_stride_adjusted=true" in warning for warning in moving["warnings"])
    assert any("triangle_pixel_refine_effective_coarse_stride=2" in warning for warning in moving["warnings"])
    assert any(
        "triangle_pixel_refine_batch_metric_mode=flattened_frame_candidate_grid" in warning
        for warning in moving["warnings"]
    )
    assert any(
        "triangle_pixel_refine_metric_workload_model=candidate_count_x_sampled_pixels" in warning
        for warning in moving["warnings"]
    )
    assert any(
        "triangle_pixel_refine_coarse_metric_sample_evaluations=" in warning
        for warning in moving["warnings"]
    )
    assert any(
        "triangle_pixel_refine_workspace_mode=shared_flattened_candidate_metric_buffers" in warning
        for warning in moving["warnings"]
    )
    assert any("resident_registration_application=matrix_lanczos3_batch" in warning for warning in moving["warnings"])
    assert any("triangle_warp_batch=true" in warning for warning in moving["warnings"])
    assert any("triangle_warp_batch_mode=native_matrix_lanczos3_frames" in warning for warning in moving["warnings"])
    assert any(
        "triangle_warp_batch_timing_model=native_chunked_batch_warp_scatter_one_sync" in warning
        for warning in moving["warnings"]
    )
    assert any("resident CUDA triangle descriptor similarity" in warning for warning in moving["warnings"])


def test_cli_resident_cuda_triangle_default_uses_gpu_centroid_without_pixel_refine(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "tri_no_refine"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    plan_payload.setdefault("registration_policy", {}).update(
        {
            "cuda_triangle_tolerance_px": 1.5,
            "cuda_triangle_descriptor_radius": 0.08,
            "cuda_triangle_neighbors": 5,
            "cuda_triangle_max_descriptors": 256,
        }
    )
    write_json(plan, plan_payload)

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "similarity_cuda_triangle",
            "--resident-star-threshold",
            "30",
            "--resident-star-max-candidates",
            "16",
            "--resident-star-tolerance-px",
            "1.5",
            "--resident-triangle-nms-scan-candidates",
            "96",
            "--resident-triangle-nms-min-separation-px",
            "2.0",
            "--reference-frame-id",
            "light_001",
        ]
    ) == 0

    registration = read_json(run / "registration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    resident_registration = resident["artifacts"][0]["resident_registration"]
    moving = [item for item in registration["results"] if item["status"] != "reference"][0]

    assert resident_registration["triangle_pixel_refine"] is False
    assert resident_registration["triangle_pixel_refine_batch"] is False
    assert resident_registration["triangle_pixel_refine_batch_mode"] == "off"
    assert resident_registration["triangle_pixel_refine_metric_workload_model"] == "off"
    assert resident_registration["triangle_pixel_refine_workspace_bytes"] == 0
    assert resident_registration["triangle_translation_refine"] is False
    assert resident_registration["triangle_translation_refine_policy_source"] == "default_similarity_triangle_off"
    assert resident_registration["triangle_centroid_refine"] is True
    assert resident_registration["triangle_centroid_refine_mode"] == "resident_gpu_global_mean_centroid"
    assert resident_registration["triangle_centroid_refine_background"] == "global_mean"
    assert "centroid_global_mean" in resident_registration["triangle_catalog_timing_model"]
    assert resident_registration["triangle_catalog_native_centroid_refine_s"] >= 0.0
    assert resident_registration["triangle_centroid_refine_catalog_count"] == 0
    assert resident_registration["triangle_centroid_refine_star_count"] == 0
    assert resident_registration["triangle_catalog_grid_auto"] is True
    assert resident_registration["triangle_catalog_selector"] == "resident_grid_top_nms"
    assert resident_registration["triangle_catalog_batch"] is True
    assert resident_registration["triangle_catalog_batch_mode"] == "grid_top_nms_fixed_threshold"
    assert resident_registration["star_grid_cols"] == 8
    assert resident_registration["star_grid_rows"] == 8
    assert resident_registration["star_catalog_deterministic"] is True
    assert resident_registration["triangle_grid_top_per_cell"] == 8
    assert moving["status"] == "ok"
    assert moving["transform_model"] == "similarity_cuda_triangle"
    assert "triangle_centroid_refine_enabled=true" in moving["warnings"]
    assert "triangle_centroid_refine_mode=resident_gpu_global_mean_centroid" in moving["warnings"]
    assert "triangle_centroid_refine_background=global_mean" in moving["warnings"]
    assert "triangle_translation_refine_enabled=false" in moving["warnings"]
    assert "triangle_translation_refine_policy_source=default_similarity_triangle_off" in moving["warnings"]
    assert "triangle_catalog_grid_auto=true" in moving["warnings"]
    assert "triangle_star_grid_cols=8" in moving["warnings"]
    assert "triangle_star_grid_rows=8" in moving["warnings"]
    assert "triangle_grid_top_per_cell=8" in moving["warnings"]
    assert abs(moving["matrix"][0][2] + 3.0) < 0.5
    assert abs(moving["matrix"][1][2] - 2.0) < 0.5
    assert all("triangle_pixel_refine_mode=" not in warning for warning in moving["warnings"])
    assert any("resident CUDA triangle descriptor similarity" in warning for warning in moving["warnings"])

    explicit_run = tmp_path / "tri_explicit_translation_refine"
    plan_payload.setdefault("registration_policy", {})["cuda_triangle_translation_refine"] = True
    write_json(plan, plan_payload)
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(explicit_run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "similarity_cuda_triangle",
            "--resident-star-threshold",
            "30",
            "--resident-star-max-candidates",
            "16",
            "--resident-star-tolerance-px",
            "1.5",
            "--resident-triangle-nms-scan-candidates",
            "96",
            "--resident-triangle-nms-min-separation-px",
            "2.0",
            "--reference-frame-id",
            "light_001",
        ]
    ) == 0
    explicit_registration = read_json(explicit_run / "registration_results.json")
    explicit_resident = read_json(explicit_run / "resident_artifacts.json")
    explicit_resident_registration = explicit_resident["artifacts"][0]["resident_registration"]
    explicit_moving = [item for item in explicit_registration["results"] if item["status"] != "reference"][0]
    assert explicit_resident_registration["triangle_translation_refine"] is True
    assert explicit_resident_registration["triangle_translation_refine_policy_source"] == "plan"
    assert "triangle_translation_refine_enabled=true" in explicit_moving["warnings"]
    assert "triangle_translation_refine_policy_source=plan" in explicit_moving["warnings"]


def test_cli_resident_cuda_run_similarity_triangle_uses_quality_reference(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "rq"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    plan_payload.setdefault("registration_policy", {}).update(
        {
            "cuda_triangle_tolerance_px": 1.5,
            "cuda_triangle_descriptor_radius": 0.08,
            "cuda_triangle_neighbors": 5,
            "cuda_triangle_max_descriptors": 256,
            "cuda_triangle_pixel_refine": True,
            "cuda_triangle_pixel_refine_coarse_stride": 1,
            "cuda_triangle_pixel_refine_final_stride": 1,
            "cuda_triangle_min_pixel_ncc": 0.1,
        }
    )
    light_by_stem = {
        Path(frame["path"]).stem: frame for frame in plan_payload["frames"] if frame["frame_type"] == "light"
    }
    quality_reference_id = str(light_by_stem["light_002"]["id"])
    moving_id = str(light_by_stem["light_001"]["id"])
    write_json(plan, plan_payload)
    run.mkdir(parents=True)
    (run / "calib_cache" / "resident_masters").mkdir(parents=True)
    write_json(
        run / "frame_quality.json",
        {
            "schema_version": 1,
            "reference_frame_id": quality_reference_id,
            "frame_quality": [
                {"frame_id": moving_id, "reference_candidate": True, "star_count": 8},
                {"frame_id": quality_reference_id, "reference_candidate": True, "star_count": 10},
            ],
        },
    )

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "similarity_cuda_triangle",
            "--resident-star-threshold",
            "30",
            "--resident-star-max-candidates",
            "16",
            "--resident-star-tolerance-px",
            "1.5",
            "--resident-star-grid-cols",
            "4",
            "--resident-star-grid-rows",
            "4",
            "--resident-star-catalog-deterministic",
            "--resident-triangle-grid-top-per-cell",
            "2",
            "--resident-triangle-nms-scan-candidates",
            "96",
            "--resident-triangle-nms-min-separation-px",
            "2.0",
            "--resident-triangle-pixel-refine-final-stride",
            "2",
            "--resident-triangle-pixel-refine-fast-coarse",
            "--resident-triangle-min-agreement-score",
            "0.01",
            "--resident-triangle-agreement-rms-scale",
            "200",
        ]
    ) == 0

    registration = read_json(run / "registration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    resident_registration = resident["artifacts"][0]["resident_registration"]
    reference_rows = [item for item in registration["results"] if item["status"] == "reference"]
    moving = [item for item in registration["results"] if item["frame_id"] == moving_id][0]

    assert [item["frame_id"] for item in reference_rows] == [quality_reference_id]
    assert registration["reference_frame_id"] == quality_reference_id
    assert registration["reference_frame_ids"] == [quality_reference_id]
    assert registration["selected_reference_frame_id"] == quality_reference_id
    assert registration["selected_reference_frame_ids"] == [quality_reference_id]
    assert registration["reference_selection_source"] == "frame_quality"
    assert registration["reference_selection_sources"] == ["frame_quality"]
    assert registration["quality_reference_frame_id"] == quality_reference_id
    assert registration["quality_reference_frame_ids"] == [quality_reference_id]
    assert registration["quality_reference_status"] == "frame_quality"
    assert registration["quality_reference_statuses"] == ["frame_quality"]
    assert resident_registration["reference_frame_id"] == quality_reference_id
    assert resident_registration["selected_reference_frame_id"] == quality_reference_id
    assert resident_registration["reference_selection_source"] == "frame_quality"
    assert resident_registration["quality_reference_frame_id"] == quality_reference_id
    assert resident_registration["quality_reference_status"] == "frame_quality"
    assert resident_registration["quality_reference_path"] == str(run / "frame_quality.json")
    assert moving["status"] == "ok"
    assert abs(moving["matrix"][0][2] - 3.0) < 0.5
    assert abs(moving["matrix"][1][2] + 2.0) < 0.5


def test_cli_resident_cuda_triangle_fused_matrix_matches_stack_dispatch(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    stack_run = tmp_path / "resident_run_similarity_triangle_stack"
    fused_run = tmp_path / "resident_run_similarity_triangle_fused"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    plan_payload.setdefault("registration_policy", {}).update(
        {
            "cuda_triangle_tolerance_px": 1.5,
            "cuda_triangle_descriptor_radius": 0.08,
            "cuda_triangle_neighbors": 5,
            "cuda_triangle_max_descriptors": 256,
            "cuda_triangle_pixel_refine": True,
            "cuda_triangle_pixel_refine_coarse_stride": 1,
            "cuda_triangle_pixel_refine_final_stride": 1,
            "cuda_triangle_min_pixel_ncc": 0.1,
        }
    )
    write_json(plan, plan_payload)

    common_args = [
        "--plan",
        str(plan),
        "--backend",
        "cuda",
        "--memory-mode",
        "resident",
        "--until-stage",
        "integration",
        "--local-normalization",
        "off",
        "--integration-rejection",
        "none",
        "--integration-weighting",
        "none",
        "--resident-registration",
        "similarity_cuda_triangle",
        "--resident-star-threshold",
        "30",
        "--resident-star-max-candidates",
        "16",
        "--resident-star-tolerance-px",
        "1.5",
        "--resident-star-grid-cols",
        "4",
        "--resident-star-grid-rows",
        "4",
        "--resident-star-catalog-deterministic",
        "--resident-triangle-pixel-refine-final-stride",
        "2",
        "--resident-triangle-pixel-refine-fast-coarse",
        "--resident-warp-interpolation",
        "bilinear",
        "--resident-output-maps",
        "minimal",
        "--reference-frame-id",
        "light_001",
    ]

    assert main(["run", "--out", str(stack_run), *common_args]) == 0
    assert main(
        [
            "run",
            "--out",
            str(fused_run),
            *common_args,
            "--resident-integration-dispatch",
            "fused_matrix",
        ]
    ) == 0

    stack_master = read_fits_data(stack_run / "integration" / "resident_master_H.fits", dtype=np.float32)
    fused_master = read_fits_data(fused_run / "integration" / "resident_master_H.fits", dtype=np.float32)
    fused_registration = read_json(fused_run / "registration_results.json")
    fused_resident = read_json(fused_run / "resident_artifacts.json")
    fused_integration = read_json(fused_run / "integration_results.json")
    moving = [item for item in fused_registration["results"] if item["status"] != "reference"][0]
    artifact = fused_resident["artifacts"][0]
    resident_registration = artifact["resident_registration"]
    dispatch = artifact["resident_integration_dispatch"]
    warp_coverage = resident_registration["warp_coverage"]

    assert np.allclose(stack_master, fused_master, rtol=2e-5, atol=2e-4, equal_nan=True)
    assert fused_integration["outputs"][0]["resident_integration_dispatch"] == "fused_matrix"
    assert dispatch["mode"] == "fused_matrix"
    assert dispatch["used"] is True
    assert "similarity_cuda_triangle" in dispatch["eligible_registration_modes"]
    assert dispatch["deferred_matrix_frame_count"] == 1
    assert dispatch["download_mode"] == "master_only"
    assert dispatch["diagnostic_maps_downloaded"] is False
    assert dispatch["weight_map_downloaded"] is False
    assert resident_registration["mode"] == "similarity_cuda_triangle"
    assert resident_registration["triangle_warp_batch"] is False
    assert resident_registration["triangle_warp_batch_mode"] == "fused_matrix_deferred"
    assert resident_registration["triangle_warp_batch_timing_model"] == "fused_integration_deferred"
    assert resident_registration["triangle_warp_batch_frame_count"] == 0
    assert resident_registration["triangle_warp_batch_fallback_frame_count"] == 0
    assert resident_registration["triangle_fused_matrix_deferred"] is True
    assert resident_registration["triangle_fused_matrix_deferred_count"] == 1
    assert warp_coverage["native_source"] == "ResidentCalibratedStack fused matrix integration geometric coverage"
    assert warp_coverage["fused_deferred_frame_count"] == 1
    assert moving["status"] == "ok"
    assert moving["transform_model"] == "similarity_cuda_triangle"
    assert any("resident_registration_application=fused_matrix_deferred" == warning for warning in moving["warnings"])
    assert any("triangle_warp_batch=false" == warning for warning in moving["warnings"])
    assert any("triangle_warp_batch_mode=fused_matrix_deferred" == warning for warning in moving["warnings"])
    assert all("resident_registration_application=translation_bilinear" != warning for warning in moving["warnings"])


def test_cli_resident_cuda_auto_dispatch_selects_verified_bilinear_fused_path(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "auto_bilinear_fused"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    plan_payload.setdefault("registration_policy", {}).update(
        {
            "cuda_triangle_tolerance_px": 1.5,
            "cuda_triangle_descriptor_radius": 0.08,
            "cuda_triangle_neighbors": 5,
            "cuda_triangle_max_descriptors": 256,
            "cuda_triangle_pixel_refine": True,
            "cuda_triangle_pixel_refine_coarse_stride": 1,
            "cuda_triangle_pixel_refine_final_stride": 1,
            "cuda_triangle_min_pixel_ncc": 0.1,
        }
    )
    write_json(plan, plan_payload)

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "similarity_cuda_triangle",
            "--resident-runtime-preset",
            "throughput-v2-fused",
            "--resident-star-threshold",
            "30",
            "--resident-star-max-candidates",
            "16",
            "--resident-star-tolerance-px",
            "1.5",
            "--resident-star-grid-cols",
            "4",
            "--resident-star-grid-rows",
            "4",
            "--resident-star-catalog-deterministic",
            "--resident-triangle-pixel-refine-final-stride",
            "2",
            "--resident-triangle-pixel-refine-fast-coarse",
            "--resident-warp-interpolation",
            "bilinear",
            "--resident-output-maps",
            "minimal",
            "--reference-frame-id",
            "light_001",
        ]
    ) == 0

    resident = read_json(run / "resident_artifacts.json")
    integration = read_json(run / "integration_results.json")
    registration = read_json(run / "registration_results.json")
    timing = read_json(run / "run_timing.json")
    admission = read_json(run / "resident_memory_admission.json")
    dispatch = resident["artifacts"][0]["resident_integration_dispatch"]
    resident_registration = resident["artifacts"][0]["resident_registration"]
    moving = [item for item in registration["results"] if item["status"] != "reference"][0]

    assert timing["resident_runtime_preset"] == "throughput-v2-fused"
    assert timing["resident_runtime_preset_effective"]["applied"]["resident_integration_dispatch"] == "auto"
    assert dispatch["requested_mode"] == "auto"
    assert dispatch["mode"] == "fused_matrix"
    assert dispatch["effective_mode"] == "fused_matrix"
    assert dispatch["selection_reason"] == "auto_fused_bilinear_matrix_route"
    assert dispatch["auto_policy"]["enabled"] is True
    assert dispatch["auto_policy"]["verified_fast_path"] is True
    assert dispatch["used"] is True
    assert dispatch["deferred_matrix_frame_count"] == 1
    assert admission["resident_integration_dispatch_requested"] == "auto"
    assert admission["resident_integration_dispatch_effective"] == "fused_matrix"
    assert admission["resident_integration_dispatch_reason"] == "auto_fused_bilinear_matrix_route"
    assert admission["fused_matrix_admission"] is True
    assert admission["peak_group"]["planned_warp_frame_count"] == 0
    assert admission["peak_group"]["chunked_warp_planned_workspace_bytes"] == 0
    assert integration["outputs"][0]["resident_integration_dispatch"] == "fused_matrix"
    assert integration["outputs"][0]["resident_integration_dispatch_requested"] == "auto"
    assert resident_registration["triangle_fused_matrix_deferred"] is True
    assert resident_registration["triangle_fused_matrix_deferred_count"] == 1
    assert any("resident_registration_application=fused_matrix_deferred" == warning for warning in moving["warnings"])


def test_cli_resident_cuda_auto_dispatch_keeps_lanczos_rejection_on_stack(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "auto_lanczos_stack"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    plan_payload.setdefault("registration_policy", {}).update(
        {
            "cuda_triangle_tolerance_px": 1.5,
            "cuda_triangle_descriptor_radius": 0.08,
            "cuda_triangle_neighbors": 5,
            "cuda_triangle_max_descriptors": 256,
            "cuda_triangle_pixel_refine": True,
            "cuda_triangle_pixel_refine_coarse_stride": 1,
            "cuda_triangle_pixel_refine_final_stride": 1,
            "cuda_triangle_min_pixel_ncc": 0.1,
        }
    )
    write_json(plan, plan_payload)

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "winsorized_sigma",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "similarity_cuda_triangle",
            "--resident-integration-dispatch",
            "auto",
            "--resident-star-threshold",
            "30",
            "--resident-star-max-candidates",
            "16",
            "--resident-star-tolerance-px",
            "1.5",
            "--resident-star-grid-cols",
            "4",
            "--resident-star-grid-rows",
            "4",
            "--resident-star-catalog-deterministic",
            "--resident-triangle-pixel-refine-final-stride",
            "2",
            "--resident-triangle-pixel-refine-fast-coarse",
            "--resident-warp-interpolation",
            "lanczos3",
            "--resident-output-maps",
            "minimal",
            "--reference-frame-id",
            "light_001",
        ]
    ) == 0

    resident = read_json(run / "resident_artifacts.json")
    integration = read_json(run / "integration_results.json")
    registration = read_json(run / "registration_results.json")
    dispatch = resident["artifacts"][0]["resident_integration_dispatch"]
    resident_registration = resident["artifacts"][0]["resident_registration"]
    moving = [item for item in registration["results"] if item["status"] != "reference"][0]

    assert dispatch["requested_mode"] == "auto"
    assert dispatch["mode"] == "stack"
    assert dispatch["effective_mode"] == "stack"
    assert dispatch["selection_reason"] == "auto_stack_non_bilinear_matrix_route"
    assert dispatch["auto_policy"]["enabled"] is True
    assert dispatch["auto_policy"]["verified_fast_path"] is False
    assert dispatch["auto_policy"]["conservative_stack_for_non_bilinear"] is True
    assert dispatch["used"] is False
    assert dispatch["deferred_matrix_frame_count"] == 0
    assert integration["outputs"][0]["resident_integration_dispatch"] == "stack"
    assert integration["outputs"][0]["resident_integration_dispatch_requested"] == "auto"
    assert resident_registration["triangle_fused_matrix_deferred"] is False
    assert resident_registration["triangle_fused_matrix_deferred_count"] == 0
    assert resident_registration["triangle_warp_batch_mode"] == "native_matrix_lanczos3_frames"
    assert resident_registration["triangle_warp_batch_native_lanczos3_clamping_enabled"] is False
    assert resident_registration["triangle_warp_batch_native_lanczos3_clamp_path"] == "unclamped_specialized"
    assert any("resident_registration_application=matrix_lanczos3_batch" == warning for warning in moving["warnings"])
    assert any(
        "triangle_warp_batch_lanczos3_clamp_path=unclamped_specialized" == warning
        for warning in moving["warnings"]
    )


def test_cli_resident_cuda_run_similarity_catalog_rejects_low_quality_matrix(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_run_similarity_catalog_quality_gate"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    plan_payload = read_json(plan)
    plan_payload.setdefault("registration_policy", {}).update(
        {
            "cuda_catalog_tolerance_px": 1.5,
            "cuda_catalog_min_pair_distance": 8.0,
            "cuda_catalog_similarity_top_k": 3,
            "cuda_catalog_min_scale": 0.99,
            "cuda_catalog_max_scale": 1.01,
            "cuda_catalog_max_abs_rotation_rad": 0.02,
            "cuda_catalog_pixel_refine_coarse_stride": 1,
            "cuda_catalog_pixel_refine_final_stride": 1,
            "cuda_catalog_min_pixel_ncc": 1.01,
            "cuda_catalog_min_selected_seed_inliers": 3,
        }
    )
    write_json(plan, plan_payload)

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "similarity_cuda_catalog",
            "--resident-star-threshold",
            "30",
            "--resident-star-max-candidates",
            "16",
            "--resident-star-tolerance-px",
            "1.5",
            "--resident-registration-max-shift",
            "8",
            "--resident-star-grid-cols",
            "4",
            "--resident-star-grid-rows",
            "4",
            "--resident-star-prior",
            "ncc",
            "--resident-star-prior-radius-px",
            "2",
            "--resident-star-core-preselect-top-k",
            "2",
            "--reference-frame-id",
            "light_001",
        ]
    ) == 0

    registration = read_json(run / "registration_results.json")
    integration = read_json(run / "integration_results.json")
    moving = [item for item in registration["results"] if item["status"] != "reference"][0]

    assert moving["status"] == "failed"
    assert integration["frame_weights"][moving["frame_id"]] == 0.0
    assert any("failed quality gate" in warning for warning in moving["warnings"])
    assert any("similarity_quality_gate_status=failed" in warning for warning in moving["warnings"])


def test_cli_resident_cuda_run_external_matrix_registration(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    external_registration = tmp_path / "external_registration_results.json"
    frame_weight_proposal = tmp_path / "frame_weight_proposal.json"
    tile_local_policy_replay = tmp_path / "tile_local_policy_replay.json"
    run = tmp_path / "resident_run_external_matrix"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    plan_payload = read_json(plan)
    light_by_stem = {
        Path(frame["path"]).stem: frame for frame in plan_payload["frames"] if frame["frame_type"] == "light"
    }
    reference_id = str(light_by_stem["light_001"]["id"])
    moving_id = str(light_by_stem["light_002"]["id"])
    similarity_matrix = [
        [1.0, 0.001, -3.0],
        [-0.001, 1.0, 2.0],
        [0.0, 0.0, 1.0],
    ]
    write_json(
        external_registration,
        {
            "schema_version": 1,
            "reference_frame_id": reference_id,
            "registration_results": [
                {
                    "frame_id": reference_id,
                    "reference_frame_id": reference_id,
                    "transform_model": "similarity",
                    "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    "matched_stars": 8,
                    "inliers": 8,
                    "rms_px": 0.0,
                    "status": "reference",
                    "warnings": [],
                },
                {
                    "frame_id": moving_id,
                    "reference_frame_id": reference_id,
                    "transform_model": "similarity",
                    "matrix": similarity_matrix,
                    "matched_stars": 12,
                    "inliers": 10,
                    "rms_px": 0.4,
                    "status": "ok",
                    "warnings": ["synthetic external similarity matrix"],
                },
            ],
        },
    )
    write_json(
        frame_weight_proposal,
        {
            "artifact_type": "frame_weight_proposal",
            "method": "control_ratio",
            "source_integration_audit": "localized_audit.json",
            "frame_multipliers": [
                {
                    "frame_id": moving_id,
                    "multiplier": 0.25,
                    "reason": "unit-test localized contribution proposal",
                }
            ],
        },
    )
    write_json(
        tile_local_policy_replay,
        {
            "artifact_type": "tile_local_policy_replay",
            "target_group": "focus",
            "residual_stat": "signed_mean",
            "target_frame_ids": [moving_id],
            "summary": {
                "recommendation": "tile_local_replay_promising",
                "known_direction_tiles": 1,
                "moves_toward_reference": 1,
                "boost_tiles": 1,
                "mean_abs_residual_before": 0.1,
                "mean_abs_residual_after": 0.02,
            },
            "tiles": [
                {
                    "tile_index": 0,
                    "extent": {"x0": 0, "y0": 0, "x1": 8, "y1": 8},
                    "target_group": "focus",
                    "action": "boost",
                    "multiplier": 2.0,
                    "clamped": True,
                    "selected_frame_row_count": 1,
                    "canonical_delta_contribution_adu": 1.0,
                    "signed_residual_reference_units_before": -0.1,
                    "signed_residual_reference_units_after": -0.02,
                    "moves_toward_reference": True,
                }
            ],
        },
    )

    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "external_matrix",
            "--resident-registration-results",
            str(external_registration),
            "--resident-warp-interpolation",
            "lanczos3",
            "--resident-warp-clamping-threshold",
            "0.30",
            "--resident-registration-motion-weighting",
            "translation_mad",
            "--resident-registration-motion-threshold-sigma",
            "8",
            "--resident-frame-weight-proposal",
            str(frame_weight_proposal),
            "--resident-tile-local-policy-replay",
            str(tile_local_policy_replay),
        ]
    ) == 0

    integration = read_json(run / "integration_results.json")
    registration = read_json(run / "registration_results.json")
    resident = read_json(run / "resident_artifacts.json")
    moving = [item for item in registration["results"] if item["frame_id"] == moving_id][0]
    resident_registration = resident["artifacts"][0]["resident_registration"]
    weighting = resident["artifacts"][0]["resident_integration_weighting"]
    motion = weighting["registration_motion_weighting"]
    proposal = weighting["frame_weight_proposal"]
    tile_local = weighting["tile_local_policy_replay"]
    moving_weighting = [item for item in weighting["frame_results"] if item["frame_id"] == moving_id][0]

    assert integration["outputs"][0]["resident_registration"] == "external_matrix"
    assert integration["frame_weights"][moving_id] == 0.25
    assert registration["transform_model"] == "external_matrix"
    assert registration["warnings"][0].startswith("resident registration consumed external matrices")
    assert "lanczos3" in registration["warnings"][0]
    assert resident_registration["mode"] == "external_matrix"
    assert resident_registration["warp_interpolation"] == "lanczos3"
    assert resident_registration["warp_clamping_threshold"] == 0.30
    assert resident_registration["registration_motion_weighting_mode"] == "translation_mad"
    assert resident_registration["registration_motion_downweighted_frame_count"] == 0
    assert resident_registration["frame_weight_proposal_path"] == str(frame_weight_proposal)
    assert resident_registration["frame_weight_proposal_frame_count"] == 1
    assert resident_registration["frame_weight_proposal_downweighted_frame_count"] == 1
    assert motion["enabled"] is True
    assert motion["mode"] == "translation_mad"
    assert motion["threshold_sigma"] == 8.0
    assert motion["reason"] == "fewer_than_three_eligible_frames"
    assert proposal["enabled"] is True
    assert proposal["path"] == str(frame_weight_proposal)
    assert proposal["applied_downweighted_frame_count"] == 1
    assert tile_local["enabled"] is True
    assert tile_local["path"] == str(tile_local_policy_replay)
    assert tile_local["applied"] is False
    assert tile_local["target_frame_ids"] == [moving_id]
    assert tile_local["tiles"][0]["multiplier"] == 2.0
    assert moving_weighting["frame_weight_proposal_multiplier"] == 0.25
    assert moving_weighting["status"] == "frame_weight_proposal_downweighted"
    assert resident_registration["external_registration_results_path"] == str(external_registration)
    assert moving["status"] == "ok"
    assert moving["transform_model"] == "similarity"
    assert moving["matched_stars"] == 12
    assert moving["inliers"] == 10
    assert np.allclose(np.asarray(moving["matrix"], dtype=np.float32), np.asarray(similarity_matrix, dtype=np.float32))
    assert any("external_registration_application=matrix_lanczos3" == item for item in moving["warnings"])
    assert any("frame_weight_proposal_multiplier=0.25" == item for item in moving["warnings"])


def test_cli_resident_cuda_run_fused_matrix_dispatch_matches_external_stack(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_light_star_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    external_registration = tmp_path / "external_registration_results.json"
    stack_run = tmp_path / "resident_run_external_matrix_stack"
    fused_run = tmp_path / "resident_run_external_matrix_fused"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    plan_payload = read_json(plan)
    light_by_stem = {
        Path(frame["path"]).stem: frame for frame in plan_payload["frames"] if frame["frame_type"] == "light"
    }
    reference_id = str(light_by_stem["light_001"]["id"])
    moving_id = str(light_by_stem["light_002"]["id"])
    similarity_matrix = [
        [1.0, 0.001, -3.0],
        [-0.001, 1.0, 2.0],
        [0.0, 0.0, 1.0],
    ]
    write_json(
        external_registration,
        {
            "schema_version": 1,
            "reference_frame_id": reference_id,
            "registration_results": [
                {
                    "frame_id": reference_id,
                    "reference_frame_id": reference_id,
                    "transform_model": "similarity",
                    "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    "matched_stars": 8,
                    "inliers": 8,
                    "rms_px": 0.0,
                    "status": "reference",
                    "warnings": [],
                },
                {
                    "frame_id": moving_id,
                    "reference_frame_id": reference_id,
                    "transform_model": "similarity",
                    "matrix": similarity_matrix,
                    "matched_stars": 12,
                    "inliers": 10,
                    "rms_px": 0.4,
                    "status": "ok",
                    "warnings": ["synthetic external similarity matrix"],
                },
            ],
        },
    )

    common_args = [
        "--plan",
        str(plan),
        "--backend",
        "cuda",
        "--memory-mode",
        "resident",
        "--until-stage",
        "integration",
        "--local-normalization",
        "off",
        "--integration-rejection",
        "winsorized_sigma",
        "--integration-weighting",
        "none",
        "--resident-registration",
        "external_matrix",
        "--resident-registration-results",
        str(external_registration),
        "--resident-warp-interpolation",
        "bilinear",
    ]

    assert main(["run", "--out", str(stack_run), *common_args]) == 0
    assert main(
        [
            "run",
            "--out",
            str(fused_run),
            *common_args,
            "--resident-integration-dispatch",
            "fused_matrix",
        ]
    ) == 0

    stack_master = read_fits_data(stack_run / "integration" / "resident_master_H.fits", dtype=np.float32)
    fused_master = read_fits_data(fused_run / "integration" / "resident_master_H.fits", dtype=np.float32)
    fused_registration = read_json(fused_run / "registration_results.json")
    fused_resident = read_json(fused_run / "resident_artifacts.json")
    fused_integration = read_json(fused_run / "integration_results.json")
    moving = [item for item in fused_registration["results"] if item["frame_id"] == moving_id][0]
    dispatch = fused_resident["artifacts"][0]["resident_integration_dispatch"]
    warp_coverage = fused_resident["artifacts"][0]["resident_registration"]["warp_coverage"]

    assert np.allclose(stack_master, fused_master, rtol=2e-5, atol=2e-4, equal_nan=True)
    assert fused_integration["outputs"][0]["resident_integration_dispatch"] == "fused_matrix"
    assert dispatch["mode"] == "fused_matrix"
    assert dispatch["used"] is True
    assert dispatch["deferred_matrix_frame_count"] == 1
    assert dispatch["native_timing_s"]["rejection"] == "winsorized_sigma"
    assert dispatch["native_timing_s"]["avoids_stack_scatter"] is True
    assert warp_coverage["native_source"] == "ResidentCalibratedStack fused matrix integration geometric coverage"
    assert warp_coverage["fused_deferred_frame_count"] == 1
    assert moving["status"] == "ok"
    assert any("external_registration_application=fused_matrix_deferred" == item for item in moving["warnings"])


def test_cli_resident_cuda_uses_planner_matching_master_sets(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_dark_group_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_matching_groups"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "auto",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    resident = read_json(run / "resident_artifacts.json")
    artifact = resident["artifacts"][0]
    master_stats = artifact["master_stats"]
    io_pipeline = artifact["resident_io_pipeline"]

    assert master_stats["calibration_group_policy"] == "planner_matching_groups_per_light"
    assert master_stats["set_count"] == 2
    assert {item["dark_count"] for item in master_stats["sets"].values()} == {1}
    assert len({item["dark_group"] for item in master_stats["sets"].values()}) == 2
    assert io_pipeline["fits_read_mode"] == "auto"
    assert io_pipeline["fits_read_mode_requested"] == "auto"
    assert io_pipeline["fits_read_mode_effective"] == "auto"
    assert io_pipeline["resident_fits_auto_selection"]["raw_u16_gpu"]["selected"] is False
    assert io_pipeline["resident_fits_auto_selection"]["raw_u16_gpu"]["eligible_frame_count"] == 0
    assert io_pipeline["resident_fits_auto_selection"]["raw_u16_gpu"]["fallback_reason_counts"][
        "bitpix_not_16:-32"
    ] == 2
    assert io_pipeline["fits_backend_counts"]["fast_simple"] >= 1
    assert io_pipeline["fits_fast_fallback_reason_counts"] == {}


def test_cli_resident_cuda_records_native_direct_fits_backend(tmp_path: Path):
    module = cuda_module_or_skip()
    if not hasattr(module, "read_simple_fits_into_f32"):
        pytest.skip("native direct FITS decoder is not available")
    dataset = _two_dark_group_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_direct_fits"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_direct",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]
    timing = artifact["timing_s"]

    assert io_pipeline["fits_read_mode"] == "native_direct"
    assert io_pipeline["fits_backend_counts"]["native_direct_simple"] >= 1
    assert io_pipeline["fits_native_bytes_read"] > 0
    assert io_pipeline["fits_native_decode_cumulative_s"] >= 0.0
    assert timing["light_fits_native_file_read"] >= 0.0
    assert timing["light_fits_native_decode"] >= 0.0


def test_cli_resident_cuda_records_native_u16_gpu_decode_backend(tmp_path: Path):
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "calibrate_frames_fits_u16be_bzero_host_async_multistream_callback_release_timed"):
        pytest.skip("native u16 GPU decode resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_u16_gpu"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v1",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_u16_gpu",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]
    source_dq = artifact["source_dq_summary"]

    assert io_pipeline["fits_read_mode"] == "native_u16_gpu"
    native_raw_count = io_pipeline["fits_backend_counts"].get(
        "native_u16be_raw",
        0,
    ) + io_pipeline["fits_backend_counts"].get("native_u16be_raw_batch", 0)
    native_raw_count += io_pipeline["fits_backend_counts"].get("native_u16be_raw_queue", 0)
    assert native_raw_count == 2
    selection = io_pipeline["resident_fits_auto_selection"]["raw_u16_gpu"]
    assert selection["checked"] is True
    assert selection["selected"] is True
    assert selection["eligible_frame_count"] == 2
    assert selection["spec_cache_frame_count"] == 2
    assert selection["plan_header_spec_count"] == 2
    assert selection["file_header_probe_count"] == 0
    assert selection["spec_source_counts"] == {"plan_header_summary": 2}
    assert io_pipeline["fits_header_spec_cache_enabled"] is True
    assert io_pipeline["fits_header_spec_cache_frame_count"] == 2
    assert io_pipeline["fits_header_spec_cache_hit_count"] == 2
    assert io_pipeline["raw_gpu_decode_enabled"] is True
    assert io_pipeline["native_batch_read_candidate"] is True
    assert io_pipeline["native_batch_read_policy"] == "env_disabled_default"
    assert io_pipeline["native_batch_read_requested"] is False
    assert io_pipeline["native_batch_read_enabled"] is False
    assert io_pipeline["native_queue_read_candidate"] is True
    assert io_pipeline["native_queue_read_policy"] == "env_disabled_default"
    assert io_pipeline["native_queue_read_requested"] is False
    assert io_pipeline["native_queue_read_enabled"] is False
    assert io_pipeline["native_path_calibration_candidate"] is True
    assert io_pipeline["native_path_calibration_policy"] == "env_disabled_default"
    assert io_pipeline["native_path_calibration_requested"] is False
    assert io_pipeline["native_path_calibration_enabled"] is False
    assert io_pipeline["native_completion_calibration_candidate"] is True
    assert io_pipeline["native_completion_calibration_policy"] == "env_disabled_default"
    assert io_pipeline["native_completion_calibration_requested"] is False
    assert io_pipeline["native_completion_calibration_enabled"] is False
    assert io_pipeline["raw_gpu_h2d_bytes"] == 2 * 24 * 24 * 2
    assert io_pipeline["raw_gpu_float32_host_bytes_avoided"] == 2 * 24 * 24 * 4
    assert io_pipeline["source_dq_fast_skip_enabled"] is True
    assert io_pipeline["source_dq_fast_skipped_frame_count"] == 2
    assert io_pipeline["source_dq_sidecar_frame_count"] == 0
    assert source_dq["passed"] is True
    assert source_dq["input_invalid_samples_before_rejection"] == 0
    assert source_dq["fast_skip_frame_count"] == 2
    assert source_dq["source_counts"] == {"no_source_dq_fast_skip": 2}
    assert source_dq["status_counts"] == {"no_source_dq_fast_skip": 2}
    assert source_dq["rows"] == []
    assert io_pipeline["calibration_batch_mode"] == "fits_u16be_bzero_gpu_decode_callback_release_batch"
    assert artifact["resident_frame_mask_contract"]["summary"]["unknown_zero_weight_frame_count"] == 0


def test_cli_resident_cuda_native_u16_path_calibration_is_opt_in(tmp_path: Path, monkeypatch) -> None:
    module = cuda_module_or_skip()
    if not hasattr(
        module.ResidentCalibratedStack,
        "calibrate_frames_fits_u16be_bzero_paths_multistream_timed",
    ):
        pytest.skip("native u16 GPU path calibration resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_u16_gpu_path_calibration"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_BATCH_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_QUEUE_READ", raising=False)
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_PATH_CALIBRATION", "1")
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v1",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_u16_gpu",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]
    assert io_pipeline["native_path_calibration_candidate"] is True
    assert io_pipeline["native_path_calibration_policy"] == "env_enabled"
    assert io_pipeline["native_path_calibration_requested"] is True
    assert io_pipeline["native_path_calibration_available"] is True
    assert io_pipeline["native_path_calibration_enabled"] is True
    assert io_pipeline["native_path_calibration_reason"] == "env_enabled"
    assert io_pipeline["native_path_calibration_batch_count"] >= 1
    assert io_pipeline["native_path_calibration_frame_count"] == 2
    assert io_pipeline["native_path_calibration_host_buffer_bytes"] == 2 * 24 * 24 * 2
    assert io_pipeline["native_path_calibration_host_buffer_model"] == (
        "cuda_host_alloc_portable_pinned_lane_buffers"
    )
    assert io_pipeline["native_path_calibration_host_buffer_pinned"] is True
    assert io_pipeline["fits_backend_counts"]["native_u16be_raw_path_calibration"] == 2
    assert io_pipeline["native_batch_read_enabled"] is False
    assert io_pipeline["native_queue_read_enabled"] is False
    assert io_pipeline["calibration_batch_mode"] == "fits_u16be_bzero_native_path_read_calibration_batch"
    assert io_pipeline["calibration_batch_timing_model"] == (
        "native_path_read_wave_then_h2d_gpu_decode_calibration"
    )
    assert io_pipeline["raw_gpu_h2d_bytes"] == 2 * 24 * 24 * 2
    assert io_pipeline["raw_gpu_float32_host_bytes_avoided"] == 2 * 24 * 24 * 4
    assert artifact["timing_s"]["light_native_path_calibration_total"] >= 0.0


def test_cli_resident_cuda_native_u16_completion_calibration_is_opt_in(tmp_path: Path, monkeypatch) -> None:
    module = cuda_module_or_skip()
    if not hasattr(
        module.ResidentCalibratedStack,
        "calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed",
    ):
        pytest.skip("native u16 GPU completion calibration resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_u16_gpu_completion_calibration"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_BATCH_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_QUEUE_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_PATH_CALIBRATION", raising=False)
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_COMPLETION_H2D_TIMING", "0")
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_COMPLETION_CALIBRATION", "1")
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_COMPLETION_WAVE_FILL_US", "25")
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v1",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_u16_gpu",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]
    io_overlap = artifact["resident_io_overlap"]
    assert io_pipeline["native_completion_calibration_candidate"] is True
    assert io_pipeline["native_completion_calibration_policy"] == "env_enabled"
    assert io_pipeline["native_completion_calibration_requested"] is True
    assert io_pipeline["native_completion_calibration_available"] is True
    assert io_pipeline["native_completion_calibration_enabled"] is True
    assert io_pipeline["native_completion_calibration_reason"] == "env_enabled"
    assert io_pipeline["native_completion_calibration_submit_count"] == 2
    assert io_pipeline["native_completion_calibration_completion_count"] == 2
    assert io_pipeline["native_completion_calibration_worker_count"] >= 1
    assert io_pipeline["native_completion_calibration_queue_buffer_count"] >= 2
    assert io_pipeline["native_path_calibration_read_backend_policy"] == "auto"
    expected_auto_backend = "win32_sequential_scan" if os.name == "nt" else "std_ifstream"
    assert io_pipeline["native_path_calibration_read_backend"] == expected_auto_backend
    native_completion_profile = artifact["resident_light_pipeline_profile"]["native_completion"]
    overlap_profile = artifact["resident_light_pipeline_profile"]["overlap"]
    assert io_overlap["read_supply_model"] == "native_completion_calibration"
    assert io_overlap["read_supply_worker_cumulative_source"] == "native_path_calibration_total_s"
    assert (
        io_overlap["read_supply_worker_cumulative_s"]
        == io_pipeline["native_path_calibration_total_s"]
    )
    assert (
        io_overlap["read_supply_file_read_cumulative_s"]
        == io_pipeline["native_path_calibration_file_read_s"]
    )
    assert (
        io_overlap["native_completion_worker_cumulative_s"]
        == io_pipeline["native_path_calibration_total_s"]
    )
    assert (
        io_overlap["native_completion_file_read_cumulative_s"]
        == io_pipeline["native_path_calibration_file_read_s"]
    )
    assert io_overlap["read_supply_overlap_saved_s"] >= 0.0
    assert io_overlap["read_supply_worker_to_wall_ratio"] is not None
    assert io_overlap["read_supply_effective_backend"] == expected_auto_backend
    assert overlap_profile["model"] == "native_completion_calibration"
    assert (
        overlap_profile["worker_cumulative_s"]
        == io_pipeline["native_path_calibration_total_s"]
    )
    assert (
        overlap_profile["file_read_cumulative_s"]
        == io_pipeline["native_path_calibration_file_read_s"]
    )
    assert native_completion_profile["read_backend_policy"] == "auto"
    assert native_completion_profile["read_backend"] == expected_auto_backend
    assert (
        native_completion_profile["worker_cumulative_s"]
        == io_pipeline["native_path_calibration_total_s"]
    )
    assert (
        native_completion_profile["file_read_cumulative_s"]
        == io_pipeline["native_path_calibration_file_read_s"]
    )
    assert io_pipeline["native_completion_queue_buffer_policy_source"] == "runtime_auto_base"
    assert io_pipeline["native_completion_queue_buffer_base_frames"] >= 2
    assert io_pipeline["native_completion_queue_buffer_requested_frames"] is None
    assert io_pipeline["native_completion_queue_buffer_planned_frames"] >= 2
    assert io_pipeline["native_completion_queue_buffer_effective_bytes"] == (
        io_pipeline["native_completion_calibration_queue_buffer_count"] * 24 * 24 * 2
    )
    assert io_pipeline["native_path_calibration_enabled"] is False
    assert io_pipeline["native_path_calibration_reason"] == "ignored_native_completion_enabled"
    assert io_pipeline["native_path_calibration_host_buffer_model"] == (
        "cuda_host_alloc_portable_pinned_completion_prestart_ring"
    )
    assert io_pipeline["native_path_calibration_host_buffer_pinned"] is True
    assert io_pipeline["native_completion_prestart_policy"] == "default_native_completion_calibration"
    assert io_pipeline["native_completion_prestart_requested"] is True
    assert io_pipeline["native_completion_prestart_enabled"] is True
    assert io_pipeline["native_completion_prestart_reason"] == "default_native_completion_calibration"
    assert io_pipeline["native_completion_prestart_batch_count"] == 1
    assert io_pipeline["native_completion_prestart_frame_count"] == 2
    assert io_pipeline["fits_backend_counts"]["native_u16be_raw_completion_calibration"] == 2
    assert io_pipeline["calibration_batch_mode"] == (
        "fits_u16be_bzero_native_completion_prestart_calibration_batch"
    )
    assert io_pipeline["calibration_batch_timing_model"] == (
        "native_completion_prestarted_queue_read_overlap_then_h2d_gpu_decode_calibration"
    )
    assert io_pipeline["calibration_wave_release_mode"] == "native_completion_queue_event_gated_slot_reuse"
    assert io_pipeline["native_completion_calibration_slot_release_mode"] == "event_query_deferred_reuse"
    assert (
        io_pipeline["native_completion_calibration_consumer_schedule_mode"]
        == "completion_prestart_lane_wave_drain"
    )
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_mode"] == "multi_wait"
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_mode_requested"] == "multi_wait"
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_mode_source"] == "cli"
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_policy"] == "timed_wait_25us"
    assert (
        io_pipeline["native_completion_calibration_consumer_wave_fill_wait_strategy"]
        == "condition_variable_wait_for"
    )
    assert (
        io_pipeline["native_completion_calibration_consumer_wave_fill_wait_strategy_requested"]
        == "condition_variable"
    )
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_source"] == "env"
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_wait_us"] == 25
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_requested_wait_us"] == 25
    assert io_pipeline["native_completion_calibration_consumer_wave_count"] >= 1
    assert io_pipeline["native_completion_calibration_consumer_max_wave_frames"] >= 1
    assert io_pipeline["native_completion_calibration_slot_reuse_count"] == 0
    assert io_pipeline["native_completion_calibration_final_h2d_collect_count"] == 2
    assert io_pipeline["native_completion_h2d_elapsed_collection_policy"] == "env_disabled"
    assert io_pipeline["native_completion_h2d_elapsed_collection_enabled"] is False
    assert io_pipeline["native_completion_h2d_elapsed_sample_count"] == 0
    assert io_pipeline["native_completion_h2d_elapsed_skipped_count"] == 2
    assert native_completion_profile["h2d_elapsed_collection_policy"] == "env_disabled"
    assert native_completion_profile["h2d_elapsed_collection_enabled"] is False
    assert native_completion_profile["h2d_elapsed_sample_count"] == 0
    assert native_completion_profile["h2d_elapsed_skipped_count"] == 2
    assert io_pipeline["raw_gpu_h2d_bytes"] == 2 * 24 * 24 * 2
    assert io_pipeline["raw_gpu_float32_host_bytes_avoided"] == 2 * 24 * 24 * 4


def test_cli_resident_cuda_native_completion_prestart_is_default_for_completion(
    tmp_path: Path, monkeypatch
) -> None:
    module = cuda_module_or_skip()
    required = (
        "begin_fits_u16be_bzero_paths_completion_queue_read_timed",
        "finish_fits_u16be_bzero_paths_completion_queue_calibration_timed",
        "cancel_fits_u16be_bzero_paths_completion_queue_read",
    )
    if not all(hasattr(module.ResidentCalibratedStack, name) for name in required):
        pytest.skip("native u16 GPU completion prestart calibration resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_completion_prestart_default"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_BATCH_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_QUEUE_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_PATH_CALIBRATION", raising=False)
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_COMPLETION_CALIBRATION", "1")
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_COMPLETION_H2D_TIMING", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_COMPLETION_PRESTART", raising=False)
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v1",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_u16_gpu",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]

    assert io_pipeline["native_completion_calibration_enabled"] is True
    assert io_pipeline["native_completion_prestart_supported"] is True
    assert io_pipeline["native_completion_prestart_policy"] == "default_native_completion_calibration"
    assert io_pipeline["native_completion_prestart_requested"] is True
    assert io_pipeline["native_completion_prestart_enabled"] is True
    assert io_pipeline["native_completion_prestart_reason"] == "default_native_completion_calibration"
    assert io_pipeline["native_completion_prestart_batch_count"] == 1
    assert io_pipeline["native_completion_prestart_frame_count"] == 2
    assert io_pipeline["native_completion_prestart_cancel_count"] == 0
    assert io_pipeline["native_completion_prestart_batch_index_mismatch_count"] == 0
    assert io_pipeline["native_completion_calibration_submit_count"] == 2
    assert io_pipeline["native_completion_calibration_completion_count"] == 2
    assert io_pipeline["native_completion_h2d_elapsed_collection_policy"] == "default_enabled"
    assert io_pipeline["native_completion_h2d_elapsed_collection_enabled"] is True
    assert io_pipeline["native_completion_h2d_elapsed_sample_count"] == 2
    assert io_pipeline["native_completion_h2d_elapsed_skipped_count"] == 0
    assert io_pipeline["native_path_calibration_host_buffer_model"] == (
        "cuda_host_alloc_portable_pinned_completion_prestart_ring"
    )
    assert io_pipeline["calibration_batch_mode"] == (
        "fits_u16be_bzero_native_completion_prestart_calibration_batch"
    )
    assert io_pipeline["calibration_batch_timing_model"] == (
        "native_completion_prestarted_queue_read_overlap_then_h2d_gpu_decode_calibration"
    )


def test_cli_resident_cuda_reference_scout_handoff_matches_internal_prestart(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = cuda_module_or_skip()
    required = (
        "prepare_fits_u16be_bzero_paths_completion_queue_read_timed",
        "start_fits_u16be_bzero_paths_completion_queue_read_timed",
        "begin_fits_u16be_bzero_paths_completion_queue_read_timed",
        "finish_fits_u16be_bzero_paths_completion_queue_calibration_timed",
        "cancel_fits_u16be_bzero_paths_completion_queue_read",
    )
    if not all(hasattr(module.ResidentCalibratedStack, name) for name in required):
        pytest.skip("native u16 GPU completion prestart calibration resident path is not available")
    dataset = _u16_gpu_reference_scout_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    handoff_run = tmp_path / "resident_reference_scout_handoff"
    control_run = tmp_path / "resident_reference_scout_internal_prestart"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_COMPLETION_PRESTART", raising=False)
    common = [
        "run",
        "--plan",
        str(plan),
        "--backend",
        "cuda",
        "--memory-mode",
        "resident",
        "--resident-runtime-preset",
        "throughput-v4-native-completion",
        "--until-stage",
        "integration",
        "--local-normalization",
        "off",
        "--integration-rejection",
        "none",
        "--integration-weighting",
        "none",
        "--resident-registration",
        "auto",
        "--resident-star-threshold",
        "20",
        "--resident-star-max-candidates",
        "48",
        "--resident-star-tolerance-px",
        "3",
        "--resident-warp-interpolation",
        "bilinear",
        "--resident-output-maps",
        "audit",
        "--flat-floor",
        "0.05",
    ]
    assert main(
        [
            *common,
            "--out",
            str(handoff_run),
            "--resident-native-read-handoff",
            "on",
            "--resident-reference-scout-source",
            "native_completion",
        ]
    ) == 0
    assert main(
        [
            *common,
            "--out",
            str(control_run),
            "--resident-native-read-handoff",
            "off",
            "--resident-reference-scout-source",
            "fits_crop",
        ]
    ) == 0

    handoff = read_json(handoff_run / "resident_native_read_handoff.json")
    scout = read_json(handoff_run / "resident_reference_scout.json")
    artifact = read_json(handoff_run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]
    timing = read_json(handoff_run / "run_timing.json")

    assert handoff["status"] == "consumed"
    assert handoff["duplicate_full_frame_reads"] is False
    assert handoff["group"]["prestarted_frame_count"] == 3
    assert handoff["memory"]["native_host_buffer_pinned"] is True
    assert handoff["prepare_timing"]["queue_prepared"] is True
    assert handoff["prepare_timing"]["prestart_started"] is False
    assert handoff["launch_timing"]["prestart_started"] is True
    assert handoff["source_stage"] == "resident_reference_native_completion_capture_pre_calibration_launch"
    assert handoff["timing_s"]["preparation_wait_after_samples"] is None
    assert handoff["timing_s"]["preparation_overlap"] is None
    assert scout["sample_cache"]["model"] == "native_completion_raw_u16_first_read_sample_capture"
    assert scout["sample_cache"]["fits_read_count"] == 0
    assert scout["sample_cache"]["native_full_frame_read_reuse_count"] == 3
    assert scout["sample_cache"]["handoff_callback"] is None
    assert io_pipeline["native_completion_prestart_origin"] == "native_reference_capture_handoff"
    assert io_pipeline["resident_native_read_handoff_group"] is True
    assert io_pipeline["resident_stack_origin"] == "native_reference_capture_read_handoff"
    assert io_pipeline["resident_reference_capture_enabled"] is True
    assert io_pipeline["resident_reference_capture_frame_count"] == 3
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_wait_strategy"] == (
        "condition_variable_wait_for"
    )
    assert io_pipeline[
        "native_completion_calibration_consumer_wave_fill_wait_strategy_requested"
    ] == "condition_variable"
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_wait_budget_s"] >= 0.0
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_wait_overshoot_s"] >= 0.0
    assert io_pipeline["resident_reference_capture_metadata"][
        "native_completion_reference_scout_captured_frame_offsets"
    ] == [0, 1, 2]
    assert io_pipeline["resident_reference_capture_metadata"][
        "native_completion_reference_scout_requested_count"
    ] == 3
    assert io_pipeline["resident_native_read_handoff_prepare_worker_s"] > 0.0
    assert io_pipeline["resident_native_read_handoff_prepare_wait_s"] == 0.0
    assert io_pipeline["resident_native_read_handoff_prepare_overlap_s"] == 0.0
    assert [row["stage"] for row in timing["stages"]][:2] == [
        "resident_reference_native_capture_prepare",
        "resident_reference_admission",
    ]

    control = read_json(control_run / "resident_native_read_handoff.json")
    control_scout = read_json(control_run / "resident_reference_scout.json")
    assert control["status"] == "not_started"
    assert control["reason"] == "explicitly_disabled"
    assert scout["reference_frame_id"] == control_scout["reference_frame_id"]
    assert scout["frame_quality"] == control_scout["frame_quality"]
    for handoff_path in sorted((handoff_run / "integration").glob("*.fits")):
        control_path = control_run / "integration" / handoff_path.name
        assert control_path.exists()
        assert np.array_equal(read_fits_data(handoff_path), read_fits_data(control_path))


def test_cli_resident_cuda_native_completion_prestart_honors_env_enable(
    tmp_path: Path, monkeypatch
) -> None:
    module = cuda_module_or_skip()
    required = (
        "begin_fits_u16be_bzero_paths_completion_queue_read_timed",
        "finish_fits_u16be_bzero_paths_completion_queue_calibration_timed",
        "cancel_fits_u16be_bzero_paths_completion_queue_read",
    )
    if not all(hasattr(module.ResidentCalibratedStack, name) for name in required):
        pytest.skip("native u16 GPU completion prestart calibration resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_completion_prestart"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_BATCH_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_QUEUE_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_PATH_CALIBRATION", raising=False)
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_COMPLETION_CALIBRATION", "1")
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_COMPLETION_H2D_TIMING", "1")
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_COMPLETION_PRESTART", "1")
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v1",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_u16_gpu",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]

    assert io_pipeline["native_completion_calibration_enabled"] is True
    assert io_pipeline["native_completion_prestart_supported"] is True
    assert io_pipeline["native_completion_prestart_policy"] == "env_enabled"
    assert io_pipeline["native_completion_prestart_requested"] is True
    assert io_pipeline["native_completion_prestart_enabled"] is True
    assert io_pipeline["native_completion_prestart_reason"] == "env_enabled"
    assert io_pipeline["native_completion_prestart_batch_count"] == 1
    assert io_pipeline["native_completion_prestart_frame_count"] == 2
    assert io_pipeline["native_completion_prestart_cancel_count"] == 0
    assert io_pipeline["native_completion_prestart_batch_index_mismatch_count"] == 0
    assert io_pipeline["native_completion_calibration_submit_count"] == 2
    assert io_pipeline["native_completion_calibration_completion_count"] == 2
    assert io_pipeline["native_completion_h2d_elapsed_collection_policy"] == "env_enabled"
    assert io_pipeline["native_completion_h2d_elapsed_collection_enabled"] is True
    assert io_pipeline["native_completion_h2d_elapsed_sample_count"] == 2
    assert io_pipeline["native_completion_h2d_elapsed_skipped_count"] == 0
    assert io_pipeline["native_path_calibration_host_buffer_model"] == (
        "cuda_host_alloc_portable_pinned_completion_prestart_ring"
    )
    assert io_pipeline["calibration_batch_mode"] == (
        "fits_u16be_bzero_native_completion_prestart_calibration_batch"
    )
    assert io_pipeline["calibration_batch_timing_model"] == (
        "native_completion_prestarted_queue_read_overlap_then_h2d_gpu_decode_calibration"
    )


def test_cli_resident_cuda_native_completion_prestart_env_can_disable(
    tmp_path: Path, monkeypatch
) -> None:
    module = cuda_module_or_skip()
    required = (
        "begin_fits_u16be_bzero_paths_completion_queue_read_timed",
        "finish_fits_u16be_bzero_paths_completion_queue_calibration_timed",
        "cancel_fits_u16be_bzero_paths_completion_queue_read",
    )
    if not all(hasattr(module.ResidentCalibratedStack, name) for name in required):
        pytest.skip("native u16 GPU completion prestart calibration resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_completion_prestart_disabled"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_BATCH_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_QUEUE_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_PATH_CALIBRATION", raising=False)
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_COMPLETION_CALIBRATION", "1")
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_COMPLETION_PRESTART", "0")
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v1",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_u16_gpu",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]

    assert io_pipeline["native_completion_calibration_enabled"] is True
    assert io_pipeline["native_completion_prestart_supported"] is True
    assert io_pipeline["native_completion_prestart_policy"] == "env_disabled"
    assert io_pipeline["native_completion_prestart_requested"] is False
    assert io_pipeline["native_completion_prestart_enabled"] is False
    assert io_pipeline["native_completion_prestart_reason"] == "env_disabled"
    assert io_pipeline["native_completion_prestart_batch_count"] == 0
    assert io_pipeline["native_completion_prestart_frame_count"] == 0
    assert io_pipeline["native_path_calibration_host_buffer_model"] == (
        "cuda_host_alloc_portable_pinned_completion_ring"
    )
    assert io_pipeline["calibration_batch_mode"] == (
        "fits_u16be_bzero_native_completion_calibration_batch"
    )
    assert io_pipeline["calibration_batch_timing_model"] == (
        "native_completion_queue_read_then_h2d_gpu_decode_calibration"
    )


def test_cli_resident_cuda_native_completion_runtime_preset_is_cli_opt_in(
    tmp_path: Path, monkeypatch
) -> None:
    module = cuda_module_or_skip()
    if not hasattr(
        module.ResidentCalibratedStack,
        "calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed",
    ):
        pytest.skip("native u16 GPU completion calibration resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_completion_runtime_preset"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_BATCH_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_QUEUE_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_PATH_CALIBRATION", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_COMPLETION_CALIBRATION", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_COMPLETION_WAVE_FILL_US", raising=False)
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v4-native-completion",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_u16_gpu",
            "--resident-native-completion-wave-fill-mode",
            "single_wait",
            "--resident-native-completion-wave-fill-us",
            "250",
            "--resident-native-completion-wave-fill-wait-strategy",
            "micro_poll",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]
    assert io_pipeline["native_completion_calibration_policy"] == "cli_enabled"
    assert io_pipeline["native_completion_calibration_enabled"] is True
    assert io_pipeline["native_completion_calibration_reason"] == "cli_enabled"
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_mode"] == "single_wait"
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_mode_requested"] == "single_wait"
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_mode_source"] == "cli"
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_policy"] == "single_wait_250us"
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_wait_strategy"] == "micro_poll_yield"
    assert io_pipeline[
        "native_completion_calibration_consumer_wave_fill_wait_strategy_requested"
    ] == "micro_poll"
    assert io_pipeline[
        "native_completion_calibration_consumer_wave_fill_wait_strategy_source"
    ] == "cli"
    assert io_pipeline[
        "native_completion_calibration_consumer_wave_fill_auto_micro_poll_max_wait_us"
    ] == (1000 if os.name == "nt" else 500)
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_source"] == "cli"
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_wait_us"] == 250
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_requested_wait_us"] == 250
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_wait_budget_s"] >= 0.0
    assert io_pipeline["native_completion_calibration_consumer_wave_fill_wait_overshoot_s"] >= 0.0
    assert io_pipeline["native_path_calibration_enabled"] is False
    assert io_pipeline["native_path_calibration_reason"] == "ignored_native_completion_enabled"
    assert io_pipeline["native_completion_prestart_policy"] == "default_native_completion_calibration"
    assert io_pipeline["native_completion_prestart_requested"] is True
    assert io_pipeline["native_completion_prestart_enabled"] is True
    assert io_pipeline["native_completion_prestart_reason"] == "default_native_completion_calibration"
    assert io_pipeline["native_completion_prestart_batch_count"] == 1
    assert io_pipeline["native_completion_prestart_frame_count"] == 2
    assert io_pipeline["calibration_batch_mode"] == (
        "fits_u16be_bzero_native_completion_prestart_calibration_batch"
    )
    assert artifact["timing_s"]["light_read_decode"] == 0.0


def test_cli_resident_cuda_native_completion_queue_buffer_frames_are_explicit(
    tmp_path: Path, monkeypatch
) -> None:
    module = cuda_module_or_skip()
    if not hasattr(
        module.ResidentCalibratedStack,
        "calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed",
    ):
        pytest.skip("native u16 GPU completion calibration resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_completion_queue_buffer_frames"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_BATCH_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_QUEUE_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_PATH_CALIBRATION", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_COMPLETION_CALIBRATION", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_COMPLETION_WAVE_FILL_US", raising=False)
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v4-native-completion",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_u16_gpu",
            "--resident-native-completion-queue-buffer-frames",
            "64",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]
    profile = artifact["resident_light_pipeline_profile"]["native_completion"]
    assert io_pipeline["native_completion_calibration_enabled"] is True
    assert io_pipeline["native_completion_queue_buffer_policy_source"] == "explicit_cli"
    assert io_pipeline["native_completion_queue_buffer_requested_frames"] == 64
    assert io_pipeline["native_completion_queue_buffer_planned_frames"] == 64
    assert io_pipeline["native_completion_calibration_queue_buffer_count"] == 2
    assert io_pipeline["native_completion_queue_buffer_estimated_bytes"] == 64 * 24 * 24 * 2
    assert io_pipeline["native_completion_queue_buffer_effective_bytes"] == 2 * 24 * 24 * 2
    assert profile["queue_buffer_policy_source"] == "explicit_cli"
    assert profile["queue_buffer_requested_frames"] == 64
    assert profile["queue_buffer_planned_frames"] == 64


def test_cli_resident_cuda_native_completion_queue_buffer_uses_ram_budget(
    tmp_path: Path, monkeypatch
) -> None:
    module = cuda_module_or_skip()
    if not hasattr(
        module.ResidentCalibratedStack,
        "calibrate_frames_fits_u16be_bzero_paths_completion_queue_timed",
    ):
        pytest.skip("native u16 GPU completion calibration resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path, light_count=40)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_completion_ram_budget"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_BATCH_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_QUEUE_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_PATH_CALIBRATION", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_COMPLETION_CALIBRATION", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_COMPLETION_WAVE_FILL_US", raising=False)
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v4-native-completion",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_u16_gpu",
            "--ram-budget-gb",
            "0.001",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]
    profile = artifact["resident_light_pipeline_profile"]["native_completion"]
    assert io_pipeline["native_completion_calibration_enabled"] is True
    assert io_pipeline["native_completion_queue_buffer_policy_source"] == "ram_budget_auto"
    assert io_pipeline["native_completion_queue_buffer_budget_reason"] == "ram_budget_expanded"
    assert io_pipeline["native_completion_queue_buffer_requested_frames"] is None
    assert io_pipeline["native_completion_queue_buffer_base_frames"] == 32
    assert io_pipeline["native_completion_queue_buffer_ram_budget_gb"] == pytest.approx(0.001)
    assert io_pipeline["native_completion_queue_buffer_ram_budget_fraction"] == pytest.approx(0.25)
    assert io_pipeline["native_completion_queue_buffer_raw_frame_bytes"] == 24 * 24 * 2
    assert io_pipeline["native_completion_queue_buffer_ram_budget_cap_frames"] == 40
    assert io_pipeline["native_completion_queue_buffer_planned_frames"] == 40
    assert io_pipeline["native_completion_calibration_queue_buffer_count"] == 40
    assert io_pipeline["native_completion_queue_buffer_estimated_bytes"] == 40 * 24 * 24 * 2
    assert io_pipeline["native_completion_queue_buffer_effective_bytes"] == 40 * 24 * 24 * 2
    assert profile["queue_buffer_policy_source"] == "ram_budget_auto"
    assert profile["queue_buffer_budget_reason"] == "ram_budget_expanded"
    assert profile["queue_buffer_ram_budget_gb"] == pytest.approx(0.001)
    assert profile["queue_buffer_ram_budget_cap_frames"] == 40
    assert profile["queue_buffer_planned_frames"] == 40


def test_cli_resident_cuda_native_u16_batch_read_is_opt_in(tmp_path: Path, monkeypatch) -> None:
    module = cuda_module_or_skip()
    if (
        not hasattr(
            module.ResidentCalibratedStack,
            "calibrate_frames_fits_u16be_bzero_host_async_multistream_callback_release_timed",
        )
        or not hasattr(module, "read_simple_fits_raw_batch_into_u8")
    ):
        pytest.skip("native u16 GPU batch decode resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_u16_gpu_batch_read"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_QUEUE_READ", raising=False)
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_BATCH_READ", "1")
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v1",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_u16_gpu",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    io_pipeline = read_json(run / "resident_artifacts.json")["artifacts"][0]["resident_io_pipeline"]
    assert io_pipeline["native_batch_read_candidate"] is True
    assert io_pipeline["native_batch_read_policy"] == "env_enabled"
    assert io_pipeline["native_batch_read_requested"] is True
    assert io_pipeline["native_batch_read_available"] is True
    assert io_pipeline["native_batch_read_enabled"] is True
    assert io_pipeline["native_batch_read_frame_count"] == 2
    assert io_pipeline["native_batch_read_submit_count"] >= 1
    assert io_pipeline["fits_backend_counts"]["native_u16be_raw_batch"] == 2
    assert io_pipeline["native_queue_read_enabled"] is False


def test_cli_resident_cuda_native_u16_queue_read_is_opt_in(tmp_path: Path, monkeypatch) -> None:
    module = cuda_module_or_skip()
    if (
        not hasattr(
            module.ResidentCalibratedStack,
            "calibrate_frames_fits_u16be_bzero_host_async_multistream_callback_release_timed",
        )
        or not hasattr(module, "raw_fits_read_queue_available")
        or not module.raw_fits_read_queue_available()
    ):
        pytest.skip("native u16 GPU queued read resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_u16_gpu_queue_read"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_BATCH_READ", raising=False)
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_QUEUE_READ", "1")
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_QUEUE_DRAIN_MODE", "inline")
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v1",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_u16_gpu",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    io_pipeline = read_json(run / "resident_artifacts.json")["artifacts"][0]["resident_io_pipeline"]
    assert io_pipeline["native_queue_read_candidate"] is True
    assert io_pipeline["native_queue_read_policy"] == "env_enabled"
    assert io_pipeline["native_queue_read_requested"] is True
    assert io_pipeline["native_queue_read_available"] is True
    assert io_pipeline["native_queue_read_enabled"] is True
    assert io_pipeline["native_queue_read_drain_mode"] == "inline"
    assert io_pipeline["native_queue_read_submit_count"] == 2
    assert io_pipeline["native_queue_read_completion_count"] == 2
    assert io_pipeline["native_queue_read_worker_count"] >= 1
    assert io_pipeline["native_queue_read_inline_wait_count"] >= 1
    assert io_pipeline["native_queue_read_thread_wait_count"] == 0
    assert io_pipeline["fits_backend_counts"]["native_u16be_raw_queue"] == 2
    assert io_pipeline["native_batch_read_enabled"] is False


def test_cli_resident_cuda_native_u16_queue_read_default_drain_is_thread(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = cuda_module_or_skip()
    if (
        not hasattr(
            module.ResidentCalibratedStack,
            "calibrate_frames_fits_u16be_bzero_host_async_multistream_callback_release_timed",
        )
        or not hasattr(module, "raw_fits_read_queue_available")
        or not module.raw_fits_read_queue_available()
    ):
        pytest.skip("native u16 GPU queued read resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_u16_gpu_queue_read_thread_drain"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_BATCH_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_QUEUE_DRAIN_MODE", raising=False)
    monkeypatch.setenv("GLASS_RESIDENT_NATIVE_QUEUE_READ", "1")
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v1",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_u16_gpu",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    io_pipeline = read_json(run / "resident_artifacts.json")["artifacts"][0]["resident_io_pipeline"]
    assert io_pipeline["native_queue_read_enabled"] is True
    assert io_pipeline["native_queue_read_drain_mode"] == "thread"
    assert io_pipeline["native_queue_read_completion_count"] == 2
    assert io_pipeline["native_queue_read_thread_wait_count"] >= 1
    assert io_pipeline["native_queue_read_inline_wait_count"] == 0
    assert io_pipeline["fits_backend_counts"]["native_u16be_raw_queue"] == 2


def test_cli_resident_cuda_throughput_v3_uses_cli_native_queue_read(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = cuda_module_or_skip()
    if (
        not hasattr(
            module.ResidentCalibratedStack,
            "calibrate_frames_fits_u16be_bzero_host_async_multistream_callback_release_timed",
        )
        or not hasattr(module, "raw_fits_read_queue_available")
        or not module.raw_fits_read_queue_available()
    ):
        pytest.skip("native u16 GPU queued read resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_native_queue_read_v3_default"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_BATCH_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_QUEUE_READ", raising=False)
    monkeypatch.delenv("GLASS_RESIDENT_NATIVE_QUEUE_DRAIN_MODE", raising=False)
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v3-io",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "native_u16_gpu",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    timing = read_json(run / "run_timing.json")
    io_pipeline = read_json(run / "resident_artifacts.json")["artifacts"][0]["resident_io_pipeline"]
    preset = timing["resident_runtime_preset_effective"]
    assert preset["preset"] == "throughput-v3-io"
    assert preset["applied"]["resident_native_queue_read"] == "on"
    assert preset["applied"]["resident_native_queue_drain_mode"] == "thread"
    assert timing["resident_native_queue_read"] == "on"
    assert timing["resident_native_queue_drain_mode"] == "thread"
    assert io_pipeline["native_queue_read_candidate"] is True
    assert io_pipeline["native_queue_read_policy"] == "cli_enabled"
    assert io_pipeline["native_queue_read_requested"] is True
    assert io_pipeline["native_queue_read_available"] is True
    assert io_pipeline["native_queue_read_enabled"] is True
    assert io_pipeline["native_queue_read_drain_mode"] == "thread"
    assert io_pipeline["native_queue_read_drain_source"] == "cli"
    assert io_pipeline["native_queue_read_completion_count"] == 2
    assert io_pipeline["fits_backend_counts"]["native_u16be_raw_queue"] == 2
    assert io_pipeline["native_batch_read_enabled"] is False


def test_cli_resident_cuda_auto_selects_native_u16_gpu_for_compatible_group(tmp_path: Path):
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "calibrate_frames_fits_u16be_bzero_host_async_multistream_callback_release_timed"):
        pytest.skip("native u16 GPU decode resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_auto_u16_gpu"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v1",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "auto",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]
    selection = io_pipeline["resident_fits_auto_selection"]

    assert io_pipeline["fits_read_mode"] == "auto"
    assert io_pipeline["fits_read_mode_requested"] == "auto"
    assert io_pipeline["fits_read_mode_effective"] == "native_u16_gpu"
    native_raw_count = io_pipeline["fits_backend_counts"].get(
        "native_u16be_raw",
        0,
    ) + io_pipeline["fits_backend_counts"].get("native_u16be_raw_batch", 0)
    assert native_raw_count == 2
    assert io_pipeline["raw_gpu_decode_enabled"] is True
    assert io_pipeline["raw_gpu_h2d_bytes"] == 2 * 24 * 24 * 2
    assert selection["policy"] == "guarded_auto"
    assert selection["raw_u16_gpu"]["checked"] is True
    assert selection["raw_u16_gpu"]["runtime_eligible"] is True
    assert selection["raw_u16_gpu"]["eligible"] is True
    assert selection["raw_u16_gpu"]["selected"] is True
    assert selection["raw_u16_gpu"]["eligible_frame_count"] == 2
    assert selection["raw_u16_gpu"]["spec_cache_frame_count"] == 2
    assert selection["raw_u16_gpu"]["plan_header_spec_count"] == 2
    assert selection["raw_u16_gpu"]["file_header_probe_count"] == 0
    assert selection["raw_u16_gpu"]["spec_source_counts"] == {"plan_header_summary": 2}
    assert selection["raw_u16_gpu"]["fallback_reason_counts"] == {}
    assert io_pipeline["fits_header_spec_cache_enabled"] is True
    assert io_pipeline["fits_header_spec_cache_frame_count"] == 2
    assert io_pipeline["fits_header_spec_cache_hit_count"] == 2
    assert artifact["resident_io_overlap"]["fits_read_mode_effective"] == "native_u16_gpu"
    assert artifact["resident_io_overlap"]["fits_header_spec_cache_hit_count"] == 2


def test_cli_resident_cuda_default_fits_read_mode_is_guarded_auto(tmp_path: Path):
    module = cuda_module_or_skip()
    if not hasattr(module.ResidentCalibratedStack, "calibrate_frames_fits_u16be_bzero_host_async_multistream_callback_release_timed"):
        pytest.skip("native u16 GPU decode resident path is not available")
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_default_guarded_auto_u16_gpu"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v1",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]
    run_timing = read_json(run / "run_timing.json")
    mode_resolution = io_pipeline["fits_read_mode_resolution"]

    assert io_pipeline["fits_read_mode"] == "auto"
    assert io_pipeline["fits_read_mode_requested"] == "auto"
    assert io_pipeline["fits_read_mode_effective"] == "native_u16_gpu"
    native_raw_count = io_pipeline["fits_backend_counts"].get(
        "native_u16be_raw",
        0,
    ) + io_pipeline["fits_backend_counts"].get("native_u16be_raw_batch", 0)
    assert native_raw_count == 2
    assert io_pipeline["fits_header_spec_cache_enabled"] is True
    assert io_pipeline["fits_header_spec_cache_frame_count"] == 2
    assert io_pipeline["fits_header_spec_cache_hit_count"] == 2
    assert io_pipeline["prefetch_host_allocation_mode"] == "single_slab"
    assert io_pipeline["prefetch_host_allocation_count"] == 1
    assert io_pipeline["prefetch_host_allocation_fallback_reason"] == ""
    assert mode_resolution["source"] == "resident_cuda_guarded_auto_default"
    assert mode_resolution["explicit"] is False
    assert mode_resolution["requested"] is None
    assert mode_resolution["effective"] == "auto"
    assert artifact["resident_io_overlap"]["fits_read_mode_resolution"]["source"] == "resident_cuda_guarded_auto_default"
    assert (
        run_timing["resident_fits_read_mode_resolution"]["source"]
        == "resident_cuda_guarded_auto_default"
    )


def test_cli_resident_cuda_default_fits_read_mode_falls_back_for_float32_group(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_dark_group_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_default_guarded_auto_float32"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v1",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]
    selection = io_pipeline["resident_fits_auto_selection"]
    mode_resolution = io_pipeline["fits_read_mode_resolution"]

    assert io_pipeline["fits_read_mode"] == "auto"
    assert io_pipeline["fits_read_mode_requested"] == "auto"
    assert io_pipeline["fits_read_mode_effective"] == "auto"
    assert io_pipeline["fits_backend_counts"]["fast_simple"] >= 1
    assert io_pipeline["raw_gpu_decode_enabled"] is False
    assert mode_resolution["source"] == "resident_cuda_guarded_auto_default"
    assert selection["fallback_mode"] == "auto"
    assert selection["fallback_reason"] == "raw_u16_gpu_group_ineligible"
    assert selection["raw_u16_gpu"]["checked"] is True
    assert selection["raw_u16_gpu"]["selected"] is False
    assert selection["raw_u16_gpu"]["eligible"] is False
    assert selection["raw_u16_gpu"]["fallback_reason_counts"]["bitpix_not_16:-32"] == 2


def test_cli_resident_cuda_explicit_astropy_fits_read_mode_is_preserved(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _u16_gpu_decode_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run = tmp_path / "resident_explicit_astropy"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0
    assert main(
        [
            "run",
            "--plan",
            str(plan),
            "--out",
            str(run),
            "--backend",
            "cuda",
            "--memory-mode",
            "resident",
            "--resident-runtime-preset",
            "throughput-v1",
            "--until-stage",
            "integration",
            "--local-normalization",
            "off",
            "--integration-rejection",
            "none",
            "--integration-weighting",
            "none",
            "--resident-registration",
            "off",
            "--resident-fits-read-mode",
            "astropy",
            "--flat-floor",
            "0.05",
        ]
    ) == 0

    artifact = read_json(run / "resident_artifacts.json")["artifacts"][0]
    io_pipeline = artifact["resident_io_pipeline"]
    mode_resolution = io_pipeline["fits_read_mode_resolution"]

    assert io_pipeline["fits_read_mode"] == "astropy"
    assert io_pipeline["fits_read_mode_requested"] == "astropy"
    assert io_pipeline["fits_read_mode_effective"] == "astropy"
    assert io_pipeline["fits_backend_counts"]["astropy_scaled_memmap"] == 2
    assert io_pipeline["raw_gpu_decode_enabled"] is False
    assert mode_resolution["source"] == "explicit"
    assert mode_resolution["explicit"] is True
    assert mode_resolution["effective"] == "astropy"


def test_cli_resident_cuda_shared_master_cache_reuses_across_runs(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_dark_group_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    cache = tmp_path / "shared_resident_master_cache"
    run_a = tmp_path / "resident_cache_first"
    run_b = tmp_path / "resident_cache_second"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    base_args = [
        "run",
        "--plan",
        str(plan),
        "--backend",
        "cuda",
        "--memory-mode",
        "resident",
        "--until-stage",
        "integration",
        "--local-normalization",
        "off",
        "--integration-rejection",
        "none",
        "--integration-weighting",
        "none",
        "--resident-registration",
        "off",
        "--flat-floor",
        "0.05",
        "--resident-master-cache-dir",
        str(cache),
    ]

    assert main([*base_args, "--out", str(run_a)]) == 0
    assert main([*base_args, "--out", str(run_b)]) == 0

    first_resident = read_json(run_a / "resident_artifacts.json")
    second_resident = read_json(run_b / "resident_artifacts.json")
    first_cache = read_json(run_a / "resident_master_cache.json")
    second_cache = read_json(run_b / "resident_master_cache.json")
    second_integration = read_json(run_b / "integration_results.json")
    first_sets = first_resident["artifacts"][0]["master_stats"]["sets"]
    second_artifact = second_resident["artifacts"][0]
    second_sets = second_artifact["master_stats"]["sets"]

    assert cache.exists()
    assert list(cache.glob("*_master_stats.json"))
    assert {item["cache_scope"] for item in first_sets.values()} == {"shared"}
    assert {item["cache_scope"] for item in second_sets.values()} == {"shared"}
    assert {item["cache_hit"] for item in first_sets.values()} == {False}
    assert {item["cache_hit"] for item in second_sets.values()} == {True}
    assert second_artifact["resident_io_pipeline"]["master_cache_scope"] == "shared"
    assert second_artifact["resident_io_pipeline"]["master_cache_dir"] == str(cache)
    assert first_cache["summary"]["cache_miss_count"] == len(first_sets)
    assert first_cache["summary"]["cache_hit_count"] == 0
    assert second_cache["summary"]["cache_hit_count"] == len(second_sets)
    assert second_cache["summary"]["cache_miss_count"] == 0
    assert second_cache["summary"]["passed"] is True
    assert second_cache["summary"]["cache_scope_counts"] == {"shared": len(second_sets)}
    assert all(entry["complete"] for group in second_cache["groups"] for entry in group["entries"])
    assert second_artifact["resident_master_cache"]["path"] == str(run_b / "resident_master_cache.json")
    assert second_artifact["resident_master_cache"]["summary"]["cache_hit_count"] == len(second_sets)
    assert second_integration["resident_master_cache_path"] == str(run_b / "resident_master_cache.json")
    assert second_integration["resident_master_cache_summary"]["cache_hit_count"] == len(second_sets)
    assert "--resident-master-cache-dir" in (run_b / "run_command.txt").read_text(encoding="utf-8")


def test_cli_resident_cuda_auto_master_cache_reuses_output_parent_cache(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_dark_group_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run_a = tmp_path / "resident_auto_cache_first"
    run_b = tmp_path / "resident_auto_cache_second"
    expected_cache = tmp_path / "resident_master_cache"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    base_args = [
        "run",
        "--plan",
        str(plan),
        "--backend",
        "cuda",
        "--memory-mode",
        "resident",
        "--until-stage",
        "integration",
        "--local-normalization",
        "off",
        "--integration-rejection",
        "none",
        "--integration-weighting",
        "none",
        "--resident-registration",
        "off",
        "--flat-floor",
        "0.05",
    ]

    assert main([*base_args, "--out", str(run_a)]) == 0
    assert main([*base_args, "--out", str(run_b)]) == 0

    first_artifact = read_json(run_a / "resident_artifacts.json")["artifacts"][0]
    second_artifact = read_json(run_b / "resident_artifacts.json")["artifacts"][0]
    first_cache = read_json(run_a / "resident_master_cache.json")
    second_cache = read_json(run_b / "resident_master_cache.json")
    second_integration = read_json(run_b / "integration_results.json")

    assert expected_cache.exists()
    assert first_artifact["resident_io_pipeline"]["master_cache_dir"] == str(expected_cache)
    assert first_artifact["resident_io_pipeline"]["master_cache_scope"] == "shared"
    assert first_artifact["resident_io_pipeline"]["master_cache_policy_requested"] == "auto"
    assert first_artifact["resident_io_pipeline"]["master_cache_policy_effective"] == "shared"
    assert first_artifact["resident_io_pipeline"]["master_cache_policy_source"] == "output_parent_default"
    assert first_cache["policy"] == {
        "requested": "auto",
        "effective": "shared",
        "source": "output_parent_default",
        "dir": str(expected_cache),
    }
    assert first_cache["summary"]["cache_miss_count"] > 0
    assert first_cache["summary"]["cache_hit_count"] == 0
    assert second_cache["summary"]["cache_hit_count"] == first_cache["summary"]["cache_miss_count"]
    assert second_cache["summary"]["cache_miss_count"] == 0
    assert second_artifact["resident_io_pipeline"]["master_cache_dir"] == str(expected_cache)
    assert second_integration["resident_master_cache_summary"]["cache_hit_count"] == (
        first_cache["summary"]["cache_miss_count"]
    )


def test_cli_resident_cuda_master_cache_policy_run_keeps_run_local_cache(tmp_path: Path):
    cuda_module_or_skip()
    dataset = _two_dark_group_dataset(tmp_path)
    manifest = tmp_path / "manifest.json"
    plan = tmp_path / "processing_plan.json"
    run_a = tmp_path / "resident_run_cache_first"
    run_b = tmp_path / "resident_run_cache_second"

    assert main(["scan", "--root", str(dataset), "--out", str(manifest)]) == 0
    assert main(["plan", "--manifest", str(manifest), "--out", str(plan)]) == 0

    base_args = [
        "run",
        "--plan",
        str(plan),
        "--backend",
        "cuda",
        "--memory-mode",
        "resident",
        "--until-stage",
        "integration",
        "--local-normalization",
        "off",
        "--integration-rejection",
        "none",
        "--integration-weighting",
        "none",
        "--resident-registration",
        "off",
        "--flat-floor",
        "0.05",
        "--resident-master-cache-policy",
        "run",
    ]

    assert main([*base_args, "--out", str(run_a)]) == 0
    assert main([*base_args, "--out", str(run_b)]) == 0

    first_artifact = read_json(run_a / "resident_artifacts.json")["artifacts"][0]
    second_artifact = read_json(run_b / "resident_artifacts.json")["artifacts"][0]
    first_cache = read_json(run_a / "resident_master_cache.json")
    second_cache = read_json(run_b / "resident_master_cache.json")

    assert first_artifact["resident_io_pipeline"]["master_cache_dir"] is None
    assert first_artifact["resident_io_pipeline"]["master_cache_scope"] == "run"
    assert first_artifact["resident_io_pipeline"]["master_cache_policy_requested"] == "run"
    assert first_artifact["resident_io_pipeline"]["master_cache_policy_effective"] == "run"
    assert first_cache["policy"] == {
        "requested": "run",
        "effective": "run",
        "source": "policy_run",
        "dir": None,
    }
    assert first_cache["summary"]["cache_scope_counts"] == {"run": first_cache["summary"]["cache_miss_count"]}
    assert second_cache["summary"]["cache_hit_count"] == 0
    assert second_cache["summary"]["cache_miss_count"] == first_cache["summary"]["cache_miss_count"]
    assert second_artifact["resident_io_pipeline"]["master_cache_dir"] is None


def test_resident_frame_exclusion_matches_id_name_or_stem():
    frame = {
        "id": "F000196",
        "path": r"C:\data\LIGHT_H_0136.fits",
    }

    assert _matches_any_token(frame, {"F000196"})
    assert _matches_any_token(frame, {"LIGHT_H_0136.fits"})
    assert _matches_any_token(frame, {"LIGHT_H_0136"})
    assert not _matches_any_token(frame, {"LIGHT_H_0137"})
