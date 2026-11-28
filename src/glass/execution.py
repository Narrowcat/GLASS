"""Observed processing semantics, separate from a planner's requested defaults.

No image processing, CUDA initialization, or inference from a successful final
image. Missing evidence remains missing. Suitable for old run directories too.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def execution_manifest(run_dir: str | Path) -> dict[str, Any]:
    run = Path(run_dir).resolve()
    sources: dict[str, Any] = {}
    missing: list[str] = []

    def read(name: str, *, required: bool = True) -> dict:
        path = run / f"{name}.json"
        if not path.is_file():
            if required:
                missing.append(name)
            return {}
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(value, dict):
            raise ValueError(f"{path} must contain a JSON object")
        sources[name] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
        return value

    plan = read("processing_plan")
    state = read("run_state")
    calibration = read("calibration_artifacts")
    resident = read("resident_artifacts", required=False)
    registration = read("registration_results")
    normalization = read("local_norm_results")
    integration = read("integration_results")
    timing = read("run_timing")
    warp = read("warp_results", required=False)
    quality = read("frame_quality", required=False)
    frames = {f["id"]: f for f in plan.get("frames", [])}
    masters = []
    # Resident builder stats are authoritative. Older surface summaries claimed
    # per-flat normalization even when the builder performed post-stack scaling.
    for output in resident.get("artifacts", []):
        for key, stats in output.get("master_stats", {}).get("sets", {}).items():
            for kind in ("bias", "dark", "flat", "flat_bias"):
                ids = stats.get(f"{kind}_frame_ids", [])
                count = stats.get(f"{kind}_count", len(ids) if kind == "flat_bias" else None)
                if not ids and not count:
                    continue
                masters.append({
                    "kind": kind, "set": key, "source_ids": ids,
                    "source_paths": [frames[i]["path"] for i in ids if i in frames],
                    "source_count": count,
                    "rejection": stats.get("master_rejection_applied"),
                    "normalization": stats.get("flat_normalization") if kind == "flat" else None,
                    "evidence": "resident_artifacts.master_stats.sets",
                })
    if not resident:
        for key, item in calibration.get("masters", {}).items():
            masters.append({
                "kind": item.get("type"), "set": key,
                "source_ids": item.get("source_frame_ids", []),
                "source_count": item.get("source_frame_count"),
                "rejection": item.get("master_rejection"),
                "normalization": {k: item.get(k) for k in (
                    "normalization_stage", "normalization_method", "normalization_scalar"
                )} if item.get("type") == "flat" else None,
                "evidence": "calibration_artifacts.masters",
            })
    elif not masters:
        missing.append("resident_artifacts.master_stats.sets")
    policy = resident.get("policy", calibration.get("policy", {}))
    ref_ids = registration.get("reference_frame_ids") or [registration.get("reference_frame_id")]
    ln_groups = [{k: group.get(k) for k in (
        "filter", "enabled", "mode", "tile_size", "reference_frame_id", "reference_index"
    )} for group in normalization.get("groups", [])]
    effective = {
        "calibration": policy,
        "masters": masters,
        "quality": {k: quality.get(k) for k in (
            "metric_source", "frame_count", "measured_frame_count", "catalog_backend",
            "sample_stride", "sample_side", "reference_selection"
        )},
        "registration": {
            "transform_model": registration.get("transform_model"),
            "reference_ids": ref_ids,
            "reference_paths": [frames[i]["path"] for i in ref_ids if i in frames],
            "warp_interpolation": (
                timing.get("resident_warp_interpolation") if resident
                else warp.get("interpolation")
            ),
        },
        "local_normalization": {
            "enabled": normalization.get("enabled"), "mode": normalization.get("mode"),
            "groups": ln_groups,
        },
        "integration": {k: integration.get(k) for k in (
            "combine", "weighting", "rejection", "low_sigma", "high_sigma",
            "rejection_min_samples", "rejection_max_fraction", "rejection_semantics"
        )},
    }
    effective["integration"]["outputs"] = [{k: row.get(k) for k in (
        "filter", "backend", "integration_rejection", "resident_local_normalization"
    )} for row in integration.get("outputs", [])]
    drift = []

    def compare(field: str, requested: Any, observed: Any) -> None:
        if requested is not None and observed is not None and requested != observed:
            drift.append({"field": field, "planned": requested, "executed": observed})

    compare("local_normalization.enabled", plan.get("local_normalization_policy", {}).get("enabled"),
            normalization.get("enabled"))
    compare("registration.transform_model", plan.get("registration_policy", {}).get("transform_model"),
            registration.get("transform_model"))
    for key in ("rejection", "weighting", "rejection_max_fraction"):
        compare(f"integration.{key}", plan.get("integration_policy", {}).get(key), integration.get(key))
    for key, value in plan.get("calibration_plan", {}).get("calibration_policy", {}).items():
        compare(f"calibration.{key}", value, policy.get(key))
    used = {i for m in masters for i in m["source_ids"]}
    unattributed = [{"id": i, "path": f["path"], "type": f["frame_type"]}
              for i, f in frames.items()
              if f["frame_type"] in {"bias", "dark", "flat"} and i not in used]
    identity_complete = bool(masters) and all(
        m["source_count"] == len(m["source_ids"]) == len(set(m["source_ids"]))
        and all(i in frames and frames[i]["frame_type"] == (
            "bias" if m["kind"] == "flat_bias" else m["kind"]
        ) for i in m["source_ids"]) for m in masters
    )
    return {
        "schema_version": 1, "artifact_type": "effective_execution_manifest",
        "run_dir": str(run), "sources": sources, "missing_evidence": missing,
        "completed_stages": state.get("completed_stages", []),
        "effective": effective, "plan_execution_differences": drift,
        "calibration_input_accounting": {
            "source_identity_complete": identity_complete,
            "unused_scanned_frames": unattributed if identity_complete else None,
            "not_proven_used_frames": unattributed,
            "note": "Incomplete source identities cannot establish non-use. Unused is not automatic rejection.",
        },
        "wbpp_equivalence": "not_certified",
        "note": "A completed stage or internal CPU/CUDA parity is not WBPP algorithm equivalence.",
    }
