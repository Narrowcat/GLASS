"""Evidence-based step mapping from exported WBPP process logs to GLASS runs.

The parser treats JavaScript exports as data; it never evaluates code. Parameter
declarations are configuration evidence, not proof that a process completed.
Numerical equivalence is deliberately never inferred from matching labels.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from glass.execution import execution_manifest

_PREFIX = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]\s?(.*)$")
_NEW = re.compile(r"^var (\w+) = new (\w+);$")
_ASSIGN = re.compile(r"^(\w+)\.(\w+) = (.*);$")
_TABLE = re.compile(r"^(\w+)\.(\w+) = \[\s*(?://.*)?$")


def _literal(value: str) -> Any:
    try:
        return json.loads(value)
    except ValueError:
        # Symbolic process enumeration, retained verbatim without evaluating it.
        if re.fullmatch(r"[A-Za-z_]\w*(?:\.\w+)+", value):
            return value
        raise ValueError(f"Unsupported process literal: {value[:100]}") from None


def parse_wbpp_log(path: str | Path) -> dict:
    path = Path(path).resolve()
    raw = path.read_bytes()
    records: list[dict] = []
    current: dict | None = None
    table: str | None = None
    issues = []
    versions = {}
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        match = _PREFIX.match(line)
        stamp, text = match.groups() if match else (None, line)
        if "PixInsight Core " in text:
            versions["pixinsight"] = text.split("PixInsight Core ", 1)[1]
        if "Weighted Batch Preprocessing " in text:
            versions["wbpp"] = text.split("Weighted Batch Preprocessing ", 1)[1]
        new = _NEW.fullmatch(text.strip())
        if new:
            current = {"process": new[2], "variable": new[1], "line": number,
                       "timestamp": stamp, "parameters": {}, "tables": {},
                       "parameter_lines": {}, "source": str(path)}
            records.append(current)
            table = None
            continue
        if current is None:
            continue
        if table:
            if text.strip() == "];":
                table = None
            else:
                # The export appends row comments after a JSON-compatible array.
                row = re.match(r"^\s*(\[.*\])\s*,?\s*(?://.*)?$", text)
                if row:
                    try:
                        current["tables"][table].append(json.loads(row[1]))
                    except ValueError:
                        issues.append({"line": number, "reason": "unparsed_table_row"})
                elif text.strip():
                    issues.append({"line": number, "reason": "unparsed_table_content"})
            continue
        start_table = _TABLE.fullmatch(text.strip())
        if start_table and start_table[1] == current["variable"]:
            table = start_table[2]
            current["tables"][table] = []
            current["parameter_lines"][table] = number
            continue
        assign = _ASSIGN.fullmatch(text.strip())
        if assign and assign[1] == current["variable"]:
            try:
                current["parameters"][assign[2]] = _literal(assign[3])
                current["parameter_lines"][assign[2]] = number
            except ValueError as error:
                issues.append({"line": number, "reason": str(error)})
    if table:
        issues.append({"reason": "unterminated_table", "table": table})
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
            "versions": versions, "processes": records, "parse_issues": issues}


def _stage(record: dict) -> str:
    p = record["parameters"]
    process = record["process"]
    if process == "ImageIntegration":
        if p.get("imageType") in (1, 2, 3):
            return {1: "master_bias", 2: "master_dark", 3: "master_flat"}[p["imageType"]]
        if p.get("normalization") == "ImageIntegration.AdditiveWithScaling" and any(
            "ln_reference_frame_data" in str(row) for row in record["tables"].get("images", [])
        ):
            return "ln_reference_integration"
        return "light_integration"
    if process == "ImageCalibration":
        if p.get("masterFlatEnabled") is True:
            return "light_calibration"
        if "/Flat_" in p.get("outputDirectory", ""):
            return "flat_calibration"
    if process == "LocalNormalization":
        return "ln_reference_normalization" if p.get("referenceRejection") else "local_normalization"
    if process == "StarAlignment":
        return "registration"
    return f"unmapped:{process}"


def audit_wbpp_run(run_dir: str | Path, logs: list[str | Path]) -> dict:
    if not logs:
        raise ValueError("At least one WBPP log is required")
    execution = execution_manifest(run_dir)
    parsed = [parse_wbpp_log(path) for path in logs]
    selected: dict[str, dict] = {}
    history = []
    scope_issues = []
    for document in parsed:
        stage_counts: Counter = Counter()
        for record in document["processes"]:
            stage = _stage(record)
            stage_counts[stage] += 1
            record["stage"] = stage
            history.append(record)
            selected[stage] = record  # Caller supplies chronological lineage.
        if any(count > 1 for count in stage_counts.values()):
            scope_issues.append({"source": document["path"],
                                 "reason": "Multiple same-stage groups need explicit group mapping"})
        if document["parse_issues"]:
            scope_issues.append({"source": document["path"], "reason": "Incomplete parameter parsing"})
    observed = execution["effective"]
    rows = []

    def add(step: str, reference: str, glass: Any, fields: list[str], finding: str,
            *, status: str = "different", acceptance: str = "Compare stage outputs on fixed inputs"):
        record = selected.get(reference)
        rows.append({
            "step": step, "reference_stage": reference,
            "status": status if record else "missing_reference_evidence",
            "wbpp": ({k: record["parameters"].get(k) for k in fields} if record else None),
            "glass": glass, "finding": finding, "acceptance": acceptance,
            "evidence": ({"path": record["source"], "line": record["line"],
                          "parameter_lines": {k: record["parameter_lines"].get(k) for k in fields}}
                         if record else None),
            "numerical_parity": "not_tested", "matched": False,
        })

    inputs = []
    for kind in ("bias", "dark", "flat"):
        ref = selected.get(f"master_{kind}", {})
        ref_paths = [row[1] for row in ref.get("tables", {}).get("images", []) if row[0]]
        candidates = [m for m in observed["masters"] if m["kind"] == kind]
        # Flat reference inputs have already been calibrated; do not equate their
        # basenames with raw inputs or claim identity from equal counts alone.
        inputs.append({"kind": kind, "wbpp_count": len(ref_paths),
                       "wbpp_input_paths": ref_paths, "glass_master_sets": candidates,
                       "counts_equal": bool(candidates) and all(
                           m["source_count"] == len(ref_paths) for m in candidates),
                       "identity_status": "requires_lineage_verification"})
    add("calibration_input_selection", "master_bias", inputs, [],
        "Match actual source identities, not the number of files scanned.",
        status=("counts_aligned_identity_unverified" if all(i["counts_equal"] for i in inputs)
                else "different"),
        acceptance="Identical bias/dark/flat source sets and grouping rules")
    policy = observed["calibration"]
    for kind in ("bias", "dark"):
        add(f"master_{kind}", f"master_{kind}", {k: policy.get(k) for k in (
            "master_rejection", "master_rejection_low_sigma", "master_rejection_high_sigma",
            "master_rejection_iterations", "master_rejection_max_fraction",
        )}, ["combination", "normalization", "rejection", "sigmaLow", "sigmaHigh",
             "winsorizationCutoff"],
            "Shared rejection names do not establish the same estimator, iterations or thresholds.",
            acceptance="Same source frames, rejection mask, master values and physical intensity units")
    flat = [m for m in observed["masters"] if m["kind"] == "flat"]
    add("flat_calibration_order", "flat_calibration", flat,
        ["masterBiasEnabled", "masterDarkEnabled", "outputPedestalMode"],
        "Compare bias subtraction and normalization before stacking versus after stacking.",
        acceptance="Compare every calibrated flat before stacking; varying illumination fixture")
    add("flat_integration", "master_flat", flat,
        ["normalization", "rejectionNormalization", "rejection", "esdOutliersFraction", "esdAlpha"],
        "GLASS master rejection and post-stack median normalization do not reproduce this recipe.",
        acceptance="Compare normalized flat frames, rejection decisions and final flat gain field")
    add("light_calibration", "light_calibration", policy,
        ["masterBiasEnabled", "masterDarkEnabled", "calibrateDark", "optimizeDarks",
         "flatScaleClippingFactor", "pedestalMode"],
        "Check dark scaling, flat scale estimation/clipping, range and pedestal conventions.",
        status="unverified",
        acceptance="Actual intermediate light arrays in fixed units, before any fitted scale/offset")
    add("hot_cold_pixel_correction", "light_calibration", {
        "enabled": policy.get("cosmetic_correction_enabled")},
        ["cosmeticCorrectionHigh", "cosmeticCorrectionLow", "cosmeticHighSigma", "cosmeticKernelRadius"],
        "Integrated ImageCalibration cosmetic correction must be accounted for separately.",
        acceptance="Same corrected pixel mask and replacement values on injected hot/cold pixels")
    add("output_pedestal", "light_calibration", {"literal": policy.get("pedestal")},
        ["outputPedestalMode", "outputPedestal", "autoPedestalLimit"],
        "A constant zero offset is not an automatic per-frame pedestal.",
        acceptance="Per-frame pedestal values, negative-tail clipping and metadata consumption")
    add("quality_measurements", "light_calibration", observed["quality"],
        ["evaluateNoise", "evaluateSignal", "noiseEvaluationAlgorithm", "psfType"],
        "Raw subsampled reference scouting differs from measuring every calibrated light.",
        acceptance="Same measurement inputs; per-frame noise, PSF signal, SNR and weight tables")
    registration = observed["registration"]
    add("registration_reference", "registration", registration.get("reference_paths"),
        ["referenceImage"], "Use identical reference identity and coordinate system.",
        acceptance="Exact same reference frame; no final-image alignment to hide differences")
    add("star_matching_and_transform", "registration", registration,
        ["useTriangles", "polygonSides", "descriptorsPerStar", "rigidTransformations",
         "distortionCorrection", "ransacTolerance", "ransacMaxIterations"],
        "Triangle similarity fitting is not the configured StarAlignment matching pipeline.",
        acceptance="Centroids, correspondences, transform matrices, inliers and failed-frame IDs")
    add("resampling", "registration", registration.get("warp_interpolation"),
        ["pixelInterpolation", "clampingThreshold", "generateDrizzleData"],
        "Resolve Auto interpolation per frame and compare clamping and invalid-border behavior.",
        acceptance="Same matrix; impulse, bright-star ringing and edge-coverage tests")
    ln = observed["local_normalization"]
    for step, ref in (("ln_reference_pre_normalization", "ln_reference_normalization"),
                      ("ln_reference_combination", "ln_reference_integration")):
        add(step, ref, ln, ["referencePathOrViewId", "referenceRejection", "normalization",
                            "rejectionNormalization", "rejection", "weightMode"],
            "A single registration reference skips the reference pre-LN and composite integration.",
            acceptance="Same selected top frames, pre-LN models and composite reference image")
    add("local_normalization_model", "local_normalization", ln,
        ["scale", "scaleEvaluationMethod", "backgroundSamplingDelta", "rejection",
         "psfMinSNR", "psfMaxStars", "localScaleCorrections"],
        "Grid mean/std affine matching is not PSF-signal/background-model normalization.",
        acceptance="Scale/background fields, masks, continuity, diffuse flux and star photometry")
    integration = observed["integration"]
    add("integration_weights", "light_integration", integration.get("weighting"),
        ["weightMode", "weightScale", "minWeight"], "Uniform weights differ from PSF signal weights.",
        acceptance="Compare every accepted weight before clipping or normalization")
    add("rejection_normalization", "light_integration", ln,
        ["rejectionNormalization"],
        "One in-place normalization does not prove independent rejection/output normalization semantics.",
        acceptance="Compare values entering rejection separately from values used for output combination")
    add("pixel_rejection", "light_integration", integration,
        ["rejection", "esdOutliersFraction", "esdAlpha", "esdLowRelaxation", "sigmaLow", "sigmaHigh"],
        "Winsorized sigma and its rejection fraction cap differ from generalized ESD.",
        acceptance="Exact per-pixel rejection decisions on gradients, noise and satellite trails")
    add("output_normalization_and_pedestal", "light_integration", ln,
        ["normalization", "subtractPedestals"],
        "WBPP LN is computed with pedestal present; downstream removal must follow the same semantics.",
        acceptance="Per-frame normalized output values, preserving the verified pedestal convention")
    add("range_rejection_and_combination", "light_integration", integration.get("combine"),
        ["combination", "rangeClipLow", "rangeLow", "rangeClipHigh", "truncateOnOutOfRange"],
        "A shared mean combination is insufficient when sample masks and zero/negative handling differ.",
        acceptance="Identical contributing pixel set, weighted sum, denominator and output range")
    add("output_diagnostics", "light_integration", {"source": "GLASS integration/DQ artifacts"},
        ["generateRejectionMaps", "evaluateSNR", "generate64BitResult"],
        "Compare rejection/coverage/noise maps and metadata, not only a fitted final-image correlation.",
        status="unverified", acceptance="Intermediate and final diagnostic closure on the same geometry")
    unresolved = [r["step"] for r in rows if not r["matched"]]
    return {
        "schema_version": 1, "artifact_type": "wbpp_step_audit", "passed": False,
        "status": "different_or_unverified", "wbpp_equivalence": "not_certified",
        "scope": "One mono group per log stage; standard calibration/StarAlignment/LN/ImageIntegration",
        "scope_issues": scope_issues,
        "reference_selection": "Last declaration per mapped stage in caller-supplied chronological logs",
        "lineage_warning": "Multiple logs may mix cached/failed attempts; declarations do not prove execution.",
        "reference_logs": parsed, "reference_process_count": len(history),
        "effective_execution": execution, "steps": rows,
        "unresolved_steps": unresolved, "counts": dict(Counter(r["status"] for r in rows)),
        "optional_branches": {name: "not_certified_by_this_audit" for name in (
            "CFA/debayer", "RGB", "flat_dark", "overscan", "custom_keywords", "comet_alignment",
            "distortion_correction", "FastIntegration", "DrizzleIntegration", "astrometry", "autocrop",
        )},
        "comparison_rule": "Timing comparison is gated on input, step, algorithm, parameter and numerical parity.",
    }
