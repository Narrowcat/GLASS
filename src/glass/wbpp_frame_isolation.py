"""Explicit per-frame scientific failures; never a generic exception filter.

The calibration boundary retains its complete input census and calibrated
artifacts. Only a typed, source-bound measurement failure can exclude a row.
"""
from __future__ import annotations

from copy import deepcopy


MEASUREMENT_STAGES = frozenset({"ic_measurement", "ss_measurement", "integration_measurement"})
EXCLUSION_FIELDS = frozenset({"source_id", "stage", "code", "exception_type", "message"})


def attach_runtime_shutdown_error(primary, shutdown_error, stage):
    """Retain structured system failures even when a scientific error is primary."""
    record = dict(code="runtime_shutdown_failed", stage=stage,
                  exception_type=type(shutdown_error).__name__, message=str(shutdown_error))
    if getattr(shutdown_error, "code", None) is not None:
        record["cause_code"] = str(shutdown_error.code)
    chain, seen, cursor = [], {id(shutdown_error)}, shutdown_error
    for _ in range(8):
        cursor = cursor.__cause__ or (cursor.__context__ if not cursor.__suppress_context__ else None)
        if cursor is None or id(cursor) in seen:
            break
        seen.add(id(cursor))
        cause = dict(exception_type=type(cursor).__name__, message=str(cursor))
        for name in ("errno", "winerror"):
            value = getattr(cursor, name, None)
            if isinstance(value, int):
                cause[name] = value
        chain.append(cause)
    if chain:
        record["cause_chain"] = chain
    nested = getattr(shutdown_error, "runtime_shutdown_error", None)
    if nested is not None:
        record["nested_shutdown_error"] = deepcopy(nested)
    existing = getattr(primary, "runtime_shutdown_error", None)
    if existing is None:
        primary.runtime_shutdown_error = record
    else:
        existing.setdefault("additional_errors", []).append(record)
    return record


def measurement_exclusion(source_id, error, stage):
    from glass.engine.wbpp_measurement_gpu import MeasurementError
    if not isinstance(error, MeasurementError):
        raise TypeError("Only explicit MeasurementError may exclude a measured frame")
    if getattr(error, "runtime_shutdown_error", None) is not None:
        # A scientific primary with a failed resource teardown is a system
        # failure. Preserve both records for the worker's terminal job document.
        raise error
    row = dict(source_id=source_id, stage=stage, code="measurement_failed",
               exception_type="MeasurementError", message=str(error))
    validate_measurement_exclusion(row, source_id=source_id)
    return row


def validate_measurement_exclusion(row, *, source_id=None, stage=None):
    if (not isinstance(row, dict) or set(row) != EXCLUSION_FIELDS
            or not isinstance(row["source_id"], str) or not row["source_id"]
            or row["stage"] not in MEASUREMENT_STAGES
            or row["code"] != "measurement_failed"
            or row["exception_type"] != "MeasurementError"
            or not isinstance(row["message"], str) or not row["message"]):
        raise ValueError("Malformed source-bound measurement exclusion")
    if source_id is not None and row["source_id"] != source_id:
        raise ValueError("Measurement exclusion source identity mismatch")
    if stage is not None and row["stage"] != stage:
        raise ValueError("Measurement exclusion stage mismatch")
    return row


def calibration_census(source_ids, exclusions):
    ids = list(source_ids)
    if any(not isinstance(sid, str) or not sid for sid in ids) or len(set(ids)) != len(ids):
        raise ValueError("Calibration census requires unique ordered source IDs")
    by_id = {}
    for row in exclusions:
        validate_measurement_exclusion(row, stage="ic_measurement")
        sid = row["source_id"]
        if sid not in ids or sid in by_id:
            raise ValueError("Calibration exclusion is duplicate or outside input census")
        by_id[sid] = deepcopy(row)
    excluded = [sid for sid in ids if sid in by_id]
    usable = [sid for sid in ids if sid not in by_id]
    return dict(frame_isolation_schema_version=1, input_source_ids=ids,
                usable_source_ids=usable, excluded_source_ids=excluded,
                frame_exclusions=[by_id[sid] for sid in excluded],
                counts=dict(inputs=len(ids), usable=len(usable), excluded=len(excluded)))


def validate_calibration_census(document):
    rows = document["frames"]
    ids = [row["source_id"] for row in rows]
    if "frame_isolation_schema_version" not in document:
        if any("exclusion" in row for row in rows) or document.get("frame_exclusions"):
            raise ValueError("Exclusions require the versioned full calibration census")
        return calibration_census(ids, [])
    if type(document["frame_isolation_schema_version"]) is not int or document["frame_isolation_schema_version"] != 1:
        raise ValueError("Unsupported frame isolation schema")
    census = calibration_census(ids, document.get("frame_exclusions", []))
    for key, value in census.items():
        if document.get(key) != value:
            raise ValueError("Calibration census mismatch: " + key)
    by_id = {row["source_id"]: row for row in census["frame_exclusions"]}
    for row in rows:
        exclusion = by_id.get(row["source_id"])
        if row.get("exclusion") != exclusion:
            raise ValueError("Calibration row exclusion differs from full census")
        if exclusion is not None and row.get("ic") is not None:
            raise ValueError("Excluded IC measurement cannot publish successful IC metadata")
    return census


def partition_integration_measurements(source_ids, models, measure):
    """Keep aligned successful inputs; scientific failures retain source identity.

    `measure` must apply the caller's requested weight/metric unchanged. Resource,
    CUDA, configuration and unknown exceptions deliberately escape this loop.
    """
    from glass.engine.wbpp_measurement_gpu import MeasurementError
    accepted, kept_models, exclusions = [], [], []
    for sid, model in zip(source_ids, models, strict=True):
        try:
            measure(sid, model)
        except MeasurementError as error:
            exclusions.append(measurement_exclusion(sid, error, "integration_measurement"))
            error.__traceback__ = error.__context__ = error.__cause__ = None
            continue
        accepted.append(sid)
        kept_models.append(model)
    return accepted, kept_models, exclusions
