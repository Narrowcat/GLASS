"""Versioned, process-isolated local API for external automation.

Importing this module does not initialize CUDA or import the scientific engine.
All processing occurs in a child process using this Python installation.
"""

from __future__ import annotations

from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping
import uuid

API_VERSION = "1"
PROFILE = "mono-fits-v1"
JOB_FILE = "job.json"


class GlassAPIError(ValueError):
    """A request/status error before processing starts, with a stable code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class _JobCancelled(Exception):
    """Internal cooperative cancellation across an owned worker's processing stages."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _version() -> str:
    try:
        return version("glass-stack")
    except PackageNotFoundError:
        return "source"


def _windows_file_busy(error: OSError) -> bool:
    # CRT-backed open/read can retain errno=EACCES but omit winerror, unlike
    # MoveFileEx-backed os.replace. Both forms need the same bounded retry.
    return (getattr(error, "winerror", None) in (5, 32, 33)
            or os.name == "nt" and isinstance(error, PermissionError) and error.errno == 13)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text_chunks(path, (json.dumps(value, indent=2, allow_nan=False), "\n"))


def _atomic_text_chunks(path: Path, chunks) -> None:
    """Atomically publish already encoded text, with the JSON writer's retries.

    Callers generating chunks are responsible for their content. If generation,
    writing or replacement fails, the previous complete document stays visible.
    """
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.writelines(chunks)
        # Windows readers and file scanners can briefly deny replacement even
        # when this directory is writable. Keep the old complete JSON visible
        # while retrying the same complete temporary file; persistent errors
        # still propagate instead of silently losing a progress update.
        for attempt in range(21):
            try:
                os.replace(temporary, path)
                break
            except OSError as error:
                if not _windows_file_busy(error) or attempt == 20:
                    raise
                time.sleep(min(0.01 * 2**attempt, 0.1))
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> Any:
    for attempt in range(21):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except OSError as error:
            if not _windows_file_busy(error) or attempt == 20:
                raise
            time.sleep(min(0.01 * 2**attempt, 0.1))


def _child_environment() -> dict[str, str]:
    env = os.environ.copy()
    # Experimental GLASS environment overrides must not silently change profile v1.
    for name in list(env):
        if name.startswith("GLASS_"):
            del env[name]
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    # Disposable workers must load the same package as their caller. A local
    # checkout/snapshot can coexist with an editable installed package; bare
    # `python -m` otherwise silently resolves the latter in a fresh process.
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    return env


def _process_options() -> dict[str, Any]:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def request_schema() -> dict[str, Any]:
    """Return the JSON Schema for the intentionally bounded v1 request."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "GLASS local job request v1",
        "type": "object",
        "additionalProperties": False,
        "required": ["api_version", "input_root", "output_dir"],
        "properties": {
            "api_version": {"const": API_VERSION},
            "input_root": {"type": "string", "minLength": 1},
            "output_dir": {"type": "string", "minLength": 1},
            "backend": {"enum": ["cuda", "cpu"], "default": "cuda"},
            "wbpp_parameters": {"type": "object", "description": (
                "WBPP 3.1.2 native names; unsupported GLASS semantics are rejected."
            )},
            "options": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "local_normalization": {"type": "boolean", "default": True},
                    "grouping_profile": {"enum": ["mono-fits-v1", "wbpp-3.1.2"], "default": "mono-fits-v1"},
                    "rejection": {
                        "enum": ["winsorized_sigma", "sigma_clip", "none"],
                        "default": "winsorized_sigma",
                    },
                    "tile_size": {"type": "integer", "minimum": 16, "maximum": 4096},
                    "vram_budget_gb": {"type": "number", "exclusiveMinimum": 0},
                    "ram_budget_gb": {"type": "number", "exclusiveMinimum": 0},
                    "timeout_seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": 604800},
                },
            },
        },
    }


def result_schema() -> dict[str, Any]:
    """Return the common job/error envelope schema (v1 permits additive fields)."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "GLASS local job result v1",
        "type": "object",
        "required": ["api_version", "status"],
        "properties": {
            "api_version": {"const": API_VERSION},
            "status": {"enum": ["running", "succeeded", "failed", "timed_out", "cancelled", "rejected"]},
            "job_id": {"type": "string"},
            "output_dir": {"type": "string"},
            "log_path": {"type": "string"},
            "elapsed_seconds": {"type": "number", "minimum": 0},
            "progress_schema_version": {"type": "integer", "enum": [2],
                "description": "Independent v2 events store full detail in explicit sidecar references."},
            "stage_event_counts": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}},
            "stages": {"type": "array", "items": {"type": "object", "properties": {
                "event_id": {"type": "integer", "minimum": 1},
                "stage": {"type": "string"}, "status": {"type": "string"}, "time": {"type": "string"},
                "detail": {"description": "Legacy inline detail; new independent jobs use detail_path."},
                "detail_path": {"type": "string", "description": "JSON sidecar path relative to output_dir."},
                "detail_bytes": {"type": "integer", "minimum": 0},
                "detail_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "error": {"type": "object", "description": "Bounded error summary; full detail remains in its sidecar."},
            }}},
            "error": {"type": ["object", "null"], "properties": {
                "code": {"type": "string"}, "message": {"type": "string"},
            }},
            "result": {"type": ["object", "null"], "properties": {
                "outputs": {"oneOf": [
                    {"type": "array", "items": {"type": "object", "required": ["files", "actual_backend"]}},
                    {"type": "object",
                     "description": "Independent workflow product paths; disabled stages do not fabricate products.",
                     "properties": {name: {"type": "string", "minLength": 1} for name in (
                         "pixels", "coverage", "rejection_low", "rejection_high")},
                     "additionalProperties": {"type": "string", "minLength": 1}},
                ]},
                "checks": {"type": "object"}, "warnings": {"type": "array"},
                "wbpp_equivalence": {"const": "not_certified"},
            }},
        },
    }


def validate_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Validate without writing; paths are resolved relative to the caller cwd."""
    if not isinstance(request, Mapping):
        raise GlassAPIError("invalid_request", "Request must be a JSON object.")
    schema = request_schema()
    if any(not isinstance(key, str) for key in request):
        raise GlassAPIError("invalid_request", "Request field names must be strings.")
    unknown = set(request) - schema["properties"].keys()
    if unknown:
        raise GlassAPIError("invalid_request", f"Unknown request fields: {sorted(unknown)}")
    if request.get("api_version") != API_VERSION:
        raise GlassAPIError("unsupported_api_version", 'api_version must be "1".')
    paths: dict[str, Path] = {}
    for key in ("input_root", "output_dir"):
        value = request.get(key)
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise GlassAPIError("invalid_request", f"{key} must be a nonempty path string.")
        paths[key] = Path(value).expanduser().resolve()
    source, target = paths["input_root"], paths["output_dir"]
    if not source.is_dir():
        raise GlassAPIError("input_not_found", f"Input directory does not exist: {source}")
    if source.is_relative_to(target) or target.is_relative_to(source):
        raise GlassAPIError("overlapping_paths", "Input and output directories must be disjoint.")
    if target.exists():
        raise GlassAPIError("output_exists", f"Use a new output directory: {target}")
    backend = request.get("backend", "cuda")
    if backend not in ("cuda", "cpu"):
        raise GlassAPIError("invalid_request", "backend must be cuda or cpu; no implicit fallback.")
    options = request.get("options", {})
    if not isinstance(options, dict):
        raise GlassAPIError("invalid_request", "options must be a JSON object.")
    allowed = schema["properties"]["options"]["properties"]
    if set(options) - allowed.keys():
        raise GlassAPIError("invalid_request", "Unknown processing option.")
    for key, value in options.items():
        if key == "local_normalization":
            valid = type(value) is bool
        elif key == "rejection":
            valid = value in ("winsorized_sigma", "sigma_clip", "none")
        elif key == "grouping_profile":
            valid = value in ("mono-fits-v1", "wbpp-3.1.2")
        elif key == "tile_size":
            valid = type(value) is int and 16 <= value <= 4096
        else:
            maximum = 604800 if key == "timeout_seconds" else sys.float_info.max
            valid = type(value) in (int, float) and 0 < value <= maximum
        if not valid:
            raise GlassAPIError("invalid_request", f"Invalid value for options.{key}.")
    if backend == "cpu" and "vram_budget_gb" in options:
        raise GlassAPIError("invalid_request", "vram_budget_gb requires backend cuda.")
    from glass.wbpp_parameters import WBPPParameterError, glass_option_overrides
    native_parameters = request.get("wbpp_parameters", {})
    try:
        overrides = glass_option_overrides(
            native_parameters, grouping_profile=options.get("grouping_profile", "mono-fits-v1"),
        )
    except WBPPParameterError as error:
        raise GlassAPIError(error.code, str(error)) from error
    for key, value in overrides.items():
        if key in options and options[key] != value:
            raise GlassAPIError("conflicting_parameters", f"WBPP and GLASS options conflict: {key}")
    return {
        "api_version": API_VERSION,
        "input_root": str(source),
        "output_dir": str(target),
        "backend": backend,
        "wbpp_parameters": dict(native_parameters),
        "options": {
            "local_normalization": True,
            "rejection": "winsorized_sigma",
            "tile_size": 512,
            "grouping_profile": "mono-fits-v1",
            **options,
            **{key: value for key, value in overrides.items() if key in allowed},
        },
    }


def capabilities(*, timeout_seconds: float = 30) -> dict[str, Any]:
    """Probe native capability in a disposable child, without initializing caller CUDA."""
    if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 604800:
        raise GlassAPIError("invalid_request", "timeout_seconds must be finite and in (0,604800].")
    with tempfile.TemporaryDirectory(prefix="glass-capabilities-") as directory:
        report = Path(directory) / "doctor.json"
        try:
            process = subprocess.run(
                [sys.executable, "-m", "glass.cli", "doctor", "--allow-cpu-only", "--json", str(report)],
                capture_output=True, timeout=timeout_seconds, env=_child_environment(),
                **_process_options(),
            )
        except subprocess.TimeoutExpired as exc:
            raise GlassAPIError("probe_timeout", "CUDA capability probe timed out.") from exc
        if process.returncode != 0 or not report.is_file():
            raise GlassAPIError("probe_failed", "Capability probe failed; run glass doctor for details.")
        doctor = _read_json(report)
    return {
        "api_version": API_VERSION,
        "package_version": _version(),
        "profile": PROFILE,
        "backends": {"cpu": True, "cuda": doctor["cuda"]["cuda_available"]},
        "cuda": doctor["cuda"],
        "input_scope": "2D monochrome FITS, one light group (2-512 lights), matching calibration frames",
        "wbpp_equivalence": "not_certified",
        "wbpp_parameter_schema": wbpp_parameter_schema(target="glass"),
        "execution": "synchronous child process; poll job.json with inspect_job",
        "request_schema": request_schema(),
        "additional_profiles": {
            "wbpp-3.1.2-independent-cuda-raw-v1": {
                "run_command": "wbpp-independent-run", "schema_command": "wbpp-independent-schema",
                "python_api": "glass.api.run_wbpp_independent_job",
                "requires": ["GLASS WBPP CUDA module", "supported NVIDIA CUDA device"],
                "standalone": True, "experimental": True, "wbpp_equivalence": "not_certified",
            },
            "wbpp-3.1.2-native-assisted-cuda": {
                "run_command": "wbpp-run", "schema_command": "wbpp-run-schema",
                "python_api": "glass.api.run_wbpp_job",
                "requires": ["PixInsight 1.9.5 build 1706 / WBPP 3.1.2", "GLASS WBPP CUDA module"],
                "standalone": False, "wbpp_equivalence": "not_certified",
            },
        },
    }


def wbpp_parameter_schema(*, target: str = "wbpp") -> dict[str, Any]:
    """Shared native names; query target glass for the faithfully supported subset."""
    from glass.wbpp_parameters import parameter_schema
    return parameter_schema(target=target)


def audit_wbpp_steps(run_dir: str | Path, logs: list[str | Path]) -> dict[str, Any]:
    """Compare an existing run with exported WBPP logs without changing either."""
    from glass.wbpp_audit import audit_wbpp_run
    try:
        result = audit_wbpp_run(run_dir, logs)
        json.dumps(result, allow_nan=False)
        return result
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise GlassAPIError("invalid_evidence", f"Cannot audit these artifacts: {error}") from error


def inspect_job(output_dir: str | Path) -> dict[str, Any]:
    """Read atomic status without expanding potentially large event sidecars."""
    root = Path(output_dir).resolve()
    try:
        job = _read_json(root / JOB_FILE)
    except FileNotFoundError as exc:
        raise GlassAPIError("job_not_found", f"No GLASS job at {root}") from exc
    except (ValueError, OSError) as exc:
        raise GlassAPIError("invalid_job", f"Cannot read job at {root}: {exc}") from exc
    if not isinstance(job, dict) or job.get("api_version") != API_VERSION:
        raise GlassAPIError("invalid_job", "Unsupported or malformed job snapshot.")
    if job.get("status") == "running":
        try:
            if job.get("profile") == "wbpp-3.1.2-native-assisted-cuda":
                path = (root / job.get("progress_file", "missing_progress")).resolve()
                if path.is_relative_to(root):
                    state = _read_json(path)
                    job["progress"] = {key: state.get(key) for key in (
                        "phase", "completed_rows", "total_rows", "input_frames",
                        "active_frames", "elapsed_seconds",
                    )}
            elif job.get("profile") in ("wbpp-3.1.2-independent-cuda-raw-v1", "wbpp-3.1.2-independent-batch-v1"):
                from glass.wbpp_independent import _cancel_path
                if job.get("job_id") and _cancel_path(root, job["job_id"]).is_file():
                    job["cancellation_requested"] = True
            else:
                state = _read_json(root / "run" / "run_state.json")
                job["progress"] = {key: state.get(key) for key in ("current_stage", "completed_stages")}
        except (OSError, ValueError, AttributeError, TypeError):
            pass  # Engine progress is not atomic; the job snapshot always is.
    return job


def read_job_event_detail(output_dir: str | Path, event: int | Mapping[str, Any]) -> Any:
    """Explicitly read one full progress detail, including legacy inline events.

    Pass a 1-based event_id or an event object returned by inspect_job. Relative
    sidecar paths must stay inside the job directory. Byte count and hash are
    verified when recorded. Status polling itself never calls this function.
    """
    root = Path(output_dir).resolve()
    if isinstance(event, bool) or not isinstance(event, (int, Mapping)):
        raise GlassAPIError("invalid_event", "event must be a positive event_id or event object")
    if isinstance(event, int):
        if event < 1:
            raise GlassAPIError("invalid_event", "event_id must be positive")
        stages = inspect_job(root).get("stages", [])
        if not isinstance(stages, list):
            raise GlassAPIError("invalid_event", "Job progress history must be an array")
        if event > len(stages):
            raise GlassAPIError("event_not_found", f"No progress event {event}")
        event = stages[event - 1]
    if not isinstance(event, Mapping):
        raise GlassAPIError("invalid_event", "Progress event must be an object")
    if "detail" in event:
        return event["detail"]
    relative = event.get("detail_path")
    if relative is None:
        return None
    if not isinstance(relative, str) or not relative or "\x00" in relative or Path(relative).is_absolute():
        raise GlassAPIError("invalid_event_detail", "detail_path must be relative to the job directory")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise GlassAPIError("invalid_event_detail", "detail_path escapes the job directory")
    try:
        for attempt in range(21):
            try:
                data = path.read_bytes()
                break
            except OSError as error:
                if not _windows_file_busy(error) or attempt == 20:
                    raise
                time.sleep(min(0.01 * 2**attempt, 0.1))
        if "detail_bytes" in event and len(data) != event["detail_bytes"]:
            raise ValueError("event detail byte count differs from the recorded value")
        if "detail_sha256" in event:
            import hashlib
            if hashlib.sha256(data).hexdigest() != event["detail_sha256"]:
                raise ValueError("event detail SHA-256 differs from the recorded value")
        return json.loads(data)
    except (OSError, ValueError) as error:
        raise GlassAPIError("invalid_event_detail", f"Cannot read event detail at {path}: {error}") from error


def _collect_result(root: Path) -> dict[str, Any]:
    run = root / "run"
    backend = _read_json(root / "request.json")["backend"]
    state = _read_json(run / "run_state.json")
    if state.get("failed_stage") or state.get("errors"):
        raise GlassAPIError("pipeline_failed", str(state.get("errors") or state["failed_stage"]))
    if not {"integration", "resident_integration"}.intersection(state.get("completed_stages", [])):
        raise GlassAPIError("incomplete_output", "Engine did not finish integration.")
    integration = _read_json(run / "integration_results.json")
    outputs = integration.get("outputs", [])
    if not outputs:
        raise GlassAPIError("incomplete_output", "Engine produced no integration output.")
    result_outputs = []
    for output in outputs:
        if not str(output.get("backend", "")).startswith(backend):
            raise GlassAPIError("backend_mismatch", "Engine did not use the requested backend.")
        maps = {}
        for key, value in output.items():
            if key.endswith("_path") and value:
                path = Path(value).resolve()
                if not path.is_relative_to(run) or not path.is_file() or path.stat().st_size == 0:
                    raise GlassAPIError("incomplete_output", f"Missing/invalid output: {key}")
                maps[key.removesuffix("_path")] = str(path)
        if not {"master", "weight_map", "coverage_map", "dq_map"}.issubset(maps):
            raise GlassAPIError("incomplete_output", "Required integration maps are absent.")
        result_outputs.append({
            "filter": output.get("filter"), "frame_count": output.get("frame_count"),
            "actual_backend": output.get("backend"), "files": maps,
        })
    checks = {}
    for name in (
        "pipeline_contract", "stack_engine_contract", "resident_result_contract",
        "warp_quality_contract", "local_norm_contract", "resident_mainline_framework",
    ):
        path = run / f"{name}.json"
        if path.exists():
            audit = _read_json(path)
            checks[name] = {"passed": audit.get("passed") is True, "path": str(path)}
            if audit.get("passed") is not True:
                raise GlassAPIError("contract_failed", f"{name} did not pass.")
    if "pipeline_contract" not in checks:
        raise GlassAPIError("contract_failed", "Pipeline contract is missing.")
    if backend == "cuda" and not {
        "stack_engine_contract", "resident_result_contract", "resident_mainline_framework",
    }.issubset(checks):
        raise GlassAPIError("contract_failed", "Required resident CUDA contracts are missing.")
    for name in ("report.html", "run_timing.json", "manifest.json", "processing_plan.json"):
        if not (run / name).is_file():
            raise GlassAPIError("incomplete_output", f"Required artifact missing: {name}")
    manifest = _read_json(run / "manifest.json")
    weights = integration.get("frame_weights", {})
    return {
        "outputs": result_outputs,
        "checks": checks,
        "warnings": state.get("warnings", []),
        "frame_counts": manifest.get("summary", {}).get("frame_type", {}),
        "positive_weight_frames": sum(value > 0 for value in weights.values()) if weights else None,
        "zero_weight_frames": sum(value == 0 for value in weights.values()) if weights else None,
        "report_path": str(run / "report.html"),
        "timing_path": str(run / "run_timing.json"),
        "manifest_path": str(run / "manifest.json"),
        "plan_path": str(run / "processing_plan.json"),
        "execution_manifest_path": (
            str(run / "execution_manifest.json") if (run / "execution_manifest.json").is_file() else None
        ),
        "wbpp_equivalence": "not_certified",
    }


def run_job(request: Mapping[str, Any]) -> dict[str, Any]:
    """Run a new job, returning succeeded/failed/timed_out and structured evidence.

    Invalid requests raise GlassAPIError before any output is created. Processing
    failures return a failed result; they never silently switch CUDA to CPU.
    Use a separate process/thread plus inspect_job() for asynchronous callers.
    """
    normalized = validate_request(request)
    root = Path(normalized["output_dir"])
    try:
        root.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise GlassAPIError("output_exists", f"Another caller claimed {root}") from exc
    _atomic_json(root / "request.json", normalized)
    job: dict[str, Any] = {
        "api_version": API_VERSION, "package_version": _version(), "profile": PROFILE,
        "job_id": str(uuid.uuid4()), "status": "running", "created_at": _now(),
        "output_dir": str(root), "request": normalized,
        "log_path": str(root / "engine.log"), "result": None, "error": None,
        "supervisor_pid": os.getpid(), "engine_pid": None,
    }
    _atomic_json(root / JOB_FILE, job)
    started = time.monotonic()
    process = None
    try:
        with (root / "engine.log").open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "glass._job_worker", str(root / "request.json")],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=_child_environment(), **_process_options(),
            )
            job["engine_pid"] = process.pid
            _atomic_json(root / JOB_FILE, job)
            try:
                exit_code = process.wait(timeout=normalized["options"].get("timeout_seconds"))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                job["status"] = "timed_out"
                job["error"] = {"code": "timeout", "message": "Processing deadline exceeded."}
            else:
                job["engine_exit_code"] = exit_code
                if exit_code:
                    error_path = root / "engine_error.json"
                    error = _read_json(error_path) if error_path.exists() else {
                        "code": "engine_crashed", "message": f"Engine exited with code {exit_code}."
                    }
                    job.update(status="failed", error=error)
                else:
                    job["result"] = _collect_result(root)
                    job["status"] = "succeeded"
    except KeyboardInterrupt:
        job.update(status="cancelled", error={"code": "cancelled", "message": "Caller interrupted."})
        raise
    except Exception as exc:
        job.update(status="failed", error={
            "code": exc.code if isinstance(exc, GlassAPIError) else "execution_error",
            "message": str(exc),
        })
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        job["finished_at"] = _now()
        job["elapsed_seconds"] = time.monotonic() - started
        _atomic_json(root / JOB_FILE, job)
    return job


def run_wbpp_stage(request: Mapping[str, Any]) -> dict[str, Any]:
    """Execute one explicit numerical stage in a disposable CPU/CUDA process."""
    from glass.wbpp_stages import run_stage
    return run_stage(request)


def plan_wbpp_workflow(request: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the audited WBPP stage graph; this function does not execute it."""
    from glass.wbpp_workflow import workflow_from_request
    try:
        return workflow_from_request(request)
    except (TypeError, ValueError, KeyError) as exc:
        raise GlassAPIError(getattr(exc, "code", "invalid_request"), str(exc)) from exc


def run_wbpp_job(request: Mapping[str, Any]) -> dict[str, Any]:
    """Run the explicit PixInsight-native preparation plus GLASS-CUDA profile."""
    from glass.wbpp_hybrid import run_job as run_hybrid_job
    return run_hybrid_job(request)


def wbpp_job_schema() -> dict[str, Any]:
    from glass.wbpp_hybrid import request_schema as hybrid_schema
    from glass.wbpp_hybrid_contract import hybrid_parameter_schema
    return {**hybrid_schema(), "wbpp_parameters": hybrid_parameter_schema()}


def run_wbpp_independent_job(request: Mapping[str, Any], *, controller_cancel: Path | None = None) -> dict[str, Any]:
    """Run the bounded experimental raw CUDA profile without PixInsight."""
    mode = _independent_mode(request)
    if mode == "batch":
        from glass.wbpp_batch import run_batch
        return run_batch(request)
    if mode == "align_masters":
        from glass.wbpp_master_alignment import run_job as run_alignment_job
        return run_alignment_job(request)
    from glass.wbpp_independent import run_job as run_independent_job
    return (run_independent_job(request) if controller_cancel is None else
            run_independent_job(request, controller_cancel=controller_cancel))


def preflight_wbpp_independent_job(request: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the same input and execution plan that the independent worker uses."""
    if _independent_mode(request) == "batch":
        from glass.wbpp_batch import preflight_batch
        return preflight_batch(request)
    from glass.wbpp_independent_contract import prepare_inputs

    prepared = prepare_inputs(request)
    return {"api_version": API_VERSION, "status": "planned", **prepared}


def inventory_wbpp_independent_frames(request: Mapping[str, Any]) -> dict[str, Any]:
    """Inspect an editable raw frame list before the run has a complete input set."""
    from glass.wbpp_independent_contract import prepare_inputs
    from glass.wbpp_staged import MULTI_GROUP

    if not isinstance(request, Mapping) or set(request) - {"api_version", "frames", "parameters", "cfa"}:
        raise GlassAPIError("invalid_inventory", "Inventory requires version, frames and optional grouping parameters")
    frames = request.get("frames")
    if request.get("api_version") != API_VERSION or not isinstance(frames, list):
        raise GlassAPIError("invalid_inventory", "Inventory requires version 1 and an ordered frame list")
    supplied = request.get("parameters", {})
    allowed = ("darkExposureTolerance", "lightExposureTolerance", "lightExposureTolerancePost",
               "groupingKeywordsEnabled", "keywords", "imageRegistration", "detectMasterIncludingFullPath",
               "fitsCoordinateConvention")
    if not isinstance(supplied, dict) or set(supplied) - set(allowed):
        raise GlassAPIError("invalid_inventory", "Only grouping parameters belong in an inventory request")
    if not frames:
        return {"api_version": API_VERSION, "status": "planned", "groups": [], "post_groups": [], "frames": []}
    from tempfile import gettempdir
    staging = Path(gettempdir()).resolve() / f"glass-inventory-{uuid.uuid4().hex}"
    plan = prepare_inputs({
        "api_version": API_VERSION,
        "output_dir": str(staging),
        "wbpp_parameters": {"autocrop": False, "platesolve": False, "fitsCoordinateConvention": 1,
                            "pixelInterpolation": 4, "integrate": False, "localNormalization": False, **supplied},
        "processing": {"mode": MULTI_GROUP, "frames": frames,
                       **({"cfa": request["cfa"]} if "cfa" in request else {})},
    }, inventory=True)
    return {"api_version": API_VERSION, "status": "planned", "groups": plan["groups"],
            "post_groups": plan["post_groups"], "frames": plan["manifest"]["frames"],
            "rejected_frames": plan.get("rejected_frames", [])}


def _independent_mode(request):
    if not isinstance(request, Mapping):
        raise GlassAPIError("invalid_request", "Independent request must be an object")
    processing = request.get("processing")
    return processing.get("mode") if isinstance(processing, Mapping) else None


def cancel_wbpp_independent_job(output_dir: str | Path, job_id: str) -> dict[str, Any]:
    """Request cancellation of an identified, running independent job."""
    from glass.wbpp_independent import cancel_job

    return cancel_job(output_dir, job_id)


def wbpp_independent_job_products(output_dir: str | Path, *, export_fits: str | None = None,
                                  export_final_fits: bool = False, group: str | None = None) -> dict[str, Any]:
    """List published images and optionally export one or all final FITS products."""
    from glass.wbpp_products import job_products

    return job_products(output_dir, export_fits=export_fits, export_final_fits=export_final_fits, group=group)


def wbpp_independent_job_schema(*, kind: str = "group") -> dict[str, Any]:
    """Return a GLASS request schema without loading CUDA or any host application."""
    if kind == "batch":
        from glass.wbpp_batch import batch_schema
        return batch_schema()
    if kind != "group":
        raise GlassAPIError("invalid_arguments", "Independent schema kind must be group or batch")
    from glass.wbpp_independent_contract import request_schema as independent_schema
    from glass.wbpp_group_parameters import group_parameter_catalog

    schema = independent_schema()
    schema["x-glass-interface"] = {
        "schema_kinds": ["group", "batch"],
        "commands": {"inventory": "wbpp-independent-inventory",
                     "preflight": "wbpp-independent-preflight", "run": "wbpp-independent-run",
                     "status": "status", "event_detail": "job-event", "cancel": "wbpp-independent-cancel",
                     "products": "wbpp-independent-products"},
        "optional_export": {"format": "fits", "sample_types": ["float32", "float64"], "layouts": ["mono", "RGB"],
                            "selection": ["one_product", "final_masters"]},
        "batch": {"groups": "explicit", "shared_masters": "explicit", "shared_registration_reference": "manual"},
        "multi_group": {"groups": "automatic_pre_post", "shared_masters": "build_once",
                        "shared_registration_reference": "automatic_or_manual"},
        "group_parameters": group_parameter_catalog(target="independent")["parameters"],
        "independent_engine_limits": {
            "raw_input": ["mono_uint16_fits", "bayer_uint16_fits", "rgb_uint16_fits",
                          "mono_float32_fits", "bayer_float32_fits", "rgb_float32_fits",
                          "mono_float64_fits", "bayer_float64_fits", "rgb_float64_fits",
                          "mono_xisf", "bayer_xisf", "rgb_xisf"],
            "single_group_raw_input": ["mono_uint16_fits", "bayer_uint16_fits"],
            "multi_group_xisf_sample_formats": ["UInt8", "UInt16", "UInt32", "Float32", "Float64"],
            "multi_group_xisf_compression": ["none", "zlib", "lz4", "lz4hc", "zstd"],
            "rgb_fits_identification": ["COLORSPC=RGB", "CTYPE3=RGB"],
            "rgb_calibration": {"light_layout": "planar_RGB", "matching_masters": ["mono", "RGB"],
                                "raw_rgb_calibration_frames": False},
            "fits_coordinate_conventions": {"single_group": [1], "multi_group": [1, 2]},
            "cfa_debayer_methods": ["bilinear", "vng", "superpixel"],
            "cfa_fast_integration": True, "cfa_drizzle": True, "cfa_camera_white_balance": True,
            "cfa_multi_group_features": ["fast_integration", "drizzle", "camera_white_balance"],
            "plate_solving": "pixinsight_host", "automatic_crop": "multi_group", "automatic_fast_integration": "multi_group",
            "custom_grouping_keywords": "multi_group", "process_templates": ["CosmeticCorrection"],
            "arbitrary_pipeline_hooks": False,
        },
    }
    return schema
