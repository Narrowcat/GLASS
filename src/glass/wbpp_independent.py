"""Process-isolated assembly of independent CUDA WBPP components.

The installed PixInsight application, its caches and its fitted models are not
runtime dependencies. Scientific parity is reported separately from successful
execution. This profile remains experimental until end-to-end oracle acceptance.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping
import uuid

from glass.api import (
    API_VERSION, GlassAPIError, JOB_FILE, _atomic_json, _atomic_text_chunks, _child_environment,
    _JobCancelled, _now, _process_options, _read_json, _version,
)

PROFILE = "wbpp-3.1.2-independent-cuda-raw-v1"


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_value(value):
    """Serialize scalar metadata; large arrays must be explicit artifacts."""
    import numpy as np
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.ndarray):
        if value.size > 4096:
            raise ValueError("large numerical arrays must be saved as artifact files")
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def _read_image(path: str, *, star_alignment: bool = False, raw_uint16: bool = False):
    """Read FITS samples, preserving UInt16 codes for the integer SA sampler."""
    from astropy.io import fits
    import numpy as np
    if star_alignment and raw_uint16:
        raise ValueError("choose detector decoding or original UInt16 samples")
    with fits.open(path, memmap=False, uint=True) as hdus:
        source = hdus[0].data
        if source is None or source.ndim != 2:
            raise ValueError("independent processing requires one monochrome plane")
        if raw_uint16:
            if source.dtype.kind != "u" or source.dtype.itemsize != 2:
                raise ValueError("integer StarAlignment requires original UInt16 FITS samples")
            return np.ascontiguousarray(source, dtype=np.uint16)
        if source.dtype.kind == "u":
            # FITS sample conversion, including unsigned BZERO convention.
            if star_alignment and source.dtype.itemsize == 2:
                from glass.engine.wbpp_registration_gpu import decode_star_alignment_uint16
                value = decode_star_alignment_uint16(source)
            else:
                value = source.astype(np.float64) / np.iinfo(source.dtype).max
        elif source.dtype.kind == "f":
            value = source
        else:
            raise ValueError("signed integer FITS without unsigned BZERO is not supported")
        return np.ascontiguousarray(value, dtype=np.float32)


def _input_signature(path: Path) -> dict:
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _snapshot_input(path: Path) -> tuple[str, dict]:
    before = _input_signature(path)
    digest = _hash(path)
    if before != _input_signature(path):
        raise GlassAPIError("input_changed", "Raw input changed while hashing: " + str(path))
    return digest, before


def _snapshot_inputs(prepared: dict) -> None:
    # Files are independent: hashlib and file reads release the GIL, so a few
    # threads keep the disk busy. Records are applied in the original order,
    # and the first failure in that order is raised after all reads finish.
    frames = [*prepared["manifest"]["frames"], *prepared.get("external_inputs", [])]
    if not prepared.get("request", {}).get("options", {}).get("hash_inputs", False):
        # Bad files are removed at intake; size and modification time still
        # detect a file replaced after this job started.
        for frame in frames:
            frame.update(checksum_optional=None, input_snapshot=_input_signature(Path(frame["path"])))
        return
    with ThreadPoolExecutor(max_workers=max(1, min(8, len(frames))),
                            thread_name_prefix="wbpp-input-hash") as executor:
        futures = [executor.submit(_snapshot_input, Path(frame["path"])) for frame in frames]
    for frame, future in zip(frames, futures):
        digest, before = future.result()
        expected = frame.get("expected_sha256") or frame.get("staged_image", {}).get("sha256")
        if expected is not None and digest != expected:
            raise GlassAPIError("input_changed", "Staged input checksum changed: " + frame["path"])
        frame.update(checksum_optional=digest, input_snapshot=before)


def _read_frame(frame: dict, *, star_alignment: bool = False, raw_uint16: bool = False):
    path = Path(frame["path"])
    snapshot = frame.get("input_snapshot")
    if snapshot is not None and snapshot != _input_signature(path):
        raise GlassAPIError("input_changed", "Raw input changed after preparation: " + str(path))
    if raw_uint16:
        pixels = _read_image(str(path), raw_uint16=True, star_alignment=star_alignment)
    else:
        pixels = (_read_image(str(path), star_alignment=True) if star_alignment
                  else _read_image(str(path)))
    if snapshot is not None and snapshot != _input_signature(path):
        raise GlassAPIError("input_changed", "Raw input changed while decoding: " + str(path))
    return pixels


def _read_reference(path: str, *, expected: dict | None = None,
                    star_alignment: bool = False) -> tuple[Any, dict]:
    """Load an explicitly selected image and bind it to the bytes actually read."""
    import numpy as np
    source = Path(path).resolve(strict=True)
    before = _input_signature(source)
    if expected and expected.get("input_snapshot") != before:
        raise GlassAPIError("input_changed", "Reference image changed after preparation: " + str(source))
    expected_digest = expected.get("checksum_optional") if expected else None
    digest = _hash(source) if expected_digest is not None else None
    if expected_digest is not None and expected_digest != digest:
        raise GlassAPIError("input_changed", "Reference image bytes changed after preparation: " + str(source))
    if source.suffix.casefold() == ".npy":
        pixels = np.load(source, allow_pickle=False)
        if pixels.ndim != 2 or pixels.dtype.kind != "f":
            raise GlassAPIError("invalid_reference", "NPY reference must be a normalized floating-point plane")
        pixels = np.ascontiguousarray(pixels, dtype=np.float32)
    elif source.suffix.casefold() in {".fit", ".fits", ".fts"}:
        pixels = (_read_image(str(source), star_alignment=True) if star_alignment
                  else _read_image(str(source)))
    else:
        raise GlassAPIError("invalid_reference", "External references must be NPY or FITS images")
    if before != _input_signature(source):
        raise GlassAPIError("input_changed", "Reference image changed while reading: " + str(source))
    return pixels, {"path": str(source), "sha256": digest, **before,
                    "shape": list(pixels.shape), "source": "explicit_user_reference"}


def _stage_only_result(masters: dict, frames: dict, *, stage: str, **detail) -> dict:
    """Return requested intermediate products when integration is disabled."""
    return {"outputs": {}, "masters": masters, "frames": frames,
            "last_requested_stage": stage, "included_source_ids": list(frames),
            "actual_backend": "cuda", "native_runtime_required": False,
            "wbpp_equivalence": "not_certified", **detail}


def _save_array(directory: Path, name: str, value) -> dict:
    import numpy as np
    path = directory / (name + ".npy")
    np.save(path, value, allow_pickle=False)
    return {"path": str(path), "sha256": _hash(path),
            "shape": list(value.shape), "dtype": str(value.dtype)}


class _CalibrationIO:
    """One frame prefetch and one completed-frame save, within one job.

    Only image decoding and NPY/hash I/O run in these two threads. The caller
    retains CUDA, metadata writes and progress updates, and must join a frame's
    save before reporting success. No unbounded work queue or cross-job state.
    The default reader retains raw-frame snapshot validation; postprocessing
    can supply a CPU-only reader for job-owned intermediate arrays.
    """

    def __init__(self, *, reader=None):
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="wbpp-calibration-io")
        self._reader = _read_frame if reader is None else reader
        self._reading = self._saving = None
        self._frame = None

    def __enter__(self):
        return self

    def prefetch(self, frame: dict) -> None:
        if self._reading is not None:
            raise RuntimeError("only one calibration frame may be prefetched")
        self._frame = frame
        self._reading = self._executor.submit(self._reader, frame)

    def read(self):
        if self._reading is None:
            raise RuntimeError("no calibration frame has been prefetched")
        pixels = self._reading.result()
        frame = self._frame
        self._reading = self._frame = None
        # _read_frame still checks before/after decoding. Check again because
        # the completed prefetch may have waited while the preceding frame ran.
        snapshot = frame.get("input_snapshot")
        if snapshot is not None and snapshot != _input_signature(Path(frame["path"])):
            raise GlassAPIError("input_changed", "Raw input changed after prefetch: " + str(frame["path"]))
        return pixels

    def save(self, directory: Path, name: str, pixels) -> None:
        if self._saving is not None:
            raise RuntimeError("only one calibration frame may be saving")
        self._saving = self._executor.submit(_save_array, directory, name, pixels)

    def saved(self) -> dict:
        if self._saving is None:
            raise RuntimeError("no calibration frame is being saved")
        product = self._saving.result()
        self._saving = None
        return product

    def __exit__(self, exc_type, error, traceback):
        pending = (("prefetch", self._reading), ("save", self._saving))
        for _, future in pending:
            if future is not None:
                future.cancel()
        # Running I/O must finish before returning or propagating an error.
        # In particular, no save thread may outlive its source pixel buffer.
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._reading = self._saving = self._frame = None
        primary = error
        for operation, future in pending:
            if future is None or future.cancelled():
                continue
            try:
                future.result()
            except BaseException as io_error:
                if primary is None:
                    primary = io_error
                elif io_error is not primary:
                    primary.add_note(f"Concurrent calibration {operation} also failed: "
                                     f"{type(io_error).__name__}: {io_error}")
        if error is None and primary is not None:
            raise primary
        return False


def _save_model(directory: Path, name: str, model) -> dict:
    """Persist our own LN coefficients, without forging a native XNML identity."""
    import numpy as np
    arrays, metadata = {}, {}
    for descriptor in fields(model):
        value = getattr(model, descriptor.name)
        if isinstance(value, np.ndarray):
            arrays[descriptor.name] = value
        else:
            metadata[descriptor.name] = value
    path = directory / (name + ".npz")
    np.savez(path, **arrays)
    metadata.update(producer="glass", coefficients_path=str(path), sha256=_hash(path))
    _atomic_json(directory / (name + ".json"), metadata)
    return metadata


def _save_distortion_model(directory: Path, name: str, model: dict) -> dict:
    """Keep arbitrarily sized TPS coefficient arrays out of JSON event records."""
    import numpy as np
    arrays = {}

    def pack(value, key):
        if isinstance(value, np.ndarray):
            arrays[key] = value
            return {"array": key}
        if isinstance(value, dict):
            return {child: pack(item, key + "/" + child) for child, item in value.items()}
        return _json_value(value)

    metadata = pack(model, "model")
    path = directory / (name + ".npz")
    np.savez(path, **arrays)
    artifact = {"producer": "glass", "coefficients_path": str(path), "sha256": _hash(path),
                "model": metadata}
    _atomic_json(directory / (name + ".json"), artifact)
    return artifact


def _invalid_descriptor_fields(row: dict) -> list[str]:
    """WBPP SubframeAnalyzer validity gate, applied before frame ranking."""
    required = ("FWHM", "eccentricity", "numberOfStars", "PSFSignalWeight", "PSFSNR",
                "SNR", "median", "mad", "Mstar")
    invalid = [name for name in required if isinstance(row.get(name), bool)
               or not isinstance(row.get(name), (int, float))
               or not math.isfinite(row[name])]
    if "numberOfStars" not in invalid and row["numberOfStars"] <= 0:
        invalid.append("numberOfStars")
    return invalid


def _terminate_owned_worker(child) -> None:
    """Terminate only this Popen's process tree before recording a terminal state.

    A Windows venv python.exe can be a launcher for the actual CUDA process.
    Keep that launcher alive until taskkill /T has identified its descendants;
    killing/reaping the launcher first can strand the actual worker.
    """
    try:
        if child.poll() is not None:
            child.wait()
            return
        if sys.platform == "win32":
            killed = subprocess.run(
                ["taskkill", "/PID", str(child.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=30, **_process_options(),
            )
            if killed.returncode and child.poll() is None:
                message = (killed.stdout or b"").decode(errors="replace").strip()
                raise OSError(f"taskkill exited with {killed.returncode}: {message}")
        else:
            child.kill()
        child.wait(timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise GlassAPIError("worker_termination_failed",
                            f"Cannot confirm termination of owned worker tree {child.pid}: {error}") from error


def _cancel_path(output: Path, job_id: str) -> Path:
    try:
        identity = uuid.UUID(job_id)
    except (ValueError, AttributeError, TypeError) as error:
        raise GlassAPIError("invalid_job_id", "The independent job ID must be a UUID") from error
    return output / f".glass-cancel-{identity}"


def cancel_job(output_dir: str | Path, job_id: str) -> dict:
    from glass.api import inspect_job

    output = Path(output_dir).resolve()
    path = _cancel_path(output, job_id)
    job = inspect_job(output)
    from glass.wbpp_batch import PROFILE as batch_profile
    if job.get("profile") not in (PROFILE, batch_profile) or job.get("job_id") != job_id:
        raise GlassAPIError("job_identity_mismatch", "The output directory belongs to a different job")
    requested = job["status"] == "running"
    if requested:
        try:
            with path.open("x", encoding="utf-8"):
                pass
        except FileExistsError:
            pass
    return {"api_version": API_VERSION, "status": job["status"], "job_id": job_id,
            "output_dir": str(output), "cancellation_requested": requested}


def run_job(request: Mapping[str, Any], *, controller_cancel: Path | None = None) -> dict:
    """Validate and run a single local job in a CUDA-owning child process."""
    from glass.wbpp_independent_contract import prepare_inputs
    started = time.monotonic()

    def cancelled_before_worker():
        return {"api_version": API_VERSION, "status": "cancelled", "output_dir": request.get("output_dir"),
                "error": {"code": "cancelled", "message": "Stopped before starting the CUDA worker"},
                "cancellation_cleanup": {"worker_started": False}}

    if controller_cancel is not None and controller_cancel.is_file():
        return cancelled_before_worker()
    prepared = prepare_inputs(request)
    if controller_cancel is not None:
        if controller_cancel.is_file():
            return cancelled_before_worker()
        prepared["controller_cancel"] = str(controller_cancel)
    normalized = prepared["request"]
    timeout = normalized["options"].get("timeout_seconds")
    if timeout is not None and timeout - (time.monotonic() - started) <= 0:
        raise GlassAPIError("timeout", "Input validation exceeded the processing deadline")
    output = Path(normalized["output_dir"])
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise GlassAPIError("output_exists", "Output directory became nonempty during validation")
    output.mkdir(parents=True, exist_ok=True)
    # Exclusive reservation prevents two concurrent callers sharing an empty directory.
    try:
        with (output / ".glass-job-reservation").open("x", encoding="utf-8") as reservation:
            reservation.write(_now())
    except FileExistsError as error:
        raise GlassAPIError("output_exists", "Another job reserved this output directory") from error
    prepared_path = output / "prepared_request.json"
    _atomic_json(prepared_path, prepared)
    job = {"api_version": API_VERSION, "profile": PROFILE, "package_version": _version(),
           "job_id": str(uuid.uuid4()), "created_at": _now(), "status": "running",
           "output_dir": str(output), "phase": "starting", "standalone": True,
           "wbpp_equivalence": "not_certified", "native_runtime_required": False,
           "actual_backend": None, "cpu_fallback": False,
           "log_path": str(output / "engine.log"), "stages": [], "result": None, "error": None}
    _atomic_json(output / JOB_FILE, job)
    child = None
    terminal = None
    try:
        with (output / "engine.log").open("w", encoding="utf-8") as log:
            child = subprocess.Popen(
                [sys.executable, "-m", "glass.wbpp_independent", str(prepared_path)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=_child_environment(), **_process_options(),
            )
            child.wait(timeout=None if timeout is None else max(0, timeout - (time.monotonic() - started)))
    except subprocess.TimeoutExpired:
        terminal = ("timed_out", {"code": "timeout", "message": "CUDA worker tree terminated"})
    except KeyboardInterrupt:
        terminal = ("cancelled", {"code": "cancelled", "message": "Caller interrupted; worker tree terminated"})
    except Exception as error:
        terminal = ("failed", {"code": "worker_launch_failed" if child is None else "worker_wait_failed",
                               "message": str(error)})
    termination_failed = False
    if terminal is not None and child is not None:
        # Additional Ctrl+C presses cannot abandon teardown halfway through.
        while True:
            try:
                _terminate_owned_worker(child)
                break
            except KeyboardInterrupt:
                continue
            except GlassAPIError as error:
                termination_failed = True
                terminal = ("failed", {"code": error.code, "message": str(error)})
                break
    if child is not None:
        # Retry transient Windows reader locks and retain all completed progress.
        # A persistent read failure propagates instead of overwriting history
        # with the parent's stale starting snapshot.
        job = _read_json(output / JOB_FILE)
        job["worker_pid"] = child.pid
    if terminal is not None:
        job.update(status=terminal[0], error=terminal[1])
        if termination_failed:
            job["worker_may_be_running"] = True
    elif child.returncode and job["status"] == "running":
        job.update(status="failed", error={"code": "worker_failed",
                                           "message": "CUDA worker exited; see engine.log"})
    job.update(elapsed_seconds=time.monotonic() - started, completed_at=_now())
    _atomic_json(output / JOB_FILE, job)
    return job


def _read_calibrated_frame(frame):
    """Read all NPY samples on the I/O worker, rather than faulting a mmap on CUDA's caller."""
    import numpy as np
    return np.load(frame["path"], allow_pickle=False)


def _postprocess_frames(current, directory, stage, transform, progress):
    """Overlap next-frame reads and previous-frame writes with ordered CUDA calls.

    At most one read and one write are outstanding. A write owns an immutable
    view of its completed result until joined. Science and progress remain on
    the calling thread; success events retain frame order and require a saved
    file and its hash. The next frame may be running while that write finishes.
    """
    ids = list(current)
    pending = None

    def finish(io):
        source_id, audit = pending
        product = io.saved()
        current[source_id] = product["path"]
        progress(stage + ":" + source_id, "succeeded", {
            "output": product, "audit": audit,
            "inherited_properties": ["IC_signal_noise", "PEDESTAL"],
        })

    with _CalibrationIO(reader=_read_calibrated_frame) as io:
        if ids:
            io.prefetch({"path": current[ids[0]]})
        for index, source_id in enumerate(ids):
            progress(stage + ":" + source_id, "running")
            pixels = io.read().view()
            pixels.flags.writeable = False
            if index + 1 < len(ids):
                io.prefetch({"path": current[ids[index + 1]]})
            result = transform(pixels)
            # The previous save runs during this frame's GPU calculation.
            # Join it before submitting another save or publishing success.
            if pending is not None:
                finish(io)
            saved_pixels = result.pixels.view()
            saved_pixels.flags.writeable = False
            io.save(directory, source_id, saved_pixels)
            pending = (source_id, result.audit)
            del pixels, result, saved_pixels
        if pending is not None:
            finish(io)


def _postprocess_calibrated(calibrated, control, params, request, output, progress,
                           calibration_audits, external_inputs):
    """Preserve IC metadata while LPS and a process template change pixels."""
    current = dict(calibrated)
    if params.get("linearPatternSubtraction", False):
        from glass.engine.wbpp_final_integration import integrate_gpu
        from glass.engine.wbpp_linear_pattern import apply, detect
        from glass.wbpp_independent_integration import integration_settings
        progress("linear_pattern_reference", "running")
        ids = list(current)
        settings = integration_settings(params)
        settings.update(combination="average", minWeight=0, evaluateSNR=False,
                        generateRejectionMaps=False)
        reference = integrate_gpu([current[x] for x in ids], [None] * len(ids), [1.] * len(ids),
            source_ids=ids, output_dir=output / "linear_pattern_reference", wbpp_parameters=settings,
            normalization="additive_with_scaling", weight_mode="DontCare", subtract_pedestals=True,
            pedestals_dn16=[calibration_audits[x].get("output_pedestal_dn", 0) for x in ids],
            tile_rows=request["options"]["tile_rows"],
            device_cache_bytes=request["options"].get("device_cache_bytes"),
            host_cache_bytes=request["options"].get("host_cache_bytes"))
        defects = detect(reference.pixels, mode=params.get("linearPatternSubtractionMode", 1),
                         rejection_limit=params.get("linearPatternSubtractionRejectionLimit", 5))
        progress("linear_pattern_reference", "succeeded", {"integration": reference.audit, "detection": defects.audit})
        directory = output / "linear_pattern_corrected"
        directory.mkdir()
        _postprocess_frames(current, directory, "linear_pattern",
                            lambda pixels: apply(pixels, defects), progress)
    template_id = control.get("ccData.CCTemplate")
    if template_id:
        from glass.engine.wbpp_cosmetic_template import cosmetic_correct
        config = request["process_templates"][template_id]["parameters"]
        master_dark = None
        if config.get("useMasterDark", False) and (config.get("hotDarkCheck", False) or config.get("coldDarkCheck", False)):
            path = config["masterDarkPath"]
            expected = next((row for row in external_inputs if row["path"] == path), None)
            master_dark, provenance = _read_reference(path, expected=expected)
            progress("cosmetic_template_master", "succeeded", provenance)
        directory = output / "cosmetic_corrected"
        directory.mkdir()
        _postprocess_frames(current, directory, "cosmetic_template",
                            lambda pixels: cosmetic_correct(pixels, config, master_dark=master_dark), progress)
    return current


def _execute(prepared: dict, output: Path, progress) -> dict:
    """Execute the native stage order with independently estimated data only."""
    # Explicit development gate until the fresh small/full acceptance loop has
    # verified the new job-wide scheduler. Science parameters are unchanged.
    if prepared["request"].get("options", {}).get("scheduler") == "global":
        from glass.wbpp_independent_store import execute_store
        return execute_store(prepared, output, progress)
    import numpy as np
    from glass.engine.wbpp_masters import MasterConfig, build_master, try_build_master_resident
    from glass.engine.wbpp_cosmetic import calibrate_light
    from glass.engine.wbpp_measurement_gpu import (
        MeasurementError, measure_calibrated_frame_gpu, measure_ic_frame_gpu, config_from_wbpp,
        normalize_xisf_input_gpu,
    )
    from glass.engine.wbpp_star_detector import detect_stars_gpu
    from glass.engine.wbpp_registration_gpu import (
        RegistrationSettings, decode_star_alignment_uint16, distortion_grid, match_catalogs,
    )
    from glass.engine.wbpp_warp_gpu import interpolate_coordinate_grid, warp, warp_coordinates
    from glass.engine.wbpp_frame_selection import (
        PARAMETER_NAMES, resolve_registration_references, select_frames,
    )
    from glass.engine.wbpp_calibration import CalibrationResult

    request = prepared["request"]
    params = request["wbpp_parameters"]
    frame_by_id = {row["id"]: row for row in prepared["manifest"]["frames"]}
    groups = prepared["groups"]
    masters, artifacts = {}, {}
    for kind in ("bias", "dark", "flat"):
        for group in groups:
            if group["group_type"] != kind:
                continue
            name = "master_" + group["id"]
            directory = output / name
            directory.mkdir()
            progress(name, "running")
            calibration = group["calibration"]
            extended_flat = kind == "flat" and (params.get("overscanEnabled", False)
                                                 or group["parameters"].get("optimizeMasterDark", False))
            streamed = extended_flat or len(group["frame_ids"]) > 64 or (
                len(group["frame_ids"]) * group["shape"][0] * group["shape"][1] * 4 > 1024**3)
            stack, result, cache_audit = None, None, None
            master_options = {}
            if streamed:
                def prepare_master_input(pixels, bias=masters.get(calibration["master_bias"]),
                                         dark=masters.get(calibration["master_dark"])):
                    if extended_flat:
                        from glass.engine.wbpp_calibration_extensions import calibrate_light as extended_calibrate
                        pixels = extended_calibrate(pixels,
                            master_bias=bias,
                            master_dark=dark,
                            calibrate_bias=True,
                            calibrate_dark=params.get("overscanEnabled", False) or calibration["master_bias"] is not None,
                            optimize_darks=group["parameters"].get("optimizeMasterDark", False),
                            overscan_config=group.get("overscan"),
                            dark_optimization_low=params.get("darkOptimizationLow", 3),
                            dark_optimization_window=0,
                        ).pixels
                    return pixels

                # Reserve the whole current group on CUDA before decoding any
                # frame. Its owned pinned slots let the next raw decode overlap
                # an upload; neither a host stack nor temporary NPYs are needed.
                with _CalibrationIO() as master_io:
                    next_index = 0

                    def resident_reader(source_id):
                        nonlocal next_index
                        ids = group["frame_ids"]
                        if ids[next_index] != source_id:
                            raise RuntimeError("master source order changed")
                        if next_index == 0:
                            master_io.prefetch(frame_by_id[source_id])
                        pixels = master_io.read()
                        next_index += 1
                        if next_index < len(ids):
                            master_io.prefetch(frame_by_id[ids[next_index]])
                        return prepare_master_input(pixels)

                    result, cache_audit = try_build_master_resident(
                        group["frame_ids"], resident_reader, frame_type=kind,
                        shape=tuple(group.get("output_shape", group["shape"]) if extended_flat else group["shape"]),
                        master_bias=None if extended_flat else masters.get(calibration["master_bias"]),
                        master_dark=None if extended_flat else masters.get(calibration["master_dark"]),
                        config=MasterConfig(**group["master_config"]), precalibrated=extended_flat,
                        work_dir=directory / "work",
                        device_cache_bytes=request.get("options", {}).get("device_cache_bytes"))
                if result is None:
                    # A disabled/full device cache or recoverable allocation
                    # failure restarts from original raw inputs. Only this
                    # fallback materializes the historical input NPY files.
                    source_dir = directory / "inputs"
                    source_dir.mkdir()
                    stack = []
                    for source_id in group["frame_ids"]:
                        pixels = prepare_master_input(_read_frame(frame_by_id[source_id]))
                        stack.append(_save_array(source_dir, source_id, pixels)["path"])
                master_options = {"work_dir": directory / "work", "precalibrated": extended_flat}
            else:
                stack = np.stack([_read_frame(frame_by_id[x]) for x in group["frame_ids"]])
            if result is None:
                result = build_master(stack, frame_type=kind,
                                      master_bias=None if extended_flat else masters.get(calibration["master_bias"]),
                                      master_dark=None if extended_flat else masters.get(calibration["master_dark"]),
                                      config=MasterConfig(**group["master_config"]), **master_options)
                if cache_audit is not None:
                    result.audit["input_cache"] = {
                        **cache_audit, "temporary_input_npy_count": len(group["frame_ids"]),
                        "fallback_input_source": "original_raw_redecoded",
                    }
            del stack
            names = ["pixels", "coverage"]
            if params.get("generateRejectionMaps", True):
                names.extend(("rejection_low", "rejection_high"))
            files = {key: _save_array(directory, key, getattr(result, key)) for key in names}
            masters[group["id"]] = np.load(files["pixels"]["path"], mmap_mode="r")
            artifacts[group["id"]] = files
            progress(name, "succeeded", {"files": files, "audit": result.audit})

    if not prepared["light_groups"]:
        return _stage_only_result(artifacts, {}, stage="masters")
    # The request contract currently permits exactly one mono light PRE/POST group.
    group = prepared["light_groups"][0]
    post_group = prepared.get("post_groups", [group])[0]
    control, binding = group["parameters"], group["calibration"]
    calibrated, measured, measurement_failures = {}, {}, []
    calibration_audits = {}
    ic_measurements = {}
    calibration_context = None
    inherited_ic_metadata = group["calibration_required"] and params.get("subframeWeightingEnabled", True)
    postprocessing = bool(params.get("linearPatternSubtraction", False) or control.get("ccData.CCTemplate"))
    fast_requested = post_group.get("parameters", {}).get("fastIntegrationData.enabled", False)
    registration_enabled = params.get("imageRegistration", True) and not fast_requested
    normalization_enabled = params.get("localNormalization", True) and not fast_requested
    integration_enabled = params.get("integrate", True)
    fast_enabled = integration_enabled and fast_requested
    reference_decision = request.get("decisions", {}).get("registration_reference", {})
    cached_reference = reference_decision.get("by_group", {}).get(post_group["id"], reference_decision)
    reused_reference_available = (params.get("reuseLastReferenceFrames", False)
                                  and cached_reference.get("valid", True)
                                  and bool(cached_reference.get("source_id") or cached_reference.get("path")))
    measurement_required = (
        params.get("subframeWeightingEnabled", True)
        and (params.get("subframesWeightsMethod", 0) == 4 or integration_enabled)
        or params.get("imageRegistration", True) and params.get("bestFrameReferenceMethod", 1) != 0 and not reused_reference_available
        or params.get("localNormalization", True) or params.get("frameSelectionEnabled", False)
    )
    directory = output / "calibrated"
    directory.mkdir()
    light_ids = group["frame_ids"]
    with _CalibrationIO() as calibration_io:
        if light_ids:
            calibration_io.prefetch(frame_by_id[light_ids[0]])
        for index, source_id in enumerate(light_ids):
            progress("calibrate:" + source_id, "running")
            calibration_options = dict(
                master_bias=masters.get(binding["master_bias"]),
                master_dark=masters.get(binding["master_dark"]),
                master_flat=masters.get(binding["master_flat"]),
                cosmetic_high=control["ccData.enabled"] and binding["master_dark"] is not None,
                cosmetic_high_sigma=control["ccData.highSigma"],
                output_pedestal_mode="auto" if control["lightOutputPedestalMode"] else "literal",
                output_pedestal_dn=control["lightOutputPedestal"],
                auto_pedestal_limit=control["lightOutputPedestalLimit"],
            )
            raw = calibration_io.read()
            if index + 1 < len(light_ids):
                calibration_io.prefetch(frame_by_id[light_ids[index + 1]])
            calibration_function = calibrate_light
            if params.get("overscanEnabled", False) or control.get("optimizeMasterDark", False):
                from glass.engine.wbpp_calibration_extensions import calibrate_light as extended_calibrate
                calibration_function = extended_calibrate
                calibration_options.update(
                    calibrate_bias=True,
                    calibrate_dark=params.get("overscanEnabled", False) or binding["master_bias"] is not None,
                    optimize_darks=control.get("optimizeMasterDark", False),
                    overscan_config=group.get("overscan"), dark_optimization_low=params.get("darkOptimizationLow", 3),
                    dark_optimization_window=0,
                )
            if group["calibration_required"] and (
                    params.get("overscanEnabled", False) or control.get("optimizeMasterDark", False)):
                from glass.engine.wbpp_calibration_extensions import prepare_calibration_context, calibrate_with_context
                if calibration_context is None:
                    calibration_context = prepare_calibration_context(raw.shape, **calibration_options)
                    progress("calibration_master_preparation", "succeeded", {
                        "scope": "current_job_group_only", "master_groups": binding,
                        "included_in_stage_timing": "calibrate:" + source_id,
                        "audit": calibration_context.audit,
                    })
                result = calibrate_with_context(raw, calibration_context)
            else:
                result = (calibration_function(raw, **calibration_options) if group["calibration_required"]
                          else CalibrationResult(raw, {"operation": "skip_unneeded_calibration",
                                                       "reason": "no_matched_masters"}))
            # IC measurement and the writer only read this completed CPU array.
            # No copy or additional CUDA execution is introduced by the writer.
            pixels = result.pixels.view()
            pixels.flags.writeable = False
            calibration_io.save(directory, source_id, pixels)
            ic_measurement = None
            if inherited_ic_metadata and (postprocessing or not measurement_required):
                ic_measurement = measure_ic_frame_gpu(pixels, source_id,
                    parameters=config_from_wbpp(params, pedestal_dn=result.audit.get("output_pedestal_dn", 0)))
            product = calibration_io.saved()  # Includes SHA-256 before any success event.
            calibrated[source_id] = product["path"]
            calibration_audits[source_id] = result.audit
            if ic_measurement is not None:
                ic_measurements[source_id] = ic_measurement
                _atomic_json(directory / (source_id + "_ic_measurement.json"), _json_value(ic_measurement))
            progress("calibrate:" + source_id, "succeeded", {"output": product, "audit": result.audit})
            del raw, result, pixels
    del masters, calibration_context

    if postprocessing:
        calibrated = _postprocess_calibrated(calibrated, control, params, request, output, progress,
                                           calibration_audits, prepared.get("external_inputs", []))

    for source_id in group["frame_ids"] if measurement_required else ():
        progress("measure:" + source_id, "running")
        try:
            measurement_options = {}
            if not inherited_ic_metadata:
                measurement_options["inherited_ic_metadata"] = False
            elif source_id in ic_measurements:
                measurement_options["inherited_metadata"] = ic_measurements[source_id]
            measured[source_id] = measure_calibrated_frame_gpu(
                np.load(calibrated[source_id], mmap_mode="r"), source_id,
                parameters=config_from_wbpp(params, pedestal_dn=calibration_audits[source_id].get("output_pedestal_dn", 0)),
                input_is_xisf=True,
                **measurement_options,
            )
            invalid = _invalid_descriptor_fields(measured[source_id]["ss"])
            if invalid:
                raise MeasurementError("Invalid WBPP descriptors: " + ", ".join(invalid))
        except MeasurementError as error:
            measurement_failures.append(source_id)
            measured.setdefault(source_id, {"ss": {}, "ic": {}, "audit": {}})
            measured[source_id].update(failed=True, error=str(error))
            _atomic_json(directory / (source_id + "_measurement.json"), _json_value(measured[source_id]))
            progress("measure:" + source_id, "failed", {"error": str(error)})
            continue
        _atomic_json(directory / (source_id + "_measurement.json"), _json_value(measured[source_id]))
        progress("measure:" + source_id, "succeeded", {"audit": measured[source_id]["audit"]})
    document = {"kind": "wbpp_subframe_measurements", "producer": "glass",
                "rows": [{"source_id": source_id, "metrics": row["ss"], "failed": row.get("failed", False),
                          "fast_integration": fast_enabled, "post_group_id": post_group["id"]}
                         for source_id, row in measured.items()] if measurement_required else [
                             {"source_id": x, "metrics": {}} for x in group["frame_ids"]]}
    selection = (select_frames(
        document, parameters={k: params[k] for k in PARAMETER_NAMES if k in params},
        decisions=request.get("decisions", {}).get("frame_selection"),
    ) if measurement_required else {"accepted_source_ids": list(group["frame_ids"]),
                                   "rejected_source_ids": [], "measurements": document})
    document = selection.get("measurements", document)
    eligible = selection["accepted_source_ids"]
    progress("frame_selection", "succeeded", selection)
    if not eligible or integration_enabled and not fast_enabled and len(eligible) < 3:
        raise GlassAPIError("insufficient_frames", "Not enough valid selected frames for the requested stages")
    stage_context = {"calibration_audits": calibration_audits,
                     "group_parameters": {**control, **post_group.get("parameters", {})},
                     "group_id": post_group["id"], "calibrated": calibrated, "registration_products": {},
                     "external_inputs": prepared.get("external_inputs", []),
                     "reference_path_source_ids": prepared.get("execution_plan", {}).get("reference_path_source_ids", {})}
    if not registration_enabled and not fast_enabled:
        registered = {x: calibrated[x] for x in eligible}
        progress("registration", "skipped", {"reason": "fastIntegrationData.enabled=true" if fast_requested else "imageRegistration=false"})
        if not normalization_enabled and not integration_enabled:
            return _stage_only_result(artifacts, registered, stage="measurement" if measurement_required else "calibration",
                                      measurement_failed_source_ids=measurement_failures,
                                      frame_selection_rejected_source_ids=selection["rejected_source_ids"])
        result = _normalize_integrate(eligible, registered, measured, document, params, request,
                                      output, progress, artifacts, [], context=stage_context)
        result.update(measurement_failed_source_ids=measurement_failures,
                      frame_selection_rejected_source_ids=selection["rejected_source_ids"])
        return result
    ref_bindings = {path: {"source_id": source_id, "path": calibrated[source_id]}
                    for path, source_id in stage_context["reference_path_source_ids"].items() if source_id in calibrated}
    reference_selection = resolve_registration_references(document,
        [{"group_id": post_group["id"], "source_ids": eligible, "binning": group["binning"], "keywords": post_group.get("keywords", {})}],
        parameters={k: params[k] for k in PARAMETER_NAMES if k in params}, reference_bindings=ref_bindings,
        decision=request.get("decisions", {}).get("registration_reference"))
    selected_reference = reference_selection["by_group"][post_group["id"]]
    reference_id = selected_reference.get("source_id", "external_registration_reference")
    raw_alignment_input = registration_enabled and not group["calibration_required"] and not postprocessing
    progress("registration_reference", "succeeded", {"source_id": reference_id, **reference_selection,
        "raw_uint16_star_alignment_reader": raw_alignment_input})
    catalogs, registered = {}, {}
    registration_dir = output / "registered"
    if reference_id in calibrated:
        reference = (_read_frame(frame_by_id[reference_id], star_alignment=True) if raw_alignment_input
                     else normalize_xisf_input_gpu(np.load(calibrated[reference_id], mmap_mode="r")))
    else:
        path = selected_reference["path"]
        expected = next((row for row in prepared.get("external_inputs", []) if row["path"] == path), None)
        reference, provenance = _read_reference(path, expected=expected, star_alignment=registration_enabled)
        reference = normalize_xisf_input_gpu(reference)
        progress("registration_external_reference", "succeeded", provenance)
    if fast_enabled:
        from glass.wbpp_independent_fast import run_fast_integration
        result = run_fast_integration(eligible, calibrated, reference, reference_id,
                                     params, request, output, progress, artifacts, context=stage_context)
        result.update(measurement_failed_source_ids=measurement_failures,
                      frame_selection_rejected_source_ids=selection["rejected_source_ids"])
        return result
    registration_dir.mkdir()
    detector_names = {
        "structureLayers": "structure_layers", "hotPixelFilterRadius": "hot_pixel_filter_radius",
        "noiseReductionFilterRadius": "noise_reduction_filter_radius",
        "minStructureSize": "min_structure_size", "sensitivity": "sensitivity",
        "peakResponse": "peak_response", "brightThreshold": "bright_threshold",
        "maxStarDistortion": "max_distortion", "allowClusteredSources": "allow_clustered_sources",
    }
    detector_options = {dest: params[name] for name, dest in detector_names.items()}
    distortion_enabled = params.get("distortionCorrection", False)

    def catalog(image):
        detected = detect_stars_gpu(image, options=detector_options)
        if distortion_enabled:
            from glass.engine.wbpp_psf import refine_star_alignment_psf_gpu
            return refine_star_alignment_psf_gpu(image, detected)
        return detected

    catalogs[reference_id] = catalog(reference)
    registration_failures = []
    for source_id in eligible:
        progress("register:" + source_id, "running")
        if raw_alignment_input:
            original_codes = _read_frame(frame_by_id[source_id], raw_uint16=True)
            source = decode_star_alignment_uint16(original_codes)
        else:
            source = normalize_xisf_input_gpu(np.load(calibrated[source_id], mmap_mode="r"))
        if source_id != reference_id:
            catalogs[source_id] = catalog(source)
        # Native WBPP submits the reference itself to StarAlignment as a target.
        # Its computed homography can differ from identity at rounding precision;
        # skipping it changes edge pixels and subsequent LN estimation.
        try:
            matching_options = ({"source_star_bounds": catalogs[source_id]["stars"][:, 2:6]}
                                if distortion_enabled else {})
            solution = match_catalogs(catalogs[reference_id]["xy"], catalogs[source_id]["xy"],
                                      settings=RegistrationSettings(max_stars=params["maxStars"],
                                          rigid_transformations=params.get("rigidTransformations", False),
                                          use_triangles=params.get("useTriangleSimilarity", False),
                                          distortion_correction=distortion_enabled), **matching_options)
        except Exception as error:
            from glass.engine.wbpp_registration_gpu import RegistrationError
            if not isinstance(error, RegistrationError):
                raise
            registration_failures.append(source_id)
            progress("register:" + source_id, "failed", {"error": str(error), "audit": error.audit})
            continue
        warp_options = {"reference_shape": reference.shape,
                        "clamping_threshold": params["clampingThreshold"],
                        "pixel_interpolation": params.get("pixelInterpolation", 4)}
        if distortion_enabled:
            model = solution["distortion_model"]
            nodes = distortion_grid(model, reference_shape=reference.shape)
            coordinates = interpolate_coordinate_grid(nodes, reference_shape=reference.shape)
            if raw_alignment_input:
                from glass.engine.wbpp_warp_gpu import warp_coordinates_uint16
                warped = warp_coordinates_uint16(original_codes, coordinates,
                                                 global_matrix=solution["matrix"], **warp_options)
            else:
                warped = warp_coordinates(source, coordinates, global_matrix=solution["matrix"], **warp_options)
            # Store our estimated coefficients, not native XDRZ sidecars.
            solution["audit"]["model_artifact"] = _save_distortion_model(
                registration_dir, source_id + "_distortion", model)
        else:
            if raw_alignment_input:
                from glass.engine.wbpp_warp_gpu import warp_uint16
                warped = warp_uint16(original_codes, solution["matrix"], **warp_options)
            else:
                warped = warp(source, solution["matrix"], **warp_options)
        pixels = warped.pixels
        audit = {"reference_image": source_id == reference_id,
                 "input_reader": "uint16_star_alignment" if raw_alignment_input else "float32_artifact",
                 "resampling_source": "original_uint16" if raw_alignment_input else "float32_artifact",
                 "matching": solution["audit"], "matrix": solution["matrix"].tolist(),
                 "resampling": warped.audit}
        product = _save_array(registration_dir, source_id, pixels)
        registered[source_id] = product["path"]
        stage_context["registration_products"][source_id] = solution
        progress("register:" + source_id, "succeeded", {"output": product, "audit": audit})
    eligible = [x for x in eligible if x in registered]
    if not eligible or integration_enabled and len(eligible) < 3:
        raise GlassAPIError("insufficient_frames", "Not enough registered frames for the requested stages")
    catalogs.clear()
    if not normalization_enabled and not integration_enabled:
        return _stage_only_result(artifacts, registered, stage="registration",
                                  measurement_failed_source_ids=measurement_failures,
                                  frame_selection_rejected_source_ids=selection["rejected_source_ids"],
                                  registration_failed_source_ids=registration_failures)
    result = _normalize_integrate(eligible, registered, measured, document, params, request,
                                  output, progress, artifacts, registration_failures, context=stage_context)
    result.update(measurement_failed_source_ids=measurement_failures,
                  frame_selection_rejected_source_ids=selection["rejected_source_ids"])
    return result


def _normalize_integrate(eligible, registered, measured, document, params, request,
                         output, progress, masters, registration_failures, *, context=None):
    from glass.wbpp_independent_integration import normalize_integrate
    return normalize_integrate(eligible, registered, measured, document, params, request,
                               output, progress, masters, registration_failures, context=context)


def _require_independent_backend(status: dict) -> None:
    if not status["available"]:
        raise GlassAPIError("cuda_unavailable", status.get("error", "CUDA unavailable"))
    components = status.get("independent_components", {})
    required = {
        "masters", "calibration", "cosmetic_calibration", "star_detection", "psf_fitting",
        "registration", "resampling", "ln_model_coefficients", "ln_reference_background",
        "ln_target_background", "ln_psf_scale", "ln_rejection", "measurement_statistics",
        "final_integration",
    }
    missing = sorted(name for name in required if not components.get(name))
    if missing:
        raise GlassAPIError("incomplete_installation", "Missing CUDA components: " + ", ".join(missing))


class _ProgressWriter:
    """Publish lightweight atomic state; persist each full event detail once.

    The worker owns an append-only metadata history. Large audit objects are
    serialized only for their own event, then released; job.json contains a
    relative detail path, byte count and SHA-256 instead of inline detail. The
    CLI and status API never expand those references automatically. Scientific
    outputs and the terminal result remain intact and separately traceable.
    """

    def __init__(self, path: Path, job: dict):
        self.path = path
        self.job = job
        self._stages = job["stages"]
        self._encoded_stages = []
        self.job["progress_schema_version"] = 2
        self.job["stage_event_counts"] = {}

    def _persist_detail(self, event_id: int, detail):
        # Compact serialization avoids pretty-printing large audit tables. No
        # literal newlines occur, so text-mode writes preserve these hash bytes
        # on Windows as well. A sidecar is complete before its event is visible.
        payload = json.dumps(_json_value(detail), separators=(",", ":"), allow_nan=False)
        encoded = payload.encode("utf-8")
        relative = f"progress_details/{event_id:08d}.json"
        target = self.path.parent / relative
        target.parent.mkdir(exist_ok=True)
        _atomic_text_chunks(target, (payload,))
        return {"detail_path": relative, "detail_bytes": len(encoded),
                "detail_sha256": hashlib.sha256(encoded).hexdigest()}

    @staticmethod
    def _error_summary(detail):
        if not isinstance(detail, Mapping):
            return None
        error = detail.get("error", detail.get("reason"))
        if isinstance(error, str):
            return {"message": error[:1024]}
        if isinstance(error, Mapping):
            return {key: value[:1024] for key, value in error.items()
                    if key in {"code", "message"} and isinstance(value, str)} or None
        return None

    def _light_event(self, source, event_id):
        event = {key: value for key, value in source.items() if key != "detail"}
        event["event_id"] = event_id
        if "detail" in source:
            detail = source["detail"]
            event.update(self._persist_detail(event_id, detail))
            if event.get("status") == "failed" and (summary := self._error_summary(detail)):
                event["error"] = summary
        return event

    def _record_event(self, event):
        self._encoded_stages.append(self._encode_stage(event))
        status = str(event.get("status", "unknown"))
        counts = self.job["stage_event_counts"]
        counts[status] = counts.get(status, 0) + 1

    @staticmethod
    def _encode_stage(event):
        return "    " + json.dumps(event, indent=2, allow_nan=False).replace("\n", "\n    ")

    def _cache_stages(self):
        if self.job["stages"] is not self._stages or len(self._stages) < len(self._encoded_stages):
            raise RuntimeError("worker progress history must remain append-only")
        for index in range(len(self._encoded_stages), len(self._stages)):
            event = self._light_event(self._stages[index], index + 1)
            self._record_event(event)
            self._stages[index] = event

    def progress(self, stage, status, detail=None):
        event = {"stage": stage, "status": status, "time": _now()}
        if detail is not None:
            event["detail"] = detail
        self._cache_stages()
        event = self._light_event(event, len(self._stages) + 1)
        self._record_event(event)
        self._stages.append(event)
        self.job["phase"] = stage
        self.write()

    def _chunks(self):
        yield "{\n"
        for index, (key, value) in enumerate(self.job.items()):
            if index:
                yield ",\n"
            yield "  " + json.dumps(key) + ": "
            if key == "stages":
                if not self._encoded_stages:
                    yield "[]"
                else:
                    yield "[\n"
                    for event_index, encoded in enumerate(self._encoded_stages):
                        if event_index:
                            yield ",\n"
                        yield encoded
                    yield "\n  ]"
            else:
                yield json.dumps(value, indent=2, allow_nan=False).replace("\n", "\n  ")
        yield "\n}\n"

    def write(self):
        self._cache_stages()
        _atomic_text_chunks(self.path, self._chunks())


def _main() -> int:
    prepared = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    output = Path(prepared["request"]["output_dir"])
    job = json.loads((output / JOB_FILE).read_text(encoding="utf-8"))
    writer = _ProgressWriter(output / JOB_FILE, job)
    cancel_path = _cancel_path(output, job["job_id"]) if job.get("job_id") else None
    controller_cancel = Path(prepared["controller_cancel"]) if prepared.get("controller_cancel") else None

    def check_cancel():
        if any(path is not None and path.is_file() for path in (cancel_path, controller_cancel)):
            raise _JobCancelled("Stopped at a processing boundary")

    def progress(stage, status, detail=None):
        check_cancel()
        writer.progress(stage, status, detail)

    result = None
    try:
        check_cancel()
        from glass.engine.wbpp_gpu import backend_status
        from glass.engine import wbpp_ln_estimator
        status = backend_status()
        _require_independent_backend(status)
        if not hasattr(wbpp_ln_estimator, "estimate_ln_model_gpu"):
            raise GlassAPIError("incomplete_installation", "The independent LN estimator is missing")
        status["module_sha256"] = _hash(Path(status["module_path"]))
        from glass import api as loaded_api
        from glass.engine import wbpp_frame_store as loaded_store, wbpp_job_runtime as loaded_runtime
        status["worker_source_root"] = str(Path(__file__).resolve().parent.parent)
        status["loaded_source_files"] = {
            name: {"path": str(Path(module.__file__).resolve()), "sha256": _hash(Path(module.__file__))}
            for name, module in (("api", loaded_api), ("frame_store", loaded_store), ("job_runtime", loaded_runtime))
        }
        job["actual_backend"] = "cuda"
        progress("backend", "succeeded", status)
        progress("input_provenance", "running")
        _snapshot_inputs(prepared)
        _atomic_json(output / "prepared_request.json", prepared)
        progress("input_provenance", "succeeded", {"frames": len(prepared["manifest"]["frames"]),
                  "prepared_request_sha256": _hash(output / "prepared_request.json")})
        if prepared.get("execution_plan"):
            progress("execution_plan", "succeeded", prepared["execution_plan"])
        result = _execute(prepared, output, progress)
        check_cancel()
        job["result"] = result
        if failed := result.get("failed_groups"):
            job.update(status="partial" if len(failed) < len(result["groups"]) else "failed", phase="complete",
                       error={"code": "group_failed", "message": "One or more POST groups failed"})
        else:
            job.update(status="succeeded", phase="complete")
    except _JobCancelled as error:
        job.update(status="cancelled", error={"code": "cancelled", "message": str(error)})
        cache = getattr(error, "terminal_cache", None)
        if cache is None and result is not None:
            cache = result.get("scheduler", {}).get("cache")
        if cache is not None:
            job["cancellation_cleanup"] = {key: cache[key] for key in (
                "closed", "gpu_live_bytes", "ram_live_bytes", "transient_live_bytes",
                "pinned_bytes", "queued_write_bytes") if key in cache}
        if getattr(error, "runtime_shutdown_error", None) is not None:
            job.update(status="failed", error={"code": "cancellation_cleanup_failed",
                                               "message": "Cancellation could not release all job resources"},
                       runtime_shutdown_error=error.runtime_shutdown_error)
    except Exception as error:
        import traceback
        traceback.print_exc()
        job.update(status="failed", error={"code": getattr(error, "code", "processing_failed"),
                                           "message": str(error)})
        if getattr(error, "runtime_shutdown_error", None) is not None:
            job["runtime_shutdown_error"] = error.runtime_shutdown_error
    writer.write()
    return 0 if job["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(_main())
