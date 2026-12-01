"""One-job FrameStore assembly of the independent WBPP pipeline.

Science consumes versioned handles, never an earlier run or a checkpoint read
back from this run. Checkpoint paths are metadata until the job's final drain.
The legacy runner owns public request validation and dispatch into this module.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import ctypes
from dataclasses import asdict, replace
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from glass.api import GlassAPIError, _atomic_json
from glass.engine.wbpp_frame_store import GPU_ARENA_GRANULARITY, FrameKey, FrameSpec, FrameStore
from glass.engine.wbpp_job_runtime import (
    DeviceProduction, JobRuntime, PROCESS_F32, RAW_F32, RAW_U16, RuntimeBudget, SA_F32, XISF_F32,
    operator_workspace_cap,
    measurement_admission as _measurement_admission,
)
from glass.engine.wbpp_raw_reader import RawFitsReader
from glass.engine.wbpp_npy_input import _header as _npy_header


# The global path uses the proven job-owned SS parameter context. Legacy and
# host measurement entry points retain their existing default route.
_SS_RCR_CONTEXT_ENABLED = True
_SS_RCR_MAX_COUNT = 8192


def _calibration_admission(plan, input_bytes, headroom):
    """Bound the native pool without summing disjoint preparation/target peaks.

    Prepared masters can have both old/new copies while being transformed.
    Target temporaries are created after that preparation returns. Their
    final master ownership and cosmetic maps remain charged in both phases.
    Native pool limits remain enforced; a too-small pool fails explicitly.
    """
    scratch = int(plan["workspace_budget_bytes"])
    masters = int(plan["persistent_prepared_master_bytes"])
    cosmetic = int(plan["cosmetic_persistent_upper_bound_bytes"])
    target = int(plan["target_transient_output_upper_bound_bytes"])
    prepare = int(plan["cosmetic_prepare_peak_extra_bytes"])
    original = scratch + 2 * masters + target + cosmetic + prepare
    if original + input_bytes <= headroom:
        return original, scratch
    tensors = max(2 * masters + cosmetic + prepare, masters + target + cosmetic)
    # Leave transfer/admission granularity headroom rather than saturating the
    # global budget with a suggested native scratch cap.
    scratch = min(scratch, headroom - input_bytes - tensors - 16 * 1024**2)
    if scratch <= 0:
        from glass.engine.wbpp_frame_store import CapacityError
        raise CapacityError("calibration inputs and persistent state exceed global GPU budget")
    return tensors + scratch, scratch


def _available_ram():
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        *[(name, ctypes.c_uint64) for name in (
                            "total", "available", "total_page", "available_page", "total_virtual",
                            "available_virtual", "extended_virtual")]]
        value = MemoryStatus()
        value.length = ctypes.sizeof(value)
        function = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
        function.argtypes, function.restype = [ctypes.POINTER(MemoryStatus)], ctypes.c_int
        if not function(ctypes.byref(value)):
            raise ctypes.WinError(ctypes.get_last_error())
        # Host arrays are charged against commit (RAM + page file), not free
        # physical RAM. With a small page file other processes can leave far
        # less commit than free RAM (13700: 17.5 GB free, 5.5 GB commit), and a
        # RAM tier sized from physical RAM then fails in np.empty.
        return int(min(value.available, value.available_page))
    import psutil
    return int(psutil.virtual_memory().available)


def _require_local_output_volume(output):
    """Allow local fixed Windows volumes without hardcoding a drive letter."""
    if os.name != "nt":
        return
    from ctypes import wintypes
    if len(output.drive) != 2 or output.drive[1] != ":":
        raise GlassAPIError("unsupported_cache_location", "Output must be on a local fixed volume")
    function = ctypes.WinDLL("kernel32", use_last_error=True).GetDriveTypeW
    function.argtypes, function.restype = [wintypes.LPCWSTR], wintypes.UINT
    if function(output.anchor) != 3:  # DRIVE_FIXED; mapped network drives are DRIVE_REMOTE.
        raise GlassAPIError("unsupported_cache_location", "Output must be on a local fixed volume")


def _new_runtime(output, options):
    output = Path(output).resolve()
    _require_local_output_volume(output)
    from glass.engine.wbpp_gpu import _backend
    native = _backend()
    setup = dict(native.prepare_job_cuda_context(device_id=0, required_stack_bytes=1024))
    from glass.engine.wbpp_physical_memory import (
        initial_physical_capacity, startup_safety_bytes, wddm_reservation_cap,
    )
    explicit_limit = options.get("gpu_memory_budget_bytes")
    retry_limit, attempts = explicit_limit, []
    for attempt in range(3):
        # A competing process can allocate between the query and reservation.
        # Retry a failed reservation with a fresh physical query and a smaller
        # cap; never switch to an unbounded allocation context.
        memory = dict(native.device_memory_info(device_id=0))
        physical_free, physical_audit = initial_physical_capacity(memory)
        wddm_res = wddm_reservation_cap(physical_audit) if explicit_limit is None else None
        cap = wddm_res["cap_bytes"] if wddm_res else None
        if explicit_limit is not None or cap is None:
            effective = retry_limit
        else:
            effective = cap if retry_limit is None else min(retry_limit, cap)
        budget = RuntimeBudget.from_capacity(physical_free, _available_ram(),
            gpu_limit=effective, ram_limit=options.get("ram_memory_budget_bytes"),
            safety_bytes=startup_safety_bytes(physical_audit))
        budget = replace(budget, gpu_bytes=budget.gpu_bytes - budget.gpu_bytes % GPU_ARENA_GRANULARITY)
        if options.get("write_queue_bytes") is not None:
            budget = replace(budget, write_queue_bytes=options["write_queue_bytes"])
        record = {
            "physical": physical_audit,
            "wddm_reservation": wddm_res,
            "requested_bytes": budget.gpu_bytes,
        }
        attempts.append(record)
        try:
            store = FrameStore(gpu_budget_bytes=budget.gpu_bytes, ram_budget_bytes=budget.ram_bytes,
                write_queue_bytes=budget.write_queue_bytes, transient_budget_bytes=budget.transient_bytes,
                chunk_bytes=budget.chunk_bytes, temp_root=Path(output) / "cache_spill", device_id=0,
                prefetch_workers=options.get("prefetch_workers", 4), writer_workers=options.get("writer_workers", 2),
                reserve_gpu_arena=True, mover=options.get("mover", False),
                adaptive_transfers=options.get('adaptive_transfers', False),
                hash_payloads=options.get('hash_inputs', False))
        except MemoryError:
            record["status"] = "reservation_failed"
            if attempt == 2:
                raise
            retry_limit = budget.gpu_bytes * 3 // 4
        else:
            record["status"] = "reserved"
            break
    try:
        runtime = JobRuntime(store, output_dir=output,
                             validation_internal_masks=options.get("validation_internal_masks", False),
                             checkpoint_policy=options.get("checkpoint_policy", "all"),
                             checkpoint_stages=options.get("checkpoint_stages", ()))
    except BaseException:
        store.close(cancel=True)
        raise
    return runtime, {"budget": asdict(budget), "cuda_context_setup": setup,
                     "cuda_memory_at_start": memory, "physical_memory_at_start": physical_audit,
                     "gpu_reservation_attempts": attempts}


def _check_snapshot(frame):
    from glass.wbpp_independent import _input_signature
    if frame.get("input_snapshot") is not None:
        path = Path(frame["path"])
        if _input_signature(path) != frame["input_snapshot"]:
            raise GlassAPIError("input_changed", "Input changed after job snapshot: " + str(path))


class _NpyFloatReader:
    """Bounded external NPY decoding, including Float64 and Fortran-order data."""
    def __init__(self, path, shape, dtype, fortran, offset):
        self.path, self.shape, self.dtype = Path(path), shape, np.dtype(dtype)
        self.fortran, self.offset = fortran, offset

    def recommended_chunk_bytes(self, path, budget):
        return max(1, (budget - 64) // 10)

    def transport_workspace_bytes(self, path, offset, nbytes):
        return 8 * nbytes + 64

    def read_bytes_admitted(self, path, offset, nbytes):
        first, end = offset // 4, (offset + nbytes + 3) // 4
        output = np.empty(end - first, np.float32)
        with Path(path).open("rb") as stream:
            if not self.fortran or min(self.shape) == 1:
                stream.seek(self.offset + first * self.dtype.itemsize)
                data = stream.read((end - first) * self.dtype.itemsize)
                if len(data) != (end - first) * self.dtype.itemsize:
                    raise OSError("short external NPY reference read")
                output[:] = np.frombuffer(data, self.dtype)
            else:
                height, width = self.shape
                # A row-major output stripe can cross rows; gather one bounded
                # column segment at a time without mapping a whole plane.
                y0, y1 = first // width, (end + width - 1) // width
                for x in range(width):
                    ys = np.arange(y0, y1, dtype=np.int64)
                    indices = ys * width + x
                    keep = (indices >= first) & (indices < end)
                    if not keep.any():
                        continue
                    lo, hi = int(ys[keep][0]), int(ys[keep][-1]) + 1
                    stream.seek(self.offset + (x * height + lo) * self.dtype.itemsize)
                    data = stream.read((hi - lo) * self.dtype.itemsize)
                    if len(data) != (hi - lo) * self.dtype.itemsize:
                        raise OSError("short external Fortran NPY reference read")
                    output[indices[keep] - first] = np.frombuffer(data, self.dtype)
        return output.view(np.uint8)[offset - first * 4:offset - first * 4 + nbytes].copy()

    read_bytes = read_bytes_admitted


class _XisfViewReader:
    """Calibrated Float32 NPY through the default XISF read boundary.

    Same arithmetic as normalize_xisf_kernel: NaN, infinities, -0 and values at
    or below zero become +0, values above one become one. The result is a clean
    source over the existing file, so it can always be dropped and never writes.
    """
    supports_open_stream = True

    def __init__(self, data_offset):
        self.data_offset = data_offset

    def recommended_chunk_bytes(self, path, budget):
        return max(1, (budget - 64) * 2 // 3) & ~3 or 4

    def transport_workspace_bytes(self, path, offset, nbytes):
        return nbytes // 2 + 64

    def read_bytes_admitted(self, path, offset, nbytes, stream=None):
        first, end = offset & ~3, (offset + nbytes + 3) & ~3
        values = np.empty((end - first) // 4, np.float32)
        target = memoryview(values).cast("B")
        own = stream is None
        stream = Path(path).open("rb", buffering=0) if own else stream
        try:
            stream.seek(self.data_offset + first)
            done = 0
            while done < target.nbytes:
                amount = stream.readinto(target[done:])
                if not amount:
                    raise OSError("short calibrated image read")
                done += amount
        finally:
            target.release()
            if own:
                stream.close()
        values[~(values > 0) | np.isinf(values)] = 0.0
        values[values > 1] = 1.0
        return values.view(np.uint8)[offset - first:offset - first + nbytes]

    read_bytes = read_bytes_admitted


class _Inputs:
    def __init__(self, runtime, prepared):
        self.runtime, self.store = runtime, runtime.store
        self.frames = {frame["id"]: frame for frame in prepared["manifest"]["frames"]}
        self.shapes = {source_id: tuple(group["shape"]) for group in prepared["groups"]
                       for source_id in group["frame_ids"]}
        self.external = prepared.get("external_inputs", [])
        self.hash_inputs = prepared.get('request', {}).get('options', {}).get('hash_inputs', False)
        parameters = prepared["request"].get("wbpp_parameters", {})
        row_order = prepared.get("input_sample_encoding", {}).get("respect_fits_roworder_keyword", False)
        self.readers = {profile: RawFitsReader(profile, store=self.store,
                        reverse_rows=parameters.get("fitsCoordinateConvention") == 2, use_roworder=row_order)
                        for profile in (RAW_F32, RAW_U16, SA_F32)}
        from glass.engine.wbpp_xisf_reader import XisfFrameReader

        self.xisf = XisfFrameReader(prepared["request"]["output_dir"])
        self.handles = {}

    def raw(self, source_id, profile=RAW_F32):
        key = source_id, profile
        if key not in self.handles:
            frame = self.frames[source_id]
            _check_snapshot(frame)
            if frame.get("staged_image"):
                self.handles[key] = self.store.register_source(FrameKey(source_id, "calibrated.input", PROCESS_F32),
                    frame["path"], FrameSpec(tuple(frame["staged_image"]["shape"]), np.float32))
                _check_snapshot(frame)
                return self.handles[key]
            shape = self.shapes[source_id]
            if frame.get("header_summary", {}).get("glass_rgb"):
                shape = (3, *shape)
            spec = FrameSpec(shape, np.uint16 if profile == RAW_U16 else np.float32)
            reader = self.xisf if frame.get("file_format") == "xisf" else self.readers[profile]
            self.handles[key] = self.store.register_source(FrameKey(source_id, "raw", profile),
                frame["path"], spec, reader=reader)
            _check_snapshot(frame)
        return self.handles[key]

    def calibrated_view(self, handle, version):
        """Clean read view of one staged calibrated frame; no device work, no dirty copy."""
        frame = self.frames[handle.key.source_id]
        path = Path(frame["path"])
        with path.open("rb") as stream:
            shape, fortran, dtype = _npy_header(stream, np.lib.format.read_magic(stream))
            offset = stream.tell()
        if fortran or dtype != np.dtype(np.float32) or tuple(shape) != tuple(handle.spec.shape):
            return None
        return self.store.register_source(FrameKey(handle.key.source_id, version, XISF_F32), path,
            FrameSpec(handle.spec.shape, np.float32), reader=_XisfViewReader(offset))

    def external_handle(self, path, source_id, version, star_alignment=False):
        from glass.wbpp_independent import _hash, _input_signature
        path = Path(path).resolve(strict=True)
        expected = next((item for item in self.external if Path(item["path"]).resolve() == path), None)
        before = _input_signature(path)
        if expected is not None:
            _check_snapshot(expected)
        digest = _hash(path) if self.hash_inputs else None
        if before != _input_signature(path) or (self.hash_inputs and expected and expected.get("checksum_optional") != digest):
            raise GlassAPIError("input_changed", "External reference changed: " + str(path))
        if path.suffix.casefold() == ".npy":
            with path.open("rb") as stream:
                shape, fortran, dtype = _npy_header(stream, np.lib.format.read_magic(stream))
                offset = stream.tell()
            if len(shape) != 2 or dtype.kind != "f" or dtype.itemsize > 16:
                raise GlassAPIError("invalid_reference", "NPY reference must be a floating-point plane")
            profile = "explicit-reference-f32"
            reader = None if dtype == np.dtype(np.float32) and not fortran else _NpyFloatReader(path, shape, dtype, fortran, offset)
        elif path.suffix.casefold() == ".xisf":
            from glass.io.xisf_io import read_xisf_image_spec

            shape = read_xisf_image_spec(path, image_index=0).shape
            profile, reader = RAW_F32, self.xisf
        else:
            from astropy.io import fits
            header = fits.getheader(path, ext=0)
            if header.get("NAXIS") != 2:
                raise GlassAPIError("invalid_reference", "External FITS must be monochrome")
            shape = int(header["NAXIS2"]), int(header["NAXIS1"])
            integer_sa = star_alignment and header.get("BITPIX") == 16 and header.get("BZERO") == 32768
            profile = SA_F32 if integer_sa else RAW_F32
            reader = self.readers[profile]
        handle = self.store.register_source(FrameKey(source_id, version, profile), path,
                                            FrameSpec(shape, np.float32), reader=reader)
        if before != _input_signature(path):
            raise GlassAPIError("input_changed", "External reference changed while opening: " + str(path))
        return handle, {"path": str(path), "sha256": digest, **before, "shape": list(shape),
                        "source": "explicit_user_reference"}

    def close(self):
        for reader in self.readers.values():
            reader.close()
        self.xisf.close()

    def master_handle(self, entry, source_id):
        from glass.wbpp_staged import FloatImageReader
        encoding = entry["spec"].get("encoding")
        reader = (self.readers[RAW_F32] if encoding == "fits" else self.xisf if encoding == "xisf"
                  else FloatImageReader(entry["path"], entry["spec"]))
        return self.store.register_source(FrameKey(source_id, "explicit.master", PROCESS_F32), entry["path"],
            FrameSpec(entry["spec"]["shape"], np.float32), reader=reader,
            **({"expected_sha256": entry["sha256"]} if self.hash_inputs and entry.get("sha256") else {}))


class _Context:
    """Globally charged native state; owned tensors can outlive failed close."""
    def __init__(self, runtime, stage, inputs, factory, nbytes, *, track_native_tensors=False,
                 initialization_extra_bytes=0):
        self.native, self.tail, self.closed = None, None, False
        self.reservation = runtime.store.workspace(int(nbytes), label=stage)
        self.lease = self.reservation.__enter__()
        try:
            with ExitStack() as stack:
                if initialization_extra_bytes:
                    # Native construction retires its temporary tensors before
                    # returning. Keep persistent state and the retained output
                    # tail charged for the context's full lifetime only.
                    stack.enter_context(runtime.store.workspace(
                        int(initialization_extra_bytes), label=stage + ":initialization"))
                borrowed = {name: stack.enter_context(runtime.store.acquire_device(handle))
                            for name, handle in inputs.items()}
                mover = bool(getattr(runtime.store, "mover_enabled", False))
                reclaim_fn = getattr(runtime.store, "reclaim_gpu_contiguous", None)
                for attempt in range(3):
                    try:
                        self.native = factory(borrowed)
                        break
                    except MemoryError as error:
                        if (attempt == 2 or reclaim_fn is None
                                or not str(error).startswith("fixed_gpu_arena_exhausted")):
                            raise
                        req_match = re.match(r"fixed_gpu_arena_exhausted: requested=(\d+) ", str(error))
                        largest = max(int(nbytes), int(req_match[1]) if req_match else 0)
                        if mover and not attempt and hasattr(runtime.store, "quiet_uploads"):
                            stack.enter_context(runtime.store.quiet_uploads())
                        reclaim_opts = dict(protected=tuple(inputs.values()), force_one=True)
                        if attempt == 1:
                            reclaim_opts["drain_idle"] = True
                        if not reclaim_fn(largest, **reclaim_opts) and not mover:
                            raise
                if track_native_tensors:
                    tensors = dict(self.native.device_tensors())
                    if set(tensors) != {"quantiles", "offsets"}:
                        raise RuntimeError("SS RCR context must expose both owned LUT tensors")
                    for tensor in tensors.values():
                        self.lease.track(tensor)
        except BaseException:
            primary = sys.exc_info()
            try:
                if track_native_tensors and self.native is not None:
                    self.native.close()
            except BaseException as error:
                primary[1].add_note(f"Context construction cleanup also failed: {type(error).__name__}: {error}")
            finally:
                self.native = None
                self.reservation.__exit__(*primary)
            raise

    def used(self, tensor):
        # A default-stream tail covers prior operations, without retaining all
        # preceding images. Its extra frame is included in context admission.
        self.tail = tensor
        return tensor

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.tail is not None:
                self.lease.track(self.tail)
            self.native.close()
        finally:
            self.tail = None
            self.native = None
            self.reservation.__exit__(None, None, None)


def _close_context(context):
    """Close in a finally block without replacing the scientific exception."""
    primary = sys.exc_info()[1]
    try:
        context.close()
    except BaseException as error:
        if primary is None:
            raise
        primary.add_note(f"Stage context shutdown also failed: {type(error).__name__}: {error}")


@contextmanager
def _frame_provider(store, handles):
    """Borrow an already resident group once, or stream with one input lease."""
    if hasattr(store, 'try_acquire_devices'):
        with store.try_acquire_devices(handles) as resident:
            if resident is not None:
                def provider(index, first_row, rows):
                    return resident[index]
                try:
                    yield provider
                finally:
                    resident = None
                return
    lease = tensor = active = None
    def provider(index, first_row, rows):
        nonlocal lease, tensor, active
        if index != active:
            if lease is not None:
                tensor = None
                lease.__exit__(None, None, None)
            lease = store.acquire_device(handles[index])
            tensor = lease.__enter__()
            active = index
        return tensor
    try:
        yield provider
    finally:
        tensor = None
        if lease is not None:
            lease.__exit__(None, None, None)


def _calibration_options(group, params, *, flat=False):
    controls, binding = group["parameters"], group["calibration"]
    extended = params.get("overscanEnabled", False) or controls.get("optimizeMasterDark", False) or group.get("external_dark_bias_subtracted", False)
    options = {} if flat else dict(
        cosmetic_high=controls["ccData.enabled"] and binding["master_dark"] is not None,
        cosmetic_high_sigma=controls["ccData.highSigma"],
        output_pedestal_mode="auto" if controls["lightOutputPedestalMode"] else "literal",
        output_pedestal_dn=controls["lightOutputPedestal"], auto_pedestal_limit=controls["lightOutputPedestalLimit"])
    if group.get("cfa_pattern"):
        options["cfa_pattern"] = group["cfa_pattern"]
    if group.get("rgb_input"):
        options["channel_axis"] = 0
    if extended:
        options.update(calibrate_bias=True,
            calibrate_dark=not group.get("external_dark_bias_subtracted", False) and (params.get("overscanEnabled", False) or binding["master_bias"] is not None),
            optimize_darks=controls.get("optimizeMasterDark", False), overscan_config=group.get("overscan"),
            dark_optimization_low=params.get("darkOptimizationLow", 3), dark_optimization_window=0)
    return options


def _master_fits_metadata(group):
    kind = group["group_type"]
    header = {"IMAGETYP": "Master " + kind.capitalize(), "ROWORDER": "TOP-DOWN",
              "XBINNING": group["binning"], "YBINNING": group["binning"]}
    if group.get("exposure_s") is not None:
        header["EXPTIME"] = group["exposure_s"]
    if group.get("filter"):
        header["FILTER"] = group["filter"]
    if group.get("cfa_pattern"):
        header["BAYERPAT"] = group["cfa_pattern"]
    if group.get("external_master", {}).get("state") == "bias_subtracted":
        header["CALSTAT"] = "B"
    region = group.get("overscan", {})
    if region.get("overscanEnabled"):
        for coordinate in ("X0", "Y0", "X1", "Y1"):
            header["OSIR0" + coordinate] = region["overscanImage" + coordinate]
        for index, row in enumerate(region["overscanRegions"]):
            if row[0]:
                labels = [f"OS{side}R{index}{coordinate}" for side in "ST" for coordinate in ("X0", "Y0", "X1", "Y1")]
                header.update(zip(labels, row[1:], strict=True))
        if kind == "flat":
            header.update(PREOVSCW=group["size"]["width"], PREOVSCH=group["size"]["height"])
    return header


class _Pipeline:
    def __init__(self, prepared, output, progress, runtime, *, inputs=None):
        self.prepared, self.output, self.progress, self.runtime = prepared, Path(output), progress, runtime
        self.store = runtime.store
        self.request = prepared["request"]
        self.params = self.request["wbpp_parameters"]
        self.inputs = inputs if inputs is not None else _Inputs(runtime, prepared)
        self.masters, self.artifacts = {}, {}
        self.color = None
        if "cfa_color" in prepared:
            from glass.wbpp_independent_color import BayerPlanes
            self.color = BayerPlanes(runtime, prepared["cfa_color"])
        self.contexts = []
        self._ss_rcr_context = None
        self._ss_pending_drafts = []
        self._terminal_image_directory = None
        self.batch_plan = None
        if inputs is not None:
            return
        # Declare the complete raw population once. Background preparation is
        # ranked by real master/light prerequisites across the same task cache.
        self._raw_plan = [self.inputs.raw(i) for kind in ("bias", "dark", "flat", "light")
                          for g in prepared["groups"] if g["group_type"] == kind for i in g["frame_ids"]]
        self.runtime.demand.declare(self._raw_plan)
        self.runtime.demand.needed_next(self._raw_plan)
        if not (getattr(self.store, "mover_enabled", False) and self._raw_plan
                and self._raw_plan[0].key.version == "calibrated.input"):
            self.lookahead(self._raw_plan, 0, window=24)

    def ss_rcr_context(self, anchor):
        """Prepare once from this job's first SS image, retaining only LUTs."""
        if self._ss_rcr_context is not None:
            if self._ss_rcr_context.closed:
                raise RuntimeError("SS RCR context cannot be reused after the SS barrier")
            return self._ss_rcr_context
        from glass.engine.wbpp_gpu import _backend
        native = _backend()
        requirements = dict(native.measurement_rcr_context_requirements(_SS_RCR_MAX_COUNT))
        nbytes = int(requirements["persistent_bytes"]) + int(requirements["setup_temp_device_bytes"])
        started = time.perf_counter()
        context = _Context(self.runtime, "ss.rcr.context", {"anchor": anchor},
            lambda images: native.measurement_prepare_rcr_context(images["anchor"], max_count=_SS_RCR_MAX_COUNT),
            nbytes, track_native_tensors=True)
        self._ss_rcr_context = context
        self.contexts.append(context)
        info = dict(context.native.info())
        self.progress("measurement_rcr_preparation", "succeeded", {
            "scope": "current_job_ss_only", "max_count": _SS_RCR_MAX_COUNT,
            "reserved_device_bytes": nbytes, "preparation_seconds": time.perf_counter() - started,
            "info": {key: info[key] for key in (
                "persistent_bytes", "live_persistent_bytes", "setup_temp_device_bytes",
                "setup_temp_host_bytes", "setup_h2d_bytes", "producer_ready", "device_id",
                "retains_anchor", "compute_stream") if key in info}})
        return context

    def close_ss_rcr_context(self):
        for draft in self._ss_pending_drafts:
            if draft.state == "waiting_rcr_batch":
                draft.cancel()
        self._ss_pending_drafts.clear()
        if self._ss_rcr_context is not None:
            _close_context(self._ss_rcr_context)

    def measure_reference_preview(self, reference, label, *, inherited=False):
        previous = self._ss_rcr_context
        self._ss_rcr_context = None
        try:
            return self.measure(reference, label, inherited=inherited)
        finally:
            try:
                self.close_ss_rcr_context()
            finally:
                self._ss_rcr_context = previous

    def checkpoint(self, handle, directory, name, *, retention="checkpoint"):
        if Path(directory).name == getattr(self, "_terminal_image_directory", None):
            retention = "final"
        return self.runtime.checkpoint(handle, Path(directory) / (name + ".npy"), retention=retention)

    def lookahead(self, handles, index, *, window=8, working_bytes=0):
        if index < len(handles):
            self.runtime.demand.needed_next(handles[index:])
        reserve = max(
            working_bytes,
            getattr(self.runtime.demand, "_workspace_reserve", 0),
            min(17 * 1024**3 // 2, self.store.gpu_budget_bytes // 5),
        )
        return self.runtime.demand.lookahead(handles[:index + window], index, working_bytes=reserve)

    def read_view(self, handle, version):
        from glass.engine.wbpp_measurement_gpu import normalize_xisf_device_gpu
        existing = self.runtime.demand.reader_view(handle, XISF_F32)
        if existing is not None:
            return existing
        if getattr(self.store, "mover_enabled", False) and handle.key.version == "calibrated.input":
            view = self.inputs.calibrated_view(handle, version)
            if view is not None:
                self.runtime.demand.publish_reader_view(handle, XISF_F32, view)
                return view
        handles, _ = self.runtime.produce("xisf_read:" + handle.key.source_id, {"image": handle},
            {"pixels": (FrameKey(handle.key.source_id, version, XISF_F32), FrameSpec(handle.spec.shape, np.float32))},
            lambda images, _: DeviceProduction({"pixels": normalize_xisf_device_gpu(images["image"])}),
            reclaim_output_on_pressure=True)
        view = handles["pixels"]
        self.runtime.demand.publish_reader_view(handle, XISF_F32, view)
        return view

    def calibration_context(self, group, anchor, *, flat=False):
        from glass.engine.wbpp_calibration_extensions import (
            calibration_device_memory_requirements, prepare_calibration_device_context,
        )
        options = _calibration_options(group, self.params, flat=flat)
        masters = {name: self.masters[group["calibration"][name]]
                   for name in ("master_bias", "master_dark", "master_flat")
                   if group["calibration"].get(name) is not None and not (flat and name == "master_flat")}
        dark = masters.get("master_dark")
        dark_channels = dark.spec.shape[0] if dark is not None and len(dark.spec.shape) == 3 else 1
        master_shapes = [item.spec.shape for item in masters.values()]
        if options.get("optimize_darks") and group.get("rgb_input") and dark is not None and dark_channels == 1:
            master_shapes.append((3, *dark.spec.shape[-2:]))
        plan = calibration_device_memory_requirements(anchor.spec.shape,
            prepared_master_shapes=master_shapes,
            cosmetic_channels=dark_channels if options.get("cosmetic_high") else 0)
        from glass.engine.wbpp_job_runtime import operator_gpu_headroom
        size, scratch = _calibration_admission(plan,
            anchor.spec.nbytes + sum(item.spec.nbytes for item in masters.values()),
            operator_gpu_headroom(self.store))
        context = _Context(self.runtime, "calibration_context:" + group["id"], {"anchor": anchor, **masters},
            lambda images: prepare_calibration_device_context(anchor.spec.shape, anchor=images["anchor"],
                workspace_budget_bytes=scratch,
                **{name: images[name] for name in masters}, **options), size)
        self.contexts.append(context)
        return context

    def calibrate(self, source, context, version, output_shape):
        from glass.engine.wbpp_calibration_extensions import calibrate_with_device_context
        def producer(images, transfer):
            if context is None:
                pixels = transfer.clone(images["raw"])
                audit = {"operation": "skip_unneeded_calibration", "reason": "no_matched_masters"}
            else:
                result = calibrate_with_device_context(images["raw"], context.native)
                pixels, audit = result.pixels, result.audit
                context.used(pixels)
            return DeviceProduction({"pixels": pixels}, audit)
        handles, audit = self.runtime.produce("calibrate:" + source.key.source_id, {"raw": source},
            {"pixels": (FrameKey(source.key.source_id, version, PROCESS_F32), FrameSpec(output_shape, np.float32))}, producer,
            # Prepared masters/maps are immutable. Target factors/audits are
            # local, and context.used retains a tail only after success.
            reclaim_output_on_pressure=True)
        return handles["pixels"], audit

    def build_masters(self):
        from glass.engine.wbpp_masters import MasterConfig, build_master_device, master_device_memory_requirements
        for kind in ("bias", "dark", "flat"):
            self.runtime.demand.enter_phase("master:" + kind)
            for group in self.prepared["groups"]:
                if group["group_type"] != kind:
                    continue
                stage = "master_" + group["id"]
                directory = self.output / stage
                self.progress(stage, "running")
                metadata = ({"fits_metadata": _master_fits_metadata(group)}
                            if self.request.get("processing", {}).get("mode") == "multi_group" else {})
                if group.get("external_master"):
                    entry = group["external_master"]
                    handle = self.inputs.master_handle(entry, group["id"])
                    artifact = self.checkpoint(handle, directory, "pixels", retention="final")
                    self.masters[group["id"]] = handle
                    self.artifacts[group["id"]] = {"pixels": artifact, "import": entry, **metadata}
                    self.progress(stage, "succeeded", {"operation": "import_explicit_master", "input": entry, "files": self.artifacts[group["id"]]})
                    continue
                sources = [self.inputs.raw(source_id) for source_id in group["frame_ids"]]
                extended = kind == "flat" and (self.params.get("overscanEnabled", False)
                    or group["parameters"].get("optimizeMasterDark", False) or group.get("external_dark_bias_subtracted", False))
                shape = tuple(group.get("output_shape", group["shape"]) if extended else group["shape"])
                if extended:
                    context = self.calibration_context(group, sources[0], flat=True)
                    calibrated = []
                    try:
                        for index, source in enumerate(sources):
                            self.lookahead(sources, index + 1)
                            handle, _ = self.calibrate(source, context, "flat.calibrated.process", shape)
                            calibrated.append(handle)
                            self.runtime.discard(source)
                    finally:
                        _close_context(context)
                    sources = calibrated
                config = MasterConfig(**group["master_config"])
                plan = master_device_memory_requirements(len(sources), shape, config=config, frame_type=kind,
                                                          tile_rows=self.request["options"]["tile_rows"])
                self.runtime.demand.reserve_working_set(plan["workspace_budget_bytes"] + plan["large_scale_extra_upper_bound_bytes"]
                                                       + 4 * FrameSpec(shape, np.float32).nbytes)
                from glass.engine.wbpp_job_runtime import operator_gpu_headroom
                operator_bytes = plan['workspace_budget_bytes'] + plan['large_scale_extra_upper_bound_bytes'] + 4*FrameSpec(shape,np.float32).nbytes
                if (self.request.get('options', {}).get('adaptive_transfers', False)
                        and getattr(self.store, 'mover_enabled', False) and hasattr(self.store, 'set_wanted')
                        and sum(h.spec.nbytes for h in sources) + operator_bytes <= operator_gpu_headroom(self.store)):
                    # This operator actually consumes the complete group, not
                    # eight loop iterations. Let the existing mover prepare it
                    # concurrently, still enforcing every byte of headroom.
                    self.runtime.demand.needed_next(sources)
                    self.store.set_wanted(sources)
                    self.progress('master_current_group_inputs', 'succeeded', {
                        'group_id':group['id'], 'source_ids':list(group['frame_ids']),
                        'input_bytes':sum(h.spec.nbytes for h in sources), 'operator_bytes':operator_bytes})
                else:
                    self.lookahead(sources, 0)
                inputs = {"anchor": sources[0]}
                if not extended:
                    inputs.update({name: self.masters[group["calibration"][name]]
                        for name in ("master_bias", "master_dark") if group["calibration"].get(name) is not None})
                specs = {name: (FrameKey(group["id"], "master." + name, PROCESS_F32),
                               FrameSpec(shape, np.float32 if name == "pixels" else np.uint32))
                         for name in ("pixels", "coverage", "rejection_low", "rejection_high")}
                def producer(images, _):
                    with _frame_provider(self.store, sources) as provider:
                        result = build_master_device(provider, frame_type=kind, config=config,
                            master_bias=images.get("master_bias"), master_dark=images.get("master_dark"),
                            precalibrated=extended, anchor=images["anchor"], frame_count=len(sources), shape=shape,
                            tile_rows=plan["tile_rows"])
                    try:
                        return DeviceProduction({name: getattr(result, name) for name in specs}, result.audit)
                    finally:
                        result.workspace.close()
                handles, audit = self.runtime.produce(stage, inputs, specs, producer,
                    scratch_bytes=plan["workspace_budget_bytes"] + plan["large_scale_extra_upper_bound_bytes"],
                    reclaim_output_on_pressure=True)
                names = ("pixels", "coverage", "rejection_low", "rejection_high") if self.params.get("generateRejectionMaps", True) else ("pixels", "coverage")
                files = {name: self.checkpoint(handles[name], directory, name, retention="final") for name in names}
                self.masters[group["id"]], self.artifacts[group["id"]] = handles["pixels"], {**files, **metadata}
                for name, handle in handles.items():
                    if name != "pixels":
                        self.runtime.discard(handle)
                for source in sources:
                    self.runtime.discard(source)
                self.progress(stage, "succeeded", {"files": files, "audit": audit})

    def _measurement_plan(self, source, *, ic, inherited, metadata, pedestal):
        from glass.engine.wbpp_measurement_gpu import (
            config_from_wbpp, measurement_pipeline_workspace_estimate,
        )
        config = config_from_wbpp(self.params, pedestal_dn=pedestal)
        # SS scientific fields reuse validated prior IC metadata. Additional
        # IC/noise/background statistics on the post-CC pixels are diagnostics.
        full_statistics = bool(ic or not inherited or metadata is None)
        from glass.engine.wbpp_job_runtime import operator_payload_budget
        plan = measurement_pipeline_workspace_estimate(source.spec.shape, context="ic" if ic else "ss",
            parameters=config, input_is_xisf=False, include_statistics_diagnostics=full_statistics)
        payload = operator_payload_budget(self.store, int(plan["maximum_fits_for_admission"]), 32768 * 16)
        plan = measurement_pipeline_workspace_estimate(source.spec.shape, context="ic" if ic else "ss",
            parameters=config, input_is_xisf=False, psf_workspace_bytes=payload,
            include_statistics_diagnostics=full_statistics)
        rcr = self.ss_rcr_context(source) if not ic and _SS_RCR_CONTEXT_ENABLED else None
        if rcr is not None:
            limits = dict(plan["workspace_limits"])
            triplet_cap = max(4 * 1024**2, (143 + 64) * int(plan["maximum_fits_for_admission"]) + 360)
            limits["summary"] = max(int(limits["summary"]), triplet_cap)
            plan = {**plan, "workspace_limits": limits,
                    "reserve_bytes": max(int(plan["reserve_bytes"]),
                        limits["summary"] + int(plan.get("normalization_output_bytes", 0)))}
        from glass.engine.wbpp_job_runtime import operator_gpu_headroom
        plan = _measurement_admission(plan, source.spec.nbytes, operator_gpu_headroom(self.store))
        return config, plan, full_statistics, rcr

    def measure(self, source, source_id, *, ic=False, inherited=True, metadata=None, pedestal=0, defer_rcr=False,
                prepare_psf=False, include_catalogs=False):
        from glass.engine.wbpp_measurement_gpu import (
            measure_ic_frame_device_gpu, measure_calibrated_frame_device_gpu,
            prepare_calibrated_frame_device_gpu, prepare_fixed_psf_measurement_device_gpu,
        )
        config, plan, full_statistics, rcr = self._measurement_plan(source,
            ic=ic, inherited=inherited, metadata=metadata, pedestal=pedestal)
        def producer(images, _):
            if ic:
                measure_ic = prepare_fixed_psf_measurement_device_gpu if prepare_psf else measure_ic_frame_device_gpu
                value = measure_ic(images["image"], source_id, parameters=config,
                    workspace_limits=plan["workspace_limits"], include_catalogs=include_catalogs,
                    **({"ic": True} if prepare_psf else {}))
            else:
                measure_ss = (prepare_fixed_psf_measurement_device_gpu if prepare_psf else
                    prepare_calibrated_frame_device_gpu if defer_rcr else measure_calibrated_frame_device_gpu)
                value = measure_ss(images["image"], source_id, parameters=config,
                    include_catalogs=include_catalogs,
                    inherited_ic_metadata=inherited, inherited_metadata=metadata, input_is_xisf=False,
                    include_statistics_diagnostics=full_statistics,
                    workspace_limits=plan["workspace_limits"],
                    **({"rcr_context": rcr.native} if rcr is not None else {}))
                if not prepare_psf:
                    assembled = value.assembled if defer_rcr else value
                    assembled["audit"]["input_reader_normalization"] = "xisf_default_cuda_cached_view"
            return DeviceProduction({}, value)
        _, value = self.runtime.produce(("ic_detect:" if ic and prepare_psf else "ss_detect:" if prepare_psf else
            "ic_measure:" if ic else "measure_prepare:" if defer_rcr else "measure:") + source_id,
            {"image": source}, {}, producer, scratch_bytes=plan["reserve_bytes"], reclaim_output_on_pressure=True)
        return value

    def _prepare_measurements(self, source_ids, handles, *, ic, inherited, metadata, pedestals, include_catalogs):
        from glass.engine.wbpp_measurement_gpu import MeasurementError, prepare_fixed_psf_measurement_device_gpu
        from glass.engine import wbpp_compute_cohort
        drafts, outcomes = {}, {}
        if not wbpp_compute_cohort.supported():
            for i, (sid, handle) in enumerate(zip(source_ids, handles, strict=True)):
                try:
                    drafts[i] = self.measure(handle, sid, ic=ic, inherited=inherited, metadata=metadata[i],
                        pedestal=pedestals[i], prepare_psf=True, include_catalogs=include_catalogs)
                except MeasurementError as error:
                    error.__traceback__ = error.__context__ = error.__cause__ = None
                    outcomes[i] = error
            return drafts, outcomes
        plans = [self._measurement_plan(handle, ic=ic, inherited=inherited, metadata=metadata[i],
                 pedestal=pedestals[i]) for i, handle in enumerate(handles)]
        # This producer stops before PSF fitting and scalar summaries. Preserve
        # their original limits in the CPU draft without reserving unused work.
        costs = [max(plan["workspace_limits"]["statistics"], plan["workspace_limits"]["detector"])
                 + int(plan.get("normalization_output_bytes", 0)) for _, plan, _, _ in plans]

        def worker(i, image):
            config, plan, full_statistics, rcr = plans[i]
            options = dict(parameters=config, workspace_limits=plan["workspace_limits"], include_catalogs=include_catalogs)
            if not ic:
                options.update(inherited_ic_metadata=inherited, inherited_metadata=metadata[i], input_is_xisf=False,
                    include_statistics_diagnostics=full_statistics)
                if rcr is not None:options["rcr_context"] = rcr.native
            return prepare_fixed_psf_measurement_device_gpu(image, source_ids[i], ic=ic, **options)

        rows = wbpp_compute_cohort.run(self.runtime, handles, costs, worker,
            stage=("ic" if ic else "ss") + "_parallel_prepare", progress=self.progress,
            scientific_errors=(MeasurementError,))
        for i, value in enumerate(rows):
            if isinstance(value, MeasurementError):outcomes[i] = value
            else:drafts[i] = value
        return drafts, outcomes

    def measurements_cohort(self, source_ids, handles, *, ic=False, inherited=True, metadata=None,
                            pedestals=None, defer_rcr=False, include_catalogs=False):
        """Original detection/statistics, admitted cross-frame PSFs, original summaries."""
        from glass.engine import wbpp_psf
        from glass.engine.wbpp_measurement_gpu import MeasurementError
        from glass.engine.wbpp_job_runtime import operator_payload_budget, operator_gpu_headroom
        from glass.engine.wbpp_frame_store import CapacityError
        if not handles or len(source_ids) != len(handles):
            raise ValueError("measurement cohorts require aligned nonempty frames")
        metadata = [None] * len(handles) if metadata is None else list(metadata)
        pedestals = [0] * len(handles) if pedestals is None else list(pedestals)
        if len(metadata) != len(handles) or len(pedestals) != len(handles):
            raise ValueError("measurement cohort metadata must align with frames")
        if not ic and (not inherited or any(row is None for row in metadata)):
            raise ValueError("SS measurement cohorts require independent prior IC metadata for every frame")
        drafts, outcomes = {}, {}
        try:
            drafts, outcomes = self._prepare_measurements(source_ids, handles, ic=ic, inherited=inherited,
                metadata=metadata, pedestals=pedestals, include_catalogs=include_catalogs)
            pending, cursor = list(drafts), 0
            demand = getattr(self.runtime, "demand", None)
            if demand is not None and pending:
                demand.needed_next([handles[i] for i in pending])
            while cursor < len(pending):
                width = min(64, len(pending)-cursor)
                while True:
                    indices = pending[cursor:cursor+width]
                    options = drafts[indices[0]].psf_options
                    if any(drafts[i].psf_options != options for i in indices):
                        raise ValueError("measurement fitting cohorts require identical scientific fit controls")
                    total = sum(len(drafts[i].catalog) for i in indices)
                    payload = operator_payload_budget(self.store, total, 32768*16)
                    plan = wbpp_psf.fixed_psf_cohort_workspace_estimate([len(drafts[i].catalog) for i in indices],
                        workspace_bytes=payload, reject_duplicates=options.get("reject_duplicates", True))
                    if width > 1 and plan["suggested_limit_bytes"]+sum(handles[i].spec.nbytes for i in indices) > operator_gpu_headroom(self.store):
                        width = max(1, width//2)
                        continue
                    if width == 1:
                        i = indices[0]
                        single_plan = wbpp_psf.psf_workspace_estimate(handles[i].spec.shape, len(drafts[i].catalog),
                            workspace_bytes=payload)
                        def fit(images, _):
                            result = wbpp_psf.fit_psf_catalog_gpu(images["frame0"], drafts[i].catalog, **options,
                                workspace_bytes=single_plan["candidate_workspace_limit_bytes"],
                                workspace_limit_bytes=single_plan["suggested_limit_bytes"])
                            return DeviceProduction({}, {"results": [result], "device_workspace": result["device_workspace"],
                                "device_scheduling": {"route": "original_single_frame", "frame_count": 1}})
                        scratch = single_plan["suggested_limit_bytes"]
                    else:
                        def fit(images, _):
                            packet = wbpp_psf.fit_psf_catalog_cohort_gpu([images["frame"+str(j)] for j in range(width)],
                                [drafts[i].catalog for i in indices], **options,
                                workspace_bytes=plan["candidate_workspace_limit_bytes"],
                                workspace_limit_bytes=plan["suggested_limit_bytes"])
                            return DeviceProduction({}, packet)
                        scratch = plan["suggested_limit_bytes"]
                    try:
                        _, packet = self.runtime.produce(("ic" if ic else "ss")+"_psf_cohort:"+source_ids[indices[0]],
                            {"frame"+str(j): handles[i] for j,i in enumerate(indices)}, {}, fit, scratch_bytes=scratch, reclaim_output_on_pressure=True)
                        break
                    except (CapacityError, wbpp_psf.SAPsfWorkspaceError) as error:
                        if width == 1 or isinstance(error, wbpp_psf.SAPsfWorkspaceError) and error.code != "fixed_psf_cohort_workspace_budget_exceeded":
                            raise
                        error.__traceback__ = error.__context__ = error.__cause__ = None
                        width = max(1, width//2)
                self.progress(("ic" if ic else "ss")+"_psf_cohort", "succeeded", {
                    "source_ids": [source_ids[i] for i in indices], "device_workspace": packet["device_workspace"],
                    "device_scheduling": packet["device_scheduling"]})
                for j, i in enumerate(indices):
                    draft, psfs = drafts[i], packet["results"][j]
                    rcr = self.ss_rcr_context(handles[i]) if not ic and _SS_RCR_CONTEXT_ENABLED else None
                    record = (None if width == 1 else {"scope": "shared_fixed_psf_cohort", "frame_index": j,
                        "source_ids": [source_ids[k] for k in indices]})
                    limits = draft.data["workspaces"]["summary"]
                    def finish(images, _):
                        value = draft.finalize(images["image"], psfs, shared_psf_record=record,
                            rcr_context=rcr.native if rcr is not None else None, defer_rcr=defer_rcr)
                        if not ic:
                            assembled = value.assembled if defer_rcr else value
                            assembled["audit"]["input_reader_normalization"] = "xisf_default_cuda_cached_view"
                        return DeviceProduction({}, value)
                    try:
                        _, outcomes[i] = self.runtime.produce(("ic" if ic else "ss")+"_summarize:"+source_ids[i],
                            {"image": handles[i]}, {}, finish, scratch_bytes=limits.get("workspace_limit_bytes", 0), reclaim_output_on_pressure=True)
                    except MeasurementError as error:
                        error.__traceback__ = error.__context__ = error.__cause__ = None
                        outcomes[i] = error
                    if demand is not None:
                        demand.set_next_use(handles[i], (demand.phase << 32) + len(handles) + i)
                cursor += width
            return [outcomes[i] for i in range(len(handles))]
        finally:
            for draft in drafts.values():
                if draft.state == "waiting_psf":
                    draft.cancel()

    def finalize_ss_batch(self, pending, read_handles):
        from glass.engine.wbpp_measurement_gpu import (
            finalize_calibrated_batch_device_gpu, rcr_batch_workspace_limit_gpu)
        drafts = [draft for _, draft in pending]
        context = self._ss_rcr_context
        limit = rcr_batch_workspace_limit_gpu(context.native, drafts)
        def producer(images, _):
            outcomes, workspace = finalize_calibrated_batch_device_gpu(images["anchor"], drafts,
                rcr_context=context.native, workspace_limit_bytes=limit)
            return DeviceProduction({}, (outcomes, workspace))
        self.progress("measurement_rcr_batch", "running", {"frames": len(pending), "workspace_limit_bytes": limit})
        try:
            _, result = self.runtime.produce("measurement_rcr_batch",
                {"anchor": read_handles[pending[0][0]]}, {}, producer, scratch_bytes=limit)
        except BaseException as error:
            self.progress("measurement_rcr_batch", "failed", {"error": str(error)})
            raise
        finally:
            for draft in drafts:
                if draft.state == "waiting_rcr_batch":
                    draft.cancel()
        self.progress("measurement_rcr_batch", "succeeded", {"frames": len(pending), "workspace": result[1]})
        return result[0]

    def close_contexts(self):
        for draft in self._ss_pending_drafts:
            if draft.state == "waiting_rcr_batch":
                draft.cancel()
        self._ss_pending_drafts.clear()
        primary = None
        for context in reversed(self.contexts):
            try:
                context.close()
            except BaseException as error:
                if primary is None:
                    primary = error
                else:
                    primary.add_note(f"Additional context shutdown failed: {type(error).__name__}: {error}")
        if primary is not None:
            raise primary

    def lps_context(self, calibrated, audits):
        from glass.engine.wbpp_final_integration import integrate_store_gpu
        from glass.engine.wbpp_linear_pattern import query_device_context_memory, prepare_device_context
        from glass.wbpp_independent_integration import integration_settings
        from glass.wbpp_independent_integration_store import integration_result_document
        stage = "linear_pattern_reference"
        self.progress(stage, "running")
        ids = list(calibrated)
        settings = integration_settings(self.params)
        settings.update(combination="average", minWeight=0, evaluateSNR=False, generateRejectionMaps=False)
        reference = integrate_store_gpu(self.store, list(calibrated.values()), [None] * len(ids), [1.] * len(ids),
            output_key=FrameKey(self.prepared.get("lps_scope", "lights|lps"), "reference.process", PROCESS_F32), source_ids=ids,
            wbpp_parameters=settings, normalization="additive_with_scaling", weight_mode="DontCare",
            subtract_pedestals=True, pedestals_dn16=[audits[x].get("output_pedestal_dn", 0) for x in ids],
            return_rejection_masks=False, preserve_validation_masks=self.runtime.validation_internal_masks,
            tile_rows=self.request["options"]["tile_rows"])
        self.runtime.observe_internal_masks(stage, reference.mask_handles)
        for handle in reference.mask_handles.values():
            self.runtime.discard(handle)
        files = {name: self.checkpoint(handle, self.output / stage, "master" if name == "pixels" else name)
                 for name, handle in reference.outputs.items()}
        document = integration_result_document(reference, files, ids, [None] * len(ids), [1.] * len(ids),
            weight_mode="DontCare", reference_mode=False, return_rejection_masks=False)
        self.runtime.defer_json(self.output / stage / "result.json", document)
        options = {"mode": self.params.get("linearPatternSubtractionMode", 1),
                   "rejection_limit": self.params.get("linearPatternSubtractionRejectionLimit", 5)}
        with self.store.acquire_device(reference.pixel_handle) as image:
            plan = query_device_context_memory(image, **options)
        del image
        size = plan["persistent_upper_bound_bytes"] + plan["output_bytes"]
        initialization_extra = max(0, plan["initialization_peak_workspace_bytes"]
                                   - plan["persistent_upper_bound_bytes"])
        context = _Context(self.runtime, "lps.context", {"reference": reference.pixel_handle},
                           lambda images: prepare_device_context(images["reference"], **options), size,
                           initialization_extra_bytes=initialization_extra)
        self.contexts.append(context)
        self.progress(stage, "succeeded", {"integration": reference.audit,
            "detection": context.native.defects.audit, "outputs": files, "context_budget": plan})
        for handle in reference.outputs.values():
            self.runtime.discard(handle)
        return context

    def cc_context(self, anchor, template_id, *, allow_defer=False):
        from glass.engine.wbpp_cosmetic_template import query_device_context_memory, prepare_device_context
        config = self.request["process_templates"][template_id]["parameters"]
        inputs = {"anchor": anchor}
        if config.get("useMasterDark", False) and (config.get("hotDarkCheck", False) or config.get("coldDarkCheck", False)):
            handle, provenance = self.inputs.external_handle(config["masterDarkPath"],
                "external_cc_dark", "cc.master.decode")
            inputs["master_dark"] = handle
            self.progress("cosmetic_template_master", "succeeded", provenance)
        with ExitStack() as stack:
            images = {name: stack.enter_context(self.store.acquire_device(handle)) for name, handle in inputs.items()}
            plan = query_device_context_memory(images["anchor"], config, images.get("master_dark"))
        del images
        size = plan["persistent_upper_bound_bytes"] + plan["output_bytes"]
        initialization_extra = max(0, plan["peak_construction_upper_bound_bytes"]
                                   - plan["persistent_upper_bound_bytes"])
        if allow_defer:
            from glass.engine.wbpp_job_runtime import operator_gpu_headroom
            # Construction inputs plus the following CC output/read version
            # must fit while LPS is still resident. Cached frames may yield.
            required = size + initialization_extra + sum(h.spec.nbytes for h in inputs.values()) + 2 * plan["output_bytes"]
            if required > operator_gpu_headroom(self.store):
                return None
        context = _Context(self.runtime, "cc.context", inputs,
            lambda images: prepare_device_context(images["anchor"], config, images.get("master_dark")),
            size, initialization_extra_bytes=initialization_extra)
        self.contexts.append(context)
        if "master_dark" in inputs:
            self.runtime.discard(inputs["master_dark"])
        return context

    def postprocess(self, source_id, handle, context, *, cosmetic=False):
        stage = "cosmetic_template" if cosmetic else "linear_pattern"
        version = "post_cc.process" if cosmetic else "lps.process"
        directory = self.output / ("cosmetic_corrected" if cosmetic else "linear_pattern_corrected")
        self.progress(stage + ":" + source_id, "running")
        def producer(images, _):
            result = context.native.process(images["image"]) if cosmetic else context.native.apply_device(images["image"])
            context.used(result.pixels)
            return DeviceProduction({"pixels": result.pixels}, result.audit)
        outputs, audit = self.runtime.produce(stage + ":" + source_id, {"image": handle},
            {"pixels": (FrameKey(source_id, version, PROCESS_F32), FrameSpec(handle.spec.shape, np.float32))}, producer,
            reclaim_output_on_pressure=True)
        result = outputs["pixels"]
        # The replacement owns its computation dependency. The previous
        # version has no later image consumers after the shared LPS reference;
        # any requested asynchronous checkpoint retains its own storage pin.
        self.runtime.discard(handle)
        artifact = self.checkpoint(result, directory, source_id)
        self.progress(stage + ":" + source_id, "succeeded", {"output": artifact, "audit": audit,
                       "inherited_properties": ["IC_signal_noise", "PEDESTAL"]})
        self.runtime.discard(handle)
        return result, artifact["path"]

    def lights(self, *, prepare_only=False, prepared_frames=None, defer_registration=False, keep_masters=False,
               defer_selection=False):
        from glass.engine.wbpp_frame_selection import screen_degenerate_frames
        from glass.engine.wbpp_measurement_gpu import MeasurementError
        from glass.wbpp_frame_isolation import measurement_exclusion
        from glass.wbpp_independent import _invalid_descriptor_fields, _json_value, _stage_only_result
        group = self.prepared["light_groups"][0]
        processing = self.request.get("processing", {})
        mode = processing.get("mode", "raw")
        stop = processing.get("stop_after")
        calibration_only = mode == "calibrate_only" or stop == "calibration"
        reloaded = mode == "post_calibrated" or prepared_frames is not None
        post = self.prepared.get("post_groups", [group])[0]
        controls = group["parameters"]
        fast = post.get("parameters", {}).get("fastIntegrationData.enabled", False)
        if fast and self.params.get("integrate", True) and prepared_frames is None:
            raise GlassAPIError("unsupported_store_stage", "FastIntegration is not connected to the global FrameStore")
        registration = self.params.get("imageRegistration", True) and not fast
        normalization = self.params.get("localNormalization", True) and not fast
        integration = self.params.get("integrate", True)
        template = controls.get("ccData.CCTemplate") if prepared_frames is None else None
        lps_enabled = self.params.get("linearPatternSubtraction", False) and prepared_frames is None
        if calibration_only:
            self._terminal_image_directory = "calibrated"
        elif not integration or stop in ("registration", "local_normalization"):
            keep_pre = prepare_only and self.prepared.get("retain_pre_images", False)
            self._terminal_image_directory = ("registered" if registration and not keep_pre else
                "cosmetic_corrected" if template else "linear_pattern_corrected" if lps_enabled else "calibrated")
        self.runtime.demand.enter_phase("light_calibration")
        postprocessing = bool(lps_enabled or template)
        color = getattr(self, "color", None)
        inherited = color is None and group["calibration_required"] and self.params.get("subframeWeightingEnabled", True)
        if prepared_frames is not None:
            inherited = bool(prepared_frames["ic"])
        elif reloaded and color is None:
            inherited = any(self.inputs.frames[sid].get("staged_ic") for sid in group["frame_ids"])
        decision = self.request.get("decisions", {}).get("registration_reference", {})
        cached = decision.get("by_group", {}).get(post["id"], decision)
        reused = (self.params.get("reuseLastReferenceFrames", False) and cached.get("valid", True)
                  and bool(cached.get("source_id") or cached.get("path")))
        measurement = not prepare_only and (self.params.get("subframeWeightingEnabled", True)
            and (self.params.get("subframesWeightsMethod", 0) == 4 or integration)
            or (self.params.get("imageRegistration", True) or fast and integration)
            and self.params.get("bestFrameReferenceMethod", 1) != 0 and not reused
            or self.params.get("localNormalization", True) or self.params.get("frameSelectionEnabled", False)
            or stop == "frame_selection")
        ids = group["frame_ids"]
        raw = [self.inputs.raw(source_id) for source_id in ids] if prepared_frames is None else [
            prepared_frames["calibrated"][source_id] for source_id in ids]
        shape = tuple(group.get("output_shape", group["shape"]))
        context = None
        directory = self.output / "calibrated"
        directory.mkdir()
        calibrated, paths, read_handles, audits, measured, ic = {}, {}, {}, {}, {}, {}
        if prepared_frames is not None:
            ic = dict(prepared_frames["ic"])
            if color:
                color.handles.update(prepared_frames["color_handles"])
                color.paths.update(prepared_frames["color_paths"])
                color.mosaics.update(prepared_frames["mosaics"])
        elif reloaded:
            ic = {sid: self.inputs.frames[sid]["staged_ic"] for sid in ids if self.inputs.frames[sid].get("staged_ic") is not None}
        frame_exclusions = list((prepared_frames or {}).get("frame_exclusions",
                                self.prepared.get("producer_frame_exclusions", [])))
        failures = [row["source_id"] for row in frame_exclusions]
        pending_ss = []
        pending_fixed_ss = []
        pending_deferred_ss = []
        pending_rolling_ic = []
        lps = cc = None
        defer_postprocessing = False
        defer_ic = False
        from glass.engine import wbpp_psf
        fixed_cohorts = bool(getattr(wbpp_psf._backend(), "cuda_fixed_psf_cohort", False))
        separate_ic = inherited and (postprocessing or not measurement or reloaded)
        per_frame = bool(self.request.get("options", {}).get("per_frame", False))
        heterogeneous = prepared_frames is not None and len({handle.spec.shape for handle in raw}) > 1
        if self.request.get("options", {}).get("adaptive_batches", False) and len(shape) == 2:
            from glass.engine.wbpp_adaptive_batches import plan_batches
            from glass.engine.wbpp_star_detector import detector_workspace_estimate
            self.batch_plan = plan_batches(self.store, shape, len(ids),
                detector_bytes=detector_workspace_estimate(shape)['suggested_limit_bytes'])
            self.progress("adaptive_batches", "succeeded", self.batch_plan.audit())
            # The small resident path does not impose a population barrier on
            # large jobs. Their calibration/measurement release stays R20.
            if self.batch_plan.resident_measurements:
                per_frame = False
        if heterogeneous:
            per_frame = True
        cohort_ic = fixed_cohorts and separate_ic and not reloaded and not per_frame
        cohort_ss = fixed_cohorts and separate_ic and measurement and not per_frame
        rolling = bool(fixed_cohorts and per_frame and not heterogeneous and self.batch_plan is not None
            and self.request.get('options', {}).get('rolling_measurements', False)
            and self.batch_plan.measurement_window > 1)
        rolling_ic = rolling and not reloaded and (inherited if calibration_only else separate_ic)
        rolling_ss = rolling and separate_ic and measurement
        cohort_ss = cohort_ss or rolling_ss
        if reloaded and len(ic) != len(ids):
            cohort_ss = False
            rolling_ss = False

        def record_measurement(source_id, row, deferred):
            self.runtime.consumer_complete(read_handles[source_id], "ss")
            if deferred:
                pending_ss.append((source_id, row))
                self._ss_pending_drafts.append(row)
                measured[source_id] = {"ss": {}, "ic": {}, "audit": {}}
                self.progress("measure:" + source_id, "running", {
                    "computation": "statistics_detection_psf_and_scalar_work_done", "waiting": "group_rcr_batch"})
                return
            measured[source_id] = row
            invalid = _invalid_descriptor_fields(row["ss"])
            if invalid:
                raise MeasurementError("Invalid WBPP descriptors: " + ", ".join(invalid))
            _atomic_json(directory / (source_id + "_measurement.json"), _json_value(row))
            self.progress("measure:" + source_id, "succeeded", {"audit": row["audit"]})

        def failed_measurement(source_id, error, stage="ss_measurement"):
            exclusion = measurement_exclusion(source_id, error, stage)
            if source_id not in failures:
                failures.append(source_id)
                frame_exclusions.append(exclusion)
            measured.setdefault(source_id, {"ss": {}, "ic": {}, "audit": {}})
            measured[source_id].update(failed=True, error=str(error))
            if stage == "ic_measurement":
                _atomic_json(directory / (source_id + "_ic_error.json"), exclusion)
            else:
                _atomic_json(directory / (source_id + "_measurement.json"), _json_value(measured[source_id]))
            self.progress(("ic_measure:" if stage == "ic_measurement" else "measure:") + source_id,
                "failed", {"error": str(error), "code": exclusion["code"], "exclusion": exclusion})
            error.__traceback__ = error.__context__ = error.__cause__ = None

        def flush_fixed_ss():
            if not pending_fixed_ss:
                return
            batch = list(pending_fixed_ss)
            pending_fixed_ss.clear()
            first = read_handles[batch[0]]
            rcr = self.ss_rcr_context(first) if _SS_RCR_CONTEXT_ENABLED else None
            deferred = rcr is not None and hasattr(rcr.native, 'summarize_batch')
            rows = self.measurements_cohort(batch, [read_handles[sid] for sid in batch],
                metadata=[ic[sid] for sid in batch],
                pedestals=[audits[sid].get('output_pedestal_dn', 0) for sid in batch], defer_rcr=deferred)
            for sid, row in zip(batch, rows, strict=True):
                try:
                    if isinstance(row, MeasurementError):
                        self.runtime.consumer_complete(read_handles[sid], 'ss')
                        raise row
                    record_measurement(sid, row, deferred)
                except MeasurementError as error:
                    failed_measurement(sid, error)
            if rolling_ss:
                self.progress('ss_rolling_window', 'succeeded', {'source_ids':batch,
                    'whole_group_scalar_finalization':deferred})

        def flush_rolling_ic():
            if not pending_rolling_ic:
                return
            batch = list(pending_rolling_ic)
            pending_rolling_ic.clear()
            handles = [calibrated[sid] if not calibration_only or postprocessing
                       else self.read_view(calibrated[sid], 'ic.boundary.read') for sid in batch]
            try:
                rows = self.measurements_cohort(batch, handles, ic=True,
                    pedestals=[audits[sid].get('output_pedestal_dn', 0) for sid in batch])
                for sid, row in zip(batch, rows, strict=True):
                    if isinstance(row, MeasurementError):
                        failed_measurement(sid, row, 'ic_measurement')
                    else:
                        ic[sid] = row
                        _atomic_json(directory / (sid + '_ic_measurement.json'), _json_value(row))
            finally:
                if calibration_only:
                    for sid, view in zip(batch, handles, strict=True):
                        if view is not calibrated[sid]:
                            self.runtime.discard(view)
                        self.runtime.discard(calibrated[sid])
            self.progress('ic_rolling_window', 'succeeded', {'source_ids':batch})
            if not calibration_only and not lps_enabled:
                for sid in batch:
                    finish_frame(sid)

        def finish_frame(source_id):
            nonlocal cc, defer_postprocessing
            if source_id in failures:
                return
            handle = calibrated[source_id]
            if lps is not None:
                handle, paths[source_id] = self.postprocess(source_id, handle, lps)
                calibrated[source_id] = handle
                if defer_postprocessing:
                    return
            if template:
                if cc is None:
                    cc = self.cc_context(handle, template, allow_defer=lps is not None)
                    if cc is None:
                        defer_postprocessing = True
                        self.progress("postprocessing_schedule", "succeeded", {
                            "mode": "lps_then_cc", "reason": "combined_context_lifetimes_exceed_physical_quota",
                            "source_count": len(ids), "scientific_order_per_frame": ["lps", "cc", "measurement"]})
                        return
                handle, paths[source_id] = self.postprocess(source_id, handle, cc, cosmetic=True)
            if color and prepared_frames is None:
                original = handle
                gains = self.inputs.frames[source_id]["header_summary"].get("camera_white_balance")
                handle = color.split(source_id, handle, gains=gains)
                terminal = self._terminal_image_directory not in (None, "registered")
                target = self.output / (self._terminal_image_directory if terminal else "calibrated")
                artifact = self.checkpoint(handle, target / "G", source_id,
                                           retention="final" if terminal else "checkpoint")
                paths[source_id] = artifact["path"]
                method = color.config.get("method", "bilinear")
                self.progress(("split_rgb:" if method == "native_rgb" else "debayer:") + source_id,
                    "succeeded", {"pattern": color.config.get("pattern"),
                    "guide": "G", "method": method, "white_balance": gains,
                    "mosaic_version": original.key.version, "output": artifact})
            calibrated[source_id] = handle
            if not prepare_only and (measurement or registration or fast and integration
                                     or post.get("parameters", {}).get("drizzleData.enabled", False)):
                read_handles[source_id] = self.read_view(handle, "post_cc.pre_sa.read")
                consumers = []
                if measurement:
                    consumers.append("ss")
                if registration or fast and integration:
                    consumers.append("sa")
                if post.get("parameters", {}).get("drizzleData.enabled", False) and integration:
                    consumers.append("di")
                if not registration and (integration or normalization):
                    consumers.append("integration")
                self.runtime.declare_consumers(read_handles[source_id], consumers)
                if registration:
                    # SA and Drizzle consume this normalized version. The
                    # process version has no more pixel consumers; its queued
                    # checkpoint retains its own pin until saving completes.
                    # Do not hold a second full population through registration.
                    self.runtime.discard(handle)
            if measurement:
                self.progress("measure:" + source_id, "running")
                if cohort_ss:
                    pending_fixed_ss.append(source_id)
                    if rolling_ss and len(pending_fixed_ss) >= self.batch_plan.measurement_window:
                        flush_fixed_ss()
                    return
                if lps is not None or cc is not None:
                    from glass.engine.wbpp_job_runtime import operator_gpu_headroom
                    from glass.engine.wbpp_star_detector import detector_workspace_estimate
                    ss_need = (detector_workspace_estimate(read_handles[source_id].spec.shape[-2:])["suggested_limit_bytes"]
                               + read_handles[source_id].spec.nbytes)
                    if operator_gpu_headroom(self.store) < ss_need:
                        pending_deferred_ss.append(source_id)
                        return
                try:
                    rcr = self.ss_rcr_context(read_handles[source_id]) if _SS_RCR_CONTEXT_ENABLED else None
                    deferred = rcr is not None and hasattr(rcr.native, "summarize_batch")
                    row = self.measure(read_handles[source_id], source_id, inherited=(source_id in ic) if reloaded else inherited,
                                       metadata=ic.get(source_id), pedestal=audits[source_id].get("output_pedestal_dn", 0),
                                        **({"defer_rcr": True} if deferred else {}))
                    record_measurement(source_id, row, deferred)
                except MeasurementError as error:
                    failed_measurement(source_id, error)
                    return

        view_plan, view_order = None, {}
        if (reloaded and prepared_frames is None and color is None and not postprocessing and getattr(self.store, "mover_enabled", False)
                and (measurement or registration or post.get("parameters", {}).get("drizzleData.enabled", False))):
            kept = [i for i, sid in enumerate(ids) if sid not in failures]
            view_plan = [self.read_view(raw[i], "post_cc.pre_sa.read") for i in kept]
            view_order = {ids[i]: position for position, i in enumerate(kept)}
        try:
            for index, source_id in enumerate(ids):
                if prepared_frames is None:
                    self.progress("calibrate:" + source_id, "running")
                if view_plan is None:
                    self.lookahead(raw, index + 1)
                else:
                    self.lookahead(view_plan, view_order.get(source_id, -1) + 1)
                if context is None and group["calibration_required"] and not reloaded:
                    context = self.calibration_context(group, raw[index])
                if context is not None and index == 0:
                    self.progress("calibration_master_preparation", "succeeded", {
                        "scope": "current_job_group_only", "master_groups": group["calibration"],
                        "audit": context.native.audit})
                    if (not cohort_ic and not rolling_ic and not reloaded
                            and (separate_ic or (calibration_only and per_frame and inherited))):
                        from glass.engine.wbpp_job_runtime import operator_gpu_headroom
                        from glass.engine.wbpp_measurement_gpu import measurement_workspace_estimate
                        ic_need = (measurement_workspace_estimate(raw[index].spec.shape[-2:])["suggested_limit_bytes"]
                                   + raw[index].spec.nbytes)
                        if operator_gpu_headroom(self.store) < ic_need:
                            defer_ic = True
                if prepared_frames is not None:
                    calibrated[source_id] = raw[index]
                    audits[source_id] = prepared_frames["audits"][source_id]
                    paths[source_id] = prepared_frames["paths"][source_id]
                    finish_frame(source_id)
                    continue
                if reloaded:
                    handle, audit = raw[index], self.inputs.frames[source_id]["staged_calibration"]
                else:
                    output_shape = (3, *shape) if group.get("rgb_input") else shape
                    handle, audit = self.calibrate(raw[index], context, "calibrated.process", output_shape)
                calibrated[source_id], audits[source_id] = handle, audit
                artifact = self.checkpoint(handle, directory, source_id)
                paths[source_id] = artifact["path"]
                if separate_ic and not cohort_ic and not defer_ic and not reloaded and not calibration_only:
                    if rolling_ic:
                        pending_rolling_ic.append(source_id)
                        if len(pending_rolling_ic) >= self.batch_plan.measurement_window:
                            flush_rolling_ic()
                    else:
                        try:
                            ic[source_id] = self.measure(handle, source_id, ic=True, pedestal=audit.get("output_pedestal_dn", 0))
                        except MeasurementError as error:
                            failed_measurement(source_id, error, "ic_measurement")
                        else:
                            _atomic_json(directory / (source_id + "_ic_measurement.json"), _json_value(ic[source_id]))
                self.progress("calibrate:" + source_id, "succeeded", {"output": artifact, "audit": audit})
                if not reloaded:
                    self.runtime.discard(raw[index])
                if calibration_only and per_frame and not defer_ic:
                    if rolling_ic:
                        pending_rolling_ic.append(source_id)
                        if len(pending_rolling_ic) >= self.batch_plan.measurement_window:
                            flush_rolling_ic()
                    elif inherited:
                        ic_view = handle if postprocessing else self.read_view(handle, "ic.boundary.read")
                        try:
                            ic[source_id] = self.measure(ic_view, source_id, ic=True, pedestal=audit.get("output_pedestal_dn", 0))
                        except MeasurementError as error:
                            failed_measurement(source_id, error, "ic_measurement")
                        else:
                            _atomic_json(directory / (source_id + "_ic_measurement.json"), _json_value(ic[source_id]))
                        if ic_view is not handle:
                            self.runtime.discard(ic_view)
                    # The queued checkpoint keeps its own pin until it has saved.
                    if not rolling_ic:
                        self.runtime.discard(handle)
                if not lps_enabled and not cohort_ic and not rolling_ic and not defer_ic and not calibration_only:
                    finish_frame(source_id)
            if pending_rolling_ic:
                flush_rolling_ic()
        finally:
            if context is not None:
                _close_context(context)
        if not keep_masters:
            for master in self.masters.values():
                self.runtime.discard(master)
        if calibration_only:
            if inherited and (not per_frame or defer_ic):
                ic_handles = [calibrated[sid] if postprocessing else self.read_view(calibrated[sid], "ic.boundary.read") for sid in ids]
                try:
                    if fixed_cohorts and not heterogeneous:
                        rows = self.measurements_cohort(ids, ic_handles, ic=True,
                            pedestals=[audits[sid].get("output_pedestal_dn", 0) for sid in ids])
                        for sid, row in zip(ids, rows, strict=True):
                            if isinstance(row, MeasurementError):
                                failed_measurement(sid, row, "ic_measurement")
                                continue
                            ic[sid] = row
                            _atomic_json(directory / (sid + "_ic_measurement.json"), _json_value(row))
                    else:
                        for sid, ic_view in zip(ids, ic_handles, strict=True):
                            try:
                                ic[sid] = self.measure(ic_view, sid, ic=True, pedestal=audits[sid].get("output_pedestal_dn", 0))
                            except MeasurementError as error:
                                failed_measurement(sid, error, "ic_measurement")
                            else:
                                _atomic_json(directory / (sid + "_ic_measurement.json"), _json_value(ic[sid]))
                finally:
                    if defer_ic:
                        for sid, view in zip(ids, ic_handles, strict=True):
                            if view is not calibrated[sid]:
                                self.runtime.discard(view)
                            self.runtime.discard(calibrated[sid])
            return _stage_only_result(self.artifacts, paths, stage="calibration", calibration_audits=audits,
                                      ic_measurements=ic, frame_exclusions=frame_exclusions,
                                      measurement_failed_source_ids=failures,
                                      input_source_ids=list(ids), usable_source_ids=[sid for sid in ids if sid not in failures],
                                      stage_boundary="after_calibration_before_lps_cc_ss")
        if cohort_ic or defer_ic:
            if fixed_cohorts and not heterogeneous:
                rows = self.measurements_cohort(ids, [calibrated[sid] for sid in ids], ic=True,
                    pedestals=[audits[sid].get("output_pedestal_dn", 0) for sid in ids])
                for source_id, row in zip(ids, rows, strict=True):
                    if isinstance(row, MeasurementError):
                        failed_measurement(source_id, row, "ic_measurement")
                        continue
                    ic[source_id] = row
                    _atomic_json(directory / (source_id + "_ic_measurement.json"), _json_value(row))
            else:
                for source_id in ids:
                    try:
                        ic[source_id] = self.measure(calibrated[source_id], source_id, ic=True,
                            pedestal=audits[source_id].get("output_pedestal_dn", 0))
                    except MeasurementError as error:
                        failed_measurement(source_id, error, "ic_measurement")
                    else:
                        _atomic_json(directory / (source_id + "_ic_measurement.json"), _json_value(ic[source_id]))
            if not lps_enabled:
                for source_id in ids:
                    finish_frame(source_id)
        if lps_enabled:
            self.runtime.demand.enter_phase("lps_reference")
            lps_inputs = {sid: calibrated[sid] for sid in ids if sid not in failures}
            self.runtime.demand.needed_next(list(lps_inputs.values()))
            if len(lps_inputs) < 3:
                raise GlassAPIError("insufficient_frames", "Not enough valid frames for linear pattern reference")
            lps = self.lps_context(lps_inputs, audits)
            try:
                self.runtime.demand.enter_phase("lps_cc_measurement")
                upcoming = list(calibrated.values())
                for index, source_id in enumerate(ids):
                    self.lookahead(upcoming, index + 1)
                    finish_frame(source_id)
            finally:
                _close_context(lps)
                lps = None
            if defer_postprocessing:
                self.runtime.demand.enter_phase("cc_measurement")
                upcoming = list(calibrated.values())
                for index, source_id in enumerate(ids):
                    self.lookahead(upcoming, index + 1)
                    finish_frame(source_id)
        if cc is not None:
            cc.close()
        if prepare_only:
            # The next group uses these same FrameStore versions, including
            # unclipped calibration arrays and the separately computed IC metadata.
            return {"calibrated": calibrated, "paths": paths, "audits": audits, "ic": ic,
                    "color_handles": color.handles if color else {}, "color_paths": color.paths if color else {},
                    "mosaics": color.mosaics if color else {},
                    "frame_exclusions": frame_exclusions,
                    "integer_ids": [sid for sid in ids if self.inputs.frames[sid]["header_summary"].get(
                        "glass_pixel_format", "fits_uint16") == "fits_uint16"] if not color
                    and not group["calibration_required"] and not (postprocessing or reloaded) else []}
        if pending_deferred_ss:
            if fixed_cohorts and not heterogeneous and separate_ic and (not reloaded or len(ic) == len(ids)):
                pending_fixed_ss.extend(pending_deferred_ss)
                pending_deferred_ss.clear()
            else:
                for source_id in pending_deferred_ss:
                    try:
                        rcr = self.ss_rcr_context(read_handles[source_id]) if _SS_RCR_CONTEXT_ENABLED else None
                        deferred = rcr is not None and hasattr(rcr.native, "summarize_batch")
                        row = self.measure(read_handles[source_id], source_id, inherited=(source_id in ic) if reloaded else inherited,
                                           metadata=ic.get(source_id), pedestal=audits[source_id].get("output_pedestal_dn", 0),
                                           **({"defer_rcr": True} if deferred else {}))
                        record_measurement(source_id, row, deferred)
                    except MeasurementError as error:
                        failed_measurement(source_id, error)
                pending_deferred_ss.clear()
        if pending_fixed_ss:
            flush_fixed_ss()
        if pending_ss:
            self.runtime.demand.enter_phase("measurement_barrier")
            try:
                outcomes = self.finalize_ss_batch(pending_ss, read_handles)
                for (source_id, _), row in zip(pending_ss, outcomes):
                    if isinstance(row, MeasurementError):
                        failed_measurement(source_id, row)
                        continue
                    measured[source_id] = row
                    invalid = _invalid_descriptor_fields(row["ss"])
                    if invalid:
                        failed_measurement(source_id, MeasurementError("Invalid WBPP descriptors: " + ", ".join(invalid)))
                        continue
                    _atomic_json(directory / (source_id + "_measurement.json"), _json_value(row))
                    self.progress("measure:" + source_id, "succeeded", {"audit": row["audit"]})
            finally:
                for _, draft in pending_ss:
                    if draft.state == "waiting_rcr_batch":
                        draft.cancel()
        # The SS-only LUT domain retires before frame selection/SA starts.
        self.close_ss_rcr_context()
        measurement_items = measured.items()
        if rolling_ic or rolling_ss:
            # A failure may be recorded before the remaining members of its
            # window. Keep the frozen input order for selection/tie breaking.
            measurement_items = [(sid, measured[sid]) for sid in ids if sid in measured]
        document = {"kind": "wbpp_subframe_measurements", "producer": "glass", "rows": [
            {"source_id": source_id, "metrics": row["ss"], "failed": row.get("failed", False),
             "fast_integration": fast, "post_group_id": post["id"]} for source_id, row in measurement_items]
            if measurement else [{"source_id": source_id, "metrics": {}, "failed": source_id in failures} for source_id in ids]}
        screening = self.request.get("processing", {}).get("degenerate_frame_screening") if measurement else None
        degenerate = []
        if screening:
            document, degenerate = screen_degenerate_frames(document, **screening)
            self.progress("degenerate_frame_screening", "succeeded", {**screening, "excluded": degenerate})
        state = dict(group=group, post=post, ids=ids, calibrated=calibrated, paths=paths, read_handles=read_handles,
                     audits=audits, measured=measured, failures=failures, frame_exclusions=frame_exclusions,
                     document=document, screening=screening, degenerate=degenerate, measurement=measurement,
                     registration=registration, normalization=normalization, integration=integration,
                     postprocessing=postprocessing, fast=fast, stop=stop, heterogeneous=heterogeneous,
                     integer_ids=prepared_frames["integer_ids"] if prepared_frames is not None else None)
        if defer_selection:
            return {"selection_boundary": state}
        return self.finish_frame_selection(state, defer_registration=defer_registration)

    def finish_frame_selection(self, state, *, decision=None, defer_registration=False):
        from glass.engine.wbpp_frame_selection import PARAMETER_NAMES, select_frames, weight_outlier_rescue
        from glass.wbpp_independent import _stage_only_result

        group, post, ids = state["group"], state["post"], state["ids"]
        calibrated, paths, read_handles = state["calibrated"], state["paths"], state["read_handles"]
        audits, measured, failures = state["audits"], state["measured"], state["failures"]
        document, screening, degenerate = state["document"], state["screening"], state["degenerate"]
        registration, normalization, integration = state["registration"], state["normalization"], state["integration"]
        postprocessing, fast, stop = state["postprocessing"], state["fast"], state["stop"]
        frame_exclusions, measurement = state["frame_exclusions"], state["measurement"]
        color = self.color
        controls = group["parameters"]
        if decision is None:
            decision = self.request.get("decisions", {}).get("frame_selection")
        selection = (select_frames(document, parameters={key: self.params[key] for key in PARAMETER_NAMES if key in self.params},
            decisions=decision) if measurement else {
                "accepted_source_ids": [sid for sid in ids if sid not in failures],
                "rejected_source_ids": [sid for sid in ids if sid in failures], "measurements": document})
        if screening and integration:
            rescued, outliers = weight_outlier_rescue(document, selection, weight_ratio=screening["weight_ratio"])
            if outliers:
                document = rescued
                self.progress("weight_outlier_rescue", "succeeded", {"weight_ratio": screening["weight_ratio"],
                    "first_selection_accepted": selection["accepted_source_ids"], "excluded": outliers})
                selection = select_frames(document, parameters={key: self.params[key] for key in PARAMETER_NAMES if key in self.params},
                    decisions=decision)
                degenerate = degenerate + outliers
        document = selection.get("measurements", document)
        eligible = selection["accepted_source_ids"]
        self.progress("frame_selection", "succeeded", selection)
        if stop == "frame_selection":
            if not measurement:
                raise GlassAPIError("invalid_stage_request", "stop_after=frame_selection requires SubframeSelector measurement")
            receipt = self.measurement_receipt(selection, failures, degenerate, group, post, ids, integration)
            for source_id in ids:
                if source_id in calibrated:
                    self.runtime.discard(calibrated[source_id])
                if source_id in read_handles:
                    self.runtime.discard(read_handles[source_id])
            return _stage_only_result(self.artifacts, {}, stage="frame_selection", measurement_receipt=receipt,
                measurement_failed_source_ids=failures, frame_selection_rejected_source_ids=selection["rejected_source_ids"],
                frame_selection_accepted_source_ids=eligible, degenerate_frame_exclusions=degenerate,
                input_source_ids=list(self.prepared.get("producer_input_source_ids", ids)),
                producer_frame_exclusions=list(self.prepared.get("producer_frame_exclusions", [])),
                frame_exclusions=frame_exclusions)
        needs_reference = registration or fast and integration
        if not (defer_registration and needs_reference) and (not eligible or integration and not stop and not fast and len(eligible) < 3):
            raise GlassAPIError("insufficient_frames", "Not enough valid selected frames for the requested stages")
        for source_id in ids:
            # A manually selected registration reference can itself have been
            # excluded by SS. Resolve it before releasing rejected read views.
            if source_id not in eligible and not needs_reference:
                self.runtime.discard(calibrated[source_id])
                if source_id in read_handles:
                    self.runtime.discard(read_handles[source_id])
            if color and source_id not in eligible:
                color.discard(source_id)
        stage_context = {"job_runtime": self.runtime, "frame_store": self.store,
            "job_transfer_context": self.store.transfer_context,
            "calibration_audits": audits, "group_parameters": {**controls, **post.get("parameters", {})},
            "group_id": post["id"], "calibrated": paths, "registration_products": {},
            "external_inputs": self.prepared.get("external_inputs", []),
            "external_handle_loader": self.inputs.external_handle,
            "reference_path_source_ids": self.prepared.get("execution_plan", {}).get("reference_path_source_ids", {}),
            "drizzle_source_handles": {}}
        if state["integer_ids"] is not None:
            stage_context["integer_ids"] = set(state["integer_ids"])
            stage_context["heterogeneous_shapes"] = state["heterogeneous"]
        if self.request["options"].get("interactive_decisions"):
            stage_context["decision_root"] = self.prepared.get("controller_root", str(self.output))
            stage_context["measure_reference_preview"] = self.measure_reference_preview
        common = {"measurement_failed_source_ids": failures, "frame_selection_rejected_source_ids": selection["rejected_source_ids"],
            "input_source_ids": list(self.prepared.get("producer_input_source_ids", ids)),
            "producer_frame_exclusions": list(self.prepared.get("producer_frame_exclusions", [])),
            "frame_exclusions": frame_exclusions, "degenerate_frame_exclusions": degenerate}
        registration_args = (eligible, paths, calibrated, read_handles, measured, document, group, post,
                             stage_context, common, normalization, integration, postprocessing)
        if defer_registration and needs_reference:
            return {"arguments": registration_args, "source_ids": eligible, "paths": paths,
                    "reads": read_handles, "measurement_document": document, "fast": fast,
                    "integer_ids": stage_context.get("integer_ids", set())}
        if not registration:
            if color:
                color.checkpoint(self, self.output / (self._terminal_image_directory or "calibrated"), eligible)
            registered = {source_id: paths[source_id] for source_id in eligible}
            stage_context.update(registered_handles={source_id: calibrated[source_id] for source_id in eligible},
                                 registered_read_handles={source_id: read_handles[source_id] for source_id in eligible if source_id in read_handles})
            self.progress("registration", "skipped", {"reason": "fastIntegrationData.enabled=true" if fast else "imageRegistration=false"})
            if not normalization and not integration:
                result = _stage_only_result(self.artifacts, registered, stage="measurement" if measurement else "calibration", **common)
                return color.attach_planes(result, eligible) if color else result
            return self.integrate(eligible, registered, measured, document, [], stage_context, common)
        return self.register(*registration_args)

    def measurement_receipt(self, selection, failures, degenerate, group, post, ids, integration):
        """Measurements and selection of one POST group, for a caller that chooses one registration
        reference across every channel of a field (WBPP AUTO_SINGLE) before the full POSTs run."""
        import hashlib
        import json
        from glass.engine.wbpp_frame_selection import PARAMETER_NAMES
        from glass.wbpp_independent import _json_value
        def fingerprint(value):
            return hashlib.sha256(json.dumps(_json_value(value), sort_keys=True, separators=(",", ":"),
                                             ensure_ascii=False).encode("utf-8")).hexdigest()
        processing = self.request.get("processing", {})
        measured = {row["source_id"]: row for row in selection.get("measurements", {}).get("rows", [])}
        order = {source_id: index for index, source_id in enumerate(ids)}
        rows = []
        for outcome in selection["rows"]:
            source_id = outcome["source_id"]
            row = measured.get(source_id, {})
            rows.append({"source_id": source_id, "order": order.get(source_id), "post_group_id": outcome.get("post_group_id"),
                         "accepted": outcome["accepted"], "reason": outcome.get("reason"),
                         "normalized_weight": outcome.get("normalized_weight"),
                         "disabled": bool(row.get("disabled", False)), "failed": bool(row.get("failed", False)),
                         "metrics": row.get("metrics", {})})
        parameters = {key: self.params[key] for key in sorted(PARAMETER_NAMES) if key in self.params}
        # Everything that can change measurement or selection, and nothing that only locates files, names the
        # job or comes later (output_dir, input_root, options, decisions, stop_after, receipt paths).
        effective = {"wbpp_parameters": self.request.get("wbpp_parameters"), "group_overrides": self.request.get("group_overrides"),
                     "process_templates": self.request.get("process_templates"),
                     "processing": {"mode": processing.get("mode"), "identity": processing.get("identity"),
                                    "frames": processing.get("frames"),
                                    "allowed_original_filters": processing.get("allowed_original_filters"),
                                    "degenerate_frame_screening": processing.get("degenerate_frame_screening"),
                                    "producer_manifest_sha256": [entry["sha256"].lower() for entry in processing.get("producer_manifests", [])]}}
        arrays = [{"source_id": frame["id"], "sha256": (frame.get("staged_image") or {}).get("sha256"),
                   "shape": (frame.get("staged_image") or {}).get("shape"), "dtype": (frame.get("staged_image") or {}).get("dtype")}
                  for frame in self.prepared.get("manifest", {}).get("frames", [])]
        from glass.api import _version
        from glass.wbpp_independent import PROFILE
        try:
            import importlib
            native = importlib.import_module("_glass_wbpp_native")
            native_sha = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
        except Exception:
            native_sha = None
        runtime = {"package_version": _version(), "profile": PROFILE, "native_wbpp_sha256": native_sha}
        document = {"schema": "glass-post-measurement-receipt-v1", "identity": processing.get("identity"),
                    "runtime": runtime, "effective_parameters_sha256": fingerprint(effective), "input_arrays": arrays,
                    "post_group_id": post["id"], "binning": group.get("binning"), "filter": group.get("filter"),
                    "frame_order": list(ids), "parameters": parameters, "parameters_sha256": fingerprint(parameters),
                    "degenerate_frame_screening": processing.get("degenerate_frame_screening"),
                    "producer_manifests": [{"path": entry["path"], "sha256": entry["sha256"]}
                                           for entry in processing.get("producer_manifests", [])],
                    "integrate": bool(integration), "rows": rows,
                    "accepted_source_ids": list(selection["accepted_source_ids"]),
                    "rejected_source_ids": list(selection["rejected_source_ids"]),
                    "integration_eligible": (len(selection["accepted_source_ids"]) >= 3) if integration else None,
                    "measurement_failed_source_ids": list(failures), "degenerate_frame_exclusions": list(degenerate),
                    "selection_audit": selection.get("audit"),
                    "reference_rule": "WBPP AUTO_SINGLE over every POST group of the field: accepted rows, lowest binning, first maximum metrics.numberOfStars"}
        path = self.output / "measurement_receipt.json"
        _atomic_json(path, _json_value(document))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.progress("measurement_receipt", "succeeded", {"path": str(path), "sha256": digest,
                                                           "accepted": len(selection["accepted_source_ids"]), "rows": len(rows)})
        return {"path": str(path), "sha256": digest, "schema": "glass-post-measurement-receipt-v1"}

    def integrate(self, eligible, registered, measured, document, failures, context, common):
        from glass.wbpp_independent_integration_store import normalize_integrate_store
        params = self.params
        if self.request.get("processing", {}).get("stop_after") == "local_normalization":
            params = {**params, "integrate": False}
        color = getattr(self, "color", None)
        color_drizzle = (color is not None and params.get("integrate", True)
                         and context["group_parameters"].get("drizzleData.enabled", False))
        if color_drizzle:
            if color.config.get("pattern"):
                for handle in context.get("drizzle_source_handles", {}).values():
                    if not self.store.status(handle)["discarded"]:
                        self.runtime.discard(handle)
            context.update(color.drizzle_context(self, eligible, "G"))
        if color and params.get("integrate", True):
            context["capture_color_selection"] = True
        try:
            result = normalize_integrate_store(eligible, registered, measured, document, params, self.request,
                self.output, self.progress, self.artifacts, failures, context=context)
            result_exclusions = result.get("frame_exclusions", [])
            result.update(common)
            result["frame_exclusions"] = list(common.get("frame_exclusions", [])) + result_exclusions
            if color:
                result = color.integrate(self, result, eligible, measured, document, context, params=params)
        finally:
            if color_drizzle:
                color.close_mosaics(self, context)
            else:
                for handle in context.get("drizzle_grid_handles", {}).values():
                    if not self.store.status(handle)["discarded"]:
                        self.runtime.discard(handle)
        if params.get("localNormalization", True) and not params.get("integrate", True) and result.get("frames"):
            result["_registration_continuation"] = {
                "boundary": "after_local_normalization", "measurement_document": document, "measured": measured,
                "calibration_audits": context["calibration_audits"], "reference": context.get("registration_reference"),
            }
        return result

    def catalog(self, handle, detector_options, distortion):
        from glass.engine.wbpp_star_detector import detector_workspace_estimate, detect_stars_device_gpu
        from glass.engine.wbpp_job_runtime import operator_workspace_cap
        plan = detector_workspace_estimate(handle.spec.shape, options=detector_options)
        plan['suggested_limit_bytes'] = operator_workspace_cap(self.store,
            plan['suggested_limit_bytes'], input_bytes=handle.spec.nbytes)
        def detect(images, _):
            value = detect_stars_device_gpu(images["image"], options=detector_options,
                workspace_bytes=plan["candidate_workspace_limit_bytes"], workspace_limit_bytes=plan["suggested_limit_bytes"])
            return DeviceProduction({}, value)
        _, detected = self.runtime.produce("sa_detect:" + handle.key.source_id, {"image": handle}, {}, detect,
                                           scratch_bytes=plan["suggested_limit_bytes"], reclaim_output_on_pressure=True)
        if not distortion:
            return detected
        from glass.engine import wbpp_psf
        from glass.engine.wbpp_job_runtime import operator_payload_budget
        if not hasattr(wbpp_psf, "sa_refine_workspace_estimate"):
            raise GlassAPIError("incomplete_installation", "Device SA PSF refinement with workspace admission is required")
        plan = wbpp_psf.sa_refine_workspace_estimate(handle.spec.shape, len(detected["catalog"]),
            options=detected["audit"]["options"],
            workspace_bytes=operator_payload_budget(self.store, len(detected["catalog"]), 32768 * 16))
        def refine(images, _):
            value = wbpp_psf.refine_star_alignment_psf_gpu(images["image"], detected,
                workspace_bytes=plan["candidate_workspace_limit_bytes"], workspace_limit_bytes=plan["suggested_limit_bytes"],
                parallel_finalize=True, cooperative_circular=True, gpu_timing=self.runtime.validation_internal_masks)
            return DeviceProduction({}, value)
        _, refined = self.runtime.produce("sa_psf:" + handle.key.source_id, {"image": handle}, {}, refine,
                                          scratch_bytes=plan["suggested_limit_bytes"], reclaim_output_on_pressure=True)
        return refined

    def solution(self, reference, source, anchor, *, distortion):
        from glass.engine import wbpp_registration_gpu as registration
        if not hasattr(registration, "registration_workspace_estimate"):
            raise GlassAPIError("incomplete_installation", "Globally admitted registration catalog workspace is required")
        settings = registration.RegistrationSettings(max_stars=self.params["maxStars"],
            rigid_transformations=self.params.get("rigidTransformations", False),
            use_triangles=self.params.get("useTriangleSimilarity", False), distortion_correction=distortion)
        plan = registration.registration_workspace_estimate(len(reference["xy"]), len(source["xy"]), settings=settings,
            cooperative_sort=bool(getattr(registration._native(), "cuda_registration_cooperative_sort", False)))
        def producer(images, _):
            extra = {"source_star_bounds": source["stars"][:, 2:6]} if distortion else {}
            return DeviceProduction({}, registration.match_catalogs(reference["xy"], source["xy"], settings=settings,
                workspace_anchor=images["anchor"], workspace_limit_bytes=plan["workspace_bytes"], **extra))
        _, result = self.runtime.produce("sa_match:" + anchor.key.source_id, {"anchor": anchor}, {}, producer,
                                         scratch_bytes=plan["workspace_bytes"], reclaim_output_on_pressure=True)
        return result

    def catalogs_cohort(self, source_ids, handles, detector_options):
        """Detect complete frames, then refine with one admitted scientific owner."""
        from glass.engine import wbpp_psf
        from glass.engine.wbpp_job_runtime import operator_payload_budget, operator_gpu_headroom
        from glass.engine.wbpp_frame_store import CapacityError
        if len(source_ids) != len(handles) or not handles:
            raise ValueError("SA catalog cohorts require aligned source IDs and handles")
        # Per-frame detection retains every original field; the phase split
        # exposes independent fits without refitting or truncating catalogs.
        from glass.engine import wbpp_compute_cohort
        if wbpp_compute_cohort.supported():
            from glass.engine.wbpp_star_detector import detector_workspace_estimate, detect_stars_device_gpu
            plans = [detector_workspace_estimate(handle.spec.shape, options=detector_options) for handle in handles]
            for handle, plan in zip(handles, plans, strict=True):
                plan['suggested_limit_bytes'] = operator_workspace_cap(self.store,
                    plan['suggested_limit_bytes'], input_bytes=handle.spec.nbytes)
            def detect(i, image):
                plan = plans[i]
                return detect_stars_device_gpu(image, options=detector_options,
                    workspace_bytes=plan["candidate_workspace_limit_bytes"], workspace_limit_bytes=plan["suggested_limit_bytes"])
            detected = wbpp_compute_cohort.run(self.runtime, handles,
                [plan["suggested_limit_bytes"] for plan in plans], detect, stage="sa_parallel_detect", progress=self.progress,
                max_workers=self.batch_plan.width('sa_detect', len(handles)) if self.batch_plan is not None else 4)
        else:
            detected = [self.catalog(handle, detector_options, False) for handle in handles]
        outputs, cursor = {}, 0
        demand = getattr(self.runtime, "demand", None)
        if demand is not None and handles:
            demand.needed_next(handles)
        while cursor < len(handles):
            width = min(64, len(handles)-cursor)
            if self.batch_plan is not None:
                width = self.batch_plan.width('sa_psf', len(handles)-cursor)
            while True:
                indices = list(range(cursor, cursor+width))
                total = sum(len(detected[i]["catalog"]) for i in indices)
                payload = operator_payload_budget(self.store, total, 32768*16)
                plan = wbpp_psf.sa_refine_cohort_workspace_estimate([handles[i].spec.shape for i in indices],
                    [len(detected[i]["catalog"]) for i in indices], options=detected[indices[0]]["audit"]["options"],
                    workspace_bytes=payload)
                flexible = operator_gpu_headroom(self.store)
                if width > 1 and plan["suggested_limit_bytes"]+sum(handles[i].spec.nbytes for i in indices) > flexible:
                    width = max(1, width//2)
                    continue
                inputs = {"frame"+str(j): handles[i] for j,i in enumerate(indices)}
                def refine(images, _):
                    native_images = [images["frame"+str(j)] for j in range(width)]
                    packet = wbpp_psf.refine_star_alignment_psf_cohort_gpu(native_images,
                        [detected[i] for i in indices], workspace_bytes=plan["candidate_workspace_limit_bytes"],
                        workspace_limit_bytes=plan["suggested_limit_bytes"], gpu_timing=self.runtime.validation_internal_masks)
                    return DeviceProduction({}, packet)
                try:
                    _, packet = self.runtime.produce("sa_psf_cohort:"+source_ids[cursor], inputs, {}, refine,
                        scratch_bytes=plan["suggested_limit_bytes"], reclaim_output_on_pressure=True)
                    break
                except (CapacityError, wbpp_psf.SAPsfWorkspaceError) as error:
                    if width == 1 or isinstance(error, wbpp_psf.SAPsfWorkspaceError) and error.code != "sa_psf_cohort_workspace_budget_exceeded":
                        raise
                    error.__traceback__ = error.__context__ = error.__cause__ = None
                    width = max(1, width//2)
            outputs.update((source_ids[i], value) for i,value in zip(indices,packet["results"],strict=True))
            self.progress("sa_psf_cohort", "succeeded", {"source_ids": [source_ids[i] for i in indices],
                "device_scheduling": packet["device_scheduling"], "device_workspace": packet["device_workspace"],
                **({"gpu_stage_timing": packet["gpu_stage_timing"]} if "gpu_stage_timing" in packet else {})})
            if demand is not None:
                for i in indices:
                    demand.set_next_use(handles[i], (demand.phase << 32) + len(handles) + i)
            cursor += width
        return outputs

    def solution_cohort(self, reference, sources, anchors, *, distortion):
        from glass.engine import wbpp_registration_gpu as registration
        settings = registration.RegistrationSettings(max_stars=self.params["maxStars"],
            rigid_transformations=self.params.get("rigidTransformations", False),
            use_triangles=self.params.get("useTriangleSimilarity", False), distortion_correction=distortion)
        plans = [registration.registration_workspace_estimate(len(reference["xy"]), len(s["xy"]), settings=settings,
                 cooperative_sort=bool(getattr(registration._native(), "cuda_registration_cooperative_sort", False)))
                 for s in sources]
        scratch = sum(plan["workspace_bytes"] for plan in plans)
        inputs = {"frame" + str(i): h for i, h in enumerate(anchors)}
        def producer(images, _):
            first = images["frame0"]
            if any(not tensor.shares_accounting_domain(first) for tensor in images.values()):
                raise ValueError("registration cohort inputs must share one job accounting domain")
            result = registration.match_catalogs_cohort(reference["xy"], [s["xy"] for s in sources],
                source_star_bounds=[s["stars"][:, 2:6] for s in sources], settings=settings,
                workspace_anchor=first, workspace_limit_bytes=scratch)
            return DeviceProduction({}, result)
        _, result = self.runtime.produce("sa_match_cohort:" + anchors[0].key.source_id,
            inputs, {}, producer, scratch_bytes=scratch, reclaim_output_on_pressure=True)
        return result

    def adaptive_registration_window(self, source_ids, sources, reference_id, reference_catalog, options):
        """Complete one bounded window before warping/releasing its frames."""
        from glass.engine import wbpp_registration_gpu as registration
        from glass.engine.wbpp_frame_store import CapacityError
        from glass.engine.wbpp_job_runtime import operator_gpu_headroom
        other = [sid for sid in source_ids if sid != reference_id]
        catalogs = self.catalogs_cohort(other, [sources[sid] for sid in other], options) if other else {}
        if reference_id in source_ids:
            catalogs[reference_id] = reference_catalog
        settings = registration.RegistrationSettings(max_stars=self.params['maxStars'],
            rigid_transformations=self.params.get('rigidTransformations', False),
            use_triangles=self.params.get('useTriangleSimilarity', False), distortion_correction=True)
        outcomes, cursor = {}, 0
        while cursor < len(source_ids):
            width = self.batch_plan.width('sa_match', len(source_ids)-cursor)
            while True:
                batch = source_ids[cursor:cursor+width]
                costs = [registration.registration_workspace_estimate(len(reference_catalog['xy']),
                    len(catalogs[sid]['xy']), settings=settings,
                    cooperative_sort=bool(getattr(registration._native(), 'cuda_registration_cooperative_sort', False)))['workspace_bytes']
                    for sid in batch]
                headroom = operator_gpu_headroom(self.store)
                free = self.store.capacity_snapshot()['gpu_available_bytes']
                new_bytes = sum(cost + (0 if self.store.status(sources[sid])['device_resident'] else sources[sid].spec.nbytes)
                                for sid, cost in zip(batch, costs, strict=True))
                if width > 1 and (sum(costs) + sum(sources[sid].spec.nbytes for sid in batch) > headroom
                                  or width > 4 and new_bytes > free):
                    width = max(1, width//2)
                    continue
                try:
                    rows, audit = self.solution_cohort(reference_catalog, [catalogs[sid] for sid in batch],
                        [sources[sid] for sid in batch], distortion=True)
                    break
                except (CapacityError, registration.RegistrationWorkspaceError) as error:
                    if width == 1 or isinstance(error, registration.RegistrationWorkspaceError) and error.code != 'registration_workspace_budget_exceeded':
                        raise
                    error.__traceback__ = error.__context__ = error.__cause__ = None
                    width = max(1, width//2)
            outcomes.update(zip(batch, rows, strict=True))
            self.progress('registration_cohort', 'succeeded', {'source_ids': batch, 'audit': audit,
                'adaptive_window': True, 'actual_width': width})
            cursor += width
        return outcomes

    def resample(self, source_id, source, solution, reference_shape, *, integer, retain_grid=False):
        from glass.engine import wbpp_registration_gpu as registration, wbpp_warp_gpu as warp
        coordinates = None
        nodes = None
        if self.params.get("distortionCorrection", False):
            model = solution["distortion_model"]
            plan = registration.distortion_grid_device_requirements(model, reference_shape=reference_shape)
            handles, _ = self.runtime.produce("tps_nodes:" + source_id, {"anchor": source},
                {"nodes": (FrameKey(source_id, "sa.tps.nodes", "coordinate-f64"), FrameSpec(plan["shape"], np.float64))},
                lambda images, _: DeviceProduction({"nodes": registration.distortion_grid_device(
                    model, images["anchor"], reference_shape=reference_shape)}), scratch_bytes=plan["scratch_nbytes"],
                reclaim_output_on_pressure=True)
            nodes = handles["nodes"]
            plan = warp.coordinate_grid_device_requirements(nodes.spec.shape, reference_shape)
            try:
                handles, _ = self.runtime.produce("tps_coordinates:" + source_id, {"nodes": nodes},
                    {"coordinates": (FrameKey(source_id, "sa.tps.coordinates", "coordinate-f64"),
                                     FrameSpec((*reference_shape, 2), np.float64))},
                    lambda images, _: DeviceProduction({"coordinates": warp.interpolate_coordinate_grid(
                        images["nodes"], reference_shape=reference_shape, workspace_bytes=plan["workspace_bytes"])}),
                    scratch_bytes=plan["workspace_bytes"], reclaim_output_on_pressure=True)
            except BaseException:
                self.runtime.discard(nodes)
                raise
            coordinates = handles["coordinates"]
            if not retain_grid:
                self.runtime.discard(nodes)
                nodes = None
        plan = warp.warp_device_requirements(source.spec.shape, source_dtype=source.spec.dtype,
            reference_shape=reference_shape, pixel_interpolation=self.params.get("pixelInterpolation", 4))
        inputs = {"source": source}
        if coordinates is not None:
            inputs["coordinates"] = coordinates
        specs = {name: (FrameKey(source_id, "registered." + ("process" if name == "pixels" else name), PROCESS_F32),
                       FrameSpec(item["shape"], item["dtype"])) for name, item in plan["outputs"].items()}
        def producer(images, _):
            options = {"reference_shape": reference_shape, "clamping_threshold": self.params["clampingThreshold"],
                       "pixel_interpolation": self.params.get("pixelInterpolation", 4),
                       "workspace_bytes": plan["workspace_bytes"]}
            if coordinates is not None:
                function = warp.warp_coordinates_uint16 if integer else warp.warp_coordinates
                result = function(images["source"], images["coordinates"], global_matrix=solution["matrix"], **options)
            else:
                function = warp.warp_uint16 if integer else warp.warp
                result = function(images["source"], solution["matrix"], **options)
            return DeviceProduction({"pixels": result.pixels, "valid": result.valid}, result.audit)
        try:
            handles, audit = self.runtime.produce("sa_warp:" + source_id, inputs, specs, producer,
                                                scratch_bytes=plan["workspace_bytes"], reclaim_output_on_pressure=True)
        except BaseException:
            if nodes is not None:
                self.runtime.discard(nodes)
            if coordinates is not None:
                self.runtime.discard(coordinates)
            raise
        self.runtime.discard(handles["valid"])
        if coordinates is not None:
            self.runtime.discard(coordinates)
        if retain_grid:
            return handles["pixels"], audit, nodes
        return handles["pixels"], audit

    def register(self, eligible, paths, calibrated, reads, measured, document, group, post,
                 context, common, normalization, integration, postprocessing, *,
                 resolved_reference=None, shared_reference=None):
        from glass.engine.wbpp_frame_selection import PARAMETER_NAMES, resolve_registration_references
        from glass.engine.wbpp_registration_gpu import RegistrationError
        from glass.wbpp_independent import _save_distortion_model, _stage_only_result
        bindings = {path: {"source_id": source_id, "path": paths[source_id]}
                    for path, source_id in context["reference_path_source_ids"].items() if source_id in paths}
        selection = resolved_reference if resolved_reference is not None else resolve_registration_references(document,
            [{"group_id": post["id"], "source_ids": eligible, "binning": group["binning"], "keywords": post.get("keywords", {})}],
            parameters={key: self.params[key] for key in PARAMETER_NAMES if key in self.params},
            reference_bindings=bindings, decision=self.request.get("decisions", {}).get("registration_reference"))
        chosen = selection["by_group"][post["id"]]
        if chosen is None:
            raise GlassAPIError("invalid_reference", "No valid registration reference in the group's reference scope")
        if not eligible or integration and self.request.get("processing", {}).get("stop_after") is None and len(eligible) < 3:
            raise GlassAPIError("insufficient_frames", "Not enough valid selected frames for the requested stages")
        reference_id = chosen.get("source_id", "external_registration_reference")
        color = getattr(self, "color", None)
        raw_registration = (not color and not group["calibration_required"] and not postprocessing
                            and self.request.get("processing", {}).get("mode") != "post_calibrated")
        integer_ids = context.get("integer_ids", set(calibrated) if raw_registration else set())

        def registration_input(source_id):
            return self.inputs.raw(source_id, SA_F32) if source_id in integer_ids else reads[source_id]

        stop = self.request.get("processing", {}).get("stop_after")
        drizzle = context["group_parameters"].get("drizzleData.enabled", False) and integration and not stop
        self.progress("registration_reference", "succeeded", {"source_id": reference_id, **selection,
                       "raw_uint16_star_alignment_reader": bool(integer_ids)})
        if shared_reference is not None:
            reference = shared_reference
        elif reference_id in calibrated:
            if reference_id not in integer_ids and reference_id not in reads:
                raise GlassAPIError("invalid_reference", "The fixed registration reference was excluded by IC measurement: " + reference_id)
            reference = registration_input(reference_id)
        else:
            source, provenance = self.inputs.external_handle(chosen["path"], reference_id, "external_sa.decode", star_alignment=True)
            reference = self.read_view(source, "external_sa.read")
            self.runtime.discard(source)
            self.progress("registration_external_reference", "succeeded", provenance)
        detector_names = {"structureLayers": "structure_layers", "hotPixelFilterRadius": "hot_pixel_filter_radius",
            "noiseReductionFilterRadius": "noise_reduction_filter_radius", "minStructureSize": "min_structure_size",
            "sensitivity": "sensitivity", "peakResponse": "peak_response", "brightThreshold": "bright_threshold",
            "maxStarDistortion": "max_distortion", "allowClusteredSources": "allow_clustered_sources"}
        options = {target: self.params[name] for name, target in detector_names.items()}
        distortion = self.params.get("distortionCorrection", False)
        prepared_catalogs, prepared_sources = {}, {}
        from glass.engine import wbpp_psf
        per_frame = bool(self.request.get("options", {}).get("per_frame", False) or context.get("heterogeneous_shapes"))
        if distortion and not per_frame and getattr(wbpp_psf._backend(), "cuda_sa_psf_cohort", False):
            prepared_sources[reference_id] = reference
            for source_id in eligible:
                if source_id != reference_id:
                    prepared_sources[source_id] = registration_input(source_id)
            prepared_catalogs = self.catalogs_cohort(list(prepared_sources), list(prepared_sources.values()), options)
            reference_catalog = prepared_catalogs[reference_id]
            if shared_reference is not None and reference_id in eligible:
                # The shared copy supplies the reference catalog. The target
                # still uses its own read lease and declared SA consumer.
                prepared_sources[reference_id] = registration_input(reference_id)
        else:
            reference_catalog = self.catalog(reference, options, distortion)
        self.runtime.demand.enter_phase("registration")
        for source_id in calibrated:
            if source_id not in eligible:
                self.runtime.discard(calibrated[source_id])
                if source_id != reference_id and source_id in reads:
                    self.runtime.discard(reads[source_id])
        registered, handles, failures, shapes, grid_handles = {}, {}, [], {}, {}
        directory = self.output / "registered"
        directory.mkdir()
        # The global owner performs one admitted native call per cohort. This
        # changes scheduling only: every source keeps its complete catalog,
        # original retries, reference, convergence and scientific failure.
        from glass.engine import wbpp_registration_gpu as registration
        cohort_solutions = {}
        if distortion and not per_frame and hasattr(registration._native(), "registration_distortion_cohort"):
            catalogs, sources = {}, {}
            for source_id in eligible:
                self.progress("register:" + source_id, "running")
                sources[source_id] = prepared_sources.get(source_id) or registration_input(source_id)
                catalogs[source_id] = prepared_catalogs.get(source_id) or (reference_catalog if source_id == reference_id else self.catalog(sources[source_id], options, distortion))
            settings = registration.RegistrationSettings(max_stars=self.params["maxStars"],
                rigid_transformations=self.params.get("rigidTransformations", False),
                use_triangles=self.params.get("useTriangleSimilarity", False), distortion_correction=True)
            from glass.engine.wbpp_job_runtime import operator_gpu_headroom
            flexible = operator_gpu_headroom(self.store)
            # Cohorts beyond the first few frames are sized by memory that is
            # free now. The conservative reservation is several times the
            # measured peak (47 GB vs 10 GB for 64 full200 frames); filling it
            # by evicting cached frames costs spill writes and later re-reads.
            # Frames are independent, so cohort size changes scheduling only.
            minimum = 4
            cursor = 0
            demand = getattr(self.runtime, "demand", None)
            if demand is not None and eligible:
                demand.needed_next([sources[s] for s in eligible])
            while cursor < len(eligible):
                if hasattr(self.store, "settle_workspace_retirements"):
                    self.store.settle_workspace_retirements()
                free = self.store.capacity_snapshot()["gpu_available_bytes"]
                cohort, required, needed = [], 0, 0
                for source_id in eligible[cursor:cursor+64]:
                    plan = registration.registration_workspace_estimate(len(reference_catalog["xy"]), len(catalogs[source_id]["xy"]), settings=settings,
                        cooperative_sort=bool(getattr(registration._native(), "cuda_registration_cooperative_sort", False)))
                    amount = plan["workspace_bytes"] + sources[source_id].spec.nbytes
                    resident = self.store.status(sources[source_id])["device_resident"]
                    extra = plan["workspace_bytes"] + (0 if resident else sources[source_id].spec.nbytes)
                    if cohort and (required + amount > flexible
                                   or len(cohort) >= minimum and needed + extra > free):
                        break
                    cohort.append(source_id)
                    required += amount
                    needed += extra
                self.progress("registration_cohort", "running", {"source_ids": cohort, "estimated_scratch_and_inputs_bytes": required,
                    "free_gpu_bytes_at_sizing": free, "estimated_new_device_bytes": needed})
                from glass.engine.wbpp_frame_store import CapacityError
                from glass.engine.wbpp_registration_gpu import RegistrationWorkspaceError
                while True:
                    try:
                        outcomes, shared = self.solution_cohort(reference_catalog, [catalogs[s] for s in cohort],
                            [sources[s] for s in cohort], distortion=True)
                        break
                    except (CapacityError, RegistrationWorkspaceError) as error:
                        if len(cohort) == 1 or isinstance(error, RegistrationWorkspaceError) and error.code != "registration_workspace_budget_exceeded":
                            raise
                        cohort = cohort[:len(cohort)//2]
                        self.progress("registration_cohort", "running", {"source_ids": cohort,
                            "admission": "retry_smaller_cohort_with_complete_catalogs"})
                cohort_solutions.update(zip(cohort, outcomes, strict=True))
                self.progress("registration_cohort", "succeeded", {"source_ids": cohort, "audit": shared})
                if demand is not None:
                    for offset, s in enumerate(cohort):
                        demand.set_next_use(sources[s], (demand.phase << 32) + len(eligible) + cursor + offset)
                cursor += len(cohort)
        ff_mode = self.request.get("options", {}).get("far_future_writeback", "auto")
        if ff_mode not in ("auto", "on", "off"):
            raise GlassAPIError("invalid_request", "options.far_future_writeback must be auto, on or off")
        ff_reads_bytes = sum((reads[sid].spec.nbytes if sid in reads else calibrated[sid].spec.nbytes) for sid in eligible)
        ff_need_bytes = ff_reads_bytes * 2
        # Below 1.5x reads, parking showed no net gain on f200 (1.11x +0.7%, 1.30x +4.4%, 0.97x far worse; 1.54x -5.2%).
        ff_floor_bytes = ff_reads_bytes * 3 // 2
        ff_capacity_bytes = int(getattr(self.store, "gpu_budget_bytes", 0)) + int(getattr(self.store, "ram_budget_bytes", 0))
        ff_enabled = bool(drizzle and not getattr(self.store, "mover_enabled", False)
                          and (ff_mode == "on" or (ff_mode == "auto" and ff_floor_bytes <= ff_capacity_bytes < ff_need_bytes)))
        ff_outcomes = {"backed": 0, "queued": 0, "deferred": 0, "noop": 0}
        self.progress("far_future_writeback", "succeeded", {
            "mode": ff_mode,
            "enabled": ff_enabled,
            "need_bytes": ff_need_bytes,
            "floor_bytes": ff_floor_bytes,
            "capacity_bytes": ff_capacity_bytes,
        })
        for index, source_id in enumerate(eligible):
            integer = source_id in integer_ids
            if (self.batch_plan is not None and distortion and not context.get("heterogeneous_shapes")
                    and hasattr(registration._native(), 'registration_distortion_cohort')
                    and getattr(wbpp_psf._backend(), 'cuda_sa_psf_cohort', False)
                    and source_id not in cohort_solutions):
                window = eligible[index:index+self.batch_plan.registration_window]
                window_sources = {sid: registration_input(sid) for sid in window}
                cohort_solutions.update(self.adaptive_registration_window(window, window_sources,
                    reference_id, reference_catalog, options))
            self.progress("register:" + source_id, "running")
            self.lookahead([reads[x] for x in eligible], index + 1)
            source = prepared_sources.get(source_id) or registration_input(source_id)
            shapes[source_id] = tuple(source.spec.shape)
            detected = None if source_id in cohort_solutions else prepared_catalogs.get(source_id) or (reference_catalog if source_id == reference_id else self.catalog(source, options, distortion))
            try:
                if source_id in cohort_solutions:
                    solution = cohort_solutions.pop(source_id)
                    if isinstance(solution, RegistrationError):
                        raise solution
                else:
                    solution = self.solution(reference_catalog, detected, source, distortion=distortion)
            except RegistrationError as error:
                # Cohort outcomes outlive this loop. A handled scientific
                # failure must not retain this runner or its caller frames.
                error.__traceback__ = error.__context__ = error.__cause__ = None
                failures.append(source_id)
                if color:
                    color.discard(source_id)
                self.progress("register:" + source_id, "failed", {"error": str(error), "audit": error.audit})
                if not integer:
                    self.runtime.consumer_complete(source, "sa")
                if integer and source_id != reference_id:
                    self.runtime.discard(source)
                continue
            actual_source = self.inputs.raw(source_id, RAW_U16) if integer else source
            if drizzle and distortion:
                pixels, resampling, grid_node = self.resample(
                    source_id, actual_source, solution, reference.spec.shape, integer=integer, retain_grid=True)
                if grid_node is not None:
                    if not grid_handles:
                        self.progress("drizzle_grid_nbytes", "succeeded", {
                            "source_id": source_id,
                            "drizzle_grid_nbytes": int(grid_node.spec.nbytes),
                            "shape": list(grid_node.spec.shape),
                            "dtype": str(grid_node.spec.dtype),
                        })
                    grid_handles[source_id] = grid_node
                    self.runtime.demand.postpone((grid_node,), 3)
                    if hasattr(self.store, "demote_to_host"):
                        self.store.demote_to_host(grid_node)
            else:
                pixels, resampling = self.resample(source_id, actual_source, solution, reference.spec.shape, integer=integer)
            if color:
                color.warp(self, source_id, solution, reference.spec.shape)
                color.checkpoint(self, directory, (source_id,))
            if not integer:
                self.runtime.consumer_complete(source, "sa")
            if drizzle:
                # Matching has completed; this immutable reader version now
                # waits only for Drizzle. Prefer keeping newly registered
                # pixels for LN instead of this far-future source population.
                self.runtime.demand.postpone((reads[source_id],), 3)
                if ff_enabled and source_id != reference_id and hasattr(self.runtime, "park"):
                    outcome = self.runtime.park(reads[source_id])
                    ff_outcomes[outcome] = ff_outcomes.get(outcome, 0) + 1
            if distortion:
                solution["audit"]["model_artifact"] = _save_distortion_model(directory, source_id + "_distortion", solution["distortion_model"])
            audit = {"reference_image": source_id == reference_id,
                     "input_reader": "uint16_star_alignment" if integer else "float32_artifact",
                     "resampling_source": "original_uint16" if integer else "float32_artifact",
                     "matching": solution["audit"], "matrix": solution["matrix"].tolist(), "resampling": resampling}
            artifact = self.checkpoint(pixels, directory, source_id)
            handles[source_id], registered[source_id] = pixels, artifact["path"]
            context["registration_products"][source_id] = solution
            self.progress("register:" + source_id, "succeeded", {"output": artifact, "audit": audit})
            if integer:
                self.runtime.discard(actual_source)
                if source_id != reference_id:
                    self.runtime.discard(source)
        successful = [source_id for source_id in eligible if source_id in registered]
        if not successful or integration and not stop and len(successful) < 3:
            for handle in grid_handles.values():
                self.runtime.discard(handle)
            raise GlassAPIError("insufficient_frames", "Not enough registered frames for the requested stages")
        for source_id in eligible:
            self.runtime.discard(calibrated[source_id])
            if not drizzle or source_id not in successful:
                self.runtime.discard(reads[source_id])
                if source_id in grid_handles:
                    self.runtime.discard(grid_handles.pop(source_id))
        if shared_reference is None and (reference_id in integer_ids or reference_id not in calibrated):
            self.runtime.discard(reference)
        elif shared_reference is not None and reference_id in eligible and reference_id in integer_ids:
            self.runtime.discard(self.inputs.raw(reference_id, SA_F32))
        if reference_id not in eligible and reference_id in reads:
            self.runtime.discard(reads[reference_id])
        context["drizzle_source_handles"] = {source_id: reads[source_id] for source_id in successful} if drizzle else {}
        context["drizzle_grid_handles"] = {source_id: grid_handles[source_id] for source_id in successful if source_id in grid_handles} if drizzle else {}
        context["registered_handles"] = handles
        context["registration_reference"] = selection
        store_stats = self.store.stats() if hasattr(self.store, "stats") else {}
        self.progress("far_future_writeback_summary", "succeeded", {
            "enabled": ff_enabled,
            "outcomes": dict(ff_outcomes),
            "parked_count": int(store_stats.get("parked_count", 0)),
            "parked_bytes": int(store_stats.get("parked_bytes", 0)),
            "park_backed": int(store_stats.get("park_backed", 0)),
            "park_released": int(store_stats.get("park_released", 0)),
            "park_deferred": int(store_stats.get("park_deferred", 0)),
            "park_pending_peak": int(store_stats.get("park_pending_peak", 0)),
            "park_pending_count": int(store_stats.get("park_pending_count", 0)),
            "park_inflight_bytes": int(store_stats.get("park_inflight_bytes", 0)),
        })
        if stop == "registration" or not normalization and not integration:
            result = _stage_only_result(self.artifacts, registered, stage="registration",
                                        registration_failed_source_ids=failures, **common)
            result["_registration_continuation"] = {
                "measurement_document": document, "measured": measured,
                "calibration_audits": context["calibration_audits"], "reference": selection,
            }
            return color.attach_planes(result, successful) if color else result
        guard = self.request.get("processing", {}).get("ln_composition_guard")
        if guard and normalization and integration:
            # LN breaks near large no-data regions; a channel mixing compositions is integrated as WBPP with LN off.
            from glass.engine.wbpp_composition import composition_groups
            report = composition_groups(successful, {s: context["registration_products"][s]["matrix"] for s in successful},
                                        shapes, reference.spec.shape, min_iou=guard["min_iou"])
            report["local_normalization_disabled"] = len(report["groups"]) > 1
            self.progress("ln_composition_guard", "succeeded", report)
            common["ln_composition_guard"] = report
            if report["local_normalization_disabled"]:
                self.params = {**self.params, "localNormalization": False}
        return self.integrate(successful, registered, measured, document, failures, context, common)


def execute_store(prepared, output, progress):
    """Execute one job, drain required artifacts, then close its store once."""
    from glass.api import _JobCancelled
    from glass.wbpp_independent import _json_value, _stage_only_result
    from glass.wbpp_frame_isolation import attach_runtime_shutdown_error
    from glass.wbpp_staged import MULTI_GROUP
    output = Path(output)
    # Reject unavailable stages before constructing a CUDA domain or producing
    # partial scientific artifacts; no fallback to the legacy file pipeline.
    if (prepared["request"].get("processing", {}).get("mode") != MULTI_GROUP
        and prepared["request"]["wbpp_parameters"].get("integrate", True)) and any(
            group["parameters"].get("fastIntegrationData.enabled", False) for group in prepared.get("post_groups", [])):
        raise GlassAPIError("unsupported_store_stage", "FastIntegration is not connected to the global FrameStore")
    runtime, budget = _new_runtime(output, prepared["request"].get("options", {}))
    pipeline = None
    group_results = None
    try:
        with runtime:
            pipeline = _Pipeline(prepared, output, progress, runtime)
            mode = prepared["request"].get("processing", {}).get("mode", "raw")
            progress("global_scheduler", "succeeded", {**budget, "job_id": runtime.store.job_id,
                "lifetime": "whole_job", "scientific_inputs": mode if mode.startswith("post_") else "original_raw_only",
                "checkpoint_policy": runtime.demand.persistence.mode,
                "selected_checkpoints": list(runtime.demand.persistence.selected),
                "prefetch_policy": "global_byte_headroom_after_compute_reservation"})
            try:
                pipeline.build_masters()
                if "registered_input" in prepared:
                    from glass.wbpp_registration_handoff import continue_registered
                    result = continue_registered(pipeline)
                elif mode == MULTI_GROUP and prepared["light_groups"]:
                    from glass.wbpp_multi_group import execute_light_groups
                    group_results = execute_light_groups(pipeline)
                    result = {}
                else:
                    result = (pipeline.lights() if prepared["light_groups"] else
                              _stage_only_result(pipeline.artifacts, {}, stage="masters"))
            except BaseException as error:
                try:
                    pipeline.close_contexts()
                except BaseException as closing_error:
                    attach_runtime_shutdown_error(error, closing_error, "stage_context_close")
                    error.add_note(f"Stage context shutdown also failed: {type(closing_error).__name__}: {closing_error}")
                raise
            else:
                try:
                    pipeline.close_contexts()
                except BaseException as error:
                    attach_runtime_shutdown_error(error, error, "stage_context_close")
                    raise
            runtime.complete_required()
            manifest = {"job_id": runtime.store.job_id, "artifacts": runtime.completed_artifacts(),
                        "scheduler": runtime.stats()}
            path = output / "checkpoint_manifest.json"
            _atomic_json(path, _json_value(manifest))
            result.update(checkpoint_manifest=str(path), scheduler=runtime.stats())
            progress("required_checkpoints", "succeeded", {"manifest": str(path), "count": len(manifest["artifacts"])})
        if group_results is not None:
            from glass.wbpp_multi_group import publish_groups
            result.update(publish_groups(pipeline, group_results))
        result["scheduler"] = runtime.stats()
        if result.get("cfa") and result.get("primary_output") == "pixels":
            from glass.wbpp_independent_color import publish_rgb
            publish_rgb(result, output)
        from glass.wbpp_staged import publish_manifest
        publish_manifest(prepared, result, output)
        if prepared.get("stage_dependencies"):
            result["stage_dependencies"] = prepared["stage_dependencies"]
            result["input_source_ids_in_order"] = list(prepared.get("producer_input_source_ids", [f["id"] for f in prepared["manifest"]["frames"]]))
            result["input_order_source"] = prepared["input_order_source"]
            result["actual_field_verified"] = False
            result["frame_exposures_s"] = dict(prepared.get("producer_frame_exposures_s", {f["id"]: f["exposure_s"] for f in prepared["manifest"]["frames"]}))
            result["included_exposure_s"] = sum(result["frame_exposures_s"][sid] for sid in result.get("included_source_ids", []))
        return result
    except _JobCancelled as error:
        error.terminal_cache = runtime.store.stats()
        raise
    finally:
        # Raw reader handles may still be used by in-flight transfer workers;
        # the JobRuntime has drained/cancelled its store before these close.
        if pipeline is not None:
            primary = sys.exc_info()[1]
            try:
                pipeline.inputs.close()
            except BaseException as error:
                if primary is None:
                    attach_runtime_shutdown_error(error, error, "source_reader_close")
                    raise
                attach_runtime_shutdown_error(primary, error, "source_reader_close")
                primary.add_note(f"Source reader shutdown also failed: {type(error).__name__}: {error}")
