"""One job's immutable frame catalog, tiered storage, and bounded writeback.

The GPU budget includes cached frames, unpublished outputs, workspaces and
allocations awaiting consumer-safe retirement. RAM caching and transient byte
chunks have separate, explicit budgets; native pinned transfer storage is
reported separately (four 16 MiB slots by default). No device request silently
falls back to a host implementation.

NPY backing is streamed in C sample order without a complete host gather.
Other readers are callable(path), and require whole-frame RAM admission, or
implement ``read_bytes(path, offset, nbytes)`` in the declared FrameSpec order.
Registered original files are verified by stat signature and never removed.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import io
import math
import os
from pathlib import Path
import threading
import time
import uuid

import numpy as np

from glass.engine.wbpp_npy_input import _header, _signature


# WDDM pool backing is retained in larger segments than the tensor/slab
# alignment. The native owner independently checks actual reserved bytes.
GPU_ARENA_GRANULARITY = 64 * 1024**2
# Pending saves/exports and in-flight loads pin cache frames only briefly.
# Contiguous reclaim waits this long for them before reporting no progress.
RECLAIM_BUSY_WAIT_SECONDS = 120.0
# First-come-first-served open handle cap per row_read_session (no LRU eviction,
# since multi-tile integration scans all N frames sequentially per tile).
ROW_READ_SESSION_MAX_HANDLES = 512


class FrameStoreError(RuntimeError):
    pass


class CapacityError(FrameStoreError):
    """A single explicitly requested allocation cannot fit its budget."""


@dataclass(frozen=True)
class FrameKey:
    source_id: str
    version: str | int
    reader_profile: str

    def __post_init__(self):
        if not isinstance(self.source_id, str) or not isinstance(self.reader_profile, str) or not self.source_id or not self.reader_profile:
            raise ValueError("source_id and reader_profile must be nonempty")
        if type(self.version) not in (int, str):
            raise ValueError("version must be an integer or string")


@dataclass(frozen=True)
class FrameSpec:
    shape: tuple[int, ...]
    dtype: np.dtype
    nbytes: int = field(init=False)

    def __post_init__(self):
        shape = tuple(self.shape)
        if not shape or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("shape must contain positive integer dimensions")
        dtype = np.dtype(self.dtype)
        if dtype not in tuple(np.dtype(d) for d in (np.float32, np.uint16, np.uint8, np.float64, np.uint32, np.uint64)):
            raise ValueError("frame dtype must be native Float32/64 or UInt8/16/32/64")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "nbytes", math.prod(shape) * dtype.itemsize)

    @classmethod
    def from_array(cls, array):
        return cls(tuple(array.shape), array.dtype)


@dataclass(frozen=True)
class FrameHandle:
    """Immutable identity/specification; deliberately has no array conversion."""
    job_id: str
    key: FrameKey
    spec: FrameSpec
    _token: str = field(repr=False)

    @property
    def identity(self):
        return self.job_id, self.key


@dataclass(frozen=True)
class SaveResult:
    path: Path
    nbytes: int
    byte_hash: str | None
    payload_bytes: int


@dataclass
class SaveTicket:
    handle: FrameHandle
    path: Path
    future: Future
    required: bool
    retention: str

    def result(self, timeout=None) -> SaveResult:
        return self.future.result(timeout=timeout)


@dataclass
class ExportTicket:
    handles: tuple[FrameHandle, ...]
    path: Path
    future: Future
    required: bool
    retention: str

    def result(self, timeout=None):
        return self.future.result(timeout=timeout)


@dataclass
class _Backing:
    path: Path
    signature: tuple
    npy: bool
    reader: object = None
    offset: int = 0
    fortran: bool = False
    owned: bool = False
    expected_sha256: str | None = None


@dataclass
class _Entry:
    handle: FrameHandle
    host: object = None
    device: object = None
    backing: _Backing | None = None
    original: _Backing | None = None
    pins: int = 0
    references: int = 0
    producer: bool = False
    loading: bool = False
    retiring: bool = False
    next_use: int | None = None
    touch: int = 0
    saves: dict = field(default_factory=dict)
    owned_paths: set = field(default_factory=set)
    discarded: bool = False
    parked: bool = False
    # Queued writes that do not stream from the device. Once the frame is also
    # in RAM these pins protect the RAM copy, not the device slice.
    save_pins: int = 0
    # A failed background load, raised to whichever consumer asks for this frame.
    move_error: BaseException | None = None
    # A fragmented direct allocation falls back to the proven staged route.
    direct_staging_fallback: bool = False


def _nonnegative(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


class ProducerReservation:
    """Reserve output bytes before launching a kernel; publish exactly once.

    Storage allocation is lazy. Native operators can supply their own output
    to ``publish(tensor)`` without allocating a second tensor. ``tensor`` is an
    unpublished transfer-context allocation suitable for streaming upload.
    """
    def __init__(self, store, entry, device):
        self._store, self._entry, self._device = store, entry, device
        self._done = False
        self._operation_lock = threading.RLock()
        self._owner_thread = threading.get_ident()

    @property
    def tensor(self):
        with self._operation_lock:
            if not self._device or self._done:
                raise FrameStoreError("reservation is not an active device producer")
            if self._entry.device is None:
                try:
                    self._entry.device = self._store._backend.allocate(
                        self._entry.handle.spec.shape, self._entry.handle.spec.dtype)
                except BaseException:
                    with self._store._cv:
                        self._store._counters["allocation_failures"] += 1
                    self.abort()
                    raise
            return self._entry.device

    @property
    def array(self):
        with self._operation_lock:
            if self._device or self._done:
                raise FrameStoreError("reservation is not an active host producer")
            if self._entry.host is None:
                try:
                    self._entry.host = np.empty(self._entry.handle.spec.shape,
                                                dtype=self._entry.handle.spec.dtype)
                except BaseException:
                    with self._store._cv:
                        self._store._counters["allocation_failures"] += 1
                    self.abort()
                    raise
            return self._entry.host

    def publish(self, value=None, *, retain=0):
        with self._operation_lock:
            return self._publish(value, retain=retain)

    def _publish(self, value=None, *, retain=0):
        store, entry = self._store, self._entry
        _nonnegative(retain, "retain")
        if self._done:
            raise FrameStoreError("producer has already finished")
        try:
            if self._device:
                value = self.tensor if value is None else value
                store._validate_device(value, entry.handle.spec)
                if entry.device is not None and entry.device is not value:
                    raise FrameStoreError("cannot replace an allocated producer tensor")
                entry.device = value
                info = value.info() if hasattr(value, "info") else {}
                if not info.get("published", True):
                    store._backend.publish_upload(value)
            else:
                value = self.array if value is None else value
                store._validate_host(value, entry.handle.spec)
                # An external producer transfers ownership. Ordinary callers
                # should use publish_host, which copies admitted cache data.
                if not value.flags.c_contiguous:
                    raise ValueError("producer array must be C contiguous")
                value.flags.writeable = False
                entry.host = value
            with store._cv:
                store._check_open()
                entry.producer = False
                entry.pins -= 1
                entry.references += retain
                self._done = True
                store._producers.discard(self)
                store._event("publish", entry)
                store._cv.notify_all()
            return entry.handle
        except BaseException:
            self.abort()
            raise

    def abort(self):
        with self._operation_lock:
            self._abort()

    def _abort(self):
        store, entry = self._store, self._entry
        with store._cv:
            if self._done:
                return
            self._done = True
            store._producers.discard(self)
            store._catalog.pop(entry.handle.key, None)
            entry.producer = False
            entry.pins -= 1
            if self._device and entry.device is not None:
                store._retire(entry)
            elif self._device:
                store._gpu_used -= entry.handle.spec.nbytes
            else:
                entry.host = None
                store._ram_used -= entry.handle.spec.nbytes
            store._cv.notify_all()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if not self._done:
            self.abort()


class WorkspaceLease:
    """Attach asynchronous native completion to a scratch byte reservation."""
    def __init__(self, nbytes, label):
        self.nbytes, self.label = nbytes, label
        self._dependencies = []
        self._ended = False

    def track(self, tensor):
        """Keep scratch bytes charged until this tensor's GPU users complete."""
        if self._ended:
            raise FrameStoreError("workspace lease has already ended")
        if not hasattr(tensor, "synchronize"):
            raise TypeError("workspace dependency must support synchronize()")
        if not any(value is tensor for value in self._dependencies):
            self._dependencies.append(tensor)
        return tensor


class DiskProducerReservation:
    """Unpublished sequential NPY output with bounded caller-owned chunks."""
    def __init__(self, store, entry):
        self._store, self._entry = store, entry
        self._device = None  # Neither GPU nor full-frame RAM is reserved.
        self._owner_thread = threading.get_ident()
        self._operation_lock = threading.RLock()
        self._done = False
        self._path = store._new_temp_path()
        self._header_bytes = self._next_offset = 0

    def _initialize(self):
        with self._operation_lock:
            if self._done:
                raise FrameStoreError("disk producer has already finished")
            with self._store._cv:
                self._store._check_open()
            header = io.BytesIO()
            spec = self._entry.handle.spec
            np.lib.format.write_array_header_1_0(header, dict(
                descr=np.lib.format.dtype_to_descr(spec.dtype), fortran_order=False, shape=spec.shape))
            data = header.getvalue()
            with self._path.open("xb", buffering=0) as stream:
                with self._store._cv:
                    self._store._owned_paths.add(self._path)
                    self._entry.owned_paths.add(self._path)
                done = 0
                while done < len(data):
                    amount = stream.write(data[done:])
                    if not amount:
                        raise OSError("short disk-producer header write")
                    done += amount
            self._header_bytes = len(data)

    def write_bytes(self, offset, chunk):
        """Append the next contiguous range; published versions never mutate."""
        _nonnegative(offset, "byte offset")
        count = memoryview(chunk).nbytes
        chunk = self._store._byte_chunk(chunk, count)
        if count > self._store.transient_budget_bytes:
            raise CapacityError("disk producer chunk exceeds transient RAM budget")
        with self._operation_lock:
            if self._done:
                raise FrameStoreError("disk producer has already finished")
            if offset != self._next_offset or offset + count > self._entry.handle.spec.nbytes:
                raise ValueError("disk producer writes must be sequential and within FrameSpec")
            with self._store._cv:
                self._store._check_open()
            with self._path.open("r+b", buffering=0) as stream:
                stream.seek(self._header_bytes + offset)
                data = memoryview(chunk).cast("B")
                done = 0
                while done < count:
                    amount = stream.write(data[done:])
                    if not amount:
                        raise OSError("short disk-producer payload write")
                    done += amount
                    self._next_offset += amount
                    with self._store._cv:
                        self._store._counters["bytes_temp_write"] += amount
        return count

    def write_rows(self, first_row, array):
        spec = self._entry.handle.spec
        _nonnegative(first_row, "first row")
        if (not isinstance(array, np.ndarray) or len(spec.shape) < 2
                or array.ndim != len(spec.shape) or array.shape[1:] != spec.shape[1:]
                or array.dtype != spec.dtype or not array.flags.c_contiguous
                or first_row + array.shape[0] > spec.shape[0]):
            raise ValueError("disk-producer row stripe differs from FrameSpec")
        row_bytes = math.prod(spec.shape[1:]) * spec.dtype.itemsize
        return self.write_bytes(first_row * row_bytes, array.view(np.uint8))

    def publish(self, *, retain=0):
        _nonnegative(retain, "retain")
        with self._operation_lock:
            if self._done:
                raise FrameStoreError("disk producer has already finished")
            if self._next_offset != self._entry.handle.spec.nbytes:
                raise FrameStoreError("disk producer cannot publish an incomplete frame")
            with self._path.open("r+b", buffering=0) as stream:
                stream.flush()
            backing = self._store._inspect_backing(self._path, self._entry.handle.spec, owned=True)
            with self._store._cv:
                self._store._check_open()
                self._entry.backing = backing
                self._entry.producer = False
                self._entry.pins -= 1
                self._entry.references = retain
                self._store._counters["bytes_write"] += self._header_bytes + self._next_offset
                self._store._producers.discard(self)
                self._done = True
                self._store._event("publish_disk_producer", self._entry)
                self._store._cv.notify_all()
            return self._entry.handle

    def abort(self):
        with self._operation_lock:
            if self._done:
                return
            with self._store._cv:
                self._done = True
                self._store._producers.discard(self)
                self._store._catalog.pop(self._entry.handle.key, None)
                self._entry.producer = False
                self._entry.pins -= 1
                self._entry.discarded = True
                try:
                    self._store._maybe_discard(self._entry)
                finally:
                    self._store._cv.notify_all()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if not self._done:
            self.abort()


class FrameStore:
    """Job-scoped catalog. Leases pin storage; logical refs express future use.

    Counter definitions: ``*_live_bytes`` are admitted live reservations;
    peaks include allocations in progress. ``bytes_h2d/d2h`` count actual
    payload transfer calls, ``bytes_disk_read`` counts backing payload reads,
    ``bytes_temp_write`` counts owned temporary payloads. ``bytes_write`` counts
    complete NPY bytes written, including headers. Hits/misses count requested
    tier availability at acquisition; waits measure condition/capacity waits.
    Native allocation/event counters are exposed unchanged under ``native``.
    """
    def __init__(self, *, job_id=None, gpu_budget_bytes, ram_budget_bytes,
                 write_queue_bytes, transient_budget_bytes=16 * 1024**2,
                 chunk_bytes=16 * 1024**2, temp_root=None, backend=None,
                 device_id=0, writer_workers=2, prefetch_workers=1,
                 reserve_gpu_arena=False, mover=False, adaptive_transfers=False, hash_payloads=True):
        if type(mover) is not bool or type(adaptive_transfers) is not bool:
            raise ValueError("mover and adaptive_transfers must be booleans")
        if type(hash_payloads) is not bool:
            raise ValueError('hash_payloads must be a boolean')
        self.hash_payloads = hash_payloads
        self.job_id = str(job_id or uuid.uuid4().hex)
        self.gpu_budget_bytes = _nonnegative(gpu_budget_bytes, "gpu_budget_bytes")
        if type(reserve_gpu_arena) is not bool:
            raise ValueError("reserve_gpu_arena must be a boolean")
        if reserve_gpu_arena:
            self.gpu_budget_bytes -= self.gpu_budget_bytes % GPU_ARENA_GRANULARITY
            if not self.gpu_budget_bytes:
                raise CapacityError("physical GPU capacity cannot fit a fixed arena")
        self.ram_budget_bytes = _nonnegative(ram_budget_bytes, "ram_budget_bytes")
        self.write_queue_bytes = _nonnegative(write_queue_bytes, "write_queue_bytes")
        self.transient_budget_bytes = _nonnegative(transient_budget_bytes, "transient_budget_bytes")
        if not self.write_queue_bytes or not self.transient_budget_bytes or type(chunk_bytes) is not int or chunk_bytes <= 0:
            raise ValueError("write queue, transient budget and chunk size must be positive")
        self.chunk_bytes = min(int(chunk_bytes), self.transient_budget_bytes)
        if any(type(n) is not int or n <= 0 for n in (writer_workers, prefetch_workers)):
            raise ValueError("executor worker counts must be positive integers")
        if backend is None:
            from glass.engine.wbpp_gpu import _backend
            args = dict(device_id=device_id)
            if reserve_gpu_arena:
                args["reserved_gpu_bytes"] = self.gpu_budget_bytes
            backend = _backend().create_job_transfer_context(**args)
        elif reserve_gpu_arena:
            backend.reserve_gpu_arena(self.gpu_budget_bytes)
        self._backend, self.device_id = backend, device_id
        self._cv = threading.Condition(threading.RLock())
        self._catalog = {}
        self._producers = set()
        self._tickets = []
        self._prefetch_futures = []
        self._retire_futures = []
        self._retiring_entries = []
        self._save_paths = {}
        self._workspace_count = 0
        self._workspace_bytes = 0
        self._workspace_labels = {}
        self._workspace_pending_bytes = 0
        self._workspace_failed_bytes = 0
        self._workspace_failed_count = 0
        self._workers_local = threading.local()
        self._errors = []
        self._owned_paths = set()
        self._closing = self._closed = False
        # Only pending futures successfully canceled by an explicit job abort
        # may omit required persistence. Real worker exceptions stay in _errors.
        self._expected_abort_cancelled = set()
        self._gpu_used = self._ram_used = self._transient_used = self._queued_bytes = 0
        self._arena_tail_reserve_bytes = (
            min(3 * 1024**3, self.gpu_budget_bytes // 8)
            if reserve_gpu_arena and self.gpu_budget_bytes >= 4 * 1024**3
            else 0
        )
        self._prefetch_compute_reserve = 0
        self._park_inflight_bytes = 0
        self._park_inflight_limit = None
        self._park_pending = deque()
        self._last_park_release_utc = None
        self._gpu_peak = self._ram_peak = self._transient_peak = self._queue_peak = 0
        self._clock = 0
        self._compute_owner_thread = threading.get_ident()
        self._counters = dict(device_hits=0, device_misses=0, host_hits=0, host_misses=0,
                              bytes_h2d=0, bytes_d2h=0, bytes_disk_read=0,
                              bytes_temp_write=0, bytes_write=0, redundant_writes=0,
                              allocation_failures=0, wait_seconds=0.0,
                              parked_count=0, parked_bytes=0, park_backed=0,
                              park_released=0, park_deferred=0, park_pending_peak=0,
                              direct_source_uploads=0, direct_source_fallbacks=0,
                              write_bound_seconds=0.0)
        self._wait_by_owner = {"compute": 0.0, "background": 0.0}
        # Diagnostics only: where tier movement time goes, split by caller.
        self._tier_timing = {name: dict(count=0, bytes=0, seconds=0.0) for name in (
            "spill_ram", "spill_disk", "hydrate_device_from_ram",
            "hydrate_device_from_backing", "evict_for_gpu_compute", "evict_for_gpu_background",
            "park_writeback", "hydrate_host_from_backing", "evict_host_background")}
        # Background mover: compute never touches disk or evicts. See _mover_main.
        self.mover_enabled = mover
        self.adaptive_transfers = mover and adaptive_transfers
        self._wanted = ()
        self._urgent = deque()
        self._mover_saves = deque()
        self._mover_calls = deque()
        self._mover_needs = {}
        self._mover_ram_needs = {}
        self._mover_reads = 0
        self._mover_read_limit = prefetch_workers
        self._mover_writes = 0
        self._mover_write_limit = writer_workers
        self._mover_draining = False
        self._mover_quiet = 0
        self._mover_thread = None
        self._events = deque(maxlen=1024)
        import tempfile
        base = Path(temp_root) if temp_root is not None else Path(tempfile.gettempdir()) / "glass-wbpp"
        base.mkdir(parents=True, exist_ok=True)
        # Always create a fresh child; never adopt/delete a caller-owned root.
        self.temp_root = Path(tempfile.mkdtemp(prefix="job-", dir=base)).resolve()
        self._writers = ThreadPoolExecutor(max_workers=writer_workers, thread_name_prefix="wbpp-write")
        self._write_transfers = ThreadPoolExecutor(max_workers=writer_workers, thread_name_prefix="wbpp-write-copy")
        self._write_buffer_depth = max(1, self.transient_budget_bytes // (self.chunk_bytes * writer_workers))
        self._prefetch = ThreadPoolExecutor(max_workers=prefetch_workers, thread_name_prefix="wbpp-prefetch")
        self._retirement = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wbpp-retire")
        if self.mover_enabled:
            self._mover_thread = threading.Thread(target=self._mover_main, name="wbpp-mover", daemon=True)
            self._mover_thread.start()

    def _check_open(self):
        if self._closed or (self._closing and not getattr(self._workers_local, "active", False)):
            raise FrameStoreError("frame store is closed or closing")
        if self._errors:
            raise FrameStoreError("background frame-store operation failed") from self._errors[0]

    def _lookup(self, handle, *, allow_discarded=False):
        if not isinstance(handle, FrameHandle) or handle.job_id != self.job_id:
            raise FrameStoreError("frame handle belongs to a different job")
        entry = self._catalog.get(handle.key)
        if entry is None or entry.handle is not handle:
            raise FrameStoreError("unknown frame handle")
        export_handles = getattr(self._workers_local, "export_handles", ())
        if entry.discarded and not (allow_discarded or handle.identity in export_handles):
            raise FrameStoreError("frame version has been discarded")
        return entry

    def _event(self, name, entry=None, **details):
        identity = None if entry is None else dict(
            job_id=self.job_id, source_id=entry.handle.key.source_id,
            version=entry.handle.key.version, reader_profile=entry.handle.key.reader_profile)
        self._events.append(dict(event=name, time=time.monotonic(),
                                 identity=identity,
                                 **details))

    def _tier_time(self, name, nbytes, seconds):
        with self._cv:
            row = self._tier_timing[name]
            row["count"] += 1
            row["bytes"] += nbytes
            row["seconds"] += seconds

    def _wait(self, timeout=None):
        start = time.monotonic()
        self._cv.wait(timeout)
        elapsed = time.monotonic() - start
        self._counters["wait_seconds"] += elapsed
        owner = "compute" if threading.get_ident() == self._compute_owner_thread else "background"
        self._wait_by_owner[owner] += elapsed

    def _touch(self, entry):
        self._clock += 1
        entry.touch = self._clock

    def _new(self, key, spec):
        self._check_open()
        if not isinstance(key, FrameKey) or not isinstance(spec, FrameSpec):
            raise TypeError("FrameKey and FrameSpec are required")
        if key in self._catalog:
            raise FrameStoreError("an immutable frame version already exists")
        entry = _Entry(FrameHandle(self.job_id, key, spec, uuid.uuid4().hex))
        self._catalog[key] = entry
        return entry

    @staticmethod
    def _inspect_backing(path, spec, reader=None, owned=False, expected_sha256=None):
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str) or len(expected_sha256) != 64 or any(c not in "0123456789abcdefABCDEF" for c in expected_sha256):
                raise ValueError("expected backing SHA-256 must be a 64-character hex string")
            expected_sha256 = expected_sha256.lower()
        path = Path(path).resolve(strict=True)
        with path.open("rb") as stream:
            signature = _signature(os.fstat(stream.fileno()))
            if path.suffix.lower() == ".npy" and reader is None:
                shape, fortran, dtype = _header(stream, np.lib.format.read_magic(stream))
                if FrameSpec(tuple(shape), dtype) != spec:
                    raise ValueError("backing shape/dtype differs from FrameSpec")
                offset = stream.tell()
                if offset + spec.nbytes > signature[2]:
                    raise ValueError("truncated NPY backing")
                return _Backing(path, signature, True, None, offset, fortran, owned, expected_sha256)
        if reader is None:
            raise ValueError("non-NPY backing requires an explicit reader")
        return _Backing(path, signature, False, reader, owned=owned, expected_sha256=expected_sha256)

    def register_source(self, key, path, spec, reader=None, *, expected_sha256=None):
        backing = self._inspect_backing(path, spec, reader, expected_sha256=expected_sha256)
        with self._cv:
            self._check_open()
            existing = self._catalog.get(key)
            if existing is not None:
                if existing.discarded:
                    raise FrameStoreError("frame version has been discarded")
                if existing.handle.spec == spec and existing.original == backing:
                    return existing.handle
                raise FrameStoreError("immutable source version has conflicting backing")
            entry = self._new(key, spec)
            entry.original = entry.backing = backing
            self._event("register_source", entry)
            return entry.handle

    @staticmethod
    def _validate_host(array, spec):
        if not isinstance(array, np.ndarray) or FrameSpec.from_array(array) != spec:
            raise ValueError("host array differs from FrameSpec")

    def _validate_device(self, tensor, spec):
        if FrameSpec(tuple(tensor.shape), tensor.dtype) != spec or int(tensor.nbytes) != spec.nbytes:
            raise ValueError("device tensor differs from FrameSpec")
        if int(tensor.device_id) != self.device_id:
            raise ValueError("device tensor belongs to a different GPU")
        if hasattr(self._backend, "owns") and not self._backend.owns(tensor):
            raise ValueError("device tensor belongs to a different job allocation domain")

    def retain(self, handle, count=1):
        _nonnegative(count, "count")
        with self._cv:
            self._check_open()
            self._lookup(handle).references += count

    def release(self, handle, count=1):
        _nonnegative(count, "count")
        with self._cv:
            entry = self._lookup(handle)
            if count > entry.references:
                raise FrameStoreError("logical reference underflow")
            entry.references -= count
            self._cv.notify_all()

    def set_next_use(self, handle, sequence_or_none):
        if sequence_or_none is not None:
            _nonnegative(sequence_or_none, "next use")
        with self._cv:
            self._lookup(handle).next_use = sequence_or_none

    def discard(self, handle):
        """Invalidate a DAG-dead version; drain prior users before freeing it.

        This is an explicit last-use declaration, including any outstanding
        logical future refs. The catalog retains the identity tombstone and
        refuses later acquisition/publication of the same immutable version.
        Existing leases and queued persistence still complete safely.
        """
        with self._cv:
            self._check_open()
            entry = self._lookup(handle, allow_discarded=True)
            entry.discarded = True
            entry.references = 0
            self._event("discard", entry)
            try:
                self._maybe_discard(entry)
            except BaseException as exc:
                self._errors.append(exc)
                raise
            finally:
                self._cv.notify_all()

    def _delete_owned(self, path):
        if not path.is_relative_to(self.temp_root):
            raise FrameStoreError("owned temporary escaped cleanup boundary")
        # Even a job temp becomes protected if explicitly registered as an
        # original source later. Registration never confers deletion rights.
        protected = any(e.original is not None and e.original.path == path
                        for e in self._catalog.values())
        if not protected:
            path.unlink(missing_ok=True)
        self._owned_paths.discard(path)

    def _maybe_discard(self, entry):
        if not entry.discarded or entry.pins or entry.producer or entry.loading or entry.retiring:
            return
        if entry.host is not None:
            entry.host = None
            self._ram_used -= entry.handle.spec.nbytes
        if entry.device is not None:
            self._retire(entry)
            return
        for path in tuple(entry.owned_paths):
            self._delete_owned(path)
            entry.owned_paths.discard(path)
        if entry.backing is not None and entry.backing.owned:
            entry.backing = entry.original

    def _track_lease(self, entry, change):
        held = getattr(self._workers_local, "held", None)
        if held is None:
            held = self._workers_local.held = {}
        token = entry.handle._token
        count = held.get(token, (entry, 0))[1] + change
        if count:
            held[token] = entry, count
        else:
            held.pop(token, None)

    def _same_thread_reserved(self, device):
        tier = "device" if device else "host"
        held = getattr(self._workers_local, "held", {})
        size = sum(e.handle.spec.nbytes for e, _ in held.values()
                   if getattr(e, tier) is not None)
        size += sum(p._entry.handle.spec.nbytes for p in self._producers
                    if p._device == device and p._owner_thread == threading.get_ident())
        if device:
            size += getattr(self._workers_local, "workspace_bytes", 0)
        return size

    @staticmethod
    def _device_pins(entry):
        return entry.pins - (entry.save_pins if entry.host is not None else 0)

    def _candidate(self, tier, *, exclude=frozenset()):
        choices = [e for e in self._catalog.values() if getattr(e, tier) is not None
                   and id(e) not in exclude
                   and not (self._device_pins(e) if tier == "device" else e.pins)
                   and not (e.producer or e.loading or e.retiring or e.discarded)]
        # Future-distance first, old LRU when no hint. Logical refs do not pin:
        # storage may spill while its immutable identity/backing remains valid.
        return max(choices, key=lambda e: (e.next_use is None,
                   e.next_use if e.next_use is not None else 0, -e.touch), default=None)

    def _reserve_gpu(self, nbytes, *, allow_tail=False):
        if nbytes > self.gpu_budget_bytes:
            raise CapacityError("frame/workspace exceeds global GPU budget")
        soft_limit = (
            max(nbytes, self.gpu_budget_bytes - self._arena_tail_reserve_bytes)
            if (not allow_tail and self._arena_tail_reserve_bytes and nbytes <= 512 * 1024**2)
            else self.gpu_budget_bytes
        )
        if (self.mover_enabled and not getattr(self._workers_local, "mover", False)
                and self._reserve_gpu_from_mover(nbytes, soft_limit)):
            return
        while True:
            with self._cv:
                self._check_open()
                if self._same_thread_reserved(True) + nbytes > self.gpu_budget_bytes:
                    raise CapacityError("pinned inputs/outputs/workspaces in this thread exceed global GPU budget")
                if self._gpu_used + nbytes <= soft_limit:
                    self._gpu_used += nbytes
                    self._gpu_peak = max(self._gpu_peak, self._gpu_used)
                    return
                pending_release = sum(e.handle.spec.nbytes for e in self._retiring_entries) + self._workspace_pending_bytes
                if self._gpu_used + nbytes - pending_release <= soft_limit:
                    # Already scheduled enough retirement. Do not evict extra
                    # useful frames just because native consumers are pending.
                    self._wait()
                    continue
                entry = self._candidate("device")
                if entry is None:
                    if not pending_release and self._gpu_used + nbytes <= self.gpu_budget_bytes:
                        self._gpu_used += nbytes
                        self._gpu_peak = max(self._gpu_peak, self._gpu_used)
                        return
                    self._wait()
                    continue
                entry.loading = True
            started = time.monotonic()
            try:
                self._spill(entry, from_device=True)
                with self._cv:
                    self._retire(entry)
            finally:
                with self._cv:
                    entry.loading = False
                    self._cv.notify_all()
                owner = "compute" if threading.get_ident() == self._compute_owner_thread else "background"
                self._tier_time("evict_for_gpu_" + owner, entry.handle.spec.nbytes, time.monotonic() - started)

    def _reserve_ram(self, nbytes):
        if nbytes > self.ram_budget_bytes:
            raise CapacityError("full host gather exceeds RAM cache budget")
        if (self.mover_enabled and not getattr(self._workers_local, "mover", False)
                and not getattr(self._workers_local, "active", False)
                and self._reserve_ram_from_mover(nbytes)):
            return
        while True:
            with self._cv:
                self._check_open()
                if self._same_thread_reserved(False) + nbytes > self.ram_budget_bytes:
                    raise CapacityError("pinned host frames in this thread exceed RAM cache budget")
                if self._ram_used + nbytes <= self.ram_budget_bytes:
                    self._ram_used += nbytes
                    self._ram_peak = max(self._ram_peak, self._ram_used)
                    return
                entry = self._candidate("host")
                if entry is None:
                    self._wait()
                    continue
                entry.loading = True
            try:
                self._spill(entry, from_device=False)
                with self._cv:
                    entry.host = None
                    self._ram_used -= entry.handle.spec.nbytes
            finally:
                with self._cv:
                    entry.loading = False
                    self._cv.notify_all()

    @contextmanager
    def _transient(self, nbytes):
        if nbytes > self.transient_budget_bytes:
            raise CapacityError("chunk exceeds transient RAM budget")
        with self._cv:
            while self._transient_used + nbytes > self.transient_budget_bytes:
                self._wait()
            self._transient_used += nbytes
            self._transient_peak = max(self._transient_peak, self._transient_used)
        try:
            yield
        finally:
            with self._cv:
                self._transient_used -= nbytes
                self._cv.notify_all()

    def _retire(self, entry):
        if entry.retiring or entry.device is None:
            return
        entry.retiring = True
        tensor = entry.device
        self._retiring_entries.append(entry)
        def retire():
            nonlocal tensor
            # Budget remains charged until every native consumer is safe.
            try:
                tensor.synchronize()
            except BaseException as exc:
                with self._cv:
                    self._errors.append(exc)
                    self._cv.notify_all()
                raise
            with self._cv:
                entry.device = None
                tensor = None
                entry.retiring = False
                self._retiring_entries.remove(entry)
                self._gpu_used -= entry.handle.spec.nbytes
                self._event("retire_device", entry)
                try:
                    self._maybe_discard(entry)
                except BaseException as exc:
                    self._errors.append(exc)
                    raise
                finally:
                    self._cv.notify_all()
        self._retire_futures.append(self._retirement.submit(retire))

    def reserve_producer(self, key, spec, *, device=True):
        if device:
            self._reserve_gpu(spec.nbytes, allow_tail=spec.nbytes > 512 * 1024**2)
        else:
            self._reserve_ram(spec.nbytes)
        return self._finish_reservation(key, spec, device)

    def demote_to_host(self, handle):
        """Spill an unpinned device entry to host/backing and retire its GPU slice."""
        with self._cv:
            self._check_open()
            entry = self._lookup(handle)
            if entry.device is None or entry.pins or entry.producer or entry.loading or entry.retiring or entry.discarded:
                return False
            entry.loading = True
        try:
            self._spill(entry, from_device=True)
            with self._cv:
                self._retire(entry)
            return True
        finally:
            with self._cv:
                entry.loading = False
                self._cv.notify_all()

    def _release_parked_locked(self, entry):
        if (entry.pins or entry.producer or entry.loading
                or entry.discarded or entry.backing is None):
            return
        released = False
        nbytes = entry.handle.spec.nbytes
        if entry.host is not None:
            entry.host = None
            self._ram_used -= nbytes
            released = True
        if entry.device is not None and not entry.retiring:
            self._retire(entry)
            released = True
        if not released:
            return
        self._counters["park_released"] += 1
        self._last_park_release_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        self._event("park_release", entry)
        self._cv.notify_all()

    def _submit_park_locked(self, entry):
        nbytes = entry.handle.spec.nbytes
        started = time.monotonic()

        def _park_done(future):
            elapsed = time.monotonic() - started
            with self._cv:
                self._park_inflight_bytes -= nbytes
                if not future.cancelled() and future.exception() is None:
                    self._tier_time("park_writeback", nbytes, elapsed)
                    self._release_parked_locked(entry)
                self._pump_parks_locked()

        self._park_inflight_bytes += nbytes
        try:
            ticket = self.request_save(
                entry.handle,
                self._new_temp_path(),
                required=False,
                retention="temporary",
                _after_unpin=_park_done,
                _block=False,
                _cache_spill=True,
            )
        except BaseException:
            self._park_inflight_bytes -= nbytes
            raise
        if ticket is None:
            self._park_inflight_bytes -= nbytes
            return False
        return True

    def _pump_parks_locked(self):
        if self._closed or self._closing or self._errors:
            return
        while self._park_pending:
            entry = self._park_pending[0]
            if entry.discarded:
                self._park_pending.popleft()
                continue
            if entry.backing is not None:
                self._park_pending.popleft()
                self._counters["park_backed"] += 1
                self._release_parked_locked(entry)
                continue
            if entry.device is None and entry.host is None:
                self._park_pending.popleft()
                raise FrameStoreError("parked pending frame lost resident and backing storage")
            nbytes = entry.handle.spec.nbytes
            limit = max(nbytes, self._park_inflight_limit if self._park_inflight_limit is not None else nbytes)
            if self._park_inflight_bytes + nbytes > limit and self._park_inflight_bytes > 0:
                break
            self._park_pending.popleft()
            try:
                submitted = self._submit_park_locked(entry)
            except BaseException:
                self._park_pending.appendleft(entry)
                raise
            if not submitted:
                self._park_pending.appendleft(entry)
                break

    def park(self, handle):
        """Persist a far-future frame to owned temp backing without blocking compute."""
        if getattr(self._workers_local, "held", None) or getattr(self._workers_local, "workspace_bytes", 0):
            raise FrameStoreError("park cannot be called while holding frame or workspace leases")
        with self._cv:
            self._check_open()
            if any(p._owner_thread == threading.get_ident() for p in self._producers):
                raise FrameStoreError("park cannot be called while holding a producer reservation")
            self._pump_parks_locked()
            entry = self._lookup(handle)
            if entry.parked:
                return "noop"
            nbytes = entry.handle.spec.nbytes
            if self._park_inflight_limit is None:
                self._park_inflight_limit = max(nbytes, min(2 * 1024**3, self.gpu_budget_bytes // 16))
            limit = max(nbytes, self._park_inflight_limit)
            if entry.backing is not None:
                entry.parked = True
                self._counters["parked_count"] += 1
                self._counters["parked_bytes"] += nbytes
                self._counters["park_backed"] += 1
                self._release_parked_locked(entry)
                return "backed"
            if entry.device is None and entry.host is None:
                raise FrameStoreError("cannot park frame without resident or backing storage")
            entry.parked = True
            self._counters["parked_count"] += 1
            self._counters["parked_bytes"] += nbytes
            if not self._park_pending and (self._park_inflight_bytes + nbytes <= limit or self._park_inflight_bytes == 0):
                try:
                    if self._submit_park_locked(entry):
                        return "queued"
                except BaseException:
                    entry.parked = False
                    self._counters["parked_count"] -= 1
                    self._counters["parked_bytes"] -= nbytes
                    raise
            self._park_pending.append(entry)
            self._counters["park_deferred"] += 1
            if len(self._park_pending) > self._counters["park_pending_peak"]:
                self._counters["park_pending_peak"] = len(self._park_pending)
            return "deferred"


    def reclaim_gpu_contiguous(self, nbytes, *, protected=(), force_one=False, drain_idle=False, wait_busy=True):
        """Coalesce confirmed idle cache slices; never grow a fixed arena.

        Called before fresh allocations or after an unpublished failure.
        Accumulating operators may prepare once before mutation, not replay.
        Native scratch and
        pinned/producer frames remain charged; actual largest free space,
        rather than refunded logical byte counts, determines readiness.
        """
        _nonnegative(nbytes, "contiguous GPU request")
        if self.mover_enabled and not getattr(self._workers_local, "mover", False):
            return self._mover_call(lambda: self.reclaim_gpu_contiguous(
                nbytes, protected=protected, force_one=force_one, drain_idle=drain_idle, wait_busy=wait_busy))
        protected = {h._token for h in protected}
        reclaimed = False
        busy_deadline = None
        while True:
            with self._cv:
                self._check_open()
                arena = self._backend.info().get("gpu_arena", {})
                if not arena.get("budget_bytes") or "largest_free_bytes" not in arena:
                    return False
                if arena.get("poisoned"):
                    raise FrameStoreError("fixed GPU arena retirement is unsafe")
                if nbytes > arena['budget_bytes']:
                    return False
                if (not drain_idle and arena["largest_free_bytes"] >= nbytes
                        and (reclaimed or not force_one)):
                    return reclaimed
                if self._retiring_entries or self._workspace_pending_bytes:
                    self._wait()
                    continue
                choices = [e for e in self._catalog.values() if e.device is not None
                           and not (self._device_pins(e) or e.producer or e.loading or e.retiring or e.discarded)
                           and e.handle._token not in protected]
                entry = max(choices, key=lambda e: (e.next_use is None,
                            e.next_use if e.next_use is not None else 0, -e.touch), default=None)
                if entry is None:
                    # Frames pinned by queued saves/exports or loading become idle
                    # without compute progress. Wait for them (bounded) instead of
                    # failing a job whose arena can coalesce moments later.
                    busy = any(e.device is not None and (e.pins or e.loading)
                               and not (e.producer or e.retiring or e.discarded)
                               and e.handle._token not in protected for e in self._catalog.values())
                    if busy and wait_busy:
                        if busy_deadline is None:
                            busy_deadline = time.monotonic() + RECLAIM_BUSY_WAIT_SECONDS
                        left = busy_deadline - time.monotonic()
                        if left > 0:
                            self._wait(min(left, 1.0))
                            continue
                    return reclaimed and arena["largest_free_bytes"] >= nbytes
                entry.loading = True
            try:
                self._spill(entry, from_device=True)
                with self._cv:
                    self._retire(entry)
                    reclaimed = True
                    self._event("arena_cache_reclaim", entry, requested_bytes=nbytes,
                                largest_before_bytes=arena["largest_free_bytes"])
            finally:
                with self._cv:
                    entry.loading = False
                    self._cv.notify_all()

    def _finish_reservation(self, key, spec, device):
        try:
            with self._cv:
                entry = self._new(key, spec)
                entry.producer, entry.pins = True, 1
                reservation = ProducerReservation(self, entry, device)
                self._producers.add(reservation)
                return reservation
        except BaseException:
            with self._cv:
                if device:
                    self._gpu_used -= spec.nbytes
                else:
                    self._ram_used -= spec.nbytes
                self._cv.notify_all()
            raise

    def try_reserve_producer(self, key, spec, *, device=True):
        """Immediately reserve currently free output bytes, or return None.

        This does not evict storage or wait for capacity/retirement. Native
        components can choose admitted host/disk transport when no complete
        device output fits; numerical operators still execute on CUDA.
        """
        if not isinstance(key, FrameKey) or not isinstance(spec, FrameSpec):
            raise TypeError("FrameKey and FrameSpec are required")
        with self._cv:
            self._check_open()
            if key in self._catalog:
                raise FrameStoreError("an immutable frame version already exists")
            if device:
                soft_limit = (
                    max(spec.nbytes, self.gpu_budget_bytes - self._arena_tail_reserve_bytes)
                    if (self._arena_tail_reserve_bytes and spec.nbytes <= 512 * 1024**2)
                    else self.gpu_budget_bytes
                )
                if self._gpu_used + spec.nbytes > soft_limit:
                    return None
                self._gpu_used += spec.nbytes
                self._gpu_peak = max(self._gpu_peak, self._gpu_used)
            else:
                if self._ram_used + spec.nbytes > self.ram_budget_bytes:
                    return None
                self._ram_used += spec.nbytes
                self._ram_peak = max(self._ram_peak, self._ram_used)
            return self._finish_reservation(key, spec, device)

    @property
    def transfer_context(self):
        """Job's shared native allocation/transfer accounting domain."""
        return self._backend

    def transient_workspace(self, nbytes):
        """Admission for decoder/transport scratch beyond yielded byte chunks."""
        _nonnegative(nbytes, "transient workspace bytes")
        return self._transient(nbytes)

    def reserve_disk_producer(self, key, spec):
        """Own an unpublished temporary output without full-frame RAM/VRAM."""
        with self._cv:
            entry = self._new(key, spec)
            entry.producer, entry.pins = True, 1
            reservation = DiskProducerReservation(self, entry)
            self._producers.add(reservation)
        try:
            reservation._initialize()
            return reservation
        except BaseException:
            reservation.abort()
            raise

    def publish_device(self, key, tensor, *, retain=0):
        spec = FrameSpec(tuple(tensor.shape), tensor.dtype)
        with self.reserve_producer(key, spec) as reservation:
            return reservation.publish(tensor, retain=retain)

    def publish_host(self, key, array, *, retain=0):
        spec = FrameSpec.from_array(array)
        _nonnegative(retain, "retain")
        if spec.nbytes <= self.ram_budget_bytes:
            try:
                with self.reserve_producer(key, spec, device=False) as reservation:
                    value = np.array(array, order="C", copy=True)
                    return reservation.publish(value, retain=retain)
            except MemoryError:
                with self._cv:
                    self._counters["allocation_failures"] += 1
        # Input was explicitly supplied by the client. Preserve its bits by
        # streaming to owned backing instead of retaining an unbudgeted copy.
        with self._cv:
            entry = self._new(key, spec)
            entry.host, entry.pins, entry.producer = array, 1, True
        try:
            path = self._new_temp_path()
            self._write_npy(entry, path, temporary=True)
            with self._cv:
                entry.backing = self._inspect_backing(path, spec, owned=True)
                entry.host = None
                entry.pins, entry.producer = 0, False
                entry.references = retain
                self._event("publish_disk", entry)
                self._cv.notify_all()
                return entry.handle
        except BaseException:
            with self._cv:
                self._catalog.pop(key, None)
                self._cv.notify_all()
            raise

    def _new_temp_path(self):
        return self.temp_root / (uuid.uuid4().hex + ".npy")

    # Background mover. One thread decides; disk reads run on the prefetch pool.
    # Compute never does I/O or eviction. Adaptive reads may decode/upload
    # bounded chunks in the existing background pool, with GPU bytes reserved
    # by the mover before starting. RAM remains the capacity fallback.
    @contextmanager
    def host_scratch(self, nbytes):
        """Charge short-lived streaming buffers against the RAM budget."""
        _nonnegative(nbytes, "host scratch")
        self._reserve_ram(nbytes)
        try:
            yield
        finally:
            with self._cv:
                self._ram_used -= nbytes
                self._cv.notify_all()

    def set_wanted(self, handles):
        """Name the next frames in loop order; the mover keeps them ahead of compute."""
        with self._cv:
            self._check_open()
            entries = [self._lookup(h, allow_discarded=True) for h in handles]
            self._wanted = tuple(e for e in entries if not e.discarded)
            self._cv.notify_all()

    def _reserve_gpu_from_mover(self, nbytes, soft_limit):
        token = object()
        with self._cv:
            try:
                while True:
                    self._check_open()
                    if self._closing:
                        # Draining worker after the mover has stopped: use the direct path.
                        return False
                    if self._same_thread_reserved(True) + nbytes > self.gpu_budget_bytes:
                        raise CapacityError("pinned inputs/outputs/workspaces in this thread exceed global GPU budget")
                    if self._gpu_used + nbytes <= soft_limit:
                        self._gpu_used += nbytes
                        self._gpu_peak = max(self._gpu_peak, self._gpu_used)
                        return True
                    pending = sum(e.handle.spec.nbytes for e in self._retiring_entries) + self._workspace_pending_bytes
                    if (not pending and self._gpu_used + nbytes <= self.gpu_budget_bytes
                            and self._candidate("device") is None
                            and not any(e.loading for e in self._catalog.values())):
                        self._gpu_used += nbytes
                        self._gpu_peak = max(self._gpu_peak, self._gpu_used)
                        return True
                    self._mover_needs[token] = nbytes - soft_limit
                    self._cv.notify_all()
                    self._wait(0.05)
            finally:
                self._mover_needs.pop(token, None)

    def _reserve_ram_from_mover(self, nbytes):
        token = object()
        with self._cv:
            try:
                while True:
                    self._check_open()
                    if self._closing:
                        return False
                    if self._same_thread_reserved(False) + nbytes > self.ram_budget_bytes:
                        raise CapacityError("pinned host frames in this thread exceed RAM cache budget")
                    if self._ram_used + nbytes <= self.ram_budget_bytes:
                        self._ram_used += nbytes
                        self._ram_peak = max(self._ram_peak, self._ram_used)
                        return True
                    self._mover_ram_needs[token] = nbytes
                    self._cv.notify_all()
                    self._wait(0.05)
            finally:
                self._mover_ram_needs.pop(token, None)

    def _mover_call(self, function):
        """Run one storage operation on the mover and wait for its result."""
        done = threading.Event()
        box = {}

        def call():
            try:
                box["value"] = function()
            except BaseException as error:
                box["error"] = error
            finally:
                done.set()
                with self._cv:
                    self._cv.notify_all()

        with self._cv:
            self._check_open()
            self._mover_calls.append(call)
            self._cv.notify_all()
            while not done.is_set():
                self._wait(0.05)
                if self._closing:
                    self._check_open()
                    if not self._mover_thread.is_alive():
                        raise FrameStoreError("frame-store mover stopped")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    @contextmanager
    def quiet_uploads(self):
        """Hold uploads of frames nobody is waiting for, so room made for compute stays free."""
        with self._cv:
            self._mover_quiet += 1
        try:
            yield
        finally:
            with self._cv:
                self._mover_quiet -= 1
                self._cv.notify_all()

    def drain_device(self):
        """Give the device to the next operator. Clean frames are dropped; dirty
        frames go to RAM while it lasts, and only the rest is written."""
        if not self.mover_enabled:
            return self.reclaim_gpu_contiguous(self.gpu_budget_bytes, drain_idle=True, wait_busy=False)
        with self._cv:
            self._mover_draining = True
            self._cv.notify_all()
            try:
                while (self._candidate("device") is not None or self._retiring_entries
                       or any(e.loading and e.device is not None for e in self._catalog.values())):
                    self._check_open()
                    self._wait(0.05)
            finally:
                self._mover_draining = False
                self._cv.notify_all()

    def _mover_drain_step_locked(self):
        while True:
            victim = self._candidate("device")
            if victim is None:
                return None
            if victim.host is not None or victim.backing is not None:
                self._retire(victim)
                self._event("mover_left_device", victim)
                continue
            nbytes = victim.handle.spec.nbytes
            while self._ram_used + nbytes > self.ram_budget_bytes:
                clean = [e for e in self._catalog.values() if e.host is not None and e.backing is not None and not e.pins
                         and not (e.producer or e.loading or e.retiring or e.discarded)]
                if not clean:
                    break
                drop = max(clean, key=lambda e: (e.next_use is None, e.next_use if e.next_use is not None else 0, -e.touch))
                drop.host = None
                self._ram_used -= drop.handle.spec.nbytes
                self._event("evict_redundant_ram", drop)
            if self._ram_used + nbytes <= self.ram_budget_bytes:
                self._ram_used += nbytes
                self._ram_peak = max(self._ram_peak, self._ram_used)
                victim.loading = True
                return lambda: self._mover_copy_down(victim, retire=True)
            if self._mover_writes >= self._mover_write_limit:
                return None
            self._mover_submit_write_locked(victim, self._mover_spill_device)

    def _mover_will_host_locked(self, entry):
        # A writer only waits when RAM is free now. Freeing RAM may itself need a
        # writer, so waiting for that would deadlock the pool; it streams instead.
        return (self.mover_enabled and not self._closing and entry.device is not None and entry.host is None
                and any(item is entry for item in self._mover_saves)
                and self._ram_used + entry.handle.spec.nbytes <= self.ram_budget_bytes
                and self._mover_thread.is_alive())

    def _mover_main(self):
        self._workers_local.active = True
        self._workers_local.mover = True
        while True:
            with self._cv:
                if self._closed or self._closing or self._errors:
                    return
                job = self._mover_plan_locked()
                if job is None:
                    self._cv.wait(0.05)
                    continue
            try:
                job()
            except BaseException as exc:
                with self._cv:
                    self._errors.append(exc)
                    self._cv.notify_all()
                return

    def _mover_free_ram_locked(self, nbytes, protect):
        """True once nbytes fit. Drops redundant copies; dirty frames flush in the background."""
        while self._ram_used + nbytes > self.ram_budget_bytes:
            victim = self._candidate("host", exclude=protect)
            if victim is None:
                return False
            if victim.device is None and victim.backing is None:
                if self._mover_writes < self._mover_write_limit:
                    self._mover_submit_write_locked(victim, self._mover_flush_host)
                return False
            victim.host = None
            self._ram_used -= victim.handle.spec.nbytes
            self._event("evict_redundant_ram", victim)
        return True

    def _mover_submit_write_locked(self, entry, function):
        entry.loading = True
        self._mover_writes += 1
        future = self._writers.submit(function, entry)
        self._prefetch_futures.append(future)
        future.add_done_callback(lambda f, entry=entry: self._mover_write_done(entry, f))

    def _mover_write_done(self, entry, future):
        with self._cv:
            entry.loading = False
            self._mover_writes -= 1
            if not future.cancelled() and future.exception() is not None:
                self._errors.append(future.exception())
            try:
                self._maybe_discard(entry)
            except BaseException as exc:
                self._errors.append(exc)
            self._cv.notify_all()

    def _mover_leave_device_locked(self, victim):
        """One device eviction. Returns a job for the mover thread, or None."""
        nbytes = victim.handle.spec.nbytes
        if victim.host is not None:
            self._retire(victim)
            self._event("mover_left_device", victim)
            return lambda: None
        if self._ram_used + nbytes <= self.ram_budget_bytes:
            self._ram_used += nbytes
            self._ram_peak = max(self._ram_peak, self._ram_used)
            victim.loading = True
            return lambda: self._mover_copy_down(victim, retire=True)
        if victim.backing is not None:
            self._retire(victim)
            self._event("mover_left_device", victim)
            return lambda: None
        if self._mover_writes < self._mover_write_limit:
            self._mover_submit_write_locked(victim, self._mover_spill_device)
        return None

    def _mover_plan_locked(self):
        """Choose one movement. Returns a callable, or None when nothing is due."""
        if self._mover_calls:
            return self._mover_calls.popleft()
        urgent = deque(e for e in self._urgent if not e.discarded
                       and (e.device is None or e.retiring or e.loading))
        self._urgent = urgent
        urgent_ids = {id(e) for e in urgent}
        keep = urgent_ids | {id(e) for e in self._wanted}
        # Saves first: a frame that reaches RAM can leave the device at once.
        while self._mover_saves:
            entry = self._mover_saves[0]
            if entry.device is None or entry.host is not None or entry.retiring:
                self._mover_saves.popleft()
                continue
            if entry.loading or entry.producer:
                break
            nbytes = entry.handle.spec.nbytes
            if nbytes > self.ram_budget_bytes:
                self._mover_saves.popleft()
                continue
            if not self._mover_free_ram_locked(nbytes, keep):
                break
            self._mover_saves.popleft()
            self._ram_used += nbytes
            self._ram_peak = max(self._ram_peak, self._ram_used)
            entry.loading = True
            return lambda: self._mover_copy_down(entry, retire=False)
        if self._mover_draining:
            return self._mover_drain_step_locked()
        for nbytes in tuple(self._mover_ram_needs.values()):
            self._mover_free_ram_locked(nbytes, keep)
        reserve = max(0, max(self._prefetch_compute_reserve, self._arena_tail_reserve_bytes) - self._workspace_bytes)
        pending = sum(e.handle.spec.nbytes for e in self._retiring_entries) + self._workspace_pending_bytes
        free = self.gpu_budget_bytes - self._gpu_used
        # Stored without current usage: a stale request must not evict a second frame
        # after retirement has already made room.
        need = max((self._gpu_used + value for value in self._mover_needs.values()), default=0)
        if need > pending or free + pending < reserve:
            victim = self._candidate("device", exclude=keep)
            if victim is None and need > pending:
                victim = self._candidate("device", exclude=urgent_ids)
            if victim is not None:
                job = self._mover_leave_device_locked(victim)
                if job is not None:
                    return job
        for entry in (*urgent, *self._wanted):
            if (entry.discarded or entry.producer or entry.loading or entry.retiring
                    or entry.device is not None or entry.move_error is not None):
                continue
            nbytes = entry.handle.spec.nbytes
            bounded = entry.backing is not None and (entry.backing.npy or hasattr(entry.backing.reader, 'read_bytes'))
            if (self.adaptive_transfers and entry.host is None and bounded and not entry.direct_staging_fallback
                    and self._mover_reads < self._mover_read_limit
                    and (id(entry) in urgent_ids or not (self._mover_needs or self._mover_quiet))
                    and self._gpu_used + nbytes + (0 if id(entry) in urgent_ids else reserve) <= self.gpu_budget_bytes):
                # Reserve in the same domain as frames/workspaces. The worker
                # uses the original bounded reader/conversion and transfer
                # slots, and publishes only after the whole upload is queued.
                self._gpu_used += nbytes
                self._gpu_peak = max(self._gpu_peak, self._gpu_used)
                self._mover_reads += 1
                entry.loading = True
                try:
                    future = self._prefetch.submit(self._mover_direct_upload, entry)
                except BaseException:
                    self._gpu_used -= nbytes
                    self._mover_reads -= 1
                    entry.loading = False
                    raise
                self._prefetch_futures.append(future)
                future.add_done_callback(lambda f, entry=entry: self._mover_direct_done(entry, f))
                continue
            # A frame larger than the whole RAM budget has no RAM path; upload it directly.
            if entry.host is None and nbytes <= self.ram_budget_bytes:
                if entry.backing is None or self._mover_reads >= self._mover_read_limit:
                    continue
                protect = keep if id(entry) not in urgent_ids else urgent_ids
                if not self._mover_free_ram_locked(nbytes, protect):
                    continue
                self._ram_used += nbytes
                self._ram_peak = max(self._ram_peak, self._ram_used)
                entry.loading = True
                self._mover_reads += 1
                future = self._prefetch.submit(self._mover_read, entry)
                self._prefetch_futures.append(future)
                future.add_done_callback(lambda f, entry=entry: self._mover_read_done(entry, f))
                continue
            if entry.host is None and entry.backing is None:
                continue
            # While compute waits for room, upcoming frames stay in RAM. Bringing them
            # back would undo the eviction that is making that room.
            if id(entry) not in urgent_ids and (self._mover_needs or self._mover_quiet):
                continue
            # A frame compute is waiting on does not yield to speculative headroom.
            if self._gpu_used + nbytes + (0 if id(entry) in urgent_ids else reserve) <= self.gpu_budget_bytes:
                self._gpu_used += nbytes
                self._gpu_peak = max(self._gpu_peak, self._gpu_used)
                entry.loading = True
                return lambda: self._mover_upload(entry)
            if pending:
                continue
            victim = self._candidate("device", exclude=keep)
            if victim is None and id(entry) in urgent_ids:
                victim = self._candidate("device", exclude=urgent_ids)
            if victim is not None:
                job = self._mover_leave_device_locked(victim)
                if job is not None:
                    return job
        return None

    def _mover_copy_down(self, entry, *, retire):
        """Device to RAM, already admitted. A pending save then reads RAM."""
        nbytes = entry.handle.spec.nbytes
        started = time.monotonic()
        try:
            if self._can_download_whole(entry):
                array = self._download_whole(entry)
            else:
                array = np.empty(entry.handle.spec.shape, dtype=entry.handle.spec.dtype)
                self._fill_array(entry, array)
            array.flags.writeable = False
        except BaseException:
            with self._cv:
                self._ram_used -= nbytes
                entry.loading = False
                self._cv.notify_all()
            raise
        with self._cv:
            entry.host = array
            self._event("spill_ram", entry)
            if retire:
                self._retire(entry)
            entry.loading = False
            self._maybe_discard(entry)
            self._cv.notify_all()
        self._tier_time("spill_ram", nbytes, time.monotonic() - started)
        self._tier_time("evict_for_gpu_background", nbytes, time.monotonic() - started)

    def _mover_spill_device(self, entry):
        """RAM is full of frames needed sooner: this one goes straight to disk."""
        self._workers_local.active = True
        started = time.monotonic()
        try:
            self._spill(entry, from_device=True)
            with self._cv:
                self._retire(entry)
        finally:
            self._workers_local.active = False
            self._tier_time("evict_for_gpu_background", entry.handle.spec.nbytes, time.monotonic() - started)

    def _mover_flush_host(self, entry):
        self._workers_local.active = True
        started = time.monotonic()
        try:
            self._spill(entry, from_device=False)
            with self._cv:
                entry.host = None
                self._ram_used -= entry.handle.spec.nbytes
        finally:
            self._workers_local.active = False
            self._tier_time("evict_host_background", entry.handle.spec.nbytes, time.monotonic() - started)

    def _mover_read(self, entry):
        self._workers_local.active = True
        started = time.monotonic()
        try:
            self._load_host(entry, pre_reserved=True)
        except MemoryError:
            with self._cv:
                self._event("mover_read_deferred", entry, reason="host_allocation_pressure")
        except Exception as error:
            # Not a job failure yet: only a consumer that needs this frame sees it.
            with self._cv:
                entry.move_error = error
                self._cv.notify_all()
        finally:
            self._tier_time("hydrate_host_from_backing", entry.handle.spec.nbytes, time.monotonic() - started)
            self._workers_local.active = False

    def _mover_read_done(self, entry, future):
        with self._cv:
            entry.loading = False
            self._mover_reads -= 1
            if future.cancelled():
                # Never started: refund the RAM admitted for it.
                self._ram_used -= entry.handle.spec.nbytes
            elif future.exception() is not None:
                self._errors.append(future.exception())
            try:
                self._maybe_discard(entry)
            except BaseException as exc:
                self._errors.append(exc)
            self._cv.notify_all()

    def _mover_direct_upload(self, entry):
        """One reserved direct input; never runs on the compute thread."""
        self._workers_local.active = True
        try:
            self._load_device(entry, pre_reserved=True)
            with self._cv:
                self._counters['direct_source_uploads'] += 1
                self._event('direct_source_uploaded', entry)
        except MemoryError as error:
            # _load_device refunds/retire-charges the failed allocation. Do
            # not wait on mover RPC from this worker: close may stop the mover
            # before joining workers. Staged upload already has arena reclaim.
            with self._cv:
                if str(error).startswith('fixed_gpu_arena_exhausted'):
                    entry.direct_staging_fallback = True
                    self._counters['direct_source_fallbacks'] += 1
                    self._event('direct_source_fallback', entry, reason='arena_fragmentation')
                else:
                    entry.move_error = error
        except Exception as error:
            with self._cv:
                entry.move_error = error
        finally:
            self._workers_local.active = False

    def _mover_direct_done(self, entry, future):
        with self._cv:
            entry.loading = False
            self._mover_reads -= 1
            if future.cancelled():
                # The worker never started, so it has not refunded GPU bytes.
                self._gpu_used -= entry.handle.spec.nbytes
            elif future.exception() is not None:
                self._errors.append(future.exception())
            try:
                self._maybe_discard(entry)
            except BaseException as error:
                self._errors.append(error)
            self._cv.notify_all()

    def _mover_upload(self, entry):
        try:
            self._load_device(entry, pre_reserved=True)
            with self._cv:
                # One tier at a time: RAM is freed for the next frames.
                if entry.host is not None and not entry.save_pins:
                    entry.host = None
                    self._ram_used -= entry.handle.spec.nbytes
        except MemoryError as error:
            # _load_device has refunded its allocation. The fixed arena may have
            # the bytes but no contiguous block: coalesce idle cache and replan.
            with self._cv:
                entry.loading = False
                self._cv.notify_all()
            if str(error).startswith("fixed_gpu_arena_exhausted"):
                self.reclaim_gpu_contiguous(entry.handle.spec.nbytes, protected=(entry.handle,))
            else:
                time.sleep(0.05)
        except Exception as error:
            with self._cv:
                entry.move_error = error
                self._cv.notify_all()
        finally:
            with self._cv:
                entry.loading = False
                # A frame discarded while it was moving is freed now, not at job end.
                self._maybe_discard(entry)
                self._cv.notify_all()

    def _spill(self, entry, *, from_device):
        if ((from_device and entry.host is not None)
                or (not from_device and (entry.device is not None or entry.backing is not None))):
            return
        if from_device and entry.parked and entry.backing is not None:
            return
        size = entry.handle.spec.nbytes
        # A clean disk backing prevents redundant writes; it does not bypass
        # the faster RAM tier when a future consumer still needs this version.
        # Recycle unleased redundant RAM copies, then swap out far-future RAM
        # pages when a hotter or small Tensor/grid arrives from GPU.
        while True:
            cold_victim = None
            with self._cv:
                if from_device and size <= self.ram_budget_bytes:
                    while self._ram_used + size > self.ram_budget_bytes:
                        candidates = [e for e in self._catalog.values() if e is not entry and e.host is not None
                                      and not (e.pins or e.producer or e.loading or e.retiring or e.discarded)
                                      and (e.backing is not None or e.device is not None)]
                        victim = max(candidates, key=lambda e: (e.next_use is None,
                                     e.next_use if e.next_use is not None else 0, -e.touch), default=None)
                        if victim is None:
                            break
                        victim.host = None
                        self._ram_used -= victim.handle.spec.nbytes
                        self._event("evict_redundant_ram", victim)
                    small_grid = size <= min(32 * 1024**2, self.ram_budget_bytes // 64)
                    if self._ram_used + size > self.ram_budget_bytes and (
                            small_grid or entry.next_use is not None):
                        cold_candidates = [
                            e for e in self._catalog.values()
                            if e is not entry and e.host is not None and e.device is None and e.backing is None
                            and not (e.pins or e.producer or e.loading or e.retiring or e.discarded)
                            and (
                                small_grid
                                or (e.next_use is not None and e.next_use >= entry.next_use + (1 << 32))
                            )
                        ]
                        cold_victim = max(
                            cold_candidates,
                            key=lambda e: (e.next_use is None, e.next_use if e.next_use is not None else 0, -e.touch),
                            default=None,
                        )
                        if cold_victim is not None:
                            cold_victim.loading = True
                if cold_victim is None:
                    use_ram = from_device and self._ram_used + size <= self.ram_budget_bytes
                    if use_ram:
                        self._ram_used += size
                        self._ram_peak = max(self._ram_peak, self._ram_used)
                    break
            try:
                self._spill(cold_victim, from_device=False)
                with self._cv:
                    if cold_victim.host is not None:
                        cold_victim.host = None
                        self._ram_used -= cold_victim.handle.spec.nbytes
            finally:
                with self._cv:
                    cold_victim.loading = False
                    self._cv.notify_all()
        if use_ram:
            started = time.monotonic()
            try:
                if self._can_download_whole(entry):
                    array = self._download_whole(entry)
                else:
                    array = np.empty(entry.handle.spec.shape, dtype=entry.handle.spec.dtype)
                    self._fill_array(entry, array)
                array.flags.writeable = False
                with self._cv:
                    entry.host = array
                    self._event("spill_ram", entry)
                self._tier_time("spill_ram", size, time.monotonic() - started)
                return
            except MemoryError:
                with self._cv:
                    self._ram_used -= size
                    self._counters["allocation_failures"] += 1
            except BaseException:
                with self._cv:
                    self._ram_used -= size
                raise
        if entry.backing is not None:
            return
        path = self._new_temp_path()
        started = time.monotonic()
        # A job-private cache copy is read back only by this process and is
        # deleted at close, so it needs neither a content hash nor fsync.
        self._write_npy(entry, path, temporary=True, cache_spill=True)
        with self._cv:
            entry.backing = self._inspect_backing(path, entry.handle.spec, owned=True)
            self._event("spill_disk", entry)
        self._tier_time("spill_disk", size, time.monotonic() - started)

    def _check_backing(self, backing):
        # Windows path stat and handle stat can expose different timestamp
        # precision. Compare the same handle-based signature used at admission.
        with backing.path.open("rb") as stream:
            self._verify_backing_signature(backing, stream, "after validation")

    def _verify_backing_signature(self, backing, stream, phase):
        current = _signature(os.fstat(stream.fileno()))
        expected = backing.signature
        if current == expected:
            return
        if current[:4] == expected[:4] and not self.hash_payloads:
            # Creating a hardlink changes ctime. Metadata-only mode does not
            # reopen and scan the payload in response to that change.
            with self._cv:
                backing.signature = current
            return
        # Only an explicitly checksum-bound original (currently imported Master)
        # can survive a ctime-only change. New hardlinks change ctime on Windows.
        # Identity, length and mtime retain their strict existing checks.
        if current[:4] != expected[:4] or backing.expected_sha256 is None:
            raise FrameStoreError("backing changed " + phase + ": " + str(backing.path))
        position = stream.tell()
        try:
            for _ in range(3):
                before = _signature(os.fstat(stream.fileno()))
                if before[:4] != expected[:4]:
                    raise FrameStoreError("backing changed during checksum verification: " + str(backing.path))
                digest = hashlib.sha256()
                count = min(self.chunk_bytes, max(1, before[2]))
                with self._transient(count):
                    buffer = np.empty(count, np.uint8)
                    stream.seek(0)
                    while True:
                        size = stream.readinto(buffer)
                        if not size:
                            break
                        digest.update(memoryview(buffer)[:size])
                after = _signature(os.fstat(stream.fileno()))
                if after[:4] != expected[:4]:
                    raise FrameStoreError("backing changed during checksum verification: " + str(backing.path))
                if digest.hexdigest() != backing.expected_sha256:
                    raise FrameStoreError("backing content changed despite stable size/mtime: " + str(backing.path))
                if before != after:
                    continue  # Metadata changed again during the hash; require a stable check.
                with self._cv:
                    backing.signature = after
                    self._event("backing_metadata_change_verified", path=str(backing.path),
                        expected_sha256=backing.expected_sha256, before=list(expected), after=list(after),
                        verified_bytes=before[2])
                return
            raise FrameStoreError("backing metadata did not stabilize during checksum verification: " + str(backing.path))
        finally:
            stream.seek(position)

    def _chunks(self, entry, start=0, nbytes=None):
        size = entry.handle.spec.nbytes if nbytes is None else nbytes
        end = start + size
        backing = entry.backing
        # Prefer existing RAM, then device. A persisted disk copy is used when
        # neither tier is live. Each yielded chunk lives only until next().
        if entry.host is not None:
            array = entry.host
            if array.flags.c_contiguous:
                flat = array.view(np.uint8).reshape(-1)
                for offset in range(start, end, self.chunk_bytes):
                    yield offset, flat[offset:min(end, offset + self.chunk_bytes)]
            else:
                step = max(1, self.chunk_bytes // array.dtype.itemsize)
                last = (end + array.dtype.itemsize - 1) // array.dtype.itemsize
                for first in range(start // array.dtype.itemsize, last, step):
                    count = min(step, last - first)
                    with self._transient(count * array.dtype.itemsize):
                        chunk = np.asarray(array.flat[first:first + count]).view(np.uint8)
                        offset = first * array.dtype.itemsize
                        lower, upper = max(0, start - offset), min(chunk.nbytes, end - offset)
                        yield offset + lower, chunk[lower:upper]
            return
        if entry.device is not None and not entry.retiring:
            for offset in range(start, end, self.chunk_bytes):
                count = min(self.chunk_bytes, end - offset)
                with self._transient(count):
                    chunk = self._byte_chunk(self._backend.download_bytes(entry.device, offset, count), count)
                    with self._cv:
                        self._counters["bytes_d2h"] += count
                    yield offset, chunk
            return
        if backing is None:
            raise FrameStoreError("frame has no readable storage")
        if not backing.npy and not hasattr(backing.reader, "read_bytes"):
            self._check_backing(backing)
            raise CapacityError("reader requires whole-frame host admission")
        if backing.npy and backing.fortran:
            self._check_backing(backing)
            mapping = np.load(backing.path, mmap_mode="r", allow_pickle=False)
            try:
                step = max(1, self.chunk_bytes // mapping.dtype.itemsize)
                last = (end + mapping.dtype.itemsize - 1) // mapping.dtype.itemsize
                for first in range(start // mapping.dtype.itemsize, last, step):
                    count = min(step, last - first)
                    with self._transient(count * mapping.dtype.itemsize):
                        chunk = np.asarray(mapping.flat[first:first + count]).view(np.uint8)
                        with self._cv:
                            self._counters["bytes_disk_read"] += chunk.nbytes
                        offset = first * mapping.dtype.itemsize
                        lower, upper = max(0, start - offset), min(chunk.nbytes, end - offset)
                        yield offset + lower, chunk[lower:upper]
            finally:
                mapping._mmap.close()
                self._check_backing(backing)
            return
        row_streams = getattr(self._workers_local, "row_streams", None)
        if row_streams is not None and backing.npy and not backing.fortran:
            row_streams_max = getattr(
                self._workers_local, "row_streams_max", ROW_READ_SESSION_MAX_HANDLES
            )
            cached = row_streams.get(entry.handle._token)
            if cached is not None and cached[1] is not backing:
                old_entry, old_backing, old_stream = row_streams.pop(entry.handle._token)
                try:
                    self._verify_backing_signature(old_backing, old_stream, "while reading")
                finally:
                    try:
                        old_stream.close()
                    finally:
                        with self._cv:
                            old_entry.pins -= 1
                            self._track_lease(old_entry, -1)
                            self._maybe_discard(old_entry)
                            self._cv.notify_all()
                cached = None
            if cached is None and len(row_streams) < row_streams_max:
                stream = backing.path.open("rb", buffering=0)
                try:
                    self._verify_backing_signature(backing, stream, "while opening")
                except BaseException:
                    stream.close()
                    raise
                with self._cv:
                    entry.pins += 1
                    self._track_lease(entry, 1)
                cached = row_streams[entry.handle._token] = (entry, backing, stream)
            if cached is not None:
                stream = cached[2]
                self._verify_backing_signature(backing, stream, "while reading")
                for offset in range(start, end, self.chunk_bytes):
                    count = min(self.chunk_bytes, end - offset)
                    with self._transient(count):
                        stream.seek(backing.offset + offset)
                        chunk = np.empty(count, np.uint8)
                        target = memoryview(chunk)
                        done = 0
                        while done < count:
                            amount = stream.readinto(target[done:])
                            if not amount:
                                raise FrameStoreError("truncated backing payload")
                            done += amount
                        with self._cv:
                            self._counters["bytes_disk_read"] += count
                        yield offset, chunk
                self._verify_backing_signature(backing, stream, "while reading")
                return
        with backing.path.open("rb", buffering=0) as stream:
            self._verify_backing_signature(backing, stream, "while opening")
            step = self.chunk_bytes
            if not backing.npy and hasattr(backing.reader, "recommended_chunk_bytes"):
                step = min(step, backing.reader.recommended_chunk_bytes(backing.path, self.transient_budget_bytes))
                if type(step) is not int or step <= 0:
                    raise CapacityError("reader did not provide a valid bounded chunk size")
            for offset in range(start, end, step):
                count = min(step, end - offset)
                admitted_reader = (not backing.npy and hasattr(backing.reader, "transport_workspace_bytes")
                                   and hasattr(backing.reader, "read_bytes_admitted"))
                scratch = backing.reader.transport_workspace_bytes(backing.path, offset, count) if admitted_reader else 0
                _nonnegative(scratch, "reader scratch bytes")
                # Atomic payload+decoder admission prevents two raw readers
                # each holding a chunk while waiting for the other's scratch.
                with self._transient(count + scratch):
                    if backing.npy:
                        stream.seek(backing.offset + offset)
                        chunk = np.empty(count, np.uint8)
                        target = memoryview(chunk)
                        done = 0
                        while done < count:
                            amount = stream.readinto(target[done:])
                            if not amount:
                                raise FrameStoreError("truncated backing payload")
                            done += amount
                    else:
                        read = backing.reader.read_bytes_admitted if admitted_reader else backing.reader.read_bytes
                        if getattr(backing.reader, "supports_open_stream", False):
                            raw_chunk = read(backing.path, offset, count, stream=stream)
                        else:
                            raw_chunk = read(backing.path, offset, count)
                        chunk = self._byte_chunk(raw_chunk, count)
                    with self._cv:
                        self._counters["bytes_disk_read"] += count
                    yield offset, chunk
            self._verify_backing_signature(backing, stream, "while reading")

    @staticmethod
    def _byte_chunk(value, count):
        # Converting dtype/order here could create a second unaccounted chunk.
        # The transport contract requires bytes or contiguous uint8 storage.
        if isinstance(value, (bytes, bytearray, memoryview)):
            chunk = np.frombuffer(value, dtype=np.uint8)
        elif isinstance(value, np.ndarray) and value.dtype == np.uint8 and value.flags.c_contiguous:
            chunk = value.reshape(-1)
        else:
            raise FrameStoreError("transport must return contiguous uint8 bytes")
        if chunk.nbytes != count:
            raise FrameStoreError("transport returned an incorrect byte chunk")
        return chunk

    def _can_download_whole(self, entry):
        return (hasattr(self._backend, "download")
                and entry.device is not None and not entry.retiring)

    def _download_whole(self, entry):
        spec = entry.handle.spec
        array = self._backend.download(entry.device)
        if (not isinstance(array, np.ndarray)
                or array.shape != tuple(spec.shape)
                or array.dtype != spec.dtype
                or not array.flags.c_contiguous):
            raise FrameStoreError("whole-frame download differs from FrameSpec or C contiguity")
        with self._cv:
            self._counters["bytes_d2h"] += spec.nbytes
        return array

    def _fill_array(self, entry, array):
        target = array.view(np.uint8).reshape(-1)
        for offset, chunk in self._chunks(entry):
            target[offset:offset + chunk.size] = chunk

    def _load_host(self, entry, *, pre_reserved=False):
        spec = entry.handle.spec
        if not pre_reserved:
            self._reserve_ram(spec.nbytes)
        try:
            backing = entry.backing
            if entry.host is None and self._can_download_whole(entry):
                array = self._download_whole(entry)
            elif entry.device is None and backing is not None and not backing.npy and not hasattr(backing.reader, "read_bytes"):
                self._check_backing(backing)
                array = backing.reader(backing.path)
                self._validate_host(array, spec)
                if not array.flags.c_contiguous:
                    raise ValueError("full-frame reader must return C contiguous storage")
                self._check_backing(backing)
                with self._cv:
                    self._counters["bytes_disk_read"] += spec.nbytes
            else:
                array = np.empty(spec.shape, dtype=spec.dtype)
                self._fill_array(entry, array)
            array.flags.writeable = False
            with self._cv:
                entry.host = array
        except BaseException:
            with self._cv:
                self._ram_used -= spec.nbytes
                self._counters["allocation_failures"] += 1
                self._cv.notify_all()
            raise

    def _load_device(self, entry, *, pre_reserved=False):
        spec = entry.handle.spec
        # Full-array decoders must be admitted explicitly before GPU upload.
        if entry.host is None and entry.backing is not None and not entry.backing.npy and not hasattr(entry.backing.reader, "read_bytes"):
            self._load_host(entry)
        if not pre_reserved:
            self._reserve_gpu(spec.nbytes)
        tensor = None
        source = ("hydrate_device_from_ram" if entry.host is not None else
                  "hydrate_device_from_backing")
        started = time.monotonic()
        try:
            try:
                tensor = self._backend.allocate(spec.shape, spec.dtype)
            except MemoryError as error:
                if (pre_reserved or not str(error).startswith("fixed_gpu_arena_exhausted")
                        or not self.reclaim_gpu_contiguous(spec.nbytes, protected=(entry.handle,))):
                    raise
                with self._cv:
                    self._counters["allocation_failures"] += 1
                tensor = self._backend.allocate(spec.shape, spec.dtype)
            for offset, chunk in self._chunks(entry):
                self._backend.upload_bytes(tensor, offset, chunk)
                with self._cv:
                    self._counters["bytes_h2d"] += chunk.nbytes
            self._backend.publish_upload(tensor)
            with self._cv:
                entry.device = tensor
                self._event("hydrate_device", entry)
            self._tier_time(source, spec.nbytes, time.monotonic() - started)
        except BaseException:
            # A partially uploaded allocation can still own in-flight copies.
            with self._cv:
                self._counters["allocation_failures"] += 1
                if tensor is None:
                    self._gpu_used -= spec.nbytes
                else:
                    failed = _Entry(entry.handle, device=tensor)
                    self._retire(failed)
                self._cv.notify_all()
            raise

    @contextmanager
    def _acquire(self, handle, tier):
        with self._cv:
            self._check_open()
            entry = self._lookup(handle)
            if tier is not None:
                hit = getattr(entry, tier) is not None and not entry.retiring
                self._counters[f"{tier}_hits" if hit else f"{tier}_misses"] += 1
            while entry.loading or entry.producer or entry.retiring:
                self._wait()
                self._check_open()
                if entry.discarded:
                    raise FrameStoreError("frame version has been discarded")
            entry.pins += 1
            self._track_lease(entry, 1)
            self._touch(entry)
            needs_load = tier is not None and getattr(entry, tier) is None
            if needs_load and tier == "device" and self.mover_enabled and not getattr(self._workers_local, "active", False):
                # Only the mover moves pixels. This thread waits; it does no I/O.
                try:
                    while entry.device is None or entry.loading or entry.retiring:
                        self._check_open()
                        if entry.discarded:
                            raise FrameStoreError("frame version has been discarded")
                        if entry.move_error is not None:
                            error, entry.move_error = entry.move_error, None
                            raise error
                        if (entry.device is None
                                and self._same_thread_reserved(True) + entry.handle.spec.nbytes > self.gpu_budget_bytes):
                            raise CapacityError("pinned inputs/outputs/workspaces in this thread exceed global GPU budget")
                        if not any(item is entry for item in self._urgent):
                            self._urgent.append(entry)
                            self._cv.notify_all()
                        self._wait(0.05)
                except BaseException:
                    entry.pins -= 1
                    self._track_lease(entry, -1)
                    self._cv.notify_all()
                    raise
                needs_load = False
            if needs_load:
                entry.loading = True
        try:
            if needs_load:
                try:
                    (self._load_device if tier == "device" else self._load_host)(entry)
                finally:
                    with self._cv:
                        entry.loading = False
                        self._cv.notify_all()
            yield entry if tier is None else getattr(entry, tier)
        finally:
            with self._cv:
                entry.pins -= 1
                self._track_lease(entry, -1)
                try:
                    self._maybe_discard(entry)
                except BaseException as exc:
                    self._errors.append(exc)
                    raise
                finally:
                    self._cv.notify_all()

    def acquire_device(self, handle):
        """Borrow a tensor until lease exit; do not retain the Python object.

        Native consumers may outlive this context through their own event
        leases. Retirement waits for all of them before returning GPU budget.
        """
        return self._acquire(handle, "device")

    def acquire_host(self, handle):
        """Explicit complete host gather, subject to whole-frame admission."""
        return self._acquire(handle, "host")

    @contextmanager
    def try_acquire_devices(self, handles):
        """Borrow an entirely resident set atomically, or yield None.

        Never hydrates or allocates. Used by stripe operators whose inputs
        already fit after workspace admission. One lease scope avoids waking
        the mover and contending on its condition for every image/stripe.
        Partial residency keeps the existing streaming path unchanged.
        """
        handles = tuple(handles)
        with self._cv:
            self._check_open()
            entries = [self._lookup(handle) for handle in handles]
            ready = all(entry.device is not None and not (entry.loading or entry.producer or entry.retiring)
                        for entry in entries)
            unique = list({entry.handle._token:entry for entry in entries}.values()) if ready else []
            for entry in unique:
                entry.pins += 1
                self._track_lease(entry, 1)
                self._touch(entry)
            tensors = tuple(entry.device for entry in entries) if ready else None
        try:
            yield tensors
        finally:
            tensors = None
            if unique:
                with self._cv:
                    for entry in unique:
                        entry.pins -= 1
                        self._track_lease(entry, -1)
                    try:
                        for entry in unique:
                            self._maybe_discard(entry)
                    except BaseException as exc:
                        self._errors.append(exc)
                        raise
                    finally:
                        self._cv.notify_all()

    @contextmanager
    def try_acquire_device(self, handle):
        """Pin an existing device tensor immediately, or yield None.

        This never hydrates, evicts, waits for capacity, or downloads pixels.
        A returned native tensor may still carry its asynchronous producer
        dependency; native consumer leases wait on that event in their stream.
        """
        with self._cv:
            self._check_open()
            entry = self._lookup(handle)
            tensor = entry.device if not (entry.loading or entry.producer or entry.retiring) else None
            if tensor is not None:
                entry.pins += 1
                self._track_lease(entry, 1)
                self._touch(entry)
        try:
            yield tensor
        finally:
            if tensor is not None:
                with self._cv:
                    entry.pins -= 1
                    self._track_lease(entry, -1)
                    try:
                        self._maybe_discard(entry)
                    except BaseException as exc:
                        self._errors.append(exc)
                        raise
                    finally:
                        self._cv.notify_all()

    def read_bytes(self, handle, offset, target):
        """Read a bounded stripe into caller-owned writable C-order uint8.

        The destination must fit the explicit transient budget. Existing host
        storage, native device byte download, or bounded backing I/O supplies
        only the requested range; no whole-frame hydration is implicit.
        """
        _nonnegative(offset, "byte offset")
        if not isinstance(target, np.ndarray) or target.dtype != np.uint8 or not target.flags.c_contiguous or not target.flags.writeable:
            raise ValueError("byte target must be writable C contiguous uint8")
        if target.nbytes > self.transient_budget_bytes:
            raise CapacityError("stripe target exceeds transient RAM budget")
        if offset + target.nbytes > handle.spec.nbytes:
            raise ValueError("byte stripe exceeds frame geometry")
        destination = target.reshape(-1)
        with self._acquire(handle, None) as entry:
            if entry.host is None and entry.device is None and entry.backing is not None and not entry.backing.npy and not hasattr(entry.backing.reader, "read_bytes"):
                with self._cv:
                    while entry.loading:
                        self._wait()
                    needs_load = entry.host is None
                    if needs_load:
                        entry.loading = True
                if needs_load:
                    try:
                        self._load_host(entry)
                    finally:
                        with self._cv:
                            entry.loading = False
                            self._cv.notify_all()
            for position, chunk in self._chunks(entry, offset, target.nbytes):
                first = position - offset
                destination[first:first + chunk.nbytes] = chunk
        return target

    @contextmanager
    def row_read_session(self, *, max_handles=None):
        """Reuse up to max_handles open C-order NPY handles across row stripe passes."""
        limit = (
            ROW_READ_SESSION_MAX_HANDLES
            if max_handles is None
            else _nonnegative(max_handles, "max_handles")
        )
        if getattr(self._workers_local, "row_streams", None) is not None:
            yield
            return
        streams = {}
        self._workers_local.row_streams = streams
        self._workers_local.row_streams_max = limit
        verify_error = None
        has_caller_error = False
        try:
            yield
        except BaseException:
            has_caller_error = True
            raise
        finally:
            self._workers_local.row_streams = None
            self._workers_local.row_streams_max = None
            for entry, backing, stream in list(streams.values()):
                try:
                    if not has_caller_error and verify_error is None:
                        self._verify_backing_signature(backing, stream, "while reading")
                except BaseException as exc:
                    if verify_error is None:
                        verify_error = exc
                finally:
                    try:
                        stream.close()
                    finally:
                        with self._cv:
                            entry.pins -= 1
                            self._track_lease(entry, -1)
                            try:
                                self._maybe_discard(entry)
                            except BaseException as exc:
                                self._errors.append(exc)
                                if verify_error is None:
                                    verify_error = exc
                            finally:
                                self._cv.notify_all()
            if not has_caller_error and verify_error is not None:
                raise verify_error

    def read_rows(self, handle, first_row, rows, target):
        """Bounded C-order row transport; caller owns/admitted the stripe."""
        _nonnegative(first_row, "first row")
        _nonnegative(rows, "rows")
        spec = handle.spec
        if len(spec.shape) < 2 or not rows or first_row + rows > spec.shape[0]:
            raise ValueError("row stripe exceeds frame geometry")
        expected_shape = (rows,) + spec.shape[1:]
        if not isinstance(target, np.ndarray) or target.shape != expected_shape or target.dtype != spec.dtype:
            raise ValueError("row target differs from stripe shape/dtype")
        if not target.flags.c_contiguous or not target.flags.writeable:
            raise ValueError("row target must be writable C contiguous")
        row_bytes = math.prod(spec.shape[1:]) * spec.dtype.itemsize
        self.read_bytes(handle, first_row * row_bytes, target.view(np.uint8))
        return target

    def capacity_snapshot(self):
        """Lock-protected byte accounting only; no device query/synchronization."""
        with self._cv:
            self._check_open()
            return dict(gpu_available_bytes=max(0, self.gpu_budget_bytes-self._gpu_used),
                        ram_available_bytes=max(0, self.ram_budget_bytes-self._ram_used),
                        workspace_bytes=self._workspace_bytes,
                        queued_write_bytes=self._queued_bytes,
                        prefetch_compute_reserve_bytes=self._prefetch_compute_reserve)

    def set_prefetch_reserve(self, nbytes, *, reset=False):
        _nonnegative(nbytes, "prefetch compute reserve")
        if type(reset) is not bool:
            raise ValueError("prefetch reserve reset must be boolean")
        with self._cv:
            self._check_open()
            # Phase changes may replace speculative headroom. Actual live
            # and pending-retirement allocations are not refunded here.
            self._prefetch_compute_reserve = nbytes if reset else max(self._prefetch_compute_reserve, nbytes)

    def settle_workspace_retirements(self):
        """Wait for ended workspaces before sizing the next operator.

        Active workspaces stay charged. Ended scopes are refunded only by
        their retirement worker after every dependency confirms completion.
        """
        with self._cv:
            self._check_open()
            if self._workspace_pending_bytes:
                self._event("workspace_retirement_wait", nbytes=self._workspace_pending_bytes)
            while self._workspace_pending_bytes:
                self._wait()
                self._check_open()

    def _speculative_device(self, handle, reserve_bytes):
        """Hydrate without evicting useful data or waiting for compute capacity.

        Atomic admission charges the in-flight allocation before copying. A
        demand miss may block normally; speculative work instead defers.
        """
        with self._cv:
            self._check_open()
            entry = self._lookup(handle, allow_discarded=True)
            # The last consumer may retire a frame after lookahead queues it.
            if entry.discarded:
                return None
            if entry.device is not None and not entry.retiring:
                return handle
            reserve = max(reserve_bytes, self._prefetch_compute_reserve, self._arena_tail_reserve_bytes)
            extra = max(0, reserve-self._workspace_bytes)
            if (entry.loading or entry.producer or entry.retiring or
                    self._gpu_used + entry.handle.spec.nbytes + extra > self.gpu_budget_bytes):
                self._event("prefetch_deferred", entry)
                return None
            # Full-plane third-party decoders retain normal admitted demand
            # semantics. Built-in bounded FITS/NPY readers can speculate.
            if (entry.host is None and entry.backing is not None and not entry.backing.npy
                    and not hasattr(entry.backing.reader, "read_bytes")):
                self._event("prefetch_deferred", entry, reason="whole_decoder")
                return None
            entry.loading = True
            entry.pins += 1
            self._track_lease(entry, 1)
            self._gpu_used += entry.handle.spec.nbytes
            self._gpu_peak = max(self._gpu_peak, self._gpu_used)
            self._event("prefetch_admitted", entry, nbytes=entry.handle.spec.nbytes)
        try:
            self._load_device(entry, pre_reserved=True)
            return handle
        except MemoryError:
            # Speculation yields to physical pressure. _load_device has already
            # retired/refunded its failed unpublished allocation.
            with self._cv:
                self._event("prefetch_deferred", entry, reason="device_allocation_pressure")
            return None
        finally:
            with self._cv:
                entry.loading = False
                entry.pins -= 1
                self._track_lease(entry, -1)
                self._maybe_discard(entry)
                self._cv.notify_all()

    def _speculative_host(self, handle):
        with self._cv:
            self._check_open()
            entry = self._lookup(handle, allow_discarded=True)
            if entry.discarded:
                return None
            if entry.host is not None or entry.device is not None:
                return handle
            if (entry.loading or entry.producer or entry.retiring or
                    self._ram_used + entry.handle.spec.nbytes > self.ram_budget_bytes):
                self._event("prefetch_deferred", entry, tier="host")
                return None
            entry.loading = True
            entry.pins += 1
            self._track_lease(entry, 1)
            self._ram_used += entry.handle.spec.nbytes
            self._ram_peak = max(self._ram_peak, self._ram_used)
            self._event("prefetch_admitted", entry, tier="host", nbytes=entry.handle.spec.nbytes)
        try:
            self._load_host(entry, pre_reserved=True)
            return handle
        except MemoryError:
            # Speculation yields to host commit pressure exactly like the device
            # tier; _load_host already refunded the admitted RAM.
            with self._cv:
                self._event("prefetch_deferred", entry, tier="host", reason="host_allocation_pressure")
            return None
        finally:
            with self._cv:
                entry.loading = False
                entry.pins -= 1
                self._track_lease(entry, -1)
                self._maybe_discard(entry)
                self._cv.notify_all()

    def prefetch_device(self, handles, *, speculative=False, reserve_bytes=0, tier="device"):
        _nonnegative(reserve_bytes, "prefetch reserve")
        if tier not in {"device", "host"}:
            raise ValueError("prefetch tier must be device or host")
        futures = []
        with self._cv:
            self._check_open()
            if self.mover_enabled and speculative and tier == "device":
                # A consumer named these next. The mover owns all pixel movement.
                for handle in handles:
                    entry = self._lookup(handle, allow_discarded=True)
                    if not entry.discarded and not any(item is entry for item in self._urgent):
                        self._urgent.append(entry)
                self._cv.notify_all()
                return ()
        for handle in handles:
            def hydrate(handle=handle):
                self._workers_local.active = True
                try:
                    if speculative:
                        return self._speculative_host(handle) if tier == "host" else self._speculative_device(handle, reserve_bytes)
                    with (self.acquire_host(handle) if tier == "host" else self.acquire_device(handle)):
                        return handle
                finally:
                    self._workers_local.active = False
            future = self._prefetch.submit(hydrate)
            self._prefetch_futures.append(future)
            def done(future):
                if not future.cancelled() and future.exception() is not None:
                    with self._cv:
                        self._errors.append(future.exception())
                        self._cv.notify_all()
            future.add_done_callback(done)
            futures.append(future)
        return tuple(futures)

    @contextmanager
    def workspace(self, nbytes, label=""):
        _nonnegative(nbytes, "workspace bytes")
        self.set_prefetch_reserve(nbytes)
        self._reserve_gpu(nbytes, allow_tail=True)
        lease = WorkspaceLease(nbytes, label)
        with self._cv:
            self._workspace_count += 1
            self._workspace_bytes += nbytes
            self._workspace_labels[label] = self._workspace_labels.get(label, 0) + nbytes
            self._workers_local.workspace_bytes = getattr(self._workers_local, "workspace_bytes", 0) + nbytes
            self._event("workspace_acquire", nbytes=nbytes, label=label)
        try:
            yield lease
        finally:
            with self._cv:
                self._workers_local.workspace_bytes -= nbytes
                lease._ended = True
                if lease._dependencies:
                    self._workspace_pending_bytes += nbytes
                    def retire_workspace():
                        try:
                            for tensor in lease._dependencies:
                                tensor.synchronize()
                        except BaseException as exc:
                            with self._cv:
                                self._workspace_failed_bytes += nbytes
                                self._workspace_failed_count += 1
                                self._errors.append(exc)
                                self._cv.notify_all()
                            raise
                        lease._dependencies.clear()
                        with self._cv:
                            self._workspace_pending_bytes -= nbytes
                            self._release_workspace(nbytes, label)
                    self._retire_futures.append(self._retirement.submit(retire_workspace))
                else:
                    self._release_workspace(nbytes, label)

    def _release_workspace(self, nbytes, label):
        self._gpu_used -= nbytes
        self._workspace_count -= 1
        self._workspace_bytes -= nbytes
        left = self._workspace_labels.get(label, 0) - nbytes
        if left > 0:
            self._workspace_labels[label] = left
        else:
            self._workspace_labels.pop(label, None)
        self._event("workspace_release", nbytes=nbytes, label=label)
        self._cv.notify_all()

    def _write_chunks(self, entry):
        """Byte-admitted copy-ahead buffers live until the writer acknowledges.

        This is one job-wide transfer lane. It does not synchronize compute,
        release buffer budget before use, or create a per-stage executor.
        """
        if entry.device is None or entry.host is not None or self._write_buffer_depth < 2:
            yield from self._chunks(entry)
            return
        pending = deque()
        position = 0
        size = entry.handle.spec.nbytes
        def load(offset, count):
            self._workers_local.active = True
            reservation = self._transient(count)
            reservation.__enter__()
            try:
                chunk = self._byte_chunk(self._backend.download_bytes(entry.device, offset, count), count)
                with self._cv:
                    self._counters["bytes_d2h"] += count
                return offset, chunk, reservation
            except BaseException:
                reservation.__exit__(None, None, None)
                raise
            finally:
                self._workers_local.active = False
        def submit():
            nonlocal position
            count = min(self.chunk_bytes, size-position)
            pending.append(self._write_transfers.submit(load, position, count))
            position += count
        try:
            while position < size and len(pending) < self._write_buffer_depth:
                submit()
            while pending:
                offset, chunk, reservation = pending.popleft().result()
                try:
                    # Submission is nonblocking: copy the next chunk while
                    # this immutable, separately admitted buffer is written.
                    if position < size:
                        submit()
                    yield offset, chunk
                finally:
                    reservation.__exit__(None, None, None)
        finally:
            # An I/O error/cancel cannot leak completed or still-running copy
            # buffers. Draining only these owned futures protects their source.
            while pending:
                future = pending.popleft()
                if future.cancel():
                    continue
                try:
                    _, _, reservation = future.result()
                except BaseException:
                    continue
                reservation.__exit__(None, None, None)

    def _write_npy(self, entry, path, *, temporary=False, cache_spill=False):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(path.name + ".part-" + uuid.uuid4().hex)
        header = io.BytesIO()
        spec = entry.handle.spec
        np.lib.format.write_array_header_1_0(header, dict(
            descr=np.lib.format.dtype_to_descr(spec.dtype), fortran_order=False, shape=spec.shape))
        digest, written = (None if cache_spill or not self.hash_payloads else hashlib.sha256()), 0
        try:
            with staging.open("xb", buffering=0) as stream:
                data = header.getvalue()
                done = 0
                while done < len(data):
                    amount = stream.write(data[done:])
                    if not amount:
                        raise OSError("short NPY header write")
                    if digest is not None:
                        digest.update(data[done:done + amount])
                    written += amount
                    done += amount
                for _, chunk in self._write_chunks(entry):
                    data = memoryview(chunk).cast("B")
                    done = 0
                    while done < len(data):
                        amount = stream.write(data[done:])
                        if not amount:
                            raise OSError("short NPY write")
                        if digest is not None:
                            digest.update(data[done:done + amount])
                        written += amount
                        done += amount
                stream.flush()
                if not temporary and not cache_spill:
                    os.fsync(stream.fileno())
            # Atomic no-clobber publication preserves any existing user file.
            os.link(staging, path)
            with self._cv:
                if temporary:
                    # Track ownership immediately after publication, including
                    # the uncommon case where staging cleanup subsequently fails.
                    self._owned_paths.add(path.resolve())
                    entry.owned_paths.add(path.resolve())
            staging.unlink()
            with self._cv:
                self._counters["bytes_write"] += written
                if temporary:
                    self._counters["bytes_temp_write"] += spec.nbytes
            return SaveResult(path.resolve(), written, None if digest is None else digest.hexdigest(), spec.nbytes)
        finally:
            staging.unlink(missing_ok=True)

    def request_save(self, handle, path, required=True, retention="checkpoint", *, _after_unpin=None, _block=True, _cache_spill=False):
        if retention not in {"checkpoint", "final", "temporary"}:
            raise ValueError("retention must be checkpoint, final or temporary")
        path = Path(path).resolve()
        if path.suffix.lower() != ".npy":
            raise ValueError("writeback targets must use the .npy extension")
        if retention == "temporary" and not path.is_relative_to(self.temp_root):
            raise FrameStoreError("temporary save must remain within the job-owned root")
        with self._cv:
            self._check_open()
            entry = self._lookup(handle)
            previous = self._save_paths.get(path)
            if previous is not None:
                if previous.handle is not handle:
                    raise FrameStoreError("save target is already reserved for another frame")
                previous.required |= bool(required)
                self._counters["redundant_writes"] += 1
                return previous
            if path.exists() or any(e.original is not None and e.original.path == path for e in self._catalog.values()):
                raise FrameStoreError("save target exists or is a protected original")
            # A larger-than-queue frame occupies the entire queue exclusively;
            # actual writer memory is still limited to transient chunks.
            charge = min(entry.handle.spec.nbytes, self.write_queue_bytes)
            if not _block and self._queued_bytes + charge > self.write_queue_bytes:
                return None
            while self._queued_bytes + charge > self.write_queue_bytes:
                # The one allowed compute wait: the disk cannot keep up.
                bound_started = time.monotonic()
                self._wait()
                self._counters["write_bound_seconds"] += time.monotonic() - bound_started
                self._check_open()
                previous = self._save_paths.get(path)
                if previous is not None:
                    if previous.handle is not handle:
                        raise FrameStoreError("save target is already reserved for another frame")
                    previous.required |= bool(required)
                    self._counters["redundant_writes"] += 1
                    return previous
            entry.pins += 1
            self._queued_bytes += charge
            self._queue_peak = max(self._queue_peak, self._queued_bytes)
            streaming = [False]
            if self.mover_enabled:
                entry.save_pins += 1
                if entry.device is not None and entry.host is None:
                    self._mover_saves.append(entry)
                    self._cv.notify_all()
            def save():
                self._workers_local.active = True
                try:
                    return save_active()
                finally:
                    self._workers_local.active = False
            def save_active():
                # Dependency waits belong to the writer, not the caller that
                # queues persistence. The pending-write pin protects storage.
                with self._cv:
                    while (entry.loading or entry.producer or entry.retiring
                           or self._mover_will_host_locked(entry)):
                        self._wait(0.05 if self.mover_enabled else None)
                        self._check_open()
                    if self.mover_enabled and entry.host is None and entry.device is not None:
                        # No RAM for it: this write keeps the device slice until done.
                        entry.save_pins -= 1
                        streaming[0] = True
                        try:
                            self._mover_saves.remove(entry)
                        except ValueError:
                            pass
                # Generic raw decoding needs admitted cache storage; all other
                # paths use chunk streaming, including RAM-cache=0.
                if entry.device is None and entry.host is None and entry.backing is not None and not entry.backing.npy and not hasattr(entry.backing.reader, "read_bytes"):
                    with self._cv:
                        while entry.loading:
                            self._wait()
                        needs_load = entry.host is None
                        if needs_load:
                            entry.loading = True
                    if needs_load:
                        try:
                            self._load_host(entry)
                        finally:
                            with self._cv:
                                entry.loading = False
                                self._cv.notify_all()
                result = self._write_npy(entry, path, temporary=retention == "temporary", cache_spill=bool(_cache_spill))
                with self._cv:
                    entry.backing = self._inspect_backing(path, entry.handle.spec,
                                                          owned=retention == "temporary")
                    self._event("persist", entry, path=str(path), byte_hash=result.byte_hash)
                return result
            future = self._writers.submit(save)
            ticket = SaveTicket(handle, path, future, bool(required), retention)
            entry.saves[path] = ticket
            self._save_paths[path] = ticket
            self._tickets.append(ticket)
            def done(future):
                with self._cv:
                    entry.pins -= 1
                    if self.mover_enabled and not streaming[0]:
                        entry.save_pins -= 1
                    self._queued_bytes -= charge
                    if not future.cancelled() and future.exception() is not None:
                        self._errors.append(future.exception())
                    if _after_unpin is not None:
                        try:
                            _after_unpin(future)
                        except BaseException as exc:
                            self._errors.append(exc)
                    elif self._park_pending:
                        try:
                            self._pump_parks_locked()
                        except BaseException as exc:
                            self._errors.append(exc)
                    try:
                        self._maybe_discard(entry)
                    except BaseException as exc:
                        self._errors.append(exc)
                    self._cv.notify_all()
            future.add_done_callback(done)
            return ticket

    def complete_required(self, timeout=None):
        start = time.monotonic()
        with self._cv:
            tickets = [ticket for ticket in self._tickets if ticket.required]
        for ticket in tickets:
            left = None if timeout is None else max(0, timeout - (time.monotonic() - start))
            ticket.result(left)
        with self._cv:
            if self._errors:
                raise FrameStoreError("background frame-store operation failed") from self._errors[0]

    def iter_chunks(self, handle):
        """Read immutable bytes without a full RAM gather; consume each chunk.

        Pending export workers retain their pre-discard access capability.
        Other callers cannot read a version after its explicit DAG last use.
        """
        with self._cv:
            self._check_open()
            entry = self._lookup(handle)
            while entry.loading or entry.producer or entry.retiring:
                self._wait()
                self._check_open()
            entry.pins += 1
        try:
            yield from self._chunks(entry)
        finally:
            with self._cv:
                entry.pins -= 1
                self._maybe_discard(entry)
                self._cv.notify_all()

    def request_export(self, handles, path, writer, *, required=True, retention="checkpoint"):
        """Queue model/archive export on the SAME byte-budgeted write workers.

        ``writer(path, store)`` may use iter_chunks/acquire_host on its pinned
        handles and returns artifact metadata. It performs serialization only,
        and must finish/close required files before returning.
        """
        if retention not in {"checkpoint", "final"} or not callable(writer):
            raise ValueError("exports require a callable writer and checkpoint/final retention")
        handles, path = tuple(handles), Path(path).resolve()
        if path.suffix.lower() == ".npy":
            raise ValueError("NPY exports must use request_save, preserving shared backing semantics")
        if len({h.identity for h in handles}) != len(handles):
            raise ValueError("export handles must be unique")
        with self._cv:
            self._check_open()
            entries = [self._lookup(h) for h in handles]
            previous = self._save_paths.get(path)
            if previous is not None:
                if not isinstance(previous, ExportTicket) or previous.handles != handles:
                    raise FrameStoreError("export target is reserved for another artifact")
                previous.required |= bool(required)
                self._counters["redundant_writes"] += 1
                return previous
            if path.exists() or any(e.original is not None and e.original.path == path for e in self._catalog.values()):
                raise FrameStoreError("export target exists or is a protected original")
            charge = min(max(1, sum(h.spec.nbytes for h in handles)), self.write_queue_bytes)
            while self._queued_bytes + charge > self.write_queue_bytes:
                self._wait()
                self._check_open()
                if path in self._save_paths:
                    raise FrameStoreError("export target was reserved while waiting")
            for entry in entries:
                entry.pins += 1
            self._queued_bytes += charge
            self._queue_peak = max(self._queue_peak, self._queued_bytes)

            def export():
                self._workers_local.active = True
                self._workers_local.export_handles = {h.identity for h in handles}
                try:
                    with self._cv:
                        while any(e.loading or e.producer or e.retiring for e in entries):
                            self._wait()
                            self._check_open()
                    result = writer(path, self)
                    if not isinstance(result, dict) or not path.is_file():
                        raise FrameStoreError("export writer did not complete its required artifact")
                    with self._cv:
                        self._counters["bytes_write"] += path.stat().st_size
                        self._event("export", path=str(path), source_count=len(handles))
                    return result
                finally:
                    self._workers_local.export_handles = ()
                    self._workers_local.active = False

            future = self._writers.submit(export)
            ticket = ExportTicket(handles, path, future, bool(required), retention)
            self._save_paths[path] = ticket
            self._tickets.append(ticket)

            def done(future):
                with self._cv:
                    self._queued_bytes -= charge
                    if not future.cancelled() and future.exception() is not None:
                        self._errors.append(future.exception())
                    try:
                        for entry in entries:
                            entry.pins -= 1
                            try:
                                self._maybe_discard(entry)
                            except BaseException as error:
                                self._errors.append(error)
                        if self._park_pending:
                            try:
                                self._pump_parks_locked()
                            except BaseException as exc:
                                self._errors.append(exc)
                    finally:
                        self._cv.notify_all()
            future.add_done_callback(done)
            return ticket

    def stats(self):
        with self._cv:
            native = dict(self._backend.info()) if hasattr(self._backend, "info") else {}
            counters = dict(self._counters)
            counters["wait_seconds_by_owner"] = dict(self._wait_by_owner)
            counters["tier_timing"] = {k: dict(v) for k, v in self._tier_timing.items()}
            counters.update(self.budget_info())
            return dict(counters, job_id=self.job_id, catalog_frames=len(self._catalog),
                        expected_abort_cancelled_required=sum(t.required and t.future in self._expected_abort_cancelled
                                                              for t in self._tickets),
                        gpu_live_bytes=self._gpu_used, gpu_peak_bytes=self._gpu_peak,
                        ram_live_bytes=self._ram_used, ram_peak_bytes=self._ram_peak,
                        transient_live_bytes=self._transient_used, transient_peak_bytes=self._transient_peak,
                        queued_write_bytes=self._queued_bytes, peak_queued_write_bytes=self._queue_peak,
                        park_inflight_bytes=self._park_inflight_bytes,
                        park_pending_count=len(self._park_pending),
                        last_park_release_utc=self._last_park_release_utc,
                        pinned_bytes=int(native.get("pinned_bytes", 64 * 1024**2)),
                        native=native, events=list(self._events), closed=self._closed)

    @property
    def available_gpu_bytes(self):
        with self._cv:
            return self.gpu_budget_bytes - self._gpu_used

    def budget_info(self):
        """Current global admission, including output/workspace/pending bytes."""
        with self._cv:
            return dict(gpu_budget_bytes=self.gpu_budget_bytes,
                        gpu_live_bytes=self._gpu_used,
                        gpu_available_bytes=self.gpu_budget_bytes - self._gpu_used,
                        gpu_workspace_bytes=self._workspace_bytes,
                        gpu_producer_bytes=sum(p._entry.handle.spec.nbytes for p in self._producers if p._device),
                        gpu_pending_retirement_bytes=sum(e.handle.spec.nbytes for e in self._retiring_entries) + self._workspace_pending_bytes,
                        gpu_pending_workspace_bytes=self._workspace_pending_bytes,
                        gpu_failed_workspace_bytes=self._workspace_failed_bytes,
                        ram_budget_bytes=self.ram_budget_bytes, ram_live_bytes=self._ram_used,
                        ram_available_bytes=self.ram_budget_bytes - self._ram_used,
                        transient_budget_bytes=self.transient_budget_bytes,
                        transient_live_bytes=self._transient_used,
                        write_queue_budget_bytes=self.write_queue_bytes,
                        queued_write_bytes=self._queued_bytes)

    def arena_snapshot(self):
        """Diagnostic view of what holds device budget: admitted accounting,
        the native arena, every device-resident version and active workspaces."""
        native = dict(self._backend.info()) if hasattr(self._backend, "info") else {}
        with self._cv:
            entries = [dict(source_id=e.handle.key.source_id, version=str(e.handle.key.version),
                            nbytes=e.handle.spec.nbytes, pins=e.pins, producer=e.producer,
                            loading=e.loading, retiring=e.retiring, references=e.references,
                            next_use=e.next_use, host=e.host is not None, backing=e.backing is not None)
                       for e in self._catalog.values() if e.device is not None]
            entries.sort(key=lambda r: -r["nbytes"])
            return dict(budget=self.budget_info(), arena=native.get("gpu_arena"),
                        device_entries=entries, device_entry_bytes=sum(r["nbytes"] for r in entries),
                        active_workspaces=dict(self._workspace_labels),
                        native_live_device_bytes=native.get("live_device_bytes"))

    def status(self, handle):
        """Separate computation publication/readiness from durable backing."""
        with self._cv:
            entry = self._lookup(handle, allow_discarded=True)
            ready = not entry.producer and not entry.loading
            if entry.device is not None and entry.host is None and entry.backing is None:
                info = entry.device.info() if hasattr(entry.device, "info") else {}
                ready &= bool(info.get("producer_ready", info.get("published", True)))
            return dict(discarded=entry.discarded, published=not entry.producer, compute_ready=ready and not entry.discarded,
                        persisted=entry.backing is not None,
                        device_resident=entry.device is not None and not entry.retiring,
                        host_resident=entry.host is not None,
                        logical_references=entry.references, leases=entry.pins)

    def close(self, cancel=False, timeout=None, *, allow_cancelled_required=False):
        """Drain running work before releasing storage; timeout keeps it owned.

        Pending futures may be canceled, but running native/I/O work is drained.
        A timeout leaves the store closing and retryable; no live budget or
        owned file is released underneath a worker or consumer lease.
        """
        if type(allow_cancelled_required) is not bool or allow_cancelled_required and not cancel:
            raise ValueError("allow_cancelled_required requires explicit cancel=True")
        start = time.monotonic()
        with self._cv:
            if self._closed:
                if self._errors:
                    raise FrameStoreError("background frame-store operation failed") from self._errors[0]
                return
            self._closing = True
            self._cv.notify_all()
            producers = list(self._producers)
        if self._mover_thread is not None:
            self._mover_thread.join(None if timeout is None else max(0, timeout - (time.monotonic() - start)))
            if self._mover_thread.is_alive():
                raise TimeoutError("frame-store mover is still running; ownership retained")
        for producer in producers:
            producer.abort()
        futures = list(self._prefetch_futures) + [t.future for t in self._tickets]
        if cancel:
            for future in futures:
                # A prior external cancellation is not authorized retroactively.
                # Future exceptions (even raised CancelledError) are never covered.
                pending_before_cancel = not future.done()
                canceled = future.cancel()
                if allow_cancelled_required and pending_before_cancel and canceled:
                    with self._cv:
                        self._expected_abort_cancelled.add(future)
                        self._event("expected_abort_future_cancelled")
        def remaining():
            return None if timeout is None else max(0, timeout - (time.monotonic() - start))
        _, pending = wait(futures, timeout=remaining())
        if pending:
            raise TimeoutError("frame-store workers are still running; ownership retained")
        # Future completion may wake wait() before its callback acquires the
        # condition. Inspect all outcomes directly so late callbacks cannot
        # hide a background failure from close().
        with self._cv:
            for future in futures:
                if not future.cancelled():
                    error = future.exception()
                    if error is not None and not any(e is error for e in self._errors):
                        self._errors.append(error)
        with self._cv:
            while self._workspace_count or any(e.pins or e.loading for e in self._catalog.values()):
                if self._workspace_failed_count:
                    raise FrameStoreError("workspace retirement failed; storage ownership retained") from self._errors[0]
                left = remaining()
                if left is not None and left <= 0:
                    raise TimeoutError("frame-store leases are still active; ownership retained")
                self._cv.wait(left)
            for entry in self._catalog.values():
                self._retire(entry)
        _, pending = wait(self._retire_futures, timeout=remaining())
        if pending:
            raise TimeoutError("GPU consumers are still active; ownership retained")
        self._writers.shutdown(wait=True)
        self._write_transfers.shutdown(wait=True)
        self._prefetch.shutdown(wait=True)
        self._retirement.shutdown(wait=True)
        with self._cv:
            self._park_pending.clear()
            assert self._park_inflight_bytes == 0, f"park inflight bytes leaked: {self._park_inflight_bytes}"
            assert not self._park_pending, f"park pending leaked: {len(self._park_pending)}"
            # A failed synchronization keeps its tensor charged/reachable.
            if self._retiring_entries or any(e.device is not None for e in self._catalog.values()):
                raise FrameStoreError("device retirement failed; storage ownership retained") from self._errors[0]
            for entry in self._catalog.values():
                entry.host = None
            self._ram_used = 0
            for path in tuple(self._owned_paths):
                self._delete_owned(path)
            # No recursive deletion: remove only this empty, job-owned folder.
            try:
                self.temp_root.rmdir()
            except OSError:
                pass
            self._closed = True
            errors = list(self._errors)
            if cancel and any(t.required and t.future.cancelled() and t.future not in self._expected_abort_cancelled
                              for t in self._tickets):
                errors.append(CancelledError("required persistence was canceled"))
            self._errors = errors
        if hasattr(self._backend, "close"):
            try:
                self._backend.close()
            except BaseException as exc:
                with self._cv:
                    self._errors.append(exc)
                raise FrameStoreError("native transfer-context close failed") from exc
        if errors:
            raise FrameStoreError("background frame-store operation failed") from errors[0]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
