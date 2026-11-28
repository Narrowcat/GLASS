"""Job-wide admission, versions, lookahead and independent persistence.

Explicit stage adapters own scientific algorithms. One thread owns compute;
FrameStore transfer/write workers continue across every processing phase.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, fields, is_dataclass
import json
import hashlib
from pathlib import Path
import re
import threading
import time

from glass.engine.wbpp_frame_store import FrameHandle, FrameStore
from glass.engine.wbpp_demand_scheduler import DemandScheduler, PersistencePolicy

PROCESS_F32 = 'process-f32-unclipped'
XISF_F32 = 'xisf-default-f32'
RAW_F32 = 'fits-unsigned-f64-normalize-f32'
RAW_U16 = 'fits-unsigned-original-u16'
SA_F32 = 'sa-u16-reciprocal-f32'


@dataclass
class DeviceProduction:
    tensors: dict
    detail: object = None


@dataclass(frozen=True)
class RuntimeBudget:
    gpu_bytes: int
    ram_bytes: int
    write_queue_bytes: int
    transient_bytes: int
    chunk_bytes: int
    safety_bytes: int

    @classmethod
    def from_capacity(cls, gpu_free_bytes, host_available_bytes, *,
                      gpu_limit=None, ram_limit=None, safety_bytes=2 * 1024**3):
        """Global totals include workspaces/output reservations and headroom.

        Existing stage-local cache options are not silently reinterpreted here.
        """
        for name, value in [('GPU capacity', gpu_free_bytes), ('RAM capacity', host_available_bytes),
                            ('safety', safety_bytes), ('GPU limit', gpu_limit), ('RAM limit', ram_limit)]:
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(name + ' must be a nonnegative integer')
        gpu = max(0, gpu_free_bytes - safety_bytes)
        ram = max(0, host_available_bytes * 2 // 3 - 64 * 1024**2)
        if gpu_limit is not None:
            gpu = min(gpu, gpu_limit)
        if ram_limit is not None:
            ram = min(ram, ram_limit)
        queue = max(1024**2, min(8 * 1024**3, (gpu + ram) // 8))
        return cls(gpu, ram, queue, 64 * 1024**2, 16 * 1024**2, safety_bytes)


def operator_gpu_headroom(store, *, settle_retirements=False):
    """Non-evictable reservations, counting each pending workspace once."""
    if settle_retirements:
        settle = getattr(store, 'settle_workspace_retirements', None)
        if settle is not None:
            settle()
    budget = store.budget_info()
    # Pending/failed workspaces remain part of gpu_workspace_bytes until
    # retirement succeeds. Only pending *tensor* retirement is additional.
    pending_tensors = max(0, budget.get('gpu_pending_retirement_bytes', 0)
                          - budget.get('gpu_pending_workspace_bytes', 0))
    committed = budget.get('gpu_workspace_bytes', 0) + budget.get('gpu_producer_bytes', 0) + pending_tensors
    return max(0, budget.get('gpu_budget_bytes', store.gpu_budget_bytes) - committed)


def operator_payload_budget(store, count, per_item_bytes, *, share=4):
    """Suggest useful operator scratch from the whole-job admission domain.

    Cache entries may yield through normal FrameStore admission. Already
    reserved producers/workspaces and pending retirement remain unavailable.
    This is a planning hint; the caller still reserves its complete native
    requirement, including fixed buffers, before acquiring inputs or computing.
    """
    if type(count) is not int or count < 0 or type(per_item_bytes) is not int or per_item_bytes <= 0:
        raise ValueError('invalid operator count or per-item workspace bytes')
    if type(share) is not int or share <= 0:
        raise ValueError('operator workspace share must be positive')
    flexible = operator_gpu_headroom(store)
    return min(max(1, count) * per_item_bytes, max(per_item_bytes, flexible // share))


def operator_workspace_cap(store, suggested_bytes, *, input_bytes=0, output_bytes=0):
    """Bound a native-enforced scratch suggestion by the shared job quota.

    This does not assert a smaller algorithmic minimum. The native allocator
    enforces the returned cap; all samples and scientific controls remain
    unchanged. Non-evictable/pending allocations are counted by headroom.
    """
    if (type(suggested_bytes) is not int or suggested_bytes <= 0
            or type(input_bytes) is not int or input_bytes < 0
            or type(output_bytes) is not int or output_bytes < 0):
        raise ValueError('invalid operator workspace/input/output bytes')
    available = operator_gpu_headroom(store, settle_retirements=False) - input_bytes - output_bytes
    if available < suggested_bytes:
        available = operator_gpu_headroom(store, settle_retirements=True) - input_bytes - output_bytes
    if available <= 0:
        from glass.engine.wbpp_frame_store import CapacityError
        raise CapacityError('operator inputs and outputs exceed available GPU quota')
    return min(suggested_bytes, available)


def measurement_admission(plan, input_bytes, headroom):
    """Fit sequential enforced caps into remaining job capacity; keep science."""
    normalized = int(plan.get("normalization_output_bytes", 0))
    available = headroom - input_bytes - normalized
    if plan["reserve_bytes"] + input_bytes <= headroom:
        return plan
    if available <= 0:
        from glass.engine.wbpp_frame_store import CapacityError
        raise CapacityError("measurement input and normalization exceed global GPU budget")
    limits = dict(plan["workspace_limits"])
    for name in ("statistics", "detector", "psf", "summary"):
        limits[name] = min(int(limits[name]), available)
    for name, parent in (("detector_candidates", "detector"), ("psf_candidates", "psf")):
        if name in limits:
            limits[name] = min(int(limits[name]), limits[parent])
    return {**plan, "workspace_limits": limits,
            "reserve_bytes": max(limits[k] for k in ("statistics", "detector", "psf", "summary")) + normalized}


def _check_detail(value):
    # A hidden device owner would defeat eviction even after logical last use.
    if isinstance(value, FrameHandle):
        return
    if hasattr(value, 'device_id') and hasattr(value, 'synchronize') and hasattr(value, 'nbytes'):
        raise TypeError('producer detail must use FrameHandles, not retained device tensors')
    if isinstance(value, dict):
        for child in value.values():
            _check_detail(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _check_detail(child)
    elif is_dataclass(value):
        for item in fields(value):
            _check_detail(getattr(value, item.name))


class JobRuntime:
    """Close once at job completion; a phase transition never clears storage."""
    def __init__(self, store: FrameStore, *, output_dir, trace=True, validation_internal_masks=False,
                 checkpoint_policy="all", checkpoint_stages=()):
        self.store = store
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._compute_owner = threading.get_ident()
        self._checkpoints, self._exports, self._prefetches = [], [], {}
        self.demand = DemandScheduler(store, persistence=PersistencePolicy(checkpoint_policy, tuple(checkpoint_stages)))
        self._deferred_json = []
        self.validation_internal_masks = bool(validation_internal_masks)
        self._closed = False
        self._started = time.perf_counter()
        self._metrics = dict(compute_calls=0, admission_seconds=0., callable_seconds=0.,
                             telemetry_seconds=0., required_persistence_wait_seconds=0.)
        self._trace = (self.output_dir / 'scheduler_events.jsonl').open('x', encoding='utf-8') if trace else None

    def _owner(self):
        if threading.get_ident() != self._compute_owner:
            raise RuntimeError('one thread owns scientific compute for this job')
        if self._closed:
            raise RuntimeError('job runtime is closed')

    def _record(self, event, **data):
        if self._trace is None:
            return
        start = time.perf_counter()
        self._trace.write(json.dumps(dict(event=event, elapsed_s=start-self._started,
                                          epoch_s=time.time(), **data), separators=(',', ':')) + '\n')
        # Buffered append only: no per-frame flush, fsync or file hash.
        self._metrics['telemetry_seconds'] += time.perf_counter() - start

    def prefetch(self, handles, *, next_use_start=0):
        self._owner()
        new = []
        for index, handle in enumerate(handles):
            self.store.set_next_use(handle, next_use_start + index)
            future = self._prefetches.get(handle.identity)
            if not self.store.status(handle)['device_resident'] and (future is None or future.done()):
                new.append(handle)
        futures = self.store.prefetch_device(new)
        self._prefetches.update((h.identity, f) for h, f in zip(new, futures, strict=True))
        return futures

    def prefetch_window(self, handles, first, *, bytes_budget, max_frames=64):
        """Caller supplies the upcoming byte window, rather than the whole DAG."""
        self._owner()
        if type(first) is not int or not 0 <= first <= len(handles):
            raise ValueError('first must be a valid input index')
        if type(bytes_budget) is not int or bytes_budget < 0 or type(max_frames) is not int or max_frames <= 0:
            raise ValueError('invalid lookahead byte/frame budget')
        chosen, used = [], 0
        for handle in handles[first:first+max_frames]:
            if chosen and used + handle.spec.nbytes > bytes_budget:
                break
            chosen.append(handle)
            used += handle.spec.nbytes
        return self.prefetch(chosen, next_use_start=first)

    def produce(self, stage, inputs, outputs, producer, *, scratch_bytes=0,
                reclaim_output_on_pressure=False):
        """Opt-in replay only for per-frame operations that change nothing but fresh outputs.

        Read-only operators with no outputs qualify too. Mutating integration
        and Drizzle accumulators keep the default. Failed outputs leave
        publication before reclaim/replay.
        """
        mover = getattr(self.store, 'mover_enabled', False)
        with ExitStack() as hold:
            for attempt in range(3):
                try:
                    return self._produce_once(stage, inputs, outputs, producer, scratch_bytes=scratch_bytes)
                except MemoryError as error:
                    if (attempt == 2 or not reclaim_output_on_pressure
                            or not str(error).startswith('fixed_gpu_arena_exhausted')):
                        raise
                    largest = max((spec.nbytes for _, spec in outputs.values()), default=0)
                    requested = re.match(r'fixed_gpu_arena_exhausted: requested=(\d+) ', str(error))
                    if requested:
                        largest = max(largest, int(requested[1]))
                    if mover and not attempt:
                        # Room made here must not be refilled by frames uploaded ahead.
                        hold.enter_context(self.store.quiet_uploads())
                    # Unwinding private scratch hides the failed allocation layout.
                    # First coalesce one usable hole; if rebuilding fragments it
                    # again, drain all idle cache before the final fresh attempt.
                    # Leased inputs and pending retirements stay protected/charged.
                    reclaim_options = dict(protected=tuple(inputs.values()), force_one=True)
                    if attempt == 1:
                        reclaim_options['drain_idle'] = True
                    if mover:
                        # This runs on the mover thread, which pending saves also need.
                        reclaim_options['wait_busy'] = False
                    # With the mover, nothing to reclaim is no reason to stop: the
                    # scratch that failed is gone and a replay may fit.
                    if not self.store.reclaim_gpu_contiguous(largest, **reclaim_options) and not mover:
                        raise
                    self._record('arena_pressure_retry', stage=stage, required_output_bytes=largest,
                                 attempt=attempt + 1, drain_idle=attempt == 1)

    def _produce_once(self, stage, inputs, outputs, producer, *, scratch_bytes=0):
        """Reserve outputs/scratch before leases; adopt native immutable tensors.

        Inputs map names to handles. Outputs map names to (FrameKey, FrameSpec).
        Producer receives borrowed tensors plus the shared JobTransferContext,
        returning DeviceProduction. Detail must retain only logical handles.
        """
        self._owner()
        self.demand.reserve_working_set(scratch_bytes + sum(s.nbytes for _, s in outputs.values()))
        started = time.perf_counter()
        handles = {}
        with ExitStack() as stack:
            workspace = stack.enter_context(self.store.workspace(scratch_bytes, label=stage))
            reservations = {n: stack.enter_context(self.store.reserve_producer(k, s))
                            for n, (k, s) in outputs.items()}
            if len(inputs) > 1 and hasattr(self.store, "prefetch_device") and hasattr(self.store, "status"):
                seen = set()
                missing = []
                try:
                    for h in inputs.values():
                        ident = getattr(h, "identity", None)
                        if ident is None or ident in seen:
                            continue
                        seen.add(ident)
                        st = self.store.status(h)
                        if st["discarded"]:
                            missing = []
                            break
                        if not st["device_resident"] and st["compute_ready"]:
                            missing.append(h)
                except Exception:
                    missing = []
                if len(missing) > 1:
                    self.store.prefetch_device(missing[1:], speculative=True)
            borrowed = {n: stack.enter_context(self.store.acquire_device(h)) for n, h in inputs.items()}
            admitted = time.perf_counter()
            self._metrics['admission_seconds'] += admitted - started
            self._record('compute_started', stage=stage, scratch_bytes=scratch_bytes,
                         sources={n: dict(source_id=h.key.source_id, version=h.key.version,
                                          reader_profile=h.key.reader_profile) for n, h in inputs.items()})
            if scratch_bytes:
                for tensor in borrowed.values():
                    workspace.track(tensor)
            result = producer(borrowed, self.store.transfer_context)
            ended = time.perf_counter()
            self._metrics['callable_seconds'] += ended - admitted
            self._metrics['compute_calls'] += 1
            if not isinstance(result, DeviceProduction) or set(result.tensors) != set(outputs):
                raise TypeError('producer must return exactly the declared device outputs')
            _check_detail(result.detail)
            if scratch_bytes:
                for tensor in result.tensors.values():
                    workspace.track(tensor)
            for name, tensor in result.tensors.items():
                handles[name] = reservations[name].publish(tensor)
                self.demand.produced(handles[name])
            detail = result.detail
            result.tensors.clear()
            del result, borrowed
        self._record('compute_published', stage=stage, admission_s=admitted-started,
                     callable_s=ended-admitted, outputs=list(handles))
        return handles, detail

    def checkpoint(self, handle, path, *, retention='checkpoint'):
        self._owner()
        path = Path(path)
        if not self.demand.checkpoint_required(handle, path, retention):
            artifact = dict(path=str(path), shape=list(handle.spec.shape), dtype=str(handle.spec.dtype),
                            persistence='omitted', materialized=False, storage='job-cache',
                            identity=dict(source_id=handle.key.source_id, version=handle.key.version,
                                          reader_profile=handle.key.reader_profile))
            self._record('checkpoint_omitted', **artifact['identity'], nbytes=handle.spec.nbytes)
            return artifact
        ticket = self.store.request_save(handle, path, required=True, retention=retention)
        artifact = dict(path=str(ticket.path), shape=list(handle.spec.shape),
                        dtype=str(handle.spec.dtype), persistence='pending')
        self._checkpoints.append((ticket, artifact))
        self._record('checkpoint_queued', source_id=handle.key.source_id,
                     version=handle.key.version, nbytes=handle.spec.nbytes, path=str(ticket.path))
        return artifact

    def discard(self, handle):
        self._owner()
        self.demand.forget(handle)
        self._prefetches.pop(handle.identity, None)
        self.store.discard(handle)

    def park(self, handle):
        self._owner()
        return self.store.park(handle)

    def declare_consumers(self, handle, consumers):
        self._owner()
        self.demand.declare((handle,), consumers=consumers)

    def consumer_complete(self, handle, consumer):
        self._owner()
        self.demand.consume(handle, consumer)

    def export(self, handles, path, writer, artifact, *, retention='checkpoint'):
        self._owner()
        if not isinstance(artifact, dict):
            raise TypeError('export artifact must be a mutable metadata dictionary')
        ticket = self.store.request_export(handles, path, writer, required=True, retention=retention)
        artifact['persistence'] = 'pending'
        self._exports.append((ticket, artifact))
        self._record('export_queued', path=str(ticket.path), source_count=len(ticket.handles))
        return artifact

    def defer_json(self, path, metadata):
        """Publish final metadata after all its required artifacts complete.

        The retained object contains scalar metadata/handle identities only.
        It can reference pending artifact dictionaries updated at final drain.
        """
        self._owner()
        path = Path(path).resolve()
        if path.suffix.lower() != '.json' or not path.is_relative_to(self.output_dir.resolve()):
            raise ValueError('deferred JSON must be a job-owned metadata path')
        _check_detail(metadata)
        self._deferred_json.append((path, metadata))

    def observe_internal_masks(self, stage_name, mask_handles):
        """Optional acceptance-only hashes; no population NPY/file handoff.

        Default production does no extra mask download/hash. The observer
        consumes computed masks only; baseline pixels are never task inputs.
        """
        self._owner()
        if not self.validation_internal_masks:
            return None
        if not isinstance(stage_name, str) or not re.fullmatch('[a-z0-9_]+', stage_name):
            raise ValueError('mask observation needs a simple stage name')
        items = tuple(mask_handles.items())
        if not items:
            raise ValueError('validation masks must be exposed before their final use')
        shape = items[0][1].spec.shape
        if any(h.spec.shape != shape or h.spec.dtype.name != 'uint8' for _, h in items):
            raise ValueError('validation masks require uniform UInt8 planes')
        path = self.output_dir / 'validation_masks' / (stage_name + '.json')
        path.parent.mkdir(exist_ok=True)
        def writer(destination, store):
            population, rows = hashlib.sha256(), []
            for source_id, handle in items:
                digest = hashlib.sha256()
                for _, chunk in store.iter_chunks(handle):
                    digest.update(chunk)
                    population.update(chunk)
                rows.append(dict(source_id=source_id, payload_sha256=digest.hexdigest()))
            report = dict(schema_version=1, purpose='acceptance_only_internal_mask_comparison',
                          stage=stage_name, dtype='uint8', order='C', frame_shape=list(shape),
                          population_shape=[len(items), *shape], source_ids=[x[0] for x in items],
                          payload_sha256=population.hexdigest(), frames=rows,
                          baseline_products_used_as_scientific_inputs=False)
            from glass.api import _atomic_json
            _atomic_json(destination, report)
            with destination.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            return dict(path=str(destination), purpose=report['purpose'], sha256=digest)
        return self.export([h for _, h in items], path, writer,
                           dict(path=str(path), purpose='acceptance_only_internal_mask_comparison'))

    def complete_required(self, *, timeout=None):
        self._owner()
        start = time.perf_counter()
        self.store.complete_required(timeout=timeout)
        for ticket, artifact in self._checkpoints:
            saved = ticket.result(timeout=0)
            artifact.update(path=str(saved.path), sha256=saved.byte_hash, persistence='complete')
        for ticket, artifact in self._exports:
            artifact.update(ticket.result(timeout=0), persistence='complete')
        if self._deferred_json:
            from glass.api import _atomic_json
            from glass.wbpp_independent import _json_value
            for path, metadata in self._deferred_json:
                path.parent.mkdir(parents=True, exist_ok=True)
                _atomic_json(path, _json_value(metadata))
            self._deferred_json.clear()
        self._metrics['required_persistence_wait_seconds'] += time.perf_counter()-start
        self._record('required_persistence_complete', checkpoint_count=len(self._checkpoints))

    def stats(self):
        return dict(self._metrics, elapsed_seconds=time.perf_counter()-self._started,
                    timing_scope='host callable/admission intervals; GPU event readiness is not a kernel duration',
                    cache=self.store.stats(), demand=self.demand.stats())

    def completed_artifacts(self):
        """Final manifest for compute events whose persistence was pending.

        This does not wait or rewrite individual progress histories; callers
        first use complete_required at the overall success boundary.
        """
        self._owner()
        if any(not t.future.done() or a.get('persistence') != 'complete'
               for t, a in [*self._checkpoints, *self._exports]):
            raise RuntimeError('required artifacts have not all completed')
        return [dict(artifact) for _, artifact in [*self._checkpoints, *self._exports]]

    def close(self, *, cancel=False, timeout=None):
        from glass.wbpp_frame_isolation import attach_runtime_shutdown_error
        if self._closed:
            return
        self._owner()
        primary = None
        try:
            if not cancel:
                self.complete_required(timeout=timeout)
        except BaseException as error:
            primary = error
        try:
            abort = cancel or primary is not None
            self.store.close(cancel=abort, timeout=timeout, allow_cancelled_required=abort)
        except BaseException as error:
            if primary is None:
                primary = error
            elif error is not primary:
                primary.add_note(f'FrameStore shutdown also failed: {type(error).__name__}: {error}')
            attach_runtime_shutdown_error(primary, error, "frame_store_close")
        self._closed = bool(self.store.stats()['closed'])
        if self._closed and self._trace is not None:
            self._trace.close()
            self._trace = None
        if primary is not None:
            raise primary

    def __enter__(self):
        self._owner()
        return self

    def __exit__(self, exc_type, error, _):
        try:
            self.close(cancel=exc_type is not None)
        except BaseException as shutdown_error:
            from glass.wbpp_frame_isolation import attach_runtime_shutdown_error
            attach_runtime_shutdown_error(error if error is not None else shutdown_error,
                                          shutdown_error, "job_runtime_close")
            if error is None:
                raise
            error.add_note(f'Job runtime shutdown also failed: {type(shutdown_error).__name__}: {shutdown_error}')
