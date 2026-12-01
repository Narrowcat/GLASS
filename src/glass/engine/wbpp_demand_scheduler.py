"""One task's demand priorities and output policy; no scientific arithmetic.

The FrameStore owns all storage/events. This layer ranks future consumers and
admits speculative traffic only from headroom left after declared computation.
It never resets the cache at a phase boundary or requires a file for a handoff.
"""
from __future__ import annotations

from dataclasses import dataclass


CHECKPOINT_STAGES = frozenset({"calibrated", "linear_pattern_corrected",
    "cosmetic_corrected", "registered", "linear_pattern_reference", "ln_reference"})


@dataclass(frozen=True)
class PersistencePolicy:
    mode: str = "all"
    selected: tuple[str, ...] = ()

    def __post_init__(self):
        if self.mode not in {"all", "final"}:
            raise ValueError("checkpoint policy must be all or final")
        if any(s not in CHECKPOINT_STAGES for s in self.selected):
            raise ValueError("unknown requested checkpoint stage")

    def required(self, path, retention):
        return retention == "final" or self.mode == "all" or path.parent.name in self.selected


@dataclass
class Demand:
    handle: object
    order: int
    consumers: set[str]
    next_use: int | None = None


class DemandScheduler:
    """Job-wide metadata only; FrameHandles never retain hidden device owners."""
    MOVER_WINDOW = 8

    def __init__(self, store, *, persistence=None):
        self.store = store
        self.persistence = persistence or PersistencePolicy()
        self.phase = 0
        self.phase_name = "input"
        self._order = 0
        self._demands = {}
        self._futures = {}
        self._future_tiers = {}
        self._workspace_reserve = 0
        self._reader_views = {}
        self._metrics = dict(prefetch_submitted=0, prefetch_deferred=0,
            prefetch_payload_bytes=0, host_prefetch_submitted=0, checkpoints_omitted=0,
            checkpoint_payload_bytes_avoided=0, reader_view_hits=0,
            reader_view_misses=0, last_consumer_releases=0,
            expired_next_use_hints=0)

    def enter_phase(self, name):
        # A monotonic task ordinal; per-group/frame indices may repeat.
        self.phase += 1
        self.phase_name = str(name)
        # Expire scheduling metadata, never image versions or outstanding
        # owners. An old production ordinal is not evidence of an imminent
        # consumer in the new phase. Explicit future-phase hints survive.
        boundary = self.phase << 32
        for demand in self._demands.values():
            if demand.next_use is not None and demand.next_use < boundary:
                self.store.set_next_use(demand.handle, None)
                demand.next_use = None
                self._metrics["expired_next_use_hints"] += 1
        # This is speculative headroom only. FrameStore continues charging
        # active/pending workspaces and producers independently.
        self._workspace_reserve = 0
        self.store.set_prefetch_reserve(0, reset=True)
        if getattr(self.store, "mover_enabled", False):
            self.store.set_wanted(())
        return self.phase

    def reserve_working_set(self, nbytes):
        if type(nbytes) is not int or nbytes < 0:
            raise ValueError("working set reservation must be nonnegative bytes")
        self._workspace_reserve = max(self._workspace_reserve, nbytes)
        self.store.set_prefetch_reserve(self._workspace_reserve)

    def declare(self, handles, *, consumers=()):
        for handle in handles:
            demand = self._demands.get(handle.identity)
            if demand is None:
                self._order += 1
                demand = Demand(handle, self._order, set())
                self._demands[handle.identity] = demand
            demand.consumers.update(consumers)
        return tuple(handles)

    def needed_next(self, handles):
        # Move the actual upcoming consumers ahead of older speculative plans.
        for index, handle in enumerate(handles):
            self.declare((handle,))
            self._set_next_use(handle, (self.phase << 32) + index)

    def produced(self, handle):
        self.declare((handle,))
        self._set_next_use(handle, (self.phase << 32) + self._order)

    def postpone(self, handles, phases):
        if type(phases) is not int or phases < 0:
            raise ValueError("invalid future phase offset")
        for index, handle in enumerate(handles):
            self.declare((handle,))
            self._set_next_use(handle, ((self.phase + phases) << 32) + index)

    def set_next_use(self, handle, sequence):
        self.declare((handle,))
        self._set_next_use(handle, sequence)

    def _set_next_use(self, handle, sequence):
        self.store.set_next_use(handle, sequence)
        self._demands[handle.identity].next_use = sequence

    def lookahead(self, handles, first, *, working_bytes=0):
        if type(first) is not int or not 0 <= first <= len(handles):
            raise ValueError("invalid demand cursor")
        self.reserve_working_set(working_bytes)
        upcoming = tuple(handles[first:])
        self.needed_next(upcoming)
        if getattr(self.store, "mover_enabled", False):
            # Loop order already names the next frames; the mover does the rest.
            self.store.set_wanted(upcoming[:self.MOVER_WINDOW])
            return ()
        capacity = self.store.capacity_snapshot()
        # Running prefetch is charged by FrameStore already. Queued requests
        # need a separate reservation so repeated calls cannot overbook it.
        queued = sum(h.spec.nbytes for identity, (h, f) in self._futures.items()
                     if not f.done() and not f.running() and self._future_tiers.get(identity) == "device")
        host_queued = sum(h.spec.nbytes for identity, (h, f) in self._futures.items()
                         if not f.done() and not f.running() and self._future_tiers.get(identity) == "host")
        extra = max(0, self._workspace_reserve-capacity["workspace_bytes"])
        headroom = max(0, capacity["gpu_available_bytes"] - extra - queued)
        chosen, host_chosen = [], []
        host_headroom = max(0, capacity["ram_available_bytes"]-host_queued)
        for handle in upcoming:
            state = self.store.status(handle)
            if state["device_resident"]:
                continue
            existing = self._futures.get(handle.identity)
            if existing is not None and not existing[1].done():
                continue
            if handle.spec.nbytes > headroom:
                if not state["host_resident"] and handle.spec.nbytes <= host_headroom:
                    host_chosen.append(handle)
                    host_headroom -= handle.spec.nbytes
                    continue
                self._metrics["prefetch_deferred"] += 1
                continue
            chosen.append(handle)
            headroom -= handle.spec.nbytes
        futures = self.store.prefetch_device(chosen, speculative=True,
                                             reserve_bytes=self._workspace_reserve)
        for handle, future in zip(chosen, futures, strict=True):
            self._futures[handle.identity] = (handle, future)
            self._future_tiers[handle.identity] = "device"
        host_futures = self.store.prefetch_device(host_chosen, speculative=True, tier="host") if host_chosen else ()
        for handle, future in zip(host_chosen, host_futures, strict=True):
            self._futures[handle.identity] = (handle, future)
            self._future_tiers[handle.identity] = "host"
        self._metrics["prefetch_submitted"] += len(chosen)
        self._metrics["prefetch_payload_bytes"] += sum(h.spec.nbytes for h in chosen)
        self._metrics["host_prefetch_submitted"] += len(host_chosen)
        return tuple(futures) + tuple(host_futures)

    def consume(self, handle, consumer):
        demand = self._demands.get(handle.identity)
        if demand is None or consumer not in demand.consumers:
            raise ValueError("undeclared image consumer")
        demand.consumers.remove(consumer)
        if not demand.consumers:
            self.forget(handle)
            self.store.discard(handle)
            self._metrics["last_consumer_releases"] += 1

    def forget(self, handle):
        self._demands.pop(handle.identity, None)
        future = self._futures.pop(handle.identity, None)
        self._future_tiers.pop(handle.identity, None)
        if future is not None and not future[1].running():
            future[1].cancel()
        for key, value in list(self._reader_views.items()):
            if value.identity == handle.identity:
                del self._reader_views[key]

    def reader_view(self, source, profile):
        key = source.identity, profile
        handle = self._reader_views.get(key)
        if handle is not None:
            try:
                if not self.store.status(handle)["discarded"]:
                    self._metrics["reader_view_hits"] += 1
                    return handle
            except Exception:
                # Domain/closed errors propagate at ordinary acquisition;
                # an explicitly retired view is a cache miss.
                raise
            del self._reader_views[key]
        self._metrics["reader_view_misses"] += 1
        return None

    def publish_reader_view(self, source, profile, view):
        self._reader_views[source.identity, profile] = view

    def checkpoint_required(self, handle, path, retention):
        required = self.persistence.required(path, retention)
        if not required:
            self._metrics["checkpoints_omitted"] += 1
            self._metrics["checkpoint_payload_bytes_avoided"] += handle.spec.nbytes
        return required

    def stats(self):
        return dict(self._metrics, phase=self.phase, phase_name=self.phase_name,
            workspace_reserve_bytes=self._workspace_reserve,
            declared_versions=len(self._demands),
            future_consumers=sum(len(d.consumers) for d in self._demands.values()),
            persistence_mode=self.persistence.mode, selected_checkpoints=list(self.persistence.selected))
