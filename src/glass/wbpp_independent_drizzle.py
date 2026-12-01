"""Persist independent Drizzle products from ordinary II or FI stage metadata."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import operator

import numpy as np


class NormalizedDrizzleSources(Sequence):
    """Job-local source descriptors; at most the requested frame is loaded.

    Float inputs are copied before the temporary mapping is closed. UInt16
    inputs still pass through the existing native GPU normalization function,
    preserving its exact scientific convention. No previous job is consulted.
    """

    def __init__(self, paths, normalizer):
        self.paths = tuple(paths)
        self.normalizer = normalizer
        self.loaded_frames = 0
        self.max_frame_bytes = 0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return type(self)(self.paths[index], self.normalizer)
        path = self.paths[operator.index(index)]
        mapped = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            pixels = self.normalizer(mapped)
            if np.shares_memory(pixels, mapped):
                pixels = np.array(pixels, dtype=np.float32, order="C", copy=True)
            self.loaded_frames += 1
            self.max_frame_bytes = max(self.max_frame_bytes, pixels.nbytes)
            return pixels
        finally:
            mapping = getattr(mapped, "_mmap", None)
            if mapping is not None:
                mapping.close()

    def info(self):
        return {"policy": "one_source_frame_from_current_job", "frames": len(self),
                "loaded_frames": self.loaded_frames, "max_frame_bytes": self.max_frame_bytes,
                "kept_normalized_frames": 0}


def _prefetchable(store, handle):
    st = store.status(handle)
    return not st["discarded"] and not st["device_resident"] and st["compute_ready"]


class LeasedDrizzleSources:
    """Acquire the immutable PRE-SA read view from the shared job catalog."""

    def __init__(self, store, source_ids, handle_map, *, retire_after_use=False, prefetch_window=0, cfa_channel=None,
                 alias=None):
        if type(retire_after_use) is not bool:
            raise ValueError("retire_after_use must be boolean")
        self.retire_after_use = retire_after_use
        self.prefetch_window = int(prefetch_window)
        self._submitted, self._retired = set(), set()
        self.store = store
        self.handles = tuple(handle_map[source_id] for source_id in source_ids)
        for source_id, handle in zip(source_ids, self.handles, strict=True):
            original_id = source_id if cfa_channel is None else source_id.removesuffix("+" + "RGB"[cfa_channel])
            if alias is not None:
                original_id = source_id + "+" + alias
            version = "post_cc.pre_sa.read" if cfa_channel is None else "cfa.drizzle.read"
            if (handle.job_id != store.job_id or handle.key.source_id != original_id
                    or handle.key.version != version
                    or handle.key.reader_profile != "xisf-default-f32"):
                raise ValueError(f"Drizzle requires this job's {version} / xisf-default-f32 handle")
            if np.dtype(handle.spec.dtype) != np.dtype(np.float32) or len(handle.spec.shape) not in (2, 3):
                raise ValueError("Drizzle read-view handles must describe Float32 mono/RGB planes")
        if not self.handles:
            raise ValueError("Drizzle source handles are empty")
        self.source_shape = self.handles[0].spec.shape
        self.acquisitions = 0
        self._retained = []

    def __len__(self):
        return len(self.handles)

    def __enter__(self):
        try:
            for handle in self.handles:
                self.store.retain(handle)
                self._retained.append(handle)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        while self._retained:
            self.store.release(self._retained.pop())

    @contextmanager
    def acquire(self, index):
        if self.retire_after_use and index in self._submitted:
            raise ValueError("retiring Drizzle sources are single-pass by index")
        if self.prefetch_window > 0 and hasattr(self.store, "prefetch_device") and hasattr(self.store, "status"):
            if index == 0:
                if hasattr(self.store, "set_next_use"):
                    for offset, h in enumerate(self.handles):
                        self.store.set_next_use(h, offset)
                ahead = [h for h in self.handles[1 : 1 + self.prefetch_window] if _prefetchable(self.store, h)]
            elif index + self.prefetch_window < len(self.handles):
                cand = self.handles[index + self.prefetch_window]
                ahead = [cand] if _prefetchable(self.store, cand) else []
            else:
                ahead = []
            if ahead:
                self.store.prefetch_device(ahead, speculative=True)
        handle = self.handles[index]
        with self.store.acquire_device(handle) as tensor:
            self.acquisitions += 1
            try:
                yield tensor
            finally:
                tensor = None
        if self.retire_after_use:
            # The resident DI loop submits each index once. Release only this
            # provider's retain; duplicates/other owners still protect aliases.
            self._submitted.add(index)
            for position, retained in enumerate(self._retained):
                if retained is handle:
                    self._retained.pop(position)
                    self.store.release(handle)
                    break
            else:
                raise RuntimeError("retiring sources require an entered ownership scope")
            if self.store.status(handle)["logical_references"] == 0:
                self.store.discard(handle)
                self._retired.add(handle.identity)

    def info(self):
        info = {"policy": "shared_job_frame_store_device_lease", "frames": len(self),
                "acquisitions": self.acquisitions, "normalization_repeated": False,
                "version": "post_cc.pre_sa.read", "reader_profile": "xisf-default-f32"}
        if self.retire_after_use:
            info["last_use_discarded_frames"] = len(self._retired)
        return info


class LeasedDrizzleMasks:
    """Logical mask identities stay valid; only the active mask is pinned."""

    def __init__(self, store, source_ids, handles, reference_shape, *, channels=1, prefetch_window=0):
        from glass.engine.wbpp_frame_store import FrameHandle
        self.store = store
        self.prefetch_window = int(prefetch_window)
        self.handles = tuple(handles[source_id] for source_id in source_ids)
        self._retained = []
        self.acquisitions = 0
        for source_id, handle in zip(source_ids, self.handles, strict=True):
            if not isinstance(handle, FrameHandle) or handle.job_id != store.job_id or handle.key.source_id != source_id:
                raise ValueError("Drizzle mask handle must identify this job's active source")
            expected = {(channels, *reference_shape)}
            if channels == 1:
                expected.add(tuple(reference_shape))
            if np.dtype(handle.spec.dtype) != np.dtype(np.uint8) or handle.spec.shape not in expected:
                raise ValueError("Drizzle mask handles must be UInt8 in reference geometry")

    def __len__(self):
        return len(self.handles)

    def __enter__(self):
        try:
            for handle in self.handles:
                self.store.retain(handle)
                self._retained.append(handle)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        while self._retained:
            self.store.release(self._retained.pop())

    @contextmanager
    def acquire(self, index):
        if self.prefetch_window > 0 and hasattr(self.store, "prefetch_device") and hasattr(self.store, "status"):
            if index == 0:
                ahead = [h for h in self.handles[1 : 1 + self.prefetch_window] if _prefetchable(self.store, h)]
            elif index + self.prefetch_window < len(self.handles):
                cand = self.handles[index + self.prefetch_window]
                ahead = [cand] if _prefetchable(self.store, cand) else []
            else:
                ahead = []
            if ahead:
                self.store.prefetch_device(ahead, speculative=True)
        with self.store.acquire_device(self.handles[index]) as mask:
            self.acquisitions += 1
            yield mask


class LeasedDrizzleGrids:
    """Acquire pre-evaluated Float64 TPS node grids from the shared job catalog."""

    def __init__(self, store, source_ids, handle_map, *, retire_after_use=False, prefetch_window=0,
                 cfa_channel=None):
        from glass.engine.wbpp_frame_store import FrameHandle
        if type(retire_after_use) is not bool:
            raise ValueError("retire_after_use must be boolean")
        self.retire_after_use = retire_after_use
        self.prefetch_window = int(prefetch_window)
        self._submitted, self._retired = set(), set()
        self.store = store
        self.handles = tuple(handle_map[source_id] for source_id in source_ids)
        for source_id, handle in zip(source_ids, self.handles, strict=True):
            original_id = source_id if cfa_channel is None else source_id.removesuffix("+" + "RGB"[cfa_channel])
            if (not isinstance(handle, FrameHandle) or handle.job_id != store.job_id
                    or handle.key.source_id != original_id or handle.key.version != "sa.tps.nodes"
                    or np.dtype(handle.spec.dtype) != np.dtype(np.float64)):
                raise ValueError("Drizzle grid handle must identify this job's Float64 sa.tps.nodes")
        self.acquisitions = 0
        self._retained = []

    def __len__(self):
        return len(self.handles)

    def __enter__(self):
        try:
            for handle in self.handles:
                self.store.retain(handle)
                self._retained.append(handle)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        while self._retained:
            self.store.release(self._retained.pop())

    @contextmanager
    def acquire(self, index):
        if self.retire_after_use and index in self._submitted:
            raise ValueError("retiring Drizzle grids are single-pass by index")
        if self.prefetch_window > 0 and hasattr(self.store, "prefetch_device") and hasattr(self.store, "status"):
            if index == 0:
                ahead = [h for h in self.handles[1 : 1 + self.prefetch_window] if _prefetchable(self.store, h)]
            elif index + self.prefetch_window < len(self.handles):
                cand = self.handles[index + self.prefetch_window]
                ahead = [cand] if _prefetchable(self.store, cand) else []
            else:
                ahead = []
            if ahead:
                self.store.prefetch_device(ahead, speculative=True)
        handle = self.handles[index]
        with self.store.acquire_device(handle) as tensor:
            self.acquisitions += 1
            try:
                yield tensor
            finally:
                tensor = None
        if self.retire_after_use:
            self._submitted.add(index)
            for position, retained in enumerate(self._retained):
                if retained is handle:
                    self._retained.pop(position)
                    self.store.release(handle)
                    break
            else:
                raise RuntimeError("retiring grids require an entered ownership scope")
            if self.store.status(handle)["logical_references"] == 0:
                self.store.discard(handle)
                self._retired.add(handle.identity)


class LeasedDrizzleModels:
    """Acquire at most one model's coefficient handles, without materializing."""

    def __init__(self, store, models):
        from glass.engine.wbpp_frame_store import FrameHandle
        from glass.engine.wbpp_local_normalization import WBPPDeviceNormalizationData
        from glass.engine.wbpp_drizzle_integration import drizzle_ln_workspace_bytes
        self.store, self.models = store, tuple(models)
        self.workspace_bytes = max((drizzle_ln_workspace_bytes(model) for model in self.models), default=0)
        self._retained = []
        self._handles = {}
        self.acquisitions = 0
        for model in self.models:
            if isinstance(model, WBPPDeviceNormalizationData):
                for value in model.device_tensors().values():
                    if isinstance(value, FrameHandle):
                        if value.job_id != store.job_id:
                            raise ValueError("LN coefficient handle belongs to another job")
                        self._handles[id(value)] = value

    def __len__(self):
        return len(self.models)

    def __enter__(self):
        try:
            for handle in self._handles.values():
                self.store.retain(handle)
                self._retained.append(handle)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        while self._retained:
            self.store.release(self._retained.pop())

    @contextmanager
    def acquire(self, index):
        from glass.engine.wbpp_frame_store import FrameHandle
        from glass.engine.wbpp_local_normalization import WBPPDeviceNormalizationData
        model = self.models[index]
        with ExitStack() as coefficients:
            if isinstance(model, WBPPDeviceNormalizationData):
                fields = {name: coefficients.enter_context(self.store.acquire_device(value))
                          if isinstance(value, FrameHandle) else value
                          for name, value in model.device_tensors().items()}
                model = model.with_device_tensors(fields)
            self.acquisitions += 1
            yield model


def run_drizzle_integration(metadata, rejection_masks, model_by_id, reference_shape,
                           context, output, progress, *, frame_store=None,
                           source_handles=None, transfer_context=None, workspace_reserved=False,
                           return_device=False):
    """Run ordered DI with optional per-frame FrameStore auxiliary leases.

    With return_device=True the caller reserves both published output planes
    and the transient workspace, then adopts result.pixels/result.weights into
    its producer reservations. This branch performs no artifact persistence.
    The default retains the legacy (paths, products) result and host saving.
    """
    from glass.api import GlassAPIError, _atomic_json
    from glass.engine.wbpp_drizzle_integration import config_from_wbpp, drizzle_memory_requirements, integrate_drizzle_gpu
    from glass.engine.wbpp_measurement_gpu import normalize_xisf_input_gpu
    from glass.wbpp_independent import _json_value, _save_array

    if metadata is None or rejection_masks is None:
        raise GlassAPIError("missing_drizzle_metadata", "Integration did not produce independent drizzle metadata")
    progress("drizzle_integration", "running")
    active = metadata["source_ids"]
    solutions = context["registration_products"]
    controls = context["group_parameters"]
    frame_store = context.get("frame_store") if frame_store is None else frame_store
    source_handles = context.get("drizzle_source_handles") if source_handles is None else source_handles
    transfer_context = context.get("job_transfer_context") if transfer_context is None else transfer_context
    if (frame_store is None) != (source_handles is None):
        raise ValueError("shared Drizzle transport requires both frame_store and source_handles")
    config = config_from_wbpp({key.removeprefix("drizzleData."): value
                              for key, value in controls.items() if key.startswith("drizzleData.")})
    if context.get("drizzle_cfa_pattern"):
        config = replace(config, cfa_pattern=context["drizzle_cfa_pattern"],
                         cfa_channel=context["drizzle_cfa_channel"])
    if type(workspace_reserved) is not bool or type(return_device) is not bool:
        raise ValueError("workspace_reserved and return_device must be boolean")
    if return_device and (frame_store is None or not workspace_reserved):
        raise ValueError("device DI outputs require caller-reserved shared output/workspace lifetime")
    grid_handles = context.get("drizzle_grid_handles")
    with ExitStack() as ownership:
        device_budget = None
        distortion_grids = None
        models = [model_by_id[x] for x in active]
        if frame_store is None:
            sources = NormalizedDrizzleSources([context["calibrated"][x] for x in active], normalize_xisf_input_gpu)
        else:
            drizzle_prefetch = 6 if hasattr(frame_store, "prefetch_device") and len(set(active)) == len(active) else 0
            retire = not context.get("retain_drizzle_sources")
            sources = LeasedDrizzleSources(frame_store, active, source_handles, retire_after_use=retire,
                                           prefetch_window=drizzle_prefetch, cfa_channel=context.get("drizzle_cfa_channel"),
                                           alias=context.get("drizzle_source_alias"))
            models = LeasedDrizzleModels(frame_store, models)
            source_shape = tuple(sources.source_shape)
            channels = 1 if len(source_shape) == 2 else source_shape[0]
            if isinstance(rejection_masks, Mapping):
                rejection_masks = LeasedDrizzleMasks(frame_store, active, rejection_masks, reference_shape, channels=channels, prefetch_window=drizzle_prefetch)
            if grid_handles and all(x in grid_handles for x in active):
                distortion_grids = LeasedDrizzleGrids(frame_store, active, grid_handles, retire_after_use=retire,
                    prefetch_window=drizzle_prefetch, cfa_channel=context.get("drizzle_cfa_channel", context.get("drizzle_grid_color_channel")))
            plan = drizzle_memory_requirements(tuple(reference_shape), source_shape[-2:], config=config,
                                               channels=channels, source_channels=channels,
                                               borrowed_rejection=callable(getattr(rejection_masks, "acquire", None)),
                                               ln_workspace_bytes=models.workspace_bytes)
            # Source residency is charged to its FrameStore entry. The shared
            # scheduler reserves only DI outputs, scalar/maps and scratch here.
            device_budget = plan["workspace_bytes_excluding_borrowed_source"]
            if not workspace_reserved:
                ownership.enter_context(frame_store.workspace(device_budget, label="Drizzle integration"))
            ownership.enter_context(sources)
            ownership.enter_context(models)
            if isinstance(rejection_masks, LeasedDrizzleMasks):
                ownership.enter_context(rejection_masks)
            if distortion_grids is not None:
                ownership.enter_context(distortion_grids)
        matrices = np.asarray([solutions[x]["matrix"] for x in active])
        cfa_scale = context.get("drizzle_cfa_scale", 1)
        if cfa_scale != 1:
            center = (cfa_scale - 1) / 2
            mosaic_geometry = np.asarray([[cfa_scale, 0, center], [0, cfa_scale, center], [0, 0, 1]])
            matrices = mosaic_geometry @ matrices
        result = integrate_drizzle_gpu(
            sources,
            matrices, reference_shape=reference_shape,
            **{name: metadata[name] for name in ("weights", "locations", "scales", "reference_locations", "pedestals")},
            rejection_masks=rejection_masks, models=models,
            distortion_models=[solutions[x].get("distortion_model") for x in active],
            **({"distortion_grids": distortion_grids} if distortion_grids is not None else {}),
            config=config, device_budget_bytes=device_budget, transfer_context=transfer_context,
            return_device=return_device,
            **({"source_coordinate_scale": cfa_scale} if cfa_scale != 1 else {}),
        )
    result.audit["source_transport"] = sources.info()
    if return_device:
        result.audit["persistence"] = "caller_adopts_published_tensors_into_shared_store"
        progress("drizzle_integration", "succeeded", {"audit": result.audit, "device_outputs": True})
        return result
    directory = output / "drizzle"
    directory.mkdir()
    products = {name: _save_array(directory, name, pixels)
                for name, pixels in (("pixels", result.pixels), ("weights", result.weights))}
    _atomic_json(directory / "result.json", {"audit": result.audit, "source_ids": active,
                 "metadata": _json_value(metadata), "outputs": products})
    progress("drizzle_integration", "succeeded", {"outputs": products, "audit": result.audit})
    return {"drizzle_" + name: value["path"] for name, value in products.items()}, products
