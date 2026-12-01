"""WBPP FastIntegration stage assembly, separate from ordinary SA/LN/II."""
from __future__ import annotations

import os

import numpy as np


def available_host_memory_bytes() -> int:
    """Read the host RAM quantity used by WBPP's batch-size calculation."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in (
                    "total_physical", "available_physical", "total_pagefile", "available_pagefile",
                    "total_virtual", "available_virtual", "available_extended_virtual")]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        function = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
        function.argtypes = [ctypes.POINTER(MemoryStatus)]
        function.restype = wintypes.BOOL
        if not function(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(status.available_physical)
    return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))


def run_fast_integration(eligible, calibrated, reference, reference_id, params, request,
                         output, progress, masters, *, context, load_frame=None, shared_alignment=None):
    from glass.api import _atomic_json
    from glass.engine.wbpp_fast_integration import integrate_fast_gpu, wbpp_batch_plan
    from glass.engine.wbpp_measurement_gpu import normalize_xisf_input_gpu
    from glass.wbpp_independent import _json_value, _save_array

    controls = context["group_parameters"]
    save_registered = controls.get("fastIntegrationData.saveRegisteredImages", False)
    drizzle = controls.get("drizzleData.enabled", False)
    memory = available_host_memory_bytes()
    plan = wbpp_batch_plan(int(reference.size) * 4, memory)
    registered = {}
    registration_dir = output / "registered"
    if save_registered:
        registration_dir.mkdir(exist_ok=True)
    mask_directory = output / "fast_rejection_masks"
    if drizzle:
        mask_directory.mkdir()

    def load(path):
        return normalize_xisf_input_gpu(np.load(path, mmap_mode="r"))

    def registered_frame(source_id, pixels, solution, audit):
        solution = dict(solution)
        detail = {"audit": audit, "matrix": solution["matrix"], "weight": solution["weight"]}
        if save_registered:
            product = _save_array(registration_dir, source_id, pixels)
            registered[source_id] = product["path"]
            detail["output"] = product
        if drizzle:
            mask = _save_array(mask_directory, source_id, solution.pop("rejection_mask"))
            solution["rejection_mask_path"] = mask["path"]
        context["registration_products"][source_id] = solution
        progress("fast_register:" + source_id, "succeeded", detail)

    progress("fast_integration", "running", {"available_host_memory_bytes": memory, **plan})
    # The reference is already read and normalized. The loader accepts that
    # array as well as the saved independently calibrated target paths.
    def loader(value):
        if isinstance(value, np.ndarray):
            return value
        return load_frame(value) if load_frame is not None else load(value)

    result = integrate_fast_gpu([calibrated[x] for x in eligible], reference_image=reference,
        source_ids=eligible, reference_source_id=reference_id if reference_id in calibrated else None,
        loader=loader, weighting_scheme=controls.get("fastIntegrationData.weightingScheme", 0),
        batch_size=plan["integrationBatchSize"], tile_rows=request["options"]["tile_rows"],
        generate_rejection_maps=params.get("generateRejectionMaps", True),
        include_rejection_masks=drizzle,
        registered_callback=registered_frame, shared_alignment=shared_alignment)
    directory = output / "fast_integration"
    directory.mkdir()
    files = {name: _save_array(directory, name, values) for name in
             ("pixels", "coverage", "weight_sums", "rejection_low", "rejection_high")
             if (values := getattr(result, name)) is not None}
    result.audit["batch_plan"] = {"available_host_memory_bytes": memory, **plan}
    _atomic_json(directory / "result.json", {"audit": result.audit, "frames": _json_value(result.frames), "outputs": files})
    progress("fast_integration", "succeeded", {"outputs": files, "audit": result.audit})
    active = [row["source_id"] for row in result.frames if row["status"] == "integrated"]
    outputs = {key: value["path"] for key, value in files.items()}
    drizzle_products = {}
    if drizzle:
        from glass.wbpp_independent_drizzle import run_drizzle_integration
        solutions = context["registration_products"]
        metadata = {"source_ids": active, "backend": "cuda", "pedestals": np.zeros(len(active)),
                    **{plural: np.asarray([solutions[x]["drizzle_metadata"][single] for x in active], dtype=np.float64)
                       for single, plural in (("location", "locations"), ("reference_location", "reference_locations"),
                                              ("scale", "scales"), ("weight", "weights"))}}
        paths, drizzle_products = run_drizzle_integration(metadata,
            [np.load(solutions[x]["rejection_mask_path"], mmap_mode="r") for x in active],
            {x: None for x in active}, result.pixels.shape, context, output, progress)
        outputs.update(paths)
    return {"outputs": outputs, "primary_output": "drizzle_pixels" if drizzle else "pixels",
            "drizzle_products": drizzle_products,
            "masters": masters, "registered_images": registered,
            "included_source_ids": active,
            "registration_failed_source_ids": [row["source_id"] for row in result.frames if row["status"] == "failed"],
            "ln_failed_source_ids": [], "actual_backend": "cuda", "native_runtime_required": False,
            "wbpp_equivalence": "not_certified"}
