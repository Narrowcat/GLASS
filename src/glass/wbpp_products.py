"""Describe and optionally export products published by an independent job."""
from __future__ import annotations

from hashlib import file_digest, sha256
import os
from pathlib import Path
import re
import tempfile

from glass.api import API_VERSION, GlassAPIError, inspect_job, read_job_event_detail


FINAL_LIGHT_PRODUCTS = frozenset({"pixels", "drizzle_pixels", *(f"{channel}_{name}" for channel in "rgb"
                                    for name in ("pixels", "drizzle_pixels"))})


def _image_path(root, value):
    if isinstance(value, dict):
        value = value.get("path")
    if not isinstance(value, str):
        return None
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        return None
    return path


def _describe(path):
    import numpy as np

    if path.suffix.lower() in {".fit", ".fits", ".fts"}:
        from astropy.io import fits

        header = fits.getheader(path)
        shape = [int(header[f"NAXIS{axis}"]) for axis in range(int(header["NAXIS"]), 0, -1)]
        return {"format": "fits", "shape": shape, "bitpix": int(header["BITPIX"])}
    if path.suffix.lower() == ".npy":
        image = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            return {"format": "npy", "shape": list(image.shape), "dtype": str(image.dtype)}
        finally:
            image._mmap.close()
    return {"format": path.suffix.lower().lstrip(".")}


def _export_fits(root, key, source, metadata=None):
    from astropy.io import fits
    import numpy as np

    from glass.io.fits_io import write_fits_data
    from glass.wbpp_independent import _input_signature

    if source.suffix.lower() in {".fit", ".fits", ".fts"}:
        return source
    if source.suffix.lower() != ".npy":
        raise GlassAPIError("unsupported_product", "FITS export requires an NPY image or a FITS product")
    digest = sha256(key.encode("utf-8")).hexdigest()[:12]
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", key)[:80]
    directory = root / "fits_products"
    directory.mkdir(exist_ok=True)
    if directory.resolve() != directory:
        raise GlassAPIError("unsafe_product_path", "The FITS product directory must belong to this job")
    signature = _input_signature(source)
    with source.open("rb") as stream:
        source_sha = file_digest(stream, "sha256").hexdigest()
    if _input_signature(source) != signature:
        raise GlassAPIError("input_changed", "The NPY product changed while hashing")
    target = directory / f"p_{name}_{digest}_{source_sha[:16]}.fits"

    def existing_export():
        if target.resolve() == target:
            try:
                with fits.open(target, memmap=True) as hdus:
                    if hdus[0].header.get("GLSHASH") == source_sha and hdus[0].verify_checksum() == 1:
                        return target
            except (OSError, ValueError):
                pass
        raise GlassAPIError("product_exists", "The FITS destination is occupied or its checksum changed")

    if target.exists():
        return existing_export()
    image = np.load(source, mmap_mode="r", allow_pickle=False)
    temporary = None
    try:
        rgb = image.ndim == 3 and image.shape[0] == 3
        if image.dtype.kind != "f" or image.dtype.itemsize not in (4, 8) or not (image.ndim == 2 or rgb):
            raise GlassAPIError("unsupported_product", "FITS export requires a Float32 or Float64 image plane or RGB cube")
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".fits", delete=False) as stream:
            temporary = Path(stream.name)
        header = {**(metadata or {}), "GLSHASH": source_sha, **({"CTYPE3": "RGB", "COLORSPC": "RGB"} if rgb else {})}
        write_fits_data(temporary, image, header, dtype=image.dtype)
        with fits.open(temporary, mode="update", memmap=True) as hdus:
            hdus[0].add_checksum()
        if _input_signature(source) != signature:
            raise GlassAPIError("input_changed", "The NPY product changed during FITS export")
        try:
            if os.name == "nt":
                os.rename(temporary, target)  # Windows rename rejects an existing destination.
            else:
                os.link(temporary, target)
        except FileExistsError:
            return existing_export()
        return target
    finally:
        image._mmap.close()
        if temporary is not None:
            temporary.unlink(missing_ok=True)
            temporary.with_name(temporary.name + ".tmp").unlink(missing_ok=True)


def _output_entries(result):
    yield from result.get("outputs", {}).items()
    for name, kind in (("frames", "frame"), ("normalized_images", "normalized"), ("registered_images", "registered")):
        for source_id, path in result.get(name, {}).items():
            yield f"{kind}:{source_id}", path
    for group_id, artifacts in result.get("masters", {}).items():
        if isinstance(artifacts, dict) and "pixels" in artifacts:
            yield f"master:{group_id}", artifacts["pixels"]
    for channel, track in result.get("color_channels", {}).items():
        for key, value in _output_entries(track):
            yield f"{channel}:{key}", value


def job_products(output_dir, *, export_fits=None, export_final_fits=False, group=None):
    from glass.wbpp_batch import PROFILE as batch_profile
    from glass.wbpp_independent import PROFILE

    root = Path(output_dir).resolve()
    if export_fits is not None and export_final_fits:
        raise GlassAPIError("invalid_arguments", "Select either one FITS product or all final FITS products")
    job = inspect_job(root)
    if job.get("profile") == batch_profile:
        groups = job["groups"]
        if group is None:
            if export_fits is not None or export_final_fits:
                raise GlassAPIError("group_required", "Select a batch group for FITS export")
            return {"api_version": API_VERSION, "job_id": job["job_id"], "status": job["status"], "groups": groups}
        row = next((row for row in groups if row["id"] == group), None)
        if row is None:
            raise GlassAPIError("group_not_found", "The batch has no group with the specified ID")
        child = (root / "groups" / row["id"]).resolve()
        if not child.is_relative_to(root) or child != Path(row["output_dir"]):
            raise GlassAPIError("unsafe_product_path", "Group output does not belong to this batch")
        return {**job_products(child, export_fits=export_fits, export_final_fits=export_final_fits),
                "batch_job_id": job["job_id"], "group": group}
    if job.get("profile") != PROFILE:
        raise GlassAPIError("wrong_job_profile", "Expected an independent R21 job")
    result = (job.get("result") or {}) if job["status"] in ("succeeded", "partial") else {}
    groups = result.get("groups")
    if group is not None:
        if groups is None:
            raise GlassAPIError("wrong_job_profile", "Group selection requires an independent multi-group job")
        if group not in groups:
            raise GlassAPIError("group_not_found", "The job has no group with the specified ID")
        result = groups[group]
    primary = result.get("primary_output")
    reference = None
    reference_stage = (f"{group}/registration_reference" if group else
                       "cross_group_reference_selection" if groups is not None else "registration_reference")
    for index, event in reversed(list(enumerate(job.get("stages", []), 1))):
        if event.get("stage") == reference_stage and event.get("status") == "succeeded":
            detail = read_job_event_detail(root, index)
            if isinstance(detail, dict):
                reference = {k: detail[k] for k in ("source_id", "by_group") if k in detail}
            break
    products = {}
    for key, value in _output_entries(result):
        path = _image_path(root, value)
        if path is not None:
            products[key] = {"path": str(path), **_describe(path)}
    for group_id, choice in (reference or {}).get("by_group", {}).items():
        if choice and (path := _image_path(root, choice.get("retained_path"))):
            products["reference" if group else f"reference:{group_id}"] = {"path": str(path), **_describe(path)}
    for key, entry in products.items():
        prefix, separator, name = key.rpartition(":")
        alias = {"pixels": "rgb_fits", "drizzle_pixels": "drizzle_rgb_fits"}.get(name)
        companion = products.get(prefix + separator + alias) if alias else None
        if companion and companion["format"] == "fits" and companion.get("shape") == entry.get("shape"):
            entry["fits_path"] = companion["path"]

    final = [key for key in result.get("outputs", {})
             if key in products and key.rsplit(":", 1)[-1] in FINAL_LIGHT_PRODUCTS]
    final.extend(key for group_id in result.get("masters", {})
                 if (key := f"master:{group_id}") in products)

    def export(key):
        if key not in products:
            raise GlassAPIError("product_not_found", "The requested product is not available in this job")
        entry = products[key]
        if "fits_path" not in entry:
            metadata = result.get("masters", {}).get(key.removeprefix("master:"), {}).get("fits_metadata") if key.startswith("master:") else None
            entry["fits_path"] = str(_export_fits(root, key, Path(entry["path"]), metadata))

    export_errors = {}
    if export_fits is not None:
        export(primary if export_fits == "primary" else export_fits)
    elif export_final_fits:
        for key in final:
            try:
                export(key)
            except (GlassAPIError, OSError, ValueError) as error:
                export_errors[key] = {"code": getattr(error, "code", "fits_export_failed"), "message": str(error)}
    receipts = {}
    for key in ("stage_manifest", "measurement_receipt", "checkpoint_manifest"):
        value = result.get(key)
        if path := _image_path(root, value):
            receipts[key] = {**(value if isinstance(value, dict) else {}), "path": str(path)}
    return {"api_version": API_VERSION, "job_id": job.get("job_id"), "status": job["status"],
            "primary_output": primary, "reference": reference, "products": products, "receipts": receipts,
            "final_products": final, **({"export_errors": export_errors} if export_final_fits else {}),
            **({"group": group, "group_status": result["status"]} if group is not None else {}),
            **({"groups": {key: value["status"] for key, value in groups.items()}}
               if group is None and groups is not None else {})}
