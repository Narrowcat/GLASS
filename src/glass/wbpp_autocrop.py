"""Publish cropped copies of finalized integrations in a multi-group job."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from glass.api import GlassAPIError
from glass.engine.wbpp_autocrop import crop_rectangle, intersection


def _cropped_copy(path, rect, base_shape):
    source = Path(path)
    target = source.with_name(source.stem + "_autocrop.npy")
    image = np.load(source, mmap_mode="r", allow_pickle=False)
    try:
        height, width = image.shape[-2:]
        scale_y, rem_y = divmod(height, base_shape[0])
        scale_x, rem_x = divmod(width, base_shape[1])
        if rem_y or rem_x or scale_x != scale_y or scale_x < 1:
            raise GlassAPIError("invalid_crop_geometry", "Master and crop reference have incompatible geometry")
        x0, y0, x1, y1 = [value * scale_x for value in rect]
        if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
            raise GlassAPIError("invalid_crop_geometry", "Crop rectangle is outside the master")
        if target.exists():
            raise GlassAPIError("output_exists", f"Crop output already exists: {target}")
        cropped = np.lib.format.open_memmap(target, mode="w+", dtype=image.dtype,
                                           shape=(*image.shape[:-2], y1 - y0, x1 - x0))
        try:
            for first in range(y0, y1, 128):
                end = min(first + 128, y1)
                cropped[..., first - y0:end - y0, :] = image[..., first:end, x0:x1]
            cropped.flush()
        finally:
            cropped._mmap.close()
    finally:
        image._mmap.close()
    return str(target)


def _crop_master(outputs, rect, shape, names):
    return {name: _cropped_copy(outputs[name], rect, shape) for name in names if name in outputs}


def crop_groups(results, progress):
    groups = defaultdict(list)
    for group_id, (_, result) in results.items():
        if "pixels" not in result.get("outputs", {}):
            continue
        scope = result.get("registration_reference", {}).get("retained_path") or group_id
        maps = result.get("color_channels", {}).get("G", result)["outputs"]
        rectangle, shape = None, None
        if low := maps.get("rejection_low"):
            rejection = np.load(low, mmap_mode="r", allow_pickle=False)
            try:
                rectangle, shape = crop_rectangle(rejection), rejection.shape
            finally:
                rejection._mmap.close()
        if shape is None:
            image = np.load(result["outputs"]["pixels"], mmap_mode="r", allow_pickle=False)
            try:
                shape = image.shape[-2:]
            finally:
                image._mmap.close()
        groups[scope].append((group_id, result, rectangle, shape))

    for scope, entries in groups.items():
        positive = intersection([rect for _, _, rect, _ in entries if rect is not None])
        drizzle = intersection([rect for _, result, rect, _ in entries
                                if rect is not None and "drizzle_pixels" in result["outputs"]])
        if positive is None:
            progress("autocrop", "skipped", {"reference": scope, "reason": "no_common_rectangle"})
            continue
        for group_id, result, rect, shape in entries:
            progress(f"{group_id}/autocrop", "running")
            pixels = result["outputs"]
            result["uncropped_outputs"] = dict(pixels)
            pixels.update(_crop_master(pixels, positive, shape, ("pixels",)))
            if drizzle is not None:
                pixels.update(_crop_master(pixels, drizzle, shape, ("drizzle_pixels",)))
            for plane, track in result.get("color_channels", {}).items():
                if plane == "G":
                    track["outputs"]["pixels"] = pixels["pixels"]
                    if "drizzle_pixels" in pixels:
                        track["outputs"]["drizzle_pixels"] = pixels["drizzle_pixels"]
                else:
                    track["outputs"].update(_crop_master(track["outputs"], positive, shape, ("pixels",)))
                    if drizzle is not None:
                        track["outputs"].update(_crop_master(track["outputs"], drizzle, shape, ("drizzle_pixels",)))
            result["autocrop"] = {"candidate_rectangle": rect, "rectangle": positive,
                                  "drizzle_rectangle": drizzle if "drizzle_pixels" in pixels else None}
            progress(f"{group_id}/autocrop", "succeeded", result["autocrop"])
