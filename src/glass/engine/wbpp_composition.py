"""Composition groups of registered frames, from their registration matrices.

A frame's footprint is the set of reference-canvas pixels whose source
coordinates (reference_to_source homography) fall inside the source frame,
sampled on a fixed grid. Frames whose footprints overlap with intersection over
union >= ``min_iou`` share a composition group (greedy, in the given frame
order). LocalNormalization breaks near large no-data regions, so a channel that
mixes compositions is integrated without it (``ln_composition_guard``).
"""
from __future__ import annotations

import numpy as np

GRID = (120, 80)


def footprint(matrix, reference_shape, source_shape, grid=GRID) -> np.ndarray:
    h, w = (int(v) for v in reference_shape)
    sh, sw = (int(v) for v in source_shape)
    gx, gy = grid
    xs, ys = np.meshgrid((np.arange(gx) + 0.5) * w / gx, (np.arange(gy) + 0.5) * h / gy)
    points = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    q = np.asarray(matrix, dtype=np.float64) @ points
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = q[0] / q[2], q[1] / q[2]
    return (q[2] > 0) & (u >= 0) & (u < sw) & (v >= 0) & (v < sh)


def composition_groups(order, matrices, source_shapes, reference_shape, *, min_iou=0.95) -> dict:
    groups = []
    for source_id in order:
        fp = footprint(matrices[source_id], reference_shape, source_shapes[source_id])
        for group in groups:
            union = int((group["footprint"] | fp).sum())
            if union and int((group["footprint"] & fp).sum()) / union >= min_iou:
                group["source_ids"].append(source_id)
                break
        else:
            groups.append({"footprint": fp, "source_ids": [source_id]})
    main = max(groups, key=lambda g: len(g["source_ids"])) if groups else None
    rows = []
    for group in groups:
        union = int((group["footprint"] | main["footprint"]).sum())
        rows.append({"source_ids": list(group["source_ids"]), "frames": len(group["source_ids"]),
                     "canvas_coverage": round(float(group["footprint"].mean()), 4),
                     "iou_vs_largest": round(int((group["footprint"] & main["footprint"]).sum()) / union, 4) if union else 0.0})
    return {"min_iou": min_iou, "grid": list(GRID), "reference_shape": [int(v) for v in reference_shape], "groups": rows}
