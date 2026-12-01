"""Compute an integration crop from the low-rejection map."""
from __future__ import annotations

import numpy as np


def crop_rectangle(rejection_low):
    """Return the first maximum border-derived rectangle in pixel coordinates.

    Coordinates follow the WBPP crop rectangle's exclusive right and lower
    endpoints. Row candidates precede column candidates when areas are equal.
    """
    valid = np.logical_not(np.asarray(rejection_low) > np.float32(0.25))
    if valid.ndim != 2 or min(valid.shape) < 2:
        return None
    height, width = valid.shape
    has_rows = valid.any(axis=1)
    has_columns = valid.any(axis=0)
    left = valid.argmax(axis=1)
    right = width - 1 - valid[:, ::-1].argmax(axis=1)
    top = valid.argmax(axis=0)
    bottom = height - 1 - valid[::-1, :].argmax(axis=0)

    ys = np.arange(height)
    bottom_edge = np.minimum(bottom[left], bottom[right])
    top_edge = np.maximum(top[left], top[right])
    row_scores = (right - left)[:, None] * np.stack((bottom_edge - ys, ys - top_edge), axis=1)
    row_scores[~has_rows] = 0
    xs = np.arange(width)
    right_edge = np.minimum(right[top], right[bottom])
    left_edge = np.maximum(left[top], left[bottom])
    column_scores = (bottom - top)[:, None] * np.stack((right_edge - xs, xs - left_edge), axis=1)
    column_scores[~has_columns] = 0
    row, row_side = np.unravel_index(row_scores.argmax(), row_scores.shape)
    col, col_side = np.unravel_index(column_scores.argmax(), column_scores.shape)
    row_area = row_scores[row, row_side]
    column_area = column_scores[col, col_side]
    if max(row_area, column_area) <= 0:
        return None
    if row_area >= column_area:
        return [int(left[row]), int(top_edge[row] if row_side else row),
                int(right[row]), int(row if row_side else bottom_edge[row])]
    return [int(left_edge[col] if col_side else col), int(top[col]),
            int(col if col_side else right_edge[col]), int(bottom[col])]


def intersection(rectangles):
    if not rectangles:
        return None
    x0 = max(rect[0] for rect in rectangles)
    y0 = max(rect[1] for rect in rectangles)
    x1 = min(rect[2] for rect in rectangles)
    y1 = min(rect[3] for rect in rectangles)
    return [x0, y0, x1, y1] if x0 < x1 and y0 < y1 else None
