"""Full-resolution black-box comparison after measured geometric registration.

Fits a similarity transform from star correspondences and reports photometric
residuals only over sufficient-coverage pixels. Does not modify either input.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import astroalign
import numpy as np
from scipy.ndimage import affine_transform

from glass.cpu.registration import _fit_similarity_matrix
from glass.report.compare_report import _read_image_data
from inspect_reference_geometry import downsample


def centroid(image: np.ndarray, point: np.ndarray, radius: int = 12) -> np.ndarray:
    x, y = np.rint(point).astype(int)
    y0, y1 = max(0, y-radius), min(image.shape[0], y+radius+1)
    x0, x1 = max(0, x-radius), min(image.shape[1], x+radius+1)
    patch = image[y0:y1, x0:x1].astype(np.float64)
    weights = np.maximum(patch - np.percentile(patch, 30), 0)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return np.array([(weights*xx).sum(), (weights*yy).sum()]) / weights.sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--coverage", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-coverage", type=int, required=True)
    parser.add_argument("--factor", type=int, default=8)
    parser.add_argument("--scope", choices=["retained-result", "fresh-installed-release"], default="retained-result")
    args = parser.parse_args()
    candidate, reference = [_read_image_data(p) for p in (args.candidate, args.reference)]
    samples = [downsample(image, args.factor) for image in (candidate, reference)]
    _transform, pairs = astroalign.find_transform(*samples, max_control_points=50)
    points = [p*args.factor+(args.factor-1)/2 for p in pairs]
    refined = [np.array([centroid(image, p) for p in ps])
               for image, ps in zip((candidate, reference), points)]
    matrix = _fit_similarity_matrix(*refined)
    errors = np.linalg.norm(refined[0]@matrix[:2, :2].T+matrix[:2, 2]-refined[1], axis=1)
    keep = errors < max(1.0, 3*np.median(errors))
    matrix = _fit_similarity_matrix(refined[0][keep], refined[1][keep])
    errors = np.linalg.norm(refined[0][keep]@matrix[:2, :2].T+matrix[:2, 2]-refined[1][keep], axis=1)
    inverse = np.linalg.inv(matrix)
    linear, offset = inverse[:2, :2][::-1, ::-1], inverse[:2, 2][::-1]
    aligned = affine_transform(candidate, linear, offset, output_shape=reference.shape,
                               order=3, mode="constant", cval=np.nan)
    coverage = affine_transform(_read_image_data(args.coverage), linear, offset,
                                output_shape=reference.shape, order=0, mode="constant", cval=0)
    valid = (coverage >= args.min_coverage) & np.isfinite(aligned) & np.isfinite(reference)
    # Fit intensity on a deterministic spatial sample; measure residuals on all valid pixels.
    sample_valid = valid[::8, ::8]
    x, y = aligned[::8, ::8][sample_valid].astype(float), reference[::8, ::8][sample_valid].astype(float)
    scale, zero = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)[0]
    x, y = aligned[valid].astype(float), reference[valid].astype(float)
    diff = scale*x+zero-y
    rms, p99 = float(np.sqrt(np.mean(diff**2))), float(np.percentile(np.abs(diff), 99))
    correlation = float(np.corrcoef(x, y)[0, 1])
    fraction = float(valid.mean())
    checks = {
        "positive_scale": bool(scale > 0), "star_fit_rms_at_most_1px": bool(np.sqrt(np.mean(errors**2)) <= 1),
        "coverage_at_least_95_percent": fraction >= 0.95,
        "rms_at_most_0_01": rms <= 0.01, "p99_at_most_0_01": p99 <= 0.01,
        "pearson_at_least_0_95": correlation >= 0.95,
    }
    report = {
        "candidate": args.candidate, "reference": args.reference, "coverage": args.coverage,
        "scope": args.scope,
        "transform_model": "similarity from matched stars; full-resolution centroid refinement",
        "matrix_candidate_to_reference": matrix.tolist(), "matched_stars": int(keep.sum()),
        "star_fit_rms_px": float(np.sqrt(np.mean(errors**2))), "photometric_scale": float(scale),
        "photometric_offset": float(zero), "resample": "scipy cubic order=3",
        "minimum_coverage": args.min_coverage, "valid_fraction": fraction,
        "pearson": correlation, "rms": rms, "p99_abs": p99,
        "checks": checks, "passed": all(checks.values()),
    }
    Path(args.out).write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
