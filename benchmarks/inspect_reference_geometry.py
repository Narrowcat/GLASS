"""Diagnose reference orientation/translation before interpreting photometric residuals.

This is a downsampled diagnostic, not a full-resolution quality acceptance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from glass.report.compare_report import _read_image_data


def downsample(image: np.ndarray, factor: int) -> np.ndarray:
    height, width = (size // factor * factor for size in image.shape)
    return image[:height, :width].reshape(
        height // factor, factor, width // factor, factor
    ).mean(axis=(1, 3), dtype=np.float64)


def compare(candidate: np.ndarray, reference: np.ndarray) -> list[dict]:
    records = []
    for name, image in [("identity", candidate), ("flip_y", candidate[::-1]),
                        ("flip_x", candidate[:, ::-1]), ("rotate_180", candidate[::-1, ::-1])]:
        a = image - gaussian_filter(image, 4)
        b = reference - gaussian_filter(reference, 4)
        spectrum = np.fft.fft2(b) * np.conj(np.fft.fft2(a))
        corr = np.fft.ifft2(spectrum / np.maximum(np.abs(spectrum), 1e-15)).real
        peak = np.unravel_index(corr.argmax(), corr.shape)
        dy, dx = (int(p if p < s // 2 else p - s) for p, s in zip(peak, corr.shape))
        shifted = np.roll(image, (dy, dx), axis=(0, 1))
        mask = np.isfinite(shifted) & np.isfinite(reference)
        if dy > 0:
            mask[:dy] = False
        elif dy < 0:
            mask[dy:] = False
        if dx > 0:
            mask[:, :dx] = False
        elif dx < 0:
            mask[:, dx:] = False
        x, y = shifted[mask], reference[mask]
        scale, offset = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)[0]
        diff = scale * x + offset - y
        records.append({
            "orientation": name, "dy_downsampled": dy, "dx_downsampled": dx,
            "pearson": float(np.corrcoef(x, y)[0, 1]), "fit_scale": float(scale),
            "fit_offset": float(offset), "fitted_rms": float(np.sqrt(np.mean(diff**2))),
            "fitted_p99": float(np.percentile(np.abs(diff), 99)),
        })
    return sorted(records, key=lambda row: row["pearson"], reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--factor", type=int, default=8)
    args = parser.parse_args()
    images = [downsample(_read_image_data(p), args.factor) for p in (args.candidate, args.reference)]
    records = compare(*images)
    output = {"diagnostic_only": True, "candidate": args.candidate,
              "reference": args.reference, "factor": args.factor, "orientations": records}
    try:
        import astroalign

        transform, pairs = astroalign.find_transform(images[0], images[1], max_control_points=50)
        aligned, footprint = astroalign.apply_transform(transform, images[0], images[1])
        valid = ~footprint & np.isfinite(aligned) & np.isfinite(images[1])
        x, y = aligned[valid], images[1][valid]
        scale, offset = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)[0]
        diff = scale * x + offset - y
        output["similarity"] = {
            "matrix": transform.params.tolist(), "matched_stars": len(pairs[0]),
            "pearson": float(np.corrcoef(x, y)[0, 1]), "fit_scale": float(scale),
            "fit_offset": float(offset), "fitted_rms": float(np.sqrt(np.mean(diff**2))),
            "fitted_p99": float(np.percentile(np.abs(diff), 99)),
        }
    except Exception as exc:
        output["similarity_error"] = str(exc)
    Path(args.out).write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
