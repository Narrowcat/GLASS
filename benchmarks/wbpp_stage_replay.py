"""Replay native registered inputs through GLASS CUDA LN/GESD/weighted mean.

This isolates application/integration from native model estimation and native
registration. Results report literal pixel differences, without fitting a new
geometric or intensity transform to the reference output.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np

from glass.engine.wbpp_gpu import apply_ln, backend_status, generalized_esd_mask, weighted_average
from glass.engine.wbpp_local_normalization import read_xnml
from glass.io.xisf_io import XisfImageReader
from glass.wbpp_stages import _hash_file


def replay(weights_manifest: str | Path, reference_master: str | Path,
           output_dir: str | Path, regions: list[list[int]]) -> dict:
    started = time.perf_counter()
    if not regions or any(len(region) != 4 or any(type(v) is not int for v in region)
                          or min(region[:2]) < 0 or min(region[2:]) < 1 for region in regions):
        raise ValueError("Require at least one [x,y,width,height] integer region with positive size.")
    source = Path(weights_manifest)
    data = json.loads(source.read_text(encoding="utf-8"))
    rows, images = data["rows"], data["input_images"]
    identities = [row["source_id"] for row in rows]
    if len(set(identities)) != len(rows) or identities != [row["source_id"] for row in images]:
        raise ValueError("Weight rows and native integration inputs must match in identity/order.")
    if any(Path(row["image_path"]).resolve() != Path(image["image_path"]).resolve()
           for row, image in zip(rows, images, strict=True)):
        raise ValueError("Image paths differ between weights and native input table.")
    weights = np.array([row["normalized_weight"][0] for row in rows], dtype=np.float64)
    models = [read_xnml(image["local_normalization_path"]) for image in images]
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {"scope": "registered_native_input_replay", "estimation_source": "native_WBPP",
              "native_registration_reused": True, "native_xnml_reused": True,
              "weights_manifest": str(source.resolve()), "manifest_sha256": _hash_file(source),
              "frame_count": len(rows), "backend": backend_status(), "regions": [],
              "rejection_context": "complete_full_width_rows",
              "global_rescale_applied": False, "wbpp_equivalence": "not_certified"}
    with ExitStack() as resources:
        readers = [resources.enter_context(XisfImageReader(image["image_path"])) for image in images]
        reference = resources.enter_context(XisfImageReader(reference_master))
        if any(reader.shape != reference.shape for reader in readers):
            raise ValueError("Native registered and master geometry differs.")
        for index, (x0, y0, width, height) in enumerate(regions):
            if y0 + height > reference.shape[0] or x0 + width > reference.shape[1]:
                raise ValueError("Region exceeds image geometry.")
            # Rejection LN shifts by a minimum over each complete image row.
            # Computing only the requested patch changes its rejection context.
            raw = np.clip(np.stack([reader.read_tile(y0, y0 + height, 0, reference.shape[1])
                                    for reader in readers]), 0, 1)
            normalized = np.stack([apply_ln(raw[i], model, origin=(0, y0), dtype=np.float32,
                                            arithmetic="imageintegration")
                                   for i, model in enumerate(models)])
            normalized[raw == 0] = 0
            eligible = np.isfinite(raw) & (raw > 0) & np.isfinite(normalized)
            eligible &= (weights > 0)[:, None, None]
            rejected = generalized_esd_mask(normalized, valid=eligible, rule="imageintegration",
                                            local_normalization_rows=True)
            accepted = eligible & ~rejected & (normalized != 0)
            product = weighted_average(normalized, weights, accepted)
            product["image"][product["coverage"] == 0] = 0
            computed = np.ascontiguousarray(product["image"][:, x0:x0 + width], dtype=np.float32)
            raw = raw[:, :, x0:x0 + width]
            accepted = accepted[:, :, x0:x0 + width]
            rejected = rejected[:, :, x0:x0 + width]
            coverage = product["coverage"][:, x0:x0 + width]
            truth = reference.read_tile(y0, y0 + height, x0, x0 + width)
            valid = np.isfinite(computed) & np.isfinite(truth)
            residual = computed.astype(np.float64) - truth
            stats = {
                "region": [x0, y0, width, height], "pixels": int(computed.size),
                "compared_pixels": int(valid.sum()), "nonfinite": int((~valid).sum()),
                "bitwise_equal_pixels": int(np.count_nonzero(
                    computed.view(np.uint32) == truth.view(np.uint32))),
                "max_abs_error": float(np.max(np.abs(residual[valid]))) if valid.any() else None,
                "rms_error": float(np.sqrt(np.mean(residual[valid] ** 2))) if valid.any() else None,
                "rejected_samples": int(rejected.sum()), "range_invalid_samples": int((raw <= 0).sum()),
                "minimum_coverage": int(coverage.min()),
            }
            artifact = out / f"region_{index:03d}.npz"
            np.savez(artifact, computed=computed, reference=truth, residual=residual,
                     accepted=accepted, rejected=rejected, coverage=coverage,
                     weights=weights)
            stats["artifact"] = str(artifact)
            report["regions"].append(stats)
            print(json.dumps(stats), flush=True)
    report["elapsed_seconds"] = time.perf_counter() - started
    report["literal_match"] = all(row["nonfinite"] == 0 and row["bitwise_equal_pixels"] == row["pixels"]
                                  for row in report["regions"])
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-manifest", required=True)
    parser.add_argument("--reference-master", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--regions", required=True, help="JSON list of [x,y,width,height]")
    options = parser.parse_args()
    replay(options.weights_manifest, options.reference_master, options.output_dir,
           json.loads(options.regions))
