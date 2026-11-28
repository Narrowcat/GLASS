"""Literal full-image comparison of an independent CUDA calibration stage."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from glass.io.xisf_io import XisfImageReader, read_xisf_image_spec


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(stage_result: Path, native_image: Path, report: Path) -> dict:
    if report.exists():
        raise FileExistsError(report)
    result = json.loads(stage_result.read_text(encoding="utf-8"))
    if result.get("status") != "succeeded" or result.get("actual_backend") != "cuda":
        raise ValueError("A successful CUDA stage result is required")
    metadata = result["metadata"]
    if metadata.get("native_process_executed") is not False:
        raise ValueError("Independent calibration must explicitly exclude native execution")
    if metadata.get("pixel_statistics_backend") != "cuda_thrust_sort_reduce":
        raise ValueError("The independent CUDA pixel statistics implementation is required")
    product = result["outputs"]["calibrated"]
    path = Path(product["path"])
    actual = np.load(path, mmap_mode="r", allow_pickle=False)
    spec = read_xisf_image_spec(native_image)
    if actual.dtype != np.dtype("float32") or spec.sample_format != "Float32":
        raise ValueError("Both outputs must already be Float32; no comparison-time conversion")
    if actual.ndim != 2 or spec.channels != 1 or spec.shape != actual.shape:
        raise ValueError("Both outputs must have identical monochrome geometry")
    output_hash = file_hash(path)
    if output_hash != product["sha256"]:
        raise ValueError("Calibrated output no longer matches the stage-recorded hash")
    different = nonfinite = 0
    maximum = squared_error = 0.0
    maximum_ulp = 0
    first = []

    def ordered_bits(array):
        bits = array.view(np.uint32)
        return np.where(bits & np.uint32(0x80000000), ~bits,
                        bits | np.uint32(0x80000000)).astype(np.int64)

    with XisfImageReader(native_image) as native:
        for y in range(0, actual.shape[0], 64):
            y1 = min(y + 64, actual.shape[0])
            got = np.asarray(actual[y:y1])
            expected = native.read_tile(y, y1, 0, actual.shape[1])
            mismatch = got.view(np.uint32) != expected.view(np.uint32)
            finite = np.isfinite(got) & np.isfinite(expected)
            different += int(np.count_nonzero(mismatch))
            nonfinite += int(np.count_nonzero(~finite))
            error = (got.astype(np.float64) - expected.astype(np.float64))[finite]
            if error.size:
                maximum = max(maximum, float(np.max(np.abs(error))))
                squared_error += float(np.dot(error, error))
                ulp = np.abs(ordered_bits(got) - ordered_bits(expected))[finite]
                maximum_ulp = max(maximum_ulp, int(ulp.max()))
            if len(first) < 12:
                for row, col in np.argwhere(mismatch)[:12 - len(first)]:
                    first.append({"y": y + int(row), "x": int(col),
                                  "cuda": float(got[row, col]), "native": float(expected[row, col])})
    data = {
        "scope": "independent_cuda_calibration_with_supplied_masters",
        "shape": list(actual.shape), "pixels": actual.size,
        "different_pixels": different, "nonfinite_pixels": nonfinite,
        "bitwise_equal_pixels": actual.size - different,
        "literal_match": different == 0 and nonfinite == 0,
        "max_abs_error": maximum, "max_ulp_difference": maximum_ulp,
        "rms_error": float(np.sqrt(squared_error / actual.size)),
        "first_differences": first, "alignment_or_intensity_fitting": False,
        "border_pixels_excluded": False, "calibration_audit": metadata,
        "stage_result": {"path": str(stage_result.resolve()), "sha256": file_hash(stage_result)},
        "native_image": {"path": str(native_image.resolve()), "sha256": file_hash(native_image)},
        "calibrated_image": {"path": str(path.resolve()), "sha256": output_hash},
        "standalone_pipeline_equivalence": "not_certified_individual_stage_only",
    }
    with report.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-result", type=Path, required=True)
    parser.add_argument("--native-image", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.stage_result, args.native_image, args.report)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["literal_match"] else 3)
