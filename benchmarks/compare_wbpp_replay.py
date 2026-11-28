"""Compare a completed native-prepared replay to all native master XISF images.

This performs literal Float32 bit comparisons, including rejection maps, without
geometric fitting, intensity fitting, or excluding border pixels.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np

from glass.io.fits_io import FitsImageReader
from glass.io.xisf_io import read_xisf_header_prefix


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _attachments(path: Path, *, required: set[str] | None = None) -> dict:
    root = ET.fromstring(read_xisf_header_prefix(path))
    images = {}
    for element in root:
        if element.tag.rsplit("}", 1)[-1] != "Image":
            continue
        attributes = element.attrib
        identity = attributes.get("id")
        if identity not in {"integration", "rejection_low", "rejection_high"}:
            continue
        if identity in images:
            raise ValueError(f"duplicate native Image ID: {identity}")
        if attributes.get("sampleFormat") != "Float32" or attributes.get("compression"):
            raise ValueError("comparison requires uncompressed native Float32 attachments")
        if attributes.get("byteOrder", "little") != "little":
            raise ValueError("comparison requires little-endian native attachments")
        geometry = [int(value) for value in attributes.get("geometry", "").split(":")]
        if len(geometry) != 3 or geometry[2] != 1 or min(geometry[:2]) < 1:
            raise ValueError("comparison requires positive monochrome native geometry")
        location = re.fullmatch(r"attachment:(\d+):(\d+)", attributes.get("location", ""))
        if location is None:
            raise ValueError("native Image must be an attachment in the supplied XISF")
        offset, size = (int(value) for value in location.groups())
        if size != geometry[0] * geometry[1] * 4 or offset + size > path.stat().st_size:
            raise ValueError("native XISF attachment bounds do not match geometry")
        images[identity] = {"offset": offset, "shape": (geometry[1], geometry[0])}
    if not (required or {"integration", "rejection_low", "rejection_high"}).issubset(images):
        raise ValueError("native master must contain integration and both rejection maps")
    if len({image["shape"] for image in images.values()}) != 1:
        raise ValueError("native master and rejection-map geometries differ")
    return images


def _ordered_bits(values: np.ndarray) -> np.ndarray:
    bits = values.view(np.uint32)
    return np.where(bits & np.uint32(0x80000000), ~bits,
                    bits | np.uint32(0x80000000)).astype(np.uint64)


def compare(
    output_dir: str | Path, native_master: str | Path, *,
    report_path: str | Path | None = None, tile_rows: int = 64,
    native_low: str | Path | None = None, native_high: str | Path | None = None,
) -> dict:
    started = perf_counter()
    output = Path(output_dir).resolve()
    native = Path(native_master).resolve(strict=True)
    target = Path(report_path).resolve() if report_path else output / "native_comparison.json"
    if target.exists():
        raise FileExistsError(f"comparison report already exists: {target}")
    if isinstance(tile_rows, bool) or not isinstance(tile_rows, int) or not 1 <= tile_rows <= 4096:
        raise ValueError("tile_rows must be an integer in [1,4096]")
    execution_path = output / "replay_result.json"
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    if execution.get("status") != "succeeded":
        raise ValueError("only completed successful replay outputs can be compared")
    if (native_low is None) != (native_high is None):
        raise ValueError("Supply both separate native rejection maps or neither.")
    native_paths = {"integration": native,
                    "rejection_low": Path(native_low).resolve(strict=True) if native_low else native,
                    "rejection_high": Path(native_high).resolve(strict=True) if native_high else native}
    attachments = {identity: _attachments(path, required={identity})[identity]
                   for identity, path in native_paths.items()}
    if len({image["shape"] for image in attachments.values()}) != 1:
        raise ValueError("native master and rejection-map geometries differ")
    height, width = attachments["integration"]["shape"]
    pixels = height * width
    mapping = {"master": "integration", "rejection_low": "rejection_low",
               "rejection_high": "rejection_high"}
    stats = {
        name: {"pixels": pixels, "bitwise_equal_pixels": 0, "numerically_equal_pixels": 0,
               "nonfinite_pixels": 0, "different_pixels": 0, "max_abs_error": 0.0,
               "squared_error_sum": 0.0, "finite_pixels": 0, "max_ulp_difference": 0,
               "one_ulp_pixels": 0, "more_than_one_ulp_pixels": 0,
               "first_differences": [], "worst_difference": None}
        for name in mapping
    }
    maps = {}
    paths = {name: Path(execution["outputs"][name]["path"]).resolve(strict=True) for name in mapping}
    initial_stats = {path: (path.stat().st_size, path.stat().st_mtime_ns)
                     for path in [*native_paths.values(), *paths.values()]}
    joint = {"master_difference_with_rejection_map_difference": 0,
             "master_difference_without_rejection_map_difference": 0,
             "rejection_map_difference_without_master_difference": 0}
    try:
        for name, identity in mapping.items():
            descriptor = attachments[identity]
            maps[name] = np.memmap(native_paths[identity], dtype="<f4", mode="r", offset=descriptor["offset"],
                                  shape=descriptor["shape"])
        with ExitStack() as resources:
            readers = {name: resources.enter_context(FitsImageReader(path)) for name, path in paths.items()}
            if any(reader.shape != (height, width) for reader in readers.values()):
                raise ValueError("replay and native output dimensions differ")
            for y0 in range(0, height, tile_rows):
                y1 = min(height, y0 + tile_rows)
                differences = {}
                for name, reader in readers.items():
                    actual = np.ascontiguousarray(reader.read_tile(y0, y1, 0, width), dtype=np.float32)
                    expected = np.array(maps[name][y0:y1], dtype=np.float32, copy=True)
                    equal_bits = actual.view(np.uint32) == expected.view(np.uint32)
                    different = ~equal_bits
                    finite = np.isfinite(actual) & np.isfinite(expected)
                    values = stats[name]
                    values["bitwise_equal_pixels"] += int(equal_bits.sum())
                    values["numerically_equal_pixels"] += int(np.count_nonzero(actual == expected))
                    values["different_pixels"] += int(different.sum())
                    values["nonfinite_pixels"] += int((~finite).sum())
                    values["finite_pixels"] += int(finite.sum())
                    if np.any(finite):
                        error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
                        maximum = float(error[finite].max())
                        values["squared_error_sum"] += float(np.sum(error[finite] ** 2, dtype=np.float64))
                        if maximum > values["max_abs_error"]:
                            location = np.unravel_index(np.argmax(np.where(finite, error, -1)), error.shape)
                            y, x = (int(value) for value in location)
                            values["max_abs_error"] = maximum
                            values["worst_difference"] = {"x": x, "y": y0 + y,
                                                          "actual": float(actual[y, x]),
                                                          "native": float(expected[y, x])}
                        actual_order, expected_order = _ordered_bits(actual), _ordered_bits(expected)
                        ulps = np.maximum(actual_order, expected_order) - np.minimum(actual_order, expected_order)
                        values["max_ulp_difference"] = max(values["max_ulp_difference"], int(ulps[finite].max()))
                        values["one_ulp_pixels"] += int(np.count_nonzero((ulps == 1) & finite))
                        values["more_than_one_ulp_pixels"] += int(np.count_nonzero((ulps > 1) & finite))
                    remaining = 32 - len(values["first_differences"])
                    if remaining > 0:
                        for y, x in np.argwhere(different & finite)[:remaining]:
                            values["first_differences"].append(
                                {"x": int(x), "y": y0 + int(y), "actual": float(actual[y, x]),
                                 "native": float(expected[y, x])}
                            )
                    differences[name] = different
                rejection_difference = differences["rejection_low"] | differences["rejection_high"]
                joint["master_difference_with_rejection_map_difference"] += int(
                    np.count_nonzero(differences["master"] & rejection_difference)
                )
                joint["master_difference_without_rejection_map_difference"] += int(
                    np.count_nonzero(differences["master"] & ~rejection_difference)
                )
                joint["rejection_map_difference_without_master_difference"] += int(
                    np.count_nonzero(~differences["master"] & rejection_difference)
                )
                print(json.dumps({"completed_rows": y1, "total_rows": height}), flush=True)
    finally:
        for array in maps.values():
            array._mmap.close()
    for name, values in stats.items():
        count = values.pop("finite_pixels")
        squared = values.pop("squared_error_sum")
        values["rms_error"] = float(np.sqrt(squared / count)) if count else None
        values["literal_match"] = values["different_pixels"] == 0 and values["nonfinite_pixels"] == 0
    for path, expected_stat in initial_stats.items():
        if (path.stat().st_size, path.stat().st_mtime_ns) != expected_stat:
            raise ValueError(f"comparison input changed during execution: {path}")
    output_hashes = {name: _hash(path) for name, path in paths.items()}
    for name, digest in output_hashes.items():
        if digest != execution["outputs"][name]["sha256"]:
            raise ValueError(f"replay output hash differs from execution evidence: {name}")
    report = {"scope": "full_native_prepared_master_and_rejection_maps",
              "native_master": {"path": str(native), "sha256": _hash(native)},
              "native_images": {identity: {"path": str(path), "sha256": _hash(path)}
                                for identity, path in native_paths.items()},
              "replay_result": {"path": str(execution_path), "sha256": _hash(execution_path)},
              "output_hashes": output_hashes, "shape": [height, width], "images": stats,
              "difference_overlap": joint, "literal_match": all(row["literal_match"] for row in stats.values()),
              "alignment_or_intensity_fitting": False, "border_pixels_excluded": False,
              "elapsed_seconds": perf_counter() - started,
              "wbpp_full_pipeline_equivalence": "not_certified_native_preparation_reused"}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--native-master", required=True)
    parser.add_argument("--report")
    parser.add_argument("--native-low")
    parser.add_argument("--native-high")
    parser.add_argument("--tile-rows", type=int, default=64)
    arguments = parser.parse_args()
    result = compare(arguments.output_dir, arguments.native_master,
                     report_path=arguments.report, tile_rows=arguments.tile_rows,
                     native_low=arguments.native_low, native_high=arguments.native_high)
    print(json.dumps(result, indent=2, allow_nan=False))
