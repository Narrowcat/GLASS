"""Development-only, literal comparison of raw independent and native WBPP jobs.

No alignment, intensity fitting, border exclusion, or tolerance-based equality.
Native files are reference evidence only; this module is not imported by the
production pipeline.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np
from astropy.io import fits

from glass.engine.wbpp_local_normalization import _decompress, read_xnml
from glass.engine.wbpp_resampling import read_xdrz_alignment
from glass.io.xisf_io import read_xisf_header_prefix


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare_arrays(actual, expected) -> dict:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return {"literal_match": False, "reason": "shape_or_dtype_mismatch",
                "actual": [list(actual.shape), str(actual.dtype)],
                "native": [list(expected.shape), str(expected.dtype)]}
    if actual.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("comparison requires explicit matching Float32/Float64 representations")
    bits = np.uint32 if actual.dtype.itemsize == 4 else np.uint64
    unequal = np.asarray(actual).view(bits) != np.asarray(expected).view(bits)
    finite = np.isfinite(actual) & np.isfinite(expected)
    error = np.asarray(actual, dtype=np.float64) - np.asarray(expected, dtype=np.float64)
    finite_error = error[finite]
    return {"samples": int(actual.size), "different": int(np.count_nonzero(unequal)),
            "nonfinite": int(np.count_nonzero(~finite)),
            "max_abs_error": float(np.max(np.abs(finite_error), initial=0)),
            "literal_match": bool(not np.any(unequal) and np.all(finite))}


def _image_path(reference) -> Path:
    return Path(reference["path"] if isinstance(reference, dict) else reference)


@contextmanager
def _image_rows(reference, *, raw_fits=False):
    """Open one plane without copying it or materializing another NPY file."""
    path = _image_path(reference)
    record = reference if isinstance(reference, dict) else {}
    if raw_fits:
        with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdus:
            image, header = hdus[0].data, hdus[0].header
            if (image is None or image.ndim != 2 or header.get("BITPIX") != 16
                    or header.get("BZERO", 0) != 32768 or header.get("BSCALE", 1) != 1):
                raise ValueError("raw pass-through comparison requires monochrome uint16 FITS")
            # PI coordinate convention 1 preserves row order. This is the exact
            # unsigned FITS sample conversion, not intensity fitting.
            yield image.shape, np.dtype("float32"), lambda start, stop: (
                (image[start:stop].astype(np.float64) + 32768.) / 65535.).astype(np.float32)
        return
    if path.suffix.casefold() == ".xisf":
        root = ET.fromstring(read_xisf_header_prefix(path))
        images = [element for element in root.iter() if element.tag.rsplit("}", 1)[-1] == "Image"]
        index = record.get("image_index", record.get("index", 0))
        if type(index) is not int or not 0 <= index < len(images):
            raise ValueError("native XISF image index is invalid")
        element = images[index]
        image_id = record.get("image_id", record.get("id"))
        if image_id is not None and element.get("id") != image_id:
            raise ValueError("native XISF image ID does not match its indexed plane")
        width, height, channels = map(int, element.attrib["geometry"].split(":"))
        if channels != 1 or element.get("compression"):
            raise ValueError("streaming comparison requires uncompressed monochrome XISF attachments")
        dtypes = {"Float32": np.dtype("<f4"), "Float64": np.dtype("<f8")}
        dtype = dtypes[element.attrib["sampleFormat"]]
        location, offset, size = element.attrib["location"].split(":")
        if (location != "attachment" or int(size) != width * height * dtype.itemsize
                or int(offset) + int(size) > path.stat().st_size):
            raise ValueError("native XISF attachment geometry is invalid")
        image = np.memmap(path, mode="r", dtype=dtype, offset=int(offset), shape=(height, width))
    else:
        image = np.load(path, mmap_mode="r", allow_pickle=False)
    try:
        if image.ndim != 2:
            raise ValueError("image comparison requires one complete monochrome plane")
        yield image.shape, image.dtype, lambda start, stop: image[start:stop]
    finally:
        if isinstance(image, np.memmap):
            image._mmap.close()


def _pixel_bytes(pixels) -> bytes:
    dtype = pixels.dtype
    if dtype.kind != "f" or dtype.itemsize not in (4, 8):
        raise ValueError("pixel digest requires an explicit Float32/Float64 representation")
    return np.asarray(pixels, dtype=dtype.newbyteorder("<"), order="C").tobytes(order="C")


def pixel_digest(reference, *, raw_fits=False, rows_per_chunk=64) -> dict:
    """Canonical complete-plane digest usable by the read-only job observer."""
    if type(rows_per_chunk) is not int or rows_per_chunk < 1:
        raise ValueError("rows_per_chunk must be a positive integer")
    digest, nonfinite = hashlib.sha256(), 0
    with _image_rows(reference, raw_fits=raw_fits) as (shape, dtype, rows):
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(header, {
            "descr": np.lib.format.dtype_to_descr(dtype.newbyteorder("<")),
            "fortran_order": False, "shape": shape})
        npy_digest = hashlib.sha256(header.getvalue())
        for start in range(0, shape[0], rows_per_chunk):
            pixels = rows(start, min(shape[0], start + rows_per_chunk))
            payload = _pixel_bytes(pixels)
            digest.update(payload)
            npy_digest.update(payload)
            nonfinite += int(np.count_nonzero(~np.isfinite(pixels)))
    return {"shape": list(shape), "dtype": dtype.name, "pixel_sha256": digest.hexdigest(),
            "nonfinite": nonfinite, "samples": int(np.prod(shape)), "npy_sha256": npy_digest.hexdigest()}


def compare_files(actual_path: Path, expected_path, *, count_divisor=None,
                  raw_fits=False, rows_per_chunk=64) -> dict:
    if type(rows_per_chunk) is not int or rows_per_chunk < 1:
        raise ValueError("rows_per_chunk must be a positive integer")
    if count_divisor is not None and (not np.isfinite(count_divisor) or count_divisor <= 0):
        raise ValueError("count_divisor must be positive and finite")
    actual_path = Path(actual_path)
    native_path = _image_path(expected_path)
    record = expected_path if isinstance(expected_path, dict) else {}
    digest_only = record.get("storage") == "canonical_pixel_digest"
    conversion = ("count_to_fraction" if count_divisor is not None else
                  "uint16_fits_to_normalized_float32" if raw_fits else None)
    if digest_only:
        required = ("shape", "dtype", "pixel_sha256", "nonfinite", "sha256")
        if any(key not in record for key in required):
            raise ValueError("native canonical pixel digest evidence is incomplete")
        if (record["dtype"] not in ("float32", "float64") or len(record["shape"]) != 2
                or any(type(size) is not int or size < 1 for size in record["shape"])
                or type(record["nonfinite"]) is not int
                or not 0 <= record["nonfinite"] <= np.prod(record["shape"])
                or any(len(record[key]) != 64 or any(c not in "0123456789abcdef" for c in record[key])
                       for key in ("pixel_sha256", "sha256"))):
            raise ValueError("invalid native canonical pixel digest evidence")
    with _image_rows(actual_path) as (actual_shape, actual_dtype, actual_rows):
        effective_dtype = np.dtype("float32") if count_divisor is not None else actual_dtype

        @contextmanager
        def native_rows():
            if digest_only:
                yield tuple(record["shape"]), np.dtype(record["dtype"]), None
            else:
                with _image_rows(expected_path, raw_fits=raw_fits) as value:
                    yield value

        with native_rows() as (shape, dtype, expected_rows):
            if actual_shape != shape or effective_dtype != dtype:
                result = {"literal_match": False, "reason": "shape_or_dtype_mismatch",
                          "actual": [list(actual_shape), str(effective_dtype)],
                          "native": [list(shape), str(dtype)]}
            else:
                result = {"samples": int(np.prod(shape)), "different": 0, "nonfinite": 0,
                          "max_abs_error": 0., "literal_match": True}
                actual_digest, expected_digest = hashlib.sha256(), hashlib.sha256()
                for start in range(0, shape[0], rows_per_chunk):
                    stop = min(shape[0], start + rows_per_chunk)
                    actual = actual_rows(start, stop)
                    if count_divisor is not None:
                        actual = actual.astype(np.float32) / np.float32(count_divisor)
                    actual_digest.update(_pixel_bytes(actual))
                    if digest_only:
                        result["nonfinite"] += int(np.count_nonzero(~np.isfinite(actual)))
                    else:
                        expected = expected_rows(start, stop)
                        expected_digest.update(_pixel_bytes(expected))
                        chunk = compare_arrays(actual, expected)
                        for name in ("different", "nonfinite"):
                            result[name] += chunk[name]
                        result["max_abs_error"] = max(result["max_abs_error"], chunk["max_abs_error"])
                        result["literal_match"] &= chunk["literal_match"]
                result["actual_pixel_sha256"] = actual_digest.hexdigest()
                result["native_pixel_sha256"] = record["pixel_sha256"] if digest_only else expected_digest.hexdigest()
                if digest_only:
                    same = result["actual_pixel_sha256"] == record["pixel_sha256"]
                    result.update(comparison="canonical_pixel_digest", native_nonfinite=record["nonfinite"],
                                  literal_match=same and result["nonfinite"] == record["nonfinite"] == 0,
                                  different=0 if same else None, max_abs_error=0. if same else None)
                    if not same:
                        result["reason"] = "pixel_digest_mismatch"
    result.update(actual_path=str(actual_path), actual_sha256=_hash(actual_path),
                  native_path=str(native_path), native_sha256=record["sha256"] if digest_only else _hash(native_path),
                  representation_conversion=conversion)
    if native_path.suffix.casefold() == ".xisf":
        result["native_image_index"] = record.get("image_index", record.get("index", 0))
    return result


def _canonical(path) -> str:
    return str(Path(path).resolve()).casefold()


def _master(evidence: dict, marker: str) -> dict:
    matches = [row for row in evidence["masters"] if Path(row["path"]).name.startswith(marker)]
    if len(matches) != 1:
        raise ValueError(f"native {marker} binding is missing or ambiguous")
    return matches[0]


def _images(master: dict) -> dict:
    """Read the a3 export schema and the full native pipeline export schema."""
    result = {}
    for row in master["images"]:
        name = row.get("image_id", row.get("id"))
        path = row.get("path", row.get("npy", master.get("path")))
        if not name or not path or name in result:
            raise ValueError("native image binding is missing or ambiguous")
        result[name] = ({**row, "path": path} if row.get("storage") == "canonical_pixel_digest"
                        or Path(path).suffix.casefold() == ".xisf" else Path(path))
    return result


def _integration_images(evidence: dict) -> dict[str, Path]:
    expected = {"integration", "rejection_low", "rejection_high"}
    matches = [_images(master) for master in evidence["masters"]
               if Path(master["path"]).name.startswith("masterLight")
               and expected <= set(_images(master))]
    if len(matches) != 1:
        raise ValueError("native masterLight integration binding is missing or ambiguous")
    return matches[0]


def _drizzle_images(evidence: dict) -> dict[str, Path]:
    result = {}
    for master in evidence["masters"]:
        for name, path in _images(master).items():
            if name in ("drizzle_integration", "drizzle_weights"):
                if name in result:
                    raise ValueError("native drizzle product binding is ambiguous")
                result[name] = path
    return result


def _ln_reference_inputs(evidence: dict) -> list[dict]:
    if "ln_reference_inputs" in evidence:
        return evidence["ln_reference_inputs"]
    # New exports retain the actual ProcessContainer instead of a derived table.
    # Bind the candidate integration by its LN model directory, never by row count
    # or by sorting a directory (the original order is part of the comparison).
    tables = []
    namespace = {"p": "http://www.pixinsight.com/xpsm"}
    for container in evidence.get("process_containers", []):
        root = ET.parse(container["path"]).getroot()
        for instance in root.findall(".//p:instance[@class='ImageIntegration']", namespace):
            if instance.get("enabled") == "false":
                continue
            rows = [{cell.attrib["id"]: cell.get("value", cell.text or "")
                     for cell in row} for row in instance.findall("p:table[@id='images']/p:tr", namespace)]
            rows = [row for row in rows if row.get("enabled") != "false"]
            if rows and all(Path(row.get("localNormalizationDataPath", "")).parent.name
                            == "ln_reference_frame_data" for row in rows):
                tables.append(rows)
    if len(tables) != 1:
        raise ValueError("native LN reference input table is missing or ambiguous")
    return tables[0]


def _compare_model(path: Path, native_path: str) -> dict:
    if not native_path:
        raise ValueError("required native local normalization model is missing")
    expected = read_xnml(native_path)
    with np.load(path, allow_pickle=False) as model:
        return {name: compare_arrays(model[name], getattr(expected, name))
                for name in ("scaling", "zero_offset", "bias")}


def _xdrz_fields(path: Path) -> dict:
    root = ET.parse(path).getroot()
    if root.tag.rsplit("}", 1)[-1] != "xdrz" or root.get("version") not in ("1.0", "1.1"):
        raise ValueError("unsupported XDRZ geometry evidence")
    fields = {row.tag.rsplit("}", 1)[-1]: row for row in root}
    if len(fields) != len(root):
        raise ValueError("ambiguous XDRZ geometry evidence")
    return fields


def _xdrz_numbers(fields: dict, key: str) -> np.ndarray:
    text = fields[key].text or ""
    return np.asarray([float(value) for value in text.split(",")], dtype=np.float64)


def _surface_spline(element: ET.Element) -> dict:
    """Decode native TPS control nodes and coefficients without evaluating/fitting."""
    children = list(element)
    if (len(children) != 1 or children[0].tag.rsplit("}", 1)[-1] != "Serialization"
            or children[0].get("format") != "binary"):
        raise ValueError("native TPS binary serialization is required")
    serialization = children[0]
    compression = serialization.get("compression", "")

    def decoded(row):
        return base64.b64decode("".join((row.text or "").split()), validate=True)

    if compression:
        blocks = list(serialization)
        if not blocks or any(row.tag.rsplit("}", 1)[-1] != "Subblock" for row in blocks):
            raise ValueError("native TPS compressed blocks are missing")
        payload = b"".join(_decompress(decoded(row), compression.removesuffix("+sh"),
                                       int(row.attrib["uncompressedSize"])) for row in blocks)
        if compression.endswith("+sh"):
            if serialization.get("itemSize") != "8" or len(payload) % 8:
                raise ValueError("native TPS byte shuffle must contain Float64 items")
            payload = np.frombuffer(payload, dtype=np.uint8).reshape(8, -1).T.tobytes()
    else:
        payload = decoded(serialization)
    if len(payload) < 112 or payload[:8] != b"PCLSSPLB" or struct.unpack_from("<q", payload, 8)[0] != 1:
        raise ValueError("unsupported native TPS serialization version")
    rbf, order, smoothing, polynomial, epsilon, epsilon2, x0, y0, scale, count = struct.unpack_from(
        "<qqdq5dq", payload, 16)
    if (rbf, order, polynomial, epsilon, epsilon2) != (101, 2, 1, 0., 0.) or count < 3:
        raise ValueError("unsupported native TPS basis")
    cursor = 96 + 24 * count
    if cursor + 16 > len(payload):
        raise ValueError("truncated native TPS control nodes")
    nodes = np.frombuffer(payload, dtype="<f8", count=2 * count, offset=96).copy()
    weights = struct.unpack_from("<q", payload, cursor)[0]
    cursor += 8
    if weights != 0:
        raise ValueError("weighted native TPS serialization is not supported")
    coefficient_count = struct.unpack_from("<q", payload, cursor)[0]
    cursor += 8
    if coefficient_count != count + 3 or cursor + 8 * coefficient_count != len(payload):
        raise ValueError("incomplete native TPS coefficients")
    coefficients = np.frombuffer(payload, dtype="<f8", count=coefficient_count, offset=cursor).copy()
    return {"count": count, "normalization": np.asarray([x0, y0, scale], dtype=np.float64),
            "nodes": nodes, "coefficients": coefficients, "smoothing": smoothing}


def _compare_distortion(path: Path, fields: dict, audit: dict) -> dict:
    model = _json(path)
    artifact = None
    if "coefficients_path" in model:
        artifact = model
        coefficients = Path(artifact["coefficients_path"])
        if _hash(coefficients) != artifact["sha256"]:
            raise ValueError("independent TPS coefficient artifact hash mismatch")
        with np.load(coefficients, allow_pickle=False) as arrays:
            def unpack(value):
                if isinstance(value, dict):
                    if set(value) == {"array"}:
                        return arrays[value["array"]].copy()
                    return {key: unpack(item) for key, item in value.items()}
                return value
            model = unpack(artifact["model"])
    if model.get("format") != "glass_tps_ddm_v1":
        raise ValueError("independent TPS model format is missing or unsupported")
    result = {"path": str(path), "sha256": _hash(path)}
    if artifact is not None:
        result["coefficients_sha256"] = artifact["sha256"]
    for actual, expected in (("matrix", "AlignmentReferenceMatrix"),
                             ("inverse_matrix", "AlignmentInverseReferenceMatrix")):
        result[actual] = compare_arrays(np.asarray(model[actual], dtype=np.float64),
                                        _xdrz_numbers(fields, expected).reshape(3, 3))
    for actual, expected in (("x", "AlignmentSplineX"), ("y", "AlignmentSplineY"),
                             ("inverse_x", "AlignmentInverseSplineX"),
                             ("inverse_y", "AlignmentInverseSplineY")):
        native = _surface_spline(fields[expected])
        spline = model[actual]
        count = spline["count"]
        values = np.asarray(spline["values"], dtype=np.float64)
        if type(count) is not int or count < 3 or values.shape != (3 * count + 3,):
            raise ValueError("incomplete independent TPS nodes or coefficients")
        result[actual] = {
            "count": {"actual": count, "native": native["count"], "literal_match": count == native["count"]},
            "normalization": compare_arrays(np.asarray(spline["normalization"], dtype=np.float64),
                                             native["normalization"]),
            "nodes": compare_arrays(values[:2 * count], native["nodes"]),
            "coefficients": compare_arrays(values[2 * count:], native["coefficients"]),
            "smoothing": compare_arrays(np.asarray(audit["matching"]["distortion"]["smoothing"], dtype=np.float64),
                                         np.asarray(native["smoothing"], dtype=np.float64)),
        }
    return result


def _drizzle_enabled(prepared: dict) -> bool:
    post_groups = prepared.get("post_groups", [])
    if len(post_groups) > 1:
        raise ValueError("comparison requires one POST light group")
    control = dict(prepared["light_groups"][0].get("parameters", {}))
    if post_groups:
        control.update(post_groups[0].get("parameters", {}))
    enabled = control.get("drizzleData.enabled", False)
    if type(enabled) is not bool:
        raise ValueError("drizzleData.enabled must be an explicit boolean")
    parameters = prepared["request"]["wbpp_parameters"]
    return enabled and parameters.get("imageRegistration", True) and parameters.get("integrate", True)


_NATIVE_STEPS = {"0": "calibration", "1": "linear_pattern", "2": "cosmetic_template",
                 "5": "registration", "6": "normalization"}


def _native_frame_table(evidence: dict, group: dict, active: list) -> dict:
    active_by_path = {_canonical(row["source_path"]): row for row in active}
    rows = evidence.get("all_frames", group.get("all_frames", active))
    result = {}
    for row in rows:
        key = _canonical(row["source_path"])
        if key in result:
            raise ValueError("native all_frames source binding is ambiguous")
        frame = {**row, **active_by_path.get(key, {})}
        associated = frame.get("associated_id", "default")
        if not frame.get("descriptor"):
            frame["descriptor"] = row.get("descriptors", {}).get(associated)
        paths = {_NATIVE_STEPS[step]: path for step, path in row.get("processed", {}).get(associated, {}).items()
                 if step in _NATIVE_STEPS and path}
        paths.update(row.get("processed_paths", {}))
        frame["processed_paths"] = paths
        registered = paths.get("registration", frame.get("registered_path"))
        if registered:
            frame["registered_image"] = registered
            frame["registered_path"] = str(_image_path(registered))
        frame["xnml_path"] = frame.get("xnml_path") or row.get("normalization_files", {}).get(associated)
        result[key] = frame
    if not set(active_by_path) <= set(result):
        raise ValueError("native active frames are missing from all_frames")
    return result


def _outcomes(prepared: dict, job: dict, evidence: dict, native_frames: dict, active: list):
    frames = {row["id"]: row for row in prepared["manifest"]["frames"]}
    source_ids = prepared["light_groups"][0]["frame_ids"]
    by_path = {_canonical(frames[source_id]["path"]): source_id for source_id in source_ids}
    if len(by_path) != len(source_ids) or set(by_path) != set(native_frames):
        raise ValueError("native and independent complete light input bindings differ")
    universe = set(source_ids)

    def checked(values, native=False):
        ids = [by_path[_canonical(path)] for path in values] if native else list(values)
        if len(ids) != len(set(ids)) or not set(ids) <= universe:
            raise ValueError("frame outcome source bindings are invalid or duplicated")
        return set(ids)

    included = set(job["result"]["included_source_ids"])
    if len(included) != len(job["result"]["included_source_ids"]):
        raise ValueError("independent included frames are duplicated")
    native_included = checked([row["source_path"] for row in active], native=True)
    keys = {"measurement_failed": "measurement_failed_source_ids",
            "frame_selection_rejected": "frame_selection_rejected_source_ids",
            "registration_failed": "registration_failed_source_ids",
            "normalization_failed": "ln_failed_source_ids"}
    actual = {key: checked(job["result"].get(name, [])) for key, name in keys.items()}
    declared = evidence.get("frame_outcomes")
    if declared is None:
        if native_included != universe or any(actual.values()):
            raise ValueError("excluded frames require explicit native frame_outcomes evidence")
        declared = {key: [] for key in keys}
    if any(key not in declared for key in keys):
        raise ValueError("native frame_outcomes evidence is incomplete")
    native = {key: checked(declared[key], native=True) for key in keys}
    for outcomes, selected in ((actual, included), (native, native_included)):
        if not outcomes["measurement_failed"] <= outcomes["frame_selection_rejected"]:
            raise ValueError("measurement failures must be included in frame selection rejections")
        eligible = universe - outcomes["frame_selection_rejected"]
        if not outcomes["registration_failed"] <= eligible:
            raise ValueError("registration failures must have passed frame selection")
        outcomes["registered"] = eligible - outcomes["registration_failed"]
        if not outcomes["normalization_failed"] <= outcomes["registered"]:
            raise ValueError("normalization failures must have registered successfully")
        outcomes["normalized"] = outcomes["registered"] - outcomes["normalization_failed"]
        if outcomes is native and not selected <= outcomes["normalized"]:
            raise ValueError("included frames must have passed all enabled preceding stages")
        outcomes["integration_rejected"] = outcomes["normalized"] - selected
        outcomes["included"] = selected
    if "integration_rejected" in declared and checked(declared["integration_rejected"], native=True) != native["integration_rejected"]:
        raise ValueError("native integration rejection evidence disagrees with active frames")
    report = {key: {"actual_source_ids": sorted(actual[key]), "native_source_ids": sorted(native[key]),
                    "literal_match": actual[key] == native[key]} for key in actual}
    report["included_valid"] = {"literal_match": included <= actual["normalized"]}
    return actual, native, report


def compare(independent: Path, native_evidence: Path, native_manifest: Path) -> dict:
    from glass.api import read_job_event_detail
    job = _json(independent / "job.json")
    prepared = _json(independent / "prepared_request.json")
    if job["status"] != "succeeded" or job.get("native_runtime_required") is not False:
        raise ValueError("a successful independent job with explicit provenance is required")
    evidence, native = _json(native_evidence), _json(native_manifest)
    native_groups = [group for group in native["groups"] if group["is_post_light"]]
    if len(native_groups) != 1 or len(prepared["light_groups"]) != 1:
        raise ValueError("comparison requires exactly one native and independent light group")
    native_lights = native_groups[0]
    native_frames = evidence.get("active_frames", native_lights["active_frames"])
    active_paths = {_canonical(row["source_path"]) for row in native_frames}
    if len(active_paths) != len(native_frames) or active_paths != {
        _canonical(row["source_path"]) for row in native_lights["active_frames"]
    }:
        raise ValueError("native evidence and manifest source bindings differ or are ambiguous")
    by_path = _native_frame_table(evidence, native_lights, native_frames)
    actual_outcomes, native_outcomes, outcome_report = _outcomes(prepared, job, evidence, by_path, native_frames)
    parameters = prepared["request"]["wbpp_parameters"]
    lps_enabled = parameters.get("linearPatternSubtraction", False)
    if type(lps_enabled) is not bool:
        raise ValueError("linearPatternSubtraction must be an explicit boolean")
    cosmetic_enabled = bool(prepared["light_groups"][0].get("parameters", {}).get("ccData.CCTemplate"))
    distortion_enabled = parameters.get("distortionCorrection", False)
    if type(distortion_enabled) is not bool:
        raise ValueError("distortionCorrection must be an explicit boolean")
    drizzle_enabled = _drizzle_enabled(prepared)
    if "drizzle_enabled" in native_lights and native_lights["drizzle_enabled"] != drizzle_enabled:
        raise ValueError("native and independent drizzle requests differ")
    native_drizzle = _drizzle_images(evidence)
    if not drizzle_enabled and (native_drizzle
            or any(name.startswith("drizzle_") for name in job["result"]["outputs"])
            or (independent / "drizzle" / "result.json").exists()
            or any(row["stage"] == "drizzle_integration" and row["status"] != "skipped"
                   for row in job["stages"])):
        raise ValueError("drizzle is disabled but drizzle products exist")
    ln_enabled = parameters.get("localNormalization", True)
    if not isinstance(ln_enabled, bool):
        raise ValueError("localNormalization must be an explicit boolean")
    normalized_images_enabled = parameters.get("localNormalizationGenerateImages", False)
    if type(normalized_images_enabled) is not bool:
        raise ValueError("localNormalizationGenerateImages must be an explicit boolean")
    planned_ln = prepared.get("execution_plan", {}).get("stages", {}).get("local_normalization")
    if planned_ln is not None and planned_ln != ln_enabled:
        raise ValueError("local normalization request and execution plan disagree")
    if not ln_enabled:
        if (actual_outcomes["normalization_failed"] or native_outcomes["normalization_failed"]
                or any(Path(row["path"]).name.startswith("LN_Reference") for row in evidence["masters"])
                or any(row.get("xnml_path") for row in by_path.values())
                or evidence.get("ln_reference_inputs")
                or any(row.get("name") in ("LN reference generation", "Local Normalization")
                       for row in evidence.get("operations", []))
                or any((row["stage"] == "ln_reference" or row["stage"].startswith("ln:")
                        or row["stage"] == "local_normalization") and row["status"] != "skipped"
                       for row in job["stages"])
                or (independent / "ln_reference" / "master.npy").exists()
                or any((independent / "local_normalization").glob("*.npz"))):
            raise ValueError("local normalization is disabled but normalization artifacts exist")
    frames = {row["id"]: row for row in prepared["manifest"]["frames"]}
    result = {
        "scope": "raw_independent_pipeline_vs_native_on_same_inputs",
        "job": {"path": str(independent / "job.json"), "sha256": _hash(independent / "job.json")},
        "native_evidence": {"path": str(native_evidence), "sha256": _hash(native_evidence)},
        "input_source": "explicit_canonical_source_path_binding",
        "alignment_or_intensity_fitting": False, "border_pixels_excluded": False,
        "masters": {}, "calibration": {}, "measurements": {}, "registration": {},
        "linear_pattern_reference": {}, "linear_pattern": {}, "cosmetic_template": {},
        "measurement_outcomes": {}, "frame_outcomes": outcome_report,
        "normalization_models": {}, "normalized_images": {}, "candidate_models": {}, "final": {}, "reference": {},
        "independent_included": job["result"]["included_source_ids"],
        "native_active_count": len(native_frames),
        "local_normalization_enabled": ln_enabled,
        "distortion_correction_enabled": distortion_enabled,
        "drizzle_enabled": drizzle_enabled,
        "drizzle": {}, "drizzle_metadata": {},
        "registration_failures": job["result"]["registration_failed_source_ids"],
        "normalization_failures": job["result"]["ln_failed_source_ids"],
    }
    for group in prepared["groups"]:
        if group["group_type"] == "light":
            continue
        marker = "master" + group["group_type"].title()
        expected = _images(_master(evidence, marker))
        paths = job["result"]["masters"][group["id"]]
        result["masters"][group["group_type"]] = {
            name: compare_files(Path(paths[name]["path"]), expected[native_name],
                                count_divisor=None if name == "pixels" else len(group["frame_ids"]))
            for name, native_name in (("pixels", "integration"), ("rejection_low", "rejection_low"),
                                      ("rejection_high", "rejection_high"))
        }
    native_master_types = {kind for kind in ("bias", "dark", "flat")
                           if any(Path(row["path"]).name.startswith("master" + kind.title())
                                  for row in evidence["masters"])}
    if native_master_types != set(result["masters"]):
        raise ValueError("native and independent calibration master stages differ")
    registered_to_id = {}
    light_group = prepared["light_groups"][0]
    raw_passthrough = light_group.get("calibration_required") is False
    if raw_passthrough and parameters.get("fitsCoordinateConvention") != 1:
        raise ValueError("raw pass-through comparison requires FITS coordinate convention 1")
    if lps_enabled:
        if "linear_pattern_reference" not in evidence:
            raise ValueError("native linear pattern reference evidence is required")
        reference_evidence = evidence["linear_pattern_reference"]
        reference_images = _images(reference_evidence)
        for name, file_name in (("integration", "master"), ("rejection_low", "rejection_low"),
                               ("rejection_high", "rejection_high")):
            path = independent / "linear_pattern_reference" / (file_name + ".npy")
            if (name != "integration" and name not in reference_images
                    and reference_evidence.get("generate_rejection_maps") is False):
                result["linear_pattern_reference"][name] = {
                    "native_requested": False, "comparison": "native_product_not_requested",
                    "independent_path": str(path) if path.exists() else None}
                continue
            if name == "integration" or name in reference_images or path.exists():
                result["linear_pattern_reference"][name] = compare_files(path, reference_images[name])
    for source_id in prepared["light_groups"][0]["frame_ids"]:
        frame = frames[source_id]
        native_frame = by_path[_canonical(frame["path"])]
        descriptor = native_frame.get("descriptor") or {}
        processed = native_frame["processed_paths"]
        calibration_image = processed.get("calibration")
        if raw_passthrough:
            calibration_image = calibration_image or frame["path"]
        elif calibration_image is None:
            if lps_enabled or cosmetic_enabled:
                raise ValueError("native ImageCalibration intermediate evidence is required before LPS/CC")
            calibration_image = descriptor["filePath"]
        result["calibration"][source_id] = compare_files(independent / "calibrated" / (source_id + ".npy"),
                                                         calibration_image,
                                                         raw_fits=raw_passthrough)
        result["calibration"][source_id]["stage"] = "raw_passthrough" if raw_passthrough else "calibration"
        measured_image = calibration_image
        for name, enabled, directory in (("linear_pattern", lps_enabled, "linear_pattern_corrected"),
                                          ("cosmetic_template", cosmetic_enabled, "cosmetic_corrected")):
            path = independent / directory / (source_id + ".npy")
            if enabled:
                if not processed.get(name):
                    raise ValueError(f"native {name} intermediate evidence is required")
                measured_image = processed[name]
                result[name][source_id] = compare_files(path, measured_image)
            elif processed.get(name) or path.exists():
                raise ValueError(f"{name} is disabled but intermediate products exist")
        actual_failed = source_id in actual_outcomes["measurement_failed"]
        native_failed = source_id in native_outcomes["measurement_failed"]
        measured_document = _json(independent / "calibrated" / (source_id + "_measurement.json"))
        if bool(measured_document.get("failed", False)) != actual_failed:
            raise ValueError("independent measurement result disagrees with frame failure accounting")
        if "failed" in descriptor and bool(descriptor["failed"]) != native_failed:
            raise ValueError("native descriptor disagrees with frame failure accounting")
        result["measurement_outcomes"][source_id] = {"actual_failed": actual_failed,
            "native_failed": native_failed, "literal_match": actual_failed == native_failed}
        if not native_failed or descriptor.get("filePath"):
            if _canonical(descriptor["filePath"]) != _canonical(_image_path(measured_image)):
                message = ("native raw pass-through descriptor must bind the original input"
                           if raw_passthrough and not lps_enabled and not cosmetic_enabled
                           else "native measurement descriptor must bind the final preprocessing stage")
                raise ValueError(message)
        normalized_path = independent / "local_normalization" / (source_id + "_normalized.npy")
        if not (ln_enabled and normalized_images_enabled) and (processed.get("normalization")
                                                               or normalized_path.exists()):
            raise ValueError("normalized image generation is disabled but image products exist")
        measured = measured_document["ss"]
        metrics = {}
        metric_names = (() if actual_failed or native_failed else
                        ("FWHM", "eccentricity", "noise", "numberOfStars", "PSFSignalWeight",
                         "PSFSNR", "SNR", "median", "mad", "Mstar"))
        for name in metric_names:
            expected, observed = descriptor.get(name), measured.get(name)
            metrics[name] = {"actual": observed, "native": expected,
                             "abs_error": abs(observed-expected) if None not in (observed, expected) else None,
                             "equal": observed is not None and observed == expected}
        result["measurements"][source_id] = metrics
        registered_path = independent / "registered" / (source_id + ".npy")
        actual_registered = source_id in actual_outcomes["registered"]
        native_registered = source_id in native_outcomes["registered"]
        if native_registered:
            registered_to_id[_canonical(native_frame["registered_path"])] = source_id
        if not actual_registered and not native_registered:
            if registered_path.exists():
                raise ValueError("excluded independent frame has an unexpected registered product")
            continue
        if actual_registered != native_registered:
            result["registration"][source_id] = {"literal_match": False,
                                                 "reason": "registration_outcome_mismatch"}
            continue
        comparison = compare_files(registered_path, native_frame["registered_image"])
        event = next(event for event in job["stages"] if event["stage"] == "register:" + source_id
                     and event["status"] == "succeeded")
        geometry = None
        if distortion_enabled or drizzle_enabled:
            geometry = _xdrz_fields(Path(native_frame["drizzle_path"]))
            expected_h = _xdrz_numbers(geometry, "AlignmentMatrix").reshape(3, 3)
            comparison["xdrz"] = {"path": native_frame["drizzle_path"],
                                   "sha256": _hash(Path(native_frame["drizzle_path"]))}
            if (_canonical(geometry["SourceImage"].text) != _canonical(descriptor["filePath"])
                    or _canonical(geometry["AlignmentTargetImage"].text)
                    != _canonical(native_frame["registered_path"])):
                raise ValueError("XDRZ source/target geometry bindings differ from native frame")
            comparison["reference_geometry"] = compare_arrays(
                np.asarray(np.load(registered_path, mmap_mode="r").shape, dtype=np.float64),
                np.asarray([int(geometry["ReferenceGeometry"].get("height")),
                            int(geometry["ReferenceGeometry"].get("width"))], dtype=np.float64))
        elif "alignment_matrix" in native_frame:
            expected_h = np.asarray(native_frame["alignment_matrix"], dtype=np.float64).reshape(3, 3)
        else:
            expected_h = read_xdrz_alignment(native_frame["drizzle_path"]).matrix
        detail = read_job_event_detail(independent, event)
        comparison["matrix"] = compare_arrays(np.asarray(detail["audit"]["matrix"]), expected_h)
        distortion_path = independent / "registered" / (source_id + "_distortion.json")
        if distortion_enabled:
            comparison["distortion"] = _compare_distortion(distortion_path, geometry, detail["audit"])
        elif (distortion_path.exists() or geometry is not None and
              any("spline" in key.casefold() for key in geometry)):
            raise ValueError("distortion correction is disabled but TPS geometry exists")
        result["registration"][source_id] = comparison
        model_path = independent / "local_normalization" / (source_id + ".npz")
        if ln_enabled:
            actual_normalized = source_id in actual_outcomes["normalized"]
            native_normalized = source_id in native_outcomes["normalized"]
            if actual_normalized and native_normalized:
                result["normalization_models"][source_id] = _compare_model(model_path, native_frame["xnml_path"])
                if normalized_images_enabled:
                    if not processed.get("normalization"):
                        raise ValueError("native normalized image evidence is required")
                    result["normalized_images"][source_id] = compare_files(normalized_path, processed["normalization"])
            elif actual_normalized != native_normalized:
                result["normalization_models"][source_id] = {"literal_match": False,
                    "reason": "normalization_outcome_mismatch"}
    native_ids = []
    if ln_enabled:
        native_reference = _images(_master(evidence, "LN_Reference"))
        result["reference"]["pixels"] = compare_files(independent / "ln_reference" / "master.npy",
                                                       native_reference["integration"])
        reference_event = next(event for event in job["stages"] if event["stage"] == "ln_reference"
                               and event["status"] == "running")
        result["reference"]["independent_source_ids"] = read_job_event_detail(independent, reference_event)["reference_source_ids"]
        reference_inputs = _ln_reference_inputs(evidence)
        result["reference"]["native_count"] = len(reference_inputs)
        for row in reference_inputs:
            source_id = registered_to_id[_canonical(row["path"])]
            native_ids.append(source_id)
            model_path = independent / "local_normalization" / ("candidate_" + source_id + ".npz")
            result["candidate_models"][source_id] = _compare_model(model_path, row["localNormalizationDataPath"])
        result["reference"]["native_source_ids"] = native_ids
        result["reference"]["same_selection"] = native_ids == result["reference"]["independent_source_ids"]
    else:
        result["reference"] = {"enabled": False, "reason": "localNormalization=false"}
    final_expected = ({name: Path(evidence["final_outputs"]) / (name + ".npy")
                       for name in ("integration", "rejection_low", "rejection_high")}
                      if "final_outputs" in evidence else _integration_images(evidence))
    for name, native_name in (("pixels", "integration"), ("rejection_low", "rejection_low"),
                              ("rejection_high", "rejection_high")):
        result["final"][name] = compare_files(Path(job["result"]["outputs"][name]),
                                             final_expected[native_name])
    if drizzle_enabled:
        if set(native_drizzle) != {"drizzle_integration", "drizzle_weights"}:
            raise ValueError("native drizzle image and weight evidence are both required")
        if job["result"].get("primary_output") != "drizzle_pixels":
            raise ValueError("the independent drizzle job must identify its primary output")
        for name, native_name in (("pixels", "drizzle_integration"), ("weights", "drizzle_weights")):
            result["drizzle"][name] = compare_files(Path(job["result"]["outputs"]["drizzle_" + name]),
                                                   native_drizzle[native_name])
        drizzle_result = _json(independent / "drizzle" / "result.json")
        metadata = drizzle_result["metadata"]
        ids = drizzle_result["source_ids"]
        if ids != metadata["source_ids"] or ids != result["independent_included"]:
            raise ValueError("independent drizzle metadata source ordering differs from integration")
        for name, native_name in (("locations", "LocationEstimates"),
                                  ("reference_locations", "ReferenceLocation"),
                                  ("scales", "ScaleFactors"), ("pedestals", "Pedestal"),
                                  ("weights", "Weights")):
            expected = []
            for source_id in ids:
                native_frame = by_path[_canonical(frames[source_id]["path"])]
                geometry = _xdrz_fields(Path(native_frame["drizzle_path"]))
                # XDRZ omits Pedestal when no pedestal subtraction is requested.
                # Its defined default is exactly zero; other metadata is required.
                value = (np.asarray([0.], dtype=np.float64)
                         if native_name == "Pedestal" and native_name not in geometry
                         else _xdrz_numbers(geometry, native_name))
                if value.shape != (1,):
                    raise ValueError("drizzle metadata comparison requires one monochrome value per frame")
                expected.append(value[0])
            result["drizzle_metadata"][name] = compare_arrays(np.asarray(metadata[name], dtype=np.float64),
                                                             np.asarray(expected, dtype=np.float64))
    # A report is evidence about this experiment, never a certificate of all controls.
    result["wbpp_equivalence"] = "not_certified"
    result["final_literal_match"] = all(value["literal_match"] for products in (result["final"], result["drizzle"])
                                        for value in products.values())
    def all_arrays_match(value):
        if isinstance(value, dict):
            if "literal_match" in value and not value["literal_match"]:
                return False
            return all(all_arrays_match(v) for v in value.values())
        return True
    nonmeasurement_match = (
        all_arrays_match(result)
        and (not ln_enabled or result["reference"]["same_selection"])
        and len(result["independent_included"]) == result["native_active_count"]
        and set(result["independent_included"]) == native_outcomes["included"]
        and len(result["normalization_models"]) == (len(native_outcomes["normalized"]) if ln_enabled else 0)
        and len(result["candidate_models"]) == len(native_ids)
    )
    result["pipeline_literal_match"] = nonmeasurement_match and all(
        metric["equal"] for row in result["measurements"].values() for metric in row.values())
    result["measurement_roundoff"] = assess_measurement_roundoff(result["measurements"])
    result["pipeline_with_measurement_roundoff"] = (
        nonmeasurement_match and result["measurement_roundoff"]["all_within_bound"])
    return result


def assess_measurement_roundoff(measurements):
    """Bound only continuous SS scalar differences; never relax pixel/choice checks."""
    max_ulps = 8
    continuous = {"FWHM", "eccentricity", "noise", "PSFSignalWeight", "PSFSNR",
                  "SNR", "median", "mad", "Mstar"}
    changed = {}
    exact_count = 0
    accepted = True

    def ordered_bits(value):
        bits = struct.unpack("<Q", struct.pack("<d", value))[0]
        sign = 1 << 63
        return sign - (bits & (sign - 1)) if bits & sign else sign + bits

    for source_id, metrics in measurements.items():
        for name, metric in metrics.items():
            actual, native = metric.get("actual"), metric.get("native")
            valid = all(isinstance(v, (int, float)) and not isinstance(v, bool)
                        and math.isfinite(v) for v in (actual, native))
            if valid and actual == native:
                exact_count += 1
                continue
            ulps = abs(ordered_bits(actual) - ordered_bits(native)) if valid else None
            within_bound = bool(valid and name in continuous and ulps <= max_ulps)
            changed.setdefault(source_id, {})[name] = {
                "float64_ulps": ulps, "abs_error": abs(actual - native) if valid else None,
                "within_bound": within_bound,
                "comparison": "float64_ulps" if name in continuous else "exact_required",
            }
            accepted = accepted and within_bound
    return {"scope": "continuous_measurement_scalars_only", "max_float64_ulps": max_ulps,
            "exact_metric_count": exact_count, "changed_metrics": changed,
            "all_within_bound": accepted}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--independent", required=True, type=Path)
    parser.add_argument("--native-evidence", required=True, type=Path)
    parser.add_argument("--native-manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    report = compare(args.independent, args.native_evidence, args.native_manifest)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"report": str(args.report), "final_literal_match": report["final_literal_match"],
                      "pipeline_literal_match": report["pipeline_literal_match"],
                      "pipeline_with_measurement_roundoff": report["pipeline_with_measurement_roundoff"],
                      "independent_frames": len(report["independent_included"]),
                      "native_frames": report["native_active_count"]}))
    raise SystemExit(0 if report["pipeline_literal_match"] else 3)
