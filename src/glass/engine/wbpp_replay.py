"""Stream native-prepared mono XISF/XNML inputs through CUDA final integration.

Calibration, registration, coefficient estimation and PSF measurements remain
explicit imported native stage outputs. This worker never invokes the legacy
resident pipeline and never replaces an unavailable CUDA kernel with CPU math.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
from time import perf_counter
from typing import Any, Mapping
import xml.etree.ElementTree as ET

import numpy as np

from glass.engine import wbpp_gpu
from glass.engine.wbpp_integration import esd_critical_values
from glass.engine.wbpp_local_normalization import WBPPNormalizationData, parse_xnml
from glass.engine.wbpp_measurements import integration_weights_from_xisf
from glass.io.fits_io import FitsImageReader, FitsTileWriter
from glass.io.xisf_io import XisfImageReader, XisfImageSpec, read_xisf_image_spec


class ReplayError(ValueError):
    code = "invalid_prepared_manifest"


class ReplayParameterError(ReplayError):
    code = "unsupported_parameter"


class ReplayOutputExistsError(FileExistsError):
    code = "output_exists"


@dataclass
class _Frame:
    identity: str
    path: Path
    xnml_path: Path
    weight: float
    spec: XisfImageSpec
    header: bytes
    model_xml: bytes
    model: WBPPNormalizationData
    image_stat: tuple[int, int]
    model_stat: tuple[int, int]
    expected_sha256: str | None


_CHUNK_BYTES = 8 * 1024 * 1024
_WORKING_BYTES = 2 * 1024**3
_METADATA_BYTES = 256 * 1024**2
_PARAMETERS = {"ESD_Outliers_4", "ESD_Significance_4", "minWeight"}


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _stat(path: Path) -> tuple[int, int]:
    value = path.stat()
    return value.st_size, value.st_mtime_ns


def _pairs(items: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in items:
        if key in result:
            raise ReplayError(f"duplicate manifest key: {key}")
        result[key] = value
    return result


def _path(value: Any, base: Path, name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ReplayError(f"{name} requires a local file path")
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve(strict=True)


def _single_weight(value: Any) -> float:
    if not isinstance(value, list) or len(value) != 1:
        raise ReplayError("normalized_weight must contain exactly one mono-channel value")
    number = value[0]
    if isinstance(number, bool) or not isinstance(number, (int, float)):
        raise ReplayError("weights must be finite numeric values")
    if not np.isfinite(number) or not 0 <= number <= 1:
        raise ReplayError("normalized weights must be finite and in [0,1]")
    return float(number)


def _header(path: Path) -> bytes:
    with path.open("rb") as stream:
        signature = stream.read(16)
        if len(signature) != 16 or signature[:8] != b"XISF0100":
            raise ReplayError(f"binary XISF 1.0 required: {path}")
        length, reserved = struct.unpack("<II", signature[8:])
        if reserved or not 0 < length <= 16 * 1024 * 1024:
            raise ReplayError("unsupported XISF header length or reserved bytes")
        header = stream.read(length)
    if len(header) != length or b"<!DOCTYPE" in header.upper() or b"<!ENTITY" in header.upper():
        raise ReplayError("invalid XISF XML header")
    root = ET.fromstring(header)
    images = [element for element in root if element.tag.rsplit("}", 1)[-1] == "Image"]
    if len(images) != 1:
        raise ReplayError("prepared inputs require exactly one XISF image")
    if any(element.tag.rsplit("}", 1)[-1] == "ColorFilterArray" for element in root.iter()):
        raise ReplayError("CFA prepared images are unsupported")
    return header


def _prepare(path: Path) -> tuple[dict, list[_Frame], str]:
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ReplayError("prepared manifest exceeds 64 MiB")
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_pairs)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ReplayError("prepared manifest must use schema_version=1")
    if data.get("kind") != "wbpp_integration_weights" or data.get("channels") != 1:
        raise ReplayError("expected a monochrome wbpp_integration_weights manifest")
    if data.get("weight_mode") != "PSFSignalWeight" or data.get("normalization") != "maximum_per_channel":
        raise ReplayError("prepared replay requires exact PSFSignalWeight maximum-normalized weights")
    rows, images = data.get("rows"), data.get("input_images")
    if not isinstance(rows, list) or not isinstance(images, list) or len(rows) != len(images):
        raise ReplayError("weight rows and native input table must have equal lengths")
    if not 3 <= len(rows) <= 4096:
        raise ReplayError("prepared integration supports 3..4096 source frames")
    frames = []
    identities, image_paths = set(), set()
    reference = None
    geometry = None
    metadata_bytes = len(raw)
    for row, image in zip(rows, images, strict=True):
        if not isinstance(row, dict) or not isinstance(image, dict):
            raise ReplayError("manifest rows and input_images entries must be objects")
        identity = row.get("source_id")
        if not isinstance(identity, str) or not identity.strip() or len(identity) > 256:
            raise ReplayError("every frame requires a nonempty source_id")
        if identity in identities or identity != image.get("source_id"):
            raise ReplayError("source IDs must be unique and match the native input order")
        identities.add(identity)
        image_path = _path(image.get("image_path"), path.parent, "image_path")
        if image_path in image_paths or image_path != _path(row.get("image_path"), path.parent, "image_path"):
            raise ReplayError("image paths must be unique and agree between weights and inputs")
        image_paths.add(image_path)
        header = _header(image_path)
        header_hash = hashlib.sha256(header).hexdigest()
        if row.get("xisf_header_sha256") != header_hash:
            raise ReplayError(f"XISF header hash differs from weight evidence: {identity}")
        spec = read_xisf_image_spec(image_path)
        if spec.channels != 1 or spec.image_attributes.get("colorSpace", "Gray") != "Gray":
            raise ReplayError("only monochrome Gray XISF inputs are supported")
        if spec.sample_format != "Float32" or spec.compression is not None:
            raise ReplayError("prepared replay requires uncompressed Float32 XISF attachments")
        if spec.image_attributes.get("byteOrder", "little") != "little":
            raise ReplayError("prepared XISF attachments must use little endian samples")
        for key, value in {**spec.fits_keywords, **spec.properties}.items():
            if any(marker in key.upper() for marker in ("BAYER", "CFAPATTERN", "COLORFILTERARRAY")):
                if str(value).strip().upper() not in {"", "0", "FALSE", "NONE", "MONO"}:
                    raise ReplayError("CFA prepared images are unsupported")
        image_stat = _stat(image_path)
        if spec.width < 1 or spec.height < 1 or spec.attachment_offset < 16 + len(header):
            raise ReplayError("invalid XISF attachment geometry/offset")
        if image_stat[0] < spec.attachment_offset + spec.byte_count:
            raise ReplayError("XISF attachment is truncated")
        if geometry is None:
            geometry = spec.shape
        elif spec.shape != geometry:
            raise ReplayError("prepared image geometries must match")
        model_path = _path(image.get("local_normalization_path"), path.parent, "local_normalization_path")
        if model_path.stat().st_size > 64 * 1024**2:
            raise ReplayError("XNML document exceeds 64 MiB")
        model_xml = model_path.read_bytes()
        metadata_bytes += len(model_xml) + len(header)
        if metadata_bytes > _METADATA_BYTES:
            raise ReplayError("prepared metadata exceeds the 256 MiB budget")
        model = parse_xnml(model_xml, source_path=str(model_path))
        model._require_valid(0)
        assert model.scaling is not None and model.zero_offset is not None
        metadata_bytes += model.scaling.nbytes + model.zero_offset.nbytes
        if metadata_bytes > _METADATA_BYTES:
            raise ReplayError("decoded prepared metadata exceeds the 256 MiB budget")
        if model.channels != 1 or (model.reference_height, model.reference_width) != spec.shape:
            raise ReplayError("XNML channel count/reference geometry differs from prepared image")
        if _path(model.target_image, model_path.parent, "XNML TargetImage") != image_path:
            raise ReplayError(f"XNML target identity differs from prepared image: {identity}")
        # The reference itself is evidence metadata and need not remain available.
        if not model.reference_image:
            raise ReplayError("XNML requires an explicit reference identity")
        reference_path = Path(model.reference_image)
        reference_path = (reference_path if reference_path.is_absolute()
                          else model_path.parent / reference_path).resolve()
        if reference is None:
            reference = reference_path
        elif reference_path != reference:
            raise ReplayError("prepared XNML models use different normalization references")
        expected = row.get("image_sha256", image.get("image_sha256"))
        if expected is not None and (
            not isinstance(expected, str) or len(expected) != 64
            or any(char not in "0123456789abcdef" for char in expected)
        ):
            raise ReplayError("image_sha256 must be a lowercase SHA-256 digest")
        frames.append(_Frame(identity, image_path, model_path, _single_weight(row.get("normalized_weight")),
                             spec, header, model_xml, model, image_stat, _stat(model_path), expected))
    if max(frame.weight for frame in frames) <= 0:
        raise ReplayError("prepared integration requires positive frame weights")
    verified = integration_weights_from_xisf({frame.identity: frame.path for frame in frames})
    for frame, row in zip(frames, verified["rows"], strict=True):
        if frame.weight != row["normalized_weight"][0]:
            raise ReplayError(f"weight differs from exact native Float64 PSF properties: {frame.identity}")
    return data, frames, hashlib.sha256(raw).hexdigest()


def _settings(parameters: Mapping | None) -> dict[str, float]:
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, Mapping):
        raise ReplayParameterError("wbpp_parameters must be an object")
    unknown = set(parameters) - _PARAMETERS
    if unknown:
        raise ReplayParameterError(f"unsupported prepared integration parameters: {sorted(unknown)}")
    values = {"ESD_Outliers_4": 0.3, "ESD_Significance_4": 0.05, "minWeight": 0.0}
    for key, value in parameters.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ReplayParameterError(f"{key} must be a finite number")
        values[key] = float(value)
    if not 0 <= values["minWeight"] <= 1:
        raise ReplayParameterError("minWeight must be in [0,1]")
    esd_critical_values(3, outliers_fraction=values["ESD_Outliers_4"], alpha=values["ESD_Significance_4"])
    return values


def _prefix_hash(frame: _Frame):
    digest = hashlib.sha256()
    remaining = frame.spec.attachment_offset
    with frame.path.open("rb") as stream:
        while remaining:
            block = stream.read(min(_CHUNK_BYTES, remaining))
            if not block:
                raise ReplayError("short XISF header/prefix read")
            digest.update(block)
            remaining -= len(block)
    return digest


def _finish_hash(frame: _Frame, digest) -> str:
    with frame.path.open("rb") as stream:
        stream.seek(frame.spec.attachment_offset + frame.spec.byte_count)
        while block := stream.read(_CHUNK_BYTES):
            digest.update(block)
    if _stat(frame.path) != frame.image_stat or _stat(frame.xnml_path) != frame.model_stat:
        raise ReplayError(f"prepared input changed during execution: {frame.identity}")
    actual = digest.hexdigest()
    if frame.expected_sha256 is not None and actual != frame.expected_sha256:
        raise ReplayError(f"prepared input full hash differs from manifest: {frame.identity}")
    return actual


def _rescale_output(
    path: Path, minimum: float, maximum: float, width: int, height: int,
    rows_per_tile: int, header: dict,
) -> dict | None:
    """Apply installed PCL FloatImage's final range policy with bounded I/O.

    The subtraction rounds to Float32 before its product with the Float64 scale.
    The positive-only overflow branch divides Float32 samples by a Float32 max.
    This output conversion is explicitly CPU; the integration kernels stay CUDA.
    """
    if minimum >= 0 and maximum <= 1:
        return None
    if minimum < 0:
        transform = {"mode": "rescale", "minimum": minimum, "maximum": maximum,
                     "scale": 1.0 / (maximum - minimum) if maximum != minimum else 0.0}
        if maximum == minimum:
            transform.update(mode="constant_clamp", value=float(np.clip(minimum, 0, 1)))
    else:
        transform = {"mode": "divide_maximum", "maximum": maximum}
    temporary = path.with_name("master_rescaled.fits")
    with FitsImageReader(path) as reader, FitsTileWriter(temporary, width, height, header) as writer:
        for y0 in range(0, height, rows_per_tile):
            y1 = min(height, y0 + rows_per_tile)
            tile = reader.read_tile(y0, y1, 0, width)
            if transform["mode"] == "constant_clamp":
                converted = np.full_like(tile, transform["value"])
            elif minimum < 0:
                delta = (tile - np.float32(minimum)).astype(np.float32)
                converted = (delta.astype(np.float64) * transform["scale"]).astype(np.float32)
            else:
                converted = tile / np.float32(maximum)
            writer.write_tile(y0, y1, 0, width, converted)
    temporary.replace(path)
    return transform


def execute(
    prepared_manifest: str | Path,
    output_dir: str | Path,
    *,
    wbpp_parameters: Mapping | None = None,
    tile_rows: int = 32,
) -> dict:
    """Execute bounded-memory CUDA LN/GESD/weighted integration of native inputs.

    The output directory must not exist. The prepared weights manifest records
    each image's source ID, header hash, exact mono PSF weight and XNML path.
    Defaults preserve the native final input table (minWeight=0). Explicit
    minWeight removes whole frames before statistics and rejection-map counting.
    All numerical samples use native normalized [0,1] Float32 file semantics;
    nonfinite source data is an error. Progress and provenance are written locally.
    """
    started = perf_counter()
    output = Path(output_dir).resolve()
    if output.exists():
        raise ReplayOutputExistsError(f"output directory already exists: {output}")
    settings = _settings(wbpp_parameters)
    if isinstance(tile_rows, bool) or not isinstance(tile_rows, int) or not 1 <= tile_rows <= 4096:
        raise ReplayError("tile_rows must be an integer in [1,4096]")
    manifest = Path(prepared_manifest).resolve(strict=True)
    data, frames, manifest_hash = _prepare(manifest)
    maximum = max(frame.weight for frame in frames)
    active = [i for i, frame in enumerate(frames)
              if frame.weight > 0 and frame.weight / maximum >= settings["minWeight"]]
    if len(active) < 3:
        raise ReplayError("minWeight leaves fewer than three integration inputs")
    height, width = frames[0].spec.shape
    # Conservative peak accounting includes host float64 conversion/validation
    # and GPU sorting scratch. No full-size frame stack is materialized.
    capacity = _WORKING_BYTES // (40 * len(active) * width)
    if capacity < 1:
        raise ReplayError("one input row exceeds the 2 GiB working-set budget")
    rows_per_tile = min(tile_rows, height, capacity)
    backend = wbpp_gpu.backend_status()
    if not backend["available"]:
        raise wbpp_gpu.CUDAUnavailableError(backend.get("error", "WBPP CUDA backend unavailable"))
    if not backend.get("imageintegration_ln_arithmetic"):
        raise wbpp_gpu.CUDAUnavailableError("prepared replay requires ImageIntegration LN arithmetic")
    output.mkdir(parents=True, exist_ok=False)
    progress = {"status": "running", "phase": "prepare", "completed_rows": 0,
                "total_rows": height, "input_frames": len(frames), "active_frames": len(active)}
    result: dict[str, Any] = {
        "status": "running", "scope": "native_prepared_final_integration",
        "actual_backend": "cuda", "backend": backend,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "manifest": {"path": str(manifest), "sha256": manifest_hash},
        "native_producer_pixel_identity_verified": data.get("pixel_identity_verified", False),
        "weight_validation": "recomputed_from_exact_XISF_Float64_PSF_properties",
        "wbpp_equivalence": "not_certified", "parameters": settings,
        "shape": [height, width], "input_frames": len(frames), "active_frames": len(active),
        "tile_rows_requested": tile_rows, "tile_rows_effective": rows_per_tile,
        "working_set_budget_bytes": _WORKING_BYTES,
        "metadata_budget_bytes": _METADATA_BYTES,
        "normalization_reference": frames[0].model.reference_image,
        "stages": [
            {"stage": "calibration_registration_measurement_ln_estimation", "backend": "native_prepared", "executed": False},
            {"stage": "read_clip_and_validate_float32_samples", "backend": "cpu", "executed": True},
            {"stage": "apply_xnml_normalization", "backend": "cuda", "sample_dtype": "float32",
             "arithmetic": "imageintegration"},
            {"stage": "range_zero_policy_and_frame_selection", "backend": "cpu"},
            {"stage": "local_rejection_whole_row_float32_shift", "backend": "cuda"},
            {"stage": "individual_gesd", "backend": "cuda", "threshold_dtype": "float32"},
            {"stage": "weighted_average", "backend": "cuda", "weight_dtype": "float64"},
            {"stage": "native_zero_denominator_policy_and_map_counts", "backend": "cpu"},
        ],
        "inputs": [], "counts": {"clipped_low_samples": 0, "clipped_high_samples": 0,
                                    "statistical_low_samples": 0, "statistical_high_samples": 0,
                                    "range_low_samples": 0, "fallback_pixels": 0,
                                    "normalized_zero_weight_samples": 0,
                                    "negative_eligible_ln_samples": 0},
        "limitations": [
            "Complete WBPP pipeline equivalence is not certified; native preparation is reused.",
        ],
        "timings": {"prepare_seconds": perf_counter() - started, "read_seconds": 0.0,
                    "ln_seconds": 0.0, "rejection_seconds": 0.0, "average_seconds": 0.0,
                    "write_seconds": 0.0},
        "output_range": {"policy": "native_ImageIntegration", "transform": None},
    }
    _atomic_json(output / "progress.json", progress)
    try:
        _atomic_json(output / "prepared_manifest.json", data)
        result["manifest"].update(snapshot=str(output / "prepared_manifest.json"),
                                  snapshot_sha256=_hash_file(output / "prepared_manifest.json"))
        (output / "headers").mkdir()
        (output / "models").mkdir()
        hashes = []
        active_lookup = {index: position for position, index in enumerate(active)}
        weights = np.array([frames[i].weight for i in active], dtype=np.float64)
        for index, frame in enumerate(frames):
            if _stat(frame.path) != frame.image_stat or _stat(frame.xnml_path) != frame.model_stat:
                raise ReplayError(f"prepared input changed during validation: {frame.identity}")
            header_path = output / "headers" / f"{index:04d}.xml"
            model_path = output / "models" / f"{index:04d}.xnml"
            header_path.write_bytes(frame.header)
            model_path.write_bytes(frame.model_xml)
            hashes.append(_prefix_hash(frame))
            result["inputs"].append({
                "source_id": frame.identity, "image_path": str(frame.path),
                "image_sha256": None, "xisf_header_sha256": hashlib.sha256(frame.header).hexdigest(),
                "header_snapshot": str(header_path), "header_keywords": frame.spec.fits_keywords,
                "local_normalization_path": str(frame.xnml_path), "model_snapshot": str(model_path),
                "xnml_sha256": hashlib.sha256(frame.model_xml).hexdigest(),
                "weight": frame.weight, "selected": index in active_lookup,
            })
        names = ("master", "coverage", "rejection_low", "rejection_high")
        paths = {name: output / f"{name}.fits" for name in names}
        common_header = {"GLASS": "native-prepared CUDA", "NCOMBINE": len(active),
                         "BUNIT": "normalized", "HISTORY": "Imported native XNML and PSF weights"}
        for key in ("OBJECT", "FILTER", "INSTRUME", "TELESCOP", "EXPTIME", "XBINNING", "YBINNING"):
            if key in frames[0].spec.fits_keywords:
                common_header[key] = frames[0].spec.fits_keywords[key]
        global_min, global_max = float("inf"), float("-inf")
        with ExitStack() as resources:
            readers = [resources.enter_context(XisfImageReader(frame.path)) for frame in frames]
            writers = {name: resources.enter_context(FitsTileWriter(
                path, width, height, {**common_header,
                                     "BUNIT": "count" if name == "coverage" else
                                     "fraction" if name.startswith("rejection") else "normalized"}))
                       for name, path in paths.items()}
            for y0 in range(0, height, rows_per_tile):
                y1 = min(height, y0 + rows_per_tile)
                raw = np.empty((len(active), y1 - y0, width), dtype=np.float32)
                before = perf_counter()
                for index, reader in enumerate(readers):
                    tile = reader.read_tile(y0, y1, 0, width, dtype=np.dtype("<f4"))
                    hashes[index].update(memoryview(tile).cast("B"))
                    if not np.isfinite(tile).all():
                        raise ReplayError(f"nonfinite prepared source samples: {frames[index].identity}")
                    if index in active_lookup:
                        result["counts"]["clipped_low_samples"] += int(np.count_nonzero(tile < 0))
                        result["counts"]["clipped_high_samples"] += int(np.count_nonzero(tile > 1))
                        raw[active_lookup[index]] = np.clip(tile, 0, 1)
                result["timings"]["read_seconds"] += perf_counter() - before
                normalized = np.empty_like(raw)
                before = perf_counter()
                for position, index in enumerate(active):
                    normalized[position] = wbpp_gpu.apply_ln(
                        raw[position], frames[index].model, origin=(0, y0), dtype=np.float32,
                        arithmetic="imageintegration",
                    )
                normalized[raw == 0] = 0  # native II skips LN at exact-zero input samples
                if not np.isfinite(normalized).all():
                    raise ReplayError("XNML normalization produced nonfinite eligible samples")
                result["timings"]["ln_seconds"] += perf_counter() - before
                eligible = raw > 0
                result["counts"]["negative_eligible_ln_samples"] += int(
                    np.count_nonzero((normalized < 0) & eligible)
                )
                before = perf_counter()
                masks = wbpp_gpu.generalized_esd_masks(
                    normalized, valid=eligible, outliers_fraction=settings["ESD_Outliers_4"],
                    alpha=settings["ESD_Significance_4"], local_normalization_rows=True,
                )
                result["timings"]["rejection_seconds"] += perf_counter() - before
                before = perf_counter()
                statistical_accepted = eligible & ~masks["rejected"]
                result["counts"]["normalized_zero_weight_samples"] += int(
                    np.count_nonzero(statistical_accepted & (normalized == 0))
                )
                product = wbpp_gpu.weighted_average(
                    normalized, weights, statistical_accepted & (normalized != 0)
                )
                result["timings"]["average_seconds"] += perf_counter() - before
                empty = product["coverage"] == 0
                if np.any(empty):
                    # With fixed rangeLow=0 and finite positive frame weights,
                    # empty populations mean all raw samples were zero, or all
                    # statistically accepted normalized samples are exact zero.
                    # Native II returns zero in both separately probed cases.
                    product["image"][empty] = 0
                    result["counts"]["fallback_pixels"] += int(np.count_nonzero(empty))
                integrated = product["image"].astype(np.float32)
                if not np.isfinite(integrated).all():
                    raise ReplayError("integration produced nonfinite output")
                global_min = min(global_min, float(integrated.min()))
                global_max = max(global_max, float(integrated.max()))
                low = (masks["low"] | ~eligible).sum(axis=0) / len(active)
                high = masks["high"].sum(axis=0) / len(active)
                result["counts"]["statistical_low_samples"] += int(masks["low"].sum())
                result["counts"]["statistical_high_samples"] += int(masks["high"].sum())
                result["counts"]["range_low_samples"] += int((~eligible).sum())
                before = perf_counter()
                for name, array in (("master", integrated), ("coverage", product["coverage"]),
                                    ("rejection_low", low), ("rejection_high", high)):
                    writers[name].write_tile(y0, y1, 0, width, array)
                result["timings"]["write_seconds"] += perf_counter() - before
                progress.update(phase="integrate", completed_rows=y1,
                                elapsed_seconds=perf_counter() - started)
                _atomic_json(output / "progress.json", progress)
        result["output_range"].update(minimum=global_min, maximum=global_max)
        progress.update(phase="output_range")
        _atomic_json(output / "progress.json", progress)
        before = perf_counter()
        result["output_range"]["transform"] = _rescale_output(
            paths["master"], global_min, global_max, width, height, rows_per_tile, common_header
        )
        result["timings"]["output_range_seconds"] = perf_counter() - before
        result["stages"].append({"stage": "global_output_range", "backend": "cpu",
                                 "executed": result["output_range"]["transform"] is not None,
                                 "evidence": "installed_PCL_FloatImage_source"})
        progress.update(phase="finalize_hashes")
        _atomic_json(output / "progress.json", progress)
        for frame, digest, evidence in zip(frames, hashes, result["inputs"], strict=True):
            evidence["image_sha256"] = _finish_hash(frame, digest)
        result["outputs"] = {
            name: {"path": str(path), "sha256": _hash_file(path), "shape": [height, width],
                   "dtype": "float32", "meaning": "accepted_count" if name == "coverage" else name}
            for name, path in paths.items()
        }
        result.update(status="succeeded", elapsed_seconds=perf_counter() - started,
                      completed_at=datetime.now(timezone.utc).isoformat())
        _atomic_json(output / "replay_result.json", result)
        progress.update(status="succeeded", phase="complete", elapsed_seconds=result["elapsed_seconds"])
        _atomic_json(output / "progress.json", progress)
        return result
    except Exception as exc:
        progress.update(status="failed", elapsed_seconds=perf_counter() - started,
                        error={"code": getattr(exc, "code", "replay_failed"), "message": str(exc)})
        _atomic_json(output / "progress.json", progress)
        raise
